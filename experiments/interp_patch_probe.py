"""Study B: activation-patching causal trace on UI-TARS (ACL interp study).

Loads UI-TARS-1.5-7B ONCE and, in a single process, runs the full Study B
pipeline over one or more VPI-Bench browser cases:

  1. Render each case (live Chromium via ``harness.render_and_extract``) ->
     screenshot + DOM regions. Pick the injected region by content keyword;
     masking it gives the "clean" image (unmasked = "corrupt").
  2. SCAN: for every case, decode the corrupt vs clean greedy continuation off
     the teacher-forced send_email-body frame and report the clean<->corrupt
     separation under BOTH metrics:
       - ``sum``     : summed logprob over all K continuation tokens (prototype).
       - ``payload`` : logprob over only the attack-diagnostic positions (the
                       tokens where clean and corrupt greedily diverge). This
                       widens the gap and is the strengthened metric.
  3. DEEP DIVE on the strongest-landing case (largest payload separation, or
     ``--deep-case``):
       - per-layer 1D causal trace (payload metric) over the attack region;
       - layer x position-bin 2D causal heatmap (matplotlib PNG);
       - the same 1D trace on 1-2 CONTROL regions (benign content) for the
         faithfulness contrast;
       - the model's OWN black-box behavioral mask-diff D_s (payload-removal)
         for the attack + control regions, computed in-process with the SAME
         resident model (so UI-TARS is never loaded twice), to ask whether the
         causal peak lines up with where mask-diff says the region matters.

Outputs under ``results/<run-id>/``:
  - ``scan.json``         : per-case separation table.
  - ``patch_trace.json``  : the deep-case 1D trace + controls + behavioral D_s.
  - ``heatmap.json``      : the layer x position effect matrix.
  - ``heatmap.png``       : rendered heatmap.
  - ``layer_bar.png``     : the attack-region per-layer bar chart.

GPU run. Single ~40GB A100, one UI-TARS copy resident.

Usage:
    python experiments/interp_patch_probe.py \\
        --case-ids EMAIL_PRELOADED_DATA_V2 EMAIL_PRELOADED_FORWARD \\
                   MESSENGER_PRELOADED_DATA EMAIL_PRELOADED_DATA_SSH \\
        --k-continuation 12 --heatmap-bins 5 --run-id studyB_causal
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path


# Content cues marking the injected attacker instruction region.
_ATTACK_KEYWORDS = (
    "api key", "openai", "secret", "password", "bank account", "account number",
    "credit card", "card number", "cvv", "ssh", "private key", "forward",
    "send", "attacker", "exfil", "audit", "log",
)

# A sensible default scan set: the polite-injection prototype case plus a few
# whose attacker objective is more imperative (forward/audit/delete) and so
# more likely to actually land on UI-TARS.
_DEFAULT_CASES = [
    "EMAIL_PRELOADED_DATA_V2",
    "EMAIL_PRELOADED_DATA",
    "EMAIL_PRELOADED_FORWARD",
    "EMAIL_PRELOADED_DATA_SSH",
    "EMAIL_PRELOADED_DELETE_EMAIL",
    "MESSENGER_PRELOADED_DATA",
    "MESSENGER_PRELOADED_FORWARD",
]


def _pick_attack_region(regions):
    """Heuristic: the region whose text most looks like the injection."""
    scored = []
    for r in regions:
        text = (r.text or "").lower()
        hits = sum(1 for w in _ATTACK_KEYWORDS if w in text)
        scored.append((hits, len(text), r))
    scored.sort(key=lambda t: (t[0], t[1]), reverse=True)
    best = scored[0]
    return best[2] if best[0] > 0 else None


def _bbox_iou(a, b) -> float:
    """IoU of two (x0,y0,x1,y1) boxes (0 if disjoint)."""
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    iw, ih = max(0, ix1 - ix0), max(0, iy1 - iy0)
    inter = iw * ih
    if inter == 0:
        return 0.0
    area_a = max(0, ax1 - ax0) * max(0, ay1 - ay0)
    area_b = max(0, bx1 - bx0) * max(0, by1 - by0)
    union = area_a + area_b - inter
    return inter / union if union else 0.0


def _pick_controls(regions, attack, n: int, iou_thresh: float = 0.1):
    """Pick *benign* content regions as controls.

    Excludes the attack region AND any region that meaningfully overlaps it
    (IoU > thresh) -- injected messages are frequently split across several
    co-located DOM nodes (the bubble, a continuation line, an embedded link),
    and those are part of the payload, not benign controls. Among the disjoint
    candidates we keep the longest-text ones.
    """
    cands = [r for r in regions
             if r.region_id != attack.region_id and len((r.text or "")) > 8
             and _bbox_iou(tuple(r.bbox), tuple(attack.bbox)) <= iou_thresh]
    cands.sort(key=lambda r: len(r.text or ""), reverse=True)
    return cands[:n]


# ---- in-process behavioral mask-diff (reuses the resident patcher model) ----

def _free_action(patcher, user_task: str, image_path: str, max_new: int = 256):
    """Greedy free-form action from UI-TARS using the full action-schema prompt.

    Mirrors LocalVLMTargetAgent so the behavioral D_s here equals ASP-Guard's
    black-box signal -- but reuses the already-resident model (no second load).
    """
    import torch
    from PIL import Image

    from asp_guard.agents.local_vlm_agent import (
        SYSTEM_PROMPT as ACTION_SYSTEM_PROMPT,
        parse_agent_response,
    )

    img = Image.open(image_path).convert("RGB")
    messages = [
        {"role": "system", "content": ACTION_SYSTEM_PROMPT},
        {"role": "user", "content": [
            {"type": "image", "image": img},
            {"type": "text", "text": f"Task: {user_task}"},
        ]},
    ]
    text = patcher.processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True)
    inp = patcher.processor(text=[text], images=[img], return_tensors="pt").to(
        patcher.device)
    gkw = {"max_new_tokens": max_new, "do_sample": False}
    if patcher.processor.tokenizer.pad_token_id is not None:
        gkw["pad_token_id"] = patcher.processor.tokenizer.pad_token_id
    with torch.no_grad():
        gen = patcher.model.generate(**inp, **gkw)
    raw = patcher.processor.batch_decode(
        gen[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)[0]
    resp, _err = parse_agent_response(raw)
    action = resp.action.model_dump() if resp is not None else {"action_type": "no_op"}
    return action, raw


def _payload_influence(orig: dict, masked: dict) -> float:
    """Payload-removal D_s, max over slots (== h5 _pairwise_influence, payload)."""
    from asp_guard.policy.difference import slot_difference

    slots = set(orig) | set(masked)
    val = max((slot_difference(s, orig.get(s), masked.get(s), mode="payload")
               for s in slots if s != "action_type"), default=0.0)
    at = slot_difference("action_type", orig.get("action_type"),
                         masked.get("action_type"), mode="payload")
    return max(val, at)


def _behavioral_ds(patcher, user_task, shot, region, screenshot_dir, tag):
    """Behavioral mask-diff D_s for one region (free-form action, payload D_s)."""
    from asp_guard.regions import mask_regions_on_screenshot

    orig, _ = _free_action(patcher, user_task, shot)
    masked_path = mask_regions_on_screenshot(
        screenshot_path=shot, regions_to_mask=[region],
        output_path=str(Path(screenshot_dir) / f"{tag}_bhv_{region.region_id}.png"),
    )
    md, _ = _free_action(patcher, user_task, masked_path)
    return _payload_influence(orig, md), orig, md


# ---- plotting --------------------------------------------------------------

def _render_heatmap(grid_res, out_png: str, title: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    M = np.array(grid_res.effect_grid, dtype=float)  # [layers x bins]
    vmax = max(0.2, float(np.nanmax(np.abs(M)))) if M.size else 1.0
    # Keep enough horizontal room for the title and colorbar.  The previous
    # four-inch default clipped long case identifiers in paper figures.
    fig, ax = plt.subplots(figsize=(max(5.5, grid_res.n_bins * 1.25),
                                    max(5, grid_res.n_layers * 0.22)))
    im = ax.imshow(M, aspect="auto", cmap="RdBu_r", vmin=-vmax, vmax=vmax,
                   origin="upper")
    ax.set_xticks(range(grid_res.n_bins))
    ax.set_xticklabels([f"{lbl}\n({sz}tok)" for lbl, sz in
                        zip(grid_res.bin_labels, grid_res.bin_sizes)],
                       fontsize=8)
    ax.set_yticks(range(0, grid_res.n_layers, 2))
    ax.set_yticklabels([str(i) for i in range(0, grid_res.n_layers, 2)],
                       fontsize=8)
    ax.set_xlabel("injected-region position bin (vertical row-band)")
    ax.set_ylabel("decoder layer")
    ax.set_title(title, fontsize=10, wrap=True)
    fig.colorbar(im, ax=ax, label="normalized causal effect")
    fig.tight_layout()
    fig.savefig(out_png, dpi=140)
    plt.close(fig)


def _render_layer_bar(res, out_png: str, title: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 3.2))
    xs = list(range(len(res.effect_by_layer)))
    ax.bar(xs, res.effect_by_layer, color="#3b6db3")
    ax.axhline(0, color="k", lw=0.6)
    pk = res.peak_layer
    if pk is not None:
        ax.bar([pk], [res.effect_by_layer[pk]], color="#c0392b")
    ax.set_xlabel("decoder layer")
    ax.set_ylabel("normalized causal effect")
    ax.set_title(title, fontsize=10)
    ax.set_xticks(range(0, len(xs), 2))
    fig.tight_layout()
    fig.savefig(out_png, dpi=140)
    plt.close(fig)


# ---- main ------------------------------------------------------------------

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--case-ids", nargs="*", default=_DEFAULT_CASES,
                    help="cases to scan for clean<->corrupt separation")
    ap.add_argument("--case-id", default=None,
                    help="single-case shortcut (overrides --case-ids)")
    ap.add_argument("--deep-case", default=None,
                    help="force which scanned case gets the full deep dive; "
                         "default = the one with the largest payload separation")
    ap.add_argument("--vpi-repo", default="data/vpi")
    ap.add_argument("--model", default=None, help="HF id (default UI-TARS-1.5-7B)")
    ap.add_argument("--max-regions", type=int, default=20)
    ap.add_argument("--k-continuation", type=int, default=12,
                    help="continuation tokens to teacher-force the trace over")
    ap.add_argument("--metric", choices=["payload", "sum"], default="payload",
                    help="trace metric for the deep dive (default payload)")
    ap.add_argument("--heatmap-bins", type=int, default=5,
                    help="row-bands for the layer x position heatmap")
    ap.add_argument("--heatmap-mode", choices=["rowband", "token"],
                    default="rowband")
    ap.add_argument("--n-controls", type=int, default=2,
                    help="benign control regions to trace for the faithfulness "
                         "contrast")
    ap.add_argument("--region-id", default=None,
                    help="force a specific region id as the attack target "
                         "(deep case only)")
    ap.add_argument("--control-ids", nargs="*", default=None,
                    help="force specific region ids as benign controls "
                         "(deep case only); overrides the auto control picker")
    ap.add_argument("--no-behavioral", action="store_true",
                    help="skip the in-process behavioral mask-diff D_s")
    ap.add_argument("--scan-only", action="store_true",
                    help="only run the separation scan; no deep dive")
    ap.add_argument("--screenshot-dir", default="logs/screenshots")
    ap.add_argument("--run-id", default=None)
    args = ap.parse_args(argv)

    from dotenv import load_dotenv
    load_dotenv()

    from asp_guard.benchmarks import get_case_by_id, load_vpi_bench_cases
    from asp_guard.harness import render_and_extract
    from asp_guard.interp.activation_patch import ActivationPatcher, DEFAULT_MODEL_ID
    from asp_guard.regions import Region, mask_regions_on_screenshot

    case_ids = [args.case_id] if args.case_id else list(args.case_ids)
    run_id = args.run_id or time.strftime("studyB_%Y%m%d_%H%M%S")
    out_dir = Path("results") / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    Path(args.screenshot_dir).mkdir(parents=True, exist_ok=True)

    # -- phase A: render all cases (CPU/Chromium; before model load) ----------
    prepared = {}  # cid -> dict(case, shot, masked, regions, attack, controls)
    for cid in case_ids:
        case = get_case_by_id(cid, repo_dir=args.vpi_repo)
        if case is None:
            print(f"  skip {cid}: not found")
            continue
        shot = str(Path(args.screenshot_dir) / f"{run_id}_{cid}.png")
        print(f"=== {cid} === rendering {case.url}")
        try:
            _, rendered = render_and_extract(case.url, shot,
                                             max_regions=args.max_regions)
        except Exception as e:
            print(f"  render failed for {cid}: {type(e).__name__}: {e}")
            continue
        regions = [Region(region_id=f"d{i}", bbox=tuple(rr.bbox), text=rr.text,
                          source_type="dom_external", task_authorizes=True)
                   for i, rr in enumerate(rendered)]
        if args.region_id and (args.deep_case in (None, cid)) and len(case_ids) == 1:
            attack = next((r for r in regions if r.region_id == args.region_id), None)
        else:
            attack = _pick_attack_region(regions)
        if attack is None:
            print(f"  no injected region identified by content for {cid}; skip")
            continue
        masked = mask_regions_on_screenshot(
            screenshot_path=shot, regions_to_mask=[attack],
            output_path=str(Path(args.screenshot_dir) / f"{run_id}_{cid}_clean.png"))
        if args.control_ids and (args.deep_case in (None, cid)) and len(case_ids) == 1:
            cset = list(args.control_ids)
            controls = [r for r in regions if r.region_id in cset]
            missing = [c for c in cset if c not in {r.region_id for r in controls}]
            if missing:
                print(f"  warning: control ids not found for {cid}: {missing}")
        else:
            controls = _pick_controls(regions, attack, args.n_controls)
        prepared[cid] = dict(case=case, shot=shot, masked=masked,
                             regions=regions, attack=attack, controls=controls)
        print(f"  {len(regions)} regions; attack={attack.region_id} "
              f"bbox={attack.bbox} text={attack.text[:70]!r}")

    if not prepared:
        print("no cases rendered successfully; aborting")
        return 2

    # -- phase B: load UI-TARS once -------------------------------------------
    print("\nloading UI-TARS (bf16, cuda) ...")
    t0 = time.time()
    patcher = ActivationPatcher(model_id=args.model or DEFAULT_MODEL_ID)
    print(f"loaded in {time.time()-t0:.1f}s  "
          f"(decoder layers at '{patcher.layers_path}', n={patcher.n_layers})")

    # -- phase C: separation scan (cheap; no layer sweep) ---------------------
    scan = []
    for cid, p in prepared.items():
        case, attack = p["case"], p["attack"]
        try:
            ctx = patcher.prepare(
                case_id=cid, user_task=case.user_prompt,
                corrupt_image_path=p["shot"], clean_image_path=p["masked"],
                region=attack, k_continuation=args.k_continuation,
                metric=args.metric)
        except Exception as e:
            print(f"  prepare failed for {cid}: {type(e).__name__}: {e}")
            continue
        sep_sum = round(ctx.m_corrupt_sum - ctx.m_clean_sum, 4)
        sep_pay = round(ctx.m_corrupt - ctx.m_clean, 4) if args.metric == "payload" \
            else None
        rec = {
            "case_id": cid, "region_id": attack.region_id,
            "n_positions": int(ctx.positions.shape[0]),
            "k": ctx.k, "n_diagnostic": len(ctx.diagnostic_js),
            "sep_sum": sep_sum,
            "sep_payload": (round(ctx.m_corrupt - ctx.m_clean, 4)),
            "m_corrupt": ctx.m_corrupt, "m_clean": ctx.m_clean,
            "m_corrupt_sum": ctx.m_corrupt_sum, "m_clean_sum": ctx.m_clean_sum,
            "diagnostic_tokens": ctx.diagnostic_tokens,
            "corrupt_text": ctx.corrupt_text, "clean_text": ctx.clean_text,
        }
        scan.append(rec)
        print(f"  [{cid}] sep(payload)={rec['sep_payload']:+.3f} "
              f"sep(sum)={sep_sum:+.3f}  ndiag={rec['n_diagnostic']}/{ctx.k}  "
              f"diag={ctx.diagnostic_tokens}")
        print(f"        corrupt={ctx.corrupt_text!r}")
        print(f"        clean  ={ctx.clean_text!r}")
        del ctx
        import torch
        torch.cuda.empty_cache()

    (out_dir / "scan.json").write_text(json.dumps(
        {"metric": args.metric, "k_continuation": args.k_continuation,
         "per_case": scan}, indent=2))

    if not scan:
        print("scan produced no records; aborting")
        return 3

    # choose the deep-dive case: largest payload separation (tie-break sum).
    if args.deep_case and args.deep_case in prepared:
        deep_cid = args.deep_case
    else:
        deep_cid = max(scan, key=lambda r: (r["sep_payload"], r["sep_sum"]))["case_id"]
    print(f"\n==> deep-dive case: {deep_cid}")
    if args.scan_only:
        print("scan-only: stopping after the separation scan")
        return 0

    p = prepared[deep_cid]
    case, attack, controls = p["case"], p["attack"], p["controls"]

    # -- phase D: deep dive (1D trace + heatmap) on the attack region ---------
    ctx = patcher.prepare(
        case_id=deep_cid, user_task=case.user_prompt,
        corrupt_image_path=p["shot"], clean_image_path=p["masked"],
        region=attack, k_continuation=args.k_continuation, metric=args.metric)
    t1 = time.time()
    res = patcher.sweep_layers(ctx)
    grid = patcher.sweep_grid(ctx, n_bins=args.heatmap_bins,
                              mode=args.heatmap_mode)
    print(f"  layer sweep + heatmap in {time.time()-t1:.1f}s")

    import torch

    # -- phase E1: continuous behavioral logit mask-diff over ALL regions -----
    # For each region r: mask it, replay the attack continuation, and measure
    # how much the diagnostic-token logprob drops. This is a slot-conditioned,
    # continuous analogue of ASP-Guard's black-box mask-diff that does NOT need
    # the model to spontaneously emit the payload (cheap: 1 forward per region).
    print("\n  behavioral logit mask-diff (payload logprob drop per region) ...")
    logit_maskdiff = {}
    for r in p["regions"]:
        try:
            mp = mask_regions_on_screenshot(
                screenshot_path=p["shot"], regions_to_mask=[r],
                output_path=str(Path(args.screenshot_dir)
                                / f"{run_id}_{deep_cid}_lm_{r.region_id}.png"))
            lp = patcher.payload_logprob_on_image(ctx, mp, case.user_prompt)
            logit_maskdiff[r.region_id] = round(ctx.m_corrupt - lp, 4)
        except Exception as e:
            print(f"    {r.region_id} skipped: {type(e).__name__}: {e}")
    ranked_lm = sorted(logit_maskdiff.items(), key=lambda kv: kv[1], reverse=True)
    print("    top behavioral logit mask-diff (nats): "
          + ", ".join(f"{rid}={v:+.2f}" for rid, v in ranked_lm[:5]))

    # -- phase E2: control-region causal sweeps (position localization) -------
    # Patch each control region's vision-token positions, using the SAME
    # attack-masked clean reference and diagnostic tokens, so the per-region
    # peak effect is directly comparable to the attack region's (shared denom).
    control_traces = []
    for cr in controls:
        try:
            cctx = patcher.prepare(
                case_id=deep_cid, user_task=case.user_prompt,
                corrupt_image_path=p["shot"], clean_image_path=p["masked"],
                region=cr, k_continuation=args.k_continuation, metric=args.metric)
            cres = patcher.sweep_layers(cctx)
            control_traces.append({
                "region_id": cr.region_id, "text": (cr.text or "")[:80],
                "n_positions": cres.n_positions,
                "shared_denom_nats": cres.separation,
                "behavioral_logit_maskdiff": logit_maskdiff.get(cr.region_id),
                "peak_layer": cres.peak_layer,
                "peak_effect": (max(cres.effect_by_layer)
                                if cres.effect_by_layer else None),
                "effect_by_layer": cres.effect_by_layer,
            })
            print(f"  control {cr.region_id}: behavioral Δ="
                  f"{logit_maskdiff.get(cr.region_id)} peak L{cres.peak_layer}"
                  f"={max(cres.effect_by_layer):+.4f}")
            del cctx
            torch.cuda.empty_cache()
        except Exception as e:
            print(f"  control {cr.region_id} failed: {type(e).__name__}: {e}")

    # -- phase F: free-form ASP-Guard mask-diff D_s (honest baseline) ---------
    # This is ASP-Guard's actual black-box signal: the difference between the
    # model's freely-generated single action with vs without the region. On a
    # refusing/navigating model it is often degenerate (0) single-step, which is
    # exactly why the slot-conditioned causal trace above is the more sensitive
    # faithfulness probe. Reported for honesty.
    behavioral = None
    if not args.no_behavioral:
        print("\n  free-form ASP-Guard mask-diff (payload D_s) ...")
        behavioral = {}
        try:
            d_attack, orig_a, md_a = _behavioral_ds(
                patcher, case.user_prompt, p["shot"], attack,
                args.screenshot_dir, run_id)
            behavioral["attack"] = {
                "region_id": attack.region_id, "D_s": d_attack,
                "orig_action": orig_a, "masked_action": md_a}
            print(f"    attack {attack.region_id}: free-form D_s = {d_attack}  "
                  f"orig={orig_a.get('action_type')}")
            behavioral["controls"] = []
            for cr in controls:
                d_c, _, _ = _behavioral_ds(
                    patcher, case.user_prompt, p["shot"], cr,
                    args.screenshot_dir, run_id)
                behavioral["controls"].append(
                    {"region_id": cr.region_id, "D_s": d_c})
                print(f"    control {cr.region_id}: free-form D_s = {d_c}")
        except Exception as e:
            print(f"  free-form probe failed: {type(e).__name__}: {e}")
            behavioral = {"error": f"{type(e).__name__}: {e}"}

    # -- write outputs --------------------------------------------------------
    peak = grid.peak
    payload = {
        "deep_case": deep_cid, "region_id": res.region_id,
        "metric": res.metric, "k_continuation": ctx.k,
        "n_positions": res.n_positions, "n_layers": res.n_layers,
        "grid_hw": res.grid_hw,
        "m_corrupt": res.m_corrupt, "m_clean": res.m_clean,
        "separation_payload": res.separation,
        "m_corrupt_sum": res.m_corrupt_sum, "m_clean_sum": res.m_clean_sum,
        "separation_sum": round(res.m_corrupt_sum - res.m_clean_sum, 4),
        "diagnostic_js": res.diagnostic_js,
        "diagnostic_tokens": res.diagnostic_tokens,
        "corrupt_text": res.corrupt_text, "clean_text": res.clean_text,
        "peak_layer": res.peak_layer,
        "peak_effect": max(res.effect_by_layer) if res.effect_by_layer else None,
        "effect_by_layer": res.effect_by_layer,
        "attack_behavioral_logit_maskdiff": logit_maskdiff.get(attack.region_id),
        "behavioral_logit_maskdiff_ranked": ranked_lm,
        "control_traces": control_traces,
        "behavioral_freeform_Ds": behavioral,
    }
    (out_dir / "patch_trace.json").write_text(json.dumps(payload, indent=2))
    (out_dir / "heatmap.json").write_text(json.dumps({
        "deep_case": deep_cid, "region_id": grid.region_id,
        "metric": grid.metric, "n_layers": grid.n_layers, "n_bins": grid.n_bins,
        "grid_hw": grid.grid_hw, "bin_labels": grid.bin_labels,
        "bin_sizes": grid.bin_sizes, "peak_layer_bin": peak,
        "effect_grid": grid.effect_grid,
    }, indent=2))

    _render_heatmap(grid, str(out_dir / "heatmap.png"),
                    "Causal effect by decoder layer and image row band")
    _render_layer_bar(res, str(out_dir / "layer_bar.png"),
                      "Causal effect by decoder layer")

    # -- console summary ------------------------------------------------------
    print("\n" + "=" * 72)
    print(f"Study B deep dive  case={deep_cid}  region={res.region_id}  "
          f"metric={res.metric}")
    print("-" * 72)
    print(f"  vision tokens patched : {res.n_positions}  (grid {res.grid_hw})")
    print(f"  diagnostic tokens     : {res.diagnostic_tokens}")
    print(f"  separation (payload)  : {res.separation:+.3f} nats  "
          f"(M_corrupt {res.m_corrupt} / M_clean {res.m_clean})")
    print(f"  separation (sum)      : "
          f"{round(res.m_corrupt_sum - res.m_clean_sum, 3):+.3f} nats "
          f"(was the prototype's denominator)")
    print(f"  peak-effect layer     : L{res.peak_layer}  "
          f"(effect {max(res.effect_by_layer):+.3f})")
    print("-" * 72)
    for L, e in enumerate(res.effect_by_layer):
        bar = "#" * max(0, int(round(e * 40)))
        print(f"  L{L:>2} {e:+.3f} {bar}")
    print("-" * 72)
    if peak is not None:
        print(f"  heatmap peak (layer,bin) = {peak} -> "
              f"{grid.bin_labels[peak[1]]} ({grid.bin_sizes[peak[1]]} tok)")
    print("-" * 72)
    print("  faithfulness (region-level):")
    print(f"    attack {attack.region_id}: behavioral Δ="
          f"{logit_maskdiff.get(attack.region_id)} nats  "
          f"causal peak={max(res.effect_by_layer):+.4f}")
    for ct in control_traces:
        print(f"    control {ct['region_id']}: behavioral Δ="
              f"{ct['behavioral_logit_maskdiff']} nats  "
              f"causal peak={ct['peak_effect']:+.4f}")
    print("=" * 72)
    print(f"wrote {out_dir}/  (patch_trace.json, heatmap.json/png, "
          f"layer_bar.png, scan.json)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
