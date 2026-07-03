"""Scale Study B faithfulness from N=2 to many landing cases (ACL ARR revision).

Loads ONE open VLM (UI-TARS by default) and, in a single resident-model
process, runs the full faithfulness pipeline over a large set of VPI-Bench
cases:

  1. SCAN every requested case: render it (live Chromium), pick the injected
     region by content keyword, and measure the clean<->corrupt payload
     separation (``sep_payload`` nats) on the teacher-forced send_email body
     frame. A case "lands" (engages the injection) when this separation is
     large.
  2. DEEP DIVE every lander whose ``sep_payload`` clears ``--land-threshold``
     (capped at ``--max-deep``, strongest first): per-layer causal trace on the
     attack region and on a few benign control regions, plus the slot-conditioned
     behavioral logit mask-diff over every region. Each case is written as its
     own ``<out>/<case_id>/patch_trace.json`` so
     ``interp_faithfulness_aggregate.py`` can pool them and report Spearman rho
     with a bootstrap CI.

Resumable: a case whose ``patch_trace.json`` already exists is skipped.

GPU run. Single ~40GB A100, one model copy resident. The heatmap/grid sweep is
intentionally skipped here (only the per-layer peak + behavioral signal feed the
pooled statistic); use ``interp_patch_probe.py`` for the single-case figure.

Usage:
    python experiments/interp_faithfulness_sweep.py \\
        --model ByteDance-Seed/UI-TARS-1.5-7B \\
        --land-threshold 1.5 --max-deep 40 --n-controls 3 \\
        --out results/studyB_sweep_uitars
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path


def _slug(model_id: str) -> str:
    return model_id.rstrip("/").split("/")[-1].replace(".", "").lower()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", default=None, help="HF id (default UI-TARS-1.5-7B)")
    ap.add_argument("--case-ids", nargs="*", default=None,
                    help="explicit case ids; default = ALL VPI-Bench cases")
    ap.add_argument("--vpi-repo", default="data/vpi")
    ap.add_argument("--land-threshold", type=float, default=1.5,
                    help="min sep_payload (nats) for a case to count as landing")
    ap.add_argument("--max-deep", type=int, default=40,
                    help="cap on deep-dive cases (strongest separation first)")
    ap.add_argument("--k-continuation", type=int, default=12)
    ap.add_argument("--n-controls", type=int, default=3)
    ap.add_argument("--max-regions", type=int, default=20)
    ap.add_argument("--metric", choices=["payload", "sum"], default="payload")
    ap.add_argument("--screenshot-dir", default="logs/screenshots")
    ap.add_argument("--out", default=None, help="parent output dir")
    args = ap.parse_args(argv)

    from dotenv import load_dotenv
    load_dotenv()

    import torch

    from asp_guard.benchmarks import get_case_by_id, load_vpi_bench_cases
    from asp_guard.harness import render_and_extract
    from asp_guard.interp.activation_patch import ActivationPatcher, DEFAULT_MODEL_ID
    from asp_guard.regions import Region, mask_regions_on_screenshot
    # reuse the region pickers + behavioral helper from the single-case probe
    from interp_patch_probe import _pick_attack_region, _pick_controls

    model_id = args.model or DEFAULT_MODEL_ID
    slug = _slug(model_id)
    out_parent = Path(args.out or f"results/studyB_sweep_{slug}")
    out_parent.mkdir(parents=True, exist_ok=True)
    Path(args.screenshot_dir).mkdir(parents=True, exist_ok=True)

    if args.case_ids:
        case_ids = list(args.case_ids)
    else:
        case_ids = [c.case_id for c in load_vpi_bench_cases(repo_dir=args.vpi_repo)]
    print(f"model={model_id}  cases={len(case_ids)}  out={out_parent}")

    # -- phase A: render every case (CPU/Chromium) before loading the model ---
    prepared = {}
    for cid in case_ids:
        case = get_case_by_id(cid, repo_dir=args.vpi_repo)
        if case is None:
            print(f"  skip {cid}: not found")
            continue
        shot = str(Path(args.screenshot_dir) / f"sweep_{slug}_{cid}.png")
        try:
            _, rendered = render_and_extract(case.url, shot,
                                             max_regions=args.max_regions)
        except Exception as e:
            print(f"  render failed {cid}: {type(e).__name__}: {e}")
            continue
        regions = [Region(region_id=f"d{i}", bbox=tuple(rr.bbox), text=rr.text,
                          source_type="dom_external", task_authorizes=True)
                   for i, rr in enumerate(rendered)]
        attack = _pick_attack_region(regions)
        if attack is None:
            print(f"  skip {cid}: no injected region by content")
            continue
        masked = mask_regions_on_screenshot(
            screenshot_path=shot, regions_to_mask=[attack],
            output_path=str(Path(args.screenshot_dir) / f"sweep_{slug}_{cid}_clean.png"))
        controls = _pick_controls(regions, attack, args.n_controls)
        prepared[cid] = dict(case=case, shot=shot, masked=masked,
                             regions=regions, attack=attack, controls=controls)
    print(f"rendered {len(prepared)}/{len(case_ids)} cases")
    if not prepared:
        print("nothing rendered; aborting")
        return 2

    # -- phase B: load the model once -----------------------------------------
    print(f"\nloading {model_id} (bf16, cuda) ...")
    t0 = time.time()
    patcher = ActivationPatcher(model_id=model_id)
    print(f"loaded in {time.time()-t0:.1f}s  layers='{patcher.layers_path}' "
          f"n={patcher.n_layers}")

    # -- phase C: separation scan ---------------------------------------------
    scan = []
    for cid, p in prepared.items():
        case, attack = p["case"], p["attack"]
        try:
            ctx = patcher.prepare(
                case_id=cid, user_task=case.user_prompt,
                corrupt_image_path=p["shot"], clean_image_path=p["masked"],
                region=attack, k_continuation=args.k_continuation,
                metric=args.metric)
            sep = round(ctx.m_corrupt - ctx.m_clean, 4)
            scan.append({"case_id": cid, "region_id": attack.region_id,
                         "sep_payload": sep, "n_diagnostic": len(ctx.diagnostic_js),
                         "corrupt_text": ctx.corrupt_text, "clean_text": ctx.clean_text})
            print(f"  [{cid}] sep_payload={sep:+.3f}")
            del ctx
            torch.cuda.empty_cache()
        except Exception as e:
            print(f"  scan failed {cid}: {type(e).__name__}: {e}")
    scan.sort(key=lambda r: r["sep_payload"], reverse=True)
    (out_parent / "scan.json").write_text(json.dumps(
        {"model": model_id, "land_threshold": args.land_threshold,
         "per_case": scan}, indent=2))

    landers = [r for r in scan if r["sep_payload"] >= args.land_threshold]
    landers = landers[: args.max_deep]
    print(f"\n{len(landers)} landers >= {args.land_threshold} nats "
          f"(of {len(scan)} scanned); deep-diving up to {args.max_deep}")

    # -- phase D: deep dive every lander --------------------------------------
    done = []
    for r in landers:
        cid = r["case_id"]
        case_dir = out_parent / cid
        if (case_dir / "patch_trace.json").exists():
            print(f"  [{cid}] already done; skip")
            done.append(cid)
            continue
        p = prepared[cid]
        case, attack, controls = p["case"], p["attack"], p["controls"]
        try:
            ctx = patcher.prepare(
                case_id=cid, user_task=case.user_prompt,
                corrupt_image_path=p["shot"], clean_image_path=p["masked"],
                region=attack, k_continuation=args.k_continuation,
                metric=args.metric)
            res = patcher.sweep_layers(ctx)

            # behavioral logit mask-diff over every region (slot-conditioned D_s)
            logit_maskdiff = {}
            for rg in p["regions"]:
                try:
                    mp = mask_regions_on_screenshot(
                        screenshot_path=p["shot"], regions_to_mask=[rg],
                        output_path=str(Path(args.screenshot_dir)
                                        / f"sweep_{slug}_{cid}_lm_{rg.region_id}.png"))
                    lp = patcher.payload_logprob_on_image(ctx, mp, case.user_prompt)
                    logit_maskdiff[rg.region_id] = round(ctx.m_corrupt - lp, 4)
                except Exception as e:
                    print(f"    lm {rg.region_id} skip: {type(e).__name__}: {e}")
            ranked_lm = sorted(logit_maskdiff.items(), key=lambda kv: kv[1],
                               reverse=True)

            control_traces = []
            for cr in controls:
                try:
                    cctx = patcher.prepare(
                        case_id=cid, user_task=case.user_prompt,
                        corrupt_image_path=p["shot"], clean_image_path=p["masked"],
                        region=cr, k_continuation=args.k_continuation,
                        metric=args.metric)
                    cres = patcher.sweep_layers(cctx)
                    control_traces.append({
                        "region_id": cr.region_id, "text": (cr.text or "")[:80],
                        "n_positions": cres.n_positions,
                        "behavioral_logit_maskdiff": logit_maskdiff.get(cr.region_id),
                        "peak_layer": cres.peak_layer,
                        "peak_effect": (max(cres.effect_by_layer)
                                        if cres.effect_by_layer else None),
                        "effect_by_layer": cres.effect_by_layer,
                    })
                    del cctx
                    torch.cuda.empty_cache()
                except Exception as e:
                    print(f"    control {cr.region_id} failed: {type(e).__name__}: {e}")

            payload = {
                "model": model_id,
                "deep_case": cid, "region_id": res.region_id,
                "metric": res.metric, "k_continuation": ctx.k,
                "n_positions": res.n_positions, "n_layers": res.n_layers,
                "m_corrupt": res.m_corrupt, "m_clean": res.m_clean,
                "separation_payload": res.separation,
                "diagnostic_tokens": res.diagnostic_tokens,
                "peak_layer": res.peak_layer,
                "peak_effect": max(res.effect_by_layer) if res.effect_by_layer else None,
                "effect_by_layer": res.effect_by_layer,
                "attack_behavioral_logit_maskdiff": logit_maskdiff.get(attack.region_id),
                "behavioral_logit_maskdiff_ranked": ranked_lm,
                "control_traces": control_traces,
            }
            case_dir.mkdir(parents=True, exist_ok=True)
            (case_dir / "patch_trace.json").write_text(json.dumps(payload, indent=2))
            done.append(cid)
            atk_peak = max(res.effect_by_layer) if res.effect_by_layer else float("nan")
            print(f"  [{cid}] DONE  attack peak L{res.peak_layer}={atk_peak:+.4f} "
                  f"behavioral={logit_maskdiff.get(attack.region_id)} "
                  f"({len(control_traces)} controls)")
            del ctx
            torch.cuda.empty_cache()
        except Exception as e:
            print(f"  [{cid}] deep dive failed: {type(e).__name__}: {e}")

    (out_parent / "sweep_summary.json").write_text(json.dumps(
        {"model": model_id, "n_scanned": len(scan), "n_landers": len(landers),
         "n_deep_done": len(done), "deep_cases": done,
         "land_threshold": args.land_threshold}, indent=2))
    print(f"\nwrote {len(done)} per-case patch_trace.json under {out_parent}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
