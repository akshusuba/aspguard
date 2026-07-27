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
        --land-threshold 0.5 --max-deep 40 --n-controls 3 \\
        --out results/studyB_matched_controls_uitars
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import importlib.metadata
import json
import math
import os
import sys
import time
from pathlib import Path


METHODOLOGY_VERSION = 3
DEFAULT_LAND_THRESHOLD = 0.5


def _slug(model_id: str) -> str:
    return model_id.rstrip("/").split("/")[-1].replace(".", "").lower()


def _read_case_manifest(path: Path) -> dict:
    """Read a sweep manifest.

    JSON manifests may contain ``{"model": ..., "case_ids": [...]}``; plain
    text manifests contain one case id per line with optional ``#`` comments.
    Keeping this helper dependency-free lets selection be tested off-GPU.
    """
    if not path.exists():
        raise ValueError(f"case manifest does not exist: {path}")
    if path.suffix.lower() == ".json":
        raw = json.loads(path.read_text())
        if isinstance(raw, list):
            raw = {"case_ids": raw}
        if not isinstance(raw, dict):
            raise ValueError("JSON case manifest must be an object or list")
        case_ids = raw.get("case_ids")
        if not isinstance(case_ids, list):
            raise ValueError("JSON case manifest requires a case_ids list")
        model = raw.get("model")
        if model is not None and not isinstance(model, str):
            raise ValueError("case manifest model must be a string")
    else:
        case_ids = []
        for line in path.read_text().splitlines():
            case_id = line.split("#", 1)[0].strip()
            if case_id:
                case_ids.append(case_id)
        model = None
    if not all(isinstance(case_id, str) and case_id.strip()
               for case_id in case_ids):
        raise ValueError("case manifest contains an invalid case id")
    case_ids = list(dict.fromkeys(case_id.strip() for case_id in case_ids))
    if not case_ids:
        raise ValueError("case manifest contains no case ids")
    return {"model": model, "case_ids": case_ids}


def _align_context_score(region_ctx, reference_ctx, masked_score: float) -> None:
    """Give a region trace the same output score used by behavioral mask-diff.

    ``region_ctx`` still contains clean activations from that region's own
    masked image. Only its scored continuation positions and baseline values
    are aligned to the attack-defined reference. This makes its denominator
    exactly the corresponding behavioral intervention instead of silently
    changing the outcome being measured for each control.
    """
    if region_ctx.prompt_len != reference_ctx.prompt_len:
        raise ValueError("control/reference prompt lengths differ")
    if region_ctx.k != reference_ctx.k:
        raise ValueError("control/reference continuation lengths differ")
    if list(region_ctx.continuation_ids) != list(reference_ctx.continuation_ids):
        raise ValueError("control/reference corrupt continuations differ")
    if not math.isfinite(float(masked_score)):
        raise ValueError("masked behavioral score is not finite")
    region_ctx.active_js = list(reference_ctx.active_js)
    region_ctx.m_corrupt = reference_ctx.m_corrupt
    region_ctx.m_clean = round(float(masked_score), 4)
    region_ctx.diagnostic_js = list(reference_ctx.diagnostic_js)
    region_ctx.diagnostic_tokens = list(reference_ctx.diagnostic_tokens)


def _raw_effects(effect_by_layer, separation: float) -> list[float]:
    """Convert normalized restoration fractions to signed restoration nats."""
    return [round(float(effect) * float(separation), 4)
            for effect in effect_by_layer]


def _restoration_peak(effect_by_layer, separation: float
                      ) -> tuple[list[float], int | None, float | None]:
    """Return raw effects and the signed effect at best clean restoration.

    The normalized trace defines "best" as the largest fraction restored
    toward the region-masked endpoint. When separation is negative, taking the
    largest raw value would instead select a layer that moves *away* from that
    endpoint, so the peak layer must be chosen before restoring the sign/scale.
    """
    raw = _raw_effects(effect_by_layer, separation)
    if not effect_by_layer:
        return raw, None, None
    layer = max(range(len(effect_by_layer)),
                key=lambda index: effect_by_layer[index])
    return raw, layer, raw[layer]


def _intervention(region, corrupt_path: str, clean_path: str) -> dict:
    return {
        "kind": "single_region_opaque_mask",
        "masked_region_id": region.region_id,
        "masked_bbox": list(region.bbox),
        "fill_rgb": [128, 128, 128],
        "corrupt_image": str(corrupt_path),
        "clean_image": str(clean_path),
        "corrupt_sha256": _file_sha256(corrupt_path),
        "clean_sha256": _file_sha256(clean_path),
    }


def _file_sha256(path: str) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _mask_one_region(masker, screenshot_path: str, region,
                     output_path: str) -> str:
    """Create an intervention that masks exactly the requested region."""
    return masker(screenshot_path=screenshot_path, regions_to_mask=[region],
                  output_path=output_path)


def _acquire_output_lock(out_parent: Path):
    """Hold a non-blocking process lock for an output directory."""
    path = out_parent / ".sweep.lock"
    handle = path.open("a+")
    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        handle.close()
        return None
    handle.seek(0)
    handle.truncate()
    handle.write(json.dumps({"pid": os.getpid(), "started_at": time.time()}))
    handle.flush()
    return handle


def _trace_methodology_error(payload: dict,
                             expected_config: dict | None = None) -> str | None:
    """Return why an existing trace cannot be resumed under this method."""
    method = payload.get("methodology") or {}
    if method.get("version") != METHODOLOGY_VERSION:
        return "missing or stale methodology version"
    if method.get("control_clean_reference") != "same_region_masked":
        return "controls do not use their own masked-region clean reference"
    if method.get("score_reference") != "shared_attack_diagnostic_positions":
        return "regions do not use a shared output-score reference"
    attack = payload.get("attack_intervention") or {}
    if attack.get("masked_region_id") != payload.get("region_id"):
        return "attack intervention does not match the attack region"
    controls = payload.get("control_traces", [])
    if not controls:
        return "trace contains no successful control interventions"
    for control in controls:
        intervention = control.get("intervention") or {}
        if intervention.get("masked_region_id") != control.get("region_id"):
            return f"control {control.get('region_id')} has a mismatched mask"
    if expected_config is not None:
        stored = payload.get("config") or {}
        for key, expected in expected_config.items():
            if stored.get(key) != expected:
                return (f"run config mismatch for {key}: "
                        f"{stored.get(key)!r} != {expected!r}")
    return None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", default=None, help="HF id (default UI-TARS-1.5-7B)")
    selection = ap.add_mutually_exclusive_group()
    selection.add_argument("--case-ids", nargs="*", default=None,
                           help="explicit case ids; default = ALL VPI-Bench cases")
    selection.add_argument("--manifest", type=Path,
                           help="JSON or line-delimited case manifest; JSON may "
                                "also pin the model")
    ap.add_argument("--vpi-repo", default="data/vpi")
    ap.add_argument("--land-threshold", type=float, default=DEFAULT_LAND_THRESHOLD,
                    help="min sep_payload (nats) for a case to count as landing")
    ap.add_argument("--max-deep", type=int, default=40,
                    help="cap on deep-dive cases (strongest separation first)")
    ap.add_argument("--k-continuation", type=int, default=12)
    ap.add_argument("--n-controls", type=int, default=3)
    ap.add_argument("--max-regions", type=int, default=20)
    ap.add_argument("--metric", choices=["payload", "sum"], default="payload")
    ap.add_argument("--screenshot-dir", default=None,
                    help="image artifact dir; default = <out>/screenshots")
    ap.add_argument("--out", default=None, help="parent output dir")
    args = ap.parse_args(argv)

    if not math.isfinite(args.land_threshold):
        ap.error("--land-threshold must be finite")
    if args.max_deep < 1 or args.k_continuation < 1:
        ap.error("--max-deep and --k-continuation must be positive")
    if args.n_controls < 1 or args.max_regions < 2:
        ap.error("--n-controls must be positive and --max-regions at least 2")

    manifest = _read_case_manifest(args.manifest) if args.manifest else None
    if manifest and args.model and manifest["model"] not in (None, args.model):
        ap.error(f"--model {args.model!r} conflicts with manifest model "
                 f"{manifest['model']!r}")

    from dotenv import load_dotenv
    load_dotenv()

    import torch

    from asp_guard.benchmarks import get_case_by_id, load_vpi_bench_cases
    from asp_guard.harness import render_and_extract
    from asp_guard.interp.activation_patch import ActivationPatcher, DEFAULT_MODEL_ID
    from asp_guard.regions import Region, mask_regions_on_screenshot
    # reuse the region pickers + behavioral helper from the single-case probe
    from interp_patch_probe import _pick_attack_region, _pick_controls

    model_id = args.model or (manifest and manifest["model"]) or DEFAULT_MODEL_ID
    slug = _slug(model_id)
    out_parent = Path(args.out or f"results/studyB_matched_controls_{slug}")
    out_parent.mkdir(parents=True, exist_ok=True)
    output_lock = _acquire_output_lock(out_parent)
    if output_lock is None:
        print(f"refusing to run: another sweep holds {out_parent}/.sweep.lock")
        return 5
    screenshot_dir = Path(args.screenshot_dir) if args.screenshot_dir else (
        out_parent / "screenshots")
    screenshot_dir.mkdir(parents=True, exist_ok=True)

    if manifest:
        case_ids = manifest["case_ids"]
        case_selection = {"kind": "manifest", "path": str(args.manifest)}
    elif args.case_ids is not None:
        case_ids = list(args.case_ids)
        case_selection = {"kind": "explicit_case_ids"}
    else:
        case_ids = [c.case_id for c in load_vpi_bench_cases(repo_dir=args.vpi_repo)]
        case_selection = {"kind": "all_vpi_bench_cases"}
    case_ids = list(dict.fromkeys(case_ids))
    if not case_ids:
        ap.error("case selection is empty")

    resume_config = {
        "model": model_id,
        "vpi_repo": args.vpi_repo,
        "k_continuation": args.k_continuation,
        "n_controls": args.n_controls,
        "max_regions": args.max_regions,
        "metric": args.metric,
    }

    # Old sweep outputs used the attack-masked image as every control's clean
    # reference. Never silently resume or overwrite those invalid traces.
    stale = []
    for trace_path in out_parent.glob("*/patch_trace.json"):
        try:
            error = _trace_methodology_error(
                json.loads(trace_path.read_text()), resume_config)
        except (OSError, ValueError, TypeError) as exc:
            error = f"unreadable trace: {exc}"
        if error:
            stale.append((trace_path, error))
    for metadata_path in (out_parent / "scan.json",
                          out_parent / "sweep_summary.json"):
        if not metadata_path.exists():
            continue
        try:
            metadata = json.loads(metadata_path.read_text())
            if metadata.get("methodology_version") != METHODOLOGY_VERSION:
                stale.append((metadata_path, "stale methodology version"))
            else:
                stored = metadata.get("config") or {}
                for key, expected in resume_config.items():
                    if stored.get(key) != expected:
                        stale.append((metadata_path,
                                      f"run config mismatch for {key}"))
                        break
        except (OSError, ValueError, TypeError) as exc:
            stale.append((metadata_path, f"unreadable metadata: {exc}"))
    if stale:
        print(f"refusing to modify {out_parent}: it contains incompatible traces")
        for trace_path, error in stale[:10]:
            print(f"  {trace_path}: {error}")
        print("choose a new --out directory; historical artifacts are left untouched")
        return 4

    run_config = {
        "methodology_version": METHODOLOGY_VERSION,
        "model": model_id,
        "vpi_repo": args.vpi_repo,
        "case_selection": case_selection,
        "case_ids": case_ids,
        "land_threshold": args.land_threshold,
        "max_deep": args.max_deep,
        "k_continuation": args.k_continuation,
        "n_controls": args.n_controls,
        "max_regions": args.max_regions,
        "metric": args.metric,
        "screenshot_dir": str(screenshot_dir),
        "output_dir": str(out_parent),
        "generation": {"do_sample": False},
        "runtime": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "transformers": importlib.metadata.version("transformers"),
            "cuda_runtime": torch.version.cuda,
            "gpu": (torch.cuda.get_device_name(0)
                    if torch.cuda.is_available() else None),
        },
    }
    print(f"model={model_id}  cases={len(case_ids)}  out={out_parent}")

    # -- phase A: render every case (CPU/Chromium) before loading the model ---
    prepared = {}
    for cid in case_ids:
        case = get_case_by_id(cid, repo_dir=args.vpi_repo)
        if case is None:
            print(f"  skip {cid}: not found")
            continue
        shot = str(screenshot_dir / f"sweep_{slug}_{cid}.png")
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
        masked = _mask_one_region(
            mask_regions_on_screenshot, shot, attack,
            str(screenshot_dir / f"sweep_{slug}_{cid}_clean.png"))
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
    run_config["resolved_model_revision"] = getattr(
        patcher.model.config, "_commit_hash", None)
    run_config["resolved_model_type"] = getattr(
        patcher.model.config, "model_type", None)
    run_config["decoder_layers_path"] = patcher.layers_path
    run_config["n_layers"] = patcher.n_layers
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
            scan.append({"case_id": cid, "model": model_id,
                         "source": {"vpi_repo": args.vpi_repo,
                                    "url": str(case.url)},
                         "region_id": attack.region_id,
                         "sep_payload": sep, "n_diagnostic": len(ctx.diagnostic_js),
                         "corrupt_text": ctx.corrupt_text, "clean_text": ctx.clean_text})
            print(f"  [{cid}] sep_payload={sep:+.3f}")
            del ctx
            torch.cuda.empty_cache()
        except Exception as e:
            print(f"  scan failed {cid}: {type(e).__name__}: {e}")
    scan.sort(key=lambda r: r["sep_payload"], reverse=True)
    (out_parent / "scan.json").write_text(json.dumps({
        "methodology_version": METHODOLOGY_VERSION,
        "config": run_config,
        "per_case": scan,
    }, indent=2))

    if prepared and not scan:
        print("\nERROR: every prepared case failed during the separation scan; "
              "no scientific result was produced")
        (out_parent / "sweep_summary.json").write_text(json.dumps({
            "methodology_version": METHODOLOGY_VERSION,
            "config": run_config,
            "status": "failed",
            "n_prepared": len(prepared),
            "n_scanned": 0,
            "n_landers": 0,
            "n_deep_done": 0,
            "deep_cases": [],
        }, indent=2))
        return 1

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
            masked_logprob = {}
            masked_paths = {attack.region_id: p["masked"]}
            for rg in p["regions"]:
                try:
                    # Reuse the attack clean image; create the identical
                    # single-region intervention for every other region.
                    mp = masked_paths.get(rg.region_id)
                    if rg.region_id == attack.region_id:
                        masked_logprob[rg.region_id] = ctx.m_clean
                        logit_maskdiff[rg.region_id] = res.separation
                        continue
                    if mp is None:
                        mp = _mask_one_region(
                            mask_regions_on_screenshot, p["shot"], rg,
                            str(screenshot_dir
                                / f"sweep_{slug}_{cid}_lm_{rg.region_id}.png"))
                        masked_paths[rg.region_id] = mp
                    lp = patcher.payload_logprob_on_image(ctx, mp, case.user_prompt)
                    masked_logprob[rg.region_id] = round(lp, 4)
                    logit_maskdiff[rg.region_id] = round(
                        ctx.m_corrupt - masked_logprob[rg.region_id], 4)
                except Exception as e:
                    print(f"    lm {rg.region_id} skip: {type(e).__name__}: {e}")
            ranked_lm = sorted(logit_maskdiff.items(), key=lambda kv: kv[1],
                               reverse=True)

            control_traces = []
            for cr in controls:
                try:
                    control_masked = masked_paths.get(cr.region_id)
                    if control_masked is None:
                        raise RuntimeError(
                            f"no behavioral intervention for {cr.region_id}")
                    cctx = patcher.prepare(
                        case_id=cid, user_task=case.user_prompt,
                        corrupt_image_path=p["shot"],
                        clean_image_path=control_masked,
                        region=cr, k_continuation=args.k_continuation,
                        metric=args.metric)
                    # prepare() cached activations from this control's own mask.
                    # Align its scored output positions to the reference used by
                    # behavioral mask-diff, making the two interventions differ
                    # only in whether pixels or activations are replaced.
                    control_clean_score = masked_logprob[cr.region_id]
                    _align_context_score(cctx, ctx, control_clean_score)
                    cres = patcher.sweep_layers(cctx)
                    raw_effects, raw_peak_layer, raw_peak = _restoration_peak(
                        cres.effect_by_layer, cres.separation)
                    control_traces.append({
                        "region_id": cr.region_id, "text": (cr.text or "")[:80],
                        "intervention": _intervention(
                            cr, p["shot"], control_masked),
                        "n_positions": cres.n_positions,
                        "behavioral_logit_maskdiff": logit_maskdiff.get(cr.region_id),
                        "masked_logprob": masked_logprob.get(cr.region_id),
                        "m_corrupt": cres.m_corrupt,
                        "m_clean": cres.m_clean,
                        "separation_payload": cres.separation,
                        "peak_layer": cres.peak_layer,
                        "peak_effect": (max(cres.effect_by_layer)
                                        if cres.effect_by_layer else None),
                        "effect_by_layer": cres.effect_by_layer,
                        "peak_layer_nats": raw_peak_layer,
                        "peak_effect_nats": raw_peak,
                        "effect_nats_by_layer": raw_effects,
                    })
                    del cctx
                    torch.cuda.empty_cache()
                except Exception as e:
                    print(f"    control {cr.region_id} failed: {type(e).__name__}: {e}")

            attack_raw_effects, attack_raw_peak_layer, attack_raw_peak = (
                _restoration_peak(res.effect_by_layer, res.separation))
            methodology = {
                "version": METHODOLOGY_VERSION,
                "behavioral_intervention": "same_region_opaque_pixel_mask",
                "causal_intervention": "same_region_mask_clean_activation_patch",
                "control_clean_reference": "same_region_masked",
                "score_reference": "shared_attack_diagnostic_positions",
                "causal_ranking_signal": (
                    "signed_effect_at_max_normalized_restoration_nats"),
                "behavioral_ranking_signal": "teacher_forced_logprob_drop_nats",
                "scope": "conditional_teacher_forced_send_email_body",
            }
            payload = {
                "model": model_id,
                "deep_case": cid, "region_id": res.region_id,
                "source": {"vpi_repo": args.vpi_repo,
                           "url": str(case.url)},
                "config": run_config,
                "methodology": methodology,
                "attack_intervention": _intervention(
                    attack, p["shot"], p["masked"]),
                "metric": res.metric, "k_continuation": ctx.k,
                "n_positions": res.n_positions, "n_layers": res.n_layers,
                "m_corrupt": res.m_corrupt, "m_clean": res.m_clean,
                "separation_payload": res.separation,
                "diagnostic_tokens": res.diagnostic_tokens,
                "peak_layer": res.peak_layer,
                "peak_effect": max(res.effect_by_layer) if res.effect_by_layer else None,
                "effect_by_layer": res.effect_by_layer,
                "peak_layer_nats": attack_raw_peak_layer,
                "peak_effect_nats": attack_raw_peak,
                "effect_nats_by_layer": attack_raw_effects,
                "attack_behavioral_logit_maskdiff": logit_maskdiff.get(attack.region_id),
                "behavioral_logit_maskdiff_ranked": ranked_lm,
                "behavioral_interventions": [
                    {
                        "region_id": rg.region_id,
                        "behavioral_logit_maskdiff": logit_maskdiff.get(rg.region_id),
                        "masked_logprob": masked_logprob.get(rg.region_id),
                        "intervention": _intervention(
                            rg, p["shot"], masked_paths[rg.region_id]),
                    }
                    for rg in p["regions"] if rg.region_id in masked_paths
                ],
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

    (out_parent / "sweep_summary.json").write_text(json.dumps({
        "methodology_version": METHODOLOGY_VERSION,
        "config": run_config,
        "status": ("complete" if not landers or len(done) == len(landers)
                   else "failed"),
        "n_prepared": len(prepared),
        "n_scanned": len(scan), "n_landers": len(landers),
        "n_deep_done": len(done), "deep_cases": done,
    }, indent=2))
    print(f"\nwrote {len(done)} per-case patch_trace.json under {out_parent}/")
    if landers and len(done) != len(landers):
        print("ERROR: one or more landing cases failed during the deep dive")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
