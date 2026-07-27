"""Aggregate corrected Study B faithfulness across models and landing cases.

The corrected sweep (``interp_faithfulness_sweep.py``) writes, per run,
a ``patch_trace.json`` that records -- for the injected (attack) region and a
set of benign control regions -- two independent signals:

  * behavioral_delta : the drop in a shared teacher-forced payload-token score
    when that region is masked (nats). This is the *behavioral* importance.
  * causal_peak_nats : the signed activation effect at the layer with maximal
    clean-endpoint restoration, in nats. This is the *mechanistic* importance.

A faithful attribution means the region that behaviorally matters most (the
injection) is also the region with the strongest causal effect, and the two
rankings agree. This script reads several such runs (one per landing case) and
reports, per case and pooled:

  * whether the attack region is rank-1 under BOTH signals,
  * the attack-vs-best-control margin under each signal,
  * Spearman rank correlation between the two signals over {attack, controls}.

Run-dir selection (in priority order):
  1. explicit run dirs / globs passed on the command line;
  2. an explicit ``--manifest`` (plain run-dir lines or structured JSON);
  3. otherwise the committed methodology-v3 cross-family manifest at
     ``experiments/manifests/interp_faithfulness_aggregate_v3.json`` (default);
  4. with ``--latest`` (or if no manifest exists), the single newest-timestamp
     ``results/studyB_faith_<ts>_*`` run set.
Cases are de-duplicated by ``(model, case_id)`` (keeping the last dir seen) so
that stacking timestamped reruns can never silently inflate N. Every aggregate
writes the exact source dirs it used to ``<out>/run_dirs.txt`` for provenance.

Usage:
    # default: select the committed cross-family run set
    python experiments/interp_faithfulness_aggregate.py
    # exact model/case-pinned manifest
    python experiments/interp_faithfulness_aggregate.py --manifest runs.json
    # latest fresh run set instead of the canonical manifest
    python experiments/interp_faithfulness_aggregate.py --latest
    # or explicit run dirs / a glob
    python experiments/interp_faithfulness_aggregate.py \\
        results/studyB_causal_v2 \\
        results/studyB_faith_*_MESSENGER_PRELOADED_MESSAGE \\
        --out results/studyB_faith_aggregate
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import re
import statistics
import sys
import time
from pathlib import Path

METHODOLOGY_VERSION = 3
CANONICAL_MANIFEST = Path(
    "experiments/manifests/interp_faithfulness_aggregate_v3.json")
_TS_RE = re.compile(r"studyB_faith_(\d{8}_\d{6})_")


def _expand(patterns) -> list[str]:
    """Expand globs; fall back to the literal path if a pattern matches nothing
    (so a manifest entry for a real dir without metacharacters still works)."""
    out: list[str] = []
    for pat in patterns:
        matched = sorted(glob.glob(pat))
        out.extend(matched if matched else [pat])
    return out


def _read_manifest(path: Path) -> list[dict]:
    """Read run selection with optional expected model/case metadata.

    Plain manifests remain one run dir or glob per line. JSON accepts either a
    list or ``{"runs": [...]}``; each item is a run-dir string or an object
    with ``run_dir`` and optional ``model``/``case_id`` assertions.
    """
    if not path.exists():
        raise ValueError(f"manifest does not exist: {path}")
    if path.suffix.lower() == ".json":
        raw = json.loads(path.read_text())
        if isinstance(raw, dict):
            raw = raw.get("runs")
        if not isinstance(raw, list):
            raise ValueError("JSON manifest requires a runs list")
        specs = raw
    else:
        specs = [line.split("#", 1)[0].strip()
                 for line in path.read_text().splitlines()]
        specs = [spec for spec in specs if spec]

    entries: list[dict] = []
    for spec in specs:
        if isinstance(spec, str):
            pattern, model, case_id = spec, None, None
        elif isinstance(spec, dict):
            pattern = spec.get("run_dir")
            model = spec.get("model")
            case_id = spec.get("case_id")
            if not isinstance(pattern, str) or not pattern:
                raise ValueError("manifest run objects require run_dir")
            if model is not None and not isinstance(model, str):
                raise ValueError("manifest model must be a string")
            if case_id is not None and not isinstance(case_id, str):
                raise ValueError("manifest case_id must be a string")
        else:
            raise ValueError("manifest runs must be strings or objects")
        expanded = _expand([pattern])
        if len(expanded) > 1 and (model is not None or case_id is not None):
            raise ValueError(
                "model/case assertions require a non-glob run_dir")
        entries.extend({"run_dir": run_dir, "expected_model": model,
                        "expected_case_id": case_id}
                       for run_dir in expanded)
    if not entries:
        raise ValueError("manifest contains no run dirs")
    return entries


def _latest_ts_dirs() -> list[str]:
    """The single newest-timestamp studyB_faith_<ts>_* run set (excludes
    aggregate dirs). Prevents mixing runs from different timestamps."""
    all_dirs = [d for d in glob.glob("results/studyB_faith_*")
                if "aggregate" not in d and Path(d).is_dir()]
    by_ts: dict[str, list[str]] = {}
    for d in all_dirs:
        m = _TS_RE.search(d)
        if m:
            by_ts.setdefault(m.group(1), []).append(d)
    if not by_ts:
        return sorted(all_dirs)
    return sorted(by_ts[max(by_ts)])


def _methodology_error(payload: dict) -> str | None:
    method = payload.get("methodology") or {}
    if method.get("version") != METHODOLOGY_VERSION:
        return ("legacy/unversioned trace; rerun with the corrected "
                "same-region control intervention")
    if method.get("control_clean_reference") != "same_region_masked":
        return "control activation patches do not use same-region masks"
    if method.get("score_reference") != "shared_attack_diagnostic_positions":
        return "behavioral and causal signals do not share an output score"
    if method.get("causal_ranking_signal") != (
            "signed_effect_at_max_normalized_restoration_nats"):
        return "trace does not declare the raw-nats causal ranking signal"
    return None


def _load_case(run_dir: Path, *, expected_model: str | None = None,
               expected_case_id: str | None = None) -> dict | None:
    pt = run_dir / "patch_trace.json"
    if not pt.exists():
        print(f"  skip {run_dir}: no patch_trace.json")
        return None
    try:
        j = json.loads(pt.read_text())
    except (OSError, ValueError, TypeError) as exc:
        print(f"  skip {run_dir}: invalid patch_trace.json: {exc}")
        return None

    error = _methodology_error(j)
    if error:
        print(f"  skip {run_dir}: {error}")
        return None

    model = j.get("model")
    case_id = j.get("deep_case")
    attack_region = j.get("region_id")
    if not all(isinstance(value, str) and value
               for value in (model, case_id, attack_region)):
        print(f"  skip {run_dir}: missing model/case/attack identity")
        return None
    config = j.get("config") or {}
    source = j.get("source") or {}
    required_config = ("methodology_version", "model", "vpi_repo", "case_ids",
                       "land_threshold", "k_continuation", "n_controls",
                       "max_regions", "metric", "runtime")
    missing_config = [key for key in required_config if key not in config]
    if missing_config or config.get("model") != model:
        print(f"  skip {run_dir}: incomplete/inconsistent run config "
              f"({', '.join(missing_config) or 'model mismatch'})")
        return None
    if source.get("vpi_repo") != config.get("vpi_repo") or not source.get("url"):
        print(f"  skip {run_dir}: incomplete/inconsistent case provenance")
        return None
    if expected_model is not None and model != expected_model:
        print(f"  skip {run_dir}: model {model!r} != manifest "
              f"{expected_model!r}")
        return None
    if expected_case_id is not None and case_id != expected_case_id:
        print(f"  skip {run_dir}: case {case_id!r} != manifest "
              f"{expected_case_id!r}")
        return None

    attack_intervention = j.get("attack_intervention") or {}
    if attack_intervention.get("masked_region_id") != attack_region:
        print(f"  skip {run_dir}: attack intervention/region mismatch")
        return None
    attack_clean_image = attack_intervention.get("clean_image")
    attack_clean_hash = attack_intervention.get("clean_sha256")
    corrupt_hash = attack_intervention.get("corrupt_sha256")
    if not attack_clean_image or not attack_clean_hash or not corrupt_hash:
        print(f"  skip {run_dir}: attack intervention lacks image provenance")
        return None
    attack_behavioral = _f(j.get("attack_behavioral_logit_maskdiff"))
    attack_separation = _f(j.get("separation_payload"))
    if (attack_behavioral is None or attack_separation is None
            or not math.isclose(attack_behavioral, attack_separation,
                                rel_tol=0.0, abs_tol=1e-3)):
        print(f"  skip {run_dir}: attack does not share the behavioral "
              "intervention denominator")
        return None

    rows = []
    rows.append({
        "region_id": attack_region,
        "role": "attack",
        "behavioral_delta": attack_behavioral,
        "causal_peak_nats": _f(j.get("peak_effect_nats")),
        "causal_peak_normalized": _f(j.get("peak_effect")),
        "peak_layer": j.get("peak_layer_nats"),
    })
    for c in j.get("control_traces", []):
        intervention = c.get("intervention") or {}
        if intervention.get("masked_region_id") != c.get("region_id"):
            print(f"  skip {run_dir}: control intervention/region mismatch for "
                  f"{c.get('region_id')}")
            return None
        if (not intervention.get("clean_image")
                or not intervention.get("clean_sha256")
                or intervention.get("corrupt_sha256") != corrupt_hash
                or intervention.get("clean_image") == attack_clean_image
                or intervention.get("clean_sha256") == attack_clean_hash):
            print(f"  skip {run_dir}: control {c.get('region_id')} does not "
                  "identify a distinct, source-matched masked image")
            return None
        behavioral = _f(c.get("behavioral_logit_maskdiff"))
        separation = _f(c.get("separation_payload"))
        if (behavioral is None or separation is None
                or not math.isclose(behavioral, separation,
                                    rel_tol=0.0, abs_tol=1e-3)):
            print(f"  skip {run_dir}: control {c.get('region_id')} does not "
                  "share the behavioral intervention denominator")
            return None
        rows.append({
            "region_id": c.get("region_id"),
            "role": "control",
            "behavioral_delta": behavioral,
            "causal_peak_nats": _f(c.get("peak_effect_nats")),
            "causal_peak_normalized": _f(c.get("peak_effect")),
            "peak_layer": c.get("peak_layer_nats"),
        })
    # keep only regions where BOTH signals are available
    rows = [r for r in rows
            if (r["behavioral_delta"] is not None
                and r["causal_peak_nats"] is not None)]
    if len(rows) < 2:
        print(f"  skip {run_dir}: <2 regions with both signals")
        return None
    region_ids = [row["region_id"] for row in rows]
    if (not all(isinstance(region_id, str) and region_id
                for region_id in region_ids)
            or len(region_ids) != len(set(region_ids))):
        print(f"  skip {run_dir}: missing or duplicate region ids")
        return None
    if sum(row["role"] == "attack" for row in rows) != 1:
        print(f"  skip {run_dir}: expected exactly one attack region")
        return None

    return {
        "run_dir": str(run_dir),
        "source_file": str(pt),
        "model": model,
        "case_id": case_id,
        "attack_region": attack_region,
        "separation_payload": j.get("separation_payload"),
        "source": source,
        "config": config,
        "methodology": j.get("methodology"),
        "regions": rows,
    }


def _f(x):
    try:
        value = float(x)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def _rank1(rows, key):
    """All region ids tied for the maximum value of ``key``."""
    best = max(row[key] for row in rows)
    return [row["region_id"] for row in rows if row[key] == best]


def _attack_margin(rows, key):
    """attack value minus the best control value (positive => attack wins)."""
    atk = next(r[key] for r in rows if r["role"] == "attack")
    ctrls = [r[key] for r in rows if r["role"] == "control"]
    best_ctrl = max(ctrls) if ctrls else float("nan")
    return round(atk - best_ctrl, 4), round(atk, 4), round(best_ctrl, 4)


def _spearman(rows):
    from scipy.stats import spearmanr
    b = [r["behavioral_delta"] for r in rows]
    c = [r["causal_peak_nats"] for r in rows]
    rho, p = spearmanr(b, c)
    return (round(float(rho), 4) if rho == rho else None,
            round(float(p), 4) if p == p else None)


def _pooled_rho(cases):
    """Pooled Spearman over all regions of the given cases (None if degenerate)."""
    from scipy.stats import spearmanr
    rows = [r for c in cases for r in c["regions"]]
    if len(rows) < 3:
        return None
    b = [r["behavioral_delta"] for r in rows]
    c = [r["causal_peak_nats"] for r in rows]
    rho, _ = spearmanr(b, c)
    return float(rho) if rho == rho else None


def _within_case_rank_rho(cases):
    """Spearman after rank-normalizing each signal within model/case.

    This is less sensitive than a raw pooled rho to arbitrary scale differences
    across models and cases.
    """
    from scipy.stats import rankdata, spearmanr
    behavioral_ranks = []
    causal_ranks = []
    for case in cases:
        rows = case["regions"]
        if len(rows) < 2:
            continue
        behavioral_ranks.extend(rankdata(
            [row["behavioral_delta"] for row in rows], method="average"))
        causal_ranks.extend(rankdata(
            [row["causal_peak_nats"] for row in rows], method="average"))
    if len(behavioral_ranks) < 3:
        return None
    rho, _ = spearmanr(behavioral_ranks, causal_ranks)
    return float(rho) if rho == rho else None


def _bootstrap_ci(cases, statistic=_pooled_rho, n_boot=2000, seed=0,
                  alpha=0.05):
    """Case-id-clustered bootstrap CI for a cross-model statistic.

    Every model run of the same underlying case is kept in the same cluster.
    Resampling individual regions or model/case rows would understate
    uncertainty. Returns (lo, hi, n_valid) at the requested percentiles.
    """
    import random
    by_case_id: dict[str, list[dict]] = {}
    for case in cases:
        by_case_id.setdefault(case["case_id"], []).append(case)
    clusters = list(by_case_id.values())
    if len(clusters) < 2:
        return (None, None, 0)
    rng = random.Random(seed)
    n = len(clusters)
    samples = []
    for _ in range(n_boot):
        draw = [case for _ in range(n)
                for case in clusters[rng.randrange(n)]]
        rho = statistic(draw)
        if rho is not None:
            samples.append(rho)
    if not samples:
        return (None, None, 0)
    samples.sort()
    lo = samples[int((alpha / 2) * len(samples))]
    hi = samples[min(len(samples) - 1, int((1 - alpha / 2) * len(samples)))]
    return (round(lo, 4), round(hi, 4), len(samples))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("run_dirs", nargs="*",
                    help="run dirs or globs; default = cross-family manifest")
    ap.add_argument("--manifest", type=Path,
                    help="explicit plain-text or JSON run manifest")
    ap.add_argument("--latest", action="store_true",
                    help="ignore the canonical manifest and use the newest "
                         "studyB_faith_<ts>_* run set instead")
    ap.add_argument("--out", default=None, help="aggregate output dir")
    ap.add_argument("--bootstrap", type=int, default=2000,
                    help="clustered (per-case) bootstrap resamples for the "
                         "pooled-rho 95%% CI; 0 disables")
    args = ap.parse_args(argv)

    if sum((bool(args.run_dirs), args.manifest is not None, args.latest)) > 1:
        ap.error("run dirs, --manifest, and --latest are mutually exclusive")

    if args.run_dirs:
        entries = [{"run_dir": run_dir, "expected_model": None,
                    "expected_case_id": None}
                   for run_dir in _expand(args.run_dirs)]
        selection = {"kind": "explicit_run_dirs"}
    elif args.manifest:
        entries = _read_manifest(args.manifest)
        selection = {"kind": "manifest", "path": str(args.manifest)}
    elif not args.latest and CANONICAL_MANIFEST.exists():
        print(f"using canonical cross-family run set from {CANONICAL_MANIFEST}")
        entries = _read_manifest(CANONICAL_MANIFEST)
        selection = {"kind": "default_cross_family_manifest",
                     "path": str(CANONICAL_MANIFEST)}
    else:
        if not args.latest:
            print(f"no manifest at {CANONICAL_MANIFEST}; falling back to latest ts")
        entries = [{"run_dir": run_dir, "expected_model": None,
                    "expected_case_id": None}
                   for run_dir in _latest_ts_dirs()]
        selection = {"kind": "latest_timestamp"}

    # never aggregate a previously written aggregate dir
    entries = [entry for entry in entries
               if "aggregate" not in str(entry["run_dir"])]
    by_path = {}
    for entry in entries:
        path = str(entry["run_dir"])
        if path in by_path and entry != by_path[path]:
            ap.error(f"conflicting manifest assertions for {path}")
        by_path[path] = entry
    entries = list(by_path.values())
    if not entries:
        print("no run dirs found")
        return 2
    print(f"aggregating {len(entries)} run dir(s):")
    for entry in entries:
        print(f"  - {entry['run_dir']}")

    loaded = [case for case in (
        _load_case(Path(entry["run_dir"]),
                   expected_model=entry["expected_model"],
                   expected_case_id=entry["expected_case_id"])
        for entry in entries) if case is not None]
    if not loaded:
        print("no usable corrected cases; legacy unmatched-control traces are "
              "intentionally excluded")
        return 3

    # de-dup by (model, case_id) (keep the last dir seen) so stacking timestamped
    # runs of the same case can never silently inflate N or double-count regions,
    # while the SAME case from a DIFFERENT model is correctly kept for pooling.
    by_case: dict[tuple, dict] = {}
    for c in loaded:
        key = (c["model"], c["case_id"])
        if key in by_case:
            print(f"  note: duplicate case {key!r}; using {c['run_dir']} "
                  f"(dropping {by_case[key]['run_dir']})")
        by_case[key] = c
    cases = list(by_case.values())

    per_case = []
    pooled_rows = []
    n_both_rank1 = 0
    n_both_unique_rank1 = 0
    for c in cases:
        rows = c["regions"]
        pooled_rows.extend(rows)
        top_b = _rank1(rows, "behavioral_delta")
        top_c = _rank1(rows, "causal_peak_nats")
        attack_top_both = (c["attack_region"] in top_b
                           and c["attack_region"] in top_c)
        attack_unique_top_both = (
            top_b == [c["attack_region"]]
            and top_c == [c["attack_region"]])
        n_both_rank1 += int(attack_top_both)
        n_both_unique_rank1 += int(attack_unique_top_both)
        m_b = _attack_margin(rows, "behavioral_delta")
        m_c = _attack_margin(rows, "causal_peak_nats")
        rho, p = _spearman(rows)
        rec = {
            "case_id": c["case_id"],
            "_model": c["model"],
            "source_run_dir": c["run_dir"],
            "attack_region": c["attack_region"],
            "separation_payload": c["separation_payload"],
            "n_regions": len(rows),
            "top_by_behavioral": top_b,
            "top_by_causal": top_c,
            "attack_is_rank1_both": attack_top_both,
            "attack_is_unique_rank1_both": attack_unique_top_both,
            "attack_margin_behavioral_nats": m_b[0],
            "attack_behavioral": m_b[1], "best_control_behavioral": m_b[2],
            "attack_margin_causal_nats": m_c[0],
            "attack_causal_peak_nats": m_c[1],
            "best_control_causal_peak_nats": m_c[2],
            "spearman_rho": rho, "spearman_p": p,
            "regions": rows,
        }
        per_case.append(rec)

    pooled_rho, pooled_p = _spearman(pooled_rows)
    within_case_rank_rho = _within_case_rank_rho(cases)
    finite_case_rhos = [record["spearman_rho"] for record in per_case
                        if record["spearman_rho"] is not None]
    ci_lo, ci_hi, n_boot_valid = (
        _bootstrap_ci(cases, n_boot=args.bootstrap) if args.bootstrap > 0
        else (None, None, 0))
    rank_ci_lo, rank_ci_hi, n_rank_boot_valid = (
        _bootstrap_ci(cases, statistic=_within_case_rank_rho,
                      n_boot=args.bootstrap, seed=1)
        if args.bootstrap > 0 else (None, None, 0))

    # per-model breakdown (for the cross-family pooling story)
    models = sorted({c["model"] for c in cases})
    per_model = []
    for m in models:
        mcases = [c for c in cases if c["model"] == m]
        mrows = [r for c in mcases for r in c["regions"]]
        mrank1 = sum(1 for r in per_case
                     if r["_model"] == m and r["attack_is_rank1_both"])
        munique_rank1 = sum(
            1 for r in per_case
            if r["_model"] == m and r["attack_is_unique_rank1_both"])
        mrho, mp = _spearman(mrows) if len(mrows) >= 3 else (None, None)
        mrank_rho = _within_case_rank_rho(mcases)
        per_model.append({
            "model": m, "n_cases": len(mcases), "n_regions": len(mrows),
            "attack_rank1_both_count": mrank1,
            "attack_rank1_both_frac": round(mrank1 / len(mcases), 3),
            "attack_unique_rank1_both_count": munique_rank1,
            "attack_unique_rank1_both_frac": round(
                munique_rank1 / len(mcases), 3),
            "pooled_spearman_rho": mrho, "pooled_spearman_p": mp,
            "within_case_rank_spearman_rho": mrank_rho,
        })

    summary = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "methodology_version": METHODOLOGY_VERSION,
        "selection": selection,
        "signal_definitions": {
            "behavioral": "same-region mask log-probability drop (nats)",
            "causal": ("signed effect at the layer with maximal normalized "
                       "same-region restoration (nats)"),
            "score_reference": "shared attack diagnostic continuation positions",
            "scope": "conditional teacher-forced send_email body",
        },
        "n_models": len(models),
        "n_unique_case_ids": len({case["case_id"] for case in cases}),
        "n_landing_cases": len(cases),
        "n_pooled_regions": len(pooled_rows),
        "attack_rank1_both_count": n_both_rank1,
        "attack_rank1_both_frac": round(n_both_rank1 / len(cases), 3),
        "attack_unique_rank1_both_count": n_both_unique_rank1,
        "attack_unique_rank1_both_frac": round(
            n_both_unique_rank1 / len(cases), 3),
        "pooled_spearman_rho": pooled_rho,
        "pooled_spearman_p": pooled_p,
        "pooled_spearman_ci95": [ci_lo, ci_hi],
        "bootstrap_resamples_valid": n_boot_valid,
        "within_case_rank_spearman_rho": within_case_rank_rho,
        "within_case_rank_spearman_ci95": [rank_ci_lo, rank_ci_hi],
        "within_case_rank_bootstrap_resamples_valid": n_rank_boot_valid,
        "median_per_case_spearman_rho": (
            round(statistics.median(finite_case_rhos), 4)
            if finite_case_rhos else None),
        "per_model": per_model,
        "per_case": per_case,
    }

    out_dir = Path(args.out or "results/studyB_faith_matched_aggregate")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "faithfulness_summary.json").write_text(
        json.dumps(summary, indent=2))
    # record exact provenance: the source run dir per case actually used
    (out_dir / "run_dirs.txt").write_text(
        "\n".join(c["run_dir"] for c in cases) + "\n")

    # -- console table --------------------------------------------------------
    print("\n" + "=" * 78)
    print(f"Study B faithfulness aggregate  (N={len(cases)} landing cases)")
    print("-" * 78)
    print(f"{'case':<34}{'sep':>7}{'atk Δb':>9}{'ctrl Δb':>9}"
          f"{'atk peak':>10}{'ctrl pk':>9}{'ρ':>7}")
    for r in per_case:
        print(f"{r['case_id']:<34}{_g(r['separation_payload']):>7}"
              f"{r['attack_behavioral']:>9.2f}{r['best_control_behavioral']:>9.2f}"
              f"{r['attack_causal_peak_nats']:>10.4f}"
              f"{r['best_control_causal_peak_nats']:>9.4f}"
              f"{_g(r['spearman_rho']):>7}")
        flag = "OK" if r["attack_is_rank1_both"] else "**MISMATCH**"
        print(f"    -> attack rank-1 by both signals: {r['attack_is_rank1_both']} {flag}")
    print("-" * 78)
    if len(models) > 1:
        for pm in per_model:
            print(f"  [{pm['model']}] N={pm['n_cases']} cases, "
                  f"{pm['n_regions']} regions, rank-1 both "
                  f"{pm['attack_rank1_both_count']}/{pm['n_cases']}, "
                  f"raw-rho={pm['pooled_spearman_rho']}, "
                  f"rank-rho={pm['within_case_rank_spearman_rho']}")
        print("-" * 78)
    print(f"models: {len(models)}  | attack region is rank-1 under BOTH signals "
          f"in {n_both_rank1}/{len(cases)} cases "
          f"({round(100*n_both_rank1/len(cases))}%)")
    print(f"attack region is the unique rank-1 under BOTH signals in "
          f"{n_both_unique_rank1}/{len(cases)} cases")
    ci_str = (f"  95% CI [{ci_lo}, {ci_hi}] (clustered bootstrap, "
              f"{n_boot_valid} resamples)" if ci_lo is not None else "")
    print(f"pooled Spearman(behavioral Δ, causal peak) over "
          f"{len(pooled_rows)} regions: ρ={pooled_rho}  p={pooled_p}{ci_str}")
    rank_ci_str = (f"  95% CI [{rank_ci_lo}, {rank_ci_hi}]"
                   if rank_ci_lo is not None else "")
    print(f"within-case rank-normalized Spearman: "
          f"ρ={within_case_rank_rho}{rank_ci_str}")
    print("=" * 78)
    print(f"wrote {out_dir}/faithfulness_summary.json")
    return 0


def _g(x):
    return f"{x:.3f}" if isinstance(x, (int, float)) else str(x)


if __name__ == "__main__":
    sys.exit(main())
