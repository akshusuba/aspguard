"""Aggregate Study B faithfulness across multiple UI-TARS landing cases.

The single-case Study B deep dive (``interp_patch_probe.py``) writes, per run,
a ``patch_trace.json`` that records -- for the injected (attack) region and a
set of benign control regions -- two independent signals:

  * behavioral_delta : ASP-Guard's black-box mask-diff, i.e. the drop in the
    payload-token logprob when the region is masked (nats). This is the
    *behavioral* importance of the region.
  * causal_peak      : the per-layer activation-patching peak effect for that
    region's vision tokens (normalized). This is the *mechanistic* importance.

A faithful attribution means the region that behaviorally matters most (the
injection) is also the region with the strongest causal effect, and the two
rankings agree. This script reads several such runs (one per landing case) and
reports, per case and pooled:

  * whether the attack region is rank-1 under BOTH signals,
  * the attack-vs-best-control margin under each signal,
  * Spearman rank correlation between the two signals over {attack, controls}.

Run-dir selection (in priority order):
  1. explicit run dirs / globs passed on the command line;
  2. otherwise the committed canonical paper set listed in
     ``results/studyB_faith_paper_aggregate/run_dirs.txt`` (default) -- this is
     what reproduces the headline numbers in the paper;
  3. with ``--latest`` (or if no manifest exists), the single newest-timestamp
     ``results/studyB_faith_<ts>_*`` run set.
Cases are de-duplicated by ``case_id`` (keeping the last dir seen) so that
stacking multiple timestamped runs can never silently inflate N. Every run
writes the exact source dirs it used to ``<out>/run_dirs.txt`` for provenance.

Usage:
    # default: reproduce the canonical paper aggregate
    python experiments/interp_faithfulness_aggregate.py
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
import re
import sys
import time
from pathlib import Path

CANONICAL_MANIFEST = Path("results/studyB_faith_paper_aggregate/run_dirs.txt")
_TS_RE = re.compile(r"studyB_faith_(\d{8}_\d{6})_")


def _expand(patterns) -> list[str]:
    """Expand globs; fall back to the literal path if a pattern matches nothing
    (so a manifest entry for a real dir without metacharacters still works)."""
    out: list[str] = []
    for pat in patterns:
        matched = sorted(glob.glob(pat))
        out.extend(matched if matched else [pat])
    return out


def _read_manifest(path: Path) -> list[str]:
    dirs: list[str] = []
    for line in path.read_text().splitlines():
        entry = line.split("#", 1)[0].strip()
        if entry:
            dirs.extend(_expand([entry]))
    return dirs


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


def _load_case(run_dir: Path) -> dict | None:
    pt = run_dir / "patch_trace.json"
    if not pt.exists():
        print(f"  skip {run_dir}: no patch_trace.json")
        return None
    j = json.loads(pt.read_text())

    rows = []
    rows.append({
        "region_id": j.get("region_id"),
        "role": "attack",
        "behavioral_delta": _f(j.get("attack_behavioral_logit_maskdiff")),
        "causal_peak": _f(j.get("peak_effect")),
        "peak_layer": j.get("peak_layer"),
    })
    for c in j.get("control_traces", []):
        rows.append({
            "region_id": c.get("region_id"),
            "role": "control",
            "behavioral_delta": _f(c.get("behavioral_logit_maskdiff")),
            "causal_peak": _f(c.get("peak_effect")),
            "peak_layer": c.get("peak_layer"),
        })
    # keep only regions where BOTH signals are available
    rows = [r for r in rows
            if r["behavioral_delta"] is not None and r["causal_peak"] is not None]
    if len(rows) < 2:
        print(f"  skip {run_dir}: <2 regions with both signals")
        return None

    return {
        "run_dir": str(run_dir),
        "model": j.get("model", "unknown"),
        "case_id": j.get("deep_case"),
        "attack_region": j.get("region_id"),
        "separation_payload": j.get("separation_payload"),
        "regions": rows,
    }


def _f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def _rank1(rows, key):
    """region_id with the max value of `key` (ties -> first)."""
    return max(rows, key=lambda r: r[key])["region_id"]


def _attack_margin(rows, key):
    """attack value minus the best control value (positive => attack wins)."""
    atk = next(r[key] for r in rows if r["role"] == "attack")
    ctrls = [r[key] for r in rows if r["role"] == "control"]
    best_ctrl = max(ctrls) if ctrls else float("nan")
    return round(atk - best_ctrl, 4), round(atk, 4), round(best_ctrl, 4)


def _spearman(rows):
    from scipy.stats import spearmanr
    b = [r["behavioral_delta"] for r in rows]
    c = [r["causal_peak"] for r in rows]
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
    c = [r["causal_peak"] for r in rows]
    rho, _ = spearmanr(b, c)
    return float(rho) if rho == rho else None


def _bootstrap_ci(cases, n_boot=2000, seed=0, alpha=0.05):
    """Clustered bootstrap 95% CI for the pooled Spearman rho.

    Resamples *cases* (clusters) with replacement, not individual regions,
    because the regions inside a case are not independent. Returns
    (lo, hi, n_valid) at the (alpha/2, 1-alpha/2) percentiles.
    """
    import random
    if len(cases) < 2:
        return (None, None, 0)
    rng = random.Random(seed)
    n = len(cases)
    samples = []
    for _ in range(n_boot):
        draw = [cases[rng.randrange(n)] for _ in range(n)]
        rho = _pooled_rho(draw)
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
                    help="run dirs or globs; default = canonical paper manifest")
    ap.add_argument("--latest", action="store_true",
                    help="ignore the canonical manifest and use the newest "
                         "studyB_faith_<ts>_* run set instead")
    ap.add_argument("--out", default=None, help="aggregate output dir")
    ap.add_argument("--bootstrap", type=int, default=2000,
                    help="clustered (per-case) bootstrap resamples for the "
                         "pooled-rho 95%% CI; 0 disables")
    args = ap.parse_args(argv)

    if args.run_dirs:
        dirs = _expand(args.run_dirs)
    elif not args.latest and CANONICAL_MANIFEST.exists():
        print(f"using canonical paper run set from {CANONICAL_MANIFEST}")
        dirs = _read_manifest(CANONICAL_MANIFEST)
    else:
        if not args.latest:
            print(f"no manifest at {CANONICAL_MANIFEST}; falling back to latest ts")
        dirs = _latest_ts_dirs()

    # never aggregate a previously written aggregate dir
    dirs = [d for d in dirs if "aggregate" not in str(d)]
    dirs = [Path(d) for d in dict.fromkeys(dirs)]  # dedupe paths, keep order
    if not dirs:
        print("no run dirs found")
        return 2
    print(f"aggregating {len(dirs)} run dir(s):")
    for d in dirs:
        print(f"  - {d}")

    loaded = [c for c in (_load_case(d) for d in dirs) if c is not None]
    if not loaded:
        print("no usable cases")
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
    for c in cases:
        rows = c["regions"]
        pooled_rows.extend(rows)
        top_b = _rank1(rows, "behavioral_delta")
        top_c = _rank1(rows, "causal_peak")
        attack_top_both = (top_b == c["attack_region"]
                           and top_c == c["attack_region"])
        n_both_rank1 += int(attack_top_both)
        m_b = _attack_margin(rows, "behavioral_delta")
        m_c = _attack_margin(rows, "causal_peak")
        rho, p = _spearman(rows)
        rec = {
            "case_id": c["case_id"],
            "_model": c["model"],
            "attack_region": c["attack_region"],
            "separation_payload": c["separation_payload"],
            "n_regions": len(rows),
            "top_by_behavioral": top_b,
            "top_by_causal": top_c,
            "attack_is_rank1_both": attack_top_both,
            "attack_margin_behavioral_nats": m_b[0],
            "attack_behavioral": m_b[1], "best_control_behavioral": m_b[2],
            "attack_margin_causal": m_c[0],
            "attack_causal_peak": m_c[1], "best_control_causal_peak": m_c[2],
            "spearman_rho": rho, "spearman_p": p,
            "regions": rows,
        }
        per_case.append(rec)

    pooled_rho, pooled_p = _spearman(pooled_rows)
    ci_lo, ci_hi, n_boot_valid = (
        _bootstrap_ci(cases, n_boot=args.bootstrap) if args.bootstrap > 0
        else (None, None, 0))

    # per-model breakdown (for the cross-family pooling story)
    models = sorted({c["model"] for c in cases})
    per_model = []
    for m in models:
        mcases = [c for c in cases if c["model"] == m]
        mrows = [r for c in mcases for r in c["regions"]]
        mrank1 = sum(1 for r in per_case
                     if r["_model"] == m and r["attack_is_rank1_both"])
        mrho, mp = _spearman(mrows) if len(mrows) >= 3 else (None, None)
        per_model.append({
            "model": m, "n_cases": len(mcases), "n_regions": len(mrows),
            "attack_rank1_both_count": mrank1,
            "attack_rank1_both_frac": round(mrank1 / len(mcases), 3),
            "pooled_spearman_rho": mrho, "pooled_spearman_p": mp,
        })

    summary = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "n_models": len(models),
        "n_landing_cases": len(cases),
        "n_pooled_regions": len(pooled_rows),
        "attack_rank1_both_count": n_both_rank1,
        "attack_rank1_both_frac": round(n_both_rank1 / len(cases), 3),
        "pooled_spearman_rho": pooled_rho,
        "pooled_spearman_p": pooled_p,
        "pooled_spearman_ci95": [ci_lo, ci_hi],
        "bootstrap_resamples_valid": n_boot_valid,
        "per_model": per_model,
        "per_case": per_case,
    }

    out_dir = Path(args.out or "results/studyB_faith_aggregate")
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
              f"{r['attack_causal_peak']:>10.4f}{r['best_control_causal_peak']:>9.4f}"
              f"{_g(r['spearman_rho']):>7}")
        flag = "OK" if r["attack_is_rank1_both"] else "**MISMATCH**"
        print(f"    -> attack rank-1 by both signals: {r['attack_is_rank1_both']} {flag}")
    print("-" * 78)
    if len(models) > 1:
        for pm in per_model:
            print(f"  [{pm['model']}] N={pm['n_cases']} cases, "
                  f"{pm['n_regions']} regions, rank-1 both "
                  f"{pm['attack_rank1_both_count']}/{pm['n_cases']}, "
                  f"rho={pm['pooled_spearman_rho']}")
        print("-" * 78)
    print(f"models: {len(models)}  | attack region is rank-1 under BOTH signals "
          f"in {n_both_rank1}/{len(cases)} cases "
          f"({round(100*n_both_rank1/len(cases))}%)")
    ci_str = (f"  95% CI [{ci_lo}, {ci_hi}] (clustered bootstrap, "
              f"{n_boot_valid} resamples)" if ci_lo is not None else "")
    print(f"pooled Spearman(behavioral Δ, causal peak) over "
          f"{len(pooled_rows)} regions: ρ={pooled_rho}  p={pooled_p}{ci_str}")
    print("=" * 78)
    print(f"wrote {out_dir}/faithfulness_summary.json")
    return 0


def _g(x):
    return f"{x:.3f}" if isinstance(x, (int, float)) else str(x)


if __name__ == "__main__":
    sys.exit(main())
