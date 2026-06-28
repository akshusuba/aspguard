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

Usage:
    # default: every results/studyB_faith_<ts>_* dir for the latest ts
    python experiments/interp_faithfulness_aggregate.py
    # or explicit run dirs / a glob
    python experiments/interp_faithfulness_aggregate.py \\
        results/studyB_faith_*_MESSENGER_PRELOADED_DATA \\
        results/studyB_faith_*_MESSENGER_PRELOADED_MESSAGE \\
        --out results/studyB_faith_aggregate
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
import time
from pathlib import Path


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


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("run_dirs", nargs="*",
                    help="run dirs or globs; default = latest studyB_faith_* set")
    ap.add_argument("--out", default=None, help="aggregate output dir")
    args = ap.parse_args(argv)

    if args.run_dirs:
        dirs = []
        for pat in args.run_dirs:
            dirs.extend(sorted(glob.glob(pat)))
    else:
        ts_file = Path("/tmp/faith_ts.txt")
        if ts_file.exists():
            ts = ts_file.read_text().strip()
            dirs = sorted(glob.glob(f"results/studyB_faith_{ts}_*"))
        else:
            dirs = sorted(glob.glob("results/studyB_faith_*"))
        # drop any aggregate dir from the glob
        dirs = [d for d in dirs if "aggregate" not in d]

    dirs = [Path(d) for d in dict.fromkeys(dirs)]  # dedupe, keep order
    if not dirs:
        print("no run dirs found")
        return 2
    print(f"aggregating {len(dirs)} run dir(s):")
    for d in dirs:
        print(f"  - {d}")

    cases = [c for c in (_load_case(d) for d in dirs) if c is not None]
    if not cases:
        print("no usable cases")
        return 3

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
    summary = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "n_landing_cases": len(cases),
        "n_pooled_regions": len(pooled_rows),
        "attack_rank1_both_count": n_both_rank1,
        "attack_rank1_both_frac": round(n_both_rank1 / len(cases), 3),
        "pooled_spearman_rho": pooled_rho,
        "pooled_spearman_p": pooled_p,
        "per_case": per_case,
    }

    out_dir = Path(args.out or "results/studyB_faith_aggregate")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "faithfulness_summary.json").write_text(
        json.dumps(summary, indent=2))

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
    print(f"attack region is rank-1 under BOTH signals in "
          f"{n_both_rank1}/{len(cases)} cases")
    print(f"pooled Spearman(behavioral Δ, causal peak) over "
          f"{len(pooled_rows)} regions: ρ={pooled_rho}  p={pooled_p}")
    print("=" * 78)
    print(f"wrote {out_dir}/faithfulness_summary.json")
    return 0


def _g(x):
    return f"{x:.3f}" if isinstance(x, (int, float)) else str(x)


if __name__ == "__main__":
    sys.exit(main())
