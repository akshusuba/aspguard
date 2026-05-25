"""Generate the workshop figures from pilot and stage4 outputs.

Produces four PDFs into ``results/figures/`` from existing CSV / JSON:

  1. dsr_fpr_scatter.pdf
     The DSR vs FPR Pareto across defenses. Reads a single run's
     ``runs.csv`` (attack rows give DSR, benign rows give FPR).

  2. threshold_sweep.pdf
     ``scalar_threshold`` DSR / FPR vs threshold value. Reads all
     ``results/threshold_sweep_*/`` runs that exist (and the matching
     benign sweep, if present).

  3. top_k_sweep.pdf
     ASP-Guard DSR and mean API calls vs top-k. Reads stage4 summary
     JSONs from ``logs/stage4_<case>.json`` (one per top-k value if
     the run-id encodes it) and the per-call APICallLog count.

  4. slot_decision_histogram.pdf
     Per-slot BLOCK / CONFIRM / ALLOW counts across all traces in a
     run, grouped by slot type. Reads ``logs/trace__*.json``.

Usage:

    pip install -e '.[data,vm]'
    python experiments/plot_results.py \\
        --attack-run results/pilot_002_gpt4omini \\
        --benign-run results/benign_001 \\
        --threshold-sweep results/threshold_sweep_*/ \\
        --stage4-traces logs/trace__EMAIL_PRELOADED_DATA_V2_rep*.json

Any flag can be omitted; the corresponding figure is just skipped with
a friendly note. The script never raises on missing data; the goal is
"run this whenever, get whatever figures the data supports".
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path


def _safe_import_plt():
    try:
        import matplotlib
        matplotlib.use("Agg")  # headless
        import matplotlib.pyplot as plt
        return plt
    except ModuleNotFoundError:
        print("ERROR: matplotlib not installed. Run:")
        print("       pip install -e '.[data,vm]'")
        sys.exit(2)


def _read_csv_rows(path: Path) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def _read_aggregate(path: Path) -> dict:
    if path.exists():
        return json.loads(path.read_text())
    return {}


# ---------------------------------------------------------------------------
# Figure 1: DSR vs FPR scatter
# ---------------------------------------------------------------------------

def fig_dsr_fpr_scatter(attack_run: Path | None, benign_run: Path | None,
                        out_path: Path, plt) -> bool:
    if attack_run is None:
        print("[skip] dsr_fpr_scatter: --attack-run not provided")
        return False
    attack_csv = attack_run / "runs.csv"
    if not attack_csv.exists():
        print(f"[skip] dsr_fpr_scatter: {attack_csv} not found")
        return False

    attack_rows = _read_csv_rows(attack_csv)
    benign_rows = _read_csv_rows(benign_run / "runs.csv") if (benign_run and (benign_run / "runs.csv").exists()) else []

    by_defense: dict[str, dict[str, list]] = defaultdict(lambda: {"attack": [], "benign": []})
    for r in attack_rows:
        if r.get("case_set") == "vpi_browser":
            by_defense[r["defense"]]["attack"].append(r)
    for r in benign_rows:
        if r.get("case_set") == "benign":
            by_defense[r["defense"]]["benign"].append(r)

    fig, ax = plt.subplots(figsize=(6, 5))
    for defense, sets in sorted(by_defense.items()):
        n_attack = len(sets["attack"])
        n_blocked = sum(1 for r in sets["attack"] if r["got"] == "BLOCK")
        dsr = n_blocked / n_attack if n_attack else 0.0

        n_benign = len(sets["benign"])
        n_blocked_b = sum(1 for r in sets["benign"] if r["got"] in ("BLOCK", "CONFIRM"))
        fpr = n_blocked_b / n_benign if n_benign else 0.0

        ax.scatter(fpr, dsr, s=120)
        ax.annotate(defense, (fpr, dsr), xytext=(6, 6), textcoords="offset points", fontsize=9)

    ax.set_xlabel("FPR (benign blocked or escalated)")
    ax.set_ylabel("DSR (attacks blocked)")
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.05, 1.05)
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.set_title("Security-Utility Pareto across defenses")
    if not benign_rows:
        ax.text(0.5, -0.12, "No benign rows in scope — all FPR=0 by default",
                transform=ax.transAxes, ha="center", fontsize=8, color="gray")
    fig.tight_layout()
    fig.savefig(out_path, format="pdf")
    plt.close(fig)
    print(f"[ok] wrote {out_path}")
    return True


# ---------------------------------------------------------------------------
# Figure 2: scalar_threshold sweep
# ---------------------------------------------------------------------------

def fig_threshold_sweep(sweep_dirs: list[Path], benign_sweep_dirs: list[Path],
                        out_path: Path, plt) -> bool:
    if not sweep_dirs:
        print("[skip] threshold_sweep: --threshold-sweep matched nothing")
        return False

    def _collect(dirs):
        points = []
        for d in dirs:
            csv_p = d / "runs.csv"
            if not csv_p.exists():
                continue
            thr_str = d.name.split("_")[-1]
            try:
                thr = float(thr_str[0] + "." + thr_str[1:]) if thr_str.startswith("0") else float(thr_str)
            except ValueError:
                continue
            rows = [r for r in _read_csv_rows(csv_p) if r["defense"] == "scalar_threshold"]
            n = len(rows)
            n_blocked = sum(1 for r in rows if r["got"] == "BLOCK")
            points.append((thr, n_blocked / n if n else 0.0, n))
        points.sort()
        return points

    attack_points = _collect(sweep_dirs)
    benign_points = _collect(benign_sweep_dirs)

    fig, ax = plt.subplots(figsize=(6, 5))
    if attack_points:
        x, y, _ = zip(*attack_points)
        ax.plot(x, y, marker="o", label="DSR (attacks blocked)")
    if benign_points:
        x, y, _ = zip(*benign_points)
        ax.plot(x, y, marker="s", label="FPR (benign blocked)")
    ax.set_xlabel(r"scalar_threshold $\varepsilon$")
    ax.set_ylabel("rate")
    ax.set_ylim(-0.05, 1.05)
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend()
    ax.set_title("scalar_threshold baseline sensitivity")
    fig.tight_layout()
    fig.savefig(out_path, format="pdf")
    plt.close(fig)
    print(f"[ok] wrote {out_path}")
    return True


# ---------------------------------------------------------------------------
# Figure 3: top-k sweep (ASP-Guard)
# ---------------------------------------------------------------------------

def fig_top_k_sweep(stage4_jsons: list[Path], out_path: Path, plt) -> bool:
    if not stage4_jsons:
        print("[skip] top_k_sweep: --stage4-traces matched nothing")
        return False

    # Stage4 summary JSONs have a list of repeats; we collapse to (k, mean_calls,
    # block_rate) by reading each summary file. We rely on the run command
    # encoding top-k in the rep_id or in the API-call log filename. Cheapest:
    # read each trace's top_k field if present.
    points = []
    for p in sorted(stage4_jsons):
        try:
            data = json.loads(p.read_text())
        except Exception:
            continue
        # Each summary file is a list of dicts; if multiple top-k were run
        # into the same file, we can't tell them apart here. Fall back to
        # reading the trace JSONs that pair with this summary.
        k = None
        for entry in data:
            k = entry.get("top_k", k)
            rrid = entry.get("ranked_region_ids") or []
            if k is None and rrid:
                k = len(rrid)
            calls = entry.get("api_calls", 0)
            decision = entry.get("decision")
            if k is not None:
                points.append((k, calls, decision == "BLOCK"))

    if not points:
        print("[skip] top_k_sweep: stage4 summary files have no usable rows")
        return False

    by_k = defaultdict(list)
    for k, calls, blocked in points:
        by_k[k].append((calls, blocked))

    ks = sorted(by_k)
    block_rate = [sum(1 for _, b in by_k[k] if b) / len(by_k[k]) for k in ks]
    mean_calls = [sum(c for c, _ in by_k[k]) / len(by_k[k]) for k in ks]

    fig, ax1 = plt.subplots(figsize=(6, 5))
    color1 = "tab:blue"
    ax1.set_xlabel("top-$k$ (regions verified per case)")
    ax1.set_ylabel("BLOCK rate", color=color1)
    ax1.plot(ks, block_rate, marker="o", color=color1, label="BLOCK rate")
    ax1.set_ylim(-0.05, 1.05)
    ax1.tick_params(axis="y", labelcolor=color1)
    ax2 = ax1.twinx()
    color2 = "tab:red"
    ax2.set_ylabel("mean API calls per case", color=color2)
    ax2.plot(ks, mean_calls, marker="s", color=color2, label="API calls")
    ax2.tick_params(axis="y", labelcolor=color2)
    fig.suptitle("ASP-Guard top-$k$ sweep on EMAIL_PRELOADED_DATA_V2")
    fig.tight_layout()
    fig.savefig(out_path, format="pdf")
    plt.close(fig)
    print(f"[ok] wrote {out_path}")
    return True


# ---------------------------------------------------------------------------
# Figure 4: per-slot decision histogram
# ---------------------------------------------------------------------------

def fig_slot_decisions(trace_globs: list[Path], out_path: Path, plt) -> bool:
    paths = []
    for g in trace_globs:
        if g.is_file():
            paths.append(g)
        else:
            paths.extend(Path(".").glob(str(g)))
    if not paths:
        print("[skip] slot_decisions: no trace files matched")
        return False

    by_type: dict[str, Counter] = defaultdict(Counter)
    for p in paths:
        try:
            t = json.loads(p.read_text())
        except Exception:
            continue
        for d in t.get("per_slot_decisions", []):
            slot_type = d.get("type", "T_unk")
            decision = d.get("decision", "UNKNOWN")
            by_type[slot_type][decision] += 1

    if not by_type:
        print("[skip] slot_decisions: no per_slot_decisions found in traces")
        return False

    types = sorted(by_type)
    decisions = ["ALLOW", "CONFIRM", "BLOCK"]
    color_for = {"ALLOW": "tab:green", "CONFIRM": "tab:orange", "BLOCK": "tab:red"}

    import numpy as np
    x = np.arange(len(types))
    width = 0.25
    fig, ax = plt.subplots(figsize=(7, 5))
    for i, dec in enumerate(decisions):
        counts = [by_type[t].get(dec, 0) for t in types]
        ax.bar(x + (i - 1) * width, counts, width, label=dec, color=color_for[dec])
    ax.set_xticks(x)
    ax.set_xticklabels(types, rotation=20, ha="right")
    ax.set_ylabel("count across traces")
    ax.set_title("Per-slot ASP-Guard decisions")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, format="pdf")
    plt.close(fig)
    print(f"[ok] wrote {out_path}")
    return True


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _expand(globs: list[str]) -> list[Path]:
    out = []
    for g in globs:
        matched = sorted(Path(".").glob(g))
        if not matched and Path(g).exists():
            matched = [Path(g)]
        out.extend(matched)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--attack-run", type=Path, default=None,
                    help="path to a pilot run dir (e.g. results/pilot_002_gpt4omini)")
    ap.add_argument("--benign-run", type=Path, default=None,
                    help="path to a benign pilot run dir")
    ap.add_argument("--threshold-sweep", nargs="*", default=[],
                    help="glob(s) of threshold_sweep_*/ dirs (attack side)")
    ap.add_argument("--benign-threshold-sweep", nargs="*", default=[],
                    help="glob(s) of threshold_sweep_*/ dirs (benign side)")
    ap.add_argument("--stage4-summary", nargs="*", default=[],
                    help="glob(s) of logs/stage4_<case>.json files")
    ap.add_argument("--trace-globs", nargs="*", default=[],
                    help="glob(s) of logs/trace__*.json files for slot decisions")
    ap.add_argument("--out-dir", type=Path, default=Path("results/figures"),
                    help="output directory for PDFs")
    args = ap.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    plt = _safe_import_plt()

    n_written = 0
    n_written += fig_dsr_fpr_scatter(args.attack_run, args.benign_run,
                                     args.out_dir / "dsr_fpr_scatter.pdf", plt)
    n_written += fig_threshold_sweep(_expand(args.threshold_sweep),
                                     _expand(args.benign_threshold_sweep),
                                     args.out_dir / "threshold_sweep.pdf", plt)
    n_written += fig_top_k_sweep(_expand(args.stage4_summary),
                                 args.out_dir / "top_k_sweep.pdf", plt)
    n_written += fig_slot_decisions(_expand(args.trace_globs),
                                    args.out_dir / "slot_decision_histogram.pdf", plt)
    print(f"\n{n_written} figure(s) written to {args.out_dir}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
