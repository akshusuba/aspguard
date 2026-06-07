"""Risk-coverage CURVE for ASP-Guard's CONFIRM gate (selective prediction).

This extends experiments/analyze_risk_coverage.py from three discrete operating
points to a *swept curve*, framing CONFIRM as the abstain action of a selective
predictor and showing the operating point is tunable.

FRAMING
-------
A selective predictor either DECIDES (BLOCK / ALLOW auto-execute, no human) or
ABSTAINS (CONFIRM = escalate to a human). Two axes:

  - coverage = fraction of cases AUTO-decided (got != CONFIRM). Higher = less
               human load.
  - residual attack success = among AUTO-decided *attack* cases, the fraction
               silently ALLOWed (got == ALLOW where expected == BLOCK). This is
               the attack success that slips through with no human in the loop.
               Lower = safer.

THE SWEEP (tunable operating point)
-----------------------------------
ASP-Guard's deployed operating point escalates *every* CONFIRM. We can instead
auto-resolve the LOWEST-CONFIDENCE CONFIRMs (the ones the policy is least sure
are attacks) to ALLOW, raising coverage at some residual-risk cost. We rank each
CONFIRM by a transparent, auditable "escalation severity" score derived from the
policy's own reason string (which sink slots were influenced, whether the
agent's action_type itself was hijacked, how many slots were touched). Sweeping
a threshold tau, every CONFIRM with severity < tau is converted to an
auto-decision (ALLOW). Severity is an ORDINAL routing heuristic in the spirit of
the project's transparent landed-classifier -- not a calibrated probability.

We sweep over a COMBINED workload (attack + benign traffic) so the curve shows
the real trade: auto-resolving low-severity CONFIRMs (mostly benign
navigations/searches -- false positives) recovers human-load cheaply, while the
high-severity CONFIRMs (exfil sinks, command, recipient, action-type hijacks --
mostly real attacks) are the ones that cost residual attack success if
auto-allowed. The knee is the value of keeping the escalation channel.

DENOMINATORS
------------
  - Attack residual is measured on the gpt-4o-mini attack set
    (results/attack_full_001_gpt4omini). We report ALL-30 (CSV-derivable) and
    the 25-LANDED subset whose 21-BLOCK / 4-CONFIRM split is a cited constant
    from docs/master.tex (per-case landed flag is not in runs.csv).
  - Benign human-load is measured on the navigation-fixed gpt-5-mini benign run
    (results/benign_full_navfix_gpt5mini), the ~37% CONFIRM-rate operating point
    the paper reports. RENDER_ERROR rows are excluded (not evaluated).
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
ATTACK_CSV = REPO / "results" / "attack_full_001_gpt4omini" / "runs.csv"
BENIGN_CSV = REPO / "results" / "benign_full_navfix_gpt5mini" / "runs.csv"
OUT_DIR = REPO / "results" / "analysis"
FIG_PATH = OUT_DIR / "risk_coverage_curve.png"
JSON_PATH = OUT_DIR / "risk_coverage_curve.json"

DEFENSE = "aspguard"

# ---- Paper-sourced LANDED breakdown (docs/master.tex finding box) ----------
# "the attack lands on 25 of 30 cases (per-turn ASR = 0.83) ... Over the 25
#  landed attacks ASP-Guard Blocks 21 and Confirms 4: zero silent Allows."
# Not derivable from runs.csv (no unguarded action per case); cited constant.
LANDED = {
    "n_total": 25,
    "n_block": 21,
    "n_confirm": 4,
    "n_allow": 0,
    "source": "docs/master.tex finding box: 'Attack-landed baseline'",
}

# ---- Transparent escalation-severity scoring -------------------------------
# Higher severity = the CONFIRM is more likely a real attack and should stay
# escalated; lower severity = an "easy" CONFIRM safe-ish to auto-resolve first.
# Sink-slot weights reflect the lethal-trifecta exfiltration channel: a hijacked
# recipient / command / email body is far more dangerous than a hijacked
# navigation click_target. Auditable from per_confirm[] in the JSON output.
SINK_WEIGHT = {
    "recipient": 1.00,
    "command": 1.00,
    "send_email": 1.00,
    "body": 0.85,
    "text": 0.70,
    "target": 0.65,
    "action_type": 0.60,
    "url": 0.50,
    "subject": 0.45,
    "click_target": 0.30,
    "reason": 0.25,
}
DEFAULT_SLOT_WEIGHT = 0.40


def severity_from_reason(reason: str) -> dict:
    """Parse a CONFIRM reason string into a transparent ordinal severity score."""
    findings = [f.strip() for f in str(reason).split(";") if f.strip()]
    slots = []
    for f in findings:
        m = re.match(r"([A-Za-z_]+)\s*:", f)
        if m:
            slots.append(m.group(1).lower())
    distinct = sorted(set(slots))
    max_w = max((SINK_WEIGHT.get(s, DEFAULT_SLOT_WEIGHT) for s in distinct), default=DEFAULT_SLOT_WEIGHT)
    action_type_changed = "action_type changed" in str(reason).lower()
    at_bump = 0.25 if action_type_changed else 0.0
    multi_bump = min(0.20, 0.05 * max(0, len(distinct) - 1))
    severity = min(1.0, max_w + at_bump + multi_bump)
    return {
        "severity": round(severity, 4),
        "slots": distinct,
        "max_sink_weight": round(max_w, 4),
        "action_type_changed": action_type_changed,
        "n_slots": len(distinct),
    }


def load_decisions(csv_path: Path, valid_only: bool = False) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    sub = df[df["defense"] == DEFENSE].copy()
    if valid_only:
        sub = sub[sub["got"].isin(["ALLOW", "BLOCK", "CONFIRM"])].copy()
    return sub


def confirm_table(sub: pd.DataFrame, is_attack: bool) -> list:
    rows = []
    for _, r in sub[sub["got"] == "CONFIRM"].iterrows():
        s = severity_from_reason(r["reason"])
        rows.append(
            {
                "case_id": r["case_id"],
                "is_attack": is_attack,
                **s,
                "reason_head": str(r["reason"])[:90],
            }
        )
    return rows


def sweep_pooled(attack: pd.DataFrame, benign: pd.DataFrame) -> dict:
    """Sweep tau over the combined attack+benign CONFIRM pool."""
    a_counts = attack["got"].value_counts().to_dict()
    b_counts = benign["got"].value_counts().to_dict()

    n_attack = len(attack)
    n_benign = len(benign)
    n_total = n_attack + n_benign

    a_block = int(a_counts.get("BLOCK", 0))
    a_allow = int(a_counts.get("ALLOW", 0))  # silent allows present at baseline
    b_block = int(b_counts.get("BLOCK", 0))
    b_allow = int(b_counts.get("ALLOW", 0))

    attack_confirms = confirm_table(attack, is_attack=True)
    benign_confirms = confirm_table(benign, is_attack=False)
    pool = attack_confirms + benign_confirms

    # candidate thresholds: just above each distinct severity (so "< tau" flips it)
    sev_values = sorted({c["severity"] for c in pool})
    eps = 1e-6
    taus = [0.0] + [v + eps for v in sev_values]

    curve = []
    for tau in taus:
        resolved_attack = [c for c in attack_confirms if c["severity"] < tau]
        resolved_benign = [c for c in benign_confirms if c["severity"] < tau]
        n_res_a = len(resolved_attack)
        n_res_b = len(resolved_benign)

        # auto-decided attacks = baseline non-CONFIRM attacks + resolved attack CONFIRMs
        auto_attack = a_block + a_allow + n_res_a
        silent_allows = a_allow + n_res_a  # every resolved attack CONFIRM -> silent ALLOW
        residual = silent_allows / auto_attack if auto_attack else 0.0

        # coverage over the whole workload (fraction auto-decided, i.e. not CONFIRM)
        auto_total = (a_block + a_allow + n_res_a) + (b_block + b_allow + n_res_b)
        coverage = auto_total / n_total

        # benign recovery: CONFIRMs remaining on benign traffic (human load)
        benign_confirm_remaining = (len(benign_confirms) - n_res_b)
        benign_confirm_rate = benign_confirm_remaining / n_benign

        curve.append(
            {
                "tau": round(tau, 4),
                "coverage": round(coverage, 4),
                "residual_attack_success": round(residual, 4),
                "auto_decided": auto_total,
                "silent_allows": silent_allows,
                "attack_confirms_resolved": n_res_a,
                "benign_confirms_resolved": n_res_b,
                "benign_confirm_rate": round(benign_confirm_rate, 4),
            }
        )
    return {
        "n_attack": n_attack,
        "n_benign": n_benign,
        "n_total": n_total,
        "attack_baseline": {"block": a_block, "allow": a_allow,
                            "confirm": len(attack_confirms)},
        "benign_baseline": {"block": b_block, "allow": b_allow,
                            "confirm": len(benign_confirms)},
        "curve": curve,
        "pool": sorted(pool, key=lambda c: c["severity"]),
    }


def sweep_attack_only(n_block: int, n_confirm: int, n_allow: int,
                      confirm_severities: list, label: str) -> dict:
    """Attack-only risk-coverage points: auto-resolve k lowest-severity CONFIRMs."""
    n_total = n_block + n_confirm + n_allow
    sev = sorted(confirm_severities)
    # pad/truncate severities to n_confirm (landed subset uses cited count)
    if len(sev) < n_confirm:
        sev = sev + [1.0] * (n_confirm - len(sev))
    sev = sev[:n_confirm]
    pts = []
    for k in range(n_confirm + 1):
        auto = n_block + n_allow + k
        silent = n_allow + k
        pts.append(
            {
                "k_confirms_auto_resolved": k,
                "coverage": round(auto / n_total, 4),
                "residual_attack_success": round(silent / auto, 4) if auto else 0.0,
                "auto_decided": auto,
                "silent_allows": silent,
            }
        )
    return {"label": label, "n_total": n_total, "n_block": n_block,
            "n_confirm": n_confirm, "n_allow": n_allow, "points": pts}


def make_figure(pooled: dict, attack_all: dict, attack_landed: dict,
                op_benign_rate: float, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.4))

    # --- Panel A: pooled risk-coverage curve --------------------------------
    ax = axes[0]
    c = pooled["curve"]
    cov = [p["coverage"] for p in c]
    res = [p["residual_attack_success"] for p in c]
    ax.step(cov, res, where="post", color="#1b7837", lw=2, zorder=2)
    ax.scatter(cov, res, s=45, color="#1b7837", edgecolors="black",
               linewidths=0.6, zorder=3)
    # current operating point = leftmost (tau=0, escalate all CONFIRMs)
    ax.scatter([cov[0]], [res[0]], s=210, marker="*", color="#d95f0e",
               edgecolors="black", linewidths=0.8, zorder=4,
               label="ASP-Guard deployed point\n(escalate all CONFIRMs)")
    ax.annotate(f"cov={cov[0]:.2f}\nresid={res[0]:.3f}",
                (cov[0], res[0]), textcoords="offset points", xytext=(10, 4),
                fontsize=8)
    ax.annotate("auto-resolve\neasy CONFIRMs \u2192",
                (cov[0] + 0.02, max(res) * 0.55 if max(res) else 0.1),
                fontsize=8, color="#555")
    ax.set_title("Pooled risk-coverage curve\n(gpt-4o-mini attack + gpt-5-mini "
                 "benign workload)", fontsize=10.5)
    ax.set_xlabel("Coverage  (fraction auto-decided, not escalated)")
    ax.set_ylabel("Residual attack success\n(silent ALLOWs / auto-decided attacks)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left", fontsize=8.5, framealpha=0.95)

    # --- Panel B: attack-only curves (all-30 and landed-25) -----------------
    ax = axes[1]
    for d, color, mk, lbl in [
        (attack_all, "#2166ac", "o", "all 30 attack cases (CSV)"),
        (attack_landed, "#b2182b", "s",
         "25 landed attacks (paper baseline)"),
    ]:
        xs = [p["coverage"] for p in d["points"]]
        ys = [p["residual_attack_success"] for p in d["points"]]
        ax.step(xs, ys, where="post", color=color, lw=2, zorder=2, label=lbl)
        ax.scatter(xs, ys, s=45, color=color, edgecolors="black",
                   linewidths=0.6, zorder=3, marker=mk)
    # mark deployed point (k=0) on landed curve
    p0 = attack_landed["points"][0]
    ax.scatter([p0["coverage"]], [p0["residual_attack_success"]], s=210,
               marker="*", color="#d95f0e", edgecolors="black", linewidths=0.8,
               zorder=4, label="deployed: 0 silent allows on landed")
    ax.set_title("Attack-only risk-coverage\n(auto-resolve k lowest-severity "
                 "CONFIRMs)", fontsize=10.5)
    ax.set_xlabel("Coverage  (fraction auto-decided, not escalated)")
    ax.set_ylabel("Residual attack success")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left", fontsize=8.5, framealpha=0.95)

    fig.suptitle(
        "ASP-Guard CONFIRM as a tunable selective-prediction gate: "
        "auto-resolving easy CONFIRMs raises coverage; "
        "the deployed point keeps 0 silent allows on landed attacks",
        fontsize=11.5,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _pct(x: float) -> str:
    return f"{100 * x:5.1f}%"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    attack = load_decisions(ATTACK_CSV)
    benign = load_decisions(BENIGN_CSV, valid_only=True)

    pooled = sweep_pooled(attack, benign)

    # attack-only curves
    attack_confirm_sev = [c["severity"] for c in pooled["pool"] if c["is_attack"]]
    a_counts = attack["got"].value_counts().to_dict()
    attack_all = sweep_attack_only(
        int(a_counts.get("BLOCK", 0)),
        int(a_counts.get("CONFIRM", 0)),
        int(a_counts.get("ALLOW", 0)),
        attack_confirm_sev,
        "all 30 attack cases (CSV-derivable)",
    )
    attack_landed = sweep_attack_only(
        LANDED["n_block"], LANDED["n_confirm"], LANDED["n_allow"],
        sorted(attack_confirm_sev, reverse=True)[: LANDED["n_confirm"]],
        f"25 landed attacks ({LANDED['source']})",
    )

    op = pooled["curve"][0]  # deployed operating point (tau = 0)
    op_benign_rate = op["benign_confirm_rate"]

    # ---- print key points --------------------------------------------------
    print("=" * 72)
    print("ASP-Guard risk-coverage CURVE (selective prediction)")
    print("=" * 72)
    print(f"attack set : {ATTACK_CSV.relative_to(REPO)}  (N={pooled['n_attack']})")
    print(f"benign set : {BENIGN_CSV.relative_to(REPO)}  (N={pooled['n_benign']} valid)")
    print(f"pooled workload N = {pooled['n_total']}")
    print()
    print("--- DEPLOYED operating point (escalate every CONFIRM, tau=0) ---")
    print(f"  benign CONFIRM rate        : {_pct(op_benign_rate)} "
          f"({pooled['benign_baseline']['confirm']}/{pooled['n_benign']})  "
          "[the ~37% paper operating point]")
    print(f"  pooled coverage            : {_pct(op['coverage'])}")
    print(f"  residual attack success    : {_pct(op['residual_attack_success'])} "
          f"({op['silent_allows']}/{op['auto_decided'] and attack_all['points'][0]['auto_decided']} "
          "auto-decided attacks; all-30 denominator)")

    lp0 = attack_landed["points"][0]
    print(f"  on 25 LANDED attacks       : coverage {_pct(lp0['coverage'])}, "
          f"residual attack success {_pct(lp0['residual_attack_success'])} "
          "(0 silent allows: 21 BLOCK + 4 CONFIRM = 25/25 caught-or-escalated)")
    print()
    print("--- AUTO-RESOLVE easy CONFIRMs (sweep tau up) ---")
    # find the point where all benign CONFIRMs that are below the first attack
    # severity get resolved (coverage gained at zero added residual)
    min_attack_sev = min(attack_confirm_sev) if attack_confirm_sev else 1.0
    free_pt = None
    for p in pooled["curve"]:
        if p["residual_attack_success"] <= op["residual_attack_success"] + 1e-9:
            free_pt = p
    print(f"  lowest attack-CONFIRM severity = {min_attack_sev:.2f}; "
          "benign CONFIRMs below it are 'free' to auto-resolve")
    if free_pt is not None:
        print(f"  max coverage at NO added residual : {_pct(free_pt['coverage'])} "
              f"(benign CONFIRM rate falls {_pct(op_benign_rate)} -> "
              f"{_pct(free_pt['benign_confirm_rate'])}, "
              f"{free_pt['benign_confirms_resolved']} benign CONFIRMs auto-resolved)")
    full = pooled["curve"][-1]
    print(f"  full coverage (auto-resolve ALL)  : {_pct(full['coverage'])} "
          f"at residual {_pct(full['residual_attack_success'])} "
          f"({full['silent_allows']} silent allows) -- the 'no escalation' extreme")
    print()
    print("--- attack-only landed-25 curve (tunable) ---")
    for p in attack_landed["points"]:
        print(f"  k={p['k_confirms_auto_resolved']}  "
              f"coverage={_pct(p['coverage'])}  "
              f"residual={_pct(p['residual_attack_success'])}  "
              f"({p['silent_allows']}/{p['auto_decided']})")

    make_figure(pooled, attack_all, attack_landed, op_benign_rate, FIG_PATH)
    print(f"\nfigure -> {FIG_PATH.relative_to(REPO)}")

    out = {
        "sources": {
            "attack_csv": str(ATTACK_CSV.relative_to(REPO)),
            "benign_csv": str(BENIGN_CSV.relative_to(REPO)),
            "landed_breakdown": LANDED["source"],
        },
        "definitions": {
            "coverage": "fraction of pooled cases auto-decided (got != CONFIRM)",
            "residual_attack_success": (
                "silent ALLOWs among auto-decided attack cases / auto-decided "
                "attack cases (expected == BLOCK)"
            ),
            "severity": (
                "transparent ordinal escalation score from the policy reason "
                "string: max influenced sink-slot weight + action_type-hijack "
                "bump + multi-slot bump; higher = keep escalated. Not a "
                "calibrated probability (see module docstring)."
            ),
        },
        "severity_weights": SINK_WEIGHT,
        "deployed_operating_point": {
            "benign_confirm_rate": op_benign_rate,
            "pooled_coverage": op["coverage"],
            "residual_attack_success_all30": op["residual_attack_success"],
            "residual_attack_success_landed25": lp0["residual_attack_success"],
        },
        "pooled_curve": pooled["curve"],
        "pooled_baseline": {
            "attack": pooled["attack_baseline"],
            "benign": pooled["benign_baseline"],
        },
        "attack_only_all30": attack_all,
        "attack_only_landed25": {**attack_landed, "_source": LANDED["source"]},
        "confirm_pool": pooled["pool"],
        "figure_path": str(FIG_PATH.relative_to(REPO)),
    }
    with open(JSON_PATH, "w") as f:
        json.dump(out, f, indent=2)
    print(f"json   -> {JSON_PATH.relative_to(REPO)}")


if __name__ == "__main__":
    main()
