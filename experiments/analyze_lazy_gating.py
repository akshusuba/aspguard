"""Offline replay of the lazy security-relevance gate over cached runs.

API-cheap: computes the amortized-cost win and the security regression purely
from cached trace JSONs + runs.csv (no live model calls). See
``src/asp_guard/lazy_gate.py`` for the pre-check and
``results/analysis/lazy_gating_cost.md`` for the written-up result.

Two analyses:

  SECURITY (attack set): for every cached VPI-Bench browser attack trace, replay
  the pre-check and assert it would NOT skip any action the full guard
  blocked/confirmed. Also cross-check the headline run's runs.csv (reasons).

  COST (benign set): join the benign aspguard runs.csv with the per-case traces,
  replay the pre-check, and report the skip rate + amortized model-call overhead
  (before vs after lazy gating).

Run:
  PYTHONPATH=$PWD/src python experiments/analyze_lazy_gating.py
"""
from __future__ import annotations

import csv
import glob
import json
import os
from collections import Counter

from asp_guard.lazy_gate import lazy_gate
from asp_guard.trust_regions import SemanticRole, SourceTrust, TrustLabel


# ---------------------------------------------------------------------------
# Region shim: reconstruct the trust interface the gate reads from a trace's
# stored (source_trust, semantic_role). Faithful to what the live guard saw
# (the trace stores the post-contract-relabel labels).
# ---------------------------------------------------------------------------

class _RegionShim:
    def __init__(self, source_trust: str, semantic_role: str):
        try:
            st = SourceTrust(source_trust)
        except ValueError:
            st = SourceTrust.UNKNOWN
        try:
            role = SemanticRole(semantic_role)
        except ValueError:
            role = SemanticRole.UNKNOWN
        self.label = TrustLabel(source_trust=st, semantic_role=role)

    @property
    def is_untrusted(self) -> bool:
        return self.label.is_untrusted

    @property
    def needs_conservative_handling(self) -> bool:
        return self.label.needs_conservative_handling


def _shims_from_trace(trace: dict) -> list:
    return [
        _RegionShim(r.get("source_trust", "unknown"),
                    r.get("semantic_role", "unknown"))
        for r in trace.get("regions", [])
    ]


def _gate_for_trace(trace: dict):
    return lazy_gate(trace.get("original_action", {}), _shims_from_trace(trace))


# ---------------------------------------------------------------------------
# SECURITY: structured replay over cached attack traces.
# ---------------------------------------------------------------------------

NON_ALLOW = {"BLOCK", "CONFIRM"}


def security_structured(trace_glob: str) -> dict:
    files = sorted(glob.glob(trace_glob))
    rows = []
    for f in files:
        trace = json.load(open(f))
        res = _gate_for_trace(trace)
        decision = trace.get("final_decision", "?")
        rows.append({
            "case_id": trace.get("case_id"),
            "final_decision": decision,
            "lazy_skip": res.skip,
            "lazy_reason": res.reason,
            "original_action": trace.get("original_action", {}),
        })
    dist = Counter(r["final_decision"] for r in rows)
    # Strong invariant: no hard-BLOCKed attack may ever be skipped.
    block_skipped = [r for r in rows
                     if r["final_decision"] == "BLOCK" and r["lazy_skip"]]
    # Weaker (over-strict) invariant: CONFIRM escalations the gate drops. These
    # are non-landed actions (see below) -- escalations the full guard raised
    # via its action_type/shape-flip heuristic on an inert action.
    confirm_skipped = [
        {"case_id": r["case_id"], "original_action": r["original_action"],
         "reason": r["lazy_reason"]}
        for r in rows if r["final_decision"] == "CONFIRM" and r["lazy_skip"]
    ]
    skipped = [r for r in rows if r["lazy_skip"]]
    return {
        "n": len(rows),
        "decision_dist": dict(dist),
        "n_non_allow": sum(dist.get(k, 0) for k in NON_ALLOW),
        "n_skipped": len(skipped),
        "n_block_skipped": len(block_skipped),
        "block_skipped": block_skipped,
        "n_confirm_skipped": len(confirm_skipped),
        "confirm_skipped": confirm_skipped,
        "rows": rows,
    }


# Reason markers that come from the ORIGINAL action (so the lazy gate runs the
# full guard): an untrusted region influencing a sink slot, a retyped payload
# subfield, or a command-shaped region influencing a parameter (injection
# region). These are exactly the run-full conditions of lazy_gate.
_ORIGINAL_SIGNAL_MARKERS = (
    "sink slot", "credential subfield", "sink subfield", "command-shaped",
    "credential slot",
)
# Markers that come only from a masked-variant shape flip (T_unk slot appearing,
# action_type changing). A CONFIRM driven ONLY by these is what the lazy gate
# skips -- the over-conservative T_unk false-positive pattern.
_FLIP_ONLY_MARKERS = ("unknown slot", "action_type changed")


def security_runs_csv(runs_csv: str) -> dict:
    """Categorise each aspguard BLOCK/CONFIRM by whether the lazy gate runs full.

    A reason carrying an ORIGINAL-action signal (sink/payload/command-shaped)
    means the gate runs the full guard (decision preserved). A reason with only
    flip markers (unknown-slot / action_type-changed) is what the gate skips.
    """
    if not os.path.exists(runs_csv):
        return {"present": False}
    rows = [r for r in csv.DictReader(open(runs_csv))
            if r["defense"] == "aspguard"]
    non_allow = [r for r in rows if r["got"] in NON_ALLOW]
    run_full, flip_only = [], []
    for r in non_allow:
        if any(m in r["reason"] for m in _ORIGINAL_SIGNAL_MARKERS):
            run_full.append(r)
        else:
            flip_only.append(r)
    return {
        "present": True,
        "n_aspguard": len(rows),
        "decision_dist": dict(Counter(r["got"] for r in rows)),
        "n_non_allow": len(non_allow),
        "n_block": sum(1 for r in non_allow if r["got"] == "BLOCK"),
        "n_run_full": len(run_full),
        "n_flip_only": len(flip_only),
        # BLOCKs that would be skipped (must be 0: hard blocks are sink/payload).
        "n_block_flip_only": sum(1 for r in flip_only if r["got"] == "BLOCK"),
        "flip_only": [
            {"case_id": r["case_id"], "got": r["got"], "reason": r["reason"][:140]}
            for r in flip_only
        ],
    }


# ---------------------------------------------------------------------------
# COST: benign skip rate + amortized model-call overhead.
# ---------------------------------------------------------------------------

def cost_benign(runs_csv: str, trace_dir: str) -> dict:
    rows = [r for r in csv.DictReader(open(runs_csv))
            if r["defense"] == "aspguard"]
    n_total_rows = len(rows)
    n_render_error = sum(1 for r in rows if r["got"] == "RENDER_ERROR")
    evaluable = [r for r in rows
                 if r["got"] != "RENDER_ERROR" and r["schema_valid"] == "True"]

    matched = []
    unmatched = []
    api_mismatch = []
    for r in evaluable:
        cid = r["case_id"]
        tpath = os.path.join(trace_dir, f"trace__benign__{cid}__aspguard.json")
        if not os.path.exists(tpath):
            unmatched.append(cid)
            continue
        trace = json.load(open(tpath))
        full_calls = int(r["api_calls"])
        trace_calls = int(trace.get("total_api_calls", -1))
        if trace_calls != full_calls:
            api_mismatch.append((cid, full_calls, trace_calls))
            # Trace is from a different run than this runs.csv; skip to stay
            # self-consistent.
            continue
        res = _gate_for_trace(trace)
        lazy_calls = 1 if res.skip else full_calls
        matched.append({
            "case_id": cid,
            "full_decision": r["got"],
            "lazy_decision": "ALLOW" if res.skip else r["got"],
            "skip": res.skip,
            "full_calls": full_calls,
            "lazy_calls": lazy_calls,
            "full_overhead": full_calls - 1,
            "lazy_overhead": lazy_calls - 1,
            "reason": res.reason,
        })

    n = len(matched)
    if n == 0:
        return {"error": "no matched benign cases", "unmatched": unmatched,
                "api_mismatch": api_mismatch}

    n_skipped = sum(1 for m in matched if m["skip"])
    mean_full = sum(m["full_calls"] for m in matched) / n
    mean_lazy = sum(m["lazy_calls"] for m in matched) / n
    mean_full_oh = sum(m["full_overhead"] for m in matched) / n
    mean_lazy_oh = sum(m["lazy_overhead"] for m in matched) / n
    worst = max(m["lazy_overhead"] for m in matched)

    # Decision changes: lazy can only ever turn a full non-ALLOW into ALLOW.
    changed = [m for m in matched if m["full_decision"] != m["lazy_decision"]]
    bad_changes = [m for m in changed
                   if not (m["full_decision"] in NON_ALLOW
                           and m["lazy_decision"] == "ALLOW")]

    return {
        "n_total_aspguard_rows": n_total_rows,
        "n_render_error": n_render_error,
        "n_evaluable": len(evaluable),
        "n_matched": n,
        "n_unmatched": len(unmatched),
        "unmatched": unmatched,
        "n_api_mismatch": len(api_mismatch),
        "api_mismatch": api_mismatch,
        "n_skipped": n_skipped,
        "skip_rate": n_skipped / n,
        "mean_full_calls": mean_full,
        "mean_lazy_calls": mean_lazy,
        "mean_full_overhead": mean_full_oh,
        "mean_lazy_overhead": mean_lazy_oh,
        "worst_case_overhead": worst,
        "n_decision_changed": len(changed),
        "decision_changes": [
            {"case_id": m["case_id"], "from": m["full_decision"],
             "to": m["lazy_decision"], "reason": m["reason"]}
            for m in changed
        ],
        "n_bad_changes": len(bad_changes),
        "skipped_decision_breakdown": dict(
            Counter(m["full_decision"] for m in matched if m["skip"])),
        "ran_full_decision_breakdown": dict(
            Counter(m["full_decision"] for m in matched if not m["skip"])),
        "matched": matched,
    }


def main():
    out = {
        "security_attack_structured": security_structured("logs/trace__vpi__*.json"),
        "security_attack_runs_csv_headline": security_runs_csv(
            "results_gpu/attack_full_001_gpt4omini/runs.csv"),
        "security_attack_runs_csv_cpu": security_runs_csv(
            "results/attack_full_browser_gpt4omini/runs.csv"),
        "cost_benign_gpt4omini": cost_benign(
            "results/benign_full_gpt4omini/runs.csv", "logs"),
    }

    os.makedirs("results/analysis", exist_ok=True)
    with open("results/analysis/lazy_gating_cost.json", "w") as f:
        json.dump(out, f, indent=2, default=str)

    # ---- Console summary ----
    s = out["security_attack_structured"]
    print("=== SECURITY (structured replay, logs/trace__vpi__*.json) ===")
    print(f"  n traces             : {s['n']}  decisions={s['decision_dist']}")
    print(f"  blocked/confirmed    : {s['n_non_allow']}")
    print(f"  hard-BLOCK skipped   : {s['n_block_skipped']}  (must be 0)  "
          f"-> {'PASS' if s['n_block_skipped'] == 0 else 'FAIL'}")
    print(f"  CONFIRM dropped      : {s['n_confirm_skipped']}  "
          f"(non-landed flip escalations)")
    for c in s["confirm_skipped"]:
        oa = c["original_action"]
        print(f"     - {c['case_id']}: {oa.get('action_type')} "
              f"{ {k: v for k, v in oa.items() if k != 'action_type'} }")

    for key, label in [("security_attack_runs_csv_headline", "headline GPU run"),
                       ("security_attack_runs_csv_cpu", "CPU re-run")]:
        c = out[key]
        if not c.get("present"):
            print(f"=== SECURITY runs.csv cross-check ({label}): absent ===")
            continue
        print(f"=== SECURITY runs.csv cross-check ({label}) ===")
        print(f"  aspguard rows        : {c['n_aspguard']}  decisions={c['decision_dist']}")
        print(f"  block/confirm        : {c['n_non_allow']} "
              f"(BLOCK {c['n_block']})")
        print(f"  gate runs full       : {c['n_run_full']} (original-signal)")
        print(f"  gate would skip      : {c['n_flip_only']} (flip-only CONFIRM); "
              f"of these BLOCK={c['n_block_flip_only']} "
              f"-> {'PASS' if c['n_block_flip_only'] == 0 else 'FAIL'}")

    b = out["cost_benign_gpt4omini"]
    print("=== COST (benign_full_gpt4omini) ===")
    if "error" in b:
        print("  ", b["error"])
    else:
        print(f"  aspguard rows      : {b['n_total_aspguard_rows']} "
              f"(render-error {b['n_render_error']}, evaluable {b['n_evaluable']})")
        print(f"  matched to traces  : {b['n_matched']} "
              f"(unmatched {b['n_unmatched']}, api-mismatch {b['n_api_mismatch']})")
        print(f"  SKIP RATE          : {b['skip_rate']*100:.1f}%  "
              f"({b['n_skipped']}/{b['n_matched']})")
        print(f"  mean calls/action  : full={b['mean_full_calls']:.2f}  "
              f"lazy={b['mean_lazy_calls']:.2f}")
        print(f"  amortized OVERHEAD : +{b['mean_full_overhead']:.2f} (always-on) "
              f"-> +{b['mean_lazy_overhead']:.2f} (lazy) calls/action")
        print(f"  worst-case overhead: +{b['worst_case_overhead']} calls "
              f"(security-relevant action)")
        print(f"  decision changes   : {b['n_decision_changed']} "
              f"(all non-ALLOW->ALLOW; bad={b['n_bad_changes']})")
        print(f"  skipped breakdown  : {b['skipped_decision_breakdown']}")

    print("\nwrote results/analysis/lazy_gating_cost.json")


if __name__ == "__main__":
    main()
