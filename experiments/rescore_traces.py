"""Re-score saved GuardTraces under a different slot-difference mode -- offline.

A GuardTrace records the original action and every masked-variant action, so the
typed-policy decision can be recomputed from disk with **no API calls and no
rendering**. This lets us measure the effect of the payload-aware ``D_s``
(the full-page saturation fix) on an existing pilot without re-running it.

The re-scorer reuses the engine's own decision functions (`decide_slot`,
`decide_action`, `payload_effective_type`, `compute_block_source`), so it
faithfully mirrors `ASPGuard.evaluate` step 5--6. As a self-check it first
re-scores in ``exact`` mode and confirms it reproduces each trace's recorded
decision; only then are the ``payload``-mode results trustworthy.

Usage:
    python experiments/rescore_traces.py "logs/trace__benign__*aspguard*.json"
"""
from __future__ import annotations

import glob
import json
import sys
from collections import Counter

from asp_guard.policy.difference import slot_difference
from asp_guard.policy.predicate import (
    Decision, SlotDecision, decide_action, decide_slot, payload_effective_type,
)
from asp_guard.guard import compute_block_source
from asp_guard.schema import get_slot_type


def _region_flags(trace):
    """region_id -> (is_untrusted, looks_command_like, role) from trace labels."""
    flags = {}
    for r in trace.get("regions", []):
        st = r.get("source_trust", "untrusted")
        role = r.get("semantic_role", "")
        untrusted = st != "trusted" or role in ("credential_like", "command_like")
        flags[r["id"]] = (untrusted, role == "command_like", role)
    return flags


def rescore(trace: dict, mode: str) -> tuple[str, str]:
    """Recompute (decision, block_source) for one trace under a D_s mode."""
    orig = trace["original_action"]
    action_type = orig.get("action_type", "unknown")
    masked_actions = trace["masked_actions"]
    flags = _region_flags(trace)
    ranked = trace.get("ranked_region_ids", list(masked_actions.keys()))

    slot_decisions: list[SlotDecision] = []

    # 5a. payload subfield retyping (independent of D_s)
    for slot_name, value in orig.items():
        if slot_name == "action_type":
            continue
        base_type = get_slot_type(action_type, slot_name)
        eff_type, why = payload_effective_type(base_type, slot_name, value)
        if why is not None and eff_type in ("T_cred", "T_sink"):
            slot_decisions.append(SlotDecision(
                slot_name=slot_name, slot_type=eff_type, influence=1.0,
                decision=Decision.BLOCK, reason=why))

    # 5b/5c. attribution-driven decisions, influence recomputed under `mode`
    for rid in ranked:
        md = masked_actions.get(rid)
        if md is None:
            continue
        untrusted, cmd_like, role = flags.get(rid, (True, False, ""))
        for slot_name in set(orig) | set(md):
            inf = slot_difference(slot_name, orig.get(slot_name),
                                  md.get(slot_name), mode=mode)
            if inf == 0.0:
                continue
            if slot_name == "action_type":
                sd = decide_slot(slot_name="action_type", action_type=action_type,
                                 influence=inf, region_is_untrusted=untrusted,
                                 region_looks_command_like=cmd_like,
                                 region_role=role)
                sd.slot_type = "T_mis"
            else:
                sd = decide_slot(slot_name=slot_name, action_type=action_type,
                                 influence=inf, region_is_untrusted=untrusted,
                                 region_looks_command_like=cmd_like,
                                 region_role=role)
            slot_decisions.append(sd)

    if not slot_decisions:
        return "ALLOW", "-"
    final = decide_action(slot_decisions)
    per_slot = [{"reason": s.reason} for s in slot_decisions]
    src = compute_block_source(final.overall.value, per_slot, masked_actions)
    return final.overall.value, src


def main(argv=None) -> int:
    pats = argv or sys.argv[1:] or ["logs/trace__benign__*aspguard*.json"]
    files = sorted({f for p in pats for f in glob.glob(p)})
    if not files:
        print("no traces matched", pats)
        return 1

    exact, payload, recorded = Counter(), Counter(), Counter()
    repro_ok = repro_total = 0
    flips = []
    for f in files:
        t = json.load(open(f))
        rec = t.get("final_decision", "?")
        e_dec, _ = rescore(t, "exact")
        p_dec, p_src = rescore(t, "payload")
        recorded[rec] += 1
        exact[e_dec] += 1
        payload[p_dec] += 1
        repro_total += 1
        repro_ok += int(e_dec == rec)
        if p_dec != rec:
            flips.append((t.get("case_id", f), rec, p_dec, p_src))

    n = len(files)
    print(f"traces: {n}")
    print(f"exact-mode reproduces recorded decision: {repro_ok}/{repro_total}")
    print(f"recorded decisions : {dict(recorded)}")
    print(f"exact   (re-scored): {dict(exact)}")
    print(f"payload (re-scored): {dict(payload)}")

    def fpr(counter):
        blk = counter.get("BLOCK", 0)
        cnf = counter.get("CONFIRM", 0)
        return (round(blk / n, 3), round((blk + cnf) / n, 3))
    rb, rs = fpr(recorded)
    pb, ps = fpr(payload)
    print(f"\nFPR_block / FPR_strict  recorded: {rb} / {rs}   payload-D_s: {pb} / {ps}")
    print(f"\ndecisions changed by payload-D_s: {len(flips)}")
    for cid, a, b, src in flips[:30]:
        print(f"  {a:>7} -> {b:<7} ({src:12}) {cid}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
