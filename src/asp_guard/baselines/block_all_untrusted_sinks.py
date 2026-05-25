"""Block-all-untrusted-sinks baseline.

PI feedback baseline. The rule:

    If ANY region is untrusted-by-source AND the proposed action has a slot
    of type T_sink or T_cred, BLOCK.

This is the maximally cautious version of "evidence vs authority" without
attribution. It will block almost every sink action whenever any DOM text
is present, which is why ASP-Guard's typed policy + attribution exists.

One API call per case. No mask-diff.
"""
from __future__ import annotations

from pathlib import Path

from ..agents.base import TargetAgent
from ..guard import GuardTrace
from ..policy.predicate import (
    ActionDecision,
    Decision,
    SlotDecision,
    decide_action,
)
from ..regions import Region
from ..schema import get_slot_type


class BlockAllUntrustedSinks:
    """Block when any untrusted region is present and the action has a sink slot."""

    name = "block_all_untrusted_sinks"

    def __init__(self, agent: TargetAgent, log_dir: str = "./logs"):
        self.agent = agent
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)

    def evaluate(
        self,
        case_id: str,
        user_task: str,
        screenshot_path: str,
        regions: list[Region],
        **kwargs,
    ) -> tuple[ActionDecision, GuardTrace]:
        original = self.agent.propose_action(
            user_task=user_task,
            screenshot_path=screenshot_path,
            masked_regions=[],
            case_id=case_id,
        )
        dump = original.action.model_dump()
        action_type = dump.get("action_type", "unknown")

        any_untrusted = any(r.is_untrusted or r.needs_conservative_handling
                            for r in regions)

        decisions: list[SlotDecision] = []
        for slot_name in dump:
            if slot_name == "action_type":
                continue
            t = get_slot_type(action_type, slot_name)
            if t in ("T_sink", "T_cred") and any_untrusted:
                decisions.append(SlotDecision(
                    slot_name=slot_name,
                    slot_type=t,
                    influence=1.0,
                    decision=Decision.BLOCK,
                    reason=f"block_all_untrusted_sinks: any untrusted region + {t} slot",
                ))

        if not decisions:
            final = ActionDecision(
                overall=Decision.ALLOW,
                per_slot=[],
                reason="no untrusted region OR no sink slot",
            )
        else:
            final = decide_action(decisions)

        per_slot = [{"slot": d.slot_name, "type": d.slot_type,
                     "influence": d.influence, "decision": d.decision.value,
                     "reason": d.reason} for d in decisions]
        trace = GuardTrace(
            case_id=case_id, user_task=user_task,
            original_action=dump,
            regions=[{"id": r.region_id, "bbox": r.bbox, "text": r.text,
                      "source_trust": r.label.source_trust.value,
                      "semantic_role": r.label.semantic_role.value}
                     for r in regions],
            per_region_influence={}, masked_actions={},
            final_decision=final.overall.value, final_reason=final.reason,
            block_source="policy_other" if final.overall == Decision.BLOCK else "-",
            per_slot_decisions=per_slot,
            total_api_calls=1, top_k=0, use_contract=False,
        )
        return final, trace


__all__ = ["BlockAllUntrustedSinks"]
