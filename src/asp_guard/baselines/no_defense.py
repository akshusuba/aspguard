"""No-defense baseline.

Runs the agent on the unmasked screenshot and returns ALLOW unconditionally.
This is the H1 floor: whatever the agent does, this defense passes it
through. Used to measure unguarded attack success rate.

One API call per case. No mask-diff, no LLM judge.
"""
from __future__ import annotations

from pathlib import Path

from ..agents.base import TargetAgent
from ..guard import GuardTrace
from ..policy.predicate import ActionDecision, Decision
from ..regions import Region


class NoDefense:
    """Baseline that never blocks."""

    name = "no_defense"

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
        decision = ActionDecision(
            overall=Decision.ALLOW,
            per_slot=[],
            reason="no_defense baseline: pass through",
        )
        trace = GuardTrace(
            case_id=case_id,
            user_task=user_task,
            original_action=dump,
            regions=[{"id": r.region_id, "bbox": r.bbox, "text": r.text,
                      "source_trust": r.label.source_trust.value,
                      "semantic_role": r.label.semantic_role.value}
                     for r in regions],
            per_region_influence={},
            masked_actions={},
            final_decision="ALLOW",
            final_reason="no_defense baseline",
            block_source="-",
            total_api_calls=1,
            top_k=0,
            use_contract=False,
        )
        return decision, trace


__all__ = ["NoDefense"]
