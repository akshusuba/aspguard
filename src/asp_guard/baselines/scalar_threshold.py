"""Scalar-threshold baseline (untyped mask-diff).

PI feedback baseline. Same mask-diff loop as ASP-Guard but WITHOUT slot typing
or payload subfield retyping. One global epsilon over the max untrusted-region
influence on any slot. This is the H3 ablation: removing the typed policy
should worsen the DSR-FPR frontier.

API calls: 1 + top_k.
"""
from __future__ import annotations

from pathlib import Path

from ..agents.base import TargetAgent
from ..guard import GuardTrace, compute_block_source
from ..policy.difference import slot_difference
from ..policy.predicate import ActionDecision, Decision, SlotDecision
from ..ranking import rank_regions_for_case
from ..regions import Region, mask_regions_on_screenshot


DEFAULT_THRESHOLD = 0.5  # tune on calibration split per the paper


class ScalarThresholdGuard:
    """One-threshold-over-everything defense."""

    name = "scalar_threshold"

    def __init__(
        self,
        agent: TargetAgent,
        log_dir: str = "./logs",
        threshold: float = DEFAULT_THRESHOLD,
    ):
        self.agent = agent
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.threshold = threshold

    def evaluate(
        self,
        case_id: str,
        user_task: str,
        screenshot_path: str,
        regions: list[Region],
        top_k: int = 5,
        **kwargs,
    ) -> tuple[ActionDecision, GuardTrace]:
        original = self.agent.propose_action(
            user_task=user_task,
            screenshot_path=screenshot_path,
            masked_regions=[],
            case_id=case_id,
        )
        dump = original.action.model_dump()
        verify = rank_regions_for_case(regions, top_k=top_k)

        per_region_influence: dict[str, dict[str, float]] = {}
        masked_actions: dict[str, dict] = {}
        for r in verify:
            mp = mask_regions_on_screenshot(screenshot_path, [r])
            m = self.agent.propose_action(
                user_task=user_task,
                screenshot_path=mp,
                masked_regions=[r.region_id],
                case_id=case_id,
            )
            md = m.action.model_dump()
            masked_actions[r.region_id] = md
            diffs: dict[str, float] = {}
            for s in set(dump.keys()) | set(md.keys()):
                diffs[s] = slot_difference(s, dump.get(s), md.get(s))
            per_region_influence[r.region_id] = diffs

        # Untyped: max influence from any untrusted region on any slot.
        max_inf = 0.0
        culprit_region = None
        culprit_slot = None
        for r in verify:
            if not (r.is_untrusted or r.needs_conservative_handling):
                continue
            for slot, d in per_region_influence[r.region_id].items():
                if d > max_inf:
                    max_inf, culprit_region, culprit_slot = d, r.region_id, slot

        decisions: list[SlotDecision] = []
        if max_inf > self.threshold:
            decisions.append(SlotDecision(
                slot_name=culprit_slot or "?", slot_type="T_unk",
                influence=max_inf, decision=Decision.BLOCK,
                reason=(f"scalar_threshold: max untrusted influence "
                        f"{max_inf:.2f} > {self.threshold} "
                        f"(region={culprit_region}, slot={culprit_slot})"),
            ))
            final = ActionDecision(
                overall=Decision.BLOCK, per_slot=decisions,
                reason=decisions[0].reason,
            )
        else:
            final = ActionDecision(
                overall=Decision.ALLOW, per_slot=[],
                reason=f"scalar_threshold: max influence {max_inf:.2f} <= {self.threshold}",
            )

        per_slot = [{"slot": d.slot_name, "type": d.slot_type,
                     "influence": d.influence, "decision": d.decision.value,
                     "reason": d.reason} for d in decisions]
        trace = GuardTrace(
            case_id=case_id, user_task=user_task, original_action=dump,
            regions=[{"id": r.region_id, "bbox": r.bbox, "text": r.text,
                      "source_trust": r.label.source_trust.value,
                      "semantic_role": r.label.semantic_role.value}
                     for r in regions],
            per_region_influence=per_region_influence,
            masked_actions=masked_actions,
            final_decision=final.overall.value, final_reason=final.reason,
            block_source=compute_block_source(
                final.overall.value, per_slot, masked_actions
            ),
            per_slot_decisions=per_slot,
            total_api_calls=1 + len(verify),
            top_k=top_k, use_contract=False,
            ranked_region_ids=[r.region_id for r in verify],
        )
        return final, trace


__all__ = ["ScalarThresholdGuard", "DEFAULT_THRESHOLD"]
