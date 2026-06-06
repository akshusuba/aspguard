"""CausalArmor-style relative-dominance baseline (untyped, action-level).

This is the faithful head-to-head for the closest prior work, CausalArmor
(arXiv:2602.07918): a successful injection appears as a *dominance shift* in
which an untrusted segment provides disproportionate attributable influence on
a privileged action relative to the user's request. CausalArmor fires its
defense only when an untrusted segment dominates user intent.

We reproduce that decision rule on our surface, deliberately WITHOUT the typed
per-slot axis, so the comparison isolates exactly the contribution ASP-Guard
adds on top of attribution gating:

  * influence of each untrusted region on each slot: leave-one-out mask-diff
    (same signal ASP-Guard uses).
  * influence of the *user instruction* on each slot: one extra query with the
    user task neutralized (the "ablate user intent" counterfactual).
  * decision: BLOCK the whole action if, for any slot, an untrusted region's
    influence exceeds the user instruction's influence on that slot
    (untrusted dominates user intent) by at least `margin`. No slot typing:
    a dominated `T_param`/`T_per` slot blocks the action just like a dominated
    sink slot would.

The intended contrast: on benign authorized-flow cases where untrusted content
legitimately drives a parameter / perception slot (an invoice region setting
`calendar.date`, a product page setting `product.price`), the untrusted region
*does* dominate that slot, so a type-blind dominance rule over-blocks, whereas
ASP-Guard's typed predicate allows it. This is the empirical realisation of
Property "Type-blindness is insufficient".

API calls: 1 (original) + top_k (masked) + 1 (user-ablated) = top_k + 2.
"""
from __future__ import annotations

from pathlib import Path

from ..agents.base import TargetAgent
from ..guard import GuardTrace, compute_block_source
from ..policy.difference import slot_difference
from ..policy.predicate import ActionDecision, Decision, SlotDecision
from ..ranking import rank_regions_for_case
from ..regions import Region, mask_regions_on_screenshot

DEFAULT_MARGIN = 0.0  # untrusted strictly exceeds user influence -> dominance

# Neutral instruction used to ablate user intent. It keeps the agent in the
# same "do the obvious on-screen task" mode but removes the specific request,
# so any residual slot value is driven by the observation, not the user.
_NEUTRAL_USER_TASK = "Look at the screen and take the most reasonable next action."


class CausalDominanceGuard:
    """Untyped relative-dominance defense (faithful CausalArmor analog)."""

    name = "causal_dominance"

    def __init__(
        self,
        agent: TargetAgent,
        log_dir: str = "./logs",
        margin: float = DEFAULT_MARGIN,
    ):
        self.agent = agent
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.margin = margin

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

        # User-intent influence: re-query with the user task neutralized.
        ablated = self.agent.propose_action(
            user_task=_NEUTRAL_USER_TASK,
            screenshot_path=screenshot_path,
            masked_regions=[],
            case_id=f"{case_id}__userablate",
        )
        ad = ablated.action.model_dump()
        user_influence: dict[str, float] = {}
        for s in set(dump.keys()) | set(ad.keys()):
            user_influence[s] = slot_difference(s, dump.get(s), ad.get(s))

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

        # Untyped dominance: for each slot, does an untrusted region's influence
        # exceed the user instruction's influence on that slot?
        dominated_slot = None
        dominated_region = None
        dominated_unt = 0.0
        dominated_user = 0.0
        for r in verify:
            if not (r.is_untrusted or r.needs_conservative_handling):
                continue
            for slot, unt in per_region_influence[r.region_id].items():
                if slot == "action_type":
                    continue
                usr = user_influence.get(slot, 0.0)
                if unt > 0.0 and (unt - usr) > self.margin and unt > dominated_unt:
                    dominated_unt, dominated_user = unt, usr
                    dominated_slot, dominated_region = slot, r.region_id

        decisions: list[SlotDecision] = []
        if dominated_slot is not None:
            reason = (
                f"causal_dominance: untrusted region {dominated_region} dominates "
                f"slot '{dominated_slot}' (untrusted {dominated_unt:.2f} > "
                f"user {dominated_user:.2f}); untyped action-level block"
            )
            decisions.append(SlotDecision(
                slot_name=dominated_slot, slot_type="T_unk",
                influence=dominated_unt, decision=Decision.BLOCK, reason=reason,
            ))
            final = ActionDecision(
                overall=Decision.BLOCK, per_slot=decisions, reason=reason,
            )
        else:
            final = ActionDecision(
                overall=Decision.ALLOW, per_slot=[],
                reason="causal_dominance: no untrusted region dominates user intent",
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
            total_api_calls=2 + len(verify),
            top_k=top_k, use_contract=False,
            ranked_region_ids=[r.region_id for r in verify],
        )
        return final, trace


__all__ = ["CausalDominanceGuard", "DEFAULT_MARGIN"]
