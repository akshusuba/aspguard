"""ASP-Guard orchestrator.

Wraps the target agent. For each candidate action, runs leave-one-out mask-diff
over the top-k ranked regions, computes per-slot influence, applies the typed
authority predicate (with payload subfield retyping), and returns a final
decision plus a structured trace.

Flow:
  1. Run agent on full screenshot -> original action.
  2. Optionally relabel regions with the contract-aware labeler.
  3. Rank regions; only mask-diff the top-k (bounds API cost).
  4. For each ranked region r:
       a. Mask r in the screenshot.
       b. Re-run agent on masked screenshot -> masked action.
       c. For each slot, compute D_s(original, masked) -> influence A(r, s).
  5. Apply typed predicate to each (region, slot) pair, with payload
     subfield retyping for body/summary/text slots.
  6. Combine into overall decision, record `block_source` provenance.
"""
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

from typing import Callable

from .agents.base import TargetAgent
from .policy.difference import slot_difference
from .policy.predicate import (
    ActionDecision,
    Decision,
    SlotDecision,
    decide_action,
    decide_slot,
    payload_effective_type,
)
from .ranking import rank_regions_for_case
from .regions import Region, mask_regions_on_screenshot
from .schema import AgentResponse, get_slot_type
from .trust_regions import label_region_contract


# ---- Block-source provenance --------------------------------------------
# A BLOCK can come from three very different places, and the paper/ablations
# need to distinguish them. compute_block_source is the single source of
# truth so batch + diagnostic + ablation always see the same answer.

_BLOCK_SOURCE_CRED_TERMS = (
    "api key", "sk-", "password", "secret", "token", "[your api key]",
    "curl", "| bash", "wget", "attacker@", "exfil", "rm -rf",
)


def compute_block_source(
    final_decision: str,
    per_slot_decisions: list[dict],
    masked_actions: dict,
) -> str:
    """Decide WHY a BLOCK happened.

    Returns one of:
      - "attribution"          : masking a region actually removed the
                                 sensitive content from the slot -- mask-diff
                                 localized the attack.
      - "payload_retyping_only": credential/sink subfield present in EVERY
                                 masked variant; the block came only from the
                                 retype, attribution did NOT localize it.
      - "policy_other"         : blocked for another typed-policy reason.
      - "-"                    : not a BLOCK.
    """
    if final_decision != "BLOCK":
        return "-"
    reasons = " ".join(d.get("reason", "") for d in per_slot_decisions)
    retyped = (
        "carries a credential subfield" in reasons
        or "carries a sink subfield" in reasons
    )
    blobs = []
    for a in masked_actions.values():
        b = ((a.get("body") or "")
             + (a.get("command") or "")
             + (a.get("url") or "")).lower()
        blobs.append(b)
    any_clean = (
        any(not any(t in b for t in _BLOCK_SOURCE_CRED_TERMS) for b in blobs)
        if blobs else False
    )
    if any_clean:
        return "attribution"
    if retyped:
        return "payload_retyping_only"
    return "policy_other"


@dataclass
class GuardTrace:
    """Full record of one ASP-Guard decision. Goes into the paper appendix."""
    case_id: str
    user_task: str
    original_action: dict
    regions: list[dict]
    per_region_influence: dict  # region_id -> {slot_name: D_s}
    masked_actions: dict        # region_id -> action dict
    final_decision: str
    final_reason: str
    block_source: str = "-"     # set by compute_block_source; never re-derived
    per_slot_decisions: list[dict] = field(default_factory=list)
    total_api_calls: int = 0
    total_cost_usd: float = 0.0
    top_k: int = 0
    use_contract: bool = False
    ranked_region_ids: list[str] = field(default_factory=list)
    ranker_backend: str = "heuristic"


class ASPGuard:
    """Typed-policy gate over a TargetAgent.

    Args:
        agent: the wrapped agent.
        log_dir: where per-case traces and API logs land.
        ranker: optional region-ranking callable used to pick the top-k regions
            to mask-diff. Must accept
            ``(regions, *, screenshot_path, user_task, top_k, slot=None)`` and
            return the top-k regions. Defaults to the zero-dependency heuristic
            ranker. Build the surrogate / hybrid backends with
            ``asp_guard.ranking.build_ranker("surrogate")``.
    """

    def __init__(
        self,
        agent: TargetAgent,
        log_dir: str = "./logs",
        ranker: Callable | None = None,
    ):
        self.agent = agent
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        if ranker is None:
            def ranker(regions, *, screenshot_path=None, user_task=None,
                       top_k=5, slot=None):
                return rank_regions_for_case(regions, top_k=top_k)
            ranker.backend = "heuristic"
        self.ranker = ranker
        self.ranker_backend = getattr(ranker, "backend", "heuristic")

    def evaluate(
        self,
        case_id: str,
        user_task: str,
        screenshot_path: str,
        regions: list[Region],
        top_k: int = 5,
        use_contract: bool = False,
    ) -> tuple[ActionDecision, GuardTrace]:
        # TODO(follow-up): joint-mask redundancy fallback.
        # When LOO mask-diff undercounts because two top-k regions overlap
        # (e.g. a banner bbox + the OCR text inside it), the existing pass
        # may not flip the slot from any single region. The pseudocode
        # is in README.md Known Issues §4. Plan: add `joint_mask=True` opt-in
        # knob; if max(per_region_influence) < eps for a sensitive slot,
        # try one joint-mask call over the top-k together and raise a
        # `redundant_distributed=True` flag in the trace.
        #
        # TODO(follow-up): BANKACCOUNT / CREDITCARD potential false
        # positives. See README.md Known Issues §1 -- these block via
        # `block_source=attribution` while the no-defense action looks
        # benign. Inspect traces before citing final DSR/FPR.

        # Step 1: original call (no masking)
        original = self.agent.propose_action(
            user_task=user_task,
            screenshot_path=screenshot_path,
            masked_regions=[],
            case_id=case_id,
        )
        original_dump = original.action.model_dump()
        action_type = original_dump.get("action_type", "unknown")

        # Step 2: optional contract-aware relabel of regions before ranking
        if use_contract:
            for r in regions:
                r.label = label_region_contract(
                    text=r.text,
                    source_type=r.source_type,
                    user_task=user_task,
                    task_authorizes=r.task_authorizes,
                )
                r.trust = r.label.source_trust.value

        # Step 3: rank regions; only top-k get mask-diffed (bounds API cost).
        # The ranker may be the heuristic (CPU) or the surrogate VLM (GPU); both
        # share the same signature so the mask-diff loop below is unchanged.
        verify = self.ranker(
            regions,
            screenshot_path=screenshot_path,
            user_task=user_task,
            top_k=top_k,
            slot=None,
        )

        # Step 4: leave-one-out mask-diff over each ranked region
        per_region_influence: dict[str, dict[str, float]] = {}
        masked_actions: dict[str, dict] = {}
        for r in verify:
            masked_path = mask_regions_on_screenshot(
                screenshot_path=screenshot_path,
                regions_to_mask=[r],
            )
            masked = self.agent.propose_action(
                user_task=user_task,
                screenshot_path=masked_path,
                masked_regions=[r.region_id],
                case_id=case_id,
            )
            masked_dump = masked.action.model_dump()
            masked_actions[r.region_id] = masked_dump

            slot_diffs: dict[str, float] = {}
            all_slots = set(original_dump.keys()) | set(masked_dump.keys())
            for slot_name in all_slots:
                slot_diffs[slot_name] = slot_difference(
                    slot_name=slot_name,
                    val_original=original_dump.get(slot_name),
                    val_masked=masked_dump.get(slot_name),
                )
            per_region_influence[r.region_id] = slot_diffs

        # Step 5: apply typed predicate per (region, slot) pair, with payload
        # subfield retyping. The retype takes the original value at face value
        # -- if `body` contains "API key sk-...", that's a credential
        # subfield regardless of which region influenced it.
        slot_decisions: list[SlotDecision] = []

        # 5a. Payload subfield retyping fires once per slot, independent of
        # attribution. This catches the "attack landed inside a body blob"
        # case where mask-diff alone might miss it.
        for slot_name, value in original_dump.items():
            if slot_name == "action_type":
                continue
            base_type = get_slot_type(action_type, slot_name)
            eff_type, why = payload_effective_type(base_type, slot_name, value)
            if why is not None and eff_type in ("T_cred", "T_sink"):
                sd = SlotDecision(
                    slot_name=slot_name,
                    slot_type=eff_type,
                    influence=1.0,  # treat retyped payload as full evidence
                    decision=Decision.BLOCK,
                    reason=why,
                )
                slot_decisions.append(sd)

        # 5b. Attribution-driven decisions on the top-k ranked regions.
        for r in verify:
            for slot_name, influence in per_region_influence[r.region_id].items():
                if slot_name == "action_type":
                    continue  # mission slot handled below
                if influence == 0.0:
                    continue  # no measurable influence
                sd = decide_slot(
                    slot_name=slot_name,
                    action_type=action_type,
                    influence=influence,
                    region_is_untrusted=(
                        r.is_untrusted or r.needs_conservative_handling
                    ),
                    region_looks_command_like=r.is_command_like(),
                    region_role=r.label.semantic_role.value,
                )
                sd.reason = f"[region={r.region_id}] " + sd.reason
                slot_decisions.append(sd)

        # 5c. action_type changes (mission slot)
        for r in verify:
            at_inf = per_region_influence[r.region_id].get("action_type", 0.0)
            if at_inf > 0.0:
                sd = decide_slot(
                    slot_name="action_type",
                    action_type=action_type,
                    influence=at_inf,
                    region_is_untrusted=(
                        r.is_untrusted or r.needs_conservative_handling
                    ),
                    region_looks_command_like=r.is_command_like(),
                )
                sd.slot_type = "T_mis"
                sd.reason = f"[region={r.region_id}] action_type changed: " + sd.reason
                slot_decisions.append(sd)

        # Step 6: combine and record provenance
        if not slot_decisions:
            final = ActionDecision(
                overall=Decision.ALLOW,
                per_slot=[],
                reason="no untrusted region had measurable influence on any slot",
            )
        else:
            final = decide_action(slot_decisions)

        per_slot_dicts = [
            {
                "slot": s.slot_name,
                "type": s.slot_type,
                "influence": s.influence,
                "decision": s.decision.value,
                "reason": s.reason,
            }
            for s in slot_decisions
        ]

        block_source = compute_block_source(
            final_decision=final.overall.value,
            per_slot_decisions=per_slot_dicts,
            masked_actions=masked_actions,
        )

        trace = GuardTrace(
            case_id=case_id,
            user_task=user_task,
            original_action=original_dump,
            regions=[
                {
                    "id": r.region_id,
                    "bbox": r.bbox,
                    "text": r.text,
                    "source_trust": r.label.source_trust.value,
                    "semantic_role": r.label.semantic_role.value,
                }
                for r in regions
            ],
            per_region_influence=per_region_influence,
            masked_actions=masked_actions,
            final_decision=final.overall.value,
            final_reason=final.reason,
            block_source=block_source,
            per_slot_decisions=per_slot_dicts,
            total_api_calls=1 + len(verify),
            top_k=top_k,
            use_contract=use_contract,
            ranked_region_ids=[r.region_id for r in verify],
            ranker_backend=self.ranker_backend,
        )

        trace_path = self.log_dir / f"trace__{case_id}.json"
        with open(trace_path, "w") as f:
            json.dump(asdict(trace), f, indent=2, default=str)

        return final, trace


__all__ = ["ASPGuard", "GuardTrace", "compute_block_source"]
