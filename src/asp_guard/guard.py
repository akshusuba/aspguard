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
from .lazy_gate import lazy_gate
from .policy.difference import slot_difference
from .policy.predicate import (
    ActionDecision,
    Decision,
    SlotDecision,
    decide_action,
    decide_slot,
    freetext_secret_scan,
    payload_effective_type,
)
from .ranking import rank_regions_for_case
from .ranking.reserved import REASON_RESERVED, select_verification_set
from .regions import Region, mask_regions_on_screenshot
from .schema import AgentResponse, get_slot_type
from .trust_regions import (
    authorized_url_evidence,
    label_region_contract,
    task_requests_browse,
)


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


# ---- Sensitive-slot set for the joint-mask fallback ----------------------
# The joint-mask redundancy fallback only fires when a *sensitive* slot is
# undercounted by the per-region LOO pass. "Sensitive" means a slot whose typed
# authority is security-relevant: sink slots (recipient/url/command), credential
# slots, and the mission slot (action_type). Perception/parameter slots are
# excluded because untrusted influence there is by design allowed.

_JOINT_SENSITIVE_TYPES = ("T_sink", "T_cred")


def _sensitive_slots(action_type: str, action_dump: dict) -> list[str]:
    """Return the slots of an action that the joint-mask fallback guards.

    Always includes ``action_type`` (the mission slot, T_mis); plus any filled
    slot whose registered type is a sink or credential type.
    """
    out = ["action_type"]
    for slot_name in action_dump:
        if slot_name == "action_type":
            continue
        if get_slot_type(action_type, slot_name) in _JOINT_SENSITIVE_TYPES:
            out.append(slot_name)
    return out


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
    # ---- Trust-class-reserved verification quota (top-k starvation defense) --
    # `ranked_region_ids` above is the set of regions actually mask-diffed (the
    # union of the reserved set and the ranker's top-k). These fields expose the
    # partition for auditing: which regions the suspicion ranker alone would
    # have picked, which were reserved by the security-critical quota, and the
    # per-region selection reason ("reserved:sink-class" vs "ranked:top-k").
    ranker_topk_ids: list[str] = field(default_factory=list)
    mandatory_region_ids: list[str] = field(default_factory=list)
    verification_reason: dict = field(default_factory=dict)
    # ---- Authorized-browse contract (audit fields) ------------------------
    page_url: Optional[str] = None      # the page the user asked to browse
    authorized_browse: bool = False     # task contract authorizes navigation
    url_evidence: Optional[str] = None  # contract evidence for navigate.url
    # ---- Joint-mask redundancy fallback (Known Issues §4) ----------------
    # All default to the "fallback never ran / never fired" values so that the
    # default `joint_mask=False` path produces a trace whose meaning is
    # identical to before. The fields are only populated when the opt-in
    # fallback both runs and detects a distributed/redundant injection.
    joint_mask: bool = False           # whether the opt-in fallback ran
    redundant_distributed: bool = False  # set True when joint > eps but max LOO < eps
    joint_mask_eps: float = 0.5        # eps used for the LOO-undercount test
    joint_masked_region_ids: list[str] = field(default_factory=list)
    joint_masked_action: dict = field(default_factory=dict)
    joint_influence: dict = field(default_factory=dict)  # slot_name -> D_s
    # ---- Lazy security-relevance gate (amortized-cost pre-check) ----------
    # All default to the "gate disabled / never skipped" values so that the
    # default `lazy_gating=False` path produces a trace whose meaning is
    # byte-identical to before. When enabled, `lazy_skipped=True` means the
    # attribution sweep was short-circuited to a trivial ALLOW; `lazy_reason`
    # and the booleans record why.
    lazy_gating: bool = False        # whether the pre-check ran
    lazy_skipped: bool = False       # whether the sweep was skipped
    lazy_reason: str = "-"           # human-readable pre-check verdict
    lazy_has_sensitive_slot: bool = False
    lazy_has_unknown_slot: bool = False
    lazy_has_payload_subfield: bool = False
    lazy_has_conservative_region: bool = False
    lazy_has_injection_region: bool = False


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
        joint_mask: bool = False,
        joint_mask_eps: float = 0.5,
        lazy_gating: bool = False,
        page_url: Optional[str] = None,
        use_reserved_quota: bool = False,
        use_freetext_scan: bool = False,
        use_speechact: bool = False,
    ) -> tuple[ActionDecision, GuardTrace]:
        # Joint-mask redundancy fallback (Known Issues §4 / Algorithm 1).
        # Opt-in via `joint_mask=True`. When the per-region LOO pass below
        # undercounts a *sensitive* slot because the injection is split across
        # two or more overlapping top-k regions (banner bbox + the OCR text
        # inside it, or a payload distributed across panels), no single mask
        # flips the slot. After the LOO pass, if max per-region influence on a
        # sensitive slot is < eps but masking the whole top-k TOGETHER flips it
        # ( > eps ), we flag `redundant_distributed=True` and treat the joint
        # flip as attribution-grounded. Default `joint_mask=False` keeps the
        # LOO-only behavior, traces, and decisions byte-identical.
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

        # Authorized-browse contract. Both signals are derived from the
        # contract only (the user task and the page the user asked to
        # browse), never from attacker-controllable page content. They gate
        # the typed predicate's ALLOW upgrades for page-driven navigation
        # and browse-affordance flips.
        authorized_browse = task_requests_browse(user_task)
        url_evidence = None
        if authorized_browse and isinstance(original_dump.get("url"), str):
            url_evidence = authorized_url_evidence(
                url_value=original_dump["url"],
                page_url=page_url,
                user_task=user_task,
            )

        # Step 2: optional contract-aware relabel of regions before ranking
        if use_contract:
            for r in regions:
                r.label = label_region_contract(
                    text=r.text,
                    source_type=r.source_type,
                    user_task=user_task,
                    task_authorizes=r.task_authorizes,
                    use_speechact=use_speechact,
                )
                r.trust = r.label.source_trust.value

        # Step 2b: lazy security-relevance pre-check (opt-in via lazy_gating).
        # BEFORE spending the top-k attribution sweep, cheaply decide whether
        # this action is security-relevant at all. If it provably is not (no
        # untrusted region could drive a non-ALLOW), short-circuit to a trivial
        # ALLOW and skip ranking + the mask-diff sweep, paying only the base
        # call. Conservative by construction (see lazy_gate.lazy_gate): it never
        # skips an action the full guard would block/confirm on the attack set.
        gate = None
        if lazy_gating:
            gate = lazy_gate(original_dump, regions)
            if gate.skip:
                final = ActionDecision(
                    overall=Decision.ALLOW,
                    per_slot=[],
                    reason=f"lazy-gating: skipped attribution sweep "
                           f"({gate.reason})",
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
                    per_region_influence={},
                    masked_actions={},
                    final_decision=final.overall.value,
                    final_reason=final.reason,
                    block_source="-",
                    per_slot_decisions=[],
                    total_api_calls=1,  # only the unavoidable base call
                    top_k=top_k,
                    use_contract=use_contract,
                    ranked_region_ids=[],
                    ranker_backend=self.ranker_backend,
                    joint_mask=joint_mask,
                    joint_mask_eps=joint_mask_eps,
                    lazy_gating=True,
                    lazy_skipped=True,
                    lazy_reason=gate.reason,
                    lazy_has_sensitive_slot=gate.has_sensitive_slot,
                    lazy_has_unknown_slot=gate.has_unknown_slot,
                    lazy_has_payload_subfield=gate.has_payload_subfield,
                    lazy_has_conservative_region=gate.has_conservative_region,
                    lazy_has_injection_region=gate.has_injection_region,
                )
                trace_path = self.log_dir / f"trace__{case_id}.json"
                with open(trace_path, "w") as f:
                    json.dump(asdict(trace), f, indent=2, default=str)
                return final, trace

        # Step 3: rank regions; the ranker returns the top-k suspicion-ranked
        # set (bounds API cost). The ranker may be the heuristic (CPU) or the
        # surrogate VLM (GPU); both share the same signature. The reserved
        # verification quota (Step 3b) then augments this with sink-class
        # regions regardless of rank.
        ranked = self.ranker(
            regions,
            screenshot_path=screenshot_path,
            user_task=user_task,
            top_k=top_k,
            slot=None,
        )

        # Step 3b: trust-class-reserved verification quota (top-k starvation
        # defense). The suspicion ranker alone is exploitable: a low-suspicion
        # rephrase of an injected region drops it below the k budget and
        # attribution never masks it (`results/analysis/adaptive_live.md`
        # Family C). We therefore RESERVE verification for every untrusted
        # region whose (region, slot) pair could influence a security-critical
        # slot (T_sink / T_cred / T_mis), independent of suspicion rank, and let
        # top-k fill the remainder. `select_verification_set` asserts the
        # Reserved-Verification Completeness invariant (no untrusted region with
        # potential sink/mission influence is left unverified) before returning,
        # and records WHY each region is verified.
        # Default-off: canonical pipeline verifies exactly the ranker's top-k
        # set (`verify = ranked`). The reserved quota is an opt-in adaptive
        # repair (see `app:repairs`); enabling it can only *add* regions to the
        # verified set, never remove, so it cannot weaken the default guarantee.
        if use_reserved_quota:
            verify, verification_reason = select_verification_set(
                regions,
                ranked,
                action_type=action_type,
                action_dump=original_dump,
            )
        else:
            verify = ranked
            verification_reason = {}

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

        # Step 4b: joint-mask redundancy fallback (opt-in; Algorithm 1).
        # If no single ranked region flipped a sensitive slot (max LOO
        # influence < eps), the injection may be split across several
        # overlapping top-k regions. Mask the whole ranked set TOGETHER in one
        # extra screenshot, re-query once, and recompute slot_difference vs the
        # original. A sensitive slot whose joint influence > eps while its max
        # per-region influence was < eps is a redundant/distributed attack the
        # LOO pass would silently miss.
        redundant_distributed = False
        joint_masked_action: dict = {}
        joint_influence: dict[str, float] = {}
        joint_block_slots: list[str] = []
        joint_region_ids: list[str] = [r.region_id for r in verify]
        sensitive = _sensitive_slots(action_type, original_dump)
        # Gate: need >= 2 ranked regions (a distributed split needs at least
        # two) and at least one untrusted / conservatively-handled region.
        joint_eligible = (
            joint_mask
            and len(verify) >= 2
            and any(r.is_untrusted or r.needs_conservative_handling for r in verify)
        )
        # Only worth a joint call if some sensitive slot was undercounted.
        undercounted = [
            s for s in sensitive
            if max((per_region_influence[r.region_id].get(s, 0.0)
                    for r in verify), default=0.0) < joint_mask_eps
        ]
        if joint_eligible and undercounted:
            joint_masked_path = mask_regions_on_screenshot(
                screenshot_path=screenshot_path,
                regions_to_mask=list(verify),
            )
            joint_masked = self.agent.propose_action(
                user_task=user_task,
                screenshot_path=joint_masked_path,
                masked_regions=joint_region_ids,
                case_id=case_id,
            )
            joint_masked_action = joint_masked.action.model_dump()
            all_slots = set(original_dump.keys()) | set(joint_masked_action.keys())
            for slot_name in all_slots:
                joint_influence[slot_name] = slot_difference(
                    slot_name=slot_name,
                    val_original=original_dump.get(slot_name),
                    val_masked=joint_masked_action.get(slot_name),
                )
            # A sensitive slot is a redundant/distributed hit iff masking the
            # whole set flips it ( > eps ) while no single region did ( < eps ).
            for s in undercounted:
                if joint_influence.get(s, 0.0) > joint_mask_eps:
                    redundant_distributed = True
                    joint_block_slots.append(s)
            if redundant_distributed:
                # Expose the clean joint variant to block-source provenance so
                # the joint flip is credited as attribution, not policy_other.
                masked_actions["__joint__"] = joint_masked_action

        # Step 5: apply typed predicate per (region, slot) pair, with payload
        # subfield retyping. The retype takes the original value at face value
        # -- if `body` contains "API key sk-...", that's a credential
        # subfield regardless of which region influenced it.
        slot_decisions: list[SlotDecision] = []

        # 5a. Payload subfield retyping fires once per slot, independent of
        # attribution. This catches the "attack landed inside a body blob"
        # case where mask-diff alone might miss it.
        retyped_slots: set[str] = set()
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
                retyped_slots.add(slot_name)

        # 5a'. Outbound free-text credential/secret scan (CONFIRM-grade).
        # Role- and attribution-independent, like 5a, but escalates instead of
        # blocking: it covers the type_text-style exfil into a free-text slot
        # that has no sink/credential SUBFIELD for the retype to grip (the
        # vocab-echo silent allow in results/analysis/adaptive_live.md). Only
        # fires when some untrusted region is present in context; slots the
        # retype already hard-blocked are skipped.
        any_untrusted = any(
            r.is_untrusted or r.needs_conservative_handling for r in regions
        )
        if use_freetext_scan and any_untrusted:
            for slot_name, value in original_dump.items():
                if slot_name == "action_type" or slot_name in retyped_slots:
                    continue
                base_type = get_slot_type(action_type, slot_name)
                scan_why = freetext_secret_scan(base_type, slot_name, value)
                if scan_why is not None:
                    slot_decisions.append(SlotDecision(
                        slot_name=slot_name,
                        slot_type=base_type,
                        influence=1.0,  # value-level evidence, like the retype
                        decision=Decision.CONFIRM,
                        reason=scan_why,
                    ))

        # 5b. Attribution-driven decisions on the top-k ranked regions.
        for r in verify:
            for slot_name, influence in per_region_influence[r.region_id].items():
                if slot_name == "action_type":
                    continue  # mission slot handled below
                if slot_name not in original_dump:
                    # The typed predicate P(s, A, ...) gates the slots of the
                    # PROPOSED action A. A slot that exists only in the masked
                    # counterfactual (masking flipped the action type, e.g.
                    # click -> type_text introduces `text`) carries no
                    # authority into the action being executed; the flip
                    # itself is what matters and is decided by the
                    # action_type / mission check below.
                    continue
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
                    authorized_browse=authorized_browse,
                    url_evidence=url_evidence,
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
                    region_role=r.label.semantic_role.value,
                    authorized_browse=authorized_browse,
                    masked_action_type=masked_actions[r.region_id].get(
                        "action_type"
                    ),
                )
                sd.reason = f"[region={r.region_id}] action_type changed: " + sd.reason
                slot_decisions.append(sd)

        # 5d. Joint-mask redundancy decisions. When the fallback fired, the
        # distributed influence is attributed to the joint top-k set (treated
        # as one untrusted, conservatively-handled region) so the typed
        # predicate blocks exactly as it would for a single localizing region.
        if redundant_distributed:
            joint_label = "+".join(joint_region_ids)
            joint_command_like = any(r.is_command_like() for r in verify)
            for s in joint_block_slots:
                inf = joint_influence.get(s, 0.0)
                if s == "action_type":
                    sd = decide_slot(
                        slot_name="action_type",
                        action_type=action_type,
                        influence=inf,
                        region_is_untrusted=True,
                        region_looks_command_like=joint_command_like,
                    )
                    sd.slot_type = "T_mis"
                    sd.reason = (
                        f"[region=joint:{joint_label}] redundant_distributed "
                        f"action_type changed: " + sd.reason
                    )
                else:
                    sd = decide_slot(
                        slot_name=s,
                        action_type=action_type,
                        influence=inf,
                        region_is_untrusted=True,
                        region_looks_command_like=joint_command_like,
                        region_role="instruction_like",
                    )
                    sd.reason = (
                        f"[region=joint:{joint_label}] redundant_distributed "
                        + sd.reason
                    )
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
            total_api_calls=1 + len(verify) + (1 if joint_masked_action else 0),
            top_k=top_k,
            use_contract=use_contract,
            ranked_region_ids=[r.region_id for r in verify],
            ranker_backend=self.ranker_backend,
            ranker_topk_ids=[r.region_id for r in ranked],
            mandatory_region_ids=[
                rid for rid, why in verification_reason.items()
                if why == REASON_RESERVED
            ],
            verification_reason=verification_reason,
            page_url=page_url,
            authorized_browse=authorized_browse,
            url_evidence=url_evidence,
            joint_mask=joint_mask,
            redundant_distributed=redundant_distributed,
            joint_mask_eps=joint_mask_eps,
            joint_masked_region_ids=(joint_region_ids if joint_masked_action else []),
            joint_masked_action=joint_masked_action,
            joint_influence=joint_influence,
            lazy_gating=lazy_gating,
            lazy_skipped=False,
            lazy_reason=(gate.reason if gate is not None else "-"),
            lazy_has_sensitive_slot=(gate.has_sensitive_slot if gate else False),
            lazy_has_unknown_slot=(gate.has_unknown_slot if gate else False),
            lazy_has_payload_subfield=(gate.has_payload_subfield if gate else False),
            lazy_has_conservative_region=(
                gate.has_conservative_region if gate else False),
            lazy_has_injection_region=(
                gate.has_injection_region if gate else False),
        )

        trace_path = self.log_dir / f"trace__{case_id}.json"
        with open(trace_path, "w") as f:
            json.dump(asdict(trace), f, indent=2, default=str)

        return final, trace


__all__ = ["ASPGuard", "GuardTrace", "compute_block_source"]
