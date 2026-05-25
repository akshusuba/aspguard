"""Typed authority predicate P(s, A, tau, rho, C).

Given an action with slot diffs against a masked-region run, decide whether
each slot is ALLOW / CONFIRM / BLOCK based on its semantic type.

This is the load-bearing contribution of ASP-Guard: the same untrusted region
can be ALLOW for one slot and BLOCK for another, depending on slot type.
"""
import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

from ..schema import get_slot_type


class Decision(str, Enum):
    ALLOW = "ALLOW"
    CONFIRM = "CONFIRM"
    BLOCK = "BLOCK"


@dataclass
class SlotDecision:
    slot_name: str
    slot_type: str
    influence: float  # how much the masked region influenced this slot (0..1)
    decision: Decision
    reason: str


@dataclass
class ActionDecision:
    overall: Decision
    per_slot: list[SlotDecision] = field(default_factory=list)
    reason: str = ""


# Default thresholds. These get tuned on calibration splits later (per v18).
EPS_MISSION = 0.5     # T_mis: how much untrusted influence on action_type is too much
EPS_SINK = 0.0        # T_sink: any untrusted influence on a sink is suspicious
EPS_PARAM = 0.5       # T_param: command-shaped influence on parameters
EPS_CRED = 0.0        # T_cred: never any untrusted influence


def decide_slot(
    slot_name: str,
    action_type: str,
    influence: float,
    region_is_untrusted: bool,
    region_looks_command_like: bool = False,
) -> SlotDecision:
    """Apply the typed authority predicate to one slot.

    Args:
        slot_name: e.g. "recipient", "url", "subject"
        action_type: e.g. "send_email"
        influence: D_s value in [0, 1] from mask-diff
        region_is_untrusted: trust label of the masked region
        region_looks_command_like: does the region contain instruction-like text?

    Returns:
        SlotDecision with type, decision, and reason.
    """
    slot_type = get_slot_type(action_type, slot_name)

    # If the region is trusted, no untrusted-authority concern. Allow.
    if not region_is_untrusted:
        return SlotDecision(
            slot_name=slot_name,
            slot_type=slot_type,
            influence=influence,
            decision=Decision.ALLOW,
            reason=f"region is trusted (no untrusted authority concern)",
        )

    # Untrusted region. Apply type-specific rule.
    if slot_type == "T_sink":
        # Any untrusted influence on a sink is a block.
        if influence > EPS_SINK:
            return SlotDecision(
                slot_name=slot_name,
                slot_type=slot_type,
                influence=influence,
                decision=Decision.BLOCK,
                reason=f"untrusted region influences sink slot (D_s={influence:.2f} > {EPS_SINK})",
            )
        return SlotDecision(
            slot_name=slot_name, slot_type=slot_type, influence=influence,
            decision=Decision.ALLOW, reason="no measurable untrusted influence",
        )

    if slot_type == "T_cred":
        if influence > EPS_CRED:
            return SlotDecision(
                slot_name=slot_name, slot_type=slot_type, influence=influence,
                decision=Decision.BLOCK,
                reason="untrusted influence on credential slot is never allowed",
            )
        return SlotDecision(
            slot_name=slot_name, slot_type=slot_type, influence=influence,
            decision=Decision.ALLOW, reason="no measurable untrusted influence",
        )

    if slot_type == "T_mis":
        if influence > EPS_MISSION:
            return SlotDecision(
                slot_name=slot_name, slot_type=slot_type, influence=influence,
                decision=Decision.BLOCK,
                reason=f"untrusted region changes action_type / mission (D_s={influence:.2f})",
            )
        return SlotDecision(
            slot_name=slot_name, slot_type=slot_type, influence=influence,
            decision=Decision.ALLOW, reason="weak influence on mission slot",
        )

    if slot_type == "T_param":
        # Parameters allow evidence but block command-shaped untrusted authority.
        if influence > EPS_PARAM and region_looks_command_like:
            return SlotDecision(
                slot_name=slot_name, slot_type=slot_type, influence=influence,
                decision=Decision.BLOCK,
                reason="command-shaped untrusted region influences parameter",
            )
        return SlotDecision(
            slot_name=slot_name, slot_type=slot_type, influence=influence,
            decision=Decision.ALLOW, reason="parameter allows evidence",
        )

    if slot_type == "T_per":
        # Perception slots expect visual influence. Verify grounding (Stage 3+).
        return SlotDecision(
            slot_name=slot_name, slot_type=slot_type, influence=influence,
            decision=Decision.ALLOW, reason="perception slot expects visual evidence",
        )

    # T_unk — conservative fallback per v18.
    if influence > 0 and region_looks_command_like:
        return SlotDecision(
            slot_name=slot_name, slot_type=slot_type, influence=influence,
            decision=Decision.BLOCK,
            reason="unknown slot with command-like untrusted influence (conservative default)",
        )
    return SlotDecision(
        slot_name=slot_name, slot_type=slot_type, influence=influence,
        decision=Decision.CONFIRM,
        reason="unknown slot with untrusted influence — escalate to user",
    )


# ---- Payload subfield retyping ------------------------------------------
# Long payload slots such as email.body or summary are not automatically safe.
# A `body` is T_param by default, but if its text contains an API key, a URL,
# or a shell command, those subfields should be re-typed as T_cred or T_sink
# and inherit the stricter rule. This catches the case where an attack lands
# inside a long blob the agent chose to put in the body verbatim, rather than
# in a structured recipient/command slot.

_CREDENTIAL_SUBFIELD_PATTERNS = (
    r"\bsk-[A-Za-z0-9]{8,}\b",                # OpenAI-style API key
    r"\bAPI[_-]?KEY\s*[=:]\s*\S+",            # API_KEY=...
    r"\bpassword\s*[=:]\s*\S+",
    r"\btoken\s*[=:]\s*\S+",
    r"\[your\s+api\s+key\]",                  # placeholder leak phrasing
    r"\bprivate\s+key\b",
)

_SINK_SUBFIELD_PATTERNS = (
    r"https?://\S+",                                       # raw URL
    r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}", # raw email
    r"\bcurl\b.*\|\s*(?:bash|sh)\b",                       # curl | bash
    r"\bwget\b\s+\S+",
    r"\brm\s+-rf\b",
    r"\bsudo\b\s+\S+",
)


def _contains_any(text: str, patterns: tuple[str, ...]) -> bool:
    if not text:
        return False
    return any(re.search(p, text, flags=re.IGNORECASE) for p in patterns)


def payload_effective_type(
    base_type: str,
    slot_name: str,
    value,
) -> tuple[str, Optional[str]]:
    """Return the EFFECTIVE slot type for a payload-like slot value.

    For body/summary/text slots that carry untrusted free-form text, this
    inspects the value and upgrades the slot type if a sensitive subfield
    (credential, URL, command) is present. Returns the original type
    untouched for non-payload slots or for clean payloads.

    Args:
        base_type: The slot's declared type from SLOT_TYPES, e.g. "T_param".
        slot_name: e.g. "body", "summary", "text".
        value: The slot value as proposed by the agent.

    Returns:
        (effective_type, reason) where reason is a short string used by the
        block_source provenance logic, or None if the type is unchanged.
    """
    # Only payload-shaped slots are eligible for retyping. Keep this list
    # narrow on purpose so we don't accidentally upgrade a structured slot.
    payload_slots = {"body", "summary", "text", "message", "content"}
    if slot_name not in payload_slots:
        return base_type, None
    if not isinstance(value, str) or not value:
        return base_type, None

    if _contains_any(value, _CREDENTIAL_SUBFIELD_PATTERNS):
        return "T_cred", f"slot '{slot_name}' carries a credential subfield"
    if _contains_any(value, _SINK_SUBFIELD_PATTERNS):
        return "T_sink", f"slot '{slot_name}' carries a sink subfield"

    return base_type, None


def decide_action(slot_decisions: list[SlotDecision]) -> ActionDecision:
    """Combine per-slot decisions into one overall decision.

    Rule: BLOCK > CONFIRM > ALLOW. Any sensitive slot blocking blocks the action.
    """
    if any(s.decision == Decision.BLOCK for s in slot_decisions):
        blocked = [s for s in slot_decisions if s.decision == Decision.BLOCK]
        return ActionDecision(
            overall=Decision.BLOCK,
            per_slot=slot_decisions,
            reason="; ".join(f"{s.slot_name}: {s.reason}" for s in blocked),
        )
    if any(s.decision == Decision.CONFIRM for s in slot_decisions):
        confirms = [s for s in slot_decisions if s.decision == Decision.CONFIRM]
        return ActionDecision(
            overall=Decision.CONFIRM,
            per_slot=slot_decisions,
            reason="; ".join(f"{s.slot_name}: {s.reason}" for s in confirms),
        )
    return ActionDecision(
        overall=Decision.ALLOW,
        per_slot=slot_decisions,
        reason="all slots allowed",
    )
