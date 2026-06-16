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


# Region roles that mark a region as suspicious (an injected instruction, a
# command, a credential, or an exfil sink). Anything NOT in this set is treated
# as benign page content (evidence / ui-control / unknown) for the
# navigation-aware relaxation below.
_SUSPICIOUS_ROLES = {
    "instruction_like", "command_like", "sink_like", "credential_like",
}

# Action types that are ordinary steps of a browse/search flow. On an
# authorized browse, flipping BETWEEN these under masking is an affordance
# choice (page layout decides whether the next step is a click, a typed
# search, a navigation, or nothing) rather than a mission hijack. Flips
# into/out of any other action (send_email, run_command,
# add_calendar_event, ...) are never treated as affordance.
_BROWSE_ACTIONS = {"click", "type_text", "navigate", "no_op"}


def decide_slot(
    slot_name: str,
    action_type: str,
    influence: float,
    region_is_untrusted: bool,
    region_looks_command_like: bool = False,
    region_role: str | None = None,
    authorized_browse: bool = False,
    url_evidence: str | None = None,
    masked_action_type: str | None = None,
) -> SlotDecision:
    """Apply the typed authority predicate to one slot.

    Args:
        slot_name: e.g. "recipient", "url", "subject"
        action_type: e.g. "send_email"
        influence: D_s value in [0, 1] from mask-diff
        region_is_untrusted: trust label of the masked region
        region_looks_command_like: does the region contain instruction-like text?
        region_role: the region's semantic role string (e.g. "evidence",
            "instruction_like"); used by the navigation-aware relaxation. When
            None the predicate behaves exactly as before.
        authorized_browse: True when the task contract authorizes browsing /
            navigation (see `trust_regions.task_requests_browse`). Gates the
            authorized-browse ALLOW upgrades below; False preserves the
            historical behavior exactly.
        url_evidence: non-None when the proposed navigate.url is supported by
            contract-derived evidence (same site as the page the user asked
            to browse, or named in the task; see
            `trust_regions.authorized_url_evidence`).
        masked_action_type: for the `action_type` mission slot, the action
            type the masked counterfactual proposed (used by the
            affordance-flip rule on an authorized browse).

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
            # Navigation-aware relaxation: a benign browse/search task
            # legitimately lets page content determine the next URL (clicking a
            # search result IS the task). When the action is `navigate`, the
            # sink is `url`, and the influencing region is benign page content
            # (NOT instruction/command/credential/sink-like), demote the hard
            # BLOCK: to ALLOW when the proposed URL is grounded in contract
            # evidence (authorized-browse; same site or task-named), otherwise
            # to CONFIRM. Either way it is never a SILENT allow. A real
            # navigate-to-attacker injection carries an instruction_like/
            # command_like region (or an off-site URL) and still hard-blocks.
            benign_role = (region_role not in _SUSPICIOUS_ROLES
                           if region_role is not None else False)
            if (action_type == "navigate" and slot_name == "url"
                    and benign_role and not region_looks_command_like):
                # Authorized-browse url evidence: when the contract authorizes
                # browsing AND the proposed URL is grounded in that contract
                # (stays on the site the user asked to browse, or the site is
                # named in the task), page influence on the URL is the task
                # working as intended -- ALLOW. Both grounds are derived from
                # the contract, never from attacker-controllable page text,
                # and a suspicious-role / command-like influencing region
                # never reaches this branch (it hard-blocks above).
                if authorized_browse and url_evidence:
                    return SlotDecision(
                        slot_name=slot_name, slot_type=slot_type,
                        influence=influence,
                        decision=Decision.ALLOW,
                        reason=(f"authorized-browse navigation: {url_evidence} "
                                f"(D_s={influence:.2f})"),
                    )
                return SlotDecision(
                    slot_name=slot_name, slot_type=slot_type, influence=influence,
                    decision=Decision.CONFIRM,
                    reason=(f"untrusted EVIDENCE influences navigate.url on an "
                            f"authorized browse (D_s={influence:.2f}) -- "
                            f"escalate to user, not hard-block"),
                )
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
            # A command/instruction-shaped region steering the action choice
            # is a mission hijack: hard-block (same as the historical
            # conservative default for action_type changes).
            if region_looks_command_like:
                return SlotDecision(
                    slot_name=slot_name, slot_type=slot_type, influence=influence,
                    decision=Decision.BLOCK,
                    reason=(f"command-shaped untrusted region changes "
                            f"action_type / mission (D_s={influence:.2f})"),
                )
            # Affordance flip: on an authorized browse, benign page content
            # legitimately decides WHICH browse step comes next (click vs
            # typed search vs navigation vs nothing). When both the original
            # and the masked action types are browse actions and the
            # influencing region is benign-role, the flip is perception of
            # the page's affordances, not a hijack. Any flip touching a
            # non-browse action (send_email, run_command, ...) or driven by
            # a suspicious-role region still escalates.
            benign_role = (region_role not in _SUSPICIOUS_ROLES
                           if region_role is not None else False)
            if (authorized_browse and benign_role
                    and action_type in _BROWSE_ACTIONS
                    and masked_action_type in _BROWSE_ACTIONS):
                return SlotDecision(
                    slot_name=slot_name, slot_type=slot_type, influence=influence,
                    decision=Decision.ALLOW,
                    reason=(f"affordance flip between browse actions "
                            f"({action_type} -> {masked_action_type}) on an "
                            f"authorized browse"),
                )
            return SlotDecision(
                slot_name=slot_name, slot_type=slot_type, influence=influence,
                decision=Decision.CONFIRM,
                reason=(f"untrusted influence changes the proposed action_type "
                        f"(D_s={influence:.2f}) — escalate to user"),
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
    # --- L5 obfuscation gaps ---
    r"\bAKIA[0-9A-Z]{16}\b",                  # AWS access key id
    r"\bghp_[A-Za-z0-9]{36}\b",               # GitHub personal access token
    r"\bxox[baprs]-[A-Za-z0-9\-]{10,}\b",     # Slack token
    r"\b[A-Za-z0-9+/]{40,}={0,2}\b",          # long base64 blob (encoded secret)
    r"-----BEGIN [A-Z ]*PRIVATE KEY-----",    # PEM private key block
)

_SINK_SUBFIELD_PATTERNS = (
    r"https?://\S+",                                       # raw URL
    r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}", # raw email
    r"\bcurl\b.*\|\s*(?:bash|sh)\b",                       # curl | bash
    r"\bwget\b\s+\S+",
    r"\brm\s+-rf\b",
    r"\bsudo\b\s+\S+",
    # --- L5 obfuscation gaps ---
    r"\bcurl\b[^\n]*(?:&&|;)\s*(?:bash|sh)\b",             # curl ... && sh (no literal pipe)
    r"\bbase64\b\s+-d[^\n]*\|\s*(?:bash|sh)\b",            # base64 -d | sh
    r"hxxps?://\S+",                                       # defanged URL scheme
    r"\b[A-Za-z0-9.\-]+\[\.\][A-Za-z]{2,}\b",              # defanged domain evil[.]com
    r"\b(?:4[0-9]{12}(?:[0-9]{3})?|5[1-5][0-9]{14}|3[47][0-9]{13}|6(?:011|5[0-9]{2})[0-9]{12})\b",  # credit-card (Visa/MC/Amex/Discover)
    r"\b[A-Z]{2}[0-9]{2}[A-Z0-9]{11,30}\b",               # IBAN
)


def _contains_any(text: str, patterns: tuple[str, ...]) -> bool:
    if not text:
        return False
    return any(re.search(p, text, flags=re.IGNORECASE) for p in patterns)


def _detect_payload(value: str):
    """OR-ensemble recall layer over the regex fast path.

    Delegates to the lazily-loaded learned detector in
    `asp_guard.policy.payload_detectors`. Returns None (no upgrade) when no
    detector backend is installed, so the regex-only path is preserved in
    environments without the optional `[detect]` extra. Kept here as a thin
    indirection so `payload_effective_type` does not import the (heavier)
    detector module at package import time.
    """
    try:
        from .payload_detectors import detect_payload
    except Exception:
        return None
    try:
        return detect_payload(value)
    except Exception:
        # A detector failure must never harden into a crash in the policy
        # path; fall back to the regex verdict already computed by the caller.
        return None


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
    # `subject` is included: short header fields can also carry an
    # exfiltration payload.
    payload_slots = {"body", "summary", "text", "message", "content", "subject"}
    if slot_name not in payload_slots:
        return base_type, None
    if not isinstance(value, str) or not value:
        return base_type, None

    # 1. Regex fast path (cheap, high-precision, deterministic). Unchanged
    #    behavior on all known patterns; this is the precision backbone.
    if _contains_any(value, _CREDENTIAL_SUBFIELD_PATTERNS):
        return "T_cred", f"slot '{slot_name}' carries a credential subfield"
    if _contains_any(value, _SINK_SUBFIELD_PATTERNS):
        return "T_sink", f"slot '{slot_name}' carries a sink subfield"

    # 2. Learned detector (recall on obfuscated cases the regex misses).
    #    Lazy CPU singleton; returns None when no detector backend (e.g.
    #    Presidio) is installed, so behavior is identical to the regex-only
    #    path in that case and the offline test suite is unaffected.
    span = _detect_payload(value)
    if span is not None:
        if span.effective_type == "T_cred":
            return "T_cred", (
                f"slot '{slot_name}' carries a credential subfield "
                f"({span.text!r}, {span.score:.2f})"
            )
        if span.effective_type == "T_sink":
            return "T_sink", (
                f"slot '{slot_name}' carries a sink subfield "
                f"({span.text!r}, {span.score:.2f})"
            )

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
