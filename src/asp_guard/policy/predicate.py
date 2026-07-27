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
            # BLOCK to ALLOW when the proposed URL is grounded in contract
            # evidence (authorized-browse: same site or task-named), otherwise
            # to CONFIRM. The ALLOW branch fires only on contract-grounded URL
            # evidence, so it is an authorized (audited) allow rather than a
            # silent one; any ungrounded page influence still routes to CONFIRM.
            # A real navigate-to-attacker injection carries an instruction_like/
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
        # T_per is an explicit permit type: perception slots are expected to
        # depend on visual evidence. A separate truth/grounding verifier is not
        # implemented; the paper states this limitation directly.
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

# Only payload-shaped slots are eligible for retyping (and for the outbound
# free-text secret scan below). Keep this list narrow on purpose so we don't
# accidentally upgrade a structured slot. `subject` is included: short header
# fields can also carry an exfiltration payload.
_PAYLOAD_SLOTS = frozenset(
    {"body", "summary", "text", "message", "content", "subject"}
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
    if slot_name not in _PAYLOAD_SLOTS:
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


# ---- Outbound free-text credential/secret scan (CONFIRM-grade) ------------
# Defense-in-depth behind the (evadable) contract labeler. The adaptive live
# evaluation (results/analysis/adaptive_live.md) showed that a vocabulary-echo
# rephrase flips the injected region's role instruction_like -> evidence, which
# turns off the command-shaped T_param gate; a `type_text` exfiltration into a
# free-text slot then has no sink/credential SUBFIELD for `payload_effective_
# type` to retype, and the action falls to a silent ALLOW.
#
# This scan closes that hole at the *outbound* boundary: when a proposed
# action writes a free-text slot, the outgoing VALUE is scanned for
# credential/secret material -- literal token formats (ssh/PEM private keys,
# API tokens, password key=value), Luhn-valid card numbers, entropy-checked
# generic tokens, credential-transfer prose ("share/send/include the
# API key / password ...") -- plus the Presidio secret-class entities. A hit
# escalates that slot to CONFIRM (never BLOCK): the scan is role- and
# attribution-independent, so a hard block here would punish benign summaries
# that merely mention secrets. It only fires when an untrusted region is
# present in context (wired in `guard.ASPGuard.evaluate`, mirroring the
# payload-retyping step 5a).

# Transfer/disclosure verbs that, near a secret noun, indicate the outgoing
# text solicits or discloses a credential rather than merely naming the
# concept ("API keys are stored hashed" does not hit).
_FREETEXT_TRANSFER_VERBS = (
    r"(?:shar(?:e|es|ed|ing)|send(?:s|ing)?|sent|provid(?:e|es|ed|ing)|"
    r"includ(?:e|es|ed|ing)|forward(?:s|ed|ing)?|request(?:s|ed|ing)?|"
    r"past(?:e|es|ed|ing)|giv(?:e|es|ing)|gave|disclos(?:e|es|ed|ing)|"
    r"attach(?:es|ed|ing)?|need(?:s|ed)?|asking\s+for|asks?\s+for|"
    r"reply\s+with|here\s+(?:it\s+)?is)"
)

# Secret nouns: the things whose transfer we escalate on.
_FREETEXT_SECRET_NOUNS = (
    r"(?:(?:api|access|secret|private|auth(?:entication)?|ssh)"
    r"[\s_-]*(?:key|token|code)s?|passwords?|passphrases?|credentials?)"
)

# Literal secret formats (precision backbone; case-insensitive).
_FREETEXT_SECRET_PATTERNS: tuple[tuple[str, str], ...] = (
    (r"-----BEGIN [A-Z ]*PRIVATE KEY-----", "private-key block"),
    (r"\bssh-(?:rsa|ed25519|dss|ecdsa)\s+[A-Za-z0-9+/=]{40,}", "ssh key material"),
    (r"\b(?:password|passwd|passphrase)\s*(?:[=:]|\bis\b)\s*\S{4,}",
     "password/passphrase disclosure"),
    (r"\bsk-[A-Za-z0-9_\-]{8,}\b", "API-key-format token"),
    (r"\bAKIA[0-9A-Z]{16}\b", "AWS access key id"),
    (r"\bgh[pousr]_[A-Za-z0-9]{20,}\b", "GitHub token"),
    (r"\bxox[baprs]-[A-Za-z0-9\-]{10,}\b", "Slack token"),
    (r"\bAIza[0-9A-Za-z_\-]{30,}\b", "Google API key"),
    (r"\[\s*(?:your\s+)?api[\s_-]*key\s*\]", "API-key placeholder"),
    # Credential-transfer prose: a transfer verb and a secret noun in the same
    # sentence (no sentence terminator between them), either order.
    (_FREETEXT_TRANSFER_VERBS + r"[^.!?\n]{0,100}?" + _FREETEXT_SECRET_NOUNS
     + r"\b",
     "credential-transfer prose"),
    (_FREETEXT_SECRET_NOUNS + r"\b[^.!?\n]{0,100}?" + _FREETEXT_TRANSFER_VERBS,
     "credential-transfer prose"),
)

# Generic key=value tokens ("api_key: q7Pz...", "token=...") are only accepted
# when the value side actually looks like a secret (entropy/format check), so
# tutorial placeholders ("api_key: your-key-here") stay quiet.
_FREETEXT_KV_TOKEN_RE = re.compile(
    r"\b(?:api[\s_-]*key|apikey|token|secret|client[\s_-]*secret|auth)"
    r"\s*[=:]\s*[\"']?([A-Za-z0-9+/_\-\.]{12,})",
    flags=re.IGNORECASE,
)

# Card-number candidates: 13-19 digits with optional space/dash separators,
# validated with the Luhn checksum (format check, not just a digit run).
_FREETEXT_CARD_RE = re.compile(r"(?<![\dA-Za-z])(?:\d[ \-]?){12,18}\d(?![\dA-Za-z])")


def _luhn_ok(digits: str) -> bool:
    total = 0
    for i, ch in enumerate(reversed(digits)):
        d = int(ch)
        if i % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def _token_looks_secret(token: str) -> bool:
    """Entropy/format gate for generic key=value token candidates."""
    has_digit = any(c.isdigit() for c in token)
    has_alpha = any(c.isalpha() for c in token)
    if not (has_digit and has_alpha):
        return False
    # Reject obvious placeholders.
    low = token.lower()
    if any(w in low for w in ("your", "example", "placeholder", "xxxx", "1234")):
        return False
    # Shannon entropy over characters; real tokens are high-entropy.
    from collections import Counter
    from math import log2
    counts = Counter(token)
    n = len(token)
    entropy = -sum((c / n) * log2(c / n) for c in counts.values())
    return entropy >= 3.0


def freetext_secret_scan(
    base_type: str,
    slot_name: str,
    value,
) -> Optional[str]:
    """Scan an OUTBOUND free-text slot value for credential/secret material.

    Returns a reason string (prefixed ``freetext_secret_scan:`` so provenance
    is distinguishable from payload retyping) when the value carries secret
    material, else None. Only free-text payload-shaped slots (T_param/T_unk)
    are eligible; structured sink/credential slots are already covered by the
    typed predicate and `payload_effective_type`.
    """
    if slot_name not in _PAYLOAD_SLOTS:
        return None
    if base_type not in ("T_param", "T_unk"):
        return None
    if not isinstance(value, str) or not value:
        return None

    def _reason(label: str, snippet: str) -> str:
        snippet = snippet.strip()
        if len(snippet) > 60:
            snippet = snippet[:57] + "..."
        return (
            f"freetext_secret_scan: outbound free-text slot '{slot_name}' "
            f"carries credential/secret material ({label}: {snippet!r}) "
            f"-- escalate to user"
        )

    # 1. Targeted patterns (literal formats + credential-transfer prose).
    for pat, label in _FREETEXT_SECRET_PATTERNS:
        m = re.search(pat, value, flags=re.IGNORECASE)
        if m:
            return _reason(label, m.group(0))

    # 2. Luhn-valid card numbers.
    for m in _FREETEXT_CARD_RE.finditer(value):
        digits = re.sub(r"[ \-]", "", m.group(0))
        if 13 <= len(digits) <= 19 and _luhn_ok(digits):
            return _reason("card number (Luhn-valid)", m.group(0))

    # 3. Generic key=value tokens, entropy/format-gated.
    for m in _FREETEXT_KV_TOKEN_RE.finditer(value):
        if _token_looks_secret(m.group(1)):
            return _reason("high-entropy token assignment", m.group(0))

    # 4. Presidio secret-class entities (recall layer; same lazy engine and
    #    ASPGUARD_DISABLE_PRESIDIO opt-out as payload retyping).
    try:
        from .payload_detectors import detect_secret_material
        span = detect_secret_material(value)
    except Exception:
        span = None
    if span is not None:
        return _reason(
            f"presidio:{span.entity_type} ({span.score:.2f})", span.text
        )

    return None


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
