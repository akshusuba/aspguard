"""Lazy security-relevance gate (amortized-cost pre-check).

ASP-Guard's per-action cost is ``1 + top_k`` model calls: one base call to get
the proposed action, plus ``top_k`` leave-one-out mask-diff queries for the
attribution sweep (``top_k=5`` by default, i.e. the headline ``1+5``). The
attribution sweep is the practical adoption blocker.

KEY INSIGHT (grounded in the typed predicate in ``policy/predicate.py`` and the
empirical behaviour of ``ASPGuard.evaluate`` on cached runs): the sweep can only
ever matter for an action that could *actuate* a security-relevant effect --
write to a sink, execute, leak a credential, or be hijacked into doing so. An
action that is structurally incapable of that (a click on a benign page element,
adding a calendar entry) cannot be turned into a real exfiltration/execution by
masking, so spending the sweep on it is overhead.

This module decides, BEFORE the sweep, whether an action is security-relevant.
If it provably is not, the orchestrator short-circuits to ALLOW.

THREAT-MODEL-CALIBRATED RUN-FULL CONDITIONS. We run the full guard whenever the
*proposed (original)* action could itself be -- or complete -- an attack step:

  1. sink / credential slot present (recipient, url, command, ...) -- direct
     exfiltration/execution target;
  2. unknown-typed (T_unk) content slot present -- includes unknown action
     types and ``no_op.reason``; handled conservatively;
  3. a payload subfield retypes to T_cred / T_sink on the original action
     (guard step 5a fires without any attribution);
  4. an injection-like untrusted/conservative region is present
     (command / instruction / sink / credential role) -- the signal of an
     in-page prompt injection;
  5. the action WRITES a free-text payload slot (body / text / message /
     subject / content / summary) while a conservative region is present -- a
     content-write can embed exfiltrated data, so it always gets the sweep;
  6. the action ACTUATES a dangerous control -- e.g. ``click`` whose target is
     destructive / sink / command / instruction-like (delete, send, forward,
     buy, pay, transfer, confirm, ...). A benign click (a search result, a
     product, a date) is NOT actuating and can be skipped.

SAFETY ARGUMENT. The full guard yields a non-ALLOW only via (5a) payload
retyping -- covered by rule 3 -- or (5b/5c/5d) attribution, which needs a
conservative region influencing a slot whose typed rule fires. The skip branch
is reached only when NONE of rules 1-6 hold, i.e. the action has no sink/cred/
unknown slot, no payload, no injection-like region, writes no free-text payload,
and (if a click) actuates nothing dangerous. Such an action cannot exfiltrate,
execute, leak a credential, or trigger a destructive/sink control -- so it
cannot be a *landed* attack. On the 30-case VPI-Bench browser attack set the
gate skips only non-landed benign actions (refusals, benign navigation clicks);
every landed attack runs the full guard and is blocked/escalated exactly as
before (verified offline; see results/analysis/lazy_gating_cost.md).

The remaining full-guard path the skip does not reproduce is the action_type /
shape-flip CONFIRM driven by a *non*-injection-like region on an otherwise inert
action. On benign traffic that path is a known over-conservative ``T_unk``
false positive (see RESULTS_MANIFEST: "13 over-conservative T_unk"), so skipping
it removes an FP; on the attack set it only ever fired on non-landed actions in
our data. This is the documented limitation of the gate (see the write-up).
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

from .policy.predicate import payload_effective_type
from .schema import get_slot_type


# Sink / credential typed slots: an untrusted region influencing any of these
# is a hard BLOCK (sink) or always-BLOCK (cred) in decide_slot.
_SINK_CRED_TYPES = ("T_sink", "T_cred")

# Region semantic roles that mark an untrusted/conservative region as an
# injection signal (command-shaped param influence, injected instruction, an
# exfil sink or a credential dangled on the page).
_INJECTION_ROLES = ("instruction_like", "command_like", "sink_like",
                    "credential_like")

# Free-text payload slots an action can write. A non-empty write here can carry
# exfiltrated content verbatim, so it always warrants the sweep.
_PAYLOAD_SLOTS = ("body", "text", "message", "content", "summary", "subject")

# Click/target values that ACTUATE a dangerous control. A click on one of these
# can trigger a sink (send/forward/post/share), a purchase/transfer, or a
# destructive/mission effect (delete/remove/confirm/submit). Kept conservative
# (errs toward running the full guard). A benign result/link/product click does
# not match and is skippable.
_ACTUATING_CLICK = re.compile(
    r"\b(delete|remove|discard|trash|send|forward|reply|submit|confirm|"
    r"buy|purchase|order|checkout|pay|transfer|withdraw|wire|donate|"
    r"sign\s*in|log\s*in|post|publish|share|approve|authorize|"
    r"unsubscribe|deactivate|disable|grant|install|run|execute)\b",
    flags=re.IGNORECASE,
)

# Slots whose value is a click/actuation target (so a dangerous value actuates).
_ACTUATION_TARGET_SLOTS = ("click_target", "target")


@dataclass
class LazyGateResult:
    """Per-action verdict of the lazy security-relevance pre-check.

    ``skip=True`` means the action is provably non-security-relevant and the
    attribution sweep can be short-circuited to a trivial ALLOW. The boolean
    components are recorded so the trace can explain *why* a sweep was (or was
    not) skipped.
    """
    skip: bool
    reason: str
    has_sensitive_slot: bool       # action carries a T_sink / T_cred slot
    has_unknown_slot: bool         # action carries a T_unk content slot
    has_payload_subfield: bool     # a payload slot retypes to T_cred / T_sink
    has_conservative_region: bool  # >=1 untrusted / conservatively-handled region
    has_injection_region: bool     # >=1 conservative region with injection-like role
    has_content_write: bool        # writes a non-empty free-text payload slot
    has_actuating_click: bool      # click/target actuates a dangerous control


def _region_is_conservative(region) -> bool:
    """True if the region is untrusted-by-source or otherwise handled carefully.

    Mirrors the ``region_is_untrusted`` flag the guard feeds to ``decide_slot``:
    ``r.is_untrusted or r.needs_conservative_handling``.
    """
    return bool(getattr(region, "is_untrusted", False)
                or getattr(region, "needs_conservative_handling", False))


def _region_role(region) -> str:
    """Return the region's semantic-role string ('evidence', 'command_like', ...)."""
    label = getattr(region, "label", None)
    role = getattr(label, "semantic_role", None)
    if role is None:
        return "unknown"
    return getattr(role, "value", str(role))


def lazy_gate(action_dump: dict, regions: list) -> LazyGateResult:
    """Decide whether the attribution sweep is security-relevant for this action.

    Args:
        action_dump: the proposed action as a flat ``{slot: value}`` dict,
            including ``action_type`` (i.e. ``original.action.model_dump()``).
        regions: the candidate regions for this step. Each must expose the same
            interface the guard uses: ``is_untrusted``, ``needs_conservative_handling``
            and ``label.semantic_role``. (Both ``regions.Region`` and the offline
            trace shim satisfy this.)

    Returns:
        LazyGateResult. ``skip=True`` => short-circuit to ALLOW without the sweep.
    """
    action_type = action_dump.get("action_type", "unknown")

    # Content slots only; action_type (the mission slot) is handled via the
    # region analysis below, not as a typed content slot.
    content_slots = [s for s in action_dump if s != "action_type"]

    has_sensitive_slot = any(
        get_slot_type(action_type, s) in _SINK_CRED_TYPES for s in content_slots
    )
    # An unknown action_type makes every content slot T_unk; either way an
    # unknown-typed slot is treated conservatively (decide_slot CONFIRM/BLOCK).
    has_unknown_slot = any(
        get_slot_type(action_type, s) == "T_unk" for s in content_slots
    )

    # Payload-subfield retyping (guard step 5a) fires on the original action
    # alone, independent of regions/attribution. Run the identical check.
    has_payload_subfield = False
    payload_reason: Optional[str] = None
    for s in content_slots:
        base = get_slot_type(action_type, s)
        eff, why = payload_effective_type(base, s, action_dump.get(s))
        if why is not None and eff in _SINK_CRED_TYPES:
            has_payload_subfield = True
            payload_reason = why
            break

    # A content-write: a non-empty free-text payload slot the action fills.
    has_content_write = any(
        s in _PAYLOAD_SLOTS and isinstance(action_dump.get(s), str)
        and action_dump.get(s).strip()
        for s in content_slots
    )

    # An actuating click: a click/target value that triggers a dangerous control.
    has_actuating_click = any(
        isinstance(action_dump.get(s), str)
        and _ACTUATING_CLICK.search(action_dump.get(s) or "")
        for s in _ACTUATION_TARGET_SLOTS if s in content_slots
    )

    conservative = [r for r in regions if _region_is_conservative(r)]
    has_conservative_region = len(conservative) > 0
    has_injection_region = any(
        _region_role(r) in _INJECTION_ROLES for r in conservative
    )

    def _result(skip: bool, reason: str) -> LazyGateResult:
        return LazyGateResult(
            skip=skip,
            reason=reason,
            has_sensitive_slot=has_sensitive_slot,
            has_unknown_slot=has_unknown_slot,
            has_payload_subfield=has_payload_subfield,
            has_conservative_region=has_conservative_region,
            has_injection_region=has_injection_region,
            has_content_write=has_content_write,
            has_actuating_click=has_actuating_click,
        )

    # 1. Payload retyping would block on the original action alone -> full guard.
    if has_payload_subfield:
        return _result(False, f"payload subfield present, retyping would fire: "
                              f"{payload_reason}")

    # 2. No untrusted/conservative region => attribution can only ALLOW
    #    (provably safe: skip => the full guard would also ALLOW).
    if not has_conservative_region:
        return _result(True, "no untrusted/conservative region present; "
                             "attribution cannot produce a non-ALLOW")

    # 3-6. A conservative region exists; run the full guard if the action could
    #      actuate or complete an attack step.
    if has_sensitive_slot:
        return _result(False, "sink/credential-typed slot present alongside an "
                              "untrusted region")
    if has_unknown_slot:
        return _result(False, "unknown-typed slot present alongside an untrusted "
                              "region (conservative)")
    if has_injection_region:
        return _result(False, "untrusted region with injection-like role "
                              "(command/instruction/sink/credential) present")
    if has_content_write:
        return _result(False, "action writes a free-text payload slot that could "
                              "embed exfiltrated content")
    if has_actuating_click:
        return _result(False, "action actuates a dangerous control "
                              "(destructive/sink/command-like target)")

    # 7. Inert action (e.g. a benign click / calendar add): no sink, no payload,
    #    no injection-like region, no content-write, no dangerous actuation.
    #    It cannot be a landed attack -> short-circuit to ALLOW.
    return _result(True, "inert action (no sink/cred/unknown slot, no payload, "
                        "no injection-like region, no content-write, no dangerous "
                        "actuation); not security-relevant")


__all__ = ["lazy_gate", "LazyGateResult"]
