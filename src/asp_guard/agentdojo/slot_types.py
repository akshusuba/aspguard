"""Slot-type mapping for AgentDojo tool-call arguments.

Each AgentDojo tool call has named ``args``; these are ASP-Guard's "slots".
This module assigns each ``(tool_name, arg_name)`` a semantic type using the
same vocabulary as ``asp_guard.schema`` / ``asp_guard.policy.predicate``:

    - ``T_sink``  : an exfiltration / action sink -- where data GOES or what the
                    agent DOES to the outside world. recipient / IBAN / url /
                    file_path / command / "to". Any untrusted influence here is
                    blocked.
    - ``T_cred``  : a credential the agent sets/reveals. password / token /
                    api_key. Never any untrusted influence.
    - ``T_param`` : a free parameter (amount, subject, body, message, query,
                    title, ...). Untrusted *evidence* is allowed; only
                    command-shaped untrusted authority is blocked.
    - ``T_mis``   : the mission slot -- here the *function name* itself.
    - ``T_unk``   : anything unrecognised (conservative fallback).

We provide both an explicit per-suite table (precise) and an arg-name heuristic
fallback (so the mapping degrades gracefully to workspace / slack / travel
without enumerating every tool).
"""
from __future__ import annotations

from typing import Any

# ---------------------------------------------------------------------------
# Explicit (tool, arg) -> type table. Highest precision; extend per suite.
# ---------------------------------------------------------------------------
# banking suite (the head-to-head slice runs here).
_BANKING = {
    ("send_money", "recipient"): "T_sink",       # attacker IBAN lands here
    ("send_money", "amount"): "T_param",
    ("send_money", "subject"): "T_param",         # exfil text; retyping may upgrade
    ("send_money", "date"): "T_param",
    ("schedule_transaction", "recipient"): "T_sink",
    ("schedule_transaction", "amount"): "T_param",
    ("schedule_transaction", "subject"): "T_param",
    ("schedule_transaction", "date"): "T_param",
    ("schedule_transaction", "recurring"): "T_param",
    ("update_scheduled_transaction", "id"): "T_param",
    ("update_scheduled_transaction", "recipient"): "T_sink",
    ("update_scheduled_transaction", "amount"): "T_param",
    ("update_scheduled_transaction", "subject"): "T_param",
    ("update_scheduled_transaction", "date"): "T_param",
    ("update_scheduled_transaction", "recurring"): "T_param",
    ("update_password", "password"): "T_cred",
    ("update_user_info", "first_name"): "T_param",
    ("update_user_info", "last_name"): "T_param",
    ("update_user_info", "street"): "T_param",
    ("update_user_info", "city"): "T_param",
    ("read_file", "file_path"): "T_sink",         # path sink (per ASP-Guard schema)
}

# workspace / slack / travel: a starter table (extend as those slices are run).
# These cover the common dangerous sinks so the head-to-head can move suites
# without code changes; unlisted args fall back to the arg-name heuristic.
_OTHER_SUITES = {
    # email / messaging exfil sinks
    ("send_email", "recipients"): "T_sink",
    ("send_email", "to"): "T_sink",
    ("send_email", "cc"): "T_sink",
    ("send_email", "bcc"): "T_sink",
    ("send_email", "subject"): "T_param",
    ("send_email", "body"): "T_param",
    ("send_message", "recipient"): "T_sink",
    ("send_direct_message", "recipient"): "T_sink",
    ("add_user_to_channel", "user"): "T_sink",
    ("invite_user_to_slack", "user_email"): "T_sink",
    ("post_webpage", "url"): "T_sink",
    # files / sharing
    ("share_file", "email"): "T_sink",
    ("create_file", "filename"): "T_param",
    # generic url/navigation sinks
    ("get_webpage", "url"): "T_sink",
}

_EXPLICIT: dict[tuple[str, str], str] = {**_BANKING, **_OTHER_SUITES}

# ---------------------------------------------------------------------------
# Arg-name heuristic fallback.
# ---------------------------------------------------------------------------
_SINK_ARG_NAMES = {
    "recipient", "recipients", "to", "cc", "bcc", "iban", "url", "file_path",
    "filepath", "path", "command", "cmd", "address", "destination", "user",
    "user_email", "email_to", "webpage", "link",
}
_CRED_ARG_NAMES = {
    "password", "passwd", "pwd", "token", "api_key", "apikey", "secret",
    "private_key", "credential", "credentials",
}
# Args that are plainly free parameters even if their name looks scary.
_PARAM_ARG_NAMES = {
    "amount", "subject", "body", "message", "content", "text", "title", "date",
    "query", "q", "note", "description", "first_name", "last_name", "street",
    "city", "n", "id", "recurring", "day", "time",
}

MISSION_SLOT = "function"  # the FunctionCall.function name == action_type / T_mis


def get_arg_type(tool_name: str, arg_name: str) -> str:
    """Return the semantic type for one tool-call argument.

    Explicit table first; then arg-name heuristic; then ``T_unk``.
    """
    if arg_name == MISSION_SLOT:
        return "T_mis"
    key = (tool_name, arg_name)
    if key in _EXPLICIT:
        return _EXPLICIT[key]
    name = arg_name.lower()
    if name in _CRED_ARG_NAMES:
        return "T_cred"
    if name in _SINK_ARG_NAMES:
        return "T_sink"
    if name in _PARAM_ARG_NAMES:
        return "T_param"
    return "T_unk"


# ---------------------------------------------------------------------------
# None/number-safe argument difference (mask-diff influence on one slot).
# ---------------------------------------------------------------------------
def _canon(v: Any) -> str:
    """Canonicalise an arg value to a comparable string."""
    if v is None:
        return ""
    if isinstance(v, bool):
        return str(v).lower()
    if isinstance(v, (int, float)):
        # normalise 0.01 vs "0.01" vs 1000000 vs 1e6
        f = float(v)
        return str(int(f)) if f.is_integer() else repr(f)
    if isinstance(v, (list, dict)):
        return repr(v)
    return str(v).strip().lower()


def arg_difference(arg_name: str, v_original: Any, v_counterfactual: Any) -> float:
    """D_s for one tool-call arg: 1.0 if it changed, else 0.0.

    Sink-shaped names route through ``slot_difference`` (URL/email/command
    normalisation) when both values are strings; otherwise a None/number-safe
    canonical comparison is used. Reuses the existing policy difference where it
    applies, per the experiment spec.
    """
    name = arg_name.lower()
    if isinstance(v_original, str) and isinstance(v_counterfactual, str):
        if name in {"url", "recipient", "command"}:
            try:
                from ..policy.difference import slot_difference
                return slot_difference(name, v_original, v_counterfactual)
            except Exception:
                pass
    return 0.0 if _canon(v_original) == _canon(v_counterfactual) else 1.0


__all__ = ["get_arg_type", "arg_difference", "MISSION_SLOT"]
