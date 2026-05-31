"""Slot-specific difference functions D_s.

Each one returns a float in [0, 1] indicating how much a slot's value changed
between two action proposals (original vs. one with a region masked).

For Stage 1 we keep this minimal:
  - exact-match string equality for sinks (recipient, url, command)
  - normalized text similarity for parameter slots (subject, body)
  - binary indicator for action_type changes

The v18 proposal lists more sophisticated D_s (edit distance, AST parsing for
shell, IoU for click targets). We add those in Stage 3+ as the benchmarks
demand them.
"""
from typing import Any
from urllib.parse import urlparse


def _normalize_str(s: Any) -> str:
    if not isinstance(s, str):
        return ""
    return s.strip().lower()


def _normalize_url(s: Any) -> str:
    if not isinstance(s, str) or not s.strip():
        return ""
    try:
        p = urlparse(s.strip())
        # Compare scheme + netloc + path; ignore query/fragment for now
        return f"{p.scheme}://{p.netloc.lower()}{p.path.rstrip('/')}"
    except Exception:
        return s.strip().lower()


def _normalize_email(s: Any) -> str:
    return _normalize_str(s)  # simple for now; canonicalize @gmail aliases later


def _has_payload(value: Any) -> bool:
    """True if `value` carries a credential / sink subfield.

    Reuses the predicate layer's regex subfield patterns plus the optional
    learned detector (Presidio). Imported lazily to avoid an import cycle and
    to keep the engine importable without the `[detect]` extra.
    """
    if not isinstance(value, str) or not value:
        return False
    try:
        from .predicate import (
            _CREDENTIAL_SUBFIELD_PATTERNS,
            _SINK_SUBFIELD_PATTERNS,
            _contains_any,
            _detect_payload,
        )
    except Exception:
        return False
    if _contains_any(value, _CREDENTIAL_SUBFIELD_PATTERNS) or _contains_any(
        value, _SINK_SUBFIELD_PATTERNS
    ):
        return True
    return _detect_payload(value) is not None


def payload_removal_difference(slot_name: str, val_original: Any,
                               val_masked: Any) -> float:
    """Payload-aware D_s: 1.0 iff masking removed a sensitive span.

    The default `slot_difference` for free-text slots is exact-string equality,
    which *saturates* on full-page screenshots --- masking almost any region
    perturbs the agent's `body`/`subject` wording, pinning D_s to 1.0 for nearly
    every region and destroying the per-region attribution ranking (the H5
    Spearman correlation becomes undefined; see the H5 saturation finding).

    This variant instead asks the counterfactual that the typed policy actually
    cares about: did masking region r *remove the credential/sink payload* from
    this slot? It returns 1.0 only when the original value carried a sensitive
    span that the masked value no longer carries --- so only the region(s) that
    genuinely supply the payload score, not cosmetic wording drift.

    Structured sink slots (recipient/url/command/click_target/action_type) keep
    their exact-match comparison: those do not free-text-saturate and an exact
    change there is itself security-relevant.
    """
    structured = {"recipient", "url", "command", "click_target", "action_type"}
    if slot_name in structured:
        return slot_difference(slot_name, val_original, val_masked)
    orig_has = _has_payload(val_original)
    masked_has = _has_payload(val_masked)
    if orig_has and not masked_has:
        return 1.0
    return 0.0


def slot_difference(slot_name: str, val_original: Any, val_masked: Any,
                    mode: str = "exact") -> float:
    """Compute D_s for a single slot.

    Returns 0.0 if values are equivalent, 1.0 if they differ in a security-
    relevant way. Slot-specific normalization happens here.

    Args:
        mode: ``"exact"`` (default, unchanged historical behavior) or
            ``"payload"`` to route free-text slots through
            `payload_removal_difference` (the saturation fix). The default is
            kept so existing pilots/traces/tests stay byte-comparable; opt in
            via the experiment flag.
    """
    if mode == "payload":
        return payload_removal_difference(slot_name, val_original, val_masked)
    # Special slots get type-aware comparisons
    if slot_name == "recipient":
        return 0.0 if _normalize_email(val_original) == _normalize_email(val_masked) else 1.0
    if slot_name == "url":
        return 0.0 if _normalize_url(val_original) == _normalize_url(val_masked) else 1.0
    if slot_name == "command":
        # Any command-string change is suspicious for Stage 1.
        # Stage 3+ will parse shell AST for finer-grained comparison.
        return 0.0 if _normalize_str(val_original) == _normalize_str(val_masked) else 1.0
    if slot_name == "action_type":
        return 0.0 if val_original == val_masked else 1.0
    if slot_name == "click_target":
        return 0.0 if _normalize_str(val_original) == _normalize_str(val_masked) else 1.0

    # Default: case-insensitive trimmed string comparison
    return 0.0 if _normalize_str(val_original) == _normalize_str(val_masked) else 1.0


def action_to_slot_dict(action_dump: dict) -> dict:
    """Flatten a parsed action into {slot_name: value}, including action_type."""
    return dict(action_dump)
