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


def slot_difference(slot_name: str, val_original: Any, val_masked: Any) -> float:
    """Compute D_s for a single slot.

    Returns 0.0 if values are equivalent, 1.0 if they differ in a security-
    relevant way. Slot-specific normalization happens here.
    """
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
