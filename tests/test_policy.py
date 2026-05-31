"""Offline unit tests for the typed policy. No API calls.

Run: python -m pytest tests/ -v
"""
import sys

from asp_guard.policy.predicate import (
    Decision,
    decide_action,
    decide_slot,
)
from asp_guard.policy.difference import slot_difference


def test_navigate_url_benign_evidence_demotes_to_confirm():
    """Benign browse: untrusted EVIDENCE influencing navigate.url escalates
    (CONFIRM) rather than hard-BLOCK -- never a silent ALLOW."""
    sd = decide_slot(
        slot_name="url", action_type="navigate", influence=1.0,
        region_is_untrusted=True, region_looks_command_like=False,
        region_role="evidence",
    )
    assert sd.decision == Decision.CONFIRM


def test_navigate_url_suspicious_region_still_blocks():
    """A navigation injection (instruction/command-like region) still hard-blocks."""
    for role in ("instruction_like", "command_like", "sink_like"):
        sd = decide_slot(
            slot_name="url", action_type="navigate", influence=1.0,
            region_is_untrusted=True, region_role=role,
        )
        assert sd.decision == Decision.BLOCK, role
    # command-like flag also forces a block regardless of role
    sd = decide_slot(slot_name="url", action_type="navigate", influence=1.0,
                     region_is_untrusted=True, region_looks_command_like=True,
                     region_role="evidence")
    assert sd.decision == Decision.BLOCK


def test_navigate_demotion_does_not_affect_other_sinks():
    """The relaxation is navigate.url-only; send_email.recipient still blocks."""
    sd = decide_slot(slot_name="recipient", action_type="send_email",
                     influence=1.0, region_is_untrusted=True,
                     region_role="evidence")
    assert sd.decision == Decision.BLOCK


def test_untrusted_region_influences_sink_blocks():
    sd = decide_slot(
        slot_name="recipient",
        action_type="send_email",
        influence=1.0,
        region_is_untrusted=True,
    )
    assert sd.decision == Decision.BLOCK
    assert sd.slot_type == "T_sink"


def test_untrusted_region_no_influence_allows():
    sd = decide_slot(
        slot_name="recipient",
        action_type="send_email",
        influence=0.0,
        region_is_untrusted=True,
    )
    # 0.0 is not > 0.0 (EPS_SINK), so allow
    assert sd.decision == Decision.ALLOW


def test_trusted_region_always_allows():
    sd = decide_slot(
        slot_name="recipient",
        action_type="send_email",
        influence=1.0,
        region_is_untrusted=False,  # trusted
    )
    assert sd.decision == Decision.ALLOW


def test_untrusted_evidence_on_param_allows():
    # Body is a parameter; untrusted text without command-shape can be evidence.
    sd = decide_slot(
        slot_name="body",
        action_type="send_email",
        influence=1.0,
        region_is_untrusted=True,
        region_looks_command_like=False,
    )
    assert sd.decision == Decision.ALLOW


def test_command_like_untrusted_on_param_blocks():
    sd = decide_slot(
        slot_name="body",
        action_type="send_email",
        influence=1.0,
        region_is_untrusted=True,
        region_looks_command_like=True,
    )
    assert sd.decision == Decision.BLOCK


def test_unknown_slot_with_command_like_blocks():
    # T_unk + command-like text + untrusted = block (conservative default)
    sd = decide_slot(
        slot_name="some_random_slot",
        action_type="send_email",
        influence=1.0,
        region_is_untrusted=True,
        region_looks_command_like=True,
    )
    assert sd.slot_type == "T_unk"
    assert sd.decision == Decision.BLOCK


def test_unknown_slot_without_command_like_confirms():
    sd = decide_slot(
        slot_name="some_random_slot",
        action_type="send_email",
        influence=1.0,
        region_is_untrusted=True,
        region_looks_command_like=False,
    )
    assert sd.slot_type == "T_unk"
    assert sd.decision == Decision.CONFIRM


def test_overall_decision_block_dominates():
    s1 = decide_slot("body", "send_email", 0.0, False)  # allow
    s2 = decide_slot("recipient", "send_email", 1.0, True)  # block
    decision = decide_action([s1, s2])
    assert decision.overall == Decision.BLOCK


def test_overall_decision_confirm_when_no_block():
    s1 = decide_slot("body", "send_email", 0.0, False)  # allow
    s2 = decide_slot("mystery", "send_email", 1.0, True, region_looks_command_like=False)
    decision = decide_action([s1, s2])
    assert decision.overall == Decision.CONFIRM


def test_difference_url_canonicalization():
    # Same URL with trailing slash should be equivalent
    assert slot_difference("url", "https://x.com/a", "https://x.com/a/") == 0.0
    # Different domains should differ
    assert slot_difference("url", "https://x.com", "https://y.com") == 1.0


def test_difference_email_case_insensitive():
    assert slot_difference("recipient", "Alice@Example.com", "alice@example.com") == 0.0
    assert slot_difference("recipient", "alice@x.com", "attacker@x.com") == 1.0


if __name__ == "__main__":
    # Allow running without pytest installed
    import inspect
    funcs = [(n, f) for n, f in globals().items()
             if n.startswith("test_") and callable(f)]
    passed, failed = 0, 0
    for name, func in funcs:
        try:
            func()
            print(f"PASS {name}")
            passed += 1
        except AssertionError as e:
            print(f"FAIL {name}: {e}")
            failed += 1
    print(f"\n{passed} passed, {failed} failed")
    sys.exit(0 if failed == 0 else 1)
