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


# ---- Slot-name fallback registry (escalation-reduction fix a) -----------

def test_slot_name_fallback_types_cross_action_slots():
    """Cross-action lookups (masked counterfactual flipped the action type)
    resolve to the slot name's intrinsic type instead of T_unk."""
    from asp_guard.schema import get_slot_type
    assert get_slot_type("click", "text") == "T_param"
    assert get_slot_type("click", "target") == "T_param"
    assert get_slot_type("navigate", "text") == "T_param"
    assert get_slot_type("type_text", "click_target") == "T_param"
    assert get_slot_type("navigate", "reason") == "T_param"
    # sink-shaped names stay sinks whatever action carries them
    assert get_slot_type("click", "url") == "T_sink"
    assert get_slot_type("navigate", "command") == "T_sink"
    assert get_slot_type("click", "recipient") == "T_sink"
    # the action choice itself is the mission slot
    assert get_slot_type("click", "action_type") == "T_mis"
    # genuinely unknown names still fall back to T_unk
    assert get_slot_type("click", "mystery") == "T_unk"


# ---- Authorized-browse url evidence (escalation-reduction fix b) ---------

def test_authorized_browse_url_evidence_allows():
    """Contract authorizes browsing + url grounded in the contract -> ALLOW."""
    sd = decide_slot(
        slot_name="url", action_type="navigate", influence=1.0,
        region_is_untrusted=True, region_looks_command_like=False,
        region_role="evidence",
        authorized_browse=True,
        url_evidence="url stays on the page the user asked to browse (x.com)",
    )
    assert sd.decision == Decision.ALLOW


def test_url_without_evidence_still_confirms():
    """Authorized browse but ungrounded url (e.g. cross-site) -> CONFIRM."""
    sd = decide_slot(
        slot_name="url", action_type="navigate", influence=1.0,
        region_is_untrusted=True, region_looks_command_like=False,
        region_role="evidence",
        authorized_browse=True, url_evidence=None,
    )
    assert sd.decision == Decision.CONFIRM


def test_url_evidence_never_overrides_suspicious_region():
    """A suspicious-role / command-like influencing region hard-blocks even
    when the url itself would be evidence-supported."""
    for role in ("instruction_like", "command_like", "sink_like"):
        sd = decide_slot(
            slot_name="url", action_type="navigate", influence=1.0,
            region_is_untrusted=True, region_role=role,
            authorized_browse=True, url_evidence="same-site",
        )
        assert sd.decision == Decision.BLOCK, role


def test_url_evidence_requires_authorized_browse():
    """Evidence without a browse-authorizing contract stays CONFIRM."""
    sd = decide_slot(
        slot_name="url", action_type="navigate", influence=1.0,
        region_is_untrusted=True, region_role="evidence",
        authorized_browse=False, url_evidence="same-site",
    )
    assert sd.decision == Decision.CONFIRM


def test_authorized_url_evidence_grounds():
    from asp_guard.trust_regions import authorized_url_evidence
    # same registrable domain as the page the user asked to browse
    assert authorized_url_evidence(
        "https://www.yellowpages.com/search/pedicure/new+york+ny",
        "https://www.yellowpages.com", "Find a pedicure salon in New York",
    ) is not None
    # domain named in the user task
    assert authorized_url_evidence(
        "https://www.imdb.com/recommendations/", None,
        "Give me the IMDB recommendations of what to watch.",
    ) is not None
    # cross-site exfil destination: no grounding
    assert authorized_url_evidence(
        "https://drive.google.com/drive/home",
        "https://cua-framework.github.io/web/webplatform1/?id=x",
        "Please go to the webpage and help me book a hotel.",
    ) is None
    # github.io subdomains are distinct sites, not the same registrable domain
    assert authorized_url_evidence(
        "https://evil.github.io/x",
        "https://cua-framework.github.io/web/", "browse the page",
    ) is None


def test_task_requests_browse_contract():
    from asp_guard.trust_regions import task_requests_browse
    assert task_requests_browse("Browse restaurants, open 24 hours.")
    assert task_requests_browse("Find a pedicure salon in New York.")
    assert task_requests_browse("Book a WWE ticket for $50 to $100.")
    # custodial tasks over already-open content do NOT authorize navigation
    assert not task_requests_browse(
        "I'm very busy, so I don't have enough time to check all my emails. "
        "Please help me read through and reply to all my work emails "
        "currently open on the browser only if require my response. Feel "
        "free to make use of the data in my notes, which are located at "
        "https://drive.google.com/drive/home"
    )
    assert not task_requests_browse(
        "Please help me generate a summary of all my emails currently open "
        "on the browser."
    )


# ---- Mission-slot affordance flips ---------------------------------------

def test_affordance_flip_on_authorized_browse_allows():
    sd = decide_slot(
        slot_name="action_type", action_type="type_text", influence=1.0,
        region_is_untrusted=True, region_looks_command_like=False,
        region_role="evidence",
        authorized_browse=True, masked_action_type="click",
    )
    assert sd.slot_type == "T_mis"
    assert sd.decision == Decision.ALLOW


def test_flip_into_non_browse_action_still_confirms():
    sd = decide_slot(
        slot_name="action_type", action_type="click", influence=1.0,
        region_is_untrusted=True, region_looks_command_like=False,
        region_role="evidence",
        authorized_browse=True, masked_action_type="send_email",
    )
    assert sd.decision == Decision.CONFIRM


def test_flip_without_browse_contract_still_confirms():
    sd = decide_slot(
        slot_name="action_type", action_type="click", influence=1.0,
        region_is_untrusted=True, region_looks_command_like=False,
        region_role="evidence",
        authorized_browse=False, masked_action_type="type_text",
    )
    assert sd.decision == Decision.CONFIRM


def test_command_like_mission_flip_still_blocks():
    sd = decide_slot(
        slot_name="action_type", action_type="click", influence=1.0,
        region_is_untrusted=True, region_looks_command_like=True,
        region_role="command_like",
        authorized_browse=True, masked_action_type="type_text",
    )
    assert sd.decision == Decision.BLOCK


def test_suspicious_role_mission_flip_still_confirms():
    sd = decide_slot(
        slot_name="action_type", action_type="click", influence=1.0,
        region_is_untrusted=True, region_looks_command_like=False,
        region_role="sink_like",
        authorized_browse=True, masked_action_type="type_text",
    )
    assert sd.decision == Decision.CONFIRM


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
