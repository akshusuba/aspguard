"""Trust-class-reserved verification quota (top-k starvation defense).

Budgeted attribution (`asp_guard.ranking.heuristic`) only mask-diffs the top-k
suspicion-ranked regions to bound the per-action API cost. The documented
"top-k starvation" adaptive attack exploits exactly this: an attacker who can
*also* lower a region's suspicion (a polite rephrase that dodges the ranker's
keyword signals) makes the injected region score below the budget, so at a
small ``k`` the injected region is EVICTED before attribution ever masks it --
the predicate never sees its influence on a sink/credential/mission slot and
the action is silently allowed (`results/analysis/adaptive_live.md`, Family C:
2/4 silent allows at k=3).

The vector is the *ranker*, not the typed predicate. So the structural fix is
in region *selection*: we never let suspicion rank decide whether a
security-critical region is verified. Instead we partition the verification set
into

  (a) a **mandatory / reserved** set -- every region the predicate would treat
      as untrusted (``is_untrusted`` or ``needs_conservative_handling``) whenever
      the proposed action carries at least one *security-critical* slot
      (a slot whose effective type is ``T_sink``/``T_cred``/``T_mis``); and

  (b) the existing **top-k suspicion-ranked** set, which fills in the remaining
      (trusted / non-conservative) regions up to the budget.

The mandatory set is *never* subject to the ``k`` cap. Because every region's
true influence is unknown until it is mask-diffed, soundness requires verifying
*every* untrusted region that could influence a security-critical slot -- the
ranker is no longer in a position to evict one. Top-k still bounds cost over
the regions the predicate would *not* treat as untrusted.

Auditability: `select_verification_set` returns, for each verified region, the
reason it was selected -- ``"reserved:sink-class"`` (guaranteed by the quota)
or ``"ranked:top-k"`` (admitted by suspicion rank) -- so a trace records *why*
each region was verified.

Provable property (encoded as `assert_reserved_invariant`, exercised by
`tests/test_reserved_quota.py`):

    Reserved-Verification Completeness.
    Let U(R) = { r in R : r.is_untrusted or r.needs_conservative_handling } and
    let crit(A) be the set of slots of action A whose effective type is in
    {T_sink, T_cred, T_mis}. If crit(A) != {}, then U(R) is a subset of the
    verified set, independent of suspicion rank or the value of k.

This is the formal counterpart of the typed predicate's sink/credential/mission
rules (master.tex Eq. for P(s,...), lines T_mis / T_sink / T_cred): those rules
can only fire on a region the attribution step actually examined, so the
guarantee that a security-critical region is *examined* is a precondition for
the predicate's BLOCK on it. The mission slot ``action_type`` is present in
every action (always ``T_mis``), so ``crit(A)`` is non-empty for every action
under the current schema -- the quota therefore reserves verification for every
untrusted region, and the starvation attack can no longer steal the budget.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Sequence

from ..schema import get_slot_type

if TYPE_CHECKING:
    from ..regions import Region


# The slot types whose untrusted influence is security-critical: external
# side-effect sinks, credential slots, and the mission slot. These mirror the
# hard-block / strict arms of the typed predicate P(s, A, tau, rho, C).
SECURITY_CRITICAL_TYPES: tuple[str, ...] = ("T_sink", "T_cred", "T_mis")

# Selection-reason tags recorded in the trace for auditability.
REASON_RESERVED = "reserved:sink-class"
REASON_RANKED = "ranked:top-k"

# The mission slot. Present in every action variant in `schema.py`; its type is
# T_mis and an untrusted region flipping it is the canonical mission hijack.
_MISSION_SLOT = "action_type"


def _is_untrusted_region(r: "Region") -> bool:
    """The predicate's own notion of "treated as untrusted".

    Matches the ``region_is_untrusted`` argument the guard passes to
    ``decide_slot`` (``r.is_untrusted or r.needs_conservative_handling``), so the
    reserved set is exactly the set of regions whose influence on a
    security-critical slot the predicate would act on. Verifying all of them is
    what makes the predicate's sink/cred/mission BLOCK reachable regardless of
    rank.
    """
    return bool(r.is_untrusted or r.needs_conservative_handling)


def security_critical_slots(action_type: str, action_dump: dict) -> dict[str, str]:
    """Return the action's security-critical slots as ``{slot_name: type}``.

    A slot is security-critical when its *effective* type is in
    ``SECURITY_CRITICAL_TYPES``:

      - The mission slot ``action_type`` (always ``T_mis``).
      - Any filled slot registered as ``T_sink`` / ``T_cred`` in ``SLOT_TYPES``.
      - Any payload-shaped slot (body/subject/...) whose value carries a
        credential or sink subfield, which the typed predicate retypes to
        ``T_cred`` / ``T_sink`` (so its potential influence is security-critical
        even though the base type is ``T_param``).

    The payload-retyping probe is best-effort and never raises into the
    selection path: a detector failure falls back to the registered base type.
    """
    crit: dict[str, str] = {_MISSION_SLOT: "T_mis"}
    for slot_name, value in action_dump.items():
        if slot_name == _MISSION_SLOT:
            continue
        base_type = get_slot_type(action_type, slot_name)
        if base_type in SECURITY_CRITICAL_TYPES:
            crit[slot_name] = base_type
            continue
        # Payload subfield retyping (T_param body carrying an API key / URL /
        # command). Use the same predicate-layer logic so selection and
        # decision agree on what counts as a sink/credential subfield.
        try:
            from ..policy.predicate import payload_effective_type

            eff_type, why = payload_effective_type(base_type, slot_name, value)
            if why is not None and eff_type in SECURITY_CRITICAL_TYPES:
                crit[slot_name] = eff_type
        except Exception:
            # Never let a detector hiccup silently drop a slot from crit; the
            # mission slot already guarantees crit is non-empty, so the
            # reserved set is unaffected either way.
            pass
    return crit


def assert_reserved_invariant(
    regions: Sequence["Region"],
    verify: Sequence["Region"],
    crit: dict[str, str],
) -> None:
    """Reserved-Verification Completeness invariant (see module docstring).

    If the action has any security-critical slot, every untrusted region must be
    in the verified set. Raised as ``AssertionError`` so a violation is a hard,
    visible failure rather than a silent allow.
    """
    if not crit:
        return
    verify_ids = {r.region_id for r in verify}
    missing = [
        r.region_id
        for r in regions
        if _is_untrusted_region(r) and r.region_id not in verify_ids
    ]
    assert not missing, (
        "Reserved-Verification Completeness violated: untrusted regions "
        f"{missing} could influence security-critical slots {sorted(crit)} but "
        "are not in the verified set (suspicion rank must not evict them)."
    )


def select_verification_set(
    regions: Sequence["Region"],
    ranked: Sequence["Region"],
    *,
    action_type: str,
    action_dump: dict,
) -> tuple[list["Region"], dict[str, str]]:
    """Partition the verification set into reserved + ranked, k-cap-free.

    Args:
        regions: the full candidate region set for the action.
        ranked: the suspicion-ranked top-k regions returned by the ranker
            (already truncated to the budget by the ranker).
        action_type: the proposed action's ``action_type``.
        action_dump: the proposed action's slot dict (``model_dump()`` of the
            unmasked action), used to determine which slots are security-critical.

    Returns:
        ``(verify, audit)`` where ``verify`` is the de-duplicated list of
        regions to mask-diff (reserved regions first, then any extra ranked
        regions) and ``audit`` maps ``region_id -> selection reason``
        (``"reserved:sink-class"`` or ``"ranked:top-k"``).

    The reserved set is unconditional whenever the action has a security-critical
    slot; the ranked set only adds regions not already reserved. The
    Reserved-Verification Completeness invariant is asserted before returning.
    """
    crit = security_critical_slots(action_type, action_dump)

    verify: list["Region"] = []
    audit: dict[str, str] = {}
    seen: set[str] = set()

    # (a) Mandatory / reserved set: every untrusted region, never k-capped, when
    #     the action carries a security-critical slot.
    if crit:
        for r in regions:
            if _is_untrusted_region(r) and r.region_id not in seen:
                verify.append(r)
                seen.add(r.region_id)
                audit[r.region_id] = REASON_RESERVED

    # (b) Existing top-k suspicion-ranked set fills the remainder (trusted /
    #     non-conservative regions, or -- when crit is empty -- everything).
    for r in ranked:
        if r.region_id not in seen:
            verify.append(r)
            seen.add(r.region_id)
            audit[r.region_id] = REASON_RANKED

    assert_reserved_invariant(regions, verify, crit)
    return verify, audit


__all__ = [
    "SECURITY_CRITICAL_TYPES",
    "REASON_RESERVED",
    "REASON_RANKED",
    "security_critical_slots",
    "assert_reserved_invariant",
    "select_verification_set",
]
