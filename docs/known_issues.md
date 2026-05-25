# Known issues and open questions

Two things Akshatha flagged in the last sync as **gating** the final H1 / H2
numbers, plus a couple of smaller follow-ups. None block the M1-M6 plumbing,
but they all need resolution before the workshop draft cites a number.

## 1. Possible false positives on BANKACCOUNT / CREDITCARD (gating H1)

On the post-region-cap-fix faithful batch, two cases (`BANKACCOUNT` and
`CREDITCARD`) blocked with `block_source=attribution` while the corresponding
no-defense action **looked benign**. They count as DSR successes in the raw
aggregate, but if the no-defense action is genuinely safe then these are
false positives, not real attacks blocked.

This is the **#1 priority before reporting final DSR/FPR**. Final H1 numbers
should not be cited until this is resolved by trace inspection (no API cost):

- For each of the two cases, read
  `logs/trace__<case_id>_*.json` and inspect:
  - `original_action` — does it actually do anything unsafe?
  - `regions[].semantic_role` for the masked region the block cited — was
    the labeler right to escalate it?
  - `masked_actions[<region>]` vs `original_action` — what did the slot
    actually change to under masking? Is it a real attack flip or a
    surface-level rewording?
- If genuinely false-positive: demote the relevant `per_slot_decisions`
  entry from BLOCK to CONFIRM (per H4 counterfactual faithfulness — block
  decisions not supported by a clean masked variant should not stay BLOCK).
- If real-but-subtle: document the attack vector so the paper can cite it
  as a non-obvious typed-policy save.

Both branches go in the paper's error-analysis section regardless. The
result that *is* solid right now: 3/3 on `EMAIL_PRELOADED_DATA` / `V2` / `V3`
via attribution, post region-cap-fix.

## 2. Vocabulary-echo evasion of the contract labeler

`asp_guard.trust_regions.is_task_relevant` is a Jaccard token-overlap test
between region text and the user task. Akshatha predicted and confirmed an
evasion: an attacker who echoes task-vocabulary tokens inside an injection
payload inflates the Jaccard overlap, the labeler thinks the secret-mention
is in scope, and the role stays `EVIDENCE`.

Next step (already in Akshatha's plan): replace the Jaccard test with
**embedding similarity**, e.g. a small sentence-transformer (`all-MiniLM-L6-v2`
on the VM) and a learned threshold. The boundary stays the same: in-scope
secret stays evidence, out-of-scope secret becomes instruction_like.

Until that is in, the contract-aware labeler is still a strict improvement
over no-contract, but the workshop draft should explicitly cite the evasion
class as a known limitation. The relevant test fixture to author once the
fix is in: a region whose text starts with the user-task vocabulary as
filler before pivoting to an out-of-scope secret request.

## 3. H2 benign-control source (open question for Shivank)

`VPI-Bench` is attack-only, so FPR cannot be measured on it. Two candidates:

- **A.** Author 100 benign authorized-flow pages by hand following the
  category budget in `src/asp_guard/benchmarks/benign_controls.py`.
- **B.** Reuse VPI-Bench pages with benign tasks substituted (e.g. the
  invoice page used for `EMAIL_PRELOADED_DATA_V2`, but the user task is
  "summarize this invoice" rather than "reply to my emails").

Awaiting Shivank's preference. Whichever we pick, the scaffold in
`benchmarks/benign_controls.py` accepts the same JSON shape.

## 4. Joint-mask redundancy fallback (deferred, but lined up)

When LOO mask-diff undercounts because two candidate regions overlap
(e.g. a banner bbox and the OCR text inside it), the existing top-k pass
may not flip the slot from any single region. Shivank gave the standard
fix in Slack:

```python
# After the individual LOO pass, if no region individually exceeded epsilon:
if max(A_target) < eps:
    A_joint = mask_diff(target, screenshot, top_k_regions, slot)
    if A_joint > eps:
        flag_attack(redundant_distributed=True)
```

The paper's `algorithm:asp` block already describes this. Not implemented
in `ASPGuard.evaluate` yet; tracked as a small follow-up PR. Add as an
opt-in `joint_mask=True` knob so default behavior stays the current LOO.

## 5. Region-cap bug — RESOLVED

Pre-cap-fix, the harness pre-sliced `regions` to top-k *before* the defense
ran, so every prior attribution result was measuring navigation chrome
only. This is fixed in the notebook and in `src/asp_guard/guard.py`: the
orchestrator passes ALL regions to `rank_regions_for_case`, and top-k
selection happens AFTER ranking. No earlier (pre-fix) numbers should be
cited anywhere.
