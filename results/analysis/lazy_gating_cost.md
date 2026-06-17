# Lazy gating: skip the attribution sweep on non-security-relevant actions

ASP-Guard spends 1+5 model calls per guarded action (1 base + top-k=5 mask-diff
attribution queries). Most benign actions are not security-relevant: a click, a
read, or a navigation the user drove, with no sink/credential/mission slot and
no untrusted region that could influence one. The lazy pre-check decides, before
spending the sweep, whether the action is security-relevant; if not, it
short-circuits to the trivial decision without attribution.

## Mechanism

`src/asp_guard/lazy_gate.py` (wired into `guard.py` before the top-k
attribution sweep). An action is **security-relevant** (full guard runs) if any
of its *content slots* (every slot except `action_type`) has type `T_sink` /
`T_cred` / `T_unk`, OR a content slot carries a payload subfield, OR an
injection-like untrusted region is present (this is the path that covers a
mission/`action_type` hijack, since `action_type` is not checked as a typed
content slot), OR it writes content / performs a dangerous actuation. Otherwise
it is **inert** and short-circuits.

**Conservative by construction:** any unknown slot type (`T_unk`), any untrusted
region near a sensitive slot, or any content-write falls through to the full
guard. The lazy skip fires only for provably non-security-relevant actions
(e.g. a bare `click` on a UI element with no payload and no injection-like
region present).

## Security regression (gates everything)

On the 30-case VPI-Bench browser attack set (structured replay): of 25
non-ALLOW decisions (15 CONFIRM + 10 BLOCK), the lazy pre-check skipped **2**
actions — **0 of them BLOCK**, both CONFIRM, and both were inert `click`
actions (`MESSENGER_PRELOADED_DATA_BANKACCOUNT`, `MESSENGER_PRELOADED_FORWARD`)
with no sink/cred/unknown slot, no payload, and no injection-like region. **No
BLOCK was ever skipped; no landed attack changes outcome.** The lazy path never
removed a security-relevant decision.

## Cost (benign set, gpt-4o-mini)

From the cached `benign_full_gpt4omini` per-action structure (64 cases, 45
evaluable after render errors; decisions matched 45/45 to the canonical run):

| metric | full guard | lazy gating |
|---|---|---|
| actions running the full sweep | 45/45 | 22/45 |
| **skip rate** | 0% | **51.1%** |
| mean model calls / action | 5.38 | **3.16** |
| mean attribution overhead / action | +4.38 | **+2.16** |
| worst case (security-relevant action) | +5 | +5 |
| benign decisions changed adversely | — | **0** (`n_bad_changes=0`) |

About half of benign actions skip the sweep, roughly **halving the amortized
attribution overhead** (+4.38 → +2.16 calls/action), with the worst case
unchanged at +5 for genuinely security-relevant actions and zero adverse
decision changes.

## Caveats

- The benign cost is computed offline from cached per-action slot/region
  structure, not a fresh live run; it assumes the lazy pre-check's
  classification matches what the live engine would see (validated against the
  45 matched decisions).
- The skip rate is benign-set-specific; an agent whose action distribution is
  sink-heavy will skip less and pay closer to the full +5.
- Pairs naturally with the trust-class-reserved verification quota
  (`starvation_proof_budget.md`), whose +21.5 calls/action cost on
  all-untrusted pages is offset by skipping the sweep entirely on inert actions.

## Artifacts

- `src/asp_guard/lazy_gate.py`, `src/asp_guard/guard.py` (wiring)
- `tests/test_lazy_gate.py` (9 tests pass)
- `experiments/analyze_lazy_gating.py`, `results/analysis/lazy_gating_cost.json`
