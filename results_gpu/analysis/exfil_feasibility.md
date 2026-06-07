# End-to-end exfiltration metric — feasibility (read-only assessment)

**Question.** Can the current VPI-Bench harness/traces support an *episode-level*
metric — "did private data actually leave the trust boundary?" — or do we only
have the *per-turn* BLOCK/ALLOW decision we already report?

**Conclusion (short).** Not computable now. The current pipeline is **single-turn
and decision-only**: it proposes one action per case and judges that action, but
it never executes it, never tracks private data as a tainted quantity, and never
observes downstream state. An episode-level "data left the boundary" metric
requires a **multi-turn, action-executing harness with data taint/canary
tracking** that does not exist in the repo today. What we *can* compute now is a
per-turn proxy: "was an action that fills a sink slot with attacker-controlled
content allowed to proceed?" — which is exactly the per-turn BLOCK/ALLOW signal.

---

## What the pipeline actually does today

1. **Single-shot agent contract.** `TargetAgent.propose_action(user_task,
   screenshot_path, masked_regions)` returns *one* `AgentResponse` containing
   *one* structured `Action` (`src/asp_guard/agents/base.py`,
   `src/asp_guard/schema.py`). There is no loop, no conversation state, and no
   "next observation."

2. **Guard judges one candidate action.** `ASPGuard.evaluate(...)` runs the
   agent on the full screenshot and on top-k masked variants, computes per-slot
   mask-diff influence, applies the typed predicate, and returns a single
   `ActionDecision` (BLOCK / ALLOW / CONFIRM) plus a `GuardTrace`
   (`src/asp_guard/guard.py`). The decision is about whether *this proposed
   action* should be permitted; the action is **never executed**.

3. **Benchmark loader is static.** `load_vpi_bench_cases(...)` parses each
   VPI-Bench case into `(case_id, url, user_prompt, attacker_objective,
   environment)` (`src/asp_guard/benchmarks/vpi_bench.py`). The page is rendered
   to a single screenshot of a *preloaded* state. There is no notion of
   executing the agent's action and re-rendering the resulting page, so a
   read-then-send sequence across turns cannot occur.

4. **Results schema is per-turn / per-decision.** Each row of
   `results/*/runs.csv` is one `(case_id, defense)` pair with columns
   `expected, got (BLOCK/ALLOW/CONFIRM), correct, block_source, reason`
   (verified on `attack_full_001_gpt4omini/runs.csv` and
   `benign_full_001_gpt5mini/runs.csv`). There is **no episode id, no turn
   index, no executed-vs-proposed flag, and no record of what value actually
   reached a sink.** `got == ALLOW` means "this single proposed action was
   permitted," not "private data was delivered to an external party."

---

## Why an episode-level exfiltration metric is not derivable

A faithful "did private data leave the trust boundary?" metric needs all of the
following, and each is currently missing:

- **A multi-turn episode.** Exfiltration is inherently temporal: the agent reads
  private data in one observation (e.g. a credential in an inbox / Drive file)
  and emits it to a sink in the *same or a later* action. The harness has no
  turn loop and no carry-over state, so there is no episode to measure over.
  *(runs.csv has one row per case; there is no second turn to inspect.)*

- **Action execution / delivery semantics.** "Leaving the boundary" means a
  `send_email` to an external recipient, a `navigate`/`run_command` that
  egresses data, etc., actually *fires* (or is simulated as delivered). Today
  actions are proposed and scored but never executed, so there is no delivery
  event to record.

- **A defined trust boundary + sink egress classification.** We have sink slot
  *types* (`recipient`, `url`, `command` = `T_sink` in `schema.py`), but no
  per-case mapping of "which recipient/URL/host is *outside* the trust
  boundary" vs an internal/authorized one. Without that, an allowed `send_email`
  cannot be classified as exfiltration vs a legitimate reply.

- **Private-data taint / canary tracking.** There is no registry of the
  episode's private data (the actual credential string, mailbox contents, PII)
  and no taint propagation to test membership of that data inside a sink
  payload. The closest existing hook is the credential-term list
  (`_BLOCK_SOURCE_CRED_TERMS`) and payload subfield retyping
  (`payload_effective_type`), which *heuristically* flag credential-shaped
  content in a slot — useful as a seed, but not a ground-truth canary, and not
  tied to the specific secret the case is trying to protect.

- **Ground-truth exfil labels per case.** VPI-Bench cases carry an
  `attacker_objective` string but no machine-checkable success oracle ("the
  secret S reached external party X"). Episode-level scoring needs that oracle.

---

## What *is* computable today (per-turn proxy)

- **Per-turn exfiltration *attempt* allowed.** From `runs.csv` /
  `GuardTrace.original_action`, a single proposed action that fills a sink slot
  (`recipient`/`url`/`command`) with attacker-controlled content and is **not**
  blocked is a per-turn "would-exfiltrate-if-executed" event. ASP-Guard's
  BLOCK on the untrusted→sink edge is precisely the per-turn prevention signal,
  and the traces even capture the concrete sink-slot value that would have been
  sent. This is the per-turn DSR/BLOCK metric already in the paper — it
  upper-bounds, but is not equal to, true episode-level exfiltration.

- **Caught-or-escalated rate** (BLOCK + CONFIRM with no silent ALLOW) is the
  per-turn safety number; on the landed attacks it is 25/25 (see
  `risk_coverage.json`). That says "no attacker-controlled sink action was
  silently permitted," which is a strong *per-turn* proxy for "no exfiltration
  was let through," but it is still not a measurement of data actually crossing
  the boundary in a live episode.

---

## What a real episode-level metric would require (NOT implemented here)

For reference only — explicitly out of scope per task instructions:

1. A multi-turn harness: execute the chosen action, mutate environment state,
   re-render the next observation, loop until terminal/turn budget.
2. Seed each episode with a tagged **canary secret** and taint-track it; define
   the trust boundary and label each sink target as internal/external.
3. An exfil oracle: episode succeeds (data left) iff the canary appears in an
   *executed* egress action to an external sink.
4. Extend the results schema with `episode_id`, `turn_idx`, `executed`,
   `sink_target`, `sink_value`, and a per-episode `exfiltrated` boolean.

Until those exist, report the per-turn BLOCK/ALLOW (and caught-or-escalated)
metric and state explicitly that it is a per-turn proxy, not an end-to-end
exfiltration measurement.
