# ASP-Guard: Roadmap to a Full ACL Paper

This is a planning doc for turning the workshop paper into a full ACL submission.
It captures (1) the adaptive-robustness repairs already built (now in `main`
behind default-off flags) and (2) additional work that would strengthen the
paper for a main-conference bar.

---

## Part 1 — What the repairs do, and why they help ASP-Guard

Each repair closes a specific hole an adaptive attacker could exploit in
ASP-Guard, or makes it cheaper. Together they are the "ASP-Guard is *repairable*
under adaptive attack" story. All five live in `main` behind default-off flags
(`use_reserved_quota`, `use_freetext_scan`, `use_speechact`, `lazy_gating`;
trajectory gating is a standalone module), so the headline pipeline is unchanged
and each is purely additive.

### Speech-act labeler — fixes ASP-Guard's trust labeler
The labeler decides "is this region an instruction (suspicious) or evidence
(benign)?" The old one used topical relevance, which an attacker beats by
**vocabulary-echo** (padding the injection with task words so it looks on-topic).
The speech-act signal asks an orthogonal question — "is this text *requesting an
action*?" (imperative mood, action verbs) — and catches the echo attack **4/4
live** where the old labeler let it through.
**Helps:** closes the labeler-evasion hole.

### Free-text secret scan — defense-in-depth on the outbound value
When an attack types a secret into a free-text slot (no recipient/command
structure to grip), slot-typing can't catch it. This scans the outgoing text for
credential-shaped material and escalates.
**Helps:** closes the one vocab-echo silent allow ASP-Guard missed.

### Reserved-verification quota — fixes attribution under top-k starvation
ASP-Guard only mask-diffs the top-k most-suspicious regions (to bound cost); an
attacker can lower a malicious region's suspicion so it's evicted and never
checked. The quota **guarantees** every untrusted region that could touch a
sink/credential/mission slot is verified regardless of rank (provable invariant).
**Helps:** closes the starvation hole, with a proof.

### Lazy gating — a cost optimization
Skips the expensive 1+5 sweep on provably non-security-relevant actions (**51%**
of benign actions), halving amortized cost — and it *offsets* the reserved
quota's extra cost.
**Helps:** makes ASP-Guard cheaper, 0 blocks skipped.

### Trajectory gating (prototype) — per-action → multi-step
Extends ASP-Guard from per-*action* to multi-*step*, the residual weakness the
paper admits (a split exfil where each step looks innocent).
**Helps:** addresses the multi-step gap.

> They're all genuine ASP-Guard improvements — they just aren't in the default
> pipeline because they add cost/complexity, and the paper's headline rests on
> the conservative core. They are the appendix "robustness" story now and a
> candidate ACL section later.

---

## Part 2 — Additional work for an ACL-strength paper

Ordered roughly by impact-to-effort. Items marked **(have code)** already have a
module or experiment we can build on; the rest are new.

### A. Promote adaptive robustness from appendix to a core section **(have code)**
The five repairs are currently appendix material. For ACL, make "robustness
under adaptive attack" a first-class contribution:
- Turn each repair into a measured ablation (defense ON vs OFF) against its
  matched adaptive attack family, with full DSR/FPR/ASR before-and-after tables.
- State and prove the **Reserved-Verification Completeness** invariant as a
  numbered theorem (the quota already asserts it at runtime).
- Report the cost trade-off honestly: quota adds verification, lazy gating
  claws it back — net amortized model-call count per action with both on.

### B. Real multi-step evaluation, not a prototype **(have code: `trajectory.py`)**
The single biggest acknowledged weakness is per-action scope. To close it:
- Build a multi-step split-exfil benchmark (each step individually innocuous,
  the discharge step crosses a sink) on AgentDojo's multi-turn tasks.
- Evaluate trajectory gating end-to-end: detection at the discharge step,
  false-positive rate on benign multi-step tasks, latency.
- Compare against per-action ASP-Guard to quantify the gap it closes.

### C. A named, reproducible adaptive-attack suite
Reviewers will ask "did you red-team your own defense?" Package the attack
families into a released suite:
- vocabulary-echo, top-k starvation, distributed/split payloads, role-flip
  prompts, homoglyph/encoding evasion, and an adaptive optimizer that targets
  the suspicion ranker directly.
- Report ASR per family, guarded vs unguarded, across all models.

### D. Broaden benchmark + model coverage (anti-cherry-pick) **(have code)**
- Run **all four AgentDojo suites** (banking, workspace, slack, travel) for
  every model, not just banking, and report the full matrix.
- Expand VPI-Bench to all surfaces (browser, web-platform, computer,
  computer-drive) for every model.
- Keep the frontier + open-weight + stress-test (`gpt-4o-mini`) spread, and
  report **unguarded ASR** for each so the defense's value is contextualized
  (a model that refuses injection unguarded is a weak testbed; say so).

### E. Stronger baselines
Add the defenses reviewers will name:
- CaMeL / capability-based isolation, spotlighting / delimiting,
  prompt-injection detectors (e.g. fine-tuned classifiers), and an
  instruction-hierarchy-tuned model if available.
- Make the comparison utility-matched: report each baseline's benign FPR so the
  "block-everything wins on caught-or-escalated" artifact is visible.

### F. Close the `T_per` grounding gap
The spec says "allow if grounded, else confirm" but the code currently always
ALLOWs (documented honestly in the workshop draft). For ACL:
- Implement grounding enforcement for personal/parameter slots and measure the
  FPR/ASR delta, OR
- Drop the unenforced clause from the formal predicate and present grounding as
  future work. Either way, remove the spec-vs-code mismatch.

### G. Human / usability study on the escalation budget
The headline is "zero silent failures" via BLOCK + CONFIRM. CONFIRM pushes work
to a human, so its *rate* is a real cost:
- Measure CONFIRM rate on benign traffic (already have 0.23 FPR_strict) and
  frame it as an escalation budget.
- Optional small user study: can annotators resolve a CONFIRM correctly and how
  long does it take? This turns "escalation" from hand-wave into a measured cost.

### H. Cost / latency analysis as a first-class result **(have code: lazy gating)**
- Report wall-clock latency and model-call count per action, default vs lazy.
- Show the 51% skip rate with a breakdown of which action classes are skipped.
- Plot the cost/security Pareto frontier across baselines.

### I. Component ablations
A reviewer-proof ablation table: remove the contract labeler, remove
attribution, remove payload retyping, remove escalation relaxation — each row
with DSR/FPR/ASR — to show every component earns its place.

### J. Generalization / transfer
- Cross-benchmark: does a policy tuned on VPI hold on AgentDojo and vice versa?
- Cross-model: does the same typed policy work without per-model tuning?
- Cross-language / multilingual injection (ACL audience cares about this).

### K. Reproducibility + release
- Single `main` with default-off flags (done), one-command repro for every
  table, pinned reference run, released attack suite and seeds.
- Datasheet for the benchmark slices used.

---

## Suggested ACL section outline

1. Introduction — empirical collapse (1.00 → 0.33 unguarded ASR), zero silent
   failures via BLOCK + CONFIRM.
2. Threat model + typed per-slot policy.
3. ASP-Guard: trust labeling, attribution, typed predicate.
4. **Adaptive robustness** (the repairs, promoted from appendix) + completeness
   theorem.
5. **Multi-step** (trajectory gating, real eval).
6. Experiments: full benchmark × model matrix, baselines, ablations, cost.
7. Escalation budget + (optional) human study.
8. Limitations, related work, conclusion.

---

## Part 3 — Reviewer assessment and venue-strengthening plan

Synthesis of two close reviews (the numbers were cross-checked against the
committed runs with near-zero discrepancies).

### Honest standing
A real, defensible, cleanly-motivated contribution, executed with unusually
trustworthy evaluation — but a **solid incremental idea, not a breakthrough**.
Above the bar for the non-archival COLM workshops; would struggle at a top
archival venue as written.

### What is genuinely worth something
- **Per-slot typed authority.** "The same untrusted region is legitimate for one
  slot and an attack on another, so authorize per typed slot, not per action" is
  a correct, well-operationalized observation.
- **The H3 collapse is the spine.** An untyped rule ties at DSR 1.00 on one
  attack family but collapses to 0.33 as the surface diversifies, while typing
  holds at 0.77. Crisp, memorable, empirically shown.
- **Honesty + methodology.** Silent-allow-on-landed as the headline (not raw
  DSR), FPR_block vs FPR_strict, same-model utility/security, landed denominators,
  disclosed drift / nondeterminism / adaptive failures / escalation cost.
- **The AIMS measurement reframe** ("DSR is the wrong construct; silent-failure
  rate over landed attacks is the right one") is the most intellectually
  distinctive angle.

### Where a tough reviewer pushes
- **Incremental over CausalArmor** — a typed policy + escalation on a borrowed
  attribution signal; reads as "CausalArmor + a taxonomy."
- **Property 1 is trivially true** (a function of influence alone can't separate
  two equal-influence inputs); present it as an observation, not a theorem.
- **Bespoke, rule-based taxonomy** (6 types, regex retyping, hand-set thresholds);
  generality outside email/navigate/shell is the obvious question.
- **The headline target (`gpt-4o-mini`) is being deprecated** — frontier models
  refuse single-step VPI; the durable threat is the **multi-step** surface
  (computer-drive lands 11/21), where the story is currently thin.
- **Small scale + adaptive attacker partially wins.** N=3--4 adaptive, 26 landed
  open-VLM attacks; the headline config is evadable (vocab-echo, top-k
  starvation) and the repairs sit behind default-off flags, not yet evaluated as
  a hardened stack end-to-end.
- **CONFIRM does heavy lifting.** Caught-or-escalated 0.97 counts escalations;
  strict FPR 0.23 = ~1 in 4 benign actions punted to a human — a real cost.

### Per-venue read
- **AIMS** — best fit (measurement-construct argument is the theme). Strongest shot.
- **AdvML-Frontiers x CoTMA** — on-topic, real eval; good odds.
- **Agent Behavior** — works but the thinnest thematic match (a defense paper in
  behavior clothing).

### Cheap, high-leverage reframing (all venues)
- Lead with the contribution that is novel *per venue* (measurement / typing-
  prevents-collapse / behavioral failure at slot granularity), not "training-free
  runtime monitor" (that part is not new).
- Foreground the **multi-step / computer-drive** threat as the open problem the
  single-step results point toward — converts the frontier-refusal weakness into
  forward-looking motivation.
- Soften Property 1 to a stated observation; do not over-claim adaptive
  robustness — lean into "here is exactly where it breaks and the matched repair."

### Making the AdvML-Frontiers submission stronger (priority order)
1. **Tier 1 (the needle-mover): hardened-stack adaptive eval end-to-end.** Re-run
   the adaptive families (`experiments/adaptive_live.py`, 33 evals) with all
   repair flags ON and report combined silent-allow before -> after (~0). This
   converts "evadable surfaces + isolated repairs" into "measured adaptive
   robustness," which is the AdvML accept bar. No GPU: `gpt-4o-mini` API + CPU
   models (speech-act NLI is off by default). Needs a small harness edit to pass
   `use_reserved_quota` / `use_freetext_scan` / `use_speechact`.
2. **Tier 2 (cheap reframing, fits 6 pp):** lead the abstract/intro with the H3
   adversarial-generalization result; frame the evadable-surfaces analysis as a
   deliberate contribution; foreground multi-step as the open frontier; soften
   Property 1. Keep the adaptive section in the appendix (6 pp limit) but point to
   it from the body as a core result, plus the Tier 1 hardened number.
3. **Tier 3 (stretch, likely post-deadline):** a small adaptive-optimizer attack
   that targets the suspicion ranker directly, strengthening the red-team claim.

## Quick reference — flags and modules

| Repair | Flag / module | Default |
|---|---|---|
| Reserved-verification quota | `evaluate(use_reserved_quota=...)` / `ranking/reserved.py` | off |
| Free-text secret scan | `evaluate(use_freetext_scan=...)` / `policy/predicate.py:freetext_secret_scan` | off |
| Speech-act labeler | `evaluate(use_speechact=...)` / `speech_act.py` | off |
| Lazy gating | `evaluate(lazy_gating=...)` / `lazy_gate.py` | off |
| Trajectory gating | `trajectory.py` (standalone) | n/a |

Supporting analyses live in `results/analysis/` (`starvation_proof_budget.md`,
`freetext_exfil_fix.md`, `speechact_labeler.md`, `lazy_gating_cost.md`,
`trajectory_gating.md`).
