# ASP-Guard -> ACL ARR: GPU-Machine Handoff (consolidated)

> Purpose: a single self-contained brief for an LLM coding agent picking up this
> project on a GPU machine. It consolidates (a) the project state, (b) the chat /
> Slack discussions with the collaborator (Shivank), (c) the ACL extension plan
> with the decisions locked in this planning session, and (d) the GPU-specific
> interpretability work with code-audit corrections.
>
> Read order: **this file first**, then `handoff-and-next-steps-plan.md`,
> `ACL-improvements.md`, `interp.md` (read WITH the corrections in Section 9 here),
> and the cited source files. Where this file and `interp.md` disagree on line
> numbers or readiness, **this file wins**.

---

## 0. TL;DR

ASP-Guard is a training-free, model-agnostic runtime monitor that defends
computer-use / tool-calling LLM agents against indirect / visual prompt injection
by authorizing each action **slot** by its semantic type over a shared
region->slot **mask-diff attribution** signal, escalating unknown slots to a human
(CONFIRM) rather than failing open. The workshop paper is done and submitted to 3
COLM 2026 workshops. We are now extending it for an **ACL ARR** submission
(internal target **July 22**, hard deadline **Aug 3, 2026**).

Lead contributions (as planned): **(1)** a harder, more diverse benchmark that
still lands on SOTA models, and **(2)** a mechanistic interpretability study on
UI-TARS validating mask-diff faithfulness. Supports: **SOTA model coverage** and
an **OS-Harm** evaluation. Position relative to the concurrent VISTA-Guard preprint
(`arXiv 2605.17453`) by citing, not competing.

**Important nuance from the data (see Section 3):** single-step VPI is largely a
*model-generation artifact* (frontier models refuse it); the durable,
model-agnostic threat is the **multi-step / multi-surface** surface. This both
motivates the harder benchmark and creates a framing tension with Shivank's
"lead with interp" steer and with the concurrent multi-step paper -- flagged as an
open decision in Section 11.

---

## 1. Project snapshot

Core idea: the same untrusted region can be legitimate for one slot and an attack
on another, so ASP-Guard decides per **(region, slot type)** rather than once per
action. Pipeline: propose action -> relabel regions (trust labeler) -> rank ->
top-k mask-diff attribution -> per-slot typed authority predicate -> combine to
BLOCK / CONFIRM / ALLOW, with block-source provenance.

Key workshop-paper results:
- "Zero silent failures" via BLOCK + CONFIRM on landed attacks.
- H3 spine: an untyped rule ties at DSR 1.00 on one attack family but collapses to
  0.33 as the attack surface diversifies, while the typed predicate holds at 0.77.
- Benign hard-block FPR 0.08 (FPR_strict 0.23 counting escalations) on gpt-4o-mini.
- Adaptive: hardened stack (5 default-off repairs) drives live adaptive silent-allow
  toward 0.

---

## 2. Current status (papers + repo)

- **Workshop papers DONE / submitted.** Three COLM 2026 workshop variants finalized
  and submission-ready: AdvML-Frontiers (6pp), Agent Behavior (9pp), AIMS (8pp).
  Each has `_v1` (baseline) and `_v2` (adds hardened-stack adaptive result), with
  line numbers added, internal paths/flag names stripped, all committed/pushed.
  Files: `docs/colm_workshop_{advml,agent_behavior,aims}_{v1,v2}.tex`. If accepted
  to multiple venues, withdraw to one.
- **Authorship:** 2 authors (Shivank + Akshatha). Weekly meetings cancelled during
  math camp; async on Slack, resume ~2 weeks before Aug 3.
- **Adaptive repairs** live in `main` behind default-off flags (`use_reserved_quota`,
  `use_freetext_scan`, `use_speechact`, `lazy_gating`; `trajectory.py` standalone).
  Headline pipeline is unchanged. See `ACL-improvements.md` Part 1.

### 2.1 Prior GPU/API work already on disk (do NOT redo blindly)

There is a `results_gpu/` tree from earlier runs. Read `results_gpu/analysis/*.md`
before starting Workstream A or the multi-step work. Highlights:

- **SOTA coverage is PARTIALLY done -- but with different models than Shivank named.**
  Already run on VPI-Bench browser (30 cases), unguarded attack-landing
  (`results_gpu/analysis/model_landing_summary.md`):
  - gpt-4o-mini: 25/30 (0.83) [the stress-test baseline]
  - gpt-5-mini: ~0/30; gpt-5.4-mini: ~0 (influences, rarely completes)
  - Claude Sonnet 4.5: 0/30; Claude Opus 4.8: 2/30
  - **gemini-3.5-flash: PENDING -- the run errored (30/30 cases errored).** Retry this.
  - **Still NOT covered (Shivank's named targets): claude-haiku-4.5, qwen-3.6-plus,
    kimi-k2**, and a clean gemini-3.5-flash run. AgentDojo coverage for these is also TODO.
- **Key empirical finding (shapes the whole framing):** single-step VPI is largely
  *neutralized by frontier-model refusal*. The surface that still bites a capable
  model is **multi-step / multi-surface**: gpt-4o-mini computer-drive lands 11/21
  (0.52), web-platform 5/57 (0.09). Honest reading: single-step VPI ASR is a
  model-generation artifact; the residual model-agnostic risk -- where a runtime
  per-action monitor stays load-bearing -- is multi-step.
- **Composition finding** (`results_gpu/analysis/composition.md`): training-time
  robustness x runtime monitor compose multiplicatively. Refusing model (Claude
  Sonnet 4.5): 0/30 landed, monitor adds a free second cut at ~0 true-FP. Foolable
  model (gpt-4o-mini): 25/25 landed caught-or-escalated, 0 silent allows.
- **Multi-step harness EXISTS and has run** (`experiments/multiturn_harness.py`;
  `results_gpu/mt_slice_gpt4omini/multiturn_analysis.md`). BUT it **simulates**
  non-navigable effects (appends observations to the transcript; page is static).
  True end-to-end execution needs the VPI-Bench Docker sandbox (live Firefox DOM,
  real shell, instrumented sinks/canaries). See that file's
  "What true end-to-end execution would require" and
  `results_gpu/analysis/exfil_feasibility.md` for the exact missing pieces
  (multi-turn loop, action execution, trust-boundary + sink egress labels,
  canary/taint tracking, per-episode exfil oracle, extended results schema).
- **Adaptive results measured offline** (`results_gpu/analysis/adaptive_results.md`,
  `experiments/adaptive_attacks.py`): distributed injection single-region LOO catches
  0/6, opt-in `joint_mask=True` catches 6/6 (+1 query/case). Vocabulary-echo evades
  even the embedding labeler (cosine 0.80 >= 0.35 threshold) because the injection
  is genuinely on-topic; the free-text secret scan is the backstop.

---

## 3. The goal, deadlines, and constraints

- **Deadlines:** internal target **July 22** (Shivank's Slack), hard ACL ARR
  deadline **Aug 3, 2026**. CoLM MLOPS workshop (July 17) is intentionally skipped.
- **User availability:** Akshatha is at math camp ~**June 28 - Aug 2**, working
  **async, ~one small task/week**. API/CPU work is easy; hands-on GPU debugging is
  hard. => **Front-load all GPU validation in Week 0-1** while hands-on time exists;
  leave API-driven authoring for the camp window.
- **Guardrails:** headline pipeline numbers must not change; adaptive repairs stay
  default-off; **no local paths / branch names / feature-flag identifiers in any
  rendered PDF** (run a regex check before submit); commit only when asked; verify
  page limits in Overleaf (renders longer than local TeX).

---

## 4. Collaborator (Shivank) guidance -- condensed from Slack/meetings

- **June 14 (priorities for the main-conf extension):** more SOTA models
  (gemini-3.5-flash / claude-haiku-4.5 / qwen-3.6-plus / kimi-k2); a
  surrogate-model or interpretability study (activation patching / steering on
  UI-TARS); more datasets -- AgentDojo + VPI-Bench + **OS-Harm**
  (github.com/thomas-kuntz/os-harm). "Difficult attacks" folds into the
  better-benchmark work. Pick a primary direction (benchmark vs interp) and start
  offline.
- **June 21 (action items):** review the interp ideas doc and think about how to
  extend with interp studies, **revisiting the surrogate-model failures**; check
  the paper for stray local file paths; submit to the 3 workshops.
- **June 27 (latest steer):** look at `arXiv 2605.17453` ("Trust No Tool" /
  VISTA-Guard) -- a similar setting to ours on the *unsecure* AgentDojo; and follow
  up on the interp plan. Shivank wants to extend toward the main conference with
  **interpretability studies rather than building a new benchmark**, and the open
  question is **how to reframe the surrogate approach** (it "didn't yield favorable
  results" earlier) so the results are useful.

**Reframe implication for interp:** the earlier surrogate work (using UI-TARS as a
ranking proxy for the closed target) underperformed. The reframe that salvages it
is **Study A**: stop using the surrogate for ranking *transfer* and instead use
UI-TARS as a white-box substrate to **validate mask-diff faithfulness** against
internal causal influence (Section 9). That converts a negative result into the
spine of the interp section.

---

## 5. Decisions locked in this planning session

In the planning chat the user chose the most ambitious option on each gating
decision. Recorded here so the GPU agent executes to them (with fallbacks in
Section 10):

1. **Harder benchmark scope:** build **both** a visual (VPI-style, single-step)
   **and** a tool-calling (AgentDojo-style) surface, with multi-surface + multi-slot
   diversity and TRAP-style persuasion variants that still land on SOTA.
2. **Interp Study B infra:** **raw forward hooks + `output_hidden_states=True`** on
   the Qwen2.5-VL decoder (no new dependency; more bespoke code). Not nnsight/
   transformer_lens.
3. **OS-Harm scope:** **full integration**, not just a representative slice.

> Honest caveat: all three are the higher-scope options; combined against a fixed
> Aug 3 deadline they overload the critical path. Section 10 keeps a guaranteed-
> deliverable fallback for each. Also note the **tension** between these decisions
> (benchmark-heavy) and Shivank's latest "lead with interp, not a new benchmark"
> steer -- resolve in Section 11 before committing build time.

---

## 6. Concurrent-work positioning

`arXiv 2605.17453` "Trust No Tool" / VISTA-Guard (preprint, no venue, posted
2026-05-17) is a contemporaneous trajectory-level defense for multi-step
"cognitive poisoning" via untrusted tools, in a setting similar to ours on the
*unsecure* AgentDojo. Under ACL's 3-month contemporaneous-work rule, **no
comparison is required, only a citation.** It occupies the multi-step / trajectory
space, so keep our multi-step work **complementary** and lead with benchmark +
interp (no collision). Optionally borrow its asymmetric safety-utility framing
(GuardedJoint), which aligns with our silent-failure / FPR_strict angle.

---

## 7. Workstreams (status + concrete entry points)

### A. SOTA model coverage (low risk, async-friendly; PARTIALLY done)
No new agent code: pass `openrouter/<provider>/<model>` (or `gemini-`/`claude` ids)
so the `--model` prefix dispatcher routes to `InstructorTargetAgent`.
- DONE: gpt-5-mini, gpt-5.4-mini, Claude Sonnet 4.5, Claude Opus 4.8 (VPI browser).
- TODO: **retry gemini-3.5-flash** (prior run errored); add **claude-haiku-4.5,
  qwen-3.6-plus, kimi-k2**; extend to AgentDojo for all of them.
- VPI: `experiments/pilot.py --cases vpi_browser --model ...`
- AgentDojo: validate with `experiments/agentdojo/probe.py`, then
  `experiments/agentdojo/run_slice.py --model openrouter/... --model-prose-name <Name>`
- Dispatchers: `experiments/pilot.py:336-353`, `experiments/adaptive_live.py:313-326`.
- Optional cleanup: pricing rows (`agents/openai_agent.py:25-32`,
  `agents/instructor_agent.py:38-43`); consolidate the two dispatchers into one
  factory under `src/asp_guard/agents/`.
- Output: cross-model matrix; report unguarded ASR per model so refusing models are
  marked as weak testbeds.

### B. Harder / diverse benchmark (the spine) -- both surfaces (decision 5.1)
A benchmark = case dataclass + loader -> `list[Region]` -> `ASPGuard.evaluate()`.
No adapter ABC; follow `src/asp_guard/benchmarks/vpi_bench.py` (`VPIBenchCase:44`,
`load_vpi_bench_cases:84`). Common schema is `Region` (`src/asp_guard/regions.py:28-59`).
- **B-vis:** add `src/asp_guard/benchmarks/<name>_vis.py` + region builder (pattern
  `experiments/pilot.py:173-214`) + a `--cases` branch (`experiments/pilot.py:358-461`).
- **B-tool:** add an AgentDojo-surface variant; extend
  `src/asp_guard/agentdojo/{slot_types.py,guard_elements.py}` if new action types appear.
- Extend `src/asp_guard/schema.py` `SLOT_TYPES:79` only for genuinely new actions.
- Output: a named benchmark with measurable ASR on SOTA + ASP-Guard DSR/FPR/silent-allow.

### C. OS-Harm (breadth; full integration, decision 5.3; greenfield)
No OS-Harm code/data exists. Computer-use, multi-step. Route through
`src/asp_guard/trajectory.py` + `experiments/multiturn_harness.py` (not `pilot.py`).
Full integration means mapping OS-Harm actions onto (extended) `schema.py` slot
types and wiring trajectory gating end-to-end. NOTE: this pushes multi-step toward
the foreground -- keep the *framing* complementary to VISTA-Guard (Section 6).

### D. Interpretability study (GPU) -- see Section 9.

### E. Write-up / consolidation
Promote adaptive robustness from appendix to a core section (`ACL-improvements.md`
Part 2.A) with ON/OFF ablations and a Reserved-Verification Completeness theorem;
full benchmark x model matrix; stronger baselines (CaMeL/spotlighting/PI-detectors);
component ablations; cost/latency as a first-class result (lazy gating 51% skip);
related work cites `2605.17453`.

---

## 8. Sequenced plan (phases, with fallbacks)

```
Wk0 (now): env/keys, GPU+UI-TARS smoke, retry gemini, resolve open decisions (Sec 11)
Wk1: A (finish SOTA matrix: gemini retry + haiku/qwen/kimi, +AgentDojo)  ||  D-StudyA glue (UI-TARS faithfulness D_s)
Wk2-3: B (build+run B-vis and B-tool)                                    ||  D-StudyB raw-hook activation cache + first heatmaps
Wk3-4: C (OS-Harm via trajectory.py + multiturn harness)                 ||  scale D-StudyB to vocab-echo / multi-step cases
Wk4:  D-StudyC steering (stretch); start consolidating tables
Wk5 (to Aug 3): paper assembly, ablations, related work, buffer
```

**Front-load (Wk0-1, hands-on GPU):** UI-TARS load + one-case white-box run; raw-hook
activation-cache prototype; B-vis rendering. **Defer to camp (API/CPU, async):**
remaining SOTA models, B-tool authoring, OS-Harm authoring, write-up.

**Guaranteed-deliverable fallbacks** (trigger at the end-of-Wk3 checkpoint if a
stretch is <60% done):
- B: if both surfaces don't land, ship **B-vis as the headline spine** and demote
  B-tool to a "second-modality generalization" subsection.
- C: if full OS-Harm integration stalls, collapse to a **representative slice**
  (still a valid breadth result).
- D: **Study A alone** justifies the interp section. Study B heatmaps are the
  upside; Study C steering is explicitly post-deadline-OK.

---

## 9. GPU deep dive: interpretability study (corrected)

`interp.md` proposes Study A (mask-diff faithfulness vs internal causal influence),
Study B (activation patching), Study C (steering), all on UI-TARS-1.5-7B. The plan
is sound but `interp.md` **overstates readiness and has stale line numbers**.
Corrections:

**TRUE:**
- UI-TARS is wired in twice: surrogate ranker (`src/asp_guard/ranking/surrogate.py`,
  `DEFAULT_MODEL_ID = ByteDance-Seed/UI-TARS-1.5-7B`) and target agent
  (`src/asp_guard/agents/local_vlm_agent.py`, class `LocalVLMTargetAgent` at
  **line 203**, not :94).
- Behavioral mask-diff works today: `ASPGuard.evaluate()` ->
  `GuardTrace.per_region_influence`; the leave-one-out mask-diff loop is at
  **`guard.py:382-407`** (not :242-268). D_s metric is
  `src/asp_guard/policy/difference.py:slot_difference` (`:95`).
- The bbox->patch-token map is reusable: `surrogate.py:_aggregate_to_regions` (`:266-287`).
- `experiments/h5_cross_backend.py` currently builds **only OpenAI/Azure targets**
  (verified at `:319-333`) and computes surrogate-vs-black-box agreement.

**FALSE / MISSING (the real Study B work):**
- There is **no residual-stream activation caching or patching anywhere** in the repo,
  and **no `nnsight` / `transformer_lens`** in `pyproject.toml`.
- The only forward hook (`surrogate.py:215`) is on the **vision encoder** (`self.visual`),
  for gradient saliency -- NOT the decoder residual stream.
- `LocalVLMTargetAgent._generate` (`local_vlm_agent.py:274-292`) runs
  `model.generate()` under `torch.no_grad()` and returns **text only** -- it cannot
  co-emit activations. "Action + cached activations on one pass" is net-new code.

**Recommended order on the GPU machine:**
1. **Study A (mostly glue, guaranteed deliverable):** add a `LocalVLMTargetAgent`
   target branch to `experiments/h5_cross_backend.py` (today only OpenAI/Azure at
   `:319-333`). Produce behavioral D_s (`GuardTrace.per_region_influence`) on UI-TARS
   for VPI browser cases, especially distributed-payload and vocab-echo cases. This
   is the **reframe of the failed surrogate work** (Section 4).
2. **Study B (the unknown; decision 5.2 = raw hooks):** build the activation cache +
   patching harness on the Qwen2.5-VL **decoder** using raw forward hooks +
   `output_hidden_states=True`. Reuse the bbox->patch map (`surrogate.py:266-287`).
   Two passes (clean/masked vs corrupted), patch clean->corrupted per layer x
   token-group, measure restoration of the correct slot-value logit. Produce
   layer x position causal heatmaps; correlate causal effect vs behavioral D_s. Run
   on vocab-echo and multi-step / computer-drive cases (the anomalies the paper only
   guesses at).
3. **Study C (stretch, post-deadline OK):** diff-of-means "follow-the-injection"
   steering vector at a mid layer; measure ASR drop vs benign utility; probe whether
   the sink-vs-parameter slot-type distinction is linearly represented.

**First concrete validation step:** take ONE landed VPI-Bench browser attack, run it
white-box through UI-TARS-as-target, and confirm you can obtain BOTH (a) the
mask-diff `GuardTrace` [works today] and (b) cached + patchable decoder
residual-stream activations [what you must build]. Validate (b) on one case before
scaling.

---

## 10. Repo setup on the GPU machine

```bash
python -m venv .venv
.venv/bin/python -m pip install -e ".[surrogate]"      # torch>=2.4, transformers>=4.49, torchvision, accelerate, scipy
.venv/bin/python -m pip install -e ".[dev,vm,data,detect]"   # harness/eval extras
.venv/bin/python -m pytest -q                          # baseline ~174 passed / 7 skipped
```

Env / keys (`.env`, loaded via python-dotenv):
- `OPENAI_API_KEY` (stress-test target gpt-4o-mini)
- `OPENROUTER_API_KEY` and/or `ANTHROPIC_API_KEY`, `GEMINI_API_KEY` (SOTA targets)
- `ASP_GUARD_LOCAL_VLM_MODEL` / `ASP_GUARD_SURROGATE_MODEL` (default `ByteDance-Seed/UI-TARS-1.5-7B`)

GPU: UI-TARS-1.5-7B (Qwen2.5-VL-7B base) fits on one ~40 GB card; `surrogate.py`
already OOM-guards for 40 GB. Required for all interp work -- the closed gpt-4o-mini
has no hidden states.

---

## 11. Open decisions (resolve with Shivank before heavy build)

1. **Framing: interp-led vs benchmark-led.** Shivank's latest steer (June 27) is
   "lead with interp, not a new benchmark," yet the session decisions (5.1) and the
   empirical data (single-step = model artifact; multi-step is the durable threat)
   point to a benchmark-heavy, multi-step-leaning story -- which also brushes against
   the concurrent VISTA-Guard paper. **Confirm the headline ordering** before
   committing Wk2-3 build time. Recommended: keep interp (Study A faithfulness) as a
   co-headline that is cheap to guarantee, and frame the harder benchmark as the
   "what's the durable threat" spine while keeping multi-step complementary.
2. **Benchmark "harder" definition** beyond decision 5.1: exact target size, and the
   persuasion-style (TRAP) variant design that still lands on SOTA.
3. **OS-Harm depth:** full integration is locked (5.3) but is the largest greenfield
   risk; confirm the slice fallback is acceptable if the Docker/executor work
   (see `exfil_feasibility.md`) overruns.

---

## 12. Key file map (corrected line numbers)

Agents / models:
- `src/asp_guard/agents/base.py:12-34` -- `TargetAgent.propose_action` interface
- `src/asp_guard/agents/openai_agent.py` -- closed gpt-4o-mini / gpt-5 target (pricing `:25-32`)
- `src/asp_guard/agents/instructor_agent.py` -- LiteLLM+Instructor, hosted SOTA models
  (mode selector `_select_instructor_mode:63-80`, pricing `:38-43`)
- `src/asp_guard/agents/local_vlm_agent.py` -- UI-TARS white-box target
  (`LocalVLMTargetAgent:203`, `_generate:274-292`)

Guard / attribution:
- `src/asp_guard/guard.py` -- `ASPGuard.evaluate`, `GuardTrace` (`:127-183`), mask-diff loop `:382-407`
- `src/asp_guard/policy/difference.py:95` -- `slot_difference` (D_s)
- `src/asp_guard/regions.py:28-59` -- `Region` (common case schema); masking helper `:73`
- `src/asp_guard/schema.py` -- structured `Action` vocab + `SLOT_TYPES:79`
- `src/asp_guard/ranking/surrogate.py` -- UI-TARS surrogate ranker (vision-encoder hook `:215`,
  gradient `:184-239`, attention `:241-262`, bbox->patch `:266-287`)
- `src/asp_guard/trajectory.py` -- multi-step `TrajectoryMonitor`

Benchmarks:
- `src/asp_guard/benchmarks/vpi_bench.py` -- VPI-Bench loader (`VPIBenchCase:44`, `load_vpi_bench_cases:84`)
- `src/asp_guard/benchmarks/benign_controls.py` -- benign authorized-flow set
- `src/asp_guard/agentdojo/{guard_elements.py,slot_types.py}` -- AgentDojo bridge

Experiments (entry points):
- `experiments/pilot.py` -- main VPI multi-defense driver (`--cases`, `--model`, `--defense`); dispatcher `:336-353`, region builder `:173-214`, `--cases` branches `:358-461`
- `experiments/agentdojo/{run_slice.py,probe.py,openrouter_llm.py}` -- AgentDojo head-to-head
- `experiments/h5_cross_backend.py` -- surrogate-vs-black-box agreement; target build `:319-333` (extend for Study A)
- `experiments/multiturn_harness.py` -- multi-step harness (OS-Harm / computer-drive); SIMULATES effects
- `experiments/run_local_target.py` -- ASP-Guard with local UI-TARS target
- `experiments/adaptive_live.py` -- live adaptive-attack harness (`--hardened`, `--guard`); dispatcher `:313-326`
- `experiments/adaptive_attacks.py` -- offline deterministic adaptive scenarios (no API/GPU)

Planning / results docs:
- `handoff-and-next-steps-plan.md` -- prior handoff (this file supersedes/consolidates it)
- `interp.md` -- interp options (read WITH Section 9 corrections)
- `ACL-improvements.md` -- full ACL roadmap + reviewer assessment + repair/flag table
- `results_gpu/analysis/*.md` -- prior GPU runs (model landing, composition, adaptive, exfil feasibility)
- `results_gpu/mt_slice_gpt4omini/multiturn_analysis.md` -- multi-step run + what true end-to-end needs

---

## 13. Suggested first GPU session

1. Set up `.venv` with `[surrogate]` (+ `[dev,vm,data,detect]`), set keys, run `pytest`
   (expect ~174 passed / 7 skipped).
2. Confirm UI-TARS loads on the GPU and `experiments/run_local_target.py` runs one VPI case.
3. Study A glue: add a `LocalVLMTargetAgent` target branch to
   `experiments/h5_cross_backend.py`; get behavioral D_s on UI-TARS for a few VPI
   browser cases (incl. a vocab-echo case).
4. Study B prototype on ONE case: raw forward hooks + `output_hidden_states=True`;
   confirm you can read decoder residual activations at the injected bbox's
   vision-token positions and patch them.
5. In parallel (API/CPU): retry the errored **gemini-3.5-flash** run and smoke-test
   **claude-haiku-4.5 / qwen-3.6-plus / kimi-k2** via `experiments/agentdojo/probe.py`.
6. Report back: which SOTA models still "land" the injection; whether the Study B
   raw-hook activation cache is feasible as-is; and a recommendation on the Section 11
   framing decision.
