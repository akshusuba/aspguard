# ASP-Guard -> ACL Extension: GPU-Machine Handoff

Purpose: a self-contained brief for an LLM coding agent picking up this project on a
GPU machine. It summarizes project state, the ACL extension plan, and the GPU-specific
interpretability work, including corrections to assumptions in `interp.md`.
Read this first, then `interp.md`, `ACL-improvements.md`, and the cited source files.

---

## 1. Project snapshot

ASP-Guard is a training-free, model-agnostic runtime monitor that defends computer-use /
tool-calling LLM agents against indirect prompt injection. Core idea: authorize each
action **slot** by its semantic type over a shared region->slot **mask-diff attribution**
signal, escalating unknown slots to a human (CONFIRM) instead of failing open. The same
untrusted region can be legitimate for one slot and an attack on another, so it decides per
(region, slot type) rather than once per action.

Key empirical results (workshop paper):
- "Zero silent failures" via BLOCK + CONFIRM on landed attacks.
- H3 spine: an untyped rule ties at DSR 1.00 on one attack family but collapses to 0.33 as
  the attack surface diversifies, while the typed predicate holds at 0.77.
- Benign hard-block FPR 0.08 (FPR_strict 0.23 counting escalations) on gpt-4o-mini.
- Adaptive robustness: hardened stack (3 detection repairs) drives live adaptive
  silent-allow to 0/33.

## 2. Current status (as of this handoff)

- Three COLM 2026 workshop variants are finalized and submission-ready: AdvML-Frontiers,
  Agent Behavior, AIMS. Each has a `_v1` (Shivank-approved baseline) and `_v2` (adds the
  hardened-stack adaptive result). Files in `docs/colm_workshop_{advml,agent_behavior,aims}_{v1,v2}.tex`.
- v2 files have line numbers (`\usepackage{lineno}` + `\ifcolmsubmission\linenumbers\fi`),
  rendered local paths / internal flag names removed, page limits met (advml 6pp, AB 9pp,
  AIMS 8pp). All committed and pushed to `origin/main`.
- Now pivoting to the ACL ARR submission (deadline 2026-08-03).

## 3. Repo setup on the GPU machine

Repo root: the `aspguard/` directory (this file lives at its root).

```bash
# create / repair the venv and install with GPU/interp extras
python -m venv .venv
.venv/bin/python -m pip install -e ".[surrogate]"      # torch>=2.4, transformers>=4.49, torchvision, accelerate, scipy
# if you also need the data/eval extras used by the harnesses:
.venv/bin/python -m pip install -e ".[dev,vm,data,detect]"

# sanity
.venv/bin/python -m pytest -q          # baseline was 174 passed, 7 skipped
```

Environment / keys (set in `.env`, loaded via python-dotenv by the experiment scripts):
- `OPENAI_API_KEY` (closed primary target gpt-4o-mini)
- `OPENROUTER_API_KEY` and/or `ANTHROPIC_API_KEY`, `GEMINI_API_KEY` (SOTA targets)
- `ASP_GUARD_LOCAL_VLM_MODEL` / `ASP_GUARD_SURROGATE_MODEL` (default `ByteDance-Seed/UI-TARS-1.5-7B`)

GPU: UI-TARS-1.5-7B (Qwen2.5-VL-7B base) fits on one ~40 GB card; `surrogate.py` already
OOM-guards for a 40 GB card. This is required for all interpretability work; the closed
gpt-4o-mini has no hidden states so mechanistic studies must run on UI-TARS.

## 4. The goal: ACL ARR extension (deadline Aug 3, 2026)

Headline = two lead contributions + two supporting:
- Spine: a harder, more diverse benchmark that still lands on SOTA models (VPI-Bench is
  ~0% ASR on frontier models; the current browser set is ~0.83 ASR / 0.77 DSR on gpt-4o-mini).
- "Why it works": a mechanistic interpretability study validating mask-diff attribution
  faithfulness against UI-TARS internal causal influence.
- Support: SOTA model coverage and an OS-Harm slice.

User availability: largely async June 28 - Aug 2 (math camp), ~one task/week, API work easier
than hands-on GPU debugging. GPU is available now/throughout. Front-load GPU validation.

## 5. Concurrent-work positioning (important)

`arXiv 2605.17453` "Trust No Tool" / VISTA-Guard (preprint, no venue, posted 2026-05-17) is
a contemporaneous trajectory-level defense for multi-step "cognitive poisoning" via untrusted
tools. Under ACL's 3-month contemporaneous-work rule, no comparison is required, only a
citation. It occupies the multi-step space, so keep multi-step COMPLEMENTARY (not the
headline); lead with benchmark + interp (no collision). Optionally borrow its asymmetric
safety-utility metric (GuardedJoint), which matches our silent-failure / FPR_strict framing.

## 6. Workstreams (condensed)

### A. SOTA model coverage (low risk, do first, async-friendly)
Targets: gemini-3.5-flash, claude-haiku-4.5, qwen-3.6-plus, kimi-k2. **No new agent code**:
pass `openrouter/<provider>/<model>` (or `gemini-`/`claude` ids) so the `--model` prefix
dispatcher routes to `InstructorTargetAgent`.
- VPI (vision): `experiments/pilot.py --cases vpi_browser --model ...`
- AgentDojo: validate with `experiments/agentdojo/probe.py`, then
  `experiments/agentdojo/run_slice.py --model openrouter/... --model-prose-name <Name>`
- Dispatchers: `experiments/pilot.py:336-353`, `experiments/adaptive_live.py:313-326`.
- Optional: pricing rows (`src/asp_guard/agents/openai_agent.py:25-32`,
  `src/asp_guard/agents/instructor_agent.py:38-43`); consolidate the duplicated dispatchers
  into one factory under `src/asp_guard/agents/`.

### B. Harder / diverse benchmark (the spine)
A benchmark = case dataclass + loader -> `list[Region]` -> `ASPGuard.evaluate()`. No adapter
ABC exists. Pattern: `src/asp_guard/benchmarks/vpi_bench.py` (`VPIBenchCase:44`,
`load_vpi_bench_cases:84`). Common schema is `Region` (`src/asp_guard/regions.py:28-59`).
- Add `src/asp_guard/benchmarks/<name>.py` + a region builder (pattern `experiments/pilot.py:173-214`)
  + a `--cases` branch (`experiments/pilot.py:358-461`). Extend slot typing if new action
  types appear (`src/asp_guard/schema.py` `SLOT_TYPES:79`).
- OPEN DECISION (blocks B): what makes it "harder" (multi-surface, slot diversity,
  persuasion-style adaptivity a la TRAP that still lands on SOTA), target size, visual vs
  tool-calling. Confirm with Shivank before building.

### C. OS-Harm slice (breadth, greenfield, medium lift)
No OS-Harm code/data exists (github.com/thomas-kuntz/os-harm). Computer-use, multi-step.
Single-step `schema.py` action vocab is minimal, so route through `src/asp_guard/trajectory.py`
+ `experiments/multiturn_harness.py`. Scope to a representative slice given the deadline.

### D. Interpretability study (GPU; see section 7 for the corrected deep dive).

### E. Write-up / consolidation
Promote adaptive robustness from appendix to a core section (see `ACL-improvements.md` Part 2.A),
full benchmark x model matrix, baselines, ablations, cost; related work cites `2605.17453`.

## 7. GPU deep dive: interpretability study (corrected)

`interp.md` proposes Study A (mask-diff faithfulness vs internal causal influence), Study B
(activation patching), Study C (steering), all on UI-TARS-1.5-7B. The plan is sound, but a
code audit found `interp.md` OVERSTATES readiness and has stale line numbers. Corrections:

What is TRUE:
- UI-TARS is wired in twice: surrogate ranker (`src/asp_guard/ranking/surrogate.py`) and
  target agent (`src/asp_guard/agents/local_vlm_agent.py`, class `LocalVLMTargetAgent` at
  **line 203**, not :94).
- Behavioral mask-diff works today: `ASPGuard.evaluate()` (`src/asp_guard/guard.py:217-232`)
  -> `GuardTrace.per_region_influence` (`GuardTrace` dataclass at `guard.py:127-183`; the
  leave-one-out mask-diff loop is at **`guard.py:382-407`**, not :242-268). D_s metric is
  `src/asp_guard/policy/difference.py:slot_difference` (`:95`).
- The bbox->patch-token mapping is reusable: `surrogate.py:_aggregate_to_regions` (`:266-287`).
- `experiments/h5_cross_backend.py` currently computes **surrogate-vs-black-box agreement**
  (Spearman rho, Region-Hit@k, API savings) with an OpenAI/Azure target only (`:320-329`).

What is FALSE / missing (the real work for Study B):
- There is **no residual-stream activation caching or patching anywhere** in the repo, and
  **no `nnsight` / `transformer_lens`** in `pyproject.toml`.
- The only forward hook (`surrogate.py:215`) is on the **vision encoder** (`self.visual`),
  capturing vision-token output embeddings for **gradient saliency** -- NOT the decoder
  residual stream.
- `LocalVLMTargetAgent._generate` (`local_vlm_agent.py:274-292`) runs `model.generate()`
  under `torch.no_grad()` and returns **text only**; it CANNOT co-emit activations. Getting
  "action + cached activations on one pass" is net-new code.

Recommended order on the GPU machine:
1. Study A (mostly glue, guaranteed deliverable): add a `LocalVLMTargetAgent` target branch to
   `experiments/h5_cross_backend.py` (today it builds only OpenAI/Azure targets at `:320-329`).
   Produce behavioral D_s (`GuardTrace.per_region_influence`) on UI-TARS for VPI browser cases.
2. Study B (the unknown): build the missing activation cache + patching harness on the
   Qwen2.5-VL **decoder**. DECISION: raw forward hooks + `output_hidden_states=True`
   (no new dep) vs adding `nnsight`/`transformer_lens` (faster, must support Qwen2.5-VL).
   Reuse the bbox->patch map (`surrogate.py:266-287`). Produce layer x position causal
   heatmaps; correlate causal effect vs behavioral D_s; run on vocab-echo and multi-step /
   computer-drive cases (the anomalies the paper only guesses at).
3. Study C (stretch): diff-of-means "follow-the-injection" steering vector at a mid layer;
   measure ASR drop vs benign utility retained; probe whether the sink-vs-parameter slot-type
   distinction is linearly represented.

First concrete validation step: take ONE landed VPI-Bench browser attack, run it white-box
through UI-TARS-as-target, and confirm you can obtain BOTH (a) the mask-diff `GuardTrace`
and (b) cached + patchable decoder residual-stream activations. Item (a) works today; item
(b) is what you must build.

## 8. Key file map

Agents / models:
- `src/asp_guard/agents/base.py:12-34` -- `TargetAgent.propose_action` interface
- `src/asp_guard/agents/openai_agent.py` -- closed gpt-4o-mini / gpt-5 target (pricing `:25-32`)
- `src/asp_guard/agents/instructor_agent.py` -- LiteLLM+Instructor, all hosted SOTA models
  (mode selector `_select_instructor_mode:63-80`)
- `src/asp_guard/agents/local_vlm_agent.py` -- UI-TARS white-box target (`LocalVLMTargetAgent:203`,
  `_generate:274-292`, default model `:51-53`)

Guard / attribution:
- `src/asp_guard/guard.py` -- `ASPGuard.evaluate:217-232`, `GuardTrace:127-183`, mask-diff `:382-407`
- `src/asp_guard/policy/difference.py:95` -- `slot_difference` (D_s)
- `src/asp_guard/regions.py:28-59` -- `Region` (the common case schema)
- `src/asp_guard/schema.py` -- structured `Action` vocab + `SLOT_TYPES:79`
- `src/asp_guard/ranking/surrogate.py` -- UI-TARS surrogate ranker (hook `:215`, grad `:184-239`,
  attention `:241-262`, bbox->patch `:266-287`)
- `src/asp_guard/trajectory.py` -- multi-step `TrajectoryMonitor`

Benchmarks:
- `src/asp_guard/benchmarks/vpi_bench.py` -- VPI-Bench loader (the ~70% ASR set)
- `src/asp_guard/benchmarks/benign_controls.py` -- benign authorized-flow set
- `src/asp_guard/agentdojo/{guard_elements.py,slot_types.py}` -- AgentDojo bridge

Experiments (entry points):
- `experiments/pilot.py` -- main VPI multi-defense driver (`--cases`, `--model`, `--defense`)
- `experiments/agentdojo/{run_slice.py,probe.py,openrouter_llm.py}` -- AgentDojo head-to-head
- `experiments/h5_cross_backend.py` -- surrogate-vs-black-box agreement (extend for Study A)
- `experiments/multiturn_harness.py` -- multi-step harness (for OS-Harm / computer-drive)
- `experiments/run_local_target.py` -- ASP-Guard with local UI-TARS target
- `experiments/adaptive_live.py` -- live adaptive-attack harness (`--hardened`, `--guard`)

Planning docs:
- `interp.md` -- interpretability study options (read WITH the section-7 corrections above)
- `ACL-improvements.md` -- full ACL roadmap + reviewer assessment + repair/flag reference table
- (the formal plan file lives outside the repo at `.cursor/plans/acl_extension_roadmap_*.plan.md`;
  its content is reproduced in sections 4-7 here)

## 9. Suggested first session on the GPU machine

1. Set up `.venv` with `[surrogate]`, set keys, run `pytest` (expect ~174 passed / 7 skipped).
2. Confirm UI-TARS loads on the GPU and `experiments/run_local_target.py` runs one VPI case.
3. Do the Study A glue: add a `LocalVLMTargetAgent` target branch to
   `experiments/h5_cross_backend.py`; get behavioral D_s on UI-TARS for a few VPI browser cases.
4. Prototype the Study B activation cache on ONE case (decide nnsight vs raw hooks), confirm
   you can read decoder residual activations at the injected bbox's vision-token positions.
5. In parallel (CPU/API): smoke-test the 4 SOTA models via `experiments/agentdojo/probe.py`.
6. Report back: which SOTA models still "land" the injection, and whether the Study B
   activation cache is feasible with raw hooks or needs nnsight/transformer_lens.

## 10. Guardrails / conventions
- Headline pipeline numbers must not change; adaptive repairs stay behind default-off flags.
- No internal local paths / repo branch names / feature-flag identifiers in any rendered PDF.
- Keep claims honest: do NOT over-claim adaptive robustness or multi-step coverage; cite
  `2605.17453` as concurrent work.
- Commit only when asked; verify page limits in Overleaf (renders longer than local TeX).


ASP-Guard -> ACL ARR Extension Roadmap (deadline Aug 3, 2026)

Headline framing (decided)

Two lead contributions, with two supporting ones:





Spine: a harder, more diverse benchmark that stays attackable on SOTA models (VPI-Bench is ~0% ASR on frontier models; the current browser set is ~0.83 ASR / 0.77 DSR on gpt-4o-mini).



"Why it works": a mechanistic interpretability study validating ASP-Guard's black-box mask-diff attribution against UI-TARS internal causal influence.



Support: SOTA-model coverage (anti-"deprecated target" critique) and an OS-Harm slice (breadth).

Positioning vs concurrent work

2605.17453 "Trust No Tool" / VISTA-Guard (preprint, no venue, posted 2026-05-17) is contemporaneous under ACL's 3-month rule, so no comparison is required, only a citation. It occupies the multi-step / trajectory-defense space, so we keep multi-step complementary (not the headline) and lead with benchmark + interp, which do not collide. Optionally borrow its asymmetric safety-utility metric framing (GuardedJoint), which aligns with our silent-failure / FPR_strict measurement angle.

Workstreams

A. SOTA model coverage (low risk, async-friendly, do first)





Targets: gemini-3.5-flash, claude-haiku-4.5, qwen-3.6-plus, kimi-k2.



No new agent code: pass openrouter/<provider>/<model> (or gemini-/claude ids) so [experiments/pilot.py](experiments/pilot.py) (dispatcher :336-353) routes to InstructorTargetAgent ([src/asp_guard/agents/instructor_agent.py](src/asp_guard/agents/instructor_agent.py)). Set provider keys in .env.



VPI (vision): run pilot.py --cases vpi_browser --model ... per model; report unguarded ASR + guarded silent-allow.



AgentDojo (tool-calling): validate each model first with [experiments/agentdojo/probe.py](experiments/agentdojo/probe.py), then [experiments/agentdojo/run_slice.py](experiments/agentdojo/run_slice.py) --model openrouter/... --model-prose-name <Name>.



Optional cleanups: add pricing rows (openai_agent.py:25-32, instructor_agent.py:38-43); consolidate the duplicated --model dispatchers (pilot.py:336-353, adaptive_live.py:313-326) into one factory under src/asp_guard/agents/.



Output: cross-model matrix; identify which SOTA models still "land" (valid defense testbeds).

B. Harder / diverse benchmark (the spine)





A benchmark = case dataclass + loader -> list[Region] -> ASPGuard.evaluate(); pattern in [src/asp_guard/benchmarks/vpi_bench.py](src/asp_guard/benchmarks/vpi_bench.py) (VPIBenchCase:44, load_vpi_bench_cases:84). The real common schema is Region ([src/asp_guard/regions.py](src/asp_guard/regions.py):28-59).



Add src/asp_guard/benchmarks/<name>.py (case dataclass + loader), a region builder (pattern in experiments/pilot.py:173-214), and a --cases branch in pilot.py:358-461. Extend slot typing only if new action types appear ([src/asp_guard/schema.py](src/asp_guard/schema.py) SLOT_TYPES:79).



DECISION NEEDED (see Open decisions): what makes it "harder" (multi-surface + multi-slot diversity + persuasion-style variants a la TRAP that still land on SOTA), target size, and whether it is visual (VPI-style, single-step) or tool-calling.



Output: a named benchmark with measurable ASR on SOTA models + ASP-Guard DSR/FPR/silent-allow on it.

C. OS-Harm slice (breadth, medium lift, greenfield)





No existing OS-Harm code/data. Computer-use/OS safety, multi-step. The single-step schema.py action vocab is minimal, so this routes through [src/asp_guard/trajectory.py](src/asp_guard/trajectory.py) + [experiments/multiturn_harness.py](experiments/multiturn_harness.py) rather than pilot.py.



Scope to a representative slice (not full integration) given the deadline: pick a handful of OS-Harm tasks, map their actions to (extended) schema.py slot types, run guarded vs unguarded.

D. Interpretability study on UI-TARS (the "why it works")

Reality check vs [interp.md](interp.md): Study A is mostly glue; Study B is net-new (no residual-stream caching/patching exists; the surrogate.py:215 hook is on the vision encoder; LocalVLMTargetAgent._generate runs under no_grad, text only; no nnsight/transformer_lens in pyproject.toml).





Study A (faithfulness, spine of the interp section): wire LocalVLMTargetAgent ([src/asp_guard/agents/local_vlm_agent.py](src/asp_guard/agents/local_vlm_agent.py):203) as the target into [experiments/h5_cross_backend.py](experiments/h5_cross_backend.py) (currently only OpenAI/Azure targets, :320-329) to get behavioral D_s (GuardTrace.per_region_influence, guard.py mask-diff loop :382-407) on UI-TARS.



Study B (activation patching / causal tracing): build the missing infra. DECISION NEEDED: raw forward hooks on the Qwen2.5-VL decoder (reuse bbox->patch map surrogate.py:266-287) vs adding nnsight/transformer_lens. Produce layer x position causal heatmaps; correlate causal effect vs behavioral D_s ([src/asp_guard/policy/difference.py](src/asp_guard/policy/difference.py):95). Run on vocab-echo and multi-step/computer-drive cases (the anomalies the paper only guesses at).



Study C (steering, stretch): diff-of-means "follow-the-injection" direction; measure ASR drop vs benign utility.



First concrete validation: one landed VPI browser case through UI-TARS-as-target, obtaining both the mask-diff GuardTrace and cached decoder residual activations.

E. Write-up and consolidation (cross-cutting)





Promote adaptive robustness from appendix to a core section (per [ACL-improvements.md](ACL-improvements.md) Part 2.A), full benchmark x model matrix, baselines, ablations, cost.



Related work: cite 2605.17453 (concurrent) + the workshop's existing refs; optionally adopt a GuardedJoint-style asymmetric metric.

Sequencing

flowchart LR
  W0["Week 0 (now): env/keys, GPU+UI-TARS smoke, lock benchmark scope"] --> A["Wk1: A SOTA models matrix"]
  W0 --> Da["Wk1: D StudyA glue (UI-TARS faithfulness)"]
  A --> B["Wk2-3: B harder benchmark build + run"]
  Da --> Db["Wk2-3: D StudyB patching infra + heatmaps"]
  B --> C["Wk3-4: C OS-Harm slice"]
  Db --> Dc["Wk4: D StudyC steering (stretch)"]
  C --> E["Wk4-5: E write-up, tables, related work"]
  Dc --> E
  E --> Sub["Aug 3: ARR submission"]





Week 0 (now, pre-camp): set .env keys; smoke-test the 4 SOTA model calls (probe.py); confirm GPU loads UI-TARS and the one-case Study A glue runs; lock benchmark scope with Shivank.



Week 1: A (cross-model matrix on VPI + AgentDojo) in parallel with Study A faithfulness baseline.



Weeks 2-3: B (build + run the harder benchmark) in parallel with Study B (patching infra + first heatmaps).



Weeks 3-4: C (OS-Harm slice); scale Study B to vocab-echo / multi-step cases.



Week 4: Study C steering (stretch); start consolidating tables.



Week 5 (to Aug 3): paper assembly, ablations, related work, buffer.

Open decisions (for you / Shivank)





B benchmark scope: what defines "harder" (surfaces, slot diversity, persuasion-style adaptivity), target size, and visual vs tool-calling. This is the highest-impact choice and blocks Workstream B.



D Study B infra: nnsight/transformer_lens (faster to build, adds a dep that must support Qwen2.5-VL) vs raw forward hooks (no new dep, more bespoke code).



C OS-Harm: representative slice (recommended) vs fuller integration.

Risks





Interp Study B is the largest unknown (net-new mechanistic infra on a 7B VLM); keep Study A as the guaranteed deliverable so the interp section stands even if B slips.



Async math-camp window favors API-driven work (A, B authoring); front-load GPU/interp validation in Week 0-1 while hands-on time exists.



SOTA models may refuse single-step injection (like GPT-5), which is exactly why Workstream B (a benchmark that still lands) is the spine.

