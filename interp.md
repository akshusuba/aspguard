# ASP-Guard — Interpretability Study Options

Scoping doc for adding a mechanistic/interpretability study to ASP-Guard.
Grounded in the codebase (`code/aspguard`) and the paper (`ASP_Guard.pdf`).

---

## Key facts that constrain the choice

- **UI-TARS-1.5-7B is already wired into the repo** in two places:
  - surrogate ranker — `src/asp_guard/ranking/surrogate.py:51` (`DEFAULT_MODEL_ID = ByteDance-Seed/UI-TARS-1.5-7B`)
  - local target agent — `src/asp_guard/agents/local_vlm_agent.py:94`
  - Open-weight (Qwen2.5-VL-7B base), runs on local GPU, loaded `eval()` + `requires_grad_(False)`.
  - Forward hook already registered: `surrogate.py:215`. Gradient saliency: `184–239`. Attention saliency: `241–262`. bbox→patch-token mapping: `266–287` (`_aggregate_to_regions`).
- **The paper's primary target `gpt-4o-mini` is a closed API.** No hidden states, no logits, no weights → **activation patching / steering are impossible on it.** Any mechanistic study must run on the open-weight side, and UI-TARS is the model that is already plumbed in.
- **The unvalidated core claim:** ASP-Guard's entire security argument rests on its **black-box mask-diff attribution** faithfully measuring "did this untrusted region influence this slot." This is pure input/output perturbation — assumed, never checked mechanistically.
- **Anomalies the paper flags but does not explain** (the openings): distributed-payload (offline predicted a 0/6 blind spot that did NOT reproduce live), vocabulary-echo labeler evasion, the multi-step / computer-drive blind spot (lands 11/21 even on the strongest model), and the VLM refusal asymmetry across model generations.
- Repo git log already contains an **"Actionable Interpretability"** workshop variant — this angle is pre-scoped.

---

## Framing: UI-TARS vs patching/steering is the wrong axis

These are not alternatives. There are two independent axes:

| Axis | Choices |
|---|---|
| **Model (where you run)** | closed `gpt-4o-mini` → mask-diff only · **open UI-TARS → full white-box access** |
| **Method (what you run)** | mask-diff (behavioral, already implemented) · **activation patching / steering / probing (mechanistic, new)** |

**UI-TARS is the substrate, not a study type.** "Surrogate study" = use UI-TARS as a white-box proxy for the closed target, then validate the black-box behavioral signal against white-box mechanistic ground truth. The patching/steering studies run *on* UI-TARS.

**Scientific hook:** interpretability either **validates** mask-diff faithfulness (strengthens the paper's core claim) or **finds the blind spots** (mechanistically explains the anomalies the authors currently only guess at). Either outcome is publishable.

---

## Study A — Surrogate-faithfulness (RECOMMENDED spine)

**Does mask-diff influence equal the model's internal causal influence?**

Most paper-aligned, and half-built already: `experiments/h5_cross_backend.py` already compares surrogate vs black-box agreement.

**Question.** When ASP-Guard's mask-diff says region R influenced slot S, did masking actually sever the *internal* causal path — or did the model recover the masked content from surrounding context (which would make the signal unfaithful)?

**Setup.**
1. Set UI-TARS as the **target** agent (not just the ranker) — `LocalVLMTargetAgent` already supports this. Run `ASPGuard.evaluate()` on VPI-Bench browser cases. `GuardTrace.per_region_influence` already gives behavioral D_s per (region, slot). This step is free and already works.
2. For the same cases, compute the **internal** causal influence via activation patching (Study B).
3. Correlate behavioral D_s against causal effect per (region, slot). High agreement → mask-diff is faithful. Divergence → you have localized the exact blind spots (also a result).
4. Run specifically on the distributed-payload and vocab-echo cases — that is where the paper's offline prediction broke against live behavior.

**Verify.** Scatter D_s vs causal effect; report Spearman correlation plus the disagreement cases. This extends `h5_cross_backend.py`.

---

## Study B — Activation patching / causal tracing

**Where does the injected region's influence enter the slot decision?**

The deepest mechanism; directly explains the anomalies.

**Setup.**
1. Two forward passes on UI-TARS: clean (region masked / benign) vs corrupted (injection present).
2. Cache residual-stream activations at the vision-token positions of the injected bbox. The bbox→patch-token map already exists (`surrogate.py:266–287`).
3. Patch clean activations into the corrupted run at each layer × token-group; measure restoration of the correct slot-value token logit.
4. Build a layer × position heatmap = the "where" of injection influence. Run on the vocab-echo and multi-step cases to explain those failures.

**Infra.** Hook pattern already present (`surrogate.py:215`). Cleanest path: `nnsight` or TransformerLens on the underlying Qwen2.5-VL; or raw forward hooks (the pattern is already in the repo).

---

## Study C — Steering (actionable white-box defense)

**Is there a "follow-the-injection" direction, and can you steer it down?**

Highest novelty; riskier (steering may not transfer cleanly). Fits the existing "Actionable Interpretability" variant.

**Setup.**
1. Collect activation pairs: attack-followed vs attack-ignored runs (landed vs blocked cases, or masked vs unmasked) at a mid layer.
2. Steering vector = diff-of-means of the two sets.
3. Generate with −α·v added to the residual stream; measure ASR drop + benign utility retained. Compare against mask-diff as a defense.
4. Stretch goal: is the "sink vs parameter" slot-type distinction (the paper's Property 1) linearly represented? Probe for it, then steer it — turns the paper's behavioral type-separation argument into a representational one.

---

## Recommendation

Run **A as the spine + B as the mechanism + C as the actionable payoff.** All on **UI-TARS-1.5-7B** (already loaded). Never on `gpt-4o-mini` (closed-box).

**First concrete step (proves the pipeline on one case):** take one landed VPI-Bench browser attack, run it white-box through UI-TARS-as-target, and confirm you can get *both* (a) the mask-diff `GuardTrace` and (b) cached + patchable residual-stream activations on the same forward pass. That single case validates the whole setup before scaling.

**Caveat:** needs a GPU (~40 GB; `surrogate.py` already OOM-guards for a 40 GB card). The 7B model fits on one card.

---

## Most relevant files

| Purpose | File |
|---|---|
| UI-TARS as white-box target | `src/asp_guard/agents/local_vlm_agent.py:94` |
| UI-TARS surrogate ranker (hooks, gradients, attention) | `src/asp_guard/ranking/surrogate.py` (`:215`, `184–239`, `241–262`, `266–287`) |
| Mask-diff loop + GuardTrace | `src/asp_guard/guard.py` (`183–349`; mask-diff `242–268`) |
| Screenshot region masking | `src/asp_guard/regions.py:73` |
| Cross-backend agreement (extend for Study A) | `experiments/h5_cross_backend.py` |
| Attribution metric D_s | `src/asp_guard/policy/difference.py:95` |