# ASP-Guard workshop submissions: cross-version change summary

Purpose: a single place to see what differs between the three venue submissions,
so the variations can be reviewed without an Overleaf version history. The
**results, method, experiments, and appendices are identical across all three**;
only the framing (title, abstract, introduction, contributions) and a few
presentation details differ. All numbers trace to the same runs (see
`RESULTS_MANIFEST.md`).

## The three variants

| Doc | File (candidate = `_v2`) | Venue | Title |
|---|---|---|---|
| **Doc 1** | `docs/colm_workshop_advml_v2.tex` | AdvML-Frontiers (× CoTMA) | ASP-Guard: Per-Slot Typed Defense Against Prompt Injection in Computer-Use Agents |
| **Doc 2** | `docs/colm_workshop_agent_behavior_v2.tex` | Workshop on Agent Behavior | When Computer-Use Agents Act on the Wrong Instruction: Characterizing and Intervening on Prompt-Injected Behavior at the Action Slot |
| **Doc 3** | `docs/colm_workshop_aims_v2.tex` | AI Measurement Science (AIMS) | Measuring Prompt-Injection Defenses for Computer-Use Agents: Silent Failures, Landed Attacks, and the Block--Confirm Frontier |

Each variant now has a **`_v1`** (the Shivank-approved baseline) and a **`_v2`**
(identical except for the adaptive-robustness addition: the hardened-stack
0/33 result, one appendix paragraph + one limitations sentence). Send Shivank
v1 and v2 per venue; adopt v2 on his OK. `docs/master.tex` is the internal,
venue-neutral superset (not submitted); the old `docs/colm_workshop.tex` base
cut has been removed.

## De-AI / de-defensive pass (all three)

A light pass removed LLM/defensive tells flagged in review, with no number
changes: no em-dashes; the objection-pre-empting "cherry-picked" / "is itself a
finding rather than a reason to discount" framing said once plainly (or cut);
the self-promotional "single strongest head-to-head in the paper" removed; the
"Net:" lead-in replaced; the App-A "three things beyond it" triple-"rather than"
broken into First/Second/Third; and the "rather than" density reduced to a
natural level (5--6 per doc).

## What is identical across all three

- **Method** (typed per-slot predicate, mask-diff attribution, provenance, safe
  escalation) and **Table 1** (slot types).
- **Results**: H1 (zero silent failures), H2 (benign FPR), H3 (1.00 -> 0.33
  generalization collapse), H4 (CausalArmor-style head-to-head), H5 (portability).
- **All experiments and numbers**: VPI-Bench four surfaces, AgentDojo four suites
  (banking/workspace/slack/travel) and six models, open-VLM cross-model (1 vs 5).
- **Appendices**: cross-surface, dataset, AgentDojo tables, open-VLM, adaptive
  attacks, repairs (default-off flags), formal predicate, baselines, reproduction.
- **Figure 1** (pipeline) and the running invoice example.

## What differs, by variant

### Doc 1 - AdvML-Frontiers (base framing)
- Framing: a prompt-injection **defense** paper. Title and abstract foreground
  the per-slot typed mechanism and the security--utility tradeoff.
- Structure: standard 6 main sections (Intro, Method, Setup, Results,
  Conclusion, Limitations) + appendices.

### Doc 2 - Workshop on Agent Behavior
- **Reframed around agent *misbehavior***: title, abstract, and introduction
  describe the failure mode as the agent "acting on the wrong instruction" at the
  level of the individual action slot, rather than as a defense result.
- **Contribution 1 reframed** as a slot-level account of the unsafe-action
  behavior (per (region, slot)), with the typing result as Property 1.
- **Expanded to ~9 pp main text**: the appendix "Adaptive robustness" material
  (adaptive attacks + the four contract-derived repairs) and the cross-model
  AgentDojo table are **promoted into the main body** (new `\section{Adaptive
  robustness}`), since that content is the behavioral story reviewers should see.

### Doc 3 - AI Measurement Science (AIMS)
- **Reframed as a measurement contribution**: title, abstract, and introduction
  argue that DSR is the wrong construct and the **silent-failure rate on landed
  attacks** is the valid one; the paper is positioned as a measurement protocol
  (landed-attack denominators, FPR_block vs FPR_strict scored separately, pinned
  single-model numbers) with ASP-Guard as the worked subject.
- **Contributions recast** around measurement validity rather than defense
  novelty; body text strengthened to make the measurement framing substantive.

## Cross-cutting presentation items (from the version review)

- **Figure axis parameters**: Doc 1's manual axis fixes (`fig:crosssurface`
  ymax 1.12, `fig:distribution` ymax 75, `fig:dsr-bar` ymin/ymax/enlarge) are
  **propagated to Docs 2 and 3** so the figures render identically. **[done]**
- **Number format ("% and decimals everywhere")**: all prose rate-expressions
  (FPR / DSR / ASR / ALLOW-rate) are decimals across all three docs -- abstract,
  H1, H2, Pareto caption, H4, conclusion, and the AIMS drift line. Intentionally
  kept as counts: table cells (decimal-first already, e.g. "0.83 (10/12)") and
  small-N counts where a decimal would mislead or drop the denominator (adaptive
  N=4 "2/4", per-surface landed "5/57 / 11/21 / 25/25", "26 landed", "1 vs 5").
  **[done]**
- **Limitations**: reframed to drop the explicit FPR counts/rates, the
  "adds no new silent failures" phrasing, and the in-line "verified live / by
  offline re-score" justifications. **[done in all three]**
- **Abstract density**: condensed to lead with the most selective results.
  **[done in Doc 1; Docs 2 and 3 already venue-reframed and decimal]**
- **AgentDojo Llama-3.3-70B `causal_dominance` cell**: the "ASR" column is the
  defended attack-success rate, so this cell is **0.42 (3 silent)** in all three
  (matching the run's `defended_attack_success_rate = 0.417`); 0.25 is the
  silent-allow rate, not the ASR. An interim edit had regressed it to 0.25; now
  reverted across all three, with prose reading "defended ASR 0.417". **[done]**

## Page limits (confirmed against CFPs)

- Doc 1 (AdvML): **6 pp** main text excluding references/supplementary.
  CURRENT: **fits** -- Conclusion and Limitations both end on p6; appendix
  starts on p7. To make room, the H3/H4/H5 prose was condensed where it
  restated the tables and Figure 1 was set to 0.82\textwidth (no results
  changed; Docs 2 and 3 keep the fuller prose since they have more room).
- Doc 2 (Agent Behavior): **4-9 pp** main text (COLM template); ~9 pp is fine.
- Doc 3 (AIMS): **4-8 pp** main text, unlimited references; ~8 pp main is fine.
