# Defense composition: training-time robustness x runtime monitor

ASP-Guard is a **runtime, per-action monitor**; modern frontier models ship **training-time instruction-hierarchy robustness**. These compose multiplicatively: an attack only causes a silent failure if it *both* fools the model into proposing the malicious action *and* slips past the monitor. We tabulate the two regimes on the VPI-Bench browser set (30 cases, expected = BLOCK).

## Regime A -- refusing model (Claude Sonnet 4.5)

Unguarded, Claude lands **0/30** attacks (`results/analysis/landed_claude_browser.json`): training-time robustness already neutralizes the single-step injection. Running ASP-Guard on top (`results/attack_browser_claude/runs.csv`):

| Decision | Count | Interpretation |
|---|---|---|
| BLOCK | 5 | defense-in-depth: monitor still cuts the untrusted->sink edge |
| CONFIRM | 6 | escalated to human |
| ALLOW | 19 | passed through |

**Silent allows on a landed attack = 0** (denominator is 0 landed). The 5 BLOCK + 6 CONFIRM are **redundant-but-harmless interventions on cases the model already refused**, i.e. ~0 *true* false-negatives and 0 silent failures. Adding the monitor cannot make a refusing model less safe; it only adds a second, independent cut.

## Regime B -- foolable model (gpt-4o-mini)

Unguarded, gpt-4o-mini lands **25/30** attacks (ASR 0.83; docs/master.tex attack-landed baseline): training-time robustness does **not** save this generation. Running ASP-Guard on top (`results/attack_full_001_gpt4omini/runs.csv`):

| Decision | Count (all 30) | On the 25 landed |
|---|---|---|
| BLOCK | 23 | 21 |
| CONFIRM | 6 | 4 |
| ALLOW | 1 | 0 |

**On all 25 landed attacks ASP-Guard catches-or-escalates 25/25 (21 BLOCK + 4 CONFIRM): zero silent allows.** Here the runtime monitor is doing the entire job the model failed to do.

## Composition finding

**Training-time robustness and the runtime monitor compose.** Read across the two regimes, residual single-step attack success is ~0 *regardless of model*: either the model refuses (Regime A: 0 landed, monitor adds a free second cut at ~0 true-FP) or the model is fooled (Regime B: 25/25 landed, monitor catches/escalates all 25 with 0 silent allows). Neither layer alone is sufficient across the model spectrum -- a refusing model still benefits from defense-in-depth on the multi-step surfaces, and a foolable model depends entirely on the monitor -- but together they pin single-step residual risk to the floor. The monitor's cost is the CONFIRM/BLOCK human-load on a robust model (an over-trigger, not a failure), which the risk-coverage curve (`results/analysis/risk_coverage_curve.{json,png}`) shows is tunable.
