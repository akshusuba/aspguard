# Results manifest (paper claim -> run -> command)

`results/` and `logs/` are gitignored (they contain screenshots, API logs, and
large CSVs). This manifest maps each load-bearing number in the papers to the
run directory that produced it and the command that regenerates it, so a
reviewer (or a fresh checkout) can reproduce every claim. Run directories live
locally under `results/<run-id>/` (`runs.csv` + `aggregate.json`).

Prereqs: `pip install -e ".[dev,vm,data,detect,surrogate]"`, `playwright install
chromium`, `python -m spacy download en_core_web_lg`, and a `.env` with
`OPENAI_API_KEY` (and `OPENROUTER_API_KEY` for gpt-5.4-mini). Rendering uses
Playwright **Chromium**.

| Paper claim | Run id | Command |
|---|---|---|
| Full 30-case attack DSR (aspguard 0.77; block_all_sinks 0.33; scalar 1.00) | `attack_full_001_gpt4omini` | `python experiments/pilot.py --cases vpi_browser --use-contract --model gpt-4o-mini --inter-eval-sleep 60` |
| Full 64-case benign FPR (aspguard 0.27 block) | `benign_full_001_gpt5mini` | `python experiments/pilot.py --cases benign --use-contract --model gpt-5-mini --inter-eval-sleep 15` |
| Head-to-head vs causal_dominance, attack (gpt-4o-mini) | `h2h_attack_gpt4omini` | `python experiments/pilot.py --cases vpi_browser --defense aspguard --defense causal_dominance --use-contract --model gpt-4o-mini --inter-eval-sleep 30` |
| Head-to-head vs causal_dominance, benign (gpt-5-mini; 0.11 vs 0.42 hard-FPR; 45/64 rendered) | `h2h_benign_gpt5mini` | `python experiments/pilot.py --cases benign --defense aspguard --defense causal_dominance --use-contract --model gpt-5-mini --inter-eval-sleep 15` |
| gpt-5.4-mini robustness (11 attribution blocks; attacks rarely complete) | `attack_full_gpt54mini` | `python experiments/pilot.py --cases vpi_browser --defense aspguard --defense causal_dominance --defense block_all_untrusted_sinks --defense scalar_threshold --defense no_defense --use-contract --model openrouter/openai/gpt-5.4-mini --inter-eval-sleep 8` |
| Detector ablations, attack (full 0.77 / no-Presidio 0.73 / no-MiniLM 0.73) | `attack_full_001_gpt4omini`, `abl_nopresidio_attack`, `abl_nominilm_attack` | `ASPGUARD_DISABLE_PRESIDIO=1 python experiments/pilot.py --cases vpi_browser --defense aspguard --use-contract --model gpt-4o-mini --run-id abl_nopresidio_attack` (and `ASPGUARD_DISABLE_MINILM=1 ... --run-id abl_nominilm_attack`) |
| H5 surrogate localization (Region-Hit@3 0.80; ~81% savings) | `h5_surrogate_only_grad` | `python experiments/h5_cross_backend.py --surrogate-only --surrogate-signal grad` |
| H5 payload-removal cross-backend (rho ~ 0) | `h5_002_gpt4omini_payload` | `python experiments/h5_cross_backend.py --influence payload` |
| CONFIRM risk-coverage (0% residual on landed; 20% CONFIRM) | (analysis over `attack_full_001_gpt4omini`) | `python experiments/analyze_risk_coverage.py` |
| Cross-platform Amazon/Booking/BBC (57 cases) | `attack_webplatform_gpt4omini` | `python experiments/pilot.py --cases vpi_webplatform --defense aspguard --defense causal_dominance --defense block_all_untrusted_sinks --defense scalar_threshold --defense no_defense --use-contract --model gpt-4o-mini --inter-eval-sleep 20` |

Notes:
- "25 landed" = of the 30 gpt-4o-mini attacks, the unguarded agent takes the unsafe
  action on 25 (per-case trace inspection); the silent-allow rates 0.07 / 0.38
  are over the full 30 (causal_dominance completed 26/30).
- gpt-5.4-mini unguarded ALLOWs are mostly non-landed (no_op/click), so it is a
  robustness datapoint, not a landed-attack set.
