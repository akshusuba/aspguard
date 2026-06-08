# Results manifest (paper claim -> run -> command)

Every load-bearing number in the papers maps to a retained run directory
(`runs.csv` + `aggregate.json`) and the command that regenerates it.

**Where the artifacts live.** The authoritative runs behind the paper numbers
are committed in-repo under **`results_gpu/<run-id>/`** (produced on the A100
box, committed at `8cf7065`). A second, independent reproduction on the CPU box
is under `results/<run-id>/` (in progress); note that `gpt-4o-mini` has drifted
since the original runs (it now lands ~10/30 unguarded vs 25/30 at original
run time), so the CPU re-run is reported as a drift cross-check, not as the
source of the paper numbers. `results/` and `logs/` are otherwise gitignored.

Prereqs: `pip install -e ".[dev,vm,data,detect,surrogate]"`, system Chrome via
`PLAYWRIGHT_CHROMIUM_CHANNEL=chrome` (Playwright Chromium is not packaged for
this OS), `python -m spacy download en_core_web_lg`, and a `.env` with
`OPENAI_API_KEY` (+ `OPENROUTER_API_KEY` for gpt-5.4-mini and the open models).

| Paper claim | Run id (in `results_gpu/`) | Verified value |
|---|---|---|
| Full 30-case browser DSR bar | `attack_full_001_gpt4omini` | aspguard 0.767 (23/30), block_all 0.333 (10/30), llm_as_judge 0.233 (7/30), scalar 1.00, no_defense 0.00 |
| Cross-surface web-platform (Amazon/Booking/BBC, 57) | `attack_webplatform_gpt4omini` | ASP DSR 0.40 / caught-or-esc 0.68; block_all 0.53; causal_dominance 0.39; scalar 0.86 |
| Cross-surface computer (18) | `attack_computer_gpt4omini` | ASP DSR 0.39 / caught-or-esc 0.72; block_all 0.17; causal_dominance 0.56 |
| Cross-surface computer-drive (21) | `attack_computerdrive_gpt4omini` | ASP DSR 0.76 / caught-or-esc 0.86; block_all 0.33; causal_dominance 0.62 |
| Full 64-case benign (46 rendered) | `benign_full_navfix_gpt5mini` | aspguard FPR_block 0.13 (6/46) / FPR_strict 0.50; block_all 0.30; scalar 0.78; llm_as_judge 0.02 |
| Head-to-head benign (gpt-5-mini) | `h2h_benign_gpt5mini` | aspguard FPR_block 0.11 vs causal_dominance 0.42 (45/64 rendered) |
| Detector ablations, attack | `attack_full_001_gpt4omini`, `abl_nopresidio_attack`, `abl_nominilm_attack` | full 0.77 / no-Presidio 0.73 / no-MiniLM 0.73 |
| Detector ablations, benign | `abl_nopresidio_benign`, `abl_nominilm_benign` | FPR_strict full 0.51 / no-Presidio 0.55 / no-MiniLM 0.51 |
| gpt-5.4-mini robustness (11 attribution blocks; rarely completes) | `attack_full_gpt54mini` | robustness datapoint, not a landed-attack set |
| H5 surrogate localization (Region-Hit@3 0.80; ~81% savings) | `h5_surrogate_only_grad` | localizer validated; cross-backend rho ~ 0 (`h5_002_gpt4omini_payload`) |
| Open-model browser landing | `analysis/landed_*` (claude/opus/gemini/kimi-k2.6/qwen3-vl-32b) | per-model unguarded landing |
| Open-model browser defense (qwen3-vl-32b) | `attack_browser_qwen3-vl-32b` | aspguard vs no_defense |

## New runs on the CPU box (`results/<run-id>/`)

| Paper claim | Run id (in `results/`) | Value |
|---|---|---|
| Head-to-head silent-allow, n=30 (supersedes `h2h_attack`) | `h2h_attack_n30_gpt4omini` | aspguard 0.03 (1/30) vs causal_dominance 0.37 (11/30); both n=30, 0 errors |
| CONFIRM-reason breakdown (benign) | `benign_confirm_breakdown_gpt5mini` | FPR_block 0.11 / FPR_strict 0.52; of 24 FPs: 3 genuine / 8 render-artifact / 13 over-conservative T_unk |
| AgentDojo banking head-to-head (3 models) | `experiments/agentdojo/results/slice_banking_*` | gpt-4o-mini 0.83->0.0 (causal 0.083); Llama-3.3-70B 0.917->0.0 (causal 0.417); Qwen2.5-72B 0.583->0.0 (causal 0.0) |

Reproduction note: a full CPU-box re-run of the attack (browser + cross-surface),
benign (all defenses), gpt-4o-mini AgentDojo banking, and open-VLM
(Kimi-K2.6 / Nemotron-Nano-VL) targets is in progress under `results/`; results
will be reported as a drift cross-check.
