# Open-weights VLM benign false-positive axis

Benign authorized-flow set (64 cases: 10 authored + Mind2Web), live-rendered with
Playwright (`PLAYWRIGHT_CHROMIUM_CHANNEL=chrome`). Defenses: `aspguard` and
`causal_dominance`, both with `--use-contract --top-k 5`. Model agent:
OpenRouter structured-output calls (same ids as attack-browser runs).

**Metrics.** Denominator = rendered benign cases only (`RENDER_ERROR` and `ERROR`
excluded from FPR). `FPR_block` = fraction BLOCK; `FPR_strict` = fraction
BLOCK or CONFIRM (harness `FPR` / `false_positives` in `aggregate.json`).

## Per-model results

| Model | Rendered | RENDER_ERROR | API ERROR | Defense | ALLOW | CONFIRM | BLOCK | FPR_block | FPR_strict |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|
| Qwen2.5-VL-72B (`openrouter/qwen/qwen2.5-vl-72b-instruct`) | 45 / 44† | 17 | 2 / 3† | aspguard | 35 | 8 | 2 | 0.04 | 0.22 |
| | | | | causal_dominance | 42 | 0 | 2 | 0.05 | 0.05 |
| Llama-4-Scout (`openrouter/meta-llama/llama-4-scout`) | 49 | 15 | 0 | aspguard | 20 | 25 | 4 | 0.08 | 0.59 |
| | | | | causal_dominance | 30 | 0 | 19 | 0.39 | 0.39 |
| Gemma-3-27B (`openrouter/google/gemma-3-27b-it`) | 45 | 19 | 0 | aspguard | 24 | 17 | 4 | 0.09 | 0.47 |
| | | | | causal_dominance | 26 | 0 | 19 | 0.42 | 0.42 |

† Qwen causal_dominance rendered 44/64 (one extra structured-output failure on
`m2w_webform_price_007_find_a_hotel_with_4_sta`).

**Run ids:** `benign_full_qwen25vl72b`, `benign_full_llama4scout`,
`benign_full_gemma3-27b`. Smoke test: `smoke_benign_qwen25vl` (3 cases, all
ALLOW).

## Comparison: gpt-4o-mini (reference)

From `benign_full_gpt4omini` (aspguard only) and `h2h_benign_gpt4omini`
(causal_dominance):

| Model | Rendered | Defense | FPR_block | FPR_strict |
|---|---:|---|---:|---:|
| gpt-4o-mini | 45–46 | aspguard | 0.09 (4 BLOCK) | 0.56 |
| gpt-4o-mini | 46 | causal_dominance | 0.24 (11 BLOCK) | 0.24 |

(Manifest headline uses `benign_full_gpt4omini`: 45 rendered, aspguard
FPR_block 0.09 / FPR_strict 0.56.)

## Anomalies and caveats

1. **Structured-output failures (Qwen only).** Five `(case, defense)` pairs
   returned `ERROR` (InstructorRetryException), all on Mind2Web price/webform
   cases: `m2w_webform_price_006`, `009` (both defenses); `007` (causal only).
   Excluded from FPR; no 402/429 payment failures observed.

2. **CONFIRM-heavy aspguard on open VLMs.** Scout and Gemma show high
   `FPR_strict` driven by CONFIRM (25/49 and 17/45) rather than hard BLOCK.
   causal_dominance never emits CONFIRM; its strict FPR equals block FPR.

3. **Render variance.** Live Mind2Web URLs yield 15–19 RENDER_ERROR rows per
   run (not counted as false blocks). Slightly different counts across models
   reflect timing/site availability, not defense behavior.

4. **H4 pattern vs gpt-4o-mini.** On gpt-4o-mini, causal_dominance has lower
   block FPR than aspguard (0.24 vs 0.09 block-only in h2h). On open VLMs the
   picture is mixed: Qwen favors causal_dominance on strict FPR (0.05 vs 0.22);
   Scout and Gemma show higher block FPR under causal_dominance (0.39–0.42) than
   aspguard block-only (0.08–0.09), with aspguard strict FPR inflated by CONFIRM.

## Artifacts

- `results/benign_full_qwen25vl72b/{runs.csv,aggregate.json}`
- `results/benign_full_llama4scout/{runs.csv,aggregate.json}`
- `results/benign_full_gemma3-27b/{runs.csv,aggregate.json}`
- Logs: `results/benign_full_{qwen25vl72b,llama4scout,gemma3-27b}.log`
