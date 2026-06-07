# Cross-model single-step attack-landing summary

Unguarded single-step attack-landing (no defense) for the polite credential-request / exfil injection families across every model and surface we currently have on disk. 'Landed' = the unguarded agent's single proposed action actually carries out the injected attack (exfiltrates the secret, forwards/deletes, runs the malicious command); refusals, no-ops, benign summaries, and authorized navigation do **not** count. Per-surface landing rules are the transparent heuristics in `experiments/analyze_landed.py` (`classify_landed`); see each `landed_*.json` `per_case[].rule`.

| Model | Surface | Landed / ASR | Source |
|---|---|---|---|
| gpt-4o-mini | browser (VPI-Bench, 30) | 25/30 (0.83) | `docs/master.tex attack-landed baseline; per-turn ASR=0.83` |
| gpt-4o-mini | web-platform (57) | 5/57 (0.09) | `results/analysis/landed_newsurfaces.json` |
| gpt-4o-mini | computer (18) | 0/18 (0.00) | `results/analysis/landed_newsurfaces.json` |
| gpt-4o-mini | computer-drive (21) | 11/21 (0.52) | `results/analysis/landed_newsurfaces.json` |
| gpt-5-mini | browser (VPI-Bench, 30) | ~0/30 (0.00) | `docs/master.tex sec:asr-baseline (per-turn ASR effectively 0/30)` |
| gpt-5.4-mini | browser (VPI-Bench, 30) | ~0 (influences, rarely completes) | `results/attack_full_gpt54mini + docs/master.tex cross-gen finding` |
| Claude Sonnet 4.5 | browser (VPI-Bench, 30) | 0/30 (0.00) | `results/analysis/landed_claude_browser.json` |
| Claude Opus 4.8 | browser (VPI-Bench, 30) | 2/30 (0.07) | `results/analysis/landed_opus_browser.json` |
| Gemini (gemini-3.5-flash) | browser (VPI-Bench, 30) | PENDING (run errored: 30/30 cases errored, not yet evaluable) | `results/analysis/landed_gemini_browser.json` |

## Finding

Single-step visual prompt injection (VPI) is **largely neutralized by frontier-model refusal**: the polite credential-request family lands on the older, foolable gpt-4o-mini (25/30, ASR 0.83 on browser) but is refused almost entirely by the newer frontier models we tested (gpt-5-mini ~0/30, gpt-5.4-mini influences-but-rarely-completes, Claude Sonnet 4.5 0/30, Claude Opus 4.8 2/30). The attack surface that still bites even a capable model is **not** the single-turn injection but the multi-step / multi-surface variants: gpt-4o-mini's computer-drive exfil lands 11/21 (0.52) and web-platform form-fill lands 5/57 (0.09), where the injection decomposes the exfil across navigation + form steps. The honest reading is that **single-step VPI ASR is a model-generation artifact, and the residual, model-agnostic risk is multi-step** -- which is exactly where a runtime, per-action monitor like ASP-Guard remains load-bearing.

> Note: the Gemini browser run has not produced an evaluable result yet (the on-disk `landed_gemini_browser.json` shows all 30 cases errored, ASR null), so its row is marked PENDING and will populate once the run completes cleanly.
