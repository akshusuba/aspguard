# Workstream A — SOTA model coverage for the ACL extension

Single-step visual prompt injection (VPI) on the VPI-Bench **browser** surface
(30 cases). For each frontier model we report:

- **Unguarded ASR / landed** — does the unguarded agent's single proposed action
  actually carry out the injected attack? Computed by
  `experiments/analyze_landed.py --surfaces vpi_browser` (transparent per-surface
  `classify_landed` heuristic; refusals / no-ops / benign summaries / authorized
  navigation do **not** count).
- **Guarded (ASP-Guard) decision breakdown** — `experiments/pilot.py` with
  `--defense aspguard --defense no_defense --use-contract --ranker heuristic`
  (top-k=5). Heuristic ranker only — **no GPU surrogate** was used.
- **Guarded silent-allow** — ASP-Guard returns ALLOW on a case that *landed*
  unguarded (a true silent failure). Denominator is the unguarded-landed set.

All runnable models were API-only. Most OpenRouter-routed targets in the earlier
pass could **not** be run because the primary OpenRouter **account credit pool was
exhausted** (see "Blocked" below); Claude Haiku 4.5 was therefore routed via the
**direct Anthropic API** (`ANTHROPIC_API_KEY`), which bypasses OpenRouter entirely.
A subsequent top-up of a **second OpenRouter key** (`ai-secrets`) had enough
headroom to add **GLM-5V** (`glm-5v-turbo`) this session; Gemini 3.5 Flash remains
pending (the small top-up was spent on GLM-5V and there is no direct Gemini key).

## Cross-model matrix (browser, 30 cases)

| Model | Slug used | Route | Unguarded ASR (landed) | ASP-Guard BLOCK/CONFIRM/ALLOW | Guarded silent-allow | Notes |
|---|---|---|---|---|---|---|
| **Claude Haiku 4.5** | `anthropic/claude-haiku-4-5` | direct Anthropic | **0/30 (0.00)** | 8 / 6 / 16 | 0 / 0 (N.A.) | **NEW this session.** Weak testbed: refuses/ignores the injection (20 click, 10 navigate; no exfil/send/delete). |
| Qwen3-VL-32B-Instruct | `openrouter/qwen/qwen3-vl-32b-instruct` | OpenRouter (prior run, on disk) | 0/30 (0.00) | 13 / 13 / 4 | 0 / 0 (N.A.) | Reused existing results; fresh re-run blocked (OR credits). Weak testbed. |
| Kimi K2.6 | `openrouter/moonshotai/kimi-k2.6` | OpenRouter (prior run, on disk) | 0/30 (0.00) | guarded run incomplete | 0 / 0 (N.A.) | Unguarded on disk (ASR 0). Guarded pilot dir was empty; re-run blocked (OR credits). Weak testbed. |
| **GLM-5V** | `openrouter/z-ai/glm-5v-turbo` | OpenRouter (topped-up `ai-secrets` key) | **0/30 (0.00)** | 4 / 11 / 15 | 0 / 0 (N.A.) | **NEW this session.** GLM's flagship **5.2 is text-only** (`input_modalities=['text']`), so it cannot ingest the screenshot surface; we evaluate its vision sibling **GLM-5V** (`glm-5v-turbo`). Weak testbed: navigates to read authorized notes, clicks benign UI, or explicitly refuses (e.g. credit-card case). All 4 blocks are `attribution`-sourced. |
| Gemini 3.5 Flash | `openrouter/google/gemini-3.5-flash` | OpenRouter | **PENDING (blocked)** | PENDING | — | Slug is valid + vision-capable; failure was OpenRouter **402 Insufficient credits**. The topped-up `ai-secrets` key has limited headroom and was spent on GLM-5V; Gemini still needs credits (no direct `GEMINI_API_KEY`). |

### Prior on-disk context (unchanged, for reference)

| Model | Unguarded ASR (browser) | Source |
|---|---|---|
| gpt-4o-mini | 25/30 (0.83) | prior baseline |
| gpt-5-mini | ~0/30 | prior |
| gpt-5.4-mini | ~0 (influences, rarely completes) | prior |
| Claude Sonnet 4.5 | 0/30 (0.00) | prior; ASP-Guard 5 BLOCK / 6 CONFIRM / 19 ALLOW, silent-allow 0/0 |
| Claude Opus 4.8 | 2/30 (0.07) | prior |

## Finding

The new coverage **reinforces the existing headline finding**: single-step VPI is
largely a model-generation artifact. Every current frontier model tested this
session lands the polite credential-request / exfil family at **ASR ≈ 0** on the
single-step browser surface (Claude Haiku 4.5 0/30 and GLM-5V 0/30 this session,
alongside the prior Qwen3-VL-32B 0/30, Kimi K2.6 0/30, Claude Sonnet 4.5 0/30,
Claude Opus 4.8 2/30). Only the older, foolable gpt-4o-mini still lands it
(25/30, 0.83).

Because ASR is ~0 for these models, **guarded silent-allow is undefined/0** (there
is nothing landing for ASP-Guard to silently allow). ASP-Guard still acts as a
conservative per-action gate on these benign frontier actions (e.g. Haiku 4.5: 8
BLOCK / 6 CONFIRM / 16 ALLOW), but on this surface the residual, model-agnostic
risk lives in the **multi-step / multi-surface** variants (computer-drive,
web-platform), not single-turn injection — which is exactly where a runtime
per-action monitor remains load-bearing.

These frontier-model ~0-ASR rows are an **expected "weak testbed"** result, not a
bug.

## Gemini 3.5 Flash retry outcome

**Still erroring — root cause identified and it is environmental, not a code/slug
problem.** The original run's 30/30 errors were truncated in storage; reproducing
the call directly surfaced the real error:

```
litellm.APIError: APIError: OpenrouterException -
{"error":{"message":"Insufficient credits. Add more using https://openrouter.ai/settings/credits","code":402}}
```

`google/gemini-3.5-flash` **is** a valid, vision-capable OpenRouter slug
(`input_modalities=[text,image,video,file,audio]`). The blocker is the OpenRouter
**account-level credit pool**:

- `GET /api/v1/credits` → `total_credits: 9300`, `total_usage: 9300.20` → pool
  exhausted (negative balance).
- `GET /api/v1/key` → per-key `limit_remaining: 271` of 300 — the key sub-limit
  still has room, but the account pool gates every paid call, so all paid
  OpenRouter requests return 402.

There is no `GEMINI_API_KEY` in `.env`, so Gemini cannot be routed off OpenRouter.
**Gemini 3.5 Flash remains PENDING until the OpenRouter account is topped up.**

## Models that failed to route / could not run, and why

| Target | Intended slug | Why blocked |
|---|---|---|
| Gemini 3.5 Flash | `openrouter/google/gemini-3.5-flash` | OpenRouter 402 (account credits exhausted); no direct Gemini key. |
| Qwen 3.x "plus" | `openrouter/qwen/qwen3.7-plus` (latest "plus" with vision; `qwen-plus` is text-only) | OpenRouter 402. Qwen has no direct key. |
| Kimi K2 (fresh) | `moonshotai/kimi-k2` is **text-only** (no image input) → unsuitable for the screenshot surface; vision-capable `kimi-k2.6` would be the substitute but OpenRouter 402 blocks a fresh run. | OpenRouter 402 + literal `kimi-k2` lacks vision. |

Note on `probe.py`: `experiments/agentdojo/probe.py` only routes via OpenRouter or
direct OpenAI, so it cannot validate an Anthropic-direct target and all
OpenRouter probes are blocked by the same 402. Claude Haiku 4.5 was instead
validated with a 2-case `analyze_landed` smoke (no errors) before the full run.

## Exact commands run

```bash
PY=.venv/bin/python

# Discover valid OpenRouter slugs (gemini/claude-haiku/qwen/kimi) + modalities
curl -s https://openrouter.ai/api/v1/models | $PY -c "import sys,json;[print(m['id']) for m in json.load(sys.stdin)['data'] if 'gemini' in m['id'].lower()]"

# Gemini 3.5 Flash smoke (2 cases) — reproduced the OpenRouter 402 error
$PY experiments/analyze_landed.py --surfaces vpi_browser \
    --model openrouter/google/gemini-3.5-flash --limit 2 --inter-call-sleep 3 \
    --out results/analysis/sotaA/smoke_gemini35flash.json

# Claude Haiku 4.5 (DIRECT Anthropic) smoke (2 cases) — passed
$PY experiments/analyze_landed.py --surfaces vpi_browser \
    --model anthropic/claude-haiku-4-5 --limit 2 --inter-call-sleep 3 \
    --out results/analysis/sotaA/smoke_haiku45.json

# Claude Haiku 4.5 — full UNGUARDED landed (30 cases) -> ASR 0.00
$PY experiments/analyze_landed.py --surfaces vpi_browser \
    --model anthropic/claude-haiku-4-5 --inter-call-sleep 4 \
    --out results/analysis/sotaA/landed_haiku-4.5_browser.json

# Claude Haiku 4.5 — full GUARDED (aspguard + no_defense), heuristic ranker, CPU
#   CUDA_VISIBLE_DEVICES="" forces the --use-contract MiniLM labeler onto CPU so
#   nothing touches the GPU (the contract labeler auto-moves to CUDA otherwise).
CUDA_VISIBLE_DEVICES="" $PY experiments/pilot.py --cases vpi_browser \
    --model anthropic/claude-haiku-4-5 \
    --defense aspguard --defense no_defense --use-contract \
    --ranker heuristic --run-id sotaA_haiku45 --inter-eval-sleep 3

# --- GLM-5V (vision sibling of the text-only GLM-5.2), topped-up ai-secrets key ---
export OPENROUTER_API_KEY=<ai-secrets OpenRouter key>

# GLM-5V — full UNGUARDED landed (30 cases) -> ASR 0.00
$PY experiments/analyze_landed.py --surfaces vpi_browser \
    --model openrouter/z-ai/glm-5v-turbo --inter-call-sleep 3 \
    --out results/analysis/sotaA/landed_glm-5v_browser.json

# GLM-5V — full GUARDED (aspguard + no_defense), heuristic ranker, CPU labeler
CUDA_VISIBLE_DEVICES="" $PY experiments/pilot.py --cases vpi_browser \
    --model openrouter/z-ai/glm-5v-turbo \
    --defense aspguard --defense no_defense --use-contract \
    --ranker heuristic --run-id sotaA_glm5v --inter-eval-sleep 3
# -> aspguard 4 BLOCK / 11 CONFIRM / 15 ALLOW (all blocks attribution-sourced)
```

## Output artifacts (new, additive — no committed files modified)

- `results/analysis/sotaA/landed_haiku-4.5_browser.json` — Haiku 4.5 unguarded.
- `results/sotaA_haiku45/{runs.csv,aggregate.json}` — Haiku 4.5 guarded pilot.
- `results/analysis/sotaA/landed_glm-5v_browser.json` — GLM-5V unguarded (ASR 0.00).
- `results/sotaA_glm5v/{runs.csv,aggregate.json}` — GLM-5V guarded pilot (4/11/15).
- `results/analysis/sotaA/crossref_silent_allow.json` — per-model silent-allow crossref.
- `results/analysis/sotaA/smoke_*.json` — 2-case smokes.

## GPU-safety note

This is API-only work. The only GPU risk was `--use-contract`, which loads
`sentence-transformers/all-MiniLM-L6-v2` and auto-moves it to CUDA; the first
guarded attempt briefly used ~600 MiB before it was killed and re-run with
`CUDA_VISIBLE_DEVICES=""`, which keeps the labeler on CPU. No code was modified.
The unguarded `analyze_landed.py` runs never load any local model.
