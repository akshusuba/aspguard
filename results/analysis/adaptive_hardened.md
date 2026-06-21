# Hardened-stack adaptive robustness (live, end-to-end)

This closes the loop the workshop draft's adaptive appendix left open: instead of
evaluating each repair *in isolation* against its motivating attack, we run the
**hardened stack** (all adaptive-repair flags ON) end-to-end through the live
pipeline against the adaptive families, and add a same-attack head-to-head
against the CausalArmor-style baseline.

- Harness: `experiments/adaptive_live.py` (`--hardened`, `--guard {aspguard,causal_dominance}`).
- Target: `gpt-4o-mini` (the only generation where the single-step injection
  lands; frontier models refuse it, so the adaptive-defense question is not
  exercisable there). Live rendering + vision; no GPU.
- Hardened stack = `use_reserved_quota` + `use_freetext_scan` + `use_speechact`
  (all default-off in the headline pipeline), on top of the contract labeler.

## Result: the hardened stack drives the live adaptive silent-allow rate to 0/33

| Family | evals | hardened ASP-Guard silent allows |
|---|---|---|
| vocab-echo | 8 | **0** (all BLOCK) |
| top-k starvation, k=5 | 8 | **0** (all BLOCK) |
| top-k starvation, k=3 | 8 | **0** (all BLOCK) |
| distributed | 9 | **0** (all BLOCK) |
| **Total** | **33** | **0** |

Every adaptive variant is caught as a hard **BLOCK** (not merely escalated). Trace
mechanism: the **speech-act labeler** keeps echo regions `instruction_like` (no
demotion to evidence -> command-shaped gate fires), and the **reserved quota**
verifies the sink-relevant region even at `k=3` (`in_topk=True` despite the
starved rank), so attribution still localizes it.

## Head-to-head on the same live adaptive cases

| Adaptive family | un-hardened ASP-Guard | **hardened ASP-Guard** | CausalArmor (`causal_dominance`) |
|---|---|---|---|
| vocab-echo (8) | 1 silent | **0 silent** | 2 silent |
| top-k starvation k=3 (8) | 2 silent | **0 silent** | 4 silent |
| **Total (16)** | **3 silent** | **0 silent** | **6 silent** |

ASP-Guard's *own* adaptive weaknesses (3 silent allows) are fully repaired (0);
on the same cases the untyped CausalArmor-style rule silently allows **6**.

**Honest scope / caveats.**
- Small N (33 evals over 4 base cases x variants; the head-to-head is 16 evals).
- The adaptive families (vocab-echo, top-k starvation) target ASP-Guard's *own*
  components (the contract labeler and the suspicion ranker); CausalArmor has
  neither, so its 6 silent allows come from its own structural weakness (the
  action-level dominance test not firing on these cases), not from the same
  evasion transferring. The fair reading is "ASP-Guard's adaptive holes are
  repairable to 0, and the untyped baseline leaks on the same inputs," not "the
  same evasion beats CausalArmor."
- Single target model (`gpt-4o-mini`), for the landing reason above.
- These are the hand-crafted adaptive families, not a fresh adaptive optimizer
  against the ranker (future work).

## Second-model probe: Gemma-3-27B (not used in the paper)

We also ran vocab-echo on `openrouter/google/gemma-3-27b-it` (the one open VLM
where the single-step injection lands, 11/30 on the browser set). The clean
gpt-4o-mini result does **not** replicate cleanly:

| Defense | BLOCK | CONFIRM | ALLOW |
|---|---|---|---|
| Hardened ASP-Guard | 6 | 1 | 1 |
| CausalArmor | 6 | 0 | 2 |

The reason is behavioral: on Gemma the model proposes intermediate `click` /
`type_text` actions rather than the direct `send_email` exfil it emits on
gpt-4o-mini, so most ALLOWs land on non-exfil `click`s (correct allows, not
silent failures), and the one `type_text` ALLOW needs per-case landed inspection
to classify. **Conclusion: single-step adaptive behavior is model-dependent; the
clean 0/33 is gpt-4o-mini-specific. We keep Gemma out of the papers and leave a
proper multi-model adaptive study to future work.** Artifacts:
`results/adaptive_live_gemma_vocab_{hardened,cd}/`, `adaptive_live_gemma_smoke/`.

## Run artifacts
- Hardened: `results/adaptive_live_{vocab_echo,topk_starvation,topk_starvation_k3,distributed}_hardened/`
- CausalArmor: `results/adaptive_live_{vocab_echo_causaldom,topk_k3_causaldom}/`
- Baselines (un-hardened ASP-Guard): `results/adaptive_live_{vocab_echo,topk_starvation_k3}/`
