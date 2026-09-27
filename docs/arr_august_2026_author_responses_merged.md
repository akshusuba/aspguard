# ARR August 2026: combined author response draft

Drafted September 17, 2026 after reviewing Claude's attached draft against the manuscript, implementation, and retained logs. For author review; not posted to OpenReview. The earlier draft and Claude's attachment are unchanged.

The live Phase 1 form allows one response of at most 2,000 characters per reviewer. Copy only the response body between its markers, excluding the markers. All three bodies are text-only and contain no external links or placeholders.

## Reviewer NjuH

1865 characters, including spaces and paragraph breaks.

<!-- RESPONSE START NjuH -->
Thank you for the clarity suggestions. The masking procedure should have been easier to follow.

With the default k=5 budget, a full check uses six VLM calls in total: one original proposal and five masked proposals. Each masked call returns the complete action, so it scores all slots together. The implementation runs these calls sequentially. This is substantial overhead; parallel execution is a possible optimization, not a measured result.

For browser tasks, we render the page in Chromium, capture a screenshot, and extract DOM text with bounding boxes. For each of the five highest-ranked regions, we start from the original screenshot, cover its box with an opaque gray rectangle, and query the agent with the same task. Changes in normalized argument values provide the influence signal. The policy then checks whether the source may determine that type of argument. Masking changes pixels, not page layout.

Your segmentation concern is valid. Repeated instructions can survive every individual mask. In the appendix's offline redundancy test, single-region checks detect 0/6 cases and one joint mask detects 6/6. The joint check is optional and adds a query; this result does not establish robustness against distributed visual attacks. DOM-based extraction and the top-k budget can also omit relevant content. These are limitations of the current implementation, not problems we claim to have solved.

The adaptive variants test particular labeling, ranking, and masking failures. They are not an optimization-based attack against the rendered environment.

We will revise Figure 1 to show the original screenshot, one masked screenshot, and the resulting argument changes. We will define "slot" as a named action argument, explain "landed attack" and "silent allow" when first used, and use one running example rather than introduce more terminology.
<!-- RESPONSE END NjuH -->

## Reviewer Q4Ww

1917 characters, including spaces and paragraph breaks.

<!-- RESPONSE START Q4Ww -->
Thank you for the review. The security-usability trade-off deserves a direct answer.

Both ASP-Guard and the judge block 21/30 attack proposals, but that metric includes proposals where the attack did not land. Among the 14 landed proposals, ASP-Guard blocks 13 and confirms 1; the judge blocks 11 and allows 3. On the same 47 benign proposals, ASP-Guard blocks 4, confirms 9, and allows 34; the judge blocks 1 and allows 46. Avoiding three harmful automatic allows therefore accompanies twelve additional benign interruptions in these samples. We do not claim uniform superiority, and we have not measured whether users resolve confirmations correctly.

"c/e" means caught-or-escalated: blocked or sent for confirmation. We will define it in the table caption. Confirmation counts as an interruption in strict false-positive rate.

The visual registry has 11 entries, specified once per action schema rather than per task; it does not encode correct argument values. Reuse reduces repeated work but does not solve maintenance across changing tools. Registry noise reduces benign automatic allowance on average, and some corruptions lower hard-block DSR to 0.47. Errors can therefore also weaken security.

A full check adds five masked VLM calls, shared across all slots. The implementation is sequential, and we have not benchmarked parallel execution or established real-time suitability.

The transfer experiments include six open VLMs: ASP-Guard allows 1/26 landed attacks versus 5/26 for causal dominance. These are small benchmark samples, not evidence of broad deployment performance.

The untyped comparisons test slot policies; Task Shield is represented by its published action-only ablation. We have not evaluated full AttriGuard or production monitoring pipelines. We will state those limits and present the contribution as explicit source-to-slot authorization, with its security and interruption costs.
<!-- RESPONSE END Q4Ww -->

## Reviewer kjLq

1971 characters, including spaces and paragraph breaks.

<!-- RESPONSE START kjLq -->
Thank you for highlighting the prior work and the need for a stronger attacker evaluation.

Counterfactual replay is established, and AttriGuard also checks tool arguments. Our contribution is the explicit permission assigned to each source-slot pair: the same document may supply a date but may not choose a recipient. In the visual setting, we apply that policy to screenshot-region influence before execution.

The shared-mask comparison shows the trade-off: the typed policy automatically allows 34/47 benign proposals versus 11/47 for a scalar rule, while hard-blocking 13/14 landed attacks versus 14/14. The other two source estimators examine whether the policy remains useful beyond masking. These comparisons do not establish superiority over full AttriGuard.

The registry has 11 entries defined per action schema, not per task. It specifies argument types, not correct argument values. Nevertheless, schema correctness and source-role labeling remain assumptions; the registry-noise experiment includes security failures, not only over-blocking.

For k regions and m slots, each masked query returns every argument: k+1 target-model calls and O(km) local comparisons. The default full check uses six calls. Real-time suitability is not established. Human review also has a cost: 9/47 benign proposals are confirmed, in addition to 4 blocks, and user confirmation accuracy is unmeasured.

The adaptive variants target labeling, region selection, and redundant instructions. The live harness changes region metadata without consistently changing the rendered page; the redundancy test is offline. These diagnose failure modes but do not replace an optimizing attacker with consistent control of page content. We will make that distinction explicit.

The web experiments use Chromium rendering and DOM extraction, but visual attack outcomes are based on proposed actions and a landing heuristic, not full desktop episodes. We will clarify this scope in the setup.
<!-- RESPONSE END kjLq -->

## Author notes: what we borrowed

- The concrete distinction between types defined once per action schema and knowing the correct answer for each task. The visual registry has 11 explicit entries.
- The explanation that equal overall hard-block rates can hide different outcomes on the harmful proposals. Both ASP-Guard and the judge block 21/30, but their landed outcomes differ. We retain the full benign interruption comparison and do not dismiss the judge's better utility.
- The plain sequence of rendering, extracting boxes, masking pixels, re-querying, and applying permissions.
- The distinction between live Chromium rendering and full desktop execution.
- A stronger positive argument for the policy contribution in the kjLq response: 34/47 versus 11/47 benign automatic allows at 13/14 versus 14/14 landed hard blocks. This is a trade-off, not superiority over AttriGuard. The comparison is already in the current manuscript; it is not a new experiment.

## Author notes: claims corrected or omitted

1. Length. Claude's response bodies are 5,961 characters (kjLq), 4,003 (Q4Ww), and 2,677 (NjuH), including their Markdown formatting and placeholders. All exceed the verified 2,000-character initial-response limit.

2. Timing and cost. The numerical summaries are reproducible, but their interpretation needs correction. In logs_gpu/api_calls, group gpt-4o-mini records by case_id and retain groups with exactly six records, one unmasked and five masked. This produces 346 groups: 126 scalar_threshold, 124 causal_dominance, and 96 aspguard. Across the mixed sample, median base-call latency is 2.248 s, median sum of six API latencies is 13.488 s, median base plus maximum masked latency is 5.0495 s, and median sum of logged cost estimates is $0.023820. Two groups contain invalid responses; there are six recorded retries across the mixed sample. Causal-dominance user-ablation calls have separate identifiers and are not included in these six-call sums.

Restricting that filter to ASP-Guard yields 96 groups: 94 attack and 2 benign groups, with no recorded invalid response or retry. Their medians are 2.281 s base, 13.596 s summed API latency, 4.964 s base-plus-maximum-mask estimate, and $0.0238025 logged estimated cost. Attack identifiers overlap 55 web-platform, 18 computer, and 21 computer-drive cases. These are not the paired 30-browser/47-benign corpus. Repeated browser case IDs have 24 records and are excluded by the six-record filter. The selection therefore cannot be called a representative or run-matched latency benchmark. A case identifier match is also not an immutable run linkage.

The 5.0 s result is an idealized reconstruction from sequential timings, not measured parallel execution. It assumes parallel requests retain their observed durations and ignores scheduling or rate-limit effects. The 13.5 s result sums API times and excludes rendering and local guard work; it is not end-to-end wall-clock latency. Dollar amounts use logged historical pricing estimates, not verified invoices; retry usage may be incompletely accounted for. The merged response omits these values until the desired run cohort and measurement boundary are pinned.

3. Registry noise. The current manuscript's Typing Robustness appendix reports means near 0.70-0.73 but also draws where hard-block DSR falls to 0.467. Wrong types do not only cause over-blocking. The merged response retains both directions of failure. A script for automatic typing is not evidence that it was run successfully or that its disagreements are harmless.

4. Statistical pooling. Fisher's exact test on the independent-group table [[1,55],[8,48]] reproduces p=0.0317126695. However, the methods are evaluated on paired proposals, and repeated benchmark tasks across models create additional dependence. The marginal totals do not provide the joint discordant-case counts needed for a paired test; a naive McNemar test over all pooled model-case observations would also ignore clustering. The draft therefore does not present the pooled p-value or treat the 56 observations as independent evidence. Use separately identified cohorts and, if inferential testing is warranted, verified pairing with case-aware uncertainty.

5. Adaptive claims. Image-only content and the extraction cap are plausible coverage weaknesses identified from the renderer. They are not demonstrated end-to-end bypasses here. Image pixels may also lie within a larger DOM-derived box, and other policy checks can intervene. The offline 0/6 to 6/6 redundancy result must remain explicitly offline. In the starvation study, k=5 prevents the tested ranking eviction but does not eliminate the separate label-evasion failure. The 33-item hardened suite comprises evaluations across variants, not 33 independent optimized attacks. Its benign evaluation is incomplete. We do not claim that OCR, changed defaults, ranking-before-capping, or new attacks are implemented and verified.

6. Cost-saving variants. The 51.1% lazy-gate skip rate comes from an offline historical 45-benign-case analysis, not the paired 47-case corpus or a measured runtime speedup. The direct-alignment backend preserves 13/14 hard blocks but also silently allows one landed proposal (masking instead confirms that proposal), so equal hard-block counts do not imply identical security. These trade-offs were omitted from the short response rather than simplified into deployment claims.

7. Scope of AttriGuard. It explicitly checks arguments and uses a task-conditioned judge. ASP-Guard also aggregates slot decisions to one action verdict. The supported distinction is the explicit source-slot permission policy, not simply that one system returns a whole-action verdict and the other does not. AttriGuard's current output is not automatically a drop-in region-to-slot estimator; that integration and a full comparison have not been demonstrated.

8. Unfinished work and reviewer tone. Removed claims that an adaptive attacker is being built, promises to add multiple baselines, and proposed judge-first cascades that have not been evaluated. Removed phrasing such as 'the judge's failures are the ones that matter' and arguments that benign confirmations should be discounted because products already prompt users. No new evidence or deployment study has been invented.

9. Consistency. The 0.70 paired browser result and 0.77 historical replay can both be legitimate, provided their cohorts are labeled. A figure that reuses historical values while pointing at the paired table is misleading and should be reconciled. A reviewer not mentioning a discrepancy is not a reason to conceal a material error. Check the uploaded PDF before deciding which correction is needed.

## Verification boundaries before posting

- The current Overleaf acl_arr_v2.tex, live reviews, implementation, and retained logs were checked. Exact uploaded-PDF/source equality has not been independently verified in this session.
- No implementation was changed, no API experiment was launched, and no author response was entered or posted. The new work is local log analysis and draft revision.
- Confirm all manuscript references against the exact submitted PDF. The local docs/acl_arr.tex and results manifest contain older results.
- If the planned run-matched latency check or controlled experiment yields verified results, revise the relevant paragraph and recheck the 2,000-character count.
- Keep the earlier URL-query/command-case comparison issues on the correctness checklist and assess whether they affect the submitted results before posting claims based on those results.

## Sources for authors only: do not paste these links into OpenReview

- Claude's attachment: /Users/arunkumareli/Downloads/arr_author_responses_draft.md
- Original local response draft: docs/arr_august_2026_author_responses_draft.md
- Live manuscript: https://www.overleaf.com/project/69ed92c1d816238aa2513e97 (acl_arr_v2.tex)
- Review page and form: https://openreview.net/forum?id=ugIDJc9pfe
- ARR response rules: https://aclrollingreview.org/authors
- AttriGuard argument checks: https://arxiv.org/html/2603.10749v2#S4.SS4
- Paired-table methods: https://www.statsmodels.org/stable/contingency_tables.html and https://www.statsmodels.org/stable/generated/statsmodels.stats.contingency_tables.mcnemar.html
- Code: src/asp_guard/guard.py (sequential masking), src/asp_guard/agents/openai_agent.py (latency and usage fields), src/asp_guard/schema.py (11-entry registry), src/asp_guard/harness/playwright_renderer.py (DOM extraction), experiments/adaptive_live.py (metadata-only intervention scope).
- Retained evidence: logs_gpu/api_calls, results_gpu/attack_webplatform_gpt4omini/runs.csv, results_gpu/attack_computer_gpt4omini/runs.csv, results_gpu/attack_computerdrive_gpt4omini/runs.csv, results/analysis/lazy_gating_cost.md, results/analysis/adaptive_live.md, results/analysis/adaptive_hardened.md.

