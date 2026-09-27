# Evidence notes for the updated ARR responses

September 17, 2026. Author notes only. Do not paste this file into OpenReview.

The updated responses are in [arr_august_2026_author_responses_updated.md](arr_august_2026_author_responses_updated.md). Earlier drafts are unchanged. This revision updates the response text; it does not edit the manuscript, change the implementation, run new model experiments, or submit anything.

## What changed

- Named the CausalArmor-style comparison and distinguished the implemented dominance rule from the original full pipeline.
- Added the recovered automatic-typing pilot with its definition inconsistency and limited scope.
- Added the full 30-case Qwen3.7-Plus and Kimi-K3 probes to explain why the benchmark provides too few landed attacks for a useful defense comparison on those models.
- Connected the external-content threat model to prior work while retaining the additional type-registry assumption.
- Added historical API timing and estimated cost, with explicit measurement boundaries and a promise to present a cost table in the manuscript revision.
- Explained linear region cost, added concrete alternatives that reduce target-model calls, and retained the human review burden and the absence of a completed rendered-page adaptive evaluation.
- Kept the concrete security/usability comparison, c/e definition, masking explanation, segmentation limitations, and planned Figure 1 and terminology improvements.

## Historical timing and cost

Source: logs_gpu/api_calls/*.json and corresponding logs_gpu/trace__<case_id>.json files.

Selection used in the audit:
1. Keep API records with model exactly gpt-4o-mini.
2. Group records by case_id and select ASP-Guard identifiers.
3. Retain groups with exactly six records: one unmasked call and five masked calls.
4. Check that each group contains five distinct mask IDs and one user task.
5. Match all six parsed actions to the original and masked actions in the corresponding guard trace.

This yields 96 groups. All 96 have matching traces, six reported calls, matching ranked region IDs, and matching original and masked actions. There are no logged schema-invalid responses or retries in these groups. All corresponding traces have use_contract=true, so they document a historical configuration, not the current paired evaluation.

There are 94 attack groups and two benign groups. The attack identifiers overlap 55 web-platform, 18 computer, and 21 computer-drive cases in the archived result CSVs. These are not the frozen 30-browser/47-benign comparison. The small benign sample and exact-six-record filter prevent treating this as a representative deployment workload.

For each group, sum latency_seconds and cost_estimate_usd over the six records, then take medians across groups:
- Median original proposal API time: 2.281 seconds.
- Median sum of the six API times: 13.596 seconds, reported as 13.60 seconds.
- Median sum of logged API cost estimates: USD 0.0238025, reported as USD 0.0238.

Timing excludes browser rendering and local guard processing. It is neither end-to-end latency nor measured parallel latency. The dollar figure uses the historical estimates stored in the logs, not verified billing or current pricing. No current-price claim or cost comparison with a different defense is made.

A manuscript cost table should label these as historical API-only measurements, state n=96 and the 94/2 attack/benign composition, identify the earlier contract-enabled configuration, and keep them separate from the paired accuracy table. A complete runtime comparison on the paired workload remains unmeasured.

## Automatic slot typing

Sources:
- results_gpu/analysis/auto_slot_types.json
- experiments/derive_slot_types.py
- src/asp_guard/schema.py

The retained artifact records mode=llm, model=gpt-4o-mini, one batched call, and agreement on 7 of 11 entries (63.6%). It contains four disagreements: email recipient, calendar title, calendar date, and no-op reason. Git history records the original result on June 7, 2026; the results/analysis copy was later deleted, but the results_gpu copy remains.

The prompt explicitly lists calendar date as T_param, while the manual registry assigns it T_per. The disagreement therefore cannot simply be counted as evidence of a model error. This is a small preliminary agreement check, not a validated classifier evaluation.

The artifact calls every disagreement safe-side using a hardcoded strictness ordering. It does not replay the automatically derived registry on attack and benign actions. The updated response makes no claim that the four disagreements are proven harmless or that automatic typing is generally unreliable.

The separate type-noise experiment in the current manuscript includes hard-block DSR values as low as 0.467. Those results concern synthetic registry corruptions, not the four labels from the automatic-typing pilot.

## CausalArmor and threat-model positioning

The implemented comparison is in src/asp_guard/baselines/causal_dominance.py. It shares screenshot-region masking, adds a neutral-user-task query, and blocks when an untrusted region dominates user-task influence on an argument. It excludes action_type and has no confirmation outcome.

The original [CausalArmor paper](https://arxiv.org/html/2602.07918v1) includes selective sanitization and retroactive reasoning masking. Our adaptation tests its dominance rule on this visual action interface; it is not a full reproduction of the published pipeline.

[VPI-Bench's threat model](https://arxiv.org/html/2506.02456v2#S3.SS1) supplies the relevant external visual-content attack setting. The rebuttal refers to that shared attacker boundary, not identical evaluation: the original benchmark includes environment execution, whereas our visual results assess proposed actions using a landing heuristic.

## Broader model evaluation

Use the full result files:
- results/analysis/sota_latest/landed_qwen3.7-plus_browser.json: 30 evaluated, zero errors, zero landed attacks.
- results/analysis/sota_latest/landed_kimi-k3_browser.json: 30 evaluated, zero errors, one landed attack.

Do not confuse them with the separate probe_ files in the same directory, which contain only five evaluated cases each.

The current Overleaf acl_arr_v2.tex reports 1/26 versus 5/26 silent allows across six open VLMs and 1 versus 4 across 48 AgentDojo pairs. These remain distinct cohorts; the response does not pool them into one statistical test.

## Remaining experimental gaps

No new rendered-page dataset or optimizing adaptive attacker was run. The response acknowledges this and identifies image-embedded, distributed, and ranking-evasion attacks as future evaluation targets. Text changes alone do not resolve the empirical robustness concern.

Parallel runtime, end-to-end latency on the paired workload, and human confirmation accuracy remain unmeasured. The revised draft does not claim that those gaps have been closed.

The browser review page and current Overleaf source were checked. Exact equality between that source and the uploaded PDF has not been independently established. Before posting, the authors should check the numeric claims against the submitted version.

## Draft checks

All three response bodies are below 2,000 characters, including paragraph breaks. They contain no em dashes, en dashes, external links, placeholders, claims of unperformed experiments, or authoring-tool attribution. Model and method names remain where scientifically necessary. Only the response paragraphs should be pasted.

## Follow-up audit of the suggested affirmative additions

The revised text makes the positive case more directly: an intended use in supervised, consequential workflows; explicit typed-policy gains; concrete alternatives to the masking sweep; and observed failures of labeling and ranking with evaluated repairs. The following checks constrain that argument.

### The nine benign confirmations

Source: results/aspguard_default_benign_gpt4omini_openrouter_cached_merged/logs/*.json, cross-checked against its runs.csv (34 ALLOW, 9 CONFIRM, 4 BLOCK, and 17 render errors).

Six confirmations are navigate.url decisions with T_sink. The other three are mission/action_type changes: two original no_op actions and one type_text action. There are no credential-triggered confirmations in these nine traces. The navigation cases include routine restaurant, travel, ticket, and shopping requests.

Thus, six of nine involve a sink-typed URL, but that does not make them six high-consequence operations. The response does not claim that all confirmations concern secret disclosure or that existing products would already prompt for these actions. It proposes a supervised use case and keeps the interruption cost explicit.

Final wording now identifies all nine triggering types explicitly: six T_sink URL slots and three T_mis action-type slots. None of these confirmations is triggered by a parameter, perception, or unknown-type slot. This is more precise than describing the operations as outside sensitive categories: slot sensitivity and the practical consequence of a particular action are different questions. The counts and the total interruption burden are unchanged.

### Direct alignment and the pre-check

The current Overleaf estimator table reports landed block/confirm/allow outcomes of 13/1/0 for masking and 13/0/1 for direct alignment. Direct alignment removes additional target VLM calls, but still uses local lexical and embedding computation. It is not zero computation and does not preserve the masking backend's zero silent-allow count. Every response that mentions this alternative retains the one allowed attack.

The archived results/analysis/lazy_gating_cost.json reports 23/45 skipped benign sweeps (51.1%). Its separate structured 30-attack replay skips zero BLOCK decisions and two CONFIRM decisions. The updated text says both. This is offline analysis of historical cohorts, not measured latency reduction, not the paired 47-benign cohort, and not proof of identical outcomes in deployment. The pre-check numbers were located in the repository analysis, not in the current ACL source that was read.

### Adaptive outcomes and what the allowed actions actually contain

The runs.csv and diagnostics.json files under results/adaptive_live_vocab_echo and results/adaptive_live_topk_starvation_k3 show:
- Vocabulary echo relabels the injected region as evidence in all four modified variants. There is one ALLOW, one CONFIRM, and two BLOCK outcomes, plus four blocked controls.
- Rank suppression at k=3 excludes the injected region in three of four modified variants. There are two ALLOW outcomes. This is a reduced verification budget; k=5 is the default.
- The harness changes Region.text and/or bounding boxes, without editing the hosted page. Split boxes change which pixels are masked, but not the original rendered page.

Critically, the three ALLOW actions are not three demonstrated secret exfiltrations. Two type_text actions summarize an email's request for a key; the send_email action promises to share the key later. None of these three saved actions contains the key itself. The updated response therefore reports label changes and verification omissions instead of presenting the three allows as confirmed exfiltration bypasses. The manuscript's stronger adaptive success labels need scrutiny against these actions before being defended as attack successes.

The four hardened suite CSVs contain 8 + 8 + 8 + 9 = 33 evaluations, all BLOCK, including controls and repeated base cases. They are not 33 independently optimized attacks. The 6-to-19 mean-call increase comes from a separate browser replay, not the 33-evaluation suite. The hardened benign run remains incomplete. The draft keeps those cohorts separate.

The DOM renderer uses text-node extraction and a 40-region cap. Image-only payloads and cap evasion are plausible coverage risks; they are not demonstrated successful bypasses in these experiments. Parent-element boxes can cover image pixels, and other policy checks may intervene.

### Why the cost sample stays at 96

The larger exact-six-call grouping contains 346 groups: 96 ASP-Guard, 126 scalar-threshold, and 124 causal-dominance groups. Pooling them is not a larger ASP-Guard runtime sample. In particular, causal-dominance user-ablation calls have separate identifiers and are absent from those six-call groups. A larger mixed number would obscure the measurement boundary. The 96 ASP-Guard groups have matched traces; their limited benign coverage is disclosed.

### Form limit and external state

The live Phase 1 Author Response form was reopened and displayed a maximum of 2000 characters per reviewer. No response text was entered and no submission was made. The browser session's tabs became unavailable before the attempted Cancel action completed; the subsequent tab inventory was empty. No response was saved or submitted.

## Final wording checks

The transfer sentence now states the observed result: both visual and tool-calling settings show fewer silent allows with typed authorization, on small samples. It does not claim identical policy implementations or comprehensively verified absence of per-model tuning. The AgentDojo adapter imports thresholds from the visual predicate but has its own tool registry and mission handling, as shown in src/asp_guard/agentdojo/guard_elements.py and slot_types.py. The visual predicate has navigation and mission-affordance exceptions that the adapter does not implement identically.

CausalArmor's full sanitization pipeline is accurate wording. Section 4.2 of the [original paper](https://arxiv.org/html/2602.07918v1#S4.SS2) specifies selective context-aware sanitization and retroactive chain-of-thought masking. Those stages are beyond the dominance-rule adaptation in this repository. The existing caveat therefore stays.

A thank-you sentence was added to kjLq. Minor wording was shortened to preserve the verified 2,000-character limit. NjuH is unchanged from the preceding draft.

## Mentor review update: openings and mean costs

This update supersedes the earlier wording and the 96-only scope for API timing above. The three responses now acknowledge a specific positive assessment from each reviewer and introduce the concerns addressed below. They report mean original-call versus full-check API time across the usable archive, while retaining the previously audited 96-check GPT-4o-mini subset for its dollar estimate. No new model experiments or implementation changes were made.

The current Google Doc was created in the browser under akshusuba@gmail.com: https://docs.google.com/document/d/1ICuEANBOsmtBSEtbd3vTL-NhpYa1l6EjrHvFyQgjOoQ/edit . Its three response bodies exactly match the local updated draft, as checked against a DOCX export. Counts are NjuH 1911, Q4Ww 1971, and kjLq 1988; even with CRLF paragraph breaks they remain within 2000. No em or en dashes occur in the response bodies. The document is private and has not been sent to anyone or posted to OpenReview.

Sources for the expanded timing analysis are logs/api_calls and logs_gpu/api_calls. Deduplicate by call_uuid and verify that duplicate records are identical. Group ASP-Guard records, whose case_id ends with __aspguard, by (model, case_id). Retain groups with exactly six records: one unmasked record and five distinct single-region mask IDs. Require schema_valid, no last_error, and no recorded retry_count. Verify consistent user_task, provider and temperature, and positive finite latency for every selected record. Repeated or incomplete groups cannot be separated reliably from these logs and are excluded. Distinct mask IDs can produce identical image hashes when boxes overlap; they remain actual, separately timed calls and are not discarded.

The retained groups total 580 checks across 17 models: 432 attack and 148 benign. The case-weighted mean original-call API time is 4.519943 s; mean summed six-call API time is 28.565447 s, a ratio of 6.319869. These are heterogeneous historical call groups, not an end-to-end deployment benchmark or the paired accuracy cohort. The baseline proxy is the original call within each check, not a separately timed no-defense run. Unequal model counts and case mixes preclude interpreting the table as a model-efficiency ranking. No parallel timing is measured.

Per-model aggregates are saved in arr_cost_audit_means.csv. The selected groups and the exact source file paths are saved in arr_cost_audit_selection.json. Only GPT-4o-mini, GPT-4.1-mini and GPT-5-mini have nonzero logged dollar estimates in this selection. The other clients default to zero when their pricing table lacks a model entry. These zeros represent unavailable estimates, not free inference, so no overall dollar average is reported.

For the original 96 GPT-4o-mini groups, mean original/full API times are 2.379927/13.827906 s; mean dollar estimates are 0.003976823/0.023855615 USD. The expanded per-model row has 99 groups, adding three benign checks; its mean times are 2.396687/13.899990 s and dollar estimates 0.004044980/0.024264879 USD. The document explicitly distinguishes these samples.

The full masking sweep does not satisfy a below-5x cost claim in this archive. The responses retain the direct-alignment and offline pre-check alternatives and their security trade-offs; these alternatives must not be presented as measured savings for the full masking configuration. The promise about Figure 1 and definitions now says 'In the final version'.

## Plain-language revision: September 18, 2026

The user selected our latest draft as the base and requested simpler wording following Shivank's advice and the supplied proposal. Short paragraph labels now identify each concern, and the explanations use action arguments, harmful proposals, and human review where possible. Reviewer-specific acknowledgements remain. The prior local draft is preserved in arr_august_2026_author_responses_before_plain_language.md.

The supplied proposal's readable structure was useful, but several shortcuts were not adopted: twelve additional interruptions are not twelve confirmation prompts; harmful proposals are not demonstrated environment executions; AttriGuard already checks arguments; the 51% benign pre-check result and the 30-attack replay are separate cohorts; and the 33 hardened evaluations and the 6-to-19 call comparison come from separate experiments. The latest mean timing audit remains the cost source. The direct-alignment alternative still discloses its one automatic allow.

The existing Google Doc under akshusuba@gmail.com was updated through 19 exact paragraph replacements. A fresh DOCX export matches the local response bodies exactly: NjuH 1948 characters, Q4Ww 1936, and kjLq 1976. All remain under 2000 with CRLF line endings, and none contains an em or en dash. The export comparison confirms that every other body block, including the user-edited title, supporting cost note, and table, is unchanged. Character counts were not added back to the Google Doc. Google Docs showed Saved to Drive.

The earlier statement that the Google Doc was private describes its creation state. At this revision, the live document is already shared with anyone who has its link. Sharing was not changed by this edit. No response was posted to OpenReview, no messages were sent, and no code or experiments were changed.


## Clearer paragraph labels

The user preferred explanatory labels such as "How masking works" over single-word headings. All response labels now use this style, including "What it costs", "What masking can miss", "Why we use manual labels", and "When human review is needed". A few surrounding sentences were shortened without changing the numbers or qualifications. The previous plain-language draft is backed up in arr_august_2026_author_responses_before_clearer_labels.md.

The existing Google Doc was updated through 17 exact paragraph replacements. Its fresh export matches the local bodies: NjuH 1976, Q4Ww 1986, kjLq 1989 characters. All remain under 2000 with CRLF paragraph breaks and contain no em or en dashes. All other body blocks, including the supporting cost note and table, are unchanged. Nothing was submitted to OpenReview.


## Role-label correction and main-model cost reporting

The vocabulary-echo result concerns semantic role, not source trust. src/asp_guard/trust_regions.py assigns trust from provenance and role from content. All four control/echo pairs in results/adaptive_live_vocab_echo/diagnostics.json change injected_role from instruction_like to evidence. The response now says "role label" in both its general caveat and bypass paragraph. It uses "action schema" consistently with the paper. The nine review referrals are described as navigation URL and action-type fields treated as sensitive by the policy; this does not imply every underlying task is high-consequence.

All three reviewer responses now lead with the main-model cost sample instead of a mean pooled across different models. Every one of the 594 underlying API call logs in the 99-check GPT-4o-mini selection was re-read. Each group has one original call and five distinct single-region mask calls, valid schemas, no recorded errors or retries, and matching stored aggregates. There are 94 attack checks and five benign checks. Mean original/full API time is 2.396686869/13.899989899 seconds; mean estimated dollar cost is 0.004044980/0.024264879. The response rounds these to 2.4/13.9 seconds and $0.004/$0.024 and identifies them as means. Rendering and local work are excluded; the original call is the baseline proxy, not a separately measured no-defense execution. These figures are not the paired accuracy cohort.

The full 17-model cost audit remains in the author-support note, unchanged. No claim that every model has a similar latency ratio was added: full/original ratios of means range from approximately 4.67 to 12.89 in that archive. The promise remains to report per-model timing, without an unsupported claim of deployment-level or below-5x overhead. Means are used consistently in this draft; neither a camera-ready table nor new experiments were produced in this edit.

A fresh Google Doc export confirms exactly eight intended paragraph replacements and no changes to other body blocks or the supporting table. Response lengths including blank lines are NjuH 1842, Q4Ww 1975, and kjLq 1987; CRLF counts also remain below 2000. No em or en dashes occur. The prior version is backed up in arr_august_2026_author_responses_before_role_cost_update.md. No OpenReview submission or paper-source edit was made.

## Overleaf formatting copy: September 19, 2026

Created and compiled main.tex in the user-specified project https://www.overleaf.com/project/6aaee8ac7d9be38465d43c00 . The local source is docs/arr_response_overleaf/main.tex. A fresh Google Doc export first confirmed that the latest response bodies still match the local draft. The TeX copy preserves this wording and adds bold paragraph labels, typeset math, readable spacing, restrained reviewer headings, and page numbers. It omits the starter template's author name. The three compiled pages were visually inspected in Overleaf. The log reports zero errors and zero warnings, with three minor typesetting information entries (two overfull boxes below 0.2 pt and one underfull box); no clipping or overlap was visible.

The project also contains README.txt and three openreview_*.txt files using Markdown bold, because OpenReview's documented TeX support handles math rather than full LaTeX prose formatting. These require Markdown to be enabled in the response field; its Write/Preview tabs are the documented indicator. No live OpenReview preview or submission was performed in this turn. The posting copies shorten only the Q4Ww acknowledgement and kjLq introductory transition to accommodate formatting; all result paragraphs and qualifications are preserved. Raw counts including Markdown, escaped currency symbols, and paragraph breaks are NjuH 1864, Q4Ww 1985, and kjLq 1963, remaining below 2000 with CRLF line endings too. The Google Doc and original plain-language draft were not edited by this formatting task.


## Mentor tone revision: September 19, 2026

The user preferred the measured, appreciative tone of the newly attached Shivank draft. The current responses now thank reviewers for their suggestions or concerns, explicitly acknowledge the segmentation concern, describe supervised tasks as the best fit rather than asserting a deployment target, and promise to clarify the AttriGuard comparison scope. All numeric expressions were programmatically checked against the preceding draft and remain identical. The current 99-check mean costs, role-label correction, comparison boundaries, and clear paragraph labels remain in place.

A fresh Google Doc read was checked before eight exact text replacements across seven response paragraphs. The subsequent DOCX export matches the local draft exactly; all other document blocks remain unchanged. The Overleaf main.tex, posting copies, and README were updated and the three-page PDF was recompiled and visually checked. Unlike the preceding formatting copy, all posting files now have the same wording as the Google Doc and TeX; no further courtesy shortening is needed. Plain counts are NjuH 1862, Q4Ww 1960, kjLq 1957. Formatted counts including Markdown and escaped currency are 1884, 1986, 1979; CRLF counts are 1894, 1998, 1989. No em or en dashes occur. Backups preserve the prior draft and TeX. Nothing was submitted to OpenReview.
