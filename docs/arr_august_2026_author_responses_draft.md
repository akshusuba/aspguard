# ARR August 2026: author response drafts

Drafted September 17, 2026. For author review; not posted to OpenReview.

The live Phase 1 form allows one response of at most 2,000 characters per review. Counts below include spaces and paragraph breaks in the response body only. Copy only the text between the response markers, excluding the markers themselves.

## Reviewer NjuH

1830 characters.

<!-- RESPONSE START NjuH -->
Thank you for pointing out where the description is unclear.

With the default five-region budget, a full check uses six VLM calls in total: one original proposal and five masked proposals. Each masked call returns the full action, so we obtain all slot scores together; there is no separate model call for each slot. This is still substantial overhead, and call counts alone do not establish suitability for real-time interaction.

For the browser experiments, regions are visible DOM text nodes with bounding boxes. Starting from the original screenshot each time, we cover one selected box with an opaque gray rectangle and query the agent again with the same user instruction. We then compare the arguments in the original and masked actions. The layout is unchanged; this is pixel masking, not deletion and re-rendering of page content. The five boxes are chosen by a fixed suspicion ranker.

Your concern about distributed payloads is well founded. If an instruction is repeated across regions, removing one copy may leave the action unchanged, so single-region attribution can miss it. In the appendix's offline redundancy test, single-region checks detect 0/6 cases and a joint mask detects 6/6. The joint check is optional and adds a query. This is a diagnostic of a failure mode, not evidence that distributed attacks are solved. Likewise, a fixed region budget can miss an attack outside the selected boxes. The adaptive case studies do not establish robustness against an optimizing attacker.

We will make Figure 1 show the original screenshot, one masked screenshot, and the resulting argument changes. We will also introduce "slot" simply as a named action argument and explain the source-permission decision through one running example. These changes should make both the mechanism and its limits easier to follow.
<!-- RESPONSE END NjuH -->

## Reviewer Q4Ww

1955 characters.

<!-- RESPONSE START Q4Ww -->
Thank you for identifying the security-usability trade-off so clearly. We agree that confirmations must count as interruptions, not successful automatic defenses.

On the same 47 benign proposals, ASP-Guard blocks 4, confirms 9, and allows 34; the judge blocks 1 and allows 46. On the 14 proposals meeting the attack-landing heuristic, ASP-Guard blocks 13 and confirms 1, while the judge blocks 11 and allows 3. Thus, avoiding three harmful automatic allows comes with twelve additional benign interruptions on these samples. This is not uniform superiority. We have not measured whether users correctly resolve confirmations, so we cannot establish the trade-off's acceptability in deployment. "c/e" means caught-or-escalated: the fraction blocked or sent for confirmation. We will spell this out.

The registry maps tool fields to semantic types; it does not specify the correct argument value for each task. Entries can be reused across tasks using the same interface, but maintaining them across changing tools remains a real cost. The existing registry-corruption experiment shows this limitation: average benign utility declines, and some corruptions also reduce security. It does not establish maintenance at scale.

With five regions, attribution requires five extra VLM calls, shared across all arguments. That overhead needs measured latency, not just call counts.

The transfer results extend beyond GPT-4o-mini: across six open VLMs, ASP-Guard allows 1/26 landed attacks versus 5/26 for causal dominance. These small benchmark samples still do not establish broad deployment performance.

The untyped baselines test the contribution of slot policies. The Action Shield comparison uses its published action-only ablation, not the full Task Shield pipeline. We have not established superiority over full AttriGuard or production monitoring systems. We will keep the claim focused on typed authorization and make these comparison limits explicit.
<!-- RESPONSE END Q4Ww -->

## Reviewer kjLq

1974 characters.

<!-- RESPONSE START kjLq -->
Thank you for pressing on the distinction from AttriGuard and the attacker model.

We agree that counterfactual runtime defense predates this work. AttriGuard also checks tool arguments. Our contribution is an explicit policy for whether each source may determine each typed argument: a document may supply a date while lacking authority to choose a recipient. We apply this policy to screenshot-region influence before execution. The existing replays with non-counterfactual source estimators also examine this separation of policy from attribution. We do not claim to introduce counterfactual replay or outperform full AttriGuard.

The policy assumes a trusted schema and developer-specified slot types, not the correct argument value for each task. Source-role labeling and schema correctness can still fail. Our registry-corruption experiment shows both utility loss and security failures; it does not solve policy specification for arbitrary interfaces.

Each masked query returns every argument. For k regions and m slots, the check uses k+1 target-model calls and O(km) local comparisons. The default full check is six calls, but this does not establish real-time suitability. Human review is also a cost: ASP-Guard interrupts 13/47 benign proposals, including 9 confirmations. We have not measured users' confirmation accuracy.

The adaptive tests target role labeling, region selection, and redundant instructions. The live harness changes extracted region text or boxes without consistently changing the rendered page; the redundancy test is offline. These case studies do not constitute an optimization-based attack against a consistent visual environment. We will make this distinction explicit and avoid claiming general adaptive robustness.

Similarly, the visual results use proposed actions and a landing heuristic, not complete desktop task execution. They support evaluation of a typed action gate; realistic multi-step interaction and latency remain gaps.
<!-- RESPONSE END kjLq -->

## Author notes: not part of the responses

- These drafts use the current Overleaf ACL source read in this session, the live reviews, and inspected implementation. No new experiments or code fixes are claimed. Proposed revisions are intentions, not completed edits.
- Before posting, check all paper references and counts against the exact PDF uploaded to OpenReview. The current Overleaf source was read, but the uploaded PDF could not be independently rendered in this session. The local ACL manuscript and results manifest contain older results.
- The NjuH response explicitly labels 0/6 versus 6/6 as an offline redundancy test. It does not claim success against an optimized visual attacker.
- The Q4Ww response uses the paired 47-benign/14-landed subset: ASP 4 block, 9 confirm, 34 allow on benign; 13 block, 1 confirm on landed. Judge 1 block, 46 allow on benign; 11 block, 3 allow on landed. These are sample counts, not an estimate of deployment prevalence or expected harm.
- The kjLq response reflects the implementation note in experiments/adaptive_live.py: region metadata interventions do not consistently modify the rendered screenshot. Do not describe these as fully rendered, optimization-based adaptive attacks.
- If the planned latency check or controlled ablation produces verified results, replace the relevant limitation sentence with those results while preserving the 2,000-character limit. Do not report results before they exist.
- The isolated URL-query and command-case comparison issues found during inspection still need impact assessment against the submitted runs. Do not silently substitute corrected-system results for the submitted configuration.
- We have not compared these drafts with Claude's response yet.

## Evidence pointers: not part of the responses

- OpenReview review threads: https://openreview.net/forum?id=ugIDJc9pfe
- Current Overleaf ACL source: acl_arr_v2.tex in https://www.overleaf.com/project/69ed92c1d816238aa2513e97
- AttriGuard argument checks: https://arxiv.org/html/2603.10749v2#S4.SS4
- ARR response rules: https://aclrollingreview.org/authors
- Code: src/asp_guard/regions.py, src/asp_guard/guard.py, src/asp_guard/schema.py, src/asp_guard/policy/difference.py, experiments/adaptive_live.py.

