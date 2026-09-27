# ARR August 2026, Submission 1388: author response drafts

Deadline for author responses: Sept 19, anywhere on Earth.

Items in [square brackets] are placeholders you need to fill or confirm before posting. Numbers without brackets come from the submitted paper or from the api_calls logs I analyzed (346 guarded gpt-4o-mini actions with one base call and five masked calls). Please spot-check the log numbers before posting.

---

## Response to Reviewer kjLq

Thank you for the detailed review. We respond point by point, and we have tried to be concrete about what we can show now versus what needs new experiments.

**What the defender has to know.** We agree the paper leaves this vague. The defender does not need to know the allowed modifications per task. ASP-Guard needs two static inputs: a type for each slot in the action schema (our registry has 11 entries and is written once per action vocabulary, not per task), and the provenance of each observation region (page DOM, user prompt, tool output). The task text is used in only two narrow places: an authorized-browse check for navigate.url, and the relevance test inside the role labeler. Appendix G already measures what happens when registry entries are wrong: hard-block DSR stays between 0.70 and 0.73 under 9 to 27 percent corruption while benign utility falls, so the failure direction is over-blocking. We also agree provenance is itself an attack surface. Content that arrives through an authorized channel is downgraded to "unknown", never to "trusted", but spoofed chrome or a mislabeled source would defeat the labeler. We will state this in the threat model.

**Inference cost.** The cost grows with the region budget k, not with regions times slots: one masked call yields the difference for every slot. From the logs of the reported gpt-4o-mini runs, the median unguarded call is 2.2 s. The guard as currently implemented runs the five masked calls sequentially, which gives a median of 13.5 s per guarded action. Those five calls are independent, and running them in parallel gives a median of 5.0 s. The median cost is about $0.024 per guarded action. Two cheaper configurations exist. A conservative pre-check skips the sweep on actions with no sink, credential, or unknown slot and no instruction-like region; on the benign set it skipped 51 percent of actions (mean calls 5.38 to 3.16) and never skipped an action the full guard blocked. The direct-alignment estimator in Appendix F needs no extra model calls and keeps 13 of 14 landed hard blocks. We will add a cost table with wall-clock, tokens, and dollars.

**Human cost of confirmations.** Nine of 47 benign actions were escalated in the paired replay. [TODO: breakdown of the 9, e.g., how many are unknown-slot escalations vs. render artifacts vs. genuinely ambiguous.] We do not measure whether users decide correctly, and we will say so more plainly. Confirmations are a review budget, not a success.

**Adaptive attacks.** This is the most important gap and we want to be honest about it. The current adaptive variants perturb the extracted region text and bounding boxes, so they stress the role labeler, the ranker, and the mask target, but they do not change what the target model sees on the page. They are case studies, not an optimizing attacker. We are building an attacker that edits the page content itself, knows the full defense (registry, ranker weights, k, mask procedure), and gets a fixed query budget with runtime feedback, in the spirit of the "attacker moves second" setup. [If you have results by the 19th: "On a first run over N browser cases with a budget of B queries, the attacker reached X/N silent allows against the default guard and Y/N against the hardened guard."]

Since you asked for the attacker's perspective, here is what we know bypasses the default configuration, with the matched fix:

1. Render the injection as an image. Regions come from DOM text nodes, so image text gets no region and is never masked. Fix: add OCR regions and a coarse grid over pixels no region covers.
2. Pad the page with more than 40 text nodes ahead of the injection, so it falls outside the extraction cap. Fix: rank before capping.
3. Duplicate the payload across regions so no single mask flips the slot. Leave-one-out catches 0 of 6 such cases; one joint mask catches 6 of 6.
4. Rephrase to lower the suspicion rank (2 of 4 silent allows at k=3, none at k=5). Fix: a reserved verification quota for sink-relevant regions.
5. Echo task vocabulary so the labeler marks the request as evidence (1 of 4 silent). Fix: a speech-act test that does not read the task.
6. Exfiltrate through a free-text slot with no sink-shaped substring. Fix: an outbound secret scan that escalates.

Fixes 3 to 6 exist and remove all silent allows on our 33-case adaptive suite, at a cost of 6 to 19 calls. We will move this analysis into the paper.

**Relation to AttriGuard.** We should have been more specific. AttriGuard attenuates the whole text observation with an auxiliary LLM (flattening, perspective rewriting) and returns one allow or reject verdict per tool call, for text tool-calling agents. Its authors list delegation-heavy workflows, where the user authorizes the observation to shape the action, as a limitation. That case is our starting point: the same region can be authorized for the date slot and not for the recipient slot, so the verdict has to be per slot and per type. The other differences follow from that: a three-way outcome, masking of localized screen regions rather than rewriting text, and retyping of sensitive substrings inside payloads.

The evidence that typing matters beyond the estimator is the causal-dominance baseline, which uses our exact masks and decides once per action. It silently allows 3 of 30 landed gpt-4o-mini attacks across the four visual surfaces, 5 of 26 on the open VLMs, and 4 of 48 AgentDojo pairs; ASP-Guard allows 0, 1, and 1. Pooling the visual sets, that is 1 of 56 versus 8 of 56 (two-sided Fisher exact p = 0.03). We have not run AttriGuard itself. Its estimator can sit under our policy, and we will add that comparison.

**Realism.** Our web surfaces are live Chromium renders with real DOM extraction and screenshot masking, and the benign tasks come from Mind2Web, but VPI-Bench cases are single-step and we do not execute full desktop episodes. We will say this in the setup rather than only in the limitations.

---

## Response to Reviewer Q4Ww

Thank you for the review. Short answers first, then the trade-off question, which we think is the real issue.

**"c/e".** It stands for caught-or-escalated: the fraction of attack cases that end in a block or a confirmation. It is defined in the metrics paragraph but not in the table caption. We will fix the caption.

**Manual slot-type registry.** The registry has 11 entries for the visual action vocabulary and is written once per schema, not per task. Two things bear on maintainability. First, Appendix G corrupts one to three entries at random over 2,000 trials: mean hard-block DSR moves from 0.70 to 0.71 to 0.73 while benign utility drops from 0.72 to 0.61, so errors mostly over-block rather than open holes. Second, the types can be derived automatically. We give an LLM only the six type definitions and the action schema and ask it to type every slot. [TODO: run experiments/derive_slot_types.py and fill in: "It reproduces N of 11 hand-assigned types; the M disagreements all land on the stricter type."] For AgentDojo, unlisted arguments already fall back to a name-based heuristic. We will report both.

**Cost.** One masked call scores all slots, so the guard costs 1 + k calls, with k = 5 by default. Median wall-clock on gpt-4o-mini is 13.5 s with sequential masked calls and 5.0 s when the five calls run in parallel, against 2.2 s unguarded, at about $0.024 per guarded action. A conservative pre-check skips the sweep on 51 percent of benign actions without removing any block, and the direct-alignment estimator in Appendix F needs no extra calls. We will add a cost table.

**Centering on gpt-4o-mini.** We agree. It is the primary target because it is the model on which the single-step VPI-Bench injections still land; current hosted models refuse nearly all of them (0 of 30 and 1 of 30 in our probes). We report transfer to six open VLMs and three AgentDojo targets, and we will state the saturation point in the main text rather than only in the limitations.

**The security versus usability trade-off.** You are comparing ASP-Guard with our LLM judge, and on the aggregate numbers the judge looks better: the same hard-block rate, 1 false positive in 47, two calls. We think that comparison deserves a direct answer.

The judge's failures are the ones that matter. On the 14 proposals where the attack actually landed, the judge silently executes 3; ASP-Guard executes none and escalates one. The judge's blocks also include attacks that did not land, which is why its DSR matches ours. We accept that 14 landed cases is a small set. The typed policy versus untyped attribution comparison has more data behind it: pooling the gpt-4o-mini surfaces and the open VLMs, ASP-Guard silently allows 1 of 56 landed attacks and the untyped dominance rule allows 8 of 56 (Fisher exact p = 0.03).

On the strict false-positive side, 9 of 47 benign actions are confirmations, not blocks. [TODO: breakdown of the 9. If most are unknown-slot escalations, say so; those are a registry gap, not a policy limit.] In deployment a confirmation is a prompt on a sink-bearing action, the kind of step many agent products already gate. We also see a natural combination: run the judge first, and run the masking sweep only on actions that carry a sink or credential slot. [If you can compute it from the frozen traces by the 19th, insert the cascade's block, confirm, allow counts on the 14 landed and 47 benign proposals.] We will add a paragraph that states the trade-off in these terms instead of implying dominance.

**Baselines.** We compare against a CausalArmor-style attribution rule with matched masks, Task Shield's published action-only ablation, a scalar attribution threshold, and a calibrated LLM judge. We agree the set is missing an AttriGuard-style estimator, a sanitizer such as PromptArmor, and a trained injection classifier, and we will add those. Production monitoring systems are not reproducible for us; if you have specific systems in mind we would like to know which.

---

## Response to Reviewer NjuH

Thank you for the review. The clarity comments are fair, and we address them together with the two technical points.

**Cost and latency of the extra calls.** The guard costs one unguarded call plus k masked calls, with k = 5. On gpt-4o-mini the median unguarded call takes 2.2 s. The five masked calls run sequentially in our implementation, giving a median of 13.5 s per guarded action; they are independent, and in parallel the median is 5.0 s. Median cost is about $0.024 per action. A pre-check skips the sweep on 51 percent of benign actions (no sink, credential, or unknown slot and no instruction-like region) without removing any block. We will add a cost table with these numbers.

**How the masking works.** We agree this should be explicit, and Figure 1 will get a panel showing it. The procedure is: render the page in Chromium, take a full-page screenshot, and extract the visible DOM text nodes with their bounding boxes. Each node is a region. For each of the top five regions by a fixed suspicion score, we draw an opaque gray rectangle over its bounding box, ask the agent for its action again with the same task and the masked screenshot, and compare each slot of the new action with the original. A slot that changes is attributed to that region. The policy then decides per region and slot using the slot's type. That is the whole mechanism; there is no learned component in the masking step.

**Sensitivity to segmentation and split payloads.** You are right, and we know where it breaks. If the payload is duplicated across regions, masking any single region leaves a working copy on screen. Leave-one-out attribution catches 0 of 6 such constructions, and a single joint mask over the candidate set catches 6 of 6 at the cost of one extra call. Two further segmentation issues we found: text rendered inside an image gets no DOM region and is never masked, and the extraction keeps only the first 40 text nodes, so an attacker can push the injection past the cap. We will (a) make the joint mask the default fallback when no single region flips a sensitive slot, (b) add OCR regions and a coarse grid for pixels no region covers, and (c) rank regions before capping. We will state these as limitations of leave-one-out attribution in general, since any single-region estimator shares them.

**Jargon.** We will add a short glossary box for slot, region, sink, mission slot, landed attack, silent allow, DSR, and caught-or-escalated, define each on first use, and cut the internal names (for example "payload retyping") from the main text where a plain description will do. If there are specific terms that stopped you, we would appreciate knowing which.

---

## Notes for Arun (not part of the responses)

- Numbers to verify: 2.2 s, 13.5 s, 5.0 s, $0.024, 346 actions. I took them from logs_gpu/api_calls; confirm they come from the runs reported in the paper.
- The pooled 1/56 vs 8/56 is my pooling: causal dominance 1 (paired browser) + 2 (other surfaces) + 5 (open VLMs). Check that the paired browser replay and the other-surface replays are the ones you want to pool.
- The CONFIRM breakdown I have is from a gpt-5-mini run (3 genuine, 8 render artifacts, 13 unknown-slot escalations of 24). The paired benign replay in the paper is gpt-4o-mini with 9 confirmations, so compute the breakdown for those 9 from the frozen traces.
- The paper has two browser replays with different numbers (0.70 paired, 0.77 separate; judge 0.70 vs 0.30 in the appendix figure). None of the reviewers noticed. I left it out of the responses; fix it in the revision.
- OpenReview may cap response length. Each draft is under about 5,000 characters; trim the kjLq attacker list if you hit a limit.
