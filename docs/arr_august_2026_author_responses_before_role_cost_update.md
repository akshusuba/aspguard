# ARR author responses: plain-language revision

Simplified from our latest verified draft using the mentor's advice and the supplied proposal. For author review; not submitted.

Copy only each response body, including its short paragraph labels. Do not copy the reviewer headings, counts, or separators. Counts include spaces and paragraph breaks.

## Reviewer NjuH

Response length: 1976 characters.

Thank you for recognizing the value of checking each part of an action. We address your concerns below.

How masking works. Chromium renders the page and supplies a screenshot with text-region boxes. We select the five highest-ranked regions. Starting from the original screenshot each time, we cover one box with opaque gray and ask the agent again, using the same task. Changes in arguments such as the email recipient indicate that region's influence. The page layout stays fixed.

What it costs. A full check uses six model calls: one original and five masked proposals, each returning all arguments. Across 580 complete historical checks on 17 models, mean API time is 4.52 s for the original call and 28.57 s including masking. These mixed runs exclude rendering and local processing. For 96 GPT-4o-mini checks (94 attack, 2 benign), mean estimated cost is $0.0040 versus $0.0239. We will add a table with per-model figures and these limits.

How to reduce cost. Direct alignment adds no calls to the agent model and still blocks 13/14 harmful proposals, but allows the one that masking flags for review. An offline pre-check skips 23/45 benign masking sweeps (51%). A separate 30-attack replay loses no blocks but drops two review referrals. These are replay results, not measured runtime savings.

What masking can miss. Repeated instructions can survive when only one region is hidden. In an offline test, individual masks detect 0/6 cases; masking regions together detects 6/6 and adds one call. Region extraction and selection can miss content. Broader coverage and joint checks still need testing on rendered attacks.

How we will clarify the paper. In the final version, Figure 1 will show original and masked screenshots and the changed arguments. We will explain a "slot" as a named action argument, a "landed attack" as a harmful proposal from the unprotected agent, and a "silent allow" as a harmful proposal allowed without review, using one running example.

---

## Reviewer Q4Ww

Response length: 1986 characters.

Thank you for highlighting our checks on individual action fields and training-free design. We allow fewer harmful proposals, but interrupt more benign ones.

Why the trade-off may be worthwhile. Of 14 harmful browser proposals, ASP-Guard blocks 13 and flags 1 for human review; the model-based judge blocks 11 and allows 3. On 47 benign proposals, our method blocks 4 and flags 9; the judge blocks 1. Avoiding three harmful automatic allows costs twelve extra interruptions. The nine referrals concern six navigation URLs and three action-type changes. We target supervised tasks where mistakes are costly. Human review accuracy is unmeasured.

"c/e" means caught-or-escalated: blocked or referred for review. Both count in the strict false-positive rate.

Why we use manual labels. The type registry has 11 entries per action format, not per task. A GPT-4o-mini pilot matched 7/11 manual labels; one mismatch reflects inconsistent calendar-date definitions. We retain manual review. In some trials, wrong labels lower attack blocking to 47%.

What it costs. Across 580 complete historical checks on 17 models, mean API time is 4.52 s for the original call and 28.57 s including masking, excluding rendering/local work. Workloads vary. Direct alignment adds no agent-model calls and blocks 13/14 harmful proposals, but allows the one masking flags for review.

Why we tested these models. GPT-4o-mini supplies attacks for comparison. Qwen3.7-Plus and Kimi-K3 yield 0/30 and 1/30 harmful proposals, too few to compare defenses. Across six open vision-language models, harmful proposals allowed without review are 1/26 for ASP-Guard versus 5/26 for causal dominance; across 48 AgentDojo pairs, 1 versus 4. Samples are small.

Which defenses we compared. We test CausalArmor-style dominance, Task Shield's action-only ablation, a scalar threshold, a sink rule, and a model-based judge. We have not evaluated full CausalArmor or production monitors. We will clarify scope and review costs.

---

## Reviewer kjLq

Response length: 1989 characters.

Thank you for noting the clear threat model. We clarify our contribution and limits below.

What attackers control. As in VPI-Bench, attackers control external visual content. CausalArmor also separates trusted instructions from untrusted content. The registry has 11 entries per action format, not per-task allowed values. Types and source labels can be wrong.

What our method adds. AttriGuard also replays inputs and checks arguments. Our policy asks whether a source is permitted to set that argument: a document may supply a date but may not choose an email recipient. With the same masks, our typed policy allows 34/47 benign proposals versus 11/47 for a scalar rule, while blocking 13/14 harmful proposals versus 14/14. This does not compare against full AttriGuard.

What it costs. Checking k regions takes k+1 calls, each returning all arguments. Across 580 complete historical checks on 17 models at k=5, mean API time is 4.52 s for the original call and 28.57 s including masking. These mixed runs exclude rendering/local work. Direct alignment adds no agent-model calls and blocks 13/14 harmful proposals, but allows the one masking flags for review. We will report per-model timing and available cost estimates.

When human review is needed. CONFIRM refers unresolved permission checks to a person: 9/47 benign proposals, alongside 4 blocks. Users' review accuracy is unmeasured.

Possible bypasses. Rewording an injection changes its source label in 4/4 variants; lowering its rank excludes it from checking in 3/4 at k=3. These tests change region metadata, not the rendered page. Optional repairs block all 33 evaluations, including controls. A separate browser replay averages 6 versus 19 calls; its benign run is incomplete. Repeated payloads evade individual masks in an offline test (0/6 detected); a joint mask detects 6/6. Image-only text and the 40-region cap are potential risks, not demonstrated bypasses. An attacker that edits rendered pages still needs testing.

---
