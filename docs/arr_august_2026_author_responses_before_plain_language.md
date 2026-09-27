# ARR author responses: updated draft

Updated after mentor feedback. For author review; not submitted.

Copy only the response paragraphs into each reviewer's Author Response field. Headings and counts are not part of the response. Each body is below the verified 2,000-character limit.

## Reviewer NjuH

Response length: 1911 characters.

Thank you for recognizing the benefit of fine-grained authorization. We address your questions on cost, masking, and clarity below.

At k=5, a full check uses six VLM calls: one original and five masked proposals. Each call returns all arguments. Across 580 complete archived checks spanning 17 models, mean API time is 4.52 s for the original call versus 28.57 s including masking. These mixed historical runs exclude rendering/local work. On 96 GPT-4o-mini checks (94 attack, 2 benign), mean estimated API cost rises from $0.0040 to $0.0239. We will add a table with per-model results and these boundaries.

Direct alignment uses no extra VLM calls and retains 13/14 landed hard blocks, but allows the attack that masking confirms. An offline pre-check skips 23/45 benign sweeps (51%); a separate 30-attack replay loses no blocks but drops two confirmations. These replay results are not measured runtime savings.

For browser tasks, Chromium supplies a screenshot and DOM text bounding boxes. For each of the five highest-ranked regions, we start from the original screenshot, cover that box with an opaque gray rectangle, and query the agent with the same task. Changes in normalized argument values give the influence signal. Masking changes pixels without changing layout.

Your segmentation concern is valid. In the offline redundancy test, repeated instructions survive individual masks: detection is 0/6, versus 6/6 with one joint mask. That optional check adds a query. DOM extraction and the top-k budget can miss content. Broader coverage and joint checks need evaluation on rendered attacks; the offline result alone does not establish robustness.

In the final version, we will revise Figure 1 to show original and masked screenshots and the resulting argument changes, define "slot" as a named action argument, explain "landed attack" and "silent allow" at first use, and use one running example.

---

## Reviewer Q4Ww

Response length: 1971 characters.

Thank you for highlighting the slot-level formulation and training-free design. We address the security and usability concerns below.

Among 14 landed browser proposals, ASP-Guard blocks 13 and confirms 1; the judge blocks 11 and allows 3. On 47 benign proposals, ASP-Guard blocks 4 and confirms 9; the judge blocks 1. Avoiding three harmful automatic allows costs twelve extra interruptions. We see the strongest use case in supervised, consequential workflows. Confirmations concern six URL sink slots and three mission-slot changes, with none on parameter or perception slots. User resolution accuracy is unmeasured.

"c/e" means caught-or-escalated: blocked or referred for confirmation. Both count as interruptions in strict false-positive rate.

The registry has 11 entries per schema, not per-task allowed values. A GPT-4o-mini pilot matched 7/11 manual labels; one mismatch reflects inconsistent calendar-date definitions. We retain manual review. Registry corruption can weaken security: some trials lower hard-block DSR to 0.47.

Across 580 complete archived checks spanning 17 models, mean API time is 4.52 s without versus 28.57 s with full masking, excluding rendering/local work. These are mixed historical runs. Direct alignment adds no VLM calls and retains 13/14 landed hard blocks, but allows the attack that masking confirms.

GPT-4o-mini supplies landed attacks for comparison. Qwen3.7-Plus and Kimi-K3 yield 0/30 and 1/30, too few for a useful defense comparison. Across six open VLMs, silent allows are 1/26 for ASP-Guard versus 5/26 for causal dominance; across 48 AgentDojo pairs, 1 versus 4. Both settings favor typed authorization, but samples are small.

Baselines include CausalArmor-style dominance, Task Shield's action-only ablation, a scalar threshold, a sink rule, and an LLM judge. The full CausalArmor system and production monitors remain unevaluated. We will clarify comparison scope and discuss security gains alongside review costs.

---

## Reviewer kjLq

Response length: 1988 characters.

Thank you for the detailed review and for noting the clear threat model. We address your concerns below.

As in VPI-Bench, the attacker controls external visual content. CausalArmor separates trusted instructions/tool policies from untrusted content. Our registry has 11 entries per schema, not per-task allowed values; types and source labels can be wrong.

AttriGuard also uses counterfactual replay and checks arguments. Our contribution is source-to-slot authorization: a document may supply a date but may not choose a recipient. We gate screenshot-region influence before execution. With shared masks, typed permissions allow 34/47 benign proposals versus 11/47 for a scalar rule, while blocking 13/14 landed attacks versus 14/14. We will clarify this distinction and comparison scope.

Inference uses k+1 calls for k regions and O(km) local comparisons for m slots. Across 580 complete archived checks at k=5 spanning 17 models, mean API time is 4.52 s without versus 28.57 s with masking, excluding rendering/local work. These are mixed historical runs. Direct alignment adds no VLM calls and keeps 13/14 landed hard blocks, but allows one attack that masking confirms. We will tabulate per-model timing and available cost estimates.

CONFIRM refers unresolved authorization to a human: 9/47 benign proposals, alongside 4 blocks. User resolution accuracy is unmeasured.

Vocabulary echo changes the injected region's label in 4/4 variants; rank suppression excludes it from verification in 3/4 at k=3. These tests alter region metadata without editing the rendered page. Optional repairs block all 33 evaluations, including controls. In a separate browser replay, mean calls rise from 6 to 19; the benign run is incomplete. Offline redundant payloads evade individual masks (0/6 detected), while a joint mask detects 6/6. Image-only content and the 40-region cap are risks, not demonstrated bypasses. These findings guide repairs; rendered-page adaptive testing remains necessary.

---
