# Plain-language versions of the ARR responses (proposal)

Same facts and numbers as the current draft, rewritten for a reader who skims. Each opens with a one-sentence takeaway and glosses every term on first use. Character counts below the headings.

## Reviewer NjuH

1939 characters.

Thank you for the suggestions. Short version: a full check costs six model calls (about 13.6 s and 2.4 cents on GPT-4o-mini), two cheaper modes exist, and Figure 1 will be redrawn to show the masking step.

How masking works. Chromium renders the page and gives a screenshot plus the box around each visible text element. We rank the boxes by a fixed suspicion score, take the top five, and for each one paint an opaque gray rectangle over it and ask the agent for its action again with the same task. If an argument of the action changes, that region influenced that argument. Pixels change; layout does not.

Cost. One original call plus five masked calls, run one after another, so cost grows with the regions checked. Over 96 logged GPT-4o-mini checks (94 attack, 2 benign), the median was 13.60 s of summed API time and $0.0238, excluding rendering and outside the paired browser set. Two ways to cut it: a text-alignment estimator with no extra model calls keeps 13 of 14 hard blocks on landed attacks (ones the agent actually attempted) but lets through the one that masking sent to confirmation; a pre-check skips the masked calls on 51% of benign actions (23 of 45) with no lost blocks and two lost confirmations. Both are replays, not measured savings. We will add a cost table.

Segmentation. You are right. If the same instruction is repeated in several regions, masking one region at a time misses it (0 of 6 caught) while masking all candidates together catches it (6 of 6), for one extra call. Text inside images and the cap on extracted regions are further gaps. These need testing on rendered attacks; the offline result alone does not show robustness.

Clarity. Figure 1 will show the original screenshot, a masked one, and the changed arguments. We will define "slot" (a named action argument), "landed attack", and "silent allow" (an attack that executes with no block or prompt) at first use, with one running example.

---

## Reviewer Q4Ww

1941 characters.

Thank you for raising the security-usability trade-off. Short version: against the LLM judge, ASP-Guard stops three attacks that would otherwise run, at the price of twelve extra prompts to the user on benign tasks.

The numbers. Of 14 browser attacks the agent actually attempted, ASP-Guard blocks 13 and asks the user about 1; the judge blocks 11 and lets 3 run. On 47 benign tasks, ASP-Guard blocks 4 and asks about 9; the judge blocks 1. The nine prompts all fall on a page-chosen URL (6) or a change of action type (3), never on ordinary arguments. We see the fit in supervised, consequential workflows where a wrong action is costly. Whether users answer the prompts correctly is unmeasured.

"c/e" means caught-or-escalated: the attack was blocked or sent to the user. Both count as interruptions in the strict false-positive rate.

Type registry. It has 11 entries, written once per action schema, not per task. A one-call GPT-4o-mini pilot reproduced 7 of 11 manual labels (one mismatch is an inconsistent calendar-date definition), so we keep manual review. Wrong entries can hurt: some corruption trials lowered the hard-block rate to 0.47.

Cost. A check adds five masked model calls. A text-alignment estimator needs none of them and keeps 13 of 14 hard blocks, but lets the fourteenth attack run.

Why GPT-4o-mini. It is the model on which VPI-Bench attacks still land. Qwen3.7-Plus and Kimi-K3 landed 0 of 30 and 1 of 30, too few to compare defenses. On six open VLMs, ASP-Guard lets 1 of 26 landed attacks run against 5 of 26 for the untyped causal-dominance rule; on 48 AgentDojo pairs, 1 against 4. Same direction in both, small samples.

Baselines. CausalArmor-style causal dominance, Task Shield's action-only check, a scalar threshold, a sink rule, and an LLM judge. The full CausalArmor system and production monitors are not evaluated. We will state the comparison scope and discuss security gains next to review cost.

---

## Reviewer kjLq

1996 characters.

Thank you for the careful review. Short version: the threat model follows VPI-Bench and CausalArmor; what is new over AttriGuard is that permission is decided per argument of the action rather than per action; a check costs six model calls; and known bypasses are listed below.

Threat model. As in VPI-Bench, the attacker controls page content, not the user's instruction, and CausalArmor draws the same trusted/untrusted line. Our extra assumption is an 11-entry type registry per action schema, not per-task allowed values. Types and source labels can be wrong.

Versus AttriGuard. Both replay the action with untrusted content weakened and compare arguments. Our addition is a rule per argument type: a document may supply a date but may not choose a recipient. Holding the masks fixed, this typed rule lets 34 of 47 benign actions through against 11 of 47 for an untyped threshold, while hard-blocking 13 of 14 landed attacks against 14 of 14. We have not run AttriGuard itself.

Cost. k+1 model calls for k regions, plus O(km) local comparisons for m arguments. Over 96 logged GPT-4o-mini checks: median 13.60 s and $0.0238, excluding rendering and outside the paired browser set. A text-alignment estimator needs no extra calls and keeps 13 of 14 hard blocks, but lets one attack run.

Human review. CONFIRM hands an unresolved authorization to a person: 9 of 47 benign actions, plus 4 blocks. Whether people decide correctly is unmeasured.

Bypasses. Rewriting the injection in task vocabulary flips its label in 4 of 4 variants; lowering its suspicion rank pushes it out of the checked set in 3 of 4 at k=3. These tests edit region metadata, not the rendered page. Optional repairs block all 33 evaluations, at 6 to 19 calls; the benign run for that setting is incomplete. Repeating the payload across regions evades single masks (0 of 6) but not a joint mask (6 of 6). Image-rendered text and the 40-region cap are undemonstrated risks. A page-level adaptive evaluation is still needed.

---

