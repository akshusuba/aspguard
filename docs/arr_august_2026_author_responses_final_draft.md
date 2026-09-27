# ARR author responses

Copy the paragraphs under each reviewer into that reviewer's Author Response field. The reviewer headings and character counts are labels, not part of the response.

## Reviewer NjuH

Response length: 1777 characters.

We agree that the masking procedure needs a clearer explanation.

With the default k=5 budget, a full check uses six VLM calls in total: one original proposal and five masked proposals. Each masked call returns the complete action, so it scores all slots together. The implementation runs these calls sequentially. The overhead is substantial. The calls could run in parallel, but we have not benchmarked that.

For browser tasks, we render the page in Chromium, capture a screenshot, and extract DOM text with bounding boxes. For each of the five highest-ranked regions, we start from the original screenshot, cover its box with an opaque gray rectangle, and query the agent with the same task. Changes in normalized argument values provide the influence signal. The policy then checks whether the source may determine that type of argument. Masking changes pixels, not page layout.

Repeated or split payloads are a real limitation. Repeated instructions can survive every individual mask. In the appendix's offline redundancy test, single-region checks detect 0/6 cases and one joint mask detects 6/6. The joint check is optional and adds a query; this result does not establish robustness against distributed visual attacks. DOM-based extraction and the top-k budget can also omit relevant content. We will make these coverage limits clear.

The adaptive variants test particular labeling, ranking, and masking failures. They do not test an attacker that optimizes changes to the rendered page.

We will revise Figure 1 to show the original screenshot, one masked screenshot, and the resulting argument changes. We will define "slot" as a named action argument, explain "landed attack" and "silent allow" when first used, and explain the method through one running example.

---

## Reviewer Q4Ww

Response length: 1897 characters.

Thank you for raising the trade-off with the judge. The overall block rates alone do not explain it.

Both ASP-Guard and the judge block 21/30 attack proposals, but that metric includes proposals where the attack did not land. Among the 14 landed proposals, ASP-Guard blocks 13 and confirms 1; the judge blocks 11 and allows 3. On the same 47 benign proposals, ASP-Guard blocks 4, confirms 9, and allows 34; the judge blocks 1 and allows 46. In these samples, ASP-Guard avoids the judge's three harmful automatic allows but interrupts twelve more benign actions. That is a real usability cost. We have not measured whether users resolve confirmations correctly.

"c/e" means caught-or-escalated: blocked or sent for confirmation. We will define it in the table caption. Confirmation counts as an interruption in strict false-positive rate.

The visual registry has 11 entries, specified once per action schema rather than per task; it does not encode correct argument values. Reuse reduces repeated work but does not solve maintenance across changing tools. With registry errors, fewer benign actions pass automatically on average, and some corruptions lower hard-block DSR to 0.47. Errors can therefore also weaken security.

A full check adds five masked VLM calls, shared across all slots. The implementation is sequential, and we have not benchmarked parallel execution or established real-time suitability.

The transfer experiments include six open VLMs: ASP-Guard allows 1/26 landed attacks versus 5/26 for causal dominance. The small samples limit what we can conclude about deployment.

The untyped comparisons test slot policies; Task Shield is represented by its published action-only ablation. We have not evaluated full AttriGuard or production monitoring pipelines. We will keep the claims focused on slot authorization and report its security gains alongside the interruption costs.

---

## Reviewer kjLq

Response length: 1955 characters.

Thank you for raising the AttriGuard comparison and the attacker evaluation.

Counterfactual replay is established, and AttriGuard also checks tool arguments. Our contribution is a policy specifying which sources may determine which arguments: the same document may supply a date but may not choose a recipient. In the visual setting, we apply that policy to screenshot-region influence before execution.

The shared-mask comparison shows the trade-off: the typed policy automatically allows 34/47 benign proposals versus 11/47 for a scalar rule, while hard-blocking 13/14 landed attacks versus 14/14. The other two source estimators examine whether the policy remains useful beyond masking. These comparisons do not establish superiority over full AttriGuard.

The registry has 11 entries defined per action schema, not per task. It specifies argument types, not correct argument values. The policy still depends on correct types and source labels. The registry-noise experiment shows both security failures and over-blocking.

For k regions and m slots, each masked query returns every argument: k+1 target-model calls and O(km) local comparisons. The default full check uses six calls. We have not measured end-to-end latency. Human review also has a cost: 9/47 benign proposals are confirmed, in addition to 4 blocks, and we have not measured whether users answer correctly.

The adaptive variants target labeling, region selection, and redundant instructions. The live harness changes region metadata without consistently changing the rendered page; the redundancy test is offline. These tests expose specific failures. They do not establish robustness against an attacker that optimizes the page content. We will clarify this limitation.

The web experiments use Chromium rendering and DOM extraction. We assess visual attacks from proposed actions using a landing heuristic; we do not execute full desktop episodes. We will state this in the setup.

---
