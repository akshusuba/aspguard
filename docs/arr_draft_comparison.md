# Comparison of the shared ARR draft and our current draft

The three response bodies in Shivank's shared document match our earlier draft word for word after normalizing curly quotation marks and apostrophes. No words, numbers, sentences, or paragraphs have been added or removed from those response bodies.

This comparison establishes the visible text difference. It does not establish who copied the document or whether private comments or suggestions exist.

Sources:
- Shared copy: https://docs.google.com/document/d/1YeoC83dcIT41TgROm6IW8wBzBk9aDV8Y5VbVJLKx_iw/edit
- Current draft: https://docs.google.com/document/d/1ICuEANBOsmtBSEtbd3vTL-NhpYa1l6EjrHvFyQgjOoQ/edit
- Earlier draft: the saved output of reading docs/arr_august_2026_author_responses_updated.md before the subsequent mentor-feedback update, recovered from this task's history.

Only the response bodies were compared. Document titles, character-count labels, and the separate cost note are excluded.

## What changed in our later version

### NjuH

Opening in the shared copy:
> Thank you for the suggestions. We will make the masking procedure and its cost clearer.

Opening in our later version:
> Thank you for recognizing the benefit of fine-grained authorization. We address your questions on cost, masking, and clarity below.

The cost paragraph changed from medians for 96 historical GPT-4o-mini checks (13.60 seconds and $0.0238 per full check) to mean API times across 580 complete historical checks and 17 models: 4.52 seconds for the original call and 28.57 seconds including masking. It separately reports mean estimated dollar cost for the earlier 96-check GPT-4o-mini subset: $0.0040 versus $0.0239.

These are different statistical summaries and cohorts. The earlier medians are not invalidated by the later means. Both drafts identify measurement limitations.

The final paragraph now begins "In the final version" to clarify when the Figure 1 and terminology changes will be made. Other edits shorten wording. The masking description, 13/14 direct-alignment hard blocks, one allowed attack, pre-check outcomes, and 0/6 versus 6/6 redundancy result are retained.

### Q4Ww

Opening in the shared copy:
> Thank you for raising the security-usability trade-off.

Opening in our later version:
> Thank you for highlighting the slot-level formulation and training-free design. We address the security and usability concerns below.

The statement that a full check adds five sequential VLM calls was replaced by the broader historical API-time comparison. The direct-alignment security trade-off remains.

"CausalArmor's full sanitization pipeline" became "The full CausalArmor system." The other edits mainly shorten the wording to fit the character limit. The 14 harmful proposals, 47 benign proposals, twelve additional interruptions, confirmation breakdown, 7/11 typing pilot, registry-noise result, frontier probes, and cross-interface results are unchanged.

### kjLq

Opening in the shared copy:
> Thank you for the careful review.

Opening in our later version:
> Thank you for the detailed review and for noting the clear threat model. We address your concerns below.

The narrow median cost summary was replaced by the broader mean API-time comparison, and the proposed table now explicitly covers per-model timing and available cost estimates. Other edits mainly shorten wording.

The central contribution, scalar-rule comparison, human-review counts, adaptive diagnostic results, distinction between metadata changes and rendered-page attacks, incomplete benign run, and coverage risks are unchanged.

## Interpretation

The shared document is an earlier version of our response, rather than a substantive rewrite visible in its body text. Differences between the two current documents should not be attributed to Shivank: the later changes above were made in this task.

His separate advice to make the rebuttal easy to skim remains useful, but that plain-language rewrite has not been applied throughout either version. Either version can serve as the base. The choice does not change the main scientific argument.

Response-body lengths:
- Shared copy: NjuH 1957; Q4Ww 1985; kjLq 1985 characters.
- Current draft: NjuH 1911; Q4Ww 1971; kjLq 1988 characters.

All six bodies fit the 2000-character limit. No response text or Google Doc was modified during this comparison.

