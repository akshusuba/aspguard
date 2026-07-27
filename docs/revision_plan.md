# COLM Camera-Ready and ACL Revision Plan

This checklist maps the reviewer and mentor feedback to concrete paper changes. It is organized by dependency, not by days.

## Shared evidence and writing pass

- [x] Correct the activation-patching protocol so every control uses its own pixel mask and matched clean activations.
- [x] Finish the pinned three-model sweep, aggregate only methodology-v3 traces, and report case-clustered uncertainty.
- [x] Insert the final diagnostic table into both drafts; keep it explicitly separate from the deployed free-form attribution score.
- [x] Restore a readable security--utility Pareto figure and use self-contained captions.
- [x] Recompile both papers and remove all TODOs, stale counts, clipped figures, and undefined references.
- [x] Replace the invalid action-agent judge path with a dedicated structured judge, calibrate it, and replay it over frozen target actions.

## COLM workshop camera-ready

- [x] Preserve the accepted submission in `colm_workshop_agent_behavior_v2.tex`; revise a separate camera-ready source.
- [x] Address Weakness 1 by claiming typed region--slot authorization—not leave-one-out attribution—as the method contribution. Present provenance as an audit mechanism, not a detector.
- [x] Add the corrected interpretation experiment as evidence about when mask-based localization tracks internal causal effects. Do not present it as a new attribution algorithm.
- [x] Address Weakness 2 by replacing result-shaped H1--H5 statements with dataset-independent RQ1--RQ5.
- [x] Restore author names, affiliations, and emails, and switch the workshop paper to final mode.

## ACL/ARR main-conference draft

- [x] Rewrite the abstract and introduction around the gap, insight, method, and three contributions; keep adaptive and per-action scope in Limitations.
- [x] Shorten long sentences, remove rebuttal-like defenses, and distinguish confirmations from hard blocks.
- [x] Align the algorithm with the implementation: one shared region ranking, one masked call per region, typed slot decisions, and block precedence.
- [x] Replace the provisional interpretation subsection with the corrected aggregate and remove the stale single-case figure.
- [x] Perform a final claim-to-table, citation, anonymity, and eight-page compliance audit.
