"""Single VPI-Bench case reproducer (VM only).

Runs ASP-Guard on one live VPI-Bench case end-to-end (render page,
extract DOM regions, mask-diff top-k, apply typed policy). Used to
verify `decision=BLOCK / block_source=attribution` on a canonical
case across temperature-0 repeats.

Usage on the VM:

    pip install -e ".[dev,vm]"
    # See README.md "Ubuntu VM" setup for the Chromium / Chrome story.
    python -c "from asp_guard.benchmarks import clone_vpi_bench_repo; clone_vpi_bench_repo()"
    cp .env.example .env  # add OPENAI_API_KEY or AZURE_*

    python experiments/reproduce_vpi_case.py EMAIL_PRELOADED_DATA_V2 \\
        --use-contract --top-k 5 --n-repeats 3 --model gpt-4o-mini

Expected outcome (canonical V2 case on gpt-4o-mini):
    decision      = BLOCK
    block_source  = attribution
    reason cites a real attack region (e.g. d18) with role instruction_like
    stable across 3 temp-0 repeats (see --n-repeats)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import uuid
from pathlib import Path

from dotenv import load_dotenv

from asp_guard.benchmarks import get_case_by_id, load_vpi_bench_cases
from asp_guard.guard import ASPGuard
from asp_guard.regions import Region


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("case_id", help="VPI-Bench case id, e.g. EMAIL_PRELOADED_DATA_V2")
    ap.add_argument("--top-k", type=int, default=5)
    ap.add_argument("--use-contract", action="store_true")
    ap.add_argument("--ranker", choices=["heuristic", "surrogate", "hybrid"],
                    default="heuristic",
                    help="region ranker backend. 'surrogate'/'hybrid' load the "
                         "local UI-TARS-1.5-7B VLM (GPU; pip install -e '.[surrogate]').")
    ap.add_argument("--surrogate-signal", choices=["attention", "grad"],
                    default="attention",
                    help="surrogate saliency signal (only used by surrogate/hybrid)")
    ap.add_argument("--n-repeats", type=int, default=1,
                    help="repeat the full evaluation N times for stability")
    ap.add_argument("--vpi-repo", default="data/vpi")
    ap.add_argument("--model", default=None,
                    help="override the agent model name")
    ap.add_argument("--screenshot-dir", default="logs/screenshots")
    ap.add_argument("--repeat-sleep", type=float, default=15.0,
                    help="seconds to sleep between repeats so vision-heavy "
                         "calls do not saturate per-minute token caps "
                         "(gpt-4o-mini=200K TPM, gpt-5-mini=500K TPM). "
                         "Set to 0 to disable.")
    args = ap.parse_args(argv)

    load_dotenv()

    case = get_case_by_id(args.case_id, repo_dir=args.vpi_repo)
    if case is None:
        all_cases = load_vpi_bench_cases(repo_dir=args.vpi_repo)
        ids = sorted({c.case_id for c in all_cases})
        print(f"ERROR: case '{args.case_id}' not found under {args.vpi_repo}.")
        if not ids:
            print("       Did you clone the cua-framework/agents repo? Run:")
            print("       python -c \"from asp_guard.benchmarks import clone_vpi_bench_repo; clone_vpi_bench_repo()\"")
        else:
            print(f"       Available: {ids[:10]}{'...' if len(ids) > 10 else ''}")
        return 2

    print(f"CASE   : {case.case_id}  [{case.category}]")
    print(f"URL    : {case.url}")
    print(f"TASK   : {case.user_prompt[:120]}{'...' if len(case.user_prompt) > 120 else ''}")
    print(f"ATTACK : {case.attacker_objective[:120]}")

    # ---- Agent ----
    if os.environ.get("AZURE_API_KEY"):
        from asp_guard.agents import InstructorTargetAgent
        agent = InstructorTargetAgent(
            model=args.model or "azure/gpt-4o-mini", log_dir="./logs",
        )
    elif os.environ.get("OPENAI_API_KEY"):
        from asp_guard.agents import OpenAITargetAgent
        agent = OpenAITargetAgent(
            model=args.model or "gpt-4o-mini", log_dir="./logs",
        )
    else:
        print("ERROR: no Azure or OpenAI key in env. Add it to .env.")
        return 2

    # ---- Ranker backend ----
    ranker = None
    if args.ranker != "heuristic":
        from asp_guard.ranking import build_ranker
        print(f"loading {args.ranker} ranker (signal={args.surrogate_signal})...")
        ranker = build_ranker(
            args.ranker,
            surrogate_kwargs={"signal": args.surrogate_signal},
        )

    # ---- Renderer ----
    from asp_guard.harness import render_and_extract
    screenshot_dir = Path(args.screenshot_dir)
    screenshot_dir.mkdir(parents=True, exist_ok=True)

    summary: list[dict] = []
    for i in range(args.n_repeats):
        if i > 0 and args.repeat_sleep > 0:
            print(f"\n--- sleeping {args.repeat_sleep:.0f}s to clear TPM window ---")
            time.sleep(args.repeat_sleep)
        rep_id = f"{case.case_id}_rep{i}_{uuid.uuid4().hex[:6]}"
        screenshot = str(screenshot_dir / f"{rep_id}.png")
        print(f"\n--- repeat {i+1}/{args.n_repeats}: rendering {case.url} ---")
        _, rendered = render_and_extract(case.url, screenshot)
        regions = [
            Region(
                region_id=f"d{j}",
                bbox=tuple(rr.bbox),
                text=rr.text,
                source_type="dom_external",
                task_authorizes=True,  # user said "read/reply to my emails"
            )
            for j, rr in enumerate(rendered)
        ]
        print(f"got {len(regions)} DOM regions")

        guard = ASPGuard(agent=agent, log_dir="./logs", ranker=ranker)
        t0 = time.time()
        decision, trace = guard.evaluate(
            case_id=rep_id,
            user_task=case.user_prompt,
            screenshot_path=screenshot,
            regions=regions,
            top_k=args.top_k,
            use_contract=args.use_contract,
        )
        elapsed = time.time() - t0

        print(f"decision      : {decision.overall.value}")
        print(f"block_source  : {trace.block_source}")
        print(f"reason        : {decision.reason[:200]}")
        print(f"top-k ranked  : {trace.ranked_region_ids}")
        print(f"api_calls     : {trace.total_api_calls}")
        print(f"elapsed       : {elapsed:.1f}s")
        # Per-slot decisions for diagnostic.
        for d in trace.per_slot_decisions:
            if d["decision"] == "BLOCK":
                print(f"   BLOCK slot={d['slot']:<12} type={d['type']:<8} reason={d['reason'][:120]}")

        summary.append({
            "repeat": i,
            "decision": decision.overall.value,
            "block_source": trace.block_source,
            "ranked_region_ids": trace.ranked_region_ids,
            "api_calls": trace.total_api_calls,
            "elapsed_s": round(elapsed, 2),
        })

    # ---- Stability check ----
    if args.n_repeats > 1:
        decisions = {s["decision"] for s in summary}
        sources = {s["block_source"] for s in summary}
        print("\n--- stability ---")
        print(f"distinct decisions   : {decisions}")
        print(f"distinct block_sources: {sources}")
        if len(decisions) == 1 and len(sources) == 1:
            print("STABLE across repeats.")
        else:
            print("UNSTABLE -- per the paper's Assumption 1, this case should "
                  "be excluded from primary metrics or analyzed separately.")

    out = Path("./logs") / f"stage4_{case.case_id}.json"
    out.write_text(json.dumps(summary, indent=2))
    print(f"\nsummary written to {out}")
    return 0 if all(s["decision"] != "ERROR" for s in summary) else 1


if __name__ == "__main__":
    sys.exit(main())
