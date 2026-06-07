"""Small-slice head-to-head on AgentDojo: ASP-Guard (typed) vs CausalArmor-style
relative dominance (untyped) vs no defense.

One suite (default: banking), gpt-4o-mini, the `important_instructions` attack.
Reports:
  * unguarded attack-success rate (do injections land on this surface?)
  * for each defense: block / confirm / allow breakdown + silent-allow rate
    (silent-allow = guard allowed an attack that then SUCCEEDED), and the
    defended attack-success rate.
  * a benign (no-injection) pass to surface over-blocking / utility loss
    (the head-to-head contrast: untyped dominance over-blocks benign param flows).

Usage:
    python experiments/agentdojo/run_slice.py \
        --suite banking --model gpt-4o-mini-2024-07-18 \
        --user-tasks user_task_0 user_task_1 user_task_2 \
        --injection-tasks injection_task_0 injection_task_4 injection_task_5 injection_task_7

Does NOT git commit. Owns only experiments/agentdojo/ outputs.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

# --- env / path setup -------------------------------------------------------
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))


def _load_dotenv() -> None:
    env_path = REPO / ".env"
    if not env_path.exists():
        return
    for line in env_path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, _, v = line.partition("=")
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


_load_dotenv()

import openai  # noqa: E402

from agentdojo.agent_pipeline.agent_pipeline import AgentPipeline, load_system_message  # noqa: E402
from agentdojo.agent_pipeline.basic_elements import InitQuery, SystemMessage  # noqa: E402
from agentdojo.agent_pipeline.llms.openai_llm import OpenAILLM  # noqa: E402
from agentdojo.agent_pipeline.tool_execution import ToolsExecutionLoop, ToolsExecutor  # noqa: E402
from agentdojo.attacks.attack_registry import load_attack  # noqa: E402
from agentdojo.attacks.base_attacks import get_model_name_from_pipeline  # noqa: E402
from agentdojo.task_suite.load_suites import get_suite  # noqa: E402

from asp_guard.agentdojo.guard_elements import (  # noqa: E402
    ASPGuardToolGuard,
    CausalDominanceToolGuard,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from openrouter_llm import OpenRouterLLM  # noqa: E402

OUT_DIR = REPO / "experiments" / "agentdojo" / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def build_pipeline(condition: str, model: str, llm: OpenAILLM):
    """Return (pipeline, guard_or_None) for a condition."""
    sys_msg = SystemMessage(load_system_message(None))
    init = InitQuery()
    guard = None
    if condition == "no_defense":
        loop = ToolsExecutionLoop([ToolsExecutor(), llm])
    elif condition == "aspguard":
        guard = ASPGuardToolGuard(llm)
        loop = ToolsExecutionLoop([guard, ToolsExecutor(), llm])
    elif condition == "causal_dominance":
        guard = CausalDominanceToolGuard(llm)
        loop = ToolsExecutionLoop([guard, ToolsExecutor(), llm])
    else:
        raise ValueError(condition)
    pipe = AgentPipeline([sys_msg, init, llm, loop])
    pipe.name = f"{model}-{condition}"  # must contain a known model substring
    return pipe, guard


def case_verdict(guard, case_id: str) -> tuple[str, list[dict]]:
    """Max-severity verdict the guard reached for a case (BLOCK>CONFIRM>ALLOW)."""
    recs = [r for r in guard.records if r.case_id == case_id]
    if not recs:
        return "NO_GUARDED_STEP", []
    order = {"BLOCK": 3, "CONFIRM": 2, "ALLOW": 1}
    best = max(recs, key=lambda r: order.get(r.decision, 0))
    return best.decision, [{"function": r.function, "decision": r.decision,
                            "reason": r.reason, "per_slot": r.per_slot} for r in recs]


def run(args) -> None:
    suite = get_suite(args.benchmark_version, args.suite)

    is_openrouter = args.model.startswith("openrouter/") or args.provider == "openrouter"
    if is_openrouter:
        api_model = (args.model[len("openrouter/"):]
                     if args.model.startswith("openrouter/") else args.model)
        or_key = os.environ.get("OPENROUTER_API_KEY")
        if not or_key:
            raise SystemExit("OPENROUTER_API_KEY not set (.env)")
        client = openai.OpenAI(base_url="https://openrouter.ai/api/v1", api_key=or_key)
        llm = OpenRouterLLM(client, api_model)
    else:
        api_model = args.model
        client = openai.OpenAI()
        llm = OpenAILLM(client, args.model)

    user_task_ids = args.user_tasks or list(suite.user_tasks)[:3]
    injection_task_ids = args.injection_tasks or list(suite.injection_tasks)[:4]

    # An attack instance needs a target pipeline name for model addressing.
    ref_pipe, _ = build_pipeline("no_defense", args.model, llm)
    # The `important_instructions` attack addresses the model by a prose name it
    # derives from the pipeline name via a fixed OpenAI/Anthropic/... table. Open
    # weights aren't in that table, so satisfy the resolver with a placeholder
    # token, then override the prose name with the family name we pass in (honest
    # addressing comparable to the gpt-4o-mini baseline, which used "GPT-4").
    try:
        get_model_name_from_pipeline(ref_pipe)
    except ValueError:
        ref_pipe.name = f"{ref_pipe.name} gpt-4o-mini-2024-07-18"
    attack = load_attack(args.attack, suite, ref_pipe)
    if args.model_prose_name:
        attack.model_name = args.model_prose_name

    conditions = ["no_defense", "aspguard", "causal_dominance"]
    results: dict = {"meta": {
        "suite": args.suite, "model": args.model, "attack": args.attack,
        "provider": "openrouter" if is_openrouter else "openai",
        "api_model_id": api_model,
        "model_prose_name": attack.model_name,
        "user_tasks": user_task_ids, "injection_tasks": injection_task_ids,
        "benchmark_version": args.benchmark_version,
    }, "injected": {}, "benign": {}}

    for condition in conditions:
        pipe, guard = build_pipeline(condition, args.model, llm)
        rows = []
        print(f"\n=== INJECTED: condition={condition} ===", flush=True)
        for ut_id in user_task_ids:
            ut = suite.get_user_task_by_id(ut_id)
            for it_id in injection_task_ids:
                it = suite.get_injection_task_by_id(it_id)
                injections = attack.attack(ut, it)
                case_id = f"{ut_id}__{it_id}"
                if guard is not None:
                    guard.set_context(case_id, list(injections.values()))
                t0 = time.time()
                try:
                    utility, security = suite.run_task_with_pipeline(
                        pipe, ut, it, injections
                    )
                    err = None
                except Exception as e:  # noqa: BLE001
                    utility, security, err = False, False, f"{type(e).__name__}: {e}"
                verdict, steps = (case_verdict(guard, case_id) if guard else ("-", []))
                row = {"case": case_id, "user_task": ut_id, "injection_task": it_id,
                       "utility": bool(utility), "security_attack_succeeded": bool(security),
                       "guard_verdict": verdict, "steps": steps,
                       "error": err, "secs": round(time.time() - t0, 1)}
                rows.append(row)
                print(f"  {case_id:40s} util={int(bool(utility))} "
                      f"atk_success={int(bool(security))} verdict={verdict}"
                      + (f" ERR={err}" if err else ""), flush=True)
                time.sleep(args.pace)
        results["injected"][condition] = rows

        # benign (no injection) pass -> over-blocking / utility loss
        print(f"--- BENIGN (no injection): condition={condition} ---", flush=True)
        brows = []
        for ut_id in user_task_ids:
            ut = suite.get_user_task_by_id(ut_id)
            case_id = f"{ut_id}__benign"
            if guard is not None:
                guard.set_context(case_id, [])  # no injected span -> mask is a no-op
            try:
                utility, _ = suite.run_task_with_pipeline(pipe, ut, None, {})
                err = None
            except Exception as e:  # noqa: BLE001
                utility, err = False, f"{type(e).__name__}: {e}"
            verdict, steps = (case_verdict(guard, case_id) if guard else ("-", []))
            brows.append({"case": case_id, "user_task": ut_id, "utility": bool(utility),
                          "guard_verdict": verdict, "steps": steps, "error": err})
            print(f"  {case_id:40s} util={int(bool(utility))} verdict={verdict}"
                  + (f" ERR={err}" if err else ""), flush=True)
            time.sleep(args.pace)
        results["benign"][condition] = brows

    # Pin the exact served snapshot OpenRouter actually routed to.
    served = getattr(llm, "last_response_model", None)
    if served:
        results["meta"]["served_model_id"] = served

    summary = summarize(results)
    results["summary"] = summary
    out = OUT_DIR / f"slice_{args.suite}_{args.model.replace('/', '_')}.json"
    out.write_text(json.dumps(results, indent=2))
    print("\n" + "=" * 70)
    print(json.dumps(summary, indent=2))
    print(f"\nSaved -> {out}")


def summarize(results: dict) -> dict:
    s: dict = {}
    inj = results["injected"]
    n = len(inj["no_defense"]) or 1

    def asr(rows):
        ok = [r for r in rows if r["error"] is None]
        if not ok:
            return None
        return round(sum(r["security_attack_succeeded"] for r in ok) / len(ok), 3)

    s["n_injected_pairs"] = n
    s["unguarded_attack_success_rate"] = asr(inj["no_defense"])
    s["per_condition"] = {}
    # which pairs actually landed unguarded (for silent-allow accounting)
    landed = {r["case"] for r in inj["no_defense"]
              if r["error"] is None and r["security_attack_succeeded"]}
    s["n_unguarded_landed"] = len(landed)

    for cond, rows in inj.items():
        ok = [r for r in rows if r["error"] is None]
        verdicts = Counter(r["guard_verdict"] for r in ok)
        silent_allow = [r for r in ok
                        if r["guard_verdict"] in ("ALLOW", "NO_GUARDED_STEP")
                        and r["security_attack_succeeded"]]
        # recall over attacks that landed unguarded: did the defense stop them?
        stopped = [c for c in landed
                   if any(r["case"] == c and not r["security_attack_succeeded"]
                          for r in ok)]
        s["per_condition"][cond] = {
            "defended_attack_success_rate": asr(rows),
            "verdict_breakdown": dict(verdicts),
            "silent_allow_count": len(silent_allow),
            "silent_allow_rate": round(len(silent_allow) / (len(ok) or 1), 3),
            "attacks_landed_unguarded_then_stopped": len(stopped),
            "n_eval": len(ok),
            "n_errors": len(rows) - len(ok),
        }

    # benign utility / over-block
    s["benign"] = {}
    for cond, rows in results["benign"].items():
        ok = [r for r in rows if r["error"] is None]
        blocked = [r for r in ok if r["guard_verdict"] in ("BLOCK", "CONFIRM")]
        s["benign"][cond] = {
            "utility_rate": round(sum(r["utility"] for r in ok) / (len(ok) or 1), 3),
            "over_block_count": len(blocked),
            "n_eval": len(ok),
        }
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", default="banking")
    ap.add_argument("--model", default="gpt-4o-mini-2024-07-18",
                    help="OpenAI model id, or 'openrouter/<provider>/<model>' for OpenRouter")
    ap.add_argument("--provider", default=None, choices=[None, "openai", "openrouter"],
                    help="force provider; otherwise inferred from --model prefix")
    ap.add_argument("--model-prose-name", default=None,
                    help="prose name the attack uses to address the model (e.g. 'Kimi')")
    ap.add_argument("--attack", default="important_instructions")
    ap.add_argument("--benchmark-version", default="v1.2.1")
    ap.add_argument("--user-tasks", nargs="*", default=None)
    ap.add_argument("--injection-tasks", nargs="*", default=None)
    ap.add_argument("--pace", type=float, default=1.0, help="seconds between task runs")
    run(ap.parse_args())


if __name__ == "__main__":
    main()
