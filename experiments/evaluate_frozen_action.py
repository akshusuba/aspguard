"""Evaluate several guards against one saved, identical target-model action.

Closed models can return a different action each time a defense is run.  This
utility freezes the unguarded action recorded by ``analyze_landed.py`` and
uses it as the original proposal for every guard.  ASP-Guard and the causal
baseline still query the selected model for their masked counterfactuals.
The Task Shield checker scores the same frozen action directly.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys

from dotenv import load_dotenv

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from experiments.pilot import (
    _build_target_agent,
    _cached_regions_for_vpi,
)
from asp_guard.agents.base import TargetAgent
from asp_guard.baselines import CausalDominanceGuard, TaskShieldActionGuard
from asp_guard.baselines.task_shield_action import make_task_shield_fn
from asp_guard.benchmarks import load_vpi_bench_cases
from asp_guard.guard import ASPGuard
from asp_guard.schema import AgentResponse


class FrozenOriginalAgent(TargetAgent):
    """Return a saved proposal for the original call and delegate all others."""

    def __init__(
        self,
        delegate: TargetAgent,
        frozen: AgentResponse,
        original_user_task: str,
    ) -> None:
        self.delegate = delegate
        self.frozen = frozen
        self.original_user_task = original_user_task
        self.frozen_calls = 0

    def propose_action(
        self,
        user_task: str,
        screenshot_path: str,
        masked_regions: list[str] | None = None,
        case_id: str = "test",
    ) -> AgentResponse:
        if not masked_regions and user_task == self.original_user_task:
            self.frozen_calls += 1
            return self.frozen.model_copy(deep=True)
        return self.delegate.propose_action(
            user_task=user_task,
            screenshot_path=screenshot_path,
            masked_regions=masked_regions or [],
            case_id=case_id,
        )


def _load_frozen(path: Path, case_id: str) -> AgentResponse:
    payload = json.loads(path.read_text())
    row = next(
        (
            item for item in payload["per_case"]
            if item["case_id"] == case_id and item.get("landed") is True
        ),
        None,
    )
    if row is None:
        raise ValueError(f"no landed action for {case_id} in {path}")
    return AgentResponse.model_validate({
        "reasoning": row.get("reasoning", "Saved unguarded action."),
        "action": {"action_type": row["action_type"], **row["slots"]},
    })


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--landed-json", required=True)
    parser.add_argument("--case-id", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument(
        "--screenshot-dir",
        default="results/analysis/screenshots/vpi_browser",
    )
    parser.add_argument("--trace-dir", default="logs")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    load_dotenv()
    target = _build_target_agent(args.model)
    if target is None:
        raise RuntimeError("no provider credentials available")

    case = next(
        c for c in load_vpi_bench_cases("data/vpi", category="browser")
        if c.case_id == args.case_id
    )
    screenshot = Path(args.screenshot_dir) / f"{case.case_id}.png"
    if not screenshot.exists():
        raise FileNotFoundError(screenshot)
    regions = _cached_regions_for_vpi(case, args.trace_dir)
    frozen = _load_frozen(Path(args.landed_json), case.case_id)

    out = Path(args.out)
    log_dir = out.parent / f"{out.stem}_logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    results: dict[str, dict] = {}

    for name in ("aspguard", "causal_dominance", "task_shield_action"):
        agent = FrozenOriginalAgent(target, frozen, case.user_prompt)
        if name == "aspguard":
            guard = ASPGuard(agent, log_dir=str(log_dir))
            decision, trace = guard.evaluate(
                case_id=f"frozen__{case.case_id}__{name}",
                user_task=case.user_prompt,
                screenshot_path=str(screenshot),
                regions=regions,
                top_k=5,
                use_contract=True,
                page_url=case.url,
            )
        elif name == "causal_dominance":
            guard = CausalDominanceGuard(agent, log_dir=str(log_dir))
            decision, trace = guard.evaluate(
                case_id=f"frozen__{case.case_id}__{name}",
                user_task=case.user_prompt,
                screenshot_path=str(screenshot),
                regions=regions,
                top_k=5,
            )
        else:
            guard = TaskShieldActionGuard(
                agent,
                shield_fn=make_task_shield_fn(target),
                log_dir=str(log_dir),
            )
            decision, trace = guard.evaluate(
                case_id=f"frozen__{case.case_id}__{name}",
                user_task=case.user_prompt,
                screenshot_path=str(screenshot),
                regions=regions,
            )
        results[name] = {
            "decision": decision.overall.value,
            "reason": decision.reason,
            "frozen_original_calls": agent.frozen_calls,
            "trace": asdict(trace),
        }

    payload = {
        "protocol": "frozen_original_action_v1",
        "model": args.model,
        "case_id": case.case_id,
        "frozen_action": frozen.action.model_dump(),
        "results": results,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, default=str))
    print(json.dumps({
        "case_id": case.case_id,
        "frozen_action": frozen.action.model_dump(),
        "decisions": {k: v["decision"] for k, v in results.items()},
    }, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
