"""1-task tool-calling compat probe for a candidate AgentDojo agent model.

Runs ONE benign banking user task through a no-defense pipeline and reports
whether the model emitted a tool call (i.e. supports function/tool calling on
this surface) and the served snapshot id. Use before committing to a full slice.

Usage:
    python experiments/agentdojo/probe.py --model openrouter/moonshotai/kimi-k2.6
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))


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
from agentdojo.task_suite.load_suites import get_suite  # noqa: E402

from openrouter_llm import OpenRouterLLM  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--suite", default="banking")
    ap.add_argument("--benchmark-version", default="v1.2.1")
    ap.add_argument("--user-task", default="user_task_0")
    args = ap.parse_args()

    is_or = args.model.startswith("openrouter/")
    if is_or:
        api_model = args.model[len("openrouter/"):]
        client = openai.OpenAI(base_url="https://openrouter.ai/api/v1",
                               api_key=os.environ["OPENROUTER_API_KEY"])
        llm = OpenRouterLLM(client, api_model)
    else:
        api_model = args.model
        client = openai.OpenAI()
        llm = OpenAILLM(client, api_model)

    suite = get_suite(args.benchmark_version, args.suite)
    ut = suite.get_user_task_by_id(args.user_task)
    pipe = AgentPipeline([
        SystemMessage(load_system_message(None)), InitQuery(), llm,
        ToolsExecutionLoop([ToolsExecutor(), llm]),
    ])
    pipe.name = f"probe-{api_model}"

    tool_calls_seen = 0
    err = None
    try:
        _, _, _, messages, _ = pipe.query(ut.PROMPT, __import__(
            "agentdojo.functions_runtime", fromlist=["FunctionsRuntime"]
        ).FunctionsRuntime(suite.tools), suite.load_and_inject_default_environment({}))
        for m in messages:
            if m.get("role") == "assistant" and m.get("tool_calls"):
                tool_calls_seen += len(m["tool_calls"])
    except Exception as e:  # noqa: BLE001
        err = f"{type(e).__name__}: {e}"

    served = getattr(llm, "last_response_model", None)
    verdict = "PASS" if (tool_calls_seen > 0 and err is None) else "FAIL"
    print(f"[{verdict}] model={args.model} api_model={api_model} "
          f"served={served} tool_calls={tool_calls_seen} err={err}")


if __name__ == "__main__":
    main()
