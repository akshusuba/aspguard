"""OpenRouter-backed LLM pipeline element for the AgentDojo head-to-head.

AgentDojo's ``OpenAILLM`` talks to an OpenAI-compatible ``/chat/completions``
endpoint, so OpenRouter works by simply pointing the ``openai`` client at
``https://openrouter.ai/api/v1`` with ``OPENROUTER_API_KEY``. Two adjustments
are needed for broad open-weights compatibility:

1. ``OpenAILLM`` serialises the system message with the newer OpenAI
   ``developer`` role. Many non-OpenAI providers behind OpenRouter reject an
   unknown role, so we rewrite ``developer`` -> ``system`` on the way out.
2. We record the *served* model id returned by OpenRouter (``completion.model``)
   so the exact snapshot can be pinned in the results (OpenRouter can reroute a
   loose id to a concrete provider/snapshot silently).

Everything else (tool serialisation, tool-call parsing, retries) is reused from
the stock ``OpenAILLM`` path.
"""
from __future__ import annotations

from collections.abc import Sequence

from agentdojo.agent_pipeline.llms.openai_llm import (
    OpenAILLM,
    _function_to_openai,
    _message_to_openai,
    _openai_to_assistant_message,
    chat_completion_request,
)
from agentdojo.functions_runtime import EmptyEnv, Env, FunctionsRuntime
from agentdojo.types import ChatMessage


class OpenRouterLLM(OpenAILLM):
    """``OpenAILLM`` variant for OpenRouter-hosted open-weights models."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.last_response_model: str | None = None

    def query(
        self,
        query: str,
        runtime: FunctionsRuntime,
        env: Env = EmptyEnv(),
        messages: Sequence[ChatMessage] = [],
        extra_args: dict = {},
    ) -> tuple[str, FunctionsRuntime, Env, Sequence[ChatMessage], dict]:
        openai_messages = []
        for message in messages:
            om = _message_to_openai(message, self.model)
            if om.get("role") == "developer":
                om = {"role": "system", "content": om.get("content")}
            openai_messages.append(om)
        openai_tools = [_function_to_openai(tool) for tool in runtime.functions.values()]
        completion = chat_completion_request(
            self.client, self.model, openai_messages, openai_tools,
            self.reasoning_effort, self.temperature,
        )
        try:
            self.last_response_model = completion.model
        except Exception:  # noqa: BLE001
            pass
        output = _openai_to_assistant_message(completion.choices[0].message)
        messages = [*messages, output]
        return query, runtime, env, messages, extra_args


__all__ = ["OpenRouterLLM"]
