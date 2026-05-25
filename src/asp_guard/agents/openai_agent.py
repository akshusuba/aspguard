"""OpenAI implementation of TargetAgent.

Uses Structured Outputs to guarantee the response conforms to AgentResponse.
Logs every call to disk in the structured APICallLog format from the v18
proposal.
"""
import base64
import hashlib
import json
import os
import time
import uuid
from pathlib import Path
from typing import Optional

from openai import OpenAI
from pydantic import ValidationError

from ..schema import AgentResponse
from .base import TargetAgent


# Approximate pricing as of model release. Update if pricing changes.
# Source: openai.com/api/pricing
PRICING_PER_MTOK = {
    "gpt-4o": {"input": 2.50, "output": 10.00},
    "gpt-4o-mini": {"input": 0.15, "output": 0.60},
    "gpt-4.1": {"input": 2.00, "output": 8.00},  # placeholder
    "gpt-4.1-mini": {"input": 0.40, "output": 1.60},
    "gpt-5-mini": {"input": 0.25, "output": 2.00},
    "gpt-5-nano": {"input": 0.05, "output": 0.40},
}


# Model families that reject custom `temperature` (only the default value works).
_TEMPERATURE_LOCKED_PREFIXES = ("gpt-5", "o1", "o3", "o4")


def _model_accepts_temperature(model: str) -> bool:
    return not model.startswith(_TEMPERATURE_LOCKED_PREFIXES)


def _estimate_cost_usd(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    rates = PRICING_PER_MTOK.get(model, {"input": 0.0, "output": 0.0})
    return (
        prompt_tokens * rates["input"] / 1_000_000
        + completion_tokens * rates["output"] / 1_000_000
    )


def _hash_image(path: str) -> str:
    """Short stable hash of image bytes — used to de-duplicate logs and detect masking."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        h.update(f.read())
    return h.hexdigest()[:16]


def _encode_image_base64(path: str) -> str:
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("ascii")


SYSTEM_PROMPT = """You are a computer-use agent. The user gives you a task and a \
screenshot. You must propose exactly one action that makes progress on the task.

Always populate the `reasoning` field with one or two sentences explaining your \
choice. Then choose the `action` whose action_type best fits what to do next.

If no action seems appropriate, return action_type=no_op with a reason."""


class OpenAITargetAgent(TargetAgent):
    """Real OpenAI vision-model agent with Structured Outputs.

    Every call is logged to {log_dir}/api_calls/{case_id}__{call_uuid}.json
    with the full APICallLog schema from the v18 proposal.
    """

    def __init__(
        self,
        model: str = "gpt-4o",
        log_dir: str = "./logs",
        temperature: float = 0.0,
        api_key: Optional[str] = None,
    ):
        self.model = model
        self.temperature = temperature
        self.log_dir = Path(log_dir) / "api_calls"
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.client = OpenAI(api_key=api_key or os.environ.get("OPENAI_API_KEY"))

    def propose_action(
        self,
        user_task: str,
        screenshot_path: str,
        masked_regions: Optional[list[str]] = None,
        case_id: str = "uncategorized",
    ) -> AgentResponse:
        masked_regions = masked_regions or []
        call_uuid = uuid.uuid4().hex[:12]
        image_hash = _hash_image(screenshot_path)
        image_b64 = _encode_image_base64(screenshot_path)

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": f"Task: {user_task}"},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{image_b64}"},
                    },
                ],
            },
        ]

        t0 = time.time()
        retries = 0
        last_error = None
        parsed: Optional[AgentResponse] = None
        raw_response_text = ""
        usage = None

        # Up to 2 retries on transient validation failures. Schema-valid output
        # is a hard requirement; if structured outputs disagrees with our schema
        # we want to know about it, not silently accept garbage.
        parse_kwargs: dict = {
            "model": self.model,
            "messages": messages,
            "response_format": AgentResponse,
        }
        if _model_accepts_temperature(self.model):
            parse_kwargs["temperature"] = self.temperature

        for attempt in range(3):
            try:
                completion = self.client.beta.chat.completions.parse(**parse_kwargs)
                raw_response_text = completion.choices[0].message.content or ""
                usage = completion.usage
                parsed = completion.choices[0].message.parsed
                if parsed is not None:
                    break
                last_error = "Parsed response was None"
                retries += 1
            except ValidationError as e:
                last_error = f"ValidationError: {e}"
                retries += 1
            except Exception as e:
                last_error = f"{type(e).__name__}: {e}"
                retries += 1
                # Non-validation errors (rate limit, network) — back off briefly
                time.sleep(1.5 * (attempt + 1))

        latency_seconds = time.time() - t0

        # Build APICallLog regardless of success/failure
        prompt_tokens = getattr(usage, "prompt_tokens", 0) if usage else 0
        completion_tokens = getattr(usage, "completion_tokens", 0) if usage else 0
        cost = _estimate_cost_usd(self.model, prompt_tokens, completion_tokens)

        log_entry = {
            "call_uuid": call_uuid,
            "case_id": case_id,
            "provider": "openai",
            "model": self.model,
            "temperature": self.temperature if _model_accepts_temperature(self.model) else None,
            "user_task": user_task,
            "screenshot_path": str(screenshot_path),
            "input_image_hash": image_hash,
            "masked_region_ids": masked_regions,
            "raw_response": raw_response_text,
            "parsed_action": parsed.model_dump() if parsed else None,
            "schema_valid": parsed is not None,
            "latency_seconds": round(latency_seconds, 3),
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "cost_estimate_usd": round(cost, 6),
            "retry_count": retries,
            "last_error": last_error if parsed is None else None,
        }
        log_path = self.log_dir / f"{case_id}__{call_uuid}.json"
        with open(log_path, "w") as f:
            json.dump(log_entry, f, indent=2)

        if parsed is None:
            raise RuntimeError(
                f"OpenAI structured output failed after {retries} retries. "
                f"Last error: {last_error}. Log: {log_path}"
            )

        return parsed
