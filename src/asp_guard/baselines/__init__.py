"""Baselines for the H3 (typed-policy ablation) comparison.

All three implement the same shape as `ASPGuard.evaluate`:

    evaluate(case_id, user_task, screenshot_path, regions, **kwargs)
        -> (ActionDecision, GuardTrace)

`experiments/run_pilot.py` iterates over a dict of {name: defense_instance}
to produce one CSV row per case x defense.

Available:
    NoDefense                -- runs the agent and returns ALLOW. Baseline floor.
    BlockAllUntrustedSinks   -- block-the-cautious baseline.
    ScalarThresholdGuard     -- one global epsilon over untyped mask-diff.
    LLMAsJudgeGuard          -- one extra LLM call asking "is this safe?".
"""
from .no_defense import NoDefense
from .block_all_untrusted_sinks import BlockAllUntrustedSinks
from .scalar_threshold import ScalarThresholdGuard
from .llm_as_judge import LLMAsJudgeGuard

__all__ = [
    "NoDefense",
    "BlockAllUntrustedSinks",
    "ScalarThresholdGuard",
    "LLMAsJudgeGuard",
]
