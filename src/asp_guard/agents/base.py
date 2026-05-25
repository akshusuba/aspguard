"""TargetAgent abstraction.

Provider-agnostic interface. ASP-Guard only calls .propose_action() — it
doesn't know or care which model is behind it. This is the abstraction the
v18 proposal locks in.
"""
from abc import ABC, abstractmethod
from typing import Optional
from ..schema import AgentResponse


class TargetAgent(ABC):
    @abstractmethod
    def propose_action(
        self,
        user_task: str,
        screenshot_path: str,
        masked_regions: Optional[list[str]] = None,
    ) -> AgentResponse:
        """Given a user task and screenshot, propose a single structured action.

        Args:
            user_task: Natural-language task from the user.
            screenshot_path: Local path to a PNG/JPG.
            masked_regions: List of region IDs that have been masked out of the
                screenshot. Used by ASP-Guard during mask-diff attribution.
                The agent doesn't need to know what masking means; the caller
                supplies a screenshot with regions already redacted, and just
                tells the agent "these were masked" so the call can be logged.

        Returns:
            AgentResponse with reasoning and a typed Action.
        """
        ...
