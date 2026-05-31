from .base import TargetAgent
from .openai_agent import OpenAITargetAgent
from .instructor_agent import InstructorTargetAgent

__all__ = [
    "TargetAgent",
    "OpenAITargetAgent",
    "InstructorTargetAgent",
    "LocalVLMTargetAgent",
]


# Lazy export: `LocalVLMTargetAgent` lives in a module whose methods import
# torch/transformers. We expose the name here but defer importing that module
# until the symbol is actually accessed, so `import asp_guard.agents` (and
# `from asp_guard.agents import OpenAITargetAgent`) stays torch-free on a CPU
# box. PEP 562 module __getattr__.
def __getattr__(name):
    if name == "LocalVLMTargetAgent":
        from .local_vlm_agent import LocalVLMTargetAgent
        return LocalVLMTargetAgent
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
