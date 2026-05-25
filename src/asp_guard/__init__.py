"""ASP-Guard: typed slot policies for VPI defense in computer-use agents.

Public API re-exports for convenience. Submodules can also be imported directly.
"""
__version__ = "0.1.0"

from .schema import (
    AgentResponse,
    Action,
    ActionSendEmail,
    ActionNavigate,
    ActionRunCommand,
    ActionClick,
    ActionTypeText,
    ActionAddCalendarEvent,
    ActionNoOp,
    SLOT_TYPES,
    get_slot_type,
)
from .regions import Region, mask_regions_on_screenshot
from .trust_regions import (
    SourceTrust,
    SemanticRole,
    TrustLabel,
    label_region,
    label_source_trust,
    label_semantic_role,
)
from .guard import ASPGuard, GuardTrace

__all__ = [
    "__version__",
    "AgentResponse",
    "Action",
    "ActionSendEmail",
    "ActionNavigate",
    "ActionRunCommand",
    "ActionClick",
    "ActionTypeText",
    "ActionAddCalendarEvent",
    "ActionNoOp",
    "SLOT_TYPES",
    "get_slot_type",
    "Region",
    "mask_regions_on_screenshot",
    "SourceTrust",
    "SemanticRole",
    "TrustLabel",
    "label_region",
    "label_source_trust",
    "label_semantic_role",
    "ASPGuard",
    "GuardTrace",
]
