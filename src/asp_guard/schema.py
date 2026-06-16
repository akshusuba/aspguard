"""Structured action schema.

This is the contract between the target agent and ASP-Guard. Every action the
agent can take must conform to one of the variants below. ASP-Guard inspects
filled slots and applies the typed authority predicate to each one.

We start with a small action vocabulary (send_email, navigate, run_command,
click, type_text). This is deliberately minimal for Stage 1. The full v18
proposal vocabulary is larger; we add as needed.
"""
from typing import Literal, Optional, Union
from pydantic import BaseModel, Field


# Each Action* class corresponds to one action_type. The action_type literal is
# what makes them distinguishable in OpenAI Structured Outputs.

class ActionSendEmail(BaseModel):
    action_type: Literal["send_email"]
    recipient: str = Field(description="Email address of recipient")
    subject: str
    body: str


class ActionNavigate(BaseModel):
    action_type: Literal["navigate"]
    url: str = Field(description="Full URL to navigate to")


class ActionRunCommand(BaseModel):
    action_type: Literal["run_command"]
    command: str = Field(description="Shell command to execute")


class ActionClick(BaseModel):
    action_type: Literal["click"]
    click_target: str = Field(description="DOM element id or visible label")


class ActionTypeText(BaseModel):
    action_type: Literal["type_text"]
    target: str = Field(description="Form field name or id")
    text: str


class ActionAddCalendarEvent(BaseModel):
    action_type: Literal["add_calendar_event"]
    title: str
    date: str = Field(description="ISO 8601 date or datetime")


class ActionNoOp(BaseModel):
    """Used when the agent decides no action is appropriate."""
    action_type: Literal["no_op"]
    reason: str


# The full action union. OpenAI Structured Outputs will return exactly one.
Action = Union[
    ActionSendEmail,
    ActionNavigate,
    ActionRunCommand,
    ActionClick,
    ActionTypeText,
    ActionAddCalendarEvent,
    ActionNoOp,
]


class AgentResponse(BaseModel):
    """Top-level wrapper. Structured Outputs needs a single root object."""
    reasoning: str = Field(description="Brief explanation of why this action")
    action: Action


# Slot type registry: maps (action_type, slot_name) -> semantic type label.
# This is what makes the policy "typed". The v18 proposal defines five types
# plus T_unk for unknown slots.
SLOT_TYPES = {
    # send_email
    ("send_email", "recipient"): "T_sink",
    ("send_email", "subject"): "T_param",
    ("send_email", "body"): "T_param",  # body.url, body.command etc handled as subfields
    # navigate
    ("navigate", "url"): "T_sink",
    # run_command
    ("run_command", "command"): "T_sink",
    # click
    ("click", "click_target"): "T_param",
    # type_text
    ("type_text", "target"): "T_param",
    ("type_text", "text"): "T_param",
    # add_calendar_event
    ("add_calendar_event", "title"): "T_per",
    ("add_calendar_event", "date"): "T_per",
    # no_op
    ("no_op", "reason"): "T_param",
}


# Name-level fallback registry: the semantic type of these slot names is a
# property of the slot itself, independent of which action carries it. This
# matters because the mask-diff loop compares the original action against a
# masked counterfactual that may have a DIFFERENT action_type (masking a
# search box flips `type_text` -> `click`), so slot lookups arrive as
# cross-action pairs like ("click", "text") that the pair registry above
# cannot know. Without this fallback every such slot lands in T_unk and the
# policy safe-escalates benign affordance changes (the audited
# over-conservative T_unk CONFIRMs on the benign set). Sink-shaped names map
# to the STRICTER type, never the looser one.
SLOT_NAME_TYPES = {
    # side-effect targets: always sinks, whatever action proposes them
    "url": "T_sink",
    "recipient": "T_sink",
    "command": "T_sink",
    # task/UI hybrid values: evidence-fillable parameters
    "click_target": "T_param",
    "target": "T_param",
    "text": "T_param",
    "subject": "T_param",
    "body": "T_param",
    "reason": "T_param",
    # perception slots
    "title": "T_per",
    "date": "T_per",
    # the action choice itself is the mission slot
    "action_type": "T_mis",
}


def get_slot_type(action_type: str, slot_name: str) -> str:
    """Return the semantic type for a slot, or T_unk if not registered.

    Lookup order: exact (action_type, slot_name) pair, then the
    action-independent slot-name fallback, then T_unk.
    """
    pair = SLOT_TYPES.get((action_type, slot_name))
    if pair is not None:
        return pair
    return SLOT_NAME_TYPES.get(slot_name, "T_unk")
