"""StreamAgent: streaming video agent over offline MLLMs."""

from .context import FramePool, QuestionState, Segment, is_response, merge_evidence, segments_from_frames
from .core import StreamAgent, StreamAgentClient, TaskSpec, option_token_ids
from .prompts import (
    ANSWER_SYSTEM,
    ChoicePrompt,
    DEFAULT_PROMPTS,
    MODEL_PRESETS,
    PromptSet,
    SPOT_TASK_SEMANTICS,
    TASK_INSTRUCTIONS,
    detect_preset,
    resolve_prompts,
)

__all__ = [
    "ANSWER_SYSTEM",
    "ChoicePrompt",
    "DEFAULT_PROMPTS",
    "FramePool",
    "MODEL_PRESETS",
    "PromptSet",
    "QuestionState",
    "SPOT_TASK_SEMANTICS",
    "Segment",
    "StreamAgent",
    "StreamAgentClient",
    "TASK_INSTRUCTIONS",
    "TaskSpec",
    "detect_preset",
    "is_response",
    "merge_evidence",
    "option_token_ids",
    "resolve_prompts",
    "segments_from_frames",
]
