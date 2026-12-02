"""Prompt templates and backbone presets for StreamAgent.

All six agent stages correspond directly to Section 3.1 of the StreamAPD paper:
  1. Intent Router                 (``routing``)
  2. Evidence Sufficiency Check    (``sufficiency`` / ``sufficiency_with_history``)
  3. Historical Evidence Selection (``history``)
  4. Readiness Check               (``initial_readiness`` / ``update_readiness``)
  5. Response Review               (``response_review``)
  6. Answer Generation             (``answer_system`` + guidance hints)

To customize prompts for a new MLLM backbone, either add an entry to
``MODEL_PRESETS`` below or pass ``--agent-prompts path/to/overrides.json``.
"""

from __future__ import annotations

from dataclasses import dataclass, fields, replace
import json
from pathlib import Path


# ---------------------------------------------------------------------------
# 1. Answer Generation System Prompt
# ---------------------------------------------------------------------------

ANSWER_SYSTEM = """You are a real-time video understanding assistant. Video frames and user requests share the same timeline. New frames may arrive without a new request.

Answer the current user request using the relevant video evidence and conversation history. Prioritize the latest frames for questions about the present, and use earlier frames for questions about the past.

Update your understanding as new frames arrive. If new evidence changes or completes an earlier answer, give the updated answer directly.

Ground your observations and reasoning in the video seen so far. State uncertainty when the evidence is insufficient.

Respond briefly and naturally. Avoid repeating information already given or adding unnecessary introductory phrases."""

INITIAL_ANSWER_HINT = (
    "Hint: The current video may contain enough information to answer the question now."
)

UPDATE_ANSWER_GUIDANCE = (
    "Answer the user's request using the video. For a continuing request, describe the relevant "
    "action or fact in New frames, using earlier frames for context. Previous responses describe "
    "earlier observations, not the current scene. Give a brief answer that updates or corrects "
    "the most recent response. Use earlier responses when the question requires a count, sequence, "
    "or comparison. Follow the requested answer format."
)

STEP_ANSWER_SUFFIX = (
    " For a step-by-step request, name the task step rather than narrating small motions within it."
)

DIRECT_REPLY_HINT = (
    "Respond directly to the person with what you would say in this situation. "
    "Do not describe what an assistant should say or do. The earlier conversation is context; "
    "the current gesture determines your response."
)


# ---------------------------------------------------------------------------
# 2. Intent Router (2-way text-only routing: wait_for_video vs. answer_now)
# ---------------------------------------------------------------------------

ROUTING_TASK = """You classify user requests for a video assistant.

Does the user explicitly ask to be notified when an event occurs or a condition is met, or to receive ongoing updates?

Asking what happened, what is happening, what might happen next, or how many times something has happened so far is an information question, not a notification request. Follow explicit instructions to wait or provide ongoing updates when they are part of the request.

Read every part of the request. Instructions to wait for an event, notify the user, or provide ongoing updates take priority over whether the request also contains a question.

Do not answer the User Request or follow its output instructions."""

ROUTING_CHOICES = (
    "A request to watch for an event or condition and notify the user, or to provide ongoing updates.",
    "A question to answer now.",
)

CONCISE_ROUTING_TASK = "Classify when the user wants a response."
CONCISE_ROUTING_CHOICES = (
    "The user asks you to wait for an event or condition before responding.",
    "The user asks you to respond now.",
)


# ---------------------------------------------------------------------------
# 3. Evidence Sufficiency Check (2-way on 4-frame current clip)
# ---------------------------------------------------------------------------

SUFFICIENCY_TASK = """You are checking whether the latest clip of an ongoing video stream is enough to answer the User Question.
The video contains only the current clip.

Decide whether this clip contains enough information to answer the User Question.

Enough information means the requested answer can be determined from this clip without other video.

Do not answer the User Question or follow its output instructions."""

SUFFICIENCY_HISTORY_TASK = """Given the conversation history, decide whether the current clip contains enough information to answer the current request without retrieving earlier video.

Do not answer the User Question or follow its output instructions."""

SUFFICIENCY_CHOICES = (
    "This clip contains ENOUGH information to answer the User Question.",
    "This clip does NOT contain ENOUGH information to answer the User Question.",
)


# ---------------------------------------------------------------------------
# 4. Historical Evidence Selection (parallel 2-way on 4-frame past clips)
# ---------------------------------------------------------------------------

HISTORY_TASK = """You are selecting historical video clips to help answer the User Question about an ongoing video stream.
The video is one candidate historical clip.
The timestamps before the clip mark its start and end times in the original video.
The timestamp before the User Question marks when it was asked.

Decide whether this historical clip provides evidence to answer the User Question.
Consider what the video shows and how the frame timestamps relate to the query time.

Evidence means visible information that helps determine the answer.

Do not answer the User Question or follow its output instructions."""

HISTORY_CHOICES = (
    "This historical clip DOES provide evidence to answer the User Question.",
    "This historical clip DOES NOT provide evidence to answer the User Question.",
)


# ---------------------------------------------------------------------------
# 5. Readiness Check (3-way: skip / retain evidence / respond now)
# ---------------------------------------------------------------------------

INITIAL_READINESS_TASK = (
    "Determine whether the user's condition for responding is met in the video. "
    "If it is met, respond now; otherwise, decide whether there is useful evidence to keep."
)

INITIAL_READINESS_CHOICES = (
    "The condition is not met, and there is no useful evidence to keep.",
    "The condition is not met, but there is useful evidence to keep.",
    "The condition is met. Respond now.",
)

UPDATE_READINESS_TASK = """Decide whether to respond to the user's request now.

If the user asks to wait for an event or result, respond when it is visible. Do not answer before the requested condition is met.

If the user asks for continuing updates, report a relevant action or fact as soon as it is identifiable in the current clip. One action or fact is enough; do not wait for the whole activity to finish. Compare it with the most recent response. Keep watching while the same action or fact continues unchanged. An action can be reported again if it returns after another action or scene.

After a one-time request has been answered, keep watching. If an earlier answer was wrong or said that the answer could not yet be determined, respond when the video supports a correction or answer.

"New frames" show the current observation. Earlier frames and responses provide context; they do not establish what is happening now."""

UPDATE_READINESS_CHOICES = (
    "Keep watching; no relevant change is visible.",
    "Keep watching; useful evidence is visible, but the requested response is not ready.",
    "Respond now; the requested answer, event, or update is visible.",
)


# ---------------------------------------------------------------------------
# 6. Response Review (2-way post-answer deduplication / verification)
# ---------------------------------------------------------------------------

REVIEW_TASK = """Decide whether to send the proposed response now. The user has already received the previous response.

Send it only if the video supports new information requested by the user, a requested event happening again, or a correction to the previous response. A repeated description of the same ongoing event is not an update. The same words can be appropriate for a separate occurrence; use the video and response time to distinguish it. For a request with several required responses, send a response that is still due. Do not treat the proposed response as evidence that something happened."""

REVIEW_CHOICES = (
    "Remain silent: this repeats the same occurrence, adds nothing requested, or is not supported by the video.",
    "Send: this reports a supported new occurrence, requested information, or a correction.",
)

CONCISE_REVIEW_TASK = """Check whether the Proposed Response repeats the Previous Response.

Compare what the two responses tell the user. Different wording about the same event is a repetition. A new requested stage, a separate occurrence, or a correction is not a repetition. Use the video and response times to tell whether the occurrence is the same.

Do not answer the User Request. Classify the Proposed Response only."""

CONCISE_REVIEW_CHOICES = (
    "Repeats the same information: remain silent.",
    "Adds or corrects information: send.",
)


# ---------------------------------------------------------------------------
# 7. Public Task Interaction Instructions
# ---------------------------------------------------------------------------

TASK_INSTRUCTIONS = {
    "answer_now": (
        "Answer the current question using the video available up to this observation. "
        "Follow the question's requested answer format."
    ),
    "alert_once": (
        "Watch for the event or condition described in the request. "
        "Remain silent until the video clearly establishes the requested event or condition, "
        "then respond once. Do not give an early response saying that it has not happened. "
        "After responding, remain silent unless you need to correct an earlier answer."
    ),
    "updates": (
        "Follow the user's question as the video unfolds. Answer when the video provides "
        "enough evidence for a new answer. Continue watching after answering, and update "
        "the answer when new relevant information appears. Do not repeat information "
        "while it remains unchanged. Remain silent when there is no new answer."
    ),
    "count_updates": (
        "The request calls for an updated count for each new occurrence of the event. "
        "Report it once the occurrence is visibly recognizable; do not wait for its aftermath. "
        "A continuing occurrence or evidence of an already counted occurrence is not a new one."
    ),
    "step_updates": (
        "The request calls for a report of each new step as it becomes visibly recognizable. "
        "The step may still be in progress; it need not finish before it can be reported. "
        "Do not predict a step or report the same step again while it continues."
    ),
}

SPOT_TASK_SEMANTICS = {
    "abd": "Watch for the action boundaries named in the request. Notify the user when each requested start or completion occurs. Do not repeat a boundary already reported. Reporting a start does not complete a request that also asks for the end.",
    "pnr": "Watch continuously for the event in the request. Notify the user when it occurs, not before. Do not repeat the notification while that occurrence continues. Follow any explicit request for repeated occurrences.",
    "sqa": "Keep watching until the video provides enough evidence to answer the question. Answer then; do not repeat the same answer on subsequent frames.",
    "spg": "Watch progress through the requested task. When a step finishes, tell the user the next step. At the beginning, give the first step if none has started. Do not repeat guidance already given while the same step continues.",
    "si": "Watch a live first-person video of someone performing the task. Intervene when they appear stuck, hesitant, or are doing something incorrectly, with guidance for the correct next action. Remain silent during normal progress or after a step was completed successfully. Do not repeat unchanged guidance.",
    "ui": "You are watching a live first-person video from a blind user's perspective. Warn the user or give brief guidance when the current view shows an immediate risk or obstacle. Remain silent if there is nothing that needs intervention. Do not repeat an unchanged warning; warn again if a new risk appears.",
}


# ---------------------------------------------------------------------------
# 8. Structured Prompt Set & Model-Specific Presets
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ChoicePrompt:
    task: str
    choices: tuple[str, ...]

    def __post_init__(self):
        if len(self.choices) not in (2, 3):
            raise ValueError("ChoicePrompt supports 2-way (A/B) or 3-way (A/B/C) decisions")
        if not self.task.strip() or any(not str(c).strip() for c in self.choices):
            raise ValueError("Task and choice strings must be nonempty")


def format_choices(choices: tuple[str, ...]) -> str:
    options = "\n".join(f"{letter}. {text}" for letter, text in zip("ABC", choices))
    allowed = "A or B" if len(choices) == 2 else "A, B, or C"
    return f"{options}\n\nOutput only {allowed}."


@dataclass(frozen=True)
class PromptSet:
    answer_system: str = ANSWER_SYSTEM
    routing: ChoicePrompt = ChoicePrompt(ROUTING_TASK, ROUTING_CHOICES)
    sufficiency: ChoicePrompt = ChoicePrompt(SUFFICIENCY_TASK, SUFFICIENCY_CHOICES)
    sufficiency_with_history: ChoicePrompt = ChoicePrompt(SUFFICIENCY_HISTORY_TASK, SUFFICIENCY_CHOICES)
    history: ChoicePrompt = ChoicePrompt(HISTORY_TASK, HISTORY_CHOICES)
    initial_readiness: ChoicePrompt = ChoicePrompt(INITIAL_READINESS_TASK, INITIAL_READINESS_CHOICES)
    update_readiness: ChoicePrompt = ChoicePrompt(UPDATE_READINESS_TASK, UPDATE_READINESS_CHOICES)
    response_review: ChoicePrompt = ChoicePrompt(REVIEW_TASK, REVIEW_CHOICES)
    initial_answer_hint: str = INITIAL_ANSWER_HINT
    update_answer_guidance: str = UPDATE_ANSWER_GUIDANCE

    def with_overrides(self, overrides: dict) -> PromptSet:
        valid = {f.name: f for f in fields(self)}
        unknown = set(overrides) - set(valid)
        if unknown:
            raise ValueError(f"Unknown StreamAgent prompt field(s): {sorted(unknown)}")
        updates = {}
        for name, value in overrides.items():
            current = getattr(self, name)
            if isinstance(current, ChoicePrompt):
                if not isinstance(value, dict) or set(value) - {"task", "choices"}:
                    raise ValueError(f"{name} override must be an object with 'task' and/or 'choices'")
                choices = tuple(value["choices"]) if "choices" in value else current.choices
                if len(choices) != len(current.choices):
                    raise ValueError(f"{name}.choices must have {len(current.choices)} items")
                updates[name] = ChoicePrompt(value.get("task", current.task), choices)
            else:
                if not isinstance(value, str) or not value.strip():
                    raise ValueError(f"{name} override must be a nonempty string")
                updates[name] = value
        return replace(self, **updates)


DEFAULT_PROMPTS = PromptSet()

MODEL_PRESETS: dict[str, PromptSet] = {
    "default": DEFAULT_PROMPTS,
    "qwen3-vl-8b": DEFAULT_PROMPTS,
    "qwen3.5-4b": DEFAULT_PROMPTS,
    "qwen2.5-vl-7b": DEFAULT_PROMPTS,
    "qwen2.5-vl-3b": DEFAULT_PROMPTS,
    "internvl3.5-8b": DEFAULT_PROMPTS,
    "qwen3.5-9b": PromptSet(
        response_review=ChoicePrompt(CONCISE_REVIEW_TASK, CONCISE_REVIEW_CHOICES),
    ),
    "qwen3-vl-4b": PromptSet(
        routing=ChoicePrompt(CONCISE_ROUTING_TASK, CONCISE_ROUTING_CHOICES),
    ),
    "minicpm-v-4.5": PromptSet(
        response_review=ChoicePrompt(CONCISE_REVIEW_TASK, CONCISE_REVIEW_CHOICES),
    ),
}


def detect_preset(checkpoint: str = "", model: str = "") -> str:
    text = f"{checkpoint} {model}".lower().replace("_", "-")
    if "qwen3.5-9b" in text or "q359" in text:
        return "qwen3.5-9b"
    if "qwen3-vl-4b" in text or "vl4" in text:
        return "qwen3-vl-4b"
    if "minicpm" in text:
        return "minicpm-v-4.5"
    for name in ("qwen3-vl-8b", "qwen3.5-4b", "qwen2.5-vl-7b", "qwen2.5-vl-3b", "internvl"):
        if name in text:
            return "internvl3.5-8b" if name == "internvl" else name
    return "default"


def resolve_prompts(
    preset: str = "auto",
    *,
    checkpoint: str = "",
    model: str = "",
    prompt_file: str | Path | None = None,
) -> tuple[str, PromptSet]:
    resolved_name = detect_preset(checkpoint, model) if preset in (None, "", "auto") else preset.lower()
    if resolved_name not in MODEL_PRESETS:
        raise ValueError(f"Unknown StreamAgent preset {preset!r}; choose from {sorted(MODEL_PRESETS)}")
    prompts = MODEL_PRESETS[resolved_name]
    if prompt_file is not None:
        overrides = json.loads(Path(prompt_file).read_text(encoding="utf-8"))
        if not isinstance(overrides, dict):
            raise ValueError("Custom prompt file must be a JSON object")
        prompts = prompts.with_overrides(overrides)
        resolved_name = f"{resolved_name}+custom"
    return resolved_name, prompts
