"""Immediate answering path: sufficiency check, historical retrieval, and answer generation."""

from __future__ import annotations

import asyncio
import time

from ..conversation import stamp
from .context import (
    FramePool,
    QuestionState,
    Segment,
    add_history,
    is_response,
    previous_events,
    timeline_messages,
)
from .prompts import PromptSet, format_choices


def split_context(pool: Segment, current: Segment, segment_frames: int = 4) -> tuple[Segment, list[Segment]]:
    """Partition frames strictly preceding ``current`` into fixed-size historical segments."""
    boundary = current.timestamps[0]
    pairs = [(frame, t) for frame, t in zip(pool.frames, pool.timestamps) if t < boundary]
    history = [
        Segment([f for f, _ in pairs[i : i + segment_frames]], [t for _, t in pairs[i : i + segment_frames]])
        for i in range(0, len(pairs), segment_frames)
    ]
    return current, history


def sufficiency_messages(
    question: str,
    prompts: PromptSet,
    *,
    history=(),
    question_id=None,
    question_time: float | None = None,
    observation_time: float | None = None,
    timestamps=(),
) -> list[dict]:
    has_history = bool(previous_events(history, question_id, observation_time))
    stage = prompts.sufficiency_with_history if has_history else prompts.sufficiency
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "video"},
                {
                    "type": "text",
                    "text": (
                        "\n\n============= User Question =============\n\n"
                        f"“{question}”"
                        "\n\n============= Your Task =============\n\n"
                        f"{stage.task}"
                        "\n\n============= Your Decision =============\n\n"
                        f"{format_choices(stage.choices)}"
                    ),
                },
            ],
        }
    ]
    return add_history(
        messages,
        history,
        question_id=question_id,
        question_time=question_time,
        observation_time=observation_time,
        clips=(("Current clip", timestamps),),
    )


def history_messages(
    segment: Segment,
    question: str,
    question_time: float,
    prompts: PromptSet,
    *,
    history=(),
    question_id=None,
    observation_time: float | None = None,
) -> list[dict]:
    start, end = segment.timestamps[0], segment.timestamps[-1]
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": f"{stamp(start)}-{stamp(end)} "},
                {"type": "video"},
                {
                    "type": "text",
                    "text": (
                        "\n\n============= User Question =============\n\n"
                        f"{stamp(question_time)} “{question}”"
                        "\n\n============= Your Task =============\n\n"
                        f"{prompts.history.task}"
                        "\n\n============= Your Decision =============\n\n"
                        f"{format_choices(prompts.history.choices)}"
                    ),
                },
            ],
        }
    ]
    return add_history(
        messages,
        history,
        question_id=question_id,
        question_time=question_time,
        observation_time=observation_time,
    )


def image_answer_messages(
    count: int,
    question: str,
    *,
    history=(),
    question_id=None,
    question_time: float | None = None,
    timestamps=(),
    observation_time: float | None = None,
    frame_event_times: list[float] | None = None,
    include_timestamps: bool = False,
) -> list[dict]:
    if history:
        if question_time is None or len(timestamps) != count:
            raise ValueError("Conversation answers require request and selected frame timestamps")
        return timeline_messages(
            list(timestamps),
            question,
            question_time,
            history=history,
            question_id=question_id,
            observation_time=observation_time,
            frame_event_times=frame_event_times,
        )
    if include_timestamps and len(timestamps) != count:
        raise ValueError("Timestamped answers require one timestamp per image")
    content = []
    for index in range(count):
        if include_timestamps:
            content.append({"type": "text", "text": f"{stamp(timestamps[index])} "})
        content.append({"type": "image"})
    content.append({"type": "text", "text": question})
    return [{"role": "user", "content": content}]


async def score_history(
    agent,
    history_segments: list[Segment],
    question: str,
    question_time: float,
    *,
    conversation=(),
    question_id=None,
    observation_time: float | None = None,
) -> list[dict]:
    async def score_one(index: int, segment: Segment) -> dict:
        messages = history_messages(
            segment,
            question,
            question_time,
            agent.prompts,
            history=conversation,
            question_id=question_id,
            observation_time=observation_time,
        )
        decision = await agent.choose_messages(
            segment.frames, messages, ("provides_evidence", "no_evidence")
        )
        return {
            "segment_index": index,
            "timestamps": list(segment.timestamps),
            **decision,
        }

    return list(await asyncio.gather(*(score_one(i, seg) for i, seg in enumerate(history_segments))))


def concatenate_clips(current: Segment, history_segments: list[Segment], selected_indices: list[int]) -> Segment:
    clips = sorted([history_segments[i] for i in selected_indices] + [current], key=lambda s: s.timestamps[0])
    return Segment(
        [frame for clip in clips for frame in clip.frames],
        [t for clip in clips for t in clip.timestamps],
    )


async def answer_immediately(
    agent,
    current: Segment,
    pool: Segment,
    state: QuestionState,
    answer_question: str,
    *,
    observation_time: float,
    frame_pool: FramePool | None = None,
    segment_frames: int = 4,
) -> dict:
    started = time.perf_counter()
    current, history_segments = split_context(pool, current, segment_frames)

    suff_msgs = sufficiency_messages(
        answer_question,
        agent.prompts,
        history=state.history,
        question_id=state.question_id,
        question_time=state.question_time,
        observation_time=observation_time,
        timestamps=current.timestamps,
    )
    suff = await agent.choose_messages(current.frames, suff_msgs, ("sufficient", "insufficient"))
    checked = time.perf_counter()

    needs_history = suff["decision"] == "insufficient"
    scores, selected = [], []
    if needs_history and history_segments:
        scores = await score_history(
            agent,
            history_segments,
            answer_question,
            state.question_time,
            conversation=state.history,
            question_id=state.question_id,
            observation_time=observation_time,
        )
        selected = [s["segment_index"] for s in scores if s["decision"] == "provides_evidence"]

    fallback_used = needs_history and not selected
    if fallback_used:
        limit = len(pool.frames) or state.max_frames
        video = Segment(pool.frames[-limit:], pool.timestamps[-limit:])
    else:
        video = concatenate_clips(current, history_segments if needs_history else [], selected)

    selected_at = time.perf_counter()
    frame_event_times = None
    if frame_pool is not None:
        video, frame_event_times = frame_pool.answer_input(video)

    answer_msgs = image_answer_messages(
        len(video.frames),
        answer_question,
        history=state.history,
        question_id=state.question_id,
        question_time=state.question_time,
        timestamps=video.timestamps,
        observation_time=observation_time,
        frame_event_times=frame_event_times,
    )
    raw_response = await agent.generate_messages(video.frames, answer_msgs)
    response = raw_response if is_response(raw_response) else None

    state.last_observed_time = observation_time
    state.last_frame_time = max(current.timestamps, default=state.last_frame_time)
    if response is not None:
        state.answers.append({"time": observation_time, "text": response})

    return {
        "sufficiency": {"timestamps": list(current.timestamps), **suff},
        "history_requested": needs_history,
        "history_fallback": fallback_used,
        "segments": scores,
        "selected_segments": selected,
        "selected_timestamps": list(video.timestamps),
        "response": response,
        "selection_seconds": selected_at - started,
        "answer_seconds": time.perf_counter() - selected_at,
    }
