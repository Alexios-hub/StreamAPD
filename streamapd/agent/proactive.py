"""Proactive monitoring path: readiness check, answer generation, and post-response review."""

from __future__ import annotations

from copy import copy, deepcopy
from dataclasses import replace
import json
import math
import time

from ..conversation import stamp
from .context import (
    FramePool,
    QuestionState,
    Segment,
    add_history,
    is_response,
    mark_incoming_frames,
    merge_evidence,
    merge_with_current,
    timeline_messages,
)
from .prompts import STEP_ANSWER_SUFFIX, PromptSet, format_choices
from .retrieval import image_answer_messages


def _format_answers(answers: list[dict], *, mark_latest: bool = False) -> str:
    lines = []
    for index, answer in enumerate(answers):
        prefix = "Most recent response: " if mark_latest and index == len(answers) - 1 else ""
        body = " ".join(answer["text"].splitlines())
        lines.append(f"{stamp(answer['time'])} {prefix}{body}")
    return "\n".join(lines)


def readiness_messages(
    state: QuestionState,
    prompts: PromptSet,
    *,
    has_earlier_video: bool,
    observation_time: float | None = None,
    earlier_timestamps=(),
    current_timestamps=(),
) -> list[dict]:
    content = []
    if has_earlier_video:
        content.extend([
            {"type": "text", "text": "============= Earlier Video =============\n\n"},
            {"type": "video"},
        ])
    content.extend([
        {"type": "text", "text": "\n\n============= Current Video =============\n\n"},
        {"type": "video"},
    ])
    answers = [a for a in state.answers if is_response(a["text"])]
    previous = ""
    if answers:
        title = "Previous responses to this request" if state.history else "Previous Answers"
        previous = f"\n\n============= {title} =============\n\n" + _format_answers(answers, mark_latest=True)

    stage = prompts.update_readiness if answers else prompts.initial_readiness
    earlier_note = "Earlier Video contains evidence kept before Current Video.\n" if has_earlier_video else ""
    text = (
        "\n\n============= User Question =============\n\n"
        + json.dumps(state.question, ensure_ascii=False)
        + previous
        + "\n\n============= Your Task =============\n\n"
        + stage.task + "\n"
        + earlier_note
        + "\n============= Your Decision =============\n\n"
        + format_choices(stage.choices)
    )
    content.append({"type": "text", "text": text})
    return add_history(
        [{"role": "user", "content": content}],
        state.history,
        question_id=state.question_id,
        observation_time=observation_time,
        question_time=state.question_time,
        clips=(("Earlier clips", earlier_timestamps), ("Current clip", current_timestamps)),
    )


def proactive_answer_messages(
    count: int,
    question: str,
    prompts: PromptSet,
    *,
    answers=(),
    history=(),
    question_id=None,
    question_time: float | None = None,
    timestamps=(),
    observation_time: float | None = None,
    frame_event_times: list[float] | None = None,
    step_updates: bool = False,
) -> list[dict]:
    prior = [a for a in answers if is_response(a["text"])]
    guidance = prompts.update_answer_guidance if prior else prompts.initial_answer_hint
    if prior and step_updates:
        guidance = guidance + STEP_ANSWER_SUFFIX
    if history or prior:
        if question_time is None or len(timestamps) != count:
            raise ValueError("Conversation answers require request and selected frame timestamps")
        return timeline_messages(
            list(timestamps),
            question,
            question_time,
            history=history,
            question_id=question_id,
            answers=prior,
            observation_time=observation_time,
            instruction=guidance,
            frame_event_times=frame_event_times,
            include_timestamps=bool(history),
        )
    messages = deepcopy(image_answer_messages(count, question, timestamps=timestamps))
    messages[0]["content"][-1]["text"] = "============= Question =============\n\n" + question
    messages[0]["content"].insert(-1, {"type": "text", "text": guidance + "\n\n"})
    return messages


def review_messages(
    question: str,
    prior: dict,
    candidate: str,
    observation_time: float,
    timestamps: list[float],
    prompts: PromptSet,
) -> list[dict]:
    stage = prompts.response_review
    text = (
        "============= Your Task =============\n\n"
        + stage.task
        + "\n\n============= User Request =============\n\n"
        + question
        + "\n\n============= Previous Response =============\n\n"
        + f"{stamp(prior['time'])} {prior['text']}"
        + "\n\n============= Proposed Response =============\n\n"
        + candidate
        + f"\n\nCurrent observation: {stamp(observation_time)}"
        + "\n\n============= Your Decision =============\n\n"
        + format_choices(stage.choices)
    )
    content = []
    for ts in timestamps:
        content.extend([{"type": "text", "text": f"{stamp(ts)} "}, {"type": "image"}])
    content.append({"type": "text", "text": text})
    return [{"role": "user", "content": content}]


async def check_readiness_and_answer(
    agent,
    current: Segment,
    state: QuestionState,
    answer_question: str,
    *,
    observation_time: float,
    frame_pool: FramePool | None = None,
) -> dict:
    started = time.perf_counter()
    evidence_fps = agent.task.evidence_fps

    has_prior_answer = any(is_response(a["text"]) for a in state.answers)
    previous_frame = (
        state.last_frame_time
        if state.last_frame_time is not None
        else max(state.answer_evidence.timestamps, default=-math.inf)
    )
    new_timestamps = [t for t in current.timestamps if t > previous_frame]
    streaming_updates = has_prior_answer and bool(new_timestamps)

    video = merge_with_current(state.evidence, current, max_frames=state.max_frames)
    earlier, latest = Segment(), Segment()
    current_set = set(current.timestamps)
    for frame, ts in zip(video.frames, video.timestamps):
        target = latest if ts in current_set else earlier
        target.frames.append(frame)
        target.timestamps.append(ts)
    clips = [earlier.frames, latest.frames] if earlier.frames else [latest.frames]

    input_answers = state.answers[-1:]
    latest_times = {a["time"] for a in input_answers}
    input_history = tuple(
        event for event in state.history
        if not (
            event["role"] == "assistant"
            and event.get("question_id") == state.question_id
            and event["time"] not in latest_times
        )
    )
    prompt_state = replace(state, answers=input_answers, history=input_history)
    messages = readiness_messages(
        prompt_state,
        agent.prompts,
        has_earlier_video=bool(earlier.frames),
        observation_time=observation_time,
        earlier_timestamps=earlier.timestamps,
        current_timestamps=latest.timestamps,
    )
    if streaming_updates:
        clip_times = [earlier.timestamps, latest.timestamps] if earlier.frames else [latest.timestamps]
        messages = mark_incoming_frames(messages, clip_times, new_timestamps)

    decision = await agent.choose_clips(clips, messages, ("no_change", "collect_evidence", "answer"))
    checked = time.perf_counter()
    action = decision["decision"]
    triggered = action == "answer"

    state.last_observed_time = observation_time
    state.last_frame_time = max(current.timestamps, default=previous_frame)
    if action != "no_change":
        state.evidence = merge_evidence(
            state.evidence, current, max_frames=state.max_frames, max_fps=evidence_fps
        )

    result = {
        "readiness": {
            "timestamps": list(video.timestamps),
            "earlier_timestamps": list(earlier.timestamps),
            "current_timestamps": list(latest.timestamps),
            "new_timestamps": new_timestamps,
            **decision,
        },
        "action": action,
        "triggered": triggered,
        "readiness_seconds": checked - started,
        "selected_timestamps": [],
        "answer_seconds": 0.0,
        "response": None,
    }

    if triggered:
        saved = merge_evidence(state.evidence, max_frames=state.max_frames, max_fps=evidence_fps)
        evidence = merge_with_current(saved, current, max_frames=state.max_frames)
        frame_event_times = None
        if frame_pool is not None:
            answer_pool = copy(frame_pool)
            own_times = set() if state.history else {a["time"] for a in state.answers}
            answer_pool.anchors = {
                t: f for t, f in frame_pool.anchors.items() if frame_pool.anchor_times[t] not in own_times
            }
            answer_pool.anchor_times = {
                t: et for t, et in frame_pool.anchor_times.items() if t in answer_pool.anchors
            }
            evidence, frame_event_times = answer_pool.answer_input(evidence)

        answer_msgs = proactive_answer_messages(
            len(evidence.frames),
            answer_question,
            agent.prompts,
            answers=input_answers,
            history=input_history,
            question_id=state.question_id,
            question_time=state.question_time,
            timestamps=evidence.timestamps,
            observation_time=observation_time,
            frame_event_times=frame_event_times,
            step_updates=(agent.task.mode == "step_updates"),
        )
        if streaming_updates:
            answer_msgs = mark_incoming_frames(answer_msgs, [evidence.timestamps], new_timestamps)

        result["selected_timestamps"] = list(evidence.timestamps)
        raw_response = await agent.generate_messages(evidence.frames, answer_msgs)
        accepted = is_response(raw_response)

        if accepted and input_answers:
            rev_msgs = review_messages(
                state.question, input_answers[-1], raw_response, observation_time, evidence.timestamps, agent.prompts
            )
            rev_started = time.perf_counter()
            review = await agent.choose_messages(evidence.frames, rev_msgs, ("remain_silent", "send"))
            result["response_review"] = {
                "timestamps": list(evidence.timestamps),
                "seconds": time.perf_counter() - rev_started,
                **review,
            }
            accepted = review["decision"] == "send"

        if accepted:
            result["response"] = raw_response
            state.answers.append({"time": observation_time, "text": raw_response})
            state.answer_evidence = merge_evidence(evidence, max_frames=state.max_frames, max_fps=evidence_fps)
            state.evidence = Segment()

        result["answer_seconds"] = time.perf_counter() - checked

    return result
