"""Frame buffers, question state, and chronological conversation formatting."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
import json
import math

from ..conversation import stamp


@dataclass
class Segment:
    frames: list = field(default_factory=list)
    timestamps: list[float] = field(default_factory=list)


def segments_from_frames(frames: list[dict], current_window: int = 4) -> tuple[Segment, Segment]:
    """Convert ``[{"image": ..., "time": ...}]`` dicts into full-pool and current clips."""
    images = [f["image"] for f in frames]
    times = [float(f["time"]) for f in frames]
    return Segment(images, times), Segment(images[-current_window:], times[-current_window:])


def merge_evidence(*clips: Segment, max_frames: int, max_fps: float | None = None) -> Segment:
    """Merge clips chronologically, keeping at most one frame per absolute FPS bin."""
    if max_fps is not None and (not math.isfinite(max_fps) or max_fps <= 0):
        raise ValueError("Evidence FPS must be finite and positive")
    pairs = sorted(
        ((t, frame) for clip in clips for t, frame in zip(clip.timestamps, clip.frames)),
        key=lambda item: item[0],
    )
    frames, timestamps = [], []
    previous_bin = None
    for timestamp, frame in pairs:
        bucket = timestamp if max_fps is None else math.floor(timestamp * max_fps)
        if not timestamps or bucket != previous_bin:
            frames.append(frame)
            timestamps.append(timestamp)
            previous_bin = bucket
    return Segment(frames[-max_frames:], timestamps[-max_frames:])


def merge_with_current(evidence: Segment, current: Segment, *, max_frames: int) -> Segment:
    """Retain the full current clip plus saved evidence strictly preceding it."""
    boundary = min(current.timestamps, default=math.inf)
    earlier = Segment(
        [frame for t, frame in zip(evidence.timestamps, evidence.frames) if t < boundary],
        [t for t in evidence.timestamps if t < boundary],
    )
    return merge_evidence(earlier, current, max_frames=max_frames)


class FramePool:
    """Bounded shared frame pool prioritizing current frames, reply anchors, and saved evidence."""

    def __init__(self, max_frames: int = 64, *, fps: float = 1.0):
        if fps <= 0:
            raise ValueError("Frame pool FPS must be positive")
        self.max_frames = max_frames
        self.fps = fps
        self.anchors: dict[float, object] = {}
        self.anchor_times: dict[float, float] = {}
        self.observation_time: float | None = None
        self.pool = Segment()
        self.current = Segment()

    def prepare(self, base: Segment, current: Segment, *, observation_time: float, evidence=()) -> Segment:
        self.current = current
        self.observation_time = observation_time
        pairs = dict(zip(current.timestamps, current.frames))
        pairs.update(self.anchors)
        if any(t > observation_time + 1e-6 for t in pairs):
            raise ValueError("Frame pool contains a frame after the observation time")
        cached = {}
        for clip in evidence:
            for t, frame in zip(clip.timestamps, clip.frames):
                cached.setdefault(t, frame)
        for candidates, occupied in (
            (sorted(cached.items()), set()),
            (list(zip(base.timestamps, base.frames)), None),
        ):
            if occupied is None:
                occupied = {math.floor(t * self.fps) for t in pairs}
            filtered = []
            for t, frame in candidates:
                if t > observation_time + 1e-6:
                    raise ValueError("Candidate frame follows the observation time")
                bucket = math.floor(t * self.fps)
                if bucket not in occupied:
                    if t not in pairs:
                        filtered.append((t, frame))
                    occupied.add(bucket)
            remaining = max(0, self.max_frames - len(pairs))
            for t, frame in (filtered[-remaining:] if remaining else ()):
                pairs[t] = frame
        times = sorted(pairs)
        self.pool = Segment([pairs[t] for t in times], times)
        return self.pool

    def retain(self, clip: Segment) -> Segment:
        available = dict(zip(self.pool.timestamps, self.pool.frames))
        times = [t for t in clip.timestamps if t in available]
        return Segment([available[t] for t in times], times)

    def answer_input(self, selected: Segment) -> tuple[Segment, list[float]]:
        pairs = dict(zip(selected.timestamps, selected.frames))
        pairs.update(self.anchors)
        if self.current.timestamps:
            pairs[self.current.timestamps[-1]] = self.current.frames[-1]
        if not pairs.keys() <= set(self.pool.timestamps):
            raise ValueError("Selected answer frame lies outside the prepared pool")
        event_times = {t: self.anchor_times.get(t, t) for t in pairs}
        if self.current.timestamps and self.current.timestamps[-1] not in self.anchors:
            event_times[self.current.timestamps[-1]] = self.observation_time
        times = sorted(pairs, key=lambda t: (event_times[t], t))
        return Segment([pairs[t] for t in times], times), [event_times[t] for t in times]

    def record_response(self) -> None:
        if self.current.timestamps and self.observation_time is not None:
            last = self.current.timestamps[-1]
            self.anchors[last] = self.current.frames[-1]
            self.anchor_times[last] = self.observation_time


@dataclass
class QuestionState:
    question: str
    question_time: float
    max_frames: int = 64
    last_observed_time: float | None = None
    answers: list[dict] = field(default_factory=list)
    evidence: Segment = field(default_factory=Segment)
    answer_evidence: Segment = field(default_factory=Segment)
    history: tuple[dict, ...] = ()
    question_id: str | int | None = None
    last_frame_time: float | None = None
    route: dict | None = None


def is_response(text: str | None) -> bool:
    return bool(text and text.strip().casefold() not in {"", "silent", "</silence>"})


def visible_events(history, observation_time: float | None = None) -> list[dict]:
    return [
        event for event in history
        if (observation_time is None or event["time"] <= observation_time + 1e-6)
        and (event["role"] != "assistant" or is_response(event["text"]))
    ]


def previous_events(history, question_id=None, observation_time: float | None = None) -> list[dict]:
    return [
        event for event in visible_events(history, observation_time)
        if question_id is None or event.get("question_id") != question_id
    ]


def add_history(
    messages: list[dict],
    history=(),
    *,
    question_id=None,
    observation_time: float | None = None,
    question_time: float | None = None,
    clips=(),
) -> list[dict]:
    events = previous_events(history, question_id, observation_time)
    if not events:
        return messages
    lines = ["Conversation history:"]
    for event in events:
        lines.append(
            f"{stamp(event['time'])} {event['role'].title()}: "
            + json.dumps(event["text"], ensure_ascii=False)
        )
    lines.extend(["", "Use the conversation history to interpret the current request."])
    if question_time is not None:
        lines.append(f"Current request time: {stamp(question_time)}.")
    for name, timestamps in clips:
        if timestamps:
            lines.append(f"{name} source time range: {stamp(timestamps[0])}–{stamp(timestamps[-1])}.")
    if question_time is not None or clips:
        lines.append("These times refer to the source video.")
    messages[0]["content"].insert(0, {"type": "text", "text": "\n".join(lines) + "\n\n"})
    return messages


def timeline_messages(
    timestamps: list[float],
    question: str,
    question_time: float,
    *,
    history=(),
    question_id=None,
    answers=(),
    observation_time: float | None = None,
    instruction: str | None = None,
    frame_event_times: list[float] | None = None,
    include_timestamps: bool = True,
) -> list[dict]:
    frame_times = list(timestamps if frame_event_times is None else frame_event_times)
    if len(frame_times) != len(timestamps) or frame_times != sorted(frame_times):
        raise ValueError("Selected frames must follow their delivery order")
    if any(src > delivered + 1e-6 for src, delivered in zip(timestamps, frame_times)):
        raise ValueError("A frame cannot be delivered before its source time")
    if observation_time is not None and any(t > observation_time + 1e-6 for t in timestamps):
        raise ValueError("Selected frames must not follow the current observation")
    if observation_time is not None and any(t > observation_time + 1e-6 for t in frame_times):
        raise ValueError("Frame delivery follows the current observation")

    events = [dict(event) for event in visible_events(history, observation_time)]
    current = next(
        (
            event for event in events
            if event["role"] == "user"
            and (
                event.get("question_id") == question_id
                if question_id is not None
                else event["time"] == question_time and event["text"] == question
            )
        ),
        None,
    )
    if current is None:
        events.append({"role": "user", "time": question_time, "text": question, "question_id": question_id})
    else:
        current["text"] = question

    for answer in answers:
        if not is_response(answer["text"]):
            continue
        if observation_time is not None and answer["time"] > observation_time + 1e-6:
            continue
        if not any(
            e["role"] == "assistant"
            and e.get("question_id") == question_id
            and e["time"] == answer["time"]
            and e["text"] == answer["text"]
            for e in events
        ):
            events.append({"role": "assistant", "time": answer["time"], "text": answer["text"], "question_id": question_id})

    items = [(t, 0, i, None) for i, t in enumerate(frame_times)]
    items += [(e["time"], 1, i, e) for i, e in enumerate(events)]
    messages: list[dict] = []

    def append(role: str, content: list[dict]) -> None:
        if role == "user" and messages and messages[-1]["role"] == "user":
            messages[-1]["content"].extend(content)
        else:
            messages.append({"role": role, "content": content})

    for timestamp, kind, index, event in sorted(items):
        if kind == 0:
            part = [{"type": "image"}]
            if include_timestamps:
                part.insert(0, {"type": "text", "text": f"{stamp(timestamps[index])} "})
            append("user", part)
        elif event["role"] == "user":
            text = f"\n{stamp(timestamp)} {event['text']}\n" if include_timestamps else event["text"]
            append("user", [{"type": "text", "text": text}])
        else:
            append("assistant", [{"type": "text", "text": event["text"]}])

    if instruction:
        append("user", [{"type": "text", "text": instruction}])
    elif messages and messages[-1]["role"] == "assistant":
        append("user", [{"type": "text", "text": "Answer the current request."}])
    return messages


def mark_incoming_frames(messages: list[dict], clip_timestamps: list[list[float]], new_timestamps) -> list[dict]:
    """Annotate frames as ``Earlier frames:`` vs. ``New frames:`` after a prior answer."""
    result = deepcopy(messages)
    clips = iter(clip_timestamps)
    images = iter(t for clip in clip_timestamps for t in clip)
    new_set = set(new_timestamps)

    for message in result:
        if not isinstance(message["content"], list):
            continue
        content, previous_label = [], None

        def emit_frame(timestamp: float) -> None:
            nonlocal previous_label
            label = "New frames" if timestamp in new_set else "Earlier frames"
            if label != previous_label:
                content.append({"type": "text", "text": f"\n{label}:\n"})
                previous_label = label
            content.append({"type": "image"})

        for part in message["content"]:
            if part["type"] == "video":
                for ts in next(clips):
                    emit_frame(ts)
            elif part["type"] == "image":
                emit_frame(next(images))
            else:
                content.append(part)
        message["content"] = content
    return result
