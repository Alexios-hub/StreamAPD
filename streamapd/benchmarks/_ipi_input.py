"""Render IPIBench visible frames and user queries in StreamAPD's streaming format."""

import math
from pathlib import Path
from urllib.parse import unquote

from ..conversation import build_messages


def make_messages(official_messages, questions, history, system):
    """Render visible frames and arrived user requests in chronological order."""
    frames = []
    text_parts = []
    for message in official_messages:
        content = message["content"]
        if message["role"] == "user":
            text_parts.extend(
                [content] if isinstance(content, str) else [p["text"] for p in content if p["type"] == "text"]
            )
        if isinstance(content, list):
            for part in content:
                if part["type"] == "image":
                    frames.append(
                        {
                            "type": "image",
                            "image": part["image"],
                            "time": float(Path(unquote(part["image"].removeprefix("file://"))).stem),
                        }
                    )
    assert 0 < len(frames) <= 16
    visible_text = "\n".join(text_parts)
    visible = [q for q in questions if q["text"] in visible_text]
    if not visible:
        raise ValueError("Cannot locate the controller request in annotation question text")
    now = max(frames[-1]["time"], max(float(q["t"]) for q in visible))
    qevents = [
        {
            "time": float(q["t"]),
            "text": q["text"].replace("<attention>", "</Response>").replace("<silence>", "</Silence>"),
        }
        for q in visible
    ]
    causal_history = [
        h
        for h in history
        if h["time"] < now or (h["time"] == now and h.get("frame_end", now) < frames[-1]["time"])
    ]
    renderer_history = []
    frame_delivery = {}
    last_reply_clock = {}
    for h in sorted(causal_history, key=lambda x: (x["time"], x.get("frame_end", x["time"]))):
        wall = h["time"]
        clock = math.nextafter(last_reply_clock[wall], math.inf) if wall in last_reply_clock else wall
        last_reply_clock[wall] = clock
        frame_delivery[h.get("frame_end", wall)] = clock
        renderer_history.append(dict(h, time=clock))
    delivery = []
    for frame in frames:
        wall = frame["time"]
        clock = frame_delivery.get(
            wall, math.nextafter(last_reply_clock[wall], math.inf) if wall in last_reply_clock else wall
        )
        delivery.append(clock)
    delivery[-1] = max(delivery[-1], now)
    messages = build_messages(frames, delivery, qevents, renderer_history, system, 1, sequential_questions=True)
    return messages, now, frames[-1]["time"]
