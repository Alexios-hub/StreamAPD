"""Endpoint-inclusive 1 FPS frame selection over IPIBench's integer-second PNGs."""

import bisect
import copy
from functools import lru_cache
import math
from pathlib import Path
from urllib.parse import unquote


@lru_cache(maxsize=4096)
def inventory(folder):
    paths = {}
    for path in Path(folder).iterdir():
        if path.suffix.lower() not in (".png", ".jpg", ".jpeg"):
            continue
        try:
            timestamp = float(path.stem)
        except ValueError:
            continue
        if timestamp not in paths or path.suffix.lower() == ".png":
            paths[timestamp] = path
    times = sorted(paths)
    return times, [paths[t] for t in times]


def select(folder, now):
    times, paths = inventory(str(folder))
    right = bisect.bisect_right(times, now)
    if not right:
        raise ValueError(f"No frame at or before {now}: {folder}")
    start = max(times[0], now - 15.0)
    count = min(16, max(1, math.floor(now - start) + 1))
    targets = [now] if count == 1 else [start + (now - start) * i / (count - 1) for i in range(count)]
    indices = sorted(set(max(0, bisect.bisect_right(times, target) - 1) for target in targets))
    assert indices[-1] == right - 1
    selected = [{"type": "image", "image": paths[i].as_uri()} for i in indices]
    return selected, [times[i] for i in indices]


def align(messages, questions):
    images = [
        p
        for m in messages
        if isinstance(m["content"], list)
        for p in m["content"]
        if p["type"] == "image"
    ]
    if not images:
        raise ValueError("No image identifies the IPIBench sample")
    old_times = [float(Path(unquote(p["image"].removeprefix("file://"))).stem) for p in images]
    user_text = "\n".join(
        m["content"]
        if isinstance(m["content"], str)
        else "\n".join(p["text"] for p in m["content"] if p["type"] == "text")
        for m in messages
        if m["role"] == "user"
    )
    visible = [q for q in questions if q["text"] in user_text]
    if not visible:
        raise ValueError("Missing visible question")
    now = max(max(old_times), max(float(q["t"]) for q in visible))
    folder = Path(unquote(images[-1]["image"].removeprefix("file://"))).parent
    selected, frame_times = select(folder, now)
    result = copy.deepcopy(messages)
    user_indices = [i for i, m in enumerate(result) if m["role"] == "user"]
    remaining = list(zip(frame_times, selected))
    previous_cutoff = -math.inf
    for index in user_indices:
        content = result[index]["content"]
        if isinstance(content, str):
            content = [{"type": "text", "text": content}]
        texts = "\n".join(p["text"] for p in content if p["type"] == "text")
        old = [
            float(Path(unquote(p["image"].removeprefix("file://"))).stem)
            for p in content
            if p["type"] == "image"
        ]
        cutoff = (
            now
            if index == user_indices[-1]
            else max([previous_cutoff] + old + [float(q["t"]) for q in visible if q["text"] in texts])
        )
        group = [(t, p) for t, p in remaining if t <= cutoff]
        remaining = [(t, p) for t, p in remaining if t > cutoff]
        rebuilt = []
        image_slots = [i for i, p in enumerate(content) if p["type"] == "image"]
        if image_slots:
            for position, part in enumerate(content):
                if part["type"] != "image":
                    rebuilt.append(part)
                    continue
                slot_time = float(Path(unquote(part["image"].removeprefix("file://"))).stem)
                due = group if position == image_slots[-1] else [(t, p) for t, p in group if t <= slot_time]
                rebuilt.extend(p for t, p in due)
                group = [(t, p) for t, p in group if (t, p) not in due]
        else:
            rebuilt = [p for t, p in group] + content
        result[index]["content"] = rebuilt
        previous_cutoff = cutoff
    assert not remaining
    return result, now
