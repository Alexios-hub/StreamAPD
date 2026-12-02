"""Shared output adapters and JSON utilities for SPOT-Bench and IPIBench."""

import json
from pathlib import Path
import tempfile


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as temporary:
        temporary.write(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
        name = temporary.name
    Path(name).replace(path)


def scoring_text(state, silence):
    """Map response decisions to the benchmark's text interface."""
    return state["answer"] if state["valid"] and state["decision"] == "Response" else silence


def ipi_scoring_text(state, official_messages, task):
    current = official_messages[-1]["content"]
    texts = (
        [current]
        if isinstance(current, str)
        else [part["text"] for part in current if part["type"] == "text"]
    )
    prompt = next((text for text in reversed(texts) if text.strip()), "")
    marker_only = task not in {
        "Proactive_Understanding",
        "Reactive_to_Proactive",
        "Reactive_under_Proactive",
        "Reactive_after_Proactive",
    }
    marker_only |= ("<attention>" in "\n".join(texts) and task != "Proactive_Understanding") or not texts
    valid = state["valid"] or (marker_only and state["errors"] == ["empty_response"])
    if not valid:
        return "<silence>" if "<attention>" in "\n".join(texts) or not texts else "__INVALID_STATE_OUTPUT__"
    if state["decision"] == "Silence":
        return "<silence>"
    if state["decision"] == "Response":
        body = state["answer"].strip()
        return "<attention>" + (" " + body if body else "") if not prompt or "<attention>" in prompt else body
    return state["raw_content"]
