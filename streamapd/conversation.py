"""Chronological image, question, and response turns."""

SYSTEM_PROMPT = """You are a real-time video understanding assistant. Video frames and user requests arrive over time.

Follow the user's request using the video seen so far and the conversation history. Use the latest frames for questions about the present and earlier frames when relevant.

Answer ordinary questions when they are asked. If the user asks you to wait, respond when the requested condition is met. Follow the request when deciding whether to respond once or provide further updates, taking previous answers into account.

Begin each answer with </Response> and respond briefly and naturally. When no response is needed yet, output only </Silence>."""


def stamp(seconds):
    return f"<{seconds:.1f} seconds>"


def build_messages(frames, delivery_times, questions, history,
                   system_prompt=SYSTEM_PROMPT, group_size=1, sequential_questions=False):
    """Keep text history when images expire; insert Silence on unqueried image turns.

    ``time`` is the source-frame timestamp; ``delivery_times`` locates each frame
    in the interaction. Neither the question nor the answer history is clipped
    to the visual window. Questions and actual replies always close a turn.
    """
    if not frames or len(frames) != len(delivery_times):
        raise ValueError("Frames and delivery times must be nonempty and aligned")
    if group_size < 1:
        raise ValueError("group_size must be positive")
    now = delivery_times[-1]
    if any(q["time"] > now for q in questions) or any(h["time"] > now for h in history):
        raise ValueError("Future text events cannot enter the current input")
    events = {}

    def event(at):
        return events.setdefault(at, {"frames": [], "questions": []})

    for frame, at in zip(frames, delivery_times):
        event(at)["frames"].append(frame)
    for question in questions:
        event(question["time"])["questions"].append(question)
    for reply in history:
        event(reply["time"])["reply"] = reply["raw_content"]
        event(reply["time"]).setdefault("replies", []).append(reply["raw_content"])
    messages = [{"role": "system", "content": system_prompt}]

    def emit(at, row):
        if sequential_questions and len(row["questions"]) > 1:
            replies = row.get("replies", [])
            for i, question in enumerate(row["questions"]):
                part = dict(row, questions=[question], frames=row["frames"] if i == 0 else [])
                part.pop("reply", None)
                if i < len(replies):
                    part["reply"] = replies[i]
                emit(at, part)
            return
        content = []
        if row["frames"]:
            content.append({"type": "text", "text": stamp(row["frames"][-1]["time"]) + " "})
            content.extend({**frame, "type": "image"} for frame in row["frames"])
        for question in row["questions"]:
            content.append({"type": "text", "text":
                            f'\n{stamp(question["time"])} {question["text"]}\n'})
        if not content:
            content = [{"type": "text", "text": stamp(at) + " "}]
        if messages[-1]["role"] == "user":
            messages[-1]["content"].extend(content)
        else:
            messages.append({"role": "user", "content": content})
        if "reply" in row:
            messages.append({"role": "assistant", "content": row["reply"]})
        elif row["frames"] and at < now:
            messages.append({"role": "assistant", "content": "</Silence>"})

    pending = None
    for at, original in sorted(events.items()):
        row = {**original, "frames": list(original["frames"])}
        if pending is not None:
            previous_at, previous = pending
            if row["frames"] and len(previous["frames"]) + len(row["frames"]) <= group_size:
                row["frames"] = previous["frames"] + row["frames"]
            else:
                emit(previous_at, previous)
            pending = None
        if (not row["frames"] or len(row["frames"]) >= group_size
                or row["questions"] or "reply" in row or at == now):
            emit(at, row)
        else:
            pending = (at, row)
    if pending is not None:
        emit(*pending)
    return messages
