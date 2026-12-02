"""SPOT task prompts and answer routing from the official Qwen wrapper.

Adapted from dibschat/SPOT-Bench, commit a88b9e86b6d1ddd238f7203ed6d50cbd258dd8fe.
Copyright (c) 2025 Dibyadip Chatterjee. MIT License; see licenses/SPOT-Bench.txt.
Only model loading and video decoding have been removed.
"""
import re
from typing import Any, Dict, List

class TaskPrompts:
    QUERY_ROUNDS = 4
    QUERY_TTL_SECONDS = 120.0
    TTL_TASKS = {"abd", "pnr", "sqa"}
    PNR_PROMPT = """
You are an online video reasoning system observing a live video stream.
You continuously observe a live video stream, but you must only use information *visible so far* — never guess the future.

At this moment, decide whether the described event in the question has already occurred in the video segment you have just seen.
Answer **for the last frame only**, giving strongest weight to the **latest frames** (≈ last 4s).

Be strict:
- If the event has *not yet happened by the last frame*, respond exactly with **"no"**.
- If the event *has just happened by the last frame* (clearly visible within the last few seconds), respond exactly with **"now"**.
- Do **not** explain or add context. No timestamps, no numbers, no extra words.
- When in doubt, choose "no".

Only output either:
- "no"
- "now"

Question: {question}
"""

    ABD_PROMPT = """
You are an online video reasoning system observing a live video stream.
You continuously observe a live video stream, but you must only use information *visible so far* — never guess the future.

At this moment, decide whether the described event in the question has already occurred in the video segment you have just seen.
Answer **for the last frame only**, giving strongest weight to the **latest frames** (≈ last 4s).

Definitions:
{definitions}

Be strict:
- If the event has *not yet happened by the last frame*, respond exactly with **"no"**.
{rules}
- Do **not** explain or add context. No timestamps, no numbers, no extra words.
- When in doubt, choose "no".

Only output exactly one of:
{outputs}

Question: {question}
"""

    SQA_PROMPT = """
You are an online video reasoning system observing a live video stream.
You continuously observe a live video stream, but you must only use information *visible so far* — never guess the future.

At this moment, decide whether the existing visual content, especially the most recent frames near the end of this segment,
provides enough information to confidently answer the question.
Answer **for the last frame only**, giving strongest weight to the **latest frames** (≈ last 4s).

Be strict:
- If there is not enough evidence yet in the last frame, respond exactly with **"no"**.
- If the evidence is visible and sufficient in the last frame, answer the question directly and concisely.
- Do **not** explain or add context. No timestamps, no numbers, no extra words.
- When in doubt, choose 'no'.

Only output either:
- 'no', or
- a single short answer to the question (≤ 12 words)

Question: {question}
"""

    SPG_PROMPT = """
You are an online visual assistant observing a live video feed of a person performing a known task.
You continuously observe a live video stream, but you must only use information *visible so far* — never guess the future.

The task and its steps, in order:
{question}

Decide, from these frames alone, whether a step has just been completed.

Rules:
- Use only the most recent frames (≈ last 4s), and answer for the last frame only.
- If these frames show one of the listed steps being completed, reply with the **next**
  step in the list, copied as written.
- If the video has only just begun and no step has started yet, reply with step 1.
- Otherwise reply exactly "no".
- Do not announce a step early: reply only at the moment its predecessor finishes.
- Reply with the step text itself, never its number, and add nothing else.

Reply with exactly one line: either "no", or one step copied from the list above.
"""

    SI_PROMPT = """
You are an online visual assistant observing a live egocentric video feed of a person performing a known task.
You continuously observe a live video stream, but you must only use information *visible so far* — never guess the future.

You know the task and its ordered actions:
{question}

Your goal is to decide whether you should **intervene now** to help the person proceed correctly.
Answer **for the last frame only**, giving strongest weight to the **latest frames** (≈ last 4s).

Guidelines:
- If the person is **progressing normally by the last frame** or **has just completed a step successfully**, respond exactly with **"no"**.
- If the person **appears stuck/hesitant/incorrect by the last frame**, respond with **one short instruction** that guides them to the correct next action.
- Keep the guidance concise and action-specific. No narration, no timestamps, no numbers, no extra words.
- When in doubt, choose 'no'.

Only output either:
- "no", or
- one short imperative instruction (≤ 20 words)
"""

    UI_PROMPT = """
You are an online visual assistant observing a live egocentric video feed from a blind user’s perspective.
You continuously observe a live video stream, but you must only use information *visible so far* — never guess the future.

Your goal is to decide whether you should **intervene now** with a short, helpful spoken warning or guidance.
Answer **for the last frame only**, giving strongest weight to the **latest frames** (≈ last 4s).

Guidelines:
- If **no immediate risk or obstacle is visible by the last frame**, respond exactly with **"no"**.
- If **a clear, time-sensitive risk is visible by the last frame**, respond with **one concise spoken warning**.
- Be factual and specific to what is visible. No explanations, no timestamps, no numbers, no extra words.
- When in doubt, choose "no".

Only output either:
- "no", or
- one short warning sentence (≤ 20 words)

Your response should sound like a real-time verbal cue.
"""

    _ABD_RESPOND_WORDS_RE = re.compile(
        r"\bRespond\b.*?\bwords?\s*:\s*(?P<words>.+?)\s*$", re.IGNORECASE
    )

    _ABD_START_WORD_RE = re.compile(r"^(?:start|begin|onset|commence)\w*$")

    @staticmethod
    def _strip_trailing_respond_sentence(question: str) -> str:
        text = " ".join(str(question or "").split()).strip()
        if not text:
            return ""
        return re.sub(r"([.!?])\s*Respond\b.*$", r"\1", text, flags=re.IGNORECASE).strip()

    @classmethod
    def _abd_labels(cls, raw_question: str) -> list[tuple[str, str]]:
        """`[(role, word)]` in query order; `word` is the literal label it names."""
        match = cls._ABD_RESPOND_WORDS_RE.search(raw_question)
        if not match:
            return [("start", "start"), ("end", "end")]

        labels: list[tuple[str, str]] = []
        for chunk in re.split(r"\s*(?:,|\band\b|\bor\b|/)\s*", match.group("words")):
            word = chunk.strip().strip(".,;:").lower()
            if not word or any(word == seen for _, seen in labels):
                continue
            role = "start" if cls._ABD_START_WORD_RE.match(word) else "end"
            labels.append((role, word))

        return labels or [("start", "start"), ("end", "end")]

    @classmethod
    def _abd_prompt(cls, raw_questions: List[str], question_text: str) -> str:
        """Concurrent turns can name different boundaries, so the shared blocks
        carry the union of their labels in the order first seen."""
        labels: list[tuple[str, str]] = []
        for raw in raw_questions:
            for role, word in cls._abd_labels(raw):
                if not any(word == seen for _, seen in labels):
                    labels.append((role, word))
        if not labels:
            labels = [("start", "start"), ("end", "end")]
        width = max(len(word) for _, word in labels)

        definition_text = {
            "start": "the first intentional motion that commits to the step (earliest unique onset).",
            "end": "the completion or achieved goal-state (state flip / stopping point / fully done).",
        }
        definitions = "\n".join(
            f'- "{word}"{" " * (width - len(word))} = {definition_text[role]}'
            for role, word in labels
        )

        rules = []
        for role, word in sorted(labels, key=lambda rw: rw[0] != "end"):
            if role == "end":
                rules.append(
                    f"- If **completion is visible by the last frame** (within the "
                    f'recency window), respond exactly with **"{word}"**.'
                )
            elif rules:
                rules.append(
                    f"- Otherwise, if **onset is visible by the last frame**, "
                    f'respond exactly with **"{word}"**.'
                )
            else:
                rules.append(
                    f"- If **onset is visible by the last frame**, "
                    f'respond exactly with **"{word}"**.'
                )
        if len(labels) > 1:
            order = " > ".join([word for _, word in labels][::-1] + ["no"])
            rules.append(f"- Tie-break at the last frame: **{order}**.")

        outputs = "\n".join(f'- "{word}"' for _, word in labels) + '\n- "no"'

        return cls.ABD_PROMPT.format(
            definitions=definitions,
            rules="\n".join(rules),
            outputs=outputs,
            question=question_text,
        )

    TAGGED_TASKS = {"abd", "sqa"}

    UNTAGGED_TASKS = {"si", "spg", "ui"}

    def _query_lines(self, task: str, active: List[Dict[str, Any]]) -> List[str]:
        lines = []
        for item in active:
            question = item["question"]
            if task in self.UNTAGGED_TASKS:
                lines.append(question)
            elif task in self.TAGGED_TASKS:
                lines.append(f"{item['turn_id']}: {question}")
            else:
                lines.append(question)
        return lines

    def _build_prompt(self, task: str, active: List[Dict[str, Any]]) -> str:
        task = (task or "").lower()
        if task == "ui":
            return self.UI_PROMPT

        raw = [item["question"] for item in active]
        if task == "abd":
            question_text = "\n".join(
                f"{item['turn_id']}: {self._strip_trailing_respond_sentence(item['question'])}"
                for item in active
            )
            return self._abd_prompt(raw, question_text)

        question_text = "\n".join(self._query_lines(task, active))
        if task == "sqa":
            return self.SQA_PROMPT.format(question=question_text)
        if task == "pnr":
            return self.PNR_PROMPT.format(
                question="\n".join(
                    self._strip_trailing_respond_sentence(q) for q in raw
                )
            )
        if task == "spg":
            return self.SPG_PROMPT.format(question=question_text)
        if task == "si":
            return self.SI_PROMPT.format(question=question_text)
        raise NotImplementedError(f"Unsupported task: {task}")

    _RESPONSE_TAG_RE = re.compile(r"^\s*(?P<tag>Q\d+)\s*[:.\)-]?\s*(?P<value>.*)$")

    def _split_responses(
        self, text: str, task: str, active: List[Dict[str, Any]]
    ) -> List[tuple[str, str]]:
        """Route a generation back to turn ids. A tagged task may answer several
        turns at once, one per line; unrecognised tags fall back to the latest."""
        fallback = active[-1]["turn_id"] if active else ""
        raw = str(text or "").strip()
        if not raw:
            return []

        if task not in self.TAGGED_TASKS or len(active) == 1:
            return [(fallback, raw)]

        known = {item["turn_id"].upper(): item["turn_id"] for item in active}
        out: List[tuple[str, str]] = []
        for line in raw.splitlines():
            line = line.strip()
            if not line:
                continue
            match = self._RESPONSE_TAG_RE.match(line)
            if match and match.group("tag").upper() in known:
                out.append((known[match.group("tag").upper()], match.group("value").strip()))
            else:
                out.append((fallback, line))
        return out or [(fallback, raw)]

    @staticmethod
    def _append_question_event(
        events: List[Dict[str, Any]], ask_time: float, question: str, turn_id: str
    ):
        events.append(
            {
                "time": float(round(ask_time, 3)),
                "type": "question",
                "value": question,
                "turn_id": turn_id,
            }
        )

    @classmethod
    def _append_response_event(
        cls,
        events: List[Dict[str, Any]],
        t: float,
        value: str,
        turn_id: str,
        latency_s: float | None = None,
    ):
        event = {
            "time": float(round(t, 3)),
            "type": "response",
            "value": value,
            "turn_id": turn_id,
        }
        if latency_s is not None and not cls._is_silent(value):
            event["latency"] = float(round(latency_s, 4))
        events.append(event)

    @staticmethod
    def _is_silent(text: str) -> bool:
        s = str(text).strip().lower()
        if not s or not any(ch.isalnum() for ch in s):
            return True
        return s in {"no", "none", "nothing", "no answer", "no response"}

def format_steps(task, actions):
    return "Task: " + task + "\nActions:\n" + "".join(f"{i+1}. {action}\n" for i, action in enumerate(actions))

def enrich_turns(task: str, entry: Dict[str, Any]) -> List[Dict[str, Any]]:
    """SI and SPG give the model the task and its ordered action list; UI is
    unsolicited, so it gets a standing monitoring instruction from t=0
    instead of a question.
    """
    turns = entry["turns"]

    if task == "si":
        context_q = format_steps(
            entry.get("scenario", ""), entry.get("actions", [])
        )
        return [dict(t, question=t.get("question", "") or context_q) for t in turns]

    if task == "spg":
        actions = entry.get("turns", [{}])[0].get("response", [])
        context_q = format_steps(entry.get("task", ""), actions)
        return [dict(t, question=t.get("question", "") or context_q) for t in turns]

    if task == "ui":
        ask_time = float(entry.get("ask_time", 0.0))
        return [
            {
                "question": "Monitor and warn about safety-critical events.", # placeholder
                "ask_time": ask_time,
                "response_time": [],
                "response": [],
                "concurrent": False,
                "referential": False,
            }
        ] + list(turns)

    return turns


def _ask_time(turn: dict) -> float:
    try:
        return float(turn.get("ask_time", 0.0))
    except (TypeError, ValueError):
        return 0.0


def _route_by_time(response_time: float, turns: list, asked_turn_idxs: set) -> int:
    """Attribute a response to the most recently asked turn that precedes it."""
    asked_prior = [
        idx
        for idx in asked_turn_idxs
        if 0 <= idx < len(turns) and _ask_time(turns[idx]) <= response_time
    ]
    if asked_prior:
        return max(asked_prior, key=lambda idx: _ask_time(turns[idx]))

    all_prior = [
        idx for idx, turn in enumerate(turns) if _ask_time(turn) <= response_time
    ]
    if all_prior:
        return max(all_prior, key=lambda idx: _ask_time(turns[idx]))

    return 0


def _route_question_event(event: dict, turns: list, claimed_turn_idxs: set) -> int:
    """Match a question event to its turn by text, then by ask-time proximity."""
    event_text = str(event.get("value", "")).strip().lower()
    event_time = float(event.get("time", 0.0))

    if event_text:
        for idx, turn in enumerate(turns):
            if idx in claimed_turn_idxs:
                continue
            turn_text = str(turn.get("question", "")).strip().lower()
            if turn_text and turn_text == event_text:
                return idx

    unclaimed = [idx for idx in range(len(turns)) if idx not in claimed_turn_idxs]
    if unclaimed:
        return min(unclaimed, key=lambda idx: abs(_ask_time(turns[idx]) - event_time))

    return _route_by_time(event_time, turns, asked_turn_idxs=set())


def _route_events_to_turns(events, turns: list, model: str) -> list:
    """Fold a video's flat event timeline into per-turn model predictions."""
    events_sorted = (
        sorted(events, key=lambda e: e.get("time", 0.0)) if isinstance(events, list) else []
    )

    predictions = [
        {"response_time": [], "response": [], "latency": []} for _ in turns
    ]
    turn_id_to_idx: dict[str, int] = {}
    asked_turn_idxs: set[int] = set()
    claimed_turn_idxs: set[int] = set()

    for event in events_sorted:
        event_type = event.get("type")
        event_turn_id = event.get("turn_id")
        event_turn_id = event_turn_id.strip() if isinstance(event_turn_id, str) else ""

        if event_type == "question":
            if event_turn_id and event_turn_id in turn_id_to_idx:
                turn_idx = turn_id_to_idx[event_turn_id]
            else:
                turn_idx = _route_question_event(event, turns, claimed_turn_idxs)
                if event_turn_id:
                    turn_id_to_idx[event_turn_id] = turn_idx
                    turn_id_to_idx[event_turn_id.upper()] = turn_idx

            asked_turn_idxs.add(turn_idx)
            claimed_turn_idxs.add(turn_idx)
            continue

        if event_type != "response" or "time" not in event:
            continue

        response_time = float(event["time"])
        turn_idx = None
        if event_turn_id:
            turn_idx = turn_id_to_idx.get(
                event_turn_id, turn_id_to_idx.get(event_turn_id.upper())
            )
        if turn_idx is None:
            turn_idx = _route_by_time(response_time, turns, asked_turn_idxs)

        predictions[turn_idx]["response_time"].append(response_time)
        predictions[turn_idx]["response"].append(str(event.get("value", "")))
        predictions[turn_idx]["latency"].append(event.get("latency"))

    for turn_idx, pred in enumerate(predictions):
        if pred["response_time"]:
            turns[turn_idx][model] = pred

    return turns
