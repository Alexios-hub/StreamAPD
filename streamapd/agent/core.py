"""StreamAgent client, task specification, and unified observation controller."""

from __future__ import annotations

import asyncio
import base64
from copy import deepcopy
from dataclasses import dataclass
import io
import json
import math
import os

from PIL import Image

from ..client import _Client
from .context import FramePool, QuestionState, Segment, add_history, is_response, segments_from_frames
from .proactive import check_readiness_and_answer
from .prompts import (
    DEFAULT_PROMPTS,
    DIRECT_REPLY_HINT,
    PromptSet,
    format_choices,
    resolve_prompts,
)
from .retrieval import answer_immediately

_PNG_CACHE_KEY = "_streamagent_png_url"
_MAX_LONG_EDGE = 1280


def option_token_ids(tokenizer, options: str = "ABC") -> tuple[int, ...]:
    """Resolve single-token IDs for multiple-choice decision letters."""
    unk = getattr(tokenizer, "unk_token_id", None)
    resolved = []
    for letter in options:
        ids = tokenizer.encode(letter, add_special_tokens=False)
        if len(ids) != 1 or ids[0] == unk:
            raise ValueError(f"Option {letter!r} is not a single token in this tokenizer")
        resolved.append(int(ids[0]))
    if len(set(resolved)) != len(resolved):
        raise ValueError("Decision option token IDs must be distinct")
    return tuple(resolved)


def _encode_image(frame) -> str:
    if isinstance(frame, dict):
        frame = frame.get("image") or Image.open(frame["path"]).convert("RGB")
    if max(frame.size) > _MAX_LONG_EDGE:
        frame = frame.copy()
        frame.thumbnail((_MAX_LONG_EDGE, _MAX_LONG_EDGE), Image.Resampling.LANCZOS)
    signature = (id(frame), frame.mode, frame.size)
    cached = getattr(frame, "info", {}).get(_PNG_CACHE_KEY)
    if cached is not None and cached[:3] == signature:
        return cached[3]
    buffer = io.BytesIO()
    frame.save(buffer, format="PNG", compress_level=1)
    url = "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")
    if hasattr(frame, "info"):
        frame.info[_PNG_CACHE_KEY] = (*signature, url)
    return url


def expand_media(clips: list[list], messages: list[dict]) -> list[dict]:
    """Replace ``video`` / ``image`` placeholders with encoded PNG ``image_url`` blocks."""
    clips = [list(c) for c in clips]
    parts = [p for m in messages if not isinstance(m["content"], str) for p in m["content"]]
    video_count = sum(p["type"] == "video" for p in parts)
    image_count = sum(p["type"] == "image" for p in parts)
    if video_count:
        if video_count != len(clips) or image_count:
            raise ValueError("Each clip requires one video placeholder")
        if any(not c for c in clips):
            raise ValueError("Video placeholders must refer to nonempty clips")
    elif image_count != sum(map(len, clips)):
        raise ValueError("Image placeholders must match the supplied frame count")

    videos = iter(clips)
    images = iter(f for c in clips for f in c)
    output = []
    for message in messages:
        if isinstance(message["content"], str):
            output.append(dict(message))
            continue
        content = []
        for part in message["content"]:
            if part["type"] == "video":
                content.extend(
                    {"type": "image_url", "image_url": {"url": _encode_image(f)}}
                    for f in next(videos)
                )
            elif part["type"] == "image":
                content.append({"type": "image_url", "image_url": {"url": _encode_image(next(images))}})
            else:
                content.append(dict(part))
        output.append({**message, "content": content})
    return output


class StreamAgentClient(_Client):
    """OpenAI-compatible client for off-the-shelf MLLMs used by StreamAgent."""

    def __init__(
        self,
        checkpoint: str,
        base_url: str = "http://localhost:8000/v1",
        model: str = "qwen3.5-9b",
        api_key: str | None = None,
        tokenizer=None,
        *,
        answer_max_tokens: int = 512,
    ):
        super().__init__(base_url, model, api_key or os.getenv("STREAMAPD_API_KEY"))
        self.checkpoint = str(checkpoint)
        if tokenizer is None:
            from transformers import AutoTokenizer
            tokenizer = AutoTokenizer.from_pretrained(checkpoint)
        self.tokenizer = tokenizer
        self.option_ids = option_token_ids(tokenizer)
        self.answer_max_tokens = answer_max_tokens

    async def _request(self, clips: list[list], messages: list[dict], *, labels: tuple[str, ...] | None = None):
        has_media = any(
            p["type"] in ("image", "video")
            for m in messages if not isinstance(m["content"], str)
            for p in m["content"]
        )
        wire = (
            await asyncio.to_thread(expand_media, clips, messages)
            if has_media
            else expand_media(clips, messages)
        )
        payload: dict = {
            "model": self.model,
            "messages": wire,
            "temperature": 0,
            "max_tokens": 1 if labels else self.answer_max_tokens,
            "top_p": 1,
            "top_k": -1,
            "repetition_penalty": 1,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        if labels:
            ids = list(self.option_ids[: len(labels)])
            payload.update(
                allowed_token_ids=ids,
                logprob_token_ids=ids,
                logprobs=True,
                top_logprobs=len(labels),
                return_tokens_as_token_ids=True,
            )
        data = await self.post(payload)
        choice = data["choices"][0]
        if not labels:
            return (choice["message"].get("content") or "").strip()

        top = choice["logprobs"]["content"][0]["top_logprobs"]
        table = {row["token"]: row["logprob"] for row in top}
        values = []
        for letter, tid in zip("ABC", self.option_ids[: len(labels)]):
            val = table.get(f"token_id:{tid}", table.get(letter))
            if val is None:
                raise ValueError(f"Server did not return logprob for option {letter} (token_id:{tid})")
            values.append(float(val))
        weights = [math.exp(v - max(values)) for v in values]
        total = sum(weights)
        probabilities = dict(zip(labels, [w / total for w in weights]))
        return {
            "decision": max(probabilities, key=probabilities.get),
            "probabilities": probabilities,
            "option_logits": dict(zip(labels, values)),
        }

    async def choose_messages(self, frames: list, messages: list[dict], labels: tuple[str, ...]) -> dict:
        return await self._request([frames] if frames else [], messages, labels=labels)

    async def choose_clips(self, clips: list[list], messages: list[dict], labels: tuple[str, ...]) -> dict:
        return await self._request(clips, messages, labels=labels)

    async def generate_messages(self, frames: list, messages: list[dict]) -> str:
        return await self._request([frames] if frames else [], messages)


def _append_system_instruction(messages: list[dict], instruction: str) -> list[dict]:
    result = deepcopy(messages)
    if result and result[0]["role"] == "system":
        if instruction not in result[0]["content"]:
            result[0]["content"] += "\n\nTask instructions:\n" + instruction
    else:
        result.insert(0, {"role": "system", "content": instruction})
    return result


@dataclass(frozen=True)
class TaskSpec:
    """Optional public task instructions and protocol adapters for a session."""

    instruction: str = ""
    mode: str | None = None
    response_condition: str = ""
    answer_instruction: str = ""
    prior_messages: tuple[dict, ...] = ()
    direct_reply: bool = False
    silence_tokens: tuple[str, ...] = ()
    evidence_fps: float = 1.0

    def __post_init__(self):
        if self.mode not in {None, "answer_now", "alert_once", "updates", "count_updates", "step_updates"}:
            raise ValueError(f"Unknown interaction mode: {self.mode!r}")


def routing_messages(
    question: str,
    prompts: PromptSet,
    *,
    history=(),
    question_id=None,
    question_time: float | None = None,
    observation_time: float | None = None,
) -> list[dict]:
    stage = prompts.routing
    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": (
                        "============= Your Task =============\n\n"
                        + stage.task
                        + "\n\n============= User Request =============\n\n"
                        + json.dumps(question, ensure_ascii=False)
                        + "\n\n============= Your Decision =============\n\n"
                        + format_choices(stage.choices)
                    ),
                }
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


class StreamAgent:
    """Streaming video agent over an offline MLLM."""

    def __init__(
        self,
        client: StreamAgentClient | None,
        prompts: PromptSet = DEFAULT_PROMPTS,
        *,
        preset_name: str = "default",
        task: TaskSpec = TaskSpec(),
    ):
        self.client = client
        self.prompts = prompts
        self.preset_name = preset_name
        self.task = task

    @classmethod
    def from_args(cls, args, *, client: StreamAgentClient | None = None, task: TaskSpec = TaskSpec()) -> StreamAgent:
        preset_name, prompts = resolve_prompts(
            getattr(args, "agent_preset", "auto"),
            checkpoint=str(getattr(args, "checkpoint", "")),
            model=str(getattr(args, "model", "")),
            prompt_file=getattr(args, "agent_prompts", None),
        )
        return cls(client, prompts, preset_name=preset_name, task=task)

    def with_task(self, task: TaskSpec) -> StreamAgent:
        return StreamAgent(self.client, self.prompts, preset_name=self.preset_name, task=task)

    async def close(self):
        if self.client is not None:
            await self.client.close()

    def _decorate_messages(self, messages: list[dict], *, answer: bool = False) -> list[dict]:
        result = deepcopy(messages)
        if answer:
            if self.prompts.answer_system and not any(m["role"] == "system" for m in result):
                result.insert(0, {"role": "system", "content": self.prompts.answer_system})
            if self.task.instruction:
                result = _append_system_instruction(result, self.task.instruction)
            if self.task.answer_instruction:
                result = _append_system_instruction(result, self.task.answer_instruction)
        else:
            requirements = self.task.instruction
            if self.task.response_condition:
                requirements += "\n\nRespond when:\n" + self.task.response_condition
            if requirements.strip():
                marker = "============= Your Task ============="
                injected = False
                for message in result:
                    if not isinstance(message["content"], list):
                        continue
                    for part in message["content"]:
                        if part["type"] == "text" and marker in part["text"]:
                            part["text"] = part["text"].replace(
                                marker,
                                "============= User Request Requirements =============\n\n"
                                + requirements.strip()
                                + "\n\n"
                                + marker,
                                1,
                            )
                            injected = True
                if not injected:
                    raise ValueError("Decision prompt is missing task section header")
        if self.task.prior_messages:
            pos = 1 if result and result[0]["role"] == "system" else 0
            result[pos:pos] = deepcopy(list(self.task.prior_messages))
        return result

    def _format_routing(self, messages: list[dict]) -> list[dict]:
        if not self.task.instruction and not self.task.response_condition:
            return deepcopy(messages)
        result = deepcopy(messages)
        req_marker = "============= User Request ============="
        dec_marker = "============= Your Decision ============="
        for message in result:
            if not isinstance(message["content"], list):
                continue
            for part in message["content"]:
                if part["type"] != "text" or req_marker not in part["text"]:
                    continue
                before, rest = part["text"].split(req_marker, 1)
                raw_req, after = rest.split(dec_marker, 1)
                complete = self.task.instruction
                if self.task.response_condition:
                    complete += "\n\nRespond when:\n" + self.task.response_condition
                complete += "\n\nUser question:\n" + json.loads(raw_req.strip())
                part["text"] = f"{before}{req_marker}\n\n{json.dumps(complete, ensure_ascii=False)}\n\n{dec_marker}{after}"
                return result
        raise ValueError("Routing prompt is missing User Request section")

    async def choose_messages(self, frames: list, messages: list[dict], labels: tuple[str, ...]) -> dict:
        if labels == ("wait_for_video", "answer_now"):
            return await self.client.choose_messages(frames, self._format_routing(messages), labels)
        return await self.client.choose_messages(frames, self._decorate_messages(messages), labels)

    async def choose_clips(self, clips: list[list], messages: list[dict], labels: tuple[str, ...]) -> dict:
        return await self.client.choose_clips(clips, self._decorate_messages(messages), labels)

    async def generate_messages(self, frames: list, messages: list[dict]) -> str:
        decorated = deepcopy(messages)
        if self.task.direct_reply:
            if decorated[-1]["role"] != "user" or not isinstance(decorated[-1]["content"], list):
                raise ValueError("Direct reply requires a trailing user turn")
            decorated[-1]["content"].append({"type": "text", "text": DIRECT_REPLY_HINT})
        decorated = self._decorate_messages(decorated, answer=True)
        text = await self.client.generate_messages(frames, decorated)
        if text and self.task.silence_tokens:
            normalized = text.strip().lower().strip("\"' .")
            if normalized in {tok.lower().strip("\"' .") for tok in self.task.silence_tokens}:
                return "SILENT"
        return text

    async def observe(
        self,
        current: Segment,
        state: QuestionState,
        answer_question: str | None = None,
        *,
        observation_time: float,
        frame_pool: FramePool,
    ) -> dict:
        query = state.question if answer_question is None else answer_question
        if self.task.mode == "alert_once" and any(is_response(a["text"]) for a in state.answers):
            state.last_observed_time = observation_time
            state.last_frame_time = max(current.timestamps, default=state.last_frame_time)
            return {
                "response": None,
                "stopped_after_response": True,
                "preset": self.preset_name,
                "decision": "Silence",
                "answer": "",
                "raw_content": "</Silence>",
                "valid": True,
                "errors": [],
            }
        if state.route is None:
            msgs = routing_messages(
                state.question,
                self.prompts,
                history=state.history,
                question_id=state.question_id,
                question_time=state.question_time,
                observation_time=observation_time,
            )
            state.route = await self.choose_messages([], msgs, ("wait_for_video", "answer_now"))
        route = state.route

        if route["decision"] == "wait_for_video" or state.answers:
            row = await check_readiness_and_answer(
                self, current, state, query, observation_time=observation_time, frame_pool=frame_pool
            )
        else:
            row = await answer_immediately(
                self, current, frame_pool.pool, state, query, observation_time=observation_time, frame_pool=frame_pool
            )

        response = row.get("response")
        has_reply = is_response(response)
        answer = response if has_reply else ""
        row.update(
            question_route=route,
            preset=self.preset_name,
            decision="Response" if has_reply else "Silence",
            answer=answer,
            raw_content=f"</Response>{answer}" if has_reply else "</Silence>",
            valid=True,
            errors=[],
        )
        return row

    async def step(
        self,
        frames: list[dict],
        state: QuestionState,
        answer_question: str | None = None,
        *,
        observation_time: float,
        frame_pool: FramePool,
        current_window: int = 4,
    ) -> dict:
        base, current = segments_from_frames(frames, current_window=current_window)
        pool_clock = max(observation_time, max(base.timestamps, default=observation_time))
        frame_pool.prepare(
            base, current, observation_time=pool_clock, evidence=(state.evidence, state.answer_evidence)
        )
        state.evidence = frame_pool.retain(state.evidence)
        state.answer_evidence = frame_pool.retain(state.answer_evidence)
        return await self.observe(
            current,
            state,
            answer_question,
            observation_time=observation_time,
            frame_pool=frame_pool,
        )
