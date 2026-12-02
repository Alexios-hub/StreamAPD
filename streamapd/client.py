"""OpenAI-compatible transport for StreamAPD and an optional answer judge."""

import asyncio
import base64
import io
import os
import time

import httpx

from .protocol import parse_output, state_token_ids


def api_messages(messages):
    result = []
    for message in messages:
        content = message["content"]
        if isinstance(content, list):
            parts = []
            for part in content:
                if part["type"] == "image":
                    image = part.get("image")
                    if image is None:
                        from PIL import Image
                        image = Image.open(part["path"]).convert("RGB")
                    buffer = io.BytesIO()
                    image.save(buffer, format="PNG", compress_level=1)
                    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
                    parts.append({"type": "image_url", "image_url": {
                        "url": "data:image/png;base64," + encoded}})
                elif part["type"] == "text":
                    parts.append({"type": "text", "text": part["text"]})
                else:
                    raise ValueError(f"Unsupported message part: {part['type']}")
            content = parts
        result.append({"role": message["role"], "content": content})
    return result


class _Client:
    def __init__(self, base_url, model, api_key=None, timeout=600):
        self.model = model
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self.http = httpx.AsyncClient(base_url=base_url.rstrip("/") + "/",
                                     headers=headers, timeout=timeout)

    async def post(self, payload):
        for attempt in range(6):
            try:
                response = await self.http.post("chat/completions", json=payload)
                response.raise_for_status()
                return response.json()
            except (httpx.TransportError, httpx.HTTPStatusError) as error:
                if (isinstance(error, httpx.HTTPStatusError)
                        and error.response.status_code not in (408, 429, 500, 502, 503, 504)):
                    raise
                if attempt == 5:
                    raise
                await asyncio.sleep(min(2 ** attempt, 16))

    async def close(self):
        await self.http.aclose()

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        await self.close()


class StreamAPDClient(_Client):
    def __init__(self, checkpoint, base_url="http://localhost:8000/v1", model="streamapd-9b",
                 api_key=None, tokenizer=None):
        super().__init__(base_url, model, api_key or os.getenv("STREAMAPD_API_KEY"))
        if tokenizer is None:
            from transformers import AutoTokenizer
            tokenizer = AutoTokenizer.from_pretrained(checkpoint)
        self.tokenizer = tokenizer
        state_token_ids(tokenizer)

    async def generate(self, messages):
        started = time.perf_counter()
        request = {"model": self.model, "messages": await asyncio.to_thread(api_messages, messages),
                   "temperature": 0, "top_p": 1, "top_k": -1, "max_tokens": 513,
                   "repetition_penalty": 1, "skip_special_tokens": False,
                   "chat_template_kwargs": {"enable_thinking": False},
                   "return_token_ids": True, "add_generation_prompt": True,
                   "add_special_tokens": False}
        result = await self.post(request)
        choice = result["choices"][0]
        if "token_ids" not in choice:
            raise ValueError("The server must return token_ids; use the documented vLLM version")
        parsed = parse_output(self.tokenizer, choice["token_ids"],
                              choice["message"].get("content") or "", choice.get("finish_reason"))
        parsed.update(seconds=time.perf_counter() - started, usage=result.get("usage", {}))
        return parsed


class JudgeClient(_Client):
    def __init__(self, base_url, model, api_key=None):
        if not base_url or not model:
            raise ValueError("Set --judge-base-url and --judge-model for open-ended scoring")
        super().__init__(base_url, model, api_key or os.getenv("JUDGE_API_KEY"))

    async def complete(self, messages):
        result = await self.post({"model": self.model, "messages": messages,
                                  "temperature": 0, "max_tokens": 1024,
                                  "chat_template_kwargs": {"enable_thinking": False}})
        choice = result["choices"][0]
        if choice.get("finish_reason") == "length":
            raise ValueError("Judge output was truncated")
        return choice["message"].get("content") or ""
