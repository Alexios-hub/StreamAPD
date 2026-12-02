"""Run streaming video inference on a local video with StreamAPD or StreamAgent."""

import argparse
import asyncio
import json
import math

from .agent import FramePool, QuestionState, StreamAgent, StreamAgentClient
from .client import StreamAPDClient
from .conversation import build_messages
from .media import Video, cap_long_edge, resize


async def run(args):
    questions = [{"time": args.start, "text": args.question}]
    history = []
    with Video(args.video) as video:
        end = min(video.timestamps[-1], args.end if args.end is not None else video.timestamps[-1])
        first = args.start + args.interval if end >= args.start + args.interval else args.start
        steps = math.floor((end - first) / args.interval) + 1
        if args.mode == "agent":
            state = QuestionState(args.question, args.start)
            pool = FramePool(64)
            async with StreamAgentClient(args.checkpoint, args.base_url, args.model) as client:
                agent = StreamAgent.from_args(args, client=client)
                for tick in range(steps):
                    now = round(first + tick * args.interval, 3)
                    frames = await asyncio.to_thread(video.sample, max(0, now - 64), now, 1, 64)
                    for frame in frames:
                        frame["image"] = cap_long_edge(frame["image"])
                    result = await agent.step(frames, state, observation_time=now, frame_pool=pool)
                    print(json.dumps({"time": now, "decision": result["decision"],
                                      "answer": result["answer"]}, ensure_ascii=False), flush=True)
            return
        async with StreamAPDClient(args.checkpoint, args.base_url, args.model) as client:
            for tick in range(steps):
                now = round(first + tick * args.interval, 3)
                frames = await asyncio.to_thread(video.sample, max(0, now - 64), now, 1, 64)
                for frame in frames:
                    frame["image"] = resize(frame["image"])
                delivery = [f["time"] for f in frames]
                delivery[-1] = now
                messages = build_messages(frames, delivery, questions, history)
                result = await client.generate(messages)
                history.append({"time": now, "raw_content": result["raw_content"]})
                row = {"time": now, "decision": result["decision"], "answer": result["answer"]}
                if result["errors"]:
                    row["errors"] = result["errors"]
                print(json.dumps(row, ensure_ascii=False), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--video", required=True)
    p.add_argument("--question", required=True)
    p.add_argument("--mode", choices=("apd", "agent"), default="apd",
                   help="Run StreamAPD (apd) or StreamAgent (agent)")
    p.add_argument("--checkpoint", default="checkpoints/StreamAPD-9B")
    p.add_argument("--base-url", default="http://localhost:8000/v1")
    p.add_argument("--model", default="streamapd-9b")
    p.add_argument("--agent-preset", default="auto",
                   help="StreamAgent prompt preset (auto, default, qwen3.5-9b, qwen3-vl-4b, ...)")
    p.add_argument("--agent-prompts", help="Optional JSON file overriding StreamAgent prompt fields")
    p.add_argument("--start", type=float, default=0)
    p.add_argument("--end", type=float)
    p.add_argument("--interval", type=float, default=1)
    args = p.parse_args()
    if args.start < 0 or args.interval <= 0 or (args.end is not None and args.end < args.start):
        p.error("Use a nonnegative start, positive interval, and end >= start")
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
