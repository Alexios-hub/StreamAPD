"""Command-line entry point for the nine streaming video benchmarks."""

import argparse
import asyncio
import importlib
import os


BENCHMARKS = {
    "ovo": "qa", "streamingbench": "qa", "sb-real": "qa", "sb-pro": "qa",
    "ovbench": "qa", "odvbench": "qa", "phostream": "phostream",
    "omnimmi": "omnimmi", "vispeak": "vispeak", "spot": "spot", "ipibench": "ipibench",
}


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("benchmark", choices=BENCHMARKS)
    p.add_argument("--data-root", required=True, help="Benchmark dataset directory")
    p.add_argument("--annotation-root", help="Separate annotation path, if stored outside --data-root")
    p.add_argument("--mode", choices=("apd", "agent"), default="apd",
                   help="Inference mode: StreamAPD (apd) or StreamAgent (agent)")
    p.add_argument("--checkpoint", default="checkpoints/StreamAPD-9B", help="Model or tokenizer directory")
    p.add_argument("--base-url", default="http://localhost:8000/v1")
    p.add_argument("--model", default="streamapd-9b", help="Served model name on the OpenAI-compatible endpoint")
    p.add_argument("--agent-preset", default="auto",
                   help="StreamAgent prompt preset (auto, default, qwen3.5-9b, qwen3-vl-4b, ...)")
    p.add_argument("--agent-prompts", help="Optional JSON file overriding StreamAgent prompt fields")
    p.add_argument("--api-key", default=os.getenv("STREAMAPD_API_KEY"))
    p.add_argument("--judge-base-url", default=os.getenv("JUDGE_BASE_URL"))
    p.add_argument("--judge-model", default=os.getenv("JUDGE_MODEL"))
    p.add_argument("--judge-api-key", default=os.getenv("JUDGE_API_KEY"))
    p.add_argument("--output", required=True, help="Output directory for predictions and summary")
    p.add_argument("--concurrency", type=int, default=4, help="Concurrent evaluation sessions per worker")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--limit", type=int, help="Evaluate only the first N cases in this shard")
    p.add_argument("--score-only", action="store_true", help="Score saved predictions without running inference")
    p.add_argument("--retry-errors", action="store_true", help="Retry previously failed cases")
    return p


def main():
    args = parser().parse_args()
    if args.concurrency < 1 or (args.limit is not None and args.limit < 1):
        raise SystemExit("concurrency and limit must be positive")
    if not 0 <= args.shard < args.num_shards:
        raise SystemExit("Require 0 <= shard < num_shards")
    module = importlib.import_module("streamapd.benchmarks." + BENCHMARKS[args.benchmark])
    asyncio.run(module.run(args))


if __name__ == "__main__":
    main()
