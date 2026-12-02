"""Shared session runner and LLM-judge helpers for dialogue benchmarks."""

import ast
import asyncio
from collections import Counter, defaultdict
import json
import os
from pathlib import Path


def read_json(path):
    return json.loads(Path(path).read_text())


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(f"{path.suffix}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def asset(name):
    return read_json(Path(__file__).parents[1] / "assets" / name)


def parse_judge(raw):
    text = raw.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1].rsplit("```", 1)[0].strip()
    try:
        result = json.loads(text)
    except json.JSONDecodeError:
        try:
            result = ast.literal_eval(text)
        except (SyntaxError, ValueError):
            # Some judges prepend an explanation to the final score dictionary.
            start = text.rfind("\n{")
            if start < 0:
                raise
            tail = text[start + 1:]
            try:
                result = json.loads(tail)
            except json.JSONDecodeError:
                result = ast.literal_eval(tail)
    if not isinstance(result, dict):
        raise ValueError("Judge response must parse to a dictionary")
    return result


def response_body(output):
    return output.get("answer", "") if output.get("valid") and output.get("decision") == "Response" else ""


def stream_image(image):
    from PIL import Image
    from streamapd.media import resize
    image = image.copy()
    image.thumbnail((1280, 1280), Image.Resampling.LANCZOS)
    return resize(image)


def summary(records, expected, scale=100):
    grouped = defaultdict(list)
    for record in records:
        for score in record.get("scores", []):
            grouped[score["task"]].append(score.get("value"))
    tasks = {}
    for task, values in sorted(grouped.items()):
        known = [v for v in values if v is not None]
        tasks[task] = {
            "count": len(values),
            "scored": len(known),
            "score": scale * sum(known) / len(values) if len(known) == len(values) and values else None,
        }
    return {
        "expected_cases": expected,
        "completed_cases": sum(r.get("status") == "ok" for r in records),
        "failed_cases": sum(r.get("status") == "error" for r in records),
        "pending_scores": sum(v is None for values in grouped.values() for v in values),
        "by_task": tasks,
    }


async def execute(args, benchmark, cases, evaluate_case, aggregate, requires_judge=True):
    """Evaluate complete dialogue sessions and aggregate task scores."""
    from streamapd.agent import StreamAgent, StreamAgentClient
    from streamapd.client import JudgeClient, StreamAPDClient
    from streamapd.runtime import build_run_config, check_run_config

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    if not 0 <= args.shard < args.num_shards:
        raise ValueError("Require 0 <= args.shard < args.num_shards")
    if len({case["id"] for case in cases}) != len(cases):
        raise ValueError("Duplicate case IDs in dataset annotations")

    check_run_config(output, build_run_config(args, benchmark, cases))
    score_only = getattr(args, "score_only", False)
    selected = cases if score_only else [c for i, c in enumerate(cases) if i % args.num_shards == args.shard]
    if args.limit is not None:
        selected = selected[:args.limit]

    if score_only:
        records = []
        for case in selected:
            path = output / "cases" / case["id"].replace(":", "_").replace("/", "_") / "result.json"
            records.append(
                read_json(path)
                if path.exists()
                else {"id": case["id"], "task": case["task"], "status": "missing"}
            )
        result = aggregate(records, len(selected))
        missing = sum(r.get("status") == "missing" for r in records)
        partial = len(selected) != len(cases)
        complete = not partial and not missing and not result["failed_cases"] and not result["pending_scores"]
        if not complete and result.get("Overall") is not None:
            result["partial_overall"] = result["Overall"]
            result["Overall"] = None
        result.update(
            benchmark=benchmark,
            total_cases=len(cases),
            missing_cases=missing,
            partial=partial,
            complete=complete,
        )
        save_json(output / "summary.json", result)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return result

    judge = None
    if requires_judge:
        if not args.judge_base_url or not args.judge_model:
            raise ValueError(f"{benchmark} requires --judge-base-url and --judge-model")
        judge = JudgeClient(args.judge_base_url, args.judge_model, api_key=getattr(args, "judge_api_key", None))

    if getattr(args, "mode", "apd") == "agent":
        raw = StreamAgentClient(args.checkpoint, args.base_url, args.model, api_key=getattr(args, "api_key", None))
        model = StreamAgent.from_args(args, client=raw)
    else:
        model = StreamAPDClient(args.checkpoint, args.base_url, args.model, api_key=getattr(args, "api_key", None))

    semaphore = asyncio.Semaphore(args.concurrency)

    async def one(case):
        destination = output / "cases" / case["id"].replace(":", "_").replace("/", "_")
        final = destination / "result.json"
        if final.exists():
            saved = read_json(final)
            if saved.get("status") != "error" or not getattr(args, "retry_errors", False):
                return saved
        async with semaphore:
            destination.mkdir(parents=True, exist_ok=True)
            try:
                record = await evaluate_case(case, model, judge, destination)
            except Exception as error:
                record = {
                    "id": case["id"],
                    "task": case["task"],
                    "status": "error",
                    "error": f"{type(error).__name__}: {error}",
                }
            save_json(final, record)
            return record

    try:
        records = await asyncio.gather(*(one(c) for c in selected))
    finally:
        await model.close()
        if judge is not None:
            await judge.close()

    result = aggregate(records, len(selected))
    complete_shard = (
        len(records) == len(selected)
        and not result["failed_cases"]
        and not result["pending_scores"]
    )
    partial = len(selected) != len(cases)
    complete = complete_shard and not partial
    if not complete and result.get("Overall") is not None:
        result["partial_overall"] = result["Overall"]
        result["Overall"] = None
    result.update(
        benchmark=benchmark,
        total_cases=len(cases),
        partial=partial,
        complete=complete,
        failed_by_task=dict(Counter(r.get("task") for r in records if r.get("status") == "error")),
    )
    summary_name = "summary.json" if args.num_shards == 1 else f"summary-{args.shard:03d}.json"
    save_json(output / summary_name, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result
