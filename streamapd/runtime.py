"""Resumable evaluation runner and run configuration helpers."""

import asyncio
import hashlib
import json
import os
from pathlib import Path
import threading
import time

from .agent import StreamAgentClient, resolve_prompts
from .client import StreamAPDClient


def jsonable(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if hasattr(value, "item"):
        return value.item()
    return value


def dataset_digest(cases):
    payload = json.dumps(jsonable(cases), sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f"{path.suffix}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(jsonable(value), ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def case_path(output, case_id):
    digest = hashlib.sha256(str(case_id).encode()).hexdigest()[:24]
    return Path(output) / "cases" / f"{digest}.json"


def build_run_config(args, benchmark=None, cases=None):
    mode = getattr(args, "mode", "apd")
    config = {
        "benchmark": benchmark or getattr(args, "benchmark", "unknown"),
        "mode": mode,
        "checkpoint": str(args.checkpoint),
        "model": args.model,
        "judge_model": getattr(args, "judge_model", None),
    }
    if cases is not None:
        config["dataset_sha256"] = dataset_digest(cases)
    if mode == "agent":
        prompt_file = getattr(args, "agent_prompts", None)
        preset_name, _ = resolve_prompts(
            getattr(args, "agent_preset", "auto"),
            checkpoint=str(args.checkpoint),
            model=str(args.model),
            prompt_file=prompt_file,
        )
        config["agent_preset"] = preset_name
        if prompt_file:
            config["agent_prompts_sha256"] = hashlib.sha256(Path(prompt_file).read_bytes()).hexdigest()
    return config


def check_run_config(output, config):
    """Ensure all shards and resumed runs in ``output`` share the same configuration."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    path = output / "run_config.json"
    normalized = jsonable(config)
    if not path.exists():
        tmp = output / f".run_config.{os.getpid()}.{threading.get_ident()}.tmp"
        tmp.write_text(json.dumps(normalized, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
        try:
            os.link(tmp, path)
            return
        except FileExistsError:
            pass
        finally:
            tmp.unlink(missing_ok=True)
    saved = json.loads(path.read_text())
    if saved != normalized:
        raise ValueError(f"Output directory belongs to another configuration ({saved}); choose a new --output")


def create_client(args):
    if getattr(args, "mode", "apd") == "agent":
        return StreamAgentClient(args.checkpoint, args.base_url, args.model, getattr(args, "api_key", None))
    return StreamAPDClient(args.checkpoint, args.base_url, args.model, getattr(args, "api_key", None))


async def run_cases(args, cases, evaluate_case, summarize):
    cases = list(cases)
    ids = [str(c["id"]) for c in cases]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate case IDs in dataset annotations")

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    shard, num_shards = getattr(args, "shard", 0), getattr(args, "num_shards", 1)
    if not 0 <= shard < num_shards:
        raise ValueError("Require 0 <= shard < num_shards")

    score_only = getattr(args, "score_only", False)
    selected = cases if score_only else cases[shard::num_shards]
    limit = getattr(args, "limit", None)
    if limit is not None:
        selected = selected[:limit]

    check_run_config(output, build_run_config(args, getattr(args, "benchmark", "unknown"), cases))
    client = None if score_only else create_client(args)
    semaphore = asyncio.Semaphore(args.concurrency)
    results = []
    missing = []
    started = time.monotonic()

    async def consume(case):
        async with semaphore:
            path = case_path(output, case["id"])
            if score_only:
                if not path.exists():
                    missing.append(case["id"])
                    return
                row = json.loads(path.read_text())
            else:
                previous = json.loads(path.read_text()) if path.exists() else None
                if previous is not None and (not previous.get("error") or not getattr(args, "retry_errors", False)):
                    row = previous
                else:
                    try:
                        row = await evaluate_case(client, case, args)
                        row.setdefault("id", case["id"])
                        row.setdefault("task", case.get("task", case.get("benchmark")))
                    except Exception as error:
                        row = {
                            "id": case["id"],
                            "task": case.get("task", case.get("benchmark")),
                            "group": case.get("group", case.get("task")),
                            "status": "error",
                            "error": f"{type(error).__name__}: {error}",
                        }
                    save_json(path, row)
            results.append(row)
            if not score_only and (len(results) % 10 == 0 or len(results) == len(selected)):
                errors = sum(bool(r.get("error")) for r in results)
                print(f"{len(results)}/{len(selected)} cases, {errors} errors, {time.monotonic() - started:.0f}s", flush=True)

    try:
        await asyncio.gather(*(consume(c) for c in selected))
    finally:
        if client is not None:
            await client.close()

    summary = {
        "total_cases": len(cases),
        "selected_cases": len(selected),
        "completed": len(results),
        "failures": sum(bool(r.get("error")) for r in results),
        "partial": len(results) != len(cases),
        "missing_cases": missing,
        "scores": summarize(results),
    }
    summary_name = "summary.json" if num_shards == 1 or score_only else f"summary-{shard:03d}.json"
    save_json(output / summary_name, summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary
