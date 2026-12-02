"""SPOT-Bench evaluation: six online tasks scored by Timeliness-F1@5."""

import ast
import asyncio
from collections import OrderedDict
import copy
import hashlib
import importlib
import importlib.util
import json
import math
from pathlib import Path
import re
import sys
import time
from types import SimpleNamespace

from ..agent import FramePool, QuestionState, StreamAgent, TaskSpec
from ..agent.prompts import SPOT_TASK_SEMANTICS
from ..client import JudgeClient
from ..conversation import SYSTEM_PROMPT, build_messages
from ..media import Video, resize
from ..runtime import build_run_config, check_run_config, create_client
from ._proactive import save_json, scoring_text
from ._spot_tasks import TaskPrompts, _route_events_to_turns, enrich_turns

VENDOR_ROOT = Path(__file__).resolve().parents[1] / "vendor" / "spot_bench"
TASKS = ("abd", "pnr", "sqa", "spg", "si", "ui")
FAMILIES = {
    "ABD": "detection",
    "PNR": "detection",
    "SQA": "interaction",
    "SPG": "interaction",
    "SI": "intervention",
    "UI": "intervention",
}
FORMAT = (
    '\nUse </Silence> when the task calls for no response ("no"). '
    "Otherwise begin with </Response>, followed by the answer in the requested format."
)


def request_events(task, entry):
    turns = sorted(enrich_turns(task, entry), key=lambda turn: float(turn.get("ask_time", 0) or 0))
    return [
        {
            "turn_id": f"Q{i + 1}",
            "ask_time": float(turn.get("ask_time", 0) or 0),
            "question": str(turn.get("question", "")),
        }
        for i, turn in enumerate(turns)
        if str(turn.get("question", "")).strip()
    ]


def advance_requests(pending, active, questions, events, helper, task, now):
    arrived = []
    while pending and pending[0]["ask_time"] <= now:
        question = pending.pop(0)
        active.append(question)
        active[:] = active[-helper.QUERY_ROUNDS :]
        arrived.append(question)
        helper._append_question_event(events, question["ask_time"], question["question"], question["turn_id"])
    expired = [q for q in active if task in helper.TTL_TASKS and now - q["ask_time"] >= helper.QUERY_TTL_SECONDS]
    active[:] = [q for q in active if q not in expired]
    for question in arrived:
        visible = [q for q in active if q["ask_time"] <= question["ask_time"]]
        requirements = helper._build_prompt(task, visible)
        questions.append(
            {
                "time": question["ask_time"],
                "text": f"{question['turn_id']}: {question['question']}\nCurrent task requirements and active requests:\n{requirements}{FORMAT}",
            }
        )
    if expired and active:
        questions.append(
            {
                "time": now,
                "text": "Request status update: "
                + ", ".join(q["turn_id"] for q in expired)
                + " expired. Active request IDs: "
                + ", ".join(q["turn_id"] for q in active)
                + ".",
            }
        )
    return arrived, expired


def load_official_scorer(repo):
    path = Path(repo) / "evals" / "__init__.py"
    if not path.is_file():
        raise FileNotFoundError(f"Expected SPOT-Bench checkout: {path}")
    name = "_streamapd_spot_evals"
    spec = importlib.util.spec_from_file_location(name, path, submodule_search_locations=[str(path.parent)])
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return importlib.import_module(name + ".scorer"), importlib.import_module(name + ".judge")


def prepare_frames(video, now, cache):
    frames = video.sample(max(0, now - 32), now, 2, 64)
    for frame in frames:
        key = frame["pts"]
        if key not in cache:
            cache[key] = resize(frame["image"], mode="standard")
        cache.move_to_end(key)
        frame.update(image=cache[key], type="image")
    while len(cache) > 192:
        cache.popitem(last=False)
    return frames


async def run(args):
    data_root, output = Path(args.data_root), Path(args.output)
    annotation_root = Path(getattr(args, "annotation_root", None) or data_root)
    output.mkdir(parents=True, exist_ok=True)
    score_only = getattr(args, "score_only", False)
    if not 0 <= args.shard < args.num_shards:
        raise ValueError("Require 0 <= shard < num_shards.")

    annotations = {task: json.loads((annotation_root / f"{task}.json").read_text()) for task in TASKS}
    all_cases = [(task, video_id, entry) for task in TASKS for video_id, entry in annotations[task].items()]
    check_run_config(output, build_run_config(args, "spot", all_cases))
    metadata = output if args.num_shards == 1 or score_only else output / "shards" / f"shard{args.shard:03d}"
    metadata.mkdir(parents=True, exist_ok=True)
    cases = list(all_cases)
    total = len(all_cases)
    if not score_only:
        cases = cases[args.shard :: args.num_shards]
        if args.limit is not None:
            cases = cases[: args.limit]
    if any(task not in ("abd", "pnr") for task, _, _ in cases) and not args.judge_base_url:
        raise ValueError("SPOT open-ended tasks require --judge-base-url and --judge-model.")
    if not (VENDOR_ROOT / "evals/scorer.py").is_file():
        raise FileNotFoundError(f"Missing bundled SPOT-Bench scorer: {VENDOR_ROOT}/evals/scorer.py")

    client = None if score_only else create_client(args)
    agent_mode = getattr(args, "mode", "apd") == "agent"
    base_agent = StreamAgent.from_args(args, client=client) if agent_mode and client is not None else None
    semaphore = asyncio.Semaphore(args.concurrency)

    async def evaluate(case):
        task, video_id, entry = case
        stem = Path(video_id).stem
        destination = output / "results" / task / (stem + ".json")
        if destination.exists():
            return
        async with semaphore:
            video = await asyncio.to_thread(Video, data_root / "videos" / (stem + ".mp4"))
            helper = TaskPrompts()
            pending = request_events(task, entry)
            active, questions, history, events, predictions = [], [], [], [], []
            resize_cache = OrderedDict()
            format_invalid = 0

            try:
                if agent_mode:
                    states, pools, agents = {}, {}, {}
                    for tick in range(1, math.ceil(video.duration) + 1):
                        now = min(video.duration, float(tick))
                        arrived, expired = advance_requests(pending, active, questions, events, helper, task, now)
                        for q in arrived:
                            qid = q["turn_id"]
                            states[qid] = QuestionState(q["question"], q["ask_time"], max_frames=64, question_id=qid)
                            pools[qid] = FramePool(64, fps=2.0)
                            agents[qid] = base_agent.with_task(
                                TaskSpec(
                                    instruction=SPOT_TASK_SEMANTICS[task],
                                    answer_instruction=helper._build_prompt(task, [q]),
                                    silence_tokens=("no",),
                                    evidence_fps=2.0,
                                )
                            )
                        for q in expired:
                            states.pop(q["turn_id"], None)
                            pools.pop(q["turn_id"], None)
                            agents.pop(q["turn_id"], None)
                        if not active:
                            continue
                        frames = await asyncio.to_thread(prepare_frames, video, now, resize_cache)

                        async def eval_turn(q):
                            qid = q["turn_id"]
                            t0 = time.perf_counter()
                            out = await agents[qid].step(frames, states[qid], observation_time=now, frame_pool=pools[qid])
                            return q, out, time.perf_counter() - t0

                        turn_rows = await asyncio.gather(*(eval_turn(q) for q in active))
                        for q, out, elapsed in turn_rows:
                            val = out["answer"] if out["decision"] == "Response" and out["answer"] else "no"
                            for routed_id, text in helper._split_responses(val, task, [q]):
                                helper._append_response_event(events, now, text, routed_id, elapsed)
                        predictions.append(
                            {
                                "time": now,
                                "responses": {
                                    q["turn_id"]: {"decision": out["decision"], "answer": out["answer"]}
                                    for q, out, _ in turn_rows
                                },
                            }
                        )
                else:
                    for tick in range(1, math.ceil(video.duration) + 1):
                        now = min(video.duration, float(tick))
                        advance_requests(pending, active, questions, events, helper, task, now)
                        if not active:
                            continue
                        frames = await asyncio.to_thread(prepare_frames, video, now, resize_cache)
                        delivery = [frame["time"] for frame in frames]
                        delivery[-1] = now
                        messages = build_messages(frames, delivery, questions, history, SYSTEM_PROMPT + "\n")
                        started = time.perf_counter()
                        state = await client.generate(messages)
                        value = scoring_text(state, "no")
                        for qid, text in helper._split_responses(value, task, active):
                            helper._append_response_event(events, now, text, qid, time.perf_counter() - started)
                        history.append({"time": now, "raw_content": state["raw_content"]})
                        predictions.append(
                            {
                                "time": now,
                                "decision": state["decision"],
                                "raw_content": state["raw_content"],
                                "valid": state["valid"],
                            }
                        )
                        format_invalid += int(not state["valid"])
            finally:
                video.close()

            save_json(
                destination,
                {
                    "task": task,
                    "video_id": video_id,
                    "events": events,
                    "predictions": predictions,
                    "observations": len(predictions),
                    "format_invalid": format_invalid,
                },
            )

    async def guarded(case):
        task, video_id, _ = case
        error_path = output / "errors" / task / (Path(video_id).stem + ".json")
        try:
            await evaluate(case)
            error_path.unlink(missing_ok=True)
            return None
        except Exception as error:
            record = {"task": task, "video_id": video_id, "error": f"{type(error).__name__}: {error}"}
            save_json(error_path, record)
            return record

    failures = []
    try:
        if not score_only:
            failures = [error for error in await asyncio.gather(*(guarded(case) for case in cases)) if error]
    finally:
        if client:
            await client.close()
    if failures:
        save_json(metadata / "summary.json", {"selected": len(cases), "total": total, "failures": failures, "full": False})
        raise RuntimeError(f"{len(failures)} SPOT cases failed. Rerun to resume; details are in errors/.")

    scorer, judge_module = load_official_scorer(VENDOR_ROOT)
    loop = asyncio.get_running_loop()
    judge = (
        JudgeClient(args.judge_base_url, args.judge_model, api_key=getattr(args, "judge_api_key", None))
        if any(task not in ("abd", "pnr") for task, _, _ in cases)
        else None
    )
    cache = output / "judge_cache"
    cache.mkdir(exist_ok=True)

    def semantic(task, question, gold, pred, score_threshold=3):
        if not str(pred or "").strip() or not str(gold or "").strip():
            return False
        prompt = judge_module.build_prompt(task, question, gold, pred)
        key = hashlib.sha256(json.dumps([args.judge_model, prompt], sort_keys=True).encode()).hexdigest()
        path = cache / (key + ".json")
        if path.exists():
            return json.loads(path.read_text())["score"] >= score_threshold
        raw = asyncio.run_coroutine_threadsafe(judge.complete([{"role": "user", "content": prompt}]), loop).result()
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip())
        value = ast.literal_eval(cleaned)
        score = int(value["score"])
        if score not in range(6):
            raise ValueError(f"Invalid SPOT judge score: {score}")
        save_json(path, {"model": args.judge_model, "prompt": prompt, "raw": raw, "score": score})
        return score >= score_threshold

    scorer.semantic_ok_open_ended = semantic
    results = {}
    for task, video_id, entry in cases:
        saved = json.loads((output / "results" / task / (Path(video_id).stem + ".json")).read_text())
        turns = _route_events_to_turns(saved["events"], copy.deepcopy(entry["turns"]), "StreamAPD")
        results.setdefault(task.upper(), {})[video_id] = {"turns": turns}
    score_args = SimpleNamespace(model="StreamAPD", tasks=list(results), occupancy_k=5, dump_matches=True)
    try:
        scores = await asyncio.to_thread(scorer.score, score_args, results, FAMILIES)
    finally:
        if judge:
            await judge.close()
    complete = len(cases) == total
    per_task = {task: 100 * row["timeliness_f1"] for task, row in scores["per_task"].items()}
    summary_payload = {
        "benchmark": "SPOT-Bench",
        "completed": len(cases),
        "total": total,
        "full": complete,
        "per_task": per_task,
        "overall": sum(per_task.values()) / 6 if complete and len(per_task) == 6 else None,
        "official_scores": scores,
    }
    save_json(metadata / "summary.json", summary_payload)
    print(json.dumps({k: v for k, v in summary_payload.items() if k != "official_scores"}, ensure_ascii=False, indent=2))
    return summary_payload
