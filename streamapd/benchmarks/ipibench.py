"""IPIBench evaluation using the official task controllers and scorers."""

import asyncio
import concurrent.futures
import contextlib
import copy
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import re
import threading
from types import SimpleNamespace
from urllib.parse import unquote, urlparse

from ..agent import FramePool, QuestionState, StreamAgent, TaskSpec
from ..conversation import SYSTEM_PROMPT
from ..media import cap_long_edge
from ..runtime import build_run_config, check_run_config, create_client
from ._ipi_frames import align
from ._ipi_input import make_messages
from ._proactive import ipi_scoring_text, save_json

VENDOR_ROOT = Path(__file__).resolve().parents[1] / "vendor" / "ipibench"
TASK_GROUPS = {
    "Proactive_Monitoring": ("Proactive_Timing", "Proactive_Understanding", "Repeated_Proactiveness"),
    "Proactive_Task_Management": ("Multi_task_Management", "Task_Cancellation", "Task_Modification"),
    "Interleaved_Reactive_Proactive": (
        "Reactive_to_Proactive",
        "Reactive_under_Proactive",
        "Reactive_after_Proactive",
    ),
}


class Batch(dict):
    @property
    def input_ids(self):
        return self["input_ids"]

    def to(self, device):
        return self


class ProcessorTransport:
    def __init__(self):
        self.tokenizer = SimpleNamespace(padding_side="left")

    def apply_chat_template(self, messages, **kwargs):
        return messages

    def __call__(self, text, **kwargs):
        return Batch(input_ids=[[] for _ in text], messages=text)

    def batch_decode(self, outputs, **kwargs):
        return outputs


def load_module(path, name, source=None):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    if source is None:
        spec.loader.exec_module(module)
    else:
        exec(compile(source, str(path), "exec"), module.__dict__)
    return module


def _cache_key(messages):
    normalized = []
    for message in messages:
        content = message["content"]
        if isinstance(content, list):
            content = [
                {"type": "image", "path": part["path"]} if part["type"] == "image" else part
                for part in content
            ]
        normalized.append({"role": message["role"], "content": content})
    return hashlib.sha256(json.dumps(normalized, sort_keys=True).encode()).hexdigest()


class RemoteModel:
    device = "cpu"

    def __init__(self, args, client, loop, rows, task, destination):
        self.args, self.client, self.loop = args, client, loop
        self.questions = {str(row["id"]): row["question"] for row in rows}
        self.task = task
        self.history, self.cache = {}, {}
        self.agent = (
            StreamAgent.from_args(args, client=client, task=TaskSpec(silence_tokens=("<silence>",)))
            if getattr(args, "mode", "apd") == "agent"
            else None
        )
        self.agent_sessions = {}
        self.lock = threading.Lock()
        self.pool = concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency)
        self.predictions = (destination / "predictions.jsonl").open("w", buffering=1)

    def _call_agent(self, aligned, now, sample_key, sample_id):
        from PIL import Image

        texts, history, last_time = [], [], 0.0
        frames = []
        for message in aligned:
            content = message["content"]
            text = (
                content
                if isinstance(content, str)
                else "\n".join(p["text"] for p in content if p["type"] == "text")
            )
            if isinstance(content, list):
                for part in content:
                    if part["type"] != "image":
                        continue
                    path = Path(unquote(urlparse(part["image"]).path))
                    t = float(path.stem)
                    last_time = max(last_time, t)
                    with Image.open(path) as source:
                        image = cap_long_edge(source)
                    frames.append({"image": image, "time": t, "path": str(path)})
            if message["role"] == "user" and text.strip():
                texts.append(text)
            if text.strip():
                history.append(
                    {"role": message["role"], "text": text, "time": last_time, "question_id": "official_history"}
                )
        if not texts:
            # Preserve an explicitly empty request in the released annotations.
            empty_request = any(
                message["role"] == "user"
                and (
                    isinstance(message["content"], str)
                    or any(part["type"] == "text" for part in message["content"])
                )
                for message in aligned
            )
            if empty_request and all(not q["text"].strip() for q in self.questions[sample_id]):
                texts = [""]
            else:
                raise ValueError("No visible public request in IPIBench input")
        question = texts[-1]
        phase = hashlib.sha256(json.dumps(texts, ensure_ascii=False).encode()).hexdigest()
        public_times = [float(x["t"]) for x in self.questions[sample_id] if x["text"] in "\n".join(texts)]
        qtime = min(now, max(public_times) if public_times else now)
        with self.lock:
            entry = self.agent_sessions.get(sample_key)
            if entry is None or entry["phase"] != phase:
                prior = tuple(history[:-1] if history and history[-1]["role"] == "user" else history)
                entry = {
                    "phase": phase,
                    "state": QuestionState(question, qtime, max_frames=16, history=prior, question_id=phase),
                    "pool": FramePool(16, fps=1.0),
                    "lock": threading.Lock(),
                }
                self.agent_sessions[sample_key] = entry
        with entry["lock"]:
            out = asyncio.run_coroutine_threadsafe(
                self.agent.step(frames, entry["state"], observation_time=now, frame_pool=entry["pool"]),
                self.loop,
            ).result()
        mapped = out["answer"] if out["decision"] == "Response" and out["answer"] else "<silence>"
        with self.lock:
            self.predictions.write(
                json.dumps(
                    {
                        "sample_id": sample_id,
                        "time": now,
                        "decision": out["decision"],
                        "answer": out["answer"],
                        "scoring_text": mapped,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
        return mapped

    def call(self, official_messages, max_tokens):
        from PIL import Image

        official = copy.deepcopy(official_messages)
        images = [
            part
            for message in official
            if isinstance(message["content"], list)
            for part in message["content"]
            if part["type"] == "image"
        ]
        if not images:
            raise ValueError("The official controller supplied no visible frame.")
        sample_key = str(Path(unquote(urlparse(images[-1]["image"]).path)).parent)
        sample_id = Path(sample_key).name
        messages, now = align(official, self.questions[sample_id])
        if self.agent is not None:
            return self._call_agent(messages, now, sample_key, sample_id)
        with self.lock:
            history = copy.deepcopy(self.history.get(sample_key, []))
        rendered, obs_time, frame_end = make_messages(messages, self.questions[sample_id], history, SYSTEM_PROMPT)
        for message in rendered:
            if not isinstance(message["content"], list):
                continue
            for part in message["content"]:
                if part["type"] != "image":
                    continue
                path = Path(unquote(urlparse(part["image"]).path))
                with Image.open(path) as source:
                    image = cap_long_edge(source)
                part.update(image=image, path=str(path))
        key = _cache_key(rendered)
        with self.lock:
            state = self.cache.get(key)
        if state is None:
            state = asyncio.run_coroutine_threadsafe(self.client.generate(rendered), self.loop).result()
            with self.lock:
                self.cache[key] = state
                self.history.setdefault(sample_key, []).append(
                    {"time": obs_time, "frame_end": frame_end, "raw_content": state["raw_content"]}
                )
        mapped = ipi_scoring_text(state, official, self.task)
        with self.lock:
            self.predictions.write(
                json.dumps(
                    {
                        "sample_id": sample_id,
                        "time": obs_time,
                        "decision": state["decision"],
                        "raw_content": state["raw_content"],
                        "valid": state["valid"],
                        "scoring_text": mapped,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
        return mapped

    def generate(self, messages, max_new_tokens, **kwargs):
        return list(self.pool.map(lambda message: self.call(message, max_new_tokens), messages))

    def close(self):
        self.pool.shutdown()
        self.predictions.close()


def execute_controller(args, client, loop, rows, group, task, destination):
    source = VENDOR_ROOT / "Src/Qwen3_VL_8B" / group / (task + ".py")
    module = load_module(source, "_streamapd_ipi_" + task)
    model = RemoteModel(args, client, loop, rows, task, destination)
    module.Qwen3VLForConditionalGeneration = SimpleNamespace(from_pretrained=lambda *a, **kw: model)
    module.AutoProcessor = SimpleNamespace(from_pretrained=lambda *a, **kw: ProcessorTransport())
    module.process_vision_info = lambda *a, **kw: (None, None)
    frames_root = Path(args.data_root) / "Frames"
    if not frames_root.exists():
        frames_root = Path(args.data_root) / "Image"
    module.parse_args = lambda: SimpleNamespace(
        input_json=str(destination / "input.json"),
        output_json=str(destination / "result.json"),
        frame_base_dir=str(frames_root / group / task),
        model_path=str(args.checkpoint),
        batch_size=args.concurrency,
        max_tokens=513,
        max_frames=16,
    )
    try:
        with (destination / "controller.log").open("a") as log, contextlib.redirect_stdout(log):
            module.main()
    finally:
        model.close()
    result = json.loads((destination / "result.json").read_text())
    if len(result) != len(rows) or {str(row["id"]) for row in result} != {str(row["id"]) for row in rows}:
        raise ValueError(f"{task}: controller result is incomplete; inspect controller.log")
    return source


def score_task(repo, group, task, destination):
    path = Path(repo) / "Evaluate" / group / (task + ".py")
    source = path.read_text().replace("args = parser.parse_args()", "args = parse_args()")
    module = load_module(path, "_streamapd_ipi_score_" + task, source)
    module.parse_args = lambda: SimpleNamespace(
        result=str(destination / "result.json"), benchmark=str(destination / "input.json")
    )
    log = io.StringIO()
    with contextlib.redirect_stdout(log):
        try:
            (getattr(module, "main", None) or module.evaluate)()
        except SystemExit as error:
            if error.code:
                raise RuntimeError(log.getvalue()) from error
    text = log.getvalue()
    (destination / "score.txt").write_text(text)
    if "Error:" in text:
        raise RuntimeError(text)
    percentages = re.findall(r"([0-9]+(?:\.[0-9]+)?)\s*%", text)
    if not percentages:
        raise ValueError(f"{task}: could not parse official score. See score.txt.")
    return float(percentages[-1])


def merge_task_results(base_output, destination, task, expected):
    paths = sorted((base_output / "shards").glob(f"*/tasks/{task}/result.json"))
    if not paths:
        paths = [destination / "result.json"]
    merged = {}
    for path in paths:
        if not path.exists():
            raise FileNotFoundError(f"Missing predictions: {path}")
        for row in json.loads(path.read_text()):
            key = str(row["id"])
            if key in merged:
                raise ValueError(f"{task}: duplicate result ID {key} across shards.")
            merged[key] = row
    expected_ids = {str(row["id"]) for row in expected}
    if set(merged) != expected_ids:
        raise ValueError(f"{task}: {len(merged)}/{len(expected)} predictions; finish all shards before --score-only.")
    save_json(destination / "result.json", [merged[str(row["id"])] for row in expected])


async def run(args):
    repo, base_output = VENDOR_ROOT, Path(args.output)
    score_only = getattr(args, "score_only", False)
    if not 0 <= args.shard < args.num_shards:
        raise ValueError("Require 0 <= shard < num_shards.")
    annotation_root = Path(getattr(args, "annotation_root", None) or Path(args.data_root) / "Benchmark")
    datasets = {
        (group, task): json.loads((annotation_root / group / (task + ".json")).read_text())
        for group, tasks in TASK_GROUPS.items()
        for task in tasks
    }
    all_rows = [(group, task, row) for (group, task), rows in datasets.items() for row in rows]
    base_output.mkdir(parents=True, exist_ok=True)
    check_run_config(base_output, build_run_config(args, "ipibench", all_rows))
    output = base_output if args.num_shards == 1 or score_only else base_output / "shards" / f"shard{args.shard:03d}"
    output.mkdir(parents=True, exist_ok=True)
    selected = all_rows if score_only else all_rows[args.shard :: args.num_shards]
    if not score_only and args.limit is not None:
        selected = selected[: args.limit]

    client = None if score_only else create_client(args)
    scores = {}
    completed = 0
    loop = asyncio.get_running_loop()
    try:
        for (group, task), _ in datasets.items():
            rows = [row for g, t, row in selected if (g, t) == (group, task)]
            if not rows:
                continue
            destination = output / "tasks" / task
            destination.mkdir(parents=True, exist_ok=True)
            input_file = destination / "input.json"
            if input_file.exists() and json.loads(input_file.read_text()) != rows:
                raise ValueError(f"{task}: selected rows changed; choose a new output directory.")
            save_json(input_file, rows)
            if score_only:
                merge_task_results(base_output, destination, task, rows)
            else:
                await asyncio.to_thread(execute_controller, args, client, loop, rows, group, task, destination)
            scores[task] = await asyncio.to_thread(score_task, repo, group, task, destination)
            completed += len(rows)
            complete = completed == len(all_rows)
            summary_payload = {
                "benchmark": "IPIBench",
                "selected": len(selected),
                "completed": completed,
                "total": len(all_rows),
                "full": complete,
                "per_task": scores,
                "per_dimension": {
                    name: sum(scores[t] for t in tasks) / 3
                    for name, tasks in TASK_GROUPS.items()
                    if all(t in scores for t in tasks)
                },
                "overall": sum(scores.values()) / 9 if complete and len(scores) == 9 else None,
            }
            save_json(output / "summary.json", summary_payload)
    finally:
        if client:
            await client.close()
