"""OVO-Bench, StreamingBench, OVBench and ODVBench evaluation."""

from __future__ import annotations

import asyncio
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import re
import statistics


ALIASES = {"sb_real": "streamingbench", "sb-real": "streamingbench",
           "sb_pro": "proactive", "sb-pro": "proactive"}
EXPECTED = {"ovo": 3035, "streamingbench": 2500, "proactive": 250,
            "ovbench": 7005, "odvbench": 6348}
OVO_GROUPS = {"Backward": ("EPM", "ASI", "HLD"),
              "Real-Time": ("OCR", "ACR", "ATR", "STU", "FPD", "OJR"),
              "Forward": ("REC", "SSR", "CRR")}


def seconds(value):
    if isinstance(value, (int, float)):
        return float(value)
    return sum(float(v) * 60 ** i for i, v in enumerate(reversed(value.split(":"))))


def extract_choice(response, labels="ABCDE"):
    """Parse explicit choices; an English article 'a' is not an answer."""
    text = str(response or "").strip().replace("**", "").replace("`", "")
    choices = re.escape(labels)
    match = re.fullmatch(rf"\(?([{choices}])\)?[.]?", text, re.IGNORECASE)
    if match:
        return match.group(1).upper()
    declared = re.findall(
        rf"\b(?i:answer|option|choice)\s*(?i:is\s*)?[:：]?\s*\(?([{choices}])\)?(?=[.\s:]|$)", text)
    if declared:
        return declared[-1].upper()
    if not text:
        return None
    final = text.splitlines()[-1].strip()
    match = re.fullmatch(
        rf"(?:(?:answer|option|choice)\s*(?:is\s*)?[:：]?\s*)?\(?([{choices}])\)?[.]?",
        final, re.IGNORECASE)
    if not match:
        match = re.match(rf"^\(?([{choices}])\)?[.):]\s", final)
    if not match:
        match = re.match(rf"^\(?([{choices}])\)?[.):]\s", text)
    if match:
        return match.group(1).upper()
    match = re.fullmatch(rf"\(?([1-{len(labels)}])\)?[.]?", text)
    return labels[int(match.group(1)) - 1] if match else None


def ovo_prompt(sample, index=None):
    task = sample["task"]
    if task in OVO_GROUPS["Backward"] + OVO_GROUPS["Real-Time"]:
        options = "; ".join(f"{chr(65 + i)}. {v}" for i, v in enumerate(sample["options"])) + ";"
        return f"{sample['question']}\nOptions: {options}\nOnly give the best option's letter directly."
    if task == "REC":
        return f"How many times did they {sample['activity']}?\nOnly give a number as answer."
    if task == "SSR":
        return f"Is this person performing the tutorial step: {sample['test_info'][index]['step']}\nAnswer Yes or No only."
    if task == "CRR":
        return (f"{sample['question']}\nIs there enough information in the provided video to answer "
                "the question? Answer Yes or No only.")
    raise ValueError(f"Unknown OVO task: {task}")


def streaming_prompt(question):
    options = []
    for i, value in enumerate(question["options"]):
        value = str(value).strip()
        options.append(value if value.startswith(("A.", "B.", "C.", "D.")) else f"{chr(65+i)}. {value}")
    return ("You are an advanced video question-answering AI assistant. "
            "You have been provided with some frames from the video and a multiple-choice question. "
            "Your task is to analyze the video and provide the best answer.\n\n"
            f"Question: {question['question']}\n\nOptions:\n" + "\n".join(options) +
            "\n\nOnly give the best option's letter (A, B, C, or D) directly.")


def choice_prompt(question, choices):
    return (question + "\n" + "\n".join(f"{chr(65+i)}. {x}" for i, x in enumerate(choices)) +
            "\nAnswer with the option's letter from the given choices directly.")


def routing_question(case):
    text = case["question"]
    if case["benchmark"] == "ovo":
        for suffix in (
            "\nOptions: ",
            "\nOnly give a number as answer.",
            "\nAnswer Yes or No only.",
            "\nIs there enough information in the provided video to answer the question? Answer Yes or No only.",
        ):
            if suffix in text:
                return text.rsplit(suffix, 1)[0]
        return text
    if case["benchmark"] == "streamingbench" and "\n\nQuestion: " in text:
        return text.split("\n\nQuestion: ", 1)[1].split("\n\nOptions:\n", 1)[0]
    return text


def _existing(*paths):
    return next((p for p in paths if p.exists()), paths[0])


def load_cases(benchmark, data_root, annotation_root=None):
    """Load released annotations. ``data_root`` is one benchmark's directory."""
    benchmark = ALIASES.get(benchmark, benchmark)
    root = Path(data_root)
    cases = []
    if benchmark == "ovo":
        data = json.loads((root / "ovo_bench_new.json").read_text())
        for sample in data:
            for j, point in enumerate(sample.get("test_info", [None])):
                stem = str(sample["id"]) + (f"_{j}" if point is not None else "")
                task = sample["task"]
                target = (chr(65 + sample["gt"]) if point is None else
                          point["count"] if task == "REC" else ("Yes" if point["type"] else "No"))
                cases.append(dict(id=f"ovo:{stem}", benchmark=benchmark, task=task,
                                  video=str(root / "chunked_videos" / f"{stem}.mp4"),
                                  time=float((point or sample)["realtime"]),
                                  question=ovo_prompt(sample, j), target=target, precut=True))
    elif benchmark in {"streamingbench", "proactive"}:
        filename = "questions_real.json" if benchmark == "streamingbench" else "questions_proactive.json"
        for i, sample in enumerate(json.loads((root / filename).read_text())):
            for j, question in enumerate(sample["questions"]):
                case = dict(id=f"{benchmark}:{i}:{j}", benchmark=benchmark,
                            task=question["task_type"], video=str(root / "videos" / Path(sample["video_path"]).name),
                            time=seconds(question["time_stamp"]))
                if benchmark == "proactive":
                    case.update(question=question["question"], target=question["ground_truth_output"],
                                target_time=seconds(question["ground_truth_time_stamp"]))
                else:
                    case.update(question=streaming_prompt(question), target=question["answer"].strip().upper())
                cases.append(case)
    elif benchmark == "odvbench":
        source = Path(annotation_root) if annotation_root else root / "ODVbench.json"
        if source.is_dir():
            source = source / "ODVbench.json"
        for i, sample in enumerate(json.loads(source.read_text())):
            options = sample["candidates"]
            cases.append(dict(id=f"odvbench:{i}", benchmark=benchmark, task=sample["subtask"],
                              group=sample["task"], video=str(root / sample["video"]),
                              time=float(sample["end"]), start=float(sample.get("start", 0)),
                              question=choice_prompt(sample["question"], options),
                              target=chr(65 + options.index(sample["answer"]))))
    elif benchmark == "ovbench":
        annotations = Path(annotation_root) if annotation_root else root / "annotations"
        mapping = json.loads((Path(__file__).parents[1] / "assets" / "ovbench_tasks.json").read_text())
        for source in ("coin", "hirest", "tao", "ava"):
            for i, sample in enumerate(json.loads((annotations / f"{source}.json").read_text())):
                name = sample["video"]
                if source == "coin":
                    video = root / "COIN" / name
                elif source == "hirest":
                    video = _existing(root / "hirest" / name, root / "hirest" / (name + ".mp4"))
                elif source == "tao":
                    pieces = Path(sample["image_file"]).parts
                    video = _existing(root / pieces[-3] / name, root / "tao" / name)
                else:
                    video = _existing(root / "AVA" / name, root / "AVA_RAW" / (name + ".mp4"),
                                      root / "AVA_RAW" / (name + ".mkv"), root / "AVA_RAW" / (name + ".webm"))
                options = sample["candidates"]
                case = dict(id=f"ovbench:{source}:{i}", benchmark=benchmark,
                            task=mapping[f"{source}:{sample['sub_answer_type']}"],
                            numbered_task=sample["sub_answer_type"], group=sample["answer_type"],
                            video=str(video), time=float(sample["end"]), start=float(sample["start"]),
                            source=source, source_fps=float(sample.get("fps", 1)),
                            question=choice_prompt(sample["question"], options),
                            target=chr(65 + options.index(sample["answer"])))
                if source == "ava" and not video.is_dir():
                    case["source_time_offset"] = float(sample["middle_frame_timestamp"]) - float(sample["end"])
                cases.append(case)
    else:
        raise ValueError(benchmark)
    return cases


def schedule(case):
    if case["benchmark"] != "proactive":
        return [case["time"]]
    count = max(0, math.floor(case["target_time"] + 4 - case["time"]))
    return [case["time"] + 1 + i for i in range(count)]


def score_answer(case, answer):
    task, text = case["task"], str(answer or "")
    if case["benchmark"] == "ovo":
        if task == "REC":
            digits = re.findall(r"\d+", text)
            return bool(digits and "".join(digits) == str(case["target"]))
        if task in {"SSR", "CRR"}:
            text = text.strip().upper()
            return ((text == "N" or "NO" in text) if case["target"] == "No"
                    else (text == "Y" or "YES" in text))
    labels = "ABCD" if case["benchmark"] == "streamingbench" else "ABCDE"
    return extract_choice(text, labels) == (extract_choice(case["target"], labels) or case["target"])


def score_observations(case, observations):
    first = next((o for o in observations if o.get("decision") == "Response" and not o.get("error")), None)
    valid = first is not None and first.get("valid") is True and bool(first.get("answer", "").strip())
    answer = first.get("answer", "") if valid else ""
    result = dict(response=answer, response_time=first["time"] if first else None)
    if case["benchmark"] == "proactive":
        timely = first is not None and abs(first["time"] - case["target_time"]) <= 2
        result.update(time_correct=timely, correct=bool(valid and timely and case["target"] in answer))
    else:
        result["correct"] = bool(valid and score_answer(case, answer))
    return result


def summarize(records, benchmark):
    """Percent scores; failures count as incorrect, with counts reported separately."""
    benchmark = ALIASES.get(benchmark, benchmark)
    by_task = defaultdict(list)
    for row in records:
        by_task[row["task"]].append(row)
    tasks = {task: dict(count=len(rows), correct=sum(bool(r.get("correct")) for r in rows),
                        score=100 * statistics.mean(bool(r.get("correct")) for r in rows))
             for task, rows in sorted(by_task.items())}
    result = dict(benchmark=benchmark, count=len(records), expected_count=EXPECTED[benchmark],
                  failed=sum(r.get("status") == "error" for r in records), by_task=tasks,
                  accuracy=100 * statistics.mean(bool(r.get("correct")) for r in records) if records else None)
    observations = [o for r in records for o in r.get("observations", [])]
    result["decision_counts"] = dict(Counter(o.get("decision", "invalid") for o in observations))
    result["invalid_outputs"] = sum(o.get("valid") is not True for o in observations)
    result["empty_responses"] = sum(o.get("decision") == "Response" and not o.get("answer", "").strip()
                                     for o in observations)
    if benchmark == "ovo":
        groups = {group: statistics.mean(tasks[t]["score"] for t in names if t in tasks)
                  for group, names in OVO_GROUPS.items() if any(t in tasks for t in names)}
        result["groups"] = groups
        result["Overall"] = statistics.mean(groups.values()) if len(groups) == 3 else None
        scores = [tasks[t]["score"] for t in ("EPM", "ASI") if t in tasks]
        result["Backward*"] = statistics.mean(scores) if len(scores) == 2 else None
        result["Overall*"] = (statistics.mean([result["Backward*"], groups["Real-Time"], groups["Forward"]])
                              if result["Backward*"] is not None and len(groups) == 3 else None)
    elif benchmark in {"ovbench", "odvbench"}:
        result["Overall"] = (statistics.mean(t["score"] for t in tasks.values()) if tasks else None) if benchmark == "ovbench" else result["accuracy"]
        groups = defaultdict(list)
        for row in records:
            groups[row.get("group", row["task"])].append(row)
        result["groups"] = {group: 100 * statistics.mean(bool(r.get("correct")) for r in rows)
                            for group, rows in sorted(groups.items())}
    else:
        result["Overall"] = result["accuracy"]
        if benchmark == "proactive" and records:
            result["Timing"] = 100 * statistics.mean(bool(r.get("time_correct")) for r in records)
    result["complete"] = len(records) == EXPECTED[benchmark] and not result["failed"]
    return result


def ovbench_indices(start, end, fps, total, frame_directory=False):
    """The author's 64-bin video / endpoint-inclusive frame-directory rules."""
    import numpy as np
    if frame_directory:
        first, last = max(0, round(start * fps)), min(round(end * fps), total - 1)
        if first >= total - 1:
            first = 0
        return np.rint(np.linspace(first, last, 64)).astype(int).tolist()
    end = min(total / fps - 0.1, end)
    length = int((end - max(0, start)) * fps)
    if length <= 0:
        raise ValueError("OVBench interval contains no frames")
    bounds = np.linspace(0, length, min(64, length) + 1).astype(int)
    indices = [(int(a) + int(b) - 1) // 2 for a, b in zip(bounds[:-1], bounds[1:])]
    indices.extend([indices[-1]] * (64 - len(indices)))
    return [i + int(max(0, start) * fps) for i in indices]


def odvbench_indices(start, end, fps, total):
    import numpy as np
    first, last = max(0, math.ceil(start * fps)), min(total - 1, math.ceil(end * fps) - 1)
    available = last - first + 1
    count = int(min(max(available / fps * 2, 4), 768, available) // 2) * 2
    if count < 2:
        raise ValueError("ODVBench interval contains fewer than two frames")
    return np.rint(np.linspace(first, last, count)).astype(int).tolist()


def sample_frames(case, now, video=None, *, agent_mode=False):
    from PIL import Image
    from streamapd.media import Video, cap_long_edge, resize
    benchmark = case["benchmark"]
    path = Path(case["video"])
    if benchmark == "ovbench":
        if path.is_dir():
            files = sorted(p for p in path.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
            indices = ovbench_indices(case["start"], now, case["source_fps"], len(files), True)
            frames = []
            for i in indices:
                with Image.open(files[i]) as image:
                    frames.append(dict(image=image.convert("RGB"), time=i / case["source_fps"], path=str(files[i]), index=i))
        elif case["source"] == "ava":
            import bisect
            import numpy as np
            video = video or Video(path)
            offset = case["source_time_offset"]
            total = math.floor(video.duration - offset - 1e-6) + 1
            first, last = max(1, round(case["start"])), min(round(now), total - 1)
            indices = np.rint(np.linspace(first, last, 64)).astype(int).tolist()
            source_indices = [max(0, bisect.bisect_right(video.timestamps, offset + i + 1e-7) - 1) for i in indices]
            frames = video.sample_indices(source_indices)
            for frame, i in zip(frames, indices):
                frame.update(source_time=frame["time"], time=float(i), index=i, source_time_offset=offset)
        else:
            video = video or Video(path)
            indices = ovbench_indices(case["start"], now, video.fps, video.frame_count)
            frames = video.sample_indices(indices)
            for frame, index in zip(frames, indices):
                frame["time"] = index / video.fps
        for frame in frames:
            frame["image"] = resize(frame["image"].resize((400, 600), Image.Resampling.BILINEAR))
    elif benchmark == "odvbench":
        video = video or Video(path)
        frames = video.sample_indices(odvbench_indices(case["start"], now, video.fps, video.frame_count))
        for frame in frames:
            frame["image"].thumbnail((1280, 1280), Image.Resampling.LANCZOS)
            frame["image"] = resize(frame["image"])
    else:
        video = video or Video(path)
        end = video.duration if case.get("precut") else now
        start = 0 if case.get("precut") else max(0, now - 64)
        frames = video.sample(start, end, fps=1, max_frames=64)
        for frame in frames:
            frame["image"] = cap_long_edge(frame["image"]) if agent_mode else resize(frame["image"])
    if not frames:
        raise ValueError("Empty visual input")
    if not case.get("precut") and max(f["time"] for f in frames) > now + 1e-5:
        raise ValueError("A sampled frame is later than the observation")
    return frames


async def evaluate_case(client, case, args):
    from streamapd.conversation import build_messages
    from streamapd.media import Video
    video = None if Path(case["video"]).is_dir() else await asyncio.to_thread(Video, case["video"])
    history, observations = [], []
    if getattr(args, "mode", "apd") == "agent":
        from streamapd.agent import FramePool, QuestionState, StreamAgent, TaskSpec
        from streamapd.agent.prompts import TASK_INSTRUCTIONS

        fps = 2.0 if case["benchmark"] == "odvbench" else 1.0
        task = (
            TaskSpec(instruction=TASK_INSTRUCTIONS["answer_now"], mode="answer_now", evidence_fps=fps)
            if case["benchmark"] in {"ovbench", "odvbench"}
            else TaskSpec()
        )
        agent = StreamAgent.from_args(args, client=client, task=task)
        raw_question = routing_question(case)
        state = pool = None
        for now in schedule(case):
            frames = await asyncio.to_thread(sample_frames, case, now, video, agent_mode=True)
            if state is None:
                limit = len(frames) if case["benchmark"] in {"ovbench", "odvbench"} else 64
                state = QuestionState(raw_question, case["time"], max_frames=limit, question_id=case["id"])
                pool = FramePool(limit, fps=fps)
            obs_time = max(now, frames[-1]["time"]) if case.get("precut") else now
            row = await agent.step(frames, state, case["question"], observation_time=obs_time, frame_pool=pool)
            row.update(time=now, frame_times=[f["time"] for f in frames])
            observations.append(row)
            if case["benchmark"] == "proactive" and row["decision"] == "Response":
                break
        return dict(case, status="ok", observations=observations, **score_observations(case, observations))

    questions = [dict(time=case["time"], text=case["question"])]
    for now in schedule(case):
        frames = await asyncio.to_thread(sample_frames, case, now, video)
        delivery = [f["time"] for f in frames]
        delivery[-1] = max(now, delivery[-1]) if case.get("precut") else now
        messages = build_messages(frames, delivery, questions, history)
        prediction = await client.generate(messages)
        row = dict(prediction, time=now, frame_times=[f["time"] for f in frames])
        observations.append(row)
        history.append(dict(time=now, raw_content=prediction["raw_content"]))
    return dict(case, status="ok", observations=observations, **score_observations(case, observations))


async def run(args):
    from streamapd.runtime import run_cases
    cases = load_cases(args.benchmark, args.data_root, getattr(args, "annotation_root", None))
    return await run_cases(args, cases, evaluate_case, lambda rows: summarize(rows, args.benchmark))
