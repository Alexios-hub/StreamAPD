"""Validate and prepare StreamAgent supervision JSONL for training."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import cache
import hashlib
import json
import math
import os
from pathlib import Path


FIELDS = (
    "id", "session_id", "question_id", "source", "task_type", "interaction_mode",
    "scenario", "question", "question_time", "observation_time", "observation_index",
    "messages", "images", "frames", "teacher_messages", "teacher_images",
    "teacher_image_indices", "teacher_frames", "state", "state_target_ids",
    "prompt_tokens",
)


def _resolve(path, media_root):
    if not isinstance(path, str) or not path:
        raise ValueError("Image paths must be nonempty strings")
    if "://" in path:
        if not path.startswith("file://"):
            raise ValueError("Training images must be local files")
        path = path[7:]
    path = Path(path).expanduser()
    return str(path if path.is_absolute() else Path(media_root or ".").expanduser() / path)


def _map_media(row, transform):
    result = dict(row)
    for key in ("images", "teacher_images"):
        if key in row:
            result[key] = [transform(path) for path in row[key]]
    for key in ("frames", "teacher_frames"):
        if key in row:
            result[key] = [
                dict(frame, path=transform(frame["path"])) if "path" in frame else dict(frame)
                for frame in row[key]
            ]
    for key in ("messages", "teacher_messages"):
        if row.get(key):
            messages = []
            for message in row[key]:
                if not isinstance(message["content"], list):
                    messages.append(message)
                    continue
                parts = []
                for part in message["content"]:
                    part = dict(part)
                    if part.get("type") == "image" and isinstance(part.get("image"), str):
                        part["image"] = transform(part["image"])
                    if part.get("type") == "image_url":
                        part["image_url"] = dict(part["image_url"], url=transform(part["image_url"]["url"]))
                    parts.append(part)
                messages.append(dict(message, content=parts))
            result[key] = messages
    return result


def resolve_row_paths(row, media_root=None):
    """Resolve relative media paths against media_root."""
    return _map_media(row, lambda path: _resolve(path, media_root))


def load_rows(path, media_root=None):
    """Stream supervision rows from a JSONL file."""
    with Path(path).open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            if not line.strip():
                raise ValueError(f"{path}:{number}: empty JSONL row")
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{path}:{number}: {error}") from error
            yield resolve_row_paths(row, media_root) if media_root is not None else row


def _image_count(messages):
    count = 0
    if not isinstance(messages, list) or not messages:
        raise ValueError("Expected a nonempty message list")
    for message in messages:
        if message.get("role") not in ("system", "user", "assistant"):
            raise ValueError("Unsupported message role")
        content = message.get("content")
        if isinstance(content, list):
            for part in content:
                if part.get("type") not in ("text", "image", "image_url"):
                    raise ValueError("Only text and image message parts are supported")
                count += part["type"] in ("image", "image_url")
        elif not isinstance(content, str):
            raise ValueError("Message content must be text or a list of parts")
    if messages[-1]["role"] != "user":
        raise ValueError("The current supervised answer must not be in the prompt")
    return count


def validate_row(row):
    """Validate schema, timestamps, and image references for one supervision row."""
    for key in ("id", "session_id", "task_type", "state"):
        if not isinstance(row.get(key), str) or not row[key]:
            raise ValueError(f"Missing string field: {key}")
    if row["state"] not in ("Response", "Silence"):
        raise ValueError("state must be Response or Silence")
    images = row.get("images")
    if not isinstance(images, list) or not images:
        raise ValueError("images must contain the ordered student frames")
    if _image_count(row.get("messages")) != len(images):
        raise ValueError("Student image placeholders and images differ")
    now = row.get("observation_time")
    if not isinstance(now, (int, float)) or not math.isfinite(now) or now < 0:
        raise ValueError("observation_time must be a finite nonnegative timestamp")
    ask = row.get("question_time")
    if not isinstance(ask, (int, float)) or not math.isfinite(ask) or ask > now + 1e-6:
        raise ValueError("question_time must not exceed observation_time")
    teacher_images = row.get("teacher_images")
    indices = row.get("teacher_image_indices", [])
    if any(not isinstance(i, int) or i < 0 or i >= len(images) for i in indices):
        raise ValueError("Teacher image index outside the student frame pool")
    if "teacher_image_indices" in row and teacher_images is not None:
        if teacher_images != [images[i] for i in indices]:
            raise ValueError("Teacher images disagree with selected student frame indices")
    if row["state"] == "Response":
        if teacher_images is None:
            teacher_images = [images[i] for i in indices]
        if not teacher_images or _image_count(row.get("teacher_messages")) != len(teacher_images):
            raise ValueError("Response positions need matching teacher messages and images")
    for key, paths in (("frames", images), ("teacher_frames", teacher_images)):
        if key not in row:
            continue
        frames = row[key]
        if paths is None or len(frames) != len(paths):
            raise ValueError(f"{key} metadata and images differ")
        times = [frame["time"] for frame in frames]
        if any(not math.isfinite(t) or t < 0 or t > now + 1e-6 for t in times):
            raise ValueError(f"{key} includes invalid or future timestamps")
        if times != sorted(times):
            raise ValueError(f"{key} must be ordered in time")
        if any(frame.get("path", path) != path for frame, path in zip(frames, paths)):
            raise ValueError(f"{key} paths disagree with images")


class _StatsCollector:
    def __init__(self, check_media=True):
        self.check_media = check_media
        self.counts = {key: Counter() for key in ("source", "task_type", "state", "scenario", "task_state")}
        self.ids = set()
        self.requests = set()
        self.checked_paths = set()
        self.maxima = {"student_frames": 0, "teacher_frames": 0, "student_prompt_tokens": 0}
        self.frame_positions = 0
        self.teacher_positions = 0

    def add(self, row):
        try:
            validate_row(row)
            if row["id"] in self.ids:
                raise ValueError("Duplicate supervision ID")
            if self.check_media:
                self.checked_paths.update(row["images"] + row.get("teacher_images", []))
        except (ValueError, KeyError, TypeError, FileNotFoundError) as error:
            raise ValueError(f"{row.get('id', '<unknown>')}: {error}") from error
        self.ids.add(row["id"])
        self.requests.add((row["session_id"], row.get("question_id", row.get("question", ""))))
        source = row.get("source", row["id"].split(":", 1)[0])
        self.counts["source"][source] += 1
        for key in ("task_type", "state", "scenario"):
            self.counts[key][row.get(key, "unspecified")] += 1
        self.counts["task_state"][row["task_type"] + "/" + row["state"]] += 1
        n = len(row["images"])
        nt = len(row.get("teacher_images", row.get("teacher_image_indices", [])))
        self.frame_positions += n
        self.teacher_positions += nt
        self.maxima["student_frames"] = max(self.maxima["student_frames"], n)
        self.maxima["teacher_frames"] = max(self.maxima["teacher_frames"], nt)
        self.maxima["student_prompt_tokens"] = max(
            self.maxima["student_prompt_tokens"], row.get("prompt_tokens", {}).get("student", 0)
        )

    def finish(self):
        if not self.ids:
            raise ValueError("The training file is empty")
        if self.check_media:
            with ThreadPoolExecutor(max_workers=16) as pool:
                for path, exists in zip(
                    self.checked_paths, pool.map(lambda p: Path(p).is_file(), self.checked_paths)
                ):
                    if not exists:
                        raise ValueError(f"Missing training image: {path}")
        return {
            "positions": len(self.ids),
            "requests": len(self.requests),
            "distributions": {k: dict(v) for k, v in self.counts.items()},
            "student_frame_positions": self.frame_positions,
            "teacher_frame_positions": self.teacher_positions,
            "media_files_checked": len(self.checked_paths),
            "maxima": self.maxima,
        }


def validate_rows(rows, media_root=None, check_media=True):
    """Validate all supervision rows and return dataset-wide statistics."""
    collector = _StatsCollector(check_media=check_media)
    for row in rows:
        collector.add(resolve_row_paths(row, media_root))
    return collector.finish()


def prepare_data(source, output, media_root, check_media=True):
    """Validate supervision rows and export a portable JSONL with relative frame paths."""
    source, output = Path(source), Path(output)
    root = Path(media_root).expanduser().resolve()
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")

    @cache
    def relative(path):
        resolved = Path(os.path.abspath(_resolve(path, root)))
        try:
            return resolved.relative_to(root).as_posix()
        except ValueError as error:
            raise ValueError(f"Image is outside --media-root: {path}") from error

    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    collector = _StatsCollector(check_media=check_media)
    digest = hashlib.sha256()
    try:
        with temporary.open("x", encoding="utf-8") as handle:
            for row in load_rows(source):
                collector.add(resolve_row_paths(row, root))
                exported = _map_media({key: row[key] for key in FIELDS if key in row}, relative)
                exported.setdefault("source", row["id"].split(":", 1)[0])
                line = json.dumps(exported, ensure_ascii=False, separators=(",", ":")) + "\n"
                handle.write(line)
                digest.update(line.encode("utf-8"))
        statistics = collector.finish()
        temporary.rename(output)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    statistics["sha256"] = digest.hexdigest()
    statistics["format"] = "StreamAPD supervision positions; relative paths are resolved against media_root"
    output.with_suffix(".stats.json").write_text(json.dumps(statistics, indent=2) + "\n")
    return statistics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="StreamAgent supervision JSONL")
    parser.add_argument("--output", type=Path, required=True, help="Output JSONL path")
    parser.add_argument("--media-root", type=Path, required=True, help="Root directory containing referenced frames")
    args = parser.parse_args()
    print(json.dumps(prepare_data(args.input, args.output, args.media_root), indent=2))


if __name__ == "__main__":
    main()
