import copy
import json
from pathlib import Path
import tempfile
import unittest

from streamapd.training.data import load_rows, prepare_data, validate_row, validate_rows


def sample(state="Response"):
    return {
        "id": "thinkstream:clip:question:2", "session_id": "clip", "question_id": "question",
        "source": "thinkstream", "task_type": "Event Trigger", "state": state,
        "question_time": 1.0, "observation_time": 2.0,
        "images": ["frame1.png", "frame2.png"],
        "frames": [{"path": "frame1.png", "time": 1.0}, {"path": "frame2.png", "time": 2.0}],
        "messages": [
            {"role": "user", "content": [{"type": "image", "image": "frame1.png"},
                                          {"type": "text", "text": "When the door opens, say open."}]},
            {"role": "assistant", "content": "</Silence>"},
            {"role": "user", "content": [{"type": "image", "image": "frame2.png"},
                                          {"type": "text", "text": "<2.0 seconds>"}]},
        ],
        "teacher_messages": [{"role": "user", "content": [
            {"type": "image", "image": "frame2.png"}, {"type": "text", "text": "Describe the door."}]}],
        "teacher_images": ["frame2.png"], "teacher_image_indices": [1],
    }


class TrainingDataTest(unittest.TestCase):
    def test_export_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("frame1.png", "frame2.png"):
                (root / name).write_bytes(b"image-placeholder")
            original = sample()
            source, exported = root / "source.jsonl", root / "prepared" / "train.jsonl"
            source.write_text(json.dumps(original) + "\n")
            stats = prepare_data(source, exported, root)
            self.assertEqual(stats["positions"], 1)
            self.assertEqual(stats["requests"], 1)
            self.assertEqual(list(load_rows(exported)), [original])
            moved = list(load_rows(exported, root))[0]
            self.assertEqual(moved["images"], [str(root / "frame1.png"), str(root / "frame2.png")])
            self.assertEqual(moved["messages"][1], original["messages"][1])
            self.assertEqual(moved["teacher_image_indices"], [1])

    def test_temporal_and_target_validation(self):
        future = sample()
        future["frames"][1]["time"] = 2.1
        with self.assertRaisesRegex(ValueError, "future"):
            validate_row(future)
        leaked = sample()
        leaked["messages"].append({"role": "assistant", "content": "</Response>open"})
        with self.assertRaisesRegex(ValueError, "supervised answer"):
            validate_row(leaked)

    def test_dataset_counts_and_duplicates(self):
        response, silence = sample(), sample("Silence")
        silence["id"] += ":silence"
        stats = validate_rows([response, silence], check_media=False)
        self.assertEqual(stats["positions"], 2)
        self.assertEqual(stats["requests"], 1)
        self.assertEqual(stats["distributions"]["state"], {"Response": 1, "Silence": 1})
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            validate_rows([response, copy.deepcopy(response)], check_media=False)

    def test_missing_media_raises_and_cleans_temp_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaises(ValueError):
                validate_rows([sample()], root, check_media=True)
            source = root / "source.jsonl"
            exported = root / "out" / "train.jsonl"
            source.write_text(json.dumps(sample()) + "\n")
            with self.assertRaises(ValueError):
                prepare_data(source, exported, root, check_media=True)
            self.assertFalse(exported.exists())
            self.assertFalse(exported.with_suffix(".jsonl.tmp").exists())


if __name__ == "__main__":
    unittest.main()
