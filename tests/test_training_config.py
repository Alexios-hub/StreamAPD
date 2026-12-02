import math
import tempfile
import unittest
from pathlib import Path

from streamapd.training.launch import build_config, check_inputs, parser


def recipe(model="qwen3.5-9b", *flags):
    args = parser().parse_args([
        "--model", model, "--data", "data/train.jsonl", "--student", "student",
        "--teacher", "teacher", "--output", "outputs/train", *flags,
    ])
    return build_config(args)


class TrainingConfigTest(unittest.TestCase):
    def test_default_and_full_schedule_preserve_lr_horizon(self):
        for model, horizon in [("qwen3.5-9b", 338), ("qwen3-vl-8b", 362), ("qwen3.5-4b", 362)]:
            short, full = recipe(model), recipe(model, "--full-schedule")
            self.assertEqual(short["streamapd"]["max_updates"], 200)
            self.assertEqual(full["streamapd"]["max_updates"], horizon)
            self.assertEqual(short["trainer"]["total_training_steps"], horizon)
            self.assertEqual(
                short["actor_rollout_ref"]["actor"]["optim"],
                full["actor_rollout_ref"]["actor"]["optim"],
            )
            lr200 = 1e-6 * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * 200 / horizon)))
            self.assertGreater(lr200, 4e-7)
            self.assertEqual(short["trainer"]["save_freq"], 50)

    def test_custom_max_updates_and_schedule_steps(self):
        extended = recipe("qwen3.5-9b", "--max-updates", "500")
        self.assertEqual(extended["streamapd"]["max_updates"], 500)
        self.assertEqual(extended["trainer"]["total_training_steps"], 500)

        full_extended = recipe("qwen3.5-9b", "--full-schedule", "--schedule-steps", "500")
        self.assertEqual(full_extended["streamapd"]["max_updates"], 500)
        self.assertEqual(full_extended["trainer"]["total_training_steps"], 500)

        full_short = recipe("qwen3.5-9b", "--full-schedule", "--schedule-steps", "100")
        self.assertEqual(full_short["streamapd"]["max_updates"], 100)
        self.assertEqual(full_short["trainer"]["total_training_steps"], 100)

        custom = recipe("qwen3.5-9b", "--max-updates", "100", "--schedule-steps", "400")
        self.assertEqual(custom["streamapd"]["max_updates"], 100)
        self.assertEqual(custom["trainer"]["total_training_steps"], 400)

        for flags in [("--max-updates", "400", "--schedule-steps", "300"), ("--schedule-steps", "0")]:
            with self.assertRaises(ValueError):
                recipe("qwen3.5-9b", *flags)

    def test_hardware_topology_keeps_global_batch_fixed(self):
        for student, teacher, gpus in [(3, 1, 4), (1, 1, 8), (3, 1, 8), (6, 2, 8)]:
            cfg = recipe(
                "qwen3.5-9b",
                "--student-nodes", str(student),
                "--teacher-nodes", str(teacher),
                "--gpus-per-node", str(gpus),
            )
            self.assertEqual(cfg["data"]["train_batch_size"], 60)
            self.assertEqual(cfg["data"]["gen_batch_size"], 60)
            self.assertEqual(cfg["actor_rollout_ref"]["actor"]["ppo_mini_batch_size"], 60)
            self.assertEqual(cfg["actor_rollout_ref"]["actor"]["ppo_epochs"], 1)

    def test_invalid_budget_and_topology_rejected(self):
        for flags in [("--max-updates", "0"), ("--gpus-per-node", "2"), ("--student-nodes", "7")]:
            with self.assertRaises(ValueError):
                recipe("qwen3.5-9b", *flags)

    def test_check_inputs_validates_files_and_first_row(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            student = root / "student"
            teacher = root / "teacher"
            student.mkdir()
            teacher.mkdir()
            (student / "config.json").write_text("{}")
            (teacher / "config.json").write_text("{}")

            data = root / "train.jsonl"
            cfg = recipe()
            cfg["data"]["train_files"] = str(data)
            cfg["actor_rollout_ref"]["model"]["path"] = str(student)
            cfg["distillation"]["teacher_models"]["teacher_model"]["model_path"] = str(teacher)

            data.write_text("")
            with self.assertRaises(ValueError):
                check_inputs(cfg)

            data.write_text('{"state":"Unknown"}\n')
            with self.assertRaises(ValueError):
                check_inputs(cfg)

            data.write_text('{"state":"Response"}\n')
            check_inputs(cfg)

    def test_resume_configuration(self):
        cfg = recipe("qwen3-vl-8b", "--full-schedule", "--resume-from", "checkpoint/global_step_200")
        self.assertEqual(cfg["trainer"]["resume_mode"], "resume_path")
        self.assertEqual(cfg["trainer"]["total_training_steps"], 362)
        self.assertEqual(cfg["streamapd"]["max_updates"], 362)


if __name__ == "__main__":
    unittest.main()
