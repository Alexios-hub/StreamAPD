"""Launch StreamAPD training on a Ray cluster."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


CONFIG_DIR = Path(__file__).with_name("configs")
MODELS = ("qwen3.5-9b", "qwen3-vl-8b", "qwen3.5-4b")


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=MODELS, default="qwen3.5-9b")
    p.add_argument("--data", required=True, help="Prepared supervision JSONL.")
    p.add_argument("--media-root", help="Root for relative frame paths; defaults to the JSONL directory.")
    p.add_argument("--student", required=True, help="Checkpoint with initialized decision tokens.")
    p.add_argument("--teacher", required=True, help="Base checkpoint without decision tokens.")
    p.add_argument("--output", required=True)
    p.add_argument("--student-nodes", type=int, default=3)
    p.add_argument("--teacher-nodes", type=int, default=1)
    p.add_argument("--gpus-per-node", type=int, default=8)
    p.add_argument("--ray-address", default="auto")
    updates = p.add_mutually_exclusive_group()
    updates.add_argument("--full-schedule", action="store_true", help="Train for the full cosine schedule horizon.")
    updates.add_argument("--max-updates", type=int, help="Override the number of optimizer updates.")
    p.add_argument("--schedule-steps", type=int, help="Override the cosine learning-rate schedule horizon.")
    p.add_argument("--resume-from", help="global_step_* directory containing optimizer and trainer state.")
    p.add_argument("--wandb", action="store_true", help="Log to W&B in addition to the console.")
    p.add_argument("--print-config", action="store_true", help="Print the resolved config without starting Ray.")
    return p


def build_config(args: argparse.Namespace) -> dict:
    import yaml

    preset = yaml.safe_load((CONFIG_DIR / f"{args.model}.yaml").read_text())
    cfg = yaml.safe_load((CONFIG_DIR / "base.yaml").read_text())
    if args.schedule_steps is not None and args.schedule_steps < 1:
        raise ValueError("schedule_steps must be positive")
    if args.full_schedule:
        schedule_steps = args.schedule_steps if args.schedule_steps is not None else preset["schedule_steps"]
        max_updates = schedule_steps
    else:
        max_updates = args.max_updates if args.max_updates is not None else preset["max_updates"]
        if max_updates < 1:
            raise ValueError("max_updates must be positive")
        schedule_steps = (
            args.schedule_steps if args.schedule_steps is not None else max(preset["schedule_steps"], max_updates)
        )
        if schedule_steps < max_updates:
            raise ValueError(f"max_updates ({max_updates}) cannot exceed schedule_steps ({schedule_steps})")
    if min(args.student_nodes, args.teacher_nodes, args.gpus_per_node) < 1:
        raise ValueError("Student/teacher node counts and GPUs per node must be positive")

    sp_size = cfg["actor_rollout_ref"]["actor"]["ulysses_sequence_parallel_size"]
    batch_size = cfg["data"]["train_batch_size"]
    student_gpus = args.student_nodes * args.gpus_per_node
    if args.gpus_per_node % sp_size or student_gpus % sp_size:
        raise ValueError(f"GPUs per node must be divisible by sequence parallel size ({sp_size})")
    if batch_size % (student_gpus // sp_size):
        raise ValueError(
            f"Global batch size ({batch_size}) must be divisible by student DP size ({student_gpus // sp_size})"
        )

    data = str(Path(args.data).expanduser().resolve())
    output = Path(args.output).expanduser().resolve()
    # Validation is disabled; reuse train_files to satisfy verl's dataloader interface.
    cfg["data"].update(
        train_files=data,
        val_files=data,
        media_root=(
            str(Path(args.media_root).expanduser().resolve())
            if args.media_root
            else str(Path(data).parent)
        ),
    )
    cfg["data"]["custom_cls"]["path"] = "pkg://streamapd.training.adapter"
    cfg["actor_rollout_ref"]["model"]["path"] = str(Path(args.student).expanduser().resolve())
    cfg["actor_rollout_ref"]["rollout"]["agent"].update(
        agent_loop_config_path=str(CONFIG_DIR / "agent.yaml"),
        num_workers=student_gpus,
    )
    cfg["distillation"].update(nnodes=args.teacher_nodes, n_gpus_per_node=args.gpus_per_node)
    cfg["distillation"]["teacher_models"]["teacher_model"]["model_path"] = (
        str(Path(args.teacher).expanduser().resolve())
    )
    cfg["trainer"].update(
        nnodes=args.student_nodes,
        n_gpus_per_node=args.gpus_per_node,
        total_training_steps=schedule_steps,
        experiment_name=f"{args.model}-jsd-{max_updates}",
        default_local_dir=str(output / "checkpoints"),
        rollout_data_dir=str(output / "rollouts"),
    )
    if args.resume_from:
        cfg["trainer"].update(
            resume_mode="resume_path",
            resume_from_path=str(Path(args.resume_from).expanduser().resolve()),
        )
    if args.wandb:
        cfg["trainer"]["logger"].append("wandb")
    cfg["streamapd"] = {"max_updates": max_updates}
    cfg["ray_kwargs"]["ray_init"]["address"] = args.ray_address
    return cfg


def compose_config(recipe: dict):
    """Merge the StreamAPD recipe onto verl's default PPO configuration."""
    import verl
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf

    path = Path(verl.__file__).parent / "trainer" / "config"
    with initialize_config_dir(config_dir=str(path), version_base=None):
        defaults = compose(config_name="ppo_trainer")
    OmegaConf.set_struct(defaults, False)
    return OmegaConf.merge(defaults, recipe)


def check_inputs(cfg: dict) -> None:
    data = Path(cfg["data"]["train_files"])
    if not data.is_file():
        raise FileNotFoundError(data)
    with data.open(encoding="utf-8") as handle:
        first_line = handle.readline()
    if not first_line.strip():
        raise ValueError(f"Training JSONL is empty or starts with a blank line: {data}")
    row = json.loads(first_line)
    if row.get("state") not in ("Response", "Silence"):
        raise ValueError("Invalid state in first supervision row; run streamapd-prepare-data to validate")
    for name, path in (
        ("student", cfg["actor_rollout_ref"]["model"]["path"]),
        ("teacher", cfg["distillation"]["teacher_models"]["teacher_model"]["model_path"]),
    ):
        if not (Path(path) / "config.json").is_file():
            raise FileNotFoundError(f"Missing {name} checkpoint at {path}")


def main() -> None:
    args = parser().parse_args()
    import yaml

    cfg = build_config(args)
    if args.print_config:
        print(yaml.safe_dump(cfg, sort_keys=False), end="")
        return
    check_inputs(cfg)
    output = Path(args.output).expanduser().resolve()
    checkpoint_dir = output / "checkpoints"
    if checkpoint_dir.exists() and any(checkpoint_dir.glob("global_step_*")) and not args.resume_from:
        raise ValueError("Output already contains checkpoints; use --resume-from or a new output directory")

    os.environ["VERL_USE_EXTERNAL_MODULES"] = "streamapd.training.trainer"
    from . import trainer  # noqa: F401 -- registers the joint trainer and losses
    from verl.trainer.main_ppo import main as verl_main
    from omegaconf import OmegaConf

    config = compose_config(cfg)
    output.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(config, output / "config.yaml")
    print(
        f"Training for {cfg['streamapd']['max_updates']} optimizer updates "
        f"(cosine horizon: {cfg['trainer']['total_training_steps']}).",
        flush=True,
    )
    verl_main(config)


if __name__ == "__main__":
    main()
