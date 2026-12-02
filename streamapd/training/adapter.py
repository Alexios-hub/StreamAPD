# SPDX-License-Identifier: Apache-2.0
"""Agent loop adapter for StreamAPD supervision and on-policy rollouts."""

import asyncio
import json
from pathlib import Path
import uuid

from PIL import Image
import ray
import torch
from torch.utils.data import Dataset
import transfer_queue as tq

from verl.experimental.agent_loop.agent_loop import AgentLoopBase, AgentLoopOutput, AgentLoopWorker, register
from verl.trainer.ppo.v1.agent_loop_tq import AgentLoopManagerTQ, AgentLoopWorkerTQ

from streamapd.training.data import resolve_row_paths
from streamapd.training.losses import decision_token_ids, joint_targets


class JointDataset(Dataset):
    """Arrow-backed dataset for StreamAPD supervision JSONL."""

    def __init__(self, data_files, tokenizer, config, processor=None, max_samples=-1, **kwargs):
        from datasets import load_dataset

        paths = [data_files] if isinstance(data_files, (str, Path)) else data_files
        self.rows = load_dataset(
            "text", data_files=[str(path) for path in paths], split="train", cache_dir=config.get("cache_dir")
        )
        self.media_root = config.get("media_root")
        if max_samples > 0:
            self.rows = self.rows.select(range(min(max_samples, len(self.rows))))

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = resolve_row_paths(json.loads(self.rows[index]["text"]), self.media_root)
        return dict(
            dummy_tensor=torch.tensor([0], dtype=torch.uint8),
            index=index,
            raw_prompt=row["messages"],
            joint_row=json.dumps(row, ensure_ascii=False),
            data_source=row["task_type"],
            agent_name="streamapd_joint",
            reward_model={"ground_truth": row["state"]},
            extra_info={},
        )


def load_images(paths):
    images = []
    for path in paths:
        with Image.open(path) as image:
            images.append(image.convert("RGB"))
    return images


def check_prompt_length(row, role, tokens):
    expected = row.get("prompt_tokens", {}).get(role)
    if expected is not None and len(tokens) != expected:
        raise ValueError(f"{row['id']}: {role} prompt length ({len(tokens)}) differs from prepared value ({expected})")


@register("streamapd_joint")
class JointAgent(AgentLoopBase):
    async def run(self, sampling_params, **kwargs):
        row = json.loads(kwargs["joint_row"])
        state_ids = decision_token_ids(self.tokenizer)
        response_id, silence_id, eos_id = state_ids
        if row["state"] not in ("Response", "Silence"):
            raise ValueError(f"Unknown decision label: {row['state']}")
        targets = [response_id] if row["state"] == "Response" else [silence_id, eos_id]
        if row.get("state_target_ids", targets) != targets:
            raise ValueError(f"{row['id']}: prepared state IDs do not match the student tokenizer")

        images = await asyncio.to_thread(load_images, row["images"])
        self._assert_mm_supported(True)
        prompt = await self.ct_build_initial_tokens(row["messages"], images=images)
        check_prompt_length(row, "student", prompt)
        teacher_prompt = None
        extra = {}
        if row["state"] == "Response":
            teacher_images = (
                await asyncio.to_thread(load_images, row["teacher_images"])
                if "teacher_images" in row
                else [images[index] for index in row["teacher_image_indices"]]
            )
            teacher_prompt = await self.ct_build_initial_tokens(row["teacher_messages"], images=teacher_images)
            check_prompt_length(row, "teacher", teacher_prompt)
            generated = await self.server_manager.generate(
                request_id=uuid.uuid4().hex,
                prompt_ids=prompt + [response_id],
                sampling_params=dict(sampling_params, max_tokens=self.rollout_config.response_length - 1),
                image_data=images,
                mm_processor_kwargs=self._get_mm_processor_kwargs(),
            )
            response = [response_id] + list(generated.token_ids)
            extra.update(generated.extra_fields)
        else:
            response = [silence_id, eos_id]
            # Silence positions skip rollout; tag with the current step for sync tracking.
            version = int(kwargs["global_steps"]) - 1
            extra.update(min_global_steps=version, max_global_steps=version)
        extra.update(
            joint_teacher_prompt=teacher_prompt,
            joint_teacher_image_indices=row.get("teacher_image_indices", []),
            joint_teacher_image_paths=row.get("teacher_images"),
            reward_extra_info={
                "sample_id": row["id"],
                "label": row["state"],
                "body_tokens": len(response) - 1 if row["state"] == "Response" else 0,
            },
        )
        return AgentLoopOutput(
            prompt_ids=prompt,
            response_ids=response,
            response_mask=[1] * len(response),
            multi_modal_data={"images": images},
            mm_processor_kwargs=self._get_mm_processor_kwargs(),
            reward_score=0.0,
            num_turns=len(row["messages"]) + 1,
            metrics={},
            extra_fields=extra,
        )


class JointAgentLoopWorker(AgentLoopWorkerTQ.__ray_metadata__.modified_class.__ray_actor_class__):
    def __init__(self, *args, **kwargs):
        AgentLoopWorker.__init__(self, *args, **kwargs)
        tq.init()
        self.background_tasks = set()

    async def _compute_teacher_logprobs(self, output, prompt_ids, response_ids, validate, sample_kwargs=None):
        if validate:
            raise ValueError("In-loop validation is not supported; evaluate checkpoints with streamapd-eval.")
        teacher_prompt = output.extra_fields.pop("joint_teacher_prompt")
        indices = output.extra_fields.pop("joint_teacher_image_indices")
        paths = output.extra_fields.pop("joint_teacher_image_paths", None)
        state_ids = decision_token_ids(self.tokenizer)
        topk = self.config.distillation.distillation_loss.topk
        teacher_ids = teacher_logprobs = None
        if response_ids[0] == state_ids[0] and len(response_ids) > 1:
            images = (
                await asyncio.to_thread(load_images, paths)
                if paths is not None
                else [output.multi_modal_data["images"][index] for index in indices]
            )
            teacher_ids, teacher_logprobs = await self.teacher_server_manager.compute_teacher_logprobs_single(
                sequence_ids=teacher_prompt + response_ids[1:],
                multi_modal_data={"images": images},
                mm_processor_kwargs=output.mm_processor_kwargs,
            )
        ids, logprobs = joint_targets(
            len(prompt_ids), response_ids, topk,
            state_ids=state_ids,
            teacher_ids=teacher_ids,
            teacher_logprobs=teacher_logprobs,
            teacher_prompt_length=len(teacher_prompt) if teacher_prompt is not None else None,
        )
        output.extra_fields.update(teacher_ids=ids, teacher_logprobs=logprobs)


class JointAgentLoopManager(AgentLoopManagerTQ):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.agent_loop_workers_class = ray.remote(JointAgentLoopWorker)
