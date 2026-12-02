# SPDX-License-Identifier: Apache-2.0
"""Synchronous verl trainer for joint decision CE and response JSD."""

from functools import partial
import logging
import math

import ray
import torch
import transfer_queue as tq
from tensordict import TensorDict

from verl.trainer.ppo.v1.trainer_base import TRAINER_REGISTRY
from verl.trainer.ppo.v1.trainer_sync import PPOTrainerSync
from verl.utils import tensordict_utils as tu
from verl.utils.metric import AggregationType, Metric
from verl.workers.config import FSDPEngineConfig
from verl.workers.utils.padding import no_padding_2_padding, response_to_nested

from streamapd.training import adapter  # Register the rollout agent on every worker.
from streamapd.training.losses import LOSS_NAME, compute_joint_topk, decision_token_ids, register_loss


logger = logging.getLogger(__name__)
COMPONENTS = ("state", "silence_eos", "body")


def component_totals(losses, data, state_ids):
    """Compute detached loss sums and token counts per supervision component."""
    response_id, silence_id, _ = state_ids
    tokens, mask = data["responses"], data["response_mask"]
    if tokens.is_nested:
        tokens = tokens.to_padded_tensor(0, output_size=losses.shape)
    if mask.is_nested:
        mask = mask.to_padded_tensor(0, output_size=losses.shape)
    mask = mask.bool()
    positions = torch.arange(losses.shape[1], device=losses.device)[None, :]
    state = (tokens[:, :1] == response_id) | (tokens[:, :1] == silence_id)
    masks = (
        mask & state & (positions == 0),
        mask & (tokens[:, :1] == silence_id) & (positions == 1),
        mask & (tokens[:, :1] == response_id) & (positions > 0),
    )
    losses = losses.detach()
    values = torch.stack([
        value for mask_i in masks for value in (losses[mask_i].sum(), mask_i.sum().to(losses.dtype))
    ]).cpu().tolist()
    return {name: values[2 * i:2 * i + 2] for i, name in enumerate(COMPONENTS)}


def loss_with_metrics(base_loss, state_ids, **kwargs):
    # verl calls the loss both at the logits stage and after response padding.
    if kwargs.get("student_logits") is not None:
        parameters = dict(base_loss.keywords or {})
        parameters.update(kwargs)
        return compute_joint_topk(**parameters)
    loss, metrics = base_loss(**kwargs)
    with torch.no_grad():
        losses = no_padding_2_padding(
            kwargs["model_output"]["distillation_losses"].detach(), kwargs["data"]
        ).clamp_min(0)
        for name, (total, count) in component_totals(losses, kwargs["data"], state_ids).items():
            metrics[f"_joint/{name}_sum"] = Metric(AggregationType.SUM, total)
            metrics[f"_joint/{name}_count"] = Metric(AggregationType.SUM, count)
    return loss, metrics


def _sum_metric(value):
    if isinstance(value, Metric):
        return sum(value.values)
    if isinstance(value, list):
        return sum(_sum_metric(item) for item in value)
    return float(value)


def finish_metrics(metrics):
    if "_joint/state_sum" not in metrics:
        return
    totals = {
        name: [_sum_metric(metrics.pop(f"_joint/{name}_{suffix}")) for suffix in ("sum", "count")]
        for name in COMPONENTS
    }
    totals["ntp"] = [sum(totals[name][i] for name in ("state", "silence_eos")) for i in range(2)]
    keys = {
        "state": "ntp/state_loss", "silence_eos": "ntp/silence_eos_loss",
        "body": "opd/body_loss", "ntp": "ntp/loss",
    }
    for name, (total, count) in totals.items():
        metrics[f"joint/{name}_tokens"] = count
        if count:
            metrics[keys[name]] = total / count


def postprocess_with_metrics(base_postprocess, *args, **kwargs):
    output = base_postprocess(*args, **kwargs)
    finish_metrics(tu.get(output, "metrics"))
    return output


def install_joint_loss(worker, state_ids, expect_frozen_vision=True):
    """Install the joint loss wrapper on an actor worker."""
    from verl.workers.engine.fsdp.transformer_impl import get_vl_model_vision_tower

    actor = worker.actor
    if expect_frozen_vision:
        vision = get_vl_model_vision_tower(actor.engine.module)
        if vision is None or any(parameter.requires_grad for parameter in vision.parameters()):
            raise RuntimeError("Vision tower parameters must be frozen when freeze_vision_tower is enabled")
    if not getattr(actor, "_streamapd_loss_installed", False):
        actor.set_loss_fn(partial(loss_with_metrics, actor.loss_fn, state_ids))
        actor._postprocess_output = partial(postprocess_with_metrics, actor._postprocess_output)
        actor._streamapd_loss_installed = True
    return {"rank": worker.rank, "installed": True}


class JointTrainer(PPOTrainerSync):
    """Reuse verl's updates and checkpointing while omitting unused PPO passes."""

    def __init__(self, config):
        actor = config.actor_rollout_ref.actor
        distillation = config.distillation
        if "freeze_vision_tower" not in FSDPEngineConfig.__dataclass_fields__:
            raise RuntimeError("Apply streamapd/training/patches/verl.patch via scripts/setup_training.sh")
        if actor.strategy not in ("fsdp", "fsdp2"):
            raise ValueError("JointTrainer requires FSDP or FSDP2")
        if not distillation.enabled or distillation.distillation_loss.loss_mode != LOSS_NAME:
            raise ValueError(f"Enable distillation with loss_mode={LOSS_NAME}")
        if (
            distillation.distillation_loss.use_policy_gradient
            or distillation.distillation_loss.use_task_rewards
            or actor.use_kl_loss
            or config.algorithm.use_kl_in_reward
        ):
            raise ValueError("JointTrainer zeroes PPO advantages and requires PPO/reward KL terms to be disabled")
        if config.trainer.val_before_train or config.trainer.test_freq > 0:
            raise ValueError("In-loop validation is not supported; evaluate checkpoints with streamapd-eval")
        super().__init__(config)

    def on_init_end(self):
        super().on_init_end()
        self.state_ids = decision_token_ids(self.tokenizer)
        expect_frozen = bool(self.config.actor_rollout_ref.actor.get("freeze_vision_tower", False))
        install = partial(install_joint_loss, state_ids=self.state_ids, expect_frozen_vision=expect_frozen)
        ray.get([
            worker.actor_rollout_execute_with_func_generator.remote(install)
            for worker in self.actor_rollout_wg.workers
        ])
        # Keep the worker LR scheduler horizon intact when capping updates.
        horizon = self.total_training_steps
        max_updates = self.config.get("streamapd", {}).get("max_updates")
        if max_updates is not None:
            if isinstance(max_updates, bool) or not isinstance(max_updates, int) or not 0 < max_updates <= horizon:
                raise ValueError(f"max_updates must be between 1 and {horizon}")
            self.total_training_steps = max_updates
        if self.steps_per_epoch < 1:
            raise ValueError("Dataset must contain at least one full training batch")
        needed_epochs = math.ceil(self.total_training_steps / self.steps_per_epoch)
        if self.config.trainer.total_epochs < needed_epochs:
            self.config.trainer.total_epochs = needed_epochs
        logger.info("StreamAPD: %d updates (cosine horizon %d)", self.total_training_steps, horizon)

    def _put_zeros(self, batch, *names):
        mask = tq.kv_batch_get(
            keys=batch.keys, partition_id=batch.partition_id, select_fields=["response_mask"]
        )["response_mask"]
        zeros = torch.zeros(mask.to_padded_tensor(0).shape, dtype=torch.float32)
        fields = {name: response_to_nested(zeros, mask) for name in names}
        return tq.kv_batch_put(
            keys=batch.keys, partition_id=batch.partition_id,
            fields=TensorDict(fields, batch_size=len(batch)),
        )

    def _compute_old_log_prob(self, batch, metrics):
        return self._put_zeros(batch, "old_log_probs")

    def _compute_advantage(self, batch, metrics):
        responses = tq.kv_batch_get(
            keys=batch.keys, partition_id=batch.partition_id, select_fields=["responses"]
        )["responses"].unbind()
        response_id = self.state_ids[0]
        count = sum(int(response[0]) == response_id for response in responses)
        metrics["joint/response_label_fraction"] = count / len(responses)
        metrics["joint/body_tokens_per_response"] = (
            sum(len(response) - 1 for response in responses if int(response[0]) == response_id) / max(1, count)
        )
        return self._put_zeros(batch, "advantages", "returns")

    def _log_rollout_data(self, batch, timing_raw, rollout_data_dir):
        data = tq.kv_batch_get(
            keys=batch.keys, partition_id=batch.partition_id, select_fields=["prompts", "responses", "reward_model"]
        )
        inputs = [self.tokenizer.decode(tokens, skip_special_tokens=False) for tokens in data["prompts"].unbind()]
        outputs = [self.tokenizer.decode(tokens, skip_special_tokens=False) for tokens in data["responses"].unbind()]
        labels = [row["ground_truth"] for row in data.get_non_tensor("reward_model")]
        self._dump_generations(
            inputs, outputs, labels, [0.0] * len(outputs),
            {"uid": list(batch.keys)}, rollout_data_dir,
        )


register_loss()
if TRAINER_REGISTRY.get("sync") not in (PPOTrainerSync, JointTrainer):
    raise RuntimeError("A different extension already replaced verl's synchronous trainer")
TRAINER_REGISTRY["sync"] = JointTrainer
