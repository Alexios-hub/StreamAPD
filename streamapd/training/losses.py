# SPDX-License-Identifier: Apache-2.0
"""Decision-token cross-entropy and top-K response JSD losses."""

import math

import torch

from streamapd.protocol import state_token_ids


LOG_ZERO = -1e30
LOSS_NAME = "joint_jsd_topk"


def decision_token_ids(tokenizer):
    """Resolve (Response, Silence, EOS) token IDs from the student tokenizer."""
    states = state_token_ids(tokenizer)
    eos_id = tokenizer.eos_token_id
    if eos_id is None:
        raise ValueError("Tokenizer must define eos_token_id")
    return states["Response"], states["Silence"], int(eos_id)


def joint_targets(
    prompt_length,
    response_ids,
    topk,
    *,
    state_ids,
    teacher_ids=None,
    teacher_logprobs=None,
    teacher_prompt_length=None,
):
    """Build next-token targets (one-hot decision/EOS and teacher top-K body)."""
    response_id, silence_id, eos_id = state_ids
    if prompt_length < 1 or not response_ids or topk < 1:
        raise ValueError("Prompt, response, and top-K size must be nonempty")
    if response_ids[0] not in (response_id, silence_id):
        raise ValueError("Missing supervised decision token")
    length = prompt_length + len(response_ids)
    ids = torch.zeros((length, topk), dtype=torch.int64)
    logprobs = torch.full((length, topk), LOG_ZERO, dtype=torch.float32)
    start = prompt_length - 1
    ids[start, 0], logprobs[start, 0] = response_ids[0], 0
    if response_ids[0] == silence_id:
        if response_ids != [silence_id, eos_id]:
            raise ValueError("Silence must be followed only by the end-of-turn token")
        ids[start + 1, 0], logprobs[start + 1, 0] = eos_id, 0
    elif len(response_ids) > 1:
        if teacher_prompt_length is None or teacher_prompt_length < 1:
            raise ValueError("Response body requires a teacher prompt")
        body_length = len(response_ids) - 1
        teacher_ids = torch.as_tensor(teacher_ids, dtype=torch.int64)
        teacher_logprobs = torch.as_tensor(teacher_logprobs, dtype=torch.float32)
        expected = (teacher_prompt_length + body_length, topk)
        if teacher_ids.shape != expected or teacher_logprobs.shape != expected:
            raise ValueError(f"Teacher targets must have shape {expected}")
        source = slice(teacher_prompt_length - 1, teacher_prompt_length - 1 + body_length)
        destination = slice(prompt_length, prompt_length + body_length)
        ids[destination] = teacher_ids[source]
        logprobs[destination] = teacher_logprobs[source]
    return ids, logprobs


def token_objective(log_q, log_p):
    """Cross-entropy on one-hot decision/EOS targets and top-K JSD on response tokens."""
    log_q, log_p = log_q.float(), log_p.detach().float()
    valid = log_p > -1e20
    active = valid.any(-1)
    onehot = (valid.sum(-1) == 1) & (log_p[..., 0] == 0)
    p = torch.where(valid, log_p.exp(), 0.0)
    q = torch.where(valid, log_q.exp(), 0.0)
    safe_p = torch.where(active.unsqueeze(-1), log_p, torch.zeros_like(log_p))
    log_m = torch.logaddexp(log_q, safe_p) - math.log(2.0)
    body = 0.5 * (p * (safe_p - log_m) + q * (log_q - log_m)).sum(-1)
    body = body + 0.5 * (1 - q.sum(-1)).clamp_min(0) * math.log(2.0)
    loss = torch.where(onehot, -log_q[..., 0], body)
    return torch.where(active, loss, log_q[..., 0] * 0), q.sum(-1), p.sum(-1)


def compute_joint_topk(config, distillation_config, data, student_logits, data_format="thd", **unused):
    """Compute token losses before verl gathers sequence-parallel outputs."""
    from verl.trainer.distillation.fsdp.losses import _chunked_topk_log_probs
    from verl.utils.ulysses import get_ulysses_sequence_parallel_world_size, slice_input_tensor

    if config.strategy not in ("fsdp", "fsdp2") or data_format != "thd":
        raise ValueError("StreamAPD training requires packed FSDP/FSDP2 inputs")
    ids, log_p = data["teacher_ids"], data["teacher_logprobs"]
    if not ids.is_nested or not log_p.is_nested:
        raise ValueError("Teacher targets must use verl's nested sequence format")
    ids, log_p = ids.values().unsqueeze(0), log_p.values().unsqueeze(0)
    if get_ulysses_sequence_parallel_world_size() > 1:
        ids = slice_input_tensor(ids, dim=1)
        log_p = slice_input_tensor(log_p, dim=1)
    if student_logits.shape[:2] != ids.shape[:2] or ids.shape != log_p.shape:
        raise ValueError("Student logits and teacher targets are not position-aligned")
    loss_config = distillation_config.distillation_loss
    if loss_config.loss_mode != LOSS_NAME:
        raise ValueError(f"Expected loss_mode={LOSS_NAME}")
    log_q = _chunked_topk_log_probs(
        student_logits, ids, chunk_size=getattr(loss_config, "chunked_topk_chunk_size", 4096)
    )
    loss, student_mass, teacher_mass = token_objective(log_q, log_p)
    return dict(distillation_losses=loss, student_mass=student_mass, teacher_mass=teacher_mass)


def register_loss():
    """Register the joint JSD objective in verl's distillation loss registry."""
    from verl.trainer.distillation.losses import (
        DISTILLATION_LOSS_REGISTRY,
        DistillationLossSettings,
        compute_forward_kl_topk,
        register_distillation_loss,
    )

    existing = DISTILLATION_LOSS_REGISTRY.get(LOSS_NAME)
    if existing is None:
        register_distillation_loss(DistillationLossSettings(names=[LOSS_NAME], use_topk=True))(
            compute_forward_kl_topk
        )
    elif existing is not compute_forward_kl_topk:
        raise RuntimeError(f"A different implementation already registered {LOSS_NAME}")
