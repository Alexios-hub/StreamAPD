"""CPU unit tests for target alignment, JSD gradients, token resolution, and schedule capping."""

import math
from types import SimpleNamespace

import pytest
import torch

from streamapd.training.losses import LOG_ZERO, decision_token_ids, joint_targets, token_objective


def mock_tokenizer():
    vocabulary = {"</Response>": 10, "</Silence>": 11, "<|im_end|>": 12}
    return SimpleNamespace(
        encode=lambda text, **unused: [vocabulary[text]],
        unk_token_id=0,
        eos_token_id=12,
        added_tokens_decoder={
            10: SimpleNamespace(special=True),
            11: SimpleNamespace(special=True),
        },
    )


def test_decision_token_ids_uses_protocol():
    assert decision_token_ids(mock_tokenizer()) == (10, 11, 12)
    bad = mock_tokenizer()
    bad.added_tokens_decoder[10] = SimpleNamespace(special=False)
    with pytest.raises(ValueError, match="special token"):
        decision_token_ids(bad)


def test_jsd_matches_dense_reference_and_gradient():
    student = torch.tensor([[0.3, -0.8, 0.7, 1.1]], requires_grad=True)
    teacher = torch.tensor([[0.15, 0.25]], requires_grad=True)
    support = torch.tensor([[0, 2]])
    log_q = student.log_softmax(-1).gather(-1, support)
    loss, qmass, pmass = token_objective(log_q, teacher.log())

    q = student.softmax(-1)
    q_top = q.gather(-1, support)
    p_top = teacher.detach()
    mixture = (p_top + q_top) / 2
    reference = (
        (p_top * (p_top / mixture).log()).sum(-1) / 2
        + (q_top * (q_top / mixture).log()).sum(-1) / 2
        + q[:, [1, 3]].sum(-1) * math.log(2) / 2
    )
    torch.testing.assert_close(loss, reference)
    actual_grad, teacher_grad = torch.autograd.grad(
        loss.sum(), (student, teacher), retain_graph=True, allow_unused=True
    )
    expected_grad = torch.autograd.grad(reference.sum(), student)[0]
    torch.testing.assert_close(actual_grad, expected_grad)
    torch.testing.assert_close(qmass, q_top.sum(-1))
    torch.testing.assert_close(pmass, teacher.detach().sum(-1))
    assert teacher_grad is None


def test_decision_is_full_vocabulary_cross_entropy():
    logits = torch.tensor([[0.3, -0.8, 0.7, 1.1]], requires_grad=True)
    support = torch.tensor([[2, 0, 0]])
    log_q = logits.log_softmax(-1).gather(-1, support)
    target = torch.tensor([[0.0, LOG_ZERO, LOG_ZERO]])
    loss, _, _ = token_objective(log_q, target)
    expected = torch.nn.functional.cross_entropy(logits, torch.tensor([2]))
    torch.testing.assert_close(loss.squeeze(), expected)
    actual_grad = torch.autograd.grad(loss.sum(), logits, retain_graph=True)[0]
    expected_grad = torch.autograd.grad(expected, logits)[0]
    torch.testing.assert_close(actual_grad, expected_grad)


def test_all_masked_token_targets_have_finite_zero_gradient():
    logits = torch.tensor([[0.3, -0.8, 0.7, 1.1]], requires_grad=True)
    log_q = logits.log_softmax(-1)[:, :2]
    loss, qmass, pmass = token_objective(log_q, torch.full_like(log_q, LOG_ZERO))
    gradient = torch.autograd.grad(loss.sum(), logits)[0]
    assert torch.isfinite(loss).all() and torch.isfinite(gradient).all()
    assert loss.count_nonzero() == gradient.count_nonzero() == 0
    assert qmass.count_nonzero() == pmass.count_nonzero() == 0


def test_teacher_body_alignment_excludes_the_decision_token():
    response_id, silence_id, eos_id = 10, 11, 12
    teacher_ids = torch.arange(12).reshape(6, 2)
    teacher_logprobs = -torch.arange(12, dtype=torch.float32).reshape(6, 2) - 1
    ids, logprobs = joint_targets(
        5, [response_id, 30, 31, eos_id], 2,
        state_ids=(response_id, silence_id, eos_id),
        teacher_ids=teacher_ids, teacher_logprobs=teacher_logprobs, teacher_prompt_length=3,
    )
    assert ids[4].tolist() == [response_id, 0]
    assert logprobs[4].tolist() == [0.0, pytest.approx(LOG_ZERO)]
    torch.testing.assert_close(ids[5:8], teacher_ids[2:5])
    torch.testing.assert_close(logprobs[5:8], teacher_logprobs[2:5])
    assert (logprobs[:4] < -1e20).all() and (logprobs[8:] < -1e20).all()


def test_silence_targets_only_the_decision_and_end_token():
    ids, logprobs = joint_targets(5, [11, 12], 3, state_ids=(10, 11, 12))
    assert ids[4:6, 0].tolist() == [11, 12]
    assert (logprobs > -1e20).nonzero().tolist() == [[4, 0], [5, 0]]
    with pytest.raises(ValueError, match="Silence"):
        joint_targets(5, [11, 30, 12], 3, state_ids=(10, 11, 12))


def test_single_shard_weight_map(tmp_path):
    safetensors = pytest.importorskip("safetensors.torch")
    from streamapd.training.initialization import _load_weight_map

    shard = tmp_path / "model.safetensors"
    safetensors.save_file({"model.language_model.embed_tokens.weight": torch.zeros(4, 2)}, shard)
    assert _load_weight_map(tmp_path) == {"model.language_model.embed_tokens.weight": "model.safetensors"}


@pytest.mark.parametrize("horizon", [338, 362])
def test_training_loop_caps_updates_without_rescaling_lr(monkeypatch, horizon):
    pytest.importorskip("verl")
    from omegaconf import OmegaConf
    from streamapd.training import trainer as joint
    from verl.trainer.ppo.v1 import trainer_base as native

    trainer = joint.JointTrainer.__new__(joint.JointTrainer)
    trainer.config = OmegaConf.create({
        "streamapd": {"max_updates": 200},
        "actor_rollout_ref": {"actor": {"freeze_vision_tower": True, "optim": {"total_training_steps": horizon}}},
        "trainer": {
            "project_name": "test", "experiment_name": "budget", "logger": [],
            "val_before_train": False, "total_epochs": 1, "save_freq": 50,
            "test_freq": -1, "rollout_data_dir": None, "total_training_steps": horizon,
        },
        "global_profiler": {"steps": None},
    })
    trainer.tokenizer = mock_tokenizer()
    trainer.total_training_steps = horizon
    trainer.global_steps = 0
    trainer.steps_per_epoch = horizon
    trainer.actor_rollout_wg = SimpleNamespace(workers=[])
    trainer.checkpoint_manager = SimpleNamespace(update_weights=lambda step: None)
    monkeypatch.setattr(joint.ray, "get", lambda values: values)

    parameter = torch.nn.Parameter(torch.tensor(1.0))
    optimizer = torch.optim.SGD([parameter], lr=1e-6)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: 0.55 + 0.45 * math.cos(math.pi * step / horizon)
    )
    rates, saved, logged = [], [], []

    def update(metrics, timing):
        optimizer.step()
        scheduler.step()
        rates.append(optimizer.param_groups[0]["lr"])
        return SimpleNamespace(keys=[str(trainer.global_steps)], partition_id="train")

    trainer.step = update
    trainer._save_checkpoint = lambda: saved.append(trainer.global_steps)
    trainer._reissue_inflight_prompts = lambda: None
    trainer._consume_sync_metrics = lambda: {}
    trainer._compute_metrics = lambda *args, **kwargs: None
    trainer._start_profiling = lambda: None
    trainer._stop_profiling = lambda: None
    trainer._shutdown_dump_executor = lambda: None
    trainer.on_train_begin = lambda: None
    trainer.on_step_begin = lambda: None
    monkeypatch.setattr(native, "Tracking", lambda **kwargs: SimpleNamespace(
        log=lambda data, step: logged.append(step)
    ))
    monkeypatch.setattr(native, "ValidationGenerationsLogger", lambda **kwargs: object())
    monkeypatch.setattr(native, "DapoFilteredRewardTableLogger", lambda **kwargs: object())
    monkeypatch.setattr(native, "SkipManager", SimpleNamespace(init=lambda cfg: None, set_step=lambda step: None))
    monkeypatch.setattr(native.tq, "kv_clear", lambda **kwargs: None)
    monkeypatch.setattr(native, "tqdm", lambda **kwargs: SimpleNamespace(update=lambda count: None, close=lambda: None))

    trainer.on_init_end()
    assert trainer.total_training_steps == 200
    assert trainer.config.trainer.total_training_steps == horizon
    assert trainer.config.actor_rollout_ref.actor.optim.total_training_steps == horizon
    trainer.fit(agent_loop_manager=None)

    assert len(rates) == 200 and logged == list(range(1, 201))
    assert saved == [50, 100, 150, 200]
    assert rates[-1] == pytest.approx(1e-6 * (0.55 + 0.45 * math.cos(math.pi * 200 / horizon)))
    assert rates[-1] > 4e-7


def test_omitting_max_updates_keeps_full_horizon(monkeypatch):
    pytest.importorskip("verl")
    from omegaconf import OmegaConf
    from streamapd.training import trainer as joint

    trainer = joint.JointTrainer.__new__(joint.JointTrainer)
    trainer.config = OmegaConf.create({
        "actor_rollout_ref": {"actor": {"freeze_vision_tower": True}},
        "trainer": {"total_epochs": 1},
    })
    trainer.tokenizer = mock_tokenizer()
    trainer.global_steps = 0
    trainer.total_training_steps = 338
    trainer.steps_per_epoch = 338
    trainer.actor_rollout_wg = SimpleNamespace(workers=[])
    trainer.checkpoint_manager = SimpleNamespace(update_weights=lambda step: None)
    monkeypatch.setattr(joint.ray, "get", lambda values: values)
    trainer.on_init_end()
    assert trainer.total_training_steps == 338
    assert trainer.config.trainer.total_epochs == 1


def test_max_updates_exceeding_one_epoch_completes_and_saves_final_step(monkeypatch):
    pytest.importorskip("verl")
    from omegaconf import OmegaConf
    from streamapd.training import trainer as joint
    from verl.trainer.ppo.v1 import trainer_base as native

    trainer = joint.JointTrainer.__new__(joint.JointTrainer)
    trainer.config = OmegaConf.create({
        "streamapd": {"max_updates": 500},
        "actor_rollout_ref": {"actor": {"freeze_vision_tower": True, "optim": {"total_training_steps": 500}}},
        "trainer": {
            "project_name": "test", "experiment_name": "multi-epoch", "logger": [],
            "val_before_train": False, "total_epochs": 1, "save_freq": 50,
            "test_freq": -1, "rollout_data_dir": None, "total_training_steps": 500,
        },
        "global_profiler": {"steps": None},
    })
    trainer.tokenizer = mock_tokenizer()
    trainer.global_steps = 0
    trainer.total_training_steps = 500
    trainer.steps_per_epoch = 338
    trainer.actor_rollout_wg = SimpleNamespace(workers=[])
    trainer.checkpoint_manager = SimpleNamespace(update_weights=lambda step: None)
    monkeypatch.setattr(joint.ray, "get", lambda values: values)

    saved, logged = [], []
    trainer.step = lambda metrics, timing: SimpleNamespace(keys=[str(trainer.global_steps)], partition_id="train")
    trainer._save_checkpoint = lambda: saved.append(trainer.global_steps)
    trainer._reissue_inflight_prompts = lambda: None
    trainer._consume_sync_metrics = lambda: {}
    trainer._compute_metrics = lambda *args, **kwargs: None
    trainer._start_profiling = lambda: None
    trainer._stop_profiling = lambda: None
    trainer._shutdown_dump_executor = lambda: None
    trainer.on_train_begin = lambda: None
    trainer.on_step_begin = lambda: None
    monkeypatch.setattr(native, "Tracking", lambda **kwargs: SimpleNamespace(log=lambda data, step: logged.append(step)))
    monkeypatch.setattr(native, "ValidationGenerationsLogger", lambda **kwargs: object())
    monkeypatch.setattr(native, "DapoFilteredRewardTableLogger", lambda **kwargs: object())
    monkeypatch.setattr(native, "SkipManager", SimpleNamespace(init=lambda cfg: None, set_step=lambda step: None))
    monkeypatch.setattr(native.tq, "kv_clear", lambda **kwargs: None)
    monkeypatch.setattr(native, "tqdm", lambda **kwargs: SimpleNamespace(update=lambda count: None, close=lambda: None))

    trainer.on_init_end()
    assert trainer.config.trainer.total_epochs == 2
    trainer.fit(agent_loop_manager=None)
    assert logged == list(range(1, 501))
    assert saved[-1] == 500

    trainer.steps_per_epoch = 0
    with pytest.raises(ValueError, match="full training batch"):
        trainer.on_init_end()
