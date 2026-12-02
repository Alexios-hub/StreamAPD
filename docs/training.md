# StreamAPD Training

StreamAPD distills StreamAgent behavior into an end-to-end streaming student built on [verl](https://github.com/verl-project/verl). The student learns when to emit `</Response>` or `</Silence>` via cross-entropy and aligns its response distribution with a frozen teacher via top-20 Jensen–Shannon divergence (JSD).

## 1. Environment Setup

Training builds on verl at commit `1d367a4f459a43768f76312c0d3430a99ec46b8c` with the StreamAPD compatibility patch (`streamapd/training/patches/verl.patch`). Install `uv`, then run from the repository root:

```bash
bash scripts/setup_training.sh
source third_party/verl/.venv/bin/activate
```

This checks out verl under `third_party/verl`, applies the patch, creates a Python 3.12 environment with FSDP and vLLM support, and installs `streamapd` in editable mode. Use the same environment and shared filesystem paths across all training nodes.

## 2. Initialize Decision Tokens

Download the base Hugging Face checkpoint locally and initialize the two decision tokens (`</Silence>` and `</Response>`):

```bash
streamapd-init \
  --model checkpoints/Qwen3.5-9B \
  --preset qwen3.5-9b \
  --output checkpoints/Qwen3.5-9B-decision
```

Supported presets are `qwen3-vl-8b`, `qwen3.5-9b`, and `qwen3.5-4b`. Each added token's input embedding and output-head row are initialized semantically from the base model's vocabulary (`Response` for `</Response>`; ` silence` for `</Silence>` on Qwen3-VL-8B, and the mean of the `Silence` subtoken embeddings on Qwen3.5). The resolved token IDs are written to `state_tokens.json` inside the output directory. The frozen teacher uses the unmodified base checkpoint.

## 3. Prepare Training Data

Each row in the training JSONL corresponds to one supervision position extracted from a StreamAgent trajectory, containing the student's multi-turn streaming context, ordered video frames, decision label, and the teacher's evidence-conditioned context:

| Field | Description |
| :--- | :--- |
| `id`, `session_id`, `question_id`, `task_type` | Sample, session, request, and task identifiers |
| `question_time`, `observation_time` | Request and observation timestamps in seconds |
| `messages`, `images`, `frames` | Student conversation history and ordered frame paths/timestamps |
| `teacher_messages`, `teacher_images`, `teacher_image_indices` | Evidence-conditioned teacher context mapped onto the student frame pool |
| `state`, `state_target_ids` | Decision label (`Response` or `Silence`) and expected target token IDs |
| `prompt_tokens` | Optional precomputed student and teacher prompt token lengths |

Validate the JSONL and export portable relative frame paths with:

```bash
streamapd-prepare-data \
  --input /path/to/annotated/train.jsonl \
  --output data/qwen3.5-9b/train.jsonl \
  --media-root /path/to/frames
```

This verifies timestamps, image placeholders, and frame files, exports paths relative to `--media-root`, and writes summary statistics to `train.stats.json`.

During training, loss is applied only to the current turn's output while prior turns serve as context:
- **`Response` positions**: the student receives the `</Response>` decision supervision, rolls out an answer online from its streaming context, and matches the frozen teacher's top-20 next-token distribution computed over the teacher's evidence-conditioned context.
- **`Silence` positions**: the target is `</Silence>` followed immediately by the end-of-turn token (`<|im_end|>`).

## 4. Launch Training

Start a Ray cluster across your training nodes (for example, 4 nodes × 8 GPUs: 3 student nodes and 1 frozen teacher node).

On the head node:

```bash
ray start --head --port=6379 --num-gpus=8
```

On each worker node:

```bash
ray start --address=HEAD_IP:6379 --num-gpus=8
```

Launch training from the head node:

```bash
streamapd-train \
  --model qwen3.5-9b \
  --data data/qwen3.5-9b/train.jsonl \
  --media-root /path/to/frames \
  --student checkpoints/Qwen3.5-9B-decision \
  --teacher checkpoints/Qwen3.5-9B \
  --output outputs/qwen3.5-9b \
  --student-nodes 3 --teacher-nodes 1 --gpus-per-node 8 \
  --ray-address auto
```

Useful options:
- `--full-schedule`: train through the full cosine horizon (`338` updates for `qwen3.5-9b`, `362` for `qwen3-vl-8b` and `qwen3.5-4b`) instead of stopping at the 200-update default.
- `--max-updates N`: override the number of optimizer updates.
- `--schedule-steps N`: override the cosine learning-rate schedule horizon.
- `--resume-from PATH`: resume from a saved `global_step_*` checkpoint directory.
- `--wandb`: enable Weights & Biases logging in addition to console logs.
- `--print-config`: print the resolved YAML config without starting Ray.

### Training Configuration

| Setting | Value |
| :--- | :--- |
| Objective | Decision-token CE + Silence EOS CE + top-20 JSD on sampled response tokens |
| Loss aggregation | Token-mean over active response tokens |
| Global batch size / rollouts per sample | 60 / 1 |
| Default optimizer updates | 200 (cosine horizon: 338 for 9B, 362 for VL-8B and 4B) |
| Learning rate | Cosine decay from `1e-6` to `1e-7`, 0 warmup steps |
| Frozen modules | Vision encoder and multimodal projector |
| Distributed strategy | FSDP2 with Ulysses sequence parallelism (`sp=4`) |
| Rollout sampling | Temperature `1.0`, `top_p=1.0`, `top_k=-1`, thinking disabled |
| Max response length | 512 answer tokens after the decision token |
| Checkpoint frequency | Every 50 optimizer updates and at the final update |

Stopping early with `--max-updates` keeps the cosine learning-rate trajectory defined by `--schedule-steps`.

## 5. Evaluate Checkpoints

Hugging Face checkpoints are exported under:

```text
outputs/qwen3.5-9b/checkpoints/global_step_200/actor/huggingface/
```

Serve the checkpoint with vLLM and evaluate with `streamapd-eval`:

```bash
bash scripts/serve.sh outputs/qwen3.5-9b/checkpoints/global_step_200/actor/huggingface

streamapd-eval ovo \
  --data-root data/OVO-Bench \
  --checkpoint outputs/qwen3.5-9b/checkpoints/global_step_200/actor/huggingface \
  --base-url http://localhost:8000/v1 \
  --output results/qwen3.5-9b/ovo
```

See [Dataset Preparation](datasets.md) for benchmark layouts and evaluation commands.
