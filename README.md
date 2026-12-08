<h1 align="center">
  <img src="assets/streamapd-logo.png" alt="StreamAPD logo" width="40" align="absmiddle">&nbsp;StreamAPD: Self-Improving Offline Video LLMs for Online Interaction via Agentic Policy Distillation
</h1>

<p align="center">
  <a href="https://scholar.google.com/citations?user=GcgqbCUAAAAJ">Hongbo Liu</a><sup>1</sup>,
  <a href="https://scholar.google.com/citations?user=WRGF9B8AAAAJ">Peixian Chen</a><sup>2</sup>,
  <a href="https://scholar.google.com/citations?user=Bd6y_UsAAAAJ">Kai Zou</a><sup>3</sup>,
  <a href="https://scholar.google.com/citations?user=0dkD_dcAAAAJ">Dian Zheng</a><sup>4</sup>,
  <a href="https://scholar.google.com/citations?user=upIfQ-8AAAAJ">Xiaozhe Li</a><sup>1</sup>,
  <a href="https://scholar.google.com/citations?user=Ch_d6DwAAAAJ">Zican Hu</a><sup>5</sup>,<br>
  <a href="https://scholar.google.com/citations?user=rQbW67AAAAAJ">Peiyuan Zhang</a><sup>6</sup>,
  <a href="https://scholar.google.com/citations?user=C941xtsAAAAJ">Mengdan Zhang</a><sup>2</sup>,
  <a href="https://scholar.google.com/citations?user=N_0VdSwAAAAJ">Sihan Liu</a><sup>2</sup>,
  <a href="https://scholar.google.com/citations?user=3to3lqMAAAAJ">Wei Liu</a><sup>2</sup>,
  <a href="">Weibo Gu</a><sup>2</sup>,
  <a href="https://scholar.google.com/citations?user=UQK70JoAAAAJ">Shengjie Zhao</a><sup>1,&dagger;</sup>
</p>

<p align="center">
  <sup>1</sup>Tongji University &middot; <sup>2</sup>Tencent Youtu Lab &middot; <sup>3</sup>Tencent TEG<br>
  <sup>4</sup>The Chinese University of Hong Kong &middot; <sup>5</sup>Nanjing University &middot; <sup>6</sup>Shanghai Jiao Tong University<br>
  <sub><sup>&dagger;</sup>Corresponding author</sub>
</p>

<p align="center">
  <a href="https://alexios-hub.github.io/StreamAPD-Page/"><img src="https://img.shields.io/badge/Project-Page-0A66C2?style=flat-square&logo=googlechrome&logoColor=white" alt="Project Page"></a>
  <a href="https://arxiv.org/abs/2612.11333"><img src="https://img.shields.io/badge/Paper-arXiv-B31B1B?style=flat-square&logo=arxiv" alt="Paper"></a>
  <a href="https://huggingface.co/collections/Alexislhb/streamapd-6b10000c3fd2eff571290328"><img src="https://img.shields.io/badge/Model-Hugging_Face-FFD21E?style=flat-square&logo=huggingface&logoColor=black" alt="Model"></a>
</p>

---

## 🔥 News

- **[2026/12]** Our [paper](https://arxiv.org/abs/2612.11333) is now available on arXiv.
- **[2026/12]** Released StreamAPD training code and configs for Qwen3-VL-8B, Qwen3.5-9B, and Qwen3.5-4B.
- **[2026/11]** Released StreamAPD & StreamAgent inference code and the evaluation suite covering 9 streaming video benchmarks reported in the paper.

## 💡 Overview

Strong offline video understanding in MLLMs does not naturally translate into effective **real-time streaming interaction**, largely due to two behavioral gaps:

1. **Intent Mismatch**: Streaming queries are anchored to the *present moment* (or occasionally recall earlier events), whereas offline MLLMs treat the entire observed video uniformly and are easily distracted by past actions.
2. **Proactive Mismatch**: Offline MLLMs exhibit an *"always speak"* bias, lacking the ability to stay silent while watching a video stream until a requested event actually occurs.

To bridge both gaps without architectural modifications, external memory modules, or annotations from stronger proprietary models, we propose a two-step self-improving paradigm:

- **StreamAgent**: Structures an offline MLLM around intent routing, current-first visual verification, and proactive timing.
- **StreamAPD (Agentic Policy Distillation)**: Uses StreamAgent on the *same* base model as teacher to distill this multi-step behavior into end-to-end weights with two added decision tokens (`</Response>` and `</Silence>`).

Across **9 streaming benchmarks** and **3 MLLM backbones**, StreamAPD matches or outperforms both StreamAgent and dedicated online MLLMs (up to **+13.13** Overall and **+28.40** on StreamingBench Proactive), while preserving offline video understanding and achieving a **2.25×** inference speedup over StreamAgent on IPIBench.

## 🚀 Quick Start

### 1. Installation

Requires Python 3.11+ (`PyTorch 2.10`, `Transformers >= 5.12.1`, `vLLM >= 0.29.0`):

```bash
pip install -e ".[serve]"
```

### 2. Start the vLLM Server

Download [**StreamAPD-9B**](https://huggingface.co/Alexislhb/StreamAPD-9B) (also available: [StreamAPD-8B](https://huggingface.co/Alexislhb/StreamAPD-8B), [StreamAPD-4B](https://huggingface.co/Alexislhb/StreamAPD-4B), or the full [Hugging Face Collection](https://huggingface.co/collections/Alexislhb/streamapd-6b10000c3fd2eff571290328)) to `checkpoints/StreamAPD-9B` and launch the server:

```bash
bash scripts/serve.sh checkpoints/StreamAPD-9B
```

### 3. Demo

```bash
streamapd-demo \
  --checkpoint checkpoints/StreamAPD-9B \
  --video examples/goalkeeper_save.mp4 \
  --question 'When the goalkeeper makes a diving save, output "Diving save by goalkeeper".'
```

To run **StreamAgent** on a base model (`SERVED_MODEL_NAME=qwen3.5-9b bash scripts/serve.sh Qwen/Qwen3.5-9B`), add `--mode agent`:

```bash
streamapd-demo \
  --mode agent \
  --checkpoint Qwen/Qwen3.5-9B \
  --model qwen3.5-9b \
  --video examples/goalkeeper_save.mp4 \
  --question 'When the goalkeeper makes a diving save, output "Diving save by goalkeeper".'
```

## 🧑‍🏫 Training

StreamAPD trains on StreamAgent-annotated trajectories using decision-token cross-entropy and top-20 Jensen–Shannon divergence (JSD) answer distillation from a frozen teacher, with the visual encoder and multimodal projector frozen.

Follow [docs/training.md](docs/training.md) to set up the verl training environment, initialize decision tokens (`streamapd-init`), and prepare the training JSONL (`streamapd-prepare-data`). On a 4-node Ray cluster (8 GPUs per node), launch training with:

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

See the [training guide](docs/training.md) for full configuration details, schedule options, and checkpoint evaluation.

## 📊 Evaluation

Prepare the datasets following [docs/datasets.md](docs/datasets.md), then run evaluation with `streamapd-eval`:

```bash
streamapd-eval ovo \
  --data-root data/OVO-Bench \
  --checkpoint checkpoints/StreamAPD-9B \
  --base-url http://localhost:8000/v1 \
  --output results/ovo
```

| Category | Benchmark | Command |
| :--- | :--- | :--- |
| **Perception & Memory** | [OVO-Bench](https://github.com/JoeLeelyf/OVO-Bench) | `streamapd-eval ovo` |
| | [StreamingBench](https://github.com/THUNLP-MT/StreamingBench) (Real-Time) | `streamapd-eval sb-real` |
| | [OVBench](https://github.com/MCG-NJU/VideoChat-Online) | `streamapd-eval ovbench` |
| | [ODVBench](https://github.com/MCG-NJU/StreamForest) | `streamapd-eval odvbench` |
| **Proactive Response** | [StreamingBench](https://github.com/THUNLP-MT/StreamingBench) (Proactive) | `streamapd-eval sb-pro` |
| | [PhoStream](https://github.com/Lucky-Lance/PhoStream) | `streamapd-eval phostream` |
| | [OmniMMI](https://github.com/OmniMMI/OmniMMI) | `streamapd-eval omnimmi` |
| | [ViSpeak-Bench](https://github.com/HumanMLLM/ViSpeak-Bench) | `streamapd-eval vispeak` |
| | [SPOT-Bench](https://github.com/dibschat/SPOT-Bench) | `streamapd-eval spot` |
| | [IPIBench](https://github.com/lijinzhao30/IPI) | `streamapd-eval ipibench` |

- **StreamAgent Evaluation**: add `--mode agent` (prompt presets in [`streamapd/agent/prompts.py`](streamapd/agent/prompts.py) are auto-detected from `--checkpoint`/`--model`, or customized via `--agent-preset` and `--agent-prompts`).
- **LLM Judge** (`phostream`, `omnimmi`, `vispeak`, `spot`): set `JUDGE_BASE_URL` and `JUDGE_MODEL` (e.g., `Qwen3.8-27B`) to an OpenAI-compatible judge endpoint.
- **Multi-GPU Parallelism**: pass `--shard <i> --num-shards <N>` across workers sharing the same `--output` directory, then run with `--score-only` to aggregate the final summary.

## 📝 Citation

```bibtex
@misc{liu2026streamapdselfimprovingofflinevideo,
  title={StreamAPD: Self-Improving Offline Video LLMs for Online Interaction via Agentic Policy Distillation},
  author={Hongbo Liu and Peixian Chen and Kai Zou and Dian Zheng and Xiaozhe Li and Zican Hu and Peiyuan Zhang and Mengdan Zhang and Sihan Liu and Wei Liu and Weibo Gu and Shengjie Zhao},
  year={2026},
  eprint={2612.11333},
  archivePrefix={arXiv},
  primaryClass={cs.CV},
  url={https://arxiv.org/abs/2612.11333},
}
```
