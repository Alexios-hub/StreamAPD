# Dataset Preparation

Download each benchmark from its official repository and organize under `data/`:

| Benchmark | Official Repository | Default `--data-root` |
| :--- | :--- | :--- |
| OVO-Bench | [JoeLeelyf/OVO-Bench](https://github.com/JoeLeelyf/OVO-Bench) | `data/OVO-Bench` |
| StreamingBench | [THUNLP-MT/StreamingBench](https://github.com/THUNLP-MT/StreamingBench) | `data/StreamingBench` |
| OVBench | [MCG-NJU/VideoChat-Online](https://github.com/MCG-NJU/VideoChat-Online) | `data/OVBench` |
| ODVBench | [MCG-NJU/StreamForest](https://github.com/MCG-NJU/StreamForest) | `data/ODVBench` |
| PhoStream | [Lucky-Lance/PhoStream](https://github.com/Lucky-Lance/PhoStream) | `data/PhoStream` |
| OmniMMI | [OmniMMI/OmniMMI](https://github.com/OmniMMI/OmniMMI) | `data/OmniMMI` |
| ViSpeak-Bench | [HumanMLLM/ViSpeak-Bench](https://github.com/HumanMLLM/ViSpeak-Bench) | `data/ViSpeak-Bench` |
| SPOT-Bench | [dibschat/SPOT-Bench](https://github.com/dibschat/SPOT-Bench) | `data/SPOT-Bench` |
| IPIBench | [lijinzhao30/IPI](https://github.com/lijinzhao30/IPI) | `data/IPIBench` |

## Directory Layout

```text
data/
├── OVO-Bench/
│   ├── ovo_bench_new.json
│   └── chunked_videos/<id>.mp4
├── StreamingBench/
│   ├── questions_real.json
│   ├── questions_proactive.json
│   └── videos/*.mp4
├── OVBench/
│   ├── annotations/
│   │   ├── coin.json
│   │   ├── hirest.json
│   │   ├── tao.json
│   │   └── ava.json
│   ├── COIN/
│   ├── hirest/
│   ├── tao/
│   └── AVA/                              # or AVA_RAW/ raw videos
├── ODVBench/
│   ├── ODVbench.json
│   └── <video paths listed in ODVbench.json>
├── PhoStream/
│   ├── phostream_annotations.json
│   └── videos/
├── OmniMMI/
│   ├── action_prediction.json
│   ├── speaker_identification.json
│   ├── multiturn_dependency_reasoning.json
│   ├── dynamic_state_grounding.json
│   ├── proactive_alerting.json
│   ├── videos/
│   └── clips/
├── ViSpeak-Bench/
│   ├── annotations/
│   │   ├── Anomaly_Warning.json
│   │   ├── Gesture_Understanding.json
│   │   ├── Humor_Reaction.json
│   │   ├── Visual_Interruption.json
│   │   ├── Visual_Termination.json
│   │   └── Visual_Wake-Up.json
│   ├── Anomaly_Warning/
│   ├── Gesture_Understanding/
│   ├── Humor_Reaction/
│   ├── Visual_Interrupt/
│   └── Visual_Wake-Up_and_Termination/
├── SPOT-Bench/
│   ├── abd.json
│   ├── pnr.json
│   ├── sqa.json
│   ├── spg.json
│   ├── si.json
│   ├── ui.json
│   └── videos/*.mp4
└── IPIBench/
    ├── Benchmark/<task_group>/<task>.json
    └── Frames/<task_group>/<task>/<sample_id>/<second>.png
```

**Note on `OVBench` annotations:** Copy `coin.json`, `hirest.json`, `tao.json`, and `ava.json` from `lmms-eval-ovbench/lmms_eval/tasks/ovbench_window32/ovbench_anno/json/` in the [VideoChat-Online](https://github.com/MCG-NJU/VideoChat-Online) repository into `data/OVBench/annotations/` (or pass that directory via `--annotation-root`).
