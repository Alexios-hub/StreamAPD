"""Package a clean Hugging Face inference checkpoint for StreamAPD."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import struct


FILES = ("config.json", "processor_config.json", "tokenizer_config.json",
         "tokenizer.json", "chat_template.jinja", "model.safetensors.index.json")

MODEL_CARD_TEMPLATE = """---
library_name: transformers
license: apache-2.0
base_model: Qwen/Qwen3.5-9B
pipeline_tag: image-text-to-text
tags:
  - video-llm
  - streaming-video
  - multimodal
  - proactive-interaction
---

# {model_name}

**{model_name}** is an online streaming video-language model adapted from [{base_model}](https://huggingface.co/{base_model}) via **Agentic Policy Distillation (StreamAPD)** (*Self-Improving Offline Video LLMs for Online Interaction via Agentic Policy Distillation*).

Without architectural modifications, external stronger teacher annotations, or extra memory modules, {model_name} extends the base model vocabulary with two special decision tokens so that it jointly decides **when to speak** and **what to answer** in a single autoregressive pass:

| Decision Token | Token ID | Behavior |
| :--- | :---: | :--- |
| `</Silence>` | `{silence_id}` | Remain silent and continue observing incoming video frames |
| `</Response>` | `{response_id}` | Respond immediately with the answer text that follows |

## Highlights

- **Strong Streaming Perception, Memory, and Proactive Timing**: Improves `Qwen3.5-9B` Overall score across 9 streaming video benchmarks from **35.70** to **48.84 (+13.13)**, including **66.33** on OVO-Bench, **88.36** on StreamingBench Real-Time, **60.17** on OVBench, **63.63** on ODVBench, **55.60 (+28.40)** on StreamingBench Proactive, and **31.09 (+22.20)** on IPIBench.
- **Single-Pass Real-Time Inference**: Replaces multi-step agent calls with a single autoregressive generation pass (`1.00` call/step) that is naturally compatible with prefix KV caching in vLLM.

## Usage with vLLM

Serve the checkpoint with its bundled tokenizer, processor, and chat template (keep `skip_special_tokens=False` and `return_token_ids=True` when parsing decision tokens):

```bash
python -m vllm.entrypoints.openai.api_server \\
  --model /path/to/{model_name} \\
  --served-model-name streamapd-9b \\
  --dtype bfloat16 --generation-config vllm \\
  --max-model-len 65536 \\
  --limit-mm-per-prompt '{{"image":768,"video":0}}' \\
  --chat-template-content-format openai
```

See the **StreamAPD** GitHub repository for the streaming video demo (`streamapd-demo`) and unified evaluation suite (`streamapd-eval`) across all nine benchmarks.

## License

Weights and configuration are distributed under the [Apache-2.0](LICENSE) license, inheriting from [{base_model}](https://huggingface.co/{base_model}).
"""


def digest(path):
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--model-name", default="StreamAPD-9B", help="Public Hugging Face model name")
    p.add_argument("--base-license", type=Path, required=True)
    p.add_argument("--hardlink", action="store_true", help="Hardlink shards when on the same filesystem")
    args = p.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        p.error("Output directory must be empty; existing model files are never overwritten")
    from transformers import AutoProcessor, AutoTokenizer
    from streamapd.protocol import state_token_ids
    tokenizer = AutoTokenizer.from_pretrained(args.source, local_files_only=True)
    tokens = state_token_ids(tokenizer)
    AutoProcessor.from_pretrained(args.source, local_files_only=True)
    index = json.loads((args.source / "model.safetensors.index.json").read_text())
    shards = sorted(set(index["weight_map"].values()))
    found = {}
    for name in shards:
        if Path(name).name != name:
            raise ValueError("Unexpected shard path")
        with (args.source / name).open("rb") as handle:
            length = struct.unpack("<Q", handle.read(8))[0]
            header = json.loads(handle.read(length))
        found.update({key: name for key in header if key != "__metadata__"})
    if found != index["weight_map"]:
        raise ValueError("Shard headers and weight index disagree")
    args.output.mkdir(parents=True, exist_ok=True)
    base_model = "Qwen/Qwen3.5-9B"
    manifest = {"model_name": args.model_name, "base_model": base_model,
                "state_token_ids": tokens, "tensor_count": len(found), "files": {}}
    for name in (*FILES, *shards):
        source, dest = args.source / name, args.output / name
        if args.hardlink:
            dest.hardlink_to(source)
        else:
            shutil.copyfile(source, dest)
        manifest["files"][name] = {"bytes": dest.stat().st_size, "sha256": digest(dest)}
        print(name, flush=True)
    shutil.copyfile(args.base_license, args.output / "LICENSE")
    (args.output / "release.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (args.output / "README.md").write_text(MODEL_CARD_TEMPLATE.format(
        model_name=args.model_name,
        base_model=base_model,
        silence_id=tokens["Silence"],
        response_id=tokens["Response"],
    ))
    print(f"Prepared {len(found)} tensors in {len(shards)} shards at {args.output}")


if __name__ == "__main__":
    main()
