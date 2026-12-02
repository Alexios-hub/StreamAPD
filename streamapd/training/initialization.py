"""Initialize StreamAPD decision tokens from base model semantic embeddings."""

import argparse
import json
from pathlib import Path
import shutil

from streamapd.protocol import STATE_TOKENS


SILENCE = STATE_TOKENS["Silence"]
RESPONSE = STATE_TOKENS["Response"]
PRESETS = {
    "qwen3-vl-8b": {
        "seeds": {SILENCE: " silence", RESPONSE: "Response"},
        "source_ids": {SILENCE: [21162], RESPONSE: [2582]},
        "state_ids": {SILENCE: 151669, RESPONSE: 151670},
    },
    "qwen3.5-9b": {
        "seeds": {SILENCE: "Silence", RESPONSE: "Response"},
        "source_ids": {SILENCE: [26677, 738], RESPONSE: [2497]},
        "state_ids": {SILENCE: 248077, RESPONSE: 248078},
    },
    "qwen3.5-4b": {
        "seeds": {SILENCE: "Silence", RESPONSE: "Response"},
        "source_ids": {SILENCE: [26677, 738], RESPONSE: [2497]},
        "state_ids": {SILENCE: 248077, RESPONSE: 248078},
    },
}


def infer_preset(config):
    family = config.get("model_type", "")
    text = config.get("text_config", config)
    if family == "qwen3_vl" and text.get("hidden_size") == 4096:
        return "qwen3-vl-8b"
    if family == "qwen3_5":
        if text.get("hidden_size") == 4096:
            return "qwen3.5-9b"
        if text.get("hidden_size") == 2560:
            return "qwen3.5-4b"
    raise ValueError("Select a supported --preset for the base checkpoint")


def prepare_tokenizer(tokenizer, preset):
    """Register decision tokens and resolve their semantic seed token IDs."""
    setting = PRESETS[preset]
    vocab = tokenizer.get_vocab()
    if SILENCE in vocab or RESPONSE in vocab:
        raise ValueError("Base checkpoint already contains decision tokens")
    sources = {}
    for token, text in setting["seeds"].items():
        ids = tokenizer.encode(text, add_special_tokens=False)
        if ids != setting["source_ids"][token]:
            raise ValueError(f"{preset}: unexpected tokenization for {text!r}: {ids}")
        sources[token] = ids
    old_size = len(tokenizer)
    tokenizer.add_special_tokens(
        {"extra_special_tokens": [SILENCE, RESPONSE]},
        replace_extra_special_tokens=False,
    )
    states = {token: tokenizer.convert_tokens_to_ids(token) for token in (SILENCE, RESPONSE)}
    if states != setting["state_ids"] or len(tokenizer) != old_size + 2:
        raise ValueError(f"Unexpected decision token IDs: {states}")
    for token, index in states.items():
        if tokenizer.encode(token, add_special_tokens=False) != [index]:
            raise ValueError(f"Decision token is not atomic: {token}")
    return {
        "preset": preset,
        "state_token_ids": {"Silence": states[SILENCE], "Response": states[RESPONSE]},
        "eos_token_id": tokenizer.eos_token_id,
        "semantic_seed_text": setting["seeds"],
        "semantic_source_ids": sources,
        "old_tokenizer_size": old_size,
        "new_tokenizer_size": len(tokenizer),
    }


def initialize_state_rows(weight, token_ids, source_ids):
    """Initialize each decision token row from one seed row or their float32 mean."""
    import torch

    if max(token_ids.values()) >= weight.shape[0]:
        raise ValueError("Checkpoint embedding table has no reserved rows for decision tokens")
    result = weight.clone()
    with torch.no_grad():
        for token, index in token_ids.items():
            indices = source_ids[token]
            seed = weight[indices[0]] if len(indices) == 1 else weight[indices].float().mean(0).to(weight.dtype)
            result[index].copy_(seed)
    return result


def _load_weight_map(source):
    from safetensors import safe_open

    index_path = source / "model.safetensors.index.json"
    if index_path.is_file():
        return json.loads(index_path.read_text())["weight_map"]
    single_shard = source / "model.safetensors"
    if single_shard.is_file():
        with safe_open(single_shard, framework="pt", device="cpu") as handle:
            return {key: single_shard.name for key in handle.keys()}
    raise FileNotFoundError(f"Expected model.safetensors.index.json or model.safetensors in {source}")


def initialize_checkpoint(model_path, output_path, preset=None, link_unchanged=False):
    """Prepare a Hugging Face checkpoint with initialized decision-token weights."""
    from safetensors import safe_open
    from safetensors.torch import save_file
    from transformers import AutoTokenizer

    source, output = Path(model_path).expanduser().resolve(), Path(output_path).expanduser().resolve()
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")
    config = json.loads((source / "config.json").read_text())
    preset = preset or infer_preset(config)
    if preset not in PRESETS:
        raise ValueError(f"Unsupported preset: {preset}")
    tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True)
    metadata = prepare_tokenizer(tokenizer, preset)
    states = {SILENCE: metadata["state_token_ids"]["Silence"], RESPONSE: metadata["state_token_ids"]["Response"]}
    weight_map = _load_weight_map(source)
    embedding = "model.language_model.embed_tokens.weight"
    keys = [embedding]
    if embedding not in weight_map:
        raise ValueError(f"Missing expected embedding tensor: {embedding}")
    tied = config.get("tie_word_embeddings", config.get("text_config", {}).get("tie_word_embeddings", False))
    if "lm_head.weight" in weight_map:
        keys.append("lm_head.weight")
    elif not tied:
        raise ValueError("Untied checkpoint is missing lm_head.weight")
    edited = {weight_map[key] for key in keys}
    temporary = output.with_name(output.name + ".tmp")
    temporary.mkdir(parents=True, exist_ok=False)
    try:
        for path in source.iterdir():
            if not path.is_file():
                continue
            if path.suffix == ".safetensors":
                if path.name in edited:
                    continue
                if link_unchanged:
                    (temporary / path.name).symlink_to(path.resolve())
                else:
                    shutil.copy2(path, temporary / path.name)
            else:
                shutil.copy2(path, temporary / path.name)
        shapes = {}
        for shard in sorted(edited):
            with safe_open(source / shard, framework="pt", device="cpu") as handle:
                tensors = {key: handle.get_tensor(key) for key in handle.keys()}
                shard_metadata = handle.metadata()
            for key in keys:
                if key in tensors:
                    shapes[key] = list(tensors[key].shape)
                    tensors[key] = initialize_state_rows(tensors[key], states, metadata["semantic_source_ids"])
            save_file(tensors, temporary / shard, metadata=shard_metadata)
            del tensors
        tokenizer.save_pretrained(temporary)
        metadata.update(tied_embeddings=tied, modified_tensors=shapes, vocabulary_resize=False)
        (temporary / "state_tokens.json").write_text(json.dumps(metadata, indent=2) + "\n")
        temporary.rename(output)
    except BaseException:
        shutil.rmtree(temporary)
        raise
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="Local base Hugging Face checkpoint")
    parser.add_argument("--output", type=Path, required=True, help="Output checkpoint directory")
    parser.add_argument("--preset", choices=PRESETS)
    parser.add_argument("--link-unchanged", action="store_true", help="Symlink unchanged weight shards instead of copying them")
    args = parser.parse_args()
    print(json.dumps(initialize_checkpoint(args.model, args.output, args.preset, args.link_unchanged), indent=2))


if __name__ == "__main__":
    main()
