#!/usr/bin/env bash
# Install the training backend and its small StreamAPD compatibility patch.
set -euo pipefail

project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
verl_dir="${1:-$project_dir/third_party/verl}"
revision="1d367a4f459a43768f76312c0d3430a99ec46b8c"
patch_path="$project_dir/streamapd/training/patches/verl.patch"

command -v uv >/dev/null || { echo 'Install uv before running this script.' >&2; exit 1; }
if [[ ! -d "$verl_dir/.git" ]]; then
    git clone https://github.com/verl-project/verl.git "$verl_dir"
    git -C "$verl_dir" checkout "$revision"
fi
if [[ "$(git -C "$verl_dir" rev-parse HEAD)" != "$revision" ]]; then
    echo "Expected verl revision $revision at $verl_dir; use a separate checkout." >&2
    exit 1
fi
if git -C "$verl_dir" apply --reverse --check "$patch_path" 2>/dev/null; then
    echo 'StreamAPD compatibility patch is already applied.'
else
    git -C "$verl_dir" apply --check "$patch_path"
    git -C "$verl_dir" apply "$patch_path"
fi
uv sync --project "$verl_dir" --python 3.12 --extra fsdp --extra vllm
uv pip install --python "$verl_dir/.venv/bin/python" --no-deps -e "$project_dir"
echo "Training environment ready: source $verl_dir/.venv/bin/activate"
