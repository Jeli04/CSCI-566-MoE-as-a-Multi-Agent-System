#!/bin/bash
# Build the Qwen3.5 baseline environment. Run once on a node with internet
# access before submitting. Separate from .venv because EMO pins
# transformers==4.57.1, which cannot load Qwen3.5.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export HF_HOME="${HF_HOME:-$PWD/.cache/huggingface}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$PWD/.cache/uv}"
mkdir -p slurm_logs

if command -v uv >/dev/null 2>&1; then
    if [[ ! -x .venv-qwen/bin/python ]]; then
        uv venv --python "${BOOTSTRAP_PYTHON:-3.11}" .venv-qwen
    fi
    uv pip install --python .venv-qwen/bin/python -r requirements-qwen.txt
else
    if [[ ! -x .venv-qwen/bin/python ]]; then
        "${BOOTSTRAP_PYTHON:-python3.11}" -m venv .venv-qwen
    fi
    .venv-qwen/bin/python -m pip install -r requirements-qwen.txt
fi
# Shares data/humaneval.jsonl with the EMO run; no-op if setup.sh already ran.
.venv-qwen/bin/python emo_bench.py prepare
echo 'Setup complete. Submit with: sbatch scripts/qwen_baseline.slurm'
