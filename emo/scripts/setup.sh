#!/bin/bash
# Run once on a node with internet access before submitting the GPU job.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export HF_HOME="${HF_HOME:-$PWD/.cache/huggingface}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$PWD/.cache/uv}"
mkdir -p slurm_logs

if command -v uv >/dev/null 2>&1; then
    if [[ ! -x .venv/bin/python ]]; then
        uv venv --python "${BOOTSTRAP_PYTHON:-3.11}" .venv
    fi
    uv pip install --python .venv/bin/python -r requirements.txt
else
    if [[ ! -x .venv/bin/python ]]; then
        "${BOOTSTRAP_PYTHON:-python3.11}" -m venv .venv
    fi
    .venv/bin/python -m pip install -r requirements.txt
fi
.venv/bin/python emo_bench.py prepare
echo 'Setup complete. Submit with: sbatch scripts/generate.slurm'
