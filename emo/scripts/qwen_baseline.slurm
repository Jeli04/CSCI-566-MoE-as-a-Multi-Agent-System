#!/bin/bash
#SBATCH --job-name=qwen35_humaneval
#SBATCH --partition=nlp_hiprio
#SBATCH --account=robinjia_875
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:rtxa6000:1
#SBATCH --time=1-00:00:00
#SBATCH --output=slurm_logs/%j.out
#SBATCH --error=slurm_logs/%j.err

set -euo pipefail
cd "${PROJECT_DIR:-${SLURM_SUBMIT_DIR:?Submit from the experiment directory}}"
export HF_HOME="${HF_HOME:-$PWD/.cache/huggingface}"
export TOKENIZERS_PARALLELISM=false

if [[ ! -f qwen_baseline.py ]]; then
    echo "Error: $PWD is not the EMO experiment directory. Submit from the directory containing qwen_baseline.py." >&2
    exit 1
fi
QWEN_PYTHON="${PYTHON_BIN:-$PWD/.venv-qwen/bin/python}"
if [[ ! -x "$QWEN_PYTHON" ]]; then
    echo "Error: Python interpreter not found: $QWEN_PYTHON" >&2
    echo 'Run bash scripts/setup_qwen.sh on a node with internet access, then resubmit.' >&2
    echo 'Or set PYTHON_BIN to the absolute Python path of an environment with requirements-qwen.txt installed.' >&2
    exit 1
fi
"$QWEN_PYTHON" - <<'PY'
import sys
from importlib.metadata import PackageNotFoundError, version
try:
    for package in ('torch', 'accelerate', 'transformers'):
        installed = version(package)
        if package == 'transformers' and tuple(int(p) for p in installed.split('.')[:2]) < (5, 2):
            raise RuntimeError(f'transformers>=5.2 required for Qwen3.5; found {installed}')
except (PackageNotFoundError, RuntimeError, ValueError) as error:
    sys.exit(f'Environment incomplete: {error}. Run bash scripts/setup_qwen.sh before resubmitting.')
PY

# MODELS defaults to both baselines; override with e.g. MODELS="0.8b".
read -r -a QWEN_MODELS <<< "${MODELS:-0.8b 2b}"
"$QWEN_PYTHON" qwen_baseline.py generate \
    --models "${QWEN_MODELS[@]}" \
    --limit "${LIMIT:-20}" \
    --output "runs/qwen-${SLURM_JOB_ID}" "$@"
