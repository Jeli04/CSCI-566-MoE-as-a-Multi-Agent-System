#!/bin/bash
#SBATCH --job-name=ae_random_edit
#SBATCH --partition=nlp_hiprio
#SBATCH --account=robinjia_875
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:rtxa6000:1
#SBATCH --time=2-00:00:00
#SBATCH --output=slurm_logs/%j.out
#SBATCH --error=slurm_logs/%j.err

set -euo pipefail
cd "${PROJECT_DIR:-${SLURM_SUBMIT_DIR:?Submit from the experiment directory}}"
export HF_HOME="${HF_HOME:-$PWD/.cache/huggingface}"
export TOKENIZERS_PARALLELISM=false

if [[ ! -f emo_bench.py ]]; then
    echo "Error: $PWD is not the EMO experiment directory. Submit from the directory containing emo_bench.py." >&2
    exit 1
fi
EMO_PYTHON="${PYTHON_BIN:-$PWD/.venv/bin/python}"
if [[ ! -x "$EMO_PYTHON" ]]; then
    echo "Error: Python interpreter not found: $EMO_PYTHON" >&2
    echo 'Run bash scripts/setup.sh on a node with internet access, then resubmit.' >&2
    echo 'Or set PYTHON_BIN to the absolute Python path of an environment with requirements.txt installed.' >&2
    exit 1
fi
"$EMO_PYTHON" - <<'PY'
import sys
from importlib.metadata import PackageNotFoundError, version
try:
    for package in ('torch', 'accelerate', 'transformers'):
        installed = version(package)
        if package == 'transformers' and installed != '4.57.1':
            raise RuntimeError(f'transformers==4.57.1 required; found {installed}')
except (PackageNotFoundError, RuntimeError) as error:
    sys.exit(f'Environment incomplete: {error}. Run bash scripts/setup.sh before resubmitting.')
PY

"$EMO_PYTHON" emo_bench.py generate \
    --model "${MODEL_ID:-allenai/Emo_1b14b_1T}" \
    --limit "${LIMIT:-20}" \
    --output "runs/emo-${SLURM_JOB_ID}" "$@"
