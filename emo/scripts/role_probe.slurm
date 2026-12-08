#!/bin/bash
#SBATCH --job-name=emo_role_probe
#SBATCH --partition=nlp_hiprio
#SBATCH --account=robinjia_875
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:rtxa6000:1
#SBATCH --time=08:00:00
#SBATCH --output=slurm_logs/%j.out
#SBATCH --error=slurm_logs/%j.err

set -euo pipefail
cd "${PROJECT_DIR:-${SLURM_SUBMIT_DIR:?Submit from the experiment directory}}"
# EMO's FP32 checkpoint is ~54 GB; keep it on scratch rather than in /project2.
export HF_HOME="${HF_HOME:-/scratch2/$USER/hf_cache}"
export TOKENIZERS_PARALLELISM=false
mkdir -p "$HF_HOME"

if [[ ! -f role_probe.py ]]; then
    echo "Error: $PWD is not the EMO experiment directory. Submit from the directory containing role_probe.py." >&2
    exit 1
fi
# DATA=data/codereviewer_py.jsonl (Reviewer/Fixer) or data/codecontests_roles.jsonl (Planner/Programmer/Tester).
DATA="${DATA:-data/codereviewer_py.jsonl}"
if [[ ! -f "$DATA" ]]; then
    echo "Error: $DATA missing. Build it with role_probe.py prepare or prepare-codecontests." >&2
    exit 1
fi
EMO_PYTHON="${PYTHON_BIN:-$PWD/.venv/bin/python}"
if [[ ! -x "$EMO_PYTHON" ]]; then
    echo "Error: Python interpreter not found: $EMO_PYTHON" >&2
    echo 'Run bash scripts/setup.sh on a node with internet access, then resubmit.' >&2
    exit 1
fi

# MODEL_ID=allenai/OLMoE-1B-7B-0125 NAME=olmoe-codecontests_roles probes OLMoE instead (pass --pool-sizes).
"$EMO_PYTHON" role_probe.py probe \
    --data "$DATA" \
    --model "${MODEL_ID:-allenai/Emo_1b14b_1T}" \
    --n-select "${N_SELECT:-300}" \
    --n-eval "${N_EVAL:-400}" \
    --max-tokens "${MAX_TOKENS:-2048}" \
    --output "runs/role-probe-${NAME:-$(basename "$DATA" .jsonl)}-${SLURM_JOB_ID}" "$@"
