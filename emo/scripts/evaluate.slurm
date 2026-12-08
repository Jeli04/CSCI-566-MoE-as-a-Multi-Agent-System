#!/bin/bash
#SBATCH --job-name=humaneval_score
#SBATCH --partition=nlp_hiprio
#SBATCH --account=robinjia_875
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --output=slurm_logs/%j.out
#SBATCH --error=slurm_logs/%j.err

# Scores one generated run (CPU only). Usage:
#   RUN=runs/qwen-5751432/0.8b sbatch scripts/evaluate.slurm
set -euo pipefail
cd "${PROJECT_DIR:-${SLURM_SUBMIT_DIR:?Submit from the experiment directory}}"

: "${RUN:?Set RUN to the run directory to score, e.g. RUN=runs/qwen-5751432/0.8b}"
if [[ ! -f "$RUN/samples.jsonl" ]]; then
    echo "Error: $RUN/samples.jsonl not found." >&2
    exit 1
fi

module purge

# Scoring needs only the standard library; reuse the project's Python 3.11.
EVAL_PYTHON="${PYTHON_BIN:-$PWD/.venv/bin/python}"
if [[ ! -x "$EVAL_PYTHON" ]]; then
    echo "Error: Python interpreter not found: $EVAL_PYTHON" >&2
    exit 1
fi

"$EVAL_PYTHON" emo_bench.py evaluate --run "$RUN"
