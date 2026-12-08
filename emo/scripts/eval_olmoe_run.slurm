#!/bin/bash
#SBATCH --job-name=olmoe_eval_run
#SBATCH --partition=nlp_hiprio
#SBATCH --account=robinjia_875
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:rtxa6000:1
#SBATCH --time=24:00:00
#SBATCH --array=0-2
#SBATCH --output=slurm_logs/%A_%a.out
#SBATCH --error=slurm_logs/%A_%a.err

# Evaluate one OLMoE role-pool training run (RUN=runs/role-train-...) with the protocol of
# scripts/eval_olmoe_split.slurm: task 0 Codeforces with pools locked, 1 Codeforces free routing,
# 2 HumanEval free routing. Controls/originals for comparison are in runs/*-olmoe-7067939.
module purge
module load usc        # gcc/13.3.0 + python/3.11.9; the scoring step's python3 needs its pyarrow
set -euo pipefail
cd "${PROJECT_DIR:-${SLURM_SUBMIT_DIR:?Submit from the experiment directory}}"
export HF_HOME="${HF_HOME:-/scratch2/$USER/hf_cache}"
export TOKENIZERS_PARALLELISM=false
EMO_PYTHON="${PYTHON_BIN:-$PWD/.venv/bin/python}"
MODEL_ID=allenai/OLMoE-1B-7B-0125
REV=9b0c1aa87e34a20052389dce1f0cf01da783f654
RUN="${RUN:?Set RUN=runs/role-train-...}"
for f in "$RUN/routers_final.pt" "$RUN/adapters_final.pt" "$RUN/pools.json"; do
    [[ -f "$f" ]] || { echo "Error: $f missing" >&2; exit 1; }
done
TAG=$(basename "$RUN" | sed 's/^role-train-//')

case "$SLURM_ARRAY_TASK_ID" in
    0|1)
        MODE=$([[ "$SLURM_ARRAY_TASK_ID" == 0 ]] && echo pools || echo free)
        OUT="runs/cf-eval-le1200-editorial-tester-${TAG}-${MODE}-${SLURM_ARRAY_JOB_ID}"
        "$EMO_PYTHON" codeforces_eval.py generate --model $MODEL_ID --revision $REV --output "$OUT" --local-files-only \
            --plan-source editorial --tester --pools "$RUN/pools.json" \
            --configs "dpools_${MODE}:$RUN/routers_final.pt:$MODE:$RUN/adapters_final.pt"
        python3 codeforces_eval.py score --run "$OUT" --workers 8 ;;
    2)
        OUT="runs/humaneval-${TAG}-${SLURM_ARRAY_JOB_ID}"
        "$EMO_PYTHON" emo_bench.py generate --model $MODEL_ID --revision $REV --limit 0 --local-files-only \
            --output "$OUT" --router-weights "$RUN/routers_final.pt" --adapters "$RUN/adapters_final.pt"
        unshare -rn "$EMO_PYTHON" emo_bench.py evaluate --run "$OUT" ;;
esac
echo OLMOE_EVAL_DONE "$TAG" "$SLURM_ARRAY_TASK_ID"
