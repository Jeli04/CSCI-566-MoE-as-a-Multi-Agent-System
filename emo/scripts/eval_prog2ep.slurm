#!/bin/bash
#SBATCH --job-name=eval_prog2ep
#SBATCH --partition=nlp_hiprio
#SBATCH --account=robinjia_875
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:rtxa6000:1
#SBATCH --time=10:00:00
#SBATCH --array=0-8
#SBATCH --output=slurm_logs/%A_%a.out
#SBATCH --error=slurm_logs/%A_%a.err

# Evaluate the EMO 6/18 checkpoints after 2 more Programmer-only epochs (job 7166207), one model x
# benchmark per task, with the settings of the original 6/18 evals so the numbers compare directly:
#   cf  = Codeforces, 139 held-out problems, official plan + Tester (scripts/eval_c6p18.slurm)
#   own = the same, model writes its own plan (scripts/eval_own_plan.sh)
#   he  = HumanEval, free routing (scripts/eval_c6p18.slurm);  fix = HumanEvalFix-Python, free routing
# Baselines (before the extra epochs): runs/cf-eval-le1200-editorial-tester-c6p18-local-20261114,
# runs/cf-eval-le1200-ownplan-tester-c6p18-local-20261114, runs/humaneval-c6p18-local-20261114,
# runs/humanevalfix-7064079/emo-{pools,control}-c6p18.
module purge
module load usc        # gcc/13.3.0 + python/3.11.9; the scoring step's python3 needs its pyarrow
set -euo pipefail
cd "${PROJECT_DIR:-${SLURM_SUBMIT_DIR:?Submit from the experiment directory}}"
export HF_HOME="${HF_HOME:-/scratch2/$USER/hf_cache}"
export TOKENIZERS_PARALLELISM=false
EMO_PYTHON="${PYTHON_BIN:-$PWD/.venv/bin/python}"
D=runs/role-train-pools-c6p18-prog2ep-7166207     # teams 6/18 + 2 Programmer-only epochs
C=runs/role-train-control-c6p18-prog2ep-7166207   # control 6/18 + 2 Programmer-only epochs
# bench name run routing
TASKS=(
    "cf  dpools_pools  $D pools"
    "cf  dpools_free   $D free"
    "cf  ccontrol_free $C free"
    "own dpools_pools  $D pools"
    "own ccontrol_free $C free"
    "he  dpools_free   $D free"
    "he  ccontrol_free $C free"
    "fix dpools_free   $D free"
    "fix ccontrol_free $C free"
)
read -r BENCH NAME RUN MODE <<< "${TASKS[$SLURM_ARRAY_TASK_ID]}"
for f in "$RUN/routers_final.pt" "$RUN/adapters_final.pt" "$D/pools.json"; do
    [[ -f "$f" ]] || { echo "Error: $f missing" >&2; exit 1; }
done
TAG="c6p18-prog2ep-${SLURM_ARRAY_JOB_ID}"

case "$BENCH" in
    cf|own)
        PLAN=$([[ "$BENCH" == cf ]] && echo editorial || echo model)
        KIND=$([[ "$BENCH" == cf ]] && echo editorial || echo ownplan)
        OUT="runs/cf-eval-le1200-${KIND}-tester-${TAG}/$NAME"
        mkdir -p "$(dirname "$OUT")"
        "$EMO_PYTHON" codeforces_eval.py generate --output "$OUT" --local-files-only --plan-source $PLAN --tester \
            --pools $D/pools.json --configs "$NAME:$RUN/routers_final.pt:$MODE:$RUN/adapters_final.pt"
        python3 codeforces_eval.py score --run "$OUT" --workers 8 ;;
    he|fix)
        if [[ "$BENCH" == he ]]; then OUT="runs/humaneval-${TAG}/$NAME"; PROBLEMS=()
        else OUT="runs/humanevalfix-${TAG}/$NAME"; PROBLEMS=(--problems data/humanevalfix_python.jsonl); fi
        mkdir -p "$(dirname "$OUT")"
        "$EMO_PYTHON" emo_bench.py generate "${PROBLEMS[@]}" --limit 0 --local-files-only --output "$OUT" \
            --router-weights "$RUN/routers_final.pt" --adapters "$RUN/adapters_final.pt"
        unshare -rn "$EMO_PYTHON" emo_bench.py evaluate --run "$OUT" ;;
esac
echo EVAL_PROG2EP_DONE "$BENCH" "$NAME"
