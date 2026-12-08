#!/bin/bash
#SBATCH --job-name=olmoe_eval1
#SBATCH --partition=nlp_hiprio
#SBATCH --account=robinjia_875
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:rtxa6000:1
#SBATCH --time=24:00:00
#SBATCH --array=0-8
#SBATCH --output=slurm_logs/%A_%a.out
#SBATCH --error=slurm_logs/%A_%a.err

# Same protocol as scripts/eval_olmoe.slurm, but one model x one benchmark per array task, so each fits the
# time limit and is scored on its own. Fills the gaps left by 7064071 (c20p12, timed out at 12 h unscored)
# and 7064072 (c4p12 HumanEval). OLMoE decoding is ~2 min per Codeforces problem for the original model.
# Scoring runs with no network (unshare -rn).
module purge
module load usc        # gcc/13.3.0 + python/3.11.9; the scoring step's python3 needs its pyarrow
set -euo pipefail
cd "${PROJECT_DIR:-${SLURM_SUBMIT_DIR:?Submit from the experiment directory}}"
export HF_HOME="${HF_HOME:-/scratch2/$USER/hf_cache}"
export TOKENIZERS_PARALLELISM=false
EMO_PYTHON="${PYTHON_BIN:-$PWD/.venv/bin/python}"
MODEL_ID=allenai/OLMoE-1B-7B-0125
REV=9b0c1aa87e34a20052389dce1f0cf01da783f654
D20=runs/role-train-olmoe-pools-c20p12-7025129;  C20=runs/role-train-olmoe-control-c20p12-7025130
D4=runs/role-train-olmoe-pools-c4p12-7025127;    C4=runs/role-train-olmoe-control-c4p12-7025128
# benchmark name routers-run(- = original) routing pools-run
TASKS=(
    "cf original             -    free  $D20"
    "cf c20p12-dpools_pools  $D20 pools $D20"
    "cf c20p12-dpools_free   $D20 free  $D20"
    "cf c20p12-ccontrol_free $C20 free  $D20"
    "he original             -    free  -"
    "he c20p12-dpools_free   $D20 free  -"
    "he c20p12-ccontrol_free $C20 free  -"
    "he c4p12-dpools_free    $D4  free  -"
    "he c4p12-ccontrol_free  $C4  free  -"
)
read -r BENCH NAME RUN MODE POOLS <<< "${TASKS[$SLURM_ARRAY_TASK_ID]}"

if [[ "$BENCH" == cf ]]; then
    OUT="runs/cf-eval-le1200-editorial-tester-olmoe-${SLURM_ARRAY_JOB_ID}/$NAME"
    mkdir -p "$(dirname "$OUT")"
    if [[ "$RUN" == - ]]; then CFG="original:original:free"
    else CFG="${NAME#*-}:$RUN/routers_final.pt:$MODE:$RUN/adapters_final.pt"; fi
    "$EMO_PYTHON" codeforces_eval.py generate --model $MODEL_ID --revision $REV --output "$OUT" --local-files-only \
        --plan-source editorial --tester --pools "$POOLS/pools.json" --configs "$CFG"
    python3 codeforces_eval.py score --run "$OUT" --workers 8
else
    OUT="runs/humaneval-olmoe-${SLURM_ARRAY_JOB_ID}/$NAME"
    mkdir -p "$(dirname "$OUT")"
    EXTRA=()
    if [[ "$RUN" != - ]]; then EXTRA=(--router-weights "$RUN/routers_final.pt" --adapters "$RUN/adapters_final.pt"); fi
    "$EMO_PYTHON" emo_bench.py generate --model $MODEL_ID --revision $REV --limit 0 --local-files-only \
        --output "$OUT" "${EXTRA[@]}"
    unshare -rn "$EMO_PYTHON" emo_bench.py evaluate --run "$OUT"
fi
echo OLMOE_EVAL_DONE "$BENCH" "$NAME"
