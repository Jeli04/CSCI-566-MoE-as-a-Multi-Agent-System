#!/bin/bash
#SBATCH --job-name=eval_gaps
#SBATCH --partition=nlp_hiprio
#SBATCH --account=robinjia_875
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:rtxa6000:1
#SBATCH --time=24:00:00
#SBATCH --array=0-13
#SBATCH --output=slurm_logs/%A_%a.out
#SBATCH --error=slurm_logs/%A_%a.err

# Fill the missing evals (2026-11-27), one model x benchmark per array task, same settings as before:
#   own  = Codeforces (139 held-out, rating <= 1200), model writes its OWN plan, then code, then tests
#          (as scripts/eval_own_plan.sh; teams models locked, controls/originals free)
#   fix  = HumanEvalFix-Python, free routing (as scripts/humanevalfix.slurm)
# Outputs: runs/cf-eval-le1200-ownplan-tester-<model>-<jobid>/<name>, runs/humanevalfix-<jobid>/<name>
module purge
module load usc        # gcc/13.3.0 + python/3.11.9; the scoring step's python3 needs its pyarrow
set -euo pipefail
cd "${PROJECT_DIR:-${SLURM_SUBMIT_DIR:?Submit from the experiment directory}}"
export HF_HOME="${HF_HOME:-/scratch2/$USER/hf_cache}"
export TOKENIZERS_PARALLELISM=false
EMO_PYTHON="${PYTHON_BIN:-$PWD/.venv/bin/python}"
EMO=allenai/Emo_1b14b_1T
OLMOE=allenai/OLMoE-1B-7B-0125
OLMOE_REV=9b0c1aa87e34a20052389dce1f0cf01da783f654
R=runs/role-train-olmoe
D20=$R-pools-c20p12-7025129;  C20=$R-control-c20p12-7025130
D4=$R-pools-c4p12-7025127;    C4=$R-control-c4p12-7025128
RND=$R-pools-random-c20p12-7079189
ANN=$R-pools-anneal-c20p12-7079190
DALL=$R-pools-anneal-lora64all-c20p12-7106978; CALL=$R-control-lora64all-c20p12-7106979
# bench name model run(- = original) routing pools-run
TASKS=(
    "own original               olmoe -     free  $D20"
    "own c4p12-dpools_pools     olmoe $D4   pools $D4"
    "own c4p12-ccontrol_free    olmoe $C4   free  $D4"
    "own c20p12-dpools_pools    olmoe $D20  pools $D20"
    "own c20p12-ccontrol_free   olmoe $C20  free  $D20"
    "own random-dpools_pools    olmoe $RND  pools $RND"
    "own anneal-dpools_pools    olmoe $ANN  pools $ANN"
    "own lora64all-dpools_pools olmoe $DALL pools $DALL"
    "own lora64all-ccontrol_free olmoe $CALL free $DALL"
    "own original               emo   -     free  runs/role-train-pools-6793344"
    "fix olmoe-pools-random-c20p12            olmoe $RND  free -"
    "fix olmoe-pools-anneal-c20p12            olmoe $ANN  free -"
    "fix olmoe-pools-anneal-lora64all-c20p12  olmoe $DALL free -"
    "fix olmoe-control-lora64all-c20p12       olmoe $CALL free -"
)
read -r BENCH NAME WHICH RUN MODE POOLS <<< "${TASKS[$SLURM_ARRAY_TASK_ID]}"
if [[ "$WHICH" == olmoe ]]; then MODEL_ID=$OLMOE; REVARG=(--revision $OLMOE_REV); else MODEL_ID=$EMO; REVARG=(); fi
if [[ "$RUN" != - ]]; then
    for f in "$RUN/routers_final.pt" "$RUN/adapters_final.pt"; do [[ -f "$f" ]] || { echo "Error: $f missing" >&2; exit 1; }; done
fi

if [[ "$BENCH" == own ]]; then
    OUT="runs/cf-eval-le1200-ownplan-tester-${WHICH}-${SLURM_ARRAY_JOB_ID}/$NAME"
    mkdir -p "$(dirname "$OUT")"
    if [[ "$RUN" == - ]]; then CFG="original:original:free"
    else CFG="${NAME#*-}:$RUN/routers_final.pt:$MODE:$RUN/adapters_final.pt"; fi
    "$EMO_PYTHON" codeforces_eval.py generate --model $MODEL_ID "${REVARG[@]}" --output "$OUT" --local-files-only \
        --plan-source model --tester --pools "$POOLS/pools.json" --configs "$CFG"
    python3 codeforces_eval.py score --run "$OUT" --workers 8
else
    OUT="runs/humanevalfix-${SLURM_ARRAY_JOB_ID}/$NAME"
    mkdir -p "$(dirname "$OUT")"
    "$EMO_PYTHON" emo_bench.py generate --problems data/humanevalfix_python.jsonl --model $MODEL_ID "${REVARG[@]}" \
        --limit 0 --local-files-only --output "$OUT" --router-weights "$RUN/routers_final.pt" --adapters "$RUN/adapters_final.pt"
    unshare -rn "$EMO_PYTHON" emo_bench.py evaluate --run "$OUT"
fi
echo EVAL_GAPS_DONE "$BENCH" "$WHICH" "$NAME"
