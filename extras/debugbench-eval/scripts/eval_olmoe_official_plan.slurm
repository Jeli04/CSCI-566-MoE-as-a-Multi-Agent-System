#!/bin/bash
#SBATCH --job-name=debugbench_olmoe
#SBATCH --partition=nlp_hiprio
#SBATCH --account=robinjia_875
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:rtxa6000:1
#SBATCH --time=12:00:00
#SBATCH --array=0-8
#SBATCH --output=slurm_logs/%A_%a.out
#SBATCH --error=slurm_logs/%A_%a.err

# DebugBench, official plan only (oracle_review_fixer_tester: dataset bug_explanation -> Fixer -> Tester),
# for OLMoE-1B-7B-0125 (pinned 9b0c1aa) and its role_train.py fine-tunes from the final report.
# Teams run locked (reviewer->planner, fixer->programmer, tester->tester pools), as on Codeforces;
# controls and the original run free. One array task per model.
# Scoring runs with no network (unshare -rn). Results: runs/debugbench_test_oracle_review_fixer_tester_<config>/
module purge
module load usc
set -euo pipefail
cd "${PROJECT_DIR:-${SLURM_SUBMIT_DIR:?Submit from extras/debugbench-eval}}"
export HF_HOME="${HF_HOME:-/scratch2/$USER/hf_cache}"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
PY="${PYTHON_BIN:-$PWD/../../emo/.venv/bin/python}"
E=../../emo/runs
# config  run-dir(or "-")  routing
CONFIGS=(
    "olmoe                            -                                                  free"
    "olmoe_control_c4p12              $E/role-train-olmoe-control-c4p12-7025128              free"
    "olmoe_teams_c4p12_locked         $E/role-train-olmoe-pools-c4p12-7025127                pools"
    "olmoe_control_c20p12             $E/role-train-olmoe-control-c20p12-7025130             free"
    "olmoe_teams_c20p12_locked        $E/role-train-olmoe-pools-c20p12-7025129               pools"
    "olmoe_random_c20p12_locked       $E/role-train-olmoe-pools-random-c20p12-7079189        pools"
    "olmoe_eased_c20p12_locked        $E/role-train-olmoe-pools-anneal-c20p12-7079190        pools"
    "olmoe_control_allexp_c20p12      $E/role-train-olmoe-control-lora64all-c20p12-7106979   free"
    "olmoe_eased_allexp_c20p12_locked $E/role-train-olmoe-pools-anneal-lora64all-c20p12-7106978 pools"
)
MODE=oracle_review_fixer_tester
read -r CONFIG RUN ROUTING <<< "${CONFIGS[$SLURM_ARRAY_TASK_ID]}"
NAME="debugbench_test_${MODE}_${CONFIG}"

ARGS=(--dataset debugbench --model allenai/OLMoE-1B-7B-0125 --mode "$MODE" --run-name "$NAME"
      --batch-size 8 --workers 8 --log-routing)
if [[ "$RUN" != - ]]; then
    for f in "$RUN/routers_final.pt" "$RUN/adapters_final.pt" "$RUN/pools.json"; do
        [[ -f "$f" ]] || { echo "Error: $f missing" >&2; exit 1; }
    done
    ARGS+=(--router-weights "$RUN/routers_final.pt" --adapters "$RUN/adapters_final.pt" --routing "$ROUTING")
    [[ "$ROUTING" == pools ]] && ARGS+=(--pools "$RUN/pools.json")
fi
echo "task $SLURM_ARRAY_TASK_ID: $NAME  run=$RUN routing=$ROUTING  host=$(hostname)"

"$PY" run.py generate "${ARGS[@]}"
unshare -rn "$PY" run.py evaluate "${ARGS[@]}"
echo DEBUGBENCH_DONE "$NAME"
