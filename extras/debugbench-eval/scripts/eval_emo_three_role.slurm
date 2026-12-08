#!/bin/bash
#SBATCH --job-name=debugbench_3role
#SBATCH --partition=nlp_hiprio
#SBATCH --account=robinjia_875
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:rtxa6000:1
#SBATCH --time=08:00:00
#SBATCH --array=0-13
#SBATCH --output=slurm_logs/%A_%a.out
#SBATCH --error=slurm_logs/%A_%a.err

# DebugBench in the Planner -> Programmer -> Tester order: a review of the bug, then the Fixer, then the
# Tester writes tests for the fixed code. 225 held-out Python tasks, greedy, 1 sample, worked example.
#   reviewer_fixer_tester       the model writes the review ("own plan")
#   oracle_review_fixer_tester  the dataset's bug_explanation is the review ("official plan")
# Models: EMO and its role_train.py fine-tunes (teams locked/free, controls free), as in eval_emo_finetuned.slurm.
#   task = 2 * config + mode index
# Locked routing: reviewer->planner, fixer->programmer, tester->tester pools.
# Scoring runs with no network (unshare -rn). Results: runs/debugbench_test_<mode>_<config>/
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
    "emo                 -                                free"
    "emo_teams_c12p12_locked   $E/role-train-pools-6793344        pools"
    "emo_teams_c12p12_free     $E/role-train-pools-6793344        free"
    "emo_control_c12p12        $E/role-train-control-6793345      free"
    "emo_teams_c6p18_locked    $E/role-train-pools-c6p18-6945675  pools"
    "emo_teams_c6p18_free      $E/role-train-pools-c6p18-6945675  free"
    "emo_control_c6p18         $E/role-train-control-c6p18-6925517 free"
)
MODES=(reviewer_fixer_tester oracle_review_fixer_tester)
read -r CONFIG RUN ROUTING <<< "${CONFIGS[$((SLURM_ARRAY_TASK_ID / 2))]}"
MODE=${MODES[$((SLURM_ARRAY_TASK_ID % 2))]}
NAME="debugbench_test_${MODE}_${CONFIG}"

ARGS=(--dataset debugbench --mode "$MODE" --run-name "$NAME" --batch-size 8 --workers 8 --log-routing)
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
