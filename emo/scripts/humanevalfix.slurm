#!/bin/bash
#SBATCH --job-name=humanevalfix
#SBATCH --partition=nlp_hiprio
#SBATCH --account=robinjia_875
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:rtxa6000:1
#SBATCH --time=08:00:00
#SBATCH --array=0-9
#SBATCH --output=slurm_logs/%A_%a.out
#SBATCH --error=slurm_logs/%A_%a.err

# HumanEvalFix-Python (HumanEvalPack; buggy function + its tests -> fixed function, greedy, 1 sample, all 164)
# for EMO and OLMoE: original, role pools (free routing, as in the HumanEval runs) and control.
# One array task per model. Data: data/humanevalfix_python.jsonl (emo_bench.py prepare-fix).
# Scoring runs with no network (unshare -rn).
set -euo pipefail
cd "${PROJECT_DIR:-${SLURM_SUBMIT_DIR:?Submit from the experiment directory}}"
export HF_HOME="${HF_HOME:-/scratch2/$USER/hf_cache}"
export TOKENIZERS_PARALLELISM=false
EMO_PYTHON="${PYTHON_BIN:-$PWD/.venv/bin/python}"
EMO=allenai/Emo_1b14b_1T
OLMOE=allenai/OLMoE-1B-7B-0125
# name model run-dir(or "-" for the original model)
TASKS=(
    "emo-original               $EMO   -"
    "emo-pools-c12p12           $EMO   runs/role-train-pools-6793344"
    "emo-control-c12p12         $EMO   runs/role-train-control-6793345"
    "emo-pools-c6p18            $EMO   runs/role-train-pools-c6p18-6945675"
    "emo-control-c6p18          $EMO   runs/role-train-control-c6p18-6925517"
    "olmoe-original             $OLMOE -"
    "olmoe-pools-c20p12         $OLMOE runs/role-train-olmoe-pools-c20p12-7025129"
    "olmoe-control-c20p12       $OLMOE runs/role-train-olmoe-control-c20p12-7025130"
    "olmoe-pools-c4p12          $OLMOE runs/role-train-olmoe-pools-c4p12-7025127"
    "olmoe-control-c4p12        $OLMOE runs/role-train-olmoe-control-c4p12-7025128"
)
read -r NAME MODEL_ID RUN <<< "${TASKS[$SLURM_ARRAY_TASK_ID]}"
OUT="runs/humanevalfix-${SLURM_ARRAY_JOB_ID}/$NAME"
mkdir -p "$(dirname "$OUT")"
EXTRA=()
if [[ "$RUN" != - ]]; then EXTRA=(--router-weights "$RUN/routers_final.pt" --adapters "$RUN/adapters_final.pt"); fi

"$EMO_PYTHON" emo_bench.py generate --problems data/humanevalfix_python.jsonl --model "$MODEL_ID" --limit 0 \
    --local-files-only --output "$OUT" "${EXTRA[@]}"
unshare -rn "$EMO_PYTHON" emo_bench.py evaluate --run "$OUT"
echo HUMANEVALFIX_DONE "$NAME"
