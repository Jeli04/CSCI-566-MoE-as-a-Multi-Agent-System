#!/bin/bash
#SBATCH --job-name=emo_prog_cont
#SBATCH --partition=nlp_hiprio
#SBATCH --account=robinjia_875
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:rtxa6000:1
#SBATCH --time=10:00:00
#SBATCH --array=0-1
#SBATCH --output=slurm_logs/%A_%a.out
#SBATCH --error=slurm_logs/%A_%a.err

# Continue the EMO 6/18 runs for 2 more epochs on CODE ONLY (2026-11-27):
#   task 0: teams 6/18   (runs/role-train-pools-c6p18-6945675), code routed inside the Programmer team
#   task 1: control 6/18 (runs/role-train-control-c6p18-6925517), free routing
# Both: start from the run's final routers + adapters, same train/dev split; loss on Programmer tokens
# only, including the "Test cases:" separator after the code (--end-label, so it learns to stop); routers
# frozen; only the adapters on the Programmer's 18 private experts per layer train (the same experts in
# both runs: their pools.json are identical); no load-balancing / pool loss. Writes a NEW run directory;
# the source runs are only read. Then the per-role probe on the 400 held-out problems, as after training.
module purge
module load usc
set -euo pipefail
cd "${PROJECT_DIR:-${SLURM_SUBMIT_DIR:?Submit from the experiment directory}}"
export HF_HOME="${HF_HOME:-/scratch2/$USER/hf_cache}"
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
EMO_PYTHON="${PYTHON_BIN:-$PWD/.venv/bin/python}"
MODEL_ID=allenai/Emo_1b14b_1T
PROBE_RUN=runs/role-probe-codecontests_roles-6621537
DATA=data/codecontests_roles.jsonl

case "$SLURM_ARRAY_TASK_ID" in
    0) MODE=pools;   SRC=runs/role-train-pools-c6p18-6945675;   NAME=pools-c6p18-prog2ep;   LB=pool ;;
    1) MODE=control; SRC=runs/role-train-control-c6p18-6925517; NAME=control-c6p18-prog2ep; LB=global ;;
esac
OUT="runs/role-train-${NAME}-${SLURM_ARRAY_JOB_ID}"

"$EMO_PYTHON" role_train.py --mode $MODE --model $MODEL_ID --data $DATA --probe-run $PROBE_RUN --output "$OUT" \
    --local-files-only --init-from $SRC --core 6 --private 18 --train-experts lora \
    --epochs 2 --lora-lr 2e-4 --warmup 20 --lb-scope $LB --lb-coef 0 --pool-coef 0 \
    --loss-roles programmer --train-lora-experts private:programmer --freeze-routers --end-label

"$EMO_PYTHON" role_probe.py probe --model $MODEL_ID --data $DATA --max-tokens 3072 --local-files-only \
    --router-weights "$OUT/routers_final.pt" --adapters "$OUT/adapters_final.pt" --output "$OUT/probe"
echo PROG_CONTINUE_DONE "$NAME"
