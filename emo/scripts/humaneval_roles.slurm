#!/bin/bash
#SBATCH --job-name=emo_humaneval_roles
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

# HumanEval (all 164, greedy, emo_bench protocol) for role-trained EMO variants. The original EMO
# under the same protocol is runs/emo-5745530. Scoring runs with no network (unshare -rn).
set -euo pipefail
cd "${PROJECT_DIR:-${SLURM_SUBMIT_DIR:?Submit from the experiment directory}}"
export HF_HOME="${HF_HOME:-/scratch2/$USER/hf_cache}"
export TOKENIZERS_PARALLELISM=false
EMO_PYTHON="${PYTHON_BIN:-$PWD/.venv/bin/python}"
R=runs/role-train-pools-6774902      # router-only, pools
L=runs/role-train-pools-6793344      # routers + LoRA, pools
C=runs/role-train-control-6793345    # routers + LoRA, control
OUT="runs/humaneval-roles-${SLURM_JOB_ID}"
mkdir -p "$OUT"

run() {  # name, extra generate flags...
    local name=$1; shift
    "$EMO_PYTHON" emo_bench.py generate --limit 0 --local-files-only --output "$OUT/$name" "$@"
    unshare -rn "$EMO_PYTHON" emo_bench.py evaluate --run "$OUT/$name"
}
run rpools_programmer --router-weights $R/routers_final.pt --role-pool $L/pools.json:programmer
run lpools_programmer --router-weights $L/routers_final.pt --adapters $L/adapters_final.pt --role-pool $L/pools.json:programmer
run lpools_free --router-weights $L/routers_final.pt --adapters $L/adapters_final.pt
run lcontrol_free --router-weights $C/routers_final.pt --adapters $C/adapters_final.pt
echo HUMANEVAL_ROLES_DONE
