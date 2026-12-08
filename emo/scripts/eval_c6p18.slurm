#!/bin/bash
#SBATCH --job-name=emo_eval_c6p18
#SBATCH --partition=nlp_hiprio
#SBATCH --account=robinjia_875
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:rtxa6000:1
#SBATCH --time=10:00:00
#SBATCH --output=slurm_logs/%j.out
#SBATCH --error=slurm_logs/%j.err

# Codeforces (139 held-out problems, editorial plan + Tester) and HumanEval for the 6-shared/18-private
# runs: D (role pools, all roles locked) and C (its control). Same settings as
# runs/cf-eval-le1200-editorial-tester and runs/humaneval-roles-6794768*, which hold the 12/12 models.
# Scoring runs with no network (unshare -rn).
module purge
module load usc        # gcc/13.3.0 + python/3.11.9; the scoring step's python3 needs its pyarrow
set -euo pipefail
cd "${PROJECT_DIR:-${SLURM_SUBMIT_DIR:?Submit from the experiment directory}}"
export HF_HOME="${HF_HOME:-/scratch2/$USER/hf_cache}"
export TOKENIZERS_PARALLELISM=false
EMO_PYTHON="${PYTHON_BIN:-$PWD/.venv/bin/python}"
D=runs/role-train-pools-c6p18-6945675     # routers + LoRA, pools 6/18
C=runs/role-train-control-c6p18-6925517   # routers + LoRA, control 6/18
CF="runs/cf-eval-le1200-editorial-tester-c6p18-${SLURM_JOB_ID}"
HE="runs/humaneval-c6p18-${SLURM_JOB_ID}"

"$EMO_PYTHON" codeforces_eval.py generate --output "$CF" --local-files-only --plan-source editorial --tester \
    --pools $D/pools.json --configs \
    dpools_pools:$D/routers_final.pt:pools:$D/adapters_final.pt \
    dpools_free:$D/routers_final.pt:free:$D/adapters_final.pt \
    ccontrol_free:$C/routers_final.pt:free:$C/adapters_final.pt
python3 codeforces_eval.py score --run "$CF" --workers 8
echo CF_EVAL_DONE

mkdir -p "$HE"
for cfg in "dpools_free $D" "ccontrol_free $C"; do
    set -- $cfg
    "$EMO_PYTHON" emo_bench.py generate --limit 0 --local-files-only --output "$HE/$1" \
        --router-weights $2/routers_final.pt --adapters $2/adapters_final.pt
    unshare -rn "$EMO_PYTHON" emo_bench.py evaluate --run "$HE/$1"
done
echo HUMANEVAL_DONE
