#!/bin/bash
#SBATCH --job-name=olmoe_eval
#SBATCH --partition=nlp_hiprio
#SBATCH --account=robinjia_875
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:rtxa6000:1
#SBATCH --time=12:00:00
#SBATCH --output=slurm_logs/%j.out
#SBATCH --error=slurm_logs/%j.err

# Codeforces (139 held-out problems, editorial plan + Tester) and HumanEval for the OLMoE role-pool runs,
# same protocol as scripts/eval_c6p18.slurm (EMO). SIZE=c20p12 or SIZE=c4p12 picks the pools/control pair;
# BASELINE=1 also evaluates the original OLMoE (only needed once).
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
SIZE="${SIZE:?Set SIZE=c20p12 or SIZE=c4p12}"
case "$SIZE" in
    c20p12) D=runs/role-train-olmoe-pools-c20p12-7025129; C=runs/role-train-olmoe-control-c20p12-7025130 ;;
    c4p12)  D=runs/role-train-olmoe-pools-c4p12-7025127;  C=runs/role-train-olmoe-control-c4p12-7025128 ;;
    *) echo "Unknown SIZE=$SIZE" >&2; exit 1 ;;
esac
CF="runs/cf-eval-le1200-editorial-tester-olmoe-${SIZE}-${SLURM_JOB_ID}"
HE="runs/humaneval-olmoe-${SIZE}-${SLURM_JOB_ID}"

CONFIGS=(dpools_pools:$D/routers_final.pt:pools:$D/adapters_final.pt
         dpools_free:$D/routers_final.pt:free:$D/adapters_final.pt
         ccontrol_free:$C/routers_final.pt:free:$C/adapters_final.pt)
if [[ "${BASELINE:-0}" == 1 ]]; then CONFIGS=(original:original:free "${CONFIGS[@]}"); fi

"$EMO_PYTHON" codeforces_eval.py generate --model $MODEL_ID --revision $REV --output "$CF" --local-files-only \
    --plan-source editorial --tester --pools $D/pools.json --configs "${CONFIGS[@]}"
python3 codeforces_eval.py score --run "$CF" --workers 8
echo CF_EVAL_DONE

mkdir -p "$HE"
he() {  # name, extra generate flags...
    local name=$1; shift
    "$EMO_PYTHON" emo_bench.py generate --model $MODEL_ID --revision $REV --limit 0 --local-files-only \
        --output "$HE/$name" "$@"
    unshare -rn "$EMO_PYTHON" emo_bench.py evaluate --run "$HE/$name"
}
if [[ "${BASELINE:-0}" == 1 ]]; then he original; fi
he dpools_free --router-weights $D/routers_final.pt --adapters $D/adapters_final.pt
he ccontrol_free --router-weights $C/routers_final.pt --adapters $C/adapters_final.pt
echo HUMANEVAL_DONE
