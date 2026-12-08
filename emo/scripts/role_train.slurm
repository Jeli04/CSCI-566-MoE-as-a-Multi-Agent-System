#!/bin/bash
#SBATCH --job-name=emo_role_train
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

# Router-only role-pool training, then the role probe on the trained routers (same 300 + 400 problems).
# MODE=pools (role pools) or MODE=control (same training, no pools). Extra args go to role_train.py.
# MODEL_ID picks the MoE (default EMO; e.g. allenai/OLMoE-1B-7B-0125 with its own PROBE_RUN), and
# PROBE_ARGS go to the post-training probe (e.g. "--pool-sizes 32,16,8" to match the OLMoE base probe).
set -euo pipefail
cd "${PROJECT_DIR:-${SLURM_SUBMIT_DIR:?Submit from the experiment directory}}"
export HF_HOME="${HF_HOME:-/scratch2/$USER/hf_cache}"
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

MODE="${MODE:?Set MODE=pools or MODE=control}"
MODEL_ID="${MODEL_ID:-allenai/Emo_1b14b_1T}"
read -r -a PROBE_EXTRA <<< "${PROBE_ARGS:-}"
PROBE_RUN="${PROBE_RUN:-runs/role-probe-codecontests_roles-6621537}"
DATA="${DATA:-data/codecontests_roles.jsonl}"
EMO_PYTHON="${PYTHON_BIN:-$PWD/.venv/bin/python}"
for f in role_train.py "$DATA" "$PROBE_RUN/selection_profiles.pt" "$EMO_PYTHON"; do
    if [[ ! -e "$f" ]]; then echo "Error: $f missing (submit from the emo/ directory)." >&2; exit 1; fi
done
OUT="runs/role-train-${NAME:-$MODE}-${SLURM_JOB_ID}"   # NAME labels a variant, e.g. NAME=pools-open

"$EMO_PYTHON" role_train.py --mode "$MODE" --model "$MODEL_ID" --data "$DATA" --probe-run "$PROBE_RUN" --output "$OUT" \
    --local-files-only "$@"

ADAPTERS=()
if [[ -f "$OUT/adapters_final.pt" ]]; then ADAPTERS=(--adapters "$OUT/adapters_final.pt"); fi
"$EMO_PYTHON" role_probe.py probe --model "$MODEL_ID" --data "$DATA" --max-tokens 3072 --local-files-only "${PROBE_EXTRA[@]}" \
    --router-weights "$OUT/routers_final.pt" "${ADAPTERS[@]}" --output "$OUT/probe"
