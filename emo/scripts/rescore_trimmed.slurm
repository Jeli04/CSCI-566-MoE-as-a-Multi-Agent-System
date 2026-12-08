#!/bin/bash
#SBATCH --job-name=rescore_trim
#SBATCH --partition=nlp_hiprio
#SBATCH --account=robinjia_875
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:45:00
#SBATCH --output=slurm_logs/%j.out
#SBATCH --error=slurm_logs/%j.err

# Re-score every saved HumanEval / HumanEvalFix run after trimming run-on text (scripts/rescore_trimmed.py).
# CPU only; no generation. Model code runs with no network (unshare -rn), as in the original scoring.
module purge
module load usc
set -euo pipefail
cd "${PROJECT_DIR:-${SLURM_SUBMIT_DIR:?Submit from the experiment directory}}"
PY="${PYTHON_BIN:-$PWD/.venv/bin/python}"
R=runs
HE="$R/humaneval-olmoe-7067939"
unshare -rn "$PY" scripts/rescore_trimmed.py --out "$R/humaneval-trimmed-${SLURM_JOB_ID}" \
    emo-original=$R/emo-5745530 \
    emo-control-c12p12=$R/humaneval-roles-6794768-lcontrol \
    emo-pools-c12p12=$R/humaneval-roles-6794768/lpools_free \
    emo-pools-c12p12-locked=$R/humaneval-roles-6794768/lpools_programmer \
    emo-control-c6p18=$R/humaneval-c6p18-local-20261114/ccontrol_free \
    emo-pools-c6p18=$R/humaneval-c6p18-local-20261114/dpools_free \
    emo-control-c6p18-prog2ep=$R/humaneval-c6p18-prog2ep-7178728/ccontrol_free \
    emo-pools-c6p18-prog2ep=$R/humaneval-c6p18-prog2ep-7178728/dpools_free \
    olmoe-original=$HE/original \
    olmoe-control-c20p12=$HE/c20p12-ccontrol_free \
    olmoe-pools-c20p12=$HE/c20p12-dpools_free \
    olmoe-control-c4p12=$HE/c4p12-ccontrol_free \
    olmoe-pools-c4p12=$HE/c4p12-dpools_free \
    olmoe-pools-anneal-c20p12=$R/humaneval-olmoe-pools-anneal-c20p12-7079190-7079192 \
    olmoe-pools-random-c20p12=$R/humaneval-olmoe-pools-random-c20p12-7079189-7079191 \
    olmoe-control-lora64all-c20p12=$R/humaneval-olmoe-control-lora64all-c20p12-7106979-7106981 \
    olmoe-pools-anneal-lora64all-c20p12=$R/humaneval-olmoe-pools-anneal-lora64all-c20p12-7106978-7106980
FIXARGS=()
for d in $R/humanevalfix-7064079/* $R/humanevalfix-7161629/*; do FIXARGS+=("$(basename "$d")=$d"); done
FIXARGS+=(emo-pools-c6p18-prog2ep=$R/humanevalfix-c6p18-prog2ep-7178728/dpools_free
          emo-control-c6p18-prog2ep=$R/humanevalfix-c6p18-prog2ep-7178728/ccontrol_free)
unshare -rn "$PY" scripts/rescore_trimmed.py --out "$R/humanevalfix-trimmed-${SLURM_JOB_ID}" "${FIXARGS[@]}"
echo RESCORE_DONE
