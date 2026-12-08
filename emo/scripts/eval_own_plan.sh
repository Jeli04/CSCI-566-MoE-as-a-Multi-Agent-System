#!/bin/bash
# Codeforces (139 held-out problems) where the model writes its OWN plan (--plan-source model), then the
# code, then tests. Same settings as the editorial-plan runs otherwise, so the two can be compared:
#   runs/cf-eval-le1200-editorial-tester               (12/12 teams + control, editorial plan)
#   runs/cf-eval-le1200-editorial-tester-c6p18-local-* (6/18 teams + control, editorial plan)
# Run on a node with one free GPU: TAG=<label> bash scripts/eval_own_plan.sh
module purge
module load usc        # the scoring step's python3 needs this module's pyarrow
set -euo pipefail
cd "$(dirname "$0")/.."   # the emo/ directory of this repo
export HF_HOME=/scratch2/$USER/hf_cache TOKENIZERS_PARALLELISM=false
TAG="${TAG:?Set TAG, e.g. TAG=local-20261114}"
D=runs/role-train-pools-c6p18-6945675     # teams 6/18
C=runs/role-train-control-c6p18-6925517   # control 6/18
P=runs/role-train-pools-6793344           # teams 12/12
K=runs/role-train-control-6793345         # control 12/12
OUT6="runs/cf-eval-le1200-ownplan-tester-c6p18-$TAG"
OUT12="runs/cf-eval-le1200-ownplan-tester-c12p12-$TAG"

.venv/bin/python codeforces_eval.py generate --output "$OUT6" --local-files-only --plan-source model --tester \
    --pools $D/pools.json --configs \
    dpools_pools:$D/routers_final.pt:pools:$D/adapters_final.pt \
    ccontrol_free:$C/routers_final.pt:free:$C/adapters_final.pt
python3 codeforces_eval.py score --run "$OUT6" --workers 8

.venv/bin/python codeforces_eval.py generate --output "$OUT12" --local-files-only --plan-source model --tester \
    --pools $P/pools.json --configs \
    lpools_pools:$P/routers_final.pt:pools:$P/adapters_final.pt \
    lcontrol_free:$K/routers_final.pt:free:$K/adapters_final.pt
python3 codeforces_eval.py score --run "$OUT12" --workers 8
echo OWN_PLAN_EVAL_DONE
