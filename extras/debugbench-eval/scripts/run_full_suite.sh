#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
[ -f env.sh ] && source env.sh
export PYTHONUNBUFFERED=1

BS=${BS:-8}
MODEL=${MODEL:-${OLMOE_MODEL:-allenai/OLMoE-1B-7B-0924}}
TAG=${TAG:-olmoe}
MAX_GPU_MEM=${MAX_GPU_MEM:-}
EXTRA=()
[ -n "$MAX_GPU_MEM" ] && EXTRA+=(--max-gpu-mem "$MAX_GPU_MEM")
mkdir -p logs runs
log() { printf '%s %s\n' "$(date '+%F %T')" "$*" | tee -a logs/suite.log; }
finished() { [ -f "runs/$1/summary.json" ]; }

[ -f data/debugbench_tasks.jsonl ] || python run.py prepare --dataset debugbench 2>&1 | tee logs/prepare_debugbench.log

for backend in reference identity; do
  name=debugbench_test_$backend
  if finished "$name"; then log "skip $name"; continue; fi
  log "START $name"
  python run.py all --dataset debugbench --backend $backend --run-name "$name" > "logs/$name.log" 2>&1
  grep -h "pass@1" "runs/$name/report.md" | head -1 | sed "s/^/  $name: /"
done

run() {
  local mode=$1 name=$2; shift 2
  if finished "$name"; then log "skip $name"; return; fi
  log "START $name"
  python run.py all --dataset debugbench --mode "$mode" --run-name "$name" \
    --model "$MODEL" --batch-size "$BS" "${EXTRA[@]}" "$@" 2>&1 | tee -a "logs/$name.log"
  log "DONE  $name  $(grep -h 'pass@1' "runs/$name/report.md" | head -1)"
}
run fixer               debugbench_test_fixer_$TAG
run reviewer_fixer      debugbench_test_reviewer_fixer_$TAG
run oracle_review_fixer debugbench_test_oracle_review_fixer_$TAG
run fixer               debugbench_test_fixer_${TAG}_nodemo              --no-demo --log-routing
run reviewer_fixer      debugbench_test_reviewer_fixer_${TAG}_nodemo     --no-demo --log-routing
run oracle_tests_fixer  debugbench_test_oracle_tests_fixer_$TAG
run oracle_tests_fixer  debugbench_test_oracle_tests_fixer_${TAG}_nodemo --no-demo
run tester_fixer        debugbench_test_tester_fixer_$TAG
run tester_fixer        debugbench_test_tester_fixer_${TAG}_nodemo       --no-demo --log-routing

python run.py compare runs/* --out runs/comparison.md
log "ALL DONE. Table: runs/comparison.md"
cat runs/comparison.md
