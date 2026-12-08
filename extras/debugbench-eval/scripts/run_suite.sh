#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
[ -f env.sh ] && source env.sh
PY=${PY:-python}
EMO=${EMO_MODEL:-allenai/Emo_1b14b_1T}
MODEL=${MODEL:-$EMO}
BS=${BS:-8}
LIMIT=${LIMIT:-}
PREP_LIMIT=${PREP_LIMIT:-}

if [ "$MODEL" = "$EMO" ]; then DATA=data; RUNS=runs; TAG=emo; else DATA=data_dryrun; RUNS=runs_dryrun; TAG=dryrun; fi
LOGS=logs_$TAG
mkdir -p "$LOGS"
DATA_ARGS=(--data-dir "$DATA")
RUN_ARGS=(--runs-dir "$RUNS" --model "$MODEL" --batch-size "$BS")
[ -n "$LIMIT" ] && RUN_ARGS+=(--limit "$LIMIT")
PREPARE_ARGS=()
[ -n "$PREP_LIMIT" ] && PREPARE_ARGS+=(--limit "$PREP_LIMIT")

[ -f "$DATA/debugbench_tasks.jsonl" ] || $PY run.py prepare --dataset debugbench "${DATA_ARGS[@]}" "${PREPARE_ARGS[@]}" 2>&1 | tee "$LOGS/prepare_debugbench.log"

for backend in reference identity; do
  $PY run.py all --dataset debugbench --backend $backend --run-name debugbench_test_$backend \
    "${DATA_ARGS[@]}" --runs-dir "$RUNS" > "$LOGS/debugbench_$backend.log" 2>&1
done

run() {
  $PY run.py all --dataset debugbench --mode "$1" --run-name "debugbench_test_$1_$TAG" \
    "${DATA_ARGS[@]}" "${RUN_ARGS[@]}" 2>&1 | tee "$LOGS/debugbench_$1.log"
}
run fixer
run reviewer_fixer
run oracle_review_fixer

$PY run.py compare "$RUNS"/* --out "$RUNS/comparison.md"
echo "Done. Table: $RUNS/comparison.md   Per-run reports: $RUNS/<name>/report.md"
