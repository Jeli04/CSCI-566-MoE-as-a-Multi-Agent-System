#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}

$PY run.py prepare --dataset debugbench
for backend in reference identity; do
  $PY run.py all --dataset debugbench --split test --backend $backend \
     --run-name selftest_$backend | grep -E "^\| pass@1|Outcome"
done
for mode in fixer reviewer_fixer oracle_review_fixer tester_fixer oracle_tests_fixer; do
  $PY run.py all --dataset debugbench --split test --mode $mode --model tiny-random \
     --run-name selftest_tiny_$mode --limit 8 --max-new-tokens 64 --review-tokens 32 --tester-tokens 32 | grep -E "^\| pass@1|Outcome"
done
echo
echo "Expected: reference 100%, identity 0%, tiny-random runs finish (0% - random weights)."
