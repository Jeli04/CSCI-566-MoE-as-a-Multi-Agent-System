# EMO on DebugBench

Measures how well `allenai/Emo_1b14b_1T` fixes buggy Python. Fixes are run against tests built from each problem's Input/Output examples. Of 1,414 Python records, 1,299 are usable (reference passes, buggy code fails), 225 of them in the test split.

Modes (`--mode`):

- `fixer`: buggy code in, fixed code out.
- `reviewer_fixer`: the model reviews the bug, then fixes with its review in the prompt.
- `oracle_review_fixer`: the Fixer gets the dataset's `bug_explanation` instead.
- `tester_fixer`: the model writes extra tests, then fixes with them in the prompt.
- `oracle_tests_fixer`: the Fixer gets the first failing test and what the buggy code did on it.

`--backend reference` and `--backend identity` check the harness. They must score 100% and 0%.

## Setup

Needs Python 3.9+, about 31 GB of free GPU memory (less works with `--max-gpu-mem`, slowly), 65 GB of disk for the Hugging Face cache and 32 GB of RAM.

```bash
bash scripts/setup.sh && source .venv/bin/activate
python check_env.py              # must end in READY
python tests/test_harness.py     # 15 PASS
bash scripts/selftest.sh         # 5 min, tiny random model, no 54 GB download
```

Local paths go in `env.sh` (see `env.example.sh`).

## Running

```bash
python run.py all --mode fixer --limit 16 --run-name speedcheck    # downloads the 54 GB model
bash scripts/run_suite.sh                                          # baselines + three EMO modes
MODEL=tiny-random LIMIT=6 PREP_LIMIT=15 bash scripts/run_suite.sh  # dry run into data_dryrun/, runs_dryrun/
```

`run.py` also has `prepare`, `generate`, `evaluate` and `compare` (see `--help`). Every step resumes where it stopped. `scripts/run_full_suite.sh` runs all nine model rows, OLMoE by default; set `MODEL`, `TAG` and `MAX_GPU_MEM` for EMO. `scripts/run_tester_rows.sh` runs only the Tester rows.

Results land in `runs/<name>/`: `generations.jsonl`, `results.jsonl`, `report.md`, `summary.json` and, by mode, `reviews.jsonl`, `tests.jsonl`, `test_scores.jsonl`, `routing.jsonl`.

## Notes

- EMO is a base model, so a prompt is a document to continue: one worked example from the train split, then the problem, its examples, the buggy code and an open `### Fixed code` fence.
- A prompt over the 4,096-token context loses the worked example, then part of the problem text, and is scored `too_long` if it still does not fit.
- Splits are 70/10/20 by problem slug, so bug variants of a problem stay together.
- The tests are weaker than LeetCode's hidden ones (about 2.4 per task, two shown in the prompt). Report results as "local example tests".
- Comparison follows LeetCode: `true` is not `1`, an integer answer needs an integer, floats match within 1e-5.
- At most 3 new Tester tests reach the Fixer, wrong ones included. `evaluate` judges them afterwards.
- Generated code runs as your user, with resource limits but no sandbox. Use a throwaway VM.
- Python only. Problems needing custom classes beyond lists and trees are skipped.
