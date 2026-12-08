# EMO coding smoke experiment

Test `allenai/Emo_1b14b_1T` on **HumanEval Python function completion**. HumanEval's
signature + docstring prompts naturally fit a pretrained language model: the model
continues the function body directly. No SFT, chat template, instruction wrapper,
few-shot examples, or reference solutions are used.

The default experiment uses 20 tasks selected with seed 42, one greedy completion
per task, and at most 512 new tokens. `--limit 0` runs all 164 tasks. The score is
**greedy pass@1 = tasks passing all original tests / tasks evaluated**. The 20-task
run is a smoke test; use the full run for your reported result. This is original
HumanEval, not HumanEval+ or an agentic coding benchmark.

## Setup and generation

Use Python 3.11 on Linux. From this directory:

```bash
bash scripts/setup.sh
export HF_HOME="$PWD/.cache/huggingface"
.venv/bin/python emo_bench.py generate --output runs/emo-smoke --limit 20
```

`setup.sh` creates `.venv`, installs `requirements.txt`, downloads HumanEval and
creates the log directory. Run it on a node with internet access before submitting;
it does not download EMO's weights. It uses `uv` if available, otherwise `venv`/`pip`.
It selects Python 3.11 by default; `BOOTSTRAP_PYTHON` can specify its executable path.
You can rerun setup after an interrupted installation.

If a Slurm job reports `.venv/bin/python: No such file or directory`, setup has not
created the environment in the submit directory. Run `bash scripts/setup.sh` from
this project, then resubmit. To use an existing environment with these dependencies,
submit with `PYTHON_BIN=/absolute/path/to/env/bin/python sbatch scripts/generate.slurm`.

The Hugging Face loader uses `trust_remote_code=True`, as required by EMO, with a
pinned model revision. Transformers **4.57.1** matches the version in the published
model configuration; use the fresh environment rather than an existing
Transformers 5 environment. The loader uses eager attention, BF16, batch size 1,
and automatic device placement. Actual checkpoint loading still needs validation
on a GPU machine; the local checks below do not load EMO.

EMO has 14B total parameters / roughly 1B active per token. Budget approximately
28 GB for BF16 weights plus activations/cache; a GPU with **40 GB or more VRAM** is
a reasonable starting point. Automatic placement can offload to CPU, which may
be slow. The published FP32 checkpoint download is about 54.3 GB; reserve at least
60 GB of cache space and substantial host RAM (the Slurm template requests 64 GB).
`--dtype float16` supports GPUs without BF16; CPU-only debugging is explicit via
`--device-map cpu --dtype float32` and needs much more memory/time.

The Slurm script defaults to partition `nlp_hiprio`, account `robinjia_875`, one
RTX A6000, 8 CPUs, 64 GB host memory, and a two-day time limit. Submit from this
directory. The log directory must exist before Slurm starts the job:

```bash
mkdir -p slurm_logs
sbatch scripts/generate.slurm
# Full benchmark, using the same decoding settings:
LIMIT=0 sbatch scripts/generate.slurm
```

The job generates samples only, into `runs/emo-JOBID`, with stdout/stderr in
`slurm_logs/JOBID.out` and `slurm_logs/JOBID.err`. On a GPU node directly:

```bash
.venv/bin/python emo_bench.py generate --output runs/emo-full --limit 0
```

For machines without internet, prepare data and cache the checkpoint on a connected
machine, transfer `data/` and the Hugging Face cache, set `HF_HOME` to that cache,
and add `--local-files-only`. Model revisions can be set with `--revision`.

## Score the completions

Evaluation executes generated Python. The built-in worker provides a temporary
working directory, a minimal environment, process timeouts, and CPU/memory/file
size limits; **it is not a security sandbox** and does not restrict filesystem or
network access. Run model-generated samples in an isolated disposable environment.
One Docker invocation (CPU only; mounts just this run) is:

```bash
docker build -f Dockerfile.eval -t emo-eval .
docker run --rm --network none --read-only --cap-drop ALL \
  --security-opt no-new-privileges --pids-limit 64 --memory 2g --cpus 2 \
  --user "$(id -u):$(id -g)" --tmpfs /tmp:rw,nosuid,noexec,size=128m \
  -v "$PWD/runs/emo-smoke:/run" emo-eval --run /run
```

If already inside a suitable isolated execution environment, the equivalent is:

```bash
python emo_bench.py evaluate --run runs/emo-smoke
```

Evaluation requires only Python's standard library. Each completion is joined to
its original prompt, then the original hidden test code and `check(entry_point)`
are executed. The default per-task time budget is 3 seconds (plus 1 second process
startup allowance), with 512 MB memory. Override with `--timeout` / `--memory-mb`;
use identical settings for comparisons. This small runner uses the original tests,
but is not the official HumanEval execution harness.

## Outputs and interpretation

Each run contains:

| File | Contents |
| --- | --- |
| `metadata.json` | Revision, package versions, device/config, seed, settings, hashes and completion status |
| `prompts.jsonl` | Exact text presented to the model |
| `problems.jsonl` | Selected prompts, entry points and hidden tests; no reference solutions |
| `samples.jsonl` | Completion, raw decoded output, token counts and generation time |
| `results.jsonl` | Per-task pass/fail and failure category |
| `summary.json` | pass@1, passed/total, failure counts and token-limit count |

Prompt tokens are excluded from the decoded completion. Generation stops at EOS,
the token budget, or a new column-zero function/class/comment/main-guard/Markdown
boundary (see `STOP_STRINGS`). Nested function definitions are retained. This fixed
heuristic may discard top-level helpers; no code repair, reindentation, or retries
are performed. Keep the same extraction policy across model comparisons and inspect
raw completions when diagnosing failures. Token-limit counts indicate generations
that reached the budget, including any EOS/boundary reached exactly at that limit.

Generation writes each completed task immediately. A crash preserves those samples,
but scoring rejects incomplete runs; rerun into a new output directory. Existing
generation directories are never overwritten. A dry run prepares prompts without
loading a model and cannot be scored:

```bash
python emo_bench.py generate --output runs/prompt-preview --limit 20 --dry-run
python -m unittest discover -s tests -v
```

An optional architecture-matched comparison uses the collection's standard MoE
checkpoint with the same task selection and settings:

```bash
.venv/bin/python emo_bench.py generate \
  --model allenai/StdMoE_1b14b_1T --output runs/stdmoe-full --limit 0
```

Report model revision, task count, greedy decoding, token budget, extraction rule
and test timeout alongside the score. HumanEval alone does not establish broad
coding ability; original tests have limited coverage and this experiment does not
check training-data contamination. A low score should be inspected for syntax,
truncation and continuation-format failures before attributing it solely to reasoning.

## Qwen3.5 baselines

`qwen_baseline.py` scores **Qwen3.5 0.8B and 2B** on HumanEval under exactly the
protocol above. It imports task selection, the prompt format, the stop strings,
`trim_completion` and the whole scorer from `emo_bench.py` rather than
reimplementing them, so the only difference between an EMO run and a baseline run
is the checkpoint. A dry run confirms this: `problems.jsonl` and `prompts.jsonl`
come out byte-identical to the EMO run's.

Baselines default to the **pretrained-only** checkpoints, because EMO is a
pretrained model and the protocol is raw function completion with no chat
template:

| Alias | Checkpoint | Weights (BF16) |
| --- | --- | --- |
| `0.8b` | `Qwen/Qwen3.5-0.8B-Base` | 1.75 GB |
| `2b` | `Qwen/Qwen3.5-2B-Base` | 4.55 GB |
| `0.8b-instruct` | `Qwen/Qwen3.5-0.8B` | 1.75 GB |
| `2b-instruct` | `Qwen/Qwen3.5-2B` | 4.55 GB |

The `-instruct` aliases are the post-trained repos. They are still prompted as raw
completions with no chat template, which is the point of protocol parity but does
understate them; label them clearly if you report them. Revisions are pinned per
checkpoint, and `--models` also accepts any full hub id (which defaults to `main`).

### A separate environment is required

Qwen3.5 (`model_type: qwen3_5`) is a hybrid Gated DeltaNet + gated-attention
vision-language architecture that Transformers only supports from **5.2**. EMO
pins **4.57.1** for its custom modeling code, and 4.57.1 cannot load `qwen3_5` at
all. The two therefore get separate virtual environments; `qwen_baseline.py`
refuses to run under the EMO environment with a message saying so.

```bash
bash scripts/setup_qwen.sh        # creates .venv-qwen, reuses data/ and .cache/
export HF_HOME="$PWD/.cache/huggingface"
.venv-qwen/bin/python qwen_baseline.py generate --output runs/qwen-smoke --limit 20
```

`setup_qwen.sh` needs internet; it installs `requirements-qwen.txt` and reuses the
HumanEval file that `setup.sh` already downloaded. Neither venv is affected by the
other. Gated DeltaNet runs a pure-torch fallback path here — correct, but slower
than the fused `causal-conv1d` / `flash-linear-attention` kernels, which are left
out deliberately to avoid extra build dependencies.

### Which class is loaded, and why it matters

Both checkpoints declare `Qwen3_5ForConditionalGeneration` and store the text
stack under `model.language_model.*`. `AutoModelForCausalLM` selects the text-only
`Qwen3_5ForCausalLM`, which expects `model.*` and ships no conversion mapping: it
loads with **all 320 text tensors missing**, leaves them randomly initialised, and
raises nothing. The baseline would then score noise and look like a real result.
`qwen_baseline.py` therefore loads the architecture named in `config.json` via
`AutoModelForImageTextToText` (0 missing, 0 unexpected weights) and additionally
**aborts the run if any non-tied weight is missing**. The vision tower adds ~90M
unused parameters; prompts are text only and no image is ever passed.

### Running on Slurm

```bash
mkdir -p slurm_logs
sbatch scripts/qwen_baseline.slurm
# Full benchmark, both sizes, in one job:
LIMIT=0 sbatch scripts/qwen_baseline.slurm
# One size only:
MODELS="2b" LIMIT=0 sbatch scripts/qwen_baseline.slurm
```

The job writes one directory per model under `runs/qwen-JOBID/<alias>`, checking
every destination and the environment *before* loading the first model, and
freeing the GPU between models. Defaults match the EMO job (partition
`nlp_hiprio`, account `robinjia_875`, one RTX A6000, 8 CPUs, 64 GB host memory) with
a one-day limit, which is ample at these sizes. 2B in BF16 needs roughly 5 GB of
VRAM plus cache, so both fit an A6000 comfortably.

### Scoring and comparing

Scoring is the unmodified `emo_bench.py` scorer, so run it in the same isolated
environment (see the Docker invocation above) and with identical `--timeout` /
`--memory-mb` settings:

```bash
python emo_bench.py evaluate --run runs/qwen-JOBID/0.8b
python emo_bench.py evaluate --run runs/qwen-JOBID/2b
python qwen_baseline.py compare runs/emo-full runs/qwen-JOBID/0.8b runs/qwen-JOBID/2b
```

`compare` prints a pass@1 table across scored runs and warns if the runs did not
share a task selection, in which case the numbers are not comparable. Each baseline
run's `metadata.json` records `"role": "baseline"` alongside the resolved revision,
loaded class, package versions and GPU, so a baseline is never mistaken for the EMO
result it mirrors.

## Validation status

Local tests exercise selection, prompt handling, answer/test execution, wrong
answers, syntax errors, exits, timeouts, and score aggregation using handwritten
fixtures. They do **not** measure EMO. No model score has been obtained in the setup
session: this host has no usable CUDA driver and shell downloads cannot resolve
external hosts. Dependency installation, benchmark download, actual EMO inference,
and container execution remain to be verified on a connected GPU environment.

For the Qwen3.5 baselines, verified on a login node without a GPU: the `.venv-qwen`
environment builds (Transformers 5.17.0, torch 2.14.0); both configs and tokenizers
load at their pinned revisions; `add_special_tokens=False` adds no BOS; a full
164-task dry run produces `problems.jsonl` and `prompts.jsonl` byte-identical to the
completed EMO run in `runs/`; and the checkpoint weight index matches
`Qwen3_5ForConditionalGeneration` exactly (0 missing, 0 unexpected) while
`Qwen3_5ForCausalLM` would miss all 320 text tensors. **Not yet verified: weight
download, actual generation on a GPU, and the resulting scores.** Run the 20-task
smoke job first.

## Sources

- [EMO model card and usage](https://huggingface.co/allenai/Emo_1b14b_1T)
- [EMO configuration](https://huggingface.co/allenai/Emo_1b14b_1T/blob/main/config.json)
- [Checkpoint files and download size](https://huggingface.co/allenai/Emo_1b14b_1T/tree/main)
- [AllenAI EMO repository and baseline models](https://github.com/allenai/EMO)
- [Original HumanEval dataset, MIT license and protocol](https://github.com/openai/human-eval)
- [Qwen3.5-0.8B-Base model card](https://huggingface.co/Qwen/Qwen3.5-0.8B-Base)
- [Qwen3.5-2B-Base model card](https://huggingface.co/Qwen/Qwen3.5-2B-Base)
- [Transformers `qwen3_5` modeling code](https://github.com/huggingface/transformers/tree/main/src/transformers/models/qwen3_5)

The data downloader pins HumanEval commit
`6d43fb980f9fee3c892a914eda09951f772ad10d`; the default EMO revision is
`007852b1e3d22222f8ee03c6a53fa30e47898dcb`. Baseline revisions are pinned in
`BASELINES` in `qwen_baseline.py`.
