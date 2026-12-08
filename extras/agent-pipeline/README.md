# Planner–Programmer–Tester pipeline

A single-pass coding workflow using one shared OLMoE model. The Planner proposes an approach, the Programmer writes Python, and the Tester proposes cases and issues. A separate evaluator executes the code and checks placements. This is a role-based workflow, not a newly trained model or an autonomous repair agent.

The recorded demonstration is complete. The generated solution failed; see `examples/recorded-run/`. No role-specific expert routing or new training is implemented here.

## Start here

- `emo_pipeline/demo/`: current three-role workflow and command-line entry point.
- `emo_pipeline/demo/prompts/`: role prompts, kept separate from execution logic.
- `examples/recorded-run/`: authentic November 8 run, including prompts, raw responses, code, evaluation, pinned settings, and checksums.
- `verification/`: checks performed for this public repository.

Run commands below from this repository root. Python 3.11+ is required. The demo and tests use Python's standard library; no Transformers installation is needed for the llama.cpp route.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m emo_pipeline.demo --help
python -m unittest discover -s tests -v
```

The team-shared archive is not redistributed in this public repository. Software tests generate a clearly labelled synthetic archive in temporary storage. For a real run, obtain the shared sample archive separately and prepare it with:

```sh
python -m emo_pipeline.demo prepare --archive /absolute/path/to/sample.zip
```

Only the problem and public examples enter role prompts. Reference responses and evaluation-only cases remain excluded. This adapter and checker currently support **1103/A: Grid game only**, not arbitrary CodeContests+ problems.

## Configure real model execution

Model weights and runtime binaries are deliberately excluded. Download the pinned weights separately if you want a new run. Reading the saved outputs and running unit tests do not require weights.

1. Download the exact official Q4_K_M file linked in `MODEL-SETUP.md` (approximately 4.21 GB).
2. Obtain llama.cpp **b12211**, commit **7d7f02875**, for your machine. Keep all libraries shipped with the runtime next to its executable. The recorded run used Apple Silicon with Metal; other platforms are not newly validated by this handoff.
3. Use the bundled, hash-verified chat template. Configure local paths:

```sh
python scripts/configure_demo.py \
  --model /absolute/path/to/olmoe-1b-7b-0924-instruct-q4_k_m.gguf \
  --server /absolute/path/to/llama-server \
  --template assets/chat-template.jinja \
  --backend Metal \
  --out configs/demo.local.json
```

Use `--backend CPU` explicitly for CPU execution; this does not change the checkpoint or quantization. The helper checks model/template hashes and the runtime version, uses the current Python interpreter, and refuses to overwrite an existing output. It does not load the model or generate answers. Choose an output ending in `.local.json` to keep machine-specific paths ignored by Git.

Start Docker or OrbStack, then prepare its evaluator image:

```sh
docker pull python:3.11-slim
DEMO_DOCKER_TESTS=1 python -m unittest discover -s tests -v
python -m emo_pipeline.demo run \
  --config configs/demo.local.json \
  --data materials/prepared/1103A \
  --out runs/my-first-run
```

Use a fresh output directory for every run. The fixed baseline uses a 2,048-token context, output limits 512/768/512, greedy decoding, seed 17, fresh role contexts, and no retries. Context overflow fails explicitly. After all roles finish, the model is unloaded before code evaluation. Tests execute with networking disabled and bounded time, memory, and output.

The run saves full prompts, exact formatted inputs, responses, code, stopping reasons, token counts, timing, model identity, and separate evaluation outcomes. Tester-generated expected answers are predictions, not ground truth. Invalid generated inputs are excluded from execution and reported separately. A failed solution can still be a completed workflow; infrastructure failures are distinguished from model errors.

## Recorded result and limits

- One sample: 1103/A, Grid game.
- Planner reached its 512-token output limit.
- Supplied cases: 0/4 records passed, representing 3 distinct input strings; all produced a runtime error.
- Tester predictions: 0/7 valid-input outputs accepted; one empty input was invalid. The program also crashed on all seven valid generated inputs.
- This is not a full hidden benchmark evaluation, evidence of expert specialization, or a memory-saving result.

The original record remains untouched in the source project. This package contains a curated, path-independent summary and byte-identical copies of the selected evidence, with SHA-256 checksums.

## Team-trained model integration

Keep the existing worker protocol: JSON-line `load` and `generate` requests, with `role` and `prompt`. Generation responses contain `text`, `rendered_prompt`, input/output tokens, elapsed seconds, and finish reason. Loading returns checkpoint/tokenizer identity and actual backend metadata. Do not substitute mocks for real results.

`configs/demo.pending.json` is an unconfigured integration template. Confirm the checkpoint revision, tokenizer, role formatting, model code, routing arguments, and execution environment before filling it. The existing Transformers worker supports only its stated standard loading path; custom EMO routing is not implemented or implied.

## Legacy code

The top-level `emo_pipeline` CLI and its Reviewer/Fixer experiment files are retained from the earlier prototype. The `emo-pipeline` console command points to that legacy CLI. For this handoff, use **`python -m emo_pipeline.demo`**. Do not present legacy mocks or fixture records as research results.

