# CSCI 566: MoE as a Multi-Agent System

We give each of three coding roles (**Planner**, **Programmer** and **Tester**) its own team of
experts inside one Mixture-of-Experts model (EMO, and later OLMoE). Then we test whether one model
can work like a team of agents. The write-ups are in [`docs/`](docs/).

## Layout

```
emo/                      Main project: role-routing training, model code and evaluation
  role_train.py           Trains the role teams (routers, optionally LoRA) on EMO / OLMoE
  role_probe.py           Probes which experts each role uses
  lora.py                 LoRA helpers used by role_train.py
  codeforces_eval.py      Codeforces Planner -> Programmer -> Tester evaluation
  emo_bench.py            HumanEval / HumanEvalFix generation and scoring
  qwen_baseline.py        Qwen baseline
  scripts/                SLURM jobs and setup scripts
  tests/, sample/
extras/
  debugbench-eval/        Extra benchmark: EMO and the role-trained checkpoints on DebugBench
  agent-pipeline/         Extra demo: prompt-only Planner/Programmer/Tester pipeline on OLMoE
docs/                     Proposal, milestone report and final report
```

Each folder works on its own and keeps its own README with setup and run steps. Run commands
from inside the folder (for example, `cd emo && sbatch scripts/role_train.slurm`).

`extras/debugbench-eval/scripts/*.slurm` uses the Python environment and checkpoints from `emo/`
(`../../emo/.venv` and `../../emo/runs`). Set `PYTHON_BIN` to use a different environment.

## Large files

Model checkpoints, run outputs, virtual environments, Hugging Face caches and SLURM logs are not
in git (see `.gitignore`). On CARC, these paths are symlinks to the original working copy in
`/project2/robinjia_875/lijc/CSCI566-Project/`:

- `emo/runs`, `emo/data`, `emo/.venv`, `emo/.venv-qwen`, `emo/.cache`
- `extras/debugbench-eval/runs`

On a new machine, run each folder's `scripts/setup.sh` to recreate the environment and data.

## Origins

- `emo/` comes from `CSCI566-Project/emo` (it had no git history).
- `extras/debugbench-eval/` comes from github.com/crimsonpython24/dl566-debugbench-eval, with the
  local uncommitted changes included (fine-tuned checkpoint evaluation).
- `extras/agent-pipeline/` comes from github.com/rohithreddy009/dl566-agent-pipeline.
