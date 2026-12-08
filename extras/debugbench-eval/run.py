#!/usr/bin/env python3
import argparse
import collections
import json
import os
import subprocess
import sys
import time

from emo_debug import debugbench, evaluate, generate
from emo_debug.prompts import pick_demo
from emo_debug.run_files import CONFIG_FILE, REPORT_FILE, read_json

REPO_DIR = os.path.dirname(os.path.abspath(__file__))
EMO_REVISION = "007852b1e3d22222f8ee03c6a53fa30e47898dcb"
MODELS_PINNED_TO_EMO_REVISION = (generate.EMO_ID, generate.TINY_RANDOM_MODEL)
OLMOE_0125_ID = "allenai/OLMoE-1B-7B-0125"
OLMOE_0125_REVISION = "9b0c1aa87e34a20052389dce1f0cf01da783f654"  # as in emo/ in this repo
SETTINGS_THAT_DEFINE_A_RUN = (
    "dataset",
    "split",
    "mode",
    "backend",
    "model",
    "revision",
    "num_samples",
    "temperature",
    "top_p",
    "max_new_tokens",
    "review_tokens",
    "tester_tokens",
    "no_demo",
    "demo_id",
    "seed",
    "limit",
    "category",
    "dtype",
    "router_weights",
    "adapters",
    "pools",
    "routing",
)
SETTINGS_ADDED_AFTER_THE_FIRST_RUNS = (
    "tester_tokens",
    "router_weights",
    "adapters",
    "pools",
    "routing",
)
PATH_ARGUMENTS = (
    "data_dir",
    "runs_dir",
    "hf_cache",
    "debugbench_json",
    "router_weights",
    "adapters",
    "pools",
)


def tasks_path(data_dir, dataset):
    return os.path.join(data_dir, f"{dataset}_tasks.jsonl")


def load_tasks(data_dir, dataset):
    path = tasks_path(data_dir, dataset)
    if not os.path.exists(path):
        sys.exit(
            f"No prepared tasks at {path}. "
            f"Run: python run.py prepare --dataset {dataset}"
        )
    with open(path) as tasks_file:
        return [json.loads(line) for line in tasks_file]


def prepare(args):
    os.makedirs(args.data_dir, exist_ok=True)
    started_at = time.time()
    tasks = debugbench.prepare(
        tasks_path(args.data_dir, "debugbench"),
        cache_dir=args.hf_cache,
        workers=args.workers,
        limit=args.limit,
        local_json_path=args.debugbench_json,
    )
    evaluable_tasks = [task for task in tasks if task["validation"]["evaluable"]]
    minutes = (time.time() - started_at) / 60
    print(
        f"[prepare] {len(tasks)} tasks, {len(evaluable_tasks)} evaluable "
        f"({minutes:.1f} min)"
    )
    print(
        "[prepare] evaluable by split:",
        dict(collections.Counter(task["split"] for task in evaluable_tasks)),
    )
    exclusion_reasons = collections.Counter(
        task["validation"]["reason"]
        for task in tasks
        if not task["validation"]["evaluable"]
    )
    for reason, count in exclusion_reasons.most_common():
        print(f"   excluded {count:4d}  {reason}")


def selected_tasks(args):
    tasks = [
        task
        for task in load_tasks(args.data_dir, args.dataset)
        if task["validation"]["evaluable"]
    ]
    if args.split != "all":
        tasks = [task for task in tasks if task["split"] == args.split]
    if args.category:
        categories = args.category.split(",")
        tasks = [task for task in tasks if task["category"] in categories]
    tasks.sort(key=lambda task: task["task_id"])
    return tasks[: args.limit] if args.limit else tasks


def run_dir_of(args):
    if args.run_name:
        return os.path.join(args.runs_dir, args.run_name)
    model = args.model.split("/")[-1] if args.backend == "hf" else args.backend
    return os.path.join(
        args.runs_dir, f"{args.dataset}_{args.split}_{args.mode}_{model}"
    )


def worked_example(args):
    if args.no_demo:
        return None
    demo = pick_demo(load_tasks(args.data_dir, "debugbench"))
    if demo is None:
        print("[gen] warning: no DebugBench train demo available; running zero-shot")
    return demo


def save_or_check_config(args, run_dir):
    config_path = os.path.join(run_dir, CONFIG_FILE)
    config = {name: value for name, value in vars(args).items() if name != "func"}
    if not os.path.exists(config_path):
        with open(config_path, "w") as config_file:
            json.dump(config, config_file, indent=2)
        return
    saved_config = read_json(config_path)
    for name in SETTINGS_THAT_DEFINE_A_RUN:
        if name in SETTINGS_ADDED_AFTER_THE_FIRST_RUNS and name not in saved_config:
            continue
        if saved_config.get(name) != config.get(name):
            sys.exit(
                f"Run dir {run_dir} was created with {name}={saved_config.get(name)!r} "
                f"(now {config.get(name)!r}). Use a new --run-name, or "
                "pass the original value to resume."
            )


def backend_of(args):
    if args.backend != "hf":
        return generate.OracleBackend(args.backend)
    return generate.HFBackend(
        args.model,
        dtype=args.dtype,
        device_map=args.device_map or None,
        max_gpu_mem=args.max_gpu_mem,
        attn=args.attn,
        revision=(
            args.revision
            if args.model in MODELS_PINNED_TO_EMO_REVISION + (OLMOE_0125_ID,)
            else None
        ),
        router_weights=args.router_weights,
        adapters=args.adapters,
        pools=args.pools,
        routing=args.routing,
        fast_moe=not args.slow_moe,
    )


def generate_fixes(args):
    tasks = selected_tasks(args)
    demo = worked_example(args)
    args.demo_id = demo["task_id"] if demo else None
    run_dir = run_dir_of(args)
    os.makedirs(run_dir, exist_ok=True)
    save_or_check_config(args, run_dir)
    tasks = [task for task in tasks if task["task_id"] != args.demo_id]
    print(f"[gen] {len(tasks)} tasks -> {run_dir} (demo: {args.demo_id})")
    generate.GenerationRun(tasks, run_dir, backend_of(args), demo, args).run()


def evaluate_fixes(args):
    run_dir = run_dir_of(args)
    dataset = read_json(os.path.join(run_dir, CONFIG_FILE))["dataset"]
    tasks_by_id = {task["task_id"]: task for task in load_tasks(args.data_dir, dataset)}
    evaluate.evaluate_run(run_dir, tasks_by_id, workers=args.workers)
    evaluate.summarize(run_dir, tasks_by_id)
    with open(os.path.join(run_dir, REPORT_FILE)) as report_file:
        print(report_file.read())


def generate_then_evaluate(args):
    generate_fixes(args)
    evaluate_in_a_new_process = [
        sys.executable,
        os.path.abspath(__file__),
        "evaluate",
    ] + sys.argv[2:]
    sys.exit(subprocess.call(evaluate_in_a_new_process))


def compare(args):
    print(evaluate.compare(args.runs, args.out))


def add_common_arguments(parser):
    parser.add_argument("--dataset", choices=["debugbench"], default="debugbench")
    parser.add_argument("--data-dir", default=os.path.join(REPO_DIR, "data"))
    parser.add_argument(
        "--hf-cache", default=None, help="Hugging Face cache dir (default: HF_HOME)"
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=max(1, (os.cpu_count() or 2) - 1),
        help="parallel test processes",
    )
    parser.add_argument(
        "--limit", type=int, default=None, help="only the first N tasks/problems"
    )


def add_run_arguments(parser):
    parser.add_argument(
        "--split", default="test", choices=["train", "validation", "test", "all"]
    )
    parser.add_argument(
        "--mode",
        default="fixer",
        choices=[
            "fixer",
            "reviewer_fixer",
            "oracle_review_fixer",
            "tester_fixer",
            "oracle_tests_fixer",
            "reviewer_fixer_tester",
            "oracle_review_fixer_tester",
        ],
        help="tester_fixer: the model writes test cases, the Fixer sees them. "
        "oracle_tests_fixer: the Fixer sees what the buggy code does on the "
        "scoring tests (upper bound for the Tester). "
        "reviewer_fixer_tester / oracle_review_fixer_tester: review (model / dataset "
        "bug_explanation) -> Fixer -> Tester writes tests for the fixed code",
    )
    parser.add_argument(
        "--backend",
        default="hf",
        choices=["hf", "reference", "identity"],
        help="hf = run a model; reference/identity = harness sanity baselines",
    )
    parser.add_argument(
        "--model",
        default=os.environ.get("EMO_MODEL", generate.EMO_ID),
        help="HF model id, a local checkpoint folder (default: env EMO_MODEL if set), "
        "or 'tiny-random' for a smoke test",
    )
    parser.add_argument(
        "--revision",
        default=None,
        help=f"pinned commit (default: {EMO_REVISION[:7]} for EMO, "
        f"{OLMOE_0125_REVISION[:7]} for {OLMOE_0125_ID})",
    )
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--runs-dir", default=os.path.join(REPO_DIR, "runs"))
    parser.add_argument(
        "--category", default=None, help="DebugBench: comma list of categories"
    )
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-samples", type=int, default=1)
    parser.add_argument("--temperature", type=float, default=0.0, help="0 = greedy")
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--review-tokens", type=int, default=192)
    parser.add_argument("--tester-tokens", type=int, default=192)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--no-demo", action="store_true", help="zero-shot (no worked example)"
    )
    parser.add_argument(
        "--log-routing",
        action="store_true",
        help="record per-layer expert counts on each role prompt",
    )
    parser.add_argument(
        "--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"]
    )
    parser.add_argument("--device-map", default="auto", help="'' to disable")
    parser.add_argument(
        "--max-gpu-mem", default=None, help="e.g. 36GiB; rest is offloaded to CPU"
    )
    parser.add_argument(
        "--attn", default="sdpa", choices=["sdpa", "eager", "flash_attention_2"]
    )
    parser.add_argument(
        "--router-weights", default=None, help="routers_*.pt from emo/role_train.py"
    )
    parser.add_argument(
        "--adapters", default=None, help="adapters_*.pt (expert LoRA) from emo/role_train.py"
    )
    parser.add_argument(
        "--pools", default=None, help="pools.json from emo/role_train.py (for --routing pools)"
    )
    parser.add_argument(
        "--routing",
        default="free",
        choices=["free", "pools"],
        help="pools: each role routes only inside its trained pool "
        "(fixer->programmer, reviewer->planner, tester->tester)",
    )
    parser.add_argument(
        "--slow-moe",
        action="store_true",
        help="keep EMO's released MoE loop over all experts (fast loop gives the same output)",
    )


def parsed_arguments():
    parser = argparse.ArgumentParser(
        description="Run EMO on DebugBench and score its fixes. See README.md."
    )
    commands = parser.add_subparsers(dest="cmd", required=True)

    prepare_parser = commands.add_parser(
        "prepare", help="download a dataset, build local tests, validate them"
    )
    add_common_arguments(prepare_parser)
    prepare_parser.add_argument(
        "--debugbench-json",
        default=os.environ.get("DEBUGBENCH_JSON"),
        help="local copy of DebugBench eval.json instead of downloading "
        "(env DEBUGBENCH_JSON)",
    )
    prepare_parser.set_defaults(func=prepare)

    for name, command, command_help in (
        ("generate", generate_fixes, "run the model"),
        ("evaluate", evaluate_fixes, "score a run and write report.md"),
        ("all", generate_then_evaluate, "generate + evaluate"),
    ):
        run_parser = commands.add_parser(name, help=command_help)
        add_common_arguments(run_parser)
        add_run_arguments(run_parser)
        run_parser.set_defaults(func=command)

    compare_parser = commands.add_parser("compare", help="one table across runs")
    compare_parser.add_argument("runs", nargs="+")
    compare_parser.add_argument(
        "--out", default=os.path.join(REPO_DIR, "runs", "comparison.md")
    )
    compare_parser.set_defaults(func=compare)

    args = parser.parse_args()
    if getattr(args, "revision", "unset") is None:
        args.revision = (
            OLMOE_0125_REVISION if args.model == OLMOE_0125_ID else EMO_REVISION
        )
    for name in PATH_ARGUMENTS:
        if getattr(args, name, None):
            setattr(args, name, os.path.abspath(getattr(args, name)))
    return args


def main():
    args = parsed_arguments()
    args.func(args)


if __name__ == "__main__":
    main()
