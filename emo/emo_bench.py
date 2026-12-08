"""A small, completion-based HumanEval experiment for EMO. Python 3.10+, Linux."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import gzip
import hashlib
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import random
import signal
import subprocess
import sys
import tempfile
import time
import urllib.request

MODEL = "allenai/Emo_1b14b_1T"
MODEL_REVISION = "007852b1e3d22222f8ee03c6a53fa30e47898dcb"
# Pinned revisions; any other model id defaults to "main".
REVISIONS = {MODEL: MODEL_REVISION,
             # A conventionally pretrained MoE (64 routed experts, top-8, no shared expert), for EMO-style fine-tuning.
             "allenai/OLMoE-1B-7B-0125": "9b0c1aa87e34a20052389dce1f0cf01da783f654"}
# MoE block classes the routing hooks understand. Both expose `gate` (Linear -> logits per expert, routed
# experts first), `experts` (MLPs with gate/up/down_proj), `num_experts` and `top_k`. EMO adds shared experts.
MOE_BLOCKS = ("EmoSparseMoeBlock", "OlmoeSparseMoeBlock")
DATA_REVISION = "6d43fb980f9fee3c892a914eda09951f772ad10d"
DATA_URL = f"https://raw.githubusercontent.com/openai/human-eval/{DATA_REVISION}/data/HumanEval.jsonl.gz"
# HumanEvalFix-Python (HumanEvalPack, Muennighoff et al. 2023): buggy function + its tests -> fixed function.
FIX_REVISION = "9a41762f73a8cb23bb5811b73d5aab164efcf378"
FIX_URL = f"https://huggingface.co/datasets/bigcode/humanevalpack/resolve/{FIX_REVISION}/python/test-00000-of-00001.parquet"
# Column-zero boundaries only: keep nested functions and comments in the body.
STOP_STRINGS = ("\ndef ", "\nclass ", "\nasync def ", "\nif __name__", "\n#", "\n```")


def default_revision(model):
    return REVISIONS.get(model, "main")


def moe_blocks(model):
    """One MoE block per decoder layer, in layer order."""
    blocks = [m for m in model.modules() if type(m).__name__ in MOE_BLOCKS]
    if len(blocks) != model.config.num_hidden_layers:
        raise RuntimeError(f"Expected one MoE block per layer ({MOE_BLOCKS}), found {len(blocks)}")
    return blocks


def num_shared(block):
    """Always-on experts: their logits come last and are never restricted (EMO: 1, OLMoE: 0)."""
    return getattr(block, "num_shared_experts", 0)


def read_jsonl(path):
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows):
    with open(path, "x", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_problems(path):
    rows = read_jsonl(path)
    if not rows:
        raise ValueError("Problem file is empty")
    problems = {}
    for row in rows:
        for key in ("task_id", "prompt", "test", "entry_point"):
            if not isinstance(row.get(key), str) or not row[key]:
                raise ValueError(f"Missing/invalid {key} in problem")
        if row["task_id"] in problems:
            raise ValueError(f"Duplicate task: {row['task_id']}")
        if not row["entry_point"].isidentifier():
            raise ValueError("Entry point must be a Python identifier")
        problems[row["task_id"]] = row
    return problems


PROBLEM_KEYS = ("task_id", "prompt", "test", "entry_point", "exec_prefix", "buggy_solution", "bug_type")


def select_problems(problems, limit, seed):
    rows = sorted(problems.values(), key=lambda p: p["task_id"])
    if limit < 0 or limit > len(rows):
        raise ValueError(f"--limit must be between 0 and {len(rows)} (0 = all)")
    if limit:
        rows = random.Random(seed).sample(rows, limit)
    return sorted(rows, key=lambda p: p["task_id"])


def trim_completion(text):
    positions = [text.find(s) for s in STOP_STRINGS if s in text]
    # Do not strip indentation or repair invalid model output.
    return text[:min(positions)] if positions else text


def prepare(args):
    path = Path(args.problems)
    if path.exists():
        print(f"Already present: {path} ({len(load_problems(path))} problems)")
        return
    with urllib.request.urlopen(DATA_URL, timeout=60) as response:
        content = response.read()
    rows = [json.loads(line) for line in gzip.decompress(content).decode().splitlines() if line]
    if len(rows) != 164 or len({r["task_id"] for r in rows}) != 164:
        raise ValueError("Expected 164 unique HumanEval problems")
    path.parent.mkdir(parents=True, exist_ok=True)
    # Reference solutions are deliberately excluded from the experiment files.
    write_jsonl(path, [{k: r[k] for k in ("task_id", "prompt", "test", "entry_point")} for r in rows])
    write_json(str(path) + ".source.json", {"url": DATA_URL, "revision": DATA_REVISION,
               "download_sha256": hashlib.sha256(content).hexdigest(), "problems_sha256": digest(path)})
    print(f"Prepared {len(rows)} problems: {path}")


def fix_prompt(r):
    """OctoPack's HumanEvalFixTests context (buggy code + its tests, then the instruction) as a raw completion:
    the model continues from the function's declaration again and writes the fixed body."""
    return (r["declaration"] + r["buggy_solution"] + "\n" + r["test"].strip() + "\n\n"
            + f"# Fix bugs in {r['entry_point']}.\n" + r["declaration"])


def prepare_fix(args):
    import io
    import pyarrow.parquet as pq
    path = Path(args.problems)
    if path.exists():
        print(f"Already present: {path} ({len(load_problems(path))} problems)")
        return
    with urllib.request.urlopen(FIX_URL, timeout=60) as response:
        content = response.read()
    rows = pq.read_table(io.BytesIO(content)).to_pylist()
    if len(rows) != 164 or len({r["task_id"] for r in rows}) != 164:
        raise ValueError("Expected 164 unique HumanEvalFix-Python problems")
    path.parent.mkdir(parents=True, exist_ok=True)
    # The fixed function is executed after only its declaration (exec_prefix), not after the buggy code.
    # Canonical solutions are deliberately excluded.
    write_jsonl(path, [{"task_id": r["task_id"], "prompt": fix_prompt(r), "exec_prefix": r["import"] + r["declaration"],
                        "test": r["test_setup"] + r["test"], "entry_point": r["entry_point"],
                        "buggy_solution": r["buggy_solution"], "bug_type": r["bug_type"]} for r in rows])
    write_json(str(path) + ".source.json", {"url": FIX_URL, "revision": FIX_REVISION,
               "download_sha256": hashlib.sha256(content).hexdigest(), "problems_sha256": digest(path),
               "prompt_format": "humanevalfix_tests_completion (see emo_bench.fix_prompt)"})
    print(f"Prepared {len(rows)} problems: {path}")


def generate(args):
    problems = select_problems(load_problems(args.problems), args.limit, args.seed)
    out = Path(args.output)
    if out.exists():
        raise ValueError(f"Output already exists: {out}. Choose a new directory to preserve the run.")
    revision = args.revision or default_revision(args.model)
    settings = {
        "model": args.model, "requested_revision": revision,
        "dataset_sha256": digest(args.problems), "task_ids": [p["task_id"] for p in problems],
        "seed": args.seed, "max_new_tokens": args.max_new_tokens, "dtype": args.dtype,
        "device_map": args.device_map,
        "prompt_format": "humanevalfix_tests_completion" if "exec_prefix" in problems[0] else "raw_function_completion",
        "do_sample": False, "num_beams": 1, "samples_per_task": 1,
        "stop_strings": list(STOP_STRINGS), "dry_run": args.dry_run,
        "created_at": datetime.now(timezone.utc).isoformat(), "python": sys.version,
    }
    out.mkdir(parents=True)
    write_jsonl(out / "problems.jsonl", [{k: p[k] for k in PROBLEM_KEYS if k in p} for p in problems])
    write_jsonl(out / "prompts.jsonl", [{"task_id": p["task_id"], "prompt": p["prompt"]} for p in problems])
    settings["selected_problems_sha256"] = digest(out / "problems.jsonl")
    write_json(out / "metadata.json", settings)
    if args.dry_run:
        print(f"Prepared {len(problems)} raw prompts in {out}; no model loaded or code executed.")
        return

    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig, StoppingCriteria, StoppingCriteriaList

    if transformers.__version__ != "4.57.1":
        raise RuntimeError("EMO uses custom Transformers code. Install requirements.txt in a fresh venv (transformers==4.57.1).")
    if args.device_map != "cpu" and not torch.cuda.is_available():
        raise RuntimeError("No CUDA GPU available. Run on an allocated GPU node, or explicitly use --device-map cpu --dtype float32.")
    if args.dtype == "bfloat16" and torch.cuda.is_available() and not torch.cuda.is_bf16_supported():
        raise RuntimeError("GPU does not support bfloat16; use --dtype float16.")
    transformers.set_seed(args.seed)
    common = {"revision": revision, "trust_remote_code": True, "local_files_only": args.local_files_only}
    tokenizer = AutoTokenizer.from_pretrained(args.model, **common)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, **common, torch_dtype=getattr(torch, args.dtype),
        device_map=args.device_map, attn_implementation="eager",
    ).eval()
    model.config.output_router_logits = False
    # Optional fine-tuned routing (role_train.py). Without these flags the released checkpoint runs unchanged.
    if args.router_weights:
        trained = torch.load(args.router_weights)
        gates = [m.gate for m in moe_blocks(model)]
        with torch.no_grad():
            for l, g in enumerate(gates):
                g.weight.copy_(trained[f"layer{l}"].to(g.weight.device, g.weight.dtype))
    if args.adapters:
        from lora import load_lora
        load_lora(model, args.adapters)
    if args.role_pool:
        # Every position routes inside one role's pool, e.g. programmer, as that agent would at inference.
        from role_train import RouterHooks
        pools_path, role = args.role_pool.rsplit(":", 1)
        layers = json.load(open(pools_path))["layers"][role]
        hooks = RouterHooks(model)
        member = torch.zeros(len(layers), hooks.n_routed, dtype=torch.bool)
        for l, pl in enumerate(layers):
            member[l, pl.get("allowed", pl["core"] + pl["private"])] = True
        bias = torch.nn.functional.pad(torch.where(member, 0.0, -1e9), (0, model.config.num_experts - hooks.n_routed))
        hooks.bias = bias[:, None, :].to(model.get_input_embeddings().weight.device)
    settings.update({"router_weights": args.router_weights, "adapters": args.adapters, "role_pool": args.role_pool,
                     "router_weights_sha256": digest(args.router_weights) if args.router_weights else None,
                     "adapters_sha256": digest(args.adapters) if args.adapters else None})
    settings.update({"resolved_revision": getattr(model.config, "_commit_hash", None),
                     "packages": {p: version(p) for p in ("torch", "transformers", "accelerate", "huggingface-hub")},
                     "gpu_names": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
                     "attention": "eager", "model_config": model.config.to_dict()})
    write_json(out / "metadata.json", settings)
    eos = tokenizer.eos_token_id
    if eos is None:
        eos = model.generation_config.eos_token_id
    pad = tokenizer.pad_token_id
    if pad is None:
        pad = eos[0] if isinstance(eos, list) else eos
    # A fresh config avoids inheriting sampling/repetition settings from the checkpoint.
    config = GenerationConfig(do_sample=False, num_beams=1, max_new_tokens=args.max_new_tokens,
                              eos_token_id=eos, pad_token_id=pad, use_cache=True)

    class StopOnBoundary(StoppingCriteria):
        def __init__(self, prompt_length):
            self.prompt_length = prompt_length

        def __call__(self, input_ids, scores, **kwargs):
            text = tokenizer.decode(input_ids[0, self.prompt_length:], skip_special_tokens=True,
                                    clean_up_tokenization_spaces=False)
            return any(s in text for s in STOP_STRINGS)

    started = time.monotonic()
    with (out / "samples.jsonl").open("x", encoding="utf-8") as f:
        for i, problem in enumerate(problems):
            inputs = tokenizer(problem["prompt"], return_tensors="pt", return_token_type_ids=False,
                               add_special_tokens=False)
            length = inputs["input_ids"].shape[1]
            context = getattr(model.config, "max_position_embeddings", None)
            if context and length + args.max_new_tokens > context:
                raise ValueError(f"{problem['task_id']}: prompt + generation exceeds context {context}; reduce --max-new-tokens")
            inputs = inputs.to(model.get_input_embeddings().weight.device)
            task_started = time.monotonic()
            with torch.inference_mode():
                tokens = model.generate(**inputs, generation_config=config,
                                        stopping_criteria=StoppingCriteriaList([StopOnBoundary(length)]))
            new_tokens = tokens[0, length:]
            raw = tokenizer.decode(new_tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False)
            completion = trim_completion(raw)
            row = {"task_id": problem["task_id"], "completion": completion, "raw_completion": raw,
                   "prompt_tokens": length, "generated_tokens": len(new_tokens),
                   "hit_token_limit": len(new_tokens) >= args.max_new_tokens,
                   "seconds": time.monotonic() - task_started}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            print(f"[{i + 1}/{len(problems)}] {problem['task_id']} {len(new_tokens)} tokens", flush=True)
    settings.update({"generation_complete": True, "generation_seconds": time.monotonic() - started,
                     "samples_sha256": digest(out / "samples.jsonl")})
    write_json(out / "metadata.json", settings)
    print(f"Generated {len(problems)} completions in {out}")


# Executed in a separate interpreter, with resource limits and a temporary cwd.
# These limits are NOT a security sandbox. Use a disposable container for model output.
WORKER = r'''
import contextlib, json, math, resource, sys
payload = json.load(sys.stdin)
memory = payload["memory_mb"] * 1024 * 1024
resource.setrlimit(resource.RLIMIT_AS, (memory, memory))
cpu = max(1, math.ceil(payload["timeout"]))
resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu + 1))
resource.setrlimit(resource.RLIMIT_FSIZE, (1024 * 1024, 1024 * 1024))
resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
class Sink:
    def write(self, value): return len(value)
    def flush(self): pass
try:
    with contextlib.redirect_stdout(Sink()), contextlib.redirect_stderr(Sink()):
        exec(compile(payload["program"], "<completion>", "exec"), {})
    result = {"passed": True, "result": "passed"}
except BaseException as error:
    result = {"passed": False, "result": type(error).__name__, "detail": str(error)[:500]}
print(json.dumps(result))
'''


def check_completion(problem, completion, timeout=3.0, memory_mb=512):
    program = problem.get("exec_prefix", problem["prompt"]) + completion + "\n" + problem["test"] + "\ncheck(" + problem["entry_point"] + ")\n"
    payload = json.dumps({"program": program, "timeout": timeout, "memory_mb": memory_mb})
    with tempfile.TemporaryDirectory(prefix="emo-eval-") as cwd:
        proc = subprocess.Popen([sys.executable, "-I", "-c", WORKER], cwd=cwd,
                                env={"PATH": os.defpath, "OMP_NUM_THREADS": "1"},
                                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                text=True, start_new_session=True)
        try:
            stdout, _ = proc.communicate(payload, timeout=timeout + 1)
        except subprocess.TimeoutExpired:
            return {"passed": False, "result": "timed out"}
        finally:
            # Also terminate children that outlive the main interpreter.
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait()
            for stream in (proc.stdin, proc.stdout):
                if stream is not None:
                    stream.close()
        if proc.returncode != 0:
            return {"passed": False, "result": "timed out" if proc.returncode in (-signal.SIGXCPU, -signal.SIGKILL) else "process failed"}
        try:
            result = json.loads(stdout)
            if not isinstance(result.get("passed"), bool) or not isinstance(result.get("result"), str):
                raise ValueError("Invalid worker result")
            return result
        except (ValueError, AttributeError):
            return {"passed": False, "result": "invalid worker output"}


def validate_samples(problems, samples):
    ids = [s.get("task_id") for s in samples]
    if len(ids) != len(set(ids)):
        raise ValueError("Expected exactly one completion per task; duplicate task IDs found")
    if set(ids) != set(problems):
        raise ValueError("Samples must cover every selected problem exactly once; run may be incomplete")
    if any(not isinstance(s.get("completion"), str) for s in samples):
        raise ValueError("Every sample needs a string completion")


def evaluate(args):
    run = Path(args.run)
    metadata = json.loads((run / "metadata.json").read_text())
    if metadata.get("dry_run") or not metadata.get("generation_complete"):
        raise ValueError("Cannot score a dry run or incomplete generation")
    for filename, key in (("problems.jsonl", "selected_problems_sha256"), ("samples.jsonl", "samples_sha256")):
        if digest(run / filename) != metadata[key]:
            raise ValueError(f"{filename} changed since generation")
    problems = load_problems(run / "problems.jsonl")
    samples = read_jsonl(run / "samples.jsonl")
    validate_samples(problems, samples)
    results = [{"task_id": s["task_id"], **check_completion(problems[s["task_id"]], s["completion"], args.timeout, args.memory_mb)} for s in samples]
    passed = sum(r["passed"] for r in results)
    fix = any("exec_prefix" in p for p in problems.values())
    summary = {"benchmark": "HumanEvalFix-Python (HumanEvalPack tests)" if fix else "HumanEval (original tests)", "model": metadata["model"],
               "revision": metadata.get("resolved_revision", metadata.get("requested_revision")),
               "num_tasks": len(results), "passed": passed, "pass@1": passed / len(results),
               "decoding": "greedy, one completion per task",
               "full_benchmark": len(results) == 164 and set(problems) == {f"{'Python' if fix else 'HumanEval'}/{i}" for i in range(164)},
               "failure_counts": dict(Counter(r["result"] for r in results if not r["passed"])),
               "token_limit_count": sum(s.get("hit_token_limit", False) for s in samples),
               # Fix only: completions that repeat the buggy body unchanged (whitespace-insensitive).
               "unchanged_buggy_count": sum(problems[s["task_id"]]["buggy_solution"].split() == s["completion"].split()
                                            for s in samples) if fix else None,
               "timeout_seconds": args.timeout, "memory_mb": args.memory_mb,
               "python": sys.version, "samples_sha256": digest(run / "samples.jsonl")}
    # Reevaluation is allowed; generation artifacts are never modified.
    (run / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in results))
    write_json(run / "summary.json", summary)
    print(json.dumps(summary, indent=2))


def positive_int(text):
    value = int(text)
    if value <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return value


def positive_float(text):
    value = float(text)
    if not math.isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError("must be finite and positive")
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare", help="download the pinned official HumanEval data")
    prep.add_argument("--problems", default="data/humaneval.jsonl")
    prep.set_defaults(func=prepare)
    pfix = commands.add_parser("prepare-fix", help="download the pinned HumanEvalFix-Python data (needs pyarrow)")
    pfix.add_argument("--problems", default="data/humanevalfix_python.jsonl")
    pfix.set_defaults(func=prepare_fix)
    gen = commands.add_parser("generate", help="generate raw Python completions; does not execute them")
    gen.add_argument("--problems", default="data/humaneval.jsonl")
    gen.add_argument("--model", default=MODEL)
    gen.add_argument("--revision", help="Hub revision; EMO default is pinned, other models default to main")
    gen.add_argument("--output", required=True)
    gen.add_argument("--limit", type=int, default=20, help="seeded subset size; 0 = all 164")
    gen.add_argument("--seed", type=int, default=42)
    gen.add_argument("--max-new-tokens", type=positive_int, default=512)
    gen.add_argument("--dtype", choices=("bfloat16", "float16", "float32"), default="bfloat16")
    gen.add_argument("--device-map", choices=("auto", "cuda", "cpu"), default="auto")
    gen.add_argument("--local-files-only", action="store_true")
    gen.add_argument("--dry-run", action="store_true")
    gen.add_argument("--router-weights", help="routers_*.pt from role_train.py")
    gen.add_argument("--adapters", help="adapters_*.pt (expert LoRA) from role_train.py")
    gen.add_argument("--role-pool", help="pools.json:ROLE, e.g. runs/.../pools.json:programmer, to restrict routing")
    gen.set_defaults(func=generate)
    ev = commands.add_parser("evaluate", help="execute completions against tests; run inside an isolated container")
    ev.add_argument("--run", required=True)
    ev.add_argument("--timeout", type=positive_float, default=3.0)
    ev.add_argument("--memory-mb", type=positive_int, default=512)
    ev.set_defaults(func=evaluate)
    args = parser.parse_args()
    try:
        args.func(args)
    except (ValueError, RuntimeError, OSError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
