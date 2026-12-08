"""Qwen3.5 HumanEval baselines run under EMO's evaluation protocol. Python 3.10+, Linux.

Task selection, prompt format, decoding settings, completion trimming and scoring
are imported from `emo_bench`, so baseline numbers are directly comparable to the
EMO run. Only model loading differs: Qwen3.5 is a hybrid (Gated DeltaNet + gated
attention) vision-language architecture that needs Transformers 5.x, while
`emo_bench` pins 4.57.1 for EMO's custom modeling code. The two therefore live in
separate environments; see scripts/setup_qwen.sh.
"""

import argparse
from datetime import datetime, timezone
from importlib.metadata import version
import json
from pathlib import Path
import sys
import time

import emo_bench as bench

# qwen3_5 support landed in Transformers 5.2; 4.57.1 (the EMO pin) cannot load it.
MIN_TRANSFORMERS = (5, 2)
# The pretrained-only checkpoints match EMO's raw-completion protocol. The
# post-trained repos are offered for a separate, clearly labelled comparison;
# they are still prompted without a chat template, which understates them.
BASELINES = {
    "0.8b": ("Qwen/Qwen3.5-0.8B-Base", "dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68"),
    "2b": ("Qwen/Qwen3.5-2B-Base", "b1485b2fa6dfa1287294f269f5fb618e03d52d7c"),
    "0.8b-instruct": ("Qwen/Qwen3.5-0.8B", "2fc06364715b967f1860aea9cf38778875588b17"),
    "2b-instruct": ("Qwen/Qwen3.5-2B", "15852e8c16360a2fea060d615a32b45270f8a8fc"),
}
DEFAULT_MODELS = ("0.8b", "2b")


def resolve_model(name):
    """Return (hub id, pinned revision) for an alias, a known hub id, or any hub id."""
    if name in BASELINES:
        return BASELINES[name]
    for model, revision in BASELINES.values():
        if name == model:
            return model, revision
    return name, "main"


def run_directory(root, name):
    """One subdirectory per model so a single job can hold several baselines."""
    return Path(root) / (name if name in BASELINES else name.replace("/", "__"))


def check_environment(args):
    import torch
    import transformers

    installed = transformers.__version__
    try:
        release = tuple(int(part) for part in installed.split(".")[:2])
    except ValueError:
        raise RuntimeError(f"Cannot parse Transformers version {installed!r}")
    if release < MIN_TRANSFORMERS:
        raise RuntimeError(
            f"Qwen3.5 needs transformers>={'.'.join(map(str, MIN_TRANSFORMERS))}; found {installed}. "
            "The EMO environment pins 4.57.1 and cannot load qwen3_5. "
            "Run bash scripts/setup_qwen.sh and use .venv-qwen/bin/python."
        )
    if args.device_map != "cpu" and not torch.cuda.is_available():
        raise RuntimeError("No CUDA GPU available. Run on an allocated GPU node, or explicitly use --device-map cpu --dtype float32.")
    if args.dtype == "bfloat16" and torch.cuda.is_available() and not torch.cuda.is_bf16_supported():
        raise RuntimeError("GPU does not support bfloat16; use --dtype float16.")
    return torch, transformers


def load_model(args, model_id, revision, torch, transformers):
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    # No trust_remote_code: qwen3_5 is native in Transformers 5.x and the repos
    # ship no custom code.
    #
    # Load Qwen3_5ForConditionalGeneration, the architecture named in config.json,
    # NOT AutoModelForCausalLM. Qwen3.5 is a vision-language checkpoint that stores
    # its text stack under `model.language_model.*`; AutoModelForCausalLM selects
    # the text-only Qwen3_5ForCausalLM, which expects `model.*` and has no
    # conversion mapping, so all 320 text tensors would be silently left randomly
    # initialised and the baseline would score noise. The vision tower adds ~90M
    # unused parameters and is never fed an image: prompts are text only.
    common = {"revision": revision, "local_files_only": args.local_files_only}
    tokenizer = AutoTokenizer.from_pretrained(model_id, **common)
    model, loading_info = AutoModelForImageTextToText.from_pretrained(
        model_id, **common, dtype=getattr(torch, args.dtype),
        device_map=args.device_map, attn_implementation=args.attn_implementation,
        output_loading_info=True,
    )
    tied = getattr(type(model), "_tied_weights_keys", {}) or {}
    missing = [key for key in loading_info.get("missing_keys", []) if key not in tied]
    if missing:
        # A partly random model still generates fluent-looking text, so refuse
        # rather than publish a baseline number that measures nothing.
        raise RuntimeError(
            f"{model_id}: {len(missing)} weights are absent from the checkpoint "
            f"(e.g. {missing[:3]}), so the model would be partly randomly initialised. "
            "Check --revision and the installed Transformers version."
        )
    return tokenizer, model.eval()


def generate_one(args, name, out, torch, transformers):
    model_id, revision = resolve_model(name)
    revision = args.revision or revision
    problems = bench.select_problems(bench.load_problems(args.problems), args.limit, args.seed)
    settings = {
        "model": model_id, "requested_revision": revision,
        "dataset_sha256": bench.digest(args.problems), "task_ids": [p["task_id"] for p in problems],
        "seed": args.seed, "max_new_tokens": args.max_new_tokens, "dtype": args.dtype,
        "device_map": args.device_map, "prompt_format": "raw_function_completion",
        "do_sample": False, "num_beams": 1, "samples_per_task": 1,
        "stop_strings": list(bench.STOP_STRINGS), "dry_run": args.dry_run,
        "created_at": datetime.now(timezone.utc).isoformat(), "python": sys.version,
        # Recorded so a baseline run is never mistaken for the EMO run it mirrors.
        "role": "baseline", "protocol_source": "emo_bench.py", "protocol_reference_model": bench.MODEL,
        "baseline_alias": name if name in BASELINES else None,
    }
    out.mkdir(parents=True)
    bench.write_jsonl(out / "problems.jsonl", [{k: p[k] for k in ("task_id", "prompt", "test", "entry_point")} for p in problems])
    bench.write_jsonl(out / "prompts.jsonl", [{"task_id": p["task_id"], "prompt": p["prompt"]} for p in problems])
    settings["selected_problems_sha256"] = bench.digest(out / "problems.jsonl")
    bench.write_json(out / "metadata.json", settings)
    if args.dry_run:
        print(f"Prepared {len(problems)} raw prompts in {out}; no model loaded or code executed.")
        return

    from transformers import GenerationConfig, StoppingCriteria, StoppingCriteriaList

    transformers.set_seed(args.seed)
    tokenizer, model = load_model(args, model_id, revision, torch, transformers)
    text_config = model.config.get_text_config()
    settings.update({"resolved_revision": getattr(model.config, "_commit_hash", None),
                     "packages": {p: version(p) for p in ("torch", "transformers", "accelerate", "huggingface-hub")},
                     "gpu_names": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
                     "attention": args.attn_implementation, "model_class": type(model).__name__,
                     "model_config": model.config.to_dict()})
    bench.write_json(out / "metadata.json", settings)
    eos = tokenizer.eos_token_id
    if eos is None:
        eos = model.generation_config.eos_token_id
    pad = tokenizer.pad_token_id
    if pad is None:
        pad = eos[0] if isinstance(eos, list) else eos
    settings.update({"eos_token_id": eos, "pad_token_id": pad})
    # A fresh config avoids inheriting sampling/repetition settings from the checkpoint.
    config = GenerationConfig(do_sample=False, num_beams=1, max_new_tokens=args.max_new_tokens,
                              eos_token_id=eos, pad_token_id=pad, use_cache=True)

    class StopOnBoundary(StoppingCriteria):
        def __init__(self, prompt_length):
            self.prompt_length = prompt_length

        def __call__(self, input_ids, scores, **kwargs):
            text = tokenizer.decode(input_ids[0, self.prompt_length:], skip_special_tokens=True,
                                    clean_up_tokenization_spaces=False)
            return any(s in text for s in bench.STOP_STRINGS)

    started = time.monotonic()
    with (out / "samples.jsonl").open("x", encoding="utf-8") as f:
        for i, problem in enumerate(problems):
            inputs = tokenizer(problem["prompt"], return_tensors="pt", return_token_type_ids=False,
                               add_special_tokens=False)
            length = inputs["input_ids"].shape[1]
            context = getattr(text_config, "max_position_embeddings", None)
            if context and length + args.max_new_tokens > context:
                raise ValueError(f"{problem['task_id']}: prompt + generation exceeds context {context}; reduce --max-new-tokens")
            inputs = inputs.to(model.get_input_embeddings().weight.device)
            task_started = time.monotonic()
            with torch.inference_mode():
                tokens = model.generate(**inputs, generation_config=config,
                                        stopping_criteria=StoppingCriteriaList([StopOnBoundary(length)]))
            new_tokens = tokens[0, length:]
            raw = tokenizer.decode(new_tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False)
            completion = bench.trim_completion(raw)
            row = {"task_id": problem["task_id"], "completion": completion, "raw_completion": raw,
                   "prompt_tokens": length, "generated_tokens": len(new_tokens),
                   "hit_token_limit": len(new_tokens) >= args.max_new_tokens,
                   "seconds": time.monotonic() - task_started}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            print(f"[{name}] [{i + 1}/{len(problems)}] {problem['task_id']} {len(new_tokens)} tokens", flush=True)
    settings.update({"generation_complete": True, "generation_seconds": time.monotonic() - started,
                     "samples_sha256": bench.digest(out / "samples.jsonl")})
    bench.write_json(out / "metadata.json", settings)
    print(f"Generated {len(problems)} completions for {model_id} in {out}")
    # Free the GPU before the next baseline in the same process.
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def generate(args):
    if args.revision and len(args.models) != 1:
        raise ValueError("--revision applies to a single model; pass one --models entry")
    targets = []
    for name in args.models:
        out = run_directory(args.output, name)
        if out.exists():
            raise ValueError(f"Output already exists: {out}. Choose a new directory to preserve the run.")
        if out in [t[1] for t in targets]:
            raise ValueError(f"Duplicate model requested: {name}")
        targets.append((name, out))
    # Check every destination and the environment before loading the first model,
    # so a long run never dies on a problem that was visible at the start.
    torch, transformers = (None, None) if args.dry_run else check_environment(args)
    for name, out in targets:
        generate_one(args, name, out, torch, transformers)
    if not args.dry_run:
        print("\nScore each run (in an isolated environment) with:")
        for _, out in targets:
            print(f"  python emo_bench.py evaluate --run {out}")
        print("  python qwen_baseline.py compare " + " ".join(str(out) for _, out in targets))


def compare(args):
    """Tabulate summary.json from finished runs, e.g. EMO against both baselines."""
    rows = []
    for run in args.runs:
        path = Path(run) / "summary.json"
        if not path.exists():
            raise ValueError(f"No summary.json in {run}; run `python emo_bench.py evaluate --run {run}` first")
        summary = json.loads(path.read_text())
        metadata = json.loads((Path(run) / "metadata.json").read_text())
        rows.append({"run": str(run), "model": summary["model"], "role": metadata.get("role", "primary"),
                     "num_tasks": summary["num_tasks"], "full_benchmark": summary["full_benchmark"],
                     "passed": summary["passed"], "pass@1": summary["pass@1"],
                     "token_limit_count": summary["token_limit_count"],
                     "selected_problems_sha256": metadata.get("selected_problems_sha256")})
    protocols = {r["selected_problems_sha256"] for r in rows}
    width = max(len(r["model"]) for r in rows)
    print(f"{'model'.ljust(width)}  {'tasks':>5}  {'passed':>6}  {'pass@1':>7}  {'tok-limit':>9}  run")
    for r in sorted(rows, key=lambda r: -r["pass@1"]):
        print(f"{r['model'].ljust(width)}  {r['num_tasks']:>5}  {r['passed']:>6}  {r['pass@1']:>7.4f}  "
              f"{r['token_limit_count']:>9}  {r['run']}")
    if len(protocols) > 1:
        print("\nWARNING: these runs do not share a task selection; pass@1 is not comparable across them.")
    if args.json:
        bench.write_json(args.json, rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    gen = commands.add_parser("generate", help="generate raw Python completions for one or more Qwen3.5 baselines")
    gen.add_argument("--problems", default="data/humaneval.jsonl")
    gen.add_argument("--models", nargs="+", default=list(DEFAULT_MODELS),
                     help=f"aliases {sorted(BASELINES)} or full hub ids (default: {' '.join(DEFAULT_MODELS)})")
    gen.add_argument("--revision", help="Hub revision; overrides the pin, and only with a single --models entry")
    gen.add_argument("--output", required=True, help="root directory; each model writes <output>/<alias>")
    gen.add_argument("--limit", type=int, default=20, help="seeded subset size; 0 = all 164")
    gen.add_argument("--seed", type=int, default=42)
    gen.add_argument("--max-new-tokens", type=bench.positive_int, default=512)
    gen.add_argument("--dtype", choices=("bfloat16", "float16", "float32"), default="bfloat16")
    gen.add_argument("--device-map", choices=("auto", "cuda", "cpu"), default="auto")
    gen.add_argument("--attn-implementation", choices=("sdpa", "eager", "flash_attention_2"), default="sdpa")
    gen.add_argument("--local-files-only", action="store_true")
    gen.add_argument("--dry-run", action="store_true")
    gen.set_defaults(func=generate)
    ev = commands.add_parser("evaluate", help="score a run with the unmodified emo_bench scorer")
    ev.add_argument("--run", required=True)
    ev.add_argument("--timeout", type=bench.positive_float, default=3.0)
    ev.add_argument("--memory-mb", type=bench.positive_int, default=512)
    ev.set_defaults(func=bench.evaluate)
    cmp = commands.add_parser("compare", help="print a pass@1 table across scored runs")
    cmp.add_argument("runs", nargs="+")
    cmp.add_argument("--json", help="also write the table to this path")
    cmp.set_defaults(func=compare)
    args = parser.parse_args()
    try:
        args.func(args)
    except (ValueError, RuntimeError, OSError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
