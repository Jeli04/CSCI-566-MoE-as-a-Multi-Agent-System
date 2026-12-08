"""Pass-rate evaluation of EMO on held-out Codeforces problems, original vs fine-tuned routers.

Problems are the role probe's held-out (eval-split) problems up to a rating cap: never trained on and
never used to choose pools. Each is solved as a two-turn pipeline in the training format: the Planner
writes a plan after the statement and examples, then the Programmer writes a Python solution. In
`pools` mode each turn may only route to its role's experts (pools.json from role_train.py).

  fetch-tests  verified CodeContests+ tests (1x) and the testlib checker for each selected problem
  generate     greedy plan + solution per problem, for every requested configuration (GPU)
  score        run each solution on the tests and judge it with the problem's checker (CPU)

Scoring executes model-written code with no network (unshare -rn), CPU/memory/file-size limits and a
temporary working directory. It is NOT a full sandbox: the code can still read the filesystem.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from importlib.metadata import version
import json
import os
from pathlib import Path
import re
import resource
import subprocess
import sys
import tempfile
import time

from emo_bench import MODEL, MODEL_REVISION, default_revision, digest, read_jsonl, write_json, write_jsonl
from role_probe import UNLABELLED, encode, pieces_of

TESTLIB_URL = "https://raw.githubusercontent.com/MikeMirzayanov/testlib/0.9.41/testlib.h"
SEGMENTS = ["statement", "samples", "planner", "programmer", "tester"]
PLAN_HEADER, CODE_HEADER, TEST_HEADER = "\nPlan:\n", "\n\nSolution (Python):\n", "\n\nTest cases:\n"
# The next turn's header, or the start of a new problem, ends a turn.
PLAN_STOPS = ("\n\nSolution", "Solution (Python):", "\n\nTest cases", "\nProblem:")
CODE_STOPS = ("\n\nTest cases", "\nTest cases:", "\nProblem:", "\nPlan:", "\n```")
TEST_STOPS = ("\nProblem:", "\nPlan:", "\n\nSolution", "\n```", "\nExamples\n")


def selected_problems(args):
    probe = [json.loads(l) for l in open(Path(args.probe_run) / "examples.jsonl")]
    held_out = [r["id"] for r in probe if r["split"] == "test"]
    rows = {r["id"]: r for r in read_jsonl(args.data)}
    return [rows[i] for i in held_out if rows[i]["rating"] and rows[i]["rating"] <= args.max_rating]


def fetch_tests(args):
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem

    out = Path(args.tests)
    if out.exists():
        print(f"Already present: {out}")
        return
    problems = selected_problems(args)
    # CodeContests+ may know a problem under one of its Codeforces aliases (div. 1 / div. 2 copies).
    aliases = {}
    for f in sorted(Path(args.codeforces).glob("train-*.parquet")):
        for r in pq.read_table(f, columns=["id", "aliases"]).to_pylist():
            aliases[r["id"]] = [r["id"]] + list(r["aliases"] or [])
    wanted = {}
    for p in problems:
        for a in aliases.get(p["id"], [p["id"]]):
            wanted[a.replace("/", "_")] = p["id"]
    meta = {}
    for f in sorted(Path(args.ccplus).glob("part-*.parquet")):
        for r in pq.read_table(f, columns=["id", "time_limit", "memory_limit", "checker"]).to_pylist():
            if r["id"] in wanted and wanted[r["id"]] not in meta:
                meta[wanted[r["id"]]] = r
    fs = HfFileSystem()
    found = {}
    for path in sorted(fs.glob("datasets/ByteDance-Seed/Code-Contests-Plus/ccplus_1x/*.parquet")):
        pf = pq.ParquetFile(fs.open(path, block_size=2**22))
        for g in range(pf.num_row_groups):
            ids = pf.read_row_group(g, columns=["id"]).column("id").to_pylist()
            hits = [i for i, x in enumerate(ids) if x in wanted and wanted[x] not in found]
            if hits:
                t = pf.read_row_group(g, columns=["id", "test_cases", "true_positive_rate", "true_negative_rate"]).to_pylist()
                for i in hits:
                    found[wanted[t[i]["id"]]] = t[i]
        print(f"{path.rsplit('/', 1)[1]}: {len(found)}/{len(problems)} found", flush=True)
        if len(found) == len(problems):
            break
    rows = []
    for p in problems:
        if p["id"] not in found or p["id"] not in meta:
            print(f"Missing tests or checker for {p['id']}; skipped")
            continue
        t, m = found[p["id"]], meta[p["id"]]
        rows.append({"id": p["id"], "ccplus_id": t["id"], "rating": p["rating"], "time_limit_ms": m["time_limit"],
                     "memory_limit_mb": m["memory_limit"] or 256, "checker": m["checker"],
                     "true_positive_rate": t["true_positive_rate"], "true_negative_rate": t["true_negative_rate"],
                     "tests": [{"input": c["input"], "output": c["output"]} for c in t["test_cases"]]})
    out.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(out, rows)
    write_json(str(out) + ".source.json", {"probe_run": args.probe_run, "data": args.data, "max_rating": args.max_rating,
                                           "selected": len(problems), "with_tests": len(rows), "sha256": digest(out)})
    print(f"Wrote {len(rows)} problems with tests to {out}")


def trim(text, stops):
    cut = [text.find(s) for s in stops if s in text]
    return text[:min(cut)] if cut else text


def looping(tokens, max_period=64):
    """True when the last 3p tokens are one span of p tokens repeated three times."""
    n = len(tokens)
    return any(tokens[-p:] == tokens[-2 * p:-p] == tokens[-3 * p:-2 * p] for p in range(1, min(max_period, n // 3) + 1))


def fast_moe_forward(self, hidden_states):
    """EmoSparseMoeBlock.forward, looping only over the experts some token selected (the released code
    visits all 128 per layer, which dominates single-token decoding). Same routing, same expert order and
    same index_add order as the original, so outputs are identical."""
    import torch
    import torch.nn.functional as F
    batch_size, sequence_length, hidden_dim = hidden_states.shape
    hidden_states = hidden_states.view(-1, hidden_dim)
    router_logits = self.gate(hidden_states)
    n_shared = self.num_shared_experts
    weights_std, chosen_std = torch.topk(F.softmax(router_logits[:, :-n_shared], dim=1, dtype=torch.float), self.top_k - n_shared, dim=-1)
    weights_sh, chosen_sh = torch.topk(F.softmax(router_logits[:, -n_shared:], dim=1, dtype=torch.float), n_shared, dim=-1)
    routing_weights = torch.cat([weights_std, weights_sh], dim=1).to(hidden_states.dtype)
    selected_experts = torch.cat([chosen_std, chosen_sh + (self.num_experts - n_shared)], dim=1)
    final = torch.zeros((batch_size * sequence_length, hidden_dim), dtype=hidden_states.dtype, device=hidden_states.device)
    by_slot = selected_experts.T  # [top_k, tokens]: the original's one_hot(...).permute(2, 1, 0)[expert]
    for expert_idx in torch.unique(selected_experts).tolist():
        idx, top_x = torch.where(by_slot == expert_idx)
        current = self.experts[expert_idx](hidden_states[top_x]) * routing_weights[top_x, idx, None]
        final.index_add_(0, top_x, current.to(hidden_states.dtype))
    return final.reshape(batch_size, sequence_length, hidden_dim), router_logits


def use_fast_moe(model):
    blocks = [m for m in model.modules() if type(m).__name__ == "EmoSparseMoeBlock"]
    if not blocks:  # not EMO (e.g. OLMoE): keep the model's own MoE forward
        return False
    for b in blocks:
        if b.always_active_experts or b.num_shared_experts < 1 or b.norm_topk_prob:
            raise RuntimeError("fast_moe_forward only covers EMO's shared-expert routing path")
    type(blocks[0]).forward = fast_moe_forward
    return True


def generate(args):
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache
    from role_train import RouterHooks

    if transformers.__version__ != "4.57.1":
        raise RuntimeError("EMO uses custom Transformers code. Use the .venv from requirements.txt (transformers==4.57.1).")
    if not torch.cuda.is_available():
        raise RuntimeError("No CUDA GPU available. Run on an allocated GPU node.")
    out = Path(args.output)
    if out.exists():
        raise ValueError(f"Output already exists: {out}. Choose a new directory to preserve the run.")
    problems = selected_problems(args)
    if Path(args.tests).exists():
        tested = {r["id"] for r in read_jsonl(args.tests)}
        problems = [p for p in problems if p["id"] in tested]
    if args.limit:
        problems = problems[:args.limit]
    configs = []
    for spec in args.configs:
        name, routers, mode, *rest = spec.split(":")
        configs.append({"name": name, "routers": None if routers == "original" else routers, "mode": mode,
                        "adapters": rest[0] if rest else None})
    pools = json.load(open(args.pools))

    revision = args.revision or default_revision(args.model)
    common = {"revision": revision, "trust_remote_code": True, "local_files_only": args.local_files_only}
    tokenizer = AutoTokenizer.from_pretrained(args.model, **common)
    model = AutoModelForCausalLM.from_pretrained(args.model, **common, torch_dtype=torch.bfloat16,
                                                 device_map="auto", attn_implementation="eager").eval()
    model.config.output_router_logits = False
    fast_moe = use_fast_moe(model)
    hooks = RouterHooks(model)
    n_routed, n_layers, n_experts = hooks.n_routed, model.config.num_hidden_layers, model.config.num_experts
    device = model.get_input_embeddings().weight.device
    original = [g.weight.detach().clone() for g in hooks.gates()]
    role_bias = {}
    for r in pools["roles"]:
        member = torch.zeros(n_layers, n_routed, dtype=torch.bool)
        for l, pl in enumerate(pools["layers"][r]):
            member[l, pl.get("allowed", pl["core"] + pl["private"])] = True
        role_bias[r] = torch.nn.functional.pad(torch.where(member, 0.0, -1e9), (0, n_experts - n_routed)).to(device)
    eos = tokenizer.eos_token_id

    out.mkdir(parents=True)
    write_jsonl(out / "problems.jsonl", [{"id": p["id"], "rating": p["rating"]} for p in problems])
    settings = {"model": args.model, "requested_revision": revision, "resolved_revision": getattr(model.config, "_commit_hash", None),
                "configs": configs, "pools": args.pools, "pools_sha256": digest(args.pools), "tests": args.tests,
                "data": args.data, "probe_run": args.probe_run, "max_rating": args.max_rating, "n_problems": len(problems),
                "plan_source": args.plan_source, "tester": args.tester, "max_plan_tokens": args.max_plan_tokens,
                "max_code_tokens": args.max_code_tokens, "max_test_tokens": args.max_test_tokens, "decoding": "greedy",
                "plan_stops": PLAN_STOPS, "code_stops": CODE_STOPS, "test_stops": TEST_STOPS,
                "loop_stop": "a span of <=64 tokens repeated 3x",
                "moe_forward": "fast_moe_forward (selected experts only; bit-identical to the released loop)" if fast_moe
                               else "model's own MoE forward",
                "router_weights_sha256": {c["name"]: digest(c["routers"]) if c["routers"] else None for c in configs},
                "adapters_sha256": {c["name"]: digest(c["adapters"]) if c["adapters"] else None for c in configs},
                "packages": {p: version(p) for p in ("torch", "transformers", "accelerate")},
                "gpu_names": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
                "created_at": datetime.now(timezone.utc).isoformat(), "python": sys.version}
    write_json(out / "metadata.json", settings)

    def bias_for(seg, restrict):
        if not restrict:
            return None
        b = torch.zeros(n_layers, len(seg), n_experts, device=device)
        for i, s in enumerate(seg):
            if s >= 0 and SEGMENTS[s] in role_bias:
                b[:, i] = role_bias[SEGMENTS[s]]
        return b

    @torch.inference_mode()
    def turn(pieces, role, max_new, stops, restrict):
        """Greedy continuation of `pieces` written by `role`. Positions carry the role of the token they
        predict (as in training), so the prompt's last position already routes as `role`."""
        ids, seg = encode(tokenizer, pieces, SEGMENTS)
        seg[-1] = SEGMENTS.index(role)
        cache = DynamicCache()
        hooks.bias = bias_for(seg, restrict)
        logits = model(input_ids=torch.tensor([ids], device=device), past_key_values=cache, use_cache=True).logits
        new, text = [], ""
        step_bias = bias_for([SEGMENTS.index(role)], restrict)
        for _ in range(max_new):
            nxt = int(logits[0, -1].argmax())
            if nxt == eos:
                break
            new.append(nxt)
            if len(new) % 8 == 0 or len(new) == max_new:
                text = tokenizer.decode(new, skip_special_tokens=True)
                if any(s in text for s in stops) or looping(new):
                    break
            hooks.bias = step_bias
            logits = model(input_ids=torch.tensor([[nxt]], device=device), past_key_values=cache, use_cache=True).logits
        hooks.bias = None
        raw = tokenizer.decode(new, skip_special_tokens=True)
        return trim(raw, stops).strip("\n"), raw, len(new), len(ids)

    from lora import load_lora, set_lora_enabled
    for c in configs:
        with torch.no_grad():
            trained = torch.load(c["routers"]) if c["routers"] else None
            for l, g in enumerate(hooks.gates()):
                g.weight.copy_(trained[f"layer{l}"].to(g.weight.device, g.weight.dtype) if trained else original[l])
        if c["adapters"]:
            load_lora(model, c["adapters"])  # wraps the pool experts on first use; later configs swap weights
        else:
            set_lora_enabled(model, False)
        restrict = c["mode"] == "pools"
        started = time.monotonic()
        with (out / f"samples_{c['name']}.jsonl").open("x", encoding="utf-8") as f:
            for i, p in enumerate(problems):
                pieces = pieces_of(p)[0]
                statement = [x for x in pieces if x[1] in ("statement", "samples")]
                t0 = time.monotonic()
                rec = {"id": p["id"], "plan_source": args.plan_source}
                if args.plan_source == "model":
                    rec["plan"], rec["plan_raw"], rec["plan_tokens"], _ = turn(
                        statement + [[PLAN_HEADER, UNLABELLED]], "planner", args.max_plan_tokens, PLAN_STOPS, restrict)
                elif args.plan_source == "editorial":
                    rec["plan"] = next(t for t, s in pieces if s == "planner")  # the human plan the Planner trained on
                plan_part = [[PLAN_HEADER, UNLABELLED], [rec["plan"], "planner"]] if "plan" in rec else []
                code_prompt = statement + plan_part + [[CODE_HEADER, UNLABELLED]]
                rec["code"], rec["code_raw"], rec["code_tokens"], rec["code_prompt_tokens"] = turn(
                    code_prompt, "programmer", args.max_code_tokens, CODE_STOPS, restrict)
                if args.tester:
                    rec["tests_text"], rec["tests_raw"], rec["test_tokens"], _ = turn(
                        code_prompt + [[rec["code"], "programmer"], [TEST_HEADER, UNLABELLED]], "tester",
                        args.max_test_tokens, TEST_STOPS, restrict)
                rec["seconds"] = round(time.monotonic() - t0, 1)
                f.write(json.dumps(rec) + "\n")
                f.flush()
                print(f"[{c['name']} {i + 1}/{len(problems)}] {p['id']} plan {rec.get('plan_tokens', '-')} "
                      f"code {rec['code_tokens']} tests {rec.get('test_tokens', '-')} tokens", flush=True)
        settings.setdefault("seconds", {})[c["name"]] = round(time.monotonic() - started)
        write_json(out / "metadata.json", settings)
    settings["complete"] = True
    write_json(out / "metadata.json", settings)


def compile_testlib(sources, cache):
    """sources: {problem id: (ccplus id, C++ source)} -> {problem id: binary}. Binaries are cached by content."""
    cache.mkdir(parents=True, exist_ok=True)
    testlib = cache / "testlib.h"
    if not testlib.exists():
        import urllib.request
        with urllib.request.urlopen(TESTLIB_URL, timeout=60) as r:
            testlib.write_bytes(r.read())
    def build(item):
        pid, (ccid, code) = item
        exe = cache / f"{ccid}_{digest_text(code)[:12]}"
        if not exe.exists():
            src = exe.with_suffix(".cpp")
            src.write_text(code, encoding="utf-8")
            subprocess.run(["g++", "-O2", "-std=c++17", "-I", str(cache), "-o", str(exe), str(src)], check=True,
                           capture_output=True, timeout=300)
        return pid, exe
    with ThreadPoolExecutor(8) as pool:
        return dict(pool.map(build, sources.items()))


def compile_checkers(problems, cache):
    return compile_testlib({p["id"]: (p["ccplus_id"], p["checker"]) for p in problems}, cache)


def compile_validators(problems, ccplus_dir, cache):
    """CodeContests+ input validators (default config), compiled with testlib."""
    import pyarrow.parquet as pq
    want = {p["ccplus_id"]: p["id"] for p in problems}
    src = {}
    for f in sorted(Path(ccplus_dir).glob("part-*.parquet")):
        for r in pq.read_table(f, columns=["id", "validator"]).to_pylist():
            if r["id"] in want and r["validator"]:
                src[want[r["id"]]] = (r["id"], r["validator"])
    return compile_testlib(src, cache)


def parse_tests(text):
    """Tester output in the training format: 'Input:\\n...\\nOutput:\\n...' blocks."""
    blocks = re.findall(r"Input:\n(.*?)\nOutput:\n(.*?)(?=\n\s*Input:\n|\Z)", text.strip("\n") + "\n", re.S)
    return [(i.strip("\n"), o.strip("\n")) for i, o in blocks if i.strip()]


def valid_input(validator, inp):
    proc = subprocess.run([str(validator)], input=(inp + "\n").encode(), capture_output=True, timeout=30)
    return proc.returncode == 0


def normalize(text):
    return " ".join(text.split())


def score_tester(sample, problem, checker, validator, reference, program_runs, factor, max_tests, sample_inputs):
    """Judge the Tester's new tests (repeats and copies of the statement's examples removed): well-formed,
    valid input (problem validator), correct expected output (agrees with the human reference solution
    under the problem's checker), and whether a valid, correct test makes the Programmer's code fail."""
    parsed = parse_tests(sample.get("tests_text", ""))
    unique, seen = [], set()
    for inp, out in parsed:
        if normalize(inp) not in seen:
            seen.add(normalize(inp))
            unique.append((inp, out))
    tests = [t for t in unique if normalize(t[0]) not in sample_inputs]
    tl = max(1.0, problem["time_limit_ms"] / 1000 * factor)
    row = {"id": sample["id"], "parsed": len(parsed), "unique": len(unique), "copied_examples": len(unique) - len(tests),
           "new": len(tests), "scored": 0, "valid": 0, "correct": 0, "caught": False}
    for inp, expected in tests[:max_tests]:
        row["scored"] += 1
        if validator is None or not valid_input(validator, inp):
            continue
        row["valid"] += 1
        status, ref_out = run_program(reference, inp + "\n", tl, problem["memory_limit_mb"])
        if status != "ok":
            continue
        if not judge(checker, inp + "\n", expected + "\n", ref_out):
            continue
        row["correct"] += 1
        if program_runs and not row["caught"]:
            status, out = run_program(sample["code"], inp + "\n", tl, problem["memory_limit_mb"])
            row["caught"] = status != "ok" or not judge(checker, inp + "\n", out, ref_out)
    return row


def digest_text(s):
    import hashlib
    return hashlib.sha256(s.encode()).hexdigest()


def run_one(code, test, checker, time_limit_s, memory_mb):
    """Run one solution on one test. Returns 'passed' or a failure label."""
    status, out = run_program(code, test["input"], time_limit_s, memory_mb)
    if status != "ok":
        return status
    return "passed" if judge(checker, test["input"], out, test["output"]) else "wrong answer"


def judge(checker, inp, out, ans):
    """testlib checker verdict for output `out` against answer `ans`."""
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as tmp:
        tmp = Path(tmp)
        for name, text in (("in.txt", inp), ("out.txt", out), ("ans.txt", ans)):
            (tmp / name).write_text(text, encoding="utf-8")
        chk = subprocess.run([str(checker), str(tmp / "in.txt"), str(tmp / "out.txt"), str(tmp / "ans.txt")],
                             capture_output=True, timeout=60)
        return chk.returncode == 0


def run_program(code, stdin_text, time_limit_s, memory_mb):
    """Run Python `code` on `stdin_text`. Returns (status, stdout): 'ok', 'time limit' or 'runtime error: ...'."""
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as tmp:
        tmp = Path(tmp)
        (tmp / "sol.py").write_text(code, encoding="utf-8")
        (tmp / "in.txt").write_text(stdin_text, encoding="utf-8")
        mem = (memory_mb + 64) * 1024 * 1024

        def limits():
            cpu = int(time_limit_s) + 1
            resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu + 1))
            resource.setrlimit(resource.RLIMIT_AS, (mem, mem))
            resource.setrlimit(resource.RLIMIT_FSIZE, (64 * 1024 * 1024, 64 * 1024 * 1024))
            resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
            resource.setrlimit(resource.RLIMIT_NPROC, (512, 512))

        with open(tmp / "in.txt", "rb") as fin, open(tmp / "out.txt", "wb") as fout:
            try:
                # No -S: the site module provides exit()/quit(), which contest solutions often call.
                proc = subprocess.run(["unshare", "-rn", sys.executable, "-I", "sol.py"], stdin=fin, stdout=fout,
                                      stderr=subprocess.PIPE, cwd=tmp, env={"PATH": "/usr/bin:/bin", "LANG": "C.UTF-8"},
                                      timeout=time_limit_s + 1, preexec_fn=limits)
            except subprocess.TimeoutExpired:
                return "time limit", ""
        if proc.returncode != 0:
            if proc.returncode in (-9, -24) or proc.returncode == 137:
                return "time limit", ""
            err = proc.stderr.decode(errors="replace").strip().splitlines()
            last = err[-1] if err else f"exit {proc.returncode}"
            return "runtime error: " + last.split(":")[0][:60], ""
        return "ok", (tmp / "out.txt").read_text(encoding="utf-8", errors="replace")


def score_solution(code, problem, checker, factor):
    if not code.strip():
        return {"passed": False, "result": "empty", "tests_passed": 0}
    try:
        compile(code, "<solution>", "exec")
    except SyntaxError:
        return {"passed": False, "result": "syntax error", "tests_passed": 0}
    tl = max(1.0, problem["time_limit_ms"] / 1000 * factor)
    n_ok = 0
    for t in problem["tests"]:
        res = run_one(code, t, checker, tl, problem["memory_limit_mb"])
        if res != "passed":
            return {"passed": False, "result": res, "tests_passed": n_ok}
        n_ok += 1
    return {"passed": True, "result": "passed", "tests_passed": n_ok}


def score_tester_run(name, samples, results, problems, checkers, out_dir, args):
    path = out_dir / f"results_tester_{name}.jsonl"
    if path.exists():
        raise ValueError(f"{path} exists; scores are never overwritten")
    validators = compile_validators(problems.values(), args.ccplus, Path(args.checker_cache))
    rows = {r["id"]: r for r in read_jsonl(args.data)}
    reference = {i: next(t for t, s in rows[i]["pieces"] if s == "programmer") for i in problems}
    examples = {i: {normalize(inp) for inp, _ in parse_tests(next(t for t, s in rows[i]["pieces"] if s == "samples"))}
                for i in problems}
    runs = {r["id"]: r["result"] not in ("syntax error", "empty") and not r["passed"] for r in results}
    with ThreadPoolExecutor(args.workers) as pool:
        tr = list(pool.map(lambda s: score_tester(s, problems[s["id"]], checkers[s["id"]], validators.get(s["id"]),
                                                  reference[s["id"]], runs[s["id"]], args.time_factor, args.tester_max_tests,
                                                  examples[s["id"]]), samples))
    write_jsonl(path, tr)
    scored = sum(r["scored"] for r in tr)
    valid = sum(r["valid"] for r in tr)
    wrong_runnable = [r for r in tr if runs[r["id"]]]
    return {"problems_with_parsed_tests": sum(r["parsed"] > 0 for r in tr),
            "problems_only_copying_examples": sum(r["unique"] > 0 and r["new"] == 0 for r in tr),
            "problems_with_new_tests": sum(r["new"] > 0 for r in tr), "new_tests_scored": scored,
            "valid_input_rate": valid / scored if scored else 0.0,
            "correct_given_valid_rate": sum(r["correct"] for r in tr) / valid if valid else 0.0,
            "problems_with_valid_correct_test": sum(r["correct"] > 0 for r in tr),
            "problems_without_validator": sum(1 for i in problems if i not in validators),
            "wrong_runnable_programs": len(wrong_runnable),
            "wrong_programs_caught": sum(r["caught"] for r in wrong_runnable)}


def score(args):
    problems = {p["id"]: p for p in read_jsonl(args.tests)}
    checkers = compile_checkers(problems.values(), Path(args.checker_cache))
    jobs = []
    if args.reference:
        # Harness check: the human Python solution from the training-format data should pass.
        rows = {r["id"]: r for r in read_jsonl(args.data)}
        sources = {"reference": [{"id": i, "code": next(t for t, s in rows[i]["pieces"] if s == "programmer")} for i in problems]}
        out_dir = Path(args.reference)
        out_dir.mkdir(parents=True, exist_ok=True)
    else:
        out_dir = Path(args.run)
        sources = {f.stem.removeprefix("samples_"): [s for s in read_jsonl(f) if s["id"] in problems]
                   for f in sorted(out_dir.glob("samples_*.jsonl"))}
    summary = {}
    for name, samples in sources.items():
        path = out_dir / f"results_{name}.jsonl"
        if path.exists():
            raise ValueError(f"{path} exists; scores are never overwritten")
        with ThreadPoolExecutor(args.workers) as pool:
            results = list(pool.map(lambda s: {"id": s["id"], **score_solution(s["code"], problems[s["id"]], checkers[s["id"]], args.time_factor)}, samples))
        write_jsonl(path, results)
        counts = {}
        for r in results:
            key = r["result"] if not r["result"].startswith("runtime error") else "runtime error"
            counts[key] = counts.get(key, 0) + 1
        summary[name] = {"problems": len(results), "passed": sum(r["passed"] for r in results),
                         "pass@1": sum(r["passed"] for r in results) / len(results), "outcomes": counts}
        print(name, json.dumps(summary[name]), flush=True)
        if any("tests_text" in s for s in samples):
            summary[name]["tester"] = score_tester_run(name, samples, results, problems, checkers, out_dir, args)
            print(name, "tester", json.dumps(summary[name]["tester"]), flush=True)
    summary["_settings"] = {"time_factor": args.time_factor, "tests": args.tests, "tests_sha256": digest(args.tests),
                            "tester_max_tests": args.tester_max_tests,
                            "isolation": "unshare -rn (no network), rlimits, temp cwd; not a full sandbox"}
    write_json(out_dir / ("summary_reference.json" if args.reference else "summary.json"), summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument("--data", default="data/codecontests_roles.jsonl")
    shared.add_argument("--probe-run", default="runs/role-probe-codecontests_roles-6621537")
    shared.add_argument("--max-rating", type=int, default=1200)
    shared.add_argument("--tests", default="/scratch2/lijc/ccplus_tests/heldout_le1200_1x.jsonl")
    ft = commands.add_parser("fetch-tests", parents=[shared])
    ft.add_argument("--codeforces", default="/scratch2/lijc/open-r1-codeforces")
    ft.add_argument("--ccplus", default="/scratch2/lijc/ccplus")
    gen = commands.add_parser("generate", parents=[shared])
    gen.add_argument("--output", required=True)
    gen.add_argument("--configs", nargs="+", required=True, help="name:original|routers.pt:free|pools[:adapters.pt]")
    gen.add_argument("--pools", default="runs/role-train-pools-6770874/pools.json")
    gen.add_argument("--model", default=MODEL)
    gen.add_argument("--revision")
    gen.add_argument("--max-plan-tokens", type=int, default=384)
    gen.add_argument("--max-code-tokens", type=int, default=768)
    gen.add_argument("--plan-source", choices=("model", "editorial", "none"), default="model",
                     help="model: the Planner writes the plan; editorial: the human editorial (tests the Programmer "
                          "alone); none: no plan turn")
    gen.add_argument("--tester", action="store_true", help="add a Tester turn after the solution")
    gen.add_argument("--max-test-tokens", type=int, default=384)
    gen.add_argument("--limit", type=int, default=0)
    gen.add_argument("--local-files-only", action="store_true")
    sc = commands.add_parser("score", parents=[shared])
    group = sc.add_mutually_exclusive_group(required=True)
    group.add_argument("--run", help="generation output directory")
    group.add_argument("--reference", help="score the human reference solutions into this directory (harness check)")
    sc.add_argument("--checker-cache", default="/scratch2/lijc/ccplus_tests/checkers")
    sc.add_argument("--time-factor", type=float, default=2.0, help="multiplier on the problem's time limit (Python is slow)")
    sc.add_argument("--workers", type=int, default=6)
    sc.add_argument("--ccplus", default="/scratch2/lijc/ccplus", help="CodeContests+ default config (input validators)")
    sc.add_argument("--tester-max-tests", type=int, default=5, help="Tester tests judged per problem")
    args = parser.parse_args()
    {"fetch-tests": fetch_tests, "generate": generate, "score": score}[args.command](args)


if __name__ == "__main__":
    main()
