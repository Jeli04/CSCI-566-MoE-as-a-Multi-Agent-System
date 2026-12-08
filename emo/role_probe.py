"""Do EMO's experts already separate agent roles? Inference only, no training.

Each example is one sequence of labelled pieces: role turns (e.g. Planner -> Programmer -> Tester)
plus control segments (context the roles read, e.g. the problem statement). We record routing per
segment on a selection split, then measure each role's next-token loss on a held-out split when its
turn is restricted to its own expert pool, another role's pool, a control segment's pool, or a
random pool. Control pools test whether a role pool is about the role or just the kind of text.

Datasets:
  prepare               CodeReviewer refinement: diff -> Reviewer comment -> Fixer revision
  prepare-codecontests  Codeforces: statement + samples -> Planner (editorial) ->
                        Programmer (Python solution, CodeContests+) -> Tester (official tests)
"""

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import glob
from importlib.metadata import version
import json
from pathlib import Path
import random
import sys
import time
import zipfile

from emo_bench import MODEL, default_revision, digest, moe_blocks, num_shared, read_jsonl, write_json, write_jsonl

POOL_SIZES = (32, 16)  # default; EMO has 127 routed experts, OLMoE 64 (see --pool-sizes)
UNLABELLED = "-"  # headers and separators: part of the sequence, excluded from profiles and losses


def revised_code(hunk):
    """Code after the revision: the hunk's context and added lines, without diff markers."""
    lines = [l[1:] for l in hunk.splitlines() if l[:1] in (" ", "+") and not l.startswith("+++")]
    return "\n".join(lines).strip("\n")


def save_rows(out, rows, seed, source):
    random.Random(seed).shuffle(rows)
    out.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(out, rows)
    source.update({"seed": seed, "rows_sha256": digest(out),
                   "counts": {s: sum(r["split"] == s for r in rows) for s in ("valid", "test")}})
    write_json(str(out) + ".source.json", source)
    print(f"Wrote {len(rows)} examples to {out}")


def prepare(args):
    out = Path(args.output)
    if out.exists():
        print(f"Already present: {out}")
        return
    rows = []
    with zipfile.ZipFile(args.zip) as zf:
        for split in ("valid", "test"):
            with zf.open(f"Code_Refinement/ref-{split}.jsonl") as f:
                for line in f:
                    r = json.loads(line)
                    if r["lang"] != "py":
                        continue
                    changed = any(l[:1] in "+-" and not l.startswith(("+++", "---")) for l in r["hunk"].splitlines())
                    fixed = revised_code(r["hunk"])
                    if not (changed and r["comment"].strip() and fixed.strip()):
                        continue
                    rows.append({"split": split, "id": r["ids"][0], "repo": r["repo"],
                                 "diff": r["old_hunk"].strip("\n"), "comment": r["comment"].strip(), "revised": fixed})
    save_rows(out, rows, args.seed, {"zip": str(args.zip), "zip_sha256": digest(args.zip)})


def format_tests(tests):
    return "\n".join(f"Input:\n{i}\nOutput:\n{o}\n" for i, o in tests)


def clean_tests(tests):
    return [(t["input"].replace("\r\n", "\n").strip(), t["output"].replace("\r\n", "\n").strip()) for t in tests or []]


def prepare_codecontests(args):
    """Join Codeforces editorials and official tests (open-r1/codeforces) with CodeContests+ Python solutions."""
    import pyarrow.parquet as pq

    out = Path(args.output)
    if out.exists():
        print(f"Already present: {out}")
        return
    rng = random.Random(args.seed)
    cols = ["id", "aliases", "title", "description", "input_format", "output_format", "interaction_format",
            "examples", "editorial", "official_tests", "rating"]
    problems = {}
    for f in sorted(glob.glob(f"{args.codeforces}/train-*.parquet")):
        for r in pq.read_table(f, columns=cols).to_pylist():
            if not r["editorial"] or r["interaction_format"] or not r["examples"]:
                continue
            samples = clean_tests(r["examples"])
            # Tester text: setter-written official tests that are short and not copies of the statement samples.
            tests = [t for t in clean_tests(r["official_tests"])
                     if t not in samples and len(t[0]) <= args.max_test_chars and len(t[1]) <= args.max_test_chars]
            if not tests:
                continue
            for key in [r["id"]] + list(r["aliases"] or []):
                problems.setdefault(key.replace("/", "_"), (r, samples, tests[:args.tests_per_problem]))
    rows, seen = [], set()
    for f in sorted(glob.glob(f"{args.ccplus}/part-*.parquet")):
        table = pq.read_table(f, columns=["source", "id", "correct_submissions"])
        for r in table.to_pylist():
            if r["source"] != "Codeforces" or r["id"] not in problems:
                continue
            cf, samples, tests = problems[r["id"]]
            if cf["id"] in seen:
                continue
            code = [s["code"].strip() for s in r["correct_submissions"]
                    if s["language"] == "py3" and 0 < len(s["code"].strip()) <= args.max_code_chars]
            if not code:
                continue
            seen.add(cf["id"])
            statement = (f"Problem: {cf['title']}\n\n{cf['description'].strip()}\n\n"
                         f"Input\n{cf['input_format'].strip()}\n\nOutput\n{cf['output_format'].strip()}\n\nExamples\n")
            # Codeforces wraps math in $$$...$$$; plain $ reads more like ordinary text.
            plan = cf["editorial"].strip().replace("$$$$$$", "$$").replace("$$$", "$")
            statement = statement.replace("$$$$$$", "$$").replace("$$$", "$")
            pieces = [[statement, "statement"], [format_tests(samples), "samples"],
                      ["\nPlan:\n", UNLABELLED], [plan, "planner"],
                      ["\n\nSolution (Python):\n", UNLABELLED], [rng.choice(code), "programmer"],
                      ["\n\nTest cases:\n", UNLABELLED], [format_tests(tests), "tester"]]
            rows.append({"split": "valid" if rng.random() < 0.5 else "test", "id": cf["id"], "rating": cf["rating"],
                         "roles": ["planner", "programmer", "tester"], "pieces": pieces})
    save_rows(out, rows, args.seed, {"codeforces": args.codeforces, "ccplus": args.ccplus,
                                     "max_test_chars": args.max_test_chars, "tests_per_problem": args.tests_per_problem,
                                     "max_code_chars": args.max_code_chars})


def pieces_of(row):
    """Labelled pieces and role names; rows from `prepare` predate the generic format."""
    if "pieces" in row:
        return row["pieces"], row["roles"]
    return ([["Code change under review:\n" + row["diff"] + "\n\nReviewer comment:\n", "context"],
             [row["comment"], "reviewer"], ["\n\nRevised code:\n", "context"], [row["revised"], "fixer"]],
            ["reviewer", "fixer"])


def encode(tokenizer, pieces, segments):
    """Token ids plus, per position, the segment index of the token that position predicts (-1 = unlabelled)."""
    ids, target_seg = [], []
    for text, name in pieces:
        t = tokenizer(text, add_special_tokens=False)["input_ids"]
        ids += t
        target_seg += [segments.index(name) if name != UNLABELLED else -1] * len(t)
    # Position p predicts token p + 1, so it belongs to that token's segment.
    return ids, target_seg[1:] + [-1]


class RouterControl:
    """Forward hooks on every MoE gate: record routed-expert probabilities and/or restrict them to a pool.

    To restrict, set `positions` ([T] bool) and `bias` ([layers, n_experts], 0 = allowed, -1e9 = blocked).
    """

    def __init__(self, model):
        import torch
        self.torch = torch
        blocks = moe_blocks(model)
        self.n_routed = blocks[0].num_experts - num_shared(blocks[0])
        self.record, self.probs, self.positions, self.bias = False, [None] * len(blocks), None, None
        for layer, block in enumerate(blocks):
            block.gate.register_forward_hook(self._hook(layer))

    def _hook(self, layer):
        def hook(module, inputs, out):
            if self.bias is not None:
                out = out + self.torch.where(self.positions[:, None], self.bias[layer], 0).to(out.dtype)
            if self.record:
                # Routed experts come first; EMO's shared expert(s) are the last logits and always used.
                self.probs[layer] = self.torch.softmax(out[:, :self.n_routed].float(), dim=-1)
            return out
        return hook


def top_pools(profile, d):
    """profile: [layers, n_routed] mean routing probability -> [layers, d] expert ids."""
    return profile.topk(d, dim=-1).indices


def jaccard(a, b):
    """Mean over layers of |A∩B| / |A∪B| for [layers, d] id tensors."""
    scores = []
    for x, y in zip(a.tolist(), b.tolist()):
        x, y = set(x), set(y)
        scores.append(len(x & y) / len(x | y))
    return sum(scores) / len(scores)


def probe(args):
    import torch
    import torch.nn.functional as F
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if transformers.__version__ != "4.57.1":
        raise RuntimeError("EMO uses custom Transformers code. Use the .venv from requirements.txt (transformers==4.57.1).")
    if not torch.cuda.is_available():
        raise RuntimeError("No CUDA GPU available. Run on an allocated GPU node.")
    out = Path(args.output)
    if out.exists():
        raise ValueError(f"Output already exists: {out}. Choose a new directory to preserve the run.")

    rows = read_jsonl(args.data)
    pieces0, roles = pieces_of(rows[0])
    controls = list(dict.fromkeys(n for _, n in pieces0 if n not in roles and n != UNLABELLED))
    segments = controls + roles
    out.mkdir(parents=True)
    revision = args.revision or default_revision(args.model)
    common = {"revision": revision, "trust_remote_code": True, "local_files_only": args.local_files_only}
    tokenizer = AutoTokenizer.from_pretrained(args.model, **common)
    model = AutoModelForCausalLM.from_pretrained(args.model, **common, torch_dtype=torch.bfloat16,
                                                 device_map="auto", attn_implementation="eager").eval()
    model.config.output_router_logits = False
    control = RouterControl(model)
    if args.router_weights:
        # Routers fine-tuned by role_train.py; everything else stays the released checkpoint.
        trained = torch.load(args.router_weights)
        gates = [m.gate for m in moe_blocks(model)]
        with torch.no_grad():
            for l, g in enumerate(gates):
                g.weight.copy_(trained[f"layer{l}"].to(g.weight.device, g.weight.dtype))
    if args.adapters:
        from lora import load_lora
        load_lora(model, args.adapters)  # LoRA on the pool experts, from role_train.py --train-experts lora
    n_routed, n_layers = control.n_routed, model.config.num_hidden_layers
    pool_sizes = tuple(int(d) for d in args.pool_sizes.split(","))
    if not all(0 < d <= n_routed for d in pool_sizes):
        raise ValueError(f"--pool-sizes {pool_sizes} must lie in 1..{n_routed} routed experts")
    device = model.get_input_embeddings().weight.device

    def pick(split, n):
        chosen = []
        for r in rows:
            if r["split"] != split:
                continue
            pieces, r_roles = pieces_of(r)
            if r_roles != roles:
                raise ValueError(f"{r['id']}: roles {r_roles} differ from {roles}")
            ids, seg = encode(tokenizer, pieces, segments)
            if len(ids) <= args.max_tokens and all(seg.count(s) >= 2 for s in range(len(segments))):
                chosen.append((r, ids, seg))
            if len(chosen) == n:
                break
        return chosen
    select, evaluate = pick("valid", args.n_select), pick("test", args.n_eval)
    settings = {"model": args.model, "requested_revision": revision, "resolved_revision": getattr(model.config, "_commit_hash", None),
                "router_weights": args.router_weights,
                "router_weights_sha256": digest(args.router_weights) if args.router_weights else None,
                "adapters": args.adapters, "adapters_sha256": digest(args.adapters) if args.adapters else None,
                "data": args.data, "data_sha256": digest(args.data), "roles": roles, "controls": controls,
                "n_select": len(select), "n_eval": len(evaluate), "max_tokens": args.max_tokens,
                "pool_sizes": list(pool_sizes), "n_routed_experts": n_routed, "seed": args.seed,
                "packages": {p: version(p) for p in ("torch", "transformers", "accelerate")},
                "gpu_names": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
                "created_at": datetime.now(timezone.utc).isoformat(), "python": sys.version}
    write_json(out / "metadata.json", settings)
    write_jsonl(out / "examples.jsonl", [{"split": r["split"], "id": r["id"], "tokens": len(ids),
                                          "segment_tokens": {n: seg.count(i) for i, n in enumerate(segments)}}
                                         for r, ids, seg in select + evaluate])
    print(f"Roles {roles}, controls {controls}; {len(select)} selection and {len(evaluate)} eval examples", flush=True)

    @torch.inference_mode()
    def forward(ids, record=False):
        control.record = record
        logits = model(input_ids=torch.tensor([ids], device=device)).logits[0].float()
        control.record = False
        return logits

    def profiles(ids, seg):
        """Unrestricted pass: per-segment mean routing probability, [segments, layers, n_routed], and logits."""
        logits = forward(ids, record=True)
        seg_t = torch.tensor(seg, device=device)
        prof = torch.stack([torch.stack([p[seg_t.to(p.device) == s].mean(0).to(device) for p in control.probs])
                            for s in range(len(segments))])
        return prof.cpu(), logits

    def role_loss(logits, ids, seg, s):
        """Summed next-token loss and count over positions belonging to segment s."""
        n = logits.shape[0]
        mask = torch.tensor(seg[:n - 1], device=logits.device) == s
        loss = F.cross_entropy(logits[:-1], torch.tensor(ids[1:n], device=logits.device), reduction="none")
        return loss[mask].sum().item(), int(mask.sum())

    # Pass 1: segment pools from the selection split, unrestricted routing.
    started = time.monotonic()
    sel_prof = torch.stack([profiles(ids, seg)[0] for _, ids, seg in select])  # [N, segments, L, E]
    seg_profile = sel_prof.mean(0)
    torch.save({"segments": segments, "selection_profiles": sel_prof, "segment_profile": seg_profile}, out / "selection_profiles.pt")
    print(f"Selection pass: {len(select)} examples in {time.monotonic() - started:.0f}s", flush=True)

    gen = torch.Generator().manual_seed(args.seed)
    pools = {}
    for d in pool_sizes:
        pools[d] = {n: top_pools(seg_profile[i], d) for i, n in enumerate(segments)}
        pools[d]["random"] = torch.stack([torch.randperm(n_routed, generator=gen)[:d] for _ in range(n_layers)])

    def restricted_logits(ids, seg, s, pool=None):
        # Later tokens cannot affect segment s (causal), so stop after its last predicted token. Every
        # condition, including the unrestricted one (pool=None), uses this same length so bf16 numerics match.
        end = max(p for p, x in enumerate(seg) if x == s) + 2
        if pool is None:
            return forward(ids[:end])
        control.positions = torch.tensor(seg[:end], device=device) == s
        control.bias = torch.full((n_layers, n_routed), -1e9, device=device).scatter_(1, pool.to(device), 0.0)
        control.bias = F.pad(control.bias, (0, model.config.num_experts - n_routed))  # shared expert(s) untouched
        try:
            return forward(ids[:end])
        finally:
            control.positions, control.bias = None, None

    # Sanity check: a pool containing every routed expert must reproduce the unrestricted model.
    _, ids0, seg0 = evaluate[0]
    every = torch.arange(n_routed).expand(n_layers, -1)
    s0 = len(controls)
    diff = (restricted_logits(ids0, seg0, s0, every) - restricted_logits(ids0, seg0, s0)).abs().max().item()
    if diff > 1e-3:
        raise RuntimeError(f"Restriction hook changes the model with the full pool (max logit diff {diff})")
    settings["full_pool_max_logit_diff"] = diff

    # Pass 2: evaluation split.
    conditions = {role: ["own"] + [f"as_{n}" for n in segments if n != role] + ["random"] for role in roles}
    eval_prof, records = [], []
    started = time.monotonic()
    with (out / "per_example.jsonl").open("x", encoding="utf-8") as f:
        for i, (r, ids, seg) in enumerate(evaluate):
            eval_prof.append(profiles(ids, seg)[0])
            rec = {"id": r["id"], "tokens": len(ids), "loss": {}}
            for role in roles:
                s = segments.index(role)
                rec["loss"][f"{role}/full"] = list(role_loss(restricted_logits(ids, seg, s), ids, seg, s))
                for d in pool_sizes:
                    for cond in conditions[role]:
                        pool_name = role if cond == "own" else cond.removeprefix("as_")
                        logits = restricted_logits(ids, seg, s, pools[d][pool_name])
                        rec["loss"][f"{role}/d{d}/{cond}"] = list(role_loss(logits, ids, seg, s))
            records.append(rec)
            f.write(json.dumps(rec) + "\n")
            f.flush()
            print(f"[{i + 1}/{len(evaluate)}] {r['id']} {len(ids)} tokens", flush=True)
    eval_prof = torch.stack(eval_prof)
    torch.save({"segments": segments, "eval_profiles": eval_prof, "pools": pools}, out / "eval_profiles.pt")

    # Routing overlap. Same-segment split halves give the noise floor for "different pools".
    half = len(eval_prof) // 2
    perm = torch.randperm(len(eval_prof), generator=gen)
    a, b = eval_prof[perm[:half]].mean(0), eval_prof[perm[half:]].mean(0)
    overlap, per_example = {}, {}
    for d in pool_sizes:
        pa = {n: top_pools(a[k], d) for k, n in enumerate(segments)}
        pb = {n: top_pools(b[k], d) for k, n in enumerate(segments)}
        table = {f"{n}_vs_{n} (split halves)": jaccard(pa[n], pb[n]) for n in segments}
        table.update({f"{x}_vs_{y}": jaccard(pa[x], pb[y]) for i, x in enumerate(segments) for y in segments[i + 1:]})
        overlap[f"d{d}"] = table
        # Per example: are two roles of one example closer to each other than one role across two examples?
        sums = defaultdict(float)
        for e in range(len(eval_prof)):
            nxt = (e + 1) % len(eval_prof)
            ex = {n: top_pools(eval_prof[e, k], d) for k, n in enumerate(segments)}
            for k, n in enumerate(segments):
                sums[f"{n}_vs_{n}_other_example"] += jaccard(ex[n], top_pools(eval_prof[nxt, k], d))
            for i, x in enumerate(roles):
                for y in roles[i + 1:]:
                    sums[f"{x}_vs_{y}_same_example"] += jaccard(ex[x], ex[y])
        per_example[f"d{d}"] = {k: v / len(eval_prof) for k, v in sums.items()}

    # Token-weighted mean loss per condition, plus how often the own pool beats each alternative per example.
    keys = records[0]["loss"].keys()
    loss = {k: sum(r["loss"][k][0] for r in records) / sum(r["loss"][k][1] for r in records) for k in keys}
    wins = {}
    for role in roles:
        for d in pool_sizes:
            own = [r["loss"][f"{role}/d{d}/own"] for r in records]
            for cond in conditions[role][1:]:
                alt = [r["loss"][f"{role}/d{d}/{cond}"] for r in records]
                wins[f"{role}/d{d}/own_beats_{cond.removeprefix('as_')}"] = (
                    sum(o[0] / o[1] < w[0] / w[1] for o, w in zip(own, alt)) / len(records))
    summary = {"model": args.model, "roles": roles, "controls": controls, "n_select": len(select), "n_eval": len(evaluate),
               "mean_loss_nats_per_token": loss, "fraction_examples_own_pool_wins": wins,
               "pool_jaccard_split_halves": overlap, "pool_jaccard_per_example": per_example,
               "full_pool_max_logit_diff": diff}
    write_json(out / "summary.json", summary)
    settings.update({"complete": True, "eval_seconds": time.monotonic() - started})
    write_json(out / "metadata.json", settings)
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare", help="extract Python valid/test examples from the CodeReviewer refinement zip")
    prep.add_argument("--zip", default="/scratch2/lijc/codereviewer/Code_Refinement.zip")
    prep.add_argument("--output", default="data/codereviewer_py.jsonl")
    prep.add_argument("--seed", type=int, default=42)
    cc = commands.add_parser("prepare-codecontests", help="Planner/Programmer/Tester examples from Codeforces + CodeContests+")
    cc.add_argument("--codeforces", default="/scratch2/lijc/open-r1-codeforces", help="open-r1/codeforces parquet dir")
    cc.add_argument("--ccplus", default="/scratch2/lijc/ccplus", help="CodeContests+ default-config parquet dir")
    cc.add_argument("--output", default="data/codecontests_roles.jsonl")
    cc.add_argument("--max-test-chars", type=int, default=300)
    cc.add_argument("--tests-per-problem", type=int, default=3)
    cc.add_argument("--max-code-chars", type=int, default=3000)
    cc.add_argument("--seed", type=int, default=42)
    run = commands.add_parser("probe", help="routing overlap and pool-swap losses (GPU)")
    run.add_argument("--data", default="data/codereviewer_py.jsonl")
    run.add_argument("--model", default=MODEL)
    run.add_argument("--revision", help="Hub revision; EMO default is pinned, other models default to main")
    run.add_argument("--output", required=True)
    run.add_argument("--n-select", type=int, default=300, help="selection-split examples used to choose pools")
    run.add_argument("--n-eval", type=int, default=400, help="eval-split examples scored")
    run.add_argument("--max-tokens", type=int, default=2048)
    run.add_argument("--seed", type=int, default=42)
    run.add_argument("--pool-sizes", default=",".join(map(str, POOL_SIZES)),
                     help="comma-separated experts per layer for each restricted pool (EMO runs used 32,16)")
    run.add_argument("--router-weights", help="routers_*.pt from role_train.py to load into the gates")
    run.add_argument("--adapters", help="adapters_*.pt (expert LoRA) from role_train.py")
    run.add_argument("--local-files-only", action="store_true")
    args = parser.parse_args()
    {"prepare": prepare, "prepare-codecontests": prepare_codecontests, "probe": probe}[args.command](args)


if __name__ == "__main__":
    main()
