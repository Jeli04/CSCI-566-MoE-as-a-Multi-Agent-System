"""Re-score saved HumanEval / HumanEvalFix completions after trimming run-on text (no new generation).

The same rules apply to every model's completions, in this order:
  1. cut at the first non-indented, non-blank line (the function body has ended: leaked "Test cases:"
     / "Input:" text or stray top-level code);
  2. a block of 1-8 lines repeated 3+ times in a row keeps only its first copy;
  3. trailing comment-only and blank lines are dropped (comments never change behavior);
  4. if the completion hit the token limit and prompt + completion still does not parse, trailing lines
     are dropped until it does (code cut mid-statement by the limit).
A completion that already ends cleanly is unchanged. Each source run is copied to a NEW directory with
the trimmed samples (the original completion kept as "untrimmed_completion") and scored there with
emo_bench's own evaluator; source runs are only read.

Usage (from emo/, under `unshare -rn`, as the original scoring):
  python scripts/rescore_trimmed.py --out runs/humaneval-trimmed-<tag> label=runs/<humaneval run> ...
"""

import argparse
import ast
import hashlib
import json
from pathlib import Path
import shutil
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import emo_bench  # noqa: E402


def parses(src):
    try:
        ast.parse(src)
        return True
    except (SyntaxError, ValueError):
        return False


def trim(prompt, completion, hit_limit):
    lines = completion.split("\n")
    rules = []
    for i, line in enumerate(lines):  # 1
        if line.strip() and not line[:1].isspace():
            lines, rules = lines[:i], rules + ["top-level"]
            break
    i = 0  # 2
    while i < len(lines):
        for p in range(1, 9):
            block = lines[i:i + p]
            if len(block) == p and any(x.strip() for x in block) and lines[i + p:i + 2 * p] == block \
                    and lines[i + 2 * p:i + 3 * p] == block:
                j = i + p
                while lines[j:j + p] == block:
                    j += p
                lines, rules = lines[:i + p] + lines[j:], rules + ["repeat"]
                break
        i += 1
    while lines and (not lines[-1].strip() or lines[-1].strip().startswith("#")):  # 3
        if lines[-1].strip():
            rules.append("trailing-comment")
        lines.pop()
    if hit_limit:  # 4
        while lines and not parses(prompt + "\n".join(lines) + "\n"):
            lines.pop()
            rules.append("drop-unparsable")
    out = "\n".join(lines)
    return (out + "\n" if out else out), sorted(set(rules))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="new directory; one sub-directory per label")
    ap.add_argument("runs", nargs="+", help="label=run_dir")
    args = ap.parse_args()
    out_root = Path(args.out)
    if out_root.exists():
        raise SystemExit(f"{out_root} exists; choose a new directory")
    out_root.mkdir(parents=True)
    for spec in args.runs:
        label, src = spec.split("=", 1)
        src, dst = Path(src), out_root / label
        dst.mkdir()
        for f in ("problems.jsonl", "prompts.jsonl"):
            if (src / f).exists():
                shutil.copyfile(src / f, dst / f)
        problems = emo_bench.load_problems(dst / "problems.jsonl")
        samples = emo_bench.read_jsonl(src / "samples.jsonl")
        changed = 0
        with (dst / "samples.jsonl").open("x", encoding="utf-8") as f:
            for s in samples:
                p = problems[s["task_id"]]
                new, rules = trim(p.get("exec_prefix", p["prompt"]), s["completion"], s.get("hit_token_limit", False))
                changed += new != s["completion"]
                f.write(json.dumps({**s, "completion": new, "untrimmed_completion": s["completion"],
                                    "trim_rules": rules}) + "\n")
        meta = json.loads((src / "metadata.json").read_text())
        meta.update({"trimmed_from": str(src), "trim_rules": "scripts/rescore_trimmed.py (rules 1-4)",
                     "trimmed_completions": changed,
                     "samples_sha256": hashlib.sha256((dst / "samples.jsonl").read_bytes()).hexdigest()})
        (dst / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
        emo_bench.evaluate(argparse.Namespace(run=str(dst), timeout=3.0, memory_mb=512))
        print(f"RESCORED {label} changed={changed}", flush=True)


if __name__ == "__main__":
    main()
