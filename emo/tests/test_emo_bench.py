import argparse
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest

import emo_bench as bench


def problem(task_id="Fixture/0"):
    return {"task_id": task_id, "prompt": 'def double(x):\n    """Return twice x."""\n',
            "entry_point": "double", "test": "def check(candidate):\n    assert candidate(3) == 6\n    assert candidate(-2) == -4\n"}


class ExperimentTests(unittest.TestCase):
    def test_completion_preserves_indentation_and_nested_functions(self):
        body = "    def helper(x):\n        # keep me\n        return x * 2\n    return helper(x)"
        self.assertEqual(bench.trim_completion(body + "\ndef unrelated():\n    pass"), body)
        self.assertEqual(bench.trim_completion(body), body)

    def test_selection_is_seeded_and_does_not_change_global_random(self):
        rows = {str(i): problem(str(i)) for i in range(30)}
        before = bench.random.getstate()
        a = bench.select_problems(rows, 20, 42)
        self.assertEqual(a, bench.select_problems(dict(reversed(list(rows.items()))), 20, 42))
        self.assertEqual(before, bench.random.getstate())
        self.assertEqual(len(bench.select_problems(rows, 0, 42)), 30)
        with self.assertRaises(ValueError):
            bench.select_problems(rows, 31, 42)

    def test_missing_duplicate_and_unknown_samples_rejected(self):
        rows = {"Fixture/0": problem()}
        sample = {"task_id": "Fixture/0", "completion": ""}
        bench.validate_samples(rows, [sample])
        for samples in ([], [sample, sample], [{"task_id": "other", "completion": ""}]):
            with self.assertRaises(ValueError):
                bench.validate_samples(rows, samples)

    def test_pass_wrong_answer_syntax_error_and_exit(self):
        self.assertTrue(bench.check_completion(problem(), "    return x * 2\n")["passed"])
        self.assertEqual(bench.check_completion(problem(), "    return x\n")["result"], "AssertionError")
        self.assertEqual(bench.check_completion(problem(), "    return (\n")["result"], "SyntaxError")
        self.assertFalse(bench.check_completion(problem(), "    raise SystemExit(0)\n")["passed"])

    def test_infinite_loop_and_sleep_timeout(self):
        for completion in ("    while True: pass\n", "    import time\n    time.sleep(10)\n"):
            self.assertEqual(bench.check_completion(problem(), completion, timeout=0.2)["result"], "timed out")

    def test_prints_do_not_corrupt_worker_result(self):
        self.assertTrue(bench.check_completion(problem(), "    print('hello')\n    return 2 * x\n")["passed"])

    def test_dry_run_and_evaluation_pipeline(self):
        # Handwritten fixtures validate the harness; these are NOT EMO results.
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            data = root / "problems.jsonl"
            rows = [problem("Fixture/0"), problem("Fixture/1")]
            for row in rows:
                row["canonical_solution"] = "DO NOT LEAK THIS"
            bench.write_jsonl(data, rows)
            out = root / "run"
            args = argparse.Namespace(problems=str(data), limit=0, seed=42, output=str(out),
                                      revision=None, model=bench.MODEL, max_new_tokens=512,
                                      dtype="bfloat16", device_map="auto", dry_run=True)
            with redirect_stdout(io.StringIO()):
                bench.generate(args)
            self.assertFalse((out / "samples.jsonl").exists())
            self.assertNotIn("DO NOT LEAK THIS", (out / "problems.jsonl").read_text())
            prompts = bench.read_jsonl(out / "prompts.jsonl")
            self.assertTrue(all(set(p) == {"task_id", "prompt"} for p in prompts))
            self.assertEqual(prompts[0]["prompt"], rows[0]["prompt"])
            evaluate_args = argparse.Namespace(run=str(out), timeout=3.0, memory_mb=512)
            with self.assertRaises(ValueError):
                bench.evaluate(evaluate_args)
            bench.write_jsonl(out / "samples.jsonl", [
                {"task_id": "Fixture/0", "completion": "    return x * 2\n"},
                {"task_id": "Fixture/1", "completion": "    return x\n"},
            ])
            meta = json.loads((out / "metadata.json").read_text())
            meta.update(dry_run=False, generation_complete=True,
                        samples_sha256=bench.digest(out / "samples.jsonl"))
            bench.write_json(out / "metadata.json", meta)
            with redirect_stdout(io.StringIO()):
                bench.evaluate(evaluate_args)
            summary = json.loads((out / "summary.json").read_text())
            self.assertEqual(summary["pass@1"], 0.5)
            self.assertEqual(summary["num_tasks"], 2)
            self.assertFalse(summary["full_benchmark"])
            self.assertEqual(summary["failure_counts"], {"AssertionError": 1})
            with (out / "samples.jsonl").open("a") as f:
                f.write("\n")
            with self.assertRaisesRegex(ValueError, "changed"):
                bench.evaluate(evaluate_args)


if __name__ == "__main__":
    unittest.main()
