import argparse
import ast
from contextlib import redirect_stdout
import inspect
import io
import json
from pathlib import Path
import sys
import tempfile
import textwrap
import types
import unittest
import unittest.mock

import emo_bench as bench
import qwen_baseline as qwen

from test_emo_bench import problem


def torch_stub():
    """Stands in for the torch module; load_model only needs a dtype lookup."""
    return types.SimpleNamespace(bfloat16="bfloat16", float16="float16", float32="float32")


def generate_args(**overrides):
    args = dict(problems=None, models=["0.8b"], revision=None, output=None, limit=0, seed=42,
                max_new_tokens=512, dtype="bfloat16", device_map="auto",
                attn_implementation="sdpa", local_files_only=False, dry_run=True)
    args.update(overrides)
    return argparse.Namespace(**args)


class BaselineTests(unittest.TestCase):
    def test_aliases_resolve_to_pinned_revisions(self):
        self.assertEqual(qwen.resolve_model("0.8b"), ("Qwen/Qwen3.5-0.8B-Base", qwen.BASELINES["0.8b"][1]))
        self.assertEqual(qwen.resolve_model("2b")[0], "Qwen/Qwen3.5-2B-Base")
        # A known hub id keeps its pin; the instruct repos are distinct checkpoints.
        self.assertEqual(qwen.resolve_model("Qwen/Qwen3.5-2B-Base"), qwen.BASELINES["2b"])
        self.assertNotEqual(qwen.resolve_model("0.8b")[0], qwen.resolve_model("0.8b-instruct")[0])
        self.assertEqual(qwen.resolve_model("some/other-model"), ("some/other-model", "main"))
        self.assertEqual(len({revision for _, revision in qwen.BASELINES.values()}), len(qwen.BASELINES))

    def test_default_baselines_are_the_pretrained_checkpoints(self):
        self.assertEqual(tuple(qwen.DEFAULT_MODELS), ("0.8b", "2b"))
        for alias in qwen.DEFAULT_MODELS:
            self.assertTrue(qwen.resolve_model(alias)[0].endswith("-Base"))

    def test_run_directories_are_separate_per_model(self):
        self.assertEqual(qwen.run_directory("runs/qwen", "0.8b"), Path("runs/qwen/0.8b"))
        self.assertEqual(qwen.run_directory("runs/qwen", "Qwen/Qwen3.5-2B"), Path("runs/qwen/Qwen__Qwen3.5-2B"))
        self.assertNotEqual(qwen.run_directory("runs/q", "0.8b"), qwen.run_directory("runs/q", "2b"))

    def test_protocol_is_imported_from_emo_bench_not_reimplemented(self):
        # The comparison is only meaningful if selection and trimming are shared.
        self.assertIs(qwen.bench, bench)
        for name in ("trim_completion", "select_problems", "check_completion", "STOP_STRINGS"):
            self.assertTrue(hasattr(qwen.bench, name))

    def test_loader_uses_the_architecture_in_config_not_the_causal_lm_class(self):
        # Qwen3.5 checkpoints keep the text stack under model.language_model.*.
        # AutoModelForCausalLM picks Qwen3_5ForCausalLM, which expects model.*
        # and has no conversion mapping, so every text weight would load as
        # random noise without any error. Lock the working class in.
        tree = ast.parse(textwrap.dedent(inspect.getsource(qwen.load_model)))
        imported = {alias.name for node in ast.walk(tree)
                    if isinstance(node, ast.ImportFrom) for alias in node.names}
        self.assertIn("AutoModelForImageTextToText", imported)
        self.assertNotIn("AutoModelForCausalLM", imported)

    def test_partially_loaded_checkpoint_is_refused(self):
        transformers = types.ModuleType("transformers")

        class FakeModel:
            _tied_weights_keys = {"lm_head.weight": "model.language_model.embed_tokens.weight"}
            config = None

            def eval(self):
                return self

        def loader(missing):
            def from_pretrained(model_id, **kwargs):
                self.assertTrue(kwargs["output_loading_info"])
                return FakeModel(), {"missing_keys": missing}
            return types.SimpleNamespace(from_pretrained=from_pretrained)

        transformers.AutoTokenizer = types.SimpleNamespace(from_pretrained=lambda *a, **k: "tokenizer")
        args = generate_args(dry_run=False)
        with unittest.mock.patch.dict(sys.modules, {"transformers": transformers}):
            # A tied lm_head is reported missing on a healthy load and must be tolerated.
            transformers.AutoModelForImageTextToText = loader(["lm_head.weight"])
            tokenizer, model = qwen.load_model(args, "Qwen/Qwen3.5-0.8B-Base", "rev", torch_stub(), transformers)
            self.assertEqual(tokenizer, "tokenizer")
            self.assertIsInstance(model, FakeModel)
            # A real weight gap must stop the run instead of scoring a random model.
            transformers.AutoModelForImageTextToText = loader(
                ["model.layers.0.linear_attn.A_log", "model.embed_tokens.weight"])
            with self.assertRaisesRegex(RuntimeError, "randomly initialised"):
                qwen.load_model(args, "Qwen/Qwen3.5-0.8B-Base", "rev", torch_stub(), transformers)

    def test_revision_override_requires_a_single_model(self):
        with tempfile.TemporaryDirectory() as temp:
            args = generate_args(revision="abc", models=["0.8b", "2b"], output=str(Path(temp) / "run"))
            with self.assertRaisesRegex(ValueError, "single model"):
                qwen.generate(args)

    def test_existing_output_is_never_overwritten(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            data = root / "problems.jsonl"
            bench.write_jsonl(data, [problem("Fixture/0")])
            out = root / "run"
            (out / "0.8b").mkdir(parents=True)
            args = generate_args(problems=str(data), output=str(out))
            with self.assertRaisesRegex(ValueError, "already exists"):
                qwen.generate(args)

    def test_dry_run_writes_emo_compatible_artifacts_for_every_model(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            data = root / "problems.jsonl"
            rows = [problem("Fixture/0"), problem("Fixture/1")]
            for row in rows:
                row["canonical_solution"] = "DO NOT LEAK THIS"
            bench.write_jsonl(data, rows)
            out = root / "run"
            args = generate_args(problems=str(data), models=["0.8b", "2b"], output=str(out))
            with redirect_stdout(io.StringIO()):
                qwen.generate(args)
            selections = set()
            for alias, expected in (("0.8b", "Qwen/Qwen3.5-0.8B-Base"), ("2b", "Qwen/Qwen3.5-2B-Base")):
                run = out / alias
                meta = json.loads((run / "metadata.json").read_text())
                self.assertEqual(meta["model"], expected)
                self.assertEqual(meta["requested_revision"], qwen.BASELINES[alias][1])
                self.assertEqual(meta["role"], "baseline")
                self.assertEqual(meta["prompt_format"], "raw_function_completion")
                self.assertFalse(meta["do_sample"])
                self.assertEqual(meta["stop_strings"], list(bench.STOP_STRINGS))
                self.assertFalse((run / "samples.jsonl").exists())
                self.assertNotIn("DO NOT LEAK THIS", (run / "problems.jsonl").read_text())
                self.assertEqual([p["prompt"] for p in bench.read_jsonl(run / "prompts.jsonl")],
                                 [r["prompt"] for r in rows])
                selections.add(meta["selected_problems_sha256"])
                # emo_bench refuses to score a dry run, proving the guard is shared.
                with self.assertRaises(ValueError):
                    bench.evaluate(argparse.Namespace(run=str(run), timeout=3.0, memory_mb=512))
            # Both baselines must see byte-identical tasks, or pass@1 is not comparable.
            self.assertEqual(len(selections), 1)

    def test_baseline_run_is_scored_by_the_unmodified_emo_scorer(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            data = root / "problems.jsonl"
            bench.write_jsonl(data, [problem("Fixture/0"), problem("Fixture/1")])
            out = root / "run"
            with redirect_stdout(io.StringIO()):
                qwen.generate(generate_args(problems=str(data), models=["0.8b"], output=str(out)))
            run = out / "0.8b"
            bench.write_jsonl(run / "samples.jsonl", [
                {"task_id": "Fixture/0", "completion": "    return x * 2\n", "hit_token_limit": False},
                {"task_id": "Fixture/1", "completion": "    return x\n", "hit_token_limit": False},
            ])
            meta = json.loads((run / "metadata.json").read_text())
            meta.update(dry_run=False, generation_complete=True,
                        samples_sha256=bench.digest(run / "samples.jsonl"))
            bench.write_json(run / "metadata.json", meta)
            with redirect_stdout(io.StringIO()):
                bench.evaluate(argparse.Namespace(run=str(run), timeout=3.0, memory_mb=512))
            summary = json.loads((run / "summary.json").read_text())
            self.assertEqual(summary["pass@1"], 0.5)
            self.assertEqual(summary["model"], "Qwen/Qwen3.5-0.8B-Base")

            table = root / "table.json"
            out_text = io.StringIO()
            with redirect_stdout(out_text):
                qwen.compare(argparse.Namespace(runs=[str(run)], json=str(table)))
            self.assertIn("Qwen/Qwen3.5-0.8B-Base", out_text.getvalue())
            self.assertEqual(json.loads(table.read_text())[0]["pass@1"], 0.5)

    def test_compare_warns_when_runs_used_different_task_selections(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            runs = []
            for i, tasks in enumerate(([problem("Fixture/0")], [problem("Fixture/1")])):
                run = root / f"run{i}"
                run.mkdir()
                bench.write_jsonl(run / "problems.jsonl", tasks)
                bench.write_json(run / "metadata.json",
                                 {"role": "baseline", "selected_problems_sha256": f"sha{i}"})
                bench.write_json(run / "summary.json",
                                 {"model": f"m{i}", "num_tasks": 1, "full_benchmark": False,
                                  "passed": i, "pass@1": float(i), "token_limit_count": 0})
                runs.append(str(run))
            text = io.StringIO()
            with redirect_stdout(text):
                qwen.compare(argparse.Namespace(runs=runs, json=None))
            self.assertIn("not comparable", text.getvalue())

    def test_compare_rejects_an_unscored_run(self):
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaisesRegex(ValueError, "No summary.json"):
                qwen.compare(argparse.Namespace(runs=[temp], json=None))


if __name__ == "__main__":
    unittest.main()
