import ast
import hashlib
import json
import os
import re
from typing import NamedTuple

from .execute import parallel_map, run_lc

HF_REPO = "Rtian/DebugBench"
HF_FILE = "eval.json"
HF_REVISION = "f474dcd2ad9276dfb48f96670f830da694870447"
SUPPORTED_LANGUAGES = ("python3",)
SPLIT_SEED = "emo-debug-v1"
TRAIN_SHARE = 0.7
VALIDATION_SHARE = 0.1
EXAMPLES_SHOWN_IN_PROMPT = 2
MAX_WRITTEN_TESTS_KEPT = 3

NAMED_LITERALS = {
    "true": True,
    "false": False,
    "null": None,
    "True": True,
    "False": False,
    "None": None,
}
NEXT_ASSIGNMENT_START = re.compile(r"\s*[A-Za-z_]\w*\s*=")
ASSIGNMENT = re.compile(r"\s*([A-Za-z_]\w*)\s*=\s*(.*)$", re.S)
EXAMPLE_INPUT_AND_OUTPUT = re.compile(r"\s*Input:?\s*(.*?)\n\s*Output:?\s*(.*)$", re.S)
END_OF_EXAMPLE_OUTPUT = re.compile(r"\n\s*(?:Explanation|Note)\b|\n\s*\n")
START_OF_WRITTEN_TEST = re.compile(r"(?=Input:)")
ANSWER_IN_ANY_ORDER = re.compile(
    r"(return|output)[^.\n]{0,80}\bin any order|answer[^.\n]{0,40}\bin any order", re.I
)
UNSUPPORTED_TYPES = re.compile(
    r"\b(Node|NestedInteger|Employee|MountainArray|ImmutableListNode|"
    r"Sea|Master|ArrayReader|BinaryMatrix|CustomFunction)\b"
)


class FunctionExample(NamedTuple):
    arguments: dict
    expected: object


class DesignExample(NamedTuple):
    operations: list
    operation_arguments: list
    expected: object


class EntryMethod(NamedTuple):
    name: str
    parameter_names: list
    parameter_types: dict
    return_type: str
    example_name_of_parameter: dict


def load_raw_records(cache_dir, local_json_path=None):
    if local_json_path:
        print(f"[debugbench] reading local {local_json_path}", flush=True)
        with open(local_json_path) as raw_file:
            return json.load(raw_file)
    from huggingface_hub import hf_hub_download

    downloaded_path = hf_hub_download(
        HF_REPO, HF_FILE, repo_type="dataset", cache_dir=cache_dir, revision=HF_REVISION
    )
    with open(downloaded_path) as raw_file:
        return json.load(raw_file)


def split_of_slug(slug):
    digest = hashlib.sha1(f"{SPLIT_SEED}::{slug}".encode()).hexdigest()
    position = int(digest, 16) % 10000 / 10000
    if position < TRAIN_SHARE:
        return "train"
    if position < TRAIN_SHARE + VALIDATION_SHARE:
        return "validation"
    return "test"


def literal_value(node):
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, (ast.List, ast.Tuple)):
        return [literal_value(element) for element in node.elts]
    if isinstance(node, ast.Dict):
        return {
            literal_value(key): literal_value(value)
            for key, value in zip(node.keys, node.values)
        }
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        operand = literal_value(node.operand)
        return -operand if isinstance(node.op, ast.USub) else operand
    if isinstance(node, ast.Name) and node.id in NAMED_LITERALS:
        return NAMED_LITERALS[node.id]
    raise ValueError(f"unsupported literal: {ast.dump(node)[:80]}")


def parse_value(value_text):
    value_text = value_text.strip().rstrip(",").strip()
    try:
        return json.loads(value_text)
    except Exception:
        return literal_value(ast.parse(value_text, mode="eval").body)


def split_at_top_level_commas(assignments_text):
    parts = []
    current_part = []
    bracket_depth = 0
    open_quote = None
    position = 0
    while position < len(assignments_text):
        char = assignments_text[position]
        if open_quote:
            current_part.append(char)
            if char == "\\" and position + 1 < len(assignments_text):
                current_part.append(assignments_text[position + 1])
                position += 1
            elif char == open_quote:
                open_quote = None
        elif char in "\"'":
            open_quote = char
            current_part.append(char)
        elif char in "[({":
            bracket_depth += 1
            current_part.append(char)
        elif char in "])}":
            bracket_depth -= 1
            current_part.append(char)
        elif (
            char == ","
            and bracket_depth == 0
            and NEXT_ASSIGNMENT_START.match(assignments_text, position + 1)
        ):
            parts.append("".join(current_part))
            current_part = []
        else:
            current_part.append(char)
        position += 1
    parts.append("".join(current_part))
    return parts


def split_assignments(assignments_text):
    assignments = []
    for part in split_at_top_level_commas(assignments_text):
        assignment = ASSIGNMENT.match(part)
        if not assignment:
            raise ValueError(f"cannot parse assignment {part[:60]!r}")
        assignments.append((assignment.group(1), assignment.group(2).strip()))
    return assignments


def parse_example(example_text):
    input_and_output = EXAMPLE_INPUT_AND_OUTPUT.match(example_text)
    if not input_and_output:
        raise ValueError("no Input/Output")
    input_text, text_after_output = input_and_output.groups()
    input_text = input_text.strip()
    output_text = END_OF_EXAMPLE_OUTPUT.split(text_after_output, maxsplit=1)[0].strip()
    if input_text.startswith("[") and "\n" in input_text:
        input_lines = [line for line in input_text.split("\n") if line.strip()]
        return DesignExample(
            parse_value(input_lines[0]),
            parse_value(input_lines[1]),
            parse_value(output_text),
        )
    argument_texts = dict(split_assignments(input_text.replace("\n", " ")))
    return FunctionExample(
        {name: parse_value(text) for name, text in argument_texts.items()},
        parse_value(output_text.split("\n")[0]),
    )


def parameters_of(method):
    return method.args.args[1:]


def parameter_names_of(method):
    return [parameter.arg for parameter in parameters_of(method)]


def methods_of_solution_class(solution_code):
    solution_class = next(
        (
            node
            for node in ast.parse(solution_code).body
            if isinstance(node, ast.ClassDef) and node.name == "Solution"
        ),
        None,
    )
    if solution_class is None:
        raise ValueError("no class Solution")
    return [
        node
        for node in solution_class.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    ]


def is_public_and_takes(method, argument_count):
    parameter_count = len(parameters_of(method))
    required_count = parameter_count - len(method.args.defaults)
    return (
        required_count <= argument_count <= parameter_count
        and not method.name.startswith("_")
    )


def methods_named_most_like_slug(methods, slug):
    slug_words = slug.split("-")

    def slug_words_in_name(method):
        return sum(word in method.name.lower() for word in slug_words)

    most_words = max(slug_words_in_name(method) for method in methods)
    return [method for method in methods if slug_words_in_name(method) == most_words]


def source_of(annotation):
    return ast.unparse(annotation) if annotation is not None else ""


def find_method(solution_code, argument_names, slug=None):
    methods = methods_of_solution_class(solution_code)
    methods_with_the_example_names = [
        method
        for method in methods
        if parameter_names_of(method)
        and set(parameter_names_of(method)) == set(argument_names)
    ]
    if methods_with_the_example_names:
        method = methods_with_the_example_names[0]
        example_name_of_parameter = None
    else:
        candidates = [
            method
            for method in methods
            if is_public_and_takes(method, len(argument_names))
        ]
        if len(candidates) > 1 and slug:
            candidates = methods_named_most_like_slug(candidates, slug)
        if len(candidates) != 1:
            raise ValueError("cannot identify entry method")
        method = candidates[0]
        example_name_of_parameter = dict(
            zip(parameter_names_of(method), argument_names)
        )
    return EntryMethod(
        name=method.name,
        parameter_names=parameter_names_of(method)[: len(argument_names)],
        parameter_types={
            parameter.arg: source_of(parameter.annotation)
            for parameter in parameters_of(method)
        },
        return_type=source_of(method.returns),
        example_name_of_parameter=example_name_of_parameter,
    )


def function_tests_of_examples(examples, entry_method):
    tests = []
    for example in examples:
        arguments = example.arguments
        if entry_method.example_name_of_parameter:
            arguments = {
                name: arguments[entry_method.example_name_of_parameter[name]]
                for name in entry_method.parameter_names
            }
        if set(arguments) != set(entry_method.parameter_names):
            raise ValueError("example args do not match signature")
        tests.append({"args": arguments, "expected": example.expected})
    return tests


def build_spec(record):
    if UNSUPPORTED_TYPES.search(record["solution"]):
        raise ValueError("unsupported custom type")
    examples = [parse_example(example_text) for example_text in record["examples"]]
    example_kinds = {type(example) for example in examples}
    if example_kinds == {DesignExample}:
        return {
            "kind": "design",
            "tests": [
                {
                    "ops": example.operations,
                    "op_args": example.operation_arguments,
                    "expected": example.expected,
                }
                for example in examples
            ],
        }
    if example_kinds != {FunctionExample}:
        raise ValueError("mixed example kinds")
    entry_method = find_method(
        record["solution"], list(examples[0].arguments), record.get("slug")
    )
    return {
        "kind": "function",
        "method": entry_method.name,
        "param_names": entry_method.parameter_names,
        "param_types": entry_method.parameter_types,
        "return_type": entry_method.return_type,
        "inplace": entry_method.return_type.strip() == "None",
        "any_order": bool(ANSWER_IN_ANY_ORDER.search(record["question"])),
        "tests": function_tests_of_examples(examples, entry_method),
    }


def task_of_record(record_index, record):
    task = {
        "dataset": "debugbench",
        "task_id": f"debugbench-{record_index:04d}",
        "slug": record["slug"],
        "language": record["language"],
        "category": record["category"],
        "subtype": record["subtype"],
        "level": record["level"],
        "split": split_of_slug(record["slug"]),
        "question": record["question"],
        "examples": record["examples"],
        "constraints": record["constraints"],
        "buggy_code": record["buggy_code"].strip("\n"),
        "reference_code": record["solution"].strip("\n"),
        "bug_explanation": (record["bug_explanation"] or "").strip(),
    }
    try:
        task["harness"] = build_spec(record)
    except Exception as error:
        task["harness"] = None
        task["validation"] = {
            "evaluable": False,
            "reason": f"harness: {str(error)[:120]}",
        }
    return task


def validate_task(task):
    spec = task["harness"]
    if spec is None:
        return task
    reference_result = run_lc(dict(spec, code=task["reference_code"]))
    tests_the_reference_passes = [
        test
        for test, outcome in zip(spec["tests"], reference_result.get("tests", []))
        if outcome.get("ok")
    ]
    task["harness"] = dict(spec, tests=tests_the_reference_passes)
    validation = {
        "reference_status": reference_result["status"],
        "n_tests_raw": len(spec["tests"]),
        "n_tests": len(tests_the_reference_passes),
    }
    if not tests_the_reference_passes:
        validation.update(
            evaluable=False, reason="reference solution fails all local tests"
        )
    else:
        buggy_result = run_lc(dict(task["harness"], code=task["buggy_code"]))
        validation["buggy_status"] = buggy_result["status"]
        if buggy_result["status"] == "pass":
            validation.update(
                evaluable=False, reason="buggy code passes the example tests"
            )
        else:
            validation.update(evaluable=True, reason=None)
    task["validation"] = validation
    return task


def prepare(tasks_path, cache_dir=None, workers=8, limit=None, local_json_path=None):
    tasks = []
    for record_index, record in enumerate(load_raw_records(cache_dir, local_json_path)):
        if record["language"] not in SUPPORTED_LANGUAGES:
            continue
        tasks.append(task_of_record(record_index, record))
        if limit and len(tasks) >= limit:
            break
    tasks = parallel_map(validate_task, tasks, workers)
    os.makedirs(os.path.dirname(os.path.abspath(tasks_path)), exist_ok=True)
    with open(tasks_path, "w") as tasks_file:
        for task in tasks:
            tasks_file.write(json.dumps(task) + "\n")
    return tasks


def evaluate_candidate(task, code, timeout=30):
    spec = task["harness"]
    if not spec or not spec["tests"]:
        return {"status": "not_evaluable", "tests": []}
    return run_lc(dict(spec, code=code), timeout=timeout)


def compact_json(value):
    return json.dumps(value, separators=(",", ":"))


def render_input(spec, test):
    if spec["kind"] == "design":
        return f"{compact_json(test['ops'])}\n{compact_json(test['op_args'])}"
    return ", ".join(
        f"{name} = {compact_json(test['args'][name])}" for name in spec["param_names"]
    )


def render_test(spec, test):
    return (
        f"Input: {render_input(spec, test)}\nOutput: {compact_json(test['expected'])}"
    )


def function_examples_shown_in_prompt(task):
    shown_examples = []
    for example_text in (task.get("examples") or [])[:EXAMPLES_SHOWN_IN_PROMPT]:
        try:
            example = parse_example(example_text)
        except Exception:
            continue
        if isinstance(example, FunctionExample):
            shown_examples.append(example)
    return shown_examples


def argument_names_used_by_examples(shown_examples):
    for example in shown_examples:
        if example.arguments:
            return list(example.arguments)
    return None


def arguments_by_parameter_name(arguments, parameter_names, example_argument_names):
    if set(arguments) == set(parameter_names):
        return {name: arguments[name] for name in parameter_names}
    if (
        example_argument_names
        and len(example_argument_names) == len(parameter_names)
        and set(arguments) == set(example_argument_names)
    ):
        return {
            parameter_name: arguments[example_name]
            for parameter_name, example_name in zip(
                parameter_names, example_argument_names
            )
        }
    raise ValueError("arguments do not match the signature")


def identity_of_arguments(arguments, parameter_names):
    return json.dumps([arguments[name] for name in parameter_names], sort_keys=True)


def parse_written_tests(task, written_text, truncated=False):
    spec = task.get("harness") or {}
    blocks = [
        block
        for block in START_OF_WRITTEN_TEST.split(written_text or "")
        if block.strip()
    ]
    if truncated and blocks:
        blocks = blocks[:-1]
    counts = {
        "blocks": len(blocks),
        "unparsed": 0,
        "repeated": 0,
        "copied": 0,
        "over_cap": 0,
    }
    if spec.get("kind") != "function":
        counts["unparsed"] = len(blocks)
        return [], counts
    parameter_names = spec["param_names"]
    shown_examples = function_examples_shown_in_prompt(task)
    example_argument_names = argument_names_used_by_examples(shown_examples)

    def test_and_identity(arguments, expected):
        test = {
            "args": arguments_by_parameter_name(
                arguments, parameter_names, example_argument_names
            ),
            "expected": expected,
        }
        return test, identity_of_arguments(test["args"], parameter_names)

    identities_shown_in_prompt = set()
    for example in shown_examples:
        try:
            identities_shown_in_prompt.add(
                test_and_identity(example.arguments, example.expected)[1]
            )
        except Exception:
            pass

    tests = []
    identities_kept = set()
    for block in blocks:
        try:
            example = parse_example(block)
            if not isinstance(example, FunctionExample):
                raise ValueError("not a function test")
            test, identity = test_and_identity(example.arguments, example.expected)
            json.dumps(test["expected"])
        except Exception:
            counts["unparsed"] += 1
            continue
        if identity in identities_kept:
            counts["repeated"] += 1
        elif identity in identities_shown_in_prompt:
            counts["copied"] += 1
        elif len(tests) >= MAX_WRITTEN_TESTS_KEPT:
            counts["over_cap"] += 1
        else:
            identities_kept.add(identity)
            tests.append(test)
    return tests, counts


def score_written_tests(task, tests, fixed_code=None):
    scores = {
        "written": len(tests),
        "valid": 0,
        "wrong_expected": 0,
        "bad_input": 0,
        "catching": 0,
    }
    if fixed_code is not None:
        scores["fix_failing"] = 0
    spec = task.get("harness")
    if not tests or not spec:
        return scores
    reference_outcomes = run_lc(
        dict(spec, tests=tests, code=task["reference_code"])
    ).get("tests", [])
    valid_tests = []
    for test_index, test in enumerate(tests):
        outcome = (
            reference_outcomes[test_index]
            if test_index < len(reference_outcomes)
            else {}
        )
        if outcome.get("ok"):
            valid_tests.append(test)
        elif outcome.get("error") == "wrong_answer":
            scores["wrong_expected"] += 1
        else:
            scores["bad_input"] += 1
    scores["valid"] = len(valid_tests)
    if valid_tests:
        buggy_result = run_lc(dict(spec, tests=valid_tests, code=task["buggy_code"]))
        if buggy_result["status"] != "pass":
            buggy_outcomes = buggy_result.get("tests") or []
            scores["catching"] = (
                sum(not outcome.get("ok") for outcome in buggy_outcomes)
                if buggy_outcomes
                else len(valid_tests)
            )
    if fixed_code is not None:
        # Tester after the Fixer: how many correct tests the Fixer's own code fails.
        if valid_tests and fixed_code.strip():
            fix_result = run_lc(dict(spec, tests=valid_tests, code=fixed_code))
            if fix_result["status"] != "pass":
                fix_outcomes = fix_result.get("tests") or []
                scores["fix_failing"] = (
                    sum(not outcome.get("ok") for outcome in fix_outcomes)
                    if fix_outcomes
                    else len(valid_tests)
                )
        elif valid_tests:
            scores["fix_failing"] = len(valid_tests)
    return scores


def line_describing_failure(outcome):
    error = outcome.get("error") or ""
    if error == "wrong_answer":
        return f"Actual output: {outcome.get('got', '?')}"
    if error.startswith("runtime_error: "):
        return "Error: " + error[len("runtime_error: ") :]
    if error == "timeout":
        return "Error: time limit exceeded"
    return "Error: " + error


def failure_report(task):
    spec = task.get("harness")
    if not spec or not spec.get("tests"):
        return ""
    buggy_result = run_lc(dict(spec, code=task["buggy_code"]))
    if not buggy_result.get("tests"):
        error = buggy_result.get("error") or buggy_result.get("status") or "unknown"
        return f"Error: {error}"
    for test, outcome in zip(spec["tests"], buggy_result["tests"]):
        if not outcome.get("ok"):
            return "\n".join(
                [
                    "Input: " + render_input(spec, test),
                    "Expected output: " + compact_json(test["expected"]),
                    line_describing_failure(outcome),
                ]
            )
    return ""
