import json
import os
import sys
import tempfile
import time

REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_DIR)

from emo_debug import prompts
from emo_debug.debugbench import (
    evaluate_candidate,
    failure_report,
    parse_written_tests,
    score_written_tests,
)
from emo_debug.execute import run_lc, run_limited

ONE_INT_FUNCTION_SPEC = {
    "kind": "function",
    "method": "f",
    "param_names": ["x"],
    "param_types": {"x": "int"},
    "return_type": "int",
    "inplace": False,
    "any_order": False,
}

ADDITION_TASK = {
    "examples": [
        "Input: a = 1, b = 2\nOutput: 3\nExplanation: 1 + 2",
        "Input: a = 5, b = 5\nOutput: 10",
        "Input: a = 0, b = 0\nOutput: 0",
    ],
    "reference_code": "class Solution:\n    def add(self, x, y):\n        return x + y\n",
    "buggy_code": (
        "class Solution:\n    def add(self, x, y):\n"
        "        return x + y if x < 7 else 0\n"
    ),
    "harness": {
        "kind": "function",
        "method": "add",
        "param_names": ["x", "y"],
        "param_types": {"x": "int", "y": "int"},
        "return_type": "int",
        "inplace": False,
        "any_order": False,
        "tests": [
            {"args": {"x": 1, "y": 2}, "expected": 3},
            {"args": {"x": 9, "y": 1}, "expected": 10},
        ],
    },
}
ADDITION_THAT_DOES_NOT_COMPILE = (
    "class Solution:\n  def add(self, x, y)\n    return 0\n"
)


def status_of(code, expected, argument=1, **spec_changes):
    spec = dict(ONE_INT_FUNCTION_SPEC, **spec_changes)
    spec["tests"] = [{"args": {"x": argument}, "expected": expected}]
    spec["code"] = code
    spec["per_test_timeout"] = 2
    return run_lc(spec, timeout=20)["status"]


def solution(body):
    indented_body = "".join(f"        {line}\n" for line in body.split("\n"))
    return "class Solution:\n    def f(self, x):\n" + indented_body


def script_in_temp_dir(source):
    script_path = os.path.join(tempfile.mkdtemp(), "script.py")
    with open(script_path, "w") as script_file:
        script_file.write(source)
    return script_path


def test_swallowed_timeout_is_not_a_pass():
    for except_clause in ("except Exception:", "except:"):
        code = solution(f"try:\n    while True: pass\n{except_clause}\n    return -1")
        assert status_of(code, -1) == "timeout"


def test_float_does_not_match_int():
    assert status_of(solution("return 3.0"), 3) == "wrong_answer"
    assert status_of(solution("return 3"), 3) == "pass"
    assert status_of(solution("return 3"), 3.0) == "pass"
    assert status_of(solution("return 3.0"), 3, return_type="float") == "pass"


def test_bool_int_strict():
    assert status_of(solution("return 1"), True) == "wrong_answer"
    assert status_of(solution("return True"), 1) == "wrong_answer"
    assert status_of(solution("return [1, 0]"), [True, False]) == "wrong_answer"
    assert status_of(solution("return True"), True) == "pass"


def test_three_arg_pow_and_builtins():
    assert status_of(solution("return pow(x, 10, 7)"), pow(1, 10, 7)) == "pass"
    assert status_of(solution("return abs(-x)"), 1) == "pass"


def test_candidate_redefining_listnode():
    code = (
        "class ListNode:\n    def __init__(self, x):\n"
        "        self.val = x\n        self.next = None\n"
        "class Solution:\n    def f(self, x):\n        out = []\n        while x:\n"
        "            out.append(x.val)\n            x = x.next\n        return out\n"
    )
    status = status_of(
        code,
        [1, 2, 3],
        argument=[1, 2, 3],
        param_types={"x": "Optional[ListNode]"},
        return_type="List[int]",
    )
    assert status == "pass", status


def test_any_order_is_outer_multiset_only():
    pairs_in_any_order = dict(any_order=True, return_type="List[List[int]]")
    expected = [[1, 2], [2, 1]]
    assert (
        status_of(solution("return [[2, 1], [1, 2]]"), expected, **pairs_in_any_order)
        == "pass"
    )
    assert (
        status_of(solution("return [[1, 2], [1, 2]]"), expected, **pairs_in_any_order)
        == "wrong_answer"
    )


def test_exit_is_not_a_pass():
    assert status_of(solution("import sys\nsys.exit(0)"), 1) != "pass"
    assert status_of(solution("exit()"), 1) != "pass"


def test_degenerate_code_does_not_crash():
    deeply_nested_sum = "x = " + "1 + " * 20000 + "1"
    assert status_of(deeply_nested_sum, 1) in ("syntax_error", "runtime_error")


def test_stderr_flood_is_bounded():
    script_path = script_in_temp_dir(
        "import sys\nwhile True:\n    sys.stderr.write('x' * 65536)\n"
    )
    started_at = time.time()
    _, _, stderr_tail = run_limited(
        [sys.executable, "-s", script_path], timeout=3, memory_limit_mb=512
    )
    assert time.time() - started_at < 30 and len(stderr_tail) <= 2000


def test_hash_seed_is_fixed():
    script_path = script_in_temp_dir("print(hash('abc'))\n")
    output_path = os.path.join(os.path.dirname(script_path), "output.txt")
    hashes = set()
    for _ in range(3):
        run_limited(
            [sys.executable, "-s", script_path], timeout=10, stdout_path=output_path
        )
        with open(output_path) as output_file:
            hashes.add(output_file.read())
    assert len(hashes) == 1, hashes


def test_reference_passes_and_buggy_fails_on_sample():
    tasks_path = os.path.join(REPO_DIR, "data", "debugbench_tasks.jsonl")
    if not os.path.exists(tasks_path):
        print("   (skipped: run `python run.py prepare --dataset debugbench` first)")
        return
    with open(tasks_path) as tasks_file:
        tasks = [json.loads(line) for line in tasks_file]
    evaluable_tasks = [task for task in tasks if task["validation"]["evaluable"]]
    for task in evaluable_tasks[::40]:
        reference_status = evaluate_candidate(task, task["reference_code"])["status"]
        buggy_status = evaluate_candidate(task, task["buggy_code"])["status"]
        assert reference_status == "pass", task["task_id"]
        assert buggy_status != "pass", task["task_id"]


def test_tester_output_is_parsed_without_the_reference():
    written_text = "\n\n".join(
        [
            "Input: a = 1, b = 2\nOutput: 3",
            "Input: a = 9, b = 1\nOutput: 10",
            "Input: a = 9, b = 1\nOutput: 10",
            "Input: a = 2, b = 2\nOutput: 5",
            "Input: nums = [1]\nOutput: 1",
            "Input: a = 0, b = 0\nOutput: 0",
            "Input: a = 4, b = 4\nOutput: 8",
            "Input: a = 3, b = 3\nOutput: 6",
        ]
    )
    tests, counts = parse_written_tests(ADDITION_TASK, written_text)
    assert [test["args"] for test in tests] == [
        {"x": 9, "y": 1},
        {"x": 2, "y": 2},
        {"x": 0, "y": 0},
    ], tests
    assert counts == {
        "blocks": 8,
        "unparsed": 1,
        "repeated": 1,
        "copied": 1,
        "over_cap": 2,
    }, counts

    tests, counts = parse_written_tests(
        ADDITION_TASK,
        "Input: a = 9, b = 1\nOutput: 10\n\nInput: a = 2, b = 2\nOutput: 4",
        truncated=True,
    )
    assert len(tests) == 1 and counts["blocks"] == 1, (tests, counts)

    assert parse_written_tests(ADDITION_TASK, "the answer is 3")[0] == []
    task_without_harness = dict(ADDITION_TASK, harness=None)
    assert (
        parse_written_tests(task_without_harness, "Input: a = 1, b = 1\nOutput: 2")[0]
        == []
    )


def test_tester_tests_are_judged_by_the_reference():
    tests = [
        {"args": {"x": 9, "y": 1}, "expected": 10},
        {"args": {"x": 2, "y": 2}, "expected": 5},
        {"args": {"x": 2, "y": 3}, "expected": 5},
        {"args": {"x": "s", "y": 1}, "expected": 1},
    ]
    scores = score_written_tests(ADDITION_TASK, tests)
    assert scores == {
        "written": 4,
        "valid": 2,
        "wrong_expected": 1,
        "bad_input": 1,
        "catching": 1,
    }, scores
    task_that_does_not_compile = dict(
        ADDITION_TASK, buggy_code=ADDITION_THAT_DOES_NOT_COMPILE
    )
    assert score_written_tests(task_that_does_not_compile, tests)["catching"] == 2
    assert score_written_tests(ADDITION_TASK, [])["valid"] == 0


def test_oracle_test_result_reports_the_first_failure():
    assert (
        failure_report(ADDITION_TASK)
        == "Input: x = 9, y = 1\nExpected output: 10\nActual output: 0"
    )
    task_that_crashes = dict(
        ADDITION_TASK,
        buggy_code="class Solution:\n    def add(self, x, y):\n        return x + z\n",
    )
    crash_report = failure_report(task_that_crashes)
    assert crash_report == (
        "Input: x = 1, y = 2\nExpected output: 3\n"
        "Error: NameError: name 'z' is not defined"
    ), crash_report
    task_that_does_not_compile = dict(
        ADDITION_TASK, buggy_code=ADDITION_THAT_DOES_NOT_COMPILE
    )
    compile_report = failure_report(task_that_does_not_compile)
    assert compile_report.startswith("Error: SyntaxError"), compile_report


def test_tester_prompts_keep_other_modes_unchanged():
    task = dict(ADDITION_TASK, language="python3", question="Add two numbers.")
    demo = dict(task, bug_explanation="x")

    fixer_prompt = prompts.fixer_prompt(task, demo)
    assert "### Additional test cases" not in fixer_prompt
    assert "### Test result" not in fixer_prompt
    assert fixer_prompt.count("Input: a = 5, b = 5") == 2

    tester_prompt = prompts.tester_prompt(task, demo)
    assert tester_prompt.endswith("### Additional test cases\nInput:")
    assert tester_prompt.count("Input: a = 5, b = 5\nOutput: 10") == 2
    assert tester_prompt.count("### Examples\nInput: a = 1") == 2

    fixer_prompt_with_tests = prompts.fixer_prompt(
        task,
        demo,
        tests="Input: x = 9, y = 1\nOutput: 10",
        demo_tests=prompts.demo_written_test(demo),
    )
    assert fixer_prompt_with_tests.count("### Additional test cases\n") == 2
    assert fixer_prompt_with_tests.endswith("### Fixed code\n```python\n")
    assert "### Additional test cases" not in prompts.fixer_prompt(task, None, tests="")

    assert (
        prompts.extract_tests(" a = 1\nOutput: 2\n\n\nmore")
        == "Input: a = 1\nOutput: 2"
    )


if __name__ == "__main__":
    failures = 0
    for name, test in list(globals().items()):
        if not name.startswith("test_"):
            continue
        try:
            test()
            print("PASS", name)
        except AssertionError as error:
            failures += 1
            print("FAIL", name, error)
    sys.exit(1 if failures else 0)
