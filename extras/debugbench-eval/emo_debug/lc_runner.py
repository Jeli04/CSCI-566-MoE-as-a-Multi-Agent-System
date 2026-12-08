import builtins
import collections
import json
import math
import signal
import sys
import traceback

PRELUDE = r"""
from typing import *
import collections, heapq, math, bisect, itertools, functools, string, re, random, operator, copy
from collections import *
from heapq import *
from math import *
from bisect import *
from itertools import *
from functools import *
try:
    from sortedcontainers import SortedList, SortedDict, SortedSet
except Exception:
    pass
inf = float("inf")

class ListNode:
    def __init__(self, val=0, next=None):
        self.val = val
        self.next = next

class TreeNode:
    def __init__(self, val=0, left=None, right=None):
        self.val = val
        self.left = left
        self.right = right
"""

BUILTINS_RESTORED_AFTER_PRELUDE = ("pow", "abs", "sum", "min", "max", "round")
DEFAULT_PER_TEST_TIMEOUT_SECONDS = 5
MAX_LINKED_LIST_NODES_READ = 100000
FLOAT_TOLERANCE = 1e-5

prelude_node_classes = {}
alarm_fired = False


class _Timeout(BaseException):
    pass


def raise_timeout(signal_number, frame):
    global alarm_fired
    alarm_fired = True
    raise _Timeout()


def linked_list_of(values):
    ListNode = prelude_node_classes["ListNode"]
    before_head = ListNode()
    tail = before_head
    for value in values:
        tail.next = ListNode(value)
        tail = tail.next
    return before_head.next


def values_of_linked_list(node):
    values = []
    while node is not None and len(values) < MAX_LINKED_LIST_NODES_READ:
        values.append(node.val)
        node = node.next
    return values


def tree_of(level_order_values):
    TreeNode = prelude_node_classes["TreeNode"]
    if not level_order_values or level_order_values[0] is None:
        return None
    root = TreeNode(level_order_values[0])
    parents = collections.deque([root])
    position = 1
    while position < len(level_order_values) and parents:
        parent = parents.popleft()
        for side in ("left", "right"):
            if (
                position < len(level_order_values)
                and level_order_values[position] is not None
            ):
                child = TreeNode(level_order_values[position])
                setattr(parent, side, child)
                parents.append(child)
            position += 1
    return root


def level_order_values_of_tree(root):
    if root is None:
        return []
    values = []
    nodes = collections.deque([root])
    while nodes:
        node = nodes.popleft()
        if node is None:
            values.append(None)
        else:
            values.append(node.val)
            nodes.append(node.left)
            nodes.append(node.right)
    while values and values[-1] is None:
        values.pop()
    return values


def argument_of_json_value(value, parameter_type):
    parameter_type = parameter_type or ""
    if (
        "List[Optional[ListNode]]" in parameter_type
        or "List[ListNode]" in parameter_type
    ):
        return [linked_list_of(values) for values in value]
    if "ListNode" in parameter_type:
        return linked_list_of(value)
    if "TreeNode" in parameter_type and not parameter_type.startswith("List"):
        return tree_of(value)
    return value


def json_value_of_answer(answer):
    if answer is None:
        return None
    if hasattr(answer, "val") and hasattr(answer, "next"):
        return values_of_linked_list(answer)
    if hasattr(answer, "val") and hasattr(answer, "left") and hasattr(answer, "right"):
        return level_order_values_of_tree(answer)
    if isinstance(answer, (list, tuple)):
        return [json_value_of_answer(item) for item in answer]
    if isinstance(answer, (set, frozenset)):
        return sorted((json_value_of_answer(item) for item in answer), key=repr)
    if isinstance(answer, dict):
        return {key: json_value_of_answer(value) for key, value in answer.items()}
    return answer


def tuples_as_lists(value):
    if isinstance(value, tuple):
        value = list(value)
    if isinstance(value, list):
        return [tuples_as_lists(item) for item in value]
    return value


def same_items_in_any_order(got_items, expected_items, floats_allowed):
    unmatched_got_items = list(got_items)
    for expected_item in expected_items:
        for position, got_item in enumerate(unmatched_got_items):
            if answers_match(got_item, expected_item, False, floats_allowed):
                del unmatched_got_items[position]
                break
        else:
            return False
    return True


def answers_match(got, expected, any_order=False, floats_allowed=False):
    got, expected = tuples_as_lists(got), tuples_as_lists(expected)
    if isinstance(expected, bool) or isinstance(got, bool):
        return type(got) is bool and type(expected) is bool and got == expected
    if isinstance(expected, (int, float)) and isinstance(got, (int, float)):
        if isinstance(expected, float) or floats_allowed:
            return math.isclose(
                got, expected, rel_tol=FLOAT_TOLERANCE, abs_tol=FLOAT_TOLERANCE
            )
        return isinstance(got, int) and got == expected
    if isinstance(expected, list) and isinstance(got, list):
        if len(expected) != len(got):
            return False
        if all(
            answers_match(got_item, expected_item, False, floats_allowed)
            for got_item, expected_item in zip(got, expected)
        ):
            return True
        return any_order and same_items_in_any_order(got, expected, floats_allowed)
    return got == expected


def answer_of_function_test(namespace, spec, test):
    solution_class = namespace.get("Solution")
    if solution_class is None:
        raise NameError("class Solution not defined")
    method = getattr(solution_class(), spec["method"], None)
    if method is None:
        raise AttributeError(f"Solution has no method {spec['method']!r}")
    arguments = [
        argument_of_json_value(test["args"][name], spec["param_types"].get(name))
        for name in spec["param_names"]
    ]
    answer = method(*arguments)
    if spec.get("inplace"):
        answer = arguments[0]
    return_type = spec.get("return_type") or ""
    returns_one_node = (
        "ListNode" in return_type or "TreeNode" in return_type
    ) and not return_type.startswith("List")
    if answer is None and returns_one_node:
        return []
    return json_value_of_answer(answer)


def answers_of_design_test(namespace, spec, test):
    operations, operation_arguments = test["ops"], test["op_args"]
    designed_class = namespace.get(operations[0])
    if designed_class is None:
        raise NameError(f"class {operations[0]} not defined")
    instance = designed_class(*operation_arguments[0])
    answers = [None]
    for operation, arguments in zip(operations[1:], operation_arguments[1:]):
        answers.append(json_value_of_answer(getattr(instance, operation)(*arguments)))
    return answers


def is_expected_answer(spec, test, got):
    expected = test["expected"]
    if spec["kind"] == "design":
        return len(got) == len(expected) and all(
            (position == 0 and expected_answer is None)
            or answers_match(got_answer, expected_answer)
            for position, (got_answer, expected_answer) in enumerate(zip(got, expected))
        )
    return answers_match(
        got,
        expected,
        spec.get("any_order", False),
        "float" in (spec.get("return_type") or ""),
    )


def outcome_of_test(namespace, spec, test, per_test_timeout):
    global alarm_fired
    answer_of_test = (
        answers_of_design_test if spec["kind"] == "design" else answer_of_function_test
    )
    outcome = {"ok": False, "error": None}
    alarm_fired = False
    try:
        signal.alarm(per_test_timeout)
        got = answer_of_test(namespace, spec, test)
        signal.alarm(0)
        is_expected = is_expected_answer(spec, test, got)
        outcome["ok"] = bool(is_expected) and not alarm_fired
        if alarm_fired:
            outcome["error"] = "timeout"
        elif not is_expected:
            outcome["error"] = "wrong_answer"
            outcome["got"] = repr(got)[:200]
    except _Timeout:
        outcome["error"] = "timeout"
    except RecursionError as error:
        outcome["error"] = f"runtime_error: RecursionError: {str(error)[:100]}"
    except BaseException as error:
        signal.alarm(0)
        if alarm_fired:
            outcome["error"] = "timeout"
            return outcome
        outcome["error"] = f"runtime_error: {type(error).__name__}: {str(error)[:200]}"
        frames = traceback.extract_tb(error.__traceback__)
        if frames:
            outcome["where"] = f"{frames[-1].filename}:{frames[-1].lineno}"
    return outcome


def status_of_outcomes(outcomes):
    if all(outcome["ok"] for outcome in outcomes):
        return "pass"
    errors = [outcome["error"] or "" for outcome in outcomes]
    if any(error.startswith("runtime_error") for error in errors):
        return "runtime_error"
    if any(error.startswith("timeout") for error in errors):
        return "timeout"
    return "wrong_answer"


def namespace_and_compiled_candidate(candidate_code):
    namespace = {"__name__": "__candidate__"}
    exec(compile(PRELUDE, "<prelude>", "exec"), namespace)
    for name in BUILTINS_RESTORED_AFTER_PRELUDE:
        namespace[name] = getattr(builtins, name)
    prelude_node_classes["ListNode"] = namespace["ListNode"]
    prelude_node_classes["TreeNode"] = namespace["TreeNode"]
    return namespace, compile(candidate_code, "<candidate>", "exec")


def results_of_spec(spec):
    per_test_timeout = int(
        spec.get("per_test_timeout", DEFAULT_PER_TEST_TIMEOUT_SECONDS)
    )
    try:
        namespace, compiled_candidate = namespace_and_compiled_candidate(spec["code"])
    except Exception as error:
        message = getattr(error, "msg", str(error))[:200]
        line_number = getattr(error, "lineno", "?")
        return {
            "status": "syntax_error",
            "tests": [],
            "error": f"{type(error).__name__}: {message} (line {line_number})",
        }
    signal.signal(signal.SIGALRM, raise_timeout)
    try:
        signal.alarm(per_test_timeout)
        exec(compiled_candidate, namespace)
        signal.alarm(0)
        if alarm_fired:
            raise _Timeout()
    except BaseException as error:
        signal.alarm(0)
        return {
            "status": "timeout" if isinstance(error, _Timeout) else "runtime_error",
            "tests": [],
            "error": f"{type(error).__name__}: {str(error)[:300]}",
        }
    outcomes = [
        outcome_of_test(namespace, spec, test, per_test_timeout)
        for test in spec["tests"]
    ]
    return {"status": status_of_outcomes(outcomes), "tests": outcomes, "error": None}


def main():
    spec_path, result_path = sys.argv[1], sys.argv[2]
    with open(spec_path) as spec_file:
        results = results_of_spec(json.load(spec_file))
    with open(result_path, "w") as result_file:
        json.dump(results, result_file)


if __name__ == "__main__":
    sys.setrecursionlimit(100000)
    main()
