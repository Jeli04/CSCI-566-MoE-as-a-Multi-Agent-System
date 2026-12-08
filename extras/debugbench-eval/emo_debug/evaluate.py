import collections
import json
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from . import debugbench
from .run_files import (
    CONFIG_FILE,
    GENERATIONS_FILE,
    REPORT_FILE,
    RESULTS_FILE,
    SUMMARY_FILE,
    TEST_SCORES_FILE,
    TESTS_FILE,
    append_record,
    drop_partial_last_line,
    key_of,
    read_json,
    read_jsonl,
)

FINISHES_WITHOUT_CODE = ("too_long", "oom")
TESTER_AFTER_FIX_MODES = ("reviewer_fixer_tester", "oracle_review_fixer_tester")
PASS_AT_K_REPORTED = (1, 5, 10)
BREAKDOWN_FIELDS = ("category", "subtype", "level")
WRITTEN_TEST_SCORES = ("written", "valid", "wrong_expected", "bad_input", "catching")
WRITTEN_TEST_COUNTS = (
    "blocks",
    "unparsed",
    "copied",
    "repeated",
    "over_cap",
) + WRITTEN_TEST_SCORES


def lines_without_trailing_spaces_or_blanks(code):
    lines = [line.rstrip() for line in (code or "").strip("\n").split("\n")]
    return "\n".join(line for line in lines if line)


def error_text(error):
    return f"{type(error).__name__}: {str(error)[:250]}"


def percent(count, total):
    return round(100 * count / max(1, total), 2)


def dataset_name(tasks_by_id):
    for task in tasks_by_id.values():
        if task.get("dataset"):
            return task["dataset"]
    return "?"


def result_of_generation(generation, task):
    result = {
        "task_id": generation["task_id"],
        "sample": generation["sample"],
        "finish": generation.get("finish"),
        "unchanged": lines_without_trailing_spaces_or_blanks(generation["code"])
        == lines_without_trailing_spaces_or_blanks(task["buggy_code"]),
    }
    if generation.get("finish") in FINISHES_WITHOUT_CODE:
        return dict(result, status=generation["finish"], passed=False)
    if not (generation.get("code") or "").strip():
        return dict(result, status="empty", passed=False)
    run = debugbench.evaluate_candidate(task, generation["code"])
    outcomes = run.get("tests", [])
    return dict(
        result,
        status=run["status"],
        passed=run["status"] == "pass",
        tests_passed=sum(outcome.get("ok", False) for outcome in outcomes),
        tests_total=len(outcomes),
        error=(run.get("error") or "")[:300],
    )


def evaluate_run(run_dir, tasks_by_id, workers=8):
    results_path = os.path.join(run_dir, RESULTS_FILE)
    drop_partial_last_line(results_path)
    scored = {key_of(result) for result in read_jsonl(results_path)}
    to_score = [
        generation
        for generation in read_jsonl(os.path.join(run_dir, GENERATIONS_FILE))
        if key_of(generation) not in scored
    ]
    dataset = dataset_name(tasks_by_id)
    print(
        f"[eval] {dataset}: {len(to_score)} generations to score "
        f"({len(scored)} already scored)",
        flush=True,
    )

    def result_or_harness_error(generation):
        try:
            return result_of_generation(generation, tasks_by_id[generation["task_id"]])
        except Exception as error:
            return {
                "task_id": generation["task_id"],
                "sample": generation["sample"],
                "finish": generation.get("finish"),
                "unchanged": False,
                "status": "harness_error",
                "passed": False,
                "error": error_text(error),
            }

    finished = 0
    passed = 0
    started_at = time.time()
    with open(results_path, "a") as results_file, ThreadPoolExecutor(
        max_workers=max(1, workers)
    ) as executor:
        futures = [
            executor.submit(result_or_harness_error, generation)
            for generation in to_score
        ]
        for future in as_completed(futures):
            result = future.result()
            append_record(results_file, result)
            finished += 1
            passed += bool(result.get("passed"))
            elapsed = time.time() - started_at
            results_per_second = finished / max(elapsed, 1e-6)
            remaining = (len(to_score) - finished) / max(results_per_second, 1e-6)
            tests = ""
            if result.get("tests_total"):
                tests = (
                    f"  tests={result.get('tests_passed', 0)}/{result['tests_total']}"
                )
            print(
                f"[eval] {dataset} {finished}/{len(to_score)}  "
                f"pass={passed} ({100.0 * passed / finished:.1f}%)  "
                f"{result['task_id']}  {result['status']}{tests}  "
                f"elapsed={elapsed:.0f}s  eta={remaining:.0f}s",
                flush=True,
            )
    if to_score:
        print(
            f"[eval] {dataset} done  {finished}/{len(to_score)}  "
            f"pass={passed} ({100.0 * passed / max(1, finished):.1f}%)  "
            f"{time.time() - started_at:.0f}s",
            flush=True,
        )
    score_tester(run_dir, tasks_by_id, workers)


def score_tester(run_dir, tasks_by_id, workers=8):
    written_test_sets = read_jsonl(os.path.join(run_dir, TESTS_FILE))
    if not written_test_sets:
        return
    scores_path = os.path.join(run_dir, TEST_SCORES_FILE)
    drop_partial_last_line(scores_path)
    judged = {key_of(scores) for scores in read_jsonl(scores_path)}
    to_judge = [
        test_set for test_set in written_test_sets if key_of(test_set) not in judged
    ]
    print(
        f"[eval] tester: {len(to_judge)} test sets to judge "
        f"({len(judged)} already judged)",
        flush=True,
    )

    fixed_code_by_key = {}
    config = read_json(os.path.join(run_dir, CONFIG_FILE))
    if config.get("mode") in TESTER_AFTER_FIX_MODES:
        fixed_code_by_key = {
            key_of(generation): generation.get("code") or ""
            for generation in read_jsonl(os.path.join(run_dir, GENERATIONS_FILE))
        }

    def scores_of(test_set):
        scores = {"task_id": test_set["task_id"], "sample": test_set["sample"]}
        try:
            scores.update(
                debugbench.score_written_tests(
                    tasks_by_id[test_set["task_id"]],
                    test_set["tests"],
                    fixed_code=fixed_code_by_key.get(key_of(test_set)),
                )
            )
        except Exception as error:
            scores.update(
                written=len(test_set["tests"]),
                valid=0,
                wrong_expected=0,
                bad_input=0,
                catching=0,
                error=error_text(error),
            )
        return scores

    with open(scores_path, "a") as scores_file, ThreadPoolExecutor(
        max_workers=max(1, workers)
    ) as executor:
        for scores in executor.map(scores_of, to_judge):
            append_record(scores_file, scores)


def tester_summary(run_dir, tasks_by_id):
    written_test_sets = read_jsonl(os.path.join(run_dir, TESTS_FILE))
    if not written_test_sets:
        return None
    scores_by_key = {
        key_of(scores): scores
        for scores in read_jsonl(os.path.join(run_dir, TEST_SCORES_FILE))
    }
    fix_passed = {
        key_of(result): result["passed"]
        for result in read_jsonl(os.path.join(run_dir, RESULTS_FILE))
    }
    tests = collections.Counter()
    prompts = collections.Counter()
    after_fix = collections.Counter()
    for test_set in written_test_sets:
        scores = scores_by_key.get(key_of(test_set), {})
        tests.update(test_set.get("counts") or {})
        for name in WRITTEN_TEST_SCORES:
            tests[name] += scores.get(name, 0)
        validation = tasks_by_id[test_set["task_id"]]["validation"]
        buggy_code_compiles = validation.get("buggy_status") != "syntax_error"
        has_catching_test = scores.get("catching", 0) > 0
        prompts["all"] += 1
        prompts["with_new_test"] += bool(test_set["tests"])
        prompts["with_valid_test"] += scores.get("valid", 0) > 0
        prompts["with_catching_test"] += has_catching_test
        prompts["runs_all"] += buggy_code_compiles
        prompts["runs_with_catching_test"] += buggy_code_compiles and has_catching_test
        if "fix_failing" in scores:
            flags_fix = scores["fix_failing"] > 0
            if fix_passed.get(key_of(test_set)):
                after_fix["fix_passed"] += 1
                after_fix["fix_passed_but_flagged"] += flags_fix
            else:
                after_fix["fix_wrong"] += 1
                after_fix["fix_wrong_and_flagged"] += flags_fix
    summary = {
        "tests": {name: tests.get(name, 0) for name in WRITTEN_TEST_COUNTS},
        "prompts": dict(prompts),
    }
    if after_fix:
        summary["after_fix"] = {
            name: after_fix.get(name, 0)
            for name in (
                "fix_wrong",
                "fix_wrong_and_flagged",
                "fix_passed",
                "fix_passed_but_flagged",
            )
        }
    return summary


def pass_at_k(samples, passed_samples, k):
    if samples - passed_samples < k:
        return 1.0
    return 1.0 - math.prod(
        (samples - passed_samples - drawn) / (samples - drawn) for drawn in range(k)
    )


def summarize(run_dir, tasks_by_id):
    generations = {
        key_of(generation): generation
        for generation in read_jsonl(os.path.join(run_dir, GENERATIONS_FILE))
    }
    results_by_task = collections.defaultdict(list)
    for result in read_jsonl(os.path.join(run_dir, RESULTS_FILE)):
        results_by_task[result["task_id"]].append(result)
    samples_per_task = min(map(len, results_by_task.values()), default=0)
    ks = [k for k in PASS_AT_K_REPORTED if k <= samples_per_task]

    def pass_rates(task_ids):
        rates = {"tasks": len(task_ids)}
        for k in ks:
            pass_at_k_of_each_task = [
                pass_at_k(
                    len(results_by_task[task_id]),
                    sum(result["passed"] for result in results_by_task[task_id]),
                    k,
                )
                for task_id in task_ids
            ]
            rates[f"pass@{k}"] = percent(
                sum(pass_at_k_of_each_task), len(pass_at_k_of_each_task)
            )
        return rates

    task_ids = sorted(results_by_task)
    results = [result for task_id in task_ids for result in results_by_task[task_id]]
    summary = {
        "run": os.path.basename(run_dir),
        "config": read_json(os.path.join(run_dir, CONFIG_FILE)),
        "samples_per_task": samples_per_task,
        "overall": pass_rates(task_ids),
        "status_counts": dict(
            collections.Counter(result["status"] for result in results).most_common()
        ),
        "unchanged_rate": percent(
            sum(result["unchanged"] for result in results), len(results)
        ),
        "hit_length_limit_rate": percent(
            sum(result.get("finish") == "length" for result in results), len(results)
        ),
    }
    reviews = [
        generations[key_of(result)].get("review")
        for result in results
        if key_of(result) in generations
    ]
    reviews = [review for review in reviews if review is not None]
    if reviews:
        summary["review_mean_chars"] = round(sum(map(len, reviews)) / len(reviews), 1)
        summary["review_empty_rate"] = round(
            100 * sum(not review.strip() for review in reviews) / len(reviews), 2
        )
    tester = tester_summary(run_dir, tasks_by_id)
    if tester:
        summary["tester"] = tester
    summary["breakdowns"] = {}
    for field in BREAKDOWN_FIELDS:
        task_ids_by_value = collections.defaultdict(list)
        for task_id in task_ids:
            task_ids_by_value[tasks_by_id[task_id].get(field) or "?"].append(task_id)
        summary["breakdowns"][field] = {
            value: pass_rates(task_ids_with_value)
            for value, task_ids_with_value in sorted(task_ids_by_value.items())
        }
    with open(os.path.join(run_dir, SUMMARY_FILE), "w") as summary_file:
        json.dump(summary, summary_file, indent=2)
    with open(os.path.join(run_dir, REPORT_FILE), "w") as report_file:
        report_file.write(render_markdown(summary))
    return summary


def table_row(cells):
    return "| " + " | ".join(str(cell) for cell in cells) + " |"


def table_lines(header, rows):
    return [table_row(header), "|" + "---|" * len(header)] + [
        table_row(row) for row in rows
    ]


def tester_section_lines(tester):
    tests, prompts = tester["tests"], tester["prompts"]
    return (
        [
            "## Tester",
            "",
            "Judged with the reference solution after the run. "
            + (
                "The Tester ran after the Fixer; the Fixer saw no new tests."
                if tester.get("after_fix")
                else "The Fixer saw every new test, right or wrong."
            ),
            "",
        ]
        + table_lines(
            ("test blocks written", "count"),
            [
                ("all", tests["blocks"]),
                ("copy of an example shown in the prompt", tests["copied"]),
                ("not parseable as a test", tests["unparsed"]),
                (
                    "repeat of an earlier block, or past the 3-test cap",
                    tests["repeated"] + tests["over_cap"],
                ),
                (
                    "**new tests kept**"
                    if tester.get("after_fix")
                    else "**new tests given to the Fixer**",
                    f"**{tests['written']}**",
                ),
                ("... expected output correct", tests["valid"]),
                ("... expected output wrong", tests["wrong_expected"]),
                ("... reference crashes on the input", tests["bad_input"]),
                ("... correct and the buggy code fails it", tests["catching"]),
            ],
        )
        + [""]
        + table_lines(
            ("Tester prompts", "count"),
            [
                ("all", prompts["all"]),
                ("with at least one new test", prompts["with_new_test"]),
                ("with at least one correct new test", prompts["with_valid_test"]),
                (
                    "with a correct new test the buggy code fails",
                    prompts["with_catching_test"],
                ),
                (
                    f"same, among the {prompts['runs_all']} whose buggy code compiles",
                    prompts["runs_with_catching_test"],
                ),
            ],
        )
        + [""]
        + after_fix_lines(tester.get("after_fix"))
    )


def after_fix_lines(after_fix):
    if not after_fix:
        return []
    return (
        [
            "The Tester wrote its tests after the Fixer, for the fixed code. "
            "A fix is *flagged* when it fails one of the Tester's correct tests.",
            "",
        ]
        + table_lines(
            ("fixes", "count"),
            [
                ("wrong (fail the local tests)", after_fix["fix_wrong"]),
                ("... flagged by the Tester", after_fix["fix_wrong_and_flagged"]),
                ("right (pass the local tests)", after_fix["fix_passed"]),
                ("... flagged by the Tester", after_fix["fix_passed_but_flagged"]),
            ],
        )
        + [""]
    )


def render_markdown(summary):
    config = summary["config"]
    metrics = [
        (name, f"{rate:.2f}%")
        for name, rate in summary["overall"].items()
        if name.startswith("pass@")
    ] + [
        ("output identical to buggy code", f"{summary['unchanged_rate']:.2f}%"),
        ("hit max_new_tokens", f"{summary['hit_length_limit_rate']:.2f}%"),
    ]
    if "review_mean_chars" in summary:
        metrics.append(
            ("mean review length (chars)", f"{summary['review_mean_chars']:.0f}")
        )
    outcome_counts = ", ".join(
        f"{status} {count}" for status, count in summary["status_counts"].items()
    )
    lines = [
        f"# {summary['run']}",
        "",
        f"- dataset: **{config['dataset']}**, split: **{config['split']}**, "
        f"mode: **{config['mode']}**",
        f"- model: `{config.get('model')}` ({config['backend']}), "
        f"samples/task: {summary['samples_per_task']}, "
        f"temperature: {config.get('temperature')}",
        f"- tasks scored: {summary['overall']['tasks']} (evaluable tasks only)",
        "",
    ]
    lines += table_lines(("metric", "value"), metrics)
    lines += ["", f"**Outcome counts:** {outcome_counts}", ""]
    if "tester" in summary:
        lines += tester_section_lines(summary["tester"])
    for field, pass_rates_by_value in summary["breakdowns"].items():
        lines += [f"## By {field}", ""]
        lines += table_lines(
            (field, "tasks", "pass@1"),
            [
                (value, rates["tasks"], f"{rates.get('pass@1', float('nan')):.2f}%")
                for value, rates in pass_rates_by_value.items()
            ],
        )
        lines.append("")
    return "\n".join(lines) + "\n"


def model_shown_in_comparison(config):
    if config["backend"] == "hf":
        return config.get("model")
    return "baseline: " + config["backend"]


def compare(run_dirs, comparison_path):
    rows = []
    for run_dir in run_dirs:
        summary_path = os.path.join(run_dir, SUMMARY_FILE)
        if not os.path.exists(summary_path):
            continue
        summary = read_json(summary_path)
        config = summary["config"]
        rows.append(
            (
                summary["run"],
                config["dataset"],
                config["mode"],
                model_shown_in_comparison(config),
                summary["overall"]["tasks"],
                f"{summary['overall'].get('pass@1', float('nan')):.2f}%",
                f"{summary['unchanged_rate']:.2f}%",
            )
        )
    header_lines = table_lines(
        ("run", "dataset", "mode", "model", "tasks", "pass@1", "unchanged"), []
    )
    comparison = "\n".join(header_lines) + "\n" + "\n".join(map(table_row, rows)) + "\n"
    with open(comparison_path, "w") as comparison_file:
        comparison_file.write(comparison)
    return comparison
