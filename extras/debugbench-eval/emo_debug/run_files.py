import json
import os

CONFIG_FILE = "config.json"
GENERATIONS_FILE = "generations.jsonl"
REVIEWS_FILE = "reviews.jsonl"
TESTS_FILE = "tests.jsonl"
ROUTING_FILE = "routing.jsonl"
RESULTS_FILE = "results.jsonl"
TEST_SCORES_FILE = "test_scores.jsonl"
SUMMARY_FILE = "summary.json"
REPORT_FILE = "report.md"


def read_json(path):
    with open(path) as json_file:
        return json.load(json_file)


def read_jsonl(path):
    if not os.path.exists(path):
        return []
    records = []
    with open(path) as jsonl_file:
        for line in jsonl_file:
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return records


def drop_partial_last_line(path):
    if not os.path.exists(path):
        return
    with open(path, "rb+") as jsonl_file:
        content = jsonl_file.read()
        if content and not content.endswith(b"\n"):
            jsonl_file.seek(content.rfind(b"\n") + 1)
            jsonl_file.truncate()


def append_record(jsonl_file, record):
    jsonl_file.write(json.dumps(record) + "\n")
    jsonl_file.flush()


def key_of(record):
    return record["task_id"], record["sample"]
