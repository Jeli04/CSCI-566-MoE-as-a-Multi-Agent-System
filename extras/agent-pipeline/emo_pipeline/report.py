import math
import random
from collections import defaultdict


def wilson(successes, total):
    if not total:
        return None
    z = 1.96
    p = successes / total
    denominator = 1 + z*z / total
    center = (p + z*z / (2*total)) / denominator
    half = z * math.sqrt(p*(1-p)/total + z*z/(4*total*total)) / denominator
    return [max(0, center-half), min(1, center+half)]


def summarize(rows, research):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["configuration"]].append(row)
    summary = {"research_evidence": research, "configurations": {}, "paired_vs_unrestricted": {}}
    valid_statuses = {"passed", "tests_failed", "syntax_error", "runtime_error", "timeout", "invalid_code", "resource_limit"}
    for name, records in grouped.items():
        valid = [r for r in records if r["evaluation"]["status"] in valid_statuses]
        passed = sum(r["evaluation"]["status"] == "passed" for r in valid)
        summary["configurations"][name] = {
            "examples": len(records), "evaluated": len(valid),
            "infrastructure_failures": sum(r["evaluation"]["status"] == "infrastructure_error" for r in records),
            "pass_rate": passed / len(valid) if valid and research else None,
            "wilson_95": wilson(passed, len(valid)) if research else None,
            "mean_pipeline_seconds": sum(r["pipeline_seconds"] for r in records)/len(records),
            "mean_generated_tokens": sum(sum(g["output_tokens"] for g in r["generations"].values()) for r in records)/len(records),
            "mean_model_calls": sum(len(r["generations"]) for r in records)/len(records),
        }
    baseline = {r["example_id"]: r for r in grouped.get("unrestricted", [])}
    for name, records in grouped.items():
        if name == "unrestricted" or not research:
            continue
        differences = []
        for row in records:
            other = baseline.get(row["example_id"])
            if other and row["evaluation"]["status"] in valid_statuses and other["evaluation"]["status"] in valid_statuses:
                differences.append(int(row["evaluation"]["status"] == "passed") - int(other["evaluation"]["status"] == "passed"))
        if differences:
            rng = random.Random(17)
            boot = sorted(sum(rng.choices(differences, k=len(differences)))/len(differences) for _ in range(2000))
            summary["paired_vs_unrestricted"][name] = {"paired_examples": len(differences),
                "pass_rate_difference": sum(differences)/len(differences), "bootstrap_95": [boot[49], boot[1949]]}
    return summary
