import hashlib
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


@dataclass(frozen=True)
class Example:
    id: str
    problem_id: str
    problem: str
    buggy_code: str
    tests: str
    split: str = ""
    reference_solution: str | None = None

    def public_input(self):
        # Model adapters never receive tests or reference solutions.
        return {"problem": self.problem, "buggy_code": self.buggy_code}


def load_dataset(path, seed=17):
    rows = [Example(**json.loads(line)) for line in Path(path).read_text().splitlines() if line.strip()]
    if not rows:
        raise ValueError("Dataset is empty")
    seen, splits, contents = set(), {}, {}
    for row in rows:
        if any(not isinstance(getattr(row, key), str) or not getattr(row, key).strip()
               for key in ("id", "problem_id", "problem", "buggy_code", "tests")):
            raise ValueError("Required fields must be nonempty strings")
        if row.id in seen:
            raise ValueError(f"Duplicate example ID: {row.id}")
        seen.add(row.id)
        if row.split not in ("", "train", "validation", "test"):
            raise ValueError(f"Unknown split: {row.split}")
    if all(not row.split for row in rows):
        ids = sorted({row.problem_id for row in rows})
        if len(ids) < 3:
            raise ValueError("Custom splitting needs at least three problems")
        random.Random(seed).shuffle(ids)
        nval = max(1, len(ids) // 10)
        ntest = max(1, len(ids) // 10)
        mapping = {p: "validation" if i < nval else "test" if i < nval + ntest else "train"
                   for i, p in enumerate(ids)}
        rows = [Example(**{**asdict(row), "split": mapping[row.problem_id]}) for row in rows]
    if any(not row.split for row in rows):
        raise ValueError("Do not mix official and missing splits")
    for row in rows:
        normalized_problem = " ".join(row.problem.split())
        for key, table in ((row.problem_id, splits), (normalized_problem, contents)):
            if key in table and table[key] != row.split:
                raise ValueError("Problem leakage across splits")
            table[key] = row.split
    if {row.split for row in rows} != {"train", "validation", "test"}:
        raise ValueError("Dataset must contain train, validation, and test examples")
    return rows
