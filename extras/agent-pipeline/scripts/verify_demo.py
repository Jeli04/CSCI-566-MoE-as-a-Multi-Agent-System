"""Save reproducible software verification evidence, never model results.

Run from the project root: python3 scripts/verify_demo.py --out <new-directory>
Docker must already be running. No checkpoint is loaded by this script.
"""
import argparse
import contextlib
import json
import os
import platform
import shutil
import sys
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'tests'))

from demo_cases import input_groups
from emo_pipeline.demo.data import digest, write_json
from emo_pipeline.demo.report import render


def write_pending_fixture(destination):
    """Generate an explicitly labelled layout fixture without private historical files."""
    record = {'schema': 1, 'kind': 'integration_test', 'status': 'pending', 'roles': {},
              'config': {}, 'note': 'Software layout fixture only; no model loaded.'}
    write_json(Path(destination) / 'record.json', record)
    render(record, Path(destination))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', default='deliverables/evaluator-validation')
    args = parser.parse_args()
    destination = Path(args.out).resolve()
    destination.mkdir(parents=True, exist_ok=False)
    os.environ['DEMO_DOCKER_TESTS'] = '1'
    os.environ['DEMO_VERIFICATION_DIR'] = str(destination)
    start = time.perf_counter()
    suite = unittest.defaultTestLoader.discover(str(ROOT / 'tests'))
    with (destination / 'tests.txt').open('w') as stream, contextlib.redirect_stderr(stream):
        result = unittest.TextTestRunner(stream=stream, verbosity=2).run(suite)
    groups = input_groups()
    write_json(destination / 'inputs.json', {
        'kind': 'software_verification_only', 'seed': 17, 'groups': groups,
        'note': 'Hand-written fixtures; not model outputs or a benchmark evaluation'})
    summary = {
        'kind': 'software_verification_only', 'model_loaded': False,
        'tests_run': result.testsRun, 'failures': len(result.failures), 'errors': len(result.errors),
        'skipped': len(result.skipped), 'passed': result.wasSuccessful() and not result.skipped,
        'input_counts': {name: len(inputs) for name, inputs in groups.items()},
        'checker_input_total': sum(map(len, groups.values())),
        'docker_boundary_cases': 4, 'random_seed': 17,
        'seconds': time.perf_counter() - start, 'python': platform.python_version(),
        'source_hashes': {str(p.relative_to(ROOT)): digest(p) for p in [
            ROOT / 'tests/test_demo.py', ROOT / 'tests/demo_cases.py',
            ROOT / 'emo_pipeline/demo/checker.py', ROOT / 'emo_pipeline/demo/evaluate.py',
            ROOT / 'emo_pipeline/demo/report.py', Path(__file__)]},
    }
    if (destination / 'completed-fixture/record.json').exists():
        completed = json.loads((destination / 'completed-fixture/record.json').read_text())
        summary['evaluator'] = completed['evaluator']
    pending = destination / 'pending'
    write_pending_fixture(pending)
    write_json(destination / 'summary.json', summary)
    print(json.dumps(summary, indent=2))
    return 0 if summary['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
