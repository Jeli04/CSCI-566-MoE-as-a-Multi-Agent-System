import json
import os
import shutil
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from emo_pipeline.demo.checker import check_grid
from emo_pipeline.demo.data import prepare
from emo_pipeline.demo.evaluate import DockerRunner, extract_code, parse_tester
from emo_pipeline.demo.report import render, tex
from emo_pipeline.demo.workflow import prompt_for, run
from emo_pipeline.demo.model import Worker
from demo_cases import fixture_output, input_groups
from sample_archive import create_sample_archive

ROOT = Path(__file__).resolve().parents[1]


def save_verification_record(source, name):
    """Optional artifact capture for the explicit verification script only."""
    destination = os.environ.get('DEMO_VERIFICATION_DIR')
    if destination:
        shutil.copytree(source, Path(destination) / name)

# Hand-authored software fixture. NEVER an experimental model output.
FIXTURE_PROGRAM = '''s = input().strip()
v = h = 0
for t in s:
    if t == '0':
        print(1 if v % 2 == 0 else 3, 1)
        v += 1
    else:
        print(4, 3 if h % 2 == 0 else 1)
        h += 1
'''


class DataAndCheckerTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.archive = create_sample_archive(Path(folder.name))

    def test_exhaustive_boundary_and_random_inputs(self):
        groups = input_groups()
        self.assertEqual([len(g) for g in groups.values()], [254, 4, 20])
        self.assertEqual(groups, input_groups())
        for group, inputs in groups.items():
            for i, s in enumerate(inputs):
                with self.subTest(group=group, case=i, length=len(s)):
                    result = check_grid(s, fixture_output(s))
                    self.assertEqual(result['status'], 'passed', result)

    def test_simultaneous_clearing_and_remaining_cell(self):
        # Manually verified board before move 4:
        # ..XX / X... / X... / XX..
        # Move 4 places (1,1)-(1,2): row 1 AND column 1 become full.
        # Both must clear from the same snapshot, leaving only (4,2).
        prefix = '1 3\n2 1\n4 1\n1 1\n'
        self.assertEqual(check_grid('1011', prefix)['status'], 'passed')
        # Reuse cleared column cells then row cells. Either sequential-clearing
        # bug leaves occupied cells and incorrectly rejects this sequence.
        self.assertEqual(check_grid('101101', prefix + '2 1\n1 3\n')['status'], 'passed')
        # Clearing must not erase the unrelated surviving cell (4,2).
        result = check_grid('10110', prefix + '3 2\n')
        self.assertEqual(result['status'], 'failed')
        self.assertEqual(result['detail'], 'Overlap at step 5')

    def test_invalid_output_reasons(self):
        cases = [
            ('00', '1 1\n1 1', 'Overlap at step 2'),
            ('0', '4 1', 'Out of bounds at step 1'),
            ('1', '1 4', 'Out of bounds at step 1'),
            ('0', '0 1', 'Out of bounds at step 1'),
            ('0', '1 5', 'Out of bounds at step 1'),
            ('0', '-1 1', 'Invalid coordinates at step 1'),
            ('0', 'a b', 'Invalid coordinates at step 1'),
            ('0', '1.0 1', 'Invalid coordinates at step 1'),
            ('0', '1 1 2', 'Invalid coordinates at step 1'),
            ('00', '1 1', 'Expected 2 placement lines, got 1'),
            ('0', '1 1\n2 2', 'Expected 1 placement lines, got 2'),
            ('0', '', 'Expected 1 placement lines, got 0'),
        ]
        for stdin, stdout, detail in cases:
            with self.subTest(stdin=stdin, stdout=stdout):
                self.assertEqual(check_grid(stdin, stdout), {'status': 'failed', 'detail': detail})
        for invalid in ('', '2', '0 1', '0' * 1001):
            self.assertEqual(check_grid(invalid, '')['status'], 'invalid_test_input')

    def test_reference_exclusion_and_handoff(self):
        with tempfile.TemporaryDirectory() as d:
            prepare(self.archive, d)
            public = json.loads((Path(d) / 'problem.json').read_text())
            with zipfile.ZipFile(self.archive) as z:
                raw = json.loads(z.read('sample/1103A.json'))
            references = [text for text, label in raw['pieces'] if label in ('planner', 'programmer', 'tester')]
            outputs = {'planner': {'text': 'GENERATED_PLAN_SENTINEL'},
                       'programmer': {'text': 'GENERATED_CODE_SENTINEL'}}
            prompts = {r: prompt_for(r, public, outputs) for r in ('planner', 'programmer', 'tester')}
            for prompt in prompts.values():
                self.assertIn(public['statement'], prompt)
                self.assertIn(public['public_examples'], prompt)
                for ref in references:
                    self.assertNotIn(ref, prompt)
            self.assertIn('GENERATED_PLAN_SENTINEL', prompts['programmer'])
            self.assertNotIn('GENERATED_PLAN_SENTINEL', prompts['tester'])
            self.assertIn('GENERATED_CODE_SENTINEL', prompts['tester'])

    def test_constructive_outputs_and_clearing(self):
        self.assertEqual(check_grid('010', '1 1\n1 2\n1 4')['status'], 'passed')
        self.assertEqual(check_grid('010', '1 4\n4 1\n3 4')['status'], 'passed')
        # Full column clears after two vertical tiles; a later tile reuses it.
        self.assertEqual(check_grid('000', '1 1\n3 1\n1 1')['status'], 'passed')
        self.assertEqual(check_grid('111', '1 1\n1 3\n1 1')['status'], 'passed')
        for stdin, stdout in [('00', '1 1\n1 1'), ('0', '4 1'), ('1', '1 4'),
                              ('0', '1 1\n2 2'), ('1', 'x y'), ('1', '1 1 2')]:
            self.assertEqual(check_grid(stdin, stdout)['status'], 'failed')
        self.assertEqual(check_grid('2', '')['status'], 'invalid_test_input')

    def test_extraction_preserves_invalid_and_incomplete_outputs(self):
        self.assertEqual(extract_code('```python\nprint(1)\n```'), 'print(1)')
        self.assertEqual(extract_code('not python prose'), 'not python prose')
        self.assertIsNone(extract_code('```python\nprint(1)'))
        self.assertIsNone(extract_code('```py\na\n```\n```py\nb\n```'))
        self.assertEqual(parse_tester('not json')['status'], 'invalid_tester_output')
        self.assertEqual(parse_tester('[]')['status'], 'invalid_tester_output')
        self.assertEqual(parse_tester('{"issues": [], "cases": []}')['status'], 'invalid_tester_output')

    def test_report_escapes_generated_latex(self):
        self.assertEqual(tex('a_%{x}'), r'a\_\%\{x\}')
        with tempfile.TemporaryDirectory() as d:
            render({'status': 'blocked', 'roles': {}, 'config': {}}, d)
            text = (Path(d) / 'report.tex').read_text()
            self.assertIn('Pending model execution', text)
            self.assertNotIn('Recorded model outputs', text)

    def test_unconfirmed_model_is_blocked_before_launch(self):
        with tempfile.TemporaryDirectory() as d, patch('subprocess.Popen') as process:
            with self.assertRaisesRegex(ValueError, 'not been confirmed'):
                Worker({'confirmed_by_training_team': False}, d)
            process.assert_not_called()

    def test_partial_generation_is_preserved(self):
        class BrokenWorker(FixtureWorker):
            def generate(self, role, prompt):
                if role == 'programmer':
                    raise TimeoutError('test-only failure')
                return super().generate(role, prompt)

        class UnusedRunner:
            def __init__(self, **kwargs):
                pass
            def preflight(self):
                return {'kind': 'test fixture'}
            def execute(self, *args):
                raise AssertionError('Evaluation must not begin before all roles finish')

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            prepare(self.archive, root / 'data')
            (root / 'config.json').write_text(json.dumps({'confirmed_by_training_team': True, 'evaluation': {}}))
            result = run(root / 'config.json', root / 'data', root / 'run',
                         worker_factory=BrokenWorker, runner_factory=UnusedRunner)
            self.assertEqual(result['status'], 'interrupted')
            self.assertEqual(result['failure_stage'], 'generating_programmer')
            self.assertEqual(list(result['roles']), ['planner'])
            self.assertTrue((root / 'run/planner.output.txt').exists())
            self.assertTrue((root / 'run/programmer.input.txt').exists())
            self.assertFalse((root / 'run/programmer.output.txt').exists())
            self.assertIn('Interrupted: no output returned.', (root / 'run/report.tex').read_text())
            self.assertIn('Not reached: no output recorded.', (root / 'run/report.tex').read_text())
            save_verification_record(root / 'run', 'interrupted-fixture')

    def test_report_distinguishes_partial_and_fixture_records(self):
        record = {'status': 'interrupted', 'kind': 'real_model_demonstration', 'config': {},
                  'roles': {'planner': {'text': 'test-only text', 'finish_reason': 'length'}}}
        with tempfile.TemporaryDirectory() as d:
            render(record, d)
            text = (Path(d) / 'report.tex').read_text()
            self.assertIn('Partial model record', text)
            self.assertIn('Incomplete: output token limit reached', text)
            self.assertIn('Not reached', text)
            self.assertNotIn('Completed model demonstration', text)
            record['kind'] = 'integration_test'
            record['status'] = 'completed'
            render(record, d)
            text = (Path(d) / 'report.tex').read_text()
            self.assertIn('Software test fixture - not model evidence', text)
            self.assertIn('No model was loaded', text)
            self.assertNotIn('Recorded model outputs', text)
            for label in ('Original problem + public examples', 'Isolated evaluator',
                          'Supplied evaluation inputs', 'Prediction checker'):
                self.assertIn(label, text)


class FixtureWorker:
    identity = {'kind': 'integration_test', 'checkpoint': 'software-fixture-only'}
    def __init__(self, config, root):
        self.calls = []
    def generate(self, role, prompt):
        self.calls.append(role)
        outputs = {'planner': 'Hand-authored fixture plan.', 'programmer': FIXTURE_PROGRAM,
                   'tester': json.dumps({'issues': [], 'cases': [{'input': '0\n',
                             'expected_output': '4 1\n', 'reason': 'Deliberately invalid prediction'}]})}
        return {'text': outputs[role], 'rendered_prompt': prompt, 'input_tokens': 0,
                'output_tokens': 0, 'seconds': 0, 'finish_reason': 'fixture'}
    def close(self):
        pass


@unittest.skipUnless(os.environ.get('DEMO_DOCKER_TESTS') == '1', 'Set DEMO_DOCKER_TESTS=1 for container tests')
class ContainerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fixture_folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.fixture_folder.cleanup)
        cls.archive = create_sample_archive(Path(cls.fixture_folder.name))
        cls.runner = DockerRunner(timeout=1)
        cls.runner.preflight()

    def test_execution_failure_categories(self):
        for code, expected in [(FIXTURE_PROGRAM, 'passed'), ('print(', 'syntax_error'),
            ('raise RuntimeError("fixture")', 'runtime_error'), ('import time; time.sleep(10)', 'timeout'),
            ('print("4 1")', 'failed'), (None, 'no_valid_program')]:
            with self.subTest(expected=expected):
                result = self.runner.execute(code, '0\n')
                self.assertEqual(result['status'], expected)

    def test_maximum_length_inputs_in_containers(self):
        for i, s in enumerate(input_groups()['boundary']):
            with self.subTest(case=i):
                result = self.runner.execute(FIXTURE_PROGRAM, s + '\n')
                self.assertEqual(result['status'], 'passed', result)
                self.assertEqual(len(result['stdout'].splitlines()), 1000)

    def test_network_and_output_limits(self):
        code = 'import socket\ns=socket.socket()\ns.settimeout(.2)\ns.connect(("1.1.1.1",443))\n'
        self.assertEqual(self.runner.execute(code, '0\n')['status'], 'runtime_error')
        result = self.runner.execute('print("x" * 1000000)', '0\n')
        self.assertEqual(result['status'], 'output_limit')

    def test_entire_workflow_fixture_separate_from_research(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            prepare(self.archive, root / 'data')
            config = {'confirmed_by_training_team': True, 'evaluation': {'timeout': 2}}
            (root / 'config.json').write_text(json.dumps(config))
            result = run(root / 'config.json', root / 'data', root / 'run', worker_factory=FixtureWorker)
            self.assertEqual(result['status'], 'completed', result.get('error'))
            self.assertTrue(result['model_unloaded_before_evaluation'])
            self.assertEqual(result['kind'], 'integration_test')
            self.assertEqual(list(result['roles']), ['planner', 'programmer', 'tester'])
            for c in result['evaluation']['supplied_cases']:
                self.assertEqual(c['candidate']['status'], 'passed')
            case = result['evaluation']['generated_cases'][0]
            self.assertEqual(case['prediction_check']['status'], 'failed')
            self.assertEqual(case['candidate']['status'], 'passed')
            self.assertFalse(case['expected_output_is_ground_truth'])
            self.assertIn('not model evidence', (root / 'run/report.tex').read_text())
            save_verification_record(root / 'run', 'completed-fixture')
            with self.assertRaises(FileExistsError):
                run(root / 'config.json', root / 'data', root / 'run')


if __name__ == '__main__':
    unittest.main()
