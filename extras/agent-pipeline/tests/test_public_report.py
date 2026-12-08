import tempfile
import unittest
from pathlib import Path

from emo_pipeline.demo.report import outcome, render


class PublicBaselineReportTests(unittest.TestCase):
    def test_invalid_test_inputs_are_excluded_from_execution_denominator(self):
        record = {'evaluation': {'generated_cases': [
            {'prediction_check': {'status': 'invalid_test_input'}, 'candidate': {'status': 'invalid_test_input'}},
            {'prediction_check': {'status': 'failed'}, 'candidate': {'status': 'runtime_error'}}]}}
        text = outcome(record)
        self.assertIn('1 valid inputs and 1 invalid inputs', text)
        self.assertIn('Invalid inputs were excluded from execution', text)

    def test_public_baseline_disclosure_and_planner_truncation(self):
        record = {'kind': 'real_model_demonstration', 'status': 'completed',
                  'config': {'model_source': 'public_baseline', 'checkpoint': 'OLMoE',
                             'loading': {'backend': 'Metal'}},
                  'roles': {role: {'text': 'Recorded text.', 'finish_reason': 'length' if role == 'planner' else 'eos'}
                            for role in ('planner', 'programmer', 'tester')}}
        with tempfile.TemporaryDirectory() as folder:
            render(record, folder)
            text = (Path(folder) / 'report.tex').read_text()
            self.assertIn('Q4\_K\_M quantization', text)
            self.assertIn('This is not the training team', text)
            self.assertIn('Planner reached the fixed output-token limit', text)


if __name__ == '__main__':
    unittest.main()
