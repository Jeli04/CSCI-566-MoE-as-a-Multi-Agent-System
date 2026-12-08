import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class HandoffEvidenceTests(unittest.TestCase):
    def test_recorded_evidence_matches_original_checksums(self):
        root = ROOT / 'examples/recorded-run'
        for name, expected in json.loads((root / 'source-checksums.json').read_text()).items():
            self.assertEqual(hashlib.sha256((root / name).read_bytes()).hexdigest(), expected, name)

    def test_verification_pending_fixture_has_no_external_dependency(self):
        spec = importlib.util.spec_from_file_location('verify_demo', ROOT / 'scripts/verify_demo.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as folder:
            destination = Path(folder) / 'pending'
            module.write_pending_fixture(destination)
            record = json.loads((destination / 'record.json').read_text())
            self.assertEqual(record['kind'], 'integration_test')
            self.assertEqual(record['roles'], {})
            self.assertIn('No model was loaded', (destination / 'report.tex').read_text())
