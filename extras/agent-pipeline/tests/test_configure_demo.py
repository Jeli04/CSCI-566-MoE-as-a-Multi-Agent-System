import copy
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('configure_demo', ROOT / 'scripts/configure_demo.py')
helper = importlib.util.module_from_spec(spec)
spec.loader.exec_module(helper)


class PortableConfigurationTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory(prefix='pipeline paths ')
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.model, self.server, self.chat = [self.root / p for p in ('model.gguf', 'llama-server', 'chat.jinja')]
        self.model.write_bytes(b'labelled software fixture, not weights')
        self.server.write_text('not executed by this test')
        self.server.chmod(0o700)
        self.chat.write_text('labelled software template fixture')
        self.baseline = json.loads((ROOT / 'configs/demo.olmoe-q4.template.json').read_text())
        self.baseline['loading']['model_sha256'] = helper.sha256(self.model)
        self.baseline['formatting']['template_sha256'] = helper.sha256(self.chat)

    def configure(self, backend='Metal', version='version b12211 (7d7f02875)'):
        with patch.object(helper.subprocess, 'run', return_value=subprocess.CompletedProcess([], 0, version, '')):
            return helper.make_config(self.baseline, self.model, self.server, self.chat, backend)

    def test_paths_interpreter_and_baseline_preserved(self):
        before = copy.deepcopy(self.baseline)
        result = self.configure()
        self.assertEqual(self.baseline, before)
        self.assertEqual(result['generation'], before['generation'])
        self.assertEqual(result['checkpoint_revision'], before['checkpoint_revision'])
        self.assertEqual(result['loading']['model_sha256'], before['loading']['model_sha256'])
        self.assertEqual(result['max_context_tokens'], 2048)
        self.assertEqual(result['worker_command'][0], sys.executable)
        self.assertEqual(result['loading']['model_file'], str(self.model.resolve()))
        self.assertEqual(result['formatting']['template_file'], str(self.chat.resolve()))
        self.assertEqual(result['loading']['gpu_layers'], 99)

    def test_cpu_is_explicit_and_retains_checkpoint(self):
        result = self.configure('CPU')
        self.assertEqual(result['loading']['gpu_layers'], 0)
        self.assertEqual(result['loading']['backend'], 'CPU')
        self.assertEqual(result['checkpoint'], self.baseline['checkpoint'])

    def test_rejects_wrong_weights_template_runtime_and_missing_files(self):
        original = self.model.read_bytes()
        self.model.write_bytes(b'wrong model')
        with self.assertRaisesRegex(ValueError, 'Model SHA'):
            self.configure()
        self.model.write_bytes(original)
        original = self.chat.read_text()
        self.chat.write_text('wrong template')
        with self.assertRaisesRegex(ValueError, 'template SHA'):
            self.configure()
        self.chat.write_text(original)
        with self.assertRaisesRegex(ValueError, 'version'):
            self.configure(version='a different build')
        self.model.unlink()
        with self.assertRaises(FileNotFoundError):
            self.configure()

    def test_existing_config_never_overwritten(self):
        target = self.root / 'existing.json'
        target.write_text('keep this configuration')
        with self.assertRaises(SystemExit) as result:
            helper.main(['--model', str(self.model), '--server', str(self.server), '--out', str(target)])
        self.assertEqual(result.exception.code, 2)
        self.assertEqual(target.read_text(), 'keep this configuration')

    def test_cli_writes_portable_config_without_generation(self):
        target = self.root / 'new.json'
        with patch.object(helper, 'make_config', return_value=self.configure('CPU')) as build:
            helper.main(['--model', str(self.model), '--server', str(self.server),
                         '--template', str(self.chat), '--backend', 'CPU', '--out', str(target)])
            self.assertEqual(build.call_args.args[-1], 'CPU')
        self.assertEqual(json.loads(target.read_text())['worker_command'][0], sys.executable)

    def test_bundled_template_is_the_pinned_artifact(self):
        baseline = json.loads((ROOT / 'configs/demo.olmoe-q4.template.json').read_text())
        self.assertEqual(helper.sha256(ROOT / 'assets/chat-template.jinja'),
                         baseline['formatting']['template_sha256'])
        self.assertNotIn('/Users/', json.dumps(baseline))
