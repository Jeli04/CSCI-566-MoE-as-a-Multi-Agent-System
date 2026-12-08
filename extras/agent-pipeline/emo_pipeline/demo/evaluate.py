import ast
import json
import re
import subprocess
import tempfile
import time
import uuid
from pathlib import Path

from .checker import check_grid


def extract_code(text):
    blocks = re.findall(r'^```(?:python|py)?[^\S\n]*\n(.*?)^```[^\S\n]*$', text, re.M | re.S)
    if text.count('```') and (len(blocks) != 1 or text.count('```') != 2):
        return None
    return (blocks[0] if blocks else text).strip() or None


# Runs INSIDE the container. Candidate outputs are regular, size-limited files.
RUNNER = r'''
import json, resource, subprocess, sys, tempfile
limit = float(sys.argv[1])
def limits():
    resource.setrlimit(resource.RLIMIT_FSIZE, (65536, 65536))
    resource.setrlimit(resource.RLIMIT_CPU, (max(1, int(limit)), max(2, int(limit)+1)))
    resource.setrlimit(resource.RLIMIT_NOFILE, (32, 32))
with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
    try:
        p = subprocess.run([sys.executable, '-I', '-B', '/work/candidate.py'],
            input=sys.stdin.buffer.read(8192), stdout=out, stderr=err,
            timeout=limit, preexec_fn=limits)
        status = ('executed' if p.returncode == 0 else
                  'resource_limit' if p.returncode in (-9, -24, -25) else 'runtime_error')
        code = p.returncode
    except subprocess.TimeoutExpired:
        status, code = 'timeout', None
    out.seek(0); err.seek(0)
    stdout, stderr = out.read(65536).decode(errors='replace'), err.read(65536).decode(errors='replace')
    if len(stdout.encode()) >= 65536 or len(stderr.encode()) >= 65536:
        status = 'output_limit'
    print(json.dumps(dict(status=status, exit_code=code, stdout=stdout, stderr=stderr)))
'''


class DockerRunner:
    def __init__(self, image='python:3.11-slim', timeout=3, memory_mb=256):
        if not 0 < timeout <= 60 or not 64 <= memory_mb <= 4096:
            raise ValueError('Invalid evaluation limits')
        self.image, self.timeout, self.memory_mb = image, timeout, memory_mb
        self.identity = None

    def preflight(self):
        subprocess.run(['docker', 'info'], capture_output=True, check=True, timeout=15)
        info = subprocess.run(['docker', 'image', 'inspect', self.image], capture_output=True,
                              text=True, check=True, timeout=15)
        image = json.loads(info.stdout)[0]
        self.identity = {'requested_image': self.image, 'image_id': image['Id'],
                         'repo_digests': image.get('RepoDigests', []),
                         'timeout_seconds': self.timeout, 'memory_mb': self.memory_mb,
                         'network': 'none', 'checker': 'grid-game-v1'}
        return self.identity

    def execute(self, code, stdin):
        if self.identity is None:
            raise RuntimeError('Docker preflight must succeed before execution')
        if code is None:
            return {'status': 'no_valid_program'}
        try:
            ast.parse(code)
        except (SyntaxError, ValueError) as exc:
            return {'status': 'syntax_error', 'detail': str(exc)}
        name = 'emo-demo-' + uuid.uuid4().hex
        start = time.perf_counter()
        with tempfile.TemporaryDirectory(prefix='emo-demo-') as folder:
            root = Path(folder)
            root.chmod(0o755)
            for filename, content in [('candidate.py', code), ('runner.py', RUNNER)]:
                (root / filename).write_text(content)
                (root / filename).chmod(0o644)
            command = ['docker', 'run', '--rm', '--pull=never', '--name', name, '-i',
                '--network=none', '--read-only', '--cap-drop=ALL', '--security-opt=no-new-privileges',
                '--pids-limit=32', f'--memory={self.memory_mb}m', f'--memory-swap={self.memory_mb}m',
                '--cpus=1', '--user=65534:65534', '--ulimit', 'nofile=64:64',
                '--tmpfs', '/tmp:rw,noexec,nosuid,size=16m',
                '--mount', f'type=bind,src={root},dst=/work,readonly',
                self.identity['image_id'], 'python', '-I', '-B', '/work/runner.py', str(self.timeout)]
            try:
                p = subprocess.run(command, input=stdin, text=True, capture_output=True,
                                   timeout=self.timeout + 15)
                if p.returncode != 0:
                    result = {'status': 'resource_limit' if p.returncode == 137 else 'infrastructure_failure',
                              'exit_code': p.returncode, 'detail': p.stderr[:2000]}
                else:
                    try:
                        result = json.loads(p.stdout)
                        if (not isinstance(result, dict) or result.get('status') not in
                            {'executed', 'runtime_error', 'timeout', 'output_limit', 'resource_limit'}
                            or not isinstance(result.get('stdout'), str)
                            or not isinstance(result.get('stderr'), str)):
                            result = {'status': 'infrastructure_failure', 'detail': 'Invalid container result schema'}
                    except json.JSONDecodeError:
                        result = {'status': 'infrastructure_failure', 'detail': 'Missing container result'}
            except subprocess.TimeoutExpired:
                result = {'status': 'infrastructure_failure', 'detail': 'Container watchdog timed out'}
            except OSError as exc:
                result = {'status': 'infrastructure_failure', 'detail': str(exc)}
            finally:
                # Only remove this invocation's container, including any lingering child processes.
                try:
                    cleanup = subprocess.run(['docker', 'rm', '-f', name], capture_output=True, timeout=10)
                    if cleanup.returncode and b'No such container' not in cleanup.stderr:
                        result = {'status': 'infrastructure_failure', 'detail': 'Container cleanup failed'}
                except (OSError, subprocess.TimeoutExpired) as exc:
                    result = {'status': 'infrastructure_failure', 'detail': f'Container cleanup failed: {exc}'}
        result['seconds'] = time.perf_counter() - start
        if result['status'] == 'executed':
            result.update(check_grid(stdin, result['stdout']))
        return result


def parse_tester(text):
    try:
        data = json.loads(text)
        if not isinstance(data, dict) or not isinstance(data.get('issues'), list):
            raise ValueError('Expected issues list')
        if not all(isinstance(issue, str) for issue in data['issues']):
            raise ValueError('Issues must be strings')
        cases = data['cases']
        if not isinstance(cases, list) or not 1 <= len(cases) <= 8:
            raise ValueError('Expected 1..8 cases')
        for c in cases:
            if not isinstance(c, dict) or not all(isinstance(c.get(k), str) for k in ('input', 'expected_output', 'reason')):
                raise ValueError('Each case needs input, expected_output and reason strings')
            if len(c['input']) > 8192 or len(c['expected_output']) > 65536:
                raise ValueError('Test case exceeds size limit')
        return {'status': 'parsed', **data}
    except (ValueError, TypeError, KeyError) as exc:
        return {'status': 'invalid_tester_output', 'detail': str(exc), 'cases': []}


def evaluate(code, test_data, tester_text, runner):
    supplied = []
    for case in test_data['cases']:
        supplied.append({**case, 'supplied_output_check': check_grid(case['input'], case['supplied_output']),
                         'candidate': runner.execute(code, case['input'])})
    tester = parse_tester(tester_text)
    generated = []
    for i, case in enumerate(tester['cases']):
        prediction = check_grid(case['input'], case['expected_output'])
        result = ({'status': 'invalid_test_input'} if prediction['status'] == 'invalid_test_input'
                  else runner.execute(code, case['input']))
        generated.append({'id': f'generated-{i+1}', **case,
                          'expected_output_is_ground_truth': False,
                          'prediction_check': prediction, 'candidate': result})
    return {'supplied_cases': supplied, 'tester_parse': tester['status'],
            'tester_parse_detail': tester.get('detail'), 'generated_cases': generated,
            'full_official_test_suite_available': False,
            'scope': 'Only archive fixtures and generated inputs; not a full benchmark score'}
