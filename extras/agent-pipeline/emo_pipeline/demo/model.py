"""Persistent JSON-lines worker protocol; no fallback or mock production adapter."""
import json
import os
import queue
import subprocess
import threading
from pathlib import Path


def validate_model_selection(config):
    if config.get('model_source') == 'public_baseline':
        if (config.get('checkpoint') != 'allenai/OLMoE-1B-7B-0924-Instruct-GGUF'
                or config.get('quantization') != 'Q4_K_M' or not config.get('selection_basis')):
            raise ValueError('Public baseline must identify the approved OLMoE Q4_K_M selection')
    elif config.get('confirmed_by_training_team') is not True:
        raise ValueError('Checkpoint, tokenizer, formatting and loading setup have not been confirmed by the training team')


class Worker:
    def __init__(self, config, run_dir):
        self.config = config
        validate_model_selection(config)
        for key in ('checkpoint', 'checkpoint_revision', 'tokenizer', 'tokenizer_revision',
                    'worker_command', 'loading', 'formatting', 'generation'):
            if not config.get(key):
                raise ValueError(f'Missing model setting: {key}')
        command = config['worker_command']
        if not isinstance(command, list) or not all(isinstance(x, str) for x in command):
            raise ValueError('worker_command must be an argument list, not a shell command')
        self.log = (Path(run_dir) / 'worker.stderr.log').open('w')
        self.process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        stderr=self.log, text=True, bufsize=1, start_new_session=True)
        self.lines = queue.Queue()

        def reader():
            try:
                for line in self.process.stdout:
                    if len(line) > 16_000_000:
                        self.lines.put(RuntimeError('Worker response too large'))
                        break
                    self.lines.put(line)
            finally:
                self.lines.put(None)
        threading.Thread(target=reader, daemon=True).start()
        try:
            self.identity = self.request({'operation': 'load', 'config': config})
            if self.identity.get('kind') != 'real_model':
                raise ValueError('Only a declared real model is accepted; no mock or reference replay')
            for key in ('checkpoint', 'checkpoint_revision', 'tokenizer', 'tokenizer_revision'):
                if self.identity.get(key) != config[key]:
                    raise ValueError(f'Worker identity mismatch: {key}')
        except BaseException:
            self.close()
            raise

    def request(self, message):
        self.process.stdin.write(json.dumps(message) + '\n')
        self.process.stdin.flush()
        try:
            line = self.lines.get(timeout=self.config.get('worker_timeout_seconds', 600))
        except queue.Empty:
            raise TimeoutError('Model worker timed out; see worker.stderr.log') from None
        if line is None or isinstance(line, Exception):
            raise RuntimeError('Model worker exited; see worker.stderr.log')
        result = json.loads(line)
        if 'error' in result:
            raise RuntimeError(result['error'])
        return result

    def generate(self, role, prompt):
        result = self.request({'operation': 'generate', 'role': role, 'prompt': prompt})
        required = {'text', 'rendered_prompt', 'input_tokens', 'output_tokens', 'seconds', 'finish_reason'}
        if not required <= result.keys():
            raise ValueError('Worker must return text, rendered_prompt, token counts, timing and finish_reason')
        if not isinstance(result['text'], str) or not isinstance(result['rendered_prompt'], str):
            raise ValueError('Worker returned invalid text')
        return result

    def close(self):
        import signal
        if getattr(self, 'process', None):
            try:
                os.killpg(self.process.pid, signal.SIGTERM)
                self.process.wait(timeout=5)
            except ProcessLookupError:
                pass
            except subprocess.TimeoutExpired:
                os.killpg(self.process.pid, signal.SIGKILL)
                self.process.wait()
            for stream in (self.process.stdin, self.process.stdout):
                stream.close()
        if getattr(self, 'log', None):
            self.log.close()
