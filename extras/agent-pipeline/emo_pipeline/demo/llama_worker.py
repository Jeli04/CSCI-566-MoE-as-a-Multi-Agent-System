"""Pinned local llama.cpp JSON-lines worker. No external inference service."""
import json
import platform
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

from .data import digest
from .model import validate_model_selection


def completion_request(tokens, budget, context, seed):
    if not tokens or tokens[0] != 50279 or tokens.count(50279) != 1:
        raise ValueError('Expected exactly one OLMoE BOS token, ID 50279')
    if len(tokens) + budget > context:
        raise ValueError(f'Context budget exceeded: {len(tokens)} + {budget} > {context}')
    return {'prompt': tokens, 'n_predict': budget, 'temperature': 0, 'top_k': 1,
            'seed': seed, 'cache_prompt': False, 'stream': False, 'id_slot': 0}


def normalize_response(raw, rendered, tokens, elapsed):
    if raw.get('truncated'):
        raise ValueError('Runtime truncated context; response is not a valid untruncated run')
    if not isinstance(raw.get('content'), str):
        raise ValueError('Missing completion content')
    timing = raw.get('timings', {})
    count = timing.get('predicted_n', raw.get('tokens_predicted'))
    if not isinstance(count, int):
        raise ValueError('Missing actual generated token count')
    stop = raw.get('stop_type')
    reason = {'eos': 'eos', 'limit': 'length', 'word': 'stop'}.get(stop)
    if reason is None:
        raise ValueError(f'Unrecognized stopping reason: {stop}')
    return {'text': raw['content'], 'rendered_prompt': rendered, 'input_token_ids': tokens,
            'input_tokens': len(tokens), 'output_tokens': count, 'seconds': elapsed,
            'finish_reason': reason, 'peak_gpu_bytes': None,
            'memory_note': 'Peak GPU memory unavailable from this backend; no memory-saving claim.',
            'raw_response': raw}


class LocalModel:
    def __init__(self):
        self.server = None
        self.config = None
        self.base = None

    def request(self, route, data=None, timeout=30):
        body = json.dumps(data).encode() if data is not None else None
        request = urllib.request.Request(self.base + route, data=body,
                                         headers={'Content-Type': 'application/json'})
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.load(response)

    def load(self, config):
        validate_model_selection(config)
        self.config = config
        loading = config['loading']
        binary = Path(loading['binary']).resolve()
        model = Path(loading['model_file']).resolve()
        template = Path(config['formatting']['template_file']).resolve()
        if digest(model) != loading['model_sha256']:
            raise ValueError('Model file does not match the publisher SHA-256')
        if digest(template) != config['formatting']['template_sha256']:
            raise ValueError('Chat template checksum mismatch')
        version = subprocess.run([str(binary), '--version'], text=True, capture_output=True,
                                 check=True, timeout=15)
        version_text = (version.stdout + version.stderr).strip()
        if loading['runtime_commit'] not in version_text:
            raise ValueError('Runtime does not match the pinned build')
        # The port is chosen locally, and the server binds only to loopback.
        with socket.socket() as sock:
            sock.bind(('127.0.0.1', 0))
            port = sock.getsockname()[1]
        self.base = f'http://127.0.0.1:{port}'
        command = [str(binary), '-m', str(model), '--host', '127.0.0.1', '--port', str(port),
                   '-c', str(config['max_context_tokens']), '-np', '1', '-b', '128', '-ub', '32',
                   '-t', '4', '-ngl', str(loading['gpu_layers']), '--cache-ram', '0',
                   '--cache-reuse', '0', '--no-context-shift', '--chat-template-file', str(template),
                   '--jinja', '-lv', '4']
        if loading['gpu_layers'] == 0:
            command += ['--no-op-offload', '--no-kv-offload']
        # Inherit the worker process group so parent cleanup also stops the server.
        self.server = subprocess.Popen(command, stdout=sys.stderr, stderr=sys.stderr)
        deadline = time.monotonic() + loading.get('startup_timeout_seconds', 240)
        while time.monotonic() < deadline:
            if self.server.poll() is not None:
                raise RuntimeError(f'llama.cpp exited during startup ({self.server.returncode})')
            try:
                if self.request('/health', timeout=2).get('status') == 'ok':
                    break
            except (OSError, urllib.error.URLError):
                time.sleep(0.5)
        else:
            raise TimeoutError('llama.cpp did not become ready within the startup limit')
        props = self.request('/props')
        # Verify template application and BOS tokenization before any generation.
        rendered = self.request('/apply-template', {'messages': [{'role': 'user', 'content': 'Template check.'}]})['prompt']
        tokens = self.tokenize(rendered)
        completion_request(tokens, 1, config['max_context_tokens'], 17)
        if '<|user|>' not in rendered or '<|assistant|>' not in rendered:
            raise ValueError('Expected OLMoE role markers are missing')
        result = {key: config[key] for key in ('checkpoint', 'checkpoint_revision', 'tokenizer', 'tokenizer_revision')}
        result.update(kind='real_model', model_source='public_baseline', quantization='Q4_K_M',
                      model_file=str(model), model_sha256=loading['model_sha256'],
                      runtime_version=version_text, runtime_command=command,
                      execution_backend=loading['backend'], gpu_layers=loading['gpu_layers'],
                      platform=platform.platform(), architecture=platform.machine(),
                      tokenizer_storage='embedded in the verified GGUF',
                      template_sha256=config['formatting']['template_sha256'],
                      formatting_check={'rendered': rendered, 'tokens': tokens}, server_properties=props)
        return result

    def tokenize(self, text):
        return self.request('/tokenize', {'content': text, 'add_special': False, 'parse_special': True})['tokens']

    def generate(self, role, prompt):
        settings = self.config['generation'][role]
        rendered = self.request('/apply-template', {'messages': [{'role': 'user', 'content': prompt}]})['prompt']
        tokens = self.tokenize(rendered)
        payload = completion_request(tokens, settings['max_new_tokens'],
                                     self.config['max_context_tokens'], settings['seed'])
        start = time.perf_counter()
        raw = self.request('/completion', payload, timeout=self.config['generation_timeout_seconds'])
        result = normalize_response(raw, rendered, tokens, time.perf_counter() - start)
        result['request_settings'] = {k: v for k, v in payload.items() if k != 'prompt'}
        return result

    def close(self):
        if self.server is not None and self.server.poll() is None:
            self.server.terminate()
            try:
                self.server.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.server.kill()
                self.server.wait()


def main():
    model = LocalModel()
    try:
        for line in sys.stdin:
            try:
                request = json.loads(line)
                if request['operation'] == 'load':
                    result = model.load(request['config'])
                elif request['operation'] == 'generate':
                    result = model.generate(request['role'], request['prompt'])
                else:
                    raise ValueError('Unknown operation')
                print(json.dumps(result), flush=True)
            except Exception as exc:
                print(json.dumps({'error': f'{type(exc).__name__}: {exc}'}), flush=True)
    finally:
        model.close()


if __name__ == '__main__':
    main()
