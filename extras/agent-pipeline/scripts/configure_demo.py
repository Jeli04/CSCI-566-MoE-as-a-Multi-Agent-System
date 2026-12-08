"""Create machine-local configuration without loading a model or changing the baseline."""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def make_config(template, model, server, chat_template, backend):
    if backend not in ('Metal', 'CPU'):
        raise ValueError('Backend must be Metal or CPU')
    paths = [Path(p).expanduser().resolve(strict=True) for p in (model, server, chat_template)]
    if not all(p.is_file() for p in paths):
        raise ValueError('Model, server, and template must be files')
    model, server, chat_template = paths
    if not os.access(server, os.X_OK):
        raise ValueError('llama-server is not executable')
    if sha256(model) != template['loading']['model_sha256']:
        raise ValueError('Model SHA-256 does not match the pinned official Q4_K_M file')
    if sha256(chat_template) != template['formatting']['template_sha256']:
        raise ValueError('Chat template SHA-256 mismatch')
    version = subprocess.run([str(server), '--version'], capture_output=True, text=True,
                             check=True, timeout=15)
    commit = re.escape(template['loading']['runtime_commit'])
    if not re.search(r'\b' + commit + r'\b', version.stdout + version.stderr):
        raise ValueError('llama.cpp version does not match pinned commit')
    result = copy.deepcopy(template)
    result['worker_command'] = [sys.executable, '-m', 'emo_pipeline.demo.llama_worker']
    result['loading'].update(binary=str(server), model_file=str(model), backend=backend,
                             gpu_layers=99 if backend == 'Metal' else 0)
    # The original archive hash identifies a Mac download, not arbitrary local builds.
    result['loading'].pop('runtime_archive_sha256', None)
    result['formatting']['template_file'] = str(chat_template)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True, help='Official Q4_K_M GGUF file')
    parser.add_argument('--server', required=True, help='Executable llama-server from b12211')
    parser.add_argument('--template', default=str(ROOT / 'assets/chat-template.jinja'))
    parser.add_argument('--backend', choices=['Metal', 'CPU'], default='Metal')
    parser.add_argument('--out', default=str(ROOT / 'configs/demo.local.json'))
    args = parser.parse_args(argv)
    target = Path(args.out).expanduser().resolve()
    try:
        if target.exists():
            raise FileExistsError('Output already exists; choose a new --out path')
        baseline = json.loads((ROOT / 'configs/demo.olmoe-q4.template.json').read_text())
        result = make_config(baseline, args.model, args.server, args.template, args.backend)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open('x') as out:
            json.dump(result, out, indent=2)
            out.write('\n')
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        parser.exit(2, f'Configuration not written: {exc}\n')
    print(f'Configuration written to {target}. No model generation was performed.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
