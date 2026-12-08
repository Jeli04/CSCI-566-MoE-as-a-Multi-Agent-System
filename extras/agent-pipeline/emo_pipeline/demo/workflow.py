import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

from .data import digest, load_public, write_json
from .evaluate import DockerRunner, evaluate, extract_code
from .model import Worker, validate_model_selection
from .report import render

ROLES = ('planner', 'programmer', 'tester')
PROMPTS = Path(__file__).parent / 'prompts'


def prompt_for(role, public, outputs):
    values = {'statement': public['statement'], 'public_examples': public['public_examples'],
              'plan': outputs.get('planner', {}).get('text', ''),
              'program': outputs.get('programmer', {}).get('text', '')}
    return (PROMPTS / f'{role}.txt').read_text().format(**values)


def run(config_path, prepared, destination, worker_factory=Worker, runner_factory=DockerRunner):
    """One pass; fresh directory required. Partial records survive any failure."""
    config = json.loads(Path(config_path).read_text())
    root, prepared = Path(destination), Path(prepared)
    root.mkdir(parents=True, exist_ok=False)
    record = {'schema': 1, 'status': 'starting', 'kind': 'real_model_demonstration',
              'started_utc': datetime.now(timezone.utc).isoformat(), 'roles': {},
              'config': config, 'python': platform.python_version(), 'platform': platform.platform(),
              'implementation_hashes': {str(p.relative_to(Path(__file__).parent)): digest(p)
                  for p in sorted(Path(__file__).parent.rglob('*')) if p.suffix in ('.py', '.txt')},
              'role_order': list(ROLES), 'cache_policy': 'fresh per role', 'repair_loops': 0}
    write_json(root / 'record.json', record)
    worker = None
    start = time.perf_counter()
    try:
        public = load_public(prepared / 'problem.json')
        provenance = json.loads((prepared / 'provenance.json').read_text())
        for filename, key in [('problem.json', 'public_sha256'), ('evaluation.json', 'evaluation_sha256')]:
            if digest(prepared / filename) != provenance[key]:
                raise ValueError('Prepared data changed; prepare again before running')
        record.update(problem=public, provenance=provenance)
        write_json(root / 'problem.json', public)
        validate_model_selection(config)
        runner = runner_factory(**config['evaluation'])
        record['evaluator'] = runner.preflight()
        worker = worker_factory(config, root)
        record['model_identity'] = worker.identity
        if worker.identity.get('kind') != 'real_model':
            record['kind'] = 'integration_test'
        for role in ROLES:
            prompt = prompt_for(role, public, record['roles'])
            (root / f'{role}.input.txt').write_text(prompt)
            record['status'] = f'generating_{role}'
            write_json(root / 'record.json', record)
            result = worker.generate(role, prompt)
            record['roles'][role] = result
            (root / f'{role}.output.txt').write_text(result['text'])
            (root / f'{role}.rendered-input.txt').write_text(result['rendered_prompt'])
            write_json(root / 'record.json', record)
        # Release model weights before starting generated code on an 8 GB host.
        worker.close()
        worker = None
        record['model_unloaded_before_evaluation'] = True
        record['status'] = 'evaluating'
        write_json(root / 'record.json', record)
        code = extract_code(record['roles']['programmer']['text'])
        if code is not None:
            (root / 'candidate.py').write_text(code + '\n')
        # Evaluation-only information is loaded only after all role generation.
        tests = json.loads((prepared / 'evaluation.json').read_text())
        write_json(root / 'evaluation-inputs.json', tests)
        result = evaluate(code, tests, record['roles']['tester']['text'], runner)
        write_json(root / 'evaluation.json', result)
        record['evaluation'] = result
        all_results = result['supplied_cases'] + result['generated_cases']
        record['status'] = ('evaluation_incomplete' if any(x['candidate']['status'] == 'infrastructure_failure'
                            for x in all_results) else 'completed')
    except Exception as exc:
        record['failure_stage'] = record['status']
        record['status'] = 'blocked' if not record['roles'] else 'interrupted'
        record['error'] = f'{type(exc).__name__}: {exc}'
    finally:
        if worker:
            worker.close()
        record['elapsed_seconds'] = time.perf_counter() - start
        write_json(root / 'record.json', record)
        render(record, root)
    return record
