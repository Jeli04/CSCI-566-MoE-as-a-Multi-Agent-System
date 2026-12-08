import hashlib
import json
import re
import zipfile
from pathlib import Path


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')
    temp.replace(path)


def parse_cases(text):
    matches = re.findall(r'Input:\s*\n(.*?)\nOutput:\s*\n(.*?)(?=\n\s*Input:|\Z)', text, re.S)
    if not matches:
        raise ValueError('No Input/Output cases found')
    return [{'input': a.strip() + '\n', 'supplied_output': b.strip() + '\n'} for a, b in matches]


def prepare(archive, destination):
    """Allowlist public pieces. Never copy reference plans/code into public data."""
    destination = Path(destination)
    with zipfile.ZipFile(archive) as z:
        item = json.loads(z.read('sample/1103A.json'))
    if item['id'] != '1103/A' or item['split'] != 'test':
        raise ValueError('Expected the shared 1103/A test example')
    pieces = {label: text for text, label in item['pieces'] if label != '-'}
    public = {'id': item['id'], 'split': item['split'], 'statement': pieces['statement'],
              'public_examples': pieces['samples']}
    cases = []
    for source, key in [('public_example', 'samples'), ('supplied_tester_fixture', 'tester')]:
        for i, case in enumerate(parse_cases(pieces[key])):
            cases.append({'id': f'{source}-{i+1}', 'source': source, **case})
    write_json(destination / 'problem.json', public)
    write_json(destination / 'evaluation.json', {
        'problem_id': item['id'], 'checker': 'grid-game-v1', 'cases': cases,
        'full_official_test_suite_available': False,
        'note': 'Supplied tester pieces are reference fixtures of unverified provenance. '
                'Judge placements semantically; do not assume supplied output is unique or authoritative.'})
    write_json(destination / 'provenance.json', {
        'archive': str(Path(archive).resolve()), 'archive_sha256': digest(archive),
        'archive_member': 'sample/1103A.json', 'public_sha256': digest(destination / 'problem.json'),
        'evaluation_sha256': digest(destination / 'evaluation.json'),
        'excluded_prompt_pieces': ['planner', 'programmer', 'tester'],
        'available_problem_ids': ['908/G', '1103/A']})
    return public


def load_public(path):
    item = json.loads(Path(path).read_text())
    if set(item) != {'id', 'split', 'statement', 'public_examples'} or item['id'] != '1103/A':
        raise ValueError('Only the prepared public 1103/A record is accepted')
    return item
