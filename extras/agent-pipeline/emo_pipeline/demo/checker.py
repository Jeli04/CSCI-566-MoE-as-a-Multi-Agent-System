import re


def check_grid(stdin, stdout):
    """Independent constructive checker; clear all full rows/columns simultaneously."""
    s = stdin.strip()
    if not re.fullmatch('[01]{1,1000}', s):
        return {'status': 'invalid_test_input', 'detail': 'Expected 1..1000 binary digits'}
    lines = stdout.strip().splitlines()
    if len(lines) != len(s):
        return {'status': 'failed', 'detail': f'Expected {len(s)} placement lines, got {len(lines)}'}
    grid = set()
    for step, (tile, line) in enumerate(zip(s, lines), 1):
        if not re.fullmatch(r'\s*[0-9]+\s+[0-9]+\s*', line) or len(line) > 32:
            return {'status': 'failed', 'detail': f'Invalid coordinates at step {step}'}
        r, c = map(int, line.split())
        cells = {(r, c), (r + (tile == '0'), c + (tile == '1'))}
        if any(not (1 <= a <= 4 and 1 <= b <= 4) for a, b in cells):
            return {'status': 'failed', 'detail': f'Out of bounds at step {step}'}
        if cells & grid:
            return {'status': 'failed', 'detail': f'Overlap at step {step}'}
        grid |= cells
        rows = {a for a in range(1, 5) if all((a, b) in grid for b in range(1, 5))}
        cols = {b for b in range(1, 5) if all((a, b) in grid for a in range(1, 5))}
        grid = {(a, b) for a, b in grid if a not in rows and b not in cols}
    return {'status': 'passed', 'detail': 'Every placement is valid'}
