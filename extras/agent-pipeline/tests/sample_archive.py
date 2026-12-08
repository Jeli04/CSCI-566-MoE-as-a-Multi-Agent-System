"""Hand-written software fixture. Not a benchmark download or model output."""
import json
from pathlib import Path
import zipfile


def create_sample_archive(directory):
    path = Path(directory) / 'software-fixture.zip'
    item = {'id': '1103/A', 'split': 'test', 'pieces': [
        ['SOFTWARE FIXTURE: Given a binary string of length 1 to 1000, place '
         'vertical tiles for 0 and horizontal tiles for 1 on a 4 by 4 board. '
         'Print one upper-left row/column pair per tile. Tiles must not overlap; '
         'full rows and columns clear simultaneously.', 'statement'],
        ['Input:\n010\nOutput:\n1 1\n1 2\n1 4\n', 'samples'],
        ['REFERENCE_PLAN_SENTINEL: never place this fixture in role prompts.', 'planner'],
        ['REFERENCE_PROGRAM_SENTINEL: never place this fixture in role prompts.', 'programmer'],
        ['Input:\n0\nOutput:\n1 1\n\nInput:\n1\nOutput:\n1 1\n\n'
         'Input:\n010\nOutput:\n1 4\n4 1\n3 4\n', 'tester'],
    ]}
    with zipfile.ZipFile(path, 'w', zipfile.ZIP_DEFLATED) as archive:
        archive.writestr('sample/1103A.json', json.dumps(item))
    return path
