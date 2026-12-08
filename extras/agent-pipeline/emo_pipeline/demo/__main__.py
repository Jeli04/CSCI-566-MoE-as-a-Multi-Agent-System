import argparse
import json
from pathlib import Path

from .data import prepare
from .report import render
from .workflow import run


def main():
    parser = argparse.ArgumentParser(description='One-sample Planner / Programmer / Tester demonstration')
    subs = parser.add_subparsers(dest='command', required=True)
    p = subs.add_parser('prepare')
    p.add_argument('--archive', default='materials/discord/sample.zip')
    p.add_argument('--out', default='materials/prepared/1103A')
    p = subs.add_parser('run')
    p.add_argument('--config', required=True)
    p.add_argument('--data', default='materials/prepared/1103A')
    p.add_argument('--out', required=True)
    p = subs.add_parser('report')
    p.add_argument('run_directory')
    args = parser.parse_args()
    if args.command == 'prepare':
        print(json.dumps(prepare(args.archive, args.out), indent=2))
    elif args.command == 'run':
        result = run(args.config, args.data, args.out)
        print(json.dumps({'status': result['status'], 'error': result.get('error'), 'output': args.out}, indent=2))
        return 0 if result['status'] == 'completed' else 2
    else:
        root = Path(args.run_directory)
        render(json.loads((root / 'record.json').read_text()), root)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
