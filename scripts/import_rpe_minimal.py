"""Two independent passes: local read-only ledger export, then offline Q3 summaries."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from trottertracks.rpe_minimal_import import accepted, fill_missing, imported


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True, dest='command')
    export = commands.add_parser('export')
    export.add_argument('ledger', type=Path)
    export.add_argument('part', type=Path)
    export.add_argument('--since', type=float)
    fill = commands.add_parser('fill')
    fill.add_argument('export', type=Path)
    fill.add_argument('--workers', type=int, required=True)
    args = parser.parse_args()
    stats = {}
    if args.command == 'export':
        rows, duplicates = imported(accepted(args.ledger, args.since), args.part, stats)
        for row in rows:
            print(json.dumps(row, separators=(',', ':')))
    else:
        from multiprocessing import Pool
        stats.update(missing=0, written=0)
        with args.export.open('rb') as source, Pool(args.workers) as pool:
            for row in pool.imap(fill_missing, map(json.loads, source), chunksize=12):
                if row is None:
                    stats['missing'] += 1
                else:
                    print(json.dumps(row, separators=(',', ':')))
                    stats['written'] += 1
    print(json.dumps(stats), file=sys.stderr)


if __name__ == '__main__':
    main()
