"""Offline PR-DF replay using a saved exploratory grid, prices and κ wave membership."""
import argparse
import gzip
import json
from pathlib import Path

from trottertracks.rpe_hchain_decision_replay import decision_changes, replay_snapshot


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('snapshot', type=Path, help='Normalized saved snapshot, JSON or JSON.gz')
    parser.add_argument('output', type=Path, help='New output file; parent directory must exist')
    args = parser.parse_args()
    opener = gzip.open if args.snapshot.suffix == '.gz' else open
    with opener(args.snapshot, 'rt', encoding='utf-8') as stream:
        snapshot = json.load(stream)
        old, revised = replay_snapshot(snapshot)
    changes = decision_changes(old, revised, snapshot["cases"], snapshot["aliases"])
    payload = json.dumps(dict(old=old, revised=revised, changes=changes), default=str, separators=(',', ':'))
    with args.output.open('x', encoding='utf-8') as stream:
        stream.write(payload + '\n')


if __name__ == '__main__':
    main()
