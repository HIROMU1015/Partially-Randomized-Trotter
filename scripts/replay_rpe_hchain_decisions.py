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
    parser.add_argument('--price-inputs', type=Path, help='Additional SHADOW price evidence, JSON or JSON.gz')
    parser.add_argument('--ledger-dir', type=Path, help='Directory for the offline price ledger')
    args = parser.parse_args()
    if bool(args.price_inputs) != bool(args.ledger_dir):
        parser.error('--price-inputs and --ledger-dir are used together')
    opener = gzip.open if args.snapshot.suffix == '.gz' else open
    with opener(args.snapshot, 'rt', encoding='utf-8') as stream:
        snapshot = json.load(stream)
        old, revised = replay_snapshot(snapshot)
    changes = decision_changes(old, revised, snapshot["cases"], snapshot["aliases"])
    report = dict(old=old, revised=revised, changes=changes)
    if args.price_inputs:
        from trottertracks.rpe_hchain_price_wave import replay_price_evidence
        open_prices = gzip.open if args.price_inputs.suffix=='.gz' else open
        with open_prices(args.price_inputs,'rt',encoding='utf-8') as stream:
            prices = json.load(stream)
        report['determination'] = dict(prices=replay_price_evidence(snapshot,prices,args.ledger_dir))
    payload = json.dumps(report, default=str, separators=(',', ':'))
    with args.output.open('x', encoding='utf-8') as stream:
        stream.write(payload + '\n')


if __name__ == '__main__':
    main()
