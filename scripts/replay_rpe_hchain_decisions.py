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
    parser.add_argument('--phase2-shadow', action='store_true', help='Project the versioned determination shortlist')
    args = parser.parse_args()
    if args.phase2_shadow and not args.price_inputs:
        parser.error('--phase2-shadow requires --price-inputs')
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
        if args.phase2_shadow:
            from trottertracks.rpe_price_ledger import PriceLedger
            from trottertracks.rpe_hchain_determination import record_wave, replay_phase1
            ledger = PriceLedger(args.ledger_dir)
            try:
                groups, frontier = replay_phase1(snapshot, prices, ledger.current('SHADOW'))
            finally:
                ledger.close()
            record_wave(args.ledger_dir, report['determination']['prices']['policy'], groups)
            report['determination']['phase2'] = dict(groups=groups, frontier=frontier)
    payload = json.dumps(report, default=str, separators=(',', ':'))
    with args.output.open('x', encoding='utf-8') as stream:
        stream.write(payload + '\n')


if __name__ == '__main__':
    main()
