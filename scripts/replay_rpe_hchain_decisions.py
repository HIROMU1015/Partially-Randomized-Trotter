"""Offline PR-DF replay using a saved exploratory grid, prices and κ wave membership."""
import argparse
import gzip
import json
from pathlib import Path

from trottertracks.rpe_hchain_decision_replay import decision_changes, replay_kappa_settings, replay_snapshot


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('snapshot', type=Path, help='Normalized saved snapshot, JSON or JSON.gz')
    parser.add_argument('output', type=Path, help='New output file; parent directory must exist')
    parser.add_argument('--partition-owner', help='Owner of this single-part grid in a combined report')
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
        if args.partition_owner:
            if snapshot.get('partition_owner', args.partition_owner) != args.partition_owner:
                parser.error('Snapshot partition_owner differs')
            snapshot['partition_owner'] = args.partition_owner
        old, revised = replay_snapshot(snapshot)
    retired = replay_kappa_settings(snapshot)['extra_ids']
    logical = [c for c in snapshot['cases'] if c['id'] not in retired]
    changes = decision_changes(old, revised, logical, snapshot["aliases"])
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
                current = ledger.current('SHADOW')
                groups, frontier = replay_phase1(snapshot, prices, current)
                if prices.get('supplement') and prices.get('leaders'):
                    from trottertracks.rpe_price_policy import digest
                    base = ledger.current('SHADOW',members={digest(r) for r in prices['records']})
                else:
                    base = None
            finally:
                ledger.close()
            from trottertracks.rpe_phase2_wave import DecisionWave
            from trottertracks.rpe_phase2_decision import historical_price_actions
            from fractions import Fraction
            wave = DecisionWave(args.ledger_dir,report['determination']['prices']['policy'],dict(mode='SHADOW'))
            record_wave(args.ledger_dir,wave.policy_id,groups)
            cells = prices['cells']
            cases = {cid:dict(case,rounds=[cells[p] for p in case['rounds']])
                     for cid,case in prices['physical_cases'].items() if cid not in retired}
            estimates = {p['physical_id']:p for p in prices.get('price_scope',[])}
            from trottertracks.rpe_hchain_determination import grid_geometry
            geometry = grid_geometry(logical,snapshot['rows'],snapshot['aliases'])
            decisions = wave.plan(groups,cases,current,estimates=estimates,geometry=geometry,
                                  threshold=Fraction('0.00159360010199040')**2)
            report['determination']['phase2'] = dict(groups=groups, frontier=frontier, decisions=decisions,
                                                     policy=wave.policy, policy_sha256=wave.policy_id)
            if base is not None:
                from trottertracks.rpe_hchain_determination import phase1_wave
                from trottertracks.rpe_phase2_decision import decide
                anchors = {f'PR_DF/{m}':cid for m,cid in prices['leaders'].items()}
                anchor_groups,_ = phase1_wave(cases,snapshot['rows'],base,historical_incumbents=anchors)
                phase2 = report['determination']['phase2']
                phase2['before_supplement'] = {k:decide(anchor_groups[k],cases,base,wave.policy,estimates=estimates)
                                                for k in anchors}
            if prices.get('challengers'):
                report['determination']['phase2']['historical_price_actions'] = historical_price_actions(
                    prices, groups, current)
    payload = json.dumps(report, default=str, separators=(',', ':'))
    with args.output.open('x', encoding='utf-8') as stream:
        stream.write(payload + '\n')


if __name__ == '__main__':
    main()
