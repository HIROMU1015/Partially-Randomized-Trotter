"""Read staged accepted jobs. Plan offline checks without starting any of them."""
import argparse
from fractions import Fraction
import gzip
import json
from pathlib import Path
import sys

import rpe_hchain_q3 as q3
from trottertracks.rpe_phase2_screen import screen


def lines(path):
    if path is not None:
        with path.open() as stream:
            for line in stream:
                yield json.loads(line)


def saved_jobs(root, entries, owner):
    cases, rows = {}, []
    for entry in entries:
        method, job = entry['method'], entry['job']
        if method not in q3.METHOD_LABELS or not job or Path(job).name != job or job == '..':
            raise ValueError('Expected one staged job name')
        path = root / 'jobs' / method / job
        req = json.loads((path / 'RESOLVED_REQUEST.json').read_bytes())
        prior = json.loads((path / 'OUTCOME.json').read_bytes())
        _, signals, shots, _, _, source, ident = q3.request_inputs(req)
        cid = ident['configuration_id']
        if (method != req['method'] or prior['request_id'] != req['request_id']
                or entry['request_id'] != req['request_id'] or source['source_job'] != owner
                or ident['M'] > 12 or prior['identity'] != ident):
            raise ValueError('Different accepted job, scope, or allocation')
        case = dict(method=method, M=ident['M'], rounds=[r['candidate']['id'] for r in signals],
                    raw=[r['signal']['raw'] for r in signals], source=source)
        if cases.setdefault(cid, case) != case:
            raise ValueError('Mixed signals for one configuration')
        rows.append(dict(configuration_id=cid, job=job, request_id=req['request_id'], source=source,
                         mse=prior['status'], bounds=[prior['MSE_lower'], prior['MSE_upper']],
                         N_X=shots, N_Y=shots, registered_point=req.get('cost')))
    return cases, rows


def plan(args):
    cases, rows = saved_jobs(args.run, lines(args.jobs), args.owner)
    prices, evidence = {}, {}
    for p in lines(args.prices):
        key = p['physical_id'], p['axis']
        if (p['owner'] != args.owner or key in prices or key[1] not in ('X', 'Y')
                or not p.get('source') or p['stage'] not in ('P1', 'P2', 'P3', 'P4')):
            raise ValueError('Invalid or conflicting price input')
        prices[key] = p
    for item in lines(args.closure):
        pid = item['physical_id']
        source = item['source']
        case = cases[source['configuration_id']]
        m = item['m']
        if (item['owner'] != args.owner or source != case['source'] or pid in evidence
                or type(m) is not int or not 0 <= m <= case['M'] or case['rounds'][m] != pid):
            raise ValueError('Invalid or duplicate physical closure')
        evidence[pid] = item

    def terminal(aid):
        if args.terminal is not None:
            path = args.terminal / (aid + '.json.gz')
            if path.is_file():
                with gzip.open(path, 'rt') as stream:
                    return json.load(stream)
        return None

    result = screen(rows, cases, prices, evidence, Fraction(q3.EPSILON)**2, terminal)
    def task(a):
        return dict(method=cases[a['configuration_id']]['method'], job=a['job'],
                    allocation=a['allocation'], prior_status=a['prior_status'])

    def priority(a):
        return dict(task(a), cohort=a['cohort'], configuration_id=a['configuration_id'],
                    reason=a['reason'], missing_direct=a['cost']['missing'])

    # Share a closure measurement across all uses of the identical physical cell.
    scheduled, checks = set(), []
    for a in result['leaders']:
        case = cases[a['configuration_id']]
        rounds = []
        for m in a.get('missing_rounds', []):
            pid = case['rounds'][m]
            if pid not in scheduled:
                scheduled.add(pid)
                rounds.append(m)
        checks.append(dict(priority(a), rounds=rounds))
    return result, checks, [task(a) for a in result['front'] if a['reason'] == 'CHECK_TERMINAL']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('jobs', type=Path)
    parser.add_argument('owner')
    parser.add_argument('out', type=Path)
    for key in ('terminal', 'closure', 'prices'):
        parser.add_argument('--' + key, type=Path)
    args = parser.parse_args()
    if args.out.resolve().is_relative_to(args.run.resolve()):
        parser.error('Use a fresh offline output outside the staged run')
    if hasattr(sys, 'set_int_max_str_digits'):
        sys.set_int_max_str_digits(0)  # Read exact fractions from the frozen local results.
    result, checks, tasks = plan(args)
    args.out.mkdir(parents=True, exist_ok=False)
    for name, value in [('terminal-tasks', tasks), ('confirmation', checks), ('counts', result['counts'])]:
        with (args.out / (name + '.json')).open('x') as stream:
            json.dump(value, stream, allow_nan=False)
    with (args.out / 'decisions.jsonl').open('x') as stream:
        for a in result['details'].values():
            cost = a['cost']
            leader = result['incumbents'].get(a['cohort'])
            record = {k: a[k] for k in ('allocation', 'configuration_id', 'request_id', 'cohort',
                                        'prior_status', 'mse', 'reason', 'terminal_checked')}
            record.update(owner=args.owner, dominated_by=a.get('dominated_by'),
                          incumbent=leader and leader['allocation'],
                          upper=leader and leader['cost']['direct_upper'],
                          lower=cost['direct_lower'], point=cost['point'], missing_direct=cost['missing'])
            print(json.dumps(record, default=str, allow_nan=False), file=stream)


if __name__ == '__main__':
    main()
