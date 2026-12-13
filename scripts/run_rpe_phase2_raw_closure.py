"""Offline strict closure of a scoped H4 raw-only Q3 request. JSONL to stdout."""
import argparse
import hashlib
import importlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
from scipy.linalg import expm

from rpe_hchain_q3 import request_inputs
from run_rpe_hchain_preparation import declared_signal, h4_raw_adapter, run, transport_package_module


def independent(context, cell, weights, counts, tail, expected):
    """Reuse the signed schedule supplied by the fixed signal recipe."""
    p = cell['prefix']
    if (cell['method'] == 'PR') != (tail is not None):
        raise ValueError('Inconsistent PR tail')
    coefficient = context.constant
    state = SimpleNamespace(state=context.state, helpers={'core': SimpleNamespace(
        weights=lambda _: weights, allocation=lambda *_: counts)})
    if tail is not None:
        coefficient += tail['scalar']
        state.lambdas, state.tail = {p: tail['lambda_R']}, {p: tail['matrix']}
    elif cell['method'] == 'B0I':
        coefficient += context.tail_scalar(p)

    def head_blocks(prefix, interval):
        forward = reverse = np.eye(len(context.state), dtype=complex)
        for matrix in context.matrices[:prefix + 1]:
            step = expm(-0.5j * interval * matrix)
            forward, reverse = step @ forward, reverse @ step
        return forward, reverse

    # Keep orchestration imports separate from the provider's pinned package.
    closure = transport_package_module('rpe_phase2_closure')
    result = closure.evaluate(state, cell, head_blocks, lambda _: coefficient,
                              raw_expected=complex(**expected), tolerance=1e-9)
    return dict(result, expected=expected)


def measure(provider, contract, inputs, cell, expected):
    results = []

    def propagate(context, candidate, weights, counts=None, tail=None):
        result = independent(context, candidate, weights, counts, tail, expected)
        results.append(result)
        return complex(**result['raw']), None

    if cell['method'] == 'PR':
        if not contract.get('h4_scoped_pr_df_requests') or not contract.get('pr_df_signal_recipe'):
            raise ValueError('Expected a scoped H4 PR signal recipe')
        context, job = inputs(cell)
        if job['kind'] != h4_raw_adapter().SCOPED_REQUEST:
            raise ValueError('Historical requests require their original propagation')
        inputs = lambda _: (context, job)
    elif not contract.get('pf_signal_recipe') or cell['method'] not in ('FULL', 'B0I'):
        raise ValueError('Expected a scoped H4 PF signal recipe')
    declared_signal(provider, contract, inputs, cell, propagation=propagate)
    result, = results
    return result


def check(plan, case, request, assets, provider, rounds):
    _, rows, _, _, target, source, identity = request_inputs(request, expected_compiler=plan['compiler'])
    contract = plan['provider_contract']
    if (contract['system'] != 'H4' or plan['binding'] != request['route']['binding'] or target != plan['target']
            or source['source_job'] != plan['owner'] or case['id'] != identity['configuration_id']
            or case['method'] != request['method'] or identity['M'] > 12
            or request['route']['provider_contract'] != contract
            or case['rounds'] != [r['candidate'] for r in rows]
            or not rounds or len(set(rounds)) != len(rounds)
            or any(not 0 <= m <= identity['M'] for m in rounds)):
        raise ValueError('Closure must match the fixed H4 job and rounds')
    subset = dict(plan, cases=[case], designs=[], adaptive_cases=[])
    if 'adaptive_kappa_mapper' in plan and case['method'] == 'PR_DF':
        subset['adaptive_cases'] = [case]

    def confirmed(state):
        inputs = h4_raw_adapter().FixedH4RawInputs(
            provider.ROOT, assets, plan['binding'], contract.get('h4_signal_request_index'),
            lambdas=state.lambdas if contract.get('h4_scoped_pr_df_requests') else None)
        return [dict(measure(provider, contract, inputs, case['rounds'][m], rows[m]['signal']['raw']),
                     owner=plan['owner'], source=source, m=m) for m in rounds]

    targets = [[case['rounds'][m]['id'], 0] for m in rounds]
    return run(subset, 'signal', targets, assets, None, provider, check_startup=True, on_validated=confirmed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('plan', 'case', 'request', 'assets', 'provider'):
        parser.add_argument(key, type=Path)
    parser.add_argument('rounds', type=int, nargs='+')
    args = parser.parse_args()
    plan, case, req = (json.loads(path.read_bytes()) for path in (args.plan, args.case, args.request))
    directory = args.provider.resolve()
    contract = plan['provider_contract']
    root = directory
    for _ in Path(contract['provider_directory']).parts:
        root = root.parent
    if directory != root / contract['provider_directory']:
        raise ValueError('Wrong fixed provider directory')
    for name in contract['startup_source_files']:
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != plan['provider_files'][name]:
            raise ValueError('Different fixed provider source: ' + name)
    sys.path.insert(0, str(directory))
    provider = importlib.import_module(plan['provider_contract']['worker_module'])
    if Path(provider.__file__).resolve().parent != directory:
        raise ValueError('Provider differs from the fixed source')
    for record in check(plan, case, req, args.assets, provider, args.rounds):
        print(json.dumps(record, allow_nan=False))


if __name__ == '__main__':
    main()
