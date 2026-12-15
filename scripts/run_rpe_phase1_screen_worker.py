"""Execute exactly one phase-one screening request using the pinned inputs."""
import argparse
import importlib
import json
import os
from pathlib import Path
import sys

if __name__ == '__main__':
    os.environ.update(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
                      NUMBA_NUM_THREADS='1', QISKIT_PARALLEL='FALSE', RAYON_NUM_THREADS='1')

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import rpe_hchain_q3 as q3
from trottertracks.rpe_hchain_determination import digest
from trottertracks.rpe_phase2_candidate_reduction import PASS
from trottertracks.rpe_phase2_decision import allocation_id
from trottertracks.rpe_phase2_risk import VERSION
from trottertracks.rpe_price_policy import fraction


def execute(packet, provider_path, assets, view, output):
    action = packet['action']
    if action['kind'] == 'MSE':
        from trottertracks.rpe_minimal_precision import execute as refine
        return refine(packet, view, output)
    req, prior = packet['request'], packet['outcome']
    kind, plan, case = action['kind'], packet['plan'], packet['case']
    if (kind not in ('TERMINAL', 'STRICT_CLOSURE', 'PRICE') or action['phase'] != 1
            or action['evaluator'] != VERSION or allocation_id(req) != action['allocation']
            or action['id'] != digest({k: v for k, v in action.items() if k != 'id'})
            or allocation_id(action) != action['allocation'] or req['request_id'] != prior['request_id']
            or req['method'] != case['method'] or req['configuration_id'] != case['id']
            or prior['status'] not in (PASS, 'INCONCLUSIVE')):
        raise ValueError('Not a matching phase-one request')
    req['route']['view'] = str(view)
    name, rows, shots, h, target, source, identity = q3.request_inputs(req, expected_compiler=plan['compiler'])
    if (identity != prior['identity'] or source['source_job'] != plan['owner']
            or req['route']['binding'] != plan['binding'] or target != plan['target']
            or [r['candidate'] for r in rows] != case['rounds']):
        raise ValueError('Different fixed phase-one inputs')
    result = dict(request_id=action['id'], allocation=action['allocation'], evaluator=VERSION)
    if kind == 'TERMINAL':
        from trottertracks.rpe_phase2_terminal_bound import VERSION as TERMINAL, lower_bound
        if action['terminal_version'] != TERMINAL or prior['status'] != 'INCONCLUSIVE':
            raise ValueError('Terminal checks require original inconclusive jobs')
        from run_rpe_phase2_resolution import fixed
        with fixed(req) as (risk, total):
            proof = lower_bound((name, rows, shots, source, 1, h, target), risk=risk, total=total)
        lower = fraction(proof['MSE_lower'])
        if not 0 <= lower <= fraction(prior['MSE_upper']):
            raise ValueError('Terminal bound contradicts the original interval')
        return dict(result, terminal_version=TERMINAL, lower=proof['MSE_lower'], source=source,
                    count_cells=proof['count_cells'], retained_mass=proof['retained_mass'])
    if kind == 'PRICE':
        if action['stage'] != 'P4' or case['method'] != 'PR_DF' or plan['scope']['price_paths'] < 8:
            raise ValueError('Only full direct PR cohorts may be acquired')
        indices = packet['indices']
        if (indices != sorted(set(indices)) or any(type(i) is not int or
                not 0 <= i < plan['scope']['price_paths'] for i in indices)):
            raise ValueError('Invalid direct path selection')
    elif prior['status'] != PASS:
        raise ValueError('Only check closure of a passing allocation')
    elif plan['binding']['system'] == 'H4':
        from run_rpe_phase2_raw_closure import check
        sys.path.insert(0, str(provider_path))
        provider = importlib.import_module(plan['provider_contract']['worker_module'])
        if Path(provider.__file__).resolve().parent != provider_path.resolve():
            raise ValueError('Wrong H4 provider')
        evidence = check(plan, case, req, assets, provider, list(map(int, action['rounds'])))
        return dict(result, rounds={str(item['m']): item for item in evidence})
    from run_rpe_hchain_phase2_worker import execute as native
    return native(packet, provider_path, assets, view, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('packet', 'provider', 'assets', 'view', 'output'):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    if hasattr(sys, 'set_int_max_str_digits'):
        sys.set_int_max_str_digits(0)
    value = execute(json.loads(args.packet.read_bytes()), args.provider, args.assets, args.view, args.output)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / 'DECISION_RESULT.json').write_text(json.dumps(value, allow_nan=False))


if __name__ == '__main__':
    main()
