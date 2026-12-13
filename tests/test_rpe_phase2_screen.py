"""Small artificial jobs, including a round trip through the offline terminal runner."""
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from trottertracks.rpe_phase2_decision import allocation_id
from trottertracks.rpe_phase2_screen import PASS, FAIL, VERSION, screen

RAW = dict(real=0.25, imag=0.0)
UNKNOWN = 'INCONCLUSIVE'


def row(cid, n, status=UNKNOWN):
    return dict(configuration_id=cid, N_X=[n], N_Y=[n], request_id=cid + str(n),
                source={'mock': cid}, mse=status, bounds=[0, 1 if status == UNKNOWN else '1/8'])


def classify(rows, prices=None, evidence=None, reports=None):
    cases = {r['configuration_id']: dict(rounds=[r['configuration_id']], raw=[RAW], M=0,
             method='FULL_PF' if r['configuration_id'] == 'pf' else 'PR_DF') for r in rows}
    return screen(rows, cases, prices or {}, evidence or {}, Fraction(1, 4), (reports or {}).get)


def proof(r, lower):
    return dict(binding=dict(version=VERSION, mode='terminal', request=r['request_id'],
                             source=r['source'], allocation=allocation_id(r)),
                terminal=dict(version=VERSION, MSE_lower=lower, horizon=0), bounds=[lower, 1])


def test_terminal_is_one_sided_and_promotes_the_next_job():
    a, b = row('a', 1), row('a', 2)
    key = allocation_id(a)
    for value in [0, '1/4']:
        res = classify([b, a], reports={key: proof(a, value)})
        assert res['front'][0]['allocation'] == key
        assert res['details'][key]['reason'] == 'UNRESOLVED'
        assert res['details'][allocation_id(b)]['reason'] == 'DEFERRED'
    res = classify([a, b], reports={key: proof(a, '1/3')})
    assert res['details'][key]['reason'] == 'TERMINAL_MSE_FAIL'
    assert res['details'][key]['mse'] == FAIL
    assert res['front'][0]['allocation'] == allocation_id(b)
    for p in [proof(a, 2), proof(b, '1/2')]:
        with pytest.raises(ValueError, match='Terminal evidence'):
            classify([a], reports={key: p})
    with pytest.raises(ValueError, match='Duplicate'):
        classify([a, a])
    assert classify([row('large', 2049)])['front'][0]['reason'] == 'TERMINAL_UNSUPPORTED'


def test_strict_leader_partial_prices_and_dominance():
    from trottertracks.rpe_phase2_closure import strict_vectors
    import numpy as np
    vector = np.ones(1)
    ev = dict(strict_vectors(vector, vector, 0), physical_id='a', expected=RAW, raw=RAW)
    a, b, c, pf = row('a', 1, PASS), row('a', 2), row('c', 1), row('pf', 1)
    rows = [c, pf, b, a]
    def price(stage, value, paths=8):
        return dict(stage=stage, point=value, lo=value, hi=value,
                    basis=dict(paths=paths), measured_q_admitted=True)
    prices = {(cid, ax): price('P4', 2 if cid == 'a' else 6) for cid in ('a','c','pf') for ax in 'XY'}
    assert not classify(rows, prices)['incumbents']
    for p in [price('P4', 2, 7), price('P2', 2), price('P3', 2), {}]:
        prices['a', 'Y'] = p
        res = classify(rows, prices, {'a': ev})
        assert not res['incumbents']
        assert res['details'][allocation_id(b)]['reason'] == 'SAME_CONFIGURATION_COST_DOMINANCE'
    prices['a', 'Y'] = price('P4', 2)
    res = classify(rows, prices, {'a': ev})
    assert res['details'][allocation_id(c)]['reason'] == 'PRICE_P4'
    assert res['details'][allocation_id(c)]['mse'] == UNKNOWN
    assert res['details'][allocation_id(pf)]['reason'] == 'CHECK_TERMINAL'
    for p in [price('P2', 500), price('P4', 2)]:
        prices['c', 'X'] = prices['c', 'Y'] = p
        res = classify(rows, prices, {'a': ev})
        assert res['details'][allocation_id(c)]['reason'] == 'CHECK_TERMINAL'
    with pytest.raises(ValueError, match='physical signal'):
        classify(rows, prices, {'a': dict(ev, raw=dict(real=1., imag=0.))})
    res = classify([a, row('c', 1, PASS)], prices, {'a': ev, 'c': dict(ev, physical_id='c')})
    assert res['counts']['PR_DF/0'] == {'INCUMBENT': 1, 'DIRECT_INTERVAL_OVERLAP': 1}
    assert not res['leaders']


def test_front_is_separate_for_each_horizon_and_rounds_are_required():
    from trottertracks.rpe_phase2_closure import strict_vectors
    import numpy as np
    v = np.ones(1)
    ev = dict(strict_vectors(v, v, 0), physical_id='p', expected=RAW, raw=RAW)
    cases = dict(a=dict(method='PR_DF', M=0, rounds=['p'], raw=[RAW]),
                 b=dict(method='PR_DF', M=1, rounds=['p','q'], raw=[RAW,RAW]))
    prices = {('p', axis): dict(stage='P4', lo=1, hi=1, basis=dict(paths=8)) for axis in 'XY'}
    rows = [row('a', 1, PASS), dict(row('b', 2, PASS), N_X=[2,2], N_Y=[2,2])]
    res = screen(rows, cases, prices, {'p': ev}, Fraction(1,4), lambda _: None)
    assert set(res['incumbents']) == {'PR_DF/0'}
    assert res['leaders'][0]['missing_rounds'] == [1]
    assert res['leaders'][0]['reason'] == 'CHECK_CLOSURE'


def test_staged_terminal_round_trip(tmp_path):
    from test_rpe_hchain_q3_route import prepared, hchain
    from test_rpe_large_shot_bounds import FIXTURE
    if not (FIXTURE / 'src/trottertracks/rpe_total_risk.py').is_file():
        pytest.skip('requires the fixed decoder view')
    route = prepared(tmp_path, 'c', price_independent=True)
    route['view'] = str(FIXTURE)
    packet = route['configurations']['c']['signal_packet']
    signals = json.loads(packet['json'])
    signals['methods']['PR-DF'][0]['candidate']['id'] = 'p'
    packet['json'] = json.dumps(signals)
    packet['sha256'] = hashlib.sha256(packet['json'].encode()).hexdigest()
    req = dict(configuration_id='c', request_id='r', method='PR_DF', route=route,
               N_X=[1], N_Y=[1], cost=None, expected=dict(configuration_id='c'))
    prior = dict(request_id='r', status=UNKNOWN, MSE_lower=0, MSE_upper=2000,
                 identity=hchain.request_inputs(req)[-1])
    run = tmp_path / 'snapshot'
    directory = run / 'jobs/PR_DF/test'
    directory.mkdir(parents=True)
    for file, payload in [('RESOLVED_REQUEST', req), ('OUTCOME', prior)]:
        (directory / (file + '.json')).write_text(json.dumps(payload))
    jobs = tmp_path / 'jobs.jsonl'
    jobs.write_text(json.dumps(dict(method='PR_DF', job='test', request_id='r')))
    def invoke(script, *args):
        subprocess.run([sys.executable, '-B', ROOT / 'scripts' / script, *args], check=True)
    before, terminal, after = (tmp_path / key for key in ('before', 'terminal', 'after'))
    invoke('run_rpe_phase2_screen.py', run, jobs, 'fixture', before)
    invoke('run_rpe_phase2_resolution.py', 'terminal', run, before / 'terminal-tasks.json',
           terminal, '--workers', '1')
    invoke('run_rpe_phase2_screen.py', run, jobs, 'fixture', after, '--terminal', terminal)
    assert json.loads((after / 'terminal-tasks.json').read_text()) == []
    decision = json.loads((after / 'decisions.jsonl').read_text())
    assert decision['reason'] == 'TERMINAL_MSE_FAIL'
    assert json.loads((directory / 'OUTCOME.json').read_text()) == prior
