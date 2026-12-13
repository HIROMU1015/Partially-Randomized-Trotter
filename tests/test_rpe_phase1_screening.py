"""Synthetic idle-queue checks. No live candidate, scheduler or price compilation."""
import base64
from fractions import Fraction
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from rpe_hchain_auto_screen import AutoScreen
from trottertracks.rpe_phase1_screening import configure, plan_checks, KINDS, PASS
from trottertracks.rpe_preparation_queue import normalize_preparation_request


def row(cid, n, status='INCONCLUSIVE'):
    return dict(configuration_id=cid, allocations=[dict(N_X=[n], N_Y=[n], job=cid+str(n),
        status=status, cost=n, MSE_lower=0, MSE_upper=2000 if status != PASS else 0)])


def cases(*names):
    return {cid:dict(id=cid, M=0, method='PR_DF', rounds=[dict(id=cid, method='PR', prefix=0,
                  formula='2nd', q=1, R_outer=1, m=0)]) for cid in names}


def check(data, rows, prices, completed=(), paths=8):
    return plan_checks(data, rows, prices, completed, actions=KINDS, paths=paths, threshold=Fraction(1,4))


def test_price_check_is_conditional_on_closure_and_uses_only_direct_bounds():
    data = cases('a','b','x')
    rows = [row('a',1,PASS), row('b',2), row('x',1)]
    data['x']['method'] = 'FULL_PF'
    prices = {('b', ax):dict(point='12', stage='P2', lo='11', hi='15', measured_q_admitted=True)
              for ax in 'XY'}
    jobs, _, _ = check(data, rows, prices)
    closure = jobs[0][1]
    assert closure['kind'] == 'STRICT_CLOSURE'
    assert [a['kind'] for _,a in jobs[1:]] == ['TERMINAL','TERMINAL']
    proof = dict(physical_id='a', raw_corrected_independent_propagation=True,
                 numerical=dict(closure=0.), signal=dict(allowance_evidence=dict(raw_corrected_vector_closure=0.)))
    done = [(closure, dict(rounds={'0':proof}))]
    with pytest.raises(ValueError, match='Different strict closure rounds'):
        check(data, rows, prices, [(closure, dict(rounds={'0':dict(proof, physical_id='b')}))])
    jobs, _, _ = check(data, rows, prices, done)
    assert jobs[0][1]['physical_id'] == 'a' and jobs[0][1]['stage'] == 'P4'
    assert not any(a['kind']=='PRICE' for _,a in check(data, rows, prices, done, 7)[0])
    for cid, price in [('a', 5), ('b', 12)]:
        prices.update({(cid,ax):dict(stage='P4', point=price, lo=price, hi=price, basis={'paths':8}) for ax in 'XY'})
        jobs, result, counts = check(data, rows, prices, done)
        if cid == 'a':
            assert jobs[0][1]['physical_id'] == 'b'
            assert counts['PR_DF/0']['PENDING'] == 1
    assert counts['PR_DF/0']['PRICE_P4'] == 1
    assert counts['FULL_PF/0']['PENDING'] == 1
    assert len(jobs) == 1 and jobs[0][1]['configuration_id'] == 'x'
    assert next(a for a in result['details'].values() if a['configuration_id']=='b')['mse']=='INCONCLUSIVE'


def test_profile_is_opt_in_and_separate():
    from trottertracks.rpe_preparation_worker import select_preparation_profile
    settings = dict(plan={'sha256':'p'}, provider_source={'commit':'s'})
    selected = dict(host_id='local', preparation_profiles=[
        dict(stage='compile', provider='HCHAIN_SCOPED', profile=dict(host_id='local',task_cpu_count=4))])
    option = dict(plan_sha256='p', risk_view='/view', actions=list(KINDS), budget=5)
    with pytest.raises(ValueError):
        configure(selected,settings,dict(option, actions=['MSE']),ROOT,'a'*40)
    configure(selected,settings,option,ROOT,'a'*40)
    profile = select_preparation_profile(selected, dict(preparation=dict(
        stage='determination',provider='HCHAIN_DETERMINATION', source={'commit':'s'})))
    assert profile['task_cpu_count']==1
    assert selected['preparation_profiles'][0]['profile']['task_cpu_count']==4
    assert settings['phase1_screening']==option


def test_auto_terminal_queue_resume_and_handoff(tmp_path):
    from test_rpe_hchain_q3_route import prepared, hchain
    from test_rpe_large_shot_bounds import FIXTURE
    if not (FIXTURE / '.git').exists():
        pytest.skip('requires the pinned decoder view')
    route = prepared(tmp_path, 'c', price_independent=True)
    packet = route['configurations']['c']['signal_packet']
    signals = json.loads(packet['json'])
    cell = signals['methods']['PR-DF'][0]['candidate']
    cell['id'] = 'p'
    packet['json'] = json.dumps(signals)
    packet['sha256'] = hashlib.sha256(packet['json'].encode()).hexdigest()
    case = dict(id='c', M=0, method='PR_DF', rounds=[cell])
    rows = row('c',1)
    rows['allocations'] += row('c',2)['allocations']
    for n in (1,2):
        req = dict(configuration_id='c', request_id=str(n), method='PR_DF', route=route,
                   N_X=[n], N_Y=[n], cost=None, expected=dict(configuration_id='c'))
        prior = dict(request_id=str(n), status='INCONCLUSIVE', MSE_lower=0, MSE_upper=2000,
                     identity=hchain.request_inputs(req)[-1])
        folder = tmp_path / ('c'+str(n))
        folder.mkdir()
        (folder / 'REQUEST.json').write_text(json.dumps(req))
        (folder / 'OUTCOME.json').write_text(json.dumps(prior))
    cache, sent, ready, adopted = {}, [], {}, []
    def submit(req, **kw):
        assert kw['budget'] == 4
        job = normalize_preparation_request(req)
        sent.append(job)
        return job['request_id']
    executor = SimpleNamespace(state=SimpleNamespace(failure=None), _user_stop_requested=lambda:False,
        artifact_cache=SimpleNamespace(put=cache.update,read_verified_bytes=lambda key:base64.b64decode(cache[key])),
        submit_preparation=submit, preparation_result=lambda job,**kw:ready.get(job), adopt_preparation=adopted.append)
    settings = dict(plan=dict(sha256='a'*64),provider_source=dict(commit='1'*40,files={}),assets=dict(files={}),
                    phase1_screening=dict(plan_sha256='a'*64,actions=['TERMINAL'],budget=4))
    plan = dict(owner='fixture', binding=route['binding'], scope={'price_paths':8}, target=-1.,compiler='test')
    def start():
        engine = AutoScreen(tmp_path,executor,settings,plan,None)
        engine.initialize({'c':case},{},dict(PR_DF=dict(by_configuration=[rows])))
        return engine
    engine = start()
    assert engine.tick(3) and len(sent)==1
    engine.close()
    engine = start()
    assert engine.tick(3) and len(sent)==1
    for n in (1,2):
        job = sent[-1]
        prep = job['preparation']
        source = tmp_path / 'packet.json'
        source.write_bytes(executor.artifact_cache.read_verified_bytes(prep['inputs']['PHASE2_PACKET.json']))
        action = json.loads(source.read_bytes())['action']
        assert action['kind']=='TERMINAL' and action['N_X']==[n]
        target = tmp_path / ('output'+str(n))
        script = ROOT / prep['command'][2].split('/',1)[1]
        subprocess.run([sys.executable,'-B',script,source,tmp_path,tmp_path,FIXTURE,target], check=True)
        raw = (target/'DECISION_RESULT.json').read_bytes()
        sha = hashlib.sha256(raw).hexdigest()
        cache[sha] = base64.b64encode(raw)
        ready[job['request_id']] = dict(status='PREPARATION_COMPLETE',artifacts={'DECISION_RESULT.json':sha})
        busy = engine.tick(3)
        if n == 1:
            assert busy and len(sent)==2
    assert not busy and len(sent)==len(adopted)==2
    assert engine.status['status']=='PHASE_ONE_EXHAUSTED'
    assert len((engine.directory/'HANDOFF.jsonl').read_text().splitlines())==2
    engine.close()
    engine = start()
    assert not engine.tick(3) and len(sent)==2
    engine.close()


def test_offline_profile_is_opt_in_on_new_round(tmp_path, monkeypatch):
    from copy import deepcopy
    from test_rpe_pbs_offline import independent_fixture
    from trottertracks import rpe_pbs_offline as offline
    run = independent_fixture(tmp_path/'run')
    unit = offline.pbs_units(run)[0]
    fixed = offline.restrict_round(run, offline.unit_members(run,unit))
    fixed['hchain'] = dict(case_ids=['c'], plan={'sha256':'a'*64}, provider_source={'commit':'b'*40})
    monkeypatch.setattr(offline, 'restrict_round', lambda *_: deepcopy(fixed))
    profile = dict(host_id='pbs0', slots=4, dp_workers=2, root='/fixed', slot_policy={},
                   preparation_profiles=[dict(stage='compile',provider='HCHAIN_SCOPED',
                                              profile=dict(host_id='pbs0'))],
                   pbs=dict(worker_root=str(ROOT), worker_source='a'*40))
    offline.select_common_controller(profile)
    def build():
        return offline.part_documents(run,unit,profile,tmp_path/'parts'/unit['id'])[1]
    assert 'phase1_screening' not in build()['hchain']
    option = dict(plan_sha256='a'*64, budget=5, actions=['TERMINAL'],risk_view='/risk')
    profile['pbs']['offline_phase1_screening'] = option
    spec = build()
    assert spec['hchain']['phase1_screening'] == option
    rules = spec['executor']['distributed']['local_worker']['preparation_profiles']
    assert rules[-1]['stage'] == 'determination' and rules[-1]['profile']['host_id'] == 'local'
    assert len(profile['preparation_profiles'])==1


@pytest.mark.parametrize('budget', [1,3])
def test_closure_price_reclassification_and_stop(tmp_path, budget):
    # Mock only the leaf computations. Dispatch, publication, acceptance,
    # direct intervals, and the next selection use the actual adapters.
    data = cases('a','b')
    rows = [row('a',1,PASS), row('b',2)]
    plan = dict(owner='fixture',scope=dict(price_paths=8),compiler='fixture')
    for r in rows:
        cid = r['configuration_id']
        a, = r['allocations']
        path = tmp_path / a['job']
        path.mkdir()
        req = dict(configuration_id=cid, N_X=a['N_X'], N_Y=a['N_Y'], request_id=cid, route={})
        (path/'REQUEST.json').write_text(json.dumps(req))
        (path/'OUTCOME.json').write_text(json.dumps(dict(request_id=cid)))
    cache, results, calls = {}, {}, []
    def submit(request, **kwargs):
        job = normalize_preparation_request(request)
        packet = json.loads(base64.b64decode(cache[job['preparation']['inputs']['PHASE2_PACKET.json']]))
        a = packet['action']
        calls.append(a['kind'])
        output = dict(request_id=a['id'], allocation=a['allocation'], evaluator=a['evaluator'])
        if a['kind']=='STRICT_CLOSURE':
            output['rounds'] = {'0':dict(physical_id='a', raw_corrected_independent_propagation=True,
                numerical=dict(closure=0.), signal=dict(allowance_evidence=dict(raw_corrected_vector_closure=0.)))}
        else:
            assert a['kind']=='PRICE' and a['stage']=='P4'
            assert packet['indices']==list(range(8))
            cell, = packet['case']['rounds']
            output.update(location='test', receipts=[dict(
                owner='fixture', candidate=cell, index=i, compiler='fixture', cohort='H6_SCOPE_fixture',
                preparation_hash='0'*64, axes={ax:dict(rz=10) for ax in 'XY'}) for i in packet['indices']])
        raw = json.dumps(output).encode()
        key = hashlib.sha256(raw).hexdigest()
        cache[key] = base64.b64encode(raw)
        results[job['request_id']] = dict(status='PREPARATION_COMPLETE',artifacts={'DECISION_RESULT.json':key})
        return job['request_id']
    settings = dict(plan=dict(sha256='p'),provider_source=dict(commit='1'*40,files={}),assets=dict(files={}),
                    phase1_screening=dict(plan_sha256='p',actions=list(KINDS),budget=budget))
    stopped = True
    executor = SimpleNamespace(state=SimpleNamespace(failure=None),_user_stop_requested=lambda:stopped,
        artifact_cache=SimpleNamespace(put=cache.update,read_verified_bytes=lambda k:base64.b64decode(cache[k])),
        submit_preparation=submit, preparation_result=lambda job,**kw:results[job],adopt_preparation=lambda _:None)
    engine = AutoScreen(tmp_path,executor,settings,plan,None)
    engine.initialize(data,{},dict(PR_DF=dict(by_configuration=rows)))
    for axis in 'XY':
        engine.prices.current['b',axis] = dict(stage='P1',point=100)
    assert not engine.tick(1) and not calls
    stopped = False
    for _ in range(budget):
        assert engine.tick(1)
    assert not engine.tick(1)
    assert calls == ['STRICT_CLOSURE','PRICE','PRICE'][:budget]
    if budget == 3:
        assert engine.status['cohorts']['PR_DF/0']=={'INCUMBENT':1,'PRICE_P4':1}
    else:
        assert engine.status['status']=='BUDGET_EXHAUSTED'
    engine.close()
    assert not (tmp_path/'prices').exists()
    assert not (tmp_path/'PRICE_REVISIONS.sqlite3').exists()
