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
from rpe_hchain_auto_screen import AutoScreen, ParallelTerminal, spare_launches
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
    for invalid in (dict(option,parallel_cost=1),dict(option,parallel_cost=True,actions=['TERMINAL'])):
        with pytest.raises(ValueError):
            configure(selected,settings,invalid,ROOT,'a'*40)
    option['parallel_cost'] = True
    configure(selected,settings,option,ROOT,'a'*40)
    profile = select_preparation_profile(selected, dict(preparation=dict(
        stage='determination',provider='HCHAIN_DETERMINATION', source={'commit':'s'})))
    assert profile['task_cpu_count']==1
    assert selected['preparation_profiles'][0]['profile']['task_cpu_count']==4
    assert settings['phase1_screening']==option


@pytest.mark.parametrize('parallel', [False, True])
def test_auto_terminal_queue_resume_and_handoff(tmp_path, parallel):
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
        if parallel:
            assert kw['_screen_ready']()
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
    def launch():
        engine = start()
        if parallel:
            attach_offer(executor)
            feeder = ParallelTerminal(engine, [case], lambda:False)
            for a in reversed(rows['allocations']):
                feeder.heads.observe(dict(a,configuration_id='c'))
            feeder.poll(set(),set())
            assert not (engine.directory/'HANDOFF.jsonl').exists()
        else:
            assert engine.tick(3)
            feeder = None
        assert len(sent)==1
        return engine, feeder
    engine, feeder = launch()
    engine.close()
    engine, feeder = launch()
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
        if parallel:
            executor.state.tasks.queued_q3['ordinary'] = True
            if n == 1:
                def fail_once(job):
                    import errno
                    executor.adopt_preparation = adopted.append
                    raise OSError(errno.EIO, 'mock NFS input/output error')
                executor.adopt_preparation = fail_once
                feeder.poll(set(),set())
                assert feeder.running and not feeder.disabled and not adopted
            feeder.poll(set(),set())
            assert len(sent)==n and len(adopted)==n
            executor.state.tasks.queued_q3.clear()
            feeder.poll(set(),set())
            assert not (engine.directory/'HANDOFF.jsonl').exists()
            busy = bool(feeder.running)
        else:
            busy = engine.tick(3)
        if n == 1:
            assert busy and len(sent)==2
    assert not busy and len(sent)==len(adopted)==2
    if parallel:
        assert not engine.tick(3) and len(sent) == 2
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
@pytest.mark.parametrize('parallel', [False,True])
def test_closure_price_reclassification_and_stop(tmp_path, budget, parallel):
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
        if kwargs.get('_screen_ready'):
            assert kwargs['_screen_ready']()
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
                    phase1_screening=dict(plan_sha256='p',actions=list(KINDS),budget=budget,parallel_cost=parallel))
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
    if parallel:
        from trottertracks.rpe_optimizer_concurrent import DistributedExecutor
        live = attach_offer(executor)
        registrations = {}
        def start(engine):
            feed = ParallelTerminal(engine, data.values(), lambda:False, rows=registrations)
            for r in rows:
                cid = r['configuration_id']
                feed.cost.observe({}, dict(r['allocations'][0], configuration_id=cid))
            return feed
        feed = start(engine)
        live.update(wait='LIVE_COMPILE_MEMORY_WAIT', compile_memory_bytes=100 << 30)
        feed.poll(set(),set())
        assert not calls
        live.update(wait='NO_READY_DEMAND', compile_memory_bytes=1)
        feed.poll(set(),set())
        assert not calls
        live.update(compile_memory_bytes=100 << 30)
        feed.poll(set(),set())
        assert calls == ['STRICT_CLOSURE']
        job, = feed.jobs.values()
        report = executor.hosts['local']['resource_report']
        allowed = DistributedExecutor._screen_dispatch_allowed
        assert not allowed(executor, dict(job_id=job), report)
        live['cost_screen_jobs'] = [job]
        assert allowed(executor, dict(job_id=job), report)
        engine.close()
        engine = AutoScreen(tmp_path,executor,settings,plan,None)
        feed = start(engine)
        # Reap while the normal queue is busy. Never issue during that window.
        executor.state.tasks.queued_q3 = {'regular'}
        feed.poll(set(),set())
        assert not feed.running and len(engine.accepted) == 1
        executor.state.tasks.queued_q3.clear()
        feed.poll(set(),set())
        assert calls == ['STRICT_CLOSURE']  # No registered price yet
        for cid in data:
            registrations[cid] = dict(price_axes=[dict(m=0,axis=ax,kind='MODEL',unit_price_RZ=100,
                price_evidence=dict(path='model.json',sha256='a'*64)) for ax in 'XY'])
        for _ in range(6):
            feed.poll(set(),set())
        assert not feed.disabled and not feed.running
        assert len(calls)==budget and len(engine.accepted)==budget
        assert not (engine.directory/'HANDOFF.jsonl').exists()
        engine.initialize(data,registrations,dict(PR_DF=dict(by_configuration=rows)))
    else:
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


def attach_offer(executor):
    executor.invocation = 'active'
    executor._offer_fresh = lambda _: True
    executor.state.tasks = SimpleNamespace(queued_revision=15, queued_q3={})
    live = dict(wait='NO_READY_DEMAND', jobs=[], free_bytes=200, guard_bytes=100,
                observed_cpu_cores=1, available_cpu=7, occupied=1, offer_bounds=dict(launch=4, admission=5))
    report = dict(feedback=dict(controller_invocation='active', screen_revision=15), pbs_live_headroom=live)
    executor.hosts = dict(local=dict(capacity=8, accepting_new_jobs=True, resource_report=report))
    executor.log = lambda **kw: None
    return live


def test_launch_requires_current_capacity_and_empty_normal_queue():
    executor = SimpleNamespace(state=SimpleNamespace())
    live = attach_offer(executor)
    assert spare_launches(executor) == 3
    live['wait'] = 'LIVE_COMPILE_MEMORY_WAIT'
    assert spare_launches(executor) == 3
    for name, value in (('wait','CPU_CAPACITY_WAIT'),('available_cpu',1),('free_bytes',100),
                        ('jobs',['normal']),('offer_bounds',dict(launch=1,admission=5))):
        old = live[name]
        live[name] = value
        assert not spare_launches(executor)
        live[name] = old
    executor.state.tasks.queued_revision += 1
    assert not spare_launches(executor)
    executor.state.tasks.queued_revision -= 1
    executor._offer_fresh = lambda _:False
    assert not spare_launches(executor)


def test_continuation_adds_only_screen_and_preserves_preparation_profiles(tmp_path, monkeypatch):
    from copy import deepcopy
    from test_rpe_pbs_offline import independent_fixture
    from trottertracks import rpe_pbs_offline as offline
    from trottertracks.rpe_preparation_worker import select_preparation_profile
    plan = independent_fixture(tmp_path/'run')
    unit = offline.pbs_units(plan)[0]
    fixed = offline.restrict_round(plan, offline.unit_members(plan, unit))
    fixed['executor']['distributed']['host_stage_capabilities'] = {'pbs0':['q3','signal','compile','audit']}
    fixed['hchain'] = plan['round']['hchain'] = dict(case_ids=['c'], plan={'sha256':'a'*64},
                                                     provider_source={'commit':'b'*40})
    monkeypatch.setattr(offline,'restrict_round',lambda *_:deepcopy(fixed))
    part = tmp_path/'independent-search/parts'/unit['id']
    part.mkdir(parents=True)
    stages = ['compile','audit','signal']
    profile = dict(host_id='pbs0', slots=4, dp_workers=2, root='/fixed', slot_policy={},
                   preparation_profiles=[dict(stage=s,provider='HCHAIN_SCOPED',profile=dict(host_id='pbs0'))
                                         for s in stages],
                   pbs=dict(worker_root=str(ROOT), worker_source='a'*40))
    offline.select_common_controller(profile)
    search = object.__new__(offline.OfflineSearch)
    search.plan, search.profile, search.independent, search.claim = plan, profile, True, None
    search.environment = {}
    search._entry = lambda: tmp_path/'entry.py'
    search._recover_fixed_input_failure = lambda *_: None
    search._controller_command = lambda _: ['artificial']
    search.popen = lambda *args, **kwargs: SimpleNamespace()
    def start():
        assert search._start_part(part, unit, 4)
        return json.loads((part/'ROUND.json').read_text())
    old = start()
    option = dict(plan_sha256='a'*64, budget=5, actions=['TERMINAL'],risk_view='/risk', parallel_terminal=True)
    profile['pbs']['offline_phase1_screening'] = option
    new = start()
    assert start() == new
    # An already-screening RUN could have the right worker but a stale stage list.
    stale = deepcopy(new)
    stale['executor']['distributed']['host_stage_capabilities']['local'].remove('determination')
    (part/'ROUND.json').write_text(json.dumps(stale))
    profile['pbs']['phase1_screening_release'] = dict(worker_root=str(ROOT), worker_source='a'*40)
    profile['pbs']['worker_source'] = 'd'*40
    assert start() == new
    from trottertracks.rpe_optimizer_concurrent import DistributedExecutor
    dist = new['executor']['distributed']
    req = dict(preparation=dict(stage='determination', provider='HCHAIN_DETERMINATION'))
    assert DistributedExecutor._host_supports_stage(SimpleNamespace(distributed=dist), 'local', req)
    assert dist['host_stage_capabilities']['local'].pop() == 'determination'
    assert not DistributedExecutor._host_supports_stage(SimpleNamespace(distributed=dist), 'local', req)
    assert new['hchain'].pop('phase1_screening') == option
    def workers(spec):
        d = spec['executor']['distributed']
        return d['local_worker'], d['preparation_profiles']['local']
    for a,b in zip(workers(old),workers(new)):
        for stage in stages:
            req = dict(preparation=dict(stage=stage,provider='HCHAIN_SCOPED',source={'commit':'b'*40}))
            assert select_preparation_profile(a,req) == select_preparation_profile(b,req)
        assert b['preparation_profiles'].pop()['stage'] == 'determination'
    assert new == old
    option['budget'] += 1
    with pytest.raises(ValueError,match='continued screening policy'):
        start()


def test_parallel_stop_rollover_budget_and_isolated_failure(tmp_path):
    import sqlite3
    data = cases('bad','ok','later')
    state = SimpleNamespace(failure=None, stop=False, rollover=False)
    sent, answers = [], {}
    def submit(request, **kw):
        assert kw['_screen_ready']()
        if not sent:
            sent.append('busy')
            raise sqlite3.OperationalError('database is locked')
        sent.append('issued')
        return 'job'
    executor = SimpleNamespace(state=state, _user_stop_requested=lambda:state.stop,
        artifact_cache=SimpleNamespace(put=lambda _:None),
        preparation_result=lambda *a,**kw:answers.get('job'), submit_preparation=submit)
    attach_offer(executor)
    settings = dict(plan=dict(sha256='p'),provider_source=dict(commit='1'*40,files={}),assets=dict(files={}),
                    phase1_screening=dict(plan_sha256='p',actions=['TERMINAL'],budget=2,parallel_terminal=True))
    engine = AutoScreen(tmp_path,executor,settings,dict(owner='fixture'),None)
    feed = ParallelTerminal(engine,data.values(),lambda:state.rollover)
    for cid in data:
        a = dict(row(cid,1)['allocations'][0], configuration_id=cid)
        feed.heads.observe(a)
        d = tmp_path/a['job']
        d.mkdir()
        req = dict(request_id=cid,method='PR_DF',route={},configuration_id=cid,N_X=[1],N_Y=[1])
        prior = dict(request_id='mismatch' if cid=='bad' else cid, status='INCONCLUSIVE',MSE_lower=0,MSE_upper=2000)
        (d/'REQUEST.json').write_text(json.dumps(req))
        (d/'OUTCOME.json').write_text(json.dumps(prior))
    for key in ('stop','rollover'):
        setattr(state,key,True)
        feed.poll(set(),set())
        assert not sent
        setattr(state,key,False)
    feed.poll(set(),set())
    assert sent == ['busy'] and len(feed.held)==1 and not feed.disabled
    feed.poll(set(),set())
    assert len(feed.running)==1 and sent==['busy','issued']
    answers['job'] = dict(status='PREPARATION_COMPLETE',artifacts={})
    state.rollover=True
    feed.poll(set(),set())
    assert feed.running
    state.rollover=False
    feed.poll(set(),set())
    assert len(feed.held)==2 and not feed.running and not feed.disabled
    assert sent==['busy','issued'] and not (engine.directory/'HANDOFF.jsonl').exists()
    engine.close()


def test_retry_parallel_initialization_and_recheck_at_reservation(tmp_path, monkeypatch):
    import errno
    import rpe_hchain_auto_screen as screen
    executor = SimpleNamespace(state=SimpleNamespace(failure=None), _user_stop_requested=lambda:False,
                               artifact_cache=SimpleNamespace(put=lambda _:None))
    attach_offer(executor)
    sent = []
    def submit(request, **options):
        # Normal work appeared after the packet was assembled.
        executor.state.tasks.queued_q3['q3'] = True
        if not options['_screen_ready']():
            return None
        sent.append(request)
        return 'job'
    executor.submit_preparation = submit
    settings = dict(plan=dict(sha256='p'),provider_source=dict(commit='1'*40,files={}),assets=dict(files={}),
                    phase1_screening=dict(plan_sha256='p',actions=['TERMINAL'],budget=2,parallel_terminal=True))
    path = tmp_path/'c1'
    path.mkdir()
    req = dict(request_id='c',method='PR_DF',route={},configuration_id='c',N_X=[1],N_Y=[1])
    prior = dict(request_id='c',status='INCONCLUSIVE',MSE_lower=0,MSE_upper=2000)
    (path/'REQUEST.json').write_text(json.dumps(req))
    (path/'OUTCOME.json').write_text(json.dumps(prior))
    def fail_once(*args):
        monkeypatch.setattr(screen,'AutoScreen',AutoScreen)
        raise OSError(errno.EIO,'mock NFS error')
    monkeypatch.setattr(screen,'AutoScreen',fail_once)
    with screen.parallel_session(tmp_path,executor,settings,dict(owner='fixture'),None,
                                 cases('c').values(),lambda:False) as parallel:
        parallel.heads.observe(dict(row('c',1)['allocations'][0],configuration_id='c'))
        parallel.poll(set(),set())
        assert not parallel.disabled and parallel.engine is None
        parallel.poll(set(),set())
        assert parallel.engine and not parallel.running and not sent and 'c' in parallel.heads.ready
        with parallel.engine.wave.connection() as db:
            assert not db.execute('SELECT 1 FROM work').fetchone()
    assert not executor.parallel_terminal


@pytest.mark.parametrize('scenario', ['cancelled', 'unreserved', 'new_head'])
def test_resume_with_outstanding_terminal_and_changed_head(tmp_path, scenario):
    from functools import partial
    from trottertracks.rpe_optimizer_concurrent import DistributedExecutor
    sent = []
    executor = SimpleNamespace(state=SimpleNamespace(failure=None), _user_stop_requested=lambda:False,
        preparation_pending={'owner':{}}, preparation_holds={}, _preparation_probe_hold=lambda _:None,
        store=SimpleNamespace(row=lambda job:dict(state='CANCELLED') if scenario=='cancelled' else None))
    executor.preparation_result = partial(DistributedExecutor.preparation_result, executor)
    settings = dict(plan=dict(sha256='p'), phase1_screening=dict(plan_sha256='p',actions=['TERMINAL'],budget=4))
    def start(rows):
        engine = AutoScreen(tmp_path,executor,settings,dict(owner='fixture',scope=dict(price_paths=8)),None)
        engine.initialize(cases('c'),{},dict(PR_DF=dict(by_configuration=rows)))
        engine.backend.submit = lambda rid,a:sent.append(rid) or 'owner'
        return engine
    engine = start([row('c',2)])
    assert engine.tick(2) and len(sent)==1
    engine.close()
    current = row('c',2)
    if scenario=='new_head':
        current['allocations'] += row('c',1)['allocations']
    engine = start([current])
    # A pending readiness probe can still qualify the original owner.
    assert engine.tick(2) and len(sent)==1
    if scenario!='new_head':
        executor.preparation_pending.clear()
        assert executor.preparation_result('owner') is None
        assert not engine.tick(2)
        assert engine.status['technical_holds']==1 and engine.status['status']=='INPUT_HOLD'
        assert not engine.accepted and len(sent)==1
    engine.close()


def test_resume_defers_nonterminal_owners_and_rechecks_offer(tmp_path):
    from trottertracks.rpe_optimizer_concurrent import DistributedExecutor
    polled = []
    executor = SimpleNamespace(state=SimpleNamespace(failure=None), _user_stop_requested=lambda:False,
                               preparation_result=lambda job,**kw:polled.append(job))
    attach_offer(executor)
    settings = dict(plan=dict(sha256='p'), phase1_screening=dict(plan_sha256='p',actions=KINDS,budget=3))
    engine = AutoScreen(tmp_path,executor,settings,dict(owner='fixture'),None)
    with engine.wave.connection() as db:
        for kind in ('PRICE','STRICT_CLOSURE','TERMINAL'):
            action = dict(id=kind, kind=kind, configuration_id='c', allocation='a')
            db.execute("INSERT INTO work(id,cohort,allocation,status,job,request) VALUES(?,?,?,'SUBMITTED',?,?)",
                       (kind,'PR_DF/0','a',kind+'-job',json.dumps(action)))
    feed = ParallelTerminal(engine,cases('c').values(),lambda:False)
    feed.poll(set(),set())
    assert polled==['TERMINAL-job'] and not feed.disabled
    assert not feed.room()  # Both deferred owners still consume the shared budget.
    report = executor.hosts['local']['resource_report']
    allowed = DistributedExecutor._screen_dispatch_allowed
    for kind in ('PRICE','STRICT_CLOSURE','TERMINAL'):
        job = dict(job_id=kind+'-job')
        assert allowed(executor,job) == allowed(executor,job,report) == (kind=='TERMINAL')
    executor.state.tasks.queued_revision += 1
    assert not allowed(executor,dict(job_id='TERMINAL-job'),report)
    assert len(engine.collect())==3  # All owners remain available to the idle phase.
    engine.close()


def test_only_cost_owners_restore_when_parallel_terminal_disabled(tmp_path):
    executor = SimpleNamespace(state=SimpleNamespace(failure=None), _user_stop_requested=lambda:False)
    attach_offer(executor)
    settings = dict(plan=dict(sha256='p'), phase1_screening=dict(
        plan_sha256='p', actions=KINDS, parallel_cost=True, budget=4))
    engine = AutoScreen(tmp_path,executor,settings,dict(owner='fixture'),None)
    with engine.wave.connection() as db:
        for rid,kind,prior in [('prior','PRICE',None),('leaf','TERMINAL','["0x1","0x1"]'),
                               ('early','PRICE',json.dumps(dict(peak=17<<30)))]:
            action = dict(id=rid,kind=kind,configuration_id='c',allocation='a',physical_id='c')
            db.execute("INSERT INTO work VALUES(?,?,?,'SUBMITTED',?,?,?)",
                       (rid,'PR_DF/0','a',rid+'-job',json.dumps(action),prior))
    # Skip the ordinary loop on restart. Direct entry to the final pass
    # must still have the retired owner's inputs and its peak reservation.
    engine.close()
    feed = ParallelTerminal(None, cases('c').values(), lambda:False, executor=executor,
                            factory=lambda:AutoScreen(tmp_path,executor,settings,dict(owner='fixture'),None))
    engine = feed.ensure_engine()
    assert feed.ensure_engine() is engine
    assert feed.deferred == 2
    assert executor.parallel_terminal_jobs == {'early-job'}
    assert executor.parallel_cost_bytes == {'early-job':17<<30}
    engine.initialize({}, {}, {})
    assert not engine.cases and 'c' in engine.backend.cases
    engine.close()


@pytest.mark.parametrize('kind', ['STRICT_CLOSURE', 'PRICE'])
def test_final_owner_blocks_parallel_alias_after_restart(tmp_path, kind):
    data = cases('retired', 'new')
    for c in data.values():
        c['rounds'][0]['id'] = 'shared'
    executor = SimpleNamespace(state=SimpleNamespace(failure=None), _user_stop_requested=lambda:False)
    live = attach_offer(executor)
    live['compile_memory_bytes'] = 100 << 30
    settings = dict(plan=dict(sha256='p'), phase1_screening=dict(
        plan_sha256='p', actions=KINDS, parallel_cost=True, budget=4))
    engine = AutoScreen(tmp_path,executor,settings,dict(owner='fixture', scope=dict(price_paths=8)),None)
    owner = dict(id='old',configuration_id='retired',allocation='a',kind=kind)
    if kind == 'PRICE':
        owner.update(physical_id='shared')
    else:
        owner.update(physical_rounds=['shared'],rounds=['0'])
    with engine.wave.connection() as db:
        db.execute("INSERT INTO work VALUES(?,?,?,'SUBMITTED',?,?,NULL)",
                   ('old','PR_DF/0','a','old-job',json.dumps(owner)))
    sent = []
    engine.backend.submit = lambda rid, a: sent.append(a['kind']) or 'duplicate'
    feed = ParallelTerminal(engine,data.values(),lambda:False)
    for axis in 'XY':
        engine.prices.current['shared',axis] = dict(stage='P1', point=100)
    proof = {'0':dict(status='WITHIN_STRICT_TOLERANCE')} if kind == 'PRICE' else {}
    feed.cost.observe(dict(signal_closure=proof),dict(row('new',1,PASS)['allocations'][0],configuration_id='new'))
    feed.poll(set(),{'retired'})
    assert not feed.disabled and feed.deferred == 1 and sent == []
    engine.close()


def fixed_screen(tmp_path, **options):
    cache, queue = {}, {}
    from trottertracks.rpe_q3_store import digest as request_digest

    def submit(request, **kwargs):
        request = normalize_preparation_request(request)
        job = request['request_id']
        assert job not in queue
        queue[job] = dict(state='QUEUED', attempt_id=None, request=request, request_sha256=request_digest(request))
        return job

    store = SimpleNamespace(unstarted_determinations=lambda:list(queue), row=queue.get)
    executor = SimpleNamespace(state=SimpleNamespace(failure=None), _user_stop_requested=lambda:False,
        artifact_cache=SimpleNamespace(put=cache.update, read_verified_bytes=lambda k:base64.b64decode(cache[k])),
        submit_preparation=submit, preparation_result=lambda *a,**kw:None, store=store, log=lambda **kw:None)
    settings = dict(plan=dict(sha256='p'),provider_source=dict(commit='1'*40,files={}),assets=dict(files={}),
                    phase1_screening=dict(plan_sha256='p',actions=list(KINDS),budget=4,parallel_terminal=True,**options))
    case = cases('a')
    original = tmp_path/'jobs/PR_DF/a1'
    original.mkdir(parents=True)
    request = dict(configuration_id='a',method='PR_DF',N_X=[1],N_Y=[1],request_id='a1',route={})
    (original/'REQUEST.json').write_text(json.dumps(request))
    prior = dict(request_id='a1',status='INCONCLUSIVE',MSE_lower=0,MSE_upper=2000)
    (original/'OUTCOME.json').write_text(json.dumps(prior))
    owner = dict(method='PR_DF',request=request,request_sha256=request_digest(request),state='ACCEPTED',adopted_epoch=1)
    store.row = lambda job: owner if job=='a1' else queue.get(job)
    def start():
        engine = AutoScreen(tmp_path,executor,settings,dict(owner='test',scope=dict(price_paths=8)),None)
        engine.initialize(case,{},dict(PR_DF=dict(by_configuration=[row('a',1)])))
        return engine
    return start, queue, executor, owner


@pytest.mark.parametrize('problem', ['none','attempt','identity','held'])
def test_queue_handoff_requires_unstarted_identical_owner(tmp_path, problem):
    start, queue, _, _ = fixed_screen(tmp_path)
    engine = start()
    assert engine.tick(1)
    job, = queue
    with engine.wave.connection() as db:
        if problem == 'held':
            db.execute("UPDATE work SET status='TECHNICAL_HOLD'")
        else:
            db.execute('DELETE FROM work')  # crash after reserve, before recording ownership
    engine.close()
    if problem=='attempt':
        queue[job]['attempt_id']='t'
    if problem=='identity':
        queue[job]['request_sha256']='bad'
    for i in range(2):
        engine = start()
        feed = ParallelTerminal(engine, cases('a').values(),lambda:False)
        assert list(feed.jobs.values()) == ([job] if problem=='none' else [])
        if problem=='none':
            assert list(engine.backend.upper.values())==[2000]
            assert engine.tick(1)
        engine.close()
    assert list(queue)==[job]


@pytest.mark.parametrize('valid', [True,False])
def test_requalify_unreserved_legacy_only_once(tmp_path, valid):
    start, queue, _, owner = fixed_screen(tmp_path)
    engine = start()
    cohort, a = check(cases('a'),[row('a',1)],{})[0][0]
    engine.record_owner(cohort,a,None,None)
    engine.close()
    if not valid:
        owner['adopted_epoch']=None
    engine = start()
    feed = ParallelTerminal(engine,cases('a').values(),lambda:False)
    assert not feed.held
    assert engine.tick(1) is valid
    with engine.wave.connection() as db:
        status, prior = db.execute('SELECT status,result FROM work').fetchone()
    assert status==('SUBMITTED' if valid else 'TECHNICAL_HOLD')
    if not valid:
        assert 'adopted source' in json.loads(prior)['detail']
    engine.close()
    owner['adopted_epoch']=1
    engine = start()
    assert engine.tick(1) is valid
    assert len(queue)==int(valid)
    engine.close()


def test_raw_bound_canonical_bytes(tmp_path):
    from trottertracks.rpe_method_optimizer import _outcome_int
    start, *_ = fixed_screen(tmp_path)
    engine = start()
    raw = b'{"action":{},"outcome":{"MSE_upper":{"denominator":1,"numerator":1'+b'0'*10000+b'}}}'
    assert engine.backend.serialize(json.loads(raw,parse_int=_outcome_int)) == raw
    engine.close()


def resolved(cid):
    item = dict(physical_id=cid, raw_corrected_independent_propagation=True,
                numerical=dict(closure=0.), signal=dict(allowance_evidence=dict(raw_corrected_vector_closure=0.)))
    return (dict(kind='STRICT_CLOSURE',rounds=['0'],physical_rounds=[cid]),dict(rounds={'0':item}))


def direct_price(n):
    return dict(stage='P4',point=n,lo=n,hi=n,basis=dict(paths=8))


def test_fixed_r_conditional_price_requires_anchors_and_confirmed_leader(tmp_path):
    from trottertracks.rpe_phase1_model import load_model
    def save(name, data):
        raw=json.dumps(data).encode()
        (tmp_path/name).write_bytes(raw)
        return hashlib.sha256(raw).hexdigest()
    design=save('DESIGN.json',dict(plan='p'))
    final=save('FINAL.json',dict(design=design,sources='s',report='r',widths_pp={'2nd/minimum':10,'2nd/tail':None}))
    spec=dict(directory=str(tmp_path),final_sha256=final,groups=['2nd/minimum','2nd/tail'])
    model=load_model(spec,'p')
    assert model['widths']=={'2nd/minimum':Fraction(1,10)}
    with pytest.raises(ValueError):
        load_model(spec,'other')
    data=cases('a','b','d','lead','higher','tie','outside')
    for cid,q in zip(data,[1,2,4,8,64,8,32]):
        data[cid]['rounds'][0].update(system='H4',q=q,K=2,actual_step=dict(numerator=1,denominator=2))
    rows=[row(k,9 if k=='lead' else 11 if k=='tie' else 3 if k=='higher' else 1,
              PASS if k=='lead' else 'INCONCLUSIVE') for k in data]
    prices={(cid,ax):direct_price(q) for cid,q in zip('abd',[1,2,4]) for ax in 'XY'}
    def evaluate(done, policy=model):
        jobs, result, counts = plan_checks(data,rows,prices,done,actions=KINDS,paths=8,threshold=Fraction(1,4),
                                          model=policy,p4_mode='DEFER')
        assert all(j['kind']!='PRICE' for _,j in jobs)
        assert not result['incumbents']
        return {a['configuration_id']:a for a in result['details'].values()}
    assert evaluate([])['higher']['reason']=='PENDING'
    done=[resolved('lead')]
    r=evaluate(done)
    assert r['higher']['reason']=='PRICE_MODEL_CONDITIONAL'
    assert r['higher']['conditional']['leader']==r['lead']['allocation']
    assert r['higher']['mse']=='INCONCLUSIVE' and r['higher']['cost']['direct_upper'] is None
    assert r['tie']['conditional']['lo']==r['lead']['conditional']['hi']
    assert r['tie']['reason']==r['outside']['reason']=='PENDING'
    assert evaluate(done,None)['higher']['reason']=='PENDING'
    prices['a','X']['basis']['paths']=7
    assert evaluate(done)['higher']['reason']=='PENDING'
    prices['a','X']['basis']['paths']=8
    data['higher']['rounds'][0]['R_outer']=2
    assert evaluate(done)['higher']['reason']=='PENDING'


def test_price_impact_gate_and_legacy_worker(tmp_path):
    from trottertracks.rpe_phase1_screening import PRICE_WORKER, worker_files, compatible_screening
    data=cases('a','b')
    rows=[row('a',1,PASS),row('b',2)]
    prices={('a',ax):direct_price(10) for ax in 'XY'}
    prices.update({('b',ax):dict(stage='P1',point=20) for ax in 'XY'})
    for minimum in (1,2):
        jobs,_,_=plan_checks(data,rows,prices,[resolved('a')],actions=KINDS,paths=8,
                             threshold=1,p4_mode='IMPACT',p4_min_affected=minimum)
        assert sum(j['kind']=='PRICE' for _,j in jobs)==int(minimum==1)
    assert PRICE_WORKER in worker_files(ROOT)
    assert PRICE_WORKER not in worker_files(ROOT, ('STRICT_CLOSURE','TERMINAL'))
    assert compatible_screening({'budget':3}, {'budget':3,'p4_mode':'DEFER'})
    assert not compatible_screening({'budget':3,'p4_mode':'DEFER'}, {'budget':3,'p4_mode':'IMPACT'})
    start, _, executor, _=fixed_screen(tmp_path)
    executor.distributed=dict(local_worker=dict(preparation_profiles=[]))
    engine=start()
    assert engine.price_worker_pending and engine.comparison['p4_mode']=='DEFER'
    engine.close()


def test_price_native_event_roundtrip(tmp_path,monkeypatch):
    import lzma
    import run_rpe_phase1_price_worker as worker
    import run_rpe_phase1_screen_worker as screen
    native=SimpleNamespace(to_dict=lambda:dict(phase=3))
    events=[[native,dict(angle=2),native],[]]
    monkeypatch.setattr(screen,'execute',lambda *args:dict(receipts=[dict(events=events,index=2)]))
    packet=tmp_path/'packet'
    packet.write_text(json.dumps(dict(action=dict(kind='PRICE'))))
    worker.main(packet,None,None,None,tmp_path)
    item,=json.loads((tmp_path/'DECISION_RESULT.json').read_bytes())['receipts']
    archive=item['events']
    raw=base64.b64decode(archive['inline_json_xz'])
    assert archive['sha256']==hashlib.sha256(raw).hexdigest() and archive['size_bytes']==len(raw)
    assert json.loads(lzma.decompress(raw))==[[dict(phase=3),dict(angle=2),dict(phase=3)],[]]


def test_external_calibration_bound_to_final_sources(tmp_path):
    from trottertracks.rpe_phase1_model import estimates, load_model
    def save(name, data):
        raw=json.dumps(data).encode()
        (tmp_path/name).write_bytes(raw)
        return hashlib.sha256(raw).hexdigest()
    def cell(q):
        return dict(id=str(q),system='H4',method='PR',formula='2nd',K=2,prefix=2,
                    actual_step=dict(numerator=1,denominator=2),R_outer=1,q=q)
    anchors={str(q):cell(q) for q in (1,2,4)}
    design=save('DESIGN.json',dict(plan='p',groups=[dict(cells=anchors)]))
    sources={f'{pid}-{i}':hashlib.sha256(f'{pid}/{i}'.encode()).hexdigest() for pid in anchors for i in range(8)}
    final=save('FINAL.json',dict(design=design,sources=save('sources.json',sources),report='r',
                                 widths_pp={'2nd/minimum':5}))
    paths={pid:[dict(sha256=sources[f'{pid}-{i}'],X=int(pid),Y=2*int(pid)) for i in range(8)] for pid in anchors}
    spec=dict(directory=str(tmp_path),final_sha256=final,groups=['2nd/minimum'],
              calibration_sha256=save('CALIBRATION.json',dict(design=design,paths=paths)))
    model=load_model(spec,'p')
    intervals, evidence=estimates({'c':dict(method='PR_DF',rounds=[cell(8)])},{},model)
    assert intervals['8','X']==(Fraction(38,5),Fraction(42,5))
    assert intervals['8','Y']==(Fraction(76,5),Fraction(84,5))
    assert evidence['8']['anchors']==['1','2','4']
    paths['1'][0]['sha256']='different'
    spec['calibration_sha256']=save('CALIBRATION.json',dict(design=design,paths=paths))
    with pytest.raises(ValueError,match='calibration path'):
        load_model(spec,'p')


def test_missing_model_falls_back_and_preserves_direct(tmp_path):
    start, *_=fixed_screen(tmp_path,fixed_r_model=dict(directory=str(tmp_path),final_sha256='0'*64,
                                                       groups=['2nd/minimum']),p4_mode='DEFER')
    engine=start()
    assert engine.model_error and engine.tick(1)
    assert engine.status['p4_mode']=='DEFER'
    engine.close()


def test_resume_reconnects_diagnosed_pre_reservation_gap(tmp_path):
    # A readiness probe can become a reservation after the submitter loses its reply.
    start, queue, executor, _ = fixed_screen(tmp_path)
    reserve = executor.submit_preparation
    def lost_reply(*args, **kwargs):
        reserve(*args, **kwargs)
        raise RuntimeError('reply lost')
    executor.submit_preparation = lost_reply
    engine = start()
    assert not engine.tick(1)
    job, = queue
    engine.close()
    engine = start()
    feed = ParallelTerminal(engine,cases('a').values(),lambda:False)
    assert list(feed.jobs.values()) == [job]
    assert not feed.held and not engine.backend.holds
    assert engine.tick(1)
    engine.close()


def test_resume_terminal_after_selector_retired_input(tmp_path):
    start, queue, executor, _ = fixed_screen(tmp_path)
    engine = start()
    assert engine.tick(1)
    job, = queue
    engine.close()
    engine = AutoScreen(tmp_path, executor, engine.backend.settings, engine.plan, None)
    engine.initialize({}, {}, {})
    with engine.wave.connection() as db:
        action = json.loads(db.execute("SELECT request FROM work").fetchone()[0])
    executor.preparation_result = lambda *a, **kw: dict(status='PREPARATION_COMPLETE',
                                                        artifacts={'DECISION_RESULT.json':'key'})
    executor.artifact_cache.read_verified_bytes = lambda _: json.dumps(dict(request_id=action['id'],
        allocation=action['allocation'], evaluator=action['evaluator'],
        terminal_version=action['terminal_version'], lower=0)).encode()
    adopted = []
    executor.adopt_preparation = adopted.append
    assert not engine.tick(1)
    assert adopted == [job] and action['id'] in engine.accepted
    engine.close()


@pytest.mark.parametrize('fault', ['evaluator', 'indices', 'busy', 'retired'])
def test_p4_validate_before_publication_and_retry_same_owner(tmp_path, fault):
    import sqlite3
    start, queue, executor, _ = fixed_screen(tmp_path)
    engine = start()
    engine.plan['compiler'] = 'compiler'
    data = cases('a')
    rows = [row('a',1,PASS)]
    cohort, a = check(data, rows, {}, [resolved('a')])[0][0]
    assert a['kind']=='PRICE'
    job = engine.issue(cohort, a)
    assert job in queue
    if fault == 'retired':
        engine.close()
        engine = AutoScreen(tmp_path,executor,engine.backend.settings,engine.plan,None)
        engine.initialize({}, {}, {})
    items = [dict(owner='test', candidate=data['a']['rounds'][0], index=i, compiler='compiler',
                  cohort='H6_SCOPE_test', preparation_hash='0'*64, axes={ax:dict(rz=10) for ax in 'XY'})
             for i in range(8)]
    if fault == 'indices':
        items.append(dict(items[0],index=8))
    receipt = dict(request_id=a['id'], allocation=a['allocation'], location='local', receipts=items,
                   evaluator='wrong' if fault=='evaluator' else a['evaluator'])
    raw = json.dumps(receipt).encode()
    key = hashlib.sha256(raw).hexdigest()
    executor.artifact_cache.put({key:base64.b64encode(raw)})
    executor.preparation_result = lambda *args, **kw: dict(status='PREPARATION_COMPLETE',
                                                            artifacts={'DECISION_RESULT.json':key})
    adopted = []
    def adopt(j):
        if fault=='busy' and not adopted:
            adopted.append('busy')
            raise sqlite3.OperationalError('database is locked')
        adopted.append(j)
    executor.adopt_preparation = adopt
    if fault in ('evaluator','indices'):
        with pytest.raises(ValueError):
            engine.collect()
        assert not engine.prices.current and not adopted
        assert not (engine.directory/'prices').exists()
    else:
        if fault=='busy':
            assert engine.collect()==[a]
            assert not engine.prices.current
            with engine.wave.connection() as db:
                assert db.execute('SELECT status FROM work').fetchone()==('SUBMITTED',)
            engine.close()
            engine = start()
            engine.plan['compiler'] = 'compiler'
        assert engine.collect()==[]
        if fault == 'retired':
            assert 'a' not in engine.cases and 'a' not in engine.backend.cases
        assert adopted.count(job)==1 and len(queue)==1 and a['id'] in engine.accepted
        assert engine.prices.current['a','X']['basis']['paths']==8
    engine.close()
