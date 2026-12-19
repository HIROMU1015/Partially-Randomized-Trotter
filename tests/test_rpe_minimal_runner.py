"""Artificial process and NFS protocol tests. No scientific calculation is run."""
import json
import os
import signal
import shutil
import subprocess
import sys
import time
import tempfile
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from trottertracks.rpe_minimal_local import local_dir, stage_inputs
from trottertracks.rpe_minimal_import import imported, scientific_key
from trottertracks.rpe_minimal_store import (append, decision, interval, publish, read, replace,
                                             result_path, Streams)
from trottertracks.rpe_minimal_planner import Answers, Planner
from trottertracks.rpe_minimal_worker import identity, Worker


BODY = """
from pathlib import Path
import json, time, os, subprocess, sys
r=json.loads(Path('REQUEST.json').read_text())
child=subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)'])
Path(r['log']).open('a').write('%s %s %s\\n'%(r['case'], os.getpid(), child.pid))
time.sleep(r['delay'])
child.kill()
child.wait()
Path('OUTCOME.json').write_text(json.dumps(dict(status='OK', calls=1, depth=r['case'])))
"""


def wait_for(fn, timeout=20):
    start = time.monotonic()
    while time.monotonic()-start < timeout:
        if value := fn():
            return value
        time.sleep(.03)
    raise AssertionError(f'timeout: {fn}')


def fixture(root, durations=(.05,), nodes=('a',)):
    (root/'scripts').mkdir(parents=True)
    (root/'scripts/run_rpe_optimizer_q3_job.py').write_text(BODY)
    defaults = dict(cpu=1, memory=1024, seconds=10)
    ops = dict(factor=2, grace=10, default=defaults, ahead_seconds=900,
               nodes={n: dict(cpu=1, memory=2**30) for n in nodes})
    tasks = [dict(request=dict(case=i, delay=d, log=str(root/'started'), method='TEST',
                               route=dict(kind='hchain_scoped_q3'), execution_profile={}),
                  priority=[i], **defaults) for i,d in enumerate(durations)]
    replace(root/'OPS.json', ops)
    replace(root/'RUN.json', dict(science_root=str(root), python=sys.executable, views={}, inputs='',
                                  tasks=tasks, max_assignments=3))
    return dict(run=str(root), state='running', version=1, code=str(ROOT), planner='a')


def beat(root, n='a'):
    return read(root/'nodes'/n/'heartbeat.json')


def log(root):
    path = root/'started'
    return [list(map(int, l.split())) for l in path.read_text().splitlines()] if path.exists() else []


def entries(root):
    return list(Streams().tail(root/'index/a.jsonl'))


def test_import_missing_status_counted_without_changing_index(tmp_path):
    stats = {}
    records = [(str(i), 'PR_DF', json.dumps(dict(route={}, N_X=[i])), json.dumps(detail),
                False, i, 1) for i, detail in enumerate(({}, dict(outcome_status='MEETS')))]
    rows, duplicates = imported(records, tmp_path, stats)
    assert not duplicates and [row['outcome_status'] for row in rows] == [None, 'MEETS']
    assert stats['counts'] == [['PR_DF', 'MEETS', 1, 1], ['PR_DF', 'NONE', 1, 1]]


def test_inputs_and_duplicates(tmp_path):
    r = dict(route=dict(kind='preparation'), preparation=dict(stage='compile', outputs=['prices/1-0.json'],
             command=['old'], inputs={'PLAN.json':'1'}))
    newer = dict(r, request_id='new', preparation=dict(r['preparation'], command=['new']))
    assert scientific_key(r) == scientific_key(newer)
    assert scientific_key(r) != scientific_key(dict(r, preparation=dict(r['preparation'], outputs=['prices/1-1.json'])))
    rows, dup = imported([(str(i), 'PREPARATION:compile', json.dumps(r),
                          json.dumps(dict(outcome_status=s)), i==0, i, 1) for i,s in enumerate(
                         ['PREPARATION_FAILED', 'PREPARATION_COMPLETE', 'UNKNOWN'])], tmp_path, {})
    assert len(rows)==len(dup)==1 and rows[0]['outcome_status']=='PREPARATION_FAILED'
    answers = Answers()
    answers.ingest(rows[0])
    assert answers.lookup(r, artifact='absent') is None and scientific_key(r) in answers.pending


def test_first_wins_and_recover(tmp_path):
    root = tmp_path
    fixture(root)
    w = Worker(root, 'a', 1)
    w.tick(dict(run=str(root), state='running', version=1))
    plan = Planner(root)
    plan.tick()
    _, task = next(iter(plan.assigned.values()))
    replace(root/'REQUEST.json', task['request'])
    replace(root/'OUTCOME.json', dict(status='OK', MSE_lower=1, MSE_upper=2))
    publish(root, task, root, {})
    replace(root/'OUTCOME.json', dict(status='OK', MSE_lower=1, MSE_upper=3))
    later = publish(root, task, root, {})
    assert later['difference']['later']['MSE_upper']=='3'
    Worker(root, 'a', 1)
    assert interval(entries(root)[0])==['1','2']
    with (root/'index/a.jsonl').open('ab') as stream:
        stream.write(b'{"invalid":')
    assert len(entries(root)) == 1
    append(root/'index/a.jsonl', later)
    assert len(plan.tick()['differences'])==1
    assert decision(entries(root)[0])['MSE_upper']=='2'


def test_loss_and_cap(tmp_path):
    root = tmp_path
    cfg = fixture(root, nodes=('a','b'))
    now = [0]
    p = Planner(root, clock=lambda: now[0])
    for n in 'ab':
        Worker(root, n, 1).tick(cfg)
    assert p.tick()['assigned']==1
    for i in range(1, 4):
        key, (active, _) = next(iter(p.assigned.items()))
        heartbeat = beat(root,active)
        replace(root/'nodes'/active/'heartbeat.json',
                dict(heartbeat, seq=heartbeat['seq']+1, running=[key]))
        p.tick()
        now[0] += 601
        node = 'ba'[i%2==0]
        Worker(root, node, 1).tick(dict(cfg, state='paused'))
        replace(root/'nodes'/node/'heartbeat.json', dict(beat(root,node), state='running'))
        result = p.tick()
        if i<3:
            assert next(iter(p.assigned.values()))[0]==node
    assert len(result['exhausted'])==1 and not p.assigned


def test_overdue_withdraw_dead_wrapper(tmp_path):
    root = tmp_path
    cfg = fixture(root, [90]*3)
    now = [0]
    w = Worker(root, 'a', 1, clock=lambda: now[0])
    w.tick(cfg)
    p = Planner(root)
    p.tick()
    for i in range(3):
        w.tick(cfg)
        wait_for(lambda: len(log(root))>i)
        _, pid, child = log(root)[i]
        key = next(iter(w.active))
        if i==0:
            now[0] += 31
            w.tick(cfg)
            assert key in w.active and identity(pid) and identity(child)
            assert beat(root)['overdue'] == {key:1}
            assert p.tick()['overdue'] == {'a':{key:1}}
            append(p.inbox('a'), dict(withdraw=[key]))
        elif i==1:
            append(p.inbox('a'), dict(withdraw=[key]))
        else:
            os.kill(w.active[key]['pid'], signal.SIGKILL)
            wait_for(lambda: identity(w.active[key]['pid']) is None)
            w = Worker(root, 'a', 1)
        w.tick(cfg)
        wait_for(lambda: identity(child) is None and identity(pid) is None)
        assert key not in w.active
    assert not entries(root)


def test_memory_and_priority(tmp_path):
    root = tmp_path
    cfg = fixture(root, [.05]*4)
    w = Worker(root, 'a', 1, memory=lambda: 1)
    w.tick(cfg)
    p = Planner(root)
    for item in p.answers.pending.values():
        item.update(seconds=(item['request']['case']+1)*500, priority=[1])
    p.tick()
    assert len(p.assigned)==1
    assert next(iter(p.assigned.values()))[1]['seconds']==2000
    w.tick(cfg)
    assert not w.active and w.errors


def test_worker_gap(tmp_path):
    root = tmp_path
    cfg = fixture(root, [.3,.1])
    w = Worker(root, 'a', 1)
    w.tick(cfg)
    Planner(root).tick()
    w.tick(cfg)
    wait_for(lambda: log(root))
    assert w.tick(dict(cfg, version=2))==75
    wait_for(lambda: all(read(f).get('finished') for f in w.markers.glob('*.json')))
    assert not entries(root)
    w = Worker(root, 'a', 2)
    assert len(entries(root))==1
    wait_for(lambda: (w.tick(dict(cfg,version=2)), len(entries(root))==2)[1])
    assert [r['version'] for r in entries(root)]==[1,2]


def test_planner_kill_and_backlog(tmp_path):
    root = tmp_path
    cfg = fixture(root, [.4, .4, .4])
    ctrl = root/'control.json'
    replace(ctrl, cfg)
    w = Worker(root, 'a', 1)
    w.tick(cfg)
    cmd = [sys.executable, '-B', str(ROOT/'scripts/run_rpe_minimal.py'), 'planner', str(ctrl), 'a', str(root),'1']
    p = subprocess.Popen(cmd)
    try:
        wait_for(lambda: (root/'status.json').exists())
        assert read(root/'status.json')['assigned']==3
    finally:
        p.kill()
        p.wait()
    wait_for(lambda: (w.tick(cfg), len(entries(root)) == 3)[1])
    assert len(log(root))==3
    cfg2 = read(root/'RUN.json')
    start = time.monotonic()
    restarted = Planner(root)
    restarted.answers.offer(dict(cfg2['tasks'][0]['request'], case=7))
    assert restarted.tick()['assigned']==1
    print('planner restart', time.monotonic()-start)
    assert time.monotonic()-start<300


def exercise_owner(root, first, second):
    cfg = fixture(root, [6, 20, .25])
    old_local = os.environ.get('RPE_LITE_LOCAL')
    os.environ['RPE_LITE_LOCAL'] = tempfile.mkdtemp(prefix='owner-test-')
    cfg.update(code=str(first))
    control = root.parent/'control'/'test.json'
    control.parent.mkdir(exist_ok=True)
    replace(control, cfg)
    keeper = subprocess.Popen([sys.executable, '-B', str(first/'scripts/rpe_minimal_keeper.py'),
                               str(control), 'a'])
    times = {}
    def switch(state, **extra):
        assert keeper.poll() is None
        cfg.update(state=state, **extra)
        replace(control, cfg)
        return time.monotonic()
    def state(value):
        return beat(root)['state']==value
    try:
        wait_for(lambda: log(root))
        _, pid, child = log(root)[0]
        t = switch('paused', code=str(second), version=2)
        wait_for(lambda: beat(root)['version']==2)
        times['update'] = time.monotonic()-t
        assert identity(pid) and identity(child)
        wait_for(lambda: len(entries(root))==1)
        assert entries(root)[0]['version']==1
        assert len(log(root))==1
        t = switch('running')
        wait_for(lambda: len(log(root))==2)
        times['unpause'] = time.monotonic()-t
        _, pid, child = log(root)[1]
        t = switch('stopped')
        wait_for(lambda: not identity(pid) and not identity(child) and state('stopped'))
        times['stop'] = time.monotonic()-t
        time.sleep(2.3)
        t = switch('running')
        wait_for(lambda: len(log(root))>=3)
        times['restart'] = time.monotonic()-t
        assert keeper.poll() is None
        print('owner', keeper.pid, 'timings', times, flush=True)
    finally:
        replace(control, dict(cfg, state='stopped'))
        try:
            wait_for(lambda: not list((local_dir(root,'a')/'running').glob('*.json')) and state('stopped'))
            time.sleep(1.2)
        finally:
            keeper.terminate()
            keeper.wait()
            if old_local is None:
                del os.environ['RPE_LITE_LOCAL']
            else:
                os.environ['RPE_LITE_LOCAL'] = old_local
    return times


def test_owner(tmp_path):
    exercise_owner(tmp_path/'test', ROOT, ROOT)


def test_actual_worker_kill(tmp_path):
    root = tmp_path
    cfg = fixture(root,[1.2])
    ctrl = root/'control.json'
    replace(ctrl,cfg)
    cmd = [sys.executable, '-B', str(ROOT/'scripts/run_rpe_minimal.py'), 'worker', str(ctrl), 'a', str(root),'1']
    proc = subprocess.Popen(cmd)
    try:
        wait_for(lambda: (root/'nodes/a/heartbeat.json').exists())
        Planner(root).tick()
        wait_for(lambda: log(root))
    finally:
        proc.kill()
        proc.wait()
    w = Worker(root, 'a', 1)
    assert w.active
    wait_for(lambda: (w.tick(cfg), entries(root))[1])
    assert len(log(root))==1


def test_prefetch_and_cores(tmp_path):
    class Standby:
        def __call__(self, planner):
            pass

        def prefetch_standby(self, planner):
            return self.offers

    cfg = fixture(tmp_path,[1]*3)
    w = Worker(tmp_path,'a',1)
    w.tick(cfg)
    selector = Standby()
    p = Planner(tmp_path, selector=selector)
    head, *selector.offers = list(p.answers.pending.values())
    for item in selector.offers:
        del p.answers.pending[item['key']]
    p.samples.append(('TEST',10,16.8,1024))
    del head['cpu']
    ops = read(tmp_path/'OPS.json')
    ops['resources'] = {'TEST':dict(cpu=2)}
    ops['nodes']['a']['cpu']=2
    replace(tmp_path/'OPS.json',ops)
    default = p.tick()
    assert default['assigned']==1 and default['effective_cores']=={'TEST':1.7}
    assert p.assigned[head['key']][1]['cpu']==1.7
    replace(tmp_path/'OPS.json',dict(ops,prefetch=True))
    assert p.tick()['prefetch']['issued']==2
    p.answers.pending[selector.offers[0]['key']] = selector.offers[0]
    replace(tmp_path/'OPS.json',dict(ops,effective_cores=False))
    simple = p.tick()
    assert simple['prefetch']==dict(issued=2,used=1,withdrawn=1)
    assert simple['effective_cores']=={}


def test_batch_order_cap_and_reservation(tmp_path):
    cfg = fixture(tmp_path,[.1]*9)
    w = Worker(tmp_path,'a',1)
    w.tick(cfg)
    p = Planner(tmp_path)
    ops = read(tmp_path/'OPS.json')
    ops['nodes']['a']['end']=time.time()+500
    replace(tmp_path/'OPS.json',ops)
    for i,item in enumerate(p.answers.pending.values()):
        item.update(priority=[1],seconds=1000 if i==0 else i*50)
    p.tick()
    batch, = Streams().tail(p.inbox('a'))
    assert [v['seconds'] for v in batch['assign']]==[400,350,100]


def test_disk(tmp_path):
    cfg = fixture(tmp_path)
    worker = Worker(tmp_path, 'a', 1)
    worker.tick(cfg)
    plan = Planner(tmp_path)
    next(iter(plan.answers.pending.values()))['disk'] = 2**60
    plan.tick()
    worker.tick(cfg)
    assert next(iter(worker.errors.values()))[1]=='disk'


def test_key_excludes_transport_not_inputs():
    req = dict(method='PR_DF', route=dict(kind='hchain_scoped_q3', price_independent=True),
               N_X=[2], N_Y=[3], configuration_id='a')
    assert scientific_key(req)==scientific_key(dict(req, host_id='node', cost=1, request_id='x'))
    assert scientific_key(req)!=scientific_key(dict(req,N_X=[3]))


def test_delayed_price_and_standby(tmp_path):
    from trottertracks.rpe_minimal_selector import IncrementalSearch
    from trottertracks.rpe_minimal_store import compact
    from trottertracks.rpe_method_optimizer import PASS, FAIL
    fixture(tmp_path, [])
    plan = Planner(tmp_path, selector=IncrementalSearch())
    template = dict(method='FULL_PF', configuration_id='series', expected=dict(M=1),
                    route=dict(kind='hchain_scoped_q3', price_independent=True))
    search = dict(rule='RPE_SCALED_SHOTS_V1', exploratory_cost=True, max_steps_per_method=None,
                  native_hchain_horizons=True, work_conserving_search=True, lookahead=4,
                  scaled_shots=dict(M=[1], adaptive_bounds=False, compare_paper=False,
                                    grid=dict(divisor=4, min_k=-12, max_k=16)))
    plan.record(routes={'series':template}, problem=dict(search=search))
    plan.tick()
    head, = plan.answers.pending.values()
    offers = list(plan.selector.prefetch_standby(plan))
    assert offers
    def complete(task, standby):
        r = task['request']
        row = dict(key=task['key'], kind=r['method'], configuration_id='series',
                   N_X=r['N_X'], N_Y=r['N_Y'], standby=standby,
                   **compact(dict(status=PASS if standby else FAIL, MSE_lower=int(not standby), MSE_upper=int(not standby), scientific_evaluation_calls=1)))
        append(tmp_path/'index/b.jsonl',row)
        return plan.tick()
    complete(offers[0], True)
    assert not plan.answers.adopted and head['key'] in plan.answers.pending
    complete(head, False)
    assert not plan.selector.leaders
    price = dict(methods={'FULL_PF':dict(axes=[dict(unit_price_RZ=1)] * 4)})
    plan.record(prices={'series':price})
    status = plan.tick()
    assert status['leaders']['FULL_PF']['configuration_id']=='series'
    assert status['prefetch']['used']==1
    restarted = Planner(tmp_path, selector=IncrementalSearch())
    assert restarted.tick()['leaders']==status['leaders']


def test_private_input_and_exact_answer(tmp_path):
    from fractions import Fraction
    from trottertracks.rpe_minimal_store import compact
    import hashlib
    digest = hashlib.sha256(b'bytes').hexdigest()
    shared = tmp_path/digest[:2]/digest
    shared.parent.mkdir()
    shared.write_bytes(b'bytes')
    request = dict(route={}, preparation=dict(stage='audit', inputs={'price':digest}))
    staged = stage_inputs(request, tmp_path, tmp_path/'local')
    assert (staged/digest[:2]/digest).read_bytes()==b'bytes'
    assert not staged.joinpath(digest[:2],digest).samefile(shared)
    answers = Answers()
    q3 = dict(route={}, method='FULL_PF', configuration_id='a')
    key = scientific_key(q3)
    row = dict(key=key, kind='FULL_PF', configuration_id='a', **compact(dict(
        status='INCONCLUSIVE', scientific_evaluation_calls=1, MSE_lower=0,
        MSE_upper=dict(numerator='0x8',denominator='0x10'))))
    answers.ingest(row)
    view = answers.method(lambda _: q3)
    assert view.answer_accepted(None)['MSE_upper']==Fraction(1,2)
    assert key not in answers.adopted
    view.answer(None)
    assert key in answers.adopted
    answers.ingest(dict(row, interval_z='broken'))
    assert view.answer(None)['status']=='DISPATCH_PENDING' and key in answers.pending


def test_duplicate_price_values(tmp_path):
    request = dict(route={},preparation=dict(stage='compile',inputs={}))
    task = dict(request=request,kind='PREPARATION:compile',key=scientific_key(request))
    replace(tmp_path/'REQUEST.json',request)
    (tmp_path/'prices').mkdir()
    replace(tmp_path/'OUTCOME.json',dict(status='PREPARATION_COMPLETE',artifacts={'prices/a.json':'x'}))
    for depth in (2, 3):
        replace(tmp_path/'prices/a.json',dict(axes=dict(X=dict(rz=7,metrics=dict(rz_depth=depth)))))
        row = publish(tmp_path,task,tmp_path,{})
    assert row['difference']['later']['price']['artifacts/prices/a.json']['X']['depth']==3
    assert row['price']['artifacts/prices/a.json']['X']['depth']==2


def test_offline_fill(tmp_path):
    from trottertracks.rpe_minimal_import import fill_missing
    row = dict(configuration_id='a', directory=str(tmp_path), outcome_status='INCONCLUSIVE')
    assert fill_missing(row) is None
    replace(tmp_path/'OUTCOME.json',dict(status='INCONCLUSIVE', scientific_evaluation_calls=3,
                                        MSE_lower=0, MSE_upper=1))
    filled = fill_missing(row)
    (tmp_path/'OUTCOME.json').unlink()
    assert interval(filled)==['0','1']
    assert fill_missing(filled) is filled


def test_standby_at_limit(tmp_path):
    class Standby:
        def __call__(self, planner):
            pass

        def prefetch_standby(self, planner):
            return [self.offer]

    cfg = fixture(tmp_path)
    w = Worker(tmp_path,'a',1)
    w.tick(cfg)
    selector = Standby()
    p = Planner(tmp_path, selector=selector)
    _, selector.offer = p.answers.pending.popitem()
    p.limits = 1
    replace(tmp_path/'OPS.json',dict(p.ops,prefetch=True))
    assert p.tick()['assigned']==1
    assert p.tick()['prefetch']==dict(issued=1,used=0,withdrawn=0)
    assert len(p.assigned)==1


def test_local_code_immutable_and_versioned(tmp_path, monkeypatch):
    sys.path.insert(0, str(ROOT/'scripts'))
    try:
        from rpe_minimal_keeper import local_code
    finally:
        sys.path.pop(0)
    source = tmp_path/'shared'
    (source/'scripts').mkdir(parents=True)
    (source/'src').mkdir()
    script = source/'scripts/entry.py'
    monkeypatch.setenv('RPE_LITE_LOCAL', str(tmp_path/'job'))
    cfg = dict(code=str(source),version=1)
    script.write_text('old')
    old = local_code(cfg, 'a')
    script.write_text('new')
    assert local_code(cfg, 'a') == old
    new = local_code(dict(cfg,version=2), 'a')
    assert (old/'scripts/entry.py').read_text() == 'old'
    assert (new/'scripts/entry.py').read_text() == 'new'
    assert local_code(dict(cfg,local_code=False),'a') == source
    assert old.parent == new.parent and new.parent.is_relative_to(tmp_path/'job')


def test_packet_key_and_private_staging(tmp_path):
    import base64
    import hashlib
    from trottertracks.rpe_minimal_loop import Inputs
    packet = b'{"case":"candidate"}'
    sha = hashlib.sha256(packet).hexdigest()
    store = Inputs(tmp_path)
    store.put({sha:base64.b64encode(packet).decode()})
    store.publish()
    prep = dict(stage='determination', inputs={'PHASE2_PACKET.json':sha, 'other':'1'*64})
    req = dict(preparation=prep)
    assert scientific_key(req) == scientific_key(dict(req, request_id='old', action='elsewhere'))
    assert scientific_key(req) != scientific_key(dict(preparation=dict(prep, inputs={'PHASE2_PACKET.json':sha})))
    assert scientific_key(req) != scientific_key(dict(preparation=dict(prep, inputs={'PHASE2_PACKET.json':'2'*64,
                                                                                  'other':'1'*64})))
    (store.root/('1'*64)).write_bytes(b'other')
    private = stage_inputs(req, tmp_path/'empty', tmp_path/'work', store.root)
    assert (private/sha[:2]/sha).read_bytes() == packet


def test_trial_budget_survives_planner_restart(tmp_path):
    control = fixture(tmp_path, [1]*4)
    cfg = read(tmp_path/'RUN.json')
    replace(tmp_path/'RUN.json', dict(cfg, limits=dict(preparation=1, q3=2)))
    Worker(tmp_path, 'a', 1).tick(control)
    for _ in range(2):
        planner = Planner(tmp_path)
        for index in range(3):
            planner.answers.offer(dict(method='HCHAIN', route={}, preparation=dict(
                stage='compile', inputs={'PLAN.json':str(index)})))
        planner.tick()
        assert planner.issued == dict(preparation=1, q3=2)


def test_new_wave_signal_packets_resume(tmp_path, monkeypatch):
    from test_rpe_adaptive_common_driver import fixture as family
    from trottertracks.rpe_minimal_loop import Round
    from trottertracks.rpe_minimal_selector import IncrementalSearch
    from trottertracks import rpe_hchain_schedule as schedule
    import run_rpe_hchain_round as rnd
    plan, provider = family('H4')
    provider.group_key = schedule.group_key
    provider.design_key = schedule.design_key
    monkeypatch.setattr(rnd, 'load_provider', lambda *args:(provider,provider))
    fixture(tmp_path, [])
    cfg = read(tmp_path/'RUN.json')
    replace(tmp_path/'RUN.json', dict(cfg, price_root=str(tmp_path)))
    cases = plan.pop('cases')
    plan['provider_contract'] = None
    settings = dict(provider_directory='provider', provider_source=dict(commit='fixture', files={}),
                    plan=dict(sha256='fixed'), assets={}, batch_sizes=dict(signal=2),
                    matched_pr_price=True, adaptive_price_calibration=True)
    state = dict(cases=cases, plan=plan, round=dict(hchain=settings), models={}, terminal_minima={},
                 adaptive=dict(seed_ids=sorted(c['id'] for c in cases), fixed_plan_sha256='fixed', waves=[]))
    append(tmp_path/'plan/events.jsonl', state)
    for i,case in enumerate(cases):
        name = 'signals/'+case['rounds'][0]['id']+'.json'
        append(tmp_path/'inherited/test.jsonl', dict(key=str(i), kind='PREPARATION:signal',
               outputs=[name], outcome_status='PREPARATION_COMPLETE'))
    planner = Planner(tmp_path)
    r = Round(planner, IncrementalSearch())
    batch = [('compile', cases[0]['rounds'][0], 0)]
    base = dict(plan, adaptive_price_calibration=True)
    assert rnd.preparation_packet(r.plan, batch)[-1] == rnd.preparation_packet(base, batch)[-1]
    results = dict(PR_DF=dict(by_configuration=[dict(configuration_id=c['id'], best=dict(cost=3-i),
                   minimum_status='GRID_MINIMUM_CONFIRMED') for i,c in enumerate(cases)]))
    new = r.adaptive.advance(results)
    assert new
    r.signal_wave()
    key, = r.answers.pending
    task = r.answers.pending[key]
    packet = read(tmp_path/'results/inputs'/task['request']['preparation']['inputs']['PLAN.json'])
    assert packet['adaptive_cases'] == new
    assert task['priority'][:2] == [0, 0] and scientific_key(task['request']) == key
    from trottertracks.rpe_minimal_worker import ordering
    worker = Worker(tmp_path, 'a', 1)
    worker.tick(dict(run=str(tmp_path), state='running', version=1))
    prices = [planner.answers.offer(dict(route={}, preparation=dict(stage='compile', inputs={},
              outputs=[str(i)])), priority=[8, 0, i]) for i in (3, 1)]
    planner.distribute()
    worker.receive()
    expected = [key, *reversed(prices)]
    assert list(worker.queue) == expected
    assert [v['key'] for v in sorted(worker.queue.values(), key=ordering)] == expected
    assert worker.queue[key]['request'] == task['request']
    p = Planner(tmp_path)
    resumed = Round(p, IncrementalSearch())
    resumed.signal_wave()
    assert list(resumed.answers.pending) == [key]
    assert len(resumed.adaptive.waves) == 1
    import hashlib
    import rpe_hchain_q3 as q3
    from trottertracks.rpe_minimal_selector import allocation_request
    p.state['round']['executor'] = {}
    p.run['hchain_proof_storage'] = 'GZIP_JSON_V1'
    def prepared(provider, root, plan, case, **options):
        cid = case['id']
        bundle = {k:dict(json='{}', sha256=hashlib.sha256(b'{}').hexdigest())
                  for k in ('configuration','signal_packet')}
        entry = dict(configuration_id=cid, configuration='CONFIGURATION.json', signal_packet='SIGNALS.json',
                     configuration_sha256=bundle['configuration']['sha256'],
                     signal_packet_sha256=bundle['signal_packet']['sha256'])
        return entry, dict(kind='hchain_scoped_q3', price_independent=True, configurations={cid:bundle})
    monkeypatch.setattr(q3, 'prepared_signals', prepared)
    receipt = dict(key=key, kind='PREPARATION:signal', directory=str(tmp_path),
                   outcome_status='PREPARATION_COMPLETE', outputs=task['request']['preparation']['outputs'])
    p.answers.ingest(receipt)
    resumed.index([receipt])
    resumed.signal_wave()
    case = new[0]
    cid = case['id']
    assert p.state['dependencies'][cid] == [key]
    req = allocation_request(p.state['routes'][cid], dict(N_X=[11], N_Y=[11], origin={}))
    assert req['route']['input_storage'] and req['expected']['M'] == 0
    resumed.register(case, [dict(price_evidence={}, unit_price_RZ=2)])
    assert Planner(tmp_path).state['prices'][cid] == p.state['prices'][cid]

    # The H6 snapshot supplies the provider directory via RUN and has no phase 2.
    cfg.update(provider_directory=settings.pop('provider_directory'),
               price_root=str(tmp_path), kappa_rule=dict(version=1, relative_percent=5))
    replace(tmp_path/'RUN.json', cfg)
    p.record(round=dict(hchain=settings), policy=None)
    reloaded = Round(Planner(tmp_path), IncrementalSearch())
    from trottertracks.rpe_scaled_shots import settings as shot_settings
    reloaded.state['problem'] = dict(search=dict(scaled_shots=shot_settings(dict(compare_paper=False))))
    floors = tmp_path/'floors.json'
    reloaded.planner.run['seed_floor_snapshot'] = str(floors)
    replace(floors, dict(adaptive=state['adaptive'], terminal_minima={cases[0]['id']:10**8}))
    ready = {c['id'] for c in reloaded.unstarted_seeds()}
    assert cases[0]['id'] not in ready and cases[1]['id'] in ready
    assert reloaded.adaptive.seed == cases
    assert reloaded.adaptive.relative_percent == 5
    assert Planner(tmp_path).state['adaptive']['adaptive_kappa_rule'] == cfg['kappa_rule']


def test_price_screen_is_transient_and_protects_dispatched_vectors(tmp_path):
    from test_rpe_kappa_price_screen import scenario
    from trottertracks.rpe_minimal_screen import build_screen, configured_layers
    from trottertracks.rpe_minimal_selector import IncrementalSearch, allocation_request
    sample = scenario('H4', leader_price=1)
    fixture(tmp_path, [])
    search = IncrementalSearch()
    planner = Planner(tmp_path, selector=search)
    assert build_screen({}, sample.plan, sample.cases, [sample.winner], sample.current) is None
    enabled = dict(layers=configured_layers(dict(cases=sample.cases)), model_layers=[])
    search.price_screen = build_screen(dict(kappa_price_screen=enabled), sample.plan,
                                       sample.cases, [sample.winner], sample.current)
    cid = sample.seed[0]['id']
    assert search.price_screen.allocation(cid, (11,11)) is None  # different formula
    sample.direct(sample.seed[2], 1)
    sample.winner['configuration_id'] = sample.seed[2]['id']
    search.price_screen = build_screen(dict(kappa_price_screen=enabled), sample.plan,
                                       sample.cases, [sample.winner], sample.current)
    template = dict(method='PR_DF', configuration_id=cid, expected=dict(M=0,configuration_id=cid),
                    route=dict(kind='hchain_scoped_q3', price_independent=True))
    row = dict(N_X=[11], N_Y=[11], origin={})
    key = scientific_key(allocation_request(template, row))
    owners = search.screening(planner, template)['allocation_owners']
    assert not owners(cid, [(11,11)])
    planner.count[key] = 1
    assert owners(cid, [(11,11),(22,22)]) == {(11,11)}
    planner.record(routes={cid:template}, problem=dict(search=dict(rule='RPE_SCALED_SHOTS_V1',
        native_hchain_horizons=True, scaled_shots=sample.shots, exploratory_cost=True,
        work_conserving_search=True, max_steps_per_method=None)), cases=sample.cases)
    planner.tick()
    assert search.deferred[cid] > 0
    assert key in planner.answers.pending
    assert 'price_estimate' not in planner.events.read_text()
    assert 'ESTIMATED_PRICE_DEFERRED' not in str(search.allocations)
    assert not planner.answers.rows


def test_matched_price_pair_includes_event_archive(tmp_path):
    from trottertracks.rpe_minimal_loop import Round
    trial = Round.__new__(Round)
    trial.root = tmp_path/'run'
    trial.outputs = {}
    for suffix in ('.json', '.events.json.xz'):
        name = 'prices/a-0'+suffix
        path = tmp_path/'accepted/artifacts'/name
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_bytes(b'archived')
        trial.outputs[name] = dict(directory=str(tmp_path/'accepted'))
    trial.link_price(dict(id='a'), 0)
    assert all((trial.root/name).read_bytes() == b'archived' for name in trial.outputs)


def test_inherited_calibration_freezes_forecast_before_first_audit(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from trottertracks.rpe_minimal_loop import Round, matched
    trial = Round.__new__(Round)
    trial.planner = SimpleNamespace(run={'inherited_inputs': str(tmp_path)})
    trial.root = tmp_path/'run'
    anchor, probe = dict(id='anchor'), dict(id='probe')
    design = dict(anchors=[anchor], holdout=probe, adaptive_holdouts=[probe])
    trial.paid = {('anchor', 0)}
    name = 'prices/anchor-0.json'
    trial.outputs = {name:dict(key='calibration', directory=str(tmp_path))}
    monkeypatch.setattr(matched, 'initial_look', lambda *_:(1, 1, [(anchor, [0])]))
    calls = []
    def progress(provider, plan, run, campaign, **options):
        assert (run/name).is_symlink()
        calls.append(campaign)
        return dict(status='WAITING_FOR_VALIDATION'), [('audit', probe, 0)]
    monkeypatch.setattr(matched, 'progress', progress)
    _, work = trial.price_progress(None, {}, trial.root, design, allow_extra=True)
    assert calls == [design] and work == [('audit', probe, 0)]
    assert trial.dependencies == ['calibration']


def test_closed_family_requests_only_unmeasured_final_p4():
    from types import SimpleNamespace
    from test_rpe_kappa_price_screen import scenario, price_record, PricePolicy
    from trottertracks.rpe_minimal_screen import report, build_screen, configured_layers
    from trottertracks.rpe_hchain_mapper import family_key
    s = scenario('H4')
    cell = s.leader['rounds'][0]
    axis = cell['id'], 'X'
    s.current[axis] = price_record(cell, 'X', 'P2', PricePolicy(delta_P2='1/10', revision_mode='SHADOW'),
                                   [dict(path='fixture', sha256='a'*64)], point=80, validated_q=1)
    options = dict(kappa_price_screen=dict(layers=configured_layers(dict(cases=s.cases)), model_layers=[]))
    screen = build_screen(options, s.plan, s.cases, [s.winner], s.current)
    family = family_key(s.leader)
    adaptive = SimpleNamespace(family_progress={family:('PENDING',)})
    assert report(screen, adaptive, [], {})[1] == {}
    adaptive.family_progress[family] = ('CLOSED_BY_PRICE_RULE',)
    counts, heads = report(screen, adaptive, [], {})
    assert heads['PR_DF/2nd']['required_p4'] == [axis]
    assert counts['pending_p4'] == counts['closed'] == 1


def test_memory_outlier_keeps_concurrency(tmp_path):
    cfg = fixture(tmp_path, [90]*7)
    ops = read(tmp_path/'OPS.json')
    ops['nodes']['a'].update(cpu=12, memory=10000)
    replace(tmp_path/'OPS.json', ops)
    p = Planner(tmp_path)
    p.samples.extend([('TEST', 10, 16.8, 1024)]*20 + [('TEST', 10, 16.8, 20000)])
    for task in p.answers.pending.values():
        del task['memory'], task['cpu']
    w = Worker(tmp_path, 'a', 1)
    w.tick(cfg)
    p.tick()
    try:
        w.tick(cfg)
        assert len(w.active) == 7
        assert all(t['memory'] == 1280 for t in w.active.values())
    finally:
        w.tick(dict(cfg, state='stopped'))


def test_rejected_deliveries_survive_replay(tmp_path):
    cfg = fixture(tmp_path)
    w = Worker(tmp_path, 'a', 1)
    w.tick(cfg)
    p = Planner(tmp_path)
    for reason in ['memory','disk','reservation','memory','exit 1','wrapper died','exit 2']:
        assert p.tick()['assigned'] == 1
        key, (_, task) = next(iter(p.assigned.items()))
        w.receive()
        w.report(w.queue.pop(key), reason)
        w.tick(cfg)
        status = p.tick()
        p = Planner(tmp_path)
        if reason in ('memory','disk','reservation'):
            assert not status['exhausted'] and p.count[key] == 0
    status = p.tick()
    assert status['exhausted'] == [key] and status['exhausted_reasons'][key] == 'exit 2'


def test_bad_series_retries_on_next_result(tmp_path, monkeypatch):
    from trottertracks import rpe_minimal_selector as selector
    cfg = fixture(tmp_path, [])
    Worker(tmp_path, 'a', 1).tick(cfg)
    search = selector.IncrementalSearch()
    p = Planner(tmp_path, selector=search)
    routes = {k:dict(configuration_id=k,method='TEST',expected=dict(M=0),route={})
              for k in ('bad','good')}
    p.record(problem=dict(search={}), routes=routes, prices={'bad':dict(methods={'TEST':{}})})
    monkeypatch.setattr(selector, 'select', lambda *a, **kw:dict(
        pending_request=dict(N_X=[1], N_Y=[2], origin={}), scaled_shots=dict(all_M_best=None)))
    status = p.tick()
    assert status['issue_count'] == status['assigned'] == 1
    assert 'axes' in status['issues'][0]['reason']
    assert next(iter(p.assigned.values()))[1]['request']['configuration_id']=='good'
    del p.state['prices']['bad']
    p.answers.ingest(dict(key='unrelated',kind='PREPARATION:signal'))
    status = p.tick()
    assert status['issue_count'] == 0 and status['assigned'] == 2


def test_inbox_failure_commits_only_sent_chunks(tmp_path, monkeypatch):
    from trottertracks import rpe_minimal_planner as planner
    cfg = fixture(tmp_path, [])
    ops = read(tmp_path/'OPS.json')
    ops['nodes']['a']['cpu'] = 96
    replace(tmp_path/'OPS.json',dict(ops,ahead_seconds=1200))
    w = Worker(tmp_path,'a',1)
    w.tick(cfg)
    p = Planner(tmp_path)
    for i in range(25335):
        p.answers.offer(dict(case=i,method='TEST',route={}),seconds=300)
    fail = [True]
    def write(path, message):
        if fail[0]:
            fail[0] = False
            raise OSError('NFS unavailable')
        append(path, message)
    monkeypatch.setattr(planner, 'append', write)
    assert p.tick()['assigned'] == 0 and not p.issued and not p.count
    assert not p.inbox('a').exists()
    assert p.tick()['assigned'] == 480
    w.receive()
    assert len(w.queue) == p.issued['q3'] == 480
    p.answers.pending.clear()
    fail[0] = True
    assert p.tick()['assigned'] == 480
    assert p.tick()['assigned'] == 0
    w.receive()
    assert not w.queue


def test_bad_marker_allows_stop_and_sibling_collection(tmp_path):
    cfg = fixture(tmp_path, [90,.05])
    ops = read(tmp_path/'OPS.json')
    ops['nodes']['a']['cpu'] = 2
    replace(tmp_path/'OPS.json',ops)
    w = Worker(tmp_path,'a',1)
    w.tick(cfg)
    p = Planner(tmp_path)
    p.tick()
    try:
        w.tick(cfg)
        wait_for(lambda:len(log(tmp_path))==2)
        key = next(k for k,(_,t) in p.assigned.items() if t['request']['case']==0)
        marker = w.markers/(key+'.json')
        info = read(marker)
        marker.write_text('{')
        w = Worker(tmp_path,'a',1)
        wait_for(lambda:(w.tick(cfg),entries(tmp_path))[1])
        assert list(w.active)==[key] and key not in w.queue
        replace(marker,info)
        w.tick(cfg)
        marker.unlink()
        w.tick(cfg)
        assert identity(info['pid']) and key in w.active
        assert w.tick(dict(cfg,state='stopped')) == 0
        assert beat(tmp_path)['state']=='stopped' and not w.active
        wait_for(lambda:identity(info['pid']) is None)
    finally:
        w.tick(dict(cfg,state='stopped'))


def test_advance_retries_signal_after_io_error(tmp_path):
    from trottertracks.rpe_minimal_selector import IncrementalSearch
    cfg = fixture(tmp_path)
    Worker(tmp_path,'a',1).tick(cfg)
    calls = []
    class Loop:
        started = True
        def advance(self,changed):
            calls.append(changed.copy())
            if len(calls)==1:
                raise OSError('temporary signal read failure')
    selector = IncrementalSearch()
    selector.loop = Loop()
    p = Planner(tmp_path,selector=selector)
    p.state['problem'] = {}
    p.answers.ingest(dict(kind='PREPARATION:signal',key='s',outcome_status='PREPARATION_COMPLETE'))
    assert p.tick()['assigned']==1 and p.answers.dirty
    for _ in range(4):
        p.tick()
    assert calls == [{('PREPARATION:signal','s')}]*2 and not p.answers.dirty


def test_disk_query_error_still_launches(tmp_path,monkeypatch):
    cfg = fixture(tmp_path)
    w = Worker(tmp_path,'a',1)
    w.tick(cfg)
    p = Planner(tmp_path)
    p.tick()
    with monkeypatch.context() as mp:
        def failed(_):
            raise OSError('disk query')
        mp.setattr(shutil,'disk_usage',failed)
        w.tick(cfg)
    assert len(w.active)==1 and not w.errors and not w.queue
    wait_for(lambda:(w.tick(cfg),entries(tmp_path))[1])
    assert p.issued['q3']==1 and len(log(tmp_path))==1


def test_exhausted_decision_refills_without_a_new_result(tmp_path,monkeypatch):
    from types import SimpleNamespace
    from trottertracks import rpe_minimal_wave as wave
    from trottertracks.rpe_minimal_loop import Round
    cfg = fixture(tmp_path,[])
    w = Worker(tmp_path,'a',1)
    w.tick(cfg)
    p = Planner(tmp_path)
    p.run['screen_files'] = {}
    loop = Round.__new__(Round)
    loop.planner, loop.answers = p,p.answers
    loop.plan,loop.state = dict(scope=dict(price_paths=1)),dict(policy={})
    loop.cases, loop.checks, loop.finalists, loop.matched_pending = {},set(),{},set()
    actions = [('group',dict(allocation=k)) for k in 'abc']
    details = {k:dict(job=k) for k in 'abc'}
    monkeypatch.setattr(wave,'screen',lambda *a:(actions,dict(details=details),{}))
    def decision(action,source,rank):
        p.answers.pending[source] = dict(key=source,request={},kind='PREPARATION:determination',
                                        dependencies=[],priority=[rank])
        return source
    loop.decision = decision
    p.selector = SimpleNamespace(loop=loop)
    p.count.update(a=3,b=2)
    loop.determinations([])
    assert p.distribute()['exhausted']==['a'] and set(p.assigned)=={'b'}
    w.receive()
    w.report(w.queue.pop('b'),'exit 1')
    w.tick(cfg)
    assert set(p.distribute()['exhausted'])=={'a','b'}
    assert set(p.assigned)==loop.checks=={'c'}


def test_priority_only_preserves_number_and_active(tmp_path):
    cfg = fixture(tmp_path)
    w = Worker(tmp_path,'a',1)
    w.tick(cfg)
    p = Planner(tmp_path)
    p.run['limits'] = dict(q3=1)
    p.tick()
    w.receive()
    key, = w.queue
    replace(w.heartbeat,dict(beat(tmp_path),seq=43,queued=[key]))
    for priority in (3,2,1,0):
        p.answers.pending[key]['priority']=[priority]
        p.tick()
        w.receive()
        assert w.queue[key]['priority']==[priority] and w.queue[key]['number']==1
    restarted=Planner(tmp_path)
    assert restarted.issued['q3']==1 and restarted.assigned[key][1]['priority']==[0]
    w.active[key]=w.queue.pop(key)
    replace(w.heartbeat,dict(beat(tmp_path),seq=44,queued=[key]))
    p.answers.pending[key]['priority']=[42]
    p.tick()
    w.receive()
    assert w.active[key]['number']==1 and not w.queue and p.issued['q3']==1


def test_matched_hold_keeps_only_affected_requests(tmp_path,monkeypatch):
    from types import SimpleNamespace
    from trottertracks import rpe_hchain_adaptive_price as price
    from trottertracks.rpe_minimal_loop import Round, rnd
    fixture(tmp_path,[])
    p=Planner(tmp_path)
    r=Round.__new__(Round)
    r.planner,r.answers,r.root=p,p.answers,tmp_path
    cell=dict(id='bad',R_outer=1,actual_step=1)
    case=dict(id='cid',rounds=[cell])
    r.plan,r.fixed,r.cases={},dict(cases=[case]),{'cid':case}
    axes=[dict(m=0,kind='PREDICTED')]
    r.rows={'cid':dict(M=0,price_axes=axes,prices=[1])}
    r.state=dict(problem=dict(search=dict(scaled_shots={})),
                 prices={'cid':dict(methods={'PR_DF':dict(axes=axes)})})
    r.settings,r.budgets,r.cache,r.recovery={},{},{},{}
    r.provider=SimpleNamespace()
    r.worker=SimpleNamespace(group_key=lambda c:'group')
    r.nonpositive,r.distributed={},{}
    r.seen,r.observed=set(),set()
    r.calibrate=lambda *a:None
    def fail(*a,**kw):
        raise OSError('unreadable receipt')
    r.price_progress=fail
    design=dict(anchors=[],holdout=cell,matched_R=1)
    monkeypatch.setattr(price,'matched_designs',lambda *a,**kw:{('group',1):design})
    monkeypatch.setattr(rnd,'exploratory_price_candidates',lambda *a,**kw:set())
    for cid in ('bad','obsolete'):
        spec=dict(stage='audit',inputs={'PLAN.json':cid},outputs=[f'prices/{cid}-0.json'])
        r.answers.offer(dict(route={},preparation=spec))
    bad,obsolete=r.answers.pending
    r.matched_pending={bad,obsolete}
    leader=dict(M=0,configuration_id='cid',leads_horizon=True)
    r.price_wave(dict(PR_DF=dict(scaled_shots=dict(estimated_order=[leader]))))
    assert r.matched_pending==set(r.answers.pending)=={bad}
    assert 'unreadable receipt' in p.issues['price_progress','bad']


def test_preparation_publish_before_offer_and_reuse(tmp_path,monkeypatch):
    import base64,hashlib
    import pytest
    from trottertracks.rpe_minimal_loop import Round, Inputs, rnd
    fixture(tmp_path,[])
    p=Planner(tmp_path)
    r=Round.__new__(Round)
    r.planner,r.answers,r.dependencies=p,p.answers,()
    r.artifact_cache=Inputs(tmp_path)
    batch=[('compile',dict(id='x'),0)]
    _,_,_,raw,sha=rnd.preparation_packet({},batch)
    spec=dict(stage='compile',inputs={'PLAN.json':sha},outputs=['prices/x-0.json'])
    req=dict(route={},preparation=spec,original_contract={})
    payload={sha:base64.b64encode(raw).decode()}
    r.artifact_cache.put(payload)
    with monkeypatch.context() as mp:
        def fail(*args):
            raise OSError('no space')
        mp.setattr(os,'replace',fail)
        with pytest.raises(OSError):
            r.submit_preparation(req)
        assert not p.answers.pending
    r.artifact_cache.put(payload)
    key=r.submit_preparation(req)
    task=p.answers.pending[key]
    existing={('compile',sha,'prices/x-0.json'):task['request']}
    with monkeypatch.context() as mp:
        mp.setattr(os,'replace',fail)
        r.artifact_cache.put(payload)
        r.artifact_cache.publish()
        r.dependencies=['prior']
        reused=rnd.batch_definition(r,{},batch,{},dict(compile=1),pending_prices=existing)
        assert r.submit_preparation(reused['request'])==key
    assert p.answers.pending[key] is task and task['dependencies']==['prior']


def test_failed_wrapper_discards_private_inputs(tmp_path, monkeypatch):
    import io
    from types import SimpleNamespace
    from trottertracks import rpe_minimal_worker as worker
    fixture(tmp_path,[])
    marker=tmp_path/'running'/'demo.json'
    marker.parent.mkdir()
    data=json.dumps([str(tmp_path),str(marker),dict(request={}),dict(launch=0)]).encode()
    def stage(request,shared,work,published):
        (work/'input-cas').mkdir()
        (work/'input-cas'/'copy').write_text('copy')
        (work/'input.json').write_text('input')
        (work/'REQUEST.json').write_text('{}')
        return work/'input-cas'
    monkeypatch.setattr(sys,'stdin',SimpleNamespace(buffer=io.BytesIO(data)))
    monkeypatch.setattr(worker,'stage_inputs',stage)
    monkeypatch.setattr(worker,'command',lambda *args:[sys.executable,'-c','raise SystemExit(3)'])
    worker.wrapper()
    work,=tmp_path.glob('rpe-*')
    assert not (work/'input-cas').exists() and not (work/'input.json').exists()
    assert (work/'body.log').exists() and (work/'REQUEST.json').exists()
    assert 'exit 3' in read(marker)['error']


def test_terminal_decimal_packets_replace_failed_keys(tmp_path):
    from trottertracks.rpe_minimal_loop import Round, Inputs
    from trottertracks.rpe_minimal_wave import completed_checks
    from trottertracks.rpe_price_policy import fraction
    from trottertracks.rpe_method_optimizer import _outcome_int
    from rpe_hchain_auto_screen import ScreenBackend
    import hashlib

    fixture(tmp_path, [])
    p = Planner(tmp_path)
    loop = Round.__new__(Round)
    loop.planner, loop.answers = p, p.answers
    loop.artifact_cache = Inputs(tmp_path)
    loop.settings = dict(provider_source={}, assets={}, plan=dict(sha256='plan'))
    loop.plan = dict(owner='mock',scope=dict(M=12))
    loop.state = dict(plan=loop.plan, policy={})
    p.run['screen_files'] = {'TERMINAL': {}}
    loop.cases = {'c':dict(id='c',method='TRUNCATED_PF')}
    for i, digits in enumerate((105002,57,174537,48,144956,49)):
        source = str(i)
        action = dict(configuration_id='c',allocation=source,kind='TERMINAL')
        upper = dict(numerator='1'+'0'*(digits-1),denominator='3')
        request = dict(method='TRUNCATED_PF',configuration_id='c',route={},N_X=[i],N_Y=[i],expected={},cost=1)
        replace(tmp_path/'REQUEST.json',request)
        p.answers.rows[source] = dict(directory=str(tmp_path),identity={},outcome_status='INCONCLUSIVE',
                                     MSE_lower=0,MSE_upper=upper)
        key = loop.decision(action,source,i)
        spec = p.answers.pending.pop(key)['request']
        inputs = spec['preparation']['inputs']
        raw = (loop.artifact_cache.root/inputs['PHASE2_PACKET.json']).read_bytes()
        packet = json.loads(raw,parse_int=_outcome_int)
        assert fraction(packet['outcome']['MSE_upper'])*3 == 10**(digits-1)
        packet['outcome']['MSE_upper'] = upper
        inputs['PHASE2_PACKET.json'] = hashlib.sha256(ScreenBackend.serialize(None,packet)).hexdigest()
        failed = scientific_key(spec)
        assert failed != key
        p.answers.ingest(dict(key=failed,kind='PREPARATION:determination',outcome_status='PREPARATION_FAILED'))
        assert loop.decision(action,source,i) == key and key in p.answers.pending
        assert failed in p.answers.rows and failed not in p.answers.pending
        p.answers.ingest(dict(key=key,kind='PREPARATION:determination',outcome_status='PREPARATION_COMPLETE'))
        assert loop.decision(action,source,i) == key and key not in p.answers.pending
        check, = completed_checks([dict(terminal_version='mock',allocation=packet['action']['allocation'])])
        assert check[0] == dict(kind='TERMINAL',allocation=source)


def test_terminal_keeps_slot_on_price_reorder(tmp_path):
    from trottertracks.rpe_minimal_loop import Round
    fixture(tmp_path, [])
    p = Planner(tmp_path)
    p.run['screen_files'] = {}
    loop = Round.__new__(Round)
    loop.planner, loop.answers = p,p.answers
    loop.state,loop.matched_pending = dict(policy={}),set()
    p.answers.pending['old'] = dict(dependencies=['q3'])
    p.assigned['old'] = 'a',p.answers.pending['old']
    loop.checks = {'old'}
    loop.actions = [('other',dict(kind='PRICE')),('q3',dict(kind='TERMINAL'))]
    loop.fill_checks()
    assert loop.checks == {'old'} and 'old' in p.answers.pending
    loop.actions = []
    loop.fill_checks()
    assert not loop.checks and not p.answers.pending


def test_withdraw_does_not_interrupt_inherited_wrapper(tmp_path):
    cfg = fixture(tmp_path, [])
    w = Worker(tmp_path,'a',2)
    w.active['old'] = dict(pid=12345,boot='old-boot',version=cfg['version'])
    append(w.directory/'inbox.jsonl',dict(withdraw=['old']))
    w.receive()
    assert 'old' in w.active and not w.errors


def test_independent_screen_keeps_selection_and_only_closes_impossible_grid(monkeypatch):
    from trottertracks import rpe_minimal_wave as wave
    policy = dict(grid=dict(min_k=-12, max_k=16, divisor=4), compare_paper=False)
    plan = dict(terminal_shot_floor=True, scope=dict(h=0.1))
    cases = [dict(method='PR_DF', id=str(m), rounds=[{}] * (m+1)) for m in (7, 8, 11)]
    rows = [dict(configuration_id='11', minimum_status='PROVISIONAL_GRID_MINIMUM')]
    projected = [dict(configuration_id='11', determination_kappa=dict(status='PENDING'))]
    monkeypatch.setattr(wave, 'phase1_wave', lambda *args: ({}, projected))
    excluded = wave.grid_exclusions(plan, policy, cases, {})
    assert list(excluded) == ['7']  # No result at M=8 is still pending.
    assert wave.kappa_rows(plan, {}, rows, {}, excluded) == rows + [
        dict(configuration_id='7', minimum_status='NO_GRID_POINT_MEETS_LIMIT')]
    for mode, expected in [('SHADOW', rows), ('APPLY', projected)]:
        active = dict(plan, phase2_policy=dict(mode=mode))
        assert wave.kappa_rows(active, {}, rows, {}, {}) == expected
    assert not wave.grid_exclusions(plan, dict(policy, adaptive_bounds=True), cases, {})


def test_price_waits_for_its_own_selection_frontier_and_grid():
    from fractions import Fraction
    from test_rpe_phase1_screening import cases, row, KINDS, PASS, plan_checks
    from trottertracks.rpe_minimal_wave import price_cohorts, comparison_group
    data = cases('winner', 'other')
    for case in data.values():
        case.update(formula='2nd', prefix=1)
    rows = [row('winner', 1, PASS), row('other', 2)]
    state = dict(plan=dict(scope=dict(M=1)), prices={})
    done = 'REFINED_TO_RELATIVE_TOLERANCE'
    pending = 'WAITING_FOR_POINT'

    def checks(front, proofs=()):
        allowed = price_cohorts(data, rows, state, front)
        jobs, _, _ = plan_checks(data, rows, {}, proofs, actions=KINDS, paths=8,
                                 threshold=Fraction(1, 4), price_cohorts=allowed, cohort=comparison_group)
        return [a for _, a in jobs]

    blocked = [('PR_DF/2nd', done), ('PR_DF/2nd', pending), ('RTE/2nd', done)]
    closed = [('PR_DF/2nd', done), ('RTE/2nd', pending)]
    closure, terminal = checks(blocked)
    assert (closure['kind'], terminal['kind']) == ('STRICT_CLOSURE', 'TERMINAL')
    proof = dict(physical_id='winner', raw_corrected_independent_propagation=True,
                 numerical=dict(closure=0.), signal=dict(allowance_evidence=dict(raw_corrected_vector_closure=0.)))
    proofs = [(closure, dict(rounds={'0':proof}))]
    assert checks(blocked, proofs) == [terminal]
    data.update(cases('later'))
    data['later'].update(formula='2nd', prefix=2)
    rows.append(row('later', 3, PASS))
    next_closure, same_terminal = checks(blocked, proofs)
    assert next_closure['kind'] == 'STRICT_CLOSURE' and next_closure['configuration_id'] == 'later'
    assert same_terminal == terminal
    rows.pop()
    assert [a['kind'] for a in checks(closed, proofs)] == ['PRICE', 'TERMINAL']
    rows[1]['allocations'][0]['cost'] = None
    assert checks(closed, proofs) == [terminal]
    state['prices']['other'] = {}
    rows[1]['adaptive_shots'] = dict(wait=True)
    assert checks(closed, proofs) == [terminal]


def test_check_slots_follow_cpu_wait_and_retain_running_price(tmp_path):
    from types import SimpleNamespace
    from trottertracks.rpe_minimal_loop import Round
    from trottertracks.rpe_minimal_store import replace
    fixture(tmp_path, [])
    p = Planner(tmp_path)
    p.run.update(molecule='H4', screen_files={})
    p.ops['nodes']['a']['cpu'] = 96
    p.state['policy'] = dict(cpu_share='3/10')
    loop = Round.__new__(Round)
    loop.planner, loop.answers, loop.state = p, p.answers, p.state
    loop.actions, loop.checks, loop.check_slots = [], set(), None
    p.selector = SimpleNamespace(loop=loop)
    price = dict(key='price', kind='PREPARATION:determination', cpu=1, seconds=30, memory=1024,
                 number=11, priority=[13], dependencies=[])
    p.assigned['price'] = 'a', price
    task = dict(price, key='job', kind='PREPARATION:compile', cpu=2, number=12, priority=[0])
    p.assigned['job'] = 'a', task
    p.answers.pending['job'] = task.copy()
    p.inbox('a').parent.mkdir(parents=True, exist_ok=True)

    def run(seq, cpu, queued):
        hb = dict(seq=seq, cpu=cpu, memory=0, state='running', errors={}, overdue={},
                  running=['price'] if queued else ['price','job'], queued=['job'] if queued else [])
        replace(p.inbox('a').with_name('heartbeat.json'), hb)
        p.distribute()
        assert 'price' in p.assigned and 'price' in loop.checks
        return loop.check_slots

    assert run(1, 1, True) == 28
    assert run(2, 2, True) == 96  # A memory-only queue is not CPU pressure.
    assert run(3, 0, False) == 96


def test_completed_unaccepted_does_not_fill_ahead(tmp_path):
    fixture(tmp_path, [.1]*5)
    cfg = read(tmp_path/'RUN.json')
    for task in cfg['tasks']:
        task['seconds'] = 900
    replace(tmp_path/'RUN.json', cfg)
    p = Planner(tmp_path)
    path = p.inbox('a').with_name('heartbeat.json')
    path.parent.mkdir(parents=True)
    h = dict(state='running', cpu=1, memory=2**30, running=[], queued=[])
    replace(path, dict(h, seq=1))
    p.tick()
    first, second = p.assigned
    # A beat after send can still precede the worker's read.
    replace(path, dict(h, seq=2, received=0))
    p.tick()
    assert list(p.assigned) == [first, second]
    replace(path, dict(h, seq=3, received=2, cpu=0, running=[first], queued=[second]))
    p.tick()
    assert len(p.assigned) == 2
    # The worker has finished both, but intake hasn't seen their rows yet.
    replace(path, dict(h, seq=4, received=2))
    p.tick()
    assert len(p.assigned) == 4 and not p.answers.rows
    assert list(p.assigned)[:2] == [first, second]
    assert Worker(tmp_path, 'a', 1).received == 4


def test_incremental_families_and_price_groups_match_full_updates(tmp_path, monkeypatch):
    import random
    from test_rpe_adaptive_common_driver import fixture as family
    from trottertracks.rpe_hchain_mapper import mapped_case, encode
    from trottertracks.rpe_minimal_loop import Round, rnd
    from trottertracks.rpe_minimal_selector import IncrementalSearch
    from trottertracks.rpe_minimal_screen import configured_layers
    plan, worker = family('H6')
    worker.group_key = lambda cell: cell['prefix']
    worker.design_key = lambda d: d['anchors'][0]['prefix']
    monkeypatch.setattr(rnd, 'load_provider', lambda *_: (worker,worker))
    mapping = plan['adaptive_kappa_mapper']
    mapping['2'] = encode(1)
    plan['scope']['horizons'] = [0,1]
    cases = [mapped_case(plan, dict(plan['cases'][0], M=m, prefix=i), k, worker, mapping)
             for m in (0,1) for i in (1,2) for k in (1,2,4)]
    layers = configured_layers(dict(cases=cases))
    plan.pop('cases')
    rounds = []
    for mode in (False,True):
        root = tmp_path/str(mode)
        fixture(root, [])
        p = Planner(root)
        p.run.update(molecule='H6', price_root=str(root), kappa_price_screen=dict(layers=layers))
        p.record(plan=plan, cases=cases, direct=[], decisions=[], models={}, terminal_minima={},
                 problem=dict(search=dict(scaled_shots={})),
                 round=dict(hchain=dict(provider_directory='fixture',batch_sizes={})),
                 adaptive=dict(seed_ids=sorted(c["id"] for c in cases),fixed_plan_sha256='fixed',waves=[]))
        r = Round(p, IncrementalSearch())
        r.incremental = mode
        r.signal_wave = lambda *_: None
        r.price_wave = lambda *_: None
        rounds.append(r)
    full, delta = rounds
    rng = random.Random(1789)
    sequence = rng.sample(cases,len(cases)) + rng.choices(cases,k=24)
    for case in sequence:
        cid = case['id']
        best = dict(configuration_id=cid, cost=rng.randrange(1,50), M=case['M'])
        for r in rounds:
            r.search.results['PR_DF',cid] = best
            r.search.allocations[cid] = dict(configuration_id=cid,best=best,
                                              minimum_status='GRID_MINIMUM_CONFIRMED')
            r.advance({('PR_DF',cid)})
        assert full.adaptive.family_progress == delta.adaptive.family_progress
        assert full.adaptive.waves == delta.adaptive.waves
        assert full.planner.screen_status == delta.planner.screen_status
        selected = rng.sample(cases, rng.randrange(len(cases)+1))
        group = case['prefix']
        d = dict(mode=rng.choice(['DIRECT','AFFINE_QR']), anchors=case['rounds'],holdout=None)
        sub = dict(plan, cases=selected, designs=[d])
        groups = {group:[c for c in selected if c['prefix']==group]}
        cached = delta.audit_horizons(sub,groups)
        expected = rnd.preparation_horizons(sub,worker)
        assert {k:v for k,v in expected.items() if k[0]=='price'} == {
            k:v for k,v in cached.items() if k[0]=='price'}


def test_waiting_price_look_keeps_dependencies_until_update():
    from trottertracks.rpe_minimal_loop import Round
    r = Round.__new__(Round)
    r.incremental, r.waiting_prices, r.paid = True, {}, set()
    from types import SimpleNamespace
    r.planner = SimpleNamespace(issues={})
    calls = []
    def progress(provider, plan, run, design, *, allow_extra):
        calls.append(design)
        r.dependencies = ['anchor']
        return {}, [('audit', design['holdout'], 0)] if not r.paid else []
    r.price_progress = progress
    def look(m):
        return r.progress_or_hold(None, {}, None, dict(holdout=dict(id='probe', m=m)), allow_extra=True)
    expected = look(0)
    r.dependencies = ()
    assert look(0) == expected and r.dependencies == ['anchor'] and len(calls) == 1
    assert look(1)[1][0][1]['m'] == 1
    r.paid.add(('probe', 0))
    assert look(1) == ({}, []) and not r.waiting_prices and len(calls) == 3


def test_signal_retry_and_scientific_failure(tmp_path):
    import pytest
    cfg = fixture(tmp_path, [])
    w = Worker(tmp_path, 'a', 1)
    w.tick(cfg)
    req = dict(route={}, preparation=dict(stage='compile', inputs={}))
    p = Planner(tmp_path)
    key = p.answers.offer(req, price_units=12000)
    p.tick()
    w.receive()
    task = w.queue.pop(key)
    replace(tmp_path/'REQUEST.json', task['request'])
    outcome = dict(status='PREPARATION_FAILED',
                   resource_measurement=dict(peak_sampled_rss_bytes=8000),
                   failure_diagnostic=dict(signal=9, returncode=None, phase='PROVIDER_RETURN'))
    replace(tmp_path/'OUTCOME.json', outcome)
    with pytest.raises(ValueError, match='killed by signal 9, peak_tree 8000') as exc:
        publish(tmp_path, task, tmp_path, dict(peak_bytes=100))
    assert not result_path(tmp_path, task).exists()
    w.report(task, str(exc.value))
    w.tick(cfg)
    assert p.tick()['assigned'] == 0
    p = Planner(tmp_path)
    p.answers.offer(req, price_units=12000)
    assert p.tick()['signal_reissued'] == 1
    retry = p.assigned[key][1]
    assert retry['memory'] == 10000 and retry['request'] == task['request']
    outcome['failure_diagnostic'].update(signal=None, returncode=1)
    replace(tmp_path/'OUTCOME.json', outcome)
    row = publish(tmp_path, retry, tmp_path, dict(peak_bytes=100))
    assert row['peak_tree_bytes'] == 8000 and row['price_units'] == 12000
    append(w.index, row)
    p = Planner(tmp_path)
    p.answers.offer(req)
    status = p.tick()
    assert key in p.answers.rows and key not in p.answers.pending
    assert status['signal_reissued'] == 1
    assert {(v['signal'],v['count']) for v in status['preparation_failures']} == {(False,1),(True,1)}


def test_per_kind_price_memory_before_delivery(tmp_path):
    from trottertracks.rpe_minimal_planner import estimates
    cfg = fixture(tmp_path, [])
    p = Planner(tmp_path)
    req = dict(route={}, preparation=dict(stage='audit', inputs={}))
    key = p.answers.offer(req, price_units=20000)
    p.samples.append(('PR_DF', 10, 11, 300))
    p.samples.extend([('PREPARATION:compile', 10, 10, 1000, 10000)]*4100)
    assert estimates(p.samples, 1.25)['PR_DF']['cpu'] == 1.1
    assert len(p.samples.groups['PREPARATION:compile']) == 4096
    p.tick()
    p.samples.append(('PREPARATION:audit', 10, 10, 2000, 10000))
    Worker(tmp_path, 'a', 1).tick(cfg)
    p.tick()
    assert p.assigned[key][1]['memory'] == 5000
    p.samples.extend([('PREPARATION:audit', 10, 10, 4000, 10000)]*10)
    p.tick()
    assert p.assigned[key][1]['memory'] == 5000


def test_q3_keeps_one_integer_dp_worker(tmp_path):
    from trottertracks.rpe_minimal_worker import command
    fixture(tmp_path)
    run = read(tmp_path/'RUN.json')
    for cpu in (1.1, 2.0):
        task = dict(run['tasks'][0], cpu=cpu)
        command(run, task, tmp_path)
        workers = read(tmp_path/'input.json')['execution_profile']['dp_workers']
        assert type(workers) is int and workers == 1 and task['cpu'] == cpu


def test_standalone_restart_keeps_live_code_and_table(tmp_path):
    scripts = tmp_path/'code/scripts'
    scripts.mkdir(parents=True)
    (tmp_path/'control').mkdir()
    (tmp_path/'env.sh').write_text(f'Y="{sys.executable}"\n')
    (tmp_path/'hostname').write_text('#!/bin/sh\necho cpucluster017\n')
    (tmp_path/'hostname').chmod(0o755)
    (scripts/'rpe_minimal_owner.pbs').write_text('test "$KEEPER" = "$OWNER_BASE/code/scripts/rpe_minimal_keeper.py"')
    ctrl = tmp_path/'control/standalone.json'
    cfg = dict(run=str(tmp_path), code=str(tmp_path/'code'), version=17, state='paused',
               planner='old', samer_price=dict(validation_version='fixed'))
    replace(ctrl, cfg)
    replace(tmp_path/'OPS.json', dict(nodes=dict(old=dict(cpu=96)), margin=1.25))
    env = dict(os.environ, OWNER_BASE=str(tmp_path), TMPDIR=str(tmp_path), PBS_JOBID='test',
               PATH=str(tmp_path)+':'+os.environ['PATH'])
    subprocess.run(['bash', ROOT/'scripts/standalone-v2.pbs'], env=env, check=True)
    assert read(ctrl) == dict(cfg, state='running', planner='cpucluster017')
    assert read(tmp_path/'OPS.json') == dict(nodes=dict(cpucluster017=dict(cpu=96)), margin=1.25)


def test_old_wrapper_signal_keeps_evidence_and_no_acceptance(tmp_path):
    from trottertracks.rpe_minimal_store import commit_directory, price_units
    fixture(tmp_path, [])
    worker = Worker(tmp_path, 'a', 2)
    task = dict(key='abcdef', number=1, kind='PREPARATION:compile',
                priority=[8,0,1,2,1,20000,19996,0,1,'probe',3])
    assert price_units(task) == 20000
    target = result_path(tmp_path, task)
    stage = target.parent/'.data-old'
    stage.mkdir(parents=True)
    replace(stage/'OUTCOME.json', dict(status='PREPARATION_FAILED',
            failure_diagnostic=dict(signal=9, phase='PROVIDER_RETURN')))
    commit_directory(stage, target)
    worker.accept(task, dict(task, directory=str(target), peak_bytes=8192,
                             outcome_status='PREPARATION_FAILED'))
    assert not worker.index.exists() and not target.exists()
    assert target.with_suffix('.signal').resolve() == stage
    assert worker.errors[task['key']][1].startswith('killed by signal 9, peak_tree 8192')


def test_stalled_provider_only_and_existing_retry(tmp_path, monkeypatch):
    from trottertracks.rpe_minimal_worker import sleeping_provider, kill_group
    monkeypatch.setenv('RPE_LITE_LOCAL', str(tmp_path/'local'))
    cfg = fixture(tmp_path, [])
    provider = tmp_path/'fake_provider.py'
    provider.write_text("""
import os, sys, subprocess, time
from pathlib import Path
child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])
Path(__file__).with_suffix('.pids').write_text(f'{os.getpid()} {child.pid}')
child.wait()
""")
    adapter = tmp_path/'fake_adapter.py'
    adapter.write_text("""
import json, sys, subprocess
from pathlib import Path
p = subprocess.run([sys.executable, str(Path(__file__).with_name('fake_provider.py'))])
out = dict(status='PREPARATION_FAILED', failure_diagnostic=dict(signal=-p.returncode, phase='PROVIDER_RETURN'),
           resource_measurement=dict(peak_sampled_rss_bytes=8000))
Path('OUTCOME.json').write_text(json.dumps(out))
""")
    replace(tmp_path/'RUN.json', dict(read(tmp_path/'RUN.json'), preparation_entry=str(adapter),
                                     preparation_python=sys.executable))
    now = [0]
    w = Worker(tmp_path, 'a', 1, clock=lambda: now[0])
    w.tick(cfg)
    p = Planner(tmp_path)
    key = p.answers.offer(dict(route={}, preparation=dict(stage='compile', inputs={})))
    p.tick()
    w.tick(cfg)
    info = w.active[key]
    try:
        wait_for(provider.with_suffix('.pids').exists)
        pids = list(map(int, provider.with_suffix('.pids').read_text().split()))
        def asleep():
            sample = sleeping_provider(info)
            return sample and list(sample[0][2]) == pids
        wait_for(asleep)
        for now[0] in range(30, 630, 30):
            w.tick(cfg)
        assert w.stall_killed == 0 and all(identity(i) for i in pids)
        now[0] = 630
        w.tick(cfg)
        assert w.stall_killed == 1
        wait_for(lambda: (w.tick(cfg), key in w.errors)[1])
        wait_for(lambda: all(identity(i) is None for i in pids))
        assert w.errors[key][1].startswith('killed by signal 9, peak_tree 8000')
        assert not entries(tmp_path)
        status = p.tick()
        assert status['stall_killed'] == 1 and status['stall_killed_keys'] == [key]
        assert p.tick()['signal_reissued'] == 1
        assert p.assigned[key][1]['memory'] == 10000
        assert Worker(tmp_path, 'a', 1).stall_killed == 1
    finally:
        if identity(info['pid']) == info['ticks']:
            kill_group(info['pgid'])


def test_stall_requires_uninterrupted_idle_preparation(tmp_path, monkeypatch):
    from trottertracks import rpe_minimal_worker as worker
    fixture(tmp_path, [])
    now = [0]
    w = Worker(tmp_path, 'a', 1, clock=lambda: now[0])
    w.active = {'prep':dict(kind='PREPARATION:audit', pid=1, pgid=1, ticks=111, boot=w.boot),
                'q3':dict(kind='PR_DF', pid=10, pgid=10, ticks=111, boot=w.boot)}
    sent = []
    monkeypatch.setattr(worker.os, 'kill', lambda pid, sig: sent.append(pid))
    monkeypatch.setattr(worker, 'children', lambda pid: [pid+1] if pid < 4 else [])
    def proc(pid, group):
        assert group == 1
        if pid == 4 and now[0] == 1200:
            raise OSError('missing')
        state = b'D' if pid == 4 and now[0] == 600 else b'S'
        return 111, state, max(0, min(now[0], 1800) - 1200)*os.sysconf('SC_CLK_TCK')//300
    monkeypatch.setattr(worker, 'process_stat', proc)
    for now[0] in range(0, 2250, 30):
        w.check_stalls()
    assert not sent
    now[0] = 2250
    w.check_stalls()
    assert sent == [3, 4]


def test_last_same_r_price_opens_new_kappa_signal(tmp_path, monkeypatch):
    from test_rpe_adaptive_common_driver import fixture as family
    from test_rpe_h4_q_extrapolation import fixture as price_fixture
    from trottertracks.rpe_minimal_loop import Round, rnd
    from trottertracks.rpe_minimal_selector import IncrementalSearch
    from trottertracks.rpe_hchain_price_wave import PASS

    plan, provider = family('H4')
    monkeypatch.setattr(rnd, 'load_provider', lambda *_: (provider, provider))
    fixture(tmp_path, [])
    search = IncrementalSearch()
    p = Planner(tmp_path, selector=search)
    _, _, run = price_fixture(tmp_path)
    p.run.update(molecule='H4', price_root=str(tmp_path), samer_price=run['price_rule'],
                 fixed_plan_sha256='mock-plan', kappa_price_screen=dict(layers=[]))
    cases = plan.pop('cases')
    plan['provider_contract'] = None
    settings = dict(provider_directory='provider', provider_source=dict(commit='fixture', files={}),
                    plan=dict(sha256='fixed'), assets={}, batch_sizes=dict(signal=2),
                    matched_pr_price=True, adaptive_price_calibration=True)
    grid = dict(M=[0], adaptive_bounds=False, compare_paper=False, grid=dict(divisor=4, min_k=0, max_k=0))
    policy = dict(rule='RPE_SCALED_SHOTS_V1', exploratory_cost=True, max_steps_per_method=None,
                  native_hchain_horizons=True, work_conserving_search=True, scaled_shots=grid)
    p.record(plan=plan, cases=cases, problem=dict(search=policy), direct=[], decisions=[], prices={},
             round=dict(hchain=settings), models={}, terminal_minima={},
             adaptive=dict(seed_ids=sorted(c['id'] for c in cases), fixed_plan_sha256='fixed', waves=[]))
    for i, case in enumerate(cases):
        pid = case['rounds'][0]['id']
        p.answers.ingest(dict(key='s'+pid, kind='PREPARATION:signal', outputs=[f'signals/{pid}.json'],
                              outcome_status='PREPARATION_COMPLETE'))
        p.answers.ingest(dict(key='q'+pid, kind='PR_DF', configuration_id=case['id'],
                              outcome_status=PASS, N_X=[11], N_Y=[11]))
        path = f'prices/{pid}-0.json'
        price = dict(key='p'+pid, kind='PREPARATION:compile', outputs=[path],
                     outcome_status='PREPARATION_COMPLETE',
                     price={'artifacts/'+path:{a:dict(rz=3-i) for a in 'XY'}})
        if i < 2:
            p.answers.ingest(price)
    loop = search.loop = Round(p, search)
    loop.samer.active.update(c['id'] for c in cases)
    search(p)
    assert not p.issues and not loop.adaptive.waves and loop.samer.status['waiting'] == 1
    p.answers.ingest(price)
    search(p)
    assert not p.issues and loop.samer.status['waiting'] == 0
    new, = loop.adaptive.waves
    task, = p.answers.pending.values()
    assert task['kind'] == 'PREPARATION:signal' and task['priority'][0] == 0
    assert task['request']['preparation']['outputs'] == [f"signals/{new[0]['rounds'][0]['id']}.json"]


def test_signal_retry_grows_across_restart_until_node_limit(tmp_path):
    cfg = fixture(tmp_path, [])
    replace(tmp_path/'RUN.json', dict(read(tmp_path/'RUN.json'), max_assignments=2))
    ops = read(tmp_path/'OPS.json')
    ops['nodes']['a']['memory'] = 2000
    replace(tmp_path/'OPS.json', ops)
    w = Worker(tmp_path, 'a', 1)
    w.tick(cfg)
    p = Planner(tmp_path)
    req = dict(route={}, preparation=dict(stage='compile', inputs={}))
    key = p.answers.offer(req, samer_adapter={'fixed':True})
    reason = 'killed by signal 9, peak_tree 500, phase PROVIDER_RETURN'
    for number, memory in enumerate([1024, 1280, 1600, 2000], 1):
        assert p.tick()['assigned'] == 1
        w.receive()
        task = w.queue.pop(key)
        assert task['memory'] == memory and task['number'] == number
        assert task['request'] == dict(req, request_id=key)
        w.report(task, reason)
        w.tick(cfg)
        status = p.tick()
        assert p.count[key] == 0 and status['exhausted_count'] == int(number == 4)
        if number in (1, 2, 4):
            p = Planner(tmp_path)
            assert p.count[key] == 0 and p.retry_memory[key] == memory * 5 // 4
    status = p.tick()
    assert status['signal_reissued'] == 3 and not p.assigned
    assert status['exhausted_reasons'] == {key:'signal retry memory exceeds node'}


def test_effective_cpu_uses_elapsed_weight_but_keeps_other_quantiles(tmp_path):
    from trottertracks.rpe_minimal_planner import Samples, estimates
    kind = 'PREPARATION:compile'
    samples = Samples([(kind, 1, 2, 500)]*10 + [(kind, 90, 111, 1000), (kind, 1, None, 1200)])
    assert estimates(samples, 1.25)[kind] == dict(cpu=1.4, memory=1250, seconds=1.25)
    cfg = fixture(tmp_path, [])
    ops = read(tmp_path/'OPS.json')
    ops.update(effective_cores=True)
    ops['nodes']['a']['cpu'] = 4
    replace(tmp_path/'OPS.json', ops)
    Worker(tmp_path, 'a', 1).tick(cfg)
    p = Planner(tmp_path)
    p.samples = samples
    def offer(name):
        return p.answers.offer(dict(route={}, preparation=dict(stage='compile', outputs=[name], inputs={})))
    first = offer('one')
    p.tick()
    p.samples.append((kind, 200, 400, 1000))
    second = offer('two')
    p.tick()
    assert (p.assigned[first][1]['cpu'], p.assigned[second][1]['cpu']) == (1.4, 1.8)


def test_finalist_preserves_non_price_checks(monkeypatch):
    from types import SimpleNamespace
    from trottertracks import rpe_minimal_wave as wave
    from trottertracks.rpe_minimal_loop import Round
    loop = Round.__new__(Round)
    loop.cases, loop.state, loop.finalists = {}, {}, {'PR_DF/2nd':dict(required_p4=[])}
    loop.plan = dict(scope=dict(price_paths=8))
    loop.planner = SimpleNamespace(run={})
    loop.fill_checks = lambda: None
    actions = [('PR_DF/2nd', dict(kind=k)) for k in ('STRICT_CLOSURE','PRICE','TERMINAL')]
    monkeypatch.setattr(wave, 'screen', lambda *args:(actions, dict(details={}), {}))
    loop.determinations([])
    assert [a['kind'] for _,a in loop.actions] == ['STRICT_CLOSURE','TERMINAL']


def test_standalone_extra_worker_keeps_owner_and_ops(tmp_path):
    (tmp_path/'control').mkdir()
    (tmp_path/'env.sh').write_text(f'Y="{sys.executable}"\n')
    hostname = tmp_path/'hostname'
    hostname.write_text('#!/bin/sh\necho "$HOST_TEST"\n')
    hostname.chmod(0o755)
    scripts = tmp_path/'fixed/scripts'
    scripts.mkdir(parents=True)
    (scripts/'rpe_minimal_owner.pbs').write_text(
        'test "$KEEPER" = "$OWNER_BASE/fixed/scripts/rpe_minimal_keeper.py" && '
        'test "$NODE" = cpucluster041 && test "$CONTROL" = "$OWNER_BASE/control/standalone.json"')
    ctrl = tmp_path/'control/standalone.json'
    cfg = dict(run=str(tmp_path), code=str(tmp_path/'fixed'), version=3, state='running',
               planner='cpucluster019')
    ops = dict(nodes={n:dict(cpu=96) for n in ('cpucluster019', 'cpucluster041')})
    replace(ctrl, cfg)
    replace(tmp_path/'OPS.json', ops)
    for node in ('cpucluster041', 'cpucluster019', 'cpucluster042'):
        env = dict(os.environ, OWNER_BASE=str(tmp_path), TMPDIR=str(tmp_path), PBS_JOBID='test',
                   PATH=str(tmp_path)+':'+os.environ['PATH'], HOST_TEST=node)
        result = subprocess.run(['bash', ROOT/'scripts/standalone-worker-v1.pbs'], env=env)
        assert (result.returncode == 0) == (node == 'cpucluster041')
        assert read(ctrl) == cfg and read(tmp_path/'OPS.json') == ops


def test_add_and_remove_worker_without_planner_restart(tmp_path, monkeypatch):
    cfg = fixture(tmp_path)
    now = [0]
    p = Planner(tmp_path, clock=lambda: now[0])
    a = Worker(tmp_path, 'a', 1)
    a.tick(cfg)
    p.tick()
    original = p.assigned.copy()
    path = tmp_path/'OPS.json'
    ops = read(path)
    replace(path, dict(ops, nodes=dict(ops['nodes'], b=ops['nodes']['a'])))
    p.tick()
    assert p.assigned == original and not p.inbox('b').exists()
    b = Worker(tmp_path, 'b', 1)
    b.tick(cfg)
    for i in range(1, 5):
        spec = p.run['tasks'][0]
        p.answers.offer(dict(spec['request'], case=i), priority=[i])
    p.tick()
    a.receive()
    b.receive()
    assert a.queue.keys().isdisjoint(b.queue) and len(a.queue) + len(b.queue) == 5
    assert all(p.assigned[k] == t for k,t in original.items())
    assert b.received == max(t['number'] for t in b.queue.values()) and len(b.queue) >= 2
    # A wall-clock jump cannot age a sequence number or expire an unbounded reservation.
    with monkeypatch.context() as m:
        m.setattr(time, 'time', lambda: 2_000_000_000)
        now[0] = 599
        assert p.heartbeat('b') is not None
        now[0] = 600
        assert p.heartbeat('b') is None
    for w in (a, b):
        replace(w.heartbeat, dict(read(w.heartbeat), seq=2, queued=list(w.queue)))
    key = next(iter(b.queue))
    row = dict(key=key, kind='TEST', node='b', outcome_status='OK')
    b.accept(b.queue.pop(key), row)
    p.tick()
    assert p.answers.rows[key] == row and key not in p.assigned
    append(a.index, dict(row, node='a'))
    p.tick()
    assert p.answers.rows == {key:row}
    replace(path, ops)
    a.next_beat = 0
    a.tick(dict(cfg, state='paused'))
    replace(a.heartbeat, dict(beat(tmp_path), state='running'))
    p.tick()
    b.receive()
    assert not b.queue and len(p.assigned) == 4 and all(n == 'a' for n,_ in p.assigned.values())


def test_checks_fill_memory_gap_without_extending_lookahead(tmp_path):
    fixture(tmp_path, [])
    p = Planner(tmp_path)
    p.ops['nodes']['a'].update(cpu=4, memory=32)
    def offer(stage, name, memory, priority):
        req = dict(route={}, preparation=dict(stage=stage, outputs=[name], inputs={}))
        return p.answers.offer(req, cpu=1, seconds=4000, memory=memory, priority=[priority])

    big = offer('compile', 'big', 25, 8)
    path = p.inbox('a').with_name('heartbeat.json')
    path.parent.mkdir(parents=True)
    h = dict(state='running', cpu=3, memory=12, running=['other'], queued=[])
    replace(path, dict(h, seq=1))
    p.distribute()
    assert list(p.assigned) == [big]  # This alone fills the 900 second window.
    small = offer('compile', 'small', 7, 9)
    checks = [offer('determination', str(i), 2, 13+i) for i in range(3)]
    replace(path, dict(h, seq=2, received=1, queued=[big]))
    p.distribute()
    assert list(p.assigned) == [big, small, *checks[:2]]
    # Neither an unread batch nor a heartbeat with the same queue frees more slots.
    p.distribute()
    replace(path, dict(h, seq=3, received=4, queued=list(p.assigned)))
    p.distribute()
    assert list(p.assigned) == [big, small, *checks[:2]]
    # With one extra CPU but only one byte free, memory still limits the checks.
    replace(path, dict(h, seq=4, cpu=4, received=4, queued=list(p.assigned)))
    p.distribute()
    assert checks[-1] not in p.assigned


def test_compile_shape_modes_and_signal_fallback(tmp_path):
    from trottertracks.rpe_minimal_memory import CompileMemory
    from trottertracks.rpe_minimal_worker import command
    model = CompileMemory([])
    family = 'PR', 'mock', 0
    def reserve(n):
        return model.reservation(family, n, 12, 330, 1.25, 340)
    assert reserve(100) == (330, False)
    model.observe(family, 10, 8)
    model.observe(family, 30, 32)
    assert reserve(8) == (12, False) and reserve(25) == (40, False)
    assert reserve(45) == (60, False) and reserve(90) == (72, True)
    model.ingest(dict(price_units=90, peak_tree_bytes=52, compile_shape=list(family), serial_axes=True))
    assert reserve(90) == (65, True) and model.predict(family, 90) == 96
    model.failures.update([family])
    assert family in model.fallback_after([family])
    model.cells['old'] = family
    model.ingest(dict(price_units=306784, peak_tree_bytes=140, outputs=['prices/old-1.json']))
    assert model.predict(family, 306784) == 140 and not model.fallback_after([family])
    model.fallback = model.fallback_after([family, family])
    assert reserve(90) == (330, False) and len(model.fallback) == 1
    adapter = dict(task_cpu_count=2, preparation_adapter_root='fixed')
    task = dict(request=dict(preparation={}), samer_adapter=adapter, serial_axes=True)
    args = command(dict(preparation_python='test', run_file='RUN'), task, tmp_path)
    assert json.loads(args[-1])['task_cpu_count'] == 1 and adapter['task_cpu_count'] == 2
    assert read(tmp_path/'REQUEST.json') == task['request']


def test_same_r_window_holds_and_fills_only_available_memory(tmp_path, monkeypatch):
    from collections import defaultdict
    from types import SimpleNamespace
    from trottertracks.rpe_minimal_samer import SameR
    cfg = fixture(tmp_path)
    planner = Planner(tmp_path)
    market = SameR.__new__(SameR)
    market.loop = SimpleNamespace(answers=planner.answers, planner=planner)
    market.needed, market.jobs, market.status = {}, {}, {}
    market.backlog, market.promoted = defaultdict(list), {}
    sizes = dict(held=18, large=9, second=8, small=3, tiny=2, later=1)
    for rank, (key, units) in enumerate(sizes.items()):
        cell = dict(id=key, method='PR', formula='mock', prefix=0, q=1, R_outer=units-1)
        pair = key, 0
        market.promoted[pair] = rank
        market.needed[pair] = dict(rounds=[{}] * (10 if key in ('tiny', 'later') else 9)), key, cell, 0
        market.enqueue(pair)
    def sized(item):
        return dict(item, cpu=1, seconds=10, memory=item.get('price_units', 1))
    def offer(case, key, cell, i):
        planner.answers.pending[key] = dict(key=key, priority=market.priority(case, cell, i),
                                            price_units=sizes[key])
        return key
    market.offer = offer
    nodes = dict(a=dict(cpu=1, memory=10))
    market.fill(sized, 1, nodes, {})
    assert list(market.jobs.values()) == ['large', 'second'] and market.status['memory_held'] == 1
    free = dict(a=[2, 5])
    gaps = market.fill_gaps(sized, free)
    assert next(gaps)['key'] == 'small'
    free['a'] = [1, 2]
    assert next(gaps)['key'] == 'tiny'
    free['a'] = [0, 0]
    assert not list(gaps) and 'later' not in planner.answers.pending
    # A completion frees 10. Even with the gap job queued first the large job starts first.
    worker = Worker(tmp_path, 'a', 1)
    worker.queue = {k:sized(planner.answers.pending[k]) for k in ('tiny','large','second')}
    replace(tmp_path/'OPS.json', dict(planner.ops, nodes=nodes))
    starts = []
    monkeypatch.setattr(worker, 'start', lambda task, ops: starts.append(task['key']))
    worker.tick(cfg)
    assert starts == ['large']
    def smaller(t):
        return dict(sized(t), memory=1)
    market.fill(smaller, 1, nodes, {})
    assert market.status['memory_held'] == 0
    assert next(market.fill_gaps(smaller, dict(a=[1, 1])))['key'] == 'held'


def test_one_serial_measurement_unlocks_shape():
    from trottertracks.rpe_minimal_memory import CompileMemory
    model = CompileMemory([])
    family = ('PR','4th',0)
    model.observe(('PR','4th(m5_best)',0), 2**26, 2**34)
    def reserve(n, one=False):
        return model.reservation(family, n, 10, 500*2**30, 1.25, 340*2**30, one)
    assert reserve(2**27) == (500*2**30, False)
    assert reserve(2**27, True) == (40*2**30, True)
    model.observe(family, 2**27, 24*2**30, True)
    assert reserve(2**28) == (60*2**30, True)


def test_serial_probe_does_not_block_smaller_work_or_bypass_defer(tmp_path, monkeypatch):
    cfg = fixture(tmp_path)
    worker = Worker(tmp_path,'a',1)
    starts = []
    monkeypatch.setattr(worker, 'start', lambda task, ops: starts.append(task['key']))
    probe = dict(key='probe', number=1, serial_probe=True, priority=[0], cpu=1, memory=2**30, seconds=2)
    task = dict(key='other', number=2, priority=[1], cpu=1, memory=1, seconds=2)
    worker.queue = {'other':task, 'probe':probe}
    worker.active['busy'] = dict(cpu=0, memory=1)
    monkeypatch.setattr(worker, 'collect', lambda:None)
    worker.tick(cfg)
    assert starts == ['other']
    starts.clear()
    worker.queue['other'] = task
    worker.active.clear()
    append(worker.directory/'inbox.jsonl', dict(priority_only=True, assign=[dict(task,price_deferred=True)]))
    worker.tick(cfg)
    assert starts == ['probe']
    worker.tick(cfg)
    assert starts == ['probe']
    append(worker.directory/'inbox.jsonl', dict(priority_only=True, assign=[task]))
    worker.tick(cfg)
    assert starts == ['probe','other']


def test_withdrawn_marker_is_neither_failure_nor_measurement(tmp_path, monkeypatch):
    from trottertracks import rpe_minimal_worker as worker
    fixture(tmp_path)
    w = Worker(tmp_path, 'a', 2)
    p = Planner(tmp_path)
    key = 'measured-path'
    task = dict(key=key, kind='PREPARATION:compile', number=42744, serial_probe=True,
                samer_adapter={'fixed':True}, memory=1000, cpu=1, seconds=10,
                priority=[8,0,-1], dependencies=[], compile_shape=['PR','4th',0])
    append(p.inbox('a'), dict(assign=[task]))
    p = Planner(tmp_path)
    p.answers.pending[key] = dict(task, priority=[11,2,1])
    mark = dict(task, boot=w.boot, pid=123, ticks=456, pgid=123, error='withdrawn')
    replace(w.markers/(key+'.json'), mark)
    w.active[key] = mark
    monkeypatch.setattr(worker, 'kill_group', lambda _: 1/0)
    monkeypatch.setattr(worker, 'identity', lambda _:456)
    w.collect()
    assert key in w.active
    monkeypatch.setattr(worker, 'identity', lambda _:None)
    w.collect()
    assert key not in w.active and w.errors[key]==[42744,'withdrawn'] and not entries(tmp_path)
    replace(w.heartbeat,dict(state='running', seq=1, errors=w.errors, running=[], queued=[],
                             cpu=1, memory=10000, received=42744))
    p.distribute()
    assert key not in p.answers.pending and key not in p.assigned
    for instance in (p, Planner(tmp_path)):
        assert not instance.count[key] and key not in instance.last_error
        assert key not in instance.retry_memory and key not in instance.assigned
        assert not instance.preparation_failures and not instance.signal_reissued


def test_group_spans_horizons_but_separates_rte_and_formulas():
    from test_rpe_kappa_price_screen import scenario
    from trottertracks.rpe_minimal_screen import WaveScreen, comparison_group, report
    from trottertracks.rpe_minimal_samer import above_leader, SameR
    from types import SimpleNamespace
    s = scenario('H4', leader_price=1)
    def candidate(name, prefix, formula='2nd'):
        rounds = [dict(s.leader['rounds'][0], id=name+str(m), prefix=prefix, formula=formula, m=m)
                  for m in (0,1)]
        for cell in rounds:
            s.direct(dict(rounds=[cell]), 100)
        return dict(s.leader, id=name, prefix=prefix, formula=formula, rounds=rounds, M=1)
    rivals = [candidate('pr', 3), candidate('rte', 0), candidate('y', 3, '4th'),
              candidate('m5', 3, '4th(m5_best)')]
    layers = [('H4', c['formula'], c['prefix'], 2) for c in rivals]
    screen = WaveScreen(s.plan, [s.leader, *rivals], [s.winner], s.current, layers=layers)
    assert len({comparison_group(c) for c in rivals}) == 4
    assert [above_leader(screen, dict(configuration_id=c['id'])) for c in rivals] == [True,False,False,False]
    assert screen.finalists()['PR_DF/2nd']['configuration_id'] == s.leader['id']
    done = ('REFINED_TO_RELATIVE_TOLERANCE',)
    progress = {('2nd',1,1,2,0):done, ('2nd',3,1,2,1):('OPEN',), ('2nd',0,1,2,1):('OPEN',)}
    adaptive = SimpleNamespace(family_progress=progress)
    assert not report(screen, adaptive, [], {})[1]
    progress['2nd',3,1,2,1] = done
    assert set(report(screen, adaptive, [], {})[1]) == {'PR_DF/2nd'}
    market = SameR.__new__(SameR)
    market.promoted = {('later', 0):0}
    assert market.priority(s.leader, dict(id='early'), 0, [2,1]) < market.priority(
        rivals[0], dict(id='later'), 0, [2,1])


def test_exploratory_group_requires_own_priced_peer():
    from run_rpe_hchain_round import exploratory_price_candidates, optimizer
    from trottertracks.rpe_minimal_screen import comparison_group
    rows = [dict(method='PR_DF', configuration_id=str(i), M=m, prefix=p, formula=f,
                 allocations=[dict(status=optimizer.FAIL, smallest_grid_k=0)])
            for i,(m,p,f) in enumerate([(1,1,'4th'), (2,2,'4th'), (1,0,'4th'), (1,1,'4th(m5_best)')])]
    rows[0].update(best={}, prices=[1])
    results = dict(PR_DF=dict(by_configuration=rows, stop_reason=None))
    assert exploratory_price_candidates(results, adaptive=True, group=comparison_group) == {'1'}


def test_terminal_only_keeps_the_group_price_snapshot(monkeypatch):
    from types import SimpleNamespace
    from trottertracks import rpe_minimal_loop as loop
    r = loop.Round.__new__(loop.Round)
    r.started, r.rebuild, r.samer = True, False, object()
    r.state = dict(decisions=[])
    row = dict(kind='PREPARATION:determination', key='a', screen=True, directory='mock')
    r.answers = SimpleNamespace(rows={'a':row})
    r.index = lambda rows: None
    r.planner = SimpleNamespace(issues={}, record=lambda **kw: None, screen_status=dict(points=1))
    monkeypatch.setattr(loop, 'read', lambda path: dict(request_id='check', terminal_version=1))
    rows = [dict(configuration_id='case')]
    r.last_results = dict(PR_DF=dict(by_configuration=rows))
    calls = []
    r.determinations = calls.append
    r.actions = [('b', dict(kind='TERMINAL'))]
    r.advance({(row['kind'], 'a')})
    assert calls == [rows] and r.planner.screen_status == dict(points=1, requests=dict(TERMINAL=1))


def test_terminal_projection_needs_the_entire_bound_grid(tmp_path):
    from copy import deepcopy
    from fractions import Fraction
    from types import SimpleNamespace
    import rpe_hchain_q3 as q3
    from trottertracks.rpe_minimal_wave import (TerminalAllFail, kappa_rows, price_cohorts,
        allocation_id, check_action, TERMINAL, VERSION, EPSILON, allocation_menu)
    policy = dict(grid=dict(min_k=0, max_k=1, divisor=1), compare_paper=False)
    case = dict(method='PR_DF', formula='2nd', prefix=1, rounds=[dict(id='physical')])
    checks, items, jobs = [], [], {}
    for k, vector in enumerate(allocation_menu(0, policy)):
        shots = dict(configuration_id='cfg', N_X=list(vector[::2]), N_Y=list(vector[1::2]))
        aid = allocation_id(shots)
        jobs[k] = dict(shots, kind='PR_DF', outcome_status='INCONCLUSIVE')
        items.append(dict(shots, job=k, status='INCONCLUSIVE', vector=vector, smallest_grid_k=k))
        action = check_action(dict(shots, allocation=aid), 'TERMINAL', terminal_version=TERMINAL)
        source = dict(configuration_id='cfg', source_job='run', signal_packet_sha256='packet',
                      view_commit=q3.RISK_COMMIT, route=q3.KIND, evaluator='rpe_total_risk')
        checks.append(dict(source=source, evaluator=VERSION, terminal_version=TERMINAL,
                           allocation=aid, request_id=action['id'], lower='1/4'))
    row = dict(configuration_id='cfg', allocations=items, minimum_status='NO_CONFIRMED_GRID_POINT')
    state = dict(problem=dict(search=dict(scaled_shots=policy)), prices={}, decisions=checks[:1],
                 entries={'cfg':dict(signal_packet_sha256='packet')})
    loop = SimpleNamespace(state=state, plan=dict(owner='run'), cases={'cfg':case},
        answers=SimpleNamespace(rows=jobs), search=SimpleNamespace(allocations={'cfg':row}), upper=lambda k:1)
    projection = TerminalAllFail(loop)
    assert not projection.update(set(), ()) and not projection.failed
    last = checks[-1]
    for invalid in (dict(lower=str(Fraction(EPSILON)**2)), dict(lower='2'), dict(request_id='other'),
                    dict(source=dict(last['source'], signal_packet_sha256='other')),
                    dict(terminal_version='other'), dict(evaluator='other')):
        assert not projection.update(set(), [dict(last, **invalid)]) and not projection.failed
    saved = deepcopy((row, checks))
    state['entries'].clear()
    assert not projection.update(set(), [last]) and not projection.failed
    state['entries']['cfg'] = dict(signal_packet_sha256='packet')
    assert projection.update(set(), [last]) == {'cfg'}
    assert projection.update(set(), []) == set()
    frontier = [('PR_DF/2nd', 'NO_FEASIBLE_OBSERVED')]
    assert not price_cohorts(loop.cases, [row], state, frontier)
    assert price_cohorts(loop.cases, [row], state, frontier, all_failed=projection.failed) == {'PR_DF/2nd'}
    assert kappa_rows({}, {}, [row], {}, {}, all_failed=projection.failed) == [
        dict(configuration_id='cfg', minimum_status='NO_GRID_POINT_MEETS_LIMIT')]
    assert (row, checks) == saved
    for field in ['execution_hold', 'technical_recovery_only']:
        assert not projection.covered('cfg', dict(row, **{field:True}))
    assert not projection.covered('cfg', dict(row, allocations=items[:1]))
    for invalid in (dict(status='PASS'), dict(status='PRICE_DEFERRED'), dict(N_X=[99])):
        assert not projection.covered('cfg', dict(row, allocations=[items[0], dict(items[1], **invalid)]))
    del jobs[1]
    assert projection.update({('PR_DF', 'cfg')}, []) == {'cfg'} and not projection.failed
    # A compact, unpriced import must bind to its own Q3 request.
    state['entries'].clear()
    loop.plan['binding'] = 'fixed'
    request = dict(configuration_id='cfg', N_X=items[0]['N_X'], N_Y=items[0]['N_Y'], route=dict(binding='fixed', configurations={
        'cfg':dict(signal_packet=dict(sha256='packet'))}))
    replace(tmp_path/'REQUEST.json', request)
    jobs[0]['directory'] = str(tmp_path)
    jobs[1] = dict(shots, kind='PR_DF', outcome_status='INCONCLUSIVE')
    assert not projection.update({('PR_DF', 'cfg')}, [])
    items[0]['job'] = scientific_key(request)
    jobs[items[0]['job']] = jobs.pop(0)
    assert projection.update({('PR_DF', 'cfg')}, []) == {'cfg'}


def test_terminal_calibration_keeps_shared_work_and_reopens():
    from types import SimpleNamespace
    from trottertracks.rpe_minimal_samer import SameR
    market = SameR.__new__(SameR)
    market.active = {'lost', 'pass'}
    market.loop = SimpleNamespace(all_failed={'lost'}, seen=set(),
        cases={cid:dict(rounds=[dict(id=cid)]) for cid in ('lost', 'pass', 'next')})
    shared, own = ('probe', 0), ('probe', 1)
    market.needed = {pair:(market.loop.cases['lost'], 'lost', {}, pair[1]) for pair in (shared, own)}
    market.missing = {'lost':[shared, own], 'pass':[shared], 'next':[own]}
    market.jobs, market.deferred, market.unreadable = {}, set(), set()
    market.backlog = {'both':[(1, own), (2, shared)]}
    market.reconsider(None)
    assert market.allfail_paths == market.deferred == {own}
    assert market.backlog['both'] == [(2, shared)]
    offered = []
    market.enqueue = offered.append
    market.active.add('next')
    market.reconsider(None)
    market.reconsider(None)
    assert not market.deferred and not market.allfail_paths and offered == [own]


def test_terminal_allfail_does_not_pause_assigned_calibration():
    from collections import Counter
    from types import SimpleNamespace
    from trottertracks.rpe_minimal_samer import SameR
    market = SameR.__new__(SameR)
    market.deferred = market.allfail_paths = {('probe', i) for i in range(3)}
    market.needed = {p:({}, 'cell', {}, p[1]) for p in market.deferred}
    market.jobs = {p:p[1] for p in market.deferred}
    market.status, market.backlog, market.bands = {}, {}, Counter()
    answers = SimpleNamespace(rows={}, pending={2:dict(samer_adapter=True, compile_shape='X')})
    planner = SimpleNamespace(assigned={0:('node', {}), 1:('node', {})})
    market.loop = SimpleNamespace(answers=answers, planner=planner)
    market.priority = lambda *args: [0]
    market.fill(lambda item: dict(cpu=1, memory=1, seconds=1), 1,
                {'node':dict(cpu=2, memory=3)}, {'node':dict(running={0})})
    assert answers.pending[0] == answers.pending[1] == {}
    assert answers.pending[2]['price_deferred']


def test_h68_refresh_legacy_queue_keeps_running_and_assignment(tmp_path):
    from types import SimpleNamespace
    from trottertracks.rpe_minimal_h68 import StageOne
    from trottertracks.rpe_minimal_memory import CompileMemory
    cfg = fixture(tmp_path, [])
    cfg['h68_stage1'] = {'root':'fixed'}
    ops = read(tmp_path/'OPS.json')
    ops['nodes']['a']['memory'] = 32*2**30
    replace(tmp_path/'OPS.json', ops)
    w = Worker(tmp_path, 'a', 1)
    w.tick(cfg)
    p = Planner(tmp_path)
    stage = StageOne.__new__(StageOne)
    stage.memory = CompileMemory((), seed_h4=False)
    stage.physical_peaks, stage.predictions, stage.status = {}, {}, {}
    p.selector = SimpleNamespace(loop=SimpleNamespace(stage1=stage, precision=None))
    def offer(i):
        return p.answers.offer(dict(route={}, preparation=dict(stage='compile',
            inputs={'PLAN.json':'plan'}, source={'commit':'fixed'},
            outputs=[f'prices/legacy-{i}.json'])), price_units=40000)
    active, waiting = offer(0), offer(1)
    p.distribute()
    w.receive()
    running = w.queue.pop(active)
    w.active[active] = running
    before = w.queue[waiting]
    stage.observe([dict(outputs=['prices/legacy-3.json'], price_units=40000,
                        peak_tree_bytes=40*2**30, outcome_status='PREPARATION_FAILED')])
    replace(w.heartbeat,dict(beat(tmp_path),seq=2,received=2,running=[active],queued=[waiting]))
    p.distribute()
    w.receive()
    assert w.queue[waiting] == dict(before, memory=50*2**30)
    assert w.active[active] == running and running['memory'] < 16*2**30
    assert p.assigned[active][1] == running and p.issued['preparation'] == 2
    w.active.clear()
    w.tick(cfg)
    assert waiting in w.queue and not w.errors


def test_manual_hold_preserves_receipt_and_never_relaunches_old_number(tmp_path, monkeypatch):
    cfg = fixture(tmp_path, [])
    p = Planner(tmp_path)
    outputs = ['prices/cell-2.json']
    req = dict(route={}, preparation=dict(stage='compile', outputs=outputs, inputs={}, source=dict(commit='fixed')))
    key = p.answers.offer(req, price_units=1000)
    w = Worker(tmp_path, 'a', 1)
    w.tick(cfg)
    p.distribute()
    w.receive()
    old = w.queue[key]
    holds = {key:dict(number=old['number'],output=outputs[0],source='fixed',units=1000,memory=100000)}
    w.held_compile = holds
    w.active[key] = dict(old, pid=999, boot='different')
    replace(w.markers/(key+'.json'), w.active[key])
    def unexpected_signal(*args):
        raise AssertionError('second signal')
    monkeypatch.setattr(w, 'cancel', unexpected_signal)
    w.collect_one(key, w.active[key])
    assert w.errors[key] == [old['number'], 'withdrawn']
    path = result_path(tmp_path, old)
    data = path.parent/'immutable'
    data.mkdir(parents=True)
    path.symlink_to(data.name)
    row = dict(kind=old['kind'], key=key, node='a', directory=str(path), outputs=outputs,
               outcome_status='PREPARATION_FAILED', failure_phase='PROVIDER_RETURN', peak_tree_bytes=80000)
    replace(data/'RESULT.json', dict(row, files={}))
    append(w.index,row)
    assert key in Planner(tmp_path, held_compile=holds).answers.rows
    path.rename(path.with_suffix('.held'))
    assert key in Planner(tmp_path, held_compile=holds).answers.rows
    holds[key]['release'] = True
    restart = Planner(tmp_path, held_compile=holds)
    assert restart.answers.pending[key]['request'] == old['request']
    assert restart.retry_memory[key] == 100000
    assert key not in Worker(tmp_path, 'a', 2, held_compile=holds).queue
    assert read(data/'RESULT.json')['key'] == key


def test_backfill_budget_and_pressure(tmp_path, monkeypatch):
    from trottertracks import rpe_minimal_worker as mod
    G = mod.GIB
    now = [0.]
    w = Worker(tmp_path, 'a', 1, clock=lambda: now[0])
    mem = tmp_path/'meminfo'
    def available(n):
        mem.write_text(f'MemAvailable: {n*G//1024} kB\n')
        return mod.available_memory(mem)
    b = w.live
    assert b.budget(w, available(110), True) == 70*G
    now[0] = 60
    def item(n, extra):
        task = dict(key=str(n), pid=n, pgid=n, ticks=n, number=n, launch=n,
                    memory=16*G, boot=w.boot, backfill=extra)
        replace(w.markers/(str(n)+'.json'), task)
        w.active[str(n)] = task
    item(1, True)
    item(2, True)
    item(3, False)
    signals = []
    monkeypatch.setattr(mod, 'group_usage', lambda gs: {n:(n*G, 5*n) for n in gs})
    monkeypatch.setattr(mod, 'process_stat', lambda pid, g: (pid, None, None))
    monkeypatch.setattr(mod.os, 'killpg', lambda g,s: signals.append((g,s)))
    assert b.budget(w, available(100), True) == (100-40-10-15-14)*G
    assert b.budget(w, available(24), True) == 0 and not signals
    assert b.budget(w, available(23), True) == 0
    assert signals == [(2, signal.SIGTERM)] and w.active['2']['returning'] == 10
    del w.active['2']
    assert not b.budget(w, available(31), True)
    assert signals[-1] == (1, signal.SIGTERM)
    del w.active['1']
    assert not b.budget(w, available(90), True)
    now[0] += 299
    assert not b.budget(w, available(90), True)
    now[0] += 1
    assert b.budget(w, available(90), True) == 50*G
    item(4, True)
    monkeypatch.setattr(mod, 'group_usage', lambda gs: {})
    assert b.budget(w, available(90), True) == 0
    assert b.budget(w, available(10), False) == 0 and len(signals) == 2


def test_backfill_normal_pass_first_and_limits(tmp_path, monkeypatch):
    from trottertracks import rpe_minimal_worker as mod
    G = mod.GIB
    cfg = fixture(tmp_path)
    ops = read(tmp_path/'OPS.json')
    ops.update(live_memory_backfill=True, nodes=dict(a=dict(cpu=10, memory=340*G)))
    replace(tmp_path/'OPS.json', ops)
    w = Worker(tmp_path, 'a', 1, memory=lambda: 60*G)
    w.active['existing'] = dict(memory=338*G, cpu=1, key='existing')
    def start(task, ops):
        w.active[task['key']] = task
    monkeypatch.setattr(w, 'start', start)
    for i,(size,duration) in enumerate([(17,100),(5,1801),(16,1800),(2,200),(6,10),(3,10)]):
        w.queue[i] = dict(key=i, memory=size*G, seconds=duration, cpu=1, priority=[i], number=i)
    w.queue[5]['price_deferred'] = True
    w.tick(cfg)
    assert list(w.active) == ['existing',3,2]
    assert w.active[2]['backfill'] and 'backfill' not in w.active[3]
    assert beat(tmp_path)['memory'] == 0 and beat(tmp_path)['cpu'] == 7
    assert set(w.queue) == {0,1,4,5}
    w.memory = lambda: (_ for _ in ()).throw(OSError('unavailable'))
    w.tick(cfg)
    assert list(w.active) == ['existing',3,2]


def test_backfill_term_requeues_same_request(tmp_path):
    from trottertracks import rpe_minimal_worker as mod
    G = mod.GIB
    cfg = fixture(tmp_path, [.65])
    ops = read(tmp_path/'OPS.json')
    ops.update(live_memory_backfill=True, nodes=dict(a=dict(cpu=2, memory=G)))
    replace(tmp_path/'OPS.json', ops)
    available = [80*G]
    w = Worker(tmp_path, 'a', 1, memory=lambda: available[0])
    w.tick(cfg)
    planner = Planner(tmp_path)
    planner.tick()
    _,task = next(iter(planner.assigned.values()))
    w.active['base'] = dict(key='base', cpu=1, memory=G)
    w.tick(cfg)
    key = task['key']
    assert w.active[key]['backfill']
    wait_for(lambda: log(tmp_path))
    available[0] = 23*G
    w.tick(cfg)
    wait_for(lambda: (w.tick(cfg),key in w.queue)[1])
    assert w.queue[key] == task and w.live.stats['stopped']==1
    assert not w.errors and not entries(tmp_path)
    planner.tick()
    assert not planner.retry_memory and not planner.exhausted(key)
    available[0] = 80*G
    w.tick(cfg)
    assert key in w.queue
    del w.active['base']
    wait_for(lambda: (w.tick(cfg),entries(tmp_path))[1])
    assert len(log(tmp_path))==2 and len(entries(tmp_path))==1
    assert entries(tmp_path)[0]['key']==key and not w.errors


def test_backfill_disabled_keeps_running_on_restart(tmp_path):
    from trottertracks.rpe_minimal_worker import GIB
    cfg = fixture(tmp_path, [.35])
    ops = read(tmp_path/'OPS.json')
    ops.update(live_memory_backfill=True, nodes=dict(a=dict(cpu=2, memory=GIB)))
    replace(tmp_path/'OPS.json', ops)
    first = Worker(tmp_path, 'a', 1, memory=lambda: 80*GIB)
    first.tick(cfg)
    planner = Planner(tmp_path)
    planner.tick()
    first.active['base'] = dict(key='base', cpu=1, memory=GIB)
    first.tick(cfg)
    wait_for(lambda: log(tmp_path))
    replace(tmp_path/'OPS.json', dict(ops, live_memory_backfill=False))
    w = Worker(tmp_path, 'a', 2, memory=lambda: 10*GIB)
    wait_for(lambda: (w.tick(dict(cfg,version=2)), entries(tmp_path))[1])
    assert entries(tmp_path)[0]['backfill'] and w.live.stats['stopped'] == 0
    assert not w.errors and len(log(tmp_path)) == 1
    for child in first.children:
        child.wait(timeout=3)


@pytest.mark.parametrize('molecule',['H6','H8'])
def test_h68_marked_work_respects_blocked_memory_and_cpu_floor(tmp_path, monkeypatch, molecule):
    from trottertracks.rpe_minimal_worker import GIB
    cfg = fixture(tmp_path)
    replace(tmp_path/'RUN.json', dict(read(tmp_path/'RUN.json'), molecule=molecule))
    ops = dict(read(tmp_path/'OPS.json'), live_memory_backfill=True,
               nodes=dict(a=dict(cpu=10, memory=340*GIB)))
    replace(tmp_path/'OPS.json', ops)
    w = Worker(tmp_path, 'a', 1, memory=lambda: 100*GIB)
    w.active['existing'] = dict(memory=330*GIB, cpu=1, key='existing')
    monkeypatch.setattr(w, 'start', lambda t, ops: w.active.update({t['key']:t}))
    for i, size in enumerate([60, 2, 3]):
        w.queue[i] = dict(key=i, memory=size*GIB, seconds=10, cpu=1, priority=[i],
                          number=i+1, backfill_only=i>0)
    w.tick(cfg)
    assert w.active[1]['backfill'] and list(w.queue) == [0, 2]
    assert beat(tmp_path)['cpu'] == 8 and beat(tmp_path)['memory'] == 10*GIB
    replace(tmp_path/'OPS.json', dict(ops, live_memory_backfill=False))
    w.tick(cfg)
    assert 2 in w.queue and w.active[1]['backfill']
    del w.queue[0]
    w.tick(cfg)
    assert not w.active[2].get('backfill')  # normal admission when no longer blocked


@pytest.mark.parametrize('molecule',['H6','H8'])
def test_h68_backfill_after_normal_dispatch(tmp_path, molecule):
    from trottertracks.rpe_minimal_worker import GIB
    fixture(tmp_path, [.1]*10)
    cfg = dict(read(tmp_path/'RUN.json'), molecule=molecule)
    cfg['tasks'][0].update(memory=80*GIB, seconds=30000)
    cfg['tasks'][1].update(memory=17*GIB)
    cfg['tasks'][2].update(seconds=1801)
    cfg['tasks'][3].update(memory=16*GIB, seconds=1800)
    replace(tmp_path/'RUN.json', cfg)
    ops = dict(read(tmp_path/'OPS.json'), live_memory_backfill=True,
               nodes=dict(a=dict(cpu=12, memory=340*GIB)))
    replace(tmp_path/'OPS.json', ops)
    p = Planner(tmp_path)
    hb = p.inbox('a').with_name('heartbeat.json')
    hb.parent.mkdir(parents=True)
    beat_data = dict(state='running', cpu=10, memory=0, running=[], queued=[], received=0)
    replace(hb, dict(beat_data, seq=1))
    p.distribute()
    assert [(t['request']['case'], t.get('backfill_only',False)) for n,t in p.assigned.values()] == [
        (0,False),(3,True),(4,True)]
    replace(hb, dict(beat_data, seq=2))
    p.distribute()
    assert len(p.assigned)==3
    replace(hb, dict(beat_data, seq=3, received=3, queued=list(p.assigned), cpu=11))
    p.distribute()
    assert len(p.assigned)==4 and list(p.assigned.values())[-1][1]['request']['case']==5


@pytest.mark.parametrize('free_memory',[0,2**30])
def test_width_leaves_queue_and_running_intact_and_blocks_new_assignments(tmp_path,free_memory):
    from types import SimpleNamespace as NS
    from trottertracks.rpe_minimal_h68_closing import H68Closing
    fixture(tmp_path,[.1]*5)
    replace(tmp_path/'RUN.json',dict(read(tmp_path/'RUN.json'),molecule='H8'))
    replace(tmp_path/'OPS.json',dict(read(tmp_path/'OPS.json'),live_memory_backfill=True,
                                    nodes=dict(a=dict(cpu=14,memory=2**30))))
    p = Planner(tmp_path)
    widths = NS(blocked=set(),rows={})
    stage = NS(widths=widths,status={},pr_widths=NS(cells={}))
    closing = H68Closing.__new__(H68Closing)
    closing.l,closing.market,closing.update = NS(planner=p),stage,lambda sized:None
    p.selector = NS(loop=NS(stage1=stage,closing=closing,precision=None))
    for task in p.answers.pending.values():
        i = task['request']['case']
        task.update(kind='PREPARATION:compile',seconds=30000 if i==0 else 30)
        task['request']['preparation'] = dict(outputs=[f'prices/p{i}-0.json'])
    hb = p.inbox('a').with_name('heartbeat.json')
    hb.parent.mkdir(parents=True)
    row = dict(state='running',cpu=14,memory=free_memory,running=[],queued=[],received=0)
    widths.blocked = {'p2','p3','p4'}
    replace(hb,dict(row,seq=1))
    p.distribute()
    queued,running = p.assigned
    before = json.dumps(p.assigned,sort_keys=True)
    widths.blocked = {'p0','p1','p2','p3'}
    replace(hb,dict(row,seq=2,running=[running],queued=[queued],received=2))
    p.distribute()
    assert json.dumps({k:p.assigned[k] for k in [running,queued]},sort_keys=True)==before
    assert [t['request']['case'] for n,t in p.assigned.values()]==[0,1,4]
    assert bool(list(p.assigned.values())[-1][1].get('backfill_only')) == (free_memory==0)


@pytest.mark.parametrize('decision', ['合格', '幅なし'])
def test_h68_queue_deferral_ignores_start_race_and_releases_on_invalidation(tmp_path,decision):
    from types import SimpleNamespace as Obj
    from trottertracks.rpe_minimal_h68_closing import H68Closing
    cfg = fixture(tmp_path, [])
    w = Worker(tmp_path,'a',1)
    w.tick(cfg)
    p = Planner(tmp_path)
    keys = [p.answers.offer(dict(route={}, preparation=dict(stage='compile',
             inputs={'PLAN.json':'p'},source={'commit':'fixed'},outputs=[f'prices/c{i}-0.json'])),
             priority=[-3],compile_shape=('B0I','4th',11)) for i in range(3)]
    p.distribute()
    w.receive()
    live,race,park = keys
    assert set(keys)==w.queue.keys()
    original = w.queue.copy()
    w.active.update((k,w.queue.pop(k)) for k in (live,race))
    replace(w.heartbeat,dict(beat(tmp_path),seq=2,received=3,running=[live],queued=[race,park]))
    stage = Obj(widths=Obj(rows={},pending={'TRUNCATED_PF/4th'},invalid={},blocked=set()),
                status={},pr_widths=Obj(cells={}))
    closing = H68Closing.__new__(H68Closing)
    closing.update = lambda sized: None
    loop = Obj(planner=p,stage1=stage,precision=None,closing=closing)
    closing.l,closing.market = loop,stage
    p.selector = Obj(loop=loop)
    p.distribute()
    w.receive()
    assert w.active=={k:original[k] for k in (live,race)}
    assert w.queue[park]==dict(original[park],price_deferred=True)
    assert Planner(tmp_path).assigned[park][1]==w.queue[park]
    replace(w.heartbeat,dict(beat(tmp_path),seq=3,received=3,running=[live,race],queued=[park]))
    stage.widths.pending.clear()
    if decision=='合格':
        stage.widths.rows['TRUNCATED_PF/4th'] = 1
        p.distribute()
        w.receive()
        assert w.queue[park]==dict(original[park],price_deferred=True)
        stage.widths.rows.clear()
        stage.widths.invalid['TRUNCATED_PF/4th'] = True
        replace(w.heartbeat,dict(beat(tmp_path),seq=4))
    p.distribute()
    w.receive()
    assert w.queue[park]==original[park] and not w.errors
    assert p.issued['preparation']==3


def test_pure_rte_filter_keeps_running_and_parks_assigned_only(tmp_path):
    from types import SimpleNamespace as Obj
    from trottertracks.rpe_minimal_h68 import StageOne
    cfg = fixture(tmp_path,[.1]*4)
    replace(tmp_path/'RUN.json',dict(read(tmp_path/'RUN.json'),molecule='H8'))
    ops = dict(read(tmp_path/'OPS.json'),live_memory_backfill=True,nodes=dict(a=dict(cpu=32,memory=2**30)))
    replace(tmp_path/'OPS.json',ops)
    w = Worker(tmp_path,'a',1)
    w.tick(cfg)
    p = Planner(tmp_path)
    keys = list(p.answers.pending)
    cases = {}
    for i,(k,t) in enumerate(p.answers.pending.items()):
        t['request']['configuration_id'] = k
        cases[k] = dict(method='PR_DF',prefix=int(i==3),formula='4th')
    p.run['limits'] = dict(q3=2)
    p.distribute()
    w.receive()
    live,waiting,not_sent,pr = keys
    w.active[live] = w.queue.pop(live)
    replace(w.heartbeat,dict(beat(tmp_path),seq=2,running=[live],queued=[waiting],received=2))
    stage = StageOne.__new__(StageOne)
    stage.seed,stage.status = set(),{}
    stage.loop = Obj(stage1=stage,precision=None,cases=cases,planner=p)
    p.selector = Obj(loop=stage.loop)
    p.run['limits'] = {}
    p.answers.pending.pop(waiting)
    p.answers.pending.pop(live)
    p.distribute()
    w.receive()
    assert not w.errors and list(w.active)==[live]
    assert w.queue[waiting]['price_deferred'] and not_sent not in w.queue and pr in w.queue
    assert stage.excluded_task(dict(request=dict(configuration_id=waiting),key='q3'))
    stage.loop.answers = Obj(rows={'source':dict(configuration_id=waiting)})
    assert stage.excluded_task(dict(request={},precision_adapter=True,dependencies=['source'],key='v2'))
    stage.memory = Obj(cells={'x':('PR','2nd',0),'y':('PR','2nd',2)})
    stage.consumers = {}
    for stage_name in ('compile','audit','signal'):
        name = 'signals/x.json' if stage_name=='signal' else 'prices/x-0.json'
        outputs = [name]
        task = dict(request=dict(preparation=dict(outputs=outputs,stage=stage_name)),key='old')
        assert stage.excluded_task(task)
        outputs.append('prices/y-0.json')
        assert not stage.excluded_task(task)


def test_status_includes_monitor_fields_and_survives_optional_report_failure(tmp_path):
    from types import SimpleNamespace as Obj
    fixture(tmp_path, [.1])
    p = Planner(tmp_path)
    stage = Obj(status={})
    loop = Obj(stage1=stage, precision=Obj(dispatch=lambda *_: None, report=lambda: {}))
    p.selector = Obj(loop=loop)
    p.run['monitor_version'] = 1
    fields = dict(reference={'RTE/2nd': {'state': '対象外（参考）'}},
                  pr_width={'groups': {}}, queue_deferred={})
    def report(*args):
        stage.status.update(fields)
    p.monitor = Obj(requests=lambda: [], add=lambda *_: None, refresh=lambda: None,
                    promote=lambda *_: set(), report=report)
    p.distribute()
    assert read(tmp_path/'status.json')['h68_stage1'] == fields
    def broken(*args):
        raise OSError('monitor unavailable')
    p.monitor.report = broken
    stage.status = {'direct': 4}
    p.distribute()
    assert read(tmp_path/'status.json')['h68_stage1'] == stage.status


def test_h6_long_pf_extra_keeps_limits_and_only_runs_as_backfill(tmp_path, monkeypatch):
    from trottertracks.rpe_minimal_worker import GIB, backfill_size
    cfg = fixture(tmp_path)
    replace(tmp_path/'RUN.json', dict(read(tmp_path/'RUN.json'), molecule='H6'))
    ops = dict(read(tmp_path/'OPS.json'), live_memory_backfill=True,
               nodes=dict(a=dict(cpu=10, memory=340*GIB)))
    replace(tmp_path/'OPS.json', ops)
    w = Worker(tmp_path, 'a', 1, memory=lambda: 100*GIB)
    monkeypatch.setattr(w, 'collect', lambda: None)
    w.active['other'] = dict(memory=270*GIB, cpu=1, key='other')
    monkeypatch.setattr(w, 'start', lambda t, ops: w.active.update({t['key']:t}))
    task = dict(key='pf', memory=14*GIB, seconds=4015, cpu=1, priority=[-.5,4853],
                precision_adapter={'v':2}, pf_backfill='TRUNCATED_PF/2nd',
                pf_spare=True, backfill_only=True, number=4)
    assert backfill_size(task,h6=True) and not backfill_size(task)
    for change in (dict(memory=16*GIB+1), dict(diagnostic='test'), dict(precision_adapter=None),
                   dict(pf_backfill='PR_DF/2nd'), dict(pf_backfill='')):
        assert not backfill_size(dict(task,**change),h6=True)
    w.queue['pf'] = task
    w.queue['full'] = dict(task, key='full',pf_backfill='FULL_PF/4th(m5_best)',priority=[-.5,4991])
    w.tick(cfg)
    assert w.active['pf']['backfill'] and 'full' in w.queue
    assert w.live.stats['pf_started']==1 and beat(tmp_path)['cpu']==8
    assert beat(tmp_path)['memory']==70*GIB


@pytest.mark.parametrize('molecule', ['H6','H8'])
def test_planner_uses_measured_cpu_only_for_small_extras(tmp_path, molecule):
    from trottertracks.rpe_minimal_worker import GIB
    fixture(tmp_path, [.1]*8)
    cfg = dict(read(tmp_path/'RUN.json'), molecule=molecule)
    cfg['tasks'][0].update(memory=80*GIB, seconds=200000)
    cfg['tasks'][1].update(memory=17*GIB)
    cfg['tasks'][2].update(seconds=1801)
    replace(tmp_path/'RUN.json', cfg)
    ops = dict(read(tmp_path/'OPS.json'), live_memory_backfill=True, live_cpu_backfill=True,
               nodes=dict(a=dict(cpu=96, memory=340*GIB)))
    replace(tmp_path/'OPS.json', ops)
    p = Planner(tmp_path)
    hb = p.inbox('a').with_name('heartbeat.json')
    hb.parent.mkdir(parents=True)
    data = dict(state='running', cpu=0, memory=0, running=[], queued=[], received=0)
    for seq, used, count in [(1,None,1), (2,87.01,1), (3,86,3), (4,86,3)]:
        replace(hb, dict(data, seq=seq, actual_cpu=used))
        p.distribute()
        assert len(p.assigned)==count
    assert [(t['request']['case'],t.get('backfill_only', False)) for _,t in p.assigned.values()] == [
        (0,False),(3,True),(4,True)]


def test_worker_measured_cpu_gap_is_spent_once_and_can_be_disabled(tmp_path, monkeypatch):
    from trottertracks.rpe_minimal_worker import GIB
    cfg = fixture(tmp_path)
    replace(tmp_path/'RUN.json', dict(read(tmp_path/'RUN.json'), molecule='H8'))
    ops = dict(read(tmp_path/'OPS.json'), live_memory_backfill=True, live_cpu_backfill=True,
               nodes=dict(a=dict(cpu=96,memory=340*GIB)))
    replace(tmp_path/'OPS.json', ops)
    w = Worker(tmp_path,'a',1,memory=lambda: 100*GIB)
    w.active['other']=dict(cpu=96,memory=310*GIB)
    monkeypatch.setattr(w,'collect',lambda:None)
    monkeypatch.setattr(w,'start',lambda t,ops:w.active.update({t['key']:t}))
    monkeypatch.setattr(w.live,'budget',lambda *args: 40*GIB)
    for k in range(6):
        w.queue[k]=dict(key=k,priority=[k],cpu=1.6,seconds=1800,memory=(17 if k==0 else 16)*GIB)
    w.tick(cfg)
    assert len(w.active)==1
    w.actual_cpu=84.8
    w.tick(cfg)
    assert all(w.active[k]['backfill'] for k in [1,2])
    w.tick(cfg)
    assert set(w.queue)=={0,3,4,5}
    w.actual_cpu=90
    w.tick(cfg)
    assert set(w.queue)=={0,3,4,5}
    w.actual_cpu=10
    replace(tmp_path/'OPS.json',dict(ops,live_cpu_backfill=False))
    w.tick(cfg)
    assert set(w.queue)=={0,3,4,5}


def test_cpu_heartbeat_does_not_reuse_gap_on_launch(tmp_path, monkeypatch):
    from trottertracks.rpe_minimal_worker import GIB
    cfg = dict(fixture(tmp_path), h68_stage1=True, planner='a')
    replace(tmp_path/'RUN.json', dict(read(tmp_path/'RUN.json'), molecule='H6'))
    replace(tmp_path/'OPS.json', dict(read(tmp_path/'OPS.json'), live_memory_backfill=True,
            live_cpu_backfill=True,nodes=dict(a=dict(cpu=96, memory=340*GIB))))
    w = Worker(tmp_path,'a',1,memory=lambda:100*GIB)
    monkeypatch.setattr(w,'collect',lambda:None)
    monkeypatch.setattr(w,'start',lambda t,ops:w.active.update({t['key']:t}))
    monkeypatch.setattr(w.live,'budget',lambda *args:50*GIB)
    monkeypatch.setattr(w,'cpu_ticks',lambda:(87,96))
    w.usage_start=(w.clock()-12,0,0)
    w.actual_cpu=87
    w.active['running']=dict(cpu=96,memory=330*GIB)
    for i in range(2):
        w.queue[i]=dict(key=i,priority=[i],cpu=1,memory=12*GIB,seconds=70)
    w.tick(cfg)
    w.tick(cfg)
    assert w.actual_cpu==87 and list(w.queue)==[1]


def test_h68_running_diagnostic_survives_neighbor_restore(tmp_path):
    from types import SimpleNamespace as NS
    fixture(tmp_path, [])
    p = Planner(tmp_path)
    p.selector = NS(loop=NS(stage1=NS(status={}), precision=None))
    hb = p.inbox('a').with_name('heartbeat.json')
    hb.parent.mkdir(parents=True)
    assigned = dict(kind='PREPARATION:determination', key='check', number=7,
                    diagnostic='source', cpu=1, memory=1024, seconds=1800,
                    priority=[0], request={}, dependencies=['source'])
    p.assigned['check'] = ('a', assigned)
    row = dict(state='running',cpu=0,memory=1024,running=['check'],queued=[],received=7)
    replace(hb, dict(row, seq=1))
    p.distribute()
    assert p.assigned == {'check': ('a', assigned)}
    assert not p.inbox('a').exists()
    replace(hb, dict(row, seq=2, running=[], queued=['check']))
    p.distribute()
    assert not p.assigned
    assert json.loads(p.inbox('a').read_text())['withdraw'] == ['check']


def test_h8_price_compile_reserves_only_at_normal_head(tmp_path, monkeypatch):
    from trottertracks import rpe_minimal_worker as mod
    node, G = 'cpucluster041', mod.GIB
    cfg = fixture(tmp_path, nodes=(node,))
    replace(tmp_path/'RUN.json', dict(read(tmp_path/'RUN.json'), molecule='H8'))
    replace(tmp_path/'OPS.json', dict(read(tmp_path/'OPS.json'), live_memory_backfill=True,
        live_cpu_backfill=True, nodes={node:dict(cpu=96, memory=340*G)}))
    now, spare = [10.], [0]
    w = Worker(tmp_path, node, 1, clock=lambda:now[0], memory=lambda:250*G)
    # Finishing just the 10 GiB reservation lets the head fit exactly.
    w.active['old'] = dict(memory=318*G, cpu=1, key='old')
    w.active['ten'] = dict(memory=10*G, cpu=1, key='ten')
    w.actual_cpu = 20
    monkeypatch.setattr(w, 'cpu_ticks', lambda: (int(now[0]*20*os.sysconf('SC_CLK_TCK')), 0))
    monkeypatch.setattr(w.live, 'budget', lambda *a, **kw:spare[0]*G)
    monkeypatch.setattr(w, 'start', lambda t,ops:w.active.update({t['key']:t}))
    monkeypatch.setattr(w, 'check_stalls', lambda:None)
    monkeypatch.setattr(w, 'collect', lambda:None)
    head = dict(key='a', number=202491, memory=22*G, cpu=1.6, seconds=60,
                priority=[-1,9,2,1,203,0,0,1], kind='PREPARATION:compile', price_units=203)
    small = dict(key='s', number=3, memory=10*G, cpu=1.6, seconds=60,
                 priority=[-1,10], kind='PREPARATION:audit')
    assert mod.reserve_compile_head(head)
    for other in (dict(priority=[0]), dict(priority=[-2]), dict(price_units=None),
                  dict(price_deferred=True), dict(backfill_only=True), dict(kind='PREPARATION:audit')):
        assert not mod.reserve_compile_head(dict(head, **other))
    w.queue.update(a=head, s=small, b=dict(small,key='b',number=2,memory=16*G,priority=[-1,8]))
    w.tick(cfg)
    assert w.holding is None and w.active.pop('s') == small
    w.queue['b']['price_deferred'] = True
    w.queue['s'] = small
    now[0] += 1
    w.tick(cfg)
    assert w.holding == '202491' and list(w.active)==['old','ten']
    now[0] += 3601
    spare[0] = 10
    w.tick(cfg)
    assert w.active['s']['backfill'] and w.holding=='202491'
    assert read(w.heartbeat)['head_waits']['202491']['idle']==76*3601
    del w.active['ten']
    w.active['old']['memory'] = 300*G
    w.queue['z'] = dict(small, key='z', number=4)
    now[0] += 1
    w.tick(cfg)
    assert w.holding is None and w.head_waits['202491']['idle']==76*3602
    assert list(w.active)==['old','s','a','z'] and not w.active['z'].get('backfill')
    w.queue['b'] = dict(head, key='b', number=2, memory=14*G)
    w.tick(cfg)
    assert w.holding=='2'
    spare[0] = 14
    w.tick(cfg)
    assert not w.holding and w.active['b']['backfill']
    w.queue['x'] = dict(head, key='x', number=5)
    w.tick(cfg)
    assert w.holding=='5'
    del w.queue['x']
    w.tick(cfg)
    assert w.holding is None


def test_price_head_allows_only_guaranteed_normal_slack(tmp_path, monkeypatch):
    from trottertracks.rpe_minimal_worker import head_slack
    G = 2**30
    assert head_slack([dict(memory=x) for x in [2, 3, 9, 10]], 4, 10) == 3
    assert head_slack([dict(memory=5), dict(memory=10, backfill=True)], 4, 10) == 0
    assert head_slack([dict(memory=10)], 10, 10) == 0
    cfg = fixture(tmp_path)
    replace(tmp_path/'RUN.json', dict(read(tmp_path/'RUN.json'), molecule='H8'))
    cap = dict(cpu=6, memory=24*G, task_memory=10*G, min_available=100*G)
    replace(tmp_path/'OPS.json', dict(read(tmp_path/'OPS.json'), nodes=dict(a=cap),
                                      live_memory_backfill=True, live_cpu_backfill=True))
    w = Worker(tmp_path, 'a', 1, memory=lambda: 160*G)
    monkeypatch.setattr(w, 'start', lambda task, ops: w.active.update({task['key']:task}))
    monkeypatch.setattr(w, 'collect', lambda: None)
    monkeypatch.setattr(w, 'check_stalls', lambda: None)
    w.active.update(a=dict(cpu=1, memory=9*G), b=dict(cpu=1, memory=10*G))
    w.queue['head'] = dict(key='head', number=1, memory=10*G, cpu=2, seconds=1000,
                           priority=[-1], kind='PREPARATION:compile', price_units=100)
    for i, (size, cpu, seconds) in enumerate([(1,1,1801),(5,1,500),(1,3,60),
                                             (2,1,60),(2,1,60),(1,1,60)]):
        w.queue[str(i)] = dict(key=str(i), number=2+i, memory=size*G, cpu=cpu,
                               seconds=seconds, priority=[i], kind='TRUNCATED_PF')
    w.tick(cfg)
    assert set(w.active) == {'a','b','3','4'} and w.holding == '1'
    assert beat(tmp_path)['memory'] == G and not w.live.stats['started']
    w.tick(cfg)
    assert set(w.active) == {'a','b','3','4'}
    del w.active['a']
    w.tick(cfg)
    assert 'head' in w.active and not w.holding


def test_shared_node_limits_dispatch_and_launch(tmp_path, monkeypatch):
    G = 2**30
    cfg = fixture(tmp_path, [.1]*14)
    run = read(tmp_path/'RUN.json')
    for i, task in enumerate(run['tasks']):
        task.update(memory=4*G + (i == 0), seconds=1800)
    replace(tmp_path/'RUN.json', dict(run, molecule='H8'))
    ops = dict(read(tmp_path/'OPS.json'), live_memory_backfill=True, live_cpu_backfill=True,
               nodes=dict(a=dict(cpu=60, memory=40*G, task_memory=4*G, min_available=100*G)))
    replace(tmp_path/'OPS.json', ops)
    p = Planner(tmp_path)
    samples = iter([150*G, 100*G, 100*G, 100*G-1])
    w = Worker(tmp_path, 'a', 1, memory=lambda: next(samples))
    w.tick(cfg)
    p.distribute()
    assert len(p.assigned) == 13
    assert all(t['memory'] == 4*G and not t.get('backfill_only') for n,t in p.assigned.values())
    monkeypatch.setattr(w, 'start', lambda task, ops: w.active.update({task['key']:task}))
    w.tick(cfg)
    assert len(w.active) == 1 and len(w.queue) == 12
    w.tick(cfg)  # unavailable measurement
    assert len(w.active) == 1 and len(w.queue) == 12
    w.memory = lambda: 150*G
    w.tick(cfg)
    assert len(w.active) == 10 and len(w.queue) == 3 and beat(tmp_path)['memory'] == 0
    assert not w.live.stats['started']
    w.memory = lambda: 90*G
    w.tick(cfg)
    assert len(w.active) == 10 and len(w.queue) == 3


def test_h8_precision_tracks_group_max_and_keeps_running(tmp_path):
    from types import SimpleNamespace as NS
    G, old = 2**30, 14658800640
    cfg = fixture(tmp_path, [.1]*4)
    control = dict(memory=2*G, reference_memory=old)
    replace(tmp_path/'RUN.json', dict(read(tmp_path/'RUN.json'), molecule='H8', precision=control))
    ops = read(tmp_path/'OPS.json')
    replace(tmp_path/'OPS.json', dict(ops, nodes=dict(a=dict(cpu=60, memory=40*G, task_memory=4*G))))
    w = Worker(tmp_path, 'a', 1)
    w.tick(cfg)
    p = Planner(tmp_path)
    loop = NS(cases={}, answers=p.answers, precision=None)
    p.selector = NS(loop=loop)
    keys = sorted(p.answers.pending,key=lambda k:p.answers.pending[k]['priority'])
    for i,k in enumerate(keys):
        src = str(i)
        loop.cases[src] = dict(method='PR_DF',prefix=2,formula='2nd' if i<2 else '4th')
        p.answers.rows[src] = dict(configuration_id=src,outcome_status='INCONCLUSIVE')
        p.answers.pending[k].update(kind='PREPARATION:determination',precision_adapter=True,dependencies=[src],memory=old)
    p.answers.pending[keys[3]].update(diagnostic='3',memory=10*G)
    p.precision_samples.extend([('0',G),('1',G//2)])
    p.distribute()
    w.receive()
    assert set(w.queue)==set(keys[:3])
    assert w.queue[keys[0]]['memory']==w.queue[keys[1]]['memory']==5*G//4
    assert w.queue[keys[2]]['memory']==2*G
    numbers = {k:t['number'] for k,t in w.queue.items()}
    w.active[keys[0]]=w.queue.pop(keys[0])
    replace(w.heartbeat,dict(beat(tmp_path),seq=2,queued=list(w.queue),running=list(w.active),
                             received=w.received))
    p.precision_samples.extend([('0',2*G+1),('1',G),('2',G//8)])
    p.retry_memory[keys[2]]=3*G
    p.distribute()
    w.receive()
    assert w.active[keys[0]]['memory']==5*G//4
    assert w.queue[keys[1]]['memory']==5*G//2+2
    assert w.queue[keys[2]]['memory']==3*G
    assert all(t['number']==numbers[k] for k,t in w.queue.items())


def test_h68_large_backfill_admission_and_rollback(tmp_path, monkeypatch):
    from trottertracks import rpe_minimal_worker as mod
    node, G = 'cpucluster019', mod.GIB
    cfg = fixture(tmp_path, nodes=(node,))
    replace(tmp_path/'RUN.json', dict(read(tmp_path/'RUN.json'), molecule='H8'))
    ops = dict(read(tmp_path/'OPS.json'), live_memory_backfill=True, live_cpu_backfill=True,
               nodes={node:dict(cpu=96, memory=340*G, large_backfill=True)})
    assert not mod.large_backfill(dict(cpu=96, memory=340*G))
    replace(tmp_path/'OPS.json', ops)
    now, mem = [0.], [148]
    w = Worker(tmp_path,node,1,clock=lambda:now[0],memory=lambda:mem[0]*G)
    w.active['normal'] = dict(memory=340*G,cpu=80,key='normal')
    w.active['old'] = dict(memory=16*G,cpu=1,key='old',backfill=True,pgid=1)
    monkeypatch.setattr(mod,'group_usage',lambda ids:{i:(6*G,3) for i in ids})
    monkeypatch.setattr(w,'start',lambda t,ops:w.active.update({t['key']:dict(t, pgid=t['number'])}))
    monkeypatch.setattr(w,'collect',lambda:None)
    w.tick(cfg)
    for i in (2,3):
        w.queue[i]=dict(key=i,number=i,memory=42*G,cpu=1,seconds=4333,priority=[-1,i],kind='PREPARATION:compile',price_units=200)
    # At 60 s the spendable memory is 139 - 80 - 9 - (16 - 6) = 40 GiB.
    now[0]=60
    mem[0]=139
    w.actual_cpu=80
    w.tick(cfg)
    assert list(w.queue)==[2,3]
    now[0]=120
    mem[0]=132
    w.actual_cpu=80
    w.tick(cfg)
    assert list(w.queue)==[2,3]
    now[0]=180
    w.actual_cpu=80
    w.tick(cfg)
    assert w.holding is None
    assert w.active[2]['backfill'] and list(w.queue)==[3]
    assert w.live.stats['large_started']==1
    replace(tmp_path/'OPS.json',dict(ops,nodes={node:dict(cpu=96,memory=340*G)}))
    mem[0]=300
    w.actual_cpu=80
    w.tick(cfg)
    assert list(w.queue)==[3] and w.active[2]['backfill'] and 'old' in w.active


def test_h68_large_planner_after_normal_pass(tmp_path):
    from trottertracks.rpe_minimal_worker import GIB
    node='cpucluster019'
    fixture(tmp_path,[.1]*4,nodes=(node,))
    cfg=dict(read(tmp_path/'RUN.json'),molecule='H8')
    for t in cfg['tasks']:
        t.update(cpu=1,memory=42*GIB,seconds=4333)
    cfg['tasks'][0]['seconds']=120000
    replace(tmp_path/'RUN.json',cfg)
    ops=dict(read(tmp_path/'OPS.json'),live_memory_backfill=True,live_cpu_backfill=True,
             nodes={node:dict(cpu=96,memory=340*GIB, large_backfill=True)})
    replace(tmp_path/'OPS.json',ops)
    p=Planner(tmp_path)
    hb=p.inbox(node).with_name('heartbeat.json')
    hb.parent.mkdir(parents=True)
    replace(hb,dict(seq=1,state='running',cpu=0,memory=0,running=[],queued=[],received=0,actual_cpu=86))
    p.distribute()
    extra=[t for n,t in p.assigned.values() if t.get('backfill_only')]
    assert len(extra)==2
    assert all(t['memory']==42*GIB and t['seconds']==4333 for t in extra)


def test_h68_large_lookahead_preserves_short_candidates(tmp_path):
    from trottertracks.rpe_minimal_worker import GIB
    node = 'cpucluster019'
    fixture(tmp_path, [.1]*8, nodes=(node,))
    cfg = dict(read(tmp_path/'RUN.json'), molecule='H8')
    for i,t in enumerate(cfg['tasks']):
        t.update(memory=(42 if i < 4 else 2)*GIB, seconds=4333 if i < 4 else 120)
    cfg['tasks'][0]['seconds'] = 120000
    replace(tmp_path/'RUN.json',cfg)
    replace(tmp_path/'OPS.json',dict(read(tmp_path/'OPS.json'), live_memory_backfill=True,
            live_cpu_backfill=True, nodes={node:dict(cpu=96,memory=340*GIB, large_backfill=True)}))
    p = Planner(tmp_path)
    hb = p.inbox(node).with_name('heartbeat.json')
    hb.parent.mkdir(parents=True)
    beat_data = dict(seq=1,state='running',cpu=0,memory=0,running=[],queued=[],received=0,actual_cpu=86)
    replace(hb,beat_data)
    p.distribute()
    def assigned():
        return [(t['request']['case'],t['number'],bool(t.get('backfill_only'))) for n,t in p.assigned.values()]
    first = assigned()
    assert first == [(0,1,False),(1,2,True),(2,3,True),(4,4,True),(5,5,True)]
    p.distribute()  # Still in transit.
    assert assigned() == first
    replace(hb,dict(beat_data,seq=2,queued=list(p.assigned),received=5))
    p.distribute()
    assert assigned() == first


def test_h68_shared_guest_has_no_extra_or_large_admissions(tmp_path, monkeypatch):
    from trottertracks.rpe_minimal_worker import GIB, large_backfill
    node = 'cpucluster017'
    cfg = fixture(tmp_path, nodes=(node,))
    replace(tmp_path/'RUN.json', dict(read(tmp_path/'RUN.json'), molecule='H8'))
    cap = dict(cpu=90, memory=134*GIB, task_memory=10*GIB, min_available=100*GIB)
    assert not large_backfill(cap) and not large_backfill(dict(cap, large_backfill=True))
    replace(tmp_path/'OPS.json', dict(read(tmp_path/'OPS.json'), nodes={node:cap},
                                     live_memory_backfill=True, live_cpu_backfill=True))
    w = Worker(tmp_path, node, 1, memory=lambda:300*GIB)
    w.active['normal'] = dict(memory=134*GIB,cpu=40)
    w.actual_cpu = 40
    monkeypatch.setattr(w,'collect',lambda:None)
    monkeypatch.setattr(w,'start',lambda *args:pytest.fail('shared guest started extra'))
    w.queue['q'] = dict(key='q', number=1, priority=[0], cpu=1, memory=GIB, seconds=120)
    w.tick(cfg)
    assert 'q' in w.queue and w.live.stats['started']==0


@pytest.mark.parametrize("peak, samples, count", [
    (False, [120], 0),
    (True, [100, 100, 100, 100, 100], 3),  # 20 GiB budget at 6.4 GiB per task
    (True, [120, 101, 99], 1),  # floor applies to each additional launch
])
def test_h8_shared_peak_limits(tmp_path, monkeypatch, peak, samples, count):
    node, G = 'cpucluster017', 2**30
    cfg = fixture(tmp_path, nodes=(node,))
    replace(tmp_path/'RUN.json', dict(read(tmp_path/'RUN.json'), molecule='H8'))
    cap = dict(cpu=90, memory=255*G, task_memory=10*G, min_available=100*G,
               peak_backfill=peak, peak_ratios={'PREPARATION:compile': [[10, .64]]})
    replace(tmp_path/'OPS.json', dict(read(tmp_path/'OPS.json'), nodes={node:cap},
                                     live_memory_backfill=True, live_cpu_backfill=True))
    free = iter(samples)
    w = Worker(tmp_path, node, 1, memory=lambda: next(free)*G)
    w.active['normal'] = dict(memory=255*G, cpu=60)
    w.actual_cpu = 60
    monkeypatch.setattr(w, 'collect', lambda: None)
    monkeypatch.setattr(w, 'start', lambda t, ops: w.active.update({t['key']:t}))
    rejected = []
    monkeypatch.setattr(w, 'report', lambda t, reason: rejected.append((t['key'],reason)))
    for i in range(5):
        w.queue[i] = dict(key=i, number=i+1, memory=10*G+(i==0), cpu=1, seconds=1200,
                          priority=[-1,i], kind='PREPARATION:compile', price_units=100)
    w.tick(cfg)
    assert rejected == [(0, 'reservation')]
    assert w.live.stats['started'] == count
    assert set(w.queue) == set(range(count+1, 5))
    assert all(w.active[i]['backfill'] and w.active[i]['memory']==10*G for i in range(1,count+1))


def test_h68_measured_large_price_bands():
    from trottertracks.rpe_minimal_h68 import CompileBands
    from trottertracks.rpe_minimal_worker import GIB
    bands = CompileBands({})
    family = ('PR','2nd',1)
    row = dict(price_units=150, peak_tree_bytes=16*GIB, outcome_status='PREPARATION_COMPLETE')
    for _ in range(9):
        bands.observe(row, family)
    bands.observe(row, ('PR','4th',1))
    bands.observe(row, ('FULL','2nd',1))
    assert bands.measured(family,150,0,1.25,42*GIB)==42*GIB
    bands.observe(dict(row,price_units=151,peak_tree_bytes=24*GIB),family)
    assert bands.measured(family,150,0,1.25,42*GIB)==30*GIB
    bands.observe(row, family)
    assert bands.measured(family,150,0,1.25,42*GIB)==20*GIB
    assert bands.measured(family,150,0,1.25,19*GIB)==19*GIB
    assert bands.measured(family,150,20*GIB,1.25,42*GIB)==25*GIB


@pytest.mark.parametrize("node", ["cpucluster019", "cpucluster041", "cpucluster039"])
def test_h8_peak_backfill(tmp_path, monkeypatch, node):
    from trottertracks import rpe_minimal_worker as mod
    G = mod.GIB
    cfg = fixture(tmp_path, nodes=(node,))
    replace(tmp_path/'RUN.json', dict(read(tmp_path/'RUN.json'), molecule='H8'))
    bands = {'PREPARATION:compile': [[16, .75], [113, .8]], 'PREPARATION:audit': [[12, 1.21]]}
    cap = dict(cpu=96, memory=340*G, large_backfill=True, peak_ratios=bands)
    ops = dict(read(tmp_path/'OPS.json'), live_memory_backfill=True, live_cpu_backfill=True,
               nodes={node:cap})
    replace(tmp_path/'OPS.json', ops)
    w = Worker(tmp_path,node,1,memory=lambda:120*G)
    w.active['normal'] = dict(memory=340*G,cpu=70,key='normal')
    w.active['old'] = dict(memory=16*G,cpu=1,key='old',backfill=True,pgid=1,kind='PREPARATION:compile')
    monkeypatch.setattr(mod,'group_usage',lambda ids:{i:(6*G,3) for i in ids})
    monkeypatch.setattr(w,'start',lambda t,ops:w.active.update({t['key']:dict(t, pgid=t['number'])}))
    monkeypatch.setattr(w,'collect',lambda:None)
    for i in (2,3):
        w.queue[i]=dict(key=i,number=i,memory=42*G,cpu=1,seconds=4333,priority=[-1,i],
                        kind='PREPARATION:compile',price_units=200)
    for h6, on in [(False,False), (True,True), (False,True)]:
        w.h6 = h6
        cap['peak_backfill'] = on
        replace(tmp_path/'OPS.json', ops)
        w.actual_cpu=72
        w.tick(cfg)
        if h6 or not on:
            assert list(w.queue)==[2,3]
    # 120 - 80 - (16*.75 - 6) = 34 GiB, enough for one 33.6 GiB charge.
    assert list(w.queue)==[3] and w.holding is None
    assert w.active[2]['backfill'] and w.active[2]['memory']==42*G
    assert mod.backfill_bytes(dict(memory=10*G,kind='PREPARATION:audit'),bands)>12*G
    assert mod.backfill_bytes(dict(memory=114*G,kind='PREPARATION:compile'),bands)==114*G
    assert not mod.large_backfill(dict(cap,task_memory=10*G))
    cap['peak_backfill']=False
    replace(tmp_path/'OPS.json', ops)
    w.actual_cpu=72
    w.tick(cfg)
    assert list(w.queue)==[3] and w.active[2]['backfill']


def test_named_technical_retry_retains_failed_attempts(tmp_path):
    cfg = fixture(tmp_path)
    w = Worker(tmp_path, 'a', 1)
    w.tick(cfg)
    p = Planner(tmp_path)
    p.tick()
    key, (_, original) = next(iter(p.assigned.items()))
    for i in range(p.limits):
        assert p.tick()["assigned"] == 1
        w.receive()
        w.report(w.queue.pop(key), 'exit 1')
        w.tick(cfg)
        status = p.tick()
    assert status['exhausted'] == [key] and p.count[key] == p.limits
    replace(tmp_path/'OPS.json', dict(p.ops, technical_retry_once={key: True}))
    p = Planner(tmp_path)
    p.count['other'] = p.limits
    assert p.exhausted('other')
    assert p.tick()['exhausted_count'] == 0
    t = p.assigned[key][1]
    assert t['request'] == original['request'] and t['number'] > original['number']
    w.receive()
    w.report(w.queue.pop(key), 'exit 1')
    w.tick(cfg)
    p.tick()
    p = Planner(tmp_path)
    assert p.tick()['exhausted'] == [key] and p.count[key] == p.limits+1 and not p.assigned


def test_v2_resizes_only_waiting_determinations_at_twenty_samples(tmp_path):
    from types import SimpleNamespace as NS
    cfg = fixture(tmp_path, [.1]*4)
    g = 2**30
    replace(tmp_path/'RUN.json', dict(read(tmp_path/'RUN.json'), molecule='H8',
                                     precision=dict(memory=3*g, reference_memory=12*g)))
    replace(tmp_path/'OPS.json', dict(read(tmp_path/'OPS.json'),
                                     nodes=dict(a=dict(cpu=32, memory=64*g))))
    w = Worker(tmp_path, 'a', 1)
    w.tick(cfg)
    p = Planner(tmp_path)
    cases = dict(a=dict(method='PR_DF', formula='4th', prefix=6, rounds=[0]*11),
                 b=dict(method='PR_DF', formula='4th', prefix=7, rounds=[0]*11))
    p.selector = NS(loop=NS(cases=cases, answers=p.answers,
                            precision=NS(open_pf=lambda k: None, report=lambda: {})))
    for src in cases:
        p.answers.rows[src] = dict(configuration_id=src, outcome_status='INCONCLUSIVE')
    keys = sorted(p.answers.pending, key=lambda k:p.answers.pending[k]['priority'])
    for k in keys:
        p.answers.pending[k].update(kind='PREPARATION:determination', precision_adapter=True,
                                    memory=3*g, dependencies=['a'])
    p.answers.pending[keys[3]]['diagnostic'] = True
    p.precision_samples.extend([('b', 4*g)] + [('a', g)]*19)
    p.distribute()
    w.receive()
    assert w.queue[keys[0]]['memory'] == 5*g
    old = {k:dict(t) for k,t in w.queue.items()}
    w.active[keys[0]] = w.queue.pop(keys[0])
    replace(w.heartbeat, dict(beat(tmp_path), seq=2, running=list(w.active),
                              queued=list(w.queue), received=w.received))
    p.precision_samples.append(('a', g+1))
    p.raise_memory(keys[2], 6*g)
    p.distribute()
    w.receive()
    assert w.active[keys[0]] == old[keys[0]]
    assert w.queue[keys[1]] == dict(old[keys[1]], memory=5*g//4+2)
    assert w.queue[keys[2]] == dict(old[keys[2]], memory=15*g//2)
    assert w.queue[keys[3]] == old[keys[3]]
