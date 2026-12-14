"""Artificial process and NFS protocol tests. No scientific entry is imported."""
import json
import os
import signal
import shutil
import subprocess
import sys
import time
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from trottertracks.rpe_minimal_local import local_dir, stage_inputs, trim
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
        now[0] += 601
        node = 'ba'[i%2==0]
        Worker(root, node, 1).tick(dict(cfg, state='paused'))
        replace(root/'nodes'/node/'heartbeat.json', dict(beat(root,node), state='running'))
        result = p.tick()
        if i<3:
            assert next(iter(p.assigned.values()))[0]==node
    assert len(result['exhausted'])==1 and not p.assigned


def test_timeout_withdraw_dead_wrapper(tmp_path):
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


def test_reserve_one_and_release(tmp_path):
    cfg = fixture(tmp_path, [.1]*5, nodes=('a','b'))
    p = Planner(tmp_path)
    for name in 'ab':
        w = Worker(tmp_path, name, 1)
        w.tick(cfg)
    ops = read(tmp_path/'OPS.json')
    for cap in ops['nodes'].values():
        cap['cpu']=4
    replace(tmp_path/'OPS.json',dict(ops,reserve_large=True))
    tasks = list(p.answers.pending.values())
    tasks[0].update(cpu=4)
    first = p.tick()
    assert first['reserved_node']=='a'
    assert {n for n,t in p.assigned.values()}=={'b'}
    p.clock = lambda: time.monotonic()+1800
    for node in 'ab':
        replace(p.inbox(node).with_name('heartbeat.json'),dict(beat(tmp_path,node),seq=3))
    second = p.tick()
    assert second['reserved_node'] is None and second['large_wait_seconds']>=1800
    assert p.assigned[tasks[0]['key']][0]=='a'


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
    p.samples.append(('TEST',10,17,1024))
    del head['cpu']
    ops = read(tmp_path/'OPS.json')
    ops['nodes']['a']['cpu']=2
    replace(tmp_path/'OPS.json',ops)
    default = p.tick()
    assert default['assigned']==1 and default['effective_cores']=={'TEST':2}
    assert default['reserved_node'] is None and p.assigned[head['key']][1]['cpu']==2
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


def test_cache_and_disk(tmp_path):
    import hashlib
    from trottertracks.rpe_minimal_local import trim
    cfg = fixture(tmp_path)
    worker = Worker(tmp_path, 'a', 1)
    worker.tick(cfg)
    data = b'fixed'
    sha = hashlib.sha256(data).hexdigest()
    raw = tmp_path/sha[:2]/sha
    raw.parent.mkdir()
    raw.write_bytes(data)
    request = dict(preparation=dict(inputs={'signal':sha}))
    stage_inputs(request, tmp_path, worker.local, tmp_path/'one', True)
    raw.unlink()
    path = stage_inputs(request, tmp_path, worker.local, tmp_path/'two', True)
    trim(worker.cache, 0, 0)
    assert not (worker.cache/sha).exists()
    assert (path/sha[:2]/sha).read_bytes()==data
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


def test_cache_disabled_and_exact_answer(tmp_path):
    from fractions import Fraction
    from trottertracks.rpe_minimal_store import compact
    import hashlib
    digest = hashlib.sha256(b'bytes').hexdigest()
    shared = tmp_path/digest[:2]/digest
    shared.parent.mkdir()
    shared.write_bytes(b'bytes')
    request = dict(route={}, preparation=dict(stage='audit', inputs={'price':digest}))
    staged = stage_inputs(request, tmp_path, tmp_path, tmp_path/'local', False)
    assert (staged/digest[:2]/digest).read_bytes()==b'bytes'
    assert not (tmp_path/'cache'/digest).exists()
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


def test_cache_evict_oldest(tmp_path, monkeypatch):
    from collections import namedtuple
    usage = namedtuple('usage','total free')
    monkeypatch.setattr(shutil,'disk_usage',lambda path:usage(100,40))
    for i in (1,2,3):
        path = tmp_path/(str(i)*64)
        path.write_bytes(b'1234567890')
        os.utime(path,(i,i))
    trim(tmp_path,.2,10)
    assert {p.name for p in tmp_path.iterdir()}=={'2'*64, '3'*64}
