"""Technical checks for the in-allocation search and chunked result import."""
from concurrent.futures import Future, ThreadPoolExecutor
import importlib.util
from copy import deepcopy
import json
import os
import subprocess
from pathlib import Path
import sys
import threading
import time
from types import SimpleNamespace
from unittest.mock import patch
import pytest

from trottertracks import rpe_pbs
from trottertracks.rpe_pbs_offline import OfflineSearch, prepare_plan
from trottertracks.rpe_q3_worker import atomic, read

ROOT = Path(__file__).resolve().parents[1]


def test_owner_batch_reads_only_requested_records_from_delta_index(tmp_path):
    from contextlib import closing
    from trottertracks import rpe_pbs_offline as offline

    with closing(offline.open_delta_export(tmp_path)) as db, db:
        db.executemany('INSERT INTO results(key,record) VALUES (?,?)', [
            ('PR_DF/one', '{"attempt_id":"first"}'),
            ('PR_DF/two', '{"attempt_id":"second"}'),
            ('PR_DF/untouched', '{"attempt_id":"third"}'),
            ('PR_DF/malformed', 'bad JSON'),
        ])
    one, two, absent, malformed = (tmp_path/'jobs'/'PR_DF'/name
                                  for name in ('one', 'two', 'absent', 'malformed'))
    connect = offline.sqlite3.connect
    with patch.object(offline.sqlite3, 'connect', wraps=connect) as opened:
        assert offline.independent_q3_export_records([one, two, absent, malformed]) == {
            one: {'attempt_id': 'first'}, two: {'attempt_id': 'second'},
        }
        assert opened.call_count == 1


@pytest.mark.parametrize('replace_before_open', [False, True])
def test_legacy_owner_lookups_share_only_before_open(tmp_path, monkeypatch, replace_before_open):
    from trottertracks import rpe_pbs_offline as offline

    manifest = tmp_path/'RESULTS.json'
    records = {'PR_DF/one': {'attempt_id': 'old1'}, 'FULL_PF/two': {'attempt_id': 'old2'}}
    atomic(manifest, records)
    jobs = [tmp_path/'jobs'/key for key in records]
    checking = threading.Event()
    joined = threading.Event()
    release = threading.Event()
    reads = []
    original_open = Path.open
    original_stat = Path.stat

    class ObservedFuture(Future):
        def result(self, *args, **kwargs):
            joined.set()
            return super().result(*args, **kwargs)

    def paused_stat(path, *args, **kwargs):
        attributes = original_stat(path, *args, **kwargs)
        if path == manifest and not checking.is_set():
            checking.set()
            assert release.wait(5)
        return attributes

    def track_open(path, *args, **kwargs):
        if path == manifest and args == ('rb',):
            reads.append(path)
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, 'stat', paused_stat)
    monkeypatch.setattr(Path, 'open', track_open)
    monkeypatch.setattr(offline, 'Future', ObservedFuture)
    replacement = {key: dict(record, attempt_id='new1') for key, record in records.items()}
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(offline.independent_q3_export_record, jobs[0])
        try:
            assert checking.wait(5)
            second = pool.submit(offline.independent_q3_export_record, jobs[1])
            assert joined.wait(5)
            if replace_before_open:
                atomic(manifest, replacement)
        finally:
            release.set()
        expected = [None, None] if replace_before_open else list(records.values())
        assert [first.result(5), second.result(5)] == expected
    assert reads == [manifest]
    if not replace_before_open:
        manifest.write_text(json.dumps(replacement, separators=(',', ':')))
    assert offline.independent_q3_export_record(jobs[0]) == replacement['PR_DF/one']
    assert reads == [manifest, manifest]


def test_legacy_owner_lookup_after_open_uses_new_inode_even_with_cached_attributes(tmp_path, monkeypatch):
    from trottertracks import rpe_pbs_offline as offline

    manifest = tmp_path/'RESULTS.json'
    replacement = tmp_path/'replacement.json'
    atomic(manifest, {'PR_DF/job': {'attempt_id': 'old'}})
    atomic(replacement, {'PR_DF/job': {'attempt_id': 'new'}})
    job = tmp_path/'jobs/PR_DF/job'
    attributes = manifest.stat()
    original_stat = Path.stat
    opened = threading.Event()
    release = threading.Event()

    def stat(path, *args, **kwargs):
        return attributes if path == manifest else original_stat(path, *args, **kwargs)

    def fstat(fd):
        if not opened.is_set():
            opened.set()
            assert release.wait(5)
        return attributes

    monkeypatch.setattr(Path, 'stat', stat)
    monkeypatch.setattr(offline, 'os', SimpleNamespace(fstat=fstat))
    with ThreadPoolExecutor(max_workers=2) as pool:
        earlier = pool.submit(offline.independent_q3_export_record, job)
        try:
            assert opened.wait(5)
            os.replace(replacement, manifest)
            later = pool.submit(offline.independent_q3_export_record, job)
            assert later.result(3) == {'attempt_id': 'new'}
        finally:
            release.set()
        assert earlier.result(3) == {'attempt_id': 'old'}


def test_legacy_owner_lookup_after_read_gets_fresh_bytes_even_with_cached_attributes(tmp_path, monkeypatch):
    from trottertracks import rpe_pbs_offline as offline

    manifest = tmp_path/'RESULTS.json'
    manifest.write_bytes(b'{"PR_DF/job":{"attempt_id":"old"}}')
    job = tmp_path/'jobs/PR_DF/job'
    attributes = manifest.stat()
    original_stat = Path.stat
    bytes_read = threading.Event()
    release = threading.Event()
    read_checks = 0

    def stat(path, *args, **kwargs):
        return attributes if path == manifest else original_stat(path, *args, **kwargs)

    def fstat(fd):
        nonlocal read_checks
        read_checks += 1
        if read_checks == 2:
            bytes_read.set()
            assert release.wait(5)
        return attributes

    monkeypatch.setattr(Path, 'stat', stat)
    monkeypatch.setattr(offline, 'os', SimpleNamespace(fstat=fstat))
    with ThreadPoolExecutor(max_workers=2) as pool:
        earlier = pool.submit(offline.independent_q3_export_record, job)
        try:
            assert bytes_read.wait(5)
            manifest.write_bytes(b'{"PR_DF/job":{"attempt_id":"new"}}')
            later = pool.submit(offline.independent_q3_export_record, job)
            assert later.result(3) == {'attempt_id': 'new'}
        finally:
            release.set()
        assert earlier.result(3) == {'attempt_id': 'old'}


def test_independent_live_headroom_does_not_need_a_startup_memory_estimate(tmp_path):
    run = tmp_path/'central'
    plan = independent_fixture(run)
    plan['settings']['memory_bytes_per_task'] = 4 * rpe_pbs.GIB
    plan['round']['executor']['distributed']['pbs'] = {
        'allocation_sizing': {'q3_startup_memory_bytes_per_task': 252 * rpe_pbs.GIB}}
    remote = tmp_path/'remote'
    allocation = remote/'allocations'/'token'
    allocation.mkdir(parents=True)
    profile = dict(host_id='pbs0', dp_workers=2, pbs_live_headroom_scheduling=True,
                   pbs=dict(library_threads=1, independent_root=str(remote/'independent-search')))
    atomic(allocation/'PROFILE.json', profile)
    search = OfflineSearch(plan, profile, allocation,
                           dict(cpu_count=8, maximum_slots=8, memory_bytes=3 * rpe_pbs.GIB))
    policy = search.profile['slot_policy']
    assert policy['mode'] == 'auto' and policy['initial_slots'] == 4 and policy['max_slots'] == 8
    assert 'q3_trial_memory_bytes' not in policy


@pytest.mark.parametrize("delta", [False, True])
def test_offline_parts_advance_and_import_only_completed_results(tmp_path, monkeypatch, delta):
    revision = 'a'*40
    spec = {'science_approved': True, 'methods':['PR_PAULI', 'PR_DF'],
            'round_id':'fixed', 'max_new_q3_per_method':{'PR_PAULI':'UNLIMITED', 'PR_DF':'UNLIMITED'},
            'search_overrides':{'requested_widths':{'PR_PAULI':[1,2]}}, 'executor':{'distributed':{'offline_export_delta':True}} if delta else {}}
    run = tmp_path/'central'
    run.mkdir()
    for name, value in (('ROUND.json', spec), ('PROBLEM.json', {}), ('APPLIED_SCOPE.json', {'run_id':'search-test'})):
        atomic(run/name, value)
    settings = {'code_root':str(ROOT), 'interpreter':sys.executable,
                'source':revision, 'memory_bytes_per_task':2*rpe_pbs.GIB}
    atomic(run/'ROUND.json', dict(spec, max_new_q3_per_method={'PR_PAULI':1, 'PR_DF':'UNLIMITED'}))
    assert prepare_plan(run, settings) is None
    atomic(run/'ROUND.json', spec)
    plan = prepare_plan(run, settings)
    remote = tmp_path/'remote'
    allocation = remote/'allocations'/'token'
    monkeypatch.setenv('TMPDIR', str(tmp_path))
    commands = []

    def launch(command, **_):
        commands.append(command)
        return SimpleNamespace(poll=lambda: 0)

    profile = {'dp_workers':2, 'pbs':{'library_threads':1},
               'slot_policy':{'resource_limits':{'cpu_count':8, 'memory_bytes':12*rpe_pbs.GIB}}}
    resources = {'cpu_count':8, 'maximum_slots':8, 'memory_bytes':12*rpe_pbs.GIB}
    search = OfflineSearch(plan, profile, allocation, resources, popen=launch)
    search.validated_entry = ROOT/'scripts/run_rpe_schedule_search.py'
    assert not search.advance(disconnected=False, runnable=True, batch=8)
    assert search.advance(disconnected=True, runnable=True, batch=8)
    part = search.part
    assert read(part/'ROUND.json')['search_overrides']['requested_widths'] == {'PR_PAULI':[1]}
    assert commands[0][commands[0].index('--batch')+1] == '4'
    atomic(part/'SEARCH_TERMINATION.json', {'reason':'ARTIFICIAL_COMPLETE'})
    job = part/'jobs'/'PR_PAULI'/'saved-job'
    job.mkdir(parents=True)
    atomic(job/'REQUEST.json', {'request_id':'saved-job', 'method':'PR_PAULI', 'optimizer_source':revision})
    atomic(job/'PROCESS_RETURN.json', {'returncode':0, 'signal':None})
    atomic(job/'OUTCOME.json', {'status':'ARTIFICIAL', 'value':10**7167})
    assert search.advance(disconnected=True, runnable=True, batch=8)
    assert read(search.part/'ROUND.json')['search_overrides']['requested_widths'] == {'PR_PAULI':[2]}
    assert search.revision == 2
    assert not search.advance(disconnected=False, runnable=True, batch=8)
    assert len(commands) == 2

    spec = importlib.util.spec_from_file_location('offline_gateway_test', ROOT/'scripts/rpe_pbs_gateway.py')
    gateway = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gateway)
    progress=[]
    def call(value):
        result=gateway.handle(remote,value)
        if value['action']=='offline_results':progress.append((value['after'],set(result['jobs'])))
        return result
    connection = SimpleNamespace(call=call, close=lambda: None)
    manager = object.__new__(rpe_pbs.PbsManager)
    manager.offline_plan, manager.settings, manager.directory = plan, {}, run/'distributed'/'pbs'
    manager.executor = SimpleNamespace(computation_source=revision)
    manager.log = lambda *_args, **_kwargs: None
    with patch.object(rpe_pbs, 'Gateway', return_value=connection):
        manager._collect_offline_history('token')
        manager._collect_offline_history('token')
    assert progress==[(0,{'PR_PAULI/saved-job'}),(1,set())] if delta else progress==[(0,{'PR_PAULI/saved-job'})]*2
    recovered = manager.directory/'offline-history'/'jobs'/'PR_PAULI'/'saved-job'
    assert (recovered/'OUTCOME.json').read_bytes() == (job/'OUTCOME.json').read_bytes()
    coverage = read(manager.directory/'offline-history'/'coverage'/'token.json')
    assert coverage['parts'][part.name]['termination'] == {'reason':'ARTIFICIAL_COMPLETE'}


def independent_fixture(root):
    from trottertracks.rpe_pbs_offline import prepare_plan
    root.mkdir(parents=True, exist_ok=True)
    problem = {'methods': {'PR_PAULI': {'L_D_values':[4,5],
                                        'generation':{'formulas':['2nd']},
                                        'absolute_kappa_values':[1,2]},
                           'FULL_PF': {'p_values':[6,7], 'formulas':['2nd']}},
               'search':{'scaled_shots':{'M':[12]}}}
    spec = dict(science_approved=True, methods=list(problem['methods']), round_id='fixed',
                search_to_rule_stop=True, max_new_q3_per_method={'PR_PAULI':7,'FULL_PF':5},
                search_overrides={'requested_widths':{'PR_PAULI':[1,2,3]},
                                  'work_conserving_search':True},
                executor={'distributed':{'preparation':{'budgets':{'signal':9,'compile':5,'audit':0}}}})
    for name,value in [('PROBLEM.json',problem),('ROUND.json',spec),
                       ('APPLIED_SCOPE.json',{'run_id':'search-artificial','scope':{}})]:
        atomic(root/name,value)
    plan=prepare_plan(root,dict(mode='independent',pbs_share='1/2',code_root=str(ROOT),
        interpreter=sys.executable,source='a'*40,memory_bytes_per_task=2*rpe_pbs.GIB))
    atomic(root/'PBS_PARTITION_PLAN.json',plan)
    return plan


def test_independent_blocks_disjoint_and_finite_budget_preserved(tmp_path):
    from trottertracks.rpe_pbs_offline import restrict_round, pbs_parts, merge_partition_maps
    plan=independent_fixture(tmp_path/'run')
    central=[p for p in plan['parts'] if p['owner']=='central']
    remote=pbs_parts(plan)
    assert len(central)+len(remote)==5
    assert not {p['id'] for p in central}&{p['id'] for p in remote}
    local=restrict_round(plan,central)
    children=[restrict_round(plan,[p]) for p in remote]
    for method,cap in plan['round']['max_new_q3_per_method'].items():
        assert sum(s['max_new_q3_per_method'].get(method,0) for s in [local,*children])==cap
    for stage,cap in plan['round']['executor']['distributed']['preparation']['budgets'].items():
        assert sum(s['executor']['distributed']['preparation']['budgets'][stage] for s in [local,*children])==cap
    full=merge_partition_maps(plan,None,{})
    assert sum(row['status']=='PBS_BLOCK_PENDING' for method in full['methods'].values() for row in method['rows'])>0
    assert all(row['owner'] in ('central','pbs') for method in full['methods'].values() for row in method['rows'])


def test_independent_keeps_running_connected_claims_disjoint_and_resumes(tmp_path, monkeypatch):
    from trottertracks.rpe_pbs_offline import pbs_parts, all_parts_finished
    plan=independent_fixture(tmp_path/'run')
    remote=tmp_path/'remote'
    durable=remote/'independent-search'
    resources={'cpu_count':8,'maximum_slots':8,'memory_bytes':12*rpe_pbs.GIB}
    commands=[]
    class Child:
        value=None
        def poll(self): return self.value
    def launch(command,**kwargs):
        child=Child()
        commands.append((command,kwargs,child))
        return child
    def make(token):
        allocation=remote/'allocations'/token; allocation.mkdir(parents=True)
        profile={'host_id':token,'dp_workers':2,'pbs':{'library_threads':1,'independent_root':str(durable)}}
        atomic(allocation/'PROFILE.json',profile)
        obj=OfflineSearch(plan,profile,allocation,resources,popen=launch)
        obj.validated_entry=ROOT/'scripts/run_rpe_schedule_search.py'
        return obj
    first,second=make('pbs1'),make('pbs2')
    assert first.advance(disconnected=False,runnable=True,batch=8)
    assert second.advance(disconnected=False,runnable=True,batch=8)
    assert first.part != second.part
    assert '--max-cycles' not in commands[0][0]
    assert commands[0][1]['pass_fds']
    assert first.advance(disconnected=True,runnable=True,batch=8)
    assert first.advance(disconnected=False,runnable=True,batch=8)
    assert not (first.part/'STOP_REQUESTED.json').exists()
    # The third allocation cannot select a block that remains owned.
    third=make('pbs3')
    assert not third.advance(disconnected=False,runnable=True,batch=8)
    old=first.part
    assert first.advance(disconnected=False,runnable=False,batch=8,stop=True)
    assert read(old/'STOP_REQUESTED.json')['reason']=='PBS_BLOCK_HANDOFF'
    commands[0][2].value=0
    assert not first.advance(disconnected=False,runnable=False,batch=8,stop=True)
    # Reopen the same persistent directory on a new allocation with the
    # same fixed scientific inputs; a temporary allocation name is irrelevant.
    replacement=make('pbs4')
    assert replacement.advance(disconnected=False,runnable=True,batch=8)
    assert replacement.part==old
    assert not (old/'STOP_REQUESTED.json').exists()
    from trottertracks.rpe_q3_store import JobStore
    for obj in (second,replacement):
        JobStore(obj.part/'distributed/QUEUE.sqlite3')
        atomic(obj.part/'SEARCH_TERMINATION.json',{'reason':'REQUESTED_WIDTH_RULE_EXHAUSTED'})
        obj.process.value=0
        obj.advance(disconnected=False,runnable=True,batch=8)
    assert all_parts_finished(plan,read(durable/'COVERAGE.json')['parts'])


@pytest.mark.parametrize("delta", [False, True])
@pytest.mark.parametrize("hchain, invalid", [(False, None), (True, None), (False, "stage"), (True, "stage"), (True, "scope")])
def test_independent_preparation_export_and_exact_reuse(tmp_path, hchain, invalid, delta):
    import threading
    import hashlib
    from trottertracks.rpe_preparation_artifacts import ArtifactCache
    from trottertracks.rpe_preparation_queue import normalize_preparation_request
    from trottertracks.rpe_q3_store import JobStore,digest
    from trottertracks.rpe_optimizer_concurrent import DistributedExecutor
    from trottertracks.rpe_pbs_offline import pbs_parts
    run=tmp_path/'central';plan=independent_fixture(run)
    plan['round']['executor']['distributed']['pbs'] = {'allocation_sizing': {'q3_startup_memory_bytes_per_task': 3*rpe_pbs.GIB}}
    if delta:
        plan['round']['executor'].setdefault('distributed',{})['offline_export_delta']=True
        atomic(run/'PBS_PARTITION_PLAN.json',plan)
    if hchain:
        plan['hchain_preparation'] = dict(owner='fixed-owner', binding={'system':'H8'},
            stages={'signal':['physical']})
        plan['round']['hchain'] = {'provider_source':{'commit':'a'*40,'files':{}}}
        atomic(run/'PBS_PARTITION_PLAN.json',plan)
    remote=tmp_path/'remote';allocation=remote/'allocations'/'token';allocation.mkdir(parents=True)
    durable=remote/'independent-search'
    profile={'host_id':'pbs0','dp_workers':2,'pbs':{'library_threads':1,'independent_root':str(durable)}}
    atomic(allocation/'PROFILE.json',profile)
    search=OfflineSearch(plan,profile,allocation,{'cpu_count':8,'maximum_slots':8,'memory_bytes':12*rpe_pbs.GIB},
                         popen=lambda *a,**k:SimpleNamespace(poll=lambda:None))
    policy=search.profile['slot_policy']
    assert policy['q3_trial_memory_bytes']==3*rpe_pbs.GIB
    assert policy.get('mixed_cold_preparation_trials',False) is hchain
    if hchain:
        assert policy['preparation_trial_memory_bytes']==plan['settings']['memory_bytes_per_task']
    block=pbs_parts(plan)[0]
    part=durable/'parts'/block['id'];part.mkdir(parents=True)
    request=normalize_preparation_request(dict(route={'kind':'preparation'},
        preparation={'stage':'signal','provider':'artificial','artificial':True,'source':{'commit':'a'*40,'files':{}},
                     'outputs':['result.json']}))
    if hchain:
        from run_rpe_hchain_preparation import preparation_request
        request=normalize_preparation_request(preparation_request(
            dict(owner='fixed-owner',binding={'system':'H8'},scope={'price_paths':1},
                 cases=[{'rounds':[{'id':'physical','method':'FULL'}]}]),
            'd'*64, 'signal', [['physical',0]], source={'commit':'a'*40,'files':{}}, assets={}))
    job=request['request_id'];method='PREPARATION:audit' if invalid == 'stage' else 'PREPARATION:signal'
    raw=part/'input';raw.write_bytes(b'artificial result');sha=hashlib.sha256(raw.read_bytes()).hexdigest()
    cache=ArtifactCache(part/'distributed'/'artifacts');cache.put_file(raw,sha)
    origin={'request_sha256':digest(request),'contract':{'evaluation':None,'dependencies':[]},
            'attempt_id':'attempt1','host_id':'local','completion_sha256':'f'*64}
    store=JobStore(part/'distributed'/'QUEUE.sqlite3')
    assert store.import_partition_preparation(job,method,request,origin['contract'],origin)
    jobdir=part/'jobs'/method/job;jobdir.mkdir(parents=True)
    atomic(jobdir/'REQUEST.json',request);atomic(jobdir/'PROCESS_RETURN.json',{'returncode':0,'signal':None})
    atomic(jobdir/'OUTCOME.json',{'status':'PREPARATION_COMPLETE','request_id':job,
                                  'request_sha256':digest(request),'artifacts':{'result.json':sha}})
    assert search.export(part)==1
    assert search.export(part)==0
    search.record_coverage(part)
    spec=importlib.util.spec_from_file_location('independent_gateway_test',ROOT/'scripts/rpe_pbs_gateway.py')
    gateway=importlib.util.module_from_spec(spec);spec.loader.exec_module(gateway)
    connection=SimpleNamespace(call=lambda value:gateway.handle(remote,value),close=lambda:None)
    manager=object.__new__(rpe_pbs.PbsManager)
    manager.offline_plan,manager.settings,manager.directory=plan,{},run/'distributed'/'pbs'
    manager.executor=SimpleNamespace(computation_source='a'*40,run_dir=run,
        artifact_cache=ArtifactCache(run/'distributed'/'artifacts'),state=SimpleNamespace(cv=threading.Condition()))
    manager.log=lambda *a,**k:None
    with patch.object(rpe_pbs,'Gateway',return_value=connection):
        if invalid:
            if invalid == 'scope':
                plan['hchain_preparation']['stages']['signal'] = ['different-physical-id']
            with pytest.raises(RuntimeError,match='Independent receipts pending'):
                manager._collect_offline_history('token')
            assert manager.executor.artifact_cache.missing([sha])
            assert not list((manager.directory/'offline-history/jobs').glob('*/*/IMPORTED.json'))
            assert not list((manager.directory/'offline-history/cursors').glob('*.json'))
            return
        manager._collect_offline_history('token')
        manager._collect_offline_history('token')
    if delta:
        assert read(manager.directory/'offline-history/cursors/token.json')=={'cursor':1}
    assert manager.executor.artifact_cache.path(sha).read_bytes()==b'artificial result'
    history=manager.directory/'offline-history'
    destination=JobStore(run/'distributed'/'QUEUE.sqlite3')
    ex=SimpleNamespace(prior_run_dirs=[history],run_dir=run,store=destination,
                       artifact_cache=manager.executor.artifact_cache,log=lambda **k:None,
                       state=SimpleNamespace(cv=threading.Condition()),_user_stop_requested=lambda:False)
    assert not DistributedExecutor._reuse_partition_preparation(ex,request,method,{'wrong':True})
    observations = []
    def observe_artifacts(refs):
        observations.append(ex.state.cv._is_owned())
        return []
    with patch.object(ex.artifact_cache,'missing',side_effect=observe_artifacts):
        with patch.object(ex,'_user_stop_requested',return_value=True):
            assert not DistributedExecutor._reuse_partition_preparation(ex,request,method,origin['contract'])
            assert destination.row(job) is None
        def verify_before_publish():
            assert destination.row(job)['state'] == 'ACCEPTED'
            assert not (run/'jobs'/method/job/'OUTCOME.json').exists()
            assert not (run/'jobs'/method/job/'REQUEST.json').exists()

        with patch.object(destination, 'sync_ledger', side_effect=verify_before_publish) as synced:
            assert DistributedExecutor._reuse_partition_preparation(ex,request,method,origin['contract'])
        synced.assert_called_once()
    assert (run/'jobs'/method/job/'OUTCOME.json').is_file()
    assert observations and not any(observations)
    assert destination.row(job)['state']=='ACCEPTED'
    assert destination.counts(method)==0
    assert destination.preparation_reservations().get('signal',0)==0
    assert not destination.import_partition_preparation(job,method,request,origin['contract'],origin)
    assert destination.adopt(job)
    assert not destination.adopt(job)


def test_regular_width_driver_only_seeds_central_partition(tmp_path,monkeypatch):
    import argparse
    sys.path.insert(0,str(ROOT/'scripts'))
    import run_rpe_schedule_search as driver
    from trottertracks.rpe_pbs_offline import restrict_round
    run=tmp_path/'run';plan=independent_fixture(run)
    spec=read(run/'ROUND.json')
    spec.update(live_ready_refill=True,overlap_ready_batch=True)
    spec['executor']['scheduler']='concurrent'
    spec['search_overrides']['rule']='RPE_SCALED_SHOTS_V1'
    problem=read(run/'PROBLEM.json')
    problem['search']['rule']='RPE_SCALED_SHOTS_V1'
    atomic(run/'PROBLEM.json',problem)
    atomic(run/'ROUND.json',spec)
    plan=prepare_plan(run,plan['settings'])
    atomic(run/'PBS_PARTITION_PLAN.json',plan)
    spec['release_worker_policy']={'pbs_offline_search':plan['settings']}
    atomic(run/'ROUND.json',spec)
    monkeypatch.setattr(driver.WidthDriver,'check_fixed_inputs',lambda self:None)
    monkeypatch.setattr(driver.WidthDriver,'recheck_unsupported_families',lambda self:None)
    monkeypatch.setattr(driver.WidthDriver,'write_scope_map',lambda self,*a:None)
    seen=[]
    monkeypatch.setattr(driver.WidthDriver,'seed',lambda self:seen.append((self.methods,self.widths)))
    controller=driver.WidthDriver(argparse.Namespace(run_dir=run,round=run/'ROUND.json',
                                      problem=run/'PROBLEM.json',plan_only=False))
    local=restrict_round(plan,[p for p in plan['parts'] if p['owner']=='central'])
    assert controller.spec['methods']==local['methods']
    assert [w['raw'] for w in controller.widths['PR_PAULI']]==local['search_overrides']['requested_widths']['PR_PAULI']
    assert controller.problem['methods']['FULL_PF']['p_values']==local['method_overrides']['FULL_PF']['p_values']
    assert seen
    assert read(run/'ROUND.json')['methods']==plan['round']['methods']


def test_packages_supply_multiple_widths_and_publish_global_minimum(tmp_path, monkeypatch):
    from trottertracks.rpe_pbs_offline import (
        merge_partition_reports, part_documents, pbs_units, publish_partition_view, unit_members,
    )
    run=tmp_path/'run';plan=independent_fixture(run)
    # One 96-CPU reservation can receive several method/width blocks at once.
    settings=dict(plan['settings'],packages_per_node=1)
    plan=prepare_plan(run,settings)
    packages=pbs_units(plan)
    assert len(packages)==1 and len(unit_members(plan,packages[0]))==2
    profile={'host_id':'pbs0','slots':24,'dp_workers':4,'pbs':{'library_threads':1}}
    path=tmp_path/'independent'/'parts'/packages[0]['id'];path.mkdir(parents=True)
    _,child=part_documents(plan,packages[0],profile,path)
    assert child['executor']['distributed']['local_result_manifest'] is True
    assert child['executor']['distributed']['host_eligibility'] == {'schema':'RPE_Q3_HOST_ELIGIBILITY_V1','jobs':{}}
    assert set(child['methods'])=={'PR_PAULI','FULL_PF'}
    def report(config,cost):
        best=dict(configuration_id=config,M=12,cost=cost)
        return dict(methods={'PR_PAULI':{'by_configuration':[{'configuration_id':config,'M':12,'best':best}],
                    'new_calls':1,'stop_reason':'EXPLORATORY_GRID_COMPLETE',
                    'scaled_shots':{'M12_best':best,'all_M_best':best,'comparison_only_best':None,
                                    'M12_minimum_status':'PROVISIONAL_GRID_MINIMUM',
                                    'all_M_minimum_status':'PROVISIONAL_GRID_MINIMUM'}}})
    central=report('local',20);remote={packages[0]['id']:report('remote',10)}
    merged=merge_partition_reports(plan,central,remote,{})
    assert merged['methods']['PR_PAULI']['scaled_shots']['all_M_best']['configuration_id']=='remote'
    assert len(merged['methods']['PR_PAULI']['by_configuration'])==2
    assert merged['methods']['PR_PAULI']['stop_reason']=='PBS_BLOCKS_PENDING'
    assert not merged['partitioned_search']['pbs_complete']
    coverage={packages[0]['id']:{'termination':{'reason':'REQUESTED_WIDTH_RULE_EXHAUSTED'}}}
    assert merge_partition_reports(plan,central,remote,coverage)['partitioned_search']['pbs_complete']

    plan['round']['hchain'] = {'fixture': True}
    atomic(run/'PBS_PARTITION_PLAN.json', plan)
    atomic(run/'APPLIED_SCOPE.json', dict(run_id=run.name, applied=dict(requested=dict(
        hchain_scope=dict(system='H6', methods={'PR_PAULI': {'kappas': [1]}})))))
    atomic(run/'PROBLEM.json', dict(problem=dict(system='H6')))
    atomic(run/'ROUND_RESULT_CENTRAL.json', central)
    remote_path = run/'distributed'/'pbs'/'offline-history'/'reports'/packages[0]['id']
    remote_path.mkdir(parents=True)
    atomic(remote_path/'ROUND_RESULT.json', remote[packages[0]['id']])

    from trottertracks import rpe_local0_search, rpe_search_view
    original_write = rpe_local0_search.write
    original_read = rpe_search_view.read_report
    attempts = []
    reads = []

    def temporarily_block_summary(path, value, **kwargs):
        if path.name == 'SEARCH_MAP_SUMMARY.json':
            attempts.append(path)
            if len(attempts) <= 2:
                raise OSError('temporary failure writing the display summary')
        original_write(path, value, **kwargs)

    def track_report_reads(path):
        if path == run/'ROUND_RESULT.json':
            reads.append(path)
        return original_read(path)

    monkeypatch.setattr(rpe_local0_search, 'write', temporarily_block_summary)
    monkeypatch.setattr(rpe_search_view, 'read_report', track_report_reads)
    publish_partition_view(run)
    result_path = run/'ROUND_RESULT.json'
    original_revision = rpe_search_view.report_revision(result_path.stat())
    assert not (run/'SEARCH_MAP_SUMMARY.json').exists()

    publish_partition_view(run)
    assert not (run/'SEARCH_MAP_SUMMARY.json').exists()
    publish_partition_view(run)
    view = read(run/'SEARCH_MAP_SUMMARY.json')
    assert view['revision'] == original_revision == rpe_search_view.report_revision(result_path.stat())
    publish_partition_view(run)
    assert len(attempts) == 3 and len(reads) == 1

    original_write(run/'SEARCH_MAP_SUMMARY.json', dict(view, revision='older'))
    publish_partition_view(run)
    assert read(run/'SEARCH_MAP_SUMMARY.json') == view
    assert len(attempts) == 4 and len(reads) == 1
    assert view['system'] == 'H6'
    assert view['methods'][0]['candidates'][0]['configuration_id'] == 'remote'
    assert view['methods'][0]['candidates'][0]['cost'] == '10'


def test_independent_manager_starts_node_without_central_queue_and_slows_exchange(tmp_path):
    plan=independent_fixture(tmp_path/'run')
    manager=object.__new__(rpe_pbs.PbsManager)
    manager.offline_plan=plan;manager.directory=tmp_path/'manager'
    manager.state={'allocations':{}};manager.allocations=[];manager.controls={}
    manager.settings={'poll_seconds':.25};manager.configured={'pbs0':{}}
    manager.compute_storage_sampling=True;manager.storage_launcher={'path':'artificial'}
    manager.executor=SimpleNamespace(_host_admission_policy=lambda:({},None),
        _host_admission=lambda *a:{'accepting':True})
    calls=[]
    manager._submit=lambda host,worker,demand:calls.append((host,demand))
    manager.save=lambda:None;manager.log=lambda *a,**k:None
    assert manager._independent_demand(False)
    assert calls==[('pbs0',{'independent_blocks':True,'uncompleted_blocks':2})]
    manager.allocations=[{'status':'R','worker':{'independent_active':True}}]
    assert manager._poll_delay()==10
    manager.allocations[0]['worker']['independent_active']=False
    assert manager._poll_delay()==.25


def test_fixed_generation_signal_view_from_controller_profile(tmp_path, monkeypatch):
    """Relocation changes only the path used by the legacy fixed provider."""
    sys.path.insert(0, str(ROOT/'scripts'))
    import run_rpe_schedule_search as driver
    import run_rpe_optimizer_config_generator as generator

    view = tmp_path/'signal-view'
    original = {'kind':'prdf_a_fixed_grid', 'view':str(tmp_path/'generator')}
    instance = object.__new__(driver.WidthDriver)
    instance.problem = {'methods':{'PR_DF':{'generation':original}}}
    instance.spec = {'candidate_completion':{'controller_paths':{'SIGNAL_VIEW':str(view)}}}
    requests = []
    monkeypatch.setattr(driver.O, 'run_generator', lambda root, g, items:
                        (requests.append(g) or {'items':items}))
    assert instance.generate_families('PR_DF', ['example']) == ['example']
    assert requests == [dict(original, signal_view=str(view))]
    assert 'signal_view' not in original

    legacy = SimpleNamespace(VIEW=tmp_path/'old-view')
    marker = object()
    def signal_modules():
        assert legacy.VIEW == view.resolve()
        return (None, None, None, marker)
    legacy.signal_modules = signal_modules
    monkeypatch.setitem(sys.modules, 'run_pr_df_ld7_v0', legacy)
    monkeypatch.setattr(sys, 'path', list(sys.path))
    assert generator.generator('prdf_a_fixed_grid', tmp_path, signal_view=view)[0] is marker


def test_partition_carries_parent_verified_holds(tmp_path):
    from trottertracks.rpe_pbs_offline import pbs_units, part_documents
    run = tmp_path/'run'
    initial = independent_fixture(run)
    spec = read(run/'ROUND.json')
    hold = dict(method='PR_PAULI', job_id='a'*20, reason='UNRESOLVED')
    spec['executor']['prior_q3_holds'] = [hold]
    atomic(run/'ROUND.json', spec)
    atomic(run/'DUPLICATE_PREFLIGHT.json', dict(status='PASS', prior_q3_holds=[hold]))
    plan = prepare_plan(run, dict(initial['settings'], packages_per_node=1))
    profile = dict(host_id='pbs0', slots=8, dp_workers=1, pbs={})
    _, child = part_documents(plan, pbs_units(plan)[0], profile, tmp_path/'part')
    assert 'prior_q3_holds' not in child['executor']
    assert child['executor']['partition_prior_q3_holds'] == ([hold] if 'PR_PAULI' in child['methods'] else [])


@pytest.mark.parametrize("hchain", [False, True])
def test_independent_durable_checkout_keeps_parts_with_fixed_git_source(tmp_path, hchain):
    import subprocess
    from trottertracks.rpe_pbs_offline import OfflineSearch
    source = tmp_path/'fixed'
    source.mkdir()
    subprocess.run(['git','init','-q',str(source)],check=True)
    entry = source/'scripts'/('run_rpe_method_optimizer.py' if hchain else 'run_rpe_schedule_search.py')
    entry.parent.mkdir();entry.write_text('# fixed artificial entry\n')
    old=source/'unrelated-history';old.mkdir();(old/'missing.json').write_text('historical data')
    subprocess.run(['git','-C',str(source),'add','scripts','unrelated-history'],check=True)
    subprocess.run(['git','-C',str(source),'-c','user.name=Test','-c','user.email=test@example.invalid','commit','-qm','fixed'],check=True)
    revision = subprocess.check_output(['git','-C',str(source),'rev-parse','HEAD'],text=True).strip()
    blob=subprocess.check_output(['git','-C',str(source),'rev-parse','HEAD:unrelated-history/missing.json'],text=True).strip()
    (source/'.git/objects'/blob[:2]/blob[2:]).unlink()
    search=object.__new__(OfflineSearch);search.directory=tmp_path/'durable';search.plan={'round':{'hchain':hchain}}
    part=search.directory/'parts'/'one';part.mkdir(parents=True);(part/'ROUND.json').write_text('{}')
    actual=search._durable_entry(source,revision)
    assert actual.read_bytes()==entry.read_bytes()
    assert part.relative_to(actual.parents[1]).as_posix()=='parts/one'
    assert (part/'ROUND.json').read_text()=='{}'
    subprocess.run(['git','-C',str(search.directory),'add','parts/one/ROUND.json'],check=True)
    subprocess.run(['git','-C',str(search.directory),'-c','user.name=Test','-c','user.email=test@example.invalid','commit','--only','-qm','evidence','--','parts/one/ROUND.json'],check=True)
    assert search._durable_entry(source,revision)==actual


def test_fixed_input_recovery_preserves_pre_science_stop_and_refuses_owned_job(tmp_path):
    from trottertracks.rpe_pbs_offline import OfflineSearch
    search=object.__new__(OfflineSearch);search.independent=True
    root=tmp_path/'fixed';part=root/'parts'/'first';part.mkdir(parents=True)
    entry=root/'scripts'/'run_rpe_schedule_search.py'
    stop={'reason':'RUNTIME_EXCEPTION','message':'not in the subpath','error_type':'ValueError'}
    atomic(part/'KAPPA_STATE.json',{'stop':stop}); atomic(part/'ROUND.json',{'fixed':True})
    job=part/'jobs'/'PR_DF'/'owned';job.mkdir(parents=True)
    search._recover_fixed_input_failure(part,entry)
    assert (part/'KAPPA_STATE.json').exists()
    job.rmdir()
    search._recover_fixed_input_failure(part,entry)
    assert not (part/'KAPPA_STATE.json').exists()
    archive=next((part/'technical-stop-history').iterdir())
    assert read(archive/'KAPPA_STATE.json')['stop']==stop
    assert read(archive/'ROUND.json')['fixed'] is True


def test_fixed_successor_keeps_previous_runtime_stop_and_sees_saved_history(tmp_path):
    from trottertracks.rpe_pbs_offline import part_documents, pbs_units

    parent = tmp_path/'old-controller'
    old_plan = independent_fixture(parent)
    old_history = tmp_path/'old-pbs'/'independent-search'
    unit = pbs_units(old_plan)[0]
    old_part = old_history/'parts'/unit['id']
    old_part.mkdir(parents=True)
    stop = dict(reason='RUNTIME_EXCEPTION', error_type='OperationalError', message='database is locked')
    atomic(old_part/'KAPPA_STATE.json', {'stop': stop})
    old_checkpoint = (old_part/'KAPPA_STATE.json').read_bytes()

    next_run = tmp_path/'next-controller'
    initial = independent_fixture(next_run)
    spec = read(next_run/'ROUND.json')
    spec['executor']['prior_run_dirs'] = [str(parent)]
    atomic(next_run/'ROUND.json', spec)
    settings = dict(initial['settings'], path_map={str(parent): str(old_history)})
    plan = prepare_plan(next_run, settings)
    new_history = tmp_path/'next-pbs'/'independent-search'
    profile = dict(host_id='pbs-0', dp_workers=1, pbs=dict(independent_root=str(new_history)))
    allocation = tmp_path/'next-pbs'/'allocations'/'new-session'
    calls = []
    search = OfflineSearch(plan, profile, allocation,
                           dict(cpu_count=4, maximum_slots=4, memory_bytes=8*rpe_pbs.GIB),
                           popen=lambda cmd, **kw: calls.append(cmd) or SimpleNamespace())
    search.validated_entry = ROOT/'scripts/run_rpe_schedule_search.py'
    assert search.advance(disconnected=False, runnable=True, batch=2)
    assert calls and search.part.is_relative_to(new_history)
    problem, before = part_documents(old_plan, unit, search.profile, old_part)
    assert read(search.part/'PROBLEM.json') == problem
    after = read(search.part/'ROUND.json')
    assert after['max_new_q3_per_method'] == before['max_new_q3_per_method']
    assert str(old_history) in after['executor']['prior_run_dirs']
    assert (old_part/'KAPPA_STATE.json').read_bytes() == old_checkpoint
    assert not (search.part/'KAPPA_STATE.json').exists()
    search.claim.close()


@pytest.mark.parametrize('rollover,exit_code,expected_refresh', [
    (False, None, True), (True, 0, True), (True, None, False),
])
def test_independent_storage_recovery_refreshes_blocked_offer(tmp_path, rollover, exit_code, expected_refresh):
    from types import SimpleNamespace
    from trottertracks.rpe_pbs_offline import advance_independent
    process = SimpleNamespace(poll=lambda: exit_code) if rollover else None
    search=SimpleNamespace(directory=tmp_path/'run',process=process,pending=lambda:True,plan={'settings':{}},
                           advance=lambda **kw: kw['runnable'])
    search.directory.mkdir(); worker_dir=tmp_path/'allocation';worker_dir.mkdir()
    worker=SimpleNamespace(offline_search=search,directory=worker_dir,records={},
         resource_report={'storage':{'accepting_new_jobs':False}},accepting=lambda:True,
         remaining=lambda:1000,drain_seconds=1,minimum_task_seconds=10,slots=4,
         _resource_offer=lambda:{'storage':{'accepting_new_jobs':True}})
    control = {'controller_release_update': {'worker_source': 'b'*40}} if rollover else {}
    advance_independent(worker,control)
    assert (worker_dir/'INDEPENDENT_ACTIVE').exists() is expected_refresh


@pytest.mark.parametrize('reason,scan_age,early', [
    ('STORAGE_USAGE_UNAVAILABLE', 30, True),
    ('STORAGE_USAGE_UNAVAILABLE', 480, False),
    ('STORAGE_LIMIT_REACHED', 30, False),
])
def test_width_startup_only_overlaps_an_active_capacity_measurement(tmp_path, monkeypatch, reason, scan_age, early):
    from trottertracks import rpe_pbs_offline as offline

    sample = tmp_path/'STORAGE_USAGE_GATEWAY.json'
    atomic(sample.with_name('STORAGE_SAMPLE_IN_PROGRESS.json'),
           dict(started_epoch=1000-scan_age, sweep_timeout_seconds=480))
    monkeypatch.setattr(offline.time, 'time', lambda: 1000)
    plan = dict(schema='RPE_PBS_OFFLINE_PLAN_V2', settings={}, round={'search_to_rule_stop':True})
    pbs = dict(independent_storage_sample=str(sample), offline_common_controller=True,
               worker_source='a'*40, worker_root=str(tmp_path))
    requests = []
    search = SimpleNamespace(directory=tmp_path, process=None, pending=lambda:True, plan=plan,
                             profile={'pbs':pbs}, advance=lambda **kw: requests.append(kw) or False)
    storage = {'storage': {'reason':reason, 'accepting_new_jobs':False}}
    worker = SimpleNamespace(offline_search=search, directory=tmp_path, records={}, resource_report=storage,
        accepting=lambda:True, remaining=lambda:1000, drain_seconds=1, minimum_task_seconds=10, slots=4,
        _resource_offer=lambda:storage)

    assert offline.advance_independent(worker,{})
    assert requests[-1]['runnable'] is False
    assert requests[-1].get('startup_storage_sample') == (sample if early else None)
    offline.advance_independent(worker, {'stop':True})
    assert requests[-1]['stop'] is True and 'startup_storage_sample' not in requests[-1]

def test_controller_overlay_preserves_fixed_entry_and_checks_identity(tmp_path):
    import hashlib
    import json
    import sys
    import pytest
    from trottertracks.rpe_pbs_offline import OfflineSearch
    search=object.__new__(OfflineSearch)
    search.plan={'settings':{'source':'fixed','interpreter':sys.executable}}
    entry=tmp_path/'scripts'/'run_rpe_schedule_search.py'
    entry.parent.mkdir();entry.write_text('pass')
    modules={}
    for name in ('rpe_host_profiles','rpe_q3_resources','rpe_q3_recovery','rpe_q3_store','rpe_pbs_attempt_control','rpe_q3_coordinator','rpe_pbs_ended_handoff','rpe_preparation_bridge',
                 'rpe_q3_memory','rpe_pbs','rpe_live_q3_readiness','rpe_plan_history_cache','rpe_optimizer_concurrent'):
        path=tmp_path/(name+'.py');path.write_text('pass')
        modules[name]={'path':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
    search.profile={'pbs':{'offline_controller_overlay':{'base_source':'fixed','modules':modules}}}
    assert search._controller_command(entry)[-3]==str(entry)
    assert [x[0] for x in json.loads(search._controller_command(entry)[-1])]==list(modules)
    modules['rpe_q3_store']['sha256']='invalid'
    with pytest.raises(ValueError,match='overlay differs'):
        search._controller_command(entry)


def test_native_worker_overlay_can_load_recovery_on_a_base_without_it(tmp_path):
    import hashlib
    import subprocess
    from shutil import copyfile

    base = tmp_path/'fixed'
    fixed_package = base/'src/trottertracks'
    fixed_package.mkdir(parents=True)
    (fixed_package/'__init__.py').touch()
    (base/'scripts').mkdir()
    (base/'scripts/run_rpe_q3_worker.py').write_text(
        'from trottertracks.rpe_q3_worker import marker\nassert marker == "recovery loaded"\n')
    overlay = tmp_path/'overlay'
    package = overlay/'src/trottertracks'
    package.mkdir(parents=True)
    script = overlay/'scripts/run_rpe_q3_worker.py'
    script.parent.mkdir()
    copyfile(ROOT/'scripts/run_rpe_native_worker_overlay.py', script)
    sources = {
        'rpe_q3_timing': '', 'rpe_host_profiles': '', 'rpe_q3_resources': '', 'rpe_worker_storage': '',
        'rpe_q3_recovery': 'marker = "recovery loaded"\n',
        'rpe_pbs_attempt_control': 'from .rpe_q3_recovery import marker\n',
        'rpe_q3_worker': 'from .rpe_pbs_attempt_control import marker\n',
    }
    hashes = {}
    for name, code in sources.items():
        path = package/(name+'.py')
        path.write_text(code)
        hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    atomic(overlay/'NATIVE_WORKER_OVERLAY.json', dict(base_root=str(base), modules=hashes))
    subprocess.run([sys.executable, '-IB', str(script)], check=True)


@pytest.mark.parametrize("cas", [False, True])
def test_readiness_uses_the_native_workers_fixed_base(tmp_path, cas):
    import hashlib
    import json
    import subprocess
    from shutil import copyfile
    from trottertracks.rpe_live_q3_readiness import _HOST_PROBE

    base = tmp_path/'fixed'
    package = base/'src/trottertracks'
    package.mkdir(parents=True)
    (package/'__init__.py').touch()
    (package/'rpe_host_eligibility.py').write_text(
        'def current_host_fingerprint(*args): return {"fixed": True}\n')
    check = base/'scripts/check_rpe_q3_host_readiness.py'
    check.parent.mkdir()
    check.write_text(
        'import json, sys\nfrom pathlib import Path\n'
        'assignment = json.loads(Path(sys.argv[2]).read_text())\n'
        'output = Path(sys.argv[6]); output.mkdir()\n'
        '(output/"READINESS.json").write_text(json.dumps(dict('
        'status="REAL_HOST_DRY_CHECK_PASS", scientific_evaluation_calls=0, '
        'request_sha256=assignment["request_sha256"])))\n')
    overlay = tmp_path/'overlay'
    script = overlay/'scripts/run_rpe_q3_worker.py'
    script.parent.mkdir(parents=True)
    copyfile(ROOT/'scripts/run_rpe_native_worker_overlay.py', script)
    modules = overlay/'src/trottertracks'
    modules.mkdir(parents=True)
    paths = {}
    for name in ('rpe_q3_timing', 'rpe_host_profiles', 'rpe_q3_resources', 'rpe_worker_storage', 'rpe_q3_worker'):
        path = modules/(name+'.py')
        path.write_text('def profile_core(profile): return profile\n'
                        'def select_host_profile(profile, assignment): return profile\n'
                        if name == 'rpe_host_profiles' else '')
        paths[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    atomic(overlay/'NATIVE_WORKER_OVERLAY.json', dict(base_root=str(base), modules=paths))
    assignment = dict(request={'route':{'kind':'test'}}, request_sha256='fixed-request', input_hashes=[])
    payload=dict(assignment=assignment,worker_root=str(overlay),native_worker_script=str(script),profile={'root':str(base)})
    def probe():
        report=subprocess.run([sys.executable,'-IB','-c',_HOST_PROBE],check=True,text=True,
                              capture_output=True,input=json.dumps(payload))
        return json.loads(report.stdout)
    if cas:
        from trottertracks.rpe_preparation_artifacts import ArtifactCache, reference_hchain_q3, hchain_q3_hashes
        copyfile(ROOT/'src/trottertracks/rpe_preparation_artifacts.py',package/'rpe_preparation_artifacts.py')
        cache=ArtifactCache(tmp_path/'central')
        entries={}
        for name in ('configuration','signal_packet','registered_prices'):
            raw=json.dumps({'fixture':name})
            entries[name]={'json':raw,'sha256':hashlib.sha256(raw.encode()).hexdigest()}
        assignment['request']=reference_hchain_q3({'configuration_id':'case','route':{
            'kind':'hchain_scoped_q3','configurations':{'case':entries}}},cache)
        payload['profile']['work_dir']=str(tmp_path/'remote-work')
        first=probe()
        assert first['status']=='NEEDS_Q3_CAS_INPUTS'
        assert set(first['hashes'])==set(hchain_q3_hashes(assignment['request']).values())
        payload['input_artifact_blobs']=cache.get(first['hashes'])
        assert probe()['status']=='PASS'
        del payload['input_artifact_blobs']
    result=probe()
    assert result['status'] == 'PASS' and result['fingerprint'] == {'fixed': True}

def test_parent_storage_sample_reused_without_directory_scan(tmp_path, monkeypatch):
    from trottertracks import rpe_worker_storage as storage
    import time
    sample=tmp_path/'STORAGE_USAGE_GATEWAY.json'
    policy={'limit_bytes':50*1024**3,'roots':[str(tmp_path)],'sample_path':str(tmp_path/'global.json'),
            'parent_compute_sample':str(sample)}
    report={'limit_bytes':policy['limit_bytes'],'used_bytes':10,'accepting_new_jobs':True,
            'measurement_seconds':15,'filesystem_min_free_bytes':0}
    monkeypatch.setattr(storage,'_used_bytes',lambda *a,**k: (_ for _ in ()).throw(AssertionError('duplicate scan')))
    atomic(sample,{'policy':storage.policy_identity(policy),'sampled_epoch':time.time(),'report':report})
    assert storage.report(policy)['accepting_new_jobs']
    atomic(sample,{'policy':storage.policy_identity(policy),'sampled_epoch':time.time()-200,'report':report})
    assert not storage.report(policy)['accepting_new_jobs']


def test_hchain_resume_selects_new_adapter_without_changing_fixed_package(tmp_path, monkeypatch):
    from copy import deepcopy
    from trottertracks import rpe_pbs_offline as offline
    plan = independent_fixture(tmp_path/'run')
    plan['settings']['node_q3_cpu_learning'] = False
    unit = offline.pbs_units(plan)[0]
    fixed = offline.restrict_round(plan, offline.unit_members(plan, unit))
    fixed['hchain'] = {'case_ids':['fixed-case']}
    fixed['max_steps_per_method'] = 100000
    monkeypatch.setattr(offline, 'restrict_round', lambda *_: deepcopy(fixed))
    plan['round']['hchain'] = {'case_ids':['fixed-case']}
    path = tmp_path/'part';path.mkdir()
    profile = dict(host_id='pbs0', slots=12, dp_workers=7, root='/fixed', pbs={})
    problem, old = offline.part_documents(plan, unit, profile, path)
    old['executor']['distributed'].pop('local_result_manifest')  # pre-upgrade transport
    supply = ('controller_parallel','controller_queue_first','live_ready_refill',
              'ready_queue_waves','live_readiness_max_workers')
    for key in supply:
        old['executor']['distributed'].pop(key, None)
    atomic(path/'PROBLEM.json', problem);atomic(path/'ROUND.json', old)
    profile['slot_policy'] = {'q3_trial_memory_bytes': 3*rpe_pbs.GIB,
                              'measured_q3_cpu':True,'adjacent_q3_trial_memory':True}
    adapter = dict(adapter_root='/updated-adapter',adapter_manifest=dict(commit='new',files={'scripts/run_rpe_optimizer_q3_job.py':'hash'}))
    profile['pbs']['offline_controller_overlay'] = dict(base_source=plan['settings']['source'], q3_adapter=adapter)
    _, new = offline.part_documents(plan, unit, profile, path)
    for name in ('local_worker','preparation_profiles'):
        target = new['executor']['distributed'][name]
        if name == 'preparation_profiles': target = target['local']
        assert all(target[k]==v for k,v in adapter.items())
        assert target['root']=='/fixed'
        assert target['slot_policy']['q3_trial_memory_bytes']==3*rpe_pbs.GIB
    assert new['executor']['distributed']['local_result_manifest'] is True
    assert [new['executor']['distributed'][key] for key in supply] == [True,True,True,2,8]
    assert new['max_steps_per_method'] == old['max_steps_per_method'] == 100000
    search=object.__new__(offline.OfflineSearch)
    search.plan=plan;search.profile=profile;search.independent=True;search.claim=None
    search._entry=lambda:tmp_path/'entry.py';search._recover_fixed_input_failure=lambda *_:None
    search._controller_command=lambda _:['artificial'];search.environment={}
    search.popen=lambda *a,**k:SimpleNamespace()
    assert search._start_part(path,unit,1)
    assert read(path/'ROUND.json')==new
    assert read(next((path/'technical-stop-history').glob('ROUND.before-transport-*.json')))==old
    # Only the selected adapter may differ in the resumed fixed package.
    changed=deepcopy(new);changed['max_new_q3_per_method']['FULL_PF']=99
    atomic(path/'ROUND.json', changed)
    with pytest.raises(ValueError,match='part inputs changed'):
        search._start_part(path,unit,1)


@pytest.mark.parametrize('system', ['H2', 'H4', 'H6', 'H8'])
def test_scoped_pbs_uses_automatic_q3_cpu_without_a_plan_option(tmp_path, system):
    from trottertracks import rpe_pbs_offline as offline

    plan = independent_fixture(tmp_path/'run')
    plan['problem']['problem'] = {'system': system}
    plan['round']['hchain'] = {'provider_source': {'commit': 'c'*40}}
    for block in plan['parts']:
        block.update(owner='pbs', case_ids=[block['id']])
    profile = dict(host_id='pbs0', slots=4, dp_workers=2, pbs={'library_threads': 1},
                   q3_cpu_policy={'classes': {'FULL_PF:4': 4}, 'from_dp_workers': 7, 'measurements': {}})
    unit = offline.pbs_units(plan)[0]
    path = tmp_path/'part'
    _, before_learning = offline.part_documents(plan, unit, profile, path)
    assert before_learning['executor']['distributed']['local_worker']['q3_cpu_policy'] == profile['q3_cpu_policy']

    plan['round']['executor']['distributed']['pbs'] = {'workers': [dict(profile={
        'q3_cpu_policy': {'independent_auto': True}})]}
    _, new = offline.part_documents(plan, unit, profile, path)
    worker = new['executor']['distributed']['local_worker']
    assert worker['q3_cpu_policy'] == {'independent_auto': True, 'measurements': {}}
    assert worker['dp_workers'] == 2
    _, threaded = offline.part_documents(plan, unit, dict(profile, library_threads=2), path)
    assert threaded['executor']['distributed']['local_worker']['q3_cpu_policy'] == profile['q3_cpu_policy']

    plan['settings']['node_q3_cpu_learning'] = False
    _, old = offline.part_documents(plan, unit, profile, path)
    assert old['executor']['distributed']['local_worker']['q3_cpu_policy'] == profile['q3_cpu_policy']


@pytest.mark.parametrize('system', ['H2','H4','H6','H8'])
def test_common_independent_priority_defaults_upgrade_old_round_only(tmp_path, monkeypatch, system):
    from copy import deepcopy
    from trottertracks import rpe_pbs_offline as offline
    from trottertracks.rpe_pbs_offline import FIXED_H68_PROVIDER
    from trottertracks.rpe_preparation_artifacts import H6_INLINE_STORAGE_ADAPTER
    plan = independent_fixture(tmp_path/'run')
    plan['problem']['problem']={'system':system}
    plan['settings']['node_q3_cpu_learning'] = True
    unit = offline.pbs_units(plan)[0]
    fixed = offline.restrict_round(plan, offline.unit_members(plan, unit))
    scoped = system != 'H4'
    if scoped:
        fixed['hchain'] = {'case_ids':['fixed-case'], 'saved_price_screen':False,
                           'provider_source': {'commit': FIXED_H68_PROVIDER if system in ('H6','H8') else 'c'*40}}
    fixed['methods']=['PR_DF','FULL_PF']
    fixed['max_new_q3_per_method']={'PR_DF':'UNLIMITED','FULL_PF':'UNLIMITED'}
    if scoped:
        fixed['executor']['distributed'].update(live_readiness_max_workers=2,
                                                 hchain_cas_inputs=system in ('H2','H8'))
    if system == 'H6':
        fixed['executor']['wait_for_running_jobs'] = True
    monkeypatch.setattr(offline,'restrict_round',lambda *_:deepcopy(fixed))
    if scoped:
        plan['round']['hchain']=deepcopy(fixed['hchain'])
    path=tmp_path/'part';path.mkdir()
    profile=dict(host_id='pbs0',slots=12,dp_workers=7,root='/fixed',pbs={},
                 slot_policy={'initial_slots':12,'max_slots':12,'mode':'auto'})
    if system == 'H6':
        files = {'scripts/rpe_hchain_q3.py': 'd'*64}
        profile.update(adapter_root='/fixed/h6', adapter_manifest=dict(commit='c'*40,files=files),
                       q3_cpu_policy=dict(classes={'FULL_PF:4':4}, from_dp_workers=7, measurements={}))
    problem, old=offline.part_documents(plan,unit,profile,path)
    atomic(path/'PROBLEM.json',problem);atomic(path/'ROUND.json',old)
    profile['pbs'].update(offline_common_controller=True,worker_source='b'*40,worker_root='/common')
    if system == 'H6':
        profile['pbs']['q3_storage_adapter'] = dict(route_kind='hchain_scoped_q3',
            adapter_manifest=dict(commit=H6_INLINE_STORAGE_ADAPTER, files=files),
            adapter_root='/fixed/h6-gzip',previous_commit='c'*40)
    _, new=offline.part_documents(plan,unit,profile,path)
    flags=new['executor']['distributed']
    if scoped:
        assert flags['live_readiness_max_workers']==8
        assert flags['saved_price_ordering'] is True
        assert flags['fixed_pf_receipt_pruning'] is True
        assert flags['hchain_cas_inputs'] is True
    else:
        assert 'fixed_pf_receipt_pruning' not in flags
        assert 'hchain_cas_inputs' not in flags
    assert flags['q3_time_priority'] is True
    assert flags['preparation_time_priority'] is True
    assert flags['q3_incumbent_leverage_methods']==['PR_DF','FULL_PF']
    assert new['executor'].get('wait_for_running_jobs',False) is False
    assert flags['local_worker']['q3_cpu_policy']['independent_auto'] is True
    assert 'classes' not in flags['local_worker']['q3_cpu_policy']
    if system == 'H6':
        assert old['executor']['distributed']['hchain_cas_inputs'] is False
        assert old['executor']['wait_for_running_jobs'] is True
        assert flags['local_worker']['adapter_manifest']['commit'] == H6_INLINE_STORAGE_ADAPTER
        assert flags['hchain_compressed_proof'] is True
    assert new.get('hchain')==old.get('hchain')
    assert new['max_new_q3_per_method']==old['max_new_q3_per_method']
    search=object.__new__(offline.OfflineSearch)
    search.plan=plan;search.profile=profile;search.independent=True;search.claim=None
    search.slots=12
    search.directory=path.parent
    search._entry=lambda:tmp_path/'entry.py';search._recover_fixed_input_failure=lambda *_:None
    search._controller_command=lambda _:['artificial'];search.environment={}
    search.popen=lambda *a,**k:SimpleNamespace()
    assert search._start_part(path,unit,1)
    assert read(path/'ROUND.json')==new
    # An explicit operational override still wins; finite budget keeps the
    # old ranking contract.
    profile['pbs']['offline_controller_supply']={'live_readiness_max_workers':2}
    fixed['max_new_q3_per_method']['PR_DF']=1
    _, finite=offline.part_documents(plan,unit,profile,path)
    assert finite['executor']['distributed']['live_readiness_max_workers']==2
    assert 'q3_time_priority' not in finite['executor']['distributed']


@pytest.mark.parametrize('bundled', [False, True])
def test_resume_and_restore_storage_limit_with_explicit_cleanup_thresholds(tmp_path, monkeypatch, bundled):
    from copy import deepcopy
    from types import ModuleType
    import trottertracks
    from trottertracks import rpe_pbs_offline as offline

    if bundled:
        # The launcher updates the offline coordinator and sampler while the
        # fixed checkout can still supply its older storage module.
        from trottertracks import rpe_worker_storage as sampler
        name = 'trottertracks.rpe_worker_storage'
        legacy = ModuleType(name)
        monkeypatch.setitem(sys.modules, name, legacy)
        monkeypatch.setattr(trottertracks, 'rpe_worker_storage', legacy)
        monkeypatch.setitem(sys.modules, 'trottertracks._pbs_storage_report', sampler)

    plan = independent_fixture(tmp_path/'run')
    unit = offline.pbs_units(plan)[0]
    part = tmp_path/'part'
    part.mkdir()
    quota = dict(limit_bytes=50*rpe_pbs.GIB, roots=[str(tmp_path)], sample_path=str(tmp_path/'usage.json'))
    old_profile = dict(host_id='pbs0', slots=12, slot_policy={}, dp_workers=7, root='/fixed', pbs={}, storage_limit=quota)
    problem, fixed = offline.part_documents(plan, unit, old_profile, part)
    atomic(part/'PROBLEM.json', problem)
    atomic(part/'ROUND.json', fixed)
    profile = deepcopy(old_profile)
    profile['storage_limit']['limit_bytes'] = 100*rpe_pbs.GIB
    search = object.__new__(offline.OfflineSearch)
    search.plan=plan;search.profile=profile;search.independent=True;search.claim=None;search.slots=12
    search._entry=lambda:tmp_path/'entry.py';search._recover_fixed_input_failure=lambda *_:None
    search._controller_command=lambda _:['artificial'];search.environment={}
    search.popen=lambda *a,**k:SimpleNamespace()
    with pytest.raises(ValueError, match='part inputs changed'):
        search._start_part(part, unit, 1)

    profile['storage_limit'].update(reclaim_start_bytes=40*rpe_pbs.GIB, reclaim_target_bytes=35*rpe_pbs.GIB,
                                    reclaim_ended_provider_sources=True)
    profile['slot_policy']['mixed_hchain_compile_shape_trials'] = True
    _, expected = offline.part_documents(plan, unit, profile, part)
    assert search._start_part(part, unit, 1)
    assert read(part/'ROUND.json') == expected
    search.profile = old_profile
    assert search._start_part(part, unit, 1)
    assert read(part/'ROUND.json') == fixed


def test_selected_bundled_offline_module_is_not_shadowed_by_pinned_root(tmp_path, monkeypatch):
    import zipfile
    import trottertracks
    from trottertracks import rpe_pbs_offline as fixed
    import run_rpe_pbs_storage_worker as launcher
    packed=tmp_path/'selected.pyz'
    with zipfile.ZipFile(packed,'w') as archive:
        archive.write(fixed.__file__,'trottertracks/rpe_pbs_offline.py')
    name='trottertracks.rpe_pbs_offline'
    monkeypatch.setitem(sys.modules,name,fixed)
    monkeypatch.setattr(trottertracks,'rpe_pbs_offline',fixed)
    # The pinned checkout can predate the central search view.
    monkeypatch.setitem(sys.modules,'trottertracks.rpe_search_view',None)
    result=launcher.load_bundled_offline(packed)
    assert result.OfflineSearch is not fixed.OfflineSearch
    assert result.__file__.startswith(str(packed))
    assert sys.modules[name] is result and trottertracks.rpe_pbs_offline is result

def test_independent_compiler_uses_private_local_temporary_files(tmp_path, monkeypatch):
    from contextlib import ExitStack
    from trottertracks.rpe_preparation_worker import use_local_compiler_temporary_files
    from trottertracks import rpe_worker_storage

    local, shared = tmp_path/'local', tmp_path/'shared'
    local.mkdir()
    shared.mkdir()
    monkeypatch.setattr(rpe_worker_storage, '_local_storage_roots', lambda roots: roots == [local])
    env = {'RPE_PBS_INDEPENDENT_PREPARATION': '1', 'PBS_JOBFS': str(local), 'TMPDIR': str(shared)}
    with ExitStack() as contexts:
        use_local_compiler_temporary_files(contexts, env)
        scratch = Path(env['TMPDIR'])
        assert scratch.parent == local
        assert env['TEMP'] == env['TMP'] == str(scratch)
        (scratch/'regenerable.tmp').write_bytes(b'compiled fixture')
    assert not scratch.exists()
    assert list(shared.iterdir()) == []

    fallback = {'RPE_PBS_INDEPENDENT_PREPARATION': '1', 'PBS_JOBFS': str(shared), 'TMPDIR': str(shared)}
    with ExitStack() as contexts:
        use_local_compiler_temporary_files(contexts, fallback)
    assert fallback['TMPDIR'] == str(shared)
    assert 'TEMP' not in fallback


def test_shared_local_git_inputs_omit_bundle_only_with_visible_locators(tmp_path, monkeypatch):
    import subprocess
    from trottertracks.rpe_preparation_bridge import DistributedPreparationBridge
    root=tmp_path/'source';root.mkdir()
    def git(*args):
        return subprocess.check_output(['git','-C',str(root),*args],text=True).strip()
    git('init','-q')
    (root/'fixed.json').write_text('{}')
    (root/'unrelated-history.bin').write_bytes(b'not required by any locator')
    git('add','fixed.json','unrelated-history.bin')
    git('-c','user.name=Test','-c','user.email=test@example.invalid','commit','-qm','fixed')
    source=git('rev-parse','HEAD')
    missing=git('rev-parse','HEAD:unrelated-history.bin')
    (root/'.git/objects'/missing[:2]/missing[2:]).unlink()
    from types import SimpleNamespace
    bridge=DistributedPreparationBridge(SimpleNamespace(run_dir=tmp_path/'run'),root,
                                        {'local_shared_git_inputs':True})
    monkeypatch.setenv('GIT_ALTERNATE_OBJECT_DIRECTORIES',str(root/'.git/objects'))
    import hashlib
    from trottertracks.rpe_preparation_worker import _verify_fixed_git_inputs
    inputs=[{'commit':source,'path':'fixed.json','sha256':hashlib.sha256(b'{}').hexdigest()}]
    worker=tmp_path/'worker';subprocess.run(['git','init','-q',str(worker)],check=True)
    _verify_fixed_git_inputs(worker,inputs)
    assert bridge._shared_local_git_inputs(source,inputs)
    assert bridge._bundle(root,source,inputs,shared_base=True)==[]
    assert not bridge._shared_local_git_inputs(source,[{'commit':source,'path':'missing'}])
    bridge.settings={}
    assert not bridge._shared_local_git_inputs(source,inputs)
    from types import SimpleNamespace
    monkeypatch.delenv('GIT_ALTERNATE_OBJECT_DIRECTORIES')
    bridge.executor=SimpleNamespace(local_shared_preparation_providers={'PF_AUDIT'},local_shared_git_object_directories=str(root/'.git/objects'))
    assert bridge._bundle(root,source,inputs,provider='PF_AUDIT')==[]
    assert not bridge._shared_local_git_inputs(source,inputs,provider='PF_COMPILE')

@pytest.mark.parametrize('error_message', ['database is locked', 'locking protocol'])
def test_coverage_read_contention_keeps_last_snapshot(tmp_path, monkeypatch, error_message):
    import sqlite3
    from trottertracks.rpe_pbs_offline import OfflineSearch
    search=object.__new__(OfflineSearch);search.directory=tmp_path/'run'
    search.independent=True;search.revision=0;search.directory.mkdir()
    part=search.directory/'parts'/'one';(part/'distributed').mkdir(parents=True)
    (part/'distributed/QUEUE.sqlite3').touch()
    snapshot={'changes':0,'parts':{}}
    atomic(search.directory/'COVERAGE.json',snapshot)
    def busy(*args,**kwargs):
        raise sqlite3.OperationalError(error_message)
    monkeypatch.setattr(sqlite3,'connect',busy)
    search.record_coverage(part)
    assert read(search.directory/'COVERAGE.json')==snapshot
    assert search.revision==0



def test_common_worker_refresh_replaces_operational_entry_and_existing_members(tmp_path):
    import zipfile
    from refresh_rpe_pbs_worker_launcher import refresh, MODULES, OPTIONAL_MODULES
    base, output = tmp_path/'base.pyz', tmp_path/'updated.pyz'
    members = {**MODULES, **OPTIONAL_MODULES}
    with zipfile.ZipFile(base,'w') as archive:
        for name in members:
            archive.writestr(name, 'OLD = True\n')
        archive.writestr('__main__.py', '# Start the fixed PBS transport with allocation-local gateway storage samples.\n')
        archive.writestr('pilot-specific.py', 'keep = True\n')
    original = base.read_bytes()
    refresh(base,output,ROOT)
    assert base.read_bytes()==original
    with zipfile.ZipFile(output) as archive:
        for name, source in members.items():
            assert archive.read(name)==(ROOT/source).read_bytes()
        assert archive.read('__main__.py')==(ROOT/'scripts/run_rpe_pbs_storage_worker.py').read_bytes()
        assert archive.read('pilot-specific.py')==b'keep = True\n'


@pytest.mark.parametrize('dispatched', [False, True])
@pytest.mark.parametrize('kind', ['hchain_scoped_q3', 'prdf_d2_common_entry'])
def test_packaged_supervisor_uses_fixed_adapter_in_all_modes(tmp_path, dispatched, kind):
    from zipfile import ZipFile

    attempt = tmp_path/'attempt'
    attempt.mkdir()
    entry_name = 'scripts/run_rpe_optimizer_q3_job.py'
    entry = tmp_path/'fixed'/entry_name
    manifest = dict(root=str(tmp_path/'fixed'), commit='a'*40,
                    files={entry_name: 'verified', 'scripts/rpe_hchain_q3.py': 'verified'})
    atomic(attempt/'ADAPTER_SOURCE.json', manifest)
    atomic(attempt/'ASSIGNMENT.json', dict(request=dict(route=dict(kind=kind))))
    atomic(attempt/'COMMAND.json', dict(entry=str(entry), dispatched=dispatched))

    launcher = tmp_path/'worker.pyz'
    with ZipFile(launcher, 'w') as package:
        package.write(ROOT/'scripts/run_rpe_pbs_storage_worker.py', '__main__.py')
        package.writestr('trottertracks/_collection_q3_worker.py', """
import json
import os
from pathlib import Path

def read(path):
    return json.loads(path.read_text())

def _adapter_command(profile, attempt, mode, output):
    settings = read(attempt/'COMMAND.json')
    entry = settings['entry']
    command = ['python', '-B', entry, '--mode', mode]
    if settings['dispatched']:
        from .rpe_host_profiles import fixed_q3_command
        kind = read(attempt/'ASSIGNMENT.json')['request']['route']['kind']
        return fixed_q3_command(command, mode, read(attempt/'ADAPTER_SOURCE.json'),
                                transport_root=Path(os.environ['RPE_PBS_TRANSPORT_ROOT']),
                                route_kind=kind)
    return command

def supervise(attempt):
    print(json.dumps([_adapter_command({}, attempt, mode, attempt)
                      for mode in ('dry-check', 'execute', 'collect')]))
    return 0
""")
    process = subprocess.run([sys.executable, '-B', str(launcher), '--supervise-attempt', str(ROOT), str(attempt)],
                             env=dict(os.environ, PBS_JOBID='synthetic.test',
                                      RPE_PBS_TRANSPORT_ROOT=str(tmp_path/'older')),
                             capture_output=True, text=True)
    assert process.returncode == 0, process.stderr
    flags = ['--scoped-roundoff'] if kind == 'hchain_scoped_q3' else []
    assert json.loads(process.stdout) == [
        ['python', '-B', str(ROOT/entry_name), '--fixed-adapter', manifest['commit'], str(entry),
         *flags, '--mode', mode] for mode in ('dry-check', 'execute', 'collect')]


def test_resource_receipt_is_optional_even_with_frozen_missing_validator(tmp_path, monkeypatch):
    import trottertracks.rpe_q3_resources as resources
    from trottertracks import rpe_pbs_offline as offline
    # A real completed result must still export when the old frozen transport
    # cannot validate the optional resource measurement.
    search=object.__new__(OfflineSearch);search.directory=tmp_path/'export'
    search.directory.mkdir();search.independent=True;search.revision=0
    part=tmp_path/'part';job=part/'jobs'/'PR_DF'/'completed'
    job.mkdir(parents=True)
    atomic(job/'REQUEST.json', {'request_id':'completed'})
    atomic(job/'PROCESS_RETURN.json', {'returncode':0, 'signal':None})
    atomic(job/'OUTCOME.json', {'status':'ARTIFICIAL'})
    transfer=part/'distributed/transfers/completed/attempt';transfer.mkdir(parents=True)
    atomic(transfer/'Q3_EXECUTION_RESOURCES.json', {'bad':'optional'})
    monkeypatch.setitem(sys.modules,'trottertracks._pipeline_q3_resources',None)
    monkeypatch.delattr(resources,'valid_q3_execution_receipt')
    assert search.export(part)==1
    assert search.export(part)==0
    assert read(search.directory/'jobs/PR_DF/completed/OUTCOME.json')=={'status':'ARTIFICIAL'}
    assert 'q3_execution_resources' not in read(search.directory/'RESULTS.json')['PR_DF/completed']
    assert (transfer/'Q3_EXECUTION_RESOURCES.json').is_file()


def test_refresh_includes_resource_validator_even_if_absent_in_legacy_package(tmp_path):
    import zipfile
    from refresh_rpe_pbs_worker_launcher import refresh, MODULES
    base, output=tmp_path/'base.pyz',tmp_path/'new.pyz'
    with zipfile.ZipFile(base,'w') as archive:
        for name in MODULES:archive.writestr(name,'OLD=True\n')
    refresh(base,output,ROOT)
    with zipfile.ZipFile(output) as archive:
        assert b'def valid_q3_execution_receipt' in archive.read('trottertracks/_pipeline_q3_resources.py')
        assert b'def controller_rollover_requested' in archive.read('trottertracks/rpe_pbs_attempt_control.py')


def test_sampling_survives_worker_child_drain(monkeypatch):
    import threading
    import run_rpe_pbs_storage_worker as launcher
    stop=threading.Event();calls=[]
    def assert_sampling_active(flag):
        assert not flag.is_set()
    def run(command):
        assert '--worker-only' in command
        assert not stop.is_set()
        calls.append('worker exited, children draining')
        # The parent sampler remains live until the subprocess has finished
        # reaping every detached child, even on a nonzero worker return.
        assert not stop.is_set()
        return SimpleNamespace(returncode=1)
    monkeypatch.setattr(launcher.subprocess,'run',run)
    monkeypatch.setattr(launcher,'become_worker_subreaper',lambda:None)
    monkeypatch.setattr(launcher,'drain_adopted_worker_children',lambda:assert_sampling_active(stop))
    assert launcher.run_sampled_worker(Path('worker.pyz'),Path('run_rpe_pbs_worker.py'),[],stop)==1
    assert calls and stop.is_set()
    waited=[]
    def waitpid(pid,flags):
        assert (pid,flags)==(-1,os.WNOHANG)
        if waited:raise ChildProcessError
        waited.append(123);return (123,0)
    monkeypatch.setattr(launcher.os,'waitpid',waitpid)
    launcher.drain_worker_children()
    assert waited==[123]


def test_shared_storage_observes_new_foreign_samples_without_wall_clock_comparison(tmp_path, monkeypatch):
    import run_rpe_pbs_storage_worker as launcher
    from trottertracks import rpe_worker_storage as storage
    shared = tmp_path/'shared.json'
    policy = {'limit_bytes':100,'roots':[str(tmp_path)]}
    local = dict(clock_id='node-a:boot',epoch=1000.,monotonic=100.)
    def clock():
        return dict(local)
    def generation(n, epoch, owner='node-b:boot', accepting=True):
        record = dict(policy=policy,sampled_epoch=epoch,
                      sample_clock=dict(clock_id=owner,epoch=epoch,monotonic=n),
                      report=dict(used_bytes=80,accepting_new_jobs=accepting,measurement_seconds=60))
        atomic(shared,record)
    observer=launcher.SharedStorageObservation(policy,clock)
    generation(20,2000.)
    assert observer.observe(shared) is None  # unknown foreign generation on startup
    local.update(epoch=1005.,monotonic=105.)
    assert observer.observe(shared) is None
    generation(25,2005.)
    local.update(epoch=1010.,monotonic=110.)
    record=observer.observe(shared)
    assert record['sampled_epoch']==1005.
    assert record['source_sampled_epoch']==2005.
    assert record['report']['accepting_new_jobs']
    active=dict(policy=policy,base_generation=observer.generation,timeout_seconds=150)
    monkeypatch.setattr(launcher.time,'time',lambda:local['epoch'])
    assert observer.in_progress(active,30)['started_epoch']==1005.
    assert observer.in_progress(dict(active,timeout_seconds=1200),30)['timeout_seconds']==600
    assert observer.in_progress(dict(active,base_generation=['wrong',25]),30) is None
    local.update(epoch=1050.,monotonic=150.)
    assert observer.observe(shared)==record  # repeated read never renews
    assert observer.in_progress(active,30) is None
    generation(20,2000.)  # a rolled-back receipt cannot become fresh
    assert observer.observe(shared) is None
    generation(35,2015.,accepting=False)
    assert not observer.observe(shared)['report']['accepting_new_jobs']
    # A same-boot sample can seed a restart at its actual monotonic age.
    generation(147,1047.,owner='node-a:boot')
    restarted=launcher.SharedStorageObservation(policy,clock)
    assert restarted.observe(shared)['sampled_epoch']==1047.
    assert launcher.SharedStorageObservation(dict(policy,limit_bytes=90),clock).observe(shared) is None

def test_pbs_failed_storage_scan_delays_restart_on_every_node(tmp_path):
    import run_rpe_pbs_storage_worker as launcher
    policy = {'limit_bytes':100,'roots':[str(tmp_path)]}
    foreign = dict(clock_id='node-a:boot', epoch=9000., monotonic=800.)
    local = dict(clock_id='node-b:boot', epoch=1000., monotonic=300.)
    shared = tmp_path/'sample.json'
    failed = dict(reason='STORAGE_USAGE_UNAVAILABLE',measurement_seconds=600)
    atomic(shared, dict(policy=policy,sampled_epoch=foreign['epoch'],sample_clock=foreign,report=failed))
    observer = launcher.SharedStorageObservation(policy,lambda:dict(local))
    assert observer.observe(shared) is None and observer.retry_at == 900.
    local.update(epoch=1005.,monotonic=305.)
    assert observer.observe(shared) is None and observer.retry_at == 900.
    original = launcher.SharedStorageObservation(policy,lambda:dict(foreign,monotonic=880.,epoch=9080.))
    assert original.observe(shared)['report'] == failed and original.retry_at == 1400.
    assert launcher.scan_timeout(600,failed=True) == 1230
    assert launcher.scan_timeout(1800,failed=True) == 1800


def test_sampler_parent_waits_for_detached_child_after_abrupt_worker_exit(tmp_path):
    import subprocess
    import os
    if sys.platform!='linux':pytest.skip('PBS subreaper is Linux-specific')
    marker=tmp_path/'child-finished'
    fake=tmp_path/'fake_worker.py'
    fake.write_text('import os,time\nfrom pathlib import Path\n'
                    'if os.fork(): os._exit(7)\n'
                    'time.sleep(.2)\nPath('+repr(str(marker))+').write_text("done")\nos._exit(0)\n')
    # Isolate subreaper state from pytest and all other workers.
    code=('from pathlib import Path\nimport threading\n'
          'import run_rpe_pbs_storage_worker as launcher\n'
          'stop=threading.Event()\n'
          'assert launcher.run_sampled_worker(Path('+repr(str(fake))+'),Path("unused"),[],stop)==7\n'
          'assert stop.is_set() and Path('+repr(str(marker))+').read_text()=="done"\n')
    env=dict(os.environ,PYTHONPATH=os.pathsep.join(map(str,(ROOT/'scripts',ROOT/'src'))))
    subprocess.run([sys.executable,'-B','-c',code],env=env,check=True,timeout=10)


def test_bundled_resource_receipt_export_uses_matching_validator(tmp_path, monkeypatch):
    import os
    import sqlite3
    from trottertracks import rpe_host_profiles as profiles, rpe_q3_resources as resources
    from trottertracks.rpe_q3_worker import digest
    from types import ModuleType
    # Package aliases are resolved before the fixed transport's missing symbol.
    packed_profiles=ModuleType('trottertracks._pipeline_host_profiles')
    packed_profiles.record_q3_cpu_samples=profiles.record_q3_cpu_samples
    packed_profiles.q3_cpu_measurement_key=profiles.q3_cpu_measurement_key
    packed_resources=ModuleType('trottertracks._pipeline_q3_resources')
    packed_resources.valid_q3_execution_receipt=resources.valid_q3_execution_receipt
    monkeypatch.setitem(sys.modules,packed_profiles.__name__,packed_profiles)
    monkeypatch.setitem(sys.modules,packed_resources.__name__,packed_resources)
    monkeypatch.delattr(resources,'valid_q3_execution_receipt')
    search=object.__new__(OfflineSearch);search.directory=tmp_path/'export';search.directory.mkdir()
    search.independent=True;search.revision=0;search.profile={'host_id':'pbs-test'}
    search.cpu_history=tmp_path/'cpu.sqlite3'
    profiles.initialize_q3_cpu_history(search.cpu_history)
    part=tmp_path/'part';job=part/'jobs'/'PR_DF'/'j';job.mkdir(parents=True)
    req=dict(method='PR_DF',request_id='j',route=dict(kind='hchain_scoped_q3',view_commit='b'*40),N_X=[4,8],N_Y=[5,8])
    runtime=dict(host_id='local',root='/fixed/runtime',interpreter='/fixed/python',dp_workers=2,task_cpu_count=2)
    measured=dict(runtime,q3_measurement_host_id='pbs-test')
    receipt=dict(returncode=0,signal=None,wall_seconds=2.)
    outcome=dict(request_id='j',status='MODEL_BOUND_MEETS_ADOPTED_THRESHOLD')
    sample=dict(schema='RPE_Q3_EXECUTION_RESOURCES_V1',key=profiles.q3_cpu_measurement_key(req,measured),
        memory_class_key=profiles.q3_cpu_measurement_key(req,measured,memory_class=True),job_id='j',attempt_id='a',
        host_id='local',policy_host_id='pbs-test',request_sha256=digest(req),method='PR_DF',route_kind='hchain_scoped_q3',
        dp_workers=2,task_cpu_count=2,samples=3,peak_rss_bytes=1024,wall_seconds=2.)
    sample['cpu_measurement_node'] = os.uname().nodename
    for name,value in [('REQUEST.json',req),('PROCESS_RETURN.json',receipt),('OUTCOME.json',outcome)]:atomic(job/name,value)
    transfer=part/'distributed/transfers/j/a';transfer.mkdir(parents=True)
    atomic(transfer/'Q3_EXECUTION_RESOURCES.json',sample)
    with sqlite3.connect(part/'distributed/QUEUE.sqlite3') as db:
        db.execute('CREATE TABLE jobs(job_id,attempt_id,host_id,request_sha256,state,eligibility)')
        db.execute('INSERT INTO jobs VALUES(?,?,?,?,?,?)',('j','a','local',digest(req),'ACCEPTED',
            __import__('json').dumps({'execution_profiles':{'local':runtime}})))
    assert search.export(part)==1
    timing_class = profiles.q3_cpu_measurement_key(req, measured, timing_class=True)
    assert read(search.directory/'RESULTS.json')['PR_DF/j']['q3_execution_resources']==dict(sample, timing_class=timing_class)
    with sqlite3.connect(search.cpu_history) as db:
        assert db.execute('SELECT job,cpu,seconds FROM widths').fetchall() == [('j',2,2.)]
        assert db.execute('SELECT workload,job,cpu,seconds FROM q3_performance').fetchall() == [(timing_class,'j',2,2.)]


def test_interrupted_export_hardlink_does_not_block_other_results(tmp_path, monkeypatch):
    import os
    from trottertracks import rpe_pbs_offline as offline
    search=object.__new__(OfflineSearch);search.directory=tmp_path/'export'
    search.directory.mkdir();search.independent=True;search.revision=0
    part=tmp_path/'part'
    for name in ('old','new','busy'):
        job=part/'jobs'/'PR_DF'/name;job.mkdir(parents=True)
        atomic(job/'REQUEST.json',{'request_id':name})
        atomic(job/'PROCESS_RETURN.json',{'returncode':0,'signal':None})
        atomic(job/'OUTCOME.json',{'status':'ARTIFICIAL'})
    src=part/'jobs/PR_DF/old/REQUEST.json';dst=search.directory/'jobs/PR_DF/old';dst.mkdir(parents=True)
    os.link(src,dst/'REQUEST.json.tmp')
    # A separate IO error must not prevent either other job from being published.
    publish=offline.publish_result_file
    def sometimes_busy(source,target):
        if source.parent.name=='busy':raise OSError('temporary IO unavailable')
        publish(source,target)
    monkeypatch.setattr(offline,'publish_result_file',sometimes_busy)
    assert search.export(part)==2
    assert src.samefile(dst/'REQUEST.json') and not (dst/'REQUEST.json.tmp').exists()
    assert set(read(search.directory/'RESULTS.json'))=={'PR_DF/old','PR_DF/new'}
    monkeypatch.setattr(offline,'publish_result_file',publish)
    assert search.export(part)==1 and search.export(part)==0


def test_independent_input_wait_is_not_relaunched_on_timer_alone(tmp_path, monkeypatch):
    plan = independent_fixture(tmp_path/'run')
    allocation = tmp_path/'remote'/'allocations'/'token'
    allocation.mkdir(parents=True)
    profile = {'host_id':'pbs0', 'dp_workers':2, 'pbs':{'library_threads':1,
        'independent_root':str(tmp_path/'remote'/'independent-search')}}
    resources = {'cpu_count':8, 'maximum_slots':8, 'memory_bytes':12*rpe_pbs.GIB}
    launches = []
    def launch(*args, **kwargs):
        launches.append(args)
        return SimpleNamespace(poll=lambda:0)
    search = OfflineSearch(plan, profile, allocation, resources, popen=launch)
    search.validated_entry = ROOT/'scripts/run_rpe_schedule_search.py'
    assert search.advance(disconnected=False, runnable=True, batch=8)
    held = search.part
    atomic(held/'KAPPA_STATE.json', {'stop':{'reason':'WAITING_FOR_INPUTS'}})
    search.advance(disconnected=False, runnable=False, batch=8)
    assert read(held/'BLOCK_STATUS.json')['status'] == 'WAITING_FOR_INPUTS'
    assert held.name in search.input_holds
    assert not (held/'SEARCH_TERMINATION.json').exists()
    search.parts = [p for p in search.parts if p['id'] == held.name]
    search.recheck_at = 0
    search.retry_after.clear()
    assert not search.advance(disconnected=False, runnable=True, batch=8)
    assert len(launches) == 1
    # A fresh keeper/worker opens the same durable block, not a timer retry.
    other = OfflineSearch(plan, profile, allocation, resources, popen=launch)
    other.validated_entry = search.validated_entry
    other.parts = search.parts
    assert not other.advance(disconnected=False, runnable=True, batch=8)
    assert len(launches) == 1
    atomic(other.directory/'CENTRAL_SHORTLIST.json', {'new_input':True})
    other.recheck_at = 0
    assert not other.advance(disconnected=False, runnable=True, batch=8)
    atomic(held/'KAPPA_STATE.json', {'stop':{'reason':'WAITING_FOR_INPUTS'},'new_input':True})
    other.recheck_at = 0
    assert other.advance(disconnected=False, runnable=True, batch=8)
    assert len(launches) == 2


def test_independent_hchain_resource_locator_is_runtime_only(tmp_path, monkeypatch):
    from trottertracks import rpe_pbs_offline as offline
    from trottertracks.rpe_local_audit_pilot import ALLOCATION_MEMORY_ENV
    path=tmp_path/'part';path.mkdir()
    allocation=str(tmp_path/'allocation')
    spec={'hchain':{'plan':'fixed'},'executor':{'distributed':{}}}
    monkeypatch.setattr(offline,'part_documents',lambda *args: ({},spec))
    search=object.__new__(OfflineSearch)
    search.independent=True;search.plan={'round':{'hchain':{'plan':'fixed'}}}
    search.profile={'host_id':'pbs0','pbs':{'allocation_dir':allocation},
                    'slot_policy': {'resource_limits': {'memory_bytes': 175*2**30}}}
    search.allocation_path=Path(allocation)
    search.actual_allocation=dict(select_nodes=1, job_id='fixture.pbs', memory_bytes=350*2**30)
    search.claim=None;search.environment={'PBS_JOBID':'fixture.pbs'}
    search._entry=lambda:ROOT/'scripts/run_rpe_method_optimizer.py'
    search._recover_fixed_input_failure=lambda *_:None
    search._controller_command=lambda entry:[str(entry)]
    captured=[]
    def fake_launch(command, **kwargs):
        captured.append(kwargs['env'])
        return SimpleNamespace(poll=lambda:None)
    search.popen=fake_launch
    assert search._start_part(path,{'id':'part'},1)
    assert captured[0]['RPE_HCHAIN_RESOURCE_ALLOCATION']==allocation
    assert json.loads(captured[0][ALLOCATION_MEMORY_ENV]) == dict(
        allocation_dir=allocation, job_id='fixture.pbs', memory_bytes=350*2**30,
        part_memory_bytes=175*2**30)
    assert read(path/'ROUND.json')==spec
    # Legacy fixed plans can explicitly opt in via the resumed allocation profile.
    path = tmp_path/'resumed';path.mkdir()
    search.directory=tmp_path
    search.environment={'PBS_JOBID':'another.pbs', ALLOCATION_MEMORY_ENV:captured[0][ALLOCATION_MEMORY_ENV]}
    spec['executor']['distributed']['local_worker']={'q3_cpu_policy':{'independent_auto':True}}
    assert search._start_part(path,{'id':'part'},1)
    assert ALLOCATION_MEMORY_ENV not in captured[-1]
    assert Path(captured[-1]['RPE_NODE_Q3_CPU_DB']).is_file()


def test_preparation_budget_weighting_preserves_total_and_zero_leaf_blocks():
    from trottertracks.rpe_pbs_offline import divide_budget, hchain_preparation_weights
    parts = [dict(id='short',case_ids=['a']),dict(id='long',case_ids=['b']),dict(id='none',case_ids=[])]
    plan = dict(cases=[dict(id='a', rounds=[dict(id='one')]),
                       dict(id='b', rounds=[dict(id=str(i)) for i in range(4)])], designs=[])
    weights = hchain_preparation_weights(plan, parts)
    assert hchain_preparation_weights(plan,parts,{'signal':3})['signal']=={'short':1,'long':2,'none':0}
    assert divide_budget(10, parts, weights=weights['signal']) == {'short':2,'long':8,'none':0}
    assert sum(divide_budget(7, parts, weights=weights['signal']).values()) == 7
    assert divide_budget('UNLIMITED', parts, weights=weights['signal']) == {p['id']:'UNLIMITED' for p in parts}


def test_hchain_idle_package_rotation_requires_same_revision_and_no_owners(tmp_path):
    from trottertracks.rpe_q3_store import JobStore
    search=object.__new__(OfflineSearch)
    search.independent=True; search.parts_dir=tmp_path
    search.part=tmp_path/'first';search.part.mkdir()
    search.parts=[{'id':'first'},{'id':'second'}]
    store=JobStore(search.part/'distributed/QUEUE.sqlite3')
    marker=search.part/'HCHAIN_IDLE_WAIT.json'
    atomic(marker,{'reason':'NO_RESERVED_WORK','queue_revision':store.idle_revision()})
    assert store.reserve('ARTIFICIAL','job',{'artificial':True},1,True)
    search._rotate_waiting_part()
    assert not (search.part/'STOP_REQUESTED.json').exists()
    store.cancel('ARTIFICIAL','job')
    search._rotate_waiting_part()
    assert not (search.part/'STOP_REQUESTED.json').exists()
    atomic(marker,{'reason':'NO_RESERVED_WORK','queue_revision':store.idle_revision()})
    import fcntl
    other=tmp_path/'second';other.mkdir()
    with (other/'OWNER.lock').open('a+b') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        search._rotate_waiting_part()
        assert not (search.part/'STOP_REQUESTED.json').exists()
    search._rotate_waiting_part()
    assert read(search.part/'STOP_REQUESTED.json')['reason']=='PBS_BLOCK_HANDOFF'


def test_independent_successor_wait_estimate_only_counts_eligible_ready_q3(tmp_path):
    from trottertracks.rpe_pbs_offline import queued_independent_q3_seconds
    import sqlite3,json
    with sqlite3.connect(tmp_path/'fixture.sqlite3') as db:
        db.execute('CREATE TABLE jobs(method TEXT,state TEXT,request TEXT,eligibility TEXT)')
        def add(method,state,kind,host):
            db.execute('INSERT INTO jobs VALUES(?,?,?,?)',(method,state,json.dumps(
                {'route':{'kind':kind,'view_commit':'fixed'}}),
                json.dumps({'eligible_host_ids':[host]})))
        add('FULL_PF','QUEUED','hchain_scoped_q3','local')
        add('PR_DF','QUEUED','hchain_scoped_q3','different')
        add('PR_DF','RUNNING','hchain_scoped_q3','local')
        add('PREPARATION:compile','QUEUED','preparation','local')
        policy={'q3_task_seconds':[dict(method=method,route_kind='hchain_scoped_q3',
                view_commit='fixed',hosts=['pbs-fixture'],seconds=seconds)
                for method,seconds in [('FULL_PF',100),('PR_DF',200)]]}
        assert queued_independent_q3_seconds(db,policy,'pbs-fixture')==100
        assert queued_independent_q3_seconds(db,policy,'other')==0


def test_independent_successor_uses_only_fresh_matching_worker_estimate(tmp_path):
    from unittest.mock import Mock
    import time
    manager=object.__new__(rpe_pbs.PbsManager)
    manager.offline_plan=independent_fixture(tmp_path/'run')
    manager.directory=tmp_path/'manager'
    manager.settings={'managed_afterany_successor':True}
    manager.configured={'pbs0':{}}
    manager.state={'allocations':{'token':{'status':'R','spec':{'profile':{'host_id':'pbs0'}}}}}
    manager.controls={}
    manager.executor=SimpleNamespace(_host_admission_policy=lambda:({},None),
        _host_admission=lambda *a:{'accepting':True})
    manager._offline_contact=lambda *_:None
    manager.session_control=lambda *a,**k:{}
    manager._stage_managed_successor=Mock()
    manager.save=lambda:None;manager.log=lambda *_a,**_k:None
    worker=dict(independent_active=True,job_id='1.fixture',host_id='pbs0',
                independent_waiting=dict(seconds=180,epoch=time.time(),part='fixture'))
    allocation=dict(token='token',host_id='pbs0',job_id='1.fixture',status='R',worker=worker)
    manager.allocations=[allocation]
    assert manager._independent_demand(False)
    manager._stage_managed_successor.assert_called_once_with(
        allocation,manager.state['allocations']['token'],[],waiting_seconds=180)
    manager._stage_managed_successor.reset_mock()
    worker['independent_waiting']['epoch']=time.time()-1000
    assert manager._independent_demand(False)
    manager._stage_managed_successor.assert_not_called()
    worker['independent_waiting']['epoch']=time.time()
    assert manager._independent_demand(True)
    manager._stage_managed_successor.assert_not_called()


def test_independent_successor_wait_estimate_requires_ready_preparation_inputs(tmp_path):
    import sqlite3,json
    from trottertracks.rpe_pbs_offline import queued_independent_q3_seconds
    from trottertracks.rpe_preparation_artifacts import ArtifactCache
    from trottertracks.rpe_q3_worker import atomic
    sha='a'*64
    cache=ArtifactCache(tmp_path/'distributed'/'artifacts')
    request={'method':'PREPARATION:compile','route':{'kind':'preparation'},'preparation':{
        'stage':'compile','provider':'fixture','source':{'commit':'fixed'},
        'dependencies':['parent'],'dependency_inputs':{'parent':{'output':'input'}}}}
    policy={'preparation_task_seconds':[dict(stage='compile',provider='fixture',source='fixed',seconds=200)]}
    eligibility=json.dumps({'eligible_host_ids':['local']})
    with sqlite3.connect(':memory:') as db:
        db.execute('CREATE TABLE jobs(job_id TEXT,method TEXT,state TEXT,request TEXT,eligibility TEXT)')
        db.execute('INSERT INTO jobs VALUES(?,?,?,?,?)',('child','PREPARATION:compile','QUEUED',json.dumps(request),eligibility))
        db.execute('INSERT INTO jobs VALUES(?,?,?,?,?)',('parent','PREPARATION:signal','RUNNING','{}',eligibility))
        estimate=lambda:queued_independent_q3_seconds(db,policy,'pbs-fixture',part=tmp_path)
        assert estimate()==0
        db.execute("UPDATE jobs SET state='ACCEPTED' WHERE job_id='parent'")
        outcome=tmp_path/'jobs'/'PREPARATION:signal'/'parent'/'OUTCOME.json'
        outcome.parent.mkdir(parents=True)
        atomic(outcome,{'status':'PREPARATION_COMPLETE','artifacts':{'output':sha}})
        assert estimate()==0
        cache.path(sha).parent.mkdir(parents=True)
        cache.path(sha).touch()
        assert estimate()==200


def test_opt_in_partition_lease_fails_closed_on_missing_expired_or_future_contact():
    from trottertracks.rpe_pbs_offline import partition_contact_valid
    legacy={'settings':{}}
    plan={'settings':{'partition_start_requires_contact':True,'partition_contact_seconds':20}}
    assert partition_contact_valid(legacy,None,now=100)
    assert partition_contact_valid(plan,90,now=100)
    assert not partition_contact_valid(plan,None,now=100)
    assert not partition_contact_valid(plan,80,now=100)
    assert not partition_contact_valid(plan,101,now=100)


def test_opt_in_partition_lease_blocks_new_process_but_does_not_stop_existing_one(tmp_path):
    import time
    plan=independent_fixture(tmp_path/'run')
    plan['settings'].update(partition_start_requires_contact=True,partition_contact_seconds=30)
    allocation=tmp_path/'remote'/'allocations'/'token';allocation.mkdir(parents=True)
    profile={'host_id':'pbs0','dp_workers':2,'pbs':{'library_threads':1,
        'independent_root':str(tmp_path/'remote'/'independent-search')}}
    resources={'cpu_count':8,'maximum_slots':8,'memory_bytes':12*rpe_pbs.GIB}
    launches=[]
    def launch(*args,**kwargs):
        launches.append(args);return SimpleNamespace(poll=lambda:None)
    search=OfflineSearch(plan,profile,allocation,resources,popen=launch)
    search.validated_entry=ROOT/'scripts/run_rpe_schedule_search.py'
    assert not search.advance(disconnected=False,runnable=True,batch=8,contact=None)
    assert not launches
    assert search.advance(disconnected=False,runnable=True,batch=8,contact=time.time())
    search.next_export_at=float('inf')
    assert search.advance(disconnected=True,runnable=True,batch=8,contact=None)
    assert len(launches)==1 and not (search.part/'STOP_REQUESTED.json').exists()
    search.claim.close()


def test_unstarted_partition_fence_replays_and_worker_cannot_restart_after_contact(tmp_path):
    import time,json,hashlib,fcntl
    import rpe_pbs_gateway as gateway
    from trottertracks.rpe_pbs_offline import pbs_units,local_handoff_scope,unit_members
    plan=independent_fixture(tmp_path/'central')
    plan['settings'].update(partition_start_requires_contact=True,partition_handoff=True,partition_contact_seconds=30)
    plan['round']['executor']['distributed']['local_worker']={'host_id':'local','slots':2}
    remote=tmp_path/'remote';allocation=remote/'allocations'/'token';allocation.mkdir(parents=True)
    raw=json.dumps(plan,sort_keys=True,separators=(',',':')).encode();sha=hashlib.sha256(raw).hexdigest()
    plans=remote/'offline-plans';plans.mkdir();(plans/(sha+'.json')).write_bytes(raw)
    atomic(allocation/'PROFILE.json',{'pbs':{'offline_plan':{'sha256':sha}}})
    atomic(allocation/'STATE.json',{'partition_handoff_protocol':1})
    atomic(allocation/'CONTROL.json',{'contact':100})
    ended=remote/'allocations'/'old-ended';ended.mkdir()
    atomic(ended/'PROFILE.json',{'pbs':{'offline_plan':{'sha256':sha}}})
    atomic(ended/'PILOT.json',{'token':'old-generation','managed_host':'pbs-old'})
    atomic(ended/'SESSION_END.json',{'reason':'DETACHED_BEFORE_START'})
    unit=pbs_units(plan)[0];request={'unit':unit['id'],'plan_sha256':sha}
    with pytest.raises(ValueError,match='not safely expired'):
        gateway.fence_unstarted_partition(remote,request,now=120)
    part=remote/'independent-search'/'parts'/unit['id']
    with (part/'OWNER.lock').open('a+b') as owner:
        fcntl.flock(owner,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with pytest.raises(BlockingIOError):gateway.fence_unstarted_partition(remote,request,now=200)
    receipt=gateway.fence_unstarted_partition(remote,request,now=200)
    assert gateway.fence_unstarted_partition(remote,request,now=201)==receipt
    _,spec=local_handoff_scope(plan,receipt)
    members=unit_members(plan,unit)
    assert sum(spec['max_new_q3_per_method'].values())==sum(p['q3_budget'] for p in members)
    assert not spec['science_approved'] and spec['executor']['distributed']['execution_hosts']==['local']
    profile={'host_id':'pbs0','dp_workers':2,'pbs':{'library_threads':1,'independent_root':str(remote/'independent-search')}}
    resources={'cpu_count':8,'maximum_slots':8,'memory_bytes':12*rpe_pbs.GIB}
    search=OfflineSearch(plan,profile,allocation,resources,popen=lambda *_a,**_kw:pytest.fail('fenced unit launched'))
    search.parts=[unit]
    assert not search.pending()
    assert not search.advance(disconnected=False,runnable=True,batch=8,contact=time.time())
    assert not read(remote/'independent-search'/'COVERAGE.json')['parts'][unit['id']].get('termination')


def test_local_handoff_child_keeps_the_ordinary_report_format(tmp_path):
    from trottertracks.rpe_pbs_offline import pbs_units, partition_handoff_record, local_handoff_scope
    plan=independent_fixture(tmp_path/'central')
    plan['settings'].update(partition_start_requires_contact=True,partition_handoff=True)
    plan['round']['executor']['distributed']['local_worker']={'host_id':'local','slots':2}
    plan['round']['hchain']={'pbs_nodes':2,'compressed_round_reports':True}
    for part in plan['parts']:
        part['case_ids']=[part['id']]
    unit=pbs_units(plan)[0]
    _,spec=local_handoff_scope(plan,partition_handoff_record(plan,unit))
    assert spec['hchain']['pbs_nodes']==0 and 'compressed_round_reports' not in spec['hchain']
    assert plan['round']['hchain']['compressed_round_reports'] is True


def test_local_handoff_completion_requires_accepted_local_receipt(tmp_path):
    """Artificial queue and files only; no fixed scientific child is launched."""
    import os
    from trottertracks.rpe_pbs_offline import (pbs_units, partition_handoff_record,
        local_handoff_scope, register_local_handoff_completion, local_handoff_coverage)
    from trottertracks.rpe_q3_store import JobStore
    plan=independent_fixture(tmp_path/'central')
    plan['settings'].update(partition_start_requires_contact=True,partition_handoff=True)
    plan['round']['executor']['distributed']['local_worker']={'host_id':'local','slots':2}
    unit=pbs_units(plan)[0]
    receipt=partition_handoff_record(plan,unit)
    problem,spec=local_handoff_scope(plan,receipt)
    root=tmp_path/'central'/'distributed'/'pbs'/'partition-handoffs';directory=root/unit['id'];directory.mkdir(parents=True)
    for name,value in [('HANDOFF.json',receipt),('PROBLEM.json',problem),('ROUND.json',spec)]:
        atomic(directory/name,value)
    assert not local_handoff_coverage(plan,root)[unit['id']].get('termination')
    child=directory/'child-run';child.mkdir()
    for name,value in [('PROBLEM.json',problem),('ROUND.json',dict(spec,science_approved=True)),
                       ('ROUND_RESULT.json',{'methods':{method:{} for method in spec['methods']}}),
                       ('SEARCH_TERMINATION.json',{'reason':'REQUESTED_WIDTH_RULE_EXHAUSTED'})]:
        atomic(child/name,value)
    (child/'distributed').mkdir()
    store=JobStore(child/'distributed'/'QUEUE.sqlite3')
    method=next(m for m in spec['methods'] if spec['max_new_q3_per_method'][m]>0)
    request={'request_id':'artificial-job','artificial':True}
    assert store.reserve(method,'artificial-job',request,1,True)
    row,=store.claim('local',1)
    with pytest.raises(ValueError,match='unconfirmed ownership'):
        register_local_handoff_completion(plan,directory)
    job=child/'jobs'/method/'artificial-job';job.mkdir(parents=True)
    stage=child/'distributed'/'transfers'/'artificial-job'/row['attempt_id'];stage.mkdir(parents=True)
    atomic(job/'REQUEST.json',request)
    for name,value in [('OUTCOME.json',{'request_id':'artificial-job'}),('PROCESS_RETURN.json',{'returncode':0})]:
        atomic(stage/name,value);os.link(stage/name,job/name)
    store.complete('local','artificial-job',row['attempt_id'],row['request_sha256'],{'artificial':'files'})
    parent=JobStore(tmp_path/'central'/'distributed'/'QUEUE.sqlite3')
    assert parent.reserve(method,'artificial-job',request,1,True)
    with pytest.raises(ValueError,match='another local owner'):
        register_local_handoff_completion(plan,directory)
    assert parent.cancel(method,'artificial-job')
    complete=register_local_handoff_completion(plan,directory)
    assert complete['counts']=={method:1}
    assert register_local_handoff_completion(plan,directory)==complete
    assert local_handoff_coverage(plan,root)[unit['id']]['termination']==complete['termination']
    atomic(child/'ROUND_RESULT.json',{'methods':{}})
    with pytest.raises(ValueError,match='report changed'):
        local_handoff_coverage(plan,root)


def test_batch_weight_keeps_small_nonempty_partition_when_budget_suffices():
    from trottertracks.rpe_pbs_offline import divide_budget
    parts=[{'id':'small'},{'id':'large'},{'id':'empty'}]
    assert divide_budget(3,parts,weights={'small':1,'large':2,'empty':0},minimum_positive=True)=={'small':1,'large':2,'empty':0}


def test_partition_contact_v2_uses_receiver_monotonic_not_central_wall_time():
    from trottertracks.rpe_pbs_offline import partition_contact_valid
    plan={'settings':{'partition_start_requires_contact':True,'partition_contact_protocol':2,'partition_contact_seconds':20}}
    assert not partition_contact_valid(plan,99999999,now=100)
    assert partition_contact_valid(plan,{'observed_monotonic':90},now=100)
    assert not partition_contact_valid(plan,{'observed_monotonic':79},now=100)


def test_explicit_handoff_entry_materializes_scope_without_starting_science(tmp_path):
    from prepare_rpe_partition_handoff import operation
    from trottertracks.rpe_pbs_offline import pbs_units,partition_handoff_record
    run=tmp_path/'run';plan=independent_fixture(run)
    plan['settings'].update(partition_start_requires_contact=True,partition_handoff=True)
    plan['round']['executor']['distributed']['local_worker']={'host_id':'local','slots':2}
    atomic(run/'PBS_PARTITION_PLAN.json',plan)
    directory=run/'distributed'/'pbs';directory.mkdir(parents=True)
    atomic(directory/'SETTINGS.json',{'remote_root':'fixture'})
    unit=pbs_units(plan)[0];received=partition_handoff_record(plan,unit)
    class GatewayFixture:
        def __init__(self,settings):self.settings=settings
        def call(self,payload):
            if payload['action']=='managed_capabilities':return {'partition_handoff_protocol':1}
            assert payload['action']=='fence_unstarted_partition'
            return received
        def close(self):pass
    assert operation(run,unit['id'],'prepare',gateway_factory=GatewayFixture)==received
    child=directory/'partition-handoffs'/unit['id']
    assert not read(child/'ROUND.json')['science_approved']
    assert not (child/'child-run').exists()


def test_exact_preparation_weights_count_phase_split(tmp_path):
    from trottertracks.rpe_pbs_offline import exact_hchain_preparation_weights
    cells=[dict(id=str(i),method='FULL_PF',formula='4th(m5_best)',q=1,prefix=2,R_outer=1) for i in range(7)]
    plan=dict(owner='fixture',scope=dict(system='H8',price_paths=1),cases=[dict(id='case',rounds=cells)],designs=[])
    provider=SimpleNamespace(select_cases=lambda p,c:dict(p,cases=c))
    worker=SimpleNamespace(h8_preparation_priority=lambda *args:lambda job:(0,1))
    weights=exact_hchain_preparation_weights(plan,[dict(id='part',case_ids=['case'])],
        {'batch_sizes':{'signal':50}},{'signal':3},tmp_path,provider,worker)
    assert weights['signal']=={'part':2}


def test_delta_export_only_new_rows_for_each_allocation_cursor(tmp_path, monkeypatch):
    import importlib.util
    from trottertracks.rpe_pbs_offline import export_count
    spec=importlib.util.spec_from_file_location('delta_gateway', ROOT/'scripts/rpe_pbs_gateway.py')
    gateway=importlib.util.module_from_spec(spec);spec.loader.exec_module(gateway)
    search=object.__new__(OfflineSearch);search.directory=tmp_path/'export';search.directory.mkdir()
    search.independent=True;search.revision=0
    search.plan={'round':{'executor':{'distributed':{'offline_export_delta':True}}}}
    part=tmp_path/'part'
    def add(name):
        job=part/'jobs'/'PR_DF'/name;job.mkdir(parents=True)
        atomic(job/'REQUEST.json',{'request_id':name})
        atomic(job/'PROCESS_RETURN.json',{'returncode':0,'signal':None})
        atomic(job/'OUTCOME.json',{'status':'ARTIFICIAL'})
    add('first')
    assert search.export(part)==1
    initial,cursor=gateway.offline_index(search.directory,after=0)
    assert set(initial)=={'PR_DF/first'} and cursor==1
    assert gateway.offline_index(search.directory,after=cursor)==({},cursor)
    add('second')
    assert search.export(part)==1 and search.export(part)==0
    from contextlib import closing
    from trottertracks.rpe_pbs_offline import open_delta_export
    # A new job can become ready without its method directory changing.
    late = part/'jobs/PR_DF/late'
    late.mkdir()
    assert search.export(part) == 0
    original_iterdir = Path.iterdir
    with closing(open_delta_export(search.directory)) as db:
        queries = []
        db.set_trace_callback(queries.append)
        with monkeypatch.context() as scoped:
            scoped.setattr(Path, 'iterdir', lambda path: original_iterdir(path)
                           if path != late.parent else pytest.fail('rescanned completed jobs'))
            assert search._export_records(part, db) == 0
        assert not any('WHERE key=' in query for query in queries)
    delta,high=gateway.offline_index(search.directory,after=cursor)
    assert set(delta)=={'PR_DF/second'} and high==2
    assert gateway.offline_index(search.directory,key='PR_DF/first')[0]==initial['PR_DF/first']
    assert export_count(search.directory)==2 and search.shared_revision()==2
    assert not (search.directory/'RESULTS.json').exists()
    assert set(gateway.offline_index(search.directory)[0])=={'PR_DF/first','PR_DF/second'}
    with pytest.raises(ValueError,match='cursor'):
        gateway.offline_index(search.directory,after=3)
    atomic(late/'REQUEST.json', {'request_id':'late'})
    atomic(late/'PROCESS_RETURN.json', {'returncode':0,'signal':None})
    atomic(late/'OUTCOME.json', {'status':'ARTIFICIAL'})
    assert search.export(part) == 1



def test_delta_export_hchain_q3_includes_and_recovers_only_referenced_cas(tmp_path):
    import hashlib
    from trottertracks.rpe_preparation_artifacts import ArtifactCache, reference_hchain_q3
    remote=tmp_path/'remote';allocation=remote/'allocations'/'token';allocation.mkdir(parents=True)
    search=object.__new__(OfflineSearch);search.directory=allocation/'offline-search';search.directory.mkdir()
    search.independent=True;search.revision=0
    search.plan={'round':{'executor':{'distributed':{'offline_export_delta':True}}}}
    part=search.directory/'parts'/'block'
    cache=ArtifactCache(part/'distributed'/'artifacts')
    bundle={}
    for name in ('configuration','signal_packet','registered_prices'):
        raw='{"synthetic":"'+name+'"}'
        bundle[name]={'json':raw,'sha256':hashlib.sha256(raw.encode()).hexdigest()}
    request=reference_hchain_q3({'request_id':'j','method':'PR_DF','configuration_id':'cid',
        'route':{'kind':'hchain_scoped_q3','configurations':{'cid':bundle}}},cache)
    job=part/'jobs'/'PR_DF'/'j';job.mkdir(parents=True)
    atomic(job/'REQUEST.json',request)
    atomic(job/'PROCESS_RETURN.json',{'returncode':0,'signal':None})
    atomic(job/'OUTCOME.json',{'status':'ARTIFICIAL'})
    sha=bundle['configuration']['sha256']
    original=cache.path(sha).read_bytes()
    cache.path(sha).unlink()
    assert search.export(part)==0
    assert search._delta_export_pending[part.name]==1
    import base64
    cache.put({sha:base64.b64encode(original).decode('ascii')})
    assert search.export(part)==1
    assert not search._delta_export_pending[part.name]
    spec=importlib.util.spec_from_file_location('cas_gateway',ROOT/'scripts/rpe_pbs_gateway.py')
    gateway=importlib.util.module_from_spec(spec);spec.loader.exec_module(gateway)
    item=gateway.offline_index(search.directory)[0]['PR_DF/j']
    assert set(item['input_artifacts'])=={x['sha256'] for x in bundle.values()}
    calls=[]
    def call(value):
        calls.append(value)
        return gateway.handle(remote,value)
    manager=object.__new__(rpe_pbs.PbsManager)
    central=ArtifactCache(tmp_path/'central')
    manager.executor=SimpleNamespace(artifact_cache=central)
    staging=tmp_path/'staging';staging.mkdir()
    connection=SimpleNamespace(call=call)
    manager._import_offline_q3_inputs(connection,'token',item,request,staging,'PR_DF','j')
    first=len(calls)
    assert first==3 and not central.missing(item['input_artifacts'])
    manager._import_offline_q3_inputs(connection,'token',item,request,staging,'PR_DF','j')
    assert len(calls)==first
    with pytest.raises(ValueError,match='manifest differs'):
        manager._import_offline_q3_inputs(connection,'token',{},request,staging,'PR_DF','j')


def test_positive_preparation_budget_cannot_silently_starve_partition():
    from trottertracks.rpe_pbs_offline import divide_budget
    with pytest.raises(ValueError,match='cannot cover'):
        divide_budget(1,[{'id':'a'},{'id':'b'}],weights={'a':1,'b':1},minimum_positive=True)


def test_explicit_delta_export_rejects_old_gateway_coverage(tmp_path):
    from trottertracks.rpe_pbs import PbsManager
    from types import SimpleNamespace
    plan={'round':{'executor':{'distributed':{'offline_export_delta':True}}}}
    manager=SimpleNamespace(directory=tmp_path,offline_plan=plan)
    gateway=SimpleNamespace(call=lambda request:{'jobs':{},'coverage':{'part':'terminal'}})
    with pytest.raises(ValueError,match='requires a gateway cursor'):
        PbsManager._offline_progress(manager,gateway,'token')
    gateway.call=lambda request:{'jobs':{},'coverage':{},'cursor':0}
    assert PbsManager._offline_progress(manager,gateway,'token')[0]['cursor']==0


def test_legacy_delta_export_hot_journal_recovers_on_read(tmp_path):
    import sqlite3,subprocess,sys,importlib.util
    from trottertracks.rpe_pbs_offline import export_count,open_delta_export
    spec=importlib.util.spec_from_file_location('delta_gateway_hot',ROOT/'scripts/rpe_pbs_gateway.py')
    gateway=importlib.util.module_from_spec(spec);spec.loader.exec_module(gateway)
    db=open_delta_export(tmp_path)
    with db:
        db.executemany('INSERT INTO results(key,record) VALUES (?,?)',[(str(i),'"'+'x'*4096+'"') for i in range(100)])
    db.close()
    index=tmp_path/'RESULTS.sqlite3';journal=tmp_path/'RESULTS.sqlite3-journal'
    for reader in (lambda:export_count(tmp_path),lambda:gateway.offline_index(tmp_path)[1]):
        subprocess.run([sys.executable,'-c',"import sqlite3,os,sys; db=sqlite3.connect(sys.argv[1]); db.execute('PRAGMA cache_size=5'); db.execute('BEGIN IMMEDIATE'); db.execute(\"UPDATE results SET record='broken'\"); os._exit(0)",str(index)],check=True)
        assert journal.exists() and journal.stat().st_size>512
        assert reader()==100
        with sqlite3.connect(index) as saved:
            assert saved.execute('SELECT count(*) FROM results WHERE record LIKE ?',('"x%',)).fetchone()[0]==100


@pytest.mark.parametrize('deadline', [200., None])
def test_child_horizon_and_repeated_crash_through_normal_launch(tmp_path, monkeypatch, deadline):
    import json
    import time
    from trottertracks.rpe_optimizer_concurrent import DistributedExecutor
    plan = independent_fixture(tmp_path/'run')
    policy = dict(task_seconds={'q3':60,'compile':180}, drain_seconds=15)
    plan['round']['executor']['distributed']['pbs']=policy
    root = tmp_path/'independent'
    directory = tmp_path/'allocation'
    directory.mkdir()
    profile = dict(host_id='pbs1',dp_workers=1,pbs={'library_threads':1,'independent_root':str(root)})
    launches=[]
    def launch(command, **kwargs):
        launches.append(kwargs['env'])
        return SimpleNamespace(poll=lambda:1)
    search=OfflineSearch(plan,profile,directory,dict(cpu_count=4,maximum_slots=4,memory_bytes=8*rpe_pbs.GIB),popen=launch)
    search.validated_entry=ROOT/'scripts/run_rpe_schedule_search.py'
    now=[100.]
    monkeypatch.setattr(time,'monotonic',lambda:now[0])
    search.allocation_deadline=deadline
    search.parts = search.parts[:1]
    args = dict(disconnected=False,runnable=True,batch=4)
    assert search.advance(**args)
    assert launches[-1]['RPE_PBS_INDEPENDENT_PREPARATION'] == '1'
    ex=object.__new__(DistributedExecutor)
    ex.local_pbs_horizon=json.loads(launches[-1]['RPE_PBS_LOCAL_HORIZON'])
    assert ex.local_pbs_horizon['deadline'] == deadline
    assert ex._fits_host_walltime('local', {'route':{'kind':'test'}})
    assert ex._fits_host_walltime('local', {'preparation':{'stage':'compile'}}) == (deadline is None)
    part=search.part
    for _ in range(6):
        now[0]+=35
        search.advance(**args)
    assert len(launches)==2
    assert ex._fits_host_walltime('local', {'route':{'kind':'test'}}) == (deadline is None)
    saved=read(part/'BLOCK_STATUS.json')
    assert saved['status']=='WAITING_FOR_CHILD_INPUT' and saved['returncode']==1 and saved['child_failures']==2
    atomic(part/'KAPPA_STATE.json',dict(revision='new artificial input'))
    now[0]+=35
    assert search.advance(**args)

def test_partial_scope_and_compact_child_diagnostics_survive_parent_merge(tmp_path):
    from run_rpe_hchain_round import finish_block, finish_parent_partition
    from trottertracks.rpe_pbs_offline import compact_block_report, fixed_case_selection, merge_partition_reports
    method = 'PR_DF'
    physical = {'cases':[dict(id=i,method=method) for i in ('a','b','excluded')]}
    spec = {'methods':[method],'hchain':{'case_ids':['a','b'],
            'case_exclusions':{'excluded':{'reason':'PREDECESSOR_HOLD','owner_run':'old'}}}}
    selection = fixed_case_selection(physical,spec)
    plan = dict(round=spec,parts=[dict(id=i,method=method) for i in ('a','b')],fixed_case_selection=selection)
    reports, coverage = {}, {}
    for cid in ('a','b'):
        method_result = dict(stop_reason='SCALED_SHOT_GRID_COMPLETE',hchain_search_stop='INPUT_WAIT',
            by_configuration=[dict(configuration_id=cid,adaptive_shots={'wait':False})],
            scaled_shots={'closure_validation_candidates': [dict(configuration_id=cid, M=12,
                signal_source=cid+'/signal.json', allocation={'cost': None if cid == 'a' else 10},
                status='STRICT_CLOSURE_VALIDATION_REQUIRED')]})
        child = tmp_path/cid
        child.mkdir()
        finish_block(child,{method:method_result},[method],selection=dict(selection,assigned_count=1))
        termination = read(child/'SEARCH_TERMINATION.json')
        assert termination['reason']=='COMPLETE_WITHIN_SELECTED_CASES'
        coverage[cid] = dict(termination=termination)
        reports[cid] = compact_block_report(dict(methods={method:method_result},
            adaptive_kappa_frontier=[{'case':cid}],adaptive_case_ids=[cid],
            adaptive_kappa_aliases={cid+'-alias':cid},adaptive_price_calibration=[{'case':cid}],
            matched_pr_price={cid:[{'status':'HOLD','path':cid+'/price.json'}]},
            held_tasks={cid:{'reason':'fixture'}}))
    manager = SimpleNamespace(independent_coverage=lambda:coverage)
    finish_parent_partition(tmp_path,manager,plan,selection=selection)
    terminated = read(tmp_path/'SEARCH_TERMINATION.json')
    assert not terminated['scientific_scope_complete']
    assert terminated['fixed_case_selection']['excluded']['excluded']['owner_run']=='old'
    merged = merge_partition_reports(plan,None,reports,coverage)
    assert merged['adaptive_case_ids']==['a','b']
    assert set(merged['held_tasks'])=={'a','b'}
    assert merged['adaptive_kappa_aliases']=={'a-alias':'a','b-alias':'b'}
    assert [r['partition_owner'] for r in merged['adaptive_kappa_frontier']]==['a','b']
    assert len(merged['adaptive_price_calibration'])==2
    assert merged['matched_pr_price'] == {cid:[dict(status='HOLD',path=cid+'/price.json',partition_owner=cid)]
                                         for cid in ('a','b')}
    confirmations = merged['methods'][method]['scaled_shots']['closure_validation_candidates']
    assert [(row['configuration_id'],row['partition_owner'],row['signal_source']) for row in confirmations] == [
        (cid,cid,cid+'/signal.json') for cid in ('b','a')]
    assert all(r['adaptive_shots']=={'wait':False} for r in merged['methods'][method]['by_configuration'])
    assert merged['methods'][method]['partition_hchain_search_stops']==['INPUT_WAIT','INPUT_WAIT']


def test_partition_method_stop_is_order_independent_and_waits_for_missing_reports():
    from trottertracks.rpe_pbs_offline import merge_partition_reports
    method = 'PR_DF'
    spec = {'methods': [method], 'hchain': {'fixture': True}}
    stops = {'a': 'SCALED_SHOT_GRID_COMPLETE', 'b': 'Q3_BUDGET_EXHAUSTED'}
    reports = {key: {'methods': {method: {'stop_reason': reason}}} for key, reason in stops.items()}
    coverage = {k: {'termination': {'reason': reason}} for k, reason in
                [('a', 'HCHAIN_SCOPE_COMPLETE'), ('b', 'Q3_BUDGET_EXHAUSTED')]}
    for order in ('ab', 'ba'):
        plan = dict(round=spec, parts=[dict(id=k, method=method) for k in order])
        def merged(remote):
            return merge_partition_reports(plan, None, remote, coverage)['methods'][method]
        result = merged(reports)
        assert result['stop_reason'] == 'Q3_BUDGET_EXHAUSTED'
        assert set(result['partition_stop_reasons']) == set(stops.values())
        assert merged({'a': reports['a']})['stop_reason'] == 'PBS_BLOCKS_PENDING'


def test_saved_partition_reports_refresh_after_format_upgrade(tmp_path, monkeypatch):
    from trottertracks import rpe_pbs_offline as offline, rpe_search_view

    monkeypatch.setattr(rpe_search_view,'publish_search_view',lambda *args:None)
    method = 'PR_DF'
    parts = [dict(id=key,method=method,owner='pbs') for key in ('a','b')]
    plan = dict(schema='RPE_PBS_OFFLINE_PLAN_V2',round={'methods':[method],'hchain':{'fixture':True}},parts=parts)
    search = OfflineSearch.__new__(OfflineSearch)
    search.plan, search.parts, search.independent = plan, parts, True
    search.directory = tmp_path/'worker'
    search.parts_dir = search.directory/'parts'
    search.process, search.revision, search._refresh_saved_reports = None, 0, True
    worker = SimpleNamespace(directory=search.directory,offline_search=search)
    run = tmp_path/'run'
    run.mkdir()
    atomic(run/'PBS_PARTITION_PLAN.json',plan)
    history = run/'distributed/pbs/offline-history'
    coverage_file = history/'coverage/worker.json'
    coverage_file.parent.mkdir(parents=True)

    coverage = {}
    original_stats = {}
    for unit in parts:
        key = unit['id']
        part = search.parts_dir/key
        part.mkdir(parents=True)
        termination = {'reason':'HCHAIN_SCOPE_COMPLETE'}
        atomic(part/'SEARCH_TERMINATION.json',termination)
        atomic(part/'ROUND_RESULT.json',dict(methods={method:dict(stop_reason='EXPLORATORY_GRID_COMPLETE',
            scaled_shots={'closure_validation_candidates':[dict(configuration_id=key,M=12,allocation={'cost':10})]})},
            matched_pr_price={key:[dict(status='HOLD')]}))
        source = part/'ROUND_RESULT.json'
        original_stats[key] = source.stat().st_mtime_ns,source.read_bytes()
        target = search.directory/'reports'/key/'ROUND_RESULT.json'
        target.parent.mkdir(parents=True)
        compact = offline.compact_block_report(read(source))
        compact.pop('matched_pr_price')
        atomic(target,compact)
        os.utime(target,ns=(source.stat().st_atime_ns,source.stat().st_mtime_ns))
        coverage[key] = dict(counts={method:{'ACCEPTED':1}},termination=termination,export_owner_reconciled=True,
                             reports={target.name:target.stat().st_size},report_revision=source.stat().st_mtime_ns)
        incoming = history/'reports'/key/target.name
        incoming.parent.mkdir(parents=True)
        atomic(incoming,compact)

    atomic(search.directory/'COVERAGE.json',dict(parts=coverage,changes=1))
    atomic(coverage_file,dict(parts=coverage))
    offline.publish_partition_view(run)
    result_path = run/'ROUND_RESULT.json'
    stale = read(result_path)
    rows = stale['methods'][method]['scaled_shots']['closure_validation_candidates']
    del rows[1:]
    atomic(result_path,stale)
    status_file = run/'PBS_PARTITION_STATUS.json'
    status = read(status_file)
    status['publication_revision'] = [item for item in status['publication_revision']
                                      if item[0]!='partition_report_format']
    atomic(status_file,status)

    offline.publish_partition_view(run)
    result = read(result_path)
    assert [row['configuration_id'] for row in result['methods'][method]['scaled_shots']['closure_validation_candidates']]==['a','b']
    assert not offline.advance_independent(worker,{})
    current = read(search.directory/'COVERAGE.json')
    assert current['changes']==2
    for key, row in current['parts'].items():
        assert row['report_revision']>coverage[key]['report_revision']
        assert row['block_report_format']==offline.BLOCK_REPORT_FORMAT
        assert row['termination']==coverage[key]['termination'] and row['counts']==coverage[key]['counts']
        source = search.parts_dir/key/'ROUND_RESULT.json'
        assert (source.stat().st_mtime_ns,source.read_bytes())==original_stats[key]
        report = read(search.directory/'reports'/key/'ROUND_RESULT.json')
        assert report['matched_pr_price']=={key:[dict(status='HOLD')]}
        atomic(history/'reports'/key/'ROUND_RESULT.json',report)
    atomic(coverage_file,dict(parts=current['parts']))
    offline.publish_partition_view(run)
    assert set(read(result_path)['matched_pr_price'])=={'a','b'}
    result_mtime = result_path.stat().st_mtime_ns
    assert not offline.advance_independent(worker,{})
    offline.publish_partition_view(run)
    assert read(search.directory/'COVERAGE.json')==current and result_path.stat().st_mtime_ns==result_mtime


def test_common_pbs_controller_reads_new_release_git_inputs_with_stale_keeper_alternates(tmp_path, monkeypatch):
    import run_rpe_pbs_controller as launcher
    from trottertracks import rpe_controller_context

    def git(root, *args, **options):
        return subprocess.check_output(['git', '-C', str(root), *args], **options).strip()

    release, previous, fixed = [tmp_path/name for name in ('new-release', 'old-release', 'fixed')]
    for root in (release, previous, fixed):
        root.mkdir()
        git(root, 'init', '--quiet')
    git(release, '-c', 'user.name=fixture', '-c', 'user.email=fixture@example.invalid',
        'commit', '--allow-empty', '--quiet', '-m', 'fixture')
    source = git(release, 'rev-parse', 'HEAD').decode()
    blob = git(release, 'hash-object', '-w', '--stdin', input=b'fixed input from this release')
    old_blob = git(previous, 'hash-object', '-w', '--stdin', input=b'alt from the old keeper')
    monkeypatch.setenv('GIT_ALTERNATE_OBJECT_DIRECTORIES', str(previous/'.git/objects'))
    monkeypatch.setenv('RPE_PBS_INDEPENDENT_PREPARATION', '1')
    monkeypatch.setenv('RPE_PBS_Q3_ALLOCATION_DIR', '/fixture/allocation')
    monkeypatch.setenv('PBS_JOBID', 'artificial.pbs')
    monkeypatch.setattr(launcher, 'ROOT', release)
    monkeypatch.setattr(sys, 'argv', ['controller', str(fixed), source, 'run_rpe_method_optimizer.py'])
    monkeypatch.setattr(sys, 'path', sys.path[:])
    monkeypatch.setattr(rpe_controller_context, 'bind', lambda root, revision: None)

    def check_entry(*args, **kwargs):
        assert git(fixed, 'cat-file', 'blob', blob.decode()) == b'fixed input from this release'
        assert git(fixed, 'cat-file', 'blob', old_blob.decode()) == b'alt from the old keeper'

    monkeypatch.setattr(launcher.runpy, 'run_path', check_entry)
    launcher.main()


def test_common_controller_imports_whole_release_with_separate_fixed_root(tmp_path):
    """Both normal optimizer entries import from one release and retain evidence root."""
    from trottertracks import rpe_pbs_offline as offline
    import pytest
    fixed = tmp_path/'old-evidence'
    (fixed/'scripts').mkdir(parents=True)
    for name in ('run_rpe_schedule_search.py','run_rpe_method_optimizer.py','run_rpe_kappa_neighbourhood.py'):
        (fixed/'scripts'/name).write_text('raise RuntimeError("OLD CONTROLLER IMPORTED")\n')
    revision = subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    plan = independent_fixture(tmp_path/'run')
    plan['settings']['code_root'] = str(fixed)
    profile = dict(host_id='pbs0',slots=4,dp_workers=2,root='/fixed-provider',slot_policy={},pbs={
        'worker_root':str(ROOT), 'worker_source':revision,
        'offline_controller_overlay':dict(base_source='old',modules={'old':{}},worker_script='/old/worker')})
    original = deepcopy(profile)
    offline.select_common_controller(profile)
    assert not profile['pbs'].get('offline_controller_overlay')
    search = object.__new__(offline.OfflineSearch)
    search.plan,search.profile=plan,profile
    for entry in sorted((fixed/'scripts').glob('run_rpe_*')):
        if entry.name == 'run_rpe_kappa_neighbourhood.py':
            continue
        command = search._controller_command(entry)
        assert command[2] == str(ROOT/'scripts/run_rpe_pbs_controller.py')
        check = json.loads(subprocess.check_output(command+['--check-imports'],text=True))
        assert check['status']=='PASS' and check['source']==revision and check['fixed_root']==str(fixed)
        assert 'trottertracks.rpe_q3_recovery' in check['imports']
    assert original['pbs']['offline_controller_overlay']['worker_script']=='/old/worker'
    adapter = {'adapter_root':'/fixed-adapter','adapter_manifest':{'commit':'fixed'}}
    profile['pbs']['offline_controller_overlay']=dict(base_source=plan['settings']['source'],
        modules={'old':{}}, q3_adapter=adapter)
    offline.select_common_controller(profile)
    assert profile['pbs']['offline_controller_overlay']==dict(base_source=plan['settings']['source'],q3_adapter=adapter)
    profile['pbs']['offline_controller_overlay']={'modules':{'old':{}}}
    with pytest.raises(ValueError,match='partial controller'):
        search._controller_command(fixed/'scripts/run_rpe_schedule_search.py')


def test_common_controller_handoff_changes_only_operational_settings(tmp_path):
    from trottertracks import rpe_pbs_offline as offline
    plan=independent_fixture(tmp_path/'run')
    unit=offline.pbs_units(plan)[0]
    path=tmp_path/'part';path.mkdir()
    profile = dict(host_id='pbs0',slots=4,dp_workers=2,root='/fixed-provider',slot_policy={},pbs={
        'worker_root':str(ROOT), 'worker_source':'a'*40})
    problem,before=offline.part_documents(plan,unit,profile,path)
    atomic(path/'ROUND.json',before);atomic(path/'PROBLEM.json',problem)
    preserved = {'notice':'existing checkpoint'}
    atomic(path/'KAPPA_STATE.json',preserved)
    atomic(path/'STOP_REQUESTED.json',{'reason':'PBS_BLOCK_HANDOFF'})
    # Emulate a fixed plan whose provider and historical native worker are old.
    old_worker='/old/scripts/run_rpe_q3_worker.py'
    before['executor']['distributed']['worker_script']=old_worker
    atomic(path/'ROUND.json',before)
    offline.select_common_controller(profile)
    after_problem,after=offline.part_documents(plan,unit,profile,path)
    expected=deepcopy(before)
    expected['executor']['distributed']['worker_script']=str(ROOT/'scripts/run_rpe_q3_worker.py')
    expected['executor']['distributed'].update(preparation_time_priority=True, live_readiness_max_workers=8)
    for profile_ in (expected['executor']['distributed']['local_worker'],
                     expected['executor']['distributed']['preparation_profiles']['local']):
        profile_['parallel_hchain_readiness']=True
        profile_['prefetch_before_poll']=True
    assert expected==after and problem==after_problem
    search=object.__new__(offline.OfflineSearch)
    search.plan=plan;search.profile=profile;search.independent=True;search.claim=None;search.slots=4
    search._entry=lambda:tmp_path/'old/scripts/run_rpe_schedule_search.py'
    search._recover_fixed_input_failure=lambda *_:None
    search.environment={};commands=[]
    search.popen=lambda cmd,**kw:(commands.append(cmd) or SimpleNamespace())
    assert search._start_part(path,unit,4)
    assert read(path/'ROUND.json')==after and read(path/'PROBLEM.json')==problem
    assert read(path/'KAPPA_STATE.json')==preserved
    assert read(next((path/'technical-stop-history').glob('ROUND.before-transport-*.json')))==before
    assert commands[0][2]==str(ROOT/'scripts/run_rpe_pbs_controller.py')


@pytest.mark.parametrize('shared_stop', [False, True])
@pytest.mark.parametrize('handoff_end', ['running', 'finished', 'user_stop'])
def test_live_controller_rollover_reuses_package_lock_and_waits_only_for_poller(tmp_path, shared_stop, handoff_end):
    import fcntl
    from trottertracks import rpe_pbs_offline as offline

    run = tmp_path/'run'
    plan = independent_fixture(run)
    if shared_stop:
        plan['settings']['file_assignment_shared_stop'] = True
    allocation = tmp_path/'allocations'/'old-session'
    profile = dict(host_id='pbs0', dp_workers=2, root='/fixed-provider', slot_policy={}, pbs=dict(
        worker_root='/old-release', worker_source='a'*40, offline_common_controller=True,
        independent_root=str(run/'independent-search'), allocation_dir=str(allocation)))
    resources = dict(cpu_count=8, maximum_slots=8, memory_bytes=12*rpe_pbs.GIB)
    calls = []
    old = SimpleNamespace(pid=17, code=None, poll=lambda: old.code)
    successor = SimpleNamespace(pid=42, code=None, poll=lambda: successor.code)

    def launch(command, **kwargs):
        calls.append((command, kwargs))
        if len(calls) == 2:
            raise OSError('fixture transient launch failure')
        return old if len(calls) == 1 else successor

    search = OfflineSearch(plan, profile, allocation, resources, popen=launch)
    search.validated_entry = ROOT/'scripts/run_rpe_schedule_search.py'
    assert search.advance(disconnected=False, runnable=True, batch=4)
    part, claim = search.part, search.claim
    update = dict(worker_source='b'*40, worker_root='/new-release', keep_running_attempts=True)
    options = dict(disconnected=False, runnable=True, batch=4, controller_release=update)
    assert search.advance(**options) and search.process is old
    assert len(calls) == 1
    marker = read(part/'STOP_REQUESTED.json')
    assert marker['controller_rollover']['allocation'] == str(allocation)
    assert read(allocation/'CONTROLLER_ROLLOVER.json')['status'] == 'DRAINING'

    spool = part/'worker'
    spool.mkdir(exist_ok=True)
    receipt = spool/'live-artificial-attempt.json'
    atomic(receipt, dict(state='RUNNING', attempt_id='same-attempt', source='fixed'))
    old.code = 0
    with (spool/'WORKER.lock').open('a+b') as poller:
        fcntl.flock(poller, fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert search.advance(**options) and len(calls) == 1
    if handoff_end == 'user_stop':
        if shared_stop:
            atomic(search.directory/'STOP_REQUESTED.json', dict(reason='USER_REQUESTED_STOP'))
        else:
            atomic(allocation/'CONTROL.json', dict(stop=True))
        search._start_rollover_part(update, batch=4)
        assert len(calls) == 1
        assert read(part/'STOP_REQUESTED.json') == marker
        claim.close()
        return
    if handoff_end == 'finished':
        atomic(part/'SEARCH_TERMINATION.json', dict(reason='ARTIFICIAL_COMPLETE'))
        assert search.advance(**options) and len(calls) == 1
        state = read(allocation/'CONTROLLER_ROLLOVER.json')
        assert (state['status'], state['reason']) == ('HOLD', 'FINISHED_PACKAGE_HAS_OWNERS')
        assert search.claim is claim and not claim.closed
        claim.close()
        return
    with pytest.raises(OSError, match='transient launch'):
        search.advance(**options)
    assert read(part/'STOP_REQUESTED.json') == marker
    assert search.advance(**options) and search.process is successor
    assert search.part == part and search.claim is claim and not claim.closed
    assert '/new-release/scripts/run_rpe_pbs_controller.py' in calls[-1][0]
    assert calls[-1][1]['env']['RPE_PBS_CONTROLLER_ROLLOVER_PART'] == str(part)
    assert read(receipt)['attempt_id'] == 'same-attempt'
    assert not (part/'STOP_REQUESTED.json').exists()
    assert not (allocation/'SESSION_END.json').exists()
    (part/'distributed').mkdir(exist_ok=True)
    atomic(part/'distributed'/'ENDPOINT.json', dict(pid=successor.pid))
    atomic(part/'distributed'/'LOCAL_DAEMON.json',
           dict(worker_script='/new-release/scripts/run_rpe_q3_worker.py'))
    assert search.advance(**options)
    assert read(allocation/'CONTROLLER_ROLLOVER.json')['status'] == 'STARTING'
    atomic(part/'distributed'/'ENDPOINT.json', dict(pid=successor.pid, local_poll_ready=True))
    assert search.advance(**options)
    state = read(allocation/'CONTROLLER_ROLLOVER.json')
    assert (state['status'], state['source']) == ('ACTIVE', update['worker_source'])
    assert read(receipt)['state'] == 'RUNNING'
    successor.code = 1
    assert search.advance(**options) and len(calls) == 3
    state = read(allocation/'CONTROLLER_ROLLOVER.json')
    assert (state['status'], state['reason']) == ('HOLD', 'CONTROLLER_EXITED_WITH_OWNERS')
    assert search.claim is claim and not claim.closed
    claim.close()


@pytest.mark.parametrize('scenario', ['recorded_owner', 'legacy_owner', 'live_job', 'owned_attempt', 'operator_stop'])
def test_resume_asks_only_ended_foreign_poller_to_release_its_lock(tmp_path, monkeypatch, scenario):
    import fcntl
    from trottertracks.rpe_q3_store import JobStore

    run = tmp_path/'run'
    allocation = run/'allocations'/'current-session'
    prior = run/'allocations'/'prior-session'
    prior.mkdir(parents=True)
    profile = dict(host_id='pbs0', dp_workers=2, root='/fixed-provider', slot_policy={}, pbs=dict(
        worker_root='/current-release', worker_source='a'*40, offline_common_controller=True,
        independent_root=str(run/'independent-search'), allocation_dir=str(allocation)))
    resources = dict(cpu_count=8, maximum_slots=8, memory_bytes=12*rpe_pbs.GIB)
    job, physical, clock = '101.pbs', 'a'*32, 'previous-node:boot'
    atomic(prior/'SESSION_START.json', dict(job_id=job))
    atomic(prior/'STATE.json', dict(clock_id=clock))
    atomic(prior/'PILOT.json', dict(token=physical))
    atomic(prior/'CONTROLLER_ROLLOVER.json', dict(protocol=1))
    atomic(prior/'ALLOCATION_END.json', dict(token=prior.name, physical_token=physical, job_id=job,
           job_state='R' if scenario == 'live_job' else 'F', job_name='RPE'+physical[:12]))
    monkeypatch.setenv('PBS_JOBID', '102.pbs')
    current = SimpleNamespace(pid=42, poll=lambda: None)
    search = OfflineSearch(independent_fixture(run), profile, allocation, resources, popen=lambda *a, **k: current)
    search.validated_entry = ROOT/'scripts/run_rpe_schedule_search.py'
    options = dict(disconnected=False, runnable=True, batch=4)
    assert search.advance(**options)
    part, claim = search.part, search.claim
    search.next_export_at = float('inf')
    (part/'distributed').mkdir(exist_ok=True)
    (part/'worker').mkdir(exist_ok=True)
    atomic(part/'distributed'/'ENDPOINT.json', dict(pid=current.pid))
    store = JobStore(part/'distributed'/'QUEUE.sqlite3')
    assert store.reserve('M', 'fixture', dict(request_id='fixture', route={'kind':'artificial'}), 2, True)
    if scenario == 'owned_attempt':
        assert store.claim('local', 1)
    marker = part/'STOP_REQUESTED.json'
    if scenario == 'operator_stop':
        atomic(marker, dict(reason='USER_REQUESTED_STOP'))
    lock = part/'worker'/'WORKER.lock'
    with lock.open('a+') as poller:
        fcntl.flock(poller, fcntl.LOCK_EX|fcntl.LOCK_NB)
        if scenario == 'legacy_owner':
            (lock.parent/'WORKER_EVENTS.jsonl').write_text(
                json.dumps(dict(event='PBS_RESOURCE_USAGE', pbs_job_id=job, clock_id=clock))+'\n'
                +json.dumps(dict(event='TRANSFER_PENDING', clock_id=clock))+'\n')
        else:
            poller.write(json.dumps(dict(allocation=prior.name, pbs_job_id=job, clock_id=clock)))
            poller.flush()
        assert search.advance(**options)
        if scenario in ('recorded_owner', 'legacy_owner'):
            request = read(marker)
            assert request['reason'] == 'PBS_BLOCK_HANDOFF'
            assert request['controller_rollover']['allocation'] == str(prior)
            assert request['controller_rollover']['orphaned_poller_job'] == job
            assert not search._start_part(part, search.parts[0], 4)
            assert read(marker) == request
            assert claim.closed
        elif scenario == 'operator_stop':
            assert read(marker) == dict(reason='USER_REQUESTED_STOP')
        else:
            assert not marker.exists()
    if scenario in ('recorded_owner', 'legacy_owner'):
        search.claim = (part/'OWNER.lock').open('a+b')
        fcntl.flock(search.claim, fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert search._start_part(part, search.parts[0], 4)
        assert not marker.exists()
        search.claim.close()
    else:
        claim.close()


@pytest.mark.parametrize('scenario', ['matching', 'wrong_owner', 'wrong_poller', 'other_exit', 'operator_stop'])
def test_live_controller_rollover_recovers_verified_queue_setup_exit(tmp_path, scenario):
    import fcntl
    from trottertracks.rpe_pbs_attempt_control import CONTROLLER_QUEUE_BUSY_EXIT, OWNER
    from trottertracks.rpe_q3_store import JobStore
    from trottertracks.rpe_q3_timing import stamp

    run = tmp_path/'run'
    allocation = tmp_path/'allocations'/'old-session'
    profile = dict(host_id='pbs0', dp_workers=2, root='/fixed-provider', slot_policy={}, pbs=dict(
        worker_root='/old-release', worker_source='a'*40, offline_common_controller=True,
        independent_root=str(run/'independent-search'), allocation_dir=str(allocation)))
    resources = dict(cpu_count=8, maximum_slots=8, memory_bytes=12*rpe_pbs.GIB)
    old = SimpleNamespace(pid=17, code=None, poll=lambda: old.code)
    successor = SimpleNamespace(pid=42, poll=lambda: None)
    started = []

    def launch(*args, **kwargs):
        started.append((args, kwargs))
        return old if len(started) == 1 else successor

    search = OfflineSearch(independent_fixture(run), profile, allocation, resources, popen=launch)
    search.validated_entry = ROOT/'scripts/run_rpe_schedule_search.py'
    assert search.advance(disconnected=False, runnable=True, batch=4)
    part, claim = search.part, search.claim
    try:
        update = dict(worker_source='b'*40, worker_root='/new-release', keep_running_attempts=True)
        options = dict(disconnected=False, runnable=True, batch=4, controller_release=update)
        assert search.advance(**options) and search.process is old
        marker = read(part/'STOP_REQUESTED.json')
        distributed = part/'distributed'
        store = JobStore(distributed/'QUEUE.sqlite3')
        request = dict(request_id='fixture', route={'kind':'artificial'})
        assert store.reserve('M', 'fixture', request, 2, True)
        row, = store.claim('local', 1)
        assert store.update('local', 'fixture', row['attempt_id'], 'RUNNING')['state'] == 'RUNNING'
        spool = part/'worker'
        attempt = spool/row['job_id']/row['attempt_id']
        attempt.mkdir(parents=True)
        identity = {key: row[key] for key in ('job_id', 'attempt_id', 'request_sha256')}
        atomic(attempt/'ASSIGNMENT.json', dict(identity, host_id='local', request=request))
        atomic(attempt/'WORKER_STATE.json', dict(state='COMPLETED_PENDING_TRANSFER'))
        atomic(attempt/'SUPERVISOR_STARTED.json', dict(pid=37, session_id=37))
        atomic(attempt/'PROCESS_RETURN.json', dict(returncode=0, signal=None))
        owner = dict(identity, pbs_job_id='101.pbs', token=allocation.name,
                     allocation_dir=str(allocation), supervisor_pid=37, clock_id=stamp()['clock_id'])
        atomic(attempt/OWNER, dict(owner, token='other-session') if scenario == 'wrong_owner' else owner)
        atomic(allocation/'ALLOCATION.json', dict(job_id='101.pbs'))
        atomic(distributed/'ENDPOINT.json', dict(pid=old.pid))
        atomic(distributed/'LOCAL_DAEMON.json', dict(pid=25))
        atomic(distributed/'LOCAL_WORKER_EXIT.json',
               dict(pid=25, controller_pid=18 if scenario == 'wrong_poller' else old.pid,
                    returncode=0, reason='CONTROLLER_ROLLOVER'))
        old.code = 1 if scenario == 'other_exit' else CONTROLLER_QUEUE_BUSY_EXIT
        if scenario == 'operator_stop':
            atomic(allocation/'CONTROL.json', dict(stop=True))
        with (spool/'WORKER.lock').open('a+b') as poller:
            fcntl.flock(poller, fcntl.LOCK_EX|fcntl.LOCK_NB)
            assert search.advance(**options) and len(started) == 1
        assert search.advance(**options)
        assert search.claim is claim and search.part == part and not claim.closed
        assert store.row('fixture')['attempt_id'] == row['attempt_id']
        assert store.row('fixture')['state'] == 'RUNNING'
        assert not (allocation/'SESSION_END.json').exists()
        status = read(allocation/'CONTROLLER_ROLLOVER.json')
        if scenario == 'matching':
            assert search.process is successor
            assert status['status'] == 'STARTING' and status['recovered_queue_contention'] is True
            assert not (part/'STOP_REQUESTED.json').exists()
            atomic(distributed/'ENDPOINT.json', dict(pid=successor.pid, local_poll_ready=True))
            atomic(distributed/'LOCAL_DAEMON.json', dict(pid=43, worker_script='/new-release/scripts/run_rpe_q3_worker.py'))
            assert search.advance(**options)
            status = read(allocation/'CONTROLLER_ROLLOVER.json')
            assert status['status'] == 'ACTIVE' and status['recovered_queue_contention'] is True
        else:
            assert len(started) == 1 and read(part/'STOP_REQUESTED.json') == marker
            if scenario == 'operator_stop':
                assert status['status'] == 'DRAINING'
            else:
                reason = 'PREDECESSOR_CONTROLLER_EXITED' if scenario == 'other_exit' else 'PREDECESSOR_QUEUE_OWNERS_UNVERIFIED'
                assert (status['status'], status['reason']) == ('HOLD', reason)
    finally:
        claim.close()


def test_controller_entry_classifies_queue_contention_only_during_rollover(tmp_path, monkeypatch):
    import run_rpe_pbs_controller as launcher
    from trottertracks import rpe_controller_context as context
    from trottertracks.rpe_pbs_attempt_control import CONTROLLER_QUEUE_BUSY_EXIT, CONTROLLER_ROLLOVER_ENV
    from trottertracks.rpe_q3_store import QueueConnectionBusy

    monkeypatch.setattr(context, 'bind', lambda *args: None)
    monkeypatch.setattr(launcher.subprocess, 'check_output', lambda *args, **kwargs: 'fixture')
    monkeypatch.setattr(launcher.sys, 'path', launcher.sys.path.copy())
    monkeypatch.setenv(CONTROLLER_ROLLOVER_ENV, str(tmp_path))
    marker = tmp_path/'STOP_REQUESTED.json'

    def fail(*args, **kwargs):
        try:
            raise QueueConnectionBusy('database is locked')
        except QueueConnectionBusy as error:
            raise RuntimeError('executor failure') from error

    monkeypatch.setattr(launcher.runpy, 'run_path', fail)
    monkeypatch.setattr(launcher.sys, 'argv',
                        ['launcher', str(tmp_path), 'fixture', 'run_rpe_method_optimizer.py'])
    with pytest.raises(RuntimeError, match='executor failure'):
        launcher.main()
    atomic(marker, dict(reason='PBS_BLOCK_HANDOFF', controller_rollover=dict(protocol=1)))
    monkeypatch.setattr(launcher.sys, 'argv',
                        ['launcher', str(tmp_path), 'fixture', 'run_rpe_method_optimizer.py'])
    with pytest.raises(SystemExit) as error:
        launcher.main()
    assert error.value.code == CONTROLLER_QUEUE_BUSY_EXIT


def test_rollover_cannot_replace_concurrent_operator_stop(tmp_path, monkeypatch):
    from trottertracks import rpe_pbs_offline as offline

    search = object.__new__(OfflineSearch)
    search.part, search.independent = tmp_path, True
    marker = tmp_path/'STOP_REQUESTED.json'
    stop = dict(reason='USER_REQUESTED_STOP')

    def concurrent_stop(path, value, **kwargs):
        atomic(marker, stop, publish_once=True)
        atomic(path, value, **kwargs)

    monkeypatch.setattr(offline, 'atomic', concurrent_stop)
    search.request_stop(controller_rollover={'protocol':1})
    assert read(marker) == stop


def test_release_drain_marks_its_handoff_for_the_controller(tmp_path):
    # 2026-12-10: at a release drain the H2/H6 controllers spent 40+ min
    # rewriting multi-GB reports that the same-RUN successor does not read.
    from trottertracks.rpe_pbs_attempt_control import release_handoff_requested, report_handoff_requested
    search = object.__new__(OfflineSearch)
    search.part, search.independent = tmp_path, True
    marker = tmp_path/'STOP_REQUESTED.json'
    search.request_stop(release_update=dict(worker_source='b'*40, worker_root='/fixed/new'))
    assert read(marker)['release_update'] == dict(source='b'*40)
    assert release_handoff_requested(tmp_path) and report_handoff_requested(tmp_path)
    marker.unlink()
    search.request_stop()
    assert 'release_update' not in read(marker)
    assert not release_handoff_requested(tmp_path) and not report_handoff_requested(tmp_path)
    marker.unlink()
    search.request_stop(controller_rollover={'protocol': 1})
    assert not release_handoff_requested(tmp_path) and report_handoff_requested(tmp_path)
    atomic(marker, dict(reason='USER_REQUESTED_STOP', release_update=dict(source='b'*40)))
    assert not release_handoff_requested(tmp_path)
    shared = object.__new__(OfflineSearch)
    shared.part, shared.independent = tmp_path/'shared', False
    shared.part.mkdir()
    shared.request_stop(release_update=dict(worker_source='b'*40))
    assert 'release_update' not in read(shared.part/'STOP_REQUESTED.json')


def test_input_wait_hold_does_not_read_a_large_report_on_the_worker_thread(tmp_path, monkeypatch):
    from trottertracks import rpe_pbs_offline as offline
    search = object.__new__(OfflineSearch)
    search.input_holds = {}
    part = tmp_path/'part'
    part.mkdir()
    atomic(part/'ROUND_RESULT.json', dict(methods=dict(FULL_PF=dict(stop_reason='WAITING_FOR_INPUTS'))))
    monkeypatch.setattr(offline, 'saved_round_methods', lambda path: None)
    monkeypatch.setattr(offline, 'read', lambda path: pytest.fail('full report read on the worker thread'))
    search._hold_input_wait(part)
    assert not (part/'BLOCK_STATUS.json').exists()
    monkeypatch.undo()
    monkeypatch.setattr(OfflineSearch, '_input_revision', lambda self, part: 7)
    search._hold_input_wait(part)
    assert read(part/'BLOCK_STATUS.json')['status'] == 'WAITING_FOR_INPUTS' and search.input_holds == {'part': 7}


def test_independent_fixed_validation_view_is_added_without_plan_change(tmp_path):
    from trottertracks.rpe_pbs_offline import fixed_validation_repositories, input_environment

    view = tmp_path/'view'
    subprocess.run(['git','init','-q',str(view)],check=True)
    subprocess.run(['git','-C',str(view),'-c','user.name=fixture','-c','user.email=fixture@example.invalid',
                    'commit','--allow-empty','-qm','fixed'],check=True)
    sha = subprocess.check_output(['git','-C',str(view),'rev-parse','HEAD'],text=True).strip()
    plan = {'settings':{'path_map':{'/fixed/view':str(view)}},
            'round':{'executor':{'distributed':{'preparation':{
                'bundle_validation_sources':{sha:'/fixed/view'}}}}}}
    old = deepcopy(plan)
    assert fixed_validation_repositories(plan) == [str(view)] and plan == old
    environment = input_environment([view], include_inherited=False)
    assert environment['GIT_ALTERNATE_OBJECT_DIRECTORIES'] == str(view/'.git/objects')
    plan['round']['executor']['distributed']['preparation']['bundle_validation_sources'] = {'f'*40:'/fixed/view'}
    with pytest.raises(ValueError, match='SOURCE differs'):
        fixed_validation_repositories(plan)


def test_independent_molecule_cache_paths_and_transport_only_migration(tmp_path):
    from trottertracks.rpe_pbs_offline import share_molecule_caches, migrate_shared_cache_fields
    molecule=tmp_path/'molecules/H4'
    first=molecule/('a'*20)/'independent-search/parts/one'
    other=molecule/('b'*20)/'independent-search/parts/two'
    profile={'storage_limit':{'roots':[str(molecule)]},'prefix_cache_directory':'old',
             'route_profiles':[{'matches':{'method':'test'},'profile':{'prefix_cache_directory':'old-route','root':'fixed'}}]}
    previous=deepcopy(profile);second=deepcopy(profile)
    share_molecule_caches(profile,first);share_molecule_caches(second,other)
    assert profile['artifact_cache_directory']==second['artifact_cache_directory']==str(molecule/'cache/artifacts')
    assert profile['prefix_cache_directory']==second['route_profiles'][0]['profile']['prefix_cache_directory']==str(molecule/'cache/dp')
    assert profile['prefix_cache_budget_bytes']==4*2**30
    assert profile['prior_artifact_cache_directories']==[str(first.parent/'artifacts')]
    assert second['prior_artifact_cache_directories']==[str(other.parent/'artifacts')]
    migrate_shared_cache_fields(previous,profile)
    assert previous==profile and previous['route_profiles'][0]['profile']['root']=='fixed'
    before=deepcopy(second)
    share_molecule_caches(second,tmp_path/'molecules/H6'/('c'*20)/'independent-search/parts/one')
    assert second==before


def test_explicit_drain_stops_maintenance_before_scientific_worker_exits(monkeypatch):
    import threading
    import run_rpe_pbs_storage_worker as launcher
    stop=threading.Event()
    maintenance=threading.Event()
    waits=[]
    class Worker:
        def __enter__(self):return self
        def __exit__(self,*args):pass
        def wait(self,timeout):
            waits.append(timeout)
            assert maintenance.is_set() and not stop.is_set()
            return 0
    monkeypatch.setattr(launcher.subprocess,'Popen',lambda command:Worker())
    monkeypatch.setattr(launcher,'become_worker_subreaper',lambda:None)
    def adopted():
        assert maintenance.is_set() and not stop.is_set()
    monkeypatch.setattr(launcher,'drain_adopted_worker_children',adopted)
    assert launcher.run_sampled_worker(Path('worker.pyz'),Path('run_rpe_pbs_worker.py'),[],stop,
        maintenance_stop=maintenance,draining=lambda:True)==0
    assert waits and stop.is_set() and maintenance.is_set()


def test_storage_child_exit_pending_does_not_block_scientific_drain(monkeypatch):
    from types import SimpleNamespace
    import run_rpe_pbs_storage_worker as launcher

    children = iter(('101 202', '101'))
    monkeypatch.setattr(launcher, 'Path', lambda _: SimpleNamespace(read_text=lambda: next(children)))
    monkeypatch.setattr(launcher.os, 'getpgid', lambda pid: pid)
    reaped = []

    def wait(pid, options):
        assert options == launcher.os.WNOHANG
        reaped.append(pid)
        return pid, 0

    monkeypatch.setattr(launcher.os, 'waitpid', wait)
    launcher.drain_adopted_worker_children(lambda: {101})
    assert reaped == [202]


@pytest.mark.parametrize('shell_status', [False,True])
def test_release_drain_interrupts_only_owned_quiescent_controller(tmp_path,shell_status,monkeypatch):
    import signal
    from trottertracks import rpe_q3_recovery
    # Packaged offline code must work with the old pinned recovery API.
    # Its one-argument function cannot recognize shell-encoded exits.
    monkeypatch.setattr(rpe_q3_recovery, 'interrupted_signal', lambda receipt: None)
    from trottertracks.rpe_q3_store import JobStore
    from trottertracks.rpe_pbs_offline import OfflineSearch, atomic
    search=object.__new__(OfflineSearch)
    search.independent=True
    search.directory=tmp_path/'independent-search'
    part=search.directory/'parts'/('1'*20)
    allocation=tmp_path/'allocations'/('a'*32)
    search.part=part
    search.profile={'pbs':{'allocation_dir':str(allocation)}}
    allocation.mkdir(parents=True)
    part.mkdir(parents=True)
    update=dict(worker_source='b'*40,worker_root='/fixed/new')
    atomic(allocation/'CONTROL.json',dict(stop=True,transport_release_update=update))
    atomic(part/'STOP_REQUESTED.json',dict(reason='PBS_BLOCK_HANDOFF'))
    store=JobStore(part/'distributed/QUEUE.sqlite3')
    request=dict(request_id='q3',method='PR_DF',route={'kind':'artificial'})
    assert store.reserve('PR_DF','q3',request,'UNLIMITED',True)
    row,=store.claim('local',1)
    values=[]
    class Child:
        def poll(self):return None
        def send_signal(self,number):values.append(number)
    search.process=Child()
    search._interrupt_idle_release_child(0)
    search._interrupt_idle_release_child(70)
    assert not values  # Still owned by a real assignment.
    proof=dict(job_id='q3',attempt_id=row['attempt_id'],request_sha256=row['request_sha256'],
               allocation_dir=str(allocation),session_ended=True,operator_stop=True)
    owner={k:v for k,v in proof.items() if k not in ('session_ended','operator_stop')}
    detail=dict(reason='OPERATOR_PBS_ATTEMPT_STOP',resource_released=True,
                automatic_retry=False,pbs_attempt_exit=proof)
    store.update('local','q3',row['attempt_id'],'UNKNOWN',detail)
    worker=part/'worker'/'q3'/row['attempt_id']
    worker.mkdir(parents=True)
    atomic(worker/'WORKER_STATE.json',dict(state='UNKNOWN',detail=detail))
    (worker/'WORKER_PROCESS.lock').touch()
    search._interrupt_idle_release_child(75)
    search._interrupt_idle_release_child(140)
    assert not values  # Permanent operator STOP has no release marker.
    atomic(worker/'PBS_RELEASE_HANDOFF_RETRY.json',dict(owner=owner,release_update=update))
    atomic(worker/'PBS_ATTEMPT_INTERRUPTED.json',dict(owner,action='SIGNAL_ADAPTER_GROUP'))
    atomic(worker/'PROCESS_RETURN.json',dict(returncode=143 if shell_status else None,
                                            signal=None if shell_status else 15,automatic_retry=False))
    search._interrupt_idle_release_child(145)
    search._interrupt_idle_release_child(175)
    assert not values
    search._interrupt_idle_release_child(205)
    assert values==[signal.SIGINT]
    search._interrupt_idle_release_child(300)
    assert values==[signal.SIGINT]


def test_fast_release_worker_requests_own_node_after_grace_and_skips_permanent_stop(tmp_path,monkeypatch):
    from trottertracks import rpe_pbs_release_interruption as release
    s=object.__new__(OfflineSearch)
    s.independent=True
    s.directory=tmp_path/'independent-search'
    s.part=s.directory/'parts'/('1'*20)
    s.part.mkdir(parents=True)
    allocation=tmp_path/'allocations'/('a'*32)
    s.profile={'host_id':'pbs-a','pbs':{'allocation_dir':str(allocation)}}
    update=dict(worker_source='b'*40,worker_root='/fixed/new',q3_drain_grace_seconds=30)
    calls=[]
    monkeypatch.setattr(release,'request_part_interruptions',lambda *args:calls.append(args))
    assert not s._fast_release_interruptions(0,None)
    assert s._fast_release_interruptions(0,update)
    assert s._fast_release_interruptions(29,update)
    assert not calls
    assert s._fast_release_interruptions(30,update)
    assert calls==[(s.part,tmp_path,{'pbs-a':allocation.name},update)]
    assert s._fast_release_interruptions(31,update)
    assert len(calls)==1
    assert s._fast_release_interruptions(35,update)
    assert len(calls)==2
    (s.directory/'STOP_REQUESTED.json').write_text('{}')
    assert not s._fast_release_interruptions(40,update)
    assert len(calls)==2


def test_fast_release_idle_controller_uses_short_grace(tmp_path):
    import signal
    s=object.__new__(OfflineSearch)
    s._settled_release_child=lambda:True
    calls=[]
    class Child:
        def poll(self):return None
        def send_signal(self,number):calls.append(number)
    s.process=Child()
    s._interrupt_idle_release_child(0,idle_grace=15)
    s._interrupt_idle_release_child(10,idle_grace=15)
    assert not calls
    s._interrupt_idle_release_child(15,idle_grace=15)
    assert calls==[signal.SIGINT]


def test_fast_release_defers_repeated_export_but_keeps_final_export(tmp_path,monkeypatch):
    s=object.__new__(OfflineSearch)
    s.plan={'settings':{}}
    s.independent=True
    s.directory=tmp_path/'independent-search'
    s.part=s.directory/'parts'/('1'*20)
    s.part.mkdir(parents=True)
    part=s.part
    s.claim=None
    s.retry_after={}
    s.next_export_at=0
    calls=[]
    class Child:
        code=None
        def poll(self):return self.code
    child=s.process=Child()
    s.request_stop=lambda **kw:None
    s._fast_release_interruptions=lambda now,update:True
    s._interrupt_idle_release_child=lambda now,**kw:None
    s.export=lambda path:calls.append(('export',path)) or 0
    s.record_coverage=lambda path:calls.append(('coverage',path))
    update=dict(q3_drain_grace_seconds=30)
    assert s.advance(disconnected=False,runnable=False,batch=1,stop=True,release_update=update)
    assert not calls
    child.code=0
    assert not s.advance(disconnected=False,runnable=False,batch=1,stop=True,release_update=update)
    assert calls==[('export',part),('coverage',part)]
    assert s.process is None and s.part is None

def test_fast_release_idle_controller_tracker_only_term_after_grace():
    import signal
    s=object.__new__(OfflineSearch)
    values=[]
    class Child:
        def poll(self):return None
        def send_signal(self,number):values.append(number)
    s.process=Child()
    s._settled_release_child=lambda:True
    s._release_child_only_tracker=lambda:False
    s._interrupt_idle_release_child(0,idle_grace=15)
    s._interrupt_idle_release_child(15,idle_grace=15)
    assert values==[signal.SIGINT]
    s._interrupt_idle_release_child(45,idle_grace=15)
    assert values==[signal.SIGINT]  # A poller or other child still exists.
    s._release_child_only_tracker=lambda:True
    s._settled_release_child=lambda:False
    s._interrupt_idle_release_child(50,idle_grace=15)
    assert values==[signal.SIGINT]  # Never stop unresolved ownership.
    s._settled_release_child=lambda:True
    s._interrupt_idle_release_child(55,idle_grace=15)
    s._interrupt_idle_release_child(80,idle_grace=15)
    assert values==[signal.SIGINT,signal.SIGTERM]


def test_settled_same_run_release_defers_only_nonterminal_derived_export(tmp_path):
    from trottertracks.rpe_q3_store import JobStore
    s=object.__new__(OfflineSearch)
    s.plan={'settings':{}}
    s.independent=True
    s.directory=tmp_path/'independent-search'
    part=s.part=s.directory/'parts'/('1'*20)
    part.mkdir(parents=True)
    allocation=tmp_path/'allocations'/('a'*32); allocation.mkdir(parents=True)
    s.profile={'pbs':{'allocation_dir':str(allocation)}}
    update=dict(worker_source='b'*40,worker_root='/fixed/new',q3_drain_grace_seconds=30)
    atomic(allocation/'CONTROL.json',dict(stop=True,transport_release_update=update))
    atomic(part/'STOP_REQUESTED.json',dict(reason='PBS_BLOCK_HANDOFF'))
    store=JobStore(part/'distributed/QUEUE.sqlite3')
    request=dict(method='FULL_PF',request_id='q3',route={'kind':'artificial'})
    assert store.reserve('FULL_PF','q3',request,'UNLIMITED',True)
    s.revision=0
    old=dict(counts={},termination=None,reports={'ROUND_RESULT.json':123},report_revision=7)
    atomic(s.directory/'COVERAGE.json',dict(changes=1,parts={part.name:old}))
    # The same owned child has ended; no real scientific task is launched.
    s.process=SimpleNamespace(poll=lambda:0)
    s.claim=None
    s.retry_after={}
    s.export=lambda *_:pytest.fail('nonterminal same-run release must not bulk-export')
    s.record_coverage=lambda *_:pytest.fail('nonterminal same-run release must not rebuild reports')
    assert not s.advance(disconnected=False,runnable=False,batch=1,stop=True,release_update=update)
    row=read(s.directory/'COVERAGE.json')['parts'][part.name]
    assert row==dict(counts={'FULL_PF':{'QUEUED':1}},termination=None,
                     export_hold='SAME_RUN_RELEASE_EXPORT_DEFERRED',reports=old['reports'],report_revision=7)
    assert store.row('q3')['state']=='QUEUED'
    assert s.process is None and s.part is None
    # A successor can read the identical raw ledger. No deletion, no
    # premature scientific completion or export-owner-reconciled flag.
    s.part=part
    assert s._defer_release_export(part,dict(update,worker_source='c'*40)) is None
    atomic(part/'SEARCH_TERMINATION.json',dict(reason='ARTIFICIAL_COMPLETE'))
    assert s._defer_release_export(part,update) is None
    (part/'SEARCH_TERMINATION.json').unlink()
    store.claim('host',1)
    assert s._defer_release_export(part,update) is None


def test_periodic_export_is_bounded_and_retries_the_remaining_jobs(tmp_path):
    from trottertracks.rpe_pbs_offline import export_count
    s=object.__new__(OfflineSearch)
    s.directory=tmp_path/'export';s.directory.mkdir()
    s.independent=True;s.revision=0
    s.plan={'round':{'executor':{'distributed':{'offline_export_delta':True}}}}
    part=tmp_path/'part'
    for name in ('job1','job2','job3'):
        job=part/'jobs'/'PR_DF'/name;job.mkdir(parents=True)
        atomic(job/'REQUEST.json',dict(request_id=name))
        atomic(job/'OUTCOME.json',dict(status='ARTIFICIAL'))
        atomic(job/'PROCESS_RETURN.json',dict(returncode=0,signal=None))
    with (s.directory/'EXPORT.lock').open('a+b') as lock:
        import fcntl
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert s.export(part,max_seconds=1) is None
    assert export_count(s.directory)==0
    assert s.export(part,max_seconds=0)==1
    assert s._delta_export_pending[part.name]==2
    assert s.export(part)==2
    assert s._delta_export_pending[part.name]==0
    assert export_count(s.directory)==3
    assert s.export(part)==0


def test_coverage_only_revision_does_not_reload_growing_manifest(tmp_path,monkeypatch):
    from trottertracks import rpe_pbs_offline as offline
    s=object.__new__(OfflineSearch);s.directory=tmp_path;s.independent=True
    atomic(tmp_path/'RESULTS.json',{'a':{}})
    atomic(tmp_path/'COVERAGE.json',dict(changes=1,parts={}))
    calls=[]
    original=offline.export_count
    monkeypatch.setattr(offline,'export_count',lambda directory:calls.append(directory) or original(directory))
    assert s.shared_revision()==2
    atomic(tmp_path/'COVERAGE.json',dict(changes=2,parts={}))
    assert s.shared_revision()==3
    assert len(calls)==1
    atomic(tmp_path/'RESULTS.json',{'a':{},'b':{}})
    assert s.shared_revision()==4
    assert len(calls)==2


def test_new_session_startup_maintenance_yields_only_with_safe_capacity():
    from run_rpe_pbs_storage_worker import startup_maintenance_delay
    from trottertracks.rpe_worker_storage import independent_reserve_boundary
    limit=100*2**30
    options=dict(remaining=30,limit=limit,reserve_boundary=independent_reserve_boundary)
    positive=dict(used_bytes=70*2**30,accepting_new_jobs=True,reason=None)
    assert startup_maintenance_delay(positive,**options)==5
    assert startup_maintenance_delay(dict(positive,used_bytes=95*2**30),**options)==0
    assert startup_maintenance_delay(dict(positive,recent_growth_bytes=20*2**30),**options)==0
    assert startup_maintenance_delay(dict(positive,accepting_new_jobs=False,reason='FILESYSTEM_SPACE_LOW'),**options)==0
    assert startup_maintenance_delay(None,**options)==0
    assert startup_maintenance_delay(positive,**dict(options,remaining=0))==0


def test_fresh_foreign_storage_receipt_preserves_real_age_at_resume(tmp_path,monkeypatch):
    import run_rpe_pbs_storage_worker as launcher
    from trottertracks import rpe_worker_storage as storage
    policy=dict(limit_bytes=50*1024**3,roots=[str(tmp_path)])
    foreign=dict(clock_id='old-node:boot',epoch=10000.,monotonic=2000.)
    local=dict(clock_id='new-node:boot',epoch=500.,monotonic=300.)
    sample=tmp_path/'shared.json'
    report=dict(accepting_new_jobs=True,reason=None,admission_sample=True,used_bytes=10*1024**3,filesystem_free_bytes=100*1024**3)
    atomic(sample,dict(policy=policy,sampled_epoch=foreign['epoch'],sample_clock=foreign,report=report))
    monkeypatch.setattr(launcher,'shared_receipt_age',lambda *a,**k:70.)
    monkeypatch.setattr(storage,'_independent_free_sample',lambda *a:100*1024**3)
    observer=launcher.SharedStorageObservation(policy,lambda:dict(local),warm_start=True)
    first=observer.observe(sample)
    assert first['sampled_epoch']==430. and first['warm_foreign_age_verified'] is True
    # A true first sweep can use a proved foreign age but must not renew
    # the original age or accept a bare foreign clock stamp.
    assert launcher.initial_scan_sample_epoch(first,local,600,500.)==430.
    assert launcher.initial_scan_sample_epoch({k:v for k,v in first.items() if k!='warm_foreign_age_verified'},local,600,500.) is None
    assert launcher.initial_scan_sample_epoch(first,local,600,1030.) is None
    local.update(epoch=510.,monotonic=310.)
    assert observer.observe(sample)==first
    monkeypatch.setattr(launcher,'shared_receipt_age',lambda *a,**k:None)
    assert launcher.SharedStorageObservation(policy,lambda:dict(local),warm_start=True).observe(sample) is None
    monkeypatch.setattr(launcher,'shared_receipt_age',lambda *a,**k:4.)
    monkeypatch.setattr(storage,'_independent_free_sample',lambda *a:0)
    assert launcher.SharedStorageObservation(policy,lambda:dict(local),warm_start=True).observe(sample) is None


def test_shared_receipt_age_uses_fresh_same_directory_witness(tmp_path):
    import os,time
    from run_rpe_pbs_storage_worker import shared_receipt_age
    path=tmp_path/'sample.json'
    path.write_bytes(b'fixed')
    before=path.stat()
    age=shared_receipt_age(path,before,max_age=600)
    assert age is not None and 0<=age<600
    path.write_bytes(b'changed')
    assert shared_receipt_age(path,before,max_age=600) is None
    old=time.time()-1000
    os.utime(path,(old,old))
    assert shared_receipt_age(path,path.stat(),max_age=600) is None
    assert not list(tmp_path.glob('.storage-clock-*'))


def test_h4_fixed_pf_large_shot_binding_restores_only_previously_selected_adapter(tmp_path,monkeypatch):
    from copy import deepcopy
    from trottertracks import rpe_pbs_offline as O, rpe_host_profiles as H
    old_root=tmp_path/'releases/romutail-pbs-task-resources-f67a86291'
    pf=dict(route_kind='pf_b_pf6',view_commit=O._H4_PF_VIEW,
            profile=dict(adapter_root=str(old_root),adapter_manifest={'commit':O._H4_OLD_COUNT_ADAPTER},
                         task_cpu_count=2,root='/fixed/science',route_views={'fixed':'/fixed/view'}))
    other=dict(route_kind='prdf_d2_common_entry',view_commit='a'*40,profile=deepcopy(pf['profile']))
    profile=dict(route_profiles=[pf,other])
    previous=deepcopy(profile)
    spec=dict(executor={'large_shot_bounds':True},search_overrides={'scaled_shots':{'M':[12]}})
    problem={'problem':{'system':'H4'}}
    checked=[]
    def validate(selected):
        checked.append(deepcopy(selected))
        assert selected['adapter_manifest']==O._H4_LARGE_SHOT_MANIFEST
        assert selected['adapter_root']==str(old_root.parent/'romutail-large-shots-bb0fd4cd97')
        return selected
    monkeypatch.setattr(H,'validate_adapter_profile',validate)
    O.restore_h4_large_shot_pf_adapter(problem,spec,profile)
    assert len(checked)==1
    assert profile['route_profiles'][0]['profile']['adapter_manifest']==O._H4_LARGE_SHOT_MANIFEST
    assert profile['route_profiles'][1]==previous['route_profiles'][1]
    assert profile['route_profiles'][0]['profile']['route_views']==previous['route_profiles'][0]['profile']['route_views']
    migrated=deepcopy(previous)
    O.migrate_h4_large_shot_pf_adapter(migrated,profile)
    assert migrated==profile
    for changed_problem,changed_spec in (({'problem':{'system':'H6'}},spec),
            (problem,dict(spec,executor={'large_shot_bounds':False})),
            (problem,dict(spec,search_overrides={'scaled_shots':{'M':[13]}}))):
        candidate=deepcopy(previous)
        O.restore_h4_large_shot_pf_adapter(changed_problem,changed_spec,candidate)
        assert candidate==previous
    failed=deepcopy(previous)
    monkeypatch.setattr(H,'validate_adapter_profile',lambda _: (_ for _ in ()).throw(ValueError('wrong hash')))
    O.restore_h4_large_shot_pf_adapter(problem,spec,failed)
    assert failed==previous  # never accept unknown bytes or change the old gate


def test_h4_large_shot_adapter_migrates_settled_round_at_normal_part_start(tmp_path,monkeypatch):
    from copy import deepcopy
    from trottertracks import rpe_pbs_offline as O, rpe_host_profiles as H
    plan=independent_fixture(tmp_path/'run')
    plan['problem']['problem']={'system':'H4'}
    plan['round']['executor']['large_shot_bounds']=True
    plan['round']['search_overrides']['scaled_shots']={'M':[12]}
    unit=O.pbs_units(plan)[0]
    part=tmp_path/'part';part.mkdir()
    route=dict(route_kind='pf_b_pf6',view_commit=O._H4_PF_VIEW,
        profile=dict(adapter_root=str(tmp_path/'releases/romutail-pbs-task-resources-f67a86291'),
                     adapter_manifest={'commit':O._H4_OLD_COUNT_ADAPTER},root='/fixed-provider',dp_workers=2))
    profile=dict(host_id='pbs0',slots=4,dp_workers=2,root='/fixed-provider',slot_policy={},
                 route_profiles=[route],pbs={'worker_root':str(ROOT),'worker_source':'a'*40})
    problem,before=O.part_documents(plan,unit,profile,part)
    atomic(part/'ROUND.json',before);atomic(part/'PROBLEM.json',problem)
    checkpoint={'notice':'keep same RUN'}
    atomic(part/'KAPPA_STATE.json',checkpoint)
    atomic(part/'STOP_REQUESTED.json',{'reason':'PBS_BLOCK_HANDOFF'})
    O.select_common_controller(profile)
    monkeypatch.setattr(H,'validate_adapter_profile',lambda selected:selected)
    _,after=O.part_documents(plan,unit,profile,part)
    expected=deepcopy(before)
    d=expected['executor']['distributed']
    d['worker_script']=str(ROOT/'scripts/run_rpe_q3_worker.py')
    d['preparation_time_priority']=True
    d['live_readiness_max_workers']=8
    for pr in (d['local_worker'],d['preparation_profiles']['local']):
        O.migrate_h4_large_shot_pf_adapter(pr,after['executor']['distributed']['local_worker'])
        pr['parallel_hchain_readiness']=True
        pr['prefetch_before_poll']=True
    assert expected==after
    search=object.__new__(O.OfflineSearch)
    search.plan=plan;search.profile=profile;search.independent=True;search.claim=None;search.slots=4
    search._entry=lambda:tmp_path/'old/scripts/run_rpe_schedule_search.py'
    search._recover_fixed_input_failure=lambda *_:None
    search.environment={};commands=[]
    search.popen=lambda cmd,**kw:commands.append(cmd) or SimpleNamespace()
    assert search._start_part(part,unit,4)
    assert read(part/'ROUND.json')==after and read(part/'PROBLEM.json')==problem
    assert read(part/'KAPPA_STATE.json')==checkpoint
    assert read(next((part/'technical-stop-history').glob('ROUND.before-transport-*.json')))==before
    assert after['executor']['distributed']['local_worker']['route_profiles'][0]['profile']['adapter_manifest']==O._H4_LARGE_SHOT_MANIFEST


def test_q3_storage_preflight_restores_the_fixed_h4_adapter(tmp_path, monkeypatch):
    from copy import deepcopy
    from trottertracks import rpe_host_profiles as hosts, rpe_pbs_offline as offline

    old_root = tmp_path/'romutail-pbs-task-resources-f67a86291'
    previous = offline._H4_LARGE_SHOT_MANIFEST
    replacement = dict(previous, commit='a'*40)
    update = dict(route_kind='pf_b_pf6', previous_commit=previous['commit'],
                  adapter_root=str(tmp_path/'compressed'), adapter_manifest=replacement)
    profile = dict(pbs={'q3_storage_adapter': update}, route_profiles=[
        dict(route_kind='pf_b_pf6', view_commit=offline._H4_PF_VIEW,
             profile=dict(adapter_root=str(old_root),
                          adapter_manifest={'commit': offline._H4_OLD_COUNT_ADAPTER})),
    ])
    original = deepcopy(profile)
    problem = {'problem': {'system': 'H4'}}
    spec = dict(executor={'large_shot_bounds': True}, search_overrides={'scaled_shots': {'M': [12]}})
    checked = []
    monkeypatch.setattr(hosts, 'validate_adapter_profile', lambda target: checked.append(target))

    offline.verify_q3_storage_adapter(profile, problem, spec)
    assert checked == [
        dict(adapter_root=str(tmp_path/'romutail-large-shots-bb0fd4cd97'), adapter_manifest=previous),
        dict(adapter_root=update['adapter_root'], adapter_manifest=replacement),
    ]
    assert profile == original
    with pytest.raises(ValueError, match='does not match the fixed route adapter'):
        offline.verify_q3_storage_adapter(profile, problem, dict(spec, executor={}))


@pytest.mark.parametrize('system, kind, helper', [
    ('H4', 'pf_b_pf6', 'src/trottertracks/rpe_q3_evidence.py'),
    ('H6', 'hchain_scoped_q3', 'scripts/rpe_hchain_q3.py'),
])
def test_q3_storage_release_only_rebinds_the_selected_adapter(tmp_path, monkeypatch, system, kind, helper):
    import rpe_pbs_file_assignment as assignment
    from trottertracks import rpe_pbs_offline as offline
    from trottertracks import rpe_host_profiles as hosts

    plan = independent_fixture(tmp_path/'run')
    plan['problem']['problem'] = {'system': system}
    unit = offline.pbs_units(plan)[0]
    fixed = offline.restrict_round(plan, offline.unit_members(plan, unit))
    if system == 'H6':
        fixed['hchain'] = plan['round']['hchain'] = {'case_ids': ['fixed-case']}
        plan['settings']['node_q3_cpu_learning'] = False
        fixed['executor']['distributed']['hchain_compressed_proof'] = True
        fixed['executor']['distributed']['hchain_zstd_proof'] = True
        fixed['executor']['distributed']['hchain_hexz_proof'] = True
        monkeypatch.setattr(offline, 'restrict_round', lambda *_: deepcopy(fixed))

    part = tmp_path/'part'
    part.mkdir()
    wrapper = 'scripts/run_rpe_optimizer_q3_job.py'
    original = {'adapter_root': '/old-adapter', 'adapter_manifest': {
        'commit': 'b'*40, 'files': {wrapper: '1'*64, helper: '2'*64}}}
    replacement = {'adapter_root': '/new-adapter', 'adapter_manifest': {
        'commit': 'c'*40, 'files': {wrapper: '1'*64, helper: '3'*64}}}
    upgrade = dict(replacement, route_kind=kind, previous_commit='b'*40)
    unaffected = {'route_kind': 'prdf_d2_common_entry', 'profile': {'host_id': 'pbs0', **original}}
    profile = {
        'host_id': 'pbs0', 'slots': 4, 'dp_workers': 2, 'root': '/fixed-science', 'slot_policy': {},
        'route_profiles': [unaffected],
        'pbs': {'worker_root': str(ROOT), 'worker_source': 'a'*40, 'offline_common_controller': True},
    }
    if system == 'H4':
        profile['route_profiles'].append({
            'route_kind': kind, 'view_commit': offline._H4_PF_VIEW, 'profile': {
                'host_id': 'pbs0', 'root': '/fixed-PF-science', **original}})
    else:
        profile['pbs']['offline_controller_overlay'] = {
            'base_source': plan['settings']['source'], 'q3_adapter': original}
    problem, before = offline.part_documents(plan, unit, profile, part)
    atomic(part/'PROBLEM.json', problem)
    atomic(part/'ROUND.json', before)
    atomic(part/'STOP_REQUESTED.json', {'reason': 'PBS_BLOCK_HANDOFF'})
    owned = part/'worker'/'job'/'attempt'/'WORKER_PROFILE.json'
    owned.parent.mkdir(parents=True)
    atomic(owned, original)

    update = {'worker_source': 'd'*40, 'worker_root': str(ROOT), 'q3_storage_adapter': upgrade}
    with pytest.raises(ValueError, match='live controller update'):
        assignment.validate_release_update(dict(update, keep_running_attempts=True))
    spec = {'profile': profile, 'transport_root': str(ROOT)}
    successor = assignment.updated_worker_spec(spec, 'e'*32, update)['profile']
    checks = []
    monkeypatch.setattr(hosts, 'validate_adapter_profile', lambda target: checks.append(target))
    offline.verify_q3_storage_adapter(successor, plan['problem'], plan['round'])
    assert [checked['adapter_manifest'] for checked in checks] == [replacement['adapter_manifest']]
    wrong = deepcopy(successor)
    wrong['pbs']['q3_storage_adapter']['previous_commit'] = 'f'*40
    with pytest.raises(ValueError, match='does not match the fixed route adapter'):
        offline.verify_q3_storage_adapter(wrong, plan['problem'], plan['round'])

    search = object.__new__(OfflineSearch)
    search.plan, search.profile, search.independent = plan, successor, True
    search.claim, search.slots, search.environment = None, 4, {}
    search._entry = lambda: ROOT/'scripts/run_rpe_schedule_search.py'
    search._recover_fixed_input_failure = lambda *_: None
    search._controller_command = lambda _: ['artificial']
    search.popen = lambda *args, **kwargs: SimpleNamespace()
    assert search._start_part(part, unit, 4)
    after = read(part/'ROUND.json')
    worker = after['executor']['distributed']['local_worker']
    assert worker['root'] == '/fixed-science'
    assert worker['route_profiles'][0] == before['executor']['distributed']['local_worker']['route_profiles'][0]
    installed = worker['route_profiles'][1]['profile'] if system == 'H4' else worker
    assert {key: installed[key] for key in replacement} == replacement
    assert read(part/'PROBLEM.json') == problem
    assert read(owned) == original
    assert after['max_new_q3_per_method'] == before['max_new_q3_per_method']
    assert read(next((part/'technical-stop-history').glob('ROUND.before-transport-*.json'))) == before
    # A pinned or storage-bound adapter keeps its own (gzip) proof format.
    assert 'hchain_zstd_proof' not in before['executor']['distributed']
    assert 'hchain_zstd_proof' not in after['executor']['distributed']
    assert 'hchain_hexz_proof' not in before['executor']['distributed']
    assert 'hchain_hexz_proof' not in after['executor']['distributed']


def test_independent_signal_resume_publishes_current_and_predecessor_adapters(tmp_path, monkeypatch):
    from copy import deepcopy
    from trottertracks import rpe_pbs_offline as offline

    plan = independent_fixture(tmp_path/'run')
    unit = offline.pbs_units(plan)[0]
    fixed = offline.restrict_round(plan, offline.unit_members(plan, unit))
    fixed['hchain'] = plan['round']['hchain'] = {'case_ids':['fixed-case']}
    monkeypatch.setattr(offline, 'restrict_round', lambda *_: deepcopy(fixed))
    part = tmp_path/'independent-search/parts'/unit['id']
    part.mkdir(parents=True)
    speedup = dict(stage='signal', provider='HCHAIN_SCOPED', profile=dict(host_id='pbs0',
        preparation_adapter_manifest={'commit':'f'*40,'files':{}}))
    profile = dict(host_id='pbs0', slots=4, dp_workers=2, root='/fixed', slot_policy={}, preparation_profiles=[speedup],
                   pbs={'worker_root':str(ROOT),'worker_source':'a'*40})
    offline.select_common_controller(profile)
    search = object.__new__(offline.OfflineSearch)
    search.plan, search.profile, search.independent, search.claim = plan, profile, True, None
    search.environment = {}
    search._entry = lambda: tmp_path/'entry.py'
    search._recover_fixed_input_failure = lambda *_: None
    search._controller_command = lambda _: ['artificial']
    search.popen = lambda *args, **kwargs: SimpleNamespace()

    assert search._start_part(part, unit, 4)
    for version in ['b','c','c']:
        profile['pbs']['worker_source'] = version*40
        assert search._start_part(part, unit, 4)
    saved = read(part/'ROUND.json')['executor']['distributed']
    for worker in (saved['local_worker'], saved['preparation_profiles']['local']):
        manifest = worker['common_signal_adapter']['preparation_adapter_manifest']
        assert manifest['commit'] == 'c'*40
        assert [row['preparation_adapter_manifest']['commit'] for row in worker['previous_common_signal_adapters']] == ['a'*40,'b'*40]
    assert len(list((part/'technical-stop-history').glob('ROUND.before-transport-*.json'))) == 2


def test_independent_common_hchain_start_selects_only_sibling_peer_resources(tmp_path,monkeypatch):
    from copy import deepcopy
    from trottertracks import rpe_pbs_offline as O
    plan=independent_fixture(tmp_path/'run')
    units=O.pbs_units(plan)
    assert len(units)>1
    unit=units[0]
    fixed=O.restrict_round(plan,O.unit_members(plan,unit))
    fixed['hchain']={'case_ids':['fixed-case']}
    plan['round']['hchain']={'case_ids':['fixed-case']}
    plan['round']['executor']['distributed']['pbs'] = {'workers': [dict(profile={
        'q3_cpu_policy': {'independent_auto': True}})]}
    monkeypatch.setattr(O,'restrict_round',lambda *_:deepcopy(fixed))
    path=tmp_path/'independent-search/parts'/unit['id'];path.mkdir(parents=True)
    profile=dict(host_id='pbs0',slots=4,dp_workers=2,root='/fixed',slot_policy={},
                 pbs={'worker_root':str(ROOT),'worker_source':'a'*40})
    O.select_common_controller(profile)
    search=object.__new__(O.OfflineSearch)
    search.plan=plan;search.profile=profile;search.independent=True;search.claim=None;search.slots=4
    search.directory = path.parent.parent
    search._entry=lambda:tmp_path/'old/scripts/run_rpe_schedule_search.py'
    search._recover_fixed_input_failure=lambda *_:None
    search._controller_command=lambda _:['artificial']
    search.environment={'RPE_PBS_PEER_RESOURCE_PARTS':'["unrelated"]'}
    calls=[]
    search.popen=lambda cmd,**kw:calls.append(kw['env']) or SimpleNamespace()
    assert search._start_part(path,unit,4)
    assert json.loads(calls[0]['RPE_PBS_PEER_RESOURCE_PARTS'])==[u['id'] for u in units[1:]]
    assert calls[0]['RPE_PBS_INDEPENDENT_PREPARATION']=='1'
    assert Path(calls[0]['RPE_NODE_Q3_CPU_DB']).is_file()
    assert 'RPE_PBS_PEER_RESOURCE_PARTS' not in read(path/'ROUND.json')['executor']['distributed']['local_worker']


@pytest.mark.parametrize('configured,expected',[
    ({},(True,True,True)),({'pss_memory_accounting':False},(False,False,False)),
    ({'dynamic_cold_q3_backfill':False},(True,False,False)),
    ({'dynamic_cold_compile_backfill':False},(True,True,False))])
def test_common_independent_pss_policy_reaches_fresh_and_resumed_round(tmp_path,configured,expected):
    from trottertracks import rpe_pbs_offline as O
    plan=independent_fixture(tmp_path/'run')
    unit=O.pbs_units(plan)[0]
    allocation=tmp_path/'allocation'
    part=tmp_path/'independent-search/parts'/unit['id']
    part.mkdir(parents=True)
    profile=dict(host_id='pbs0',slots=4,dp_workers=2,root='/fixed-provider',
        slot_policy=configured,pbs={'worker_root':str(ROOT),'worker_source':'a'*40,
        'independent_root':str(part.parent.parent),'library_threads':1,'compute_storage_sampling':True},
        storage_limit=dict(roots=[str(tmp_path)],limit_bytes=100*rpe_pbs.GIB,
                           sample_path=str(tmp_path/'usage.json')))
    resources=dict(cpu_count=4,maximum_slots=4,memory_bytes=12*rpe_pbs.GIB)
    legacy=O.OfflineSearch(plan,profile,allocation,resources)
    problem,before=O.part_documents(plan,unit,legacy.profile,part)
    # Check migration from the launch policy that still probed free space.
    prior_workers=before['executor']['distributed']
    for worker in (prior_workers['local_worker'], prior_workers['preparation_profiles']['local']):
        worker['storage_limit']['admission_filesystem_only'] = True
    atomic(part/'ROUND.json',before);atomic(part/'PROBLEM.json',problem)
    O.select_common_controller(profile)
    commands=[]
    search=O.OfflineSearch(plan,profile,allocation,resources,
        popen=lambda cmd,**kw:commands.append(cmd) or SimpleNamespace())
    search._entry=lambda:tmp_path/'old/scripts/run_rpe_schedule_search.py'
    search._recover_fixed_input_failure=lambda *_:None
    search.environment={}
    _,after=O.part_documents(plan,unit,search.profile,part)
    for worker in (after['executor']['distributed']['local_worker'],
                   after['executor']['distributed']['preparation_profiles']['local']):
        policy=worker['slot_policy']
        assert (policy['pss_memory_accounting'],policy['dynamic_cold_q3_backfill'],
                policy['dynamic_cold_compile_backfill'])==expected
        assert worker['storage_limit']['admission_without_storage'] is True
        assert 'admission_filesystem_only' not in worker['storage_limit']
        assert worker['storage_limit']['limit_bytes']==100*rpe_pbs.GIB
    assert search._start_part(part,unit,4)
    assert read(part/'ROUND.json')==after
    assert read(part/'PROBLEM.json')==problem and len(commands)==1


def test_full_directory_measurement_starts_with_longer_deadline_not_longer_lease():
    import run_rpe_pbs_storage_worker as launcher
    policy={'limit_bytes':100*2**30,'roots':['/fixture']}
    # The previous 150/330 second timeouts would discard the first scan.
    # A long deadline allows completion immediately when du returns.
    for estimated in (150,278,330,360):
        assert launcher.full_storage_sweep_timeout(estimated,policy)==480
    assert launcher.full_storage_sweep_timeout(600,policy)==600
    assert launcher.full_storage_sweep_timeout(1800,policy)==1800
    assert launcher.full_storage_sweep_timeout(150,dict(policy,filesystem_only=True))==150
    # Existing adaptive timeout remains the admission-lease input, not
    # automatically extended to the longer full measurement deadline.
    assert launcher.scan_timeout(10)==150
    assert launcher.scan_timeout(124)==278


def test_full_directory_measurement_keeps_the_observed_historical_renewal_budget():
    import run_rpe_pbs_storage_worker as launcher

    policy = {'limit_bytes': 100 * 2**30, 'roots': ['/fixture']}
    report = {'measurement_seconds': 26.1, 'historical_renewal_seconds': 470.5}
    adaptive = launcher.scan_timeout(report['measurement_seconds'])
    assert adaptive == 150
    assert launcher.full_storage_sweep_timeout(adaptive, policy, report) == 971
    assert launcher.full_storage_sweep_timeout(adaptive, policy, dict(report, historical_renewal_seconds=2000)) == 1800
    assert launcher.full_storage_sweep_timeout(adaptive, policy, dict(report, historical_renewal_seconds=float('nan'))) == launcher.FULL_STORAGE_SWEEP_MIN_TIMEOUT
    assert launcher.full_storage_sweep_timeout(adaptive, dict(policy, filesystem_only=True), report) == adaptive


def test_short_storage_sweep_timeout_can_retry_with_the_larger_budget():
    import run_rpe_pbs_storage_worker as launcher

    timeout = dict(reason='STORAGE_USAGE_UNAVAILABLE', measurement_seconds=360.1,
                   measurement_error='TimeoutExpired')
    assert launcher.storage_retry_delay(timeout) == 60
    assert launcher.storage_retry_delay(dict(timeout, measurement_seconds=750.1)) == 750.1
    assert launcher.storage_retry_delay(dict(timeout, measurement_error='OSError')) == 360.1


def _compressed_report_block(tmp_path, compressed, directory=None):
    import shutil
    if shutil.which('zstd') is None:
        pytest.skip('Zstandard CLI is unavailable')
    from trottertracks import rpe_pbs_offline as offline

    search = object.__new__(OfflineSearch)
    search.directory = directory or tmp_path/'shared'
    search.profile = dict(pbs=dict(compressed_block_reports=True) if compressed else {})
    part = search.directory/'parts/block'
    part.mkdir(parents=True)
    report = dict(schema='fixture', methods={'FULL_PF': dict(stop_reason='EXPLORATORY_GRID_COMPLETE',
                  by_configuration=[dict(configuration_id='c%d' % n, M=n, best=1.5) for n in range(400)])},
                  resume_records=[dict(pad='r'*200)]*50)
    atomic(part/'ROUND_RESULT.json', report)
    atomic(part/'SCOPE_MAP.json', dict(scope='fixture'))
    plain = tmp_path/'plain.json'
    atomic(plain, offline.compact_block_report(report))
    return offline, search, part, plain.read_bytes()


def test_compressed_block_report_replaces_the_plain_copy_and_back(tmp_path):
    offline, search, part, expected = _compressed_report_block(tmp_path, True)
    reports = search.directory/'reports/block'
    observed = search._block_reports(part, {})
    assert set(observed['reports']) == {'SCOPE_MAP.json', offline.COMPRESSED_BLOCK_REPORT}
    assert observed['block_report_format'] == offline.COMPRESSED_BLOCK_REPORT_FORMAT
    packed = reports/offline.COMPRESSED_BLOCK_REPORT
    assert observed['reports'][packed.name] == packed.stat().st_size < len(expected)
    assert packed.stat().st_mtime_ns == (part/'ROUND_RESULT.json').stat().st_mtime_ns
    assert subprocess.run(['zstd', '-qdc', str(packed)], capture_output=True, check=True).stdout == expected
    assert not (reports/'ROUND_RESULT.json').exists() and not list(reports.glob('*.tmp'))
    # Nothing changes without a new source; the revision stays.
    identity = packed.stat().st_ino, packed.stat().st_mtime_ns
    assert search._block_reports(part, observed) == observed
    assert (packed.stat().st_ino, packed.stat().st_mtime_ns) == identity
    # An allocation without the option offers the ordinary copy again, and the reverse.
    search.profile = dict(pbs={})
    plain = search._block_reports(part, observed)
    assert set(plain['reports']) == {'SCOPE_MAP.json', 'ROUND_RESULT.json'} and not packed.exists()
    assert plain['block_report_format'] == offline.BLOCK_REPORT_FORMAT
    assert plain['report_revision'] > observed['report_revision']
    assert (reports/'ROUND_RESULT.json').read_bytes() == expected
    search.profile = dict(pbs=dict(compressed_block_reports=True))
    again = search._block_reports(part, plain)
    assert set(again['reports']) == {'SCOPE_MAP.json', offline.COMPRESSED_BLOCK_REPORT}
    assert again['report_revision'] > plain['report_revision'] and not (reports/'ROUND_RESULT.json').exists()


def _finish_report_jobs(offline, timeout=60):
    import time as clock
    deadline = clock.monotonic()+timeout
    while any(job['process'].poll() is None for job in list(offline._REPORT_JOBS.values())):
        assert clock.monotonic() < deadline
        clock.sleep(.05)


@pytest.mark.parametrize('compressed', [False, True])
def test_large_block_reports_are_read_in_a_child_off_the_worker_thread(tmp_path, monkeypatch, compressed):
    from trottertracks import rpe_saved_report as saved_reports
    from trottertracks.rpe_saved_report import methods_sidecar_path, saved_report_methods, read_method_checkpoint
    offline, search, part, expected = _compressed_report_block(tmp_path, compressed)
    monkeypatch.setattr(offline, 'INLINE_REPORT_BYTES', 0)
    reports = search.directory/'reports/block'
    target = reports/(offline.COMPRESSED_BLOCK_REPORT if compressed else 'ROUND_RESULT.json')
    loads = []
    monkeypatch.setattr(offline, 'read', lambda path: loads.append(path) or read(path))
    real_read = saved_reports.read_saved_report
    monkeypatch.setattr(saved_reports, 'read_saved_report', lambda path, **options:
                        loads.append(path) or real_read(path, **options))
    first = search._block_reports(part, {})
    assert set(first['reports']) == {'SCOPE_MAP.json'} and not target.exists()  # offered on a later pass
    assert offline.saved_round_methods(part) is None  # the same child also records the stop reasons
    _finish_report_jobs(offline)
    observed = search._block_reports(part, first)
    assert target.is_file() and target.stat().st_mtime_ns == (part/'ROUND_RESULT.json').stat().st_mtime_ns
    content = (subprocess.run(['zstd', '-qdc', str(target)], capture_output=True, check=True).stdout
               if compressed else target.read_bytes())
    assert content == expected and observed['report_revision'] > first['report_revision']
    assert not list(reports.glob('*.tmp')) and not loads  # the worker itself never parsed the report
    stops = dict(FULL_PF=dict(stop_reason='EXPLORATORY_GRID_COMPLETE', execution_holds=[]))
    assert offline.saved_round_methods(part) == saved_report_methods(part/'ROUND_RESULT.json') == stops
    # A new report version invalidates the recorded stop reasons.
    current = dict(PR_DF=dict(stop_reason='UNKNOWN_RESULT', execution_holds=[{'configuration_id': 'held'}]))
    atomic(part/'ROUND_RESULT.json', dict(methods=current))
    assert saved_report_methods(part/'ROUND_RESULT.json') is None
    report = part/'ROUND_RESULT.json'
    # A previous release can have written a valid revision with only stop reasons.
    atomic(methods_sidecar_path(report), dict(revision=saved_reports.report_revision(report.stat()),
                                             methods=dict(PR_DF=dict(stop_reason='UNKNOWN_RESULT'))))
    assert offline.saved_round_methods(part) is None
    _finish_report_jobs(offline)
    assert offline.saved_round_methods(part) == read_method_checkpoint(report) == current
    assert methods_sidecar_path(part/'ROUND_RESULT.json').name == 'ROUND_RESULT.methods.json' and not loads
    # Small reports are still read in place.
    monkeypatch.setattr(offline, 'INLINE_REPORT_BYTES', 1 << 30)
    methods_sidecar_path(part/'ROUND_RESULT.json').unlink()
    assert offline.saved_round_methods(part) == current and loads


def test_report_writer_records_method_stop_reasons_for_its_exact_version(tmp_path):
    from trottertracks.rpe_saved_report import write_methods_sidecar, saved_report_methods, write_report_archive
    path = tmp_path/'ROUND_RESULT.json'
    atomic(path, dict(methods=dict(FULL_PF=dict(stop_reason='STEP_LIMIT', trace=[1]*10), PR_DF={})))
    write_methods_sidecar(path, read(path)['methods'])
    assert saved_report_methods(path) == dict(FULL_PF=dict(stop_reason='STEP_LIMIT', execution_holds=[]),
                                             PR_DF=dict(stop_reason=None, execution_holds=[]))
    assert [p.name for p in tmp_path.iterdir() if p.name.startswith('.methods-')] == []
    write_report_archive(path, dict(methods=dict(FULL_PF=dict(stop_reason='HCHAIN_SCOPE_COMPLETE'))))
    assert saved_report_methods(path) is None  # the archive is a different saved version
    write_methods_sidecar(path, dict(FULL_PF=dict(stop_reason='HCHAIN_SCOPE_COMPLETE')))
    assert saved_report_methods(path) == dict(FULL_PF=dict(stop_reason='HCHAIN_SCOPE_COMPLETE', execution_holds=[]))


def test_report_child_imports_from_the_transport_checkout_when_the_module_is_bundled(tmp_path, monkeypatch):
    # A PBS launcher loads rpe_pbs_offline from its zipapp, which does not
    # carry rpe_saved_report; the child must still import a complete package.
    from trottertracks import rpe_pbs_offline as offline
    from trottertracks.rpe_saved_report import saved_report_methods
    path = tmp_path/'ROUND_RESULT.json'
    atomic(path, dict(methods=dict(FULL_PF=dict(stop_reason='STEP_LIMIT'))))
    monkeypatch.setattr(offline, '__file__', str(tmp_path/'pilot-worker.pyz/trottertracks/rpe_pbs_offline.py'))
    monkeypatch.setenv('RPE_PBS_TRANSPORT_ROOT', str(Path(__file__).resolve().parents[1]))
    monkeypatch.delenv('PYTHONPATH', raising=False)
    revision = offline.report_revision(path.stat())
    assert offline.report_job('bundled', revision, ['methods', str(path)]) is None
    _finish_report_jobs(offline)
    assert offline._REPORT_JOBS['bundled']['process'].returncode == 0
    assert offline.report_job('bundled', revision, ['methods', str(path)]) is True
    assert saved_report_methods(path) == dict(FULL_PF=dict(stop_reason='STEP_LIMIT', execution_holds=[]))


def test_restart_converts_saved_block_reports_to_the_offered_form(tmp_path):
    offline, search, part, expected = _compressed_report_block(tmp_path, False)
    search.parts, search.parts_dir, search.revision = [{'id': 'block'}], search.directory/'parts', 0
    observed = search._block_reports(part, {})
    atomic(search.directory/'COVERAGE.json', dict(changes=1, parts={'block': observed}))
    search.refresh_saved_block_reports()
    assert read(search.directory/'COVERAGE.json')['changes'] == 1   # Already the offered form.
    search.profile = dict(pbs=dict(compressed_block_reports=True))
    search.refresh_saved_block_reports()
    current = read(search.directory/'COVERAGE.json')
    row = current['parts']['block']
    assert current['changes'] == 2 and row['block_report_format'] == offline.COMPRESSED_BLOCK_REPORT_FORMAT
    assert set(row['reports']) == {'SCOPE_MAP.json', offline.COMPRESSED_BLOCK_REPORT}
    packed = search.directory/'reports/block'/offline.COMPRESSED_BLOCK_REPORT
    assert subprocess.run(['zstd', '-qdc', str(packed)], capture_output=True, check=True).stdout == expected


def test_controller_expands_a_compressed_block_report_received_through_the_gateway(tmp_path, monkeypatch):
    import rpe_pbs_gateway as gateway
    allocation = tmp_path/'allocation'
    offline, search, part, expected = _compressed_report_block(tmp_path, True, allocation/'offline-search')
    observed = search._block_reports(part, {})
    assert gateway.handle(tmp_path, dict(action='managed_capabilities'))['compressed_block_reports'] is True
    with pytest.raises(ValueError, match='Unknown independent report'):
        gateway.read_bulk_chunk(allocation, dict(kind='offline_report', name='ROUND_RESULT.json.gz',
                                                 part='block', offset=0))

    plan = dict(schema='RPE_PBS_OFFLINE_PLAN_V2', settings={}, parts=[{'id': 'block', 'owner': 'pbs'}],
                round={'hchain': {'fixture': True}, 'executor': {'distributed': {}}})
    manager = object.__new__(rpe_pbs.PbsManager)
    manager.directory, manager.settings, manager.offline_plan = tmp_path/'collector', {}, plan
    manager.executor = SimpleNamespace(computation_source=None, run_dir=tmp_path,
                                       state=SimpleNamespace(cv=threading.Condition()))
    manager.log = lambda *args, **kwargs: None
    manager._save_offline_cursor = lambda *args: None
    manager._offline_progress = lambda *args: (dict(jobs={}, coverage=dict(parts={'block': observed})), None)
    calls = []

    def call(request):
        calls.append(request['name'])
        return gateway.read_bulk_chunk(allocation, dict(request, max_bytes=4096))

    monkeypatch.setattr(rpe_pbs, 'Gateway', lambda settings: SimpleNamespace(call=call, close=lambda: None))
    monkeypatch.setattr(offline, 'publish_partition_view', lambda path: None)
    manager._collect_independent_history('token')
    received = manager.directory/'offline-history/reports/block'
    assert (received/'ROUND_RESULT.json').read_bytes() == expected
    assert read(received/'ROUND_RESULT.json') == offline.compact_block_report(read(part/'ROUND_RESULT.json'))
    assert sorted(path.name for path in received.iterdir()) == ['REVISION.json', 'ROUND_RESULT.json', 'SCOPE_MAP.json']
    assert read(received/'REVISION.json') == dict(revision=observed['report_revision'])
    assert offline.COMPRESSED_BLOCK_REPORT in calls


def test_allocation_is_told_to_compress_block_reports_only_with_gateway_support(monkeypatch):
    import shutil
    cases = (({'compressed_block_reports': True}, {}, {'parts': []}, '/usr/bin/zstd', False, True),
             ({}, {}, {'parts': []}, '/usr/bin/zstd', False, None),              # Old gateway.
             ({'compressed_block_reports': True}, {'compressed_block_reports': False}, {'parts': []},
              '/usr/bin/zstd', False, None),                                     # Disabled.
             ({'compressed_block_reports': True}, {}, None, '/usr/bin/zstd', False, None),   # Not offline.
             ({'compressed_block_reports': True}, {}, {'parts': []}, None, False, None),     # No zstd here.
             ({'compressed_block_reports': True}, {}, {'parts': []}, '/usr/bin/zstd', True, None))
    for capabilities, settings, plan, zstd, intent_only, expected in cases:
        manager = object.__new__(rpe_pbs.PbsManager)
        manager.offline_plan, manager.settings = plan, settings
        manager.gateway = SimpleNamespace(call=lambda request, caps=capabilities: dict(caps))
        monkeypatch.setattr(shutil, 'which', lambda name, found=zstd: found)
        profile = {'pbs': {}}
        manager._compressed_block_report_option(profile, intent_only=intent_only)
        assert profile['pbs'].get('compressed_block_reports') is expected


def test_package_lanes_of_one_process_never_share_a_package_lock(tmp_path, monkeypatch):
    """On NFS one process's flock calls never conflict: lanes exclude in-process."""
    import trottertracks.rpe_pbs_offline as offline
    plan=independent_fixture(tmp_path/'run')
    remote=tmp_path/'remote'
    allocation=remote/'allocations'/'pbs1'; allocation.mkdir(parents=True)
    profile={'host_id':'pbs1','dp_workers':2,'pbs':{'library_threads':1,'independent_root':str(remote/'independent-search')}}
    resources={'cpu_count':8,'maximum_slots':8,'memory_bytes':12*rpe_pbs.GIB}
    share=offline.lane_resources(resources,2)
    assert (share['cpu_count'],share['maximum_slots'],share['memory_bytes'])==(4,4,6*rpe_pbs.GIB)
    assert share['shared_node_cpu_count']==8 and 'shared_node_cpu_count' not in resources
    assert offline.lane_resources(resources,1) is resources
    with pytest.raises(ValueError):offline.lane_resources(resources,0)
    monkeypatch.setattr(offline.fcntl,'flock',lambda *args:None)  # per-process POSIX emulation
    class Child:
        value=None
        def poll(self): return self.value
    lanes=[]
    for lane in range(2):
        search=OfflineSearch(plan,profile,allocation,share,popen=lambda command,**kwargs:Child(),lane=lane)
        search.validated_entry=ROOT/'scripts/run_rpe_schedule_search.py'
        assert search.profile['slot_policy']['resource_limits']['shared_node_cpu_count']==8
        lanes.append(search)
    first,second=lanes
    assert first.advance(disconnected=False,runnable=True,batch=4)
    assert second.advance(disconnected=False,runnable=True,batch=4)
    assert first.part!=second.part
    assert offline.lane_claimed(first.part) and offline.lane_claimed(second.part)
    assert first._allocation()==second._allocation()==allocation
    assert {s.controller_rollover_path for s in lanes} <= {None} or (
        [s.controller_rollover_path.name for s in lanes]==['CONTROLLER_ROLLOVER.json','CONTROLLER_ROLLOVER.lane1.json'])
    released=first.part
    first.claim.close();first.claim=None
    assert not offline.lane_claimed(released) and offline.lane_claimed(second.part)
    second.claim.close();second.claim=None


def test_the_launcher_worker_opens_one_search_per_package_lane(tmp_path, monkeypatch):
    # 2026-12-10 H8: concurrent_packages=2 never claimed the second package,
    # because the PBS launcher's worker (_pipeline_pbs_worker) had no lanes.
    import trottertracks.rpe_pbs_offline as offline
    plan=independent_fixture(tmp_path/'run')
    allocation=tmp_path/'remote'/'allocations'/'pbs1'; allocation.mkdir(parents=True)
    resources={'cpu_count':8,'maximum_slots':8,'memory_bytes':12*rpe_pbs.GIB}
    def profile(**pbs):
        return {'host_id':'pbs1','dp_workers':2,
                'pbs':{'library_threads':1,'independent_root':str(tmp_path/'remote'/'independent-search'),**pbs}}
    lanes=offline.package_lanes(plan,profile(offline_concurrent_packages=2),allocation,resources)
    whole,=offline.package_lanes(plan,profile(),allocation,resources)
    assert [s.lane for s in lanes]==[0,1] and whole.lane==0
    assert all(s.slots<=4 for s in lanes) and whole.slots>lanes[0].slots
    many=offline.package_lanes(plan,profile(offline_concurrent_packages=9),allocation,resources)
    assert len(many)==len(offline.pbs_units(plan))
    with pytest.raises(ValueError):offline.package_lanes(plan,profile(offline_concurrent_packages=0),allocation,resources)
    source=(ROOT/'src/trottertracks/_pipeline_pbs_worker.py').read_text()
    assert 'package_lanes(' in source and 'offline_searches' in source


def test_common_preparation_profiles_keep_q3_and_owned_attempts_separate(tmp_path, monkeypatch):
    from copy import deepcopy
    from trottertracks import rpe_pbs_offline as offline, rpe_preparation_worker as worker
    from trottertracks import rpe_hchain_scope as scope
    from trottertracks import rpe_host_profiles as hosts
    import rpe_pbs_file_assignment as assignment

    controller = Path(offline.__file__).resolve().parents[2]
    source = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=controller, text=True).strip()
    adapter = offline.common_preparation_adapter(controller, source, True)
    runner = 'scripts/run_rpe_hchain_preparation.py'
    required = {runner: adapter['preparation_adapter_manifest']['files'][runner]}
    old = dict(preparation_adapter_root=str(tmp_path/'previous'),
               preparation_adapter_manifest=dict(commit='b'*40, files={runner:'0'*64}))
    local = dict(host_id='local', adapter_root='/fixed/q3', adapter_manifest={'commit':'c'*40},
                 route_profiles=[], preparation_profiles=[
                     dict(stage=stage, provider='HCHAIN_SCOPED', profile=dict(host_id='local', **old))
                     for stage in ('signal','compile','audit')])
    original = deepcopy(local)
    local['common_preparation_adapter'] = adapter
    for stage in ('compile','audit','signal'):
        req = dict(provider='HCHAIN_SCOPED', stage=stage, required_adapter_files=required)
        selected = worker.select_preparation_profile(local, {'preparation':req})
        assert selected['preparation_adapter_manifest'] == adapter['preparation_adapter_manifest']
        assert selected['preparation_adapter_root'] == str(controller)
        prior = worker.select_preparation_profile(original, {'preparation':req})
        bound = worker.preparation_profile_core(prior)
        replay = dict(request={'preparation':req}, attempt_id='owned',
                      host_execution_profile=bound, host_execution_profile_sha256=worker.digest(bound))
        assert worker.select_preparation_profile(local, replay)['preparation_adapter_root'] == old['preparation_adapter_root']
    legacy = dict(req, command=['@PYTHON@','-B','@TRANSPORT@/'+runner,'--provider',
                                '@SOURCE@/scripts/h6_fixed_run','--spectral-signals'])
    common_signal = dict(adapter, preparation_adapter_root='/common/signal')
    assert worker.select_preparation_profile(dict(local, common_signal_adapter=common_signal),
        {'preparation':legacy})['preparation_adapter_root'] == '/common/signal'
    assert original['adapter_manifest'] == local['adapter_manifest']

    profile = dict(original, pbs=dict(independent_root=str(tmp_path), use_common_preparation_adapter=True,
                                     worker_source=source, worker_root=str(controller)))
    fixed = dict(provider_contract={}, scope={'system':'H4'})
    settings = dict(plan={}, provider_source={'commit':source}, adaptive_price_calibration=True)
    node_round = dict(hchain=settings, executor={'distributed':dict(local_worker=local,
                              preparation={'budgets':{'compile':'UNLIMITED','audit':'UNLIMITED'}})})
    plan = dict(round={'methods':['PR_DF'],'executor':{'distributed':{'pbs':{'workers':[
                    {'host_id':'local','profile':original}]}}}})
    monkeypatch.setattr(offline,'common_controller_root',lambda *_: controller)
    monkeypatch.setattr(offline,'pbs_units',lambda _: [{'id':'one'}])
    monkeypatch.setattr(offline,'part_documents',lambda *_: ({},node_round))
    monkeypatch.setattr(scope,'fixed_plan',lambda _: (b'',fixed))
    validations = []
    validate = hosts.validate_adapter_profile
    def validate_binding(binding):
        if binding['adapter_root'] == '/fixed/q3':
            validations.append(binding['adapter_manifest'])
        else:
            validate(binding)
    monkeypatch.setattr(hosts,'validate_adapter_profile',validate_binding)
    scope.verify_node_preparation(plan,profile)
    assert validations == [original['adapter_manifest']]
    # The controller may change without changing the exact preparation root
    # or manifest; the new controller's required bytes still have to match.
    before = dict(profile=dict(profile, pbs=dict(profile['pbs'], offline_common_controller=True)))
    controller_only = dict(worker_root=str(tmp_path/'new-controller'), worker_source='d'*40,
                           keep_common_preparation_adapter=True)
    pinned = assignment.updated_worker_spec(before, 'next', controller_only)['profile']
    expected = dict(worker_root=str(controller), worker_source=source)
    assert pinned['pbs']['preparation_common_release'] == expected
    assert offline.preparation_common_release(plan, pinned['pbs']) == expected
    assert pinned['adapter_manifest'] == original['adapter_manifest']
    monkeypatch.setattr(offline,'common_controller_root',lambda *_: tmp_path/'controller-only')
    scope.verify_node_preparation(plan, pinned)
    monkeypatch.setattr(offline,'common_controller_root',lambda *_: controller)
    wrong = deepcopy(pinned)
    wrong['pbs']['preparation_common_release']['worker_source'] = 'e'*40
    with pytest.raises(ValueError,match='selected preparation release'):
        scope.verify_node_preparation(plan,wrong)
    again = assignment.updated_worker_spec(dict(profile=pinned), 'next2', controller_only)
    assert again['profile']['pbs']['preparation_common_release'] == expected
    switch = assignment.updated_worker_spec(dict(profile=pinned), 'next3',
        dict(worker_root='/another', worker_source='e'*40, use_common_preparation_adapter=True))
    assert 'preparation_common_release' not in switch['profile']['pbs']
    price_only = assignment.updated_worker_spec(dict(profile=pinned), 'next4',
        dict(worker_root='/another', worker_source='e'*40, use_common_preparation_adapter='compile_audit'))
    assert price_only['profile']['pbs']['preparation_signal_release'] == expected
    with pytest.raises(ValueError,match='preserve the current preparation'):
        assignment.validate_release_update(dict(controller_only, use_common_preparation_adapter=True))
    with pytest.raises(ValueError,match='changed fixed Q3'):
        scope.verify_node_preparation(plan,dict(profile,adapter_root='/different'))
    del local['common_preparation_adapter']
    with pytest.raises(ValueError,match='compile: preparation adapter capability mismatch'):
        scope.verify_node_preparation(plan,profile)
    update=dict(worker_source=source,worker_root=str(controller),use_common_preparation_adapter=True,
                q3_storage_adapter={})
    with pytest.raises(ValueError,match='preserve the fixed Q3 adapter'):
        assignment.validate_release_update(update)


def test_compile_audit_release_preserves_current_and_owned_signal_transports(tmp_path):
    import rpe_pbs_file_assignment as assignment
    from trottertracks import rpe_preparation_worker as worker

    def adapter(root, commit, files):
        return dict(preparation_adapter_root=str(root),
                    preparation_adapter_manifest=dict(commit=commit, files=files))

    runner = 'scripts/run_rpe_hchain_preparation.py'
    current = adapter(tmp_path/'current', 'a'*40, {runner:'a'*64})
    previous = adapter(tmp_path/'previous', 'b'*40, {runner:'b'*64})
    oldest = adapter(tmp_path/'oldest', 'c'*40, {runner:'c'*64})
    price = adapter(tmp_path/'release', 'd'*40, {runner:'d'*64})
    fixed = adapter(tmp_path/'q3', 'f'*40, {runner:'f'*64})
    local = dict(host_id='local', adapter_root=str(tmp_path/'q3'),
                 adapter_manifest=fixed['preparation_adapter_manifest'],
                 preparation_profiles=[dict(stage=s, provider='HCHAIN_SCOPED',
                       profile=dict(host_id='local', **fixed)) for s in worker.STAGES],
                 common_signal_adapter=current, previous_common_signal_adapters=[oldest, previous],
                 common_preparation_adapter=price, common_preparation_stages=['compile','audit'])
    signal = dict(stage='signal', provider='HCHAIN_SCOPED', command=['@PYTHON@','-B',
                  *worker.FIXED_H68_SIGNAL_COMMAND, '--spectral-signals'],
                  required_adapter_files={runner:'f'*64})
    def select(request, **binding):
        return worker.select_preparation_profile(local, dict(request={'preparation':request}, **binding))
    assert select(signal)['preparation_adapter_root'] == current['preparation_adapter_root']
    for prior in [oldest, previous]:
        owned = worker.preparation_profile_core(dict(select(signal), **prior))
        assert select(signal, attempt_id='owned', host_execution_profile=owned,
                      host_execution_profile_sha256=worker.digest(owned))['preparation_adapter_root'] == prior['preparation_adapter_root']
    ordinary = dict(signal, command=signal['command'][:-1])
    assert select(ordinary)['preparation_adapter_root'] == fixed['preparation_adapter_root']
    for stage in ('compile','audit'):
        spec = dict(ordinary, stage=stage, required_adapter_files={runner:'d'*64})
        selected = select(spec)
        worker.check_required_adapter(spec, selected['preparation_adapter_manifest'], local)
        assert selected['preparation_adapter_root'] == price['preparation_adapter_root']
    base = dict(profile=dict(local, pbs=dict(offline_common_controller=True, worker_root='/old',
                                            worker_source='a'*40)))
    update = dict(worker_root='/release', worker_source='d'*40, use_common_preparation_adapter='compile_audit')
    spec = assignment.updated_worker_spec(base, 't', update)
    assert spec['profile']['adapter_manifest'] == fixed['preparation_adapter_manifest']
    retained = dict(worker_root='/old', worker_source='a'*40)
    assert spec['profile']['pbs']['preparation_signal_release'] == retained
    assert assignment.updated_worker_spec(spec, 't2', update)['profile']['pbs']['preparation_signal_release'] == retained



def test_controller_only_keep_preserves_h8_spectral_and_common_preparation_roots():
    import rpe_pbs_file_assignment as assignment
    signal = dict(worker_root='/fixed/spectral-4060',worker_source='a'*40)
    common = dict(worker_root='/fixed/a98',worker_source='b'*40)
    before = dict(profile=dict(pbs=dict(offline_common_controller=True,
        use_common_preparation_adapter='compile_audit_signal_mapper',
        preparation_signal_release=signal,**common)))
    update = dict(worker_root='/fixed/next',worker_source='c'*40,keep_common_preparation_adapter=True,
                  handoff_completed_q3=True,retired_hosts=['pbs-h8-1'])
    result=assignment.updated_worker_spec(before,'next',update)['profile']['pbs']
    assert result['preparation_common_release']==common
    assert result['preparation_signal_release']==signal
    assert result['use_common_preparation_adapter']=='compile_audit_signal_mapper'
    assert result['worker_root']=='/fixed/next'
    assert 'preparation_common_release' not in before['profile']['pbs']


def test_spectral_mapper_declares_one_more_file_in_the_same_signal_checkout():
    import hashlib
    from trottertracks import rpe_pbs_offline as offline, rpe_preparation_worker as worker

    root = Path(offline.__file__).resolve().parents[2]
    source = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=root, text=True).strip()
    original = offline.common_signal_adapter(root, source)
    extended = offline.common_signal_adapter(root, source, mapper=True)
    manifest = extended['preparation_adapter_manifest']
    mapper = 'src/trottertracks/rpe_hchain_mapper.py'
    assert extended['preparation_adapter_root'] == original['preparation_adapter_root']
    assert manifest['files'] == dict(original['preparation_adapter_manifest']['files'],
                                     **{mapper:hashlib.sha256((root/mapper).read_bytes()).hexdigest()})
    spec = dict(provider='HCHAIN_SCOPED', stage='signal', required_adapter_files={mapper:manifest['files'][mapper]},
                command=['@PYTHON@','-B',*worker.FIXED_H68_SIGNAL_COMMAND,'--spectral-signals'])
    assert not worker.pinned_fixed_signal_transport(spec, original)
    assert worker.pinned_fixed_signal_transport(spec, extended)
    new = {'common_signal_adapter':extended}
    offline.inherit_common_signal_adapters({'common_signal_adapter':original}, new)
    assert new['previous_common_signal_adapters'] == [original]


def test_selector_index_failure_stops_only_affected_part_and_fences_restart(tmp_path):
    from trottertracks.rpe_selector_replay_index import SelectorReplayIndex
    from trottertracks.rpe_pbs_offline import OfflineSearch
    from types import SimpleNamespace

    root = tmp_path/'run'
    parts = root/'independent-search'/'parts'
    for name in ('active', 'peer', 'later'):
        (parts/name).mkdir(parents=True)
    failures = []
    def opened(name):
        return SelectorReplayIndex(parts/name, 'plan', 'validator',
                                   lambda report, error: failures.append(name))
    first, peer = opened('active'), opened('peer')
    try:
        first.fail(dict(job='test-job', reason='changed answer'))
        peer.check_external_failure()
        with __import__('contextlib').closing(opened('later')) as later:
            later.check_external_failure()
            assert failures == ['active']
            assert peer.disabled and later.disabled
            assert root.joinpath('Q3_SELECTOR_INDEX_FAILED.json').is_file()
            marker = parts.parent/'Q3_SELECTOR_INDEX_RESTART_HOLD.json'
            assert json.loads(marker.read_text())['reason'] == 'Q3_SELECTOR_REPLAY_INDEX_MISMATCH'
            keeper = SimpleNamespace(independent=True, directory=parts.parent, plan={'settings': {}})
            assert not OfflineSearch._shared_stop_requested(keeper)
            assert OfflineSearch._selector_index_restart_held(keeper)
            marker.unlink()  # Model explicit review and clearance.
            assert not OfflineSearch._selector_index_restart_held(keeper)
            assert later.error is None
    finally:
        first.close()
        peer.close()


def test_selector_index_audits_each_distinct_answer(tmp_path):
    from trottertracks.rpe_selector_replay_index import SelectorReplayIndex

    index = SelectorReplayIndex(tmp_path, 'plan', 'validator', lambda *_: None)
    identity = ['request', 'result', 'attempt', 'status']
    entry = dict(job='job', identity=identity, key=['candidate', [1]],
                 validation='validation', route='route', answer={'value': 1})
    seen = []
    def verified(value):
        seen.append(value)
        return True
    try:
        for value in (1, 2):
            index.remember('PR_DF', dict(entry, answer={'value': value}))
            hit, reference = index.lookup('PR_DF', 'job', identity)
            assert hit['answer']['value'] == value
            assert index.verify_later(reference, lambda method, record: verified(record['answer']['value']))
        index.verify_all()
        assert seen == [1, 2]
        assert len(index.scheduled) == 2
    finally:
        index.close()


def test_selector_index_v1_is_cold_but_outstanding_v1_reference_is_verified(tmp_path):
    from trottertracks.rpe_selector_replay_index import SelectorReplayIndex
    from trottertracks.rpe_q3_store import digest

    index = SelectorReplayIndex(tmp_path, 'plan', 'validator', lambda *_: None)
    entry = dict(job='legacy', identity=['request', 'result', 'attempt', 'status'],
                 key=['candidate', [1]], validation='validation', route='route', answer={'value': 1})
    checksum = digest(entry)
    index.directory.mkdir(parents=True)
    legacy = dict(context=digest(dict(index.context, version=1)), entry=entry, sha256=checksum)
    (index.directory/'PR_DF.jsonl').write_text(json.dumps(legacy)+'\n')
    index.pending_path.write_text(json.dumps(dict(method='PR_DF', offset=0, sha256=checksum))+'\n')
    seen = []
    def verify(method, record):
        seen.append((method, record))
        return True
    try:
        assert index.lookup('PR_DF', 'legacy', entry['identity']) is None
        index.recover_pending(verify)
        index.verify_all()
        assert seen == [('PR_DF', entry)]
        assert not index.pending_path.exists()
        assert (index.directory/'PR_DF.jsonl').is_file()
    finally:
        index.close()


def test_selector_index_published_payload_missing_disables_only_index(tmp_path):
    from trottertracks.rpe_selector_replay_index import SelectorReplayIndex

    index = SelectorReplayIndex(tmp_path, 'plan', 'validator', lambda *_: None)
    entry = dict(job='job', identity=['request', 'result', 'attempt', 'status'],
                 key=['candidate', [1]], validation='validation', route='route', answer={'value': 1})
    index.remember('PR_DF', entry)
    _, reference = index.lookup('PR_DF', 'job', entry['identity'])
    index.close()
    index.pending_path.write_text(json.dumps(reference)+'\n')
    index._payload_path('PR_DF').unlink()
    failures = []
    successor = SelectorReplayIndex(tmp_path, 'plan', 'validator',
                                   lambda report, error: failures.append(report))
    try:
        successor.recover_pending(lambda *_: True)
        successor.verify_all()
        assert failures == []
        assert successor.disabled and successor.pending_path.exists()
        assert successor.unverified == 1
        assert not successor.restart_hold_path
    finally:
        successor.close()


@pytest.mark.parametrize('fault', ['estale', 'busy', 'stale', 'exhausted'])
def test_selector_index_optional_audit_failure_is_not_a_stop(tmp_path, monkeypatch, fault):
    import errno
    from trottertracks import rpe_selector_replay_index as R
    from trottertracks.rpe_q3_store import QueueConnectionBusy
    monkeypatch.setattr(R, 'AUDIT_RETRY_DELAYS', (0, 0))
    failures = []
    index = R.SelectorReplayIndex(tmp_path, 'plan', 'validator', lambda *a: failures.append(a))
    entry = dict(job='job', identity=['request', 'result', 'attempt', 'status'], answer={'value':1})
    index.remember('PR_DF', entry)
    _, ref = index.lookup('PR_DF','job',entry['identity'])
    calls = []
    def verify(*_):
        calls.append(1)
        if fault=='estale' and len(calls)==1 or fault=='exhausted':
            raise OSError(errno.ESTALE, 'fixture')
        if fault=='busy' and len(calls)==1:
            raise QueueConnectionBusy('fixture')
        if fault=='stale':
            return R.STALE_IDENTITY
        return True
    try:
        assert index.verify_later(ref, verify)
        index.verify_all()
        assert not failures and index.error is None
        assert index.disabled == (fault=='exhausted')
        assert len(calls)==(3 if fault=='exhausted' else 1 if fault=='stale' else 2)
        if fault=='stale':
            assert index.lookup('PR_DF','job',entry['identity']) is None
        if fault=='exhausted':
            assert index.pending_path.exists()
            assert json.loads(index.unavailable_path.read_text())['kind']=='UNVERIFIED'
            assert not index.disabled_path.exists()
    finally:
        index.close()


def test_selector_index_handoff_cancels_backlog_and_successor_drains(tmp_path):
    import threading
    from trottertracks.rpe_selector_replay_index import SelectorReplayIndex
    first = SelectorReplayIndex(tmp_path, 'plan', 'validator', lambda *_: None)
    started, release = threading.Event(), threading.Event()
    seen = []
    def audit(method, record):
        seen.append(record['job'])
        started.set()
        assert release.wait(5)
        return {'job': record['job']}
    for i in range(3):
        entry = dict(job=str(i), identity=['request', 'result', str(i), 'status'], answer={'value': i})
        first.remember('PR_DF', entry)
        _, ref = first.lookup('PR_DF',str(i),entry['identity'])
        assert first.verify_later(ref,audit)
    assert started.wait(5)
    closer = threading.Thread(target=first.close)
    closer.start()
    # Wait for cancel_futures to take effect, then allow the only active audit to finish.
    deadline = time.monotonic()+5
    while not all(f.cancelled() for f in first.pending[1:]) and time.monotonic()<deadline:
        time.sleep(.01)
    release.set()
    closer.join(5)
    assert not closer.is_alive()
    assert seen==['0'] and first.pending_path.is_file()
    successor = SelectorReplayIndex(tmp_path, 'plan','validator',lambda *_: None)
    try:
        successor.recover_pending(audit,stamps_for=lambda refs:{('PR_DF','0'):{'job':'0'}})
        successor.verify_all()
        assert seen==['0','1','2']
        assert not successor.pending_path.exists()
    finally:
        successor.close()


def test_relative_kappa_is_a_one_way_round_override_on_the_same_plan(tmp_path, monkeypatch):
    from copy import deepcopy
    from trottertracks import rpe_pbs_offline as offline
    plan = independent_fixture(tmp_path/'run')
    unit = offline.pbs_units(plan)[0]
    fixed = offline.restrict_round(plan, offline.unit_members(plan, unit))
    fixed['hchain'] = plan['round']['hchain'] = dict(case_ids=['fixed-case'], adaptive_kappa=True)
    monkeypatch.setattr(offline, 'restrict_round', lambda *_: deepcopy(fixed))
    part = tmp_path/'independent-search/parts'/unit['id']
    part.mkdir(parents=True)
    profile = dict(host_id='pbs0', slots=4, dp_workers=2, root='/fixed', slot_policy={},
                   pbs=dict(worker_root=str(ROOT),worker_source='a'*40))
    offline.select_common_controller(profile)
    search = object.__new__(offline.OfflineSearch)
    search.plan, search.profile, search.independent, search.claim = plan, profile, True, None
    search.environment = {}
    search._entry = lambda: tmp_path/'entry.py'
    search._recover_fixed_input_failure = lambda *_: None
    search._controller_command = lambda _: ['artificial']
    search.popen = lambda *args, **kwargs: SimpleNamespace()
    assert search._start_part(part, unit, 4)
    old = read(part/'ROUND.json')
    rule = dict(version=1,relative_percent=5)
    profile['pbs']['adaptive_kappa_rule'] = rule
    assert search._start_part(part, unit, 4)
    new = read(part/'ROUND.json')
    assert new['hchain'].pop('adaptive_kappa_rule') == rule
    assert new == old and 'adaptive_kappa_rule' not in plan['round']['hchain']
    assert search._start_part(part, unit, 4)
    for later in (dict(rule,relative_percent=10),None):
        if later:
            profile['pbs']['adaptive_kappa_rule'] = later
        else:
            del profile['pbs']['adaptive_kappa_rule']
        with pytest.raises(ValueError,match='part inputs changed'):
            search._start_part(part, unit, 4)
