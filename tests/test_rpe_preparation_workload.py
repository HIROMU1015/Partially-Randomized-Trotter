"""Operational-scale tests only; no scientific provider is invoked."""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from trottertracks import rpe_df_price_flanks as df
from trottertracks import rpe_q3_resources as R
from trottertracks.rpe_optimizer_concurrent import DistributedExecutor
from trottertracks.rpe_preparation_artifacts import ArtifactCache


def request(tmp_path, *, q=10, outer=20, paths=4, axes=('X', 'Y'), system='fixture', source='rev'):
    context = dict(physical_candidate=dict(system=system, method='PR', formula='S2', q=q, prefix=2),
                   binding=dict(rank=7, basis='fixture', compiler='c', control='directional'),
                   structure=dict(event_count=q * outer))
    doc = dict(cells=[dict(m=0, request=dict(physical_context=context, axes=list(axes)), indices=list(range(paths)))])
    name = f'workspace/{q}-{outer}-{paths}-{len(axes)}-{system}/df_prices/INPUTS.json'
    p = tmp_path / name.removeprefix('workspace/')
    p.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(doc).encode(); p.write_bytes(raw)
    return dict(preparation=dict(controller_root=str(tmp_path), inputs={name: hashlib.sha256(raw).hexdigest()},
                                 stage='compile', provider='DF_CALIBRATION', source=dict(commit=source),
                                 parallel_df_price_axes=True))


def test_workload_scale_and_partial_observation(tmp_path):
    small = request(tmp_path); large = request(tmp_path, q=20, outer=40, paths=8)
    a, b = R.preparation_workload(small), R.preparation_workload(large)
    assert (a['path_units'], a['axis_jobs'], a['peak_units']) == (800, 8, 230)
    assert (b['path_units'], b['axis_jobs'], b['peak_units']) == (6400, 16, 860)
    sample = dict(workload=a, host='pbs', cpu_count=4, peak_rss_bytes=1000,
                  unique_event_bytes=6000, stored_path_units=600, elapsed_seconds=123, completed=False)
    estimate = R.preparation_forecast(large, [sample], cpu_count=8, host='pbs')
    assert estimate == dict(memory_bytes=11218, storage_bytes=64000)
    assert R.preparation_forecast(small, [sample], cpu_count=2)['memory_bytes'] == 750
    assert R.preparation_forecast(request(tmp_path, source='other'), [sample]) == {}
    assert R.preparation_forecast(request(tmp_path, system='other'), [sample]) == {}
    sample['completed'] = True
    assert R.preparation_forecast(large, [sample], cpu_count=4, host='pbs')['seconds'] > 123
    assert 'seconds' not in R.preparation_forecast(large, [sample], host='wsl')


def test_storage_budget_reserves_other_owners_without_blocking_independent_work():
    report = dict(storage=dict(used_bytes=40, limit_bytes=100))
    fits = DistributedExecutor._fits_preparation_storage
    assert fits(report, dict(storage_bytes=60))
    assert not fits(report, dict(storage_bytes=61))
    assert not fits(report, dict(storage_bytes=40), reserved=21)
    assert not fits(report, {}, reserved=60)  # unmeasured storage is not zero
    assert fits(report, {'storage_bytes':0}, reserved=60)  # exact declared zero
    assert not fits(dict(storage=dict(limit_bytes=100)), dict(storage_bytes=1))
    assert not fits(dict(storage=dict(used_bytes=10, limit_bytes=100, filesystem_free_bytes=20, filesystem_min_free_bytes=5)), dict(storage_bytes=16))


def test_resource_forecast_does_not_extrapolate_interpreter_overhead_across_scales():
    # Same event implementation, several orders of magnitude in workload.
    gib=2**30
    estimate=R._near_scale_envelope(231537,[(7,.96*gib),(9,.98*gib),(864678,223*gib)],margin=1.5)
    assert 70*gib < estimate < 120*gib
    assert R._near_scale_envelope(8,[(7,.96*gib),(9,.98*gib),(864678,223*gib)],margin=1.5)<3*gib
    assert R._near_scale_envelope(20,[(10,100)])==200


def test_streaming_event_digest_and_lossless_compact_document(tmp_path):
    document = dict(events=[[dict(phase={'real': -0.0, 'imag': 0.0}, ids=('X', 'λ'), order=2)] * 15],
                    seeds=[2, 3], laws=[{'a': 0.1}], conditional=False)
    expected = hashlib.sha256(json.dumps(document, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()
    assert df.streaming_digest(document) == expected
    assert df.streaming_digest(document['events']) == hashlib.sha256(json.dumps(document['events'], sort_keys=True,
        separators=(',', ':'), allow_nan=False).encode()).hexdigest()
    path = tmp_path / 'events_PRIVATE.json'
    def original(path, value):
        path.write_text(json.dumps(value, indent=2))
    df.compact_event_writer(original)(path, document)
    assert json.loads(path.read_text()) == json.loads(json.dumps(document))
    assert path.stat().st_size < len(json.dumps(document, indent=2).encode())
    with pytest.raises(FileExistsError):df.compact_event_writer(original)(path, document)


def test_artifact_capture_and_materialize_do_not_read_whole_files(tmp_path, monkeypatch):
    source = tmp_path / 'source'; source.mkdir(); data = source / 'evidence.json'
    data.write_bytes(b'raw evidence' * 100000)
    def fail(*args, **kwargs):raise AssertionError('whole file read')
    monkeypatch.setattr(Path, 'read_bytes', fail)
    cache = ArtifactCache(tmp_path / 'cache')
    manifest = cache.capture(source, ['evidence.json'])
    destination = tmp_path / 'destination'
    cache.materialize(manifest, destination)
    with (destination / 'evidence.json').open('rb') as stream:
        assert hashlib.file_digest(stream, 'sha256').hexdigest() == manifest['evidence.json']
    with (destination / 'evidence.json').open('ab') as stream:stream.write(b'changed')
    with pytest.raises(ValueError, match='Changed immutable input'):cache.materialize(manifest, destination)


def test_scale_classes_and_observation_do_not_double_count_axes(tmp_path):
    a = request(tmp_path/'controller', q=10, outer=20)
    b = request(tmp_path/'controller', q=30, outer=80)
    low = R.preparation_workload(a); high = R.preparation_workload(b)
    profile = dict(task_cpu_count=4)
    assert R.measured_resource_class(a, runtime=profile, preparation_detail=True, workload=low) != R.measured_resource_class(
        b, runtime=profile, preparation_detail=True, workload=high)
    assert R.measured_resource_class(a, runtime=profile, preparation_detail=True) == R.measured_resource_class(
        b, runtime=profile, preparation_detail=True)
    attempt = tmp_path/'attempt'; spec = a['preparation']; name = next(iter(spec['inputs']))
    fixed = attempt/name; fixed.parent.mkdir(parents=True)
    fixed.write_bytes((Path(spec['controller_root'])/name.removeprefix('workspace/')).read_bytes())
    path = fixed.parent/'calibration/acquisition/m0/p0';path.mkdir(parents=True)
    raw = path/'events_PRIVATE.json';raw.write_bytes(b'one shared file')
    for axis in ('X', 'Y'):
        axis_dir = path/('axes_'+axis);axis_dir.mkdir();(axis_dir/raw.name).hardlink_to(raw)
    (path/'SHARED_EVENTS.json').write_text('{}')
    obs = R.owned_preparation_observation(attempt, dict(request=a, job_id='job', attempt_id='attempt', request_sha256='hash'),
                                         profile, 12345)
    assert obs['unique_event_bytes'] == len(b'one shared file')
    assert obs['stored_path_units'] == 200
    assert obs['peak_rss_bytes'] == 12345


def test_paired_dictionary_uses_path_concurrency_and_matching_storage(tmp_path):
    legacy=request(tmp_path/'controller');paired=request(tmp_path/'controller')
    paired['preparation']['df_event_layout']='DICTIONARY_PAIRED_V1'
    old=R.preparation_workload(legacy);new=R.preparation_workload(paired)
    assert new['axis_jobs']==8 and new['path_workers']==4
    old_sample=dict(workload=old,cpu_count=8,peak_rss_bytes=10000,unique_event_bytes=10000,stored_path_units=200)
    new_sample=dict(workload=new,cpu_count=8,peak_rss_bytes=5000,unique_event_bytes=100,stored_path_units=200)
    assert R.preparation_forecast(paired,[old_sample],cpu_count=8)==dict(memory_bytes=7500,storage_bytes=40000)
    assert R.preparation_forecast(paired,[old_sample,new_sample],cpu_count=8)==dict(memory_bytes=7500,storage_bytes=400)
    assert R.preparation_forecast(legacy,[old_sample,new_sample],cpu_count=8)['storage_bytes']==40000
    assert R.preparation_forecast(legacy,[new_sample],cpu_count=8).get('storage_bytes') is None
    attempt=tmp_path/'attempt';spec=paired['preparation'];name=next(iter(spec['inputs']))
    fixed=attempt/name;fixed.parent.mkdir(parents=True);fixed.write_bytes((Path(spec['controller_root'])/name.removeprefix('workspace/')).read_bytes())
    path=fixed.parent/'calibration/acquisition/m0/p0/axes_XY';path.mkdir(parents=True)
    (path/'events_PRIVATE.json').write_bytes(b'paired codec')
    (path/'STRUCTURAL.json').write_text('{}')
    obs=R.owned_preparation_observation(attempt,dict(request=paired,job_id='j',attempt_id='a',request_sha256='sha'),dict(task_cpu_count=8),1000)
    assert obs['unique_event_bytes']==len(b'paired codec') and obs['stored_path_units']==200


def test_reversible_pbs_drain_keeps_deadline_and_process_stop():
    import threading
    import ast
    from trottertracks import rpe_pbs_worker
    # The bundled worker is imported under a zipapp-specific alias in production.
    bundled = Path(rpe_pbs_worker.__file__).with_name('_pipeline_pbs_worker.py')
    tree = ast.parse(bundled.read_text())
    function = next(x for c in tree.body if isinstance(c, ast.ClassDef) and c.name == 'AllocationWorker'
                    for x in c.body if isinstance(x, ast.FunctionDef) and x.name == '_sync_drain')
    namespace = {};exec(compile(ast.Module(body=[function], type_ignores=[]), str(bundled), 'exec'), namespace)
    for sync in (rpe_pbs_worker.AllocationWorker._sync_drain, namespace['_sync_drain']):
        worker = SimpleNamespace(stop=threading.Event(), remaining=lambda:100,
                                 draining=False, exit_reason=None, drain_seconds=20, minimum_task_seconds=10)
        sync(worker, {'stop':False,'pause':True}); assert worker.paused and not worker.draining
        sync(worker, {}); assert worker.paused
        sync(worker, {'stop':False,'pause':False}); assert not worker.paused and not worker.draining
        sync(worker, {'stop':True}); assert worker.draining
        sync(worker, {'stop':False,'pause':False}); assert worker.draining
        worker.remaining = lambda:10
        sync(worker, {'stop':False}); assert worker.draining
        assert worker.exit_reason == 'WALLTIME_ADMISSION_CUTOFF'
        worker.remaining = lambda:100
        sync(worker, {'stop':False}); assert worker.draining
        worker.stop.set();sync(worker, {'stop':False}); assert worker.draining


def test_probe_priority_matches_admitted_class_and_keeps_other_work():
    executor = DistributedExecutor.__new__(DistributedExecutor)
    executor.hosts = {'direct':{'resource_report':{'admitted_task_classes':['selected']}}}
    executor._fits_host_task_class = lambda host,row:row['kind']=='selected'
    rows = [dict(kind='other', job_id='a'),dict(kind='other',job_id='b'),dict(kind='selected',job_id='c')]
    assert [row['job_id'] for row in executor._prioritize_probe_classes('direct',rows,2,1)] == ['c','a']


def test_direct_inflight_offer_not_reused_by_other_or_late_poll():
    import time
    executor = DistributedExecutor.__new__(DistributedExecutor)
    current = time.monotonic()-5
    executor.hosts = {'direct':{'poll_started':current}, 'remote':{'poll_started':current}}
    executor.pbs_manager = None; executor.distributed = {'relay':{'workers':[{'host_id':'remote'}]}}
    assert executor._inflight_direct_offer('direct',current)
    assert not executor._inflight_direct_offer('direct',current-1)
    assert not executor._inflight_direct_offer('remote',current)
    executor.hosts['direct']['poll_started']=current-20
    assert not executor._inflight_direct_offer('direct',current-20)


def test_cached_artifact_rehashes_only_after_inode_metadata_change(tmp_path, monkeypatch):
    import hashlib
    from trottertracks import rpe_preparation_artifacts as A
    data=b'fixed artifact'; sha=hashlib.sha256(data).hexdigest(); cache=A.ArtifactCache(tmp_path)
    path=cache.path(sha);path.parent.mkdir();path.write_bytes(data)
    import time
    time.sleep(1.05)  # do not cache a just-written inode within one FS clock tick
    original=A.file_digest; reads=[]
    def counted(p):reads.append(p);return original(p)
    monkeypatch.setattr(A,'file_digest',counted)
    assert not cache.missing([sha]) and not cache.missing([sha]) and len(reads)==1
    path.write_bytes(b'different data')
    import pytest
    with pytest.raises(ValueError,match='Corrupt'):
        cache.missing([sha])
    assert len(reads)==2
    path.unlink(); assert cache.missing([sha])==[sha]
    path.write_bytes(data);assert not cache.missing([sha]) and len(reads)==3


def test_controller_metadata_lanes_follow_memory_and_cpu_allowance():
    from trottertracks.rpe_q3_resources import controller_metadata_workers
    gib=1024**3
    base={'allowed_cpu_count':32,'machine_mem_available_bytes':30*gib}
    assert controller_metadata_workers(concurrent_producers=3,snapshot=base)==5
    assert controller_metadata_workers(concurrent_producers=3,snapshot=dict(base,machine_mem_available_bytes=6*gib))==1
    assert controller_metadata_workers(concurrent_producers=3,snapshot=dict(base,remaining_group_memory_bytes=12*gib))==2
    assert controller_metadata_workers(concurrent_producers=3,snapshot=dict(base,allowed_cpu_count=2))==2


def test_preparation_telemetry_ack_only_after_durable_write(tmp_path, monkeypatch):
    import threading
    from trottertracks import rpe_q3_coordinator as Q
    ex = object.__new__(DistributedExecutor)
    ex.preparation_observation_lock = threading.Lock()
    ex.preparation_observations = {}
    ex.preparation_observations_path = tmp_path/'observations.json'
    ex.distributed = {}; ex.pbs_manager = None
    row = dict(job_id='job', attempt_id='attempt', host_id='host',request_sha256='fixed',request=request(tmp_path))
    ex.store = SimpleNamespace(rows_for=lambda jobs:{'job':row})
    sample = dict(job_id='job',attempt_id='attempt',request_sha256='fixed',completed=True,elapsed_seconds=1.,peak_rss_bytes=100)
    report = dict(preparation_observations=[sample])
    publish=Q.atomic_json
    with monkeypatch.context() as patcher:
        def fail(*args): raise OSError('synthetic write error')
        patcher.setattr(Q,'atomic_json',fail)
        with pytest.raises(OSError): ex._learn_preparation_resources('host',report)
    assert ex.preparation_observations == {} and ex._preparation_observation_ack('host',report)=={}
    ex._learn_preparation_resources('host',report)
    assert ex.preparation_observations_path.is_file()
    assert ex._preparation_observation_ack('host',report)=={'attempt':Q.digest(sample)}
    assert ex._preparation_observation_ack('other',report)=={}
    assert ex._preparation_observation_ack('host',dict(preparation_observations=[dict(sample,peak_rss_bytes=101)]))=={}

def test_unmodelled_completed_pf_observation_is_acknowledged_without_rescanning(tmp_path, monkeypatch):
    import threading
    from trottertracks import rpe_q3_coordinator as Q, rpe_q3_resources as R
    ex=object.__new__(DistributedExecutor)
    ex.preparation_observation_lock=threading.Lock()
    ex.preparation_observations={}
    ex.preparation_observations_path=tmp_path/'observations.json'
    ex.distributed={};ex.pbs_manager=None
    row=dict(job_id='job',attempt_id='attempt',host_id='host',request_sha256='fixed',
             request={'preparation':{'provider':'PF_SIGNALS','stage':'signal'}})
    seen=[]
    ex.store=SimpleNamespace(rows_for=lambda jobs:seen.append(list(jobs)) or {'job':row})
    monkeypatch.setattr(R,'preparation_workload',lambda *a,**k:None)
    sample=dict(job_id='job',attempt_id='attempt',request_sha256='fixed',completed=True,
                elapsed_seconds=5.,peak_rss_bytes=100,physical_host='node')
    report=dict(preparation_observations=[sample])
    assert ex._preparation_observation_ack('host',report)=={}
    ex._learn_preparation_resources('host',report)
    assert ex.preparation_observations['attempt']['workload']=={}
    assert ex._preparation_observation_ack('host',report)=={'attempt':Q.digest(sample)}
    seen.clear()
    ex._learn_preparation_resources('host',report)
    assert ex._preparation_observation_ack('host',report)=={'attempt':Q.digest(sample)}
    assert not seen


def test_observation_delta_replays_without_full_snapshot_rewrite(tmp_path):
    from trottertracks.rpe_q3_resources import save_observation_delta, load_observation_deltas
    path=tmp_path/'observations.json'
    base=dict(a={'attempt_id':'a','peak_rss_bytes':1})
    save_observation_delta(path,base,base)
    old=path.read_bytes()
    new=dict(a={'attempt_id':'a','peak_rss_bytes':2})
    save_observation_delta(path,new,new)
    assert path.read_bytes()==old
    assert list(load_observation_deltas(path))==list(new.values())
    with path.with_suffix('.jsonl').open('ab') as stream:stream.write(b'{incomplete')
    last=dict(a={'attempt_id':'a','peak_rss_bytes':3})
    save_observation_delta(path,last,last)
    assert list(load_observation_deltas(path))==[new['a'],last['a']]


def test_artifact_inventory_reuses_unchanged_shard_and_sees_external_changes(tmp_path,monkeypatch):
    import hashlib
    from trottertracks.rpe_preparation_artifacts import ArtifactCache
    cache=ArtifactCache(tmp_path/'cache')
    first=hashlib.sha256(b'first').hexdigest();second=hashlib.sha256(b'second').hexdigest()
    path=cache.path(first);path.parent.mkdir(parents=True);path.write_bytes(b'first')
    assert cache.hashes()==[first]
    with monkeypatch.context() as patcher:
        from trottertracks import rpe_preparation_artifacts
        patcher.setattr(rpe_preparation_artifacts.time,'time_ns',lambda:path.parent.stat().st_ctime_ns+2_000_000_000)
        scan = rpe_preparation_artifacts.os.scandir
        def check_root(directory):
            assert Path(directory) == cache.root, 'unchanged shard rescanned'
            return scan(directory)
        patcher.setattr(rpe_preparation_artifacts.os, 'scandir', check_root)
        assert cache.hashes()==[first]
    added=cache.path(second);added.parent.mkdir(parents=True,exist_ok=True);added.write_bytes(b'second')
    assert cache.hashes()==sorted([first,second])
    path.unlink();assert cache.hashes()==[second]


def test_inventory_preserves_file_links_and_skips_disappearing_entries(tmp_path,monkeypatch):
    from contextlib import nullcontext
    import os
    cache = ArtifactCache(tmp_path)
    shard = tmp_path/'aa'
    shard.mkdir()
    regular = shard/('a'*64)
    regular.touch()
    (shard/('b'*64)).symlink_to(regular)
    (shard/('c'*64)).symlink_to(shard/'missing')
    (shard/('d'*64)).mkdir()
    (shard/('e'*64)).symlink_to(shard/('d'*64))
    (shard/('f'*63)).touch()
    loop = shard/('f'*64)
    loop.symlink_to(loop)
    expected = sorted(p.name for p in shard.iterdir() if len(p.name)==64 and p.is_file())
    assert expected == ['a'*64, 'b'*64]
    assert cache.hashes() == expected
    cache = ArtifactCache(tmp_path)
    scan = os.scandir
    def removed(*,follow_symlinks):
        assert not follow_symlinks
        raise FileNotFoundError()
    def racing(path):
        if Path(path) != shard:
            return scan(path)
        with scan(path) as entries:
            return nullcontext([SimpleNamespace(name='0'*64,is_file=removed), *entries])
    monkeypatch.setattr(os,'scandir',racing)
    original = Path.is_file
    def link_only(path):
        assert path.is_symlink(), 'regular files should use d_type'
        return original(path)
    monkeypatch.setattr(Path,'is_file',link_only)
    assert cache.hashes() == expected


def test_forecast_updates_only_changed_group_and_matches_full_rebuild(tmp_path):
    a=request(tmp_path,system='a');b=request(tmp_path,system='b')
    samples=[dict(attempt_id='a',workload=R.preparation_workload(a),peak_rss_bytes=100,cpu_count=2,host='local'),
             dict(attempt_id='b',workload=R.preparation_workload(b),peak_rss_bytes=200,cpu_count=2,host='local')]
    index=R.PreparationForecastIndex(samples)
    changed=dict(samples[0],peak_rss_bytes=300)
    updated=index.with_updates([changed]);full=R.PreparationForecastIndex([changed,samples[1]])
    unchanged=R._forecast_group(samples[1]['workload'])
    assert updated.group_caches[unchanged] is index.group_caches[unchanged]
    for item in (a,b):assert updated.forecast(item,cpu_count=2,host='local')==full.forecast(item,cpu_count=2,host='local')

def test_local_preparation_upload_links_cas_without_base64(tmp_path):
    from trottertracks.rpe_q3_worker import Worker
    from trottertracks.rpe_preparation_artifacts import worker_cache
    central=ArtifactCache(tmp_path/'central')
    profile=dict(work_dir=str(tmp_path/'worker'),central_artifact_cache_directory=str(central.root))
    cache=worker_cache(profile)
    raw=b'fixed output';sha=hashlib.sha256(raw).hexdigest()
    source=tmp_path/'output';source.write_bytes(raw);cache.put_file(source,sha)
    attempt=tmp_path/'attempt';attempt.mkdir()
    (attempt/'OUTCOME.json').write_text(json.dumps({'artifacts':{'result':sha}}))
    endpoints=[]
    def post(path,payload):
        endpoints.append(path)
        assert path=='/v1/artifacts/missing'
        return {'missing':central.missing(payload['hashes'])}
    worker=SimpleNamespace(profile=profile,_post=post)
    Worker._upload_artifacts(worker,attempt,{'request':{'route':{'kind':'preparation'},'preparation':{}}})
    assert central.path(sha).samefile(cache.path(sha))
    assert endpoints==['/v1/artifacts/missing']*2


def test_capture_hashes_while_copying_and_keeps_workspace_private(tmp_path, monkeypatch):
    from trottertracks import rpe_preparation_artifacts as A
    source=tmp_path/'source';source.mkdir();file=source/'raw';raw=b'fixture'*1000;file.write_bytes(raw)
    cache=A.ArtifactCache(tmp_path/'cache');sha=hashlib.sha256(raw).hexdigest()
    # The first installation must not reread the workspace or staged copy.
    with monkeypatch.context() as patch:
        patch.setattr(A,'file_digest',lambda path: (_ for _ in ()).throw(AssertionError('redundant hash')))
        assert cache.capture(source,['raw'])=={'raw':sha}
    file.write_bytes(b'changed workspace')
    assert cache.path(sha).read_bytes()==raw
    assert not file.samefile(cache.path(sha))
    wrong=hashlib.sha256(b'another file').hexdigest()
    import pytest
    with pytest.raises(ValueError,match='Captured artifact changed'):
        cache.put_file(file,wrong)
    assert not cache.path(wrong).exists()


def test_acknowledge_foreign_terminal_telemetry_without_adopting_result():
    from trottertracks.rpe_optimizer_concurrent import DistributedExecutor
    from trottertracks.rpe_q3_coordinator import digest
    from types import SimpleNamespace
    completed=dict(job_id='old',attempt_id='old-attempt',request_sha256='fixed',completed=True)
    owner=dict(job_id='live',attempt_id='live-attempt',request_sha256='same',completed=True)
    executor=SimpleNamespace(preparation_observations={},store=SimpleNamespace(rows_for=lambda jobs:{
        'live':{'host_id':'host','attempt_id':'live-attempt'}}))
    assert DistributedExecutor._preparation_observation_ack(executor,'host',{'preparation_observations':[completed,owner]})=={'old-attempt':digest(completed)}
    assert executor.preparation_observations=={}


def test_independent_observation_writer_does_not_wait_for_fsync_and_drains_latest(tmp_path, monkeypatch):
    import threading
    from trottertracks import rpe_q3_coordinator as Q
    ex=object.__new__(DistributedExecutor)
    ex.state=SimpleNamespace(cv=threading.Condition(), closed=False, failure=None)
    ex.distributed={'independent_local_search':True,'execution_hosts':['local']}
    ex.pbs_manager=None
    ex.preparation_observation_lock=threading.Lock()
    ex.preparation_observations={}
    ex.preparation_observations_path=tmp_path/'observations.json'
    ex.log=lambda **kw: None
    row=dict(job_id='job',attempt_id='attempt',host_id='local',request_sha256='fixed',
             request=request(tmp_path))
    ex.store=SimpleNamespace(rows_for=lambda jobs:{'job':row})
    first=dict(job_id='job',attempt_id='attempt',request_sha256='fixed',
               completed=False,peak_rss_bytes=100)
    final=dict(first,completed=True,elapsed_seconds=1.,peak_rss_bytes=200)
    entered,release=threading.Event(),threading.Event()
    save=R.save_observation_delta
    calls=[]
    def delayed(*args):
        calls.append(args[2])
        if len(calls)==1:
            entered.set()
            assert release.wait(5)
        save(*args)
    monkeypatch.setattr(R,'save_observation_delta',delayed)
    report=lambda sample:dict(preparation_observations=[sample])
    try:
        ex._schedule_preparation_observations('local',report(first))
        assert entered.wait(5)
        ex._schedule_preparation_observations('local',report(dict(first,peak_rss_bytes=150)))
        ex._schedule_preparation_observations('local',report(final))
        assert ex._preparation_observation_ack('local',report(final))=={}
        assert len(calls)==1
        with ex.state.cv: ex.state.closed=True
    finally:
        release.set()
        ex._finish_preparation_observations()
    assert len(calls)==2
    assert ex._preparation_observation_ack('local',report(final))=={'attempt':Q.digest(final)}
    assert list(R.load_observation_deltas(ex.preparation_observations_path))[-1]['peak_rss_bytes']==200


def test_observation_journal_fsyncs_directory_only_on_creation(tmp_path, monkeypatch):
    import os
    import stat
    path=tmp_path/'observations.json'
    base={'a':{'attempt_id':'a','peak_rss_bytes':1}}
    R.save_observation_delta(path,base,base)
    sync=os.fsync
    calls=[]
    def observe(fd):
        calls.append(stat.S_ISDIR(os.fstat(fd).st_mode))
        sync(fd)
    monkeypatch.setattr(os,'fsync',observe)
    for peak,expected in [(2,[False,True]),(3,[False])]:
        data={'a':dict(base['a'],peak_rss_bytes=peak)}
        calls.clear()
        R.save_observation_delta(path,data,data)
        assert calls==expected


def test_independent_observation_handoff_does_not_wait_for_the_optimizer_condition(tmp_path):
    import threading
    ex=object.__new__(DistributedExecutor)
    ex.state=SimpleNamespace(cv=threading.Condition(), closed=False, failure=None)
    ex.distributed={'independent_local_search':True,'execution_hosts':['local']}
    ex.pbs_manager=None
    ex.preparation_observation_schedule_lock=threading.Lock()
    learned=threading.Event()
    ex._learn_preparation_resources=lambda host, report: learned.set()
    ex.log=lambda **kw: None
    sample=dict(job_id='job',attempt_id='attempt',request_sha256='fixed',peak_rss_bytes=100)
    done=threading.Event()
    with ex.state.cv:  # e.g. a long live-ready snapshot holds the condition
        worker=threading.Thread(target=lambda: (
            ex._schedule_preparation_observations('local',dict(preparation_observations=[sample])),done.set()))
        worker.start()
        assert done.wait(5)
    assert learned.wait(5)
    ex._finish_preparation_observations()
    worker.join(5)
