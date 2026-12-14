"""Faults in common PBS preparation and release paths, with artificial inputs only."""
from base64 import b64encode
from contextlib import nullcontext
from copy import deepcopy
from collections import UserDict
import hashlib
import json
import math
from pathlib import Path
import sys
from threading import Event
from time import monotonic
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

import rpe_pbs_file_assignment as assignment
import test_rpe_hchain_leaf_reuse as leaf_fixtures
import test_rpe_pbs_file_assignment as release_fixtures
from rpe_hchain_preparation_reuse import reuse_prior_leaves
from run_rpe_hchain_preparation import publish_preparation
from test_rpe_hchain_price_reissue import fixture as price_queue
from test_rpe_hchain_price_reissue import CAPABILITY_FAILURE
from test_rpe_pbs_settle_preparations import attempt as compile_attempt
from trottertracks import rpe_hchain_science_versions as science_versions
from trottertracks import rpe_local_audit_pilot as pressure
from trottertracks import rpe_pbs_pending_q3 as handoff
from trottertracks import rpe_q3_worker as worker
from trottertracks.rpe_hchain_price_lowering import price_fixed_pr
from trottertracks.rpe_optimizer_concurrent import DistributedExecutor
from trottertracks.rpe_preparation_queue import normalize_preparation_request
from trottertracks.rpe_preparation_worker import check_required_adapter, select_preparation_profile
from trottertracks.rpe_q3_store import JobStore, digest


@pytest.fixture
def published_bytes(tmp_path):
    path = tmp_path / 'already-published.json'
    saved = b'{"source":"fixed","result":[1,2]}\n'
    path.write_bytes(saved)
    yield path
    assert path.read_bytes() == saved


def count_events(store, job, event):
    return sum(e['job_id'] == job and e['event'] == event for e in store.events())


def complete_price(fixture, job, store_request):
    fixture.finish(job)
    raw = (fixture.run / 'jobs/PREPARATION:compile' / job / 'OUTCOME.json').read_bytes()
    publish_preparation(fixture.executor, job, fixture.run)
    leaf = fixture.run / 'prices/physical-0.json'
    assert leaf.read_bytes() == b'synthetic-price'
    publish_preparation(fixture.executor, job, fixture.run)
    assert leaf.read_bytes() == b'synthetic-price'
    assert count_events(fixture.store, job, 'ACCEPT') == count_events(fixture.store, job, 'ADOPT') == 1
    saved = fixture.store.row(job)
    assert saved['request'] == store_request
    assert (fixture.run / 'jobs/PREPARATION:compile' / job / 'OUTCOME.json').read_bytes() == raw


def check_price_adapter(fixture, request):
    base = fixture.executor.distributed['local_worker']
    profile = select_preparation_profile(base, request)
    check_required_adapter(request['preparation'], profile.get('preparation_adapter_manifest'), base)


def test_pending_price_adapter_change_preserves_request_identity(price_queue, published_bytes):
    f = price_queue
    current = f.make()
    old = deepcopy(current)
    old.pop('request_id')
    adapter_file = 'src/trottertracks/rpe_hchain_price_lowering.py'
    old['preparation']['required_adapter_files'][adapter_file] = 'c'*64
    job = f.reserve(old)
    assert job != current['request_id']
    row = f.store.row(job)
    request = row['request']
    assert request['preparation']['scientific_job_sha256'] == current['preparation']['scientific_job_sha256']
    assert request['original_contract'] == current['original_contract']
    assert request['preparation']['source'] == current['preparation']['source']
    assert f.store.preparation_science_owner(current, row['contract']) == job
    check_price_adapter(f, request)
    complete_price(f, job, request)
    assert f.store.preparation_science_owner(current, row['contract']) == job
    assert sum(e['event'] == 'ADOPT' for e in f.store.events()) == 1


def test_changed_scientific_output_reissues_with_append_only_lineage(price_queue, tmp_path, published_bytes):
    f = price_queue
    old = f.make()
    job = old['request_id']
    check_price_adapter(f, old)
    profile = f.executor.distributed['local_worker']['common_preparation_adapter']
    original_root = Path(profile['preparation_adapter_root'])
    next_root = tmp_path/'synthetic-adapter'
    old_files = old['preparation']['required_adapter_files']
    versions = dict(science_versions.OUTPUT_VERSIONS, compile=old['preparation']['output_versions']['compile']+1)
    # Make a self-consistent release containing a new science declaration
    # and fresh file hashes, just as an ordinary version change would.
    files = {}
    for relative in old_files:
        contents = ((original_root/relative).read_bytes() if relative != science_versions.VERSION_SOURCE
                    else f'OUTPUT_VERSIONS = {versions!r}\n'.encode())
        dest = next_root/relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(contents)
        files[relative] = hashlib.sha256(contents).hexdigest()
    profile.update(preparation_adapter_root=str(next_root),
                   preparation_adapter_manifest=dict(commit='d'*40, files=files, output_versions=versions))
    current = f.make()
    check_price_adapter(f, current)
    assert old_files != current['preparation']['required_adapter_files']
    assert old['preparation']['scientific_job_sha256'] != current['preparation']['scientific_job_sha256']
    with pytest.raises(ValueError, match='requested common capability'):
        check_price_adapter(f, old)
    record = dict(request=old, decision={'eligible_host_ids': []}, failures={'local': CAPABILITY_FAILURE})
    saved = deepcopy(record)
    f.pending[job] = record
    f.initialize()
    f.wave()
    f.wave()
    assert count_events(f.store, job, 'ASSIGN') == count_events(f.store, job, 'ADOPT') == 0
    assert record == saved
    new, = f.submitted
    assert new != job
    request = f.store.row(new)['request']
    assert request['original_contract'] == old['original_contract']
    assert request['preparation']['source'] == old['preparation']['source']
    assert request['preparation']['output_versions'] == current['preparation']['output_versions']
    assert any(link['job_id'] == job for link in request['preparation']['reissued_preparation'])
    archived, = [event for event in f.events if event['event'] == 'HCHAIN_PRICE_PREPARATION_RETIRED_READINESS']
    assert archived['saved_readiness'] == saved
    complete_price(f, new, request)
    assert sum(e['event'] == 'ADOPT' for e in f.store.events()) == 1


@pytest.mark.parametrize('roundoff', [True, False], ids=['two-ulps', 'material-difference'])
def test_price_lambda_fault_preserves_fixed_inputs(roundoff, published_bytes):
    reference = 4.25
    observed = math.nextafter(math.nextafter(reference, math.inf), math.inf) if roundoff else reference + 1e-8
    rebuilt = SimpleNamespace(rte_preparation=SimpleNamespace(symbolic_tail=SimpleNamespace(lambda_r=observed)),
                              extracted_identity_coefficient=.5)
    state = SimpleNamespace(preparations={1: rebuilt}, tails={'1': {'lambda_R': reference, 'scalar': .5}},
                            prices={'1': 'fixed'}, ham=SimpleNamespace(constant=1.))
    cell = dict(id='fixed', prefix=1, method='PR')
    fixed = deepcopy((state, cell))
    calls = []

    def compile_stub(state, cell, index, cohort, scalar):
        calls.append((cell['id'], index, cohort, scalar))
        return {'counts': {'rz': 14}}

    def price():
        return price_fixed_pr(state, cell, 0, 'fixed-cohort', native_price=compile_stub, lowering=nullcontext())

    if roundoff:
        assert price() == {'counts': {'rz': 14}, 'price_input_source': 'fixed'}
        assert calls == [('fixed', 0, 'fixed-cohort', 1.5)]
    else:
        with pytest.raises(ValueError, match='tail differs from the fixed signal/price input'):
            price()
        assert calls == []
    assert (state, cell) == fixed


def test_handoff_retarget_preserves_stop_and_existing_owner(tmp_path, monkeypatch, published_bytes):
    # Exercise the actual assignment command with its existing synthetic keeper.
    # The fixture checks the original STOP, existing PBS reservation, and the
    # idempotence of retarget retries through successor attachment.
    release_fixtures._check_release_update(tmp_path, monkeypatch, ['local'], False, retarget=True)


def test_foreign_owner_and_changed_receipt_are_rejected(compile_attempt, published_bytes):
    store, job, attempt, sha, request, _, _, _ = compile_attempt
    accepted = hashlib.sha256(published_bytes.read_bytes()).hexdigest()
    changed = hashlib.sha256(b'changed retransmission').hexdigest()
    complete = dict(outcome_status='PREPARATION_COMPLETE')
    with pytest.raises(ValueError, match='different execution host/attempt'):
        store.complete_hashed('other-owner', job, attempt, sha, accepted, **complete)
    with pytest.raises(ValueError, match='request hash mismatch'):
        store.complete_hashed('local', job, attempt, '0' * 64, accepted, **complete)
    store.update('local', job, attempt, 'RUNNING')
    assert store.complete_hashed('local', job, attempt, sha, accepted, **complete)
    assert store.adopt(job)
    with pytest.raises(ValueError, match='Duplicate completion changed artifacts'):
        store.complete_hashed('local', job, attempt, sha, changed, **complete)
    _, duplicate = store.complete_hashed('local', job, attempt, sha, accepted, **complete)
    assert duplicate
    assert not store.adopt(job)
    assert count_events(store, job, 'ACCEPT') == count_events(store, job, 'ADOPT') == 1
    row = store.row(job)
    assert row['request'] == request and row['request_sha256'] == sha and row['completion_sha256'] == accepted
    assert row['attempt_id'] == attempt and row['host_id'] == 'local'


def test_demanded_preparation_readiness_is_bounded(tmp_path, published_bytes):
    ex = object.__new__(DistributedExecutor)
    ex.store = JobStore(tmp_path / 'queue.sqlite3')
    pending = {}
    for i in range(30_000):
        job = f'held-{i:05}'
        request = dict(request_id=job, preparation=dict(stage='audit', source={'commit': 'fixed'}))
        pending[job] = dict(request=request, decision={'request_sha256': digest(request), 'eligible_host_ids': []},
                            failures={'local': 'old profile mismatch'})
    ex.store.save_preparation_readiness(pending)
    demand = list(pending)[-100:]
    class CountedReadiness(UserDict):
        reads = 0
        def __getitem__(self, key):
            self.reads += 1
            return super().__getitem__(key)
        def __iter__(self):
            for key in self.data:
                self.reads += 1
                yield key
        def copy(self):
            self.reads += len(self)
            return self.data.copy()

    ex.preparation_pending = CountedReadiness(pending)
    ex.preparation_probe_offsets = {'local': len(pending) - len(demand)}
    ex.state = SimpleNamespace(queue_feedback={'local': {'audit_prefetch_jobs': demand}})
    ex.distributed = {}
    ex._preparation_probe_targets = lambda: {'local'}
    ex._native_readiness_enabled = lambda host: False
    ex._host_supports_stage = lambda host, request: True
    ex._pending_preparation_assignment = lambda record, host: record['request']
    ledger_reads = []
    read_states = ex.store.preparation_states
    def counted_states(ids):
        ledger_reads.extend(ids)
        return read_states(ids)
    ex.store.preparation_states = counted_states
    ready = ex._pending_preparation_challenges('local', len(demand), max_challenges=len(demand))
    assert [row['request_id'] for row in ready] == demand
    assert all(digest(row) == pending[row['request_id']]['decision']['request_sha256'] for row in ready)
    assert len(ex.preparation_pending) == 30_000
    assert not ex.store.events()
    assert set(ledger_reads) <= set(demand)
    assert ex.preparation_pending.reads + len(ledger_reads) <= 4 * len(demand)


@pytest.fixture
def draining_compile(request, tmp_path, monkeypatch):
    stage = getattr(request, 'param', 'compile')
    run, output, prepared = release_fixtures.prepare(tmp_path, monkeypatch)
    plan = assignment.read(run/'PBS_PARTITION_PLAN.json')
    _, _, packets = assignment.selected_packets(output)
    monkeypatch.setattr(assignment, 'on_compute_node', lambda: None)
    put = release_fixtures.put
    update = dict(worker_source='b'*40, worker_root='/fixed/next', handoff_completed_q3=True,
                  handoff_completed_preparations=True)
    for i, (host, _, _, spec, root) in enumerate(packets):
        allocation = root/'allocations'/spec['token']
        put(allocation/'SPEC.json', spec)
        put(allocation/'PILOT.json', dict(managed_host=host, token=str(i)*32))
        put(allocation/'SESSION_START.json', dict(job_id=f'{i}.fixture', epoch=1))
        put(allocation/'ALLOCATION.json', dict(job_id=f'{i}.fixture'))
        put(allocation/'SESSION_END.json', dict(reason='WORKER_EXIT', returncode=0, epoch=2))
        put(allocation/'CONTROL.json', dict(stop=True, transport_release_update=update))
        put(allocation/'STATE.json', dict(state='EXITED', exit_reason='CONTROLLER_STOP_DRAIN',
                                            source_sha='a'*40, clock_id='clock', job_id=f'{i}.fixture'))
        if i == 0:
            first = allocation
    plan_path = Path(spec['profile']['pbs']['offline_plan']['path'])
    put(plan_path, plan)
    fixed_plan = plan_path.read_bytes()
    part = root/'independent-search'/'parts'/plan['packages'][0]['id']
    part.mkdir(parents=True)
    (part/'OWNER.lock').touch()
    (part/'FAST_DRIVER.lock').touch()
    put(part/'STOP_REQUESTED.json', dict(reason='PBS_BLOCK_HANDOFF', release_update=dict(source='b'*40)))
    put(part/'ROUND.json', dict(executor=dict(distributed=dict(preparation=dict(budgets={stage:'UNLIMITED'})))))
    monkeypatch.setattr(assignment, 'request_release_drain', lambda *a, **kw: None)  # controls already published
    put(part/'distributed/ENDPOINT.json', dict(pid=123))
    put(part/'distributed/LOCAL_WORKER_EXIT.json',
        dict(reason='RELEASE_PENDING_Q3_HANDOFF', returncode=0, controller_pid=123))

    store = JobStore(part/'distributed/QUEUE.sqlite3')
    request = normalize_preparation_request(dict(route={'kind': 'preparation'}, method='HCHAIN',
        preparation=dict(stage=stage, provider='HCHAIN_SCOPED', artificial=True, outputs=['leaf.json'],
                         source={'commit': 'c'*40, 'files': {}})))
    job = request['request_id']
    method = 'PREPARATION:'+stage
    assert store.reserve(method, job, request, 'UNLIMITED', True)
    row, = store.claim('local', 1)
    token, sha = row['attempt_id'], row['request_sha256']
    store.update('local', job, token, 'RUNNING')
    request_path = part/'jobs'/method/job/'REQUEST.json'
    put(request_path, request)
    leaf = part/'worker'/job/token
    identity = dict(job_id=job, attempt_id=token, request_sha256=sha)
    work = dict(identity, request=request)
    release = dict(allocation=str(first), token=first.name, pbs_job_id='0.fixture',
                   clock_id='clock', source='a'*40, successor='b'*40, preparations=True)
    put(leaf/'ASSIGNMENT.json', work)
    put(leaf/'WORKER_PROFILE.json', dict(host_id='local', local_result_manifest=True))
    (part/'worker/WORKER.lock').touch()
    put(leaf/'PBS_ATTEMPT_OWNER.json', dict(identity, allocation_dir=str(first), token=first.name,
                                          pbs_job_id='0.fixture', clock_id='clock', supervisor_pid=987))
    put(leaf/'SUPERVISOR_STARTED.json', {'pid':987})
    (leaf/'WORKER_PROCESS.lock').touch()
    monkeypatch.setattr(worker, 'supervisor_session_ended', lambda _: True)

    def completed():
        store.update('local', job, token, 'COMPLETED_PENDING_TRANSFER')
        put(leaf/'WORKER_STATE.json', dict(state='COMPLETED_PENDING_TRANSFER', detail={}))
        put(leaf/'PROCESS_RETURN.json', dict(returncode=0, signal=None))
        put(leaf/'PREPARATION_RECEIPT.json', dict(returncode=0, signal=None, source=request['preparation']['source']))
        put(leaf/'ARTIFACT_MANIFEST.json', {})
        put(leaf/'OUTCOME.json', dict(request_id=job, request_sha256=sha, stage=stage,
            source_manifest=request['preparation']['source'], status='PREPARATION_COMPLETE', artifacts={}))

    spool = object.__new__(worker.Worker)
    spool.records = {leaf: work}
    spool._terminal_resources = {}

    nodefile = tmp_path/'fixture-nodes'
    nodefile.write_text(assignment.socket.gethostname()+'\n')
    def inventory():
        with monkeypatch.context() as environment:
            environment.setenv('PBS_JOBID', '0.fixture')
            environment.setenv('PBS_NODEFILE', str(nodefile))
            return assignment.drain_and_inventory(plan_path, prepared['sessions'], update)

    yield SimpleNamespace(**locals())
    assert plan_path.read_bytes() == fixed_plan
    assert assignment.read(request_path) == request
    assert store.row(job)['request'] == request
    assert count_events(store, job, 'ADOPT') <= 1


def test_completed_compile_can_leave_old_worker_and_be_adopted_once(draining_compile, monkeypatch, published_bytes):
    f = draining_compile
    f.completed()
    original = (f.leaf/'OUTCOME.json').read_bytes()
    start = monotonic()
    assert f.spool.pending()
    assert not f.spool.pending(handoff=f.release)
    monkeypatch.setenv('PBS_JOBID', f.release['pbs_job_id'])
    monkeypatch.setenv('RPE_PBS_Q3_ALLOCATION_DIR', f.release['allocation'])
    monkeypatch.setattr(worker.PBSAttempt, 'independent_worker_part', lambda _: f.part)
    monkeypatch.setattr(worker, 'event', lambda *args, **kwargs: None)
    closed = []
    ticks = []

    def tick(*, acquire):
        ticks.append(acquire)
        assert ticks == [False], 'old worker kept polling while a clean receipt could be handed off'

    f.spool.tick = tick
    f.spool.work = f.part/'worker'
    f.spool.host_id = 'local'
    f.spool.profile = dict(host_id='local', local_result_manifest=True)
    f.spool.stop = Event()
    f.spool.poll_seconds = .001
    f.spool.lock = SimpleNamespace(close=lambda: closed.append(True))
    f.spool._reap_supervisors = lambda: None
    f.spool.run(drain=True)
    assert closed == [True] and ticks == [False]
    receipt = worker.read(f.leaf/handoff.MARKER)
    report = f.inventory()
    assert report['status'] == 'PASS'
    delivery, = assignment.pending_q3_deliveries(report)[f.part.name]
    assert delivery['completion_sha256'] == receipt['completion_sha256']
    assert monotonic() - start < 3

    # The successor verifies and adopts the original receipt under the same
    # owner, without replacing the old result or claiming the work again.
    proof = handoff.verify(f.part, f.store.row(f.job), sessions={f.release['token']}, update=f.update)
    assert proof['completion_sha256'] == delivery['completion_sha256']
    args = ('local', f.job, f.token, f.sha, proof['completion_sha256'])
    _, repeated = f.store.complete_hashed(*args, outcome_status='PREPARATION_COMPLETE')
    assert not repeated and f.store.adopt(f.job)
    _, repeated = f.store.complete_hashed(*args, outcome_status='PREPARATION_COMPLETE')
    assert repeated and not f.store.adopt(f.job)
    assert f.store.row(f.job)['attempt_id'] == f.token
    assert all(count_events(f.store, f.job, event) == 1 for event in ('ASSIGN', 'ACCEPT', 'ADOPT'))
    assert (f.leaf/'OUTCOME.json').read_bytes() == original


def assert_reissued_after_drain(f):
    started = monotonic()
    report = f.inventory()
    assert monotonic() - started < 3
    package = report['packages'][f.part.name]
    assert not package.get('successor_q3_deliveries')
    assert count_events(f.store, f.job, 'ACCEPT') == count_events(f.store, f.job, 'ADOPT') == 0
    assert report['status'] == 'PASS', package.get('unresolved')
    # Once resumed normally, the next claim is a new attempt with the same
    # fixed input. An old owner cannot claim or complete it.
    reissued, = f.store.claim('local', 1, allowed_jobs=[f.job])
    assert reissued['attempt_id'] != f.token and reissued['request_sha256'] == f.sha
    with pytest.raises(ValueError, match='different execution host/attempt'):
        f.store.complete_hashed('local', f.job, f.token, f.sha, 'e'*64)


def test_damaged_completion_is_not_delivered_and_is_reissued(draining_compile, monkeypatch, published_bytes):
    f = draining_compile
    f.completed()
    handoff.publish(f.leaf, f.work, f.release)
    evidence = f.leaf/'OUTCOME.json'
    original = evidence.read_bytes()
    original_files = handoff.preparation_files

    def damaged_transfer(*args):
        files = original_files(*args)
        tampered = dict(json.loads(original), source_manifest={'commit': 'd'*40})
        return dict(files, **{'OUTCOME.json': b64encode(json.dumps(tampered).encode()).decode()})

    monkeypatch.setattr(handoff, 'preparation_files', damaged_transfer)
    with pytest.raises(ValueError, match='result hash differs'):
        handoff.verify(f.part, f.store.row(f.job), sessions={f.release['token']}, update=f.update)
    try:
        assert_reissued_after_drain(f)
    finally:
        assert evidence.read_bytes() == original


@pytest.mark.parametrize('draining_compile', ['compile', 'audit', 'signal'], indirect=True)
@pytest.mark.parametrize('evidence', ['memory-released', 'memory-released-before-keeper-end', 'stale-incomplete'])
def test_unfinished_preparation_from_ended_session_is_reissued(draining_compile, published_bytes, monkeypatch, evidence):
    f = draining_compile
    detail = {}
    if evidence.startswith('memory-released'):
        proof = dict(f.identity, drained=True, pbs_job_id='0.fixture', live_headroom=True)
        policy = dict(allocation_dir=str(f.first), job_id='0.fixture', memory_bytes=1024)
        launch = dict(free_bytes=512, occupied=8)
        detail = dict(resource_released=True, **{pressure.ENDED:proof, pressure.ASSIGNED:True,
                                               pressure.UNIFIED:True, pressure.LIVE_LAUNCH:launch})
        f.put(f.leaf/'ASSIGNMENT.json', dict(f.work, **{pressure.ASSIGNED:True, pressure.UNIFIED:True}))
        profile = worker.read(f.leaf/'WORKER_PROFILE.json')
        f.put(f.leaf/'WORKER_PROFILE.json', dict(profile, **{pressure.UNIFIED:True, pressure.PBS_POLICY:policy}))
        f.put(f.leaf/'PROCESS_RETURN.json', dict(signal=15, automatic_retry=False, **{pressure.ENDED:proof}))
        f.store.update('local', f.job, f.token, 'UNKNOWN', detail)
        # Seed the signed-off assignment facts retained by a real pressure-controlled launch.
        with f.store._connection(write=True) as db:
            db.execute('UPDATE jobs SET detail=? WHERE job_id=?', (json.dumps(detail), f.job))
        f.put(f.leaf/'WORKER_STATE.json', dict(state='UNKNOWN', detail=detail))
        if evidence == 'memory-released-before-keeper-end':
            import rpe_pbs_settle_preparations as settlement
            (f.first/'SESSION_END.json').unlink()
            control = worker.read(f.first/'CONTROL.json')
            f.put(f.first/'CONTROL.json', dict(control, release_when_idle=True))
            state = worker.read(f.first/'STATE.json')
            f.put(f.first/'STATE.json', dict(state,state='DRAINING'))
            round_spec = worker.read(f.part/'ROUND.json')
            round_spec['executor']['distributed']['local_worker'] = {'host_id':'local'}
            f.put(f.part/'ROUND.json',round_spec)
            f.put(f.part/'distributed/LOCAL_WORKER.json',dict(host_id='local',work_dir=str(f.part/'worker'),
                    central_artifact_cache_directory=str(f.part/'distributed/artifacts')))
            monkeypatch.setattr(settlement.pbs,'stamp',lambda: dict(clock_id='clock'))
            monkeypatch.setattr(settlement,'supervisor_session_ended',lambda _: True)
            seen = []
            settle = settlement.settle
            def observe_settlement(*args, **kwargs):
                settled = list(settle(*args, **kwargs))
                seen.extend(settled)
                return settled
            monkeypatch.setattr(settlement,'settle',observe_settlement)
            def end_keeper_after_settlement(_):
                assert f.store.row(f.job)['state'] == 'QUEUED', seen
                assert [entry['status'] for entry in seen] == ['RELEASED_WITHOUT_RESULT']
                f.put(f.first/'SESSION_END.json',dict(reason='WORKER_EXIT',returncode=0,epoch=2))
            monkeypatch.setattr(assignment.time,'sleep',end_keeper_after_settlement)
    else:
        # Keeper has exited, but the older receipt has no timestamp and the
        # attempt's own recorded update/launch is beyond the compile limit.
        f.put(f.first/'SESSION_END.json', dict(reason='WORKER_EXIT',returncode=0))
        with f.store._connection(write=True) as db:
            db.execute("UPDATE jobs SET assigned_epoch=1, started_epoch=1, updated_epoch=1 WHERE job_id=?", (f.job,))
        monkeypatch.setattr('trottertracks.rpe_q3_timing.stamp', lambda: dict(clock_id='clock', epoch=13*3600))
        f.put(f.leaf/'WORKER_STATE.json', dict(state='RUNNING', detail=detail, epoch=1))
    monkeypatch.setattr(worker, 'session_has_live_members', lambda _: False)
    monkeypatch.setattr('trottertracks.rpe_pbs_attempt_control.detached_child_remains', lambda *a, **kw: False)
    assert not (f.leaf/'OUTCOME.json').exists()
    assert not (f.leaf/'PREPARATION_RECEIPT.json').exists()
    assert_reissued_after_drain(f)


def test_transfer_retries_stop_after_deadline(draining_compile, monkeypatch, published_bytes):
    f = draining_compile
    f.completed()
    raw = (f.leaf/'OUTCOME.json').read_bytes()
    s = f.spool
    s.reported = {}
    s.profile = {'host_id': 'local', 'local_result_manifest': True}
    s.host_id = 'local'
    s._reconcile = lambda attempt, work: worker.read(attempt/'WORKER_STATE.json')
    s._upload_artifacts = lambda *args: None
    s._outside_attempt = lambda *args, **kwargs: False
    sends = []

    def offline(endpoint, payload):
        if endpoint == '/v1/complete':
            sends.append((clock.now, payload['request_sha256']))
            raise OSError('injected transfer outage')
        return {'ok': True}

    s._post = offline
    clock = SimpleNamespace(now=0)
    monkeypatch.setattr(worker, 'time', SimpleNamespace(monotonic=lambda: clock.now))
    monkeypatch.setattr(worker, 'event', lambda *args, **kwargs: None)
    for elapsed in (0, 2, 9, 3600, 13*3600, 14*3600):
        clock.now = elapsed
        s._service_attempt(f.leaf, f.work)
    assert len(sends) >= 2
    assert {digest for _, digest in sends} == {f.sha}
    assert (f.leaf/'OUTCOME.json').read_bytes() == raw
    assert count_events(f.store, f.job, 'ADOPT') == 0
    assert all(elapsed < worker.TRANSFER_RETRY_SECONDS for elapsed, _ in sends)
    retry = worker.read(f.leaf/worker.TRANSFER_RETRY)
    assert retry['request_sha256'] == f.sha
    s._transfer_retry_windows.clear()  # simulate poller replacement on the same reservation
    s._service_attempt(f.leaf, f.work)
    assert all(elapsed < worker.TRANSFER_RETRY_SECONDS for elapsed, _ in sends)
    assert not s.pending(handoff=f.release)
    handoff.publish(f.leaf, f.work, f.release)
    assert handoff.verify(f.part, f.store.row(f.job), sessions={f.release['token']},
                          update=f.update)['completion_sha256']


def test_reuse_sample_mismatch_disables_only_the_affected_stage(tmp_path, published_bytes):
    from trottertracks.rpe_hchain_science_samples import ScienceSamples
    from trottertracks.rpe_pbs_offline import common_preparation_adapter

    signal_dir, price_dir = tmp_path/'signal', tmp_path/'price'
    signal_dir.mkdir()
    price_dir.mkdir()
    es, plan, settings, run, _, name, signal_manifest, signal_cas, _ = leaf_fixtures.fixture(
        signal_dir, extra_leaf=True, split_batches=True, signal_adapter=('primitives', 'diagnostic_predecessor'),
        leaf_override={'signal': {'raw': {'real': .5, 'imag': 0}}})
    _, price_plan, price_settings, _, price_prior, price_name, prices, price_cas, _ = leaf_fixtures.fixture(
        price_dir, stage='compile')
    es.store = JobStore(tmp_path/'current-queue/QUEUE.sqlite3')
    es.distributed = {'local_worker':{'host_id':'local'}}
    es._user_stop_requested = lambda: False
    source = Path(__file__).resolve().parents[1]
    option = common_preparation_adapter(source, 'd'*40, True)
    es._configured_preparation_profile = lambda host: {'common_preparation_adapter':option}
    outcomes, comparisons = {}, []
    es.log = lambda **entry: comparisons.append(entry)
    es.preparation_result = lambda job, **kw: outcomes.get(job)

    def submit_sample(request, **kwargs):
        assert request['preparation']['comparison_of']['completion_sha256']
        assert kwargs['budget'] == 'UNLIMITED' and kwargs['approved']
        artifacts = {}
        for leaf in request['preparation']['outputs']:
            raw = json.loads(signal_cas.read_verified_bytes(signal_manifest[leaf]))
            raw['signal']['raw']['real'] = .51
            changed = json.dumps(raw).encode()
            sha = hashlib.sha256(changed).hexdigest()
            es.artifact_cache.put({sha:b64encode(changed).decode()})
            artifacts[leaf] = sha
        job = request['request_id']
        outcomes[job] = dict(status='PREPARATION_COMPLETE',artifacts=artifacts)
        return job

    es.submit_preparation = submit_sample
    samples = es.science_version_samples = ScienceSamples(es,run,{'signal':'UNLIMITED'})
    assert reuse_prior_leaves(es, plan, settings, {'signal':'UNLIMITED'}, run) == 2
    assert (run/name).samefile(signal_cas.path(signal_manifest[name]))
    saved = {leaf: (run/leaf).read_bytes() for leaf in signal_manifest}
    assert samples.saved['imports']
    samples.tick()
    samples.tick()
    assert es.store.preparation_exact_stages == {'signal'}
    assert any(row['event']=='HCHAIN_SCIENTIFIC_SAMPLE_DIFFERENCE' and row['stage']=='signal' for row in comparisons)

    es.prior_run_dirs.append(price_prior)
    target = tmp_path/'next'
    target.mkdir()
    assert reuse_prior_leaves(es, plan, settings, {'signal': 1}, target) == 0
    assert reuse_prior_leaves(es, price_plan, price_settings, {'compile': 1}, target) == 1
    assert (target/price_name).samefile(price_cas.path(prices[price_name]))
    assert {leaf: (run/leaf).read_bytes() for leaf in signal_manifest} == saved
    assert not (target/'distributed/QUEUE.sqlite3').exists()
    assert not (target/'STOP_REQUESTED.json').exists()
    assert not (target/'signals/other.json').is_file()


@pytest.mark.parametrize('stage', ['compile','audit','signal'])
@pytest.mark.parametrize('notification', ['new','old-hold'])
def test_live_releases_all_preparation_stages_without_a_keeper_handoff(tmp_path, monkeypatch, stage, notification):
    import fcntl
    from threading import Condition, Lock

    from trottertracks.rpe_pbs_attempt_control import OWNER
    from trottertracks.rpe_q3_timing import stamp

    part = tmp_path/'independent-search/parts/fixture'
    queue = JobStore(part/'distributed/QUEUE.sqlite3')
    budget = 'UNLIMITED'
    request = normalize_preparation_request(dict(method='HCHAIN',route={'kind':'preparation'},
        original_contract={'scope_owner':'fixture'},preparation=dict(provider='HCHAIN_SCOPED',stage=stage,
            source={'commit':'a'*40,'files':{}},artificial=True,outputs=['leaf.json'])))
    job_id = request['request_id']
    method = 'PREPARATION:'+stage
    assert queue.reserve(method,job_id,request,budget,True)
    fields = {pressure.ASSIGNED:True,pressure.UNIFIED:True,pressure.LIVE_LAUNCH:dict(free_bytes=512,occupied=12)}
    row, = queue.claim('local',1,allowed_jobs=[job_id],assignment_detail=fields)
    attempt = row['attempt_id']
    queue.update('local',job_id,attempt,'RUNNING')

    allocation = tmp_path/'allocations'/('a'*32)
    mock_job_id = '0.fixture'
    monkeypatch.setenv('PBS_JOBID',mock_job_id)
    monkeypatch.setenv('RPE_PBS_Q3_ALLOCATION_DIR',str(allocation))
    clock = stamp()
    identity = {key:row[key] for key in pressure.IDENTITY}
    owner = dict(identity,pbs_job_id=mock_job_id,allocation_dir=str(allocation),token=allocation.name,
                 clock_id=clock['clock_id'],supervisor_pid=999999)
    proof = dict(identity,drained=True,pbs_job_id=mock_job_id,live_headroom=True)
    if notification == 'new':
        proof.update(owner, reason='MEMORY_EMERGENCY_BOUNDARY', available_before_bytes=4*pressure.GIB,
                     available_after_bytes=26*pressure.GIB, pressure_memory_scope='VERIFIED_PBS_ALLOCATION')
    detail = dict(reason='LOCAL_AUDIT_MEMORY_PRESSURE',resource_released=True,automatic_retry=False,
                  **{pressure.ENDED:proof})
    local = dict(host_id='local',work_dir=str(part/'worker'),**{pressure.UNIFIED:True,
        pressure.PBS_POLICY:dict(job_id=mock_job_id,allocation_dir=str(allocation),memory_bytes=1024)})
    job = part/'jobs'/method/job_id
    spool = part/'worker'/job_id/attempt
    put = release_fixtures.put
    put(job/'REQUEST.json',request)
    put(spool/'ASSIGNMENT.json',dict(identity,method=method,request=request,**fields))
    put(spool/'WORKER_PROFILE.json',local)
    put(spool/'WORKER_STATE.json',dict(state='UNKNOWN',detail=detail))
    put(spool/'PROCESS_RETURN.json',dict(returncode=None,signal=15,automatic_retry=False,**{pressure.ENDED:proof}))
    put(spool/OWNER,owner)
    put(spool/'SUPERVISOR_STARTED.json',{'pid':999999})
    put(spool/'SUPERVISOR_LAUNCH.json',{'pid':999999})
    (spool/'TRANSPORT_TIMING.jsonl').write_text(json.dumps(clock)+'\n')
    (spool/'WORKER_PROCESS.lock').touch()
    put(part/'ROUND.json',dict(executor=dict(distributed=dict(preparation=dict(budgets={stage:budget})))))

    ex = object.__new__(DistributedExecutor)
    ex.store, ex.run_dir = queue, part
    # Controller-only upgrades can change the guard's memory accounting;
    # the original supervisor still belongs to this same allocation.
    current_local = dict(local, **{pressure.PBS_POLICY:dict(local[pressure.PBS_POLICY],memory_bytes=2048)})
    ex.distributed = dict(independent_local_search=True,execution_hosts=['local'],local_worker=current_local)
    ex.state = SimpleNamespace(cv=Condition(), tasks={}, approved=True, failure=None, closed=False)
    ex.transfer_locks = [Lock()]
    ex.worker_contact_lock, ex.worker_contact = Lock(), {}
    ex._user_stop_requested = lambda: False
    ex._restore_task = lambda row, **kw: restored.append((row['job_id'],row['state']))
    ex.uncounted, ex.preparation_holds = set(), {}
    restored = []
    ex.log = lambda **kw: None

    payload = dict(identity,host_id='local',state='UNKNOWN',detail=detail)
    if notification == 'old-hold':
        queue.report_worker_state('local',payload)
        assert queue.hold_preparation_failure_retry(job_id,attempt,'LOCAL_AUDIT_PRESSURE_EVIDENCE_HELD')
        ex._recover_released_memory_preparations()
    else:
        result = spool/'leaf.json'
        result.write_bytes(b'previous output')
        assert ex.rpc('/v1/state',payload).get('pressure_recovery_pending')
        assert queue.row(job_id)['attempt_id'] == attempt
        assert result.read_bytes() == b'previous output'
        result.unlink()
        with (spool/'WORKER_PROCESS.lock').open('rb') as locked:
            fcntl.flock(locked,fcntl.LOCK_EX|fcntl.LOCK_NB)
            assert ex.rpc('/v1/state',payload).get('pressure_recovery_pending')
            assert queue.row(job_id)['attempt_id'] == attempt
        reply = ex.rpc('/v1/state',payload)
        assert reply['retired_attempt']['attempt_id'] == attempt
    assert restored == [(job_id,'QUEUED')]
    assert queue.row(job_id)['request'] == request
    with pytest.raises(ValueError,match='Different execution host/attempt'):
        ex.rpc('/v1/complete',dict(identity,host_id='local',files={}))
    new, = queue.claim('local',1,allowed_jobs=[job_id])
    assert new['attempt_id'] != attempt and new['request_sha256'] == row['request_sha256']
    queue.complete_hashed('local',job_id,new['attempt_id'],new['request_sha256'],'d'*64)
    assert queue.adopt(job_id) and not queue.adopt(job_id)
    event, = [e for e in queue.events() if e['event']=='PREPARATION_RELEASE_REQUEUED']
    assert event['detail']['retry']['terminal_status'] == 'RESULTLESS'
    assert count_events(queue,job_id,'ACCEPT') == count_events(queue,job_id,'ADOPT') == 1
    assert not (allocation/'SESSION_END.json').exists()
    assert worker.read(spool/'PROCESS_RETURN.json')[pressure.ENDED] == proof


@pytest.mark.parametrize('fault', ['none', 'retarget', 'pid', 'controller', 'reason', 'code', 'alive', 'lock', 'hash',
                                   'owner', 'missing'])
def test_release_after_failed_rollover_keeps_mixed_attempts(draining_compile, monkeypatch, fault):
    import fcntl
    import os
    import rpe_pbs_pilot as pilot
    import rpe_pbs_settle_preparations as settlement

    f = draining_compile
    f.completed()
    # The detached supervisors finished after their poller exited. No RPC
    # could advance either ledger row beyond RUNNING.
    with f.store._connection(write=True) as db:
        db.execute("UPDATE jobs SET state='RUNNING' WHERE job_id=?", (f.job,))
    dist = f.part/'distributed'
    profile = dict(host_id='local', work_dir=str(f.part/'worker'),
                   central_artifact_cache_directory=str(dist/'artifacts'))
    f.put(dist/'LOCAL_WORKER.json', profile)
    spec = worker.read(f.part/'ROUND.json')
    spec['executor']['distributed']['local_worker'] = profile
    f.put(f.part/'ROUND.json', spec)
    f.put(f.first/'CONTROL.json', dict(stop=True, release_when_idle=True, transport_release_update=f.update))
    if fault == 'retarget':
        # Keep the original STOP and handoff owner, select only the new transport.
        original = dict(f.update, worker_source='d'*40, worker_root='/fixed/original')
        f.put(f.part/'STOP_REQUESTED.json', dict(reason='PBS_BLOCK_HANDOFF', release_update=dict(source='d'*40)))
        for token in f.prepared['sessions'].values():
            f.put(f.root/'allocations'/token/'CONTROL.json', dict(stop=True, release_when_idle=True,
                  transport_release_update=original, transport_release_targets=[f.update]))
    f.put(f.first/'CONTROLLER_ROLLOVER.json', dict(status='HOLD', reason='SUCCESSOR_CONTROLLER_EXITED'))
    binding = worker.read(f.first/'PILOT.json')
    pool = pilot.session_pool(f.root, binding)
    f.put(pool/'OWNER.json', dict(namespace=f.root.name, session=f.first.name))
    f.put(pool/'CURRENT.json', dict(token=binding['token']))
    monkeypatch.setattr(pilot, 'named_reservation_pool', lambda path: path == pool)
    monkeypatch.setattr('trottertracks.rpe_q3_timing.stamp', lambda: dict(clock_id='clock', epoch=2))
    monkeypatch.setattr(settlement.pbs, 'stamp', lambda: dict(clock_id='clock', epoch=2))
    monkeypatch.setattr(settlement, 'supervisor_session_ended', lambda _: True)
    pid = os.getpid() if fault == 'alive' else 99999999
    f.put(dist/'LOCAL_DAEMON.json', dict(pid=pid))
    f.put(dist/'LOCAL_WORKER_EXIT.json', dict(pid=pid+int(fault == 'pid'), returncode=int(fault == 'code'),
          reason='GRACEFUL' if fault == 'reason' else 'CONTROLLER_ROLLOVER',
          controller_pid=124 if fault == 'controller' else 123))
    req = dict(request_id='q3', method='PR_DF', route=dict(kind='artificial'),
               configuration_id='fixture', N_X=[1], N_Y=[1])
    assert f.store.reserve('PR_DF', 'q3', req, 1, True)
    row, = f.store.claim('local', 1)
    identity = {key:row[key] for key in ('job_id', 'attempt_id', 'request_sha256')}
    f.store.update('local', 'q3', row['attempt_id'], 'RUNNING')
    leaf = f.part/'worker/q3'/row['attempt_id']
    f.put(f.part/'jobs/PR_DF/q3/REQUEST.json', req)
    f.put(leaf/'ASSIGNMENT.json', dict(identity, request=req))
    f.put(leaf/'WORKER_PROFILE.json', dict(profile, local_result_manifest=True))
    owner = dict(worker.read(f.leaf/'PBS_ATTEMPT_OWNER.json'), **identity)
    if fault == 'owner':
        owner['token'] = 'f'*32
    f.put(leaf/'PBS_ATTEMPT_OWNER.json', owner)
    f.put(leaf/'PROCESS_RETURN.json', dict(returncode=0, signal=None))
    f.put(leaf/'WORKER_STATE.json', dict(state='COMPLETED_PENDING_TRANSFER', detail={}))
    if fault != 'missing':
        f.put(leaf/'OUTCOME.json', dict(status='INCONCLUSIVE', request_id='q3', route='artificial'))
    (leaf/'WORKER_PROCESS.lock').touch()
    with (f.part/'worker/WORKER.lock').open('rb') as lock:
        if fault == 'lock':
            fcntl.flock(lock, fcntl.LOCK_EX)
        report = f.inventory()
    if fault == 'hash':
        assert report['status'] == 'PASS', report
        outcome = leaf/'OUTCOME.json'
        outcome.chmod(0o600)
        f.put(outcome, dict(worker.read(outcome), changed=True))
        outcome.chmod(0o400)
        original = (leaf/handoff.MARKER).read_bytes()
        report = f.inventory()
        assert (leaf/handoff.MARKER).read_bytes() == original
    if fault in ('none', 'retarget'):
        assert report['status'] == 'PASS', report
        assert report['ended_preparation_settlement'][0]['status'] == 'ACCEPTED'
        proof, = assignment.pending_q3_deliveries(report)[f.part.name]
        assert f.inventory()['status'] == 'PASS'
        for duplicate in (False, True):
            marker = handoff.verify(f.part, f.store.row('q3'), successor=f.update['worker_source'])
            assert all(marker[k] == v for k,v in proof.items())
            if fault == 'retarget':
                assert marker['successor'] == 'd'*40
                with pytest.raises(ValueError, match='another successor'):
                    handoff.verify(f.part, f.store.row('q3'), successor='d'*40)
            _, repeated = f.store.complete_hashed('local', 'q3', row['attempt_id'], row['request_sha256'],
                                                  proof['completion_sha256'], outcome_status='INCONCLUSIVE')
            assert repeated == duplicate
    else:
        assert report['status'] == 'HOLD'
        assert not assignment.pending_q3_deliveries(report)
        if fault != 'hash':
            assert not (leaf/handoff.MARKER).exists()
    for job, attempt in ((f.job, f.token), ('q3', row['attempt_id'])):
        assert f.store.row(job)['attempt_id'] == attempt
        assert count_events(f.store, job, 'ASSIGN') == 1 and not count_events(f.store, job, 'UNKNOWN')
        assert count_events(f.store, job, 'ACCEPT') == int(fault in ('none', 'retarget') or (fault == 'hash' and job == f.job))
