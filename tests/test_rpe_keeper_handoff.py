"""Synthetic live handoffs only. Never attach to a running reservation."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'src'), str(ROOT/'scripts')]
import rpe_pbs_file_assignment as A
import rpe_pbs_preparation_limit as limit
from trottertracks import rpe_keeper_handoff as K, rpe_q3_worker as W
from trottertracks import rpe_pbs_ledger_lifecycle as lifecycle, rpe_pbs_ledger as ledger
from trottertracks import rpe_local_audit_pilot as pilot
from test_rpe_pbs_ledger_lifecycle import reservation, add_accepted, assert_adopted
from test_rpe_q3_worker import FakeController, finish, fixture


def test_old_process_watches_while_two_new_pollers_recover_same_job(tmp_path):
    part = tmp_path/'part'
    (part/'distributed').mkdir(parents=True)
    allocation = tmp_path/'allocations'/('a'*32)
    allocation.mkdir(parents=True)
    profile, item = fixture(tmp_path)
    profile.update(work_dir=str(part/'worker'), slots=2)
    item['request']['route']['artificial']['sleep_seconds'] = 2.
    item['request_sha256'] = W.digest(item['request'])
    W.atomic(tmp_path/'fixture', [profile, item])
    # Only the old process ever launches the artificial supervisor. Its PID
    # survives exec. Have the middle controller disappear before collection.
    code = """
from test_rpe_q3_worker import *
part, allocation = map(Path, sys.argv[1:])
profile, item = W.read(part.parent/'fixture')
worker = W.Worker(profile, 'http://127.0.0.1:1', transport=FakeController(item))
worker.tick()
worker.tick(acquire=False)
os.environ.update(PBS_JOBID='1.test', RPE_PBS_Q3_ALLOCATION_DIR=str(allocation))
os.environ[W.PBSAttempt.CONTROLLER_ROLLOVER_ENV]=str(part)
scope=dict(protocol=1,allocation=str(allocation),source='b'*40)
W.atomic(allocation/'CONTROL.json', dict(controller_release_update=dict(
    worker_source=scope['source'],keeper_handoff=1,keep_running_attempts=True)))
W.atomic(part/'STOP_REQUESTED.json',dict(reason='PBS_BLOCK_HANDOFF',controller_rollover=scope))
worker.run(once=True)
"""
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(str(ROOT/p) for p in ('src','scripts','tests')))
    old = subprocess.Popen([sys.executable, '-B', '-c', code, part, allocation], env=env)
    try:
        deadline = time.monotonic()+10
        while not K.watching(part, old.pid, os.getpid()):
            assert old.poll() is None and time.monotonic() < deadline
            time.sleep(.02)
        assert not K.watching(part,old.pid,os.getpid()+1)
        (part/'STOP_REQUESTED.json').unlink()
        fake = FakeController(item,lose_ack=True)
        for generation in range(2):
            worker = W.Worker(profile, 'http://127.0.0.1:1', transport=fake)
            try:
                assert not worker._launched_here
                attempt, = worker.records
                if generation == 0:
                    assert worker._resource_offer()['occupied'] == 1
                    with pytest.raises(ValueError, match='Another polling worker'):
                        W.Worker(profile, 'http://127.0.0.1:1', transport=fake)
                else:
                    finish(worker, timeout=15)
            finally:
                worker.close()
        assert old.wait(timeout=8) == 0
        assert fake.complete_calls == 2
        assert W.read(attempt/'WORKER_STATE.json')['state']=='TRANSFERRED'
        assert (attempt/'JOB_STAGES.jsonl').read_text().count('ARTIFICIAL_EVALUATION_START') == 1
    finally:
        W.atomic(allocation/'SESSION_END.json',dict(reason='fixture end'))
        old.wait(timeout=12)


def test_missing_receipt_isolated_and_io_retried(tmp_path, monkeypatch):
    for name in ('done','missing','io','unknown'):
        (tmp_path/name).mkdir()
    for name in ('done','io','unknown'):
        W.atomic(tmp_path/name/'WORKER_STATE.json',dict(state='UNKNOWN' if name=='unknown' else 'TRANSFERRED'))
    read=K._read
    def flaky(path):
        if path.parent.name == 'io':
            raise OSError(5,'temporary')
        return read(path)
    with monkeypatch.context() as patch:
        patch.setattr(K,'_read',flaky)
        assert K.outstanding(tmp_path,{'done','missing','io','unknown'}) == {'missing','io'}
    assert K.outstanding(tmp_path,{'io','missing'}) == {'missing'}


def test_both_lanes_must_finish_and_local_owner_is_retained(reservation, monkeypatch):
    part, allocation = reservation
    add_accepted(part)
    original=lifecycle.open_local_ledger(part,allocation,{})
    pbs=dict(offline_common_controller=True,local_ledger=True,independent_root=str(part.parents[1]),
             offline_concurrent_packages=2)
    spec=dict(token=allocation.name,profile=dict(pbs=pbs))
    plan=dict(round=dict(hchain={'version':1}),parts=[],packages=[dict(id=part.name),dict(id='idle')])
    cap=dict(protocol=1,source='a'*40,worker_root='/fixed',status='READY')
    W.atomic(allocation/'CONTROLLER_ROLLOVER.json',cap)
    lane=allocation/'CONTROLLER_ROLLOVER.lane1.json'
    W.atomic(lane,dict(cap,status='DRAINING'))
    def check(selected=None):
        A.check_keeper_handoff(plan,spec,allocation,'123.pbs',cap,selected=selected)
    with pytest.raises(ValueError,match='every lane'):
        check()
    W.atomic(lane,cap)
    check()
    import fcntl
    with (part/'FAST_DRIVER.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        with pytest.raises(ledger.LedgerUnavailable):
            lifecycle.open_local_ledger(part,allocation,{})
    assert lifecycle.open_local_ledger(part,allocation,{}) == original
    assert_adopted(ledger.ledger_path(part,write=False))
    monkeypatch.setattr(ledger,'local_clock_id',lambda:'different-boot')
    with pytest.raises(ledger.LedgerUnavailable):
        check()


def test_limit_only_new_predicted_long_preparations(reservation,monkeypatch):
    part, allocation = reservation
    plan=allocation/'plan'
    W.atomic(plan,dict(round=dict(hchain=dict(fixed=True))))
    W.atomic(allocation/'SPEC.json',dict(token=allocation.name,profile=dict(pbs=dict(
        offline_common_controller=True,offline_plan=dict(path=str(plan))))))
    W.atomic(allocation/'CONTROLLER_ROLLOVER.json',dict(worker_root=str(ROOT)))
    monkeypatch.setenv('RPE_PBS_Q3_ALLOCATION_DIR',str(allocation))
    monkeypatch.setattr(time,'time',lambda:1140.)
    limit.configure(allocation,10.)
    threshold=K.preparation_limit(part)
    assert threshold==600
    ex=SimpleNamespace(_preparation_forecast=lambda host,row,**kwargs:dict(seconds=row['duration']))
    for seconds,expected in [(None,False),(601,True),(600,False),(3,False)]:
        assert K.deferred(ex,'local',dict(request=dict(preparation=dict(stage='compile')),duration=seconds),
                          threshold) is expected
    assert not K.deferred(ex,'local',dict(request=dict(method='PR_DF')),threshold)
    limit.configure(allocation,None)
    assert K.preparation_limit(part) is None


def test_live_compile_over_100_gib_keeps_its_growth_reservation():
    gib=2**30
    kind='preparation:compile:HCHAIN_SCOPED:fixture'
    job=dict(resource_class=kind,current_pss_bytes=110*gib,peak_pss_bytes=115*gib,state='RUNNING')
    room,_,_,unseen=pilot.compile_memory_room(dict(memory_bytes=180*gib),{},[job],
        {kind:dict(peak_pss_bytes=120*gib)},set(),{},free=70*gib,guard=gib,pending=0)
    assert unseen==70*gib and room==0


def test_transient_spool_failure_keeps_charge_and_recovers(tmp_path,monkeypatch):
    profile, item = fixture(tmp_path)
    profile['slot_policy']=dict(mode='auto',initial_slots=1,separate_task_resources=True,
                                pack_measured_task_classes=True,mixed_hchain_compile_shape_trials=True)
    worker=W.Worker(profile,'http://127.0.0.1:1')
    worker.resource_snapshot=lambda:dict(allowed_cpu_count=8,allowed_memory_bytes=2**32)
    attempt=worker.work/item['job_id']/item['attempt_id']
    attempt.mkdir(parents=True)
    W.atomic(attempt/'WORKER_PROFILE.json',profile)
    W.save_state(attempt,'ASSIGNED')
    worker.records[attempt]=item
    original=W.read
    def io(path):
        if path==attempt/'WORKER_STATE.json':
            raise OSError(5,'fixture')
        return original(path)
    try:
        for i in range(2):
            with monkeypatch.context() as patch:
                patch.setattr(W,'read',io)
                offer=worker._resource_offer()
                assert offer['slots']==0 and offer['occupied']==1
                assert (offer['stage']=='SPOOL_READ_RETRY') == (i==0)
            assert worker._resource_offer()['occupied']==1
    finally:
        worker.close()


def test_live_update_cannot_change_storage_or_ledger():
    update=dict(worker_root='/new',worker_source='b'*40,keep_running_attempts=True,keeper_handoff=1)
    A.validate_release_update(update)
    for extra in [dict(keeper_handoff=True),dict(keeper_handoff=2),dict(local_ledger=True),
                  dict(keep_running_attempts=False),dict(concurrent_packages=2),
                  dict(handoff_completed_q3=True)]:
        with pytest.raises(ValueError):
            A.validate_release_update(dict(update,**extra))


@pytest.mark.parametrize('failure', ['PREDECESSOR', 'SUCCESSOR'])
def test_controller_exit_keeps_single_owner_and_live_spool(tmp_path, failure):
    from test_rpe_pbs_offline import independent_fixture, OfflineSearch, rpe_pbs
    root = tmp_path/'run'
    plan = independent_fixture(root)
    allocation = tmp_path/'allocations'/'session'
    profile = dict(host_id='pbs0', dp_workers=2, root='/fixed-provider', slot_policy={}, pbs=dict(
        worker_root='/old', worker_source='a'*40, offline_common_controller=True,
        independent_root=str(root/'independent-search'), allocation_dir=str(allocation)))
    resources = dict(cpu_count=8, maximum_slots=8, memory_bytes=12*rpe_pbs.GIB)
    started = []

    def launch(*args, **kwargs):
        child = SimpleNamespace(pid=17+len(started), code=None)
        child.poll = lambda: child.code
        started.append(child)
        return child

    search = OfflineSearch(plan, profile, allocation, resources, popen=launch)
    search.validated_entry = ROOT/'scripts/run_rpe_schedule_search.py'
    opts = dict(disconnected=False, runnable=True, batch=4)
    search.advance(**opts)
    claim = search.claim
    try:
        receipt = search.part/'worker'/'artificial'/'WORKER_STATE.json'
        receipt.parent.mkdir(parents=True)
        W.atomic(receipt, dict(state='RUNNING', attempt_id='original'))
        opts.update(controller_release=dict(worker_root='/new', worker_source='b'*40,
                                            keep_running_attempts=True, keeper_handoff=1))
        search.advance(**opts)
        if failure == 'SUCCESSOR':
            started[0].code = 0
            search.advance(**opts)
        started[-1].code = 2
        for _ in range(3):
            search.advance(**opts)
        state = W.read(allocation/'CONTROLLER_ROLLOVER.json')
        assert (state['status'],state['reason']) == ('HOLD',failure+'_CONTROLLER_EXITED')
        assert len(started) == (2 if failure == 'SUCCESSOR' else 1)
        assert search.claim is claim and not claim.closed
        assert W.read(receipt) == dict(state='RUNNING',attempt_id='original')
    finally:
        claim.close()


def test_observer_exit_never_authorizes_reexecution(tmp_path, monkeypatch):
    part = tmp_path/'part'
    (part/'distributed').mkdir(parents=True)
    (part/'worker'/'running').mkdir(parents=True)
    pid = os.getpid()
    W.atomic(K._marker(part, pid), dict(controller=91, pid=pid, phase='WATCHING', ticks=K._ticks(pid)))
    assert K.watching(part, pid, 91)
    monkeypatch.setattr(K, '_ticks', lambda p: -1)
    assert not K.watching(part, pid, 91)
    assert K.outstanding(part/'worker', {'running'}) == {'running'}


def test_unresolved_unknown_is_not_an_acknowledgement(tmp_path):
    attempt = tmp_path/'running'
    attempt.mkdir()
    W.atomic(attempt/W.PBSAttempt.OWNER, dict(pbs_job_id='fixture'))
    for detail, pending in [({}, True), (dict(resource_released=True, collection_retry_pending=True), True),
                            (dict(resource_released=True), False)]:
        W.atomic(attempt/'WORKER_STATE.json', dict(state='UNKNOWN', detail=detail))
        assert bool(K.outstanding(tmp_path, {'running'})) is pending
