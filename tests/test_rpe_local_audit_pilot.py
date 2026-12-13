"""Local pressure admission and retirement with artificial requests only."""
from collections import deque
from concurrent.futures import Future
import json
import math
import os
import subprocess
import sys
import time
from threading import Condition, Lock
from types import MethodType, SimpleNamespace

import pytest

from trottertracks import rpe_local_audit_pilot as Pilot
from trottertracks import rpe_q3_store as Store
from trottertracks.rpe_q3_timing import stamp
from trottertracks.rpe_optimizer_concurrent import DistributedExecutor
from trottertracks.rpe_q3_worker import Worker


def test_measured_audit_prefetch_keeps_an_ordinary_check_and_respects_exact_proofs():
    sha = 'measured-request'
    ordinary, measured = 'ordinary', 'measured'
    example = dict(request={}, decision=dict(request_sha256=sha, eligible_host_ids=['local']),
                   reports=dict(local='checked'))
    executor = SimpleNamespace(
        preparation_pending={ordinary: example, measured: example}, preparation_probe_offsets={},
        state=SimpleNamespace(queue_feedback=dict(local=dict(audit_prefetch_jobs=[measured]))),
        distributed={}, store=SimpleNamespace(preparation_states=lambda jobs: {job:(None,'QUEUED') for job in jobs}),
        _preparation_probe_targets=lambda: {'local'}, _host_supports_stage=lambda *_: True,
        _pending_preparation_assignment=lambda row, host: row)
    executor.preparation_pending[ordinary] = dict(example, request={'fixture':'ordinary'})
    executor.preparation_pending[measured] = dict(example, request={'fixture':'measured'})
    challenges = DistributedExecutor._pending_preparation_challenges

    def order(**kwargs):
        executor.preparation_probe_offsets.clear()
        return [row['request']['fixture'] for row in challenges(executor, 'local', 2, **kwargs)]

    assert order() == [measured, ordinary]
    assert order(fingerprints={measured:'checked'}) == [ordinary]
    assert order(fingerprints={measured:'checked'}, refresh_due={measured:'changed'}) == [ordinary]
    assert order(fingerprints={measured:'checked'}, refresh_due={measured:sha}) == [measured, ordinary]
    assert order(fingerprints={measured:'checked'}, refresh_due={measured:sha}, inflight={measured:sha}) == [ordinary]


def test_worker_refreshes_a_selected_audit_before_the_same_exact_proof_expires():
    worker = object.__new__(Worker)
    worker.profile = {Pilot.READINESS_PREFETCH: True}
    audit = dict(job_id='audit', request_sha256='fixed', request=dict(route=dict(kind='preparation')))
    ordinary = dict(audit, job_id='ordinary')
    now = time.monotonic()
    worker._native_proofs = {item['job_id']: (item, {'old':True}, now+10) for item in (audit, ordinary)}
    worker._native_probes = {}
    worker._native_readiness = SimpleNamespace(submit=lambda *args: Future())
    worker.eligibility_challenges = [audit, ordinary]
    report = dict(slots=2, feedback=dict(audit_prefetch_jobs=['audit']))

    assert worker._audit_readiness_refresh(report) == {'audit':'fixed'}
    result = worker._poll_readiness(report, True)
    assert result['host_fingerprints'] == {'audit':{'old':True}, 'ordinary':{'old':True}}
    assert list(worker._native_probes) == ['audit']
    worker._native_probes['audit'][1].set_result((dict(host_fingerprints={'audit':{'new':True}}), now))
    assert worker._poll_readiness(report, True)['host_fingerprints']['audit'] == {'new':True}


def test_live_pbs_headroom_offers_short_audit_without_memory_reservations(monkeypatch):
    monkeypatch.setenv('PBS_JOBID', 'fixture')
    monkeypatch.setenv('RPE_PBS_Q3_ALLOCATION_DIR', '/fixture')
    short, long, q3 = ('preparation:audit:HCHAIN_SCOPED:short',
                       'preparation:audit:HCHAIN_SCOPED:long', 'q3:fixture')
    profile = dict(host_id='local', **{Pilot.PBS_POLICY: dict(
        job_id='fixture', allocation_dir='/fixture', memory_bytes=350*Pilot.GIB), Pilot.LIVE_HEADROOM:True})
    feedback = dict(ready_jobs_now=3, ready_task_class_order=[long, q3, short],
                    ready_task_class_seconds_upper={long:300, short:50})
    base = dict(occupied=2, capacity=2, slots=0, feedback=feedback)
    jobs = [dict(state='RUNNING', dp_workers=8, current_pss_bytes=25*Pilot.GIB,
                 declared_memory_bytes=252*Pilot.GIB)] * 2
    resources = dict(allocation_bounds_complete=True, machine_mem_total_bytes=350*Pilot.GIB,
                     machine_mem_available_bytes=14*Pilot.GIB, allowed_cpu_count=96)

    report = dict(base)
    history = deque([(10, 14*Pilot.GIB)])
    Pilot.live_headroom_offer(profile, report, jobs, dict(resources, clock={'monotonic':20}), history)
    assert report[Pilot.ASSIGNED] is True and report['slots'] == 1
    assert list(report['admitted_task_class_slots']) == [short, long]
    assert report['pbs_audit_pressure']['guard_bytes'] == 8*Pilot.GIB

    for snapshot, owned, previous in (
        (dict(resources, clock={'monotonic':20}), jobs, deque([(14, 32*Pilot.GIB),
             (16, 26*Pilot.GIB), (18, 20*Pilot.GIB)])),
        (dict(resources, clock={'monotonic':20}), jobs, deque()),
        (dict(resources, clock={'monotonic':20}), [*jobs, dict(state='STARTING', pressure_audit=True)],
         deque([(10, 14*Pilot.GIB)])),
    ):
        report = dict(base)
        Pilot.live_headroom_offer(profile, report, owned, snapshot, previous)
        assert report == base


def test_pilot_adds_only_measured_audit_when_the_normal_offer_is_full(monkeypatch):
    monkeypatch.delenv('PBS_JOBID', raising=False)
    audit = 'preparation:audit:HCHAIN_SCOPED:fixture'
    q3 = 'q3:count_dp:FULL_PF:fixture'
    resources = dict(allowed_memory_bytes=64*Pilot.GIB, machine_mem_available_bytes=20*Pilot.GIB,
                     allowed_cpu_count=30, allocation_bounds_complete=True)
    sample = dict(peak_pss_charge_bytes=Pilot.GIB, max_wall_seconds=40, dp_workers=2)
    feedback = dict(ready_task_class_order=[q3, audit],ready_task_class_seconds_upper={audit: 61})
    base = dict(capacity=4, occupied=4, slots=0, stage='MEASURED_TASK_HEADROOM', feedback=feedback)
    profile = dict(host_id='local', **{Pilot.POLICY: 10})

    enabled = dict(base)
    Pilot.offer(profile, enabled, {audit:sample, q3:sample}, [], resources, now=9)
    assert enabled['capacity'] == 5 and enabled['admitted_task_class_slots'] == {audit:1}
    assert enabled[Pilot.ASSIGNED] == 10
    for original, policy, available, now in (
        (base, profile, dict(resources,machine_mem_available_bytes=6*Pilot.GIB), 9),
        (dict(base,slots=1), profile, resources, 9),
        (dict(base,stage='ISOLATED_RESOURCE_CLASS_TRIAL'), profile, resources, 9),
        (base, dict(profile,pbs={'job':'fixture'}), resources, 9),
        (base, profile, resources, 10),
    ):
        report = dict(original)
        Pilot.offer(policy, report, {audit:sample, q3:sample}, [], available, now=now)
        assert report == original


def test_pbs_live_batch_uses_fresh_measured_audits_and_expires(monkeypatch):
    monkeypatch.setenv('PBS_JOBID', 'fixture')
    monkeypatch.setenv('RPE_PBS_Q3_ALLOCATION_DIR', '/fixture')
    short = 'preparation:audit:HCHAIN_SCOPED:short'
    long = 'preparation:audit:HCHAIN_SCOPED:long'
    cold = 'preparation:audit:HCHAIN_SCOPED:cold'
    pending = 'preparation:audit:HCHAIN_SCOPED:pending'
    profile = dict(host_id='local', **{Pilot.PBS_POLICY: dict(
        job_id='fixture', allocation_dir='/fixture', memory_bytes=350*Pilot.GIB),
        Pilot.LIVE_HEADROOM: True, Pilot.LIVE_BATCH_UNTIL: 100})
    peaks = {kind:{'terminal_samples': 2} for kind in (short, long, pending)}
    feedback = dict(ready_jobs_now=6, ready_task_class_order=[long, cold, short, short, long, cold, pending],
                    ready_task_class_seconds_upper={short:40, long:80, cold:20, pending:10})
    base = dict(occupied=0, capacity=0, slots=0, feedback=feedback)

    def offer(free, *, epoch=90, cpu=96, feedback=feedback):
        report = dict(base, feedback=feedback)
        Pilot.live_headroom_offer(profile, report, [], dict(allocation_bounds_complete=True, allowed_cpu_count=cpu,
            machine_mem_total_bytes=350*Pilot.GIB, machine_mem_available_bytes=free*Pilot.GIB,
            clock=dict(monotonic=20, epoch=epoch)), deque([(10, free*Pilot.GIB)]), peaks=peaks)
        return report

    broad = offer(80)
    assert broad['slots'] == 4 and broad['admitted_task_class_slots'] == {short:2, long:2}
    assert broad['admitted_task_classes'] == [short, long]
    assert offer(20)['slots'] == 2
    assert offer(13)['slots'] == 1
    assert offer(12)['slots'] == 0
    assert offer(80, cpu=3)['slots'] == 1
    assert offer(80, epoch=100)['slots'] == 1
    cold_only = offer(80, feedback=dict(ready_jobs_now=2, ready_task_class_order=[cold, cold, pending]))
    assert cold_only['slots'] == 1 and cold_only['admitted_task_class_slots'] == {cold:1}
    normal_only = offer(80, feedback=dict(feedback, audit_revocable_ready_classes=[]))
    assert normal_only['slots'] == 0
    mixed = offer(80, feedback=dict(feedback, audit_revocable_ready_classes=[short, long]))
    assert mixed['slots'] == 2 and mixed['admitted_task_class_slots'] == {short:1,long:1}


def test_pressure_signals_only_the_private_synthetic_adapter_group(tmp_path):
    code = """
from pathlib import Path
import subprocess, sys
from trottertracks import rpe_local_audit_pilot as P
p=Path(sys.argv[1]); p.mkdir(parents=True)
P.Resources.resource_snapshot=lambda _:dict(allowed_memory_bytes=64*P.GIB,
    machine_mem_available_bytes=4*P.GIB, allocation_bounds_complete=True)
child=subprocess.Popen([sys.executable,'-c','import time;time.sleep(20)'],process_group=0)
status, proof=P.wait_adapter(child,p,{},dict(job_id='job',attempt_id='attempt',request_sha256='fixture'),0)
assert status==-15 and proof['drained'] and proof['attempt_id']=='attempt'
"""
    subprocess.run([sys.executable,'-B','-c',code,str(tmp_path/'work'/'job'/'attempt')],
                   check=True,start_new_session=True,timeout=5)


@pytest.mark.parametrize('logged_failure', [False, True])
def test_exact_pressure_exit_requeues_once_through_controller(tmp_path, monkeypatch, logged_failure):
    monkeypatch.delenv('PBS_JOBID', raising=False)
    run = tmp_path/'independent-search'/'parts'/'run'
    store = Store.JobStore(run/'distributed'/'QUEUE.sqlite3')
    req = dict(route={'kind':'preparation'}, preparation=dict(artificial=True,stage='audit',provider='HCHAIN_SCOPED'))
    job = run/'jobs'/Pilot.AUDIT/'prep-fixture'
    job.mkdir(parents=True)
    assert store.reserve(Pilot.AUDIT,job.name,req,'UNLIMITED',True)
    first, = store.claim('local',1,assignment_detail={Pilot.ASSIGNED:True})
    attempt = first['attempt_id']
    store.update('local',job.name,attempt,'RUNNING')
    proof = dict({key:first[key] for key in Pilot.IDENTITY},drained=True)
    detail = dict(resource_released=True, **{Pilot.ENDED:proof})
    worker = run/'worker'/job.name/attempt
    worker.mkdir(parents=True)
    marker = dict(pid=2**30,session_id=2**30)
    profile = dict(work_dir=str(worker.parents[1]), host_id='local')
    owner = None
    if logged_failure:
        alloc = tmp_path/'allocations'/'pbs-session'
        monkeypatch.setenv('PBS_JOBID', '12345.pbs')
        monkeypatch.setenv('RPE_PBS_Q3_ALLOCATION_DIR', str(alloc))
        profile[Pilot.PBS_POLICY] = dict(allocation_dir=str(alloc), job_id='12345.pbs', memory_bytes=64*Pilot.GIB)
        owner = dict({key:first[key] for key in Pilot.IDENTITY}, allocation_dir=str(alloc), token=alloc.name,
                     pbs_job_id='12345.pbs', clock_id=stamp()['clock_id'], supervisor_pid=marker['pid'])
        failure = 'memory allocation of 1024 bytes failed'
        body = worker/Pilot.BODY_LOG
        body.write_text(failure+'\n')
        old = time.time()-10
        os.utime(body, (old, old))
        proof.update(pbs_job_id='12345.pbs', provider_memory_failure=failure)
    for name, value in {
        'ASSIGNMENT.json':dict({key:first[key] for key in Pilot.IDENTITY},method=Pilot.AUDIT,request=req,
                               **{Pilot.ASSIGNED:True}),
        'WORKER_STATE.json':dict(state='UNKNOWN',detail=detail),
        'PROCESS_RETURN.json':(dict(signal=15, automatic_retry=False) if logged_failure
                               else dict(signal=15, **{Pilot.ENDED:proof})),
        'SUPERVISOR_STARTED.json':marker,'SUPERVISOR_LAUNCH.json':marker,
        'TRANSPORT_TIMING.jsonl':stamp(),
    }.items():
        (worker/name).write_text(json.dumps(value)+'\n')
    (worker/'WORKER_PROCESS.lock').touch()
    if logged_failure:
        (worker/Pilot.PBS.OWNER).write_text(json.dumps(owner))
        (worker/'PROCESS_RETURN.json').unlink()  # the old supervisor is still running
        assigned = json.loads((worker/'ASSIGNMENT.json').read_text())
        request = worker/Pilot.PBS.REQUEST
        request.write_text(json.dumps(owner))
        Pilot.interrupt_logged_pbs_memory_failure(worker, assigned, profile,
                                                   lambda p, v: p.write_text(json.dumps(v)))
        assert not (worker/Pilot.MEMORY_FAILURE_STOP).exists()
        request.unlink()
        Pilot.interrupt_logged_pbs_memory_failure(worker, assigned, profile,
                                                   lambda p, v: p.write_text(json.dumps(v)))
        assert request.samefile(worker/Pilot.MEMORY_FAILURE_STOP)
        receipt = dict(signal=15, automatic_retry=False)
        assert Pilot.completed_logged_pbs_memory_failure(worker, assigned, profile, owner, receipt) is None
        (worker/Pilot.PBS.INTERRUPTED).write_text(json.dumps(dict(owner, action='SIGNAL_ADAPTER_GROUP')))
        (worker/'PROCESS_RETURN.json').write_text(json.dumps(receipt))
        assert Pilot.completed_logged_pbs_memory_failure(worker, assigned, profile, owner, receipt) == proof
    (job/'LAUNCH.json').write_text(attempt)
    state = SimpleNamespace(cv=Condition(), approved=True, failure=None, closed=False, tasks={})
    restored = []
    ex = SimpleNamespace(state=state, store=store, run_dir=run, worker_contact={}, worker_contact_lock=Lock(),
        distributed=dict(execution_hosts=['local'],local_worker=profile,
                         preparation={'budgets': {'audit':'UNLIMITED'}}), preparation_holds={}, uncounted=set(),
        _rpc_queue_lock=lambda *args:state.cv, _user_stop_requested=lambda:False,
        _restore_task=lambda row,**kwargs: restored.append(row), log=lambda **kwargs:None)
    ex._recover_local_pressure_audit = MethodType(DistributedExecutor._recover_local_pressure_audit,ex)
    ex._sync_ledger = MethodType(DistributedExecutor._sync_ledger, ex)
    message = dict({key:first[key] for key in Pilot.IDENTITY},host_id='local',state='UNKNOWN',detail=detail)
    recovered = DistributedExecutor.rpc(ex,'/v1/state',message)
    assert recovered['retired_attempt']['event'] == Pilot.REQUEUE
    assert len(restored)==1 and restored[0]['detail']=={Pilot.NORMAL_RETRY:True}
    assert (job/'attempt-history'/attempt/'LAUNCH.json').read_text()==attempt
    assert (worker/'PROCESS_RETURN.json').is_file()
    assert store.preparation_reservations()['audit']==2
    second, = store.claim('local',1)
    assert second['request_sha256']==first['request_sha256'] and second['attempt_id']!=attempt
    assert second['detail']=={Pilot.NORMAL_RETRY:True}
    assert DistributedExecutor.rpc(ex,'/v1/state',message)==recovered
    assert len(restored)==1


def test_single_live_offer_admits_q3_compile_and_retry_audit_without_reserving_peaks(monkeypatch):
    monkeypatch.setenv('PBS_JOBID', 'job.pbs')
    monkeypatch.setenv('RPE_PBS_Q3_ALLOCATION_DIR', '/pbs/session')
    profile = dict(host_id='local', **{Pilot.UNIFIED: True, Pilot.PBS_POLICY:
        dict(job_id='job.pbs', allocation_dir='/pbs/session', memory_bytes=350*Pilot.GIB)})
    candidates = [
        dict(job='heavy', cpu=8, age=80, seconds=120, **{'class':'q3:FULL'}),
        dict(job='short', cpu=2, age=5, seconds=20, **{'class':'preparation:compile'}),
        dict(job='retry', cpu=2, age=4, seconds=25, retry=dict(free_bytes=100*Pilot.GIB, occupied=2),
             **{'class':'preparation:audit'}),
    ]
    # Three owners are enough to ramp to a multi-job wave. Their predictive
    # peaks exceed the available budget individually and collectively.
    active = [dict(state='RUNNING', dp_workers=2, launch_observed=True, recent_live_launch=True)]*3
    peaks = {r['class']:dict(peak_rss_bytes=300*Pilot.GIB, dp_workers=r['cpu']) for r in candidates}
    def offer(free, *, jobs=active, used=6, raw_slots=0, observed_free=None, samples=peaks,
              accepting=True, demand=candidates, pending=None, phased=False):
        report = dict(capacity=len(jobs), occupied=len(jobs), slots=raw_slots,
                      limits=dict(memory_slots=len(jobs)), storage=dict(accepting_new_jobs=accepting),
                      feedback=dict(live_headroom_ready=demand))
        if phased:
            report.update({Pilot.PHASED_Q3: True, 'readiness_headroom_limit': 1})
        history = ([(19, free*Pilot.GIB)] if observed_free is None else
                   [(20-2*i, round((free+(observed_free-free)*i/3)*Pilot.GIB)) for i in (3, 2, 1)])
        report['permits'] = Pilot.unified_offer(profile, report, jobs, dict(allocation_bounds_complete=True, allowed_cpu_count=20,
            observed_live_cpu_cores=used, machine_mem_total_bytes=350*Pilot.GIB, machine_mem_available_bytes=free*Pilot.GIB,
            clock=dict(monotonic=20, epoch=200)), deque(history), samples, pending_poll=pending)
        return report
    report = offer(120)
    assert report['pbs_live_headroom']['jobs'] == ['short', 'retry', 'heavy']
    assert report['slots'] == 3
    assert report['limits']['memory_slots'] is None
    assert offer(100)['pbs_live_headroom']['jobs'] == ['short', 'heavy']
    assert offer(100, jobs=[], samples={})['pbs_live_headroom']['jobs'] == ['short', 'retry', 'heavy']
    assert offer(7, raw_slots=50)['pbs_live_headroom']['wait'] == 'LIVE_MEMORY_HEADROOM_WAIT'
    assert offer(120, used=20)['pbs_live_headroom']['wait'] == 'CPU_CAPACITY_WAIT'
    wide = [dict(job, dp_workers=10) for job in active]
    assert offer(120, jobs=wide)['pbs_live_headroom']['jobs'] == ['short', 'retry', 'heavy']
    assert offer(120, jobs=wide, used=None)['pbs_live_headroom']['wait'] == 'CPU_CAPACITY_WAIT'
    starting = dict(state='STARTING', dp_workers=2)
    alongside = offer(120, jobs=[starting], samples={})['pbs_live_headroom']
    assert alongside['launch_window'] == 3 and alongside['pending_launches'] == 1
    assert alongside['jobs'] == ['short', 'retry']
    assert offer(120, jobs=[starting]*3)['pbs_live_headroom']['wait'] == 'LIVE_STARTUP_OBSERVATION_WAIT'
    early = dict(state='RUNNING', dp_workers=2, launch_observed=True, recent_live_launch=True,
                 startup_rss_growth_bytes=0)
    refill = offer(120, jobs=[starting, starting, early])['pbs_live_headroom']
    assert refill['jobs'] == ['short'] and refill['launch_window'] == 3
    assert refill['early_observed_launches'] == 1 and refill['pending_launches'] == 2
    growth = dict(early, startup_rss_growth_bytes=115*Pilot.GIB)
    assert offer(120, jobs=[growth])['pbs_live_headroom']['wait'] == 'LIVE_MEMORY_HEADROOM_WAIT'
    assert offer(120, jobs=[early], used=18)['pbs_live_headroom']['wait'] == 'CPU_CAPACITY_WAIT'
    assert offer(120, jobs=[starting], used=18)['pbs_live_headroom']['wait'] == 'CPU_CAPACITY_WAIT'
    assert offer(120, jobs=[dict(starting, observed_cpu_cores=2)], used=18)['slots'] == 1
    assert offer(120, jobs=[starting], observed_free=150)['pbs_live_headroom']['wait'] == 'LIVE_MEMORY_HEADROOM_WAIT'
    assert offer(120, jobs=[starting], accepting=False)['pbs_live_headroom']['wait'] == 'STORAGE_RESERVATION_WAIT'
    assert Pilot.retry_fits(dict(free_bytes=100, occupied=3), 94, 2, 10)
    assert not Pilot.retry_fits(dict(free_bytes=100, occupied=3), 101, 3, 10)

    next_q3 = dict(candidates[0], **{Pilot.PHASED_Q3: True})
    prepared = dict(starting, attempt_id='prepared', resource_class=next_q3['class'],
                    **{Pilot.PHASED_Q3: 'ready'})
    full = offer(120, jobs=[starting]*3+[prepared], demand=[next_q3,candidates[1]])
    assert full['permits'] == []
    assert full['pbs_live_headroom']['jobs'] == ['heavy']
    assert full['pbs_live_headroom']['pending_launches'] == 3
    admit = offer(120, jobs=[starting]*2+[prepared], demand=[next_q3,candidates[1]])
    assert admit['permits'] == ['prepared']
    assert admit['pbs_live_headroom']['jobs'] == ['heavy']
    budget = Pilot.LiveSelectionBudget.from_offer(admit['pbs_live_headroom'])
    assert budget.launches == 0 and budget.cpu == 1
    assert budget.fit(candidates[1]['class'], 2, phased=False) is None
    assert budget.fit(next_q3['class'], 8, phased=True) == 1

    # The old offer could still claim the last launch. Waiting on its reply
    # must not give the same launch budget to the ready Q3 owner.
    pending = dict(slots=1, resource_report=dict(pbs_live_headroom={Pilot.LIVE_SELECTION_BUDGET:
        dict(cpu=2, launches=1, preflights=0, admissions=1, measured_cpu={})}))
    assert offer(120, jobs=[starting]*2+[prepared], pending=pending)['permits'] == []
    assert offer(120, jobs=[starting]+[prepared], pending=pending)['permits'] == ['prepared']

    held = offer(120, jobs=[starting]*2+[prepared], pending=pending)['pbs_live_headroom']
    assert held['ready_q3_waiting_poll'] == 1 and held['poll_reserved_launches'] == 1
    preflight_poll = dict(slots=2, resource_report=dict(pbs_live_headroom={Pilot.LIVE_SELECTION_BUDGET:
        dict(cpu=18, launches=0, preflights=5, admissions=5, measured_cpu={})}))
    checking = offer(120, jobs=[prepared], demand=[next_q3], pending=preflight_poll)
    assert checking['pbs_live_headroom']['poll_reserved_cpu'] == 2
    assert checking['permits'] == ['prepared']
    dry_check_offer = offer(120, jobs=[], demand=[next_q3])
    dry_check_budget = Pilot.LiveSelectionBudget.from_offer(dry_check_offer['pbs_live_headroom'])
    assert dry_check_budget.launches == 0 and dry_check_budget.preflights == dry_check_budget.admissions == 1
    # Idle ordinary capacity was never offered to another scientific start.
    pending_dry_check = dict(slots=1, resource_report=dry_check_offer)
    during = offer(120, jobs=[starting]*2+[prepared], pending=pending_dry_check)
    assert during['pbs_live_headroom']['poll_reserved_launches'] == 0
    assert during['permits'] == ['prepared']
    compile_offer = offer(120, jobs=[], demand=[candidates[1]], phased=True)
    replacement = Pilot.LiveSelectionBudget.from_offer(compile_offer['pbs_live_headroom'])
    assert replacement.fit(next_q3['class'], 8, phased=True) == 1
    replacement.charge(1, phased=True)
    assert replacement.admissions == replacement.launches == 0
    assert replacement.fit(candidates[1]['class'], 2, phased=False) is None
    pending_compile = dict(slots=compile_offer['slots'], resource_report=compile_offer)
    assert offer(120, jobs=[], demand=[next_q3], pending=pending_compile, phased=True)['slots'] == 0
    assert full['pbs_live_headroom']['ready_q3_waiting_startup'] == 1
    short = dict(prepared, state='TRANSFERRED', terminal_success=True, terminal_samples=5,
                 max_wall_seconds=10, peak_rss_bytes=Pilot.GIB//8)
    admitted = offer(120, jobs=[starting]*3+[prepared, short])
    assert admitted['permits'] == ['prepared']
    assert admitted['pbs_live_headroom']['measured_extra_permits'] == 1
    long_measured = dict(short, max_wall_seconds=120)
    assert offer(120, jobs=[starting]*3+[prepared, long_measured])['permits'] == ['prepared']
    heavy_measured = dict(long_measured, peak_rss_bytes=8*Pilot.GIB)
    assert not offer(120, jobs=[starting]*3+[prepared, heavy_measured])['permits']
    another = dict(prepared, attempt_id='another')
    at_memory_limit = offer(40, jobs=[starting, starting, prepared, another, short], samples={})
    assert at_memory_limit['permits'] == ['prepared', 'another']
    over_memory_limit = offer(40, jobs=[starting, starting, prepared, another, short,
                                      {**prepared, Pilot.PHASED_Q3: 'checking'}], samples={})
    assert over_memory_limit['permits'] == []
    assert not offer(120, jobs=[starting]*3+[prepared, short], used=20)['permits']
    assert not offer(7, jobs=[starting]*3+[prepared, short])['permits']
    assert not offer(120, jobs=[starting]*3+[prepared, dict(short, terminal_samples=4)])['permits']
    granted = dict(prepared, **{Pilot.PHASED_Q3: 'permitted'})
    assert offer(120, jobs=[starting]*2+[granted], demand=())['permits'] == []
    assert offer(120, jobs=[prepared], accepting=False, demand=())['permits'] == []
    assert offer(7, jobs=[prepared], demand=())['permits'] == []
    assert offer(120, jobs=[prepared], used=20, demand=())['permits'] == []
    tight = offer(15, jobs=[prepared], demand=[next_q3])
    assert tight['permits'] == ['prepared']
    assert tight['slots'] == 0

    older = dict(candidates[0], age=600, **{Pilot.BALANCED_Q3_ORDER: True})
    lighter = dict(job='light-q3', cpu=2, age=1, seconds=4, **{
        'class': 'q3:PR_DF', Pilot.BALANCED_Q3_ORDER: True})
    # The older Q3 would lead the worker's age-based order. The controller's
    # cross-M order takes precedence, and an incompatible head can be skipped.
    assert offer(120, demand=[lighter, older])['pbs_live_headroom']['jobs'] == ['light-q3', 'heavy']
    assert offer(120, demand=[dict(lighter, cpu=30), older])['pbs_live_headroom']['jobs'] == ['heavy']


def test_unified_launch_pacing_ignores_an_isolated_memory_drop_and_closes_on_sustained_loss(monkeypatch):
    monkeypatch.setenv('PBS_JOBID', 'job.pbs')
    monkeypatch.setenv('RPE_PBS_Q3_ALLOCATION_DIR', '/pbs/session')
    profile = dict(host_id='local', **{Pilot.UNIFIED: True, Pilot.PBS_POLICY:
        dict(job_id='job.pbs', allocation_dir='/pbs/session', memory_bytes=350*Pilot.GIB)})
    demand = [dict(job='next', cpu=2, age=0, seconds=20, **{'class': 'q3:synthetic'})]
    starting = dict(state='STARTING', dp_workers=2)
    previous = [(i*.5, 170*Pilot.GIB) for i in range(120)]

    def offer(history, now, free, jobs=(starting,)):
        report = dict(limits={}, feedback=dict(live_headroom_ready=demand))
        Pilot.unified_offer(profile, report, jobs,
            dict(allocation_bounds_complete=True, allowed_cpu_count=96, observed_live_cpu_cores=60,
                 machine_mem_total_bytes=350*Pilot.GIB, machine_mem_available_bytes=int(free*Pilot.GIB),
                 clock=dict(monotonic=now)),
            deque(history), {})
        return report['pbs_live_headroom']

    just_fell = offer(previous, 60, 167)
    assert just_fell['jobs'] == ['next']
    assert just_fell['guard_bytes'] == just_fell['launch_guard_bytes'] == Pilot.PBS_MEMORY_FLOOR
    old = Pilot.needed_headroom([previous[-1], (60, 167*Pilot.GIB)])
    assert old > 70*Pilot.GIB

    falling = [(t, (80-t)*Pilot.GIB) for t in range(48, 60, 2)]
    assert offer(falling, 60, 20)['wait'] == 'LIVE_MEMORY_HEADROOM_WAIT'
    rate = Pilot.sustained_memory_loss([*falling, (60, 20*Pilot.GIB)])
    assert rate == Pilot.GIB
    assert Pilot.emergency_memory_loss(20*Pilot.GIB, rate)[1] is None
    assert Pilot.emergency_memory_loss(18*Pilot.GIB, rate)[1] == 'MEMORY_EMERGENCY_PROJECTED'


def test_short_measured_signals_expand_only_their_live_launch_budget(monkeypatch):
    monkeypatch.setenv('PBS_JOBID', 'job.pbs')
    monkeypatch.setenv('RPE_PBS_Q3_ALLOCATION_DIR', '/pbs/session')
    profile = dict(host_id='local', **{Pilot.UNIFIED: True, Pilot.PBS_POLICY:
        dict(job_id='job.pbs', allocation_dir='/pbs/session', memory_bytes=350*Pilot.GIB)})
    signal = 'preparation:signal:HCHAIN_SCOPED:same-runtime'
    other = 'preparation:signal:HCHAIN_SCOPED:unmeasured'
    demand = [
        dict(job='needed', cpu=2, age=0, seconds=30, **{'class': signal}),
        *(dict(job=f'signal-{n}', cpu=2, age=0, seconds=6, **{'class': signal}) for n in range(9)),
    ]
    terminal = dict(state='TRANSFERRED', resource_class=signal, terminal_success=True,
                    max_wall_seconds=7, peak_rss_bytes=Pilot.GIB, terminal_samples=6)

    def offer(sample=terminal, *, free=128, used=0, candidates=demand, pending=None):
        report = dict(limits={}, feedback=dict(live_headroom_ready=candidates))
        Pilot.unified_offer(profile, report, [sample], dict(allocation_bounds_complete=True,
            allowed_cpu_count=20, observed_live_cpu_cores=used,
            machine_mem_total_bytes=350*Pilot.GIB, machine_mem_available_bytes=free*Pilot.GIB,
            clock=dict(monotonic=20, epoch=200)), deque([(19, free*Pilot.GIB)]), {}, pending_poll=pending)
        return report['pbs_live_headroom']

    expanded = offer()
    assert expanded['launch_window'] == 3 and expanded['signal_launch_window'] == 8
    assert expanded['jobs'] == [row['job'] for row in demand[:8]]
    assert expanded[Pilot.LIVE_SELECTION_BUDGET]['launches'] == 3
    budget = Pilot.LiveSelectionBudget.from_offer(expanded)
    for kind in (other, 'preparation:compile:HCHAIN_SCOPED:other', 'q3:finite_support'):
        assert budget.fit(kind, 2, False) == 2
        budget.charge(2, False, kind=kind)
    assert budget.fit(other, 2, False) is None
    for _ in range(5):
        assert budget.fit(signal, 2, False) == 2
        budget.charge(2, False, kind=signal)
    assert budget.fit(signal, 2, False) is None

    assert len(offer(dict(terminal, terminal_success=False))['jobs']) == 3
    assert len(offer(dict(terminal, max_wall_seconds=11))['jobs']) == 3
    assert len(offer(dict(terminal, peak_rss_bytes=9*Pilot.GIB))['jobs']) == 3
    assert len(offer(dict(terminal, resource_class=other))['jobs']) == 3
    reserved = dict(expanded, **{Pilot.LIVE_SELECTION_BUDGET:
        dict(expanded[Pilot.LIVE_SELECTION_BUDGET], cpu=8)})
    pending = dict(slots=4, resource_report=dict(pbs_live_headroom=reserved))
    during_poll = offer(pending=pending)
    assert during_poll[Pilot.LIVE_SELECTION_BUDGET]['launches'] == 0
    assert during_poll[Pilot.LIVE_SELECTION_BUDGET]['signal_launches'] == 4
    assert len(offer(used=18)['jobs']) == 1
    assert offer(free=7)['wait'] == 'LIVE_MEMORY_HEADROOM_WAIT'


def test_measured_compile_fills_unused_startup_headroom_without_lending_slots(monkeypatch):
    monkeypatch.setenv('PBS_JOBID', 'job.pbs')
    monkeypatch.setenv('RPE_PBS_Q3_ALLOCATION_DIR', '/pbs/session')
    profile = dict(host_id='local', **{Pilot.UNIFIED: True, Pilot.PBS_POLICY:
        dict(job_id='job.pbs', allocation_dir='/pbs/session', memory_bytes=350*Pilot.GIB)})
    light = 'preparation:compile:HCHAIN_SCOPED:source:2:::family:shape:2:8:9:2:7'
    cold = 'preparation:compile:HCHAIN_SCOPED:source:2:::family:shape:2:9:10:2:8'
    signal = 'preparation:signal:HCHAIN_SCOPED:measured'
    terminal = dict(state='TRANSFERRED', resource_class=light, terminal_success=True,
                    max_wall_seconds=40, peak_rss_bytes=2*Pilot.GIB, measured_compile_samples=5)
    starting = dict(state='STARTING', dp_workers=2)
    jobs = [dict(job=f'c{i}', cpu=2, age=0, seconds=i+1, **{'class': light}) for i in range(7)]
    jobs.extend((dict(job='cold', cpu=2, age=20, seconds=1, **{'class': cold}),
                 dict(job='signal', cpu=2, age=20, seconds=1, **{'class': signal})))

    def offer(sample=terminal, *, free=128, previous=None, used=0, pending=None, accepting=True, signal_sample=False,
              declared=None):
        terminal_jobs = [sample]
        if signal_sample:
            terminal_jobs.append(dict(terminal, resource_class=signal, max_wall_seconds=1, terminal_samples=5))
        report = dict(limits={}, storage=dict(accepting_new_jobs=accepting), **{Pilot.PHASED_Q3: True},
                      feedback=dict(live_headroom_ready=jobs, declared_task_class_resources=declared))
        history = ([(19, free*Pilot.GIB)] if previous is None else
                   [(20-2*i, round((free+(previous-free)*i/3)*Pilot.GIB)) for i in (3, 2, 1)])
        Pilot.unified_offer(profile, report, [starting]*3+terminal_jobs,
            dict(allocation_bounds_complete=True, allowed_cpu_count=20, observed_live_cpu_cores=used,
                 machine_mem_total_bytes=350*Pilot.GIB, machine_mem_available_bytes=free*Pilot.GIB,
                 clock=dict(monotonic=20, epoch=200)),
            deque(history), {}, pending_poll=pending)
        return report['pbs_live_headroom']

    assert offer()['jobs'] == [f'c{i}' for i in range(7)]
    assert offer()['extra_compile_launches'] == 7
    assert offer(signal_sample=True)['jobs'] == ['signal', *[f'c{i}' for i in range(6)]]
    for sample in (dict(terminal, measured_compile_samples=4), dict(terminal, terminal_success=False),
                   dict(terminal, peak_pss_charge_bytes=7*Pilot.GIB),
                   dict(terminal, resource_class=light+':other-runtime')):
        assert offer(sample)['jobs'] == []
    assert not offer(previous=155)['jobs']
    assert not offer(accepting=False)['jobs']
    assert not offer(declared={light: {'explicit_memory_bytes': 9*Pilot.GIB}})['jobs']
    assert not offer(used=18)['jobs']
    assert len(offer(used=12)['jobs']) == 1
    ready = offer()
    budget = Pilot.LiveSelectionBudget.from_offer(ready)
    assert budget.fit(cold, 2, False) is None
    assert budget.fit(signal, 2, False) is None
    assert budget.fit('q3:other', 1, phased=True) is None
    assert budget.fit(light, 2, False) == 2
    mixed = {Pilot.LIVE_SELECTION_BUDGET: dict(ready[Pilot.LIVE_SELECTION_BUDGET],
        launches=1, admissions=8, cpu=16, preflight_replacements=1)}
    budget = Pilot.LiveSelectionBudget.from_offer(mixed)
    assert budget.fit('q3:other', 1, phased=True) == 1
    budget.charge(1, phased=True)
    assert budget.fit(cold, 2, False) is None
    assert budget.fit(light, 2, False) == 2
    budget = Pilot.LiveSelectionBudget.from_offer(mixed)
    budget.charge(2, phased=False, kind=cold)
    assert budget.fit('q3:other', 1, phased=True) is None
    pending = dict(slots=7, resource_report=dict(pbs_live_headroom=ready))
    assert offer(pending=pending)['poll_reserved_launches'] == 7
    assert offer(pending=pending)['jobs'] == []


def test_measured_compile_fills_live_cpu_slack_under_a_node_wide_growth_guard(monkeypatch):
    monkeypatch.setenv('PBS_JOBID', 'job.pbs')
    monkeypatch.setenv('RPE_PBS_Q3_ALLOCATION_DIR', '/pbs/session')
    profile = dict(host_id='local', **{Pilot.UNIFIED: True, Pilot.PBS_POLICY:
        dict(job_id='job.pbs', allocation_dir='/pbs/session', memory_bytes=350*Pilot.GIB)})
    light = 'preparation:compile:HCHAIN_SCOPED:source:2:::family:shape:2:8:9:2:7'
    cold = 'q3:unmeasured'
    completed = dict(state='TRANSFERRED', resource_class=light, terminal_success=True,
                     measured_compile_samples=25, peak_rss_bytes=2*Pilot.GIB)
    ready = [dict(job=f'compile{i}', cpu=2, age=0, seconds=10, **{'class':light}) for i in range(50)]
    ready.append(dict(job='cold-q3', cpu=2, age=100, seconds=10, **{'class':cold}))

    def offer(*, free=332.5, used=33, sample=completed, starting=(), storage=True, pending=None,
              phased=False, extra_jobs=(), growth=2.5):
        demand = [*ready[:-1], dict(ready[-1], **{Pilot.PHASED_Q3: True})] if phased else ready
        report = dict(limits={}, storage=dict(accepting_new_jobs=storage),
                      feedback=dict(live_headroom_ready=demand))
        report['permits'] = Pilot.unified_offer(profile, report, [*starting, sample, *extra_jobs],
            dict(allocation_bounds_complete=True, allowed_cpu_count=94, observed_live_cpu_cores=used,
                 machine_mem_total_bytes=350*Pilot.GIB, machine_mem_available_bytes=int(free*Pilot.GIB),
                 clock=dict(monotonic=20)),
            deque((20-2*i, round((free+.8*growth*2*i)*Pilot.GIB)) for i in (3, 2, 1)),
            {}, pending_poll=pending)
        return report

    report = offer()
    live = report['pbs_live_headroom']
    assert live['launch_window'] == 1
    assert 'cold-q3' in live['jobs']
    assert report['slots'] == 30 and live['extra_compile_launches'] == 29
    budget = Pilot.LiveSelectionBudget.from_offer(live)
    assert budget.admissions == 30 and budget.compile_launches == 29
    assert budget.fit(cold, 2, False) == 2
    budget.charge(2, False, kind=cold)
    assert budget.fit(cold, 2, False) is None
    assert budget.fit(light, 2, False) == 2

    cpu_sample = dict(completed, measured_compile_cpu_samples=5, measured_compile_cpu_total=5*1.311)
    cpu_offer = offer(sample=cpu_sample)
    cpu_budget = Pilot.LiveSelectionBudget.from_offer(cpu_offer['pbs_live_headroom'])
    assert cpu_budget.fit(light, 2, False) == pytest.approx(1.25*1.311)
    assert cpu_budget.fit(cold, 2, False) == 2
    assert cpu_offer['slots'] == 37
    assert offer(sample=dict(cpu_sample, measured_compile_cpu_samples=4))['slots'] == report['slots']
    assert offer(sample=dict(cpu_sample, measured_compile_cpu_total=float('inf')))['slots'] == report['slots']
    assert offer(sample=cpu_sample, free=66)['slots'] == 0

    mixed = offer(phased=True)
    mixed_budget = Pilot.LiveSelectionBudget.from_offer(mixed['pbs_live_headroom'])
    assert mixed['slots'] == 31 and mixed_budget.compile_launches == 30
    assert mixed_budget.preflights == 1
    assert 'cold-q3' in mixed['pbs_live_headroom']['jobs']
    assert offer(phased=True, used=93)['pbs_live_headroom']['jobs'] == ['cold-q3']

    current = dict(slots=report['slots'], resource_report=report)
    waiting = offer(pending=current)
    assert waiting['pbs_live_headroom']['poll_reserved_launches'] == 30
    assert waiting['slots'] == 0
    prepared = dict(state='STARTING', attempt_id='prepared', resource_class=cold,
                    **{Pilot.PHASED_Q3: 'ready'})
    measured_q3 = dict(state='TRANSFERRED', resource_class=cold, terminal_success=True,
                       terminal_samples=5, max_wall_seconds=90, peak_rss_bytes=Pilot.GIB//4)
    during = offer(used=34, pending=current, starting=[prepared], extra_jobs=[measured_q3], growth=1)
    assert during['permits'] == []  # the old offer is using the remaining CPU
    during = offer(used=20, pending=current, starting=[prepared], extra_jobs=[measured_q3], growth=1)
    assert during['pbs_live_headroom']['poll_reserved_launches'] == 30
    assert during['pbs_live_headroom']['poll_startup_pacing_reservations'] < 30
    assert during['permits'] == ['prepared']
    unverified = offer(used=20, pending=current, starting=[prepared], extra_jobs=[measured_q3],
                       sample=dict(completed, measured_compile_samples=4), growth=1)
    assert unverified['permits'] == []
    assert offer(used=92)['slots'] == 1
    assert offer(sample=dict(completed, measured_compile_samples=4))['slots'] == 1
    assert offer(starting=[dict(state='STARTING', dp_workers=2)]*4)['slots'] == 0
    assert offer(free=66)['slots'] == 0
    assert offer(storage=False)['slots'] == 0


def test_live_launch_window_refills_from_densely_observed_early_growth(monkeypatch):
    monkeypatch.setenv('PBS_JOBID', 'job.pbs')
    monkeypatch.setenv('RPE_PBS_Q3_ALLOCATION_DIR', '/pbs/session')
    profile = dict(host_id='local', **{Pilot.UNIFIED: True, Pilot.PBS_POLICY:
        dict(job_id='job.pbs', allocation_dir='/pbs/session', memory_bytes=350*Pilot.GIB)})
    jobs = [dict(state='RUNNING', launch_observed=True, recent_live_launch=True,
                 startup_rss_growth_bytes=0)]*3
    ready = [dict(job=str(i), cpu=1, age=0, seconds=10, **{'class':'q3:cold'}) for i in range(30)]

    def offer(points):
        report = dict(limits={}, feedback=dict(live_headroom_ready=ready))
        Pilot.unified_offer(profile, report, jobs, dict(allocation_bounds_complete=True,
            allowed_cpu_count=30, observed_live_cpu_cores=3, machine_mem_total_bytes=350*Pilot.GIB,
            machine_mem_available_bytes=160*Pilot.GIB, clock=dict(monotonic=20)), deque(points), {})
        return report

    sparse = offer([(14,160*Pilot.GIB), (19,160*Pilot.GIB)])
    dense = offer([(second,160*Pilot.GIB) for second in range(14,20)])
    assert 0 < sparse['slots'] < dense['slots']
    falling = offer([(second,(160+(20-second)*15)*Pilot.GIB) for second in range(14,20)])
    assert falling['slots'] < dense['slots']


def test_audit_stall_observation_requires_continuous_inactive_cpu_and_phase(tmp_path, monkeypatch):
    (tmp_path/'JOB_STAGES.jsonl').touch()
    progress_file = tmp_path/Pilot.PRICE_PROGRESS
    progress_file.write_text(json.dumps(dict(stage='PRICE_MEASUREMENT', monotonic=0)))
    sample = dict(cpu_sample_consistent=True, sampled_pids=3, cpu_seconds=20.)
    monkeypatch.setattr(Pilot.Resources, 'owned_tree_sample', lambda pid, *, all_threads: sample)
    monkeypatch.setattr(Pilot, 'PRICE_AUDIT_IDLE_SECONDS', 30)
    progress = Pilot.PriceAuditProgress(tmp_path)
    assert progress.stalled(123, 0) is None
    assert progress.stalled(123, 10) is None
    sample['cpu_seconds'] += 2
    assert progress.stalled(123, 20) is None
    assert progress.stalled(123, 30) is None
    progress_file.write_text(json.dumps(dict(stage='PRICE_VALIDATION', monotonic=40)))
    assert progress.stalled(123, 40) is None
    sample['cpu_sample_consistent'] = False
    assert progress.stalled(123, 50) is None
    sample['cpu_sample_consistent'] = True
    for now in (60, 70, 80):
        assert progress.stalled(123, now) is None
    proof = progress.stalled(123, 90)
    assert proof['reason'] == Pilot.STALLED
    assert proof['stalled_seconds'] == 30 and proof['observed_processes'] == 3


@pytest.mark.parametrize(('method', 'saved_output'), [
    ('FULL_PF', False), ('PREPARATION:compile', False), (Pilot.AUDIT, False), (Pilot.AUDIT, True),
])
def test_live_stop_requeues_same_request_unless_output_exists(tmp_path, monkeypatch, method, saved_output):
    monkeypatch.setenv('PBS_JOBID', '123.pbs')
    allocation = tmp_path/'allocations'/'a'
    monkeypatch.setenv('RPE_PBS_Q3_ALLOCATION_DIR', str(allocation))
    run = tmp_path/'independent-search'/'parts'/'same-run'
    store = Store.JobStore(run/'distributed'/'QUEUE.sqlite3')
    preparation = method.startswith('PREPARATION:')
    request = dict(route=dict(kind='preparation' if preparation else 'artificial'))
    if preparation:
        request['preparation'] = dict(artificial=True, provider='HCHAIN_SCOPED',
                                      stage=method.split(':')[1], outputs=['prices/saved.json'])
    job = run/'jobs'/method/'same-job'
    job.mkdir(parents=True)
    assert store.reserve(method, job.name, request, 'UNLIMITED', True)
    expected_event = 'PREPARATION_RELEASE_REQUEUED' if preparation else 'Q3_TECHNICAL_REQUEUED'
    profile = dict(work_dir=str(run/'worker'), host_id='local', **{Pilot.UNIFIED: True, Pilot.PBS_POLICY:
        dict(allocation_dir=str(allocation), job_id='123.pbs', memory_bytes=64*Pilot.GIB)})
    state = SimpleNamespace(cv=Condition(), approved=True, failure=None, closed=False, tasks={}, budgets={method:'UNLIMITED'})
    restored = []
    ex = SimpleNamespace(state=state, store=store, run_dir=run, worker_contact={}, worker_contact_lock=Lock(),
        distributed=dict(execution_hosts=['local'],local_worker=profile), preparation_holds={}, uncounted=set(),
        pbs_held_methods=(), _preparation_failure_retry_budget=lambda _: 'UNLIMITED',
        _rpc_queue_lock=lambda *args:state.cv, _user_stop_requested=lambda:False,
        _restore_task=lambda row,**kwargs: restored.append(row), log=lambda **kwargs:None)
    for name in ('_independent_local_host', '_recover_local_pressure_audit',
                 '_live_pressure_budget', '_may_interrupt_for_live_memory', '_sync_ledger'):
        setattr(ex, name, MethodType(getattr(DistributedExecutor,name), ex))
    before = None
    for number in (1, 2):
        launch = dict(free_bytes=(number+2)*Pilot.GIB, occupied=number)
        row, = store.claim('local',1,assignment_detail={
            Pilot.ASSIGNED:True,Pilot.UNIFIED:True,Pilot.LIVE_LAUNCH:launch})
        identity = {key:row[key] for key in Pilot.IDENTITY}
        if before:
            assert identity['request_sha256']==before['request_sha256']
            assert identity['attempt_id']!=before['attempt_id']
        before = identity
        attempt = identity['attempt_id']
        store.update('local',job.name,attempt,'RUNNING')
        proof = dict(identity, drained=True, live_headroom=True, interruptible_at_stop=5, pbs_job_id='123.pbs')
        if method == Pilot.AUDIT:
            proof['reason'] = Pilot.STALLED
        detail = dict(resource_released=True, automatic_retry=False, **{Pilot.ENDED:proof})
        worker = run/'worker'/job.name/attempt
        worker.mkdir(parents=True)
        marker = dict(pid=2**30, session_id=2**30)
        owner = dict(identity, supervisor_pid=marker['pid'], pbs_job_id='123.pbs', allocation_dir=str(allocation))
        for name, value in {
            'ASSIGNMENT.json':dict(identity, method=method, request=request, **{Pilot.ASSIGNED:True,Pilot.UNIFIED:True}),
            'WORKER_STATE.json':dict(state='UNKNOWN',detail=detail),
            'PROCESS_RETURN.json':dict(signal=15,**{Pilot.ENDED:proof}),
            'PBS_ATTEMPT_OWNER.json':owner, 'SUPERVISOR_STARTED.json':marker, 'SUPERVISOR_LAUNCH.json':marker,
            'TRANSPORT_TIMING.jsonl':stamp(),
        }.items():
            (worker/name).write_text(json.dumps(value)+'\n')
        (worker/'WORKER_PROCESS.lock').touch()
        (job/'LAUNCH.json').write_text(attempt)
        message = dict(identity, host_id='local',state='UNKNOWN',detail=detail)
        if saved_output:
            saved = worker/'prices/saved.json'
            saved.parent.mkdir()
            saved.write_text('existing receipt')
            reported = store.report_worker_state('local', message)
            with state.cv:
                assert ex._recover_local_pressure_audit(reported, job, None) is None
            assert not restored and store.row(job.name)['state'] == 'UNKNOWN'
            assert saved.read_text() == 'existing receipt'
            return
        recovery = DistributedExecutor.rpc(ex,'/v1/state',message)
        assert recovery['retired_attempt']['event']==expected_event
        assert DistributedExecutor.rpc(ex,'/v1/state',message)==recovery
        assert len(restored)==number
        assert restored[-1]['detail']=={Pilot.LIVE_RETRY:dict(launch, occupied=4)}
        assert (job/'attempt-history'/attempt/'LAUNCH.json').read_text()==attempt
        assert store.technical_retry_charges(method)==number
    if method == Pilot.AUDIT:
        assert store.preparation_retry_count(job.name) == 2
    assert not Pilot.request_allows_pressure_stop(dict(original_contract=dict(automatic_retry=False)))


@pytest.mark.parametrize('trigger', ['pressure', 'handoff', 'stale_handoff', 'stall'])
def test_live_supervisor_stops_a_real_synthetic_child(tmp_path, trigger):
    code = """
from pathlib import Path
import json, os, signal, subprocess, sys, time
from trottertracks import rpe_local_audit_pilot as P
attempt = Path(sys.argv[1])
attempt.mkdir(parents=True)
stalled = sys.argv[2] == 'stall'
handed_off = sys.argv[2] in ('handoff', 'stale_handoff')
stale = sys.argv[2] == 'stale_handoff'
allocation = '/pbs/fixture'
os.environ.update(PBS_JOBID='synthetic.pbs', RPE_PBS_Q3_ALLOCATION_DIR=allocation)
profile = dict(host_id='local', **{P.UNIFIED: True, P.PBS_POLICY:
    dict(allocation_dir=allocation, job_id='synthetic.pbs', memory_bytes=64*P.GIB)})
assignment = dict(job_id='synthetic-q3', attempt_id='attempt', request_sha256='fixture',
                  method='FULL_PF', request={}, **{P.ASSIGNED:True,P.UNIFIED:True})
if stalled:
    assignment.update(method=P.AUDIT, request=dict(preparation=dict(
        provider='HCHAIN_SCOPED', stage='audit', outputs=['prices/result.json'])))
    (attempt/'JOB_STAGES.jsonl').touch()
    P.MONITOR_INTERVAL = .025
    P.PRICE_AUDIT_SAMPLE_INTERVAL = .05
    P.PRICE_AUDIT_IDLE_SECONDS = .2
if handed_off:
    directory = attempt.parents[1]/'PBS_AUDIT_PRESSURE'
    directory.mkdir()
    (directory/'STOP_TARGET').write_text(json.dumps(dict(attempt='attempt.json',
        selected_at=time.monotonic(), threshold_bytes=36*P.GIB, selection_seconds=.01)))
    # The chosen supervisor checks fresh headroom without picking again.
    def unexpected_selection(*_, **kwargs):
        raise AssertionError('shared target was selected again')
    P.stop_candidate = unexpected_selection
owner = dict({k: assignment[k] for k in P.IDENTITY}, supervisor_pid=os.getpid(),
             pbs_job_id='synthetic.pbs', allocation_dir=allocation)
assert P.authorized(profile, assignment, owner=owner)
P.Resources.resource_snapshot = lambda _: dict(allocation_bounds_complete=True,
    machine_mem_total_bytes=64*P.GIB, machine_mem_available_bytes=(32 if stalled or stale else 4)*P.GIB)
child = subprocess.Popen([sys.executable,'-c',f'import time;time.sleep({1 if stale else 20})'],process_group=0)
try:
    code, stopped, proof = P.wait_pbs_adapter(child, attempt, profile, assignment, owner, 0,
                                             lambda path, value: path.write_text(json.dumps(value)))
    if stale:
        assert code == 0 and not stopped and proof is None
    else:
        assert code == -signal.SIGTERM and not stopped
        assert proof['live_headroom'] and proof['drained'] and proof['interruptible_at_stop'] == 1
        assert proof['reason'] == (P.STALLED if stalled else 'MEMORY_EMERGENCY_BOUNDARY')
        if handed_off:
            assert proof['pressure_threshold_bytes'] == 11*P.GIB
            assert proof['available_before_bytes'] == 4*P.GIB
            assert 0 <= proof['pressure_pickup_seconds'] < P.PRESSURE_TARGET_SECONDS
finally:
    if child.poll() is None:
        child.kill()
        child.wait()
"""
    subprocess.run([sys.executable,'-B','-c',code,str(tmp_path/'worker'/'job'/'attempt'),
                    trigger],
                   start_new_session=True,check=True,timeout=7)


def test_pressure_ranking_reuses_pss_and_accounts_for_the_allocation_deficit(tmp_path, monkeypatch):
    directory = tmp_path/'PBS_AUDIT_PRESSURE'
    directory.mkdir()
    now = stamp()
    for job, pid, memory in (('recent', 21, 9), ('larger', 22, 31)):
        attempt = tmp_path/job/job
        attempt.mkdir(parents=True)
        (directory/(job+'.json')).write_text(json.dumps(dict(job_id=job, pid=pid,
            supervisor=pid+100, started=now['monotonic']+pid, live_headroom=False)))
        (attempt/'OWNED_RESOURCES.json').write_text(json.dumps(dict(attempt_id=job,
            current_pss_bytes=memory*Pilot.GIB, pss_last_attempt=now)))
    monkeypatch.setattr(Pilot.os, 'getsid', lambda pid: pid+100)
    monkeypatch.setattr(Pilot.os, 'getpgid', lambda pid: pid)

    def unexpected_sample(*args, **kwargs):
        pytest.fail('a fresh PSS sample should be reused for stop ranking')

    monkeypatch.setattr(Pilot.Resources, 'owned_tree_sample', unexpected_sample)
    binding = dict(memory_bytes=48*Pilot.GIB)
    resources = dict(allocation_bounds_complete=True, machine_mem_total_bytes=64*Pilot.GIB,
                     machine_mem_available_bytes=6*Pilot.GIB)
    assert Pilot.pbs_headroom(binding, resources) == 0
    headroom = Pilot.pbs_headroom(binding, resources, include_deficit=True)
    assert headroom == -10*Pilot.GIB
    assert Pilot.stop_candidate(directory, Pilot.PBS_MEMORY_FLOOR-headroom).stem == 'larger'
    recent, larger = (directory/(job+'.json') for job in ('recent', 'larger'))
    for entry in (recent, larger):
        running = json.loads(entry.read_text())
        entry.write_text(json.dumps(dict(running, memory_groups=['/cgroup/'+entry.stem])))
    assert Pilot.stop_candidate(directory, Pilot.PBS_MEMORY_FLOOR, cgroup='/cgroup/larger') == larger
    (tmp_path/'larger'/'larger'/'JOB_STAGES.jsonl').write_text(
        json.dumps(dict(event='PREPARATION_BODY_END', returncode=0))+'\n')
    assert Pilot.stop_candidate(directory, Pilot.PBS_MEMORY_FLOOR, cgroup='/cgroup/larger') is None
    assert Pilot.stop_candidate(directory, Pilot.PBS_MEMORY_FLOOR).stem == 'recent'


def test_verified_shared_reservation_counts_physical_free_and_tighter_cgroup(monkeypatch):
    g = Pilot.GIB
    binding = dict(job_id='h8.pbs', allocation_dir='/fixture', memory_bytes=175*g)
    sample = dict(machine_mem_total_bytes=round(376.584*g), machine_mem_available_bytes=268*g,
                  allocation_bounds_complete=True)
    legacy = Pilot.pbs_headroom(binding, sample)
    old_guard = Pilot.needed_headroom([(0, legacy+round(3.154*g)), (.5, legacy)])
    assert legacy <= old_guard
    full = dict(binding, memory_bytes=350*g, part_memory_bytes=175*g)
    monkeypatch.setenv(Pilot.ALLOCATION_MEMORY_ENV, json.dumps(full))
    whole, scope = Pilot.allocation_memory(binding)
    assert scope == 'VERIFIED_PBS_ALLOCATION'
    usable = Pilot.pbs_headroom(whole, sample)
    assert usable/g == pytest.approx(241.416)
    assert Pilot.emergency_memory_loss(usable, 0)[1] is None
    capped = Pilot.pbs_headroom(whole, dict(sample, remaining_group_memory_bytes=11*g))
    assert Pilot.emergency_memory_loss(capped, 0)[1] == 'MEMORY_EMERGENCY_BOUNDARY'
    low = Pilot.pbs_headroom(whole, dict(sample, machine_mem_available_bytes=28*g))
    assert Pilot.emergency_memory_loss(low, 0)[1] == 'MEMORY_EMERGENCY_BOUNDARY'
    assert Pilot.allocation_memory(dict(binding, job_id='other.pbs'))[1] == 'PBS_BINDING_FALLBACK'
    assert Pilot.allocation_memory(dict(binding, allocation_dir='/other'))[1] == 'PBS_BINDING_FALLBACK'


def test_shared_pressure_rechecks_memory_before_stopping_a_second_part(tmp_path):
    supervisor = """
from pathlib import Path
import json, os, subprocess, sys
from trottertracks import rpe_local_audit_pilot as P
base, part = Path(sys.argv[1]), sys.argv[2]
attempt = base/part/'worker'/'job'/'attempt'
attempt.mkdir(parents=True)
allocation = base/'alloc'
binding = dict(job_id='fixture.pbs', allocation_dir=str(allocation), memory_bytes=48*P.GIB)
os.environ.update(PBS_JOBID=binding['job_id'], RPE_PBS_Q3_ALLOCATION_DIR=str(allocation))
os.environ[P.ALLOCATION_MEMORY_ENV] = json.dumps(dict(binding, memory_bytes=96*P.GIB,
                                                     part_memory_bytes=48*P.GIB))
profile = dict(host_id='local', **{P.UNIFIED: True, P.PBS_POLICY: binding})
identity = dict(job_id='job', attempt_id='attempt', request_sha256=part)
assignment = dict(identity, method='FULL_PF', request={}, **{P.ASSIGNED:True,P.UNIFIED:True})
owner = dict(identity, supervisor_pid=os.getpid(), pbs_job_id=binding['job_id'],
             allocation_dir=str(allocation), clock_id=P.PBS.stamp()['clock_id'])
def write(path, value):
    path.write_text(json.dumps(value))
write(attempt/P.PBS.OWNER, owner)
write(attempt/'ASSIGNMENT.json', assignment)
write(attempt/'OWNED_RESOURCES.json', dict(attempt_id='attempt', cpu_seconds=1 if part=='first' else 100,
    pss_last_attempt=P.PBS.stamp(), current_pss_bytes=14*P.GIB, current_private_dirty_bytes=12*P.GIB))
P.MONITOR_INTERVAL = .1
def snapshot(_):
    available = 60 if (base/'recovered').exists() or not (base/'pressure').exists() else 4
    return dict(allocation_bounds_complete=True, machine_mem_total_bytes=96*P.GIB,
                machine_mem_available_bytes=available*P.GIB)
P.Resources.resource_snapshot = snapshot
body = 'import os,pathlib,signal,sys,time; path=pathlib.Path(sys.argv[1]); '
body += 'signal.signal(signal.SIGTERM,lambda *_:(path.touch(),signal.signal(signal.SIGTERM,signal.SIG_DFL),os.kill(os.getpid(),signal.SIGTERM))); '
body += 'pathlib.Path(sys.argv[2]).touch(); time.sleep(2.5)'
child = subprocess.Popen([sys.executable,'-c',body,str(base/'recovered'),str(base/(part+'.ready'))],process_group=0)
try:
    code, stopped, proof = P.wait_pbs_adapter(child, attempt, profile, assignment, owner, 0, write)
    write(base/(part+'.result'), dict(code=code, stopped=stopped, proof=proof))
finally:
    if child.poll() is None:
        child.kill()
        child.wait()
"""
    import time

    allocation = tmp_path/'alloc'
    allocation.mkdir()
    processes = [subprocess.Popen([sys.executable, '-B', '-c', supervisor, str(tmp_path), part],
                                  start_new_session=True) for part in ('first', 'second')]
    try:
        directory = allocation/'PBS_AUDIT_PRESSURE'
        deadline = time.monotonic()+3
        while (len(list(directory.glob('*.json'))) < 2 or len(list(tmp_path.glob('*.ready'))) < 2) and time.monotonic() < deadline:
            time.sleep(.025)
        assert len(list(directory.glob('*.json'))) == 2
        assert len(list(tmp_path.glob('*.ready'))) == 2
        (tmp_path/'pressure').touch()
        assert [process.wait(timeout=6) for process in processes] == [0, 0]
        first, second = (json.loads((tmp_path/(part+'.result')).read_text()) for part in ('first', 'second'))
        assert first['code'] == -15 and first['proof']['drained']
        assert first['proof']['available_after_bytes'] == 60*Pilot.GIB
        assert first['proof']['pressure_memory_scope'] == 'VERIFIED_PBS_ALLOCATION'
        assert second == dict(code=0, stopped=False, proof=None)
        assert json.loads((directory/'RECHECK').read_text())['available_after_signal_bytes'] == 60*Pilot.GIB
    finally:
        for process in processes:
            if process.poll() is None:
                process.kill()
                process.wait()


def test_compile_pss_limits_offers_and_reserves_pending_controller_selection(monkeypatch):
    g = Pilot.GIB
    binding = dict(job_id='h6.pbs', allocation_dir='/fixture', memory_bytes=350*g)
    monkeypatch.setenv('PBS_JOBID', binding['job_id'])
    monkeypatch.setenv('RPE_PBS_Q3_ALLOCATION_DIR', binding['allocation_dir'])
    monkeypatch.setenv(Pilot.ALLOCATION_MEMORY_ENV, json.dumps(dict(binding, part_memory_bytes=350*g)))
    profile = dict(host_id='local', **{Pilot.UNIFIED: True, Pilot.PBS_POLICY: binding})
    kind = 'preparation:compile:HCHAIN_SCOPED:heavy'
    peak = dict(peak_pss_charge_bytes=10*g, peak_rss_bytes=18*g)
    demand = [dict(job=f'compile-{n}', cpu=1, age=0, seconds=10, **{'class': kind}) for n in range(29)]
    jobs = [dict(state='RUNNING', resource_class=kind, current_pss_bytes=9*g, current_rss_bytes=18*g,
                 launch_observed=True, recent_live_launch=True, dp_workers=1) for _ in range(16)]
    jobs += [dict(state='STARTING', resource_class=kind, dp_workers=1) for _ in range(2)]
    sample = dict(machine_mem_total_bytes=377*g, machine_mem_available_bytes=200*g,
                  allowed_cpu_count=96, observed_live_cpu_cores=40, allocation_bounds_complete=True,
                  pbs_part_base_memory_bytes=12*g, clock={'monotonic': 90})

    def offer(pending=None):
        report = dict(limits={}, feedback=dict(live_headroom_ready=demand))
        Pilot.unified_offer(profile, report, jobs, sample, deque([(89, 173*g)]),
                            {kind: peak}, pending_poll=pending)
        return report

    first = offer()
    live = first['pbs_live_headroom']
    assert live['unseen_compile_bytes'] == (16*6+2*15)*g
    assert live['compile_memory_bytes'] == 39*g  # 173 - 126 unseen - 8 floor
    assert first['slots'] == 2
    budget = Pilot.LiveSelectionBudget.from_offer(live)
    assert budget.compile_memory == 30*g and budget.memory_for(kind) == 15*g
    for _ in range(2):
        assert budget.fit(kind, 1, False) == 1
        budget.charge(1, False, kind=kind)
    assert budget.fit(kind, 1, False) is None
    pending = offer(dict(slots=first['slots'], resource_report=first))
    assert pending['pbs_live_headroom']['poll_reserved_compile_bytes'] == 30*g
    assert pending['slots'] == 0

    # In a shared allocation, the same part's memory comes from its owners.
    # The other part's load can lower physical free but is not billed here.
    part = dict(binding, memory_bytes=175*g)
    small = [dict(jobs[0], **{'current_pss_bytes': 10*g})]
    estimates = [Pilot.compile_memory_room(part, sample, small, {kind: peak}, {kind}, {},
                                           free=free*g, guard=8*g, pending=0)
                 for free in (241, 201)]
    assert [result[2] for result in estimates] == [148*g, 148*g]
    assert [result[0] for result in estimates] == [140*g, 140*g]
def test_width_worker_uses_live_policy_without_rewriting_its_profile(monkeypatch):
    profile = dict(host_id='local', slot_policy=dict(mode='auto',
                   resource_limits=dict(cpu_count=94, memory_bytes=350*Pilot.GIB)))
    monkeypatch.setenv(Pilot.UNIFIED_ENV, '1')
    monkeypatch.setenv('PBS_JOBID', '123.pbs')
    monkeypatch.setenv('RPE_PBS_Q3_ALLOCATION_DIR', '/allocation')
    monkeypatch.delenv('RPE_PBS_INDEPENDENT_PREPARATION', raising=False)
    assert Pilot.unified_binding(profile) is None
    assert not Pilot.audit_prefetch_enabled(profile)

    monkeypatch.setenv('RPE_PBS_INDEPENDENT_PREPARATION', '1')
    assert Pilot.unified_binding(profile) == dict(job_id='123.pbs', allocation_dir='/allocation',
                                                  memory_bytes=350*Pilot.GIB)
    assert Pilot.audit_prefetch_enabled(profile)
    assert Pilot.unified_binding(dict(profile, host_id='relay')) is None

    monkeypatch.delenv(Pilot.UNIFIED_ENV)
    assert Pilot.unified_binding(profile) is None
    assert Pilot.unified_binding(dict(profile, **{Pilot.UNIFIED: True})) == dict(
        job_id='123.pbs', allocation_dir='/allocation', memory_bytes=350*Pilot.GIB)


def test_unified_offer_records_the_bound_that_limited_it(monkeypatch):
    monkeypatch.setenv('PBS_JOBID', 'job.pbs')
    monkeypatch.setenv('RPE_PBS_Q3_ALLOCATION_DIR', '/pbs/session')
    profile = dict(host_id='local', **{Pilot.UNIFIED: True, Pilot.PBS_POLICY:
        dict(job_id='job.pbs', allocation_dir='/pbs/session', memory_bytes=350*Pilot.GIB)})
    history = [(i*.5, 170*Pilot.GIB) for i in range(25)]

    def offer(demand, jobs=(), *, readiness=None, used=60):
        report = dict(limits={}, feedback=dict(live_headroom_ready=demand))
        if readiness is not None:
            report['readiness_headroom_limit'] = readiness
        Pilot.unified_offer(profile, report, list(jobs),
            dict(allocation_bounds_complete=True, allowed_cpu_count=96, observed_live_cpu_cores=used,
                 machine_mem_total_bytes=350*Pilot.GIB, machine_mem_available_bytes=170*Pilot.GIB,
                 clock=dict(monotonic=12.)),
            deque(history), {})
        return report['pbs_live_headroom']

    rows = [dict(job='q%d' % i, cpu=1, age=0, seconds=20, **{'class': 'q3:synthetic'}) for i in range(30)]
    ordinary = offer(rows)
    bounds = ordinary['offer_bounds']
    assert len(ordinary['jobs']) == bounds['launch'] < bounds['memory_window'] == bounds['admission']
    assert ordinary['offer_limit'] == dict(stop='DEMAND_EXHAUSTED', skipped={'LAUNCH_WINDOW': 30-bounds['launch']})

    checks = [dict(row, **{Pilot.PHASED_Q3: True}) for row in rows]
    by_checks = offer(checks, readiness=2)
    assert len(by_checks['jobs']) == 2
    assert by_checks['offer_limit'] == dict(stop='DEMAND_EXHAUSTED', skipped={'PREFLIGHT_BUDGET': 28})
    by_memory = offer(checks)
    assert len(by_memory['jobs']) == by_memory['offer_bounds']['admission']
    assert by_memory['offer_limit'] == dict(stop='ADMISSION_BUDGET')
    by_cpu = offer(rows, used=96)
    assert by_cpu['jobs'] == [] and by_cpu['wait'] == 'CPU_CAPACITY_WAIT'
    assert by_cpu['offer_limit']['stop'] == 'CPU_CAPACITY_WAIT'
    tight = offer(rows, used=95)
    assert len(tight['jobs']) == 1 < tight['offer_bounds']['launch']
    assert tight['offer_limit'] == dict(stop='DEMAND_EXHAUSTED', skipped={'CPU': 29})


@pytest.mark.parametrize('stage', ['compile', 'audit'])
def test_h6_price_memory_keeps_one_heavy_owner_and_light_work(monkeypatch, stage):
    g = Pilot.GIB
    binding = dict(job_id='job.pbs', allocation_dir='/pbs/session', memory_bytes=350*g)
    monkeypatch.setenv('PBS_JOBID', binding['job_id'])
    monkeypatch.setenv('RPE_PBS_Q3_ALLOCATION_DIR', binding['allocation_dir'])
    monkeypatch.setenv(Pilot.ALLOCATION_MEMORY_ENV, json.dumps(dict(binding, part_memory_bytes=350*g)))
    profile = dict(host_id='local', **{Pilot.UNIFIED: True, Pilot.PBS_POLICY: binding})
    kind = f'preparation:{stage}:HCHAIN_SCOPED:source:2:::HCHAIN_PRICE_LOAD_V1:shape:False:18:19:2:18'
    heavy = [dict(job=jid, cpu=2, age=0, seconds=1000, **{'class': kind}) for jid in ('heavy1', 'heavy2')]
    light = [dict(job=f'q{i}', cpu=1, age=0, seconds=60, **{'class': 'q3:light'}) for i in range(94)]
    peaks = {kind: dict(peak_rss_bytes=132*g)}
    terminal = dict(state='TRANSFERRED', resource_class='q3:light', terminal_success=True,
                    terminal_samples=24, peak_rss_bytes=g)

    def offer(demand, occupied=(), *, available=318, remaining=None, pending=None, samples=True, observed_cpu=1):
        report = dict(limits={'explicit_max_slots': 96}, feedback={'live_headroom_ready': demand})
        Pilot.unified_offer(profile, report, [*occupied, terminal], dict(
            allocation_bounds_complete=True, allowed_cpu_count=96, observed_live_cpu_cores=observed_cpu,
            machine_mem_total_bytes=376*g, machine_mem_available_bytes=available*g,
            remaining_group_memory_bytes=None if remaining is None else remaining*g,
            pbs_part_base_memory_bytes=2*g, clock={'monotonic': 2}),
            deque([(0, (available-26)*g)] if samples else []), peaks, pending_poll=pending)
        return report

    first = offer([dict(heavy[0], age=5000), heavy[1], *light])['pbs_live_headroom']
    assert first['jobs'][0] == 'heavy1' and 'heavy2' not in first['jobs']
    assert first['price_offer_bytes'] == 198*g and first['exact_jobs']
    assert len(first['jobs']) > 20
    budget = Pilot.LiveSelectionBudget.from_offer(first)
    assert budget.fit(kind, 2, False) == 2

    heavy_owner = dict(state='RUNNING', resource_class=kind, current_pss_bytes=132*g,
                       current_rss_bytes=132*g, peak_rss_bytes=132*g, **{Pilot.PRICE_MEMORY_BOUND: 198*g})
    busy = offer(heavy[1:]+light, [heavy_owner], available=216)['pbs_live_headroom']
    assert 'heavy2' not in busy['jobs'] and len(busy['jobs']) > 20
    assert busy['memory_admission']['unseen_price_bytes'] == 66*g

    pending_report = dict(slots=1, resource_report=dict(pbs_live_headroom=offer(heavy)['pbs_live_headroom']))
    in_flight = offer(heavy[1:]+light, pending=pending_report)['pbs_live_headroom']
    assert 'heavy2' not in in_flight['jobs'] and in_flight['memory_admission']['unseen_price_bytes'] == 198*g
    blocked = offer(heavy+light, remaining=8)['pbs_live_headroom']
    assert not blocked['jobs'] and blocked['wait'] == 'LIVE_MEMORY_HEADROOM_WAIT'
    assert not offer(heavy+light, samples=False)['pbs_live_headroom']['jobs']
    peaks[kind]['peak_rss_bytes'] = 165*g
    too_large = offer(heavy+light)['pbs_live_headroom']
    assert 'heavy1' not in too_large['jobs'] and too_large['jobs']
    assert too_large['memory_admission']['price_wait'] == 'PRICE_PEAK_EXCEEDS_CAP'
    peaks[kind]['peak_rss_bytes'] = 132*g
    backfill = offer(light[:2]+heavy)['pbs_live_headroom']
    assert backfill['jobs'] == ['q0', 'q1', 'heavy1']
    assert 'heavy1' not in offer(light[:2]+heavy, observed_cpu=93)['pbs_live_headroom']['jobs']


def test_measured_q3_classes_size_launches_by_their_own_peak(monkeypatch):
    monkeypatch.setenv('PBS_JOBID', 'job.pbs')
    monkeypatch.setenv('RPE_PBS_Q3_ALLOCATION_DIR', '/pbs/session')
    kind, cold = 'q3:measured', 'q3:unmeasured'
    history = [(i*.5, 170*Pilot.GIB) for i in range(25)]

    def sample(samples=Pilot.MEASURED_LAUNCH_SAMPLES, peak=Pilot.GIB, name=kind):
        return dict(state='TRANSFERRED', resource_class=name, terminal_success=True,
                    terminal_samples=samples, peak_rss_bytes=peak, max_wall_seconds=200)

    def offer(*, jobs=(sample(),), classes=(kind,), starting=(), policy=None, rows=60):
        profile = dict(host_id='local', **{Pilot.UNIFIED: True, Pilot.PBS_POLICY:
            dict(job_id='job.pbs', allocation_dir='/pbs/session', memory_bytes=350*Pilot.GIB)})
        if policy is not None:
            profile['slot_policy'] = policy
        demand = [dict(job='q%d' % i, cpu=1, age=0, seconds=200, **{'class': classes[i % len(classes)],
                       Pilot.PHASED_Q3: True}) for i in range(rows)]
        report = dict(limits={}, feedback=dict(live_headroom_ready=demand), readiness_headroom_limit=96)
        Pilot.unified_offer(profile, report, [*starting, *jobs],
            dict(allocation_bounds_complete=True, allowed_cpu_count=96, observed_live_cpu_cores=10,
                 machine_mem_total_bytes=350*Pilot.GIB, machine_mem_available_bytes=170*Pilot.GIB,
                 clock=dict(monotonic=12.)),
            deque(history), {})
        return report['pbs_live_headroom']

    measured = offer()
    guard = measured['launch_guard_bytes']
    assert measured['launch_unit_bytes'] == math.ceil(1.5*Pilot.GIB) < guard
    window = (170*Pilot.GIB-guard)//measured['launch_unit_bytes']
    # No sublinear ramp: the whole measured window can be offered at once.
    assert measured['launch_window'] == measured['offer_bounds']['memory_window'] == window
    assert len(measured['jobs']) == min(60, window) > math.isqrt(window)

    def unmeasured(result):
        return result['launch_unit_bytes'] == result['launch_guard_bytes'] and len(result['jobs']) < len(measured['jobs'])

    assert unmeasured(offer(jobs=(sample(samples=Pilot.MEASURED_LAUNCH_SAMPLES-1),)))
    assert unmeasured(offer(classes=(kind, cold)))  # one unmeasured class keeps the full charge
    assert unmeasured(offer(starting=[dict(state='STARTING', attempt_id='cold', resource_class=cold)]))
    assert unmeasured(offer(policy=dict(measured_q3_launch_sizing=False)))
    assert unmeasured(offer(jobs=(sample(peak=200*Pilot.GIB),)))  # never above the launch guard
    # A measured in-flight start is charged at its own bound.
    busy = offer(starting=[dict(state='STARTING', attempt_id='warm', resource_class=kind)])
    assert busy['launch_unit_bytes'] == measured['launch_unit_bytes']
    assert busy['offer_bounds']['admission'] == window-1


@pytest.mark.parametrize('kind, peak, measured', [
    ('preparation:audit:HCHAIN_SCOPED:runtime:2:::HCHAIN_PRICE_LOAD_V1:shape', Pilot.GIB, True),
    ('preparation:audit:HCHAIN_SCOPED:runtime:2:::HCHAIN_PRICE_LOAD_V1:shape', 6*Pilot.GIB, False),
    ('preparation:audit:OTHER:runtime', Pilot.GIB, False),
    ('preparation:signal:HCHAIN_SCOPED:runtime', Pilot.GIB, False),
])
def test_measured_light_hchain_audits_size_launches_by_their_own_peak(monkeypatch, kind, peak, measured):
    monkeypatch.setenv('PBS_JOBID', 'job.pbs')
    monkeypatch.setenv('RPE_PBS_Q3_ALLOCATION_DIR', '/pbs/session')
    history = [(i*.5, 170*Pilot.GIB) for i in range(25)]
    profile = dict(host_id='local', **{Pilot.UNIFIED: True, Pilot.PBS_POLICY:
        dict(job_id='job.pbs', allocation_dir='/pbs/session', memory_bytes=350*Pilot.GIB)})
    sample = dict(state='TRANSFERRED', resource_class=kind, terminal_success=True,
                  terminal_samples=Pilot.MEASURED_LAUNCH_SAMPLES, peak_rss_bytes=peak, max_wall_seconds=12)
    demand = [dict(job='p%d' % i, cpu=1, age=0, seconds=12, **{'class': kind}) for i in range(60)]
    report = dict(limits={}, feedback=dict(live_headroom_ready=demand), readiness_headroom_limit=96)
    Pilot.unified_offer(profile, report, [sample],
        dict(allocation_bounds_complete=True, allowed_cpu_count=96, observed_live_cpu_cores=10,
             machine_mem_total_bytes=350*Pilot.GIB, machine_mem_available_bytes=170*Pilot.GIB,
             clock=dict(monotonic=12.)),
        deque(history), {})
    offer = report['pbs_live_headroom']
    if measured:
        assert offer['launch_unit_bytes'] == math.ceil(1.5*peak) < offer['launch_guard_bytes']
        assert offer['launch_window'] == offer['offer_bounds']['memory_window']
    else:
        assert offer['launch_unit_bytes'] == offer['launch_guard_bytes']
    # Fewer samples always keep the node-wide charge.
    assert Pilot.measured_q3_launch_bounds([dict(sample, terminal_samples=Pilot.MEASURED_LAUNCH_SAMPLES-1)]) == {}


def test_one_unmeasured_class_does_not_hold_measured_audits_to_the_full_guard(monkeypatch):
    monkeypatch.setenv('PBS_JOBID', 'job.pbs')
    monkeypatch.setenv('RPE_PBS_Q3_ALLOCATION_DIR', '/pbs/session')
    audit = 'preparation:audit:HCHAIN_SCOPED:runtime:2:::HCHAIN_PRICE_LOAD_V1:shape'
    cold = 'preparation:signal:HCHAIN_SCOPED:runtime:cold'
    history = [(i*.5, 170*Pilot.GIB) for i in range(25)]
    profile = dict(host_id='local', **{Pilot.UNIFIED: True, Pilot.PBS_POLICY:
        dict(job_id='job.pbs', allocation_dir='/pbs/session', memory_bytes=350*Pilot.GIB)})
    sample = dict(state='TRANSFERRED', resource_class=audit, terminal_success=True,
                  terminal_samples=Pilot.MEASURED_LAUNCH_SAMPLES, peak_rss_bytes=Pilot.GIB, max_wall_seconds=12)

    def offer(classes, rows=40, pending=None):
        demand = [dict(job='p%d' % i, cpu=1, age=0, seconds=12, **{'class': classes[i % len(classes)]})
                  for i in range(rows)]
        report = dict(limits={}, feedback=dict(live_headroom_ready=demand), readiness_headroom_limit=96)
        Pilot.unified_offer(profile, report, [sample],
            dict(allocation_bounds_complete=True, allowed_cpu_count=96, observed_live_cpu_cores=10,
                 machine_mem_total_bytes=350*Pilot.GIB, machine_mem_available_bytes=170*Pilot.GIB,
                 clock=dict(monotonic=12.)),
            deque(history), {}, pending_poll=pending)
        return report['pbs_live_headroom']

    alone = offer((audit,))
    assert len(alone['jobs']) == 40
    mixed = offer((cold,)+(audit,)*39)
    guard, unit = mixed['launch_guard_bytes'], mixed['launch_unit_bytes']
    assert unit == guard  # ordinary launches keep the full charge
    chosen = mixed['jobs']
    # The cold row still waits for the conservative ramp; the measured
    # audits fill the room their own bound leaves under the full margin.
    assert 'p0' in chosen and len(chosen) == 40 > mixed['offer_bounds']['launch']
    budget = mixed[Pilot.LIVE_SELECTION_BUDGET]
    assert tuple(budget['compile_classes']) == (audit,) and budget['compile_launches'] >= 39-mixed['offer_bounds']['launch']
    # The controller re-selects within the same class-restricted channel.
    reselection = Pilot.LiveSelectionBudget.from_offer(mixed)
    assert reselection is not None and reselection.compile_classes == (audit,)
    assert reselection.fit(cold, 1, False) is not None
    reselection.charge(1, False, kind=cold)
    assert reselection.fit(cold, 1, False) is None  # only one ordinary launch was funded
    assert reselection.fit(audit, 1, False) is not None
    # A cold-only queue is unchanged.
    only_cold = offer((cold,))
    assert len(only_cold['jobs']) == only_cold['offer_bounds']['launch'] < 40
    # A pending reply carrying the channel keeps its bounds for pacing.
    pending = dict(slots=len(chosen), resource_report=dict(pbs_live_headroom=mixed))
    again = offer((cold,)+(audit,)*39, pending=pending)
    assert again['poll_startup_pacing_reservations'] < len(chosen)


def _live_cpu_offer(monkeypatch, jobs, *, used, allowed=94, shared=None, demand=None, machine=96):
    monkeypatch.setenv('PBS_JOBID', 'job.pbs')
    monkeypatch.setenv('RPE_PBS_Q3_ALLOCATION_DIR', '/pbs/session')
    profile = dict(host_id='local', **{Pilot.UNIFIED: True, Pilot.PBS_POLICY:
        dict(job_id='job.pbs', allocation_dir='/pbs/session', memory_bytes=350*Pilot.GIB)})
    if shared is not None:
        profile['slot_policy'] = dict(resource_limits=dict(cpu_count=allowed, shared_node_cpu_count=shared))
    demand = demand or [dict(job=f'q{n}', cpu=1, age=0, seconds=30, **{'class': 'q3:finite_support'})
                        for n in range(60)]
    report = dict(limits={}, feedback=dict(live_headroom_ready=demand))
    Pilot.unified_offer(profile, report, jobs, dict(allocation_bounds_complete=True, allowed_cpu_count=allowed,
        machine_cpu_count=machine, observed_live_cpu_cores=used, machine_mem_total_bytes=350*Pilot.GIB,
        machine_mem_available_bytes=300*Pilot.GIB, clock=dict(monotonic=20, epoch=200)),
        deque([(19, 300*Pilot.GIB)]), {'q3:finite_support': dict(peak_rss_bytes=Pilot.GIB, dp_workers=1)})
    return report['pbs_live_headroom']


def test_live_cpu_charges_only_unseen_part_of_recent_starts(monkeypatch):
    # H4, 2026-12-10: about 35 starts in the last seconds were charged a full
    # core each although the node-wide measurement already contained them.
    early = dict(state='RUNNING', dp_workers=1, resource_class='q3:finite_support', launch_observed=True,
                 recent_live_launch=True, startup_rss_growth_bytes=0)
    unmeasured = _live_cpu_offer(monkeypatch, [early]*35, used=58.5)
    assert unmeasured['cpu_accounting']['unseen_start_cpu'] == 35
    assert unmeasured['wait'] == 'CPU_CAPACITY_WAIT'
    seen = _live_cpu_offer(monkeypatch, [dict(early, recent_cpu_cores=0.9)]*35, used=58.5)
    assert abs(seen['cpu_accounting']['unseen_start_cpu'] - 3.5) < 1e-9
    assert abs(seen['cpu_accounting']['initial_available_cpu'] - (94-58.5-3.5)) < 1e-9
    assert len(seen['jobs']) > 0 and seen['wait'] is None
    # The complete-window peak still wins over a lower recent rate.
    peak = _live_cpu_offer(monkeypatch, [dict(early, observed_cpu_cores=1., recent_cpu_cores=0.2)]*35, used=58.5)
    assert peak['cpu_accounting']['unseen_start_cpu'] == 0
    # A single-lane node keeps the node-wide bound unchanged.
    assert 'shared_node_cpus' not in seen['cpu_accounting']


def test_shared_node_lane_does_not_charge_sibling_lane_cpu(monkeypatch):
    # H8, 2026-12-10: two lanes with 48 of 96 CPUs each both subtracted the
    # node-wide ~48 busy cores and stopped at about half of the node.
    running = dict(state='RUNNING', dp_workers=1, resource_class='q3:finite_support', launch_observed=True,
                   observed_cpu_cores=1.0)
    old = _live_cpu_offer(monkeypatch, [running]*30, used=48., allowed=48)
    assert old['wait'] == 'CPU_CAPACITY_WAIT' and old['available_cpu'] < 1
    lane = _live_cpu_offer(monkeypatch, [running]*30, used=48., allowed=48, shared=96)
    accounting = lane['cpu_accounting']
    assert accounting['shared_node_cpus'] == 96 and accounting['own_observed_cpu'] == 30
    assert accounting["initial_available_cpu"] == 18  # min(48-30, 96-48)
    assert lane['jobs'] and lane['wait'] is None and lane['offer_limit']['stop'] != 'CPU_CAPACITY_WAIT'
    # The node bound still applies when the node is nearly full.
    full = _live_cpu_offer(monkeypatch, [running]*30, used=95.5, allowed=48, shared=96)
    assert full['wait'] == 'CPU_CAPACITY_WAIT'
    # A lane at its own share waits even if the node has room.
    own = _live_cpu_offer(monkeypatch, [running]*48, used=60., allowed=48, shared=96)
    assert own['wait'] == 'CPU_CAPACITY_WAIT'
