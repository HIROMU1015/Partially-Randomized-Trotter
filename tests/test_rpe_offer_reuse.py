"""Synthetic readiness and ownership checks for independent controller offers."""
from pathlib import Path
import threading
from types import SimpleNamespace

from trottertracks import rpe_optimizer_concurrent as concurrent
from trottertracks.rpe_q3_store import JobStore, digest


def test_empty_q3_reopens_for_hold_release_facts_deadline_and_priority(monkeypatch):
    ex = object.__new__(concurrent.DistributedExecutor)
    ex.local_pbs_horizon = True
    ex.distributed = dict(finish_small_scaled_points=True)
    tasks = concurrent.TaskIndex()
    ex.state = SimpleNamespace(tasks=tasks, cv=threading.Condition(), clock=0)
    task = SimpleNamespace(job=Path('q'), status='QUEUED', rule={'kind':'hchain_scoped_q3'})
    tasks[task.job] = task
    ex._ready_queue = lambda **kw: [task]
    ex.pbs_held_methods = {'PR_DF'}
    ex._host_supports_stage = ex._fits_host_walltime = lambda *_: True
    ex._assignment = lambda row, host_id: dict(job_id='q')
    proof = {'request_sha256':'r', 'version':1}
    row = dict(job_id='q', method='PR_DF', state='QUEUED', request={}, request_sha256='r',
               eligibility=dict(eligible_host_ids=['local'], request_sha256='r',
                                host_fingerprints={'local':digest(proof)}))
    checks = []
    def eligible(*args, **kw):
        checks.append(1)
        return JobStore.eligible(*args, **kw)
    version = [1]
    ex.store = SimpleNamespace(eligible=eligible, rows_for=lambda ids: {'q':row},
        queue_invalidations=lambda old: (version[0], set() if old == version[0] else {'q'}),
        q3_readiness_rows=lambda ids: {'q':row.copy()})
    probe = ex._independent_q3_challenge
    now = [1.]
    monkeypatch.setattr(concurrent.time, 'monotonic', lambda: now[0])
    assert probe('local', {}) == []
    ex.pbs_held_methods.clear()
    assert probe('local', {}) == [{'job_id':'q'}]
    assert probe('local', {'q':proof}) == []
    count = len(checks)
    assert probe('local', {'q':proof}) == [] and len(checks) == count
    ex.set_hchain_preparation_priority({})
    assert probe('local', {'q':proof}) == [] and len(checks) == count+1
    now[0] += 61
    assert probe('local', {'q':proof}) == [] and len(checks) == count+2
    # Python mapping equality alone would collapse these two distinct
    # canonical fingerprints even though the worker reported a change.
    assert probe('local', {'q':dict(proof, version=True)}) == [{'job_id':'q'}]
    assert probe('local', {'q':dict(proof, version=2)}) == [{'job_id':'q'}]
    assert probe('local', {}, inflight={'q':'r'}) == []
    assert probe('local', {}, inflight={'other':'r'}) == [{'job_id':'q'}]
    row.update(state='CANCELLED')
    version[0] += 1
    assert probe('local', {}) == []
    row.update(state='QUEUED')
    version[0] += 1
    assert probe('local', {}) == [{'job_id':'q'}]


def test_pending_probe_refreshes_only_changes_and_wakes_failed_requests(monkeypatch):
    ex = object.__new__(concurrent.DistributedExecutor)
    ex.distributed = {'local_worker': {'prefetch_before_poll':True}}
    ex.local_pbs_horizon = True
    ex.preparation_probe_offsets = {}
    ex._preparation_probe_targets = lambda: {'local'}
    ex._host_supports_stage = lambda *_: True
    ex._pending_preparation_assignment = lambda record, host: dict(job_id=record['request']['request_id'])
    now = [500.]
    monkeypatch.setattr(concurrent.time, 'time', lambda: now[0])
    monkeypatch.setattr(concurrent.time, 'monotonic', lambda: now[0])
    ex.preparation_pending = {job:dict(request={'request_id':job}, decision={'request_sha256':job})
                              for job in ('a','b','c','d')}
    ex.preparation_pending['c'].update(failures={'local':'transient'}, failure_epochs={'local':441.})
    changes, reads = [], []
    ledger = dict(a='RUNNING', b='ACCEPTED')
    def states(ids):
        reads.extend(ids)
        return {j: ('prep',ledger[j]) for j in ids if j in ledger}
    ex.store = SimpleNamespace(preparation_states=states,
        queue_invalidations=lambda old:(len(changes), None if old is None else set(changes[old:])))
    def probe():
        return [r['job_id'] for r in ex._pending_preparation_challenges('local', 5)]
    assert probe() == ['d'] and reads == ['a', 'b', 'd']
    reads.clear()
    ledger['d'] = 'RUNNING'
    changes.append('d')
    assert probe() == [] and reads == ['d']
    now[0] += 2
    assert probe() == ['c'] and reads == ['d','c']
    ledger['b'] = 'CANCELLED'
    changes.append('b')
    assert probe() == ['b','c'] and reads == ['d','c','b']
    ledger.update(b='ACCEPTED', c='RUNNING')
    changes.extend(['b','c'])
    assert not probe()
    ex.preparation_pending.pop('d')
    ex.preparation_pending['e'] = dict(request={'request_id':'e'}, decision={'request_sha256':'e'})
    assert probe() == ['e'] and reads[-1] == 'e'


def test_fresh_claim_rechecks_request_bytes_and_proof_and_preserves_order(tmp_path):
    store = JobStore(tmp_path/'queue.sqlite3')
    requests = {job:dict(route={'kind':'artificial'}, job=job) for job in ('a','b','c')}
    facts = {job:dict(job=job) for job in requests}
    for job, request in requests.items():
        proof = dict(request_sha256=digest(request), eligible_host_ids=['local'],
                     host_fingerprints={'local':digest(facts[job])})
        assert store.reserve('PR_DF',job,request,3,True,eligibility=proof)
    offer = dict(requests, a=dict(requests['a'], job='stale'))
    claimed = store.claim('local', 3, allowed_jobs=['c','a','b'], offer_requests=offer,
                          host_fingerprints=facts)
    assert [r['job_id'] for r in claimed] == ['c','b']
    assert not store.claim('local', 1, allowed_jobs=['a'], offer_requests=requests, host_fingerprints={})
    assert store.row('a')['state'] == 'QUEUED'
    assert store.counts('PR_DF') == 3


def test_retained_cancellation_view_expires_on_requeue_and_proof_change():
    ex = object.__new__(concurrent.DistributedExecutor)
    ex.preparation_probe_offsets = {}
    ex.local_pbs_horizon = True
    ex.distributed = {'local_worker':{'prefetch_before_poll':True}}
    ex._preparation_probe_targets = lambda: {'local'}
    ex._host_supports_stage = lambda *_: True
    ex._pending_preparation_assignment = lambda row, host: dict(job_id=row['request']['request_id'])
    proofs = {str(j):dict(schema='RPE_PREPARATION_CURRENT_HOST_FINGERPRINT_V1',
                          request_sha256=str(j)) for j in range(80)}
    ex.preparation_pending = {j:dict(request={'request_id':j}, reports={'local':proof},
        decision=dict(eligible_host_ids=['local'], request_sha256=j)) for j,proof in proofs.items()}
    reads, events = [], []
    states = dict.fromkeys(proofs, 'QUEUED')
    def query(ids):
        reads.extend(ids)
        return {j: ('prep',states[j]) for j in ids}
    ex.store = SimpleNamespace(preparation_states=query,
        cancelled_job_ids=lambda ids: {j for j, (_, state) in query(ids).items() if state == 'CANCELLED'},
        queue_invalidations=lambda v:(len(events), None if v is None else set(events[v:])))
    def probe():
        return [r['job_id'] for r in ex._pending_preparation_challenges('local', 5, fingerprints=proofs)]
    assert probe() == []
    reads.clear()
    states['20'] = 'CANCELLED'
    events.append('20')
    assert probe() == ['20'] and reads == ['20']
    states['20'] = 'QUEUED'
    events.append('20')
    proofs.pop('1')
    reads.clear()
    assert probe() == ['1'] and reads == ['1','20']
