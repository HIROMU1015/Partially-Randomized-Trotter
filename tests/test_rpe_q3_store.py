"""Artificial execution-state tests, without scientific inputs or workers."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from trottertracks.rpe_q3_store import JobStore, digest


def test_versioned_preparation_has_one_authoritative_owner_across_transports(tmp_path):
    from trottertracks.rpe_preparation_queue import normalize_preparation_request

    store = JobStore(tmp_path/'QUEUE.sqlite3')
    base = dict(stage='compile',provider='HCHAIN_SCOPED',artificial=True,
                source={'commit':'fixed','files':{}},command=['compile','cell','axis-X'],
                output_versions={'compile':1,'price_preparation':1})
    def request(adapter, **changes):
        return normalize_preparation_request(dict(method='HCHAIN',route={'kind':'preparation'},
            preparation=dict(base, required_adapter_files={'runner':adapter}, **changes)))

    a, b = request('one'), request('two')
    assert a['request_id'] != b['request_id']
    assert a['preparation']['scientific_job_sha256'] == b['preparation']['scientific_job_sha256']
    def reserve(r):
        return store.reserve('PREPARATION:compile',r['request_id'],r,'UNLIMITED',True)
    with ThreadPoolExecutor(2) as pool:
        assert sorted(pool.map(reserve,(a,b))) == [False,True]
    assert store.preparation_science_owner(b,None) in (a['request_id'],b['request_id'])
    changed = request('two', command=['compile','cell','axis-Y'])
    assert changed['preparation']['scientific_job_sha256'] != b['preparation']['scientific_job_sha256']
    assert reserve(changed)


def test_restore_missing_host_evidence_preserves_exact_unowned_reservations(tmp_path):
    from trottertracks.rpe_q3_coordinator import prefix_key
    s=JobStore(tmp_path/'QUEUE.sqlite3'); source=digest({'commit':'fixture'}); evaluation={'fixed':True}
    facts={'host':'old'}
    def add(job,method='PR_DF',*,source_sha=source):
        req=dict(request_id=job,method=method,configuration_id='fixture',expected={},route={'kind':'hchain_scoped_q3'})
        proof=dict(request_sha256=digest(req),source_manifest_sha256=source_sha,
                   eligible_host_ids=['local'],host_fingerprints={'local':digest(facts)})
        assert s.reserve(method,job,req,'UNLIMITED',True,
                         contract=dict(evaluation=evaluation,prefix_key=prefix_key(req)),eligibility=proof)
        return dict(proof,eligible_host_ids=[],host_fingerprints={},reasons=['NO_REQUEST_SPECIFIC_HOST_EVIDENCE'])
    pending=add('pending')
    assert not s.set_eligibility('pending',pending,retain_queued=True)
    assert s.row('pending')['state']=='QUEUED' and s.counts('PR_DF')==1
    assert not s.claim('local',1,host_fingerprints={'pending':facts})
    legacy=add('legacy'); original=s.row('legacy')
    assert not s.set_eligibility('legacy',legacy)
    assert s.row('legacy')['detail']['cancellation']['reason']=='HOST_ELIGIBILITY_HOLD'
    add('cost');assert s.cancel('PR_DF','cost',cancellation={'reason':'METHOD_INCUMBENT_COST_LIMIT'})
    for job,method,sha in [('held','FULL_PF',source),('different','PR_DF','wrong-source'),('owned','PR_DF',source)]:
        check=add(job,method,source_sha=sha);assert not s.set_eligibility(job,check)
    (tmp_path/'worker'/'owned').mkdir(parents=True)
    historical=add('historical')
    with s._connection(write=True) as db:s._event(db,'historical','ASSIGN')
    assert not s.set_eligibility('historical',historical)
    # The already queued reservation consumes one of two finite budget slots.
    assert s.restore_resume_eligibility_holds(tmp_path,{'PR_DF':1,'FULL_PF':'UNLIMITED'},True,evaluation,source,
                                               held_methods={'FULL_PF'})==[]
    assert s.restore_resume_eligibility_holds(tmp_path,{'PR_DF':2,'FULL_PF':'UNLIMITED'},True,evaluation,source,
                                               held_methods={'FULL_PF'})==['legacy']
    restored=s.row('legacy')
    assert restored['request']==original['request'] and restored['contract']==original['contract']
    assert restored['enqueued_epoch']==original['enqueued_epoch'] and restored['attempt_id'] is None
    assert 'cancellation' not in restored['detail']
    assert s.counts('PR_DF')==2 and not s.claim('local',2,host_fingerprints={'legacy':facts,'pending':facts})
    assert all(s.row(j)['state']=='CANCELLED' for j in ('cost','held','different','owned','historical'))
    assert not s.restore_resume_eligibility_holds(tmp_path,{'PR_DF':2},True,evaluation,source)
    current={'host':'new'}
    proof=dict(legacy,eligible_host_ids=['local'],host_fingerprints={'local':digest(current)},reasons=[])
    assert s.set_eligibility('legacy',proof)
    assert not s.claim('local',1,host_fingerprints={'legacy':facts})
    assert s.claim('local',1,host_fingerprints={'legacy':current})[0]['job_id']=='legacy'

def test_adopted_scaled_results_rereads_only_newly_adopted_rows(tmp_path, monkeypatch):
    from trottertracks import rpe_q3_store as Store
    s = JobStore(tmp_path/'QUEUE.sqlite3')

    def add(job, method='PR_DF', status='MODEL_BOUND_MEETS_ADOPTED_THRESHOLD', kind='RPE_SCALED_SHOTS_V1'):
        req = dict(request_id=job, method=method, configuration_id='c-'+job, origin=dict(kind=kind))
        with s._connection(write=True) as db:
            db.execute("""INSERT INTO jobs(job_id,method,request,request_sha256,contract,state,host_id,attempt_id,
                enqueued_epoch,completed_epoch,updated_epoch,detail,completion_sha256)
                VALUES(?,?,?,?,'"FIXED"','ACCEPTED','local',?,1,1,1,?,?)""",
                (job, method, Store.canonical(req), digest(req), 'attempt-'+job,
                 Store.canonical(dict(outcome_status=status)), 'f'*64))

    original = JobStore._adopted_scaled_rows

    def full(method, **options):  # the former single query
        with s._connection() as db:
            return {r['job_id']: JobStore._adopted_scaled_entry(r)[1]
                    for r in original(db, method, **options)}

    for job in ('a', 'b', 'late', 'boundary', 'early'):
        add(job)
    add('other', method='FULL_PF'); add('unknown', status='UNKNOWN'); add('foreign', kind='OTHER')
    for job in ('a', 'b', 'other', 'unknown', 'foreign'):
        assert s.adopt(job)
    first = s.adopted_scaled_results('PR_DF')
    assert first == full('PR_DF') and list(first) == ['a', 'b']
    assert s.adopted_scaled_results('FULL_PF') == full('FULL_PF')

    calls = []

    def spy(db, method, **options):
        calls.append(options.get('job_ids'))
        return original(db, method, **options)

    monkeypatch.setattr(JobStore, '_adopted_scaled_rows', staticmethod(spy))
    assert s.adopted_scaled_results('PR_DF') == first and calls == []  # nothing newly adopted
    assert s.adopt('late') and s.adopt('boundary', scaled_cycle_boundary=True)
    second = s.adopted_scaled_results('PR_DF')
    assert calls == [['late', 'boundary']]
    assert second == full('PR_DF') and list(second) == list(full('PR_DF'))
    assert second['boundary']['scaled_cycle_boundary'] == 1
    assert s.adopted_scaled_results('PR_DF', cycle_boundary_only=True) == full('PR_DF', cycle_boundary_only=True)
    # A row adopted with an earlier clock reading keeps the full query order.
    monkeypatch.setattr(Store.time, 'time', lambda: 0.5)
    assert s.adopt('early')
    monkeypatch.undo()
    third = s.adopted_scaled_results('PR_DF')
    assert third == full('PR_DF') and list(third) == list(full('PR_DF')) and list(third)[0] == 'early'
    # A new store (process) starts with one full read.
    assert JobStore(tmp_path/'QUEUE.sqlite3').adopted_scaled_results('PR_DF') == third

def test_unclaimed_speculative_cancellation_records_explicit_reason(tmp_path):
    store=JobStore(tmp_path/'queue.sqlite3')
    assert store.reserve('PR_DF','fixture',{'request_id':'fixture','method':'PR_DF','route':{'kind':'artificial'}},1,True)
    assert store.cancel('PR_DF','fixture')
    assert store.row('fixture')['detail']['cancellation']=={'reason':'UNSTARTED_RESERVATION_RETIRED'}
    assert store.events()[-1]['detail']['cancellation']=={'reason':'UNSTARTED_RESERVATION_RETIRED'}

def test_expired_offer_cannot_claim_after_opening_the_write_transaction(tmp_path, monkeypatch):
    from contextlib import contextmanager
    from trottertracks import rpe_q3_store as queue

    store = JobStore(tmp_path/'queue.sqlite3')
    assert store.reserve('PR_DF', 'ready',
                         dict(request_id='ready', method='PR_DF', route={'kind': 'artificial'}), 1, True)
    now = 1.
    real_transaction = store._transaction

    @contextmanager
    def late_transaction(*args, **kwargs):
        nonlocal now
        with real_transaction(*args, **kwargs) as connection:
            now = 12.
            yield connection

    with monkeypatch.context() as clock:
        clock.setattr(queue.time, 'monotonic', lambda: now)
        clock.setattr(store, '_transaction', late_transaction)
        assert store.claim('local', 1, allowed_jobs=['ready'], offer_deadline=11.) == []
    assert store.row('ready')['state'] == 'QUEUED'
    assert store.row('ready')['attempt_id'] is None
    assert [r['job_id'] for r in store.claim('local', 1, allowed_jobs=['ready'])] == ['ready']

class StoreTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / 'queue.sqlite3'
        self.store = JobStore(self.path)

    def reserve(self, job='j1', method='PR_PAULI', budget=4, approved=True):
        return self.store.reserve(method, job, {'request_id': job, 'artificial': True}, budget, approved, contract='FIXED')

    def complete(self, row, files=None):
        return self.store.complete(row['host_id'], row['job_id'], row['attempt_id'], row['request_sha256'],
                                   {'OUTCOME.json': 'ARTIFICIAL'} if files is None else files)

    def test_reservation_survives_reopen_and_budget_is_per_method(self):
        self.assertTrue(self.reserve(budget=1))
        self.store = JobStore(self.path)
        self.assertEqual(self.store.counts('PR_PAULI'), 1)
        self.assertFalse(self.reserve('j2', budget=1))
        self.assertTrue(self.reserve('j2', method='PR_DF', budget=1))
        self.assertTrue(self.reserve(budget=1, approved=False))
        self.assertFalse(self.reserve('j3', approved=False))
        self.assertEqual(len(self.store.rows()), 2)

    def test_unchanged_worker_state_does_not_rewrite_durable_row(self):
        self.reserve()
        row,=self.store.claim('worker',1,allowed_jobs=['j1'])
        old=self.store.update('worker','j1',row['attempt_id'],'RUNNING',{'pid':42})
        new=self.store.update('worker','j1',row['attempt_id'],'RUNNING',{'pid':42})
        self.assertEqual(new,old)
        self.assertEqual([e['event'] for e in self.store.events()].count('RUNNING'),1)

    def test_worker_report_keeps_owner_and_launch_reservation(self):
        self.reserve()
        reservation = dict(cpu=2, memory_bytes=100)
        row, = self.store.claim('worker', 1, assignment_detail={'pbs_launch_resources': reservation})
        report = {key: row[key] for key in ('job_id', 'attempt_id', 'request_sha256')}
        report.update(state='RUNNING', detail={'pid': 42})
        self.assertIsNone(self.store.report_worker_state('foreign', report))
        self.assertIsNone(self.store.report_worker_state('worker', dict(report, request_sha256=None)))
        self.assertEqual(self.store.row('j1')['state'], 'ASSIGNED')

        updated = self.store.report_worker_state('worker', report)
        self.assertEqual(updated['detail'], dict(pid=42, pbs_launch_resources=reservation))
        self.assertEqual(self.store.report_worker_state('worker', report), updated)
        self.assertEqual([event['event'] for event in self.store.events()].count('RUNNING'), 1)

        self.complete(row)
        accepted = self.store.report_worker_state('worker', report)
        self.assertEqual(accepted['state'], 'ACCEPTED')
        self.assertEqual(accepted['completion_sha256'], self.store.row('j1')['completion_sha256'])

    def test_delta_snapshot_tracks_changed_jobs_not_whole_queue(self):
        self.reserve('a');self.reserve('b')
        rev,changed,rows=self.store.queue_rows_delta(['a','b'],None,{})
        self.assertEqual(set(rows),{'a','b'})
        next_rev,changed,updates=self.store.queue_rows_delta(['a','b'],rev,rows)
        self.assertEqual((next_rev,changed,updates),(rev,set(),{}))
        self.store.claim('worker',1,allowed_jobs=['a'])
        next_rev,changed,updates=self.store.queue_rows_delta(['a','b'],rev,rows)
        self.assertEqual(changed,{'a'});self.assertEqual(set(updates),{'a'})
        self.assertEqual(updates['a']['state'],'ASSIGNED');self.assertGreater(next_rev,rev)

    def test_requeue_after_exact_keeper_fence_not_different_token(self):
        self.reserve()
        row, = self.store.claim('pbs',1,allowed_jobs=['j1'],assignment_details={'j1':{'pbs_allocation_token':'old'}})
        proof = dict(kind='KEEPER_SESSION_ENDED_BEFORE_LAUNCH',token='wrong',pbs_job_id='1.fixture',
                     **{k:row[k] for k in ('job_id','attempt_id','request_sha256')})
        detail = dict(reason='PBS_SESSION_ENDED_BEFORE_LAUNCH',resource_released=True,
                      scientific_execution_started=False,automatic_retry=False,pbs_admission_exit=proof)
        self.store.update('pbs','j1',row['attempt_id'],'UNKNOWN',detail)
        self.assertFalse(self.store.requeue_pbs_buffer('j1',row['attempt_id']))
        proof['token']='old'
        self.store.update('pbs','j1',row['attempt_id'],'UNKNOWN',detail)
        self.assertTrue(self.store.requeue_pbs_buffer('j1',row['attempt_id']))
        self.assertEqual(self.store.row('j1')['state'],'QUEUED')
        self.assertEqual(self.store.counts('PR_PAULI'),1)

    def test_concurrent_budget_reservations_are_atomic(self):
        def claim(i):
            return JobStore(self.path).reserve('PR_PAULI', 'j' + str(i), {'request_id': str(i), 'artificial': True}, 3, True)
        with ThreadPoolExecutor(max_workers=12) as pool:
            results = list(pool.map(claim, range(12)))
        self.assertEqual(sum(results), 3)
        self.assertEqual(self.store.counts('PR_PAULI'), 3)

    def test_two_hosts_cannot_claim_same_scientific_job(self):
        for i in range(10):
            self.reserve('j' + str(i), budget=10)
        def take(host):
            return JobStore(self.path).claim(host, 10)
        with ThreadPoolExecutor(max_workers=2) as pool:
            batches = list(pool.map(take, ['server1', 'server2']))
        jobs = [row for batch in batches for row in batch]
        self.assertEqual(len(jobs), 10)
        self.assertEqual(len({row['job_id'] for row in jobs}), 10)
        self.assertEqual(len({row['attempt_id'] for row in jobs}), 10)
        self.assertEqual(self.store.counts('PR_PAULI', started_only=True), 10)

    def test_workload_envelope_survives_same_attempt_replay(self):
        self.reserve()
        envelope = dict(preparation_workload={'peak_units': 42}, pbs_launch_resources={'memory_bytes': 5})
        first = self.store.claim('server1', 1, assignment_detail=envelope)[0]
        self.store.update('server1', 'j1', first['attempt_id'], 'ASSIGNED', {'worker': 'durable'})
        current = JobStore(self.path).row('j1')
        self.assertEqual(current['attempt_id'], first['attempt_id'])
        self.assertEqual(current['detail']['preparation_workload'], envelope['preparation_workload'])
        self.assertEqual(current['detail']['pbs_launch_resources'], envelope['pbs_launch_resources'])
        self.store.update('server1','j1',first['attempt_id'],'RUNNING',{'pid':123,'preparation_workload':{'peak_units':99}})
        current=self.store.row('j1')['detail']
        self.assertEqual(current['pbs_launch_resources'],envelope['pbs_launch_resources'])
        self.assertEqual(current['preparation_workload'],envelope['preparation_workload'])
        self.store.update('server1','j1',first['attempt_id'],'COMPLETED_PENDING_TRANSFER',{})
        self.assertEqual(self.store.row('j1')['detail']['preparation_workload'],envelope['preparation_workload'])
        self.assertEqual(self.store.claim('server1', 1), [])

    def test_assignment_never_expires_after_disconnect(self):
        self.reserve()
        first = self.store.claim('server1', 1)[0]
        self.store = JobStore(self.path)
        self.assertEqual(self.store.claim('server2', 100), [])
        self.assertEqual(self.store.claim('server1', 1), [])
        self.assertEqual(self.store.row('j1')['attempt_id'], first['attempt_id'])
        self.assertFalse(self.store.cancel('PR_PAULI', 'j1'))
        with self.assertRaises(ValueError):
            self.store.update('server2', 'j1', first['attempt_id'], 'RUNNING')

    def test_only_unassigned_queue_can_release_reservation(self):
        self.reserve(budget=1)
        self.assertTrue(self.store.cancel('PR_PAULI', 'j1'))
        self.assertEqual(self.store.counts('PR_PAULI'), 0)
        self.assertTrue(self.reserve('j2', budget=1))
        self.assertFalse(self.reserve(budget=1))
        self.store.cancel('PR_PAULI', 'j2')
        self.assertTrue(self.reserve(budget=1))
        self.assertEqual(self.store.counts('PR_PAULI'), 1)

    def test_controller_order_survives_prefix_hints(self):
        for name in ('early', 'middle', 'late'):
            self.reserve(name)
        selected = self.store.claim('server1', 2, cached_prefixes=['late'], allowed_jobs=['late', 'middle'])
        self.assertEqual([row['job_id'] for row in selected], ['late', 'middle'])
        self.assertEqual(self.store.row('early')['state'], 'QUEUED')
        self.assertEqual(self.store.claim('server2', 1, allowed_jobs=[]), [])

    def test_completion_retransmit_and_adoption_are_exactly_once(self):
        self.reserve()
        row = self.store.claim('server1', 1)[0]
        self.store.update('server1', 'j1', row['attempt_id'], 'RUNNING', {'pid': 123})
        self.store.update('server1', 'j1', row['attempt_id'], 'COMPLETED_PENDING_TRANSFER')
        accepted, duplicate = self.complete(row)
        self.assertFalse(duplicate)
        self.assertEqual(accepted['state'], 'ACCEPTED')
        self.assertTrue(self.store.adopt('j1'))
        self.store = JobStore(self.path)
        self.assertTrue(self.complete(row)[1])
        self.assertFalse(self.store.adopt('j1'))
        self.assertEqual(self.store.counts('PR_PAULI'), 1)
        self.assertEqual([e['event'] for e in self.store.events()].count('ACCEPT'), 1)
        self.assertEqual([e['event'] for e in self.store.events()].count('ADOPT'), 1)
        with self.assertRaises(ValueError):
            self.complete(row, {'OUTCOME.json': 'CHANGED'})

    def test_hash_owner_and_state_regression_rejected(self):
        self.reserve()
        row = self.store.claim('server1', 1)[0]
        self.store.update('server1', 'j1', row['attempt_id'], 'STARTING')
        self.store.update('server1', 'j1', row['attempt_id'], 'RUNNING')
        with self.assertRaises(ValueError):
            self.store.update('server1', 'j1', row['attempt_id'], 'ASSIGNED')
        with self.assertRaises(ValueError):
            self.store.complete('server1', 'j1', 'DIFFERENT', row['request_sha256'], {})
        with self.assertRaises(ValueError):
            self.store.complete('server1', 'j1', row['attempt_id'], digest('DIFFERENT'), {})
        self.store.update('server1', 'j1', row['attempt_id'], 'UNKNOWN')
        self.assertEqual(self.store.claim('server2', 2), [])
        self.store.update('server1', 'j1', row['attempt_id'], 'COMPLETED_PENDING_TRANSFER')
        self.complete(row)

    def test_scientific_identity_cannot_change_under_same_job(self):
        self.reserve()
        with self.assertRaises(ValueError):
            self.store.reserve('PR_PAULI', 'j1', {'different': True}, 4, True, contract='FIXED')
        with self.assertRaises(ValueError):
            self.store.reserve('PR_DF', 'j1', {'request_id': 'j1', 'artificial': True}, 4, True, contract='FIXED')
        with self.assertRaises(ValueError):
            self.store.reserve('PR_PAULI', 'j1', {'request_id': 'j1', 'artificial': True}, 4, True, contract='CHANGED')

    def test_real_job_without_any_eligible_host_never_reserves(self):
        request = dict(request_id='real', route=dict(kind='synthetic_real_route'))
        self.assertFalse(self.store.reserve('METHOD', 'real', request, 1, True))
        empty = dict(request_sha256=digest(request), eligible_host_ids=[], host_fingerprints={})
        self.assertFalse(self.store.reserve('METHOD', 'real', request, 1, True, eligibility=empty))
        self.assertEqual(self.store.counts('METHOD'), 0)
        self.assertIsNone(self.store.row('real'))

    def test_claim_enforces_membership_and_current_facts_and_keeps_priority(self):
        facts = {'a': dict(runtime='synthetic-a'), 'b': dict(runtime='synthetic-b')}
        for job, hosts in [('first', ['a']), ('second', ['b']), ('third', ['b'])]:
            request = dict(request_id=job, route=dict(kind='synthetic_real_route'))
            policy = dict(request_sha256=digest(request), eligible_host_ids=hosts,
                          host_fingerprints={h:digest(facts[h]) for h in hosts})
            self.assertTrue(self.store.reserve('METHOD', job, request, 3, True, eligibility=policy))
        self.assertEqual(self.store.claim('b', 2), [])
        self.assertEqual(self.store.claim('b', 1, host_fingerprints={'second':dict(runtime='changed')}), [])
        rows = self.store.claim('b', 1, host_fingerprints={j:facts['b'] for j in ['first','second','third']})
        self.assertEqual([r['job_id'] for r in rows], ['second'])
        self.assertEqual(self.store.row('first')['state'], 'QUEUED')
        self.assertEqual(self.store.row('third')['state'], 'QUEUED')
        reopened = JobStore(self.path)
        self.assertEqual(reopened.row('second')['eligibility'], self.store.row('second')['eligibility'])

    def test_queued_hold_releases_budget_but_assigned_owner_cannot_change(self):
        request = dict(request_id='real', route=dict(kind='synthetic_real_route'))
        facts = dict(runtime='synthetic')
        policy = dict(request_sha256=digest(request), eligible_host_ids=['a'], host_fingerprints={'a':digest(facts)})
        empty = dict(request_sha256=digest(request), eligible_host_ids=[], host_fingerprints={})
        self.assertTrue(self.store.reserve('METHOD', 'real', request, 1, True, eligibility=policy))
        self.assertFalse(self.store.set_eligibility('real', empty))
        self.assertEqual(self.store.counts('METHOD'), 0)
        self.assertTrue(self.store.reserve('METHOD', 'real', request, 1, True, eligibility=policy))
        assigned = self.store.claim('a', 1, host_fingerprints={'real':facts})[0]
        self.assertFalse(self.store.set_eligibility('real', empty))
        self.assertEqual(self.store.row('real')['attempt_id'], assigned['attempt_id'])
        self.assertEqual(self.store.row('real')['state'], 'ASSIGNED')
        self.assertEqual(self.store.claim('b', 1, host_fingerprints={'real':facts}), [])


if __name__ == '__main__':
    unittest.main()


def test_resume_rows_omit_accepted_request_and_eligibility(tmp_path):
    from trottertracks.rpe_q3_store import JobStore
    store=JobStore(tmp_path/'queue.sqlite3')
    req={'route':{'kind':'artificial'},'large':'x'*500000}
    assert store.reserve('METHOD','done',req,2,True)
    row,=store.claim('host',1)
    store.complete_hashed('host','done',row['attempt_id'],row['request_sha256'],'complete')
    assert store.reserve('METHOD','pending',req,2,True)
    active,accepted=store.resume_rows()
    assert len(active)==1 and active[0]['request']==req
    assert accepted==[{'job_id':'done','method':'METHOD','attempt_id':row['attempt_id'],'state':'ACCEPTED',
                       'host_id':'host','completion_sha256':'complete','adopted_epoch':None}]
    assert store.row('done')['request']==req


def test_owned_snapshot_invalidates_for_exact_owner_and_detail_changes(tmp_path):
    path=tmp_path/'queue.sqlite3'
    owner=JobStore(path)
    other=JobStore(path)
    owner.reserve('PR', 'job',dict(request_id='job',artificial=True),1,True,contract='FIXED')
    assert owner.owned_rows()==[]
    row,=other.claim('fixture',1,allowed_jobs=['job'])
    first=owner.owned_rows()
    assert first[0]['attempt_id']==row['attempt_id']
    first[0]['state']='garbage'
    assert owner.owned_rows()[0]['state']=='ASSIGNED'
    other.update('fixture','job',row['attempt_id'],'RUNNING',{'pid':1})
    assert owner.owned_rows()[0]['state']=='RUNNING'
    other.update('fixture','job',row['attempt_id'],'RUNNING',{'pid':2})
    import json
    assert json.loads(owner.owned_rows()[0]['detail'])['pid']==2


def test_claim_rechecks_owners_and_refreshes_the_advisory_snapshot(tmp_path):
    path = tmp_path/'QUEUE.sqlite3'
    store, concurrent = JobStore(path), JobStore(path)
    for job in ('running', 'new'):
        assert store.reserve('PR', job, {'route': {'kind': 'artificial'}}, 2, True)
    before = store.owned_rows()
    running, = concurrent.claim('local', 1, allowed_jobs=['running'])
    timings = {}
    assert store.claim('local', 1, allowed_jobs=['new'], expected_owners=before, timings=timings) == []
    assert timings['ownership_snapshot_changed']
    assert store.row('new')['state'] == 'QUEUED'

    after = store.cached_owned_rows()
    assert after[0]['attempt_id'] == running['attempt_id']
    concurrent.update('local', 'running', running['attempt_id'], 'RUNNING', {'pid': 1})
    new, = store.claim('local', 1, allowed_jobs=['new'], expected_owners=after)
    assert {row['attempt_id'] for row in store.cached_owned_rows()} == {running['attempt_id'], new['attempt_id']}


def test_committed_claim_populates_exact_owner_inputs_without_another_read(tmp_path, monkeypatch):
    from trottertracks.rpe_q3_store import JobStore
    store = JobStore(tmp_path/'QUEUE.sqlite3')
    request = {'route': {'kind': 'artificial'}, 'N_X': [1, 2]}
    assert store.reserve('PR', 'job', request, 2, True)
    row, = store.claim('local', 1, expected_owners=store.owned_rows())
    owner, = store.cached_owned_rows()
    key = store.allocation_owner_key(owner)
    assert key == store.allocation_owner_key(row)

    def unexpected_read(*args, **kwargs):
        raise AssertionError('reloaded the newly committed owner')

    row['request']['N_X'][0] = 3
    with monkeypatch.context() as scoped:
        scoped.setattr(store, '_connection', unexpected_read)
        assert store.allocation_owner_inputs([owner])[key]['request'] == request
    assert store.complete_hashed('local', 'job', row['attempt_id'], row['request_sha256'], 'complete')
    assert store.owned_rows() == []
    assert key not in store._allocation_owner_inputs


def test_claim_defers_when_a_standby_owner_starts_consuming_resources(tmp_path):
    store = JobStore(tmp_path/'QUEUE.sqlite3')
    for job in ('standby', 'new'):
        assert store.reserve('PR', job, {'route': {'kind': 'artificial'}}, 2, True)
    standby, = store.claim('local', 1, allowed_jobs=['standby'],
                          assignment_detail={'pbs_launch_resources': {'standby': True, 'cpu': 2, 'memory_bytes': 1024}})
    snapshot = store.owned_rows()
    store.update('local', 'standby', standby['attempt_id'], 'RUNNING', {'pid': 1})
    assert store.claim('local', 1, allowed_jobs=['new'], expected_owners=snapshot) == []
    assert store.row('new')['state'] == 'QUEUED'
    assert store.cached_owned_rows()[0]['state'] == 'RUNNING'


def test_capacity_history_batch_matches_individual_hosts(tmp_path):
    from trottertracks.rpe_q3_store import JobStore
    store=JobStore(tmp_path/'queue.sqlite3')
    for name in ('a','b','c'):
        store.reserve('PR_DF',name,{'route':{'kind':'artificial'}},10,True)
    store.claim('host1',2);store.claim('host2',1)
    totals={'a':1.25,'b':2.5,'c':0.0,'missing':99}
    hosts=['host1','host2','none']
    assert store.capacity_history_batch(hosts,0,totals)=={h:store.capacity_history(h,0,totals) for h in hosts}


def test_eligibility_event_payload_is_lossless_and_deduplicated(tmp_path):
    from trottertracks.rpe_q3_store import JobStore, digest
    import sqlite3
    store=JobStore(tmp_path/'queue.sqlite3')
    request=dict(request_id='real',route=dict(kind='synthetic_real_route'))
    facts=dict(runtime='synthetic')
    first=dict(request_sha256=digest(request),eligible_host_ids=['a'],host_fingerprints={'a':digest(facts)})
    changed=dict(first, observation='a'*20000)
    assert store.reserve('METHOD','real',request,1,True,eligibility=first)
    from unittest.mock import patch
    from trottertracks import rpe_q3_store as S
    with patch.object(S.zlib,'compress',wraps=S.zlib.compress) as compress:
        for decision in (changed,first,changed):
            assert store.set_eligibility('real',decision)
        assert compress.call_count==2
    with sqlite3.connect(store.path) as db:
        assert db.execute('SELECT count(*) FROM eligibility_event_payloads').fetchone()[0]==2
        assert db.execute('SELECT max(length(compressed)) FROM eligibility_event_payloads').fetchone()[0]<1000
        assert db.execute("SELECT max(length(detail)) FROM events WHERE event='HOST_ELIGIBILITY_UPDATED'").fetchone()[0]<1000
    reopened=JobStore(store.path)
    assert [r['detail']['eligibility'] for r in reopened.events() if r['event']=='HOST_ELIGIBILITY_UPDATED']==[changed,first,changed]
    assert reopened.row('real')['eligibility']==changed
    assert reopened.claim('a',1,host_fingerprints={'real':facts})[0]['job_id']=='real'


def test_split_eligibility_transient_update_preserves_claim_and_base_row(tmp_path):
    from trottertracks.rpe_q3_store import JobStore,digest
    import sqlite3,json
    path=tmp_path/'queue.sqlite3'
    store=JobStore(path)
    with sqlite3.connect(path) as db:
        assert db.execute("SELECT 1 FROM sqlite_master WHERE name='eligibility_ephemeral'").fetchone() is None
        # Historical split-schema fixture, not a newly selectable format.
        db.execute('CREATE TABLE eligibility_ephemeral(job_id TEXT PRIMARY KEY,value TEXT NOT NULL)')
    store=JobStore(path)
    request={'request_id':'job','route':{'kind':'synthetic'}}
    facts={'runtime':'fixed'}
    decision={'request_sha256':digest(request),'eligible_host_ids':['host'],'host_fingerprints':{'host':digest(facts)},
              'input_hashes':[{'fixture':'x'*10000}],'deferred_hosts':['peer'],'host_decisions':{'peer':{'status':'HOLD'}}}
    assert store.reserve('METHOD','job',request,1,True,eligibility=decision)
    with sqlite3.connect(store.path) as db:
        original=db.execute('SELECT eligibility,updated_epoch FROM jobs WHERE job_id=\'job\'').fetchone()
        assert 'deferred_hosts' not in json.loads(original[0])
    changed=dict(decision,deferred_hosts=['other'],host_decisions={'other':{'status':'HOLD'}})
    assert store.set_eligibility('job',changed)
    with sqlite3.connect(store.path) as db:
        assert db.execute('SELECT eligibility,updated_epoch FROM jobs WHERE job_id=\'job\'').fetchone()==original
    reopened=JobStore(store.path)
    assert reopened.row('job')['eligibility']==changed
    assert reopened.rows_for(['job'])['job']['eligibility']==changed
    assert reopened.preparation_readiness_rows(['job'])['job']=={
        k:reopened.row('job')[k] for k in ('job_id','state','detail','eligibility')}
    assert reopened.events()[-1]['detail']['eligibility']==changed
    claimed=reopened.claim('host',1,host_fingerprints={'job':facts})
    assert len(claimed)==1 and claimed[0]['eligibility']==changed
    assert claimed[0]==reopened.row('job')


def test_local_result_verified_inode_skips_rehash_and_detects_replacement(tmp_path,monkeypatch):
    import hashlib,pytest
    from trottertracks import rpe_q3_coordinator as Q
    source=tmp_path/'source';raw=b'fixed result';source.write_bytes(raw);source.chmod(0o444)
    files={'raw':source};manifest={'raw':{'size':len(raw),'sha256':hashlib.sha256(raw).hexdigest()}}
    identities={};Q.local_result_digest(files,manifest,identities=identities)
    monkeypatch.setattr(hashlib,'file_digest',lambda *a: (_ for _ in ()).throw(AssertionError('redundant hash')))
    target=tmp_path/'job';target.mkdir()
    Q.install_local_result(target,files,manifest,identities=identities)
    assert source.samefile(target/'raw')
    source.unlink();source.write_bytes(raw);source.chmod(0o444)
    other=tmp_path/'second';other.mkdir()
    with pytest.raises(ValueError,match='Changed local result'):
        Q.install_local_result(other,files,manifest,identities=identities)


def test_eligibility_refresh_uses_one_connection_and_only_request_decode(tmp_path):
    from unittest.mock import patch
    from trottertracks import rpe_q3_store as S
    store=S.JobStore(tmp_path/'queue.sqlite3')
    request={'route':{'kind':'synthetic'},'input':'x'*10000}
    decision={'request_sha256':S.digest(request),'eligible_host_ids':['a'],'host_fingerprints':{'a':'fixed'}}
    assert store.reserve('METHOD','job',request,1,True,eligibility=decision)
    for updated in (decision,dict(decision,observation='x'*10000)):
        with patch.object(store,'_connection',wraps=store._connection) as connection, \
             patch.object(S.json,'loads',wraps=S.json.loads) as decode:
            assert store.set_eligibility('job',updated)
            assert connection.call_count==1
            assert decode.call_count==1
    assert store.row('job')['eligibility']==updated
    assert [e['event'] for e in store.events()]==['RESERVE','HOST_ELIGIBILITY_UPDATED']


def test_eligibility_write_rechecks_assignment_on_same_connection(tmp_path):
    from contextlib import contextmanager
    store=JobStore(tmp_path/'queue.sqlite3');other=JobStore(store.path)
    request={'route':{'kind':'synthetic'}};facts={'runtime':'fixed'}
    decision={'request_sha256':digest(request),'eligible_host_ids':['a'],'host_fingerprints':{'a':digest(facts)}}
    assert store.reserve('METHOD','job',request,1,True,eligibility=decision)
    connect=store._connection;claimed=[]
    @contextmanager
    def interleave(**kwargs):
        with connect(**kwargs) as db:
            def trace(sql):
                if sql=='BEGIN IMMEDIATE':
                    claimed.extend(other.claim('a',1,host_fingerprints={'job':facts}))
            db.set_trace_callback(trace)
            yield db
    store._connection=interleave
    assert not store.set_eligibility('job',dict(decision,eligible_host_ids=[]))
    store._connection=connect
    assert len(claimed)==1
    row=store.row('job')
    assert row['state']=='ASSIGNED' and row['attempt_id']==claimed[0]['attempt_id']
    assert row['eligibility']==decision


def test_preparation_readiness_removes_new_records_but_masks_legacy_checkpoint(tmp_path):
    import json
    from trottertracks.rpe_preparation_artifacts import read_preparation_readiness
    new=JobStore(tmp_path/'new'/'QUEUE.sqlite3')
    new.save_preparation_readiness({'job':{'request':'fixture'}})
    assert read_preparation_readiness(new.path.parent)=={'job':{'request':'fixture'}}
    new.save_preparation_readiness({'job':None})
    assert read_preparation_readiness(new.path.parent)=={}
    with new._connection() as db:
        assert db.execute('SELECT count(*) FROM preparation_readiness').fetchone()[0]==0
    old=JobStore(tmp_path/'old'/'QUEUE.sqlite3')
    (old.path.parent/'PREPARATION_PENDING.json').write_text(json.dumps(
        {'schema':'RPE_PENDING_PREPARATION_READINESS_V1','tasks':{'job':{'request':'legacy'}}}))
    old.save_preparation_readiness({'job':None})
    assert read_preparation_readiness(old.path.parent)=={}
    with old._connection() as db:
        assert tuple(db.execute('SELECT job_id,record FROM preparation_readiness').fetchone())==('job',None)


def test_batched_reserves_match_serial_budget_identity_and_eligibility(tmp_path):
    from unittest.mock import patch
    store = JobStore(tmp_path/'queue.sqlite')
    def item(job, **kwargs):
        return dict(method='PREPARATION:compile',job_id=job,request={'request_id':job,'artificial':True},
                    budget=2,approved=True,contract='FIXED',**kwargs)
    first=item('a')
    items=[first, dict(first,contract='WRONG'), item('b'), item('c'), dict(item('d'),approved=False)]
    with patch.object(store,'_connection',wraps=store._connection) as connects:
        rows=store.reserve_many(items)
        assert connects.call_count==1
    assert [rows[0]['job_id'],rows[2]['job_id']]==['a','b']
    assert isinstance(rows[1],ValueError) and rows[3:] == [None,None]
    assert store.preparation_reservations()=={'compile':2}
    assert [e['event'] for e in store.events()]==['RESERVE','RESERVE']
    assert store.reserve_many([first])[0]['job_id']=='a'
    assert store.preparation_reservations()=={'compile':2}


def test_batched_worker_reports_rollback_whole_transaction_on_io_failure(tmp_path):
    import sqlite3
    from unittest.mock import patch
    store=JobStore(tmp_path/'queue.sqlite')
    for job in ('a','b'):
        assert store.reserve('TEST', job, {'artificial':True}, 2, True)
    owners=store.claim('local',2)
    packets=[('local',dict(job_id=o['job_id'],attempt_id=o['attempt_id'],request_sha256=o['request_sha256'],
                           state='RUNNING')) for o in owners]
    original=store._update_worker_row
    def update(db,row,state,detail):
        if row['job_id']==owners[1]['job_id']:
            raise sqlite3.OperationalError('synthetic storage failure')
        return original(db,row,state,detail)
    with patch.object(store,'_update_worker_row',side_effect=update):
        with unittest.TestCase().assertRaises(sqlite3.OperationalError):
            store.report_worker_states(packets)
    assert all(store.row(o['job_id'])['state']=='ASSIGNED' for o in owners)
    assert all(row['state']=='RUNNING' for row in store.report_worker_states(packets))
    assert all(row['state']=='RUNNING' for row in store.report_worker_states(packets))
    assert sum(e['event']=='RUNNING' for e in store.events())==2


def test_batched_q3_completion_is_atomic_and_rechecks_each_owner(tmp_path):
    import sqlite3
    from unittest.mock import patch

    store = JobStore(tmp_path/'queue.sqlite')
    for job in ('a', 'b', 'c'):
        assert store.reserve('TEST', job, {'artificial': True}, 3, True)
    owners = store.claim('local', 3)
    packets = [dict({key: row[key] for key in ('host_id', 'job_id', 'attempt_id', 'request_sha256')},
                    completion_sha='fixture-'+row['job_id']) for row in owners]
    commit = store._complete_hashed

    def unavailable(db, **packet):
        if packet['job_id'] == packets[1]['job_id']:
            raise sqlite3.OperationalError('synthetic storage failure')
        return commit(db, **packet)

    with patch.object(store, '_complete_hashed', side_effect=unavailable):
        with unittest.TestCase().assertRaises(sqlite3.OperationalError):
            store.complete_hashed_many(packets)
    assert all(store.row(row['job_id'])['state'] == 'ASSIGNED' for row in owners)

    timings = {}
    rows = store.complete_hashed_many(
        (packets[0], dict(packets[1], attempt_id='wrong'), packets[2]), timings=timings)
    assert isinstance(rows[1], ValueError)
    assert [result[0]['state'] for result in (rows[0], rows[2])] == ['ACCEPTED', 'ACCEPTED']
    assert not rows[0][1] and not rows[2][1]
    assert 'sqlite_commit' in timings
    duplicate, changed, final = store.complete_hashed_many(
        (packets[0], dict(packets[2], completion_sha='wrong'), packets[1]))
    assert duplicate[1] is True and isinstance(changed, ValueError) and final[1] is False
    assert sum(event['event'] == 'ACCEPT' for event in store.events()) == 3


def test_allocation_owner_inputs_reuse_exact_attempt_across_state_updates(tmp_path):
    from unittest.mock import patch

    store = JobStore(tmp_path/'QUEUE.sqlite3')
    request = dict(request_id='fixture', route={'kind':'artificial'})
    facts = {'fixed': True}
    profiles = {'local': {'task_cpu_count': 3}}
    eligibility = dict(request_sha256=digest(request), eligible_host_ids=['local'],
                       host_fingerprints={'local':digest(facts)},
                       execution_profiles=profiles)
    assert store.reserve('M', 'fixture', request, 1, True, eligibility=eligibility)
    timings = {}
    owner, = store.claim('local', 1, host_fingerprints={'fixture':facts}, timings=timings)
    assert set(timings) == {'sqlite_connection', 'sqlite_begin', 'sqlite_transaction', 'sqlite_commit'}
    assert min(timings.values()) >= 0
    key = store.allocation_owner_key(owner)
    inputs = store.allocation_owner_inputs(store.owned_rows())
    assert inputs == {key:dict(request=request, eligibility=dict(execution_profiles=profiles))}
    store.update('local', 'fixture', owner['attempt_id'], 'RUNNING', {'changed':True})
    running = store.owned_rows()
    with patch.object(store, '_connection', side_effect=AssertionError('Cached REQUEST should not be read again')):
        assert store.allocation_owner_inputs(running) == inputs
    assert store.allocation_owner_inputs([dict(owner, attempt_id='another-attempt')]) == {}


def _count_queue_opens(monkeypatch):
    from trottertracks import rpe_q3_store as store_module
    opened = []
    open_connection = store_module._open_queue_connection

    def counted(*args, **kwargs):
        opened.append(True)
        return open_connection(*args, **kwargs)

    monkeypatch.setattr(store_module, '_open_queue_connection', counted)
    return opened


def _is_closed(db):
    import sqlite3
    try:
        db.execute('SELECT 1')
    except sqlite3.ProgrammingError:
        return True
    return False


def test_controller_reuses_idle_connections_without_sharing_transactions(tmp_path, monkeypatch):
    import sqlite3
    import pytest
    store = JobStore(tmp_path/'QUEUE.sqlite3', reuse_connections=True)
    opened = _count_queue_opens(monkeypatch)
    with store._connection() as first:
        with store._connection() as concurrent:
            assert first is not concurrent
    assert len(opened) == 1
    # Both handles stay idle, so the next concurrent use opens nothing.
    with store._connection(write=True) as reused:
        with store._connection() as nested:
            assert reused is not nested
            assert {id(reused), id(nested)} == {id(first), id(concurrent)}
            assert reused.execute('PRAGMA synchronous').fetchone()[0] == 2
    assert len(opened) == 1
    with pytest.raises(RuntimeError):
        with store._connection(write=True) as broken:
            broken.execute("INSERT INTO events(job_id,event,epoch,detail) VALUES ('job','test',0,'{}')")
            raise RuntimeError('lost update')
    assert store.events() == []
    assert _is_closed(broken)
    with store._connection() as last, store._connection() as other:
        assert last is not broken and other is not broken
    store.close_connections()
    assert all(_is_closed(db) for db in (first, concurrent, last, other))
    with store._connection() as unpooled:
        pass
    with pytest.raises(sqlite3.ProgrammingError):
        unpooled.execute('SELECT 1')


def test_controller_keeps_concurrent_connections_up_to_the_idle_limit(tmp_path, monkeypatch):
    from contextlib import ExitStack
    from trottertracks import rpe_q3_store as store_module
    monkeypatch.setattr(store_module, '_IDLE_CONNECTIONS', 2)
    store = JobStore(tmp_path/'QUEUE.sqlite3', reuse_connections=True)
    with ExitStack() as stack:
        handles = [stack.enter_context(store._connection()) for _ in range(4)]
    assert len({id(db) for db in handles}) == 4
    kept = [db for db in handles if not _is_closed(db)]
    assert len(kept) == 2
    with store._connection() as a, store._connection() as b:
        assert {id(a), id(b)} == {id(db) for db in kept}
    store.close_connections()


def test_concurrent_controller_threads_reuse_idle_connections(tmp_path, monkeypatch):
    import threading
    from trottertracks import rpe_q3_store as store_module
    store = JobStore(tmp_path/'QUEUE.sqlite3', reuse_connections=True)
    opened = _count_queue_opens(monkeypatch)
    threads = 8
    assert threads <= store_module._IDLE_CONNECTIONS

    def burst():
        barrier = threading.Barrier(threads, timeout=10)
        used, errors = [], []

        def read():
            try:
                with store._connection() as db:
                    db.execute('SELECT count(*) FROM jobs').fetchone()
                    used.append(id(db))
                    barrier.wait()
            except BaseException as error:
                errors.append(error)

        workers = [threading.Thread(target=read) for _ in range(threads)]
        for worker in workers:
            worker.start()
        for worker in workers:
            worker.join(timeout=30)
        assert errors == []
        # Every simultaneous reader holds its own handle.
        assert len(set(used)) == threads
        return set(used)

    first = burst()
    assert len(opened) == threads - 1
    assert burst() == first
    assert len(opened) == threads - 1
    store.close_connections()


def test_snapshot_reads_return_connection_to_idle_pool(tmp_path):
    store = JobStore(tmp_path/'QUEUE.sqlite3', reuse_connections=True)
    with store._connection() as db:
        idle = db
    for query in (
        lambda: store.capacity_history_batch(['local'], 0, {}),
        lambda: store.rows_for(['not-present']),
        store.owned_rows,
        lambda: store.queue_rows_delta(['not-present'], None, {}),
        store.idle_revision,
        store.resume_rows,
    ):
        query()
        with store._connection() as db:
            assert db is idle
            assert not db.in_transaction
    store.close_connections()


def test_batched_eligibility_refresh_preserves_claimed_owner_and_exact_events(tmp_path):
    from trottertracks.rpe_q3_store import JobStore, digest
    store=JobStore(tmp_path/'queue.sqlite3')
    facts=dict(runtime='old')
    requests={job:dict(request_id=job,route=dict(kind='synthetic_real_route'))
              for job in ('queued','claimed','unchanged')}
    policies={job:dict(request_sha256=digest(req),eligible_host_ids=['a'],
                      host_fingerprints={'a':digest(facts)}) for job,req in requests.items()}
    for job,req in requests.items():
        assert store.reserve('METHOD',job,req,3,True,eligibility=policies[job])
    owner,=store.claim('a',1,allowed_jobs=['claimed'],host_fingerprints={'claimed':facts})
    empty={job:dict(policies[job],eligible_host_ids=[],host_fingerprints={})
           for job in ('queued','claimed')}
    before=len(store.events())
    assert store.set_eligibility_many(dict(empty,unchanged=policies['unchanged']))=={
        'queued':False,'claimed':False,'unchanged':True}
    assert store.row('queued')['state']=='CANCELLED'
    assert store.row('claimed')['attempt_id']==owner['attempt_id']
    assert store.row('unchanged')['state']=='QUEUED'
    assert len(store.events())==before+1
    assert store.events()[-1]['event']=='HOST_ELIGIBILITY_HOLD'


def test_short_claim_busy_timeout_rolls_back_and_restores_reused_connection(tmp_path):
    import sqlite3
    import pytest
    path=tmp_path/'QUEUE.sqlite3'
    store=JobStore(path,reuse_connections=True)
    assert store.reserve('M','job',dict(request_id='job',route={'kind':'artificial'}),1,True)
    db=sqlite3.connect(path,isolation_level=None)
    try:
        db.execute('BEGIN IMMEDIATE')
        with store.bounded_busy_timeout(10):
            with pytest.raises(sqlite3.OperationalError) as error:
                store.claim('local',1)
            assert error.value.sqlite_errorcode==sqlite3.SQLITE_BUSY
        db.rollback()
        assert store.row('job')['state']=='QUEUED'
        with store._connection() as connection:
            assert connection.execute('PRAGMA busy_timeout').fetchone()[0]==30000
        with store.bounded_busy_timeout(10):
            row,=store.claim('local',1)
        assert row['state']=='ASSIGNED'
        with store._connection() as connection:
            assert connection.execute('PRAGMA busy_timeout').fetchone()[0]==30000
    finally:
        db.close()
        store.close_connections()


def test_connection_setup_retries_only_sqlite_contention(tmp_path, monkeypatch):
    from trottertracks import rpe_q3_store as store_module
    import sqlite3
    import pytest

    path = tmp_path/'QUEUE.sqlite3'
    store = JobStore(path)
    request = dict(request_id='job', route={'kind':'artificial'})
    assert store.reserve('M', 'job', request, 1, True)
    connect = sqlite3.connect
    errors, opened, closed = [], [], []

    class FaultyConnection(sqlite3.Connection):
        def execute(self, sql, *args):
            if sql == 'PRAGMA synchronous=FULL' and errors:
                code = errors.pop(0)
                error = sqlite3.OperationalError('fixture SQLite error')
                error.sqlite_errorcode = code
                raise error
            return super().execute(sql, *args)

        def close(self):
            closed.append(self)
            super().close()

    def open_connection(*args, **kwargs):
        connection = connect(*args, **kwargs, factory=FaultyConnection)
        opened.append(connection)
        return connection

    monkeypatch.setattr(sqlite3, 'connect', open_connection)
    errors[:] = [sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED]
    with store._connection() as connection:
        assert connection.execute('PRAGMA synchronous').fetchone()[0] == 2
        assert connection.execute('PRAGMA busy_timeout').fetchone()[0] == 30000
    assert len(opened) == 3 and closed == opened

    errors[:] = [sqlite3.SQLITE_BUSY]
    with store.bounded_busy_timeout(10), pytest.raises(sqlite3.OperationalError):
        store.row('job')
    assert len(opened) == 4

    errors[:] = [sqlite3.SQLITE_IOERR]
    with pytest.raises(sqlite3.OperationalError) as error:
        store.row('job')
    assert not isinstance(error.value, store_module.QueueConnectionBusy)
    assert len(opened) == 5

    monkeypatch.setattr(store_module, '_CONNECTION_TIMEOUT_SECONDS', .005)
    errors[:] = [sqlite3.SQLITE_BUSY]
    with pytest.raises(store_module.QueueConnectionBusy):
        store.row('job')
    assert len(opened) == 6 and closed == opened


def _artificial(store, job):
    assert store.reserve('M', job, dict(request_id=job, route={'kind': 'artificial'}), 'UNLIMITED', True)


def test_short_queue_transactions_share_one_handle_during_a_long_read(tmp_path):
    import threading
    import pytest
    store = JobStore(tmp_path/'QUEUE.sqlite3', reuse_connections=True)
    store.short_operation_condition = threading.Condition()
    _artificial(store, 'one')
    try:
        with store._connection(snapshot=True) as reader:
            assert reader.execute("SELECT state FROM jobs").fetchone()[0] == 'QUEUED'
            start = threading.Barrier(2)

            def claim(host):
                start.wait(3)
                with store.claim_connection({}) as db:
                    return db, store.claim(host, 1, allowed_jobs=['one'], connection=db)

            with ThreadPoolExecutor(2) as pool:
                results = list(pool.map(claim, ('host1', 'host2')))
            assert results[0][0] is results[1][0] and results[0][0] is not reader
            owner, = [row for _, rows in results for row in rows]
            assert reader.execute("SELECT state FROM jobs").fetchone()[0] == 'QUEUED'
        assert store.attempt_owner('one')['attempt_id'] == owner['attempt_id']
        assert [r['event'] for r in store.events()].count('ASSIGN') == 1
        with pytest.raises(RuntimeError, match='interrupted'):
            with store._connection(short=True, write=True) as failed:
                assert failed is results[0][0]
                failed.execute("UPDATE jobs SET attempt_id='not-committed'")
                raise RuntimeError('interrupted')
        assert _is_closed(failed)
        assert store.attempt_owner('one')['attempt_id'] == owner['attempt_id']
    finally:
        store.close_connections()
    assert _is_closed(results[0][0]) and _is_closed(reader)


def test_short_connection_respects_advisory_timeout_and_controller_lock_order(tmp_path, monkeypatch):
    import sqlite3
    import threading
    import pytest
    from trottertracks import rpe_q3_store as store_module
    profile = store_module.QueueStoreProfile()
    monkeypatch.setattr(store_module, 'QUEUE_STORE_PROFILE', profile)
    store = JobStore(tmp_path/'QUEUE.sqlite3', reuse_connections=True)
    condition = store.short_operation_condition = threading.Condition()
    _artificial(store, 'one')

    def operations_while_busy():
        with store.bounded_busy_timeout(20), pytest.raises(sqlite3.OperationalError) as error:
            with store.claim_connection({}):
                pytest.fail('A timed-out claim entered the shared connection')
        assert error.value.sqlite_errorcode == sqlite3.SQLITE_BUSY
        # A caller holding the optimizer lock must not queue behind the claim.
        with condition:
            return store.attempt_owner('one')

    try:
        with ThreadPoolExecutor(1) as pool:
            with store.claim_connection({}) as normal:
                response = pool.submit(operations_while_busy).result(timeout=2)
                assert response['state'] == 'QUEUED'
            with store.claim_connection({}) as next_claim:
                assert next_claim is normal
                assert len(store.claim('local', 1, connection=next_claim)) == 1
        window = profile.drain()['short_claim']
        assert window['samples'] == 3 and window['max_seconds'] == window['p95_seconds']
        assert window['p95_seconds'] >= .01
        assert profile.drain() is None
    finally:
        store.close_connections()

def test_selector_snapshots_do_not_wait_for_the_claim_slot(tmp_path):
    import threading

    store = JobStore(tmp_path/'QUEUE.sqlite3', reuse_connections=True)
    store.short_operation_condition = threading.Condition()
    with store._connection(write=True) as db:
        db.execute("""INSERT INTO jobs(job_id,method,request,request_sha256,contract,state,enqueued_epoch,updated_epoch,
                       attempt_id,completion_sha256,adopted_epoch,detail)
                      VALUES ('ready','PR_DF',?,'request','{}','ACCEPTED',0,0,'attempt','receipt',1,?)""",
                   ('{"origin":{"kind":"RPE_SCALED_SHOTS_V1"},"configuration_id":"fixture"}',
                    '{"outcome_status":"MODEL_BOUND_MEETS_ADOPTED_THRESHOLD"}'))

    with ThreadPoolExecutor(1) as pool:
        with store.claim_connection({}) as writer, store._transaction(writer, write=True):
            writer.execute("UPDATE jobs SET attempt_id='uncommitted' WHERE job_id='ready'")
            owners = pool.submit(store.attempt_owners, ['ready'], short=False).result(timeout=3)
            receipts = pool.submit(store.adopted_scaled_results_for_jobs, 'PR_DF', ['ready']).result(timeout=3)
            assert owners['ready']['attempt_id'] == receipts['ready']['attempt_id'] == 'attempt'
        assert store.attempt_owner('ready')['attempt_id'] == 'uncommitted'


def test_change_journal_names_only_rows_this_process_wrote_after_the_revision(tmp_path):
    store = JobStore(tmp_path/'QUEUE.sqlite3', reuse_connections=True)
    _artificial(store, 'claimed')
    _artificial(store, 'cancelled')
    _artificial(store, 'untouched')
    revision = store.change_revision()
    assert all(store.unchanged_since(job, revision) for job in ('claimed', 'cancelled', 'untouched', 'absent'))
    claimed, = store.claim('local', 1, allowed_jobs=['claimed'])
    assert claimed['job_id'] == 'claimed'
    assert store.cancel('M', 'cancelled')
    assert not store.unchanged_since('claimed', revision)
    assert not store.unchanged_since('cancelled', revision)
    assert store.unchanged_since('untouched', revision)
    # A later revision vouches for the earlier writes again.
    assert store.unchanged_since('claimed', store.change_revision())
    # Another store of the same queue file in this process shares the record.
    other = JobStore(tmp_path/'QUEUE.sqlite3')
    assert not other.unchanged_since('cancelled', revision)
    later = other.change_revision()
    _artificial(other, 'new')
    assert not store.unchanged_since('new', later)
    store.close_connections()


def test_change_journal_marks_a_row_before_its_write_commits(tmp_path):
    store = JobStore(tmp_path/'QUEUE.sqlite3', reuse_connections=True)
    _artificial(store, 'job')
    revision = store.change_revision()
    with store._connection(write=True) as db:
        store._event(db, 'job', 'ASSIGN')
        # Readers on other connections still see the old row: the pending
        # write must already count as a change.
        assert not store.unchanged_since('job', revision)
        assert store.change_revision() == revision
    assert store.change_revision() > revision
    assert not store.unchanged_since('job', revision)
    store.close_connections()


def test_change_journal_counts_a_rolled_back_write(tmp_path):
    import pytest
    store = JobStore(tmp_path/'QUEUE.sqlite3', reuse_connections=True)
    _artificial(store, 'job')
    revision = store.change_revision()
    with pytest.raises(RuntimeError):
        with store._connection(write=True) as db:
            store._event(db, 'job', 'ASSIGN')
            raise RuntimeError('abort')
    assert store.row('job')['state'] == 'QUEUED'
    assert not store.unchanged_since('job', revision)
    # The rolled back handle is not left open in the journal.
    assert store.unchanged_since('job', store.change_revision())
    store.close_connections()


def test_change_journal_bounds_its_record_and_then_names_every_older_revision(tmp_path, monkeypatch):
    from trottertracks import rpe_q3_store as store_module
    monkeypatch.setattr(store_module._QueueChangeJournal, '_LIMIT', 2)
    store = JobStore(tmp_path/'QUEUE.sqlite3')
    _artificial(store, 'first')
    revision = store.change_revision()
    for job in ('a', 'b', 'c'):
        _artificial(store, job)
    # The record was cleared; an older revision can no longer vouch for any row.
    assert not store.unchanged_since('first', revision)
    recent = store.change_revision()
    assert store.unchanged_since('first', recent)
    _artificial(store, 'd')
    assert not store.unchanged_since('d', recent)


def test_change_journal_refuses_to_vouch_after_an_untracked_transaction(tmp_path):
    import sqlite3
    store = JobStore(tmp_path/'QUEUE.sqlite3')
    _artificial(store, 'job')
    revision = store.change_revision()
    db = sqlite3.connect(tmp_path/'QUEUE.sqlite3', isolation_level=None)
    try:
        store._event(db, 'other', 'ASSIGN')
    finally:
        db.close()
    assert not store.unchanged_since('job', store.change_revision())
    assert not store.unchanged_since('job', revision)


def test_an_unbounded_write_outwaits_one_connection_timeout_but_a_bounded_one_does_not(tmp_path, monkeypatch):
    import sqlite3
    import threading
    import time as clock
    import pytest
    import trottertracks.rpe_q3_store as store_module
    store = JobStore(tmp_path/'QUEUE.sqlite3')
    _artificial(store, 'kept')
    monkeypatch.setattr(store_module, '_CONNECTION_TIMEOUT_SECONDS', .05)
    holder = sqlite3.connect(tmp_path/'QUEUE.sqlite3', isolation_level=None, check_same_thread=False)
    holder.execute('BEGIN IMMEDIATE')
    with pytest.raises(sqlite3.OperationalError, match='locked'):
        with store.bounded_busy_timeout(50):
            store.cancel('M', 'kept')
    release = threading.Timer(.4, holder.rollback)
    began = clock.monotonic()
    release.start()
    try:
        assert store.cancel('M', 'kept')  # several connection timeouts later
    finally:
        release.join()
    assert clock.monotonic() - began >= .35
    assert store.row('kept')['state'] == 'CANCELLED'
    holder.execute('BEGIN IMMEDIATE')
    monkeypatch.setattr(store_module, '_WRITE_BEGIN_SECONDS', .2)
    with pytest.raises(sqlite3.OperationalError, match='locked'):
        _artificial(store, 'late')
    holder.rollback()
    holder.close()
    assert store.row('late') is None


def test_queue_store_profile_charges_time_and_reads_to_the_outer_caller(tmp_path):
    from trottertracks.rpe_q3_store import JobStore, QueueStoreProfile
    import trottertracks.rpe_q3_store as S
    profile = QueueStoreProfile()
    previous, S.QUEUE_STORE_PROFILE = S.QUEUE_STORE_PROFILE, profile
    try:
        store = JobStore(tmp_path/'QUEUE.sqlite3')
        assert store.row('missing') is None
        with store._connection() as db:
            db.execute('SELECT 1').fetchall()
        summary = profile.drain()
    finally:
        S.QUEUE_STORE_PROFILE = previous
    assert summary['transactions'] >= 2 and summary['seconds'] >= 0
    sites = [site['site'] for site in summary['sites']]
    assert any(site.startswith('row<-test_rpe_q3_store.py:') for site in sites), sites
    assert any(site.startswith('test_rpe_q3_store.py:test_queue_store_profile') for site in sites), sites
    assert profile.drain() is None
    if QueueStoreProfile.thread_rchar() is not None:
        assert summary['read_bytes'] >= 0


def test_cancelled_job_ids_read_only_the_covering_state_index(tmp_path):
    store = JobStore(tmp_path/'queue.sqlite3')
    for job in ('queued', 'cancelled', 'other-cancelled'):
        assert store.reserve('PR_DF', job, {'artificial': True, 'padding': 'x'*65536}, 8, True)
    for job in ('cancelled', 'other-cancelled'):
        assert store.cancel('PR_DF', job)
    assert store.cancelled_job_ids(['queued', 'cancelled', 'missing']) == {'cancelled'}
    assert store.cancelled_job_ids([]) == set()
    with store._connection() as db:
        plan = db.execute(
            "EXPLAIN QUERY PLAN SELECT job_id FROM jobs INDEXED BY jobs_state_enqueue "
            "WHERE state='CANCELLED' AND job_id IN (SELECT value FROM json_each(?))",
            ('["queued","cancelled"]',)).fetchall()
    assert any('COVERING INDEX jobs_state_enqueue' in row[3] for row in plan)


def test_preparation_projection_catches_changes_absent_rows_and_missing_events(tmp_path):
    store = JobStore(tmp_path/'queue.sqlite')
    watch = {'a', 'b'}
    empty = store.preparation_state_view(watch)
    assert not empty[2]
    store.reserve('fixture', 'a', {'artificial': True}, 2, True)
    first = store.preparation_state_view(watch, empty)
    assert store.preparation_state_view(watch, first)[2] is first[2]
    store.cancel('fixture', 'a')
    store.reserve('fixture', 'b', {'artificial': True}, 2, True)
    with store._connection() as db:
        with db:
            db.execute("DELETE FROM events WHERE job_id='a' AND sequence>?", (first[0],))
    current = store.preparation_state_view(watch, first)
    assert current[2] == store.preparation_states(watch, with_retry_candidates=True)
    assert current[2]['a'][1] == 'CANCELLED' and first[2]['a'][1] == 'QUEUED'
    assert store.preparation_state_view({'b'}, current)[2] == {'b': ('fixture', 'QUEUED')}


def test_local_ledger_short_reads_do_not_queue_behind_the_shared_short_handle(tmp_path):
    """H4 staging 2026-12-12: with a local WAL ledger, readers waited ~0.7 s for one handle."""
    import threading
    from concurrent.futures import ThreadPoolExecutor as Pool, TimeoutError as FutureTimeout
    store = JobStore(tmp_path/'QUEUE.sqlite3', reuse_connections=True)
    store.short_operation_condition = threading.Condition()
    _artificial(store, 'one')
    try:
        assert store._short_lock.acquire(timeout=1)   # a long short operation holds the handle
        try:
            with Pool(1) as pool:
                # An NFS ledger keeps the single short handle (and its lock order).
                queued = pool.submit(store.row, 'one')
                try:
                    queued.result(timeout=0.5)
                    raise AssertionError('NFS short read did not wait for the shared handle')
                except FutureTimeout:
                    pass
                store._short_lock.release()
                assert queued.result(timeout=5)['state'] == 'QUEUED'
                assert store._short_lock.acquire(timeout=1)
                store.ledger_journal = object()        # LOCAL: readers use the pooled handles
                assert pool.submit(store.row, 'one').result(timeout=2)['state'] == 'QUEUED'
                assert pool.submit(store.attempt_owners, ['one']).result(timeout=2) is not None
                # A claim writes on its handle later, so it still waits for the shared one.
                def claim():
                    with store.claim_connection({}) as db:
                        return db
                waiting = pool.submit(claim)
                try:
                    waiting.result(timeout=0.5)
                    raise AssertionError('claim handle bypassed the shared short connection')
                except FutureTimeout:
                    pass
                store._short_lock.release()
                assert waiting.result(timeout=5) is not None
        finally:
            if store._short_lock._is_owned():
                store._short_lock.release()
    finally:
        store.ledger_journal = None
        store.close_connections()


def test_retry_snapshot_matches_legacy_counts_and_uses_partial_indexes(tmp_path):
    store = JobStore(tmp_path/'queue.db', reuse_connections=True)
    stages = ('signal','compile','audit')
    methods = ['PREPARATION:'+stage for stage in stages] + ['PR_DF']
    retries = ('PREPARATION_RELEASE_REQUEUED','LOCAL_AUDIT_PILOT_REQUEUED','Q3_TECHNICAL_REQUEUED')
    with store._connection(write=True) as db:
        for method in methods:
            for i, state in enumerate(('CANCELLED','QUEUED','RUNNING','ACCEPTED','ACCEPTED')):
                job = method+str(i)
                db.execute("""INSERT INTO jobs(job_id,method,request,request_sha256,contract,state,
                    assigned_epoch,started_epoch,completion_sha256,enqueued_epoch,updated_epoch,detail)
                    VALUES (?,?,'{}','fixed','{}',?,?,?,?,1,2,?)""",
                    (job,method,state,1 if i!=1 else None,1 if i==2 else None,'sha' if i>=3 else None,
                     '{"prior_partition_reuse":true}' if i==4 else '{}'))
                for event in retries + ('UNRELATED',):
                    for detail in ({},{'charged':0},{'charged':1},{'charged':2}):
                        store._event(db,job,event,detail)
        expected = {}
        for method in methods:
            events = retries[:2] if method.startswith('PREPARATION:') else retries[2:]
            expected[method] = db.execute(f"""SELECT coalesce(sum(json_extract(events.detail,'$.charged')),0)
                FROM events JOIN jobs USING(job_id) WHERE method=? AND event IN ({','.join('?'*len(events))})""",
                (method,*events)).fetchone()[0]
    for drop in (None,'DROP INDEX local_audit_redispatch',
                 "CREATE INDEX local_audit_redispatch ON events(job_id) WHERE event='OTHER'",
                 'DROP INDEX preparation_release_retry',
                 'DROP INDEX q3_technical_redispatch','DROP TABLE events'):
        statements = []
        with store._connection() as db:
            if drop:
                db.execute(drop)
            db.set_trace_callback(statements.append)
        snapshot = store.preparation_counts()
        with store._connection() as db:
            db.set_trace_callback(None)
            if drop is None:
                sql, = [s for s in statements if '$.charged' in s]
                plan = [r[3] for r in db.execute('EXPLAIN QUERY PLAN '+sql)]
                assert all(any('USING INDEX '+index in line for line in plan)
                           for index in ('preparation_release_retry','local_audit_redispatch')), plan
            for method in methods:
                assert store._retry_charges(db,method) == (0 if drop=='DROP TABLE events' else expected[method])
        reservations = store.preparation_reservations()
        for stage in stages:
            method = 'PREPARATION:'+stage
            assert snapshot[stage] == dict(reserved=store.counts(method),
                assigned=store.counts(method,started_only=True),launched=store.counts(method,observed_only=True))
            assert reservations[stage] == snapshot[stage]['reserved']
    store.close_connections()


def test_owner_retry_index_interrupted_during_scan_then_reopen(tmp_path,monkeypatch,capsys):
    from trottertracks import rpe_q3_store as store

    path = tmp_path/'distributed'/'QUEUE.sqlite3'
    old = JobStore(path,pbs_resume=True)
    method = 'PREPARATION:audit'
    with old._connection(write=True) as db:
        db.execute('DROP INDEX local_audit_redispatch')
        db.execute("""INSERT INTO jobs(job_id,method,request,request_sha256,contract,state,enqueued_epoch,
                      updated_epoch) VALUES ('audit',?,'{}','fixed','{}','QUEUED',1,2)""",(method,))
        for _ in range(200):
            old._event(db,'audit','LOCAL_AUDIT_PILOT_REQUEUED',{'charged':1})
    def built(instance):
        with instance._connection() as db:
            return any(r[1]=='local_audit_redispatch' for r in db.execute('PRAGMA index_list(events)'))
    assert not built(JobStore(path))  # inventory is not the controller
    connect = store._open_queue_connection
    def interrupted(*args,**kwargs):
        db = connect(*args,**kwargs)
        scanning = False
        def trace(sql):
            nonlocal scanning
            scanning = 'CREATE INDEX IF NOT EXISTS local_audit_redispatch' in sql
        db.set_trace_callback(trace)
        db.set_progress_handler(lambda: int(scanning),200)
        return db
    with monkeypatch.context() as patch:
        patch.setattr(store,'_open_queue_connection',interrupted)
        deferred = JobStore(path,pbs_resume=True)
    assert 'local_audit_redispatch index deferred: interrupted' in capsys.readouterr().err
    assert not built(deferred) and deferred.counts(method)==201
    recovered = JobStore(path,pbs_resume=True)
    assert built(recovered) and recovered.counts(method)==201


def test_retirement_indexes_and_exact_owner_on_legacy_ledger(tmp_path):
    from trottertracks import rpe_q3_store as store
    events = ('Q3_TECHNICAL_REQUEUED', 'REDISPATCH_AFTER_DRY_CHECK', 'PBS_READY_BUFFER_REQUEUED',
              'LOCAL_AUDIT_PILOT_REQUEUED', 'PREPARATION_RELEASE_REQUEUED')
    path = tmp_path/'queue.db'
    before = JobStore(path)
    with before._connection(write=True) as db:
        db.execute('DROP INDEX local_audit_redispatch')
        for event in events:
            for nested in (True, False):
                job = event + str(nested)
                owner = dict(host_id='local', attempt_id='old', request_sha256='sha')
                detail = dict(original=owner) if nested else dict(owner)
                before._event(db, job, event, dict(detail, reason='PBS_LIVE_MEMORY_PRESSURE'))
        for reason in ('PBS_RESULTLESS_RELEASE', 'PBS_UNVERIFIABLE_PREPARATION', 'other', store.AuditPilot.STALLED):
            before._event(db, reason, events[-1], dict(host_id='local', attempt_id='old', reason=reason,
                          detail=dict(pbs_admission_exit=dict(request_sha256='sha'))))
        before._event(db, events[-1]+'True', events[0], owner)
    after = JobStore(path)
    with after._connection() as db:
        plan = [r[3] for r in db.execute('EXPLAIN QUERY PLAN '+store._RETIRED_ATTEMPT_SQL, ('x',)*5)]
        assert sum('SEARCH events' in line and 'job_id=?' in line for line in plan) == 5, plan
        assert not any('SCAN events' in line for line in plan)
    for event in events:
        for nested in (True, False):
            job = event + str(nested)
            assert after.retired_attempt(job, 'local', 'old', 'sha') == dict(owner, job_id=job, event=event)
            assert not after.retired_attempt(job, 'local', 'new', 'sha')
            assert not after.retired_attempt(job, 'local', 'old', 'changed')
            assert not after.retired_attempt(job, 'peer', 'old', 'sha')
    for reason in ('PBS_RESULTLESS_RELEASE', 'PBS_UNVERIFIABLE_PREPARATION'):
        assert after.retired_attempt(reason, 'local', 'old', 'sha')['resultless_release']
    assert not after.retired_attempt('other', 'local', 'old', 'sha')
    assert after.retired_attempt(store.AuditPilot.STALLED, 'local', 'old', 'sha')['event'] == events[-1]


def test_pbs_resume_covers_accepted_rows_and_preserves_legacy_keys(tmp_path, monkeypatch, capsys):
    from trottertracks import rpe_q3_store as store

    path = tmp_path/'old.db'
    old = JobStore(path)
    with old._connection(write=True) as db:
        for job, attempt, completion in [('b', 'two', 'sha'), ('a', 'one', 'sha'),
                                         ('no-owner', None, 'sha'), ('unfinished', 'three', None)]:
            db.execute("""INSERT INTO jobs(job_id,method,request,request_sha256,contract,state,
                          host_id,attempt_id,completion_sha256,enqueued_epoch,updated_epoch)
                          VALUES (?,'X','{}','fixed','{}','ACCEPTED','local',?,?,1,2)""",
                       (job, attempt, completion))
    assert old.reserve('X', 'queued', dict(artificial=True), 10, True)
    keys, rows = old.accepted_resume_job_keys(), old.resume_rows()
    assert keys == {('X', 'a'), ('X', 'b')}
    assert [r['job_id'] for r in rows[1]] == ['a', 'b', 'no-owner', 'unfinished']
    # Keep a writer open during the first upgrade. The ordinary reads must
    # still work on the previous schema, then use the index on the next open.
    connect = store._open_queue_connection
    with old._connection(write=True), monkeypatch.context() as patch:
        patch.setattr(store, '_open_queue_connection', lambda path, **kw: connect(path, reuse=False, busy=0))
        deferred = JobStore(path, pbs_resume=True)
        assert 'Accepted resume index deferred' in capsys.readouterr().err
        assert deferred.accepted_resume_job_keys() == keys and deferred.resume_rows() == rows
    new = JobStore(path, pbs_resume=True, reuse_connections=True)
    try:
        statements = []
        with new._connection() as db:
            db.set_trace_callback(statements.append)
        assert new.accepted_resume_job_keys() == keys
        assert new.resume_rows() == rows
        with new._connection() as db:
            db.set_trace_callback(None)
            queries = [q for q in statements if "WHERE state='ACCEPTED'" in q]
            assert len(queries) == 2
            for query in queries:
                plan = [r[3] for r in db.execute('EXPLAIN QUERY PLAN '+query)]
                assert any('COVERING INDEX accepted_resume' in line for line in plan), plan
        assert new.adopt('a')
        assert new.resume_rows() == old.resume_rows()
        assert new.resume_rows()[1][0]['adopted_epoch'] is not None
    finally:
        new.close_connections()


def test_pbs_optional_index_full_keeps_reads_but_not_failed_writes(tmp_path, monkeypatch, capsys):
    import sqlite3
    import pytest
    from trottertracks import rpe_q3_store as store

    path = tmp_path/'limited.db'
    old = JobStore(path)
    assert old.reserve('X', 'pending', dict(artificial=True), 2, True)
    expected = old.resume_rows()
    connect = store._open_queue_connection

    def limited(*args, **kwargs):
        db = connect(*args, **kwargs)
        pages = db.execute('PRAGMA page_count').fetchone()[0]
        db.execute(f'PRAGMA max_page_count={pages}')
        return db

    with monkeypatch.context() as patch:
        patch.setattr(store, '_open_queue_connection', limited)
        deferred = JobStore(path, pbs_resume=True)
        assert 'Accepted resume index deferred' in capsys.readouterr().err
        assert deferred.resume_rows() == expected
        with pytest.raises(sqlite3.OperationalError) as error:
            deferred.reserve('X', 'cannot-fit', dict(artificial=True, data='x'*100000), 2, True)
        assert error.value.sqlite_errorcode == sqlite3.SQLITE_FULL
    assert JobStore(path, pbs_resume=True).resume_rows() == expected


def test_active_view_reuses_unchanged_jobs_and_includes_held_and_unknown(tmp_path, monkeypatch):
    import pytest
    store = JobStore(tmp_path/'view.db')
    for job in ('a', 'b', 'held'):
        assert store.reserve('PR_DF', job, dict(request_id=job, artificial=True), 3, True)
    view = store.active_queue_view({'a', 'b'})
    assert set(view[1]) == {'a', 'b', 'held'}
    assert 'request' not in view[1]['held']
    assert store.active_queue_view({'a', 'b'}, view)[1] is view[1]
    unheld = store.active_queue_view({'a', 'b', 'held'}, view)
    assert unheld[1]['held'] == store.row('held')
    owner, = store.claim('local', 1, allowed_jobs=['a'])
    store.update('local', 'a', owner['attempt_id'], 'UNKNOWN')
    assert store.cancel('PR_DF', 'b')
    changed = store.active_queue_view({'held'}, unheld)
    assert changed[1]['held'] is unheld[1]['held']
    assert changed[1]['a']['state'] == 'UNKNOWN' and 'b' not in changed[1]
    assert view[1]['a']['state'] == 'QUEUED'
    # Missing event interval invalidates the cache.
    with store._connection(write=True) as db:
        db.execute('DELETE FROM events WHERE sequence=?', (unheld[0]+1,))
    assert store.active_queue_view({'held'}, unheld) == changed
    monkeypatch.setattr(store, '_connection', lambda **kw: pytest.fail('empty state query'))
    assert not store.preparation_states(iter(()))
