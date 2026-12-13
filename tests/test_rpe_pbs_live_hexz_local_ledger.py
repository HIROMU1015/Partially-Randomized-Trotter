"""Synthetic live compression against the real local-ledger and recovery paths."""

from contextlib import closing
import json
import os
from pathlib import Path
import shutil
import socket
import sqlite3
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest

import compact_rpe_pbs_q3_results as compact
import rpe_hchain_pbs_history as history
import rpe_pbs_file_assignment as assignment
import run_rpe_pbs_storage_worker as worker
from test_rpe_pbs_q3_retention import _big_fraction_proof, write_compressed_proof
from trottertracks import rpe_hchain_scope, rpe_pbs_ledger as ledger, rpe_pbs_ledger_lifecycle as lifecycle
from trottertracks import rpe_q3_retention
from trottertracks.rpe_optimizer_concurrent import DistributedExecutor
from trottertracks.rpe_pbs_ledger_journal import LedgerJournal, replay_journal, sequences
from trottertracks.rpe_q3_coordinator import staged_result_digest, verified_staged_result
from trottertracks.rpe_q3_store import JobStore, digest


def put(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data)+'\n')


def attempt(part, store, job_id):
    jid = f'{job_id:020x}'
    token = f'{job_id:032x}'
    request = dict(request_id=jid, method='PR_DF', configuration_id='case', N_X=[1], N_Y=[1],
                   route={'kind': 'fixture'})
    stage = part/'distributed/transfers'/jid/token
    job = part/'jobs/PR_DF'/jid
    launch = part/'worker'/jid/token
    put(job/'REQUEST.json', request)
    put(stage/'OUTCOME.json', dict(request_id=jid, route='fixture', identity={'case': 'case'},
                                   status=history.optimizer.PASS, MSE_lower=0, MSE_upper=0))
    put(stage/'PROCESS_RETURN.json', dict(returncode=0, signal=None))
    put(launch/'ASSIGNMENT.json', dict(job_id=jid, attempt_id=token))
    put(launch/'WORKER_STATE.json', dict(state='TRANSFERRED'))
    age = time.time()-7200
    os.utime(launch/'WORKER_STATE.json', (age, age))
    source = stage/'HCHAIN_RESULT.json.gz'
    write_compressed_proof(source, _big_fraction_proof())
    for name in ('OUTCOME.json', 'PROCESS_RETURN.json', source.name):
        (job/name).hardlink_to(stage/name)
    (launch/source.name).hardlink_to(source)
    completion = staged_result_digest({p.name: p for p in stage.iterdir()})
    with store._connection(write=True) as db:
        db.execute("""INSERT INTO jobs(job_id,method,request,request_sha256,contract,state,
                       host_id,attempt_id,enqueued_epoch,updated_epoch)
                       VALUES(?,?,?,?,?,?, 'local',?,1,1)""",
                   (jid, 'PR_DF', json.dumps(request), digest(request), '{}',
                    'RUNNING', token))
    store.complete_hashed('local', jid, token, digest(request), completion)
    return SimpleNamespace(jid=jid, token=token, request=request, stage=stage, job=job,
                           source=source, completion=completion)


@pytest.fixture
def local_run(tmp_path, monkeypatch):
    if not shutil.which('zstd'):
        pytest.skip('Zstandard CLI is unavailable')
    run = tmp_path/'run'
    part = run/'independent-search/parts'/('a'*20)
    allocation = run/'allocations'/('b'*32)
    lock = tmp_path/'STORAGE_COPY_RECLAIM.lock'
    lock.touch()
    put(allocation/'SESSION_START.json', {'job_id': '123.pbs'})
    monkeypatch.setenv('PBS_JOBID', '123.pbs')
    monkeypatch.setenv(ledger.KEEPER_LEDGER_ENV, str(ledger.LEDGER_PROTOCOL))
    monkeypatch.setattr(ledger, 'PBS_SCRATCH_ROOT', tmp_path/'scratch')
    (ledger.PBS_SCRATCH_ROOT/'pbs.123.pbs').mkdir(parents=True)
    shared = part/'distributed'/ledger.QUEUE_NAME
    part.mkdir(parents=True)
    (part/'OWNER.lock').touch()
    store = JobStore(shared)
    first = attempt(part, store, 1)
    second = attempt(part, store, 2)
    assert store.adopt(second.jid)
    store.close_connections()
    location = lifecycle.open_local_ledger(part, allocation, {})
    database = Path(location['local_path'])
    store = JobStore(database)
    journal = LedgerJournal(database, shared.parent, location)
    # This real process supplies the same /proc command-line ownership check
    # as a PBS controller. It performs no scientific or queue work.
    controller = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(300)', '--run-dir', str(part)])
    put(shared.parent/'ENDPOINT.json', {'pid': controller.pid})
    try:
        yield SimpleNamespace(run=run, part=part, allocation=allocation, lock=lock, shared=shared,
                              database=database, store=store, journal=journal, first=first, second=second,
                              location=location, controller=controller)
    finally:
        controller.terminate()
        controller.wait()
        journal.close()
        store.close_connections()


def pack(case, *, progress=lambda _: None, **kwargs):
    return compact.run(case.part, case.lock, zstd=True, hex=True, live=True, workers=1,
                       samplers=False, progress=progress, **kwargs)


def match_path(uri, path):
    return str(uri).split('?', 1)[0] in (str(path), path.as_uri())


def test_t1_only_owned_local_snapshot(local_run, monkeypatch):
    case = local_run
    assert case.store.adopt(case.first.jid)
    with case.store._connection(write=True) as db:
        db.execute('UPDATE jobs SET adopted_epoch=NULL WHERE job_id=?', (case.second.jid,))
    case.journal.flush()
    opened = []
    original_connect = sqlite3.connect

    def checked(database, *args, **kwargs):
        assert not match_path(database, case.shared), 'stale NFS checkpoint opened'
        opened.append(database)
        return original_connect(database, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(sqlite3, 'connect', checked)
        assert pack(case)['archived'] == 1
    assert opened and all(match_path(uri, case.database) for uri in opened)
    assert case.second.source.is_file() and not case.first.source.exists()


@pytest.mark.parametrize('mismatch', ['pbs_job_id', 'hostname', 'clock_id'])
def test_t2_owner_mismatch_is_visible_only_for_its_part(local_run, monkeypatch, mismatch):
    case = local_run
    if mismatch == 'pbs_job_id':
        monkeypatch.setenv('PBS_JOBID', '124.pbs')
    elif mismatch == 'hostname':
        monkeypatch.setattr(socket, 'gethostname', lambda: 'fixture-remote')
    else:
        monkeypatch.setattr(ledger, 'local_clock_id', lambda: f'{socket.gethostname()}:other-boot')
    later = case.part.with_name('z-later')
    (later/'worker').mkdir(parents=True)
    visited = []
    original = compact.run

    def tracked(part, *args, **kwargs):
        visited.append(part)
        return original(part, *args, **kwargs)

    def no_database(*args, **kwargs):
        pytest.fail('Foreign ledger opened')

    monkeypatch.setattr(compact, 'run', tracked)
    monkeypatch.setattr(sqlite3, 'connect', no_database)
    sample = case.lock.with_name('SAMPLE.json')
    policy = dict(live_q3_hexz=True, sample_path=str(sample))
    schedule, cursors = {}, {case.part.name: 'cursor'}
    result = worker.run_live_proof_maintenance(policy, case.run, lambda: False, schedule, cursors,
                                               clock=lambda: 100)
    assert visited == [case.part, later]
    assert result['status'] == 'CHECKED'
    deferred = result['parts'][case.part.name]
    assert deferred['status'] == 'DEFERRED' and deferred['reason'] == 'LEDGER_UNAVAILABLE'
    assert result['parts'][later.name] == {'not_local': 1}
    assert schedule['next'] == 1900 and cursors[case.part.name] == 'cursor'
    assert case.first.source.is_file() and case.second.source.is_file()
    assert not (case.part/'q3-proof-archive').exists()


def test_t3_pending_adoption_only_defers_that_trial(local_run):
    case = local_run
    assert case.store.adopt(case.first.jid)
    with case.store._connection() as db:
        durable, high = sequences(db)
        assert durable < high
    assert pack(case)['archived'] == 1
    assert case.first.source.is_file() and not case.second.source.exists()
    case.journal.flush()
    assert pack(case)['archived'] == 1
    assert not case.first.source.exists()


def test_t4_counterfactual_replay_and_controller_repair(local_run, tmp_path):
    case = local_run
    proof = case.first
    assert case.store.adopt(proof.jid)
    # Force the old ordering while keeping the real compression, record and
    # transfer paths. The journal has never published this ADOPT.
    prepared = rpe_q3_retention.prepare_zstd_proof(proof.stage, proof.job, proof.completion,
                                                   tmp_path/'frame', hex=True, remember_transfer=True)
    assert rpe_q3_retention.publish_zstd_proof(prepared, 'PR_DF') > 0
    recovered = tmp_path/'recovered.sqlite3'
    shutil.copyfile(case.shared, recovered)
    with closing(sqlite3.connect(recovered, isolation_level=None)) as db:
        case.journal.initialize(db, case.location['checkpoint_sequence'])
        replay_journal(db, case.shared.parent/ledger.JOURNAL_NAME)
    restored = JobStore(recovered)
    row = restored.row(proof.jid)
    assert row['state'] == 'ACCEPTED' and row['adopted_epoch'] is None
    events = []
    controller = DistributedExecutor.__new__(DistributedExecutor)
    controller.run_dir = case.part
    controller.state = SimpleNamespace(closed=False)
    controller.store = restored
    controller.log = lambda **entry: events.append(entry)
    # Test both an intact publication and restoring a lost published link.
    controller._resume_transfer_publication([row])
    (proof.job/'OUTCOME.json').unlink()
    controller._resume_transfer_publication([row])
    assert events == []
    assert (proof.job/'OUTCOME.json').samefile(proof.stage/'OUTCOME.json')
    assert not proof.source.exists()
    assert verified_staged_result(proof.stage, proof.job, proof.completion)
    assert restored.adopt(proof.jid)
    assert not restored.adopt(proof.jid)
    restored.close_connections()


@pytest.mark.parametrize('change', ['new_state', 'pending_mutation'])
def test_t5_publication_rechecks_changed_row(local_run, change):
    case = local_run

    def update():
        with case.store._connection(write=True) as db:
            if change == 'new_state':
                db.execute("UPDATE jobs SET state='UNKNOWN' WHERE job_id=?", (case.second.jid,))
            else:
                # Same accepted tuple, but another local job mutation has
                # not reached the shared journal when publication rechecks it.
                db.execute('UPDATE jobs SET updated_epoch=updated_epoch+1 WHERE job_id=?', (case.second.jid,))
        if change == 'new_state':
            case.journal.flush()

    report = pack(case, before_batch=update)
    assert report['archived'] == 0 and report['failures'] == 1
    assert case.second.source.is_file() and not (case.part/'q3-proof-archive').exists()
    if change == 'pending_mutation':
        case.journal.flush()
        assert pack(case)['archived'] == 1


@pytest.mark.parametrize('transition', ['nfs', 'new_owner'])
def test_t6_location_transition_leaves_a_finished_batch_intact(local_run, monkeypatch, transition):
    case = local_run
    assert case.store.adopt(case.first.jid)
    case.journal.flush()
    calls = 0
    opened = []
    original = sqlite3.connect

    def tracked(database, *args, **kwargs):
        if kwargs.get('uri'):
            opened.append(database)
        return original(database, *args, **kwargs)

    monkeypatch.setattr(sqlite3, 'connect', tracked)

    def transition_after_first_batch():
        nonlocal calls
        calls += 1
        if calls != 2:
            return
        if transition == 'nfs':
            case.controller.terminate()
            case.controller.wait()
            lifecycle.close_local_ledger(case.part, nfs=True)
        else:
            replacement = dict(case.location, generation=case.location['generation']+1,
                               pbs_job_id='125.pbs', local_path=str(ledger.local_ledger_path(case.part, '125.pbs')))
            ledger.write_ledger_location(case.part, replacement)

    report = pack(case, before_batch=transition_after_first_batch, batch_size=1)
    assert report['archived'] == 1 and report['status'] == 'DEFERRED'
    assert report['reason'] == 'LEDGER_UNAVAILABLE'
    assert all(match_path(uri, case.database) for uri in opened)
    assert case.second.source.is_file()
    assert verified_staged_result(case.first.stage, case.first.job, case.first.completion)


def test_t6_normal_multi_batch_progress(local_run):
    case = local_run
    assert case.store.adopt(case.first.jid)
    case.journal.flush()
    progress = []
    report = pack(case, batch_size=1, progress=progress.append)
    assert report['archived'] == 2 and report['next_job_id'] is None
    assert [event['last_job_id'] for event in progress] == [case.first.jid, case.second.jid]


def test_t6_location_changes_during_publication_snapshot(local_run, monkeypatch):
    case = local_run
    connect = sqlite3.connect

    class SwitchLocation(sqlite3.Connection):
        def execute(self, query, parameters=()):
            cursor = super().execute(query, parameters)
            if 'job_id IN (' in query:
                moved = dict(case.location, generation=case.location['generation']+1)
                ledger.write_ledger_location(case.part, moved)
            return cursor

    def hooked(database, *args, **kwargs):
        if match_path(database, case.database) and kwargs.get('uri'):
            kwargs['factory'] = SwitchLocation
        return connect(database, *args, **kwargs)

    monkeypatch.setattr(sqlite3, 'connect', hooked)
    report = pack(case)
    assert report['status'] == 'DEFERRED' and 'changed during the read' in report['detail']
    assert report['archived'] == 0 and case.second.source.is_file()


def test_t7_inventory_and_successor_use_hexz_check_without_decoding(local_run, tmp_path, monkeypatch):
    case = local_run
    # Only the second trial is eligible; the first is still an accepted,
    # unadopted transfer and is also checked in the full inventory.
    assert pack(case)['archived'] == 1
    case.controller.terminate()
    case.controller.wait()
    lifecycle.close_local_ledger(case.part)
    assert ledger.read_ledger_location(case.part)['state'] == 'ENDED'
    assert ledger.ledger_path(case.part, write=False) == case.shared
    put(case.allocation/'SESSION_END.json', dict(reason='WORKER_EXIT', returncode=0))
    put(case.allocation/'SPEC.json', dict(token=case.allocation.name, profile={'host_id': 'pbs-0'}))
    put(case.allocation/'PILOT.json', dict(token='pilot', managed_host='pbs-0'))
    block = dict(hchain={'case_ids': ['case']})
    put(case.part/'ROUND.json', block)
    plan = dict(packages=[{'id': case.part.name}], settings={}, round=block)
    import hashlib
    sha = hashlib.sha256(assignment.encode(plan)).hexdigest()
    plan_file = case.run/'offline-plans'/(sha+'.json')
    put(plan_file, plan)
    monkeypatch.setattr(assignment, 'on_compute_node', lambda: None)
    monkeypatch.setattr(assignment, 'check_session_hosts', lambda *_: True)
    monkeypatch.setattr(assignment, 'validate', lambda *_: None)
    seeds = [dict(id='case', method='PR_DF', formula='2nd', prefix=1, width_over_h='1')]
    monkeypatch.setattr(rpe_hchain_scope, 'fixed_plan', lambda _: (None, {'cases': seeds}))
    monkeypatch.setattr(history, 'request_inputs', lambda *_, **__: (None, {'case': 'case'}))

    def unexpected_decode(*_):
        pytest.fail('Decoded an unchanged archived Q3 proof')

    monkeypatch.setattr(rpe_q3_retention.RetainedProof, 'open', unexpected_decode)
    inventory = assignment.ended_inventory(plan_file, {'pbs-0': case.allocation.name})
    assert inventory['status'] == 'PASS'
    assert inventory['packages'][case.part.name]['q3_charges'] == {'case': 2}
    cache = history.PredecessorTransferValidationCache(tmp_path/'successor-cache.json')
    rows = list(history.raw_history(case.part, seeds, None, transfer_cache=cache))
    assert len(rows) == 2 and all(row[2]['status'] == history.optimizer.PASS for row in rows)
    assert cache.hits == 1
