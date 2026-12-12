"""The ordinary independent PBS queue can move without changing its owners."""
from contextlib import closing
import fcntl
import json
from pathlib import Path
import shutil
import sqlite3
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'src'), str(ROOT/'scripts')]

from trottertracks import rpe_pbs_ledger as ledger
from trottertracks import rpe_pbs_ledger_lifecycle as lifecycle
from trottertracks.rpe_q3_store import JobStore
from rpe_pbs_file_assignment import require_ledger_keeper


@pytest.fixture
def reservation(tmp_path, monkeypatch):
    run = tmp_path/'run'
    part = run/'independent-search'/'parts'/'part'
    part.mkdir(parents=True)
    allocation = run/'allocations'/('a'*32)
    allocation.mkdir(parents=True)
    job = '123.pbs'
    monkeypatch.setenv('PBS_JOBID', job)
    monkeypatch.setenv(ledger.KEEPER_LEDGER_ENV, str(ledger.LEDGER_PROTOCOL))
    monkeypatch.setattr(ledger, 'PBS_SCRATCH_ROOT', tmp_path/'scratch')
    (ledger.PBS_SCRATCH_ROOT/f'pbs.{job}').mkdir(parents=True)
    (allocation/'SESSION_START.json').write_text(json.dumps({'job_id':job}))
    return part, allocation


def add_accepted(part):
    store = JobStore(part/'distributed'/ledger.QUEUE_NAME)
    with store._connection(write=True) as db:
        db.execute("""INSERT INTO jobs(job_id,method,request,request_sha256,contract,state,host_id,attempt_id,
                           enqueued_epoch,updated_epoch)
                     VALUES ('job','PR_DF','{}','request','{}','RUNNING','local','attempt',1,1)""")
    store.complete_hashed('local', 'job', 'attempt', 'request', 'result')
    assert store.adopt('job')
    store.sync_ledger()
    store.close_connections()


def assert_adopted(path):
    with closing(sqlite3.connect(path)) as db:
        row = db.execute("SELECT state,attempt_id,completion_sha256,adopted_epoch FROM jobs").fetchone()
        assert row[:3] == ('ACCEPTED', 'attempt', 'result') and row[3] is not None
        assert db.execute("SELECT count(*) FROM events WHERE event='ADOPT'").fetchone() == (1,)


def test_activation_waits_for_legacy_process_and_fixed_keeper(reservation, monkeypatch):
    part, allocation = reservation
    monkeypatch.delenv(ledger.KEEPER_LEDGER_ENV)
    with pytest.raises(ledger.LedgerUnavailable, match='keeper/gateway'):
        lifecycle.open_local_ledger(part, allocation, {})
    monkeypatch.setenv(ledger.KEEPER_LEDGER_ENV, str(ledger.LEDGER_PROTOCOL))
    lock = part/'FAST_DRIVER.lock'
    with lock.open('wb') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        with pytest.raises(ledger.LedgerUnavailable, match='Old PBS process'):
            lifecycle.open_local_ledger(part, allocation, {})
    assert ledger.read_ledger_location(part) is None
    location = lifecycle.open_local_ledger(part, allocation, {})
    assert location['state'] == 'ACTIVE'
    assert ledger.ledger_path(part, write=True) == Path(location['local_path'])


def test_retained_reservation_reuses_database_and_increments_generation(reservation, monkeypatch):
    part, allocation = reservation
    location = lifecycle.open_local_ledger(part, allocation, {})
    add_accepted(part)
    local = Path(location['local_path'])
    inode = local.stat().st_ino
    next_session = allocation.parent/('b'*32)
    next_session.mkdir()
    shutil.copyfile(allocation/'SESSION_START.json', next_session/'SESSION_START.json')
    (allocation/'SESSION_END.json').write_text('{"reason":"WORKER_EXIT","returncode":0}')

    def no_copy(*args):
        pytest.fail('same reservation copied its queue')

    monkeypatch.setattr(lifecycle, '_copy_file', no_copy)
    advanced = lifecycle.open_local_ledger(part, next_session, {})
    assert advanced['generation'] == location['generation'] + 1
    assert advanced['session'] == next_session.name
    assert local.stat().st_ino == inode
    assert_adopted(local)


def test_rollback_publishes_current_nfs_and_removes_triggers(reservation, monkeypatch):
    part, allocation = reservation
    lifecycle.open_local_ledger(part, allocation, {})
    add_accepted(part)
    shared = part/'distributed'/ledger.QUEUE_NAME
    with closing(sqlite3.connect(shared)) as before:
        assert before.execute('SELECT count(*) FROM jobs').fetchone() == (0,)
    lifecycle.close_local_ledger(part, nfs=True)
    monkeypatch.delenv('PBS_JOBID')
    assert ledger.read_ledger_location(part)['mode'] == 'NFS'
    assert ledger.ledger_path(part, write=True) == shared
    assert_adopted(shared)
    with sqlite3.connect(shared) as after:
        assert not after.execute("SELECT 1 FROM sqlite_master WHERE type='trigger' AND name LIKE 'ledger_%'").fetchone()
        after.execute("UPDATE jobs SET detail='{}'")
        assert after.execute('SELECT count(*) FROM ledger_outbox').fetchone() == (0,)


def test_dead_allocation_requires_scheduler_end_and_replays_once(reservation, monkeypatch):
    part, allocation = reservation
    original = lifecycle.open_local_ledger(part, allocation, {})
    add_accepted(part)
    next_job = '456.pbs'
    monkeypatch.setenv('PBS_JOBID', next_job)
    (ledger.PBS_SCRATCH_ROOT/f'pbs.{next_job}').mkdir()
    old_local = Path(original['local_path'])
    shutil.rmtree(old_local.parents[3])
    with pytest.raises(ledger.LedgerUnavailable, match='scheduler-end'):
        lifecycle.recover_dead_ledger(part, original)
    physical = '9'*32
    (allocation/'PILOT.json').write_text(json.dumps({'token':physical}))
    (allocation/'ALLOCATION_END.json').write_text(json.dumps(dict(token=allocation.name, physical_token=physical,
        job_id='123.pbs', job_state='F', job_name='RPE'+physical[:12])))
    lifecycle.recover_dead_ledger(part, original)
    assert ledger.read_ledger_location(part)['state'] == 'ENDED'
    assert_adopted(ledger.ledger_path(part, write=False))

    next_session = allocation.parent/('b'*32)
    next_session.mkdir()
    (next_session/'SESSION_START.json').write_text(json.dumps({'job_id':next_job}))
    active = lifecycle.open_local_ledger(part, next_session, {})
    assert active['generation'] == original['generation'] + 1
    assert_adopted(Path(active['local_path']))


def test_checkpoint_location_crash_preserves_old_base_and_journal(reservation, monkeypatch):
    part, allocation = reservation
    old = lifecycle.open_local_ledger(part, allocation, {})
    add_accepted(part)
    def fail(*args):
        raise OSError('location publication interrupted')
    with monkeypatch.context() as patch:
        patch.setattr(lifecycle, 'write_ledger_location', fail)
        with pytest.raises(OSError, match='interrupted'):
            lifecycle.close_local_ledger(part)
    assert ledger.read_ledger_location(part) == old
    archive = lifecycle._checkpoint_file(part/'distributed', old['checkpoint_sha256'])
    with closing(sqlite3.connect(archive)) as db:
        assert db.execute('SELECT count(*) FROM jobs').fetchone() == (0,)
    assert list((part/'distributed'/ledger.JOURNAL_NAME).glob('*/*.jsonl'))
    lifecycle.close_local_ledger(part)
    assert_adopted(ledger.ledger_path(part, write=False))


def test_keeper_capability_is_for_the_actual_reservation(tmp_path):
    with pytest.raises(ValueError, match='resident PBS keeper'):
        require_ledger_keeper(tmp_path, '123.pbs')
    (tmp_path/'KEEPER_CAPABILITIES.json').write_text('{"job_id":"123.pbs","local_ledger_protocol":1}')
    require_ledger_keeper(tmp_path, '123.pbs')
    with pytest.raises(ValueError, match='different ledger protocol or PBS job'):
        require_ledger_keeper(tmp_path, '456.pbs')


def test_offline_release_keeps_local_copy_but_disable_checkpoints_before_exit(reservation):
    from trottertracks.rpe_pbs_offline import OfflineSearch

    part, allocation = reservation
    old = lifecycle.open_local_ledger(part, allocation, {})
    add_accepted(part)
    search = object.__new__(OfflineSearch)
    search.independent = True
    search.profile = {'host_id':'pbs-test'}
    search.directory = part.parents[1]
    search._local_ledger_parts = {part}
    search._finish_part_ledger(part, True, {'worker_source':'a'*40})
    assert ledger.read_ledger_location(part) == old
    assert Path(old['local_path']).is_file()

    search._local_ledger_parts.add(part)
    search._finish_part_ledger(part, True, {'worker_source':'b'*40, 'local_ledger':False})
    assert ledger.read_ledger_location(part)['mode'] == 'NFS'
    assert_adopted(part/'distributed'/ledger.QUEUE_NAME)


def test_successor_cannot_take_live_reservation_or_same_job_before_session_end(reservation, monkeypatch):
    part, allocation = reservation
    location = lifecycle.open_local_ledger(part, allocation, {})
    new = allocation.parent/('b'*32)
    new.mkdir()
    shutil.copyfile(allocation/'SESSION_START.json', new/'SESSION_START.json')
    with pytest.raises(ledger.LedgerUnavailable, match='original keeper session'):
        lifecycle.open_local_ledger(part, new, {})
    monkeypatch.setenv('PBS_JOBID', '456.pbs')
    (ledger.PBS_SCRATCH_ROOT/'pbs.456.pbs').mkdir()
    (new/'SESSION_START.json').write_text('{"job_id":"456.pbs"}')
    with pytest.raises(ledger.LedgerUnavailable, match='positive scheduler-end'):
        lifecycle.open_local_ledger(part, new, {})
    assert ledger.read_ledger_location(part) == location


def test_stopping_lane_waits_until_idle_ledger_checkpoint_succeeds(reservation, monkeypatch):
    from types import SimpleNamespace
    from trottertracks import rpe_pbs_offline as offline
    from trottertracks import rpe_q3_worker

    part, allocation = reservation
    lifecycle.open_local_ledger(part, allocation, {})
    add_accepted(part)
    search = object.__new__(offline.OfflineSearch)
    search.independent = True
    search.profile = {'host_id':'pbs-test'}
    search.directory = part.parents[1]
    search.plan = {'settings':{}}
    search.process = search.claim = None
    search._local_ledger_parts = {part}
    monkeypatch.setattr(search, '_shared_stop_requested', lambda: False)
    monkeypatch.setattr(rpe_q3_worker, 'event', lambda *args, **kwargs: None)
    worker = SimpleNamespace(profile=search.profile, records={}, slots=1)
    control = {'stop':True}
    process_lock = part/'worker'/'WORKER.lock'
    process_lock.parent.mkdir(exist_ok=True)
    with process_lock.open('ab') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        assert offline._advance_lane(worker, search, control) == (True, True)
    assert ledger.read_ledger_location(part)['state'] == 'ACTIVE'
    search._ledger_finish_retry = 0
    assert offline._advance_lane(worker, search, control) == (False, False)
    assert ledger.read_ledger_location(part)['state'] == 'ENDED'
    assert_adopted(ledger.ledger_path(part, write=False))
