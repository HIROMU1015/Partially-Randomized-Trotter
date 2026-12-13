"""Synthetic ledger mutations, publication boundaries and crash recovery."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import errno
import json
from pathlib import Path
import sqlite3
import sys
import threading
import time

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'src'), str(ROOT/'scripts')]

from trottertracks.rpe_pbs_ledger_journal import (JournalPending, LedgerJournal, install_outbox, replay_journal,
                                                require_flushed_snapshot, sequences)
from trottertracks.rpe_q3_store import JobStore, digest


@pytest.fixture
def queues(tmp_path):
    local = tmp_path/'local.sqlite3'
    restored = tmp_path/'restore.sqlite3'
    location = dict(generation=1, checkpoint_sequence=0, journal_options=dict(journal_interval_seconds=.02))
    store = JobStore(local)
    JobStore(restored)
    sender = LedgerJournal(local, tmp_path/'shared', location)
    with closing(sqlite3.connect(local, isolation_level=None)) as db:
        db.execute('CREATE TABLE eligibility_ephemeral(job_id TEXT PRIMARY KEY,value TEXT NOT NULL)')
        sender.initialize(db, 0)
    with closing(sqlite3.connect(restored, isolation_level=None)) as db:
        db.execute('CREATE TABLE eligibility_ephemeral(job_id TEXT PRIMARY KEY,value TEXT NOT NULL)')
        db.execute('BEGIN')
        install_outbox(db)
        db.commit()
    yield store, sender, restored, location
    sender.close()


def put_job(db, job='j', request='{"x":"large request"}'):
    db.execute('''INSERT INTO jobs(job_id,method,request,request_sha256,contract,state,enqueued_epoch,updated_epoch)
                  VALUES(?, 'PR_DF', ?, ?, '{"fixed":1}', 'QUEUED',1,1)''', (job, request, digest(request)))


def test_replay_preserves_replaced_nulls_blob_owners_and_single_adoption(queues):
    store, journal, restored, _ = queues
    with store._connection(write=True) as db:
        put_job(db)
        db.execute("INSERT INTO preparation_readiness VALUES ('j','old')")
        db.execute("INSERT OR REPLACE INTO preparation_readiness VALUES ('j',NULL)")
        db.execute("INSERT INTO preparation_science_owners VALUES ('science','j')")
        db.execute("INSERT INTO eligibility_event_payloads VALUES ('hash',X'00FF12')")
        db.execute("INSERT INTO eligibility_ephemeral VALUES ('j','preserve')")
        db.execute("UPDATE jobs SET host_id='local',attempt_id='a',state='RUNNING' WHERE job_id='j'")
        db.execute("UPDATE jobs SET started_epoch=? WHERE job_id='j'", (1797065442.1234567,))
        db.execute("UPDATE jobs SET started_epoch=started_epoch WHERE job_id='j'")
    with pytest.raises(RuntimeError):
        with store._connection(write=True) as db:
            db.execute("DELETE FROM preparation_science_owners")
            raise RuntimeError('before commit')
    row = store.row('j')
    store.complete_hashed('local', 'j', 'a', row['request_sha256'], 'receipt')
    assert store.adopt('j')
    assert not store.adopt('j')
    with store._connection() as db:
        updates = [json.loads(change)[3] for (change,) in db.execute('SELECT change FROM ledger_outbox')
                   if json.loads(change)[:2] == ['jobs', 'UPDATE']]
        assert updates[0] == dict(host_id='local', attempt_id='a', state='RUNNING')
        assert updates[2] == {}
        assert all('request' not in update and 'contract' not in update for update in updates)
        saved_times = db.execute('SELECT started_epoch,completed_epoch,adopted_epoch FROM jobs').fetchone()
        saved_event_times = [r[0] for r in db.execute('SELECT epoch FROM events ORDER BY sequence')]
        with pytest.raises(JournalPending):
            require_flushed_snapshot(db)
    journal.sync()
    with closing(sqlite3.connect(restored, isolation_level=None)) as db:
        first = replay_journal(db, journal.directory.parent)
        assert first > 0
        assert replay_journal(db, journal.directory.parent) == first
        assert db.execute("SELECT state,completion_sha256,adopted_epoch IS NOT NULL,contract FROM jobs").fetchone() == (
            'ACCEPTED', 'receipt', 1, '{"fixed":1}')
        assert db.execute("SELECT count(*) FROM events WHERE event='ADOPT'").fetchone() == (1,)
        assert db.execute('SELECT started_epoch,completed_epoch,adopted_epoch FROM jobs').fetchone() == tuple(saved_times)
        assert [row[0] for row in db.execute('SELECT epoch FROM events ORDER BY sequence')] == saved_event_times
        assert db.execute('SELECT * FROM preparation_readiness').fetchall() == [('j', None)]
        assert db.execute('SELECT * FROM preparation_science_owners').fetchall() == [('science', 'j')]
        assert db.execute('SELECT * FROM eligibility_event_payloads').fetchall() == [('hash', b'\x00\xff\x12')]
        assert db.execute('SELECT * FROM eligibility_ephemeral').fetchall() == [('j', 'preserve')]
        require_flushed_snapshot(db)


def test_failure_before_publish_and_restart_after_link_keeps_committed_prefix(queues, monkeypatch):
    store, journal, restored, location = queues
    with store._connection(write=True) as db:
        put_job(db)
    with monkeypatch.context() as mock:
        def unavailable(*args):
            raise OSError(errno.ESTALE, 'injected NFS failure before link')
        mock.setattr(journal, '_publish_batch', unavailable)
        with pytest.raises(JournalPending, match='before link'):
            journal.sync()
    with store._connection() as db:
        assert sequences(db) == (0, 1)
    with closing(sqlite3.connect(restored, isolation_level=None)) as db:
        assert replay_journal(db, journal.directory.parent) == 0

    from trottertracks import rpe_pbs_ledger_journal as module

    with monkeypatch.context() as mock:
        real_fsync = module._fsync_directory
        def fail_after_link(path):
            if path == journal.directory:
                raise OSError(errno.EIO, 'injected failure after link')
            real_fsync(path)
        mock.setattr(module, '_fsync_directory', fail_after_link)
        with pytest.raises(JournalPending, match='after link'):
            journal.sync()
    original, = journal.directory.glob('*.jsonl')
    identity = original.stat().st_ino
    with store._connection(write=True) as db:
        db.execute("UPDATE jobs SET detail='{\"new\":2}' WHERE job_id='j'")
    restarted = LedgerJournal(store.path, journal.directory.parent.parent, location)
    restarted.sync()
    assert original.stat().st_ino == identity
    assert len(list(journal.directory.glob('*.jsonl'))) == 2
    with closing(sqlite3.connect(restored, isolation_level=None)) as db:
        assert replay_journal(db, journal.directory.parent) == 2
        assert db.execute('SELECT detail FROM jobs').fetchone() == ('{"new":2}',)
        assert db.execute('SELECT count(*) FROM ledger_outbox').fetchone() == (0,)


def test_bad_footer_rolls_back_entire_batch(queues):
    store, journal, restored, _ = queues
    with store._connection(write=True) as db:
        put_job(db)
        db.execute("INSERT INTO preparation_readiness VALUES ('k','row')")
    journal.sync()
    batch, = journal.directory.glob('*.jsonl')
    with batch.open('ab') as output:
        output.write(b'injected trailing bytes')
    with closing(sqlite3.connect(restored, isolation_level=None)) as db:
        with pytest.raises(ValueError, match='checksum'):
            replay_journal(db, journal.directory.parent)
        assert sequences(db) == (0, 0)
        assert db.execute('SELECT count(*) FROM jobs').fetchone() == (0,)
        assert db.execute('SELECT count(*) FROM preparation_readiness').fetchone() == (0,)


def test_sender_retries_then_only_pauses_new_assignments(queues, monkeypatch):
    store, journal, _, _ = queues
    with store._connection(write=True) as db:
        put_job(db)
    events = []
    original = journal._publish_batch

    def unavailable(*args):
        raise OSError('shared filesystem unavailable')

    monkeypatch.setattr(journal, '_publish_batch', unavailable)
    journal.start(lambda **row: events.append(row['event']))
    with pytest.raises(JournalPending):
        journal.sync(timeout=.12)
    assert 'PBS_LEDGER_JOURNAL_RETRY' in events
    with journal.cv:
        journal.failed_since = time.monotonic() - 301
    assert journal.report_allocation_pause()
    assert journal.report_allocation_pause()
    assert events.count('PBS_LEDGER_JOURNAL_ASSIGNMENTS_PAUSED') == 1
    # Local work and receipt bookkeeping continue while publication is held.
    with store._connection(write=True) as db:
        db.execute("UPDATE jobs SET state='CANCELLED' WHERE job_id='j'")
    monkeypatch.setattr(journal, '_publish_batch', original)
    journal.sync(timeout=2)
    assert not journal.allocations_paused
    assert store.row('j')['state'] == 'CANCELLED'


@pytest.mark.parametrize('newer_commit', [False, True])
def test_sync_wakes_sender_and_waiters_share_its_prefix(queues, monkeypatch, newer_commit):
    store, journal, _, _ = queues
    journal.interval = 30
    first_flushing = threading.Event()
    allow_publish = threading.Event()
    original = journal._publish_batch
    published = []

    def held_publish(spool, destination):
        if not published:
            first_flushing.set()
            assert allow_publish.wait(3)
        original(spool, destination)
        published.append(destination)

    monkeypatch.setattr(journal, '_publish_batch', held_publish)
    with store._connection(write=True) as db:
        put_job(db)
    journal.start(lambda **row: None)
    try:
        with pytest.raises(JournalPending):
            journal.sync(timeout=0)
        assert first_flushing.wait(2)
        if newer_commit:
            with store._connection(write=True) as db:
                put_job(db, job='j2')
            with pytest.raises(JournalPending):
                journal.sync(timeout=0)
        with ThreadPoolExecutor(max_workers=4) as pool:
            waiters = [pool.submit(journal.sync, timeout=3) for _ in range(4)]
            allow_publish.set()
            for waiter in waiters:
                waiter.result()
        assert len(published) == (2 if newer_commit else 1)
        with store._connection() as db:
            assert sequences(db) == ((2, 2) if newer_commit else (1, 1))
    finally:
        allow_publish.set()
        journal.close()
        journal.thread.join(3)


def test_partition_preparation_commits_before_any_publication_and_retries_same_owner(queues):
    store, journal, restored, _ = queues
    request = {'request_id':'partition-prep'}
    contract = {'fixed':1}
    origin = dict(request_sha256=digest(request), contract=contract,
                  host_id='local', attempt_id='a', completion_sha256='receipt')
    method = 'PREPARATION:compile'
    for _ in range(2):
        assert store.import_partition_preparation(request['request_id'], method, request, contract, origin, resume=True)
    assert not store.import_partition_preparation(request['request_id'], method, request, contract,
                                                  dict(origin, completion_sha256='different'))
    journal.sync()
    with closing(sqlite3.connect(restored, isolation_level=None)) as db:
        replay_journal(db, journal.directory.parent)
        assert db.execute('SELECT state,completion_sha256 FROM jobs').fetchall() == [('ACCEPTED','receipt')]
        assert db.execute("SELECT count(*) FROM events WHERE event='REUSE_PARTITION_PREPARATION'").fetchone() == (1,)


@pytest.mark.parametrize('synced', [False, True])
def test_hard_exit_before_publication_then_loss_of_local_database(queues, synced):
    import subprocess

    store, journal, restored, _ = queues
    script = """
import os
from trottertracks.rpe_q3_store import JobStore
from trottertracks.rpe_pbs_ledger_journal import LedgerJournal
import sys
db, shared, synced = sys.argv[1:]
store = JobStore(db)
with store._connection(write=True) as connection:
    connection.execute("INSERT INTO jobs(job_id,method,request,request_sha256,contract,state,host_id,attempt_id,enqueued_epoch,updated_epoch) VALUES ('j','PR_DF','{}','request','{}','RUNNING','local','a',1,1)")
store.complete_hashed('local', 'j', 'a', 'request', 'result')
store.adopt('j')
if synced == 'True':
    LedgerJournal(db, shared, dict(generation=1, checkpoint_sequence=0)).sync()
os._exit(19)
"""
    process = subprocess.run([sys.executable, '-B', '-c', script, str(store.path),
                              str(journal.directory.parent.parent), str(synced)],
                             cwd=ROOT, capture_output=True)
    assert process.returncode == 19, process.stderr.decode()
    assert store.row('j')['adopted_epoch'] is not None
    for suffix in ('', '-wal', '-shm'):
        store.path.with_name(store.path.name + suffix).unlink(missing_ok=True)
    with closing(sqlite3.connect(restored, isolation_level=None)) as db:
        replay_journal(db, journal.directory.parent)
        if synced:
            assert db.execute('SELECT state,completion_sha256,adopted_epoch IS NOT NULL FROM jobs').fetchall() == [
                ('ACCEPTED','result',1)]
            assert db.execute("SELECT count(*) FROM events WHERE event='ADOPT'").fetchone() == (1,)
        else:
            assert db.execute('SELECT count(*) FROM jobs').fetchone() == (0,)


def test_request_and_contract_can_only_be_written_by_insert(queues):
    store, journal, restored, _ = queues
    with store._connection(write=True) as db:
        put_job(db)
    with pytest.raises(sqlite3.IntegrityError, match='request and contract are immutable'):
        with store._connection(write=True) as db:
            db.execute("UPDATE jobs SET request='{}' WHERE job_id='j'")
    with pytest.raises(sqlite3.IntegrityError, match='request and contract are immutable'):
        with store._connection(write=True) as db:
            db.execute("UPDATE jobs SET contract='{}' WHERE job_id='j'")
    journal.sync()
    with closing(sqlite3.connect(restored, isolation_level=None)) as db:
        assert replay_journal(db, journal.directory.parent) == 1
        assert db.execute('SELECT request,contract FROM jobs').fetchone() == ('{"x":"large request"}', '{"fixed":1}')
