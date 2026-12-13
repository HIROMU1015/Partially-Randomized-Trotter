"""Synthetic upgrade, WAL concurrency and exact legacy queue read semantics."""
from pathlib import Path
import sys
import threading

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from trottertracks import rpe_q3_store as store


def insert(db, job, state='ACCEPTED', detail='{}', method='X', request='{}', epoch=1):
    db.execute("""INSERT OR REPLACE INTO jobs(job_id,method,request,request_sha256,contract,state,
        host_id,attempt_id,enqueued_epoch,updated_epoch,detail,eligibility)
        VALUES(?,?,?,'fixed','{}',?,'old','a',?,1,?,'{"fixed":true}')""",
        (job, method, request, state, epoch, detail))


def finish_copy(s):
    s.start_job_summary()
    s._summary_thread.join(5)
    assert not s._summary_thread.is_alive()


def compare(old, new, lost=('lost',)):
    assert old.technical_q3_candidates() == new.technical_q3_candidates()
    assert old.metric_rows() == new.metric_rows()
    def progress(s):
        hosts, rows = s.metric_snapshot(lost)
        return hosts, [r for r in rows if not r['is_preparation'] and
                       (r['state'] == 'UNKNOWN' or r['job_id'] in lost)]
    assert progress(old) == progress(new)


@pytest.mark.parametrize('split', [False, True])
def test_summary_matches_legacy_and_keeps_up_with_old_writers(tmp_path, split):
    path = tmp_path/'legacy.db'
    with store.JobStore(path)._connection(write=True) as db:
        if split:
            db.execute('CREATE TABLE eligibility_ephemeral(job_id TEXT PRIMARY KEY,value TEXT)')
            db.execute("""INSERT INTO eligibility_ephemeral VALUES ('b','{"dynamic":1}')""")
        insert(db, 'b', 'UNKNOWN')
        insert(db, 'a', detail='{"outcome_status":"UNKNOWN"}')
        insert(db, 'prior', 'UNKNOWN', '{"prior_partition_reuse":true}')
        insert(db, 'prep', 'UNKNOWN', method='preparation:x',
               request='{"route":{"kind":"preparation"},"preparation":{}}')
        insert(db, 'lost', request='{"route":{"kind":"preparation"}}')
        insert(db, 'unowned', 'QUEUED')
        db.execute("UPDATE jobs SET host_id=NULL WHERE job_id='unowned'")
    old = store.JobStore(path)
    s = store.JobStore(path, reuse_connections=True)
    finish_copy(s)
    assert s._summary_ready
    compare(old, s)
    a, b = s.technical_q3_candidates()
    assert [a['job_id'], b['job_id']] == ['a','b']
    assert b['eligibility'].get('dynamic') == (1 if split else None)
    assert s.metric_rows()[2]['is_preparation'] is None
    with old._connection(write=True) as db:
        db.execute("""UPDATE jobs SET detail='{"outcome_status":"PASS"}' WHERE job_id='a'""")
        db.execute("UPDATE jobs SET host_id=NULL,attempt_id=NULL,state='QUEUED',enqueued_epoch=3 WHERE job_id='b'")
        db.execute("DELETE FROM jobs WHERE job_id='prep'")
        insert(db, 'lost', 'UNKNOWN', epoch=2)
    compare(old, s)
    for state in ['RUNNING','UNKNOWN','ACCEPTED']:
        with old._connection(write=True) as db:
            db.execute("""UPDATE jobs SET state=?,host_id='new',attempt_id='retry',started_epoch=0,
                adopted_epoch=?,detail='{}' WHERE job_id='b'""", (state, 0 if state=='ACCEPTED' else None))
        compare(old, s)
    with s._connection() as db:
        queries = []
        db.set_trace_callback(queries.append)
    s.technical_q3_candidates()
    s.metric_snapshot(['lost'])
    with s._connection() as db:
        db.set_trace_callback(None)
        plans = [row[3] for sql in queries if 'SELECT' in sql for row in db.execute('EXPLAIN QUERY PLAN '+sql)]
        assert any('technical_v1' in p for p in plans)
        assert any('unknown_v1' in p for p in plans)
        assert not any(p in ('SCAN jobs','SCAN job_summary_v1') for p in plans)
    s.close_connections()


def test_incomplete_copy_is_invisible_and_resumes_after_old_writer(tmp_path, monkeypatch):
    old = store.JobStore(tmp_path/'old')
    with old._connection(write=True) as db:
        for job in 'abcd':
            insert(db, job, 'UNKNOWN')
    s = store.JobStore(old.path)
    with s._connection() as db:
        db.execute('BEGIN')
        store._create_job_summary(db)
        db.commit()
        assert not store._summary_batch(db, 2)
    compare(old, s)
    # A writer commits between the batch's read and its first write. The
    # stale WAL snapshot must be retried, never counted twice.
    hit = threading.Event()
    connect = store._open_queue_connection
    def race(path, **kw):
        db = connect(path, **kw)
        def update(sql):
            if not hit.is_set() and 'INSERT INTO job_summary_v1' in sql:
                hit.set()
                with old._connection(write=True) as other:
                    other.execute("DELETE FROM jobs WHERE job_id='d'")
                    other.execute("UPDATE jobs SET state='ACCEPTED' WHERE job_id='a'")
                    other.execute("UPDATE jobs SET enqueued_epoch=0 WHERE job_id='c'")
                    insert(other, 'new', 'UNKNOWN', epoch=0)
        if kw['busy'] is not None:
            db.set_trace_callback(update)
        return db
    monkeypatch.setattr(store, '_open_queue_connection', race)
    finish_copy(s)
    assert hit.is_set() and s._summary_ready
    compare(old, s)
    s.close_connections()
    reopened = store.JobStore(old.path, reuse_connections=True)
    monkeypatch.setattr(store, '_summary_batch', lambda *args: pytest.fail('copied twice'))
    reopened.start_job_summary()
    assert reopened._summary_ready and reopened._summary_thread is None
    compare(old, reopened)
    reopened.close_connections()


def test_full_or_unavailable_summary_falls_back(tmp_path, monkeypatch, capsys):
    old = store.JobStore(tmp_path/'old')
    with old._connection(write=True) as db:
        insert(db, 'lost', 'UNKNOWN')
    connect = store._open_queue_connection
    def limited(*args, **kw):
        db = connect(*args, **kw)
        db.execute('PRAGMA max_page_count=%d' % db.execute('PRAGMA page_count').fetchone()[0])
        return db
    s = store.JobStore(old.path)
    with monkeypatch.context() as patch:
        patch.setattr(store, '_open_queue_connection', limited)
        finish_copy(s)
    assert not s._summary_ready and 'deferred' in capsys.readouterr().err
    compare(old, s)
    s.close_connections()
    finish_copy(s)
    assert s._summary_ready
    with s._connection(write=True) as db:
        db.execute('DROP INDEX unknown_v1')
    assert s.metric_snapshot([]) == old.metric_snapshot([])
    assert not s._summary_ready
    compare(old, s)


def test_local_journal_replay_maintains_summary_without_publishing_it(tmp_path):
    from trottertracks.rpe_pbs_ledger_journal import LedgerJournal, install_outbox, replay_journal

    old = store.JobStore(tmp_path/'source')
    target = store.JobStore(tmp_path/'copy')
    journal = LedgerJournal(old.path, tmp_path/'shared', dict(generation=1, checkpoint_sequence=0))
    try:
        for s in (old, target):
            with s._connection(write=True) as db:
                install_outbox(db)
            finish_copy(s)
            assert s._summary_ready
        with old._connection(write=True) as db:
            insert(db, 'lost', 'UNKNOWN')
            db.execute("UPDATE jobs SET host_id='h',state='ACCEPTED',adopted_epoch=1")
            db.execute("""UPDATE jobs SET detail='{"outcome_status":"UNKNOWN"}'""")
            assert db.execute('SELECT count(*) FROM ledger_outbox').fetchone()[0] == 3
        journal.sync()
        with target._connection() as db:
            assert replay_journal(db, journal.directory.parent) == 3
        compare(store.JobStore(old.path), target)
    finally:
        journal.close()
        old.close_connections()
        target.close_connections()


@pytest.mark.parametrize('missing', ['TRIGGER summary_change_v1', 'TRIGGER host_update_v1',
                                     'TABLE host_totals_v1'])
def test_resume_rebuilds_incomplete_summary(tmp_path, missing):
    old = store.JobStore(tmp_path/'old')
    with old._connection(write=True) as db:
        insert(db, 'lost')
    finish_copy(old)
    old.close_connections()
    with old._connection(write=True) as db:
        db.execute('DROP ' + missing)
        if missing.startswith('TRIGGER'):
            db.execute("UPDATE jobs SET state='UNKNOWN'")
    resumed = store.JobStore(old.path, reuse_connections=True)
    assert not resumed._summary_ready
    old_reader = store.JobStore(old.path)
    with old_reader._connection(write=True) as db:
        insert(db, 'during-repair', 'UNKNOWN')
    compare(old_reader, resumed)
    finish_copy(resumed)
    assert resumed._summary_ready
    compare(old_reader, resumed)
    resumed.close_connections()


def test_summary_respects_small_page_margin_and_propagates_required_full(tmp_path, monkeypatch):
    s = store.JobStore(tmp_path/'small')
    connect = store._open_queue_connection
    def limited(*args, **kw):
        db = connect(*args, **kw)
        db.execute('PRAGMA max_page_count=%d' % (db.execute('PRAGMA page_count').fetchone()[0]+100))
        return db
    with monkeypatch.context() as patch:
        patch.setattr(store, '_open_queue_connection', limited)
        finish_copy(s)
    assert not s._summary_ready
    with s._connection() as db:
        assert not db.execute("SELECT 1 FROM sqlite_master WHERE name='summary_add_v1'").fetchone()
    with pytest.raises(store.sqlite3.OperationalError) as error:
        with s._connection(write=True) as db:
            db.execute('PRAGMA max_page_count=%d' % db.execute('PRAGMA page_count').fetchone()[0])
            insert(db, 'x'*65536)
    assert error.value.sqlite_errorcode == store.sqlite3.SQLITE_FULL
