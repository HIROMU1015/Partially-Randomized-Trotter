#!/usr/bin/env python3
"""Measure stage 4 journal durability using synthetic rows and the pinned PBS venv."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import json
import math
from pathlib import Path
import sqlite3
import sys
import tempfile
import threading
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from trottertracks.rpe_pbs_ledger import JOURNAL_OPTIONS
from trottertracks.rpe_pbs_ledger_journal import LedgerJournal, install_outbox, replay_journal, sequences
from trottertracks.rpe_q3_store import JobStore, digest


def milliseconds(values):
    values = sorted(values)
    return dict(samples=len(values), p95_ms=values[math.ceil(.95 * len(values)) - 1] * 1000,
                max_ms=values[-1] * 1000)


class MeasuredJournal(LedgerJournal):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.flush_times = []

    def flush(self):
        started = time.perf_counter()
        durable = super().flush()
        if durable > self.durable:
            self.flush_times.append(time.perf_counter() - started)
        return durable


def measure(local, shared, jobs, workers):
    store = JobStore(local/'queue.sqlite3', reuse_connections=True)
    journal = MeasuredJournal(store.path, shared, dict(generation=1, checkpoint_sequence=0))
    with store._connection() as db:
        journal.initialize(db, 0)
    store.ledger_journal = journal
    progress = []
    journal.start(lambda **row: progress.append(row))
    stopped = threading.Event()
    depths = []

    def sample_outbox():
        with closing(sqlite3.connect(store.path, timeout=1)) as db:
            while not stopped.wait(.1):
                db.execute('BEGIN')
                try:
                    durable, high = sequences(db)
                    depths.append((time.monotonic(), high - durable))
                finally:
                    db.rollback()

    def run(job):
        attempt = f'attempt-{job}'
        request = json.dumps(dict(request_id=job, fixture='a'*6144))
        sha = digest(request)
        with store._connection(write=True) as db:
            db.execute("""INSERT INTO jobs(job_id,method,request,request_sha256,contract,state,
                          host_id,attempt_id,enqueued_epoch,updated_epoch,eligibility)
                          VALUES (?, 'PR_DF', ?, ?, '{}', 'RUNNING', 'local', ?, ?, ?, ?)""",
                       (job, request, sha, attempt, time.time(), time.time(), json.dumps({'fixture':'x'*2638})))
        store.complete_hashed('local', job, attempt, sha, 'synthetic-result')
        start = time.perf_counter()
        store.sync_ledger()
        accepted_wait = time.perf_counter() - start
        if not store.adopt(job):
            raise RuntimeError('Synthetic row was adopted twice')
        start = time.perf_counter()
        store.sync_ledger()
        return accepted_wait, time.perf_counter() - start

    try:
        with ThreadPoolExecutor(max_workers=1) as observer:
            sample = observer.submit(sample_outbox)
            try:
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    waits = list(pool.map(run, (f'job-{index}' for index in range(jobs))))
            finally:
                stopped.set()
                sample.result()
        with store._connection() as db:
            durable, high = sequences(db)
        if durable != high:
            raise RuntimeError('Outbox still has undelivered changes after publication')
    finally:
        store.close_connections()
        journal.thread.join()

    batch_sizes = [path.stat().st_size for path in journal.directory.glob('*.jsonl')]
    restored = JobStore(local/'replayed.sqlite3')
    with closing(sqlite3.connect(restored.path, isolation_level=None)) as db:
        db.execute('BEGIN')
        install_outbox(db)
        db.commit()
        started = time.perf_counter()
        replayed = replay_journal(db, journal.directory.parent)
        seconds = time.perf_counter() - started
        if (replayed != high or db.execute(
                "SELECT count(*) FROM jobs WHERE state='ACCEPTED' AND adopted_epoch IS NOT NULL").fetchone()[0] != jobs
                or db.execute("SELECT count(*) FROM events WHERE event='ADOPT'").fetchone()[0] != jobs):
            raise RuntimeError('Journal replay changed receipt or adoption counts')

    first_pending = None
    backlog_seconds = 0
    for now, depth in depths + [(time.monotonic(), 0)]:
        if depth:
            if first_pending is None:
                first_pending = now
        elif first_pending is not None:
            backlog_seconds = max(backlog_seconds, now - first_pending)
            first_pending = None
    accepted, adopted = zip(*waits)
    return dict(jobs=jobs, workers=workers, interval_seconds=JOURNAL_OPTIONS['journal_interval_seconds'],
                sqlite=sqlite3.sqlite_version, python=sys.executable,
                journal=dict(batches=len(batch_sizes), bytes=sum(batch_sizes), max_batch_bytes=max(batch_sizes)),
                replay=dict(changes=replayed, seconds=seconds, changes_per_second=replayed / seconds),
                publication_wait=dict(acceptance=milliseconds(accepted), adoption=milliseconds(adopted)),
                journal_flush=milliseconds(journal.flush_times),
                outbox=dict(samples=len(depths), max_rows=max((depth for _, depth in depths), default=0),
                            longest_observed_nonempty_seconds=backlog_seconds, final_rows=high - durable),
                journal_events=progress)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--expected-python', type=Path, required=True)
    parser.add_argument('--expected-sqlite', default='3.26.0')
    parser.add_argument('--local-parent', type=Path, required=True)
    parser.add_argument('--shared-parent', type=Path, required=True)
    parser.add_argument('--jobs', type=int, required=True)
    parser.add_argument('--workers', type=int, required=True)
    args = parser.parse_args()
    if (Path(sys.executable).absolute() != args.expected_python.absolute()
            or Path(sys.prefix).absolute() != args.expected_python.absolute().parent.parent
            or sqlite3.sqlite_version != args.expected_sqlite):
        parser.error(f'Use the pinned PBS venv (present: {sys.executable}, SQLite {sqlite3.sqlite_version})')
    if args.jobs < 1 or not 1 <= args.workers <= args.jobs:
        parser.error('Use positive jobs and a worker count between one and jobs')
    if args.local_parent.stat().st_dev == args.shared_parent.stat().st_dev:
        parser.error('Select separate compute-local and shared staging filesystems')
    with (tempfile.TemporaryDirectory(prefix='rpe-ledger-measure-', dir=args.local_parent) as local,
          tempfile.TemporaryDirectory(prefix='rpe-ledger-measure-', dir=args.shared_parent) as shared):
        print(json.dumps(measure(Path(local), Path(shared), args.jobs, args.workers), sort_keys=True))


if __name__ == '__main__':
    main()
