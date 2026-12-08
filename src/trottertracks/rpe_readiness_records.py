"""Saved live dry-check receipts of Q3 jobs.

The queue ledger keeps each job's eligibility decision. The receipt keeps the
host observations behind it (fingerprints, profiles, `readiness_seconds`).
Older RUNs save one JSON file per job under `distributed/q3-readiness/<job>/`.
New RUNs (`readiness_record_store`) keep the same JSON documents, compressed,
as rows of one SQLite store per RUN part, without a directory per job.
"""

from contextlib import closing
import json
from pathlib import Path
import sqlite3
import threading
import zlib

STORE = 'q3-readiness.sqlite3'
NAMES = ('READINESS.json', 'CONTROLLER_SCOPE.json')


class ReadinessRecords:
    def __init__(self, run_dir, *, store):
        self.directory = Path(run_dir)/'distributed'
        self.store = store
        self.lock = threading.Lock()
        self.connection = None

    def path(self, job_id, name='READINESS.json'):
        return self.directory/'q3-readiness'/job_id/name

    def _db(self):
        if self.connection is None:
            self.directory.mkdir(parents=True, exist_ok=True)
            db = sqlite3.connect(self.directory/STORE, timeout=60, check_same_thread=False)
            db.execute('PRAGMA journal_mode=WAL')
            db.execute('PRAGMA synchronous=FULL')
            db.execute('CREATE TABLE IF NOT EXISTS receipts (job_id TEXT NOT NULL, name TEXT NOT NULL, '
                       'document BLOB NOT NULL, PRIMARY KEY (job_id, name)) WITHOUT ROWID')
            db.commit()
            self.connection = db
        return self.connection

    def read(self, job_id, name='READINESS.json'):
        """The saved document, or None."""
        if name not in NAMES:
            raise ValueError('Unexpected readiness receipt name')
        if not self.store:
            path = self.path(job_id, name)
            return json.loads(path.read_bytes()) if path.is_file() else None
        with self.lock:
            if not (self.directory/STORE).is_file():
                return None
            row = self._db().execute('SELECT document FROM receipts WHERE job_id=? AND name=?',
                                     (job_id, name)).fetchone()
        return None if row is None else json.loads(zlib.decompress(row[0]))

    def write(self, job_id, value, name='READINESS.json'):
        from .rpe_q3_coordinator import atomic_json

        if name not in NAMES:
            raise ValueError('Unexpected readiness receipt name')
        if not self.store:
            path = self.path(job_id, name)
            path.parent.mkdir(parents=True, exist_ok=True)
            atomic_json(path, value)
            return
        # The same JSON text the per-job file holds.
        document = zlib.compress((json.dumps(value, indent=2, default=str) + '\n').encode(), 6)
        with self.lock:
            db = self._db()
            with db:
                db.execute('INSERT OR REPLACE INTO receipts (job_id, name, document) VALUES (?, ?, ?)',
                           (job_id, name, document))


def saved_receipts(run_dir):
    """Every saved receipt of a RUN part, in either layout: {(job_id, name): document}."""
    directory = Path(run_dir)/'distributed'
    receipts = {}
    for path in sorted((directory/'q3-readiness').glob('*/*.json')):
        if path.name in NAMES:
            receipts[path.parent.name, path.name] = json.loads(path.read_bytes())
    store = directory/STORE
    if store.is_file():
        with closing(sqlite3.connect(store.as_uri()+'?mode=ro', uri=True, timeout=60)) as db:
            for job_id, name, document in db.execute('SELECT job_id, name, document FROM receipts'):
                receipts[job_id, name] = json.loads(zlib.decompress(document))
    return receipts
