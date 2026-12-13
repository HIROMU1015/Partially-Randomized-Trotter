"""Portable, derived continuation records for the same RUN and fixed PLAN."""

from contextlib import closing
import json
import logging
from pathlib import Path
import sqlite3
from threading import Lock, Thread
import time
import zlib

from .rpe_q3_store import digest


VERSION = 1
BATCH_SIZE = 256
FLUSH_SECONDS = 5.
BUSY_TIMEOUT_MS = 50
# Bound random reads on shared storage before the ordinary sequential replay.
LOOKUPS_PER_METHOD = 256


class SelectorCheckpoint:
    """Index persisted exact answers by offset, and save the selector frontier.

    The answer stream and its canonical acceptance checks keep their existing
    contract. A missing locator, interrupted write or stale identity is a miss.
    """

    def __init__(self, directory, *, context, ledger_fence):
        self.path = Path(directory).resolve() / 'SELECTOR_CONTINUATION.sqlite3'
        self.context = dict(version=VERSION, **context)
        self.key = bytes.fromhex(digest(self.context))
        self.ledger_fence = ledger_fence
        self.lock = Lock()
        self.read_lock = Lock()
        self.reader = None
        self.lookups = {}
        self.next_read = 0.
        self.refs = {}
        self.frontiers = {}
        self.writing = False
        self.next_write = time.monotonic() + FLUSH_SECONDS
        self.write_warning = False

    def remember(self, reference, identity):
        key = reference['method'], reference['job']
        with self.lock:
            if len(self.refs) < 4 * BATCH_SIZE or key in self.refs:
                self.refs[key] = (reference, tuple(identity))

    def record_frontier(self, method, summary):
        # Freeze only selector metadata. Answers remain in the existing
        # compressed replay stream and are never included in a frontier.
        try:
            fence = self.ledger_fence()
        except (OSError, sqlite3.Error):
            return
        if fence is None:
            return
        with self.lock:
            self.frontiers[method] = fence, summary
        self.flush()

    def flush(self):
        now = time.monotonic()
        with self.lock:
            if (self.writing or not (self.refs or self.frontiers)
                    or len(self.refs) < BATCH_SIZE and now < self.next_write):
                return
            refs, frontiers = self.refs, self.frontiers
            self.refs, self.frontiers = {}, {}
            self.writing = True
            self.next_write = now + FLUSH_SECONDS
        # No drain-time join. A successor may miss the most recent batch,
        # while every committed entry still requires the current owner.
        try:
            Thread(target=self._publish, args=(refs, frontiers), name='rpe-selector-checkpoint',
                   daemon=True).start()
        except RuntimeError:
            with self.lock:
                self.writing = False

    def _publish(self, refs, frontiers):
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with closing(sqlite3.connect(self.path, timeout=.25)) as db, db:
                db.execute('CREATE TABLE IF NOT EXISTS answer (context BLOB, method TEXT, job TEXT, '
                           'identity BLOB, offset INTEGER, checksum BLOB, '
                           'PRIMARY KEY (context, method, job)) WITHOUT ROWID')
                db.execute('CREATE TABLE IF NOT EXISTS frontier (context BLOB, method TEXT, fence TEXT, '
                           'value BLOB, PRIMARY KEY (context, method)) WITHOUT ROWID')
                db.executemany('INSERT OR REPLACE INTO answer VALUES (?, ?, ?, ?, ?, ?)', (
                    (self.key, method, job, bytes.fromhex(digest(identity)), ref['offset'], bytes.fromhex(ref['sha256']))
                    for (method, job), (ref, identity) in refs.items()))
                db.executemany('INSERT OR REPLACE INTO frontier VALUES (?, ?, ?, ?)', (
                    (self.key, method, json.dumps(fence, separators=(',', ':')),
                     zlib.compress(json.dumps([digest(value), value], separators=(',', ':'),
                                              allow_nan=False).encode(), level=1))
                    for method, (fence, value) in frontiers.items()))
        except (OSError, sqlite3.Error, TypeError, ValueError) as exc:
            if not self.write_warning:
                self.write_warning = True
                logging.getLogger(__name__).warning('Could not publish selector continuation %s: %s', self.path, exc)
        finally:
            with self.lock:
                self.writing = False

    def reference(self, method, job, identity, *, replay_context, replay_version):
        with self.read_lock:
            count = self.lookups.get(method, 0)
            if count >= LOOKUPS_PER_METHOD:
                return None
            self.lookups[method] = count + 1
            now = time.monotonic()
            if self.reader is None and now < self.next_read:
                return None
            try:
                if self.reader is None:
                    self.reader = sqlite3.connect(self.path.as_uri() + '?mode=ro', uri=True,
                                                  timeout=BUSY_TIMEOUT_MS / 1000,
                                                  check_same_thread=False)
                result = self.reader.execute(
                    'SELECT offset, checksum FROM answer WHERE context=? AND method=? AND job=? AND identity=?',
                    (self.key, method, job, bytes.fromhex(digest(identity)))).fetchone()
                if result is not None and isinstance(result[1], bytes) and len(result[1]) == 32:
                    return dict(method=method, job=job, offset=result[0], sha256=result[1].hex(),
                                context=replay_context, version=replay_version)
            except (OSError, sqlite3.Error, ValueError, TypeError):
                self._close_reader()
                self.next_read = now + FLUSH_SECONDS
        return None

    def _close_reader(self):
        if self.reader is not None:
            try:
                self.reader.close()
            except sqlite3.Error:
                pass
            self.reader = None

    def close(self):
        with self.read_lock:
            self._close_reader()

    def frontier(self, method):
        """Return a point only if the same durable ledger snapshot still holds.

        An answer locator can survive unrelated or later ledger events because
        its current acceptance identity is checked separately. A full point
        view is not authoritative across such a delta.
        """
        try:
            with closing(sqlite3.connect(self.path.as_uri() + '?mode=ro', uri=True,
                                         timeout=BUSY_TIMEOUT_MS / 1000)) as db:
                row = db.execute('SELECT fence, value FROM frontier WHERE context=? AND method=?',
                                 (self.key, method)).fetchone()
            if row is None:
                return None
            fence = json.loads(row[0])
            if self.ledger_fence() != fence:
                return None
            checksum, value = json.loads(zlib.decompress(row[1]))
            if (isinstance(value, dict) and isinstance(value.get('points'), list)
                    and isinstance(value.get('scope_counts'), dict) and digest(value) == checksum):
                return value
        except (OSError, sqlite3.Error, ValueError, TypeError, zlib.error):
            return None


def ledger_fence(store):
    """Bind progress to an indexed event, across local-journal and NFS copies."""
    with store.bounded_busy_timeout(BUSY_TIMEOUT_MS), store._connection(snapshot=True) as db:
        latest = db.execute('SELECT sequence, job_id, event, epoch, detail '
                            'FROM events ORDER BY sequence DESC LIMIT 1').fetchone()
    return [latest[0], digest(list(latest))] if latest is not None else [0, None]
