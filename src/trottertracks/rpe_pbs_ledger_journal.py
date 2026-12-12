"""Publish independent PBS SQLite changes before exposing their effects."""
from contextlib import closing, contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sqlite3
import tempfile
import threading
import time

from .rpe_pbs_ledger import JOURNAL_NAME, journal_options


JOURNAL_SCHEMA = 1
TABLE_KEYS = {
    'jobs': ('job_id',),
    'events': ('sequence',),
    'preparation_readiness': ('job_id',),
    'preparation_science_owners': ('science_id',),
    'eligibility_event_payloads': ('sha256',),
    'eligibility_ephemeral': ('job_id',),
}
OPTIONAL_TABLES = {'eligibility_ephemeral'}
IMMUTABLE_JOB_COLUMNS = {'request', 'contract'}
REAL_COLUMNS = {
    'jobs': {'enqueued_epoch', 'assigned_epoch', 'started_epoch', 'completed_epoch',
             'adopted_epoch', 'updated_epoch'},
    'events': {'epoch'},
}


class JournalPending(TimeoutError):
    """Retry the same publication once its queue changes are durable."""


def _encoded(value):
    return json.dumps(value, separators=(',', ':'), ensure_ascii=True).encode() + b'\n'


def _fsync_directory(path):
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _quote(column):
    return '"' + column.replace('"', '""') + '"'


def _value_sql(column, prefix, table):
    sql = f'{prefix}.{_quote(column)}'
    if table == 'eligibility_event_payloads' and column == 'compressed':
        return f'hex({sql})'
    if column in REAL_COLUMNS.get(table, ()):
        # SQLite JSON can round binary64 timestamps to 15 significant digits.
        return f"CASE WHEN {sql} IS NOT NULL THEN printf('%!.26g', {sql}) END"
    return sql


def _row_json(columns, prefix, table):
    items = [f"'{column}',{_value_sql(column, prefix, table)}" for column in columns]
    return f"json_object({','.join(items)})"


def _changed_columns(table, columns):
    rows = [
        f"SELECT '{column}' AS key,{_value_sql(column, 'NEW', table)} AS value "
        f"WHERE OLD.{_quote(column)} IS NOT NEW.{_quote(column)}"
        for column in columns
    ]
    return f"(SELECT json_group_object(key,value) FROM ({' UNION ALL '.join(rows)}))"


def install_outbox(db, *, checkpoint_sequence=0):
    """Install triggers before the local queue can be used by any writer."""
    db.execute("""CREATE TABLE IF NOT EXISTS ledger_journal_state (
        id INTEGER PRIMARY KEY CHECK (id=1), schema INTEGER NOT NULL,
        durable_sequence INTEGER NOT NULL, recording INTEGER NOT NULL
    )""")
    db.execute("""CREATE TABLE IF NOT EXISTS ledger_outbox (
        sequence INTEGER PRIMARY KEY AUTOINCREMENT, change TEXT NOT NULL
    )""")
    db.execute('INSERT OR IGNORE INTO ledger_journal_state VALUES (1, ?, ?, 1)',
               (JOURNAL_SCHEMA, checkpoint_sequence))
    schema, durable, recording = db.execute(
        'SELECT schema,durable_sequence,recording FROM ledger_journal_state WHERE id=1').fetchone()
    if schema != JOURNAL_SCHEMA or recording != 1 or durable < checkpoint_sequence:
        raise ValueError('Incompatible local ledger journal state')
    sequence = db.execute("SELECT seq FROM sqlite_sequence WHERE name='ledger_outbox'").fetchone()
    if sequence is None:
        db.execute("INSERT INTO sqlite_sequence(name,seq) VALUES ('ledger_outbox',?)", (durable,))
    elif sequence[0] < durable:
        db.execute("UPDATE sqlite_sequence SET seq=? WHERE name='ledger_outbox'", (durable,))
    # Frozen requests and contracts are part of the owner identity. A new
    # request uses a new reservation and its full INSERT, never an UPDATE.
    db.execute("""CREATE TRIGGER IF NOT EXISTS ledger_immutable_job_request
        BEFORE UPDATE OF request,contract ON jobs
        WHEN OLD.request IS NOT NEW.request OR OLD.contract IS NOT NEW.contract
        BEGIN SELECT RAISE(ABORT, 'PBS ledger request and contract are immutable'); END""")
    for table, keys in TABLE_KEYS.items():
        columns = [row[1] for row in db.execute(f'PRAGMA table_info({table})')]
        if not columns and table in OPTIONAL_TABLES:
            continue
        if not set(keys) <= set(columns):
            raise ValueError(f'Incompatible ledger table {table}')
        row = _row_json(columns, 'NEW', table)
        if table == 'jobs':
            columns = [column for column in columns if column not in IMMUTABLE_JOB_COLUMNS]
        update = _changed_columns(table, columns)
        old = _row_json(keys, 'OLD', table)
        for action, before, after in (('INSERT', 'NULL', row), ('UPDATE', old, update), ('DELETE', old, 'NULL')):
            trigger = f'ledger_outbox_{table}_{action.lower()}'
            db.execute(f'DROP TRIGGER IF EXISTS {trigger}')
            db.execute(f"""CREATE TRIGGER {trigger} AFTER {action} ON {table}
                WHEN (SELECT recording FROM ledger_journal_state WHERE id=1)=1
                BEGIN INSERT INTO ledger_outbox(change)
                VALUES (json_array('{table}','{action}',{before},{after})); END""")


def sequences(db):
    """Return the published and committed sequences within the caller's snapshot."""
    schema, durable = db.execute('SELECT schema,durable_sequence FROM ledger_journal_state WHERE id=1').fetchone()
    if schema != JOURNAL_SCHEMA:
        raise ValueError('Unknown PBS ledger journal schema')
    high = db.execute("SELECT seq FROM sqlite_sequence WHERE name='ledger_outbox'").fetchone()
    return durable, high[0] if high is not None else durable


def require_flushed_snapshot(db):
    """Runs inside the read transaction used to publish keeper inventory."""
    durable, high = sequences(db)
    if durable != high:
        raise JournalPending('PBS ledger publication is waiting for its journal')


def _read_batch(stream, generation, first, schema, apply=None):
    head = stream.readline()
    header = json.loads(head)
    if (header.get('schema'), header.get('generation'), header.get('first')) != (schema, generation, first):
        raise ValueError('PBS ledger journal identity differs')
    last = header.get('last')
    if type(last) is not int or last < first:
        raise ValueError('Invalid PBS ledger journal range')
    digest = hashlib.sha256(head)
    for expected in range(first, last + 1):
        line = stream.readline()
        seq, change = json.loads(line)
        if seq != expected:
            raise ValueError('PBS ledger journal sequence differs')
        digest.update(line)
        if apply is not None:
            apply(change)
    footer = json.loads(stream.readline())
    if footer != {'sha256': digest.hexdigest()} or stream.read(1):
        raise ValueError('PBS ledger journal checksum differs')
    return last


def _apply_change(db, change):
    table, action, before, after = change
    keys = TABLE_KEYS[table]
    if action in ('UPDATE', 'DELETE'):
        if set(before) != set(keys):
            raise ValueError('PBS ledger journal key differs')
        where = ' AND '.join(f'{_quote(key)} IS ?' for key in keys)
        identity = [before[key] for key in keys]
    if after is not None:
        if table == 'eligibility_event_payloads' and 'compressed' in after:
            after['compressed'] = bytes.fromhex(after['compressed'])
        for key in REAL_COLUMNS.get(table, ()):
            if after.get(key) is not None:
                after[key] = float(after[key])
    if action == 'INSERT':
        columns = ','.join(map(_quote, after))
        placeholders = ','.join('?' for _ in after)
        db.execute(f'INSERT OR REPLACE INTO {table} ({columns}) VALUES ({placeholders})', tuple(after.values()))
    elif action == 'UPDATE':
        if not after:
            return  # UPDATE touched the row but its stored values were unchanged.
        assignments = ','.join(f'{_quote(key)}=?' for key in after)
        result = db.execute(f'UPDATE {table} SET {assignments} WHERE {where}', (*after.values(), *identity))
        if result.rowcount != 1:
            raise ValueError('PBS ledger journal UPDATE has no source row')
    elif action == 'DELETE':
        result = db.execute(f'DELETE FROM {table} WHERE {where}', identity)
        if result.rowcount != 1:
            raise ValueError('PBS ledger journal DELETE has no source row')
    else:
        raise ValueError('Unknown PBS ledger journal operation')


def replay_journal(db, root, *, checkpoint_sequence=0):
    """Replay complete batches onto a local checkpoint. Restart at durable_sequence."""
    if db.in_transaction:
        raise ValueError('Replay requires an idle connection')
    if checkpoint_sequence < 0:
        raise ValueError('Negative checkpoint sequence')
    durable, high = sequences(db)
    if high != durable or durable < checkpoint_sequence:
        raise ValueError('Replay requires a verified checkpoint without a local outbox backlog')
    root = Path(root)
    if not root.is_dir():
        return durable
    generations = sorted((p for p in root.iterdir() if p.is_dir() and re.fullmatch(r'[0-9]+', p.name)),
                         key=lambda path: int(path.name))
    previous_end = 0
    for directory in generations:
        for path in sorted(directory.glob('*.jsonl')):
            if not re.fullmatch(r'[0-9]{20}\.jsonl', path.name):
                raise ValueError('Unknown PBS ledger journal filename')
            first = int(path.stem)
            if first <= previous_end:
                raise ValueError('Overlapping PBS ledger journal range')
            with path.open('rb') as stream:
                if first <= durable:
                    # Immutable batches already applied can be skipped from the header.
                    header = json.loads(stream.readline())
                    if ((header.get('schema'), header.get('generation'), header.get('first'))
                            != (JOURNAL_SCHEMA, int(directory.name), first)
                            or type(header.get('last')) is not int or not first <= header['last'] <= durable):
                        raise ValueError('Overlapping PBS ledger journal range')
                    previous_end = header['last']
                    continue
                if first != durable + 1:
                    raise ValueError('Gap in PBS ledger journal')
                db.execute('BEGIN IMMEDIATE')
                try:
                    db.execute('UPDATE ledger_journal_state SET recording=0 WHERE id=1')
                    last = _read_batch(stream, int(directory.name), first, JOURNAL_SCHEMA,
                                       lambda change: _apply_change(db, change))
                    db.execute('UPDATE ledger_journal_state SET recording=1,durable_sequence=? WHERE id=1', (last,))
                    db.execute("UPDATE sqlite_sequence SET seq=? WHERE name='ledger_outbox'", (last,))
                    db.commit()
                except BaseException:
                    db.rollback()
                    raise
                previous_end = durable = last
    return durable


class LedgerJournal:
    """One sender per local ledger, with a shared local lock for drain tools."""

    def __init__(self, database, distributed, location):
        self.database = Path(database)
        self.directory = Path(distributed) / JOURNAL_NAME / str(location['generation'])
        self.generation = location['generation']
        self.options = journal_options(location.get('journal_options', {}))
        self.interval = self.options['journal_interval_seconds']
        self.cv = threading.Condition()
        self.stopped = threading.Event()
        self.thread = None
        self.durable = self.requested = location['checkpoint_sequence']
        self.failed_since = None
        self.error = None
        self.flushing_since = None
        self.pause_reported = False
        self.report = None

    @contextmanager
    def _connect(self):
        with closing(sqlite3.connect(self.database, timeout=1, isolation_level=None)) as db:
            db.execute('PRAGMA synchronous=FULL')
            yield db

    def initialize(self, db, checkpoint_sequence):
        db.execute('BEGIN IMMEDIATE')
        try:
            install_outbox(db, checkpoint_sequence=checkpoint_sequence)
            self.durable, _ = sequences(db)
            db.commit()
        except BaseException:
            db.rollback()
            raise

    def _write_batch(self, db, spool, first, last):
        head = _encoded(dict(schema=JOURNAL_SCHEMA, generation=self.generation, first=first, last=last))
        digest = hashlib.sha256(head)
        spool.write(head)
        expected = first
        for seq, change in db.execute(
                'SELECT sequence,change FROM ledger_outbox WHERE sequence BETWEEN ? AND ? ORDER BY sequence',
                (first, last)):
            if seq != expected:
                raise ValueError('Gap in local PBS ledger outbox')
            line = b'[' + str(seq).encode() + b',' + change.encode() + b']\n'
            spool.write(line)
            digest.update(line)
            expected += 1
        if expected != last + 1:
            raise ValueError('Local PBS ledger outbox lost changes')
        spool.write(_encoded(dict(sha256=digest.hexdigest())))
        spool.seek(0)

    def _publish_batch(self, spool, destination):
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(dir=self.directory, prefix='.journal-', delete=False) as target:
                temporary = Path(target.name)
                shutil.copyfileobj(spool, target, length=1024**2)
                target.flush()
                os.fsync(target.fileno())
            os.link(temporary, destination)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

    def flush(self):
        """Send one committed prefix. NFS I/O holds no SQLite transaction."""
        with self.database.with_name('LEDGER_SENDER.lock').open('a+b') as lock, self._connect() as db:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            db.execute('BEGIN')
            durable, high = sequences(db)
            if durable == high:
                return durable
            first = durable + 1
            destination = self.directory / f'{first:020d}.jsonl'
            # Prepare locally first; even a stalled NFS must not pin the SQLite WAL.
            with tempfile.TemporaryFile(dir=self.database.parent) as spool:
                self._write_batch(db, spool, first, high)
                db.commit()
                self.directory.mkdir(parents=True, exist_ok=True)
                if not getattr(self, '_directory_synced', False):
                    _fsync_directory(self.directory.parent.parent)
                    _fsync_directory(self.directory.parent)
                    self._directory_synced = True
                try:
                    with destination.open('rb') as existing:
                        # A prior sender may have linked its batch and died before the local ACK.
                        previous_high = _read_batch(existing, self.generation, first, JOURNAL_SCHEMA)
                        if previous_high > high:
                            raise ValueError('PBS ledger journal exceeds the local committed sequence')
                        high = previous_high
                except FileNotFoundError:
                    self._publish_batch(spool, destination)
            _fsync_directory(self.directory)
            db.execute('BEGIN IMMEDIATE')
            db.execute('DELETE FROM ledger_outbox WHERE sequence BETWEEN ? AND ?', (first, high))
            db.execute('UPDATE ledger_journal_state SET durable_sequence=? WHERE id=1', (high,))
            db.commit()
            return high

    @property
    def allocations_paused(self):
        with self.cv:
            since = self.failed_since if self.failed_since is not None else self.flushing_since
            return since is not None and time.monotonic() - since >= 300

    def report_allocation_pause(self):
        if not self.allocations_paused:
            return False
        with self.cv:
            if self.pause_reported:
                return True
            self.pause_reported = True
            reason = str(self.error) if self.error is not None else 'journal flush has not completed'
        try:
            self.report(event='PBS_LEDGER_JOURNAL_ASSIGNMENTS_PAUSED', error=reason)
        except OSError:
            pass
        return True

    def start(self, report):
        self.report = report

        def run():
            delay = self.interval
            while True:
                with self.cv:
                    self.cv.wait_for(lambda: self.stopped.is_set() or
                                     (self.failed_since is None and self.requested > self.durable), timeout=delay)
                    if self.stopped.is_set():
                        return
                    self.flushing_since = time.monotonic()
                try:
                    durable = self.flush()
                except (OSError, sqlite3.OperationalError, ValueError) as error:
                    report_error = None
                    with self.cv:
                        now = time.monotonic()
                        if self.failed_since is None:
                            self.failed_since = now
                            report_error = 'PBS_LEDGER_JOURNAL_RETRY'
                        self.flushing_since = None
                        self.error = error
                        self.cv.notify_all()
                    self.report_allocation_pause()
                    if report_error:
                        try:
                            report(event=report_error, error=str(error))
                        except OSError:
                            pass
                    delay = min(30., max(self.interval, delay * 2))
                else:
                    with self.cv:
                        self.durable = durable
                        self.failed_since = self.error = self.flushing_since = None
                        self.pause_reported = False
                        self.cv.notify_all()
                    delay = self.interval
        self.thread = threading.Thread(target=run, name='pbs-ledger-journal', daemon=True)
        self.thread.start()

    def close(self):
        self.stopped.set()
        if self.thread is not None:
            with self.cv:
                self.cv.notify_all()

    def sync(self, *, timeout=None):
        """Wait for the committed prefix observed on entry, outside queue locks."""
        with self._connect() as db:
            durable, target = sequences(db)
        if target <= durable:
            return
        if self.thread is None:
            if timeout is not None and timeout <= 0:
                raise JournalPending('PBS ledger journal is not yet durable')
            try:
                while self.durable < target:
                    self.durable = self.flush()
            except (OSError, sqlite3.OperationalError) as error:
                raise JournalPending(str(error)) from error
            return
        deadline = time.monotonic() + timeout if timeout is not None else None
        with self.cv:
            if target > max(self.durable, self.requested):
                # All callers wait for the same monotonic prefix. Keep a newer
                # request pending if the sender already took its snapshot.
                self.requested = target
                self.cv.notify_all()
            while self.durable < target:
                if self.stopped.is_set():
                    raise JournalPending('PBS ledger publication interrupted')
                remaining = deadline - time.monotonic() if deadline is not None else None
                if remaining is not None and remaining <= 0:
                    raise JournalPending('PBS ledger journal is not yet durable')
                self.cv.wait(remaining)
