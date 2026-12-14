"""Controller-local durable Q3 reservations and host attempts.

SQLite transactions protect a scientific job against simultaneous claims and
reserve its budget before any worker can receive it.  A lost connection never
expires an assignment; recovery must reconcile the same host and attempt.
This stores execution state, not evidence of user permission.
"""
from contextlib import closing, contextmanager, nullcontext
from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path
import sqlite3
import sys
import threading
import time
import uuid
import zlib
from .rpe_q3_timing import stamp
from .rpe_pbs_ledger import QUEUE_NAME, resolve_ledger
from .rpe_q3_coordinator import rpc_acquire, rpc_remaining
from . import rpe_local_audit_pilot as AuditPilot


# Each branch implies one existing partial index. Keep a single read
# snapshot and the original sequence order even for duplicate proofs.
_RETIRED_ATTEMPT_SQL = """
    WITH candidates AS (
        SELECT sequence,event,detail FROM events WHERE job_id=?1 AND event='Q3_TECHNICAL_REQUEUED'
        UNION ALL
        SELECT sequence,event,detail FROM events WHERE job_id=?1 AND event='REDISPATCH_AFTER_DRY_CHECK'
        UNION ALL
        SELECT sequence,event,detail FROM events WHERE job_id=?1 AND event='PBS_READY_BUFFER_REQUEUED'
        UNION ALL
        SELECT sequence,event,detail FROM events WHERE job_id=?1 AND event='LOCAL_AUDIT_PILOT_REQUEUED'
        UNION ALL
        SELECT sequence,event,detail FROM events WHERE job_id=?1 AND event='PREPARATION_RELEASE_REQUEUED'
            AND json_extract(detail,'$.reason') IN ('PBS_LIVE_MEMORY_PRESSURE',
                'PBS_RESULTLESS_RELEASE','PBS_UNVERIFIABLE_PREPARATION',?2)
    )
    SELECT event,json_extract(detail,'$.reason') FROM candidates
    WHERE coalesce(json_extract(detail,'$.original.host_id'),json_extract(detail,'$.host_id'))=?3
      AND coalesce(json_extract(detail,'$.original.attempt_id'),json_extract(detail,'$.attempt_id'))=?4
      AND coalesce(json_extract(detail,'$.original.request_sha256'),json_extract(detail,'$.request_sha256'),
                   json_extract(detail,'$.detail.pbs_admission_exit.request_sha256'))=?5
    ORDER BY sequence LIMIT 1
"""


class QueueStoreProfile:
    """Per-caller time and file bytes read by queue transactions.

    A live H4 controller read its multi-GB QUEUE.sqlite3 at 100+ MB/s, mostly
    overflow pages of old rows, and that I/O delayed every claim and adoption.
    Each ``_connection`` adds its elapsed time and its thread's ``rchar``
    delta (Linux ``/proc/thread-self/io``) to the first caller outside this
    module. The controller monitor drains a bounded summary periodically.
    """

    def __init__(self):
        self._guard = threading.Lock()
        self._sites = {}
        self._short_claim_times = []
        self._thread = threading.local()
        self._labels = {}
        self._started = time.monotonic()

    @staticmethod
    def thread_rchar():
        try:
            fd = os.open('/proc/thread-self/io', os.O_RDONLY)
        except OSError:
            return None
        try:
            data = os.read(fd, 512)
        except OSError:
            return None
        finally:
            os.close(fd)
        for line in data.split(b'\n'):
            if line.startswith(b'rchar:'):
                return int(line[6:])
        return None

    def site(self, frame):
        inner = None
        while frame is not None and (frame.f_code.co_filename == __file__
                                     or frame.f_code.co_name in ('__enter__', '__exit__', 'helper')):
            if frame.f_code.co_filename == __file__ and frame.f_code.co_name not in (
                    '_connection', '__enter__', '__exit__'):
                inner = frame.f_code.co_name
            frame = frame.f_back
        key = (inner, None if frame is None else frame.f_code, None if frame is None else frame.f_lineno)
        label = self._labels.get(key)
        if label is None:
            outer = '?' if frame is None else '%s:%s:%d' % (
                os.path.basename(frame.f_code.co_filename), frame.f_code.co_name, frame.f_lineno)
            label = self._labels[key] = outer if inner is None else inner+'<-'+outer
        return label

    def thread_totals(self):
        """Cumulative on this RPC thread only, independent of monitor drains."""
        return getattr(self._thread, 'totals', (0, 0.))

    def record(self, site, seconds, read_bytes, write):
        count, elapsed = self.thread_totals()
        self._thread.totals = count + 1, elapsed + seconds
        with self._guard:
            stats = self._sites.get(site)
            if stats is None:
                stats = self._sites[site] = [0, 0., 0., 0, write]
            stats[0] += 1
            stats[1] += seconds
            stats[2] = max(stats[2], seconds)
            stats[3] += read_bytes or 0

    def record_short_claim(self, seconds):
        with self._guard:
            self._short_claim_times.append(seconds)

    def drain(self, *, limit=15):
        now = time.monotonic()
        with self._guard:
            sites, self._sites = self._sites, {}
            claims, self._short_claim_times = self._short_claim_times, []
            started, self._started = self._started, now
        if not sites and not claims:
            return None
        rows = sorted(sites.items(), key=lambda item: -(item[1][3] + item[1][1]*1e6))
        claims.sort()
        claim_window = dict(samples=len(claims), p95_seconds=claims[math.ceil(.95*len(claims))-1],
                            max_seconds=claims[-1]) if claims else None
        return dict(window_seconds=round(now-started, 3),
                    transactions=sum(v[0] for v in sites.values()),
                    seconds=round(sum(v[1] for v in sites.values()), 3),
                    read_bytes=sum(v[3] for v in sites.values()),
                    sites=[dict(site=site, transactions=v[0], seconds=round(v[1], 3), max_seconds=round(v[2], 3),
                                read_bytes=v[3], write=v[4]) for site, v in rows[:limit]],
                    other_sites=len(rows[limit:]), **({'short_claim': claim_window} if claims else {}))


QUEUE_STORE_PROFILE = None if os.environ.get('RPE_QUEUE_STORE_PROFILE') == '0' else QueueStoreProfile()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), default=str)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


RESUME_READINESS_REASONS = frozenset(('NO_REQUEST_SPECIFIC_HOST_EVIDENCE',
    'HOST_ELIGIBILITY_CHANGED_REQUEST_SHA256','Q3_NO_ACCEPTING_PROBE_HOST'))

# The result watcher must distinguish a possible retry from a settled
# failure without decoding every successful preparation REQUEST.
_PREPARATION_RETRY_CANDIDATE = """host_id='local' AND adopted_epoch IS NULL
    AND method IN ('PREPARATION:signal','PREPARATION:compile','PREPARATION:audit')
    AND (state='ACCEPTED' AND json_extract(detail,'$.preparation_retry_reason') IS NOT NULL
        OR state='UNKNOWN' AND json_extract(detail,'$.resource_released')=1
           AND json_extract(detail,'$.pbs_attempt_exit.session_ended')=1
           AND json_extract(detail,'$.pbs_attempt_exit.operator_stop')=0
           AND json_extract(detail,'$.preparation_retry_hold') IS NULL)"""


def resume_readiness_pending(decision):
    """A missing current proof is not a scientific or permanently failed candidate."""
    return (isinstance(decision,dict) and decision.get('eligible_host_ids') == []
            and isinstance(decision.get('reasons'),list) and len(decision['reasons']) == 1
            and isinstance(decision['reasons'][0],str)
            and decision['reasons'][0] in RESUME_READINESS_REASONS
            and not decision.get('controller_scope'))


_TRANSITIONS = {
    'ASSIGNED': {'STARTING', 'RUNNING', 'UNKNOWN', 'COMPLETED_PENDING_TRANSFER'},
    'STARTING': {'RUNNING', 'UNKNOWN', 'COMPLETED_PENDING_TRANSFER'},
    'RUNNING': {'UNKNOWN', 'COMPLETED_PENDING_TRANSFER'},
    'UNKNOWN': {'COMPLETED_PENDING_TRANSFER'},
    'COMPLETED_PENDING_TRANSFER': set(),
    'ACCEPTED': set(),
}

_ACTIVE_STATES = ('QUEUED', 'ASSIGNED', 'STARTING', 'RUNNING', 'UNKNOWN', 'COMPLETED_PENDING_TRANSFER')
_OWNED_FIELDS = ('job_id', 'host_id', 'attempt_id', 'request_sha256', 'state', 'method', 'detail', 'assigned_epoch')
_OWNED_ROWS_SQL = (
    "SELECT " + ",".join(_OWNED_FIELDS) + " FROM jobs "
    "WHERE host_id IS NOT NULL AND state IN "
    "('ASSIGNED','STARTING','RUNNING','UNKNOWN','COMPLETED_PENDING_TRANSFER')"
)
_OWNER_RESERVATION_FIELDS = ('pbs_launch_resources', 'pbs_allocation_token',
                             'storage_reservation_bytes', 'preparation_workload')


class QueueConnectionBusy(sqlite3.OperationalError):
    """Exhausted the contention budget before starting a queue operation."""


_CONNECTION_TIMEOUT_SECONDS = 30
# A durable write without a caller's own bound waits for the lock. On the
# shared-filesystem queue, a writer can lose SQLite's busy handler to other
# writers for longer than one connection timeout (live H2 stopped its whole
# controller on one such BEGIN). A failed BEGIN IMMEDIATE holds no lock and
# changes nothing, so retry it within this total wait.
_WRITE_BEGIN_SECONDS = 600
# Idle handles a PBS controller keeps after concurrent use. Opening a handle
# loads the schema on the shared filesystem, which takes seconds on busy PBS
# nodes; live H2 profiles showed over 10 controller threads in the queue at
# once. The cap only bounds idle file handles, not concurrent transactions.
_IDLE_CONNECTIONS = 16


def _begin_immediate(db, *, patient):
    deadline = time.monotonic() + _WRITE_BEGIN_SECONDS if patient else None
    remote = rpc_remaining() is not None
    while True:
        rpc_remaining()
        try:
            db.execute('BEGIN IMMEDIATE')
            return
        except sqlite3.OperationalError as error:
            code = getattr(error, 'sqlite_errorcode', 0) or 0
            if (db.in_transaction or code & 255 not in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED)
                    or not remote and (deadline is None or time.monotonic() >= deadline)):
                raise
        time.sleep(.05)


def _open_queue_connection(path, *, reuse, busy):
    # SQLite may return BUSY without running its busy handler when loading
    # the schema for PRAGMA synchronous. Retry only handle setup, before any
    # caller SQL or transaction, and share one deadline across attempts.
    deadline = time.monotonic() + _CONNECTION_TIMEOUT_SECONDS
    delay = .01
    timeout = _CONNECTION_TIMEOUT_SECONDS if busy is None else busy / 1000
    while True:
        db = None
        try:
            db = sqlite3.connect(path, timeout=timeout, isolation_level=None, check_same_thread=not reuse)
            db.execute('PRAGMA synchronous=FULL')
            if busy is None and timeout != _CONNECTION_TIMEOUT_SECONDS:
                db.execute('PRAGMA busy_timeout='+str(int(_CONNECTION_TIMEOUT_SECONDS*1000)))
            db.row_factory = sqlite3.Row
            return db
        except BaseException as error:
            if db is not None:
                db.close()
            code = getattr(error, 'sqlite_errorcode', 0) or 0
            if (busy is not None or not isinstance(error, sqlite3.OperationalError)
                    or code & 255 not in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED, sqlite3.SQLITE_PROTOCOL)):
                raise
            remaining = deadline - time.monotonic()
            if remaining <= delay:
                exhausted = QueueConnectionBusy(str(error))
                exhausted.sqlite_errorcode = code
                raise exhausted from error
            time.sleep(delay)
            timeout = max(0., deadline - time.monotonic())
            delay = min(delay * 2, .25)


def proven_prelaunch_exit(row):
    """Existing exact non-scientific rejection receipt, never an ownership waiver."""
    if not row or row.get('state') != 'UNKNOWN' or not row.get('attempt_id'):
        return False
    detail = row.get('detail') or {}
    proof = detail.get('prelaunch_rejection') or {}
    is_dry = (proof.get('kind') == 'FAILED_DRY_CHECK_BEFORE_EXECUTION'
              and detail.get('reason') == 'ValueError: Existing adapter dry-check failed')
    is_supervisor = (proof.get('kind') == 'SUPERVISOR_FAILED_BEFORE_EXECUTION'
                     and proof.get('reason') == detail.get('reason')
                     and proof.get('scientific_execution_started') is False
                     and proof.get('returncode') == 2)
    return bool(row.get('host_id') and detail.get('automatic_retry') is False
                and detail.get('resource_released') is True and (is_dry or is_supervisor)
                and (proof.get('job_id'), proof.get('attempt_id'), proof.get('request_sha256'))
                    == (row['job_id'], row['attempt_id'], row['request_sha256'])
                and type(proof.get('returncode')) is int and proof['returncode'] > 0
                and proof.get('signal') is None
                and all(row.get(key) is None for key in ('completion_sha256','completed_epoch','adopted_epoch')))


class _QueueChangeJournal:
    """Jobs whose rows this process changed after a revision was taken.

    Every write to a row's owner fields emits an event in the same SQLite
    transaction (see JobStore.owned_rows). The event marks its job as changing
    before the commit. When the transaction commits or rolls back, the job
    gets a new revision. Other processes' writes are not recorded.
    """

    # Bounds the committed entries; an older revision is then always changed.
    _LIMIT = 8192

    def __init__(self):
        self.lock = threading.Lock()
        self.revision = 0
        self.floor = 0
        self.changed = {}
        self.changing = {}
        self.open = {}

    def begin(self, db):
        with self.lock:
            self.open[id(db)] = []

    def mark(self, db, job_id):
        with self.lock:
            jobs = self.open.get(id(db))
            if jobs is None:
                # A transaction outside JobStore._connection cannot be tracked.
                self.floor = math.inf
                return
            jobs.append(job_id)
            self.changing[job_id] = self.changing.get(job_id, 0) + 1

    def end(self, db):
        # Call after the commit or rollback and before the handle is reused.
        with self.lock:
            jobs = self.open.pop(id(db), None)
            if not jobs:
                return
            self.revision += 1
            for job_id in jobs:
                remaining = self.changing[job_id] - 1
                if remaining:
                    self.changing[job_id] = remaining
                else:
                    del self.changing[job_id]
                self.changed[job_id] = self.revision
            if len(self.changed) > self._LIMIT:
                self.changed.clear()
                self.floor = max(self.floor, self.revision)

    def current(self):
        with self.lock:
            return self.revision

    def unchanged_since(self, job_id, revision):
        with self.lock:
            return (revision >= self.floor and job_id not in self.changing
                    and self.changed.get(job_id, 0) <= revision)


_CHANGE_JOURNALS = {}
_CHANGE_JOURNALS_LOCK = threading.Lock()


def _queue_change_journal(path):
    # Shared by every JobStore of one queue file in this process.
    with _CHANGE_JOURNALS_LOCK:
        return _CHANGE_JOURNALS.setdefault(os.path.realpath(path), _QueueChangeJournal())


# Keep the original predicates (including SQL NULL and JSON boolean semantics)
# common to legacy reads, the one-time copy and all subsequent writers.
_METRIC_FIELDS = 'job_id,method,host_id,attempt_id,state,started_epoch,adopted_epoch'
_PREPARATION = """CASE WHEN json_extract(request,'$.route.kind')='preparation'
                       THEN json_type(request,'$.preparation')='object' ELSE 0 END"""
_TECHNICAL = """method NOT LIKE 'PREPARATION:%'
    AND json_extract(detail,'$.prior_partition_reuse') IS NOT 1
    AND (state='UNKNOWN' OR state='ACCEPTED' AND json_extract(detail,'$.outcome_status')='UNKNOWN')"""
_METRIC_ORDER = 'ORDER BY enqueued_epoch,job_id'


_SUMMARY_SCHEMA = {
    'table': ('job_summary_v1', 'host_totals_v1', 'summary_cursor_v1'),
    'view': ('summary_source_v1',),
    'index': ('technical_v1', 'unknown_v1'),
    'trigger': ('summary_add_v1', 'summary_move_v1', 'summary_remove_v1', 'summary_change_v1',
                'host_insert_v1', 'host_update_v1', 'host_delete_v1'),
}


def _summary_schema(db):
    objects = {(kind, name.lower()) for kind, name in db.execute(
        "SELECT type,name FROM sqlite_master WHERE name LIKE '%_v1'")}
    required = {(kind, name) for kind, names in _SUMMARY_SCHEMA.items() for name in names}
    if not objects.intersection(required):
        return 'absent'
    return 'complete' if required <= objects else 'incomplete'


def _drop_summary_triggers(db):
    # Broken auxiliary tables must not break writes to jobs.
    for name in _SUMMARY_SCHEMA['trigger']:
        db.execute(f'DROP TRIGGER IF EXISTS {name}')


def _create_job_summary(db):
    # Additive only. In particular, jobs.* and the LOCAL outbox/replay column
    # lists must not acquire derived fields. Old controllers fire these same
    # triggers. Publish the schema, triggers and initial cursor atomically.
    db.execute("""CREATE TABLE job_summary_v1(
        job_id TEXT UNIQUE, method TEXT, host_id TEXT, attempt_id TEXT, state TEXT,
        started_epoch REAL, adopted_epoch REAL, enqueued_epoch REAL, is_preparation INTEGER,
        technical INTEGER, PRIMARY KEY(enqueued_epoch,job_id)) WITHOUT ROWID""")
    db.execute('CREATE INDEX technical_v1 ON job_summary_v1(job_id) WHERE technical=1')
    db.execute("CREATE INDEX unknown_v1 ON job_summary_v1(enqueued_epoch,job_id) WHERE state='UNKNOWN'")
    db.execute("""CREATE TABLE host_totals_v1(host_id TEXT PRIMARY KEY, assigned INTEGER,
        launched INTEGER, completed INTEGER, adopted INTEGER) WITHOUT ROWID""")
    db.execute("""CREATE TABLE summary_cursor_v1(epoch REAL, job TEXT, ready INTEGER)""")
    db.execute('INSERT INTO summary_cursor_v1 VALUES(NULL,NULL,0)')
    db.execute(f"""CREATE VIEW summary_source_v1 AS SELECT {_METRIC_FIELDS},enqueued_epoch,
        ({_PREPARATION}) AS is_preparation, ({_TECHNICAL}) AS technical FROM jobs""")
    add = """INSERT INTO host_totals_v1
        SELECT NEW.host_id,1,NEW.started_epoch IS NOT NULL,NEW.state='ACCEPTED',NEW.adopted_epoch IS NOT NULL
        WHERE NEW.host_id IS NOT NULL
        ON CONFLICT(host_id) DO UPDATE SET assigned=assigned+1,launched=launched+excluded.launched,
            completed=completed+excluded.completed,adopted=adopted+excluded.adopted;"""
    remove = """UPDATE host_totals_v1 SET assigned=assigned-1,launched=launched-(OLD.started_epoch IS NOT NULL),
        completed=completed-(OLD.state='ACCEPTED'),adopted=adopted-(OLD.adopted_epoch IS NOT NULL)
        WHERE host_id=OLD.host_id;"""
    changed = """WHEN OLD.host_id IS NOT NEW.host_id
        OR (OLD.started_epoch IS NULL) != (NEW.started_epoch IS NULL)
        OR (OLD.state='ACCEPTED') != (NEW.state='ACCEPTED')
        OR (OLD.adopted_epoch IS NULL) != (NEW.adopted_epoch IS NULL)"""
    for event, change in [('INSERT', add), ('DELETE', remove), ('UPDATE', remove + add)]:
        db.execute(f"""CREATE TRIGGER host_{event}_v1 AFTER {event} ON job_summary_v1
            {changed if event == 'UPDATE' else ''} BEGIN {change} END""")
    # Explicit DELETE also handles INSERT OR REPLACE (journal replay), where
    # SQLite need not fire a DELETE trigger on the replaced jobs row.
    for action, event, key in (
        ('add', 'INSERT', 'NEW'),
        ('move', 'UPDATE OF job_id,enqueued_epoch,request', 'OLD'),
        ('remove', 'DELETE', 'OLD'),
    ):
        insert = '' if action == 'remove' else """
            INSERT INTO job_summary_v1 SELECT * FROM summary_source_v1 WHERE job_id=NEW.job_id;"""
        db.execute(f"""CREATE TRIGGER summary_{action}_v1 AFTER {event} ON jobs BEGIN
            DELETE FROM job_summary_v1 WHERE job_id={key}.job_id;
            {insert} END""")
    # Ordinary state transitions neither read request nor rewrite the job_id
    # index. Untouched rows beyond the cursor will be read at their new state.
    fields = 'method,host_id,attempt_id,state,started_epoch,adopted_epoch'
    db.execute(f"""CREATE TRIGGER summary_change_v1 AFTER UPDATE OF {fields},detail ON jobs BEGIN
        UPDATE job_summary_v1 SET ({fields},technical)=(
            SELECT {fields},technical FROM summary_source_v1 WHERE job_id=NEW.job_id)
            WHERE enqueued_epoch=NEW.enqueued_epoch AND job_id=NEW.job_id;
        END""")


def _summary_batch(db, limit):
    # Deferred WAL transaction. Do the large JSON reads before acquiring
    # the writer slot. A concurrent commit invalidates the snapshot on
    # upgrade, so no obsolete row (including a deletion) can be published.
    db.execute('BEGIN')
    cursor = db.execute('SELECT epoch,job,ready FROM summary_cursor_v1').fetchone()
    if cursor is None:
        raise sqlite3.DatabaseError('missing queue summary cursor')
    epoch, job, ready = cursor
    if ready:
        db.commit()
        return True
    where = '' if job is None else 'WHERE (enqueued_epoch,job_id)>(?,?)'
    rows = db.execute(f'SELECT * FROM summary_source_v1 {where} {_METRIC_ORDER} LIMIT ?',
                      (limit,) if job is None else (epoch,job,limit)).fetchall()
    if rows:
        # New and rescheduled rows may already contribute to totals.
        db.executemany('INSERT INTO job_summary_v1 VALUES (?,?,?,?,?,?,?,?,?,?) '
                       'ON CONFLICT(job_id) DO NOTHING', rows)
        epoch, job = rows[-1]['enqueued_epoch'], rows[-1]['job_id']
    ready = len(rows) < limit
    db.execute('UPDATE summary_cursor_v1 SET epoch=?,job=?,ready=?', (epoch, job, ready))
    db.commit()
    return ready


def _check_summary_space(path, db):
    # Long readers can pin WAL pages. Reserve headroom for ordinary
    # transactions and checkpointing even if the copy has to be deferred.
    space = os.statvfs(path)
    # A pinned WAL reached ~900 MiB at 200k jobs. Allow an extra
    # GiB for that initial copy in addition to the ordinary reserve.
    minimum = 128 * 1024**2
    if space.f_bavail * space.f_frsize < 1024**3 + minimum:
        raise OSError('low free space during queue summary backfill')
    pages = db.execute('PRAGMA max_page_count').fetchone()[0] - db.execute('PRAGMA page_count').fetchone()[0]
    if pages * db.execute('PRAGMA page_size').fetchone()[0] < minimum:
        raise OSError('low free space during queue summary backfill')


def _summary_diagnostic(error):
    try:
        print(f'Queue summary v1 deferred, using jobs: {error}', file=sys.stderr)
    except (OSError, ValueError):
        pass


# A literal equality lets SQLite use each existing partial index. Combining
# the event names with IN scanned the entire PBS event history on SQLite 3.26.
_PREPARATION_RETRIES = (
    ('PREPARATION_RELEASE_REQUEUED', 'preparation_release_retry'),
    (AuditPilot.REQUEUE, 'local_audit_redispatch'),
)
_Q3_RETRIES = (('Q3_TECHNICAL_REQUEUED', 'q3_technical_redispatch'),)


class JobStore:
    """One local database per controller run; safe across threads/processes.

    ``allowed_jobs`` in claim is the controller's ordered queue.  Omitting it
    selects reserve order.  Host prefix hints are accepted but never reorder
    this queue: candidate priority belongs to the existing optimizer.
    """

    def __init__(self, path, *, reuse_connections=False, retry_location=False, pbs_resume=False):
        original = Path(path)
        self.distributed_directory = original.parent
        self.path, location = original, None
        if original.name == QUEUE_NAME and original.parent.name == 'distributed':
            self.path, location = resolve_ledger(original.parent.parent, write=True, retry=retry_location)
        self.ledger_journal = None
        if location is not None and location['mode'] == 'LOCAL':
            from .rpe_pbs_ledger_journal import LedgerJournal
            self.ledger_journal = LedgerJournal(self.path, self.distributed_directory, location)
        self._journal = _queue_change_journal(self.path)
        self._connection_pid = os.getpid() if reuse_connections else None
        self._idle_dbs = []
        self._idle_lock = threading.Lock()
        self._short_lock = threading.RLock()
        self._short_idle = []
        self.short_operation_condition = None
        self._busy_timeout = threading.local()
        self.split_eligibility=False
        self._read_jobs='jobs'
        self._summary_ready = False
        self._summary_thread = None
        self._owned_lock=threading.Lock()
        self._owned_snapshot=None
        self._adopted_scaled_lock=threading.Lock()
        self._adopted_scaled={}
        self._allocation_owner_inputs={}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connection() as db:
            db.execute('PRAGMA journal_mode=WAL')
            db.executescript('''
                CREATE TABLE IF NOT EXISTS jobs (
                    job_id TEXT PRIMARY KEY,
                    method TEXT NOT NULL,
                    request TEXT NOT NULL,
                    request_sha256 TEXT NOT NULL,
                    contract TEXT NOT NULL,
                    state TEXT NOT NULL,
                    host_id TEXT,
                    attempt_id TEXT,
                    enqueued_epoch REAL NOT NULL,
                    assigned_epoch REAL,
                    started_epoch REAL,
                    completed_epoch REAL,
                    adopted_epoch REAL,
                    updated_epoch REAL NOT NULL,
                    detail TEXT NOT NULL DEFAULT '{}',
                    completion_sha256 TEXT,
                    eligibility TEXT NOT NULL DEFAULT 'null'
                );
                CREATE INDEX IF NOT EXISTS method_state ON jobs(method, state);
                CREATE INDEX IF NOT EXISTS jobs_enqueue_order ON jobs(enqueued_epoch, job_id);
                CREATE INDEX IF NOT EXISTS jobs_state_enqueue ON jobs(state, enqueued_epoch, job_id);
                CREATE INDEX IF NOT EXISTS host_state_queue ON jobs(host_id, state, enqueued_epoch, job_id);
                CREATE INDEX IF NOT EXISTS host_completion ON jobs(host_id, completed_epoch);
                CREATE INDEX IF NOT EXISTS host_adoption ON jobs(host_id, adopted_epoch);
                CREATE INDEX IF NOT EXISTS preparation_attempt_successor ON jobs (
                    json_extract(request,'$.preparation.supersedes_preparation.job_id'),
                    json_extract(request,'$.preparation.supersedes_preparation.attempt_id')
                ) WHERE method LIKE 'PREPARATION:%';
                CREATE TABLE IF NOT EXISTS events (
                    sequence INTEGER PRIMARY KEY,
                    job_id TEXT NOT NULL,
                    event TEXT NOT NULL,
                    epoch REAL NOT NULL,
                    detail TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS result_reuse_events ON events(job_id) WHERE event='RESULT_REUSE';
                CREATE TABLE IF NOT EXISTS eligibility_event_payloads (
                    sha256 TEXT PRIMARY KEY,
                    compressed BLOB NOT NULL
                );
                CREATE INDEX IF NOT EXISTS preparation_compat_reissue ON events(job_id) WHERE event='PREPARATION_COMPAT_REISSUED';
                CREATE INDEX IF NOT EXISTS pbs_buffer_redispatch ON events(job_id) WHERE event='PBS_READY_BUFFER_REQUEUED';
                CREATE INDEX IF NOT EXISTS prelaunch_redispatch
                    ON events(job_id) WHERE event='REDISPATCH_AFTER_DRY_CHECK';
                CREATE TABLE IF NOT EXISTS preparation_readiness (
                    job_id TEXT PRIMARY KEY,
                    record TEXT
                );
                CREATE TABLE IF NOT EXISTS preparation_science_owners (
                    science_id TEXT PRIMARY KEY,
                    job_id TEXT NOT NULL
                ) WITHOUT ROWID;
            ''')
            # Optional accelerator. A contended old ledger still has the
            # same query semantics and can build it on the next open.
            optional_indexes = {}
            # Only the owner controller upgrades an existing PBS ledger.
            # In particular, settlement and inventory may open it too.
            if pbs_resume or (original.parent.name != 'distributed' and not os.environ.get('PBS_JOBID')):
                for event, index in _PREPARATION_RETRIES + _Q3_RETRIES:
                    optional_indexes[index] = (f"CREATE INDEX IF NOT EXISTS {index} "
                                               f"ON events(job_id) WHERE event='{event}'")
            if pbs_resume:
                # Build on the controller's actual ledger, not a shared copy
                # during handoff. Both reads skip the large JSON overflow pages.
                optional_indexes['Accepted resume'] = """CREATE INDEX IF NOT EXISTS accepted_resume ON jobs(
                    state,enqueued_epoch,job_id,method,attempt_id,host_id,completion_sha256,adopted_epoch
                ) WHERE state='ACCEPTED'"""
            for label, statement in optional_indexes.items():
                try:
                    db.execute(statement)
                except sqlite3.OperationalError as exc:
                    # A page limit may prevent an extra index while the old
                    # ledger remains usable. Never suppress a required write.
                    code = getattr(exc, 'sqlite_errorcode', 0) & 255
                    if label == 'Accepted resume' and code not in (
                            sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED, sqlite3.SQLITE_FULL):
                        raise
                    try:
                        print(f'{label} index deferred: {exc}', file=sys.stderr)
                    except (OSError, ValueError):
                        pass  # A closed diagnostic stream must not block resume.
            if 'eligibility' not in {r['name'] for r in db.execute('PRAGMA table_info(jobs)')}:
                db.execute("ALTER TABLE jobs ADD COLUMN eligibility TEXT NOT NULL DEFAULT 'null'")
            if db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='eligibility_ephemeral'").fetchone():
                self.split_eligibility=True
            if self.split_eligibility:
                db.execute("""CREATE VIEW IF NOT EXISTS jobs_with_eligibility AS SELECT jobs.*,eligibility_ephemeral.value AS eligibility_ephemeral
                    FROM jobs LEFT JOIN eligibility_ephemeral USING(job_id)""")
                self._read_jobs='jobs_with_eligibility AS jobs'
            if self.ledger_journal is not None:
                self.ledger_journal.initialize(db, location['checkpoint_sequence'])
            # Reuse a completed copy on the first query after resume. Do not
            # race the background thread and accidentally start a full scan.
            if reuse_connections:
                try:
                    schema = _summary_schema(db)
                    if schema == 'complete':
                        self._summary_ready = bool(db.execute('SELECT 1 FROM summary_cursor_v1 WHERE ready=1').fetchone())
                    elif schema == 'incomplete':
                        _summary_diagnostic('incomplete schema')
                        db.execute('BEGIN IMMEDIATE')
                        if _summary_schema(db) == 'incomplete':
                            _drop_summary_triggers(db)
                            # Older readers check only the cursor. Never let
                            # them resume from the stale high-water mark.
                            db.execute('DROP TABLE IF EXISTS summary_cursor_v1')
                        db.commit()
                except sqlite3.Error as exc:
                    db.rollback()
                    _summary_diagnostic(exc)

    def start_job_summary(self):
        """Only the live PBS controller starts maintenance, never a handoff copy."""
        if self._summary_ready or self._summary_thread is not None:
            return
        try:
            self._summary_stop = threading.Event()
            self._summary_thread = threading.Thread(target=self._fill_job_summary, daemon=True,
                                                    name='queue-summary')
            self._summary_thread.start()
        except (OSError, RuntimeError) as exc:
            self._summary_thread = None
            _summary_diagnostic(exc)

    def _fill_job_summary(self):
        try:
            with closing(_open_queue_connection(self.path, reuse=False, busy=250)) as db:
                db.set_progress_handler(self._summary_stop.is_set, 2000)
                initialized = False
                limit = 512
                until_space_check = 0
                while not self._summary_stop.is_set():
                    if until_space_check <= 0:
                        _check_summary_space(self.path, db)
                        until_space_check = 8192
                    try:
                        if not initialized:
                            db.execute('BEGIN IMMEDIATE')
                            schema = _summary_schema(db)
                            if schema == 'incomplete':
                                # The cursor cannot certify writes made while
                                # a trigger was absent. Rebuild from jobs.
                                _drop_summary_triggers(db)
                                db.execute('DROP VIEW IF EXISTS summary_source_v1')
                                for name in _SUMMARY_SCHEMA['table']:
                                    db.execute(f'DROP TABLE IF EXISTS {name}')
                            if schema != 'complete':
                                _create_job_summary(db)
                            db.commit()
                            initialized = True
                        if _summary_batch(db, limit):
                            self._summary_ready = True
                            return
                        until_space_check -= limit
                        limit = min(limit * 2, 512)
                    except sqlite3.OperationalError as exc:
                        db.rollback()
                        if getattr(exc, 'sqlite_errorcode', 0) & 255 not in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED):
                            raise
                        limit = max(1, limit // 2)
                        self._summary_stop.wait(.05)
        except (sqlite3.Error, OSError) as exc:
            if not self._summary_stop.is_set():
                _summary_diagnostic(exc)

    def sync_ledger(self, *, timeout=None):
        if self.ledger_journal is not None:
            remaining = rpc_remaining()
            if remaining is not None:
                timeout = remaining if timeout is None else min(timeout, remaining)
            self.ledger_journal.sync(timeout=timeout)

    def close_connections(self):
        if self._summary_thread is not None:
            self._summary_stop.set()
            self._summary_thread.join()
            self._summary_thread = None
        if self.ledger_journal is not None:
            self.ledger_journal.close()
        with self._idle_lock:
            self._connection_pid = None
            idle = self._idle_dbs + self._short_idle
            self._idle_dbs.clear()
            self._short_idle.clear()
        for db in idle:
            db.close()

    @contextmanager
    def bounded_busy_timeout(self, milliseconds):
        # Scoped to this thread's advisory claim phase, never ordinary
        # receipt/ownership persistence in another RPC.
        old = getattr(self._busy_timeout, 'milliseconds', None)
        self._busy_timeout.milliseconds = milliseconds
        try:
            yield
        finally:
            self._busy_timeout.milliseconds = old

    @contextmanager
    def _connection(self, *, write=False, snapshot=False, claim_timings=None, short=False, writes_later=False):
        profile = QUEUE_STORE_PROFILE
        if profile is None:
            with self._profiled_connection(write=write, snapshot=snapshot, claim_timings=claim_timings, short=short,
                                           writes_later=writes_later) as db:
                yield db
            return
        site = profile.site(sys._getframe(1))
        began, before = time.monotonic(), profile.thread_rchar()
        try:
            with self._profiled_connection(write=write, snapshot=snapshot, claim_timings=claim_timings, short=short,
                                           writes_later=writes_later) as db:
                yield db
        finally:
            after = profile.thread_rchar()
            profile.record(site, time.monotonic()-began,
                           after-before if before is not None and after is not None else 0, write)

    @contextmanager
    def _short_connection_slot(self, busy_ms):
        # Never queue behind a short operation while holding the controller
        # condition. Nested calls retain their own independent transaction.
        if self.short_operation_condition is None or self._short_lock._is_owned():
            yield self._idle_dbs, busy_ms
            return
        started = time.monotonic()
        if self.short_operation_condition._is_owned():
            if not self._short_lock.acquire(blocking=False):
                yield self._idle_dbs, busy_ms
                return
        elif not rpc_acquire(self._short_lock, None if busy_ms is None else busy_ms / 1000):
            error = QueueConnectionBusy('Short queue connection is busy')
            error.sqlite_errorcode = sqlite3.SQLITE_BUSY
            raise error
        try:
            if busy_ms is not None:
                busy_ms = max(0, busy_ms - math.ceil((time.monotonic() - started) * 1000))
            yield self._short_idle, busy_ms
        finally:
            self._short_lock.release()

    @contextmanager
    def _profiled_connection(self, *, write=False, snapshot=False, claim_timings=None, short=False, writes_later=False):
        opened = time.monotonic() if claim_timings is not None else None
        reuse = self._connection_pid == os.getpid()
        busy = getattr(self._busy_timeout, 'milliseconds', None)
        # One shared short connection limits SQLite lock churn on NFS. A local
        # (ext4) WAL ledger serves concurrent readers cheaply; queueing those
        # readers behind one handle made each ~0.6-0.7 s wait for its turn.
        serialized = short and reuse and (write or writes_later or getattr(self, 'ledger_journal', None) is None)
        slot = (self._short_connection_slot(busy) if serialized
                else nullcontext((self._idle_dbs, busy)))
        with slot as (idle, busy):
            remaining = rpc_remaining()
            if remaining is not None:
                poll_busy = min(100, int(remaining*1000))
                busy = poll_busy if busy is None else min(busy, poll_busy)
            with self._checkout(idle, reuse, busy, write, snapshot, opened, claim_timings) as db:
                yield db

    @contextmanager
    def _checkout(self, idle, reuse, busy, write, snapshot, opened, claim_timings):
        db = None
        if reuse:
            with self._idle_lock:
                if idle:
                    db = idle.pop()
        if db is None:
            db = _open_queue_connection(self.path, reuse=reuse, busy=busy)
        handle = db
        self._journal.begin(handle)
        clean = False
        try:
            if busy is not None:
                db.execute('PRAGMA busy_timeout='+str(int(busy)))
            if claim_timings is not None:
                claim_timings['sqlite_connection'] = time.monotonic() - opened
            with self._transaction(db, write=write, snapshot=snapshot, claim_timings=claim_timings,
                                   patient=busy is None and claim_timings is None):
                yield db
            clean = not db.in_transaction
        finally:
            # Closing an unsuccessful handle rolls back its transaction.
            if clean and reuse and busy is not None:
                try:
                    db.execute('PRAGMA busy_timeout='+str(int(_CONNECTION_TIMEOUT_SECONDS*1000)))
                except sqlite3.Error:
                    clean = False
            if clean:
                # Committed. Record it before another thread can take the handle.
                self._journal.end(handle)
            if clean and reuse:
                with self._idle_lock:
                    if len(idle) < _IDLE_CONNECTIONS and self._connection_pid == os.getpid():
                        idle.append(db)
                        db = None
            if db is not None:
                db.close()
            if not clean:
                self._journal.end(handle)

    @contextmanager
    def _transaction(self, db, *, write=False, snapshot=False, claim_timings=None, patient=False):
        began = None
        rpc_remaining()
        if write:
            if claim_timings is None:
                _begin_immediate(db, patient=patient)
            else:
                beginning = time.monotonic()
                try:
                    db.execute('BEGIN IMMEDIATE')
                finally:
                    began = time.monotonic()
                    claim_timings['sqlite_begin'] = began - beginning
        elif snapshot:
            db.execute('BEGIN')
        rpc_remaining()  # Do not mutate after an expired BEGIN or busy wait.
        yield db
        if write or snapshot:
            if began is None:
                db.commit()
                return
            committing = time.monotonic()
            claim_timings['sqlite_transaction'] = committing - began
            try:
                db.commit()
            finally:
                claim_timings['sqlite_commit'] = time.monotonic() - committing

    @contextmanager
    def claim_connection(self, timings, *, short=True):
        """Prepare the SQLite handle before taking the dispatch condition."""
        started = time.monotonic()
        try:
            # A claim begins its own write on this handle: keep it serialized.
            with self._connection(short=short, writes_later=True) as db:
                timings['sqlite_connection'] = time.monotonic() - started
                yield db
        finally:
            if short and self.short_operation_condition is not None and QUEUE_STORE_PROFILE is not None:
                # Include waiting for admission, the commit, and timed-out attempts.
                QUEUE_STORE_PROFILE.record_short_claim(time.monotonic() - started)

    @staticmethod
    def _decoded(row, *, request=None):
        if row is None:
            return None
        value = dict(row)
        value['request'] = json.loads(value['request']) if request is None else request
        for key in ('contract', 'detail', 'eligibility'):
            value[key] = json.loads(value[key])
        transient=value.pop('eligibility_ephemeral',None)
        if transient is not None:value['eligibility'].update(json.loads(transient))
        return value

    def _eligibility_parts(self,decision):
        if not self.split_eligibility or not isinstance(decision,dict):return canonical(decision),None
        ephemeral={k:v for k,v in decision.items() if k in ('deferred_hosts','host_decisions','decision_sha256')}
        return canonical({k:v for k,v in decision.items() if k not in ephemeral}),canonical(ephemeral) if ephemeral else None

    def _write_eligibility_ephemeral(self,db,job,transient):
        if not self.split_eligibility:return
        if transient is None:db.execute('DELETE FROM eligibility_ephemeral WHERE job_id=?',(job,))
        else:db.execute('INSERT INTO eligibility_ephemeral VALUES(?,?) ON CONFLICT(job_id) DO UPDATE SET value=excluded.value',(job,transient))

    def _event(self, db, job_id, event, detail=None):
        self._journal.mark(db, job_id)
        db.execute('INSERT INTO events(job_id,event,epoch,detail) VALUES(?,?,?,?)',
                   (job_id, event, time.time(), canonical(dict(stamp(), **(detail or {})))))

    def row(self, job_id):
        with self._connection(short=True) as db:
            return self._decoded(db.execute(f'SELECT * FROM {self._read_jobs} WHERE job_id=?', (job_id,)).fetchone())

    def save_preparation_readiness(self, updates, *, current=None):
        # A NULL overrides the legacy JSON checkpoint. A new SQLite-only run
        # needs no tombstone for a discarded readiness record.
        legacy = any(record is None for record in updates.values()) and (self.distributed_directory/'PREPARATION_PENDING.json').exists()
        values = [(job, None if record is None else canonical(record)) for job, record in updates.items()
                  if record is not None or legacy]
        removed = [(job,) for job, record in updates.items() if record is None and not legacy]
        if not values and not removed:return
        with self._connection(write=True) as database:
            if current is not None:
                # A pending proof may have been discarded or replaced while
                # the background publisher waited for the durable writer.
                values = [(job, value) for job, value in values if current(job)]
                removed = [job for job in removed if current(job)]
            if values:database.executemany('INSERT OR REPLACE INTO preparation_readiness VALUES (?, ?)', values)
            if removed:database.executemany('DELETE FROM preparation_readiness WHERE job_id=?', removed)
        # Host-only updates do not necessarily generate jobs events.
        self.preparation_readiness_revision = object()

    @contextmanager
    def retire_price_readiness(self, job):
        """Keep the owner check and unowned pointer removal in one transaction."""
        legacy = (self.distributed_directory/'PREPARATION_PENDING.json').exists()
        with self._connection(write=True) as db:
            owner = db.execute('SELECT state,attempt_id FROM jobs WHERE job_id=?', (job,)).fetchone()
            if owner is not None and (owner[0] != 'CANCELLED' or owner[1] is not None):
                yield None
                return

            def remove():
                if legacy:
                    db.execute('INSERT OR REPLACE INTO preparation_readiness VALUES (?,NULL)', (job,))
                else:
                    db.execute('DELETE FROM preparation_readiness WHERE job_id=?', (job,))

            yield remove

    def preparation_compat_reissues(self):
        with self._connection() as db:
            return dict(db.execute("""SELECT job_id, json_extract(detail,'$.successor')
                FROM events WHERE event='PREPARATION_COMPAT_REISSUED'"""))

    def replace_held_preparation(self, old_job, old, new_job, new):
        """Retire an unowned readiness record and enqueue its new metadata together."""
        with self._connection(short=True, write=True) as db:
            saved = db.execute("SELECT record FROM preparation_readiness WHERE job_id=?", (old_job,)).fetchone()
            owner = db.execute("SELECT state,attempt_id FROM jobs WHERE job_id=?", (old_job,)).fetchone()
            if (saved is None or saved[0] is None or json.loads(saved[0])['request'] != old['request']
                    or owner is not None and (owner['state'] != 'CANCELLED' or owner['attempt_id'] is not None)):
                return False
            preparation = new['request']['preparation']
            contract = dict(evaluation=new['contract'], dependencies=preparation['dependencies'])
            key = self._preparation_science_key(new['request'], contract)
            alternative = self._preparation_science_owner(db, key) if key else None
            if alternative is None:
                db.execute("INSERT OR IGNORE INTO preparation_readiness VALUES (?,?)", (new_job,canonical(new)))
            else:
                new_job = alternative
            if (self.distributed_directory/'PREPARATION_PENDING.json').exists():
                db.execute("UPDATE preparation_readiness SET record=NULL WHERE job_id=?", (old_job,))
            else:
                db.execute("DELETE FROM preparation_readiness WHERE job_id=?", (old_job,))
            self._event(db, old_job, 'PREPARATION_COMPAT_REISSUED', dict(successor=new_job, original=old,
                                                                       existing_owner=alternative is not None))
            return new_job, alternative is None

    def registered_q3_configurations(self, candidates):
        """Protect historical/owned Q3 identities before retiring price leaves."""
        candidates = sorted(set(candidates))
        if not candidates:
            return set()
        # This optional pruning census must not delay the shared storage
        # dispatcher on a large history of inline requests. The caller
        # retains the candidates if the bounded query cannot finish.
        deadline = time.monotonic() + 1.0
        with self.bounded_busy_timeout(250), self._connection() as db:
            db.set_progress_handler(lambda: int(time.monotonic() >= deadline), 1000)
            try:
                return {row[0] for row in db.execute("""
                    SELECT DISTINCT json_extract(request, '$.configuration_id') FROM jobs
                    WHERE method IN ('FULL_PF','TRUNCATED_PF')
                        AND json_extract(request, '$.configuration_id') IN (SELECT value FROM json_each(?))
                    """, (json.dumps(candidates),))}
            finally:
                db.set_progress_handler(None, 0)

    def attempt_owner(self, job_id, *, connection=None):
        return self.attempt_owners([job_id], connection=connection).get(job_id)

    def change_revision(self):
        """Take before a read that unchanged_since will later vouch for."""
        return self._journal.current()

    def unchanged_since(self, job_id, revision):
        """True if no write by this process to job_id's row began or committed after revision.

        Writes by other processes are not seen. A caller may reuse a row read
        after taking the revision only where that read could already have
        been followed at once by another process's write.
        """
        return self._journal.unchanged_since(job_id, revision)

    def retired_attempt(self, job, host, attempt, request_sha):
        """Only an explicit redispatch transaction retires an old owner."""
        with self._connection() as db:
            row = db.execute(_RETIRED_ATTEMPT_SQL, (job, AuditPilot.STALLED, host, attempt, request_sha)).fetchone()
        if row:
            proof = dict(job_id=job, host_id=host, attempt_id=attempt, request_sha256=request_sha, event=row[0])
            if row[1] in ('PBS_RESULTLESS_RELEASE', 'PBS_UNVERIFIABLE_PREPARATION'):
                proof['resultless_release'] = True
            return proof

    def capacity_history(self, host, epoch, totals):
        with self._connection() as database:
            usable, = database.execute(
                "SELECT count(*) FROM jobs WHERE host_id=? AND completed_epoch>=? AND state='ACCEPTED'",
                (host, epoch)).fetchone()
            adopted, = database.execute(
                "SELECT count(*) FROM jobs WHERE host_id=? AND adopted_epoch>=?", (host, epoch)).fetchone()
            selected = database.execute(
                "SELECT job_id FROM jobs WHERE host_id=? AND job_id IN (SELECT value FROM json_each(?))",
                (host, json.dumps(list(totals))))
            waits = [totals[job_id] for job_id, in selected]
        return usable, adopted, sum(waits) if waits else None

    def capacity_history_batch(self,hosts,epoch,totals):
        """One durable snapshot for the whole observer rather than a per-host scan."""
        hosts=list(dict.fromkeys(hosts));result={host:[0,0,None] for host in hosts}
        if not hosts:return {}
        with self._connection(snapshot=True) as db:
            host_json=json.dumps(hosts)
            # Preserve the two selective existing indexes; an OR across
            # completed/adopted epochs scans the wide job rows on real queues.
            # Use the host/state covering index for the wait aggregation, not
            # one primary-key lookup into each potentially large job record.
            for host,usable,adopted in db.execute("""
                SELECT h.value,
                    (SELECT count(*) FROM jobs WHERE host_id=h.value AND completed_epoch>=? AND state='ACCEPTED'),
                    (SELECT count(*) FROM jobs WHERE host_id=h.value AND adopted_epoch>=?)
                FROM json_each(?) AS h
            """,(epoch,epoch,host_json)):
                result[host][:2]=[usable,adopted]
            if totals:
                for host,job in db.execute("""
                    SELECT host_id,job_id FROM jobs INDEXED BY host_state_queue
                    WHERE host_id IN (SELECT value FROM json_each(?))
                      AND job_id IN (SELECT value FROM json_each(?))
                """,(host_json,json.dumps(list(totals)))):
                    result[host][2]=(result[host][2] or 0)+totals[job]
        return {host:tuple(values) for host,values in result.items()}

    def attempt_owners(self, job_ids, *, connection=None, short=True):
        ids = list(dict.fromkeys(job_ids))
        owners = {}
        if not ids:
            return owners
        with (self._connection(short=short, snapshot=not short) if connection is None
              else nullcontext(connection)) as database:
            for start in range(0, len(ids), 500):
                block = ids[start:start+500]
                placeholders = ','.join('?' for _ in block)
                for row in database.execute(
                        'SELECT job_id,method,host_id,attempt_id,state,request_sha256,completion_sha256,adopted_epoch '
                        f'FROM jobs WHERE job_id IN ({placeholders})', block):
                    owners[row['job_id']] = dict(row)
        return owners

    def replay_audit_rows(self, job_ids):
        """Batch only the authoritative accepted selector identity, not REQUEST JSON."""
        ids = list(dict.fromkeys(job_ids))
        if not ids:
            return {}
        result = {}
        with self._connection(snapshot=True) as db:
            for start in range(0, len(ids), 500):
                group = ids[start:start+500]
                placeholders = ','.join('?' for _ in group)
                rows = db.execute(
                    "SELECT job_id,method,request_sha256,completion_sha256,attempt_id,"
                    # A wide IN can otherwise scan every ACCEPTED job per batch.
                    "json_extract(detail,'$.outcome_status') AS outcome_status FROM jobs "
                    "INDEXED BY sqlite_autoindex_jobs_1 "
                    "WHERE state='ACCEPTED' AND adopted_epoch IS NOT NULL "
                    f"AND job_id IN ({placeholders})", group)
                result.update((row['job_id'], dict(row)) for row in rows)
        return result

    def rows_for(self, job_ids):
        """Read one queue snapshot for a scheduling pass."""
        ids = list(dict.fromkeys(job_ids))
        if not ids:
            return {}
        with self._connection(snapshot=True) as db:
            return self._queue_rows(db, ids)

    def preparation_readiness_rows(self, job_ids):
        """Only publication state and proof; do not deserialize large REQUESTs."""
        ids = list(dict.fromkeys(job_ids))
        if not ids:
            return {}
        transient = ',eligibility_ephemeral' if self.split_eligibility else ''
        with self._connection() as db:
            result = {}
            for row in db.execute(
                    f'SELECT job_id,state,detail,eligibility{transient} FROM {self._read_jobs} '
                    'WHERE job_id IN (SELECT value FROM json_each(?))', (json.dumps(ids),)):
                value = dict(row)
                value['detail'] = json.loads(value['detail'])
                value['eligibility'] = json.loads(value['eligibility'])
                ephemeral = value.pop('eligibility_ephemeral', None)
                if ephemeral is not None:
                    value['eligibility'].update(json.loads(ephemeral))
                result[value['job_id']] = value
            return result

    def q3_readiness_rows(self, job_ids):
        """Filter a Q3 readiness wave before reading full fixed requests."""
        ids = list(dict.fromkeys(job_ids))
        if not ids:
            return {}
        with self._connection() as db:
            rows = db.execute(
                f'SELECT job_id,method,state,request_sha256,eligibility FROM {self._read_jobs} '
                "WHERE job_id IN (SELECT value FROM json_each(?)) AND state='QUEUED'",
                (json.dumps(ids),))
            return {row['job_id']: dict(row, eligibility=json.loads(row['eligibility'])) for row in rows}

    def owned_rows(self):
        """Reuse the owner snapshot until the durable queue event revision changes.

        All changes to these selected fields emit an event in the same write
        transaction; unchanged heartbeat timestamps are not part of the
        snapshot. Consumers receive copies, never mutable cache entries.
        """
        with self._connection(short=True, snapshot=True) as db:
            revision=db.execute('SELECT coalesce(max(sequence),0) FROM events').fetchone()[0]
            with self._owned_lock:
                cached=self._owned_snapshot
            if cached is not None and cached[0]==revision:
                return [dict(row) for row in cached[1]]
            rows=tuple(dict(row) for row in db.execute(_OWNED_ROWS_SQL + ' ORDER BY rowid'))
        self._remember_owned_rows(revision, rows)
        return [dict(row) for row in rows]

    def _remember_owned_rows(self, revision, rows, *, claimed=()):
        # An earlier read may finish after a later claim has committed.
        new_inputs = {}
        for row in claimed:
            profiles = (row['eligibility'] or {}).get('execution_profiles') or {}
            new_inputs[self.allocation_owner_key(row)] = deepcopy(dict(
                request=row['request'], eligibility=dict(execution_profiles=profiles)))
        with self._owned_lock:
            if self._owned_snapshot is None or revision>=self._owned_snapshot[0]:
                self._owned_snapshot=(revision,tuple(rows))
            current = {self.allocation_owner_key(row) for row in self._owned_snapshot[1]}
            self._allocation_owner_inputs = {key:value for key,value in self._allocation_owner_inputs.items()
                                             if key in current}
            self._allocation_owner_inputs.update((key,value) for key,value in new_inputs.items() if key in current)

    def cached_owned_rows(self):
        """Return the last observed owners for advisory planning only."""
        with self._owned_lock:
            snapshot = self._owned_snapshot
        return None if snapshot is None else [dict(row) for row in snapshot[1]]

    @staticmethod
    def allocation_owner_key(row):
        return row['job_id'], row['host_id'], row['attempt_id'], row['request_sha256']

    @classmethod
    def _owner_plan_still_fits(cls, current_owners, previous):
        """Reconcile capacity assumptions inside the same transaction as a claim."""
        planned = {cls.allocation_owner_key(row): row for row in previous}
        for row in current_owners:
            old = planned.get(cls.allocation_owner_key(row))
            if old is None or row['method'] != old['method'] or row['assigned_epoch'] != old['assigned_epoch']:
                return False
            if row['state'] == old['state'] and row['detail'] == old['detail']:
                continue
            # UNKNOWN can be excluded by recovered owner evidence outside the
            # ledger. Leave its transitions to the next fresh resource plan.
            if old['state'] == 'UNKNOWN' or row['state'] == 'UNKNOWN':
                return False
            before, current = json.loads(old['detail']), json.loads(row['detail'])
            if any(before.get(field) != current.get(field) for field in _OWNER_RESERVATION_FIELDS):
                return False
            if (old['state'] == 'ASSIGNED' and (before.get('pbs_launch_resources') or {}).get('standby')
                    and row['state'] != 'ASSIGNED'):
                return False  # A buffered owner can now consume live resources.
            if old['state'] == 'COMPLETED_PENDING_TRANSFER' and row['state'] != old['state']:
                return False
        return True

    def allocation_owner_inputs(self, owners):
        """Read immutable resource inputs by exact attempt before the poll takes its lock."""
        wanted = {self.allocation_owner_key(row) for row in owners}
        with self._owned_lock:
            cached = self._allocation_owner_inputs
        result = {key: cached[key] for key in wanted if key in cached}
        missing = wanted - result.keys()
        if missing:
            with self._connection() as db:
                for row in db.execute("""SELECT job_id,host_id,attempt_id,request_sha256,request,
                    json_extract(eligibility,'$.execution_profiles') AS execution_profiles
                    FROM jobs WHERE job_id IN (SELECT value FROM json_each(?))""",
                    (json.dumps([key[0] for key in missing]),)):
                    key = self.allocation_owner_key(row)
                    if key in missing:
                        result[key] = dict(request=json.loads(row['request']),
                            eligibility=dict(execution_profiles=json.loads(row['execution_profiles'])
                                             if row['execution_profiles'] is not None else {}))
        # The request and execution profiles are fixed for the life of an
        # attempt. Its current state, reservation detail and charge always
        # come from the fresh compact owner snapshot, never from this cache.
        with self._owned_lock:
            current = self._owned_snapshot
            if current is None:
                self._allocation_owner_inputs = result
            else:
                active = {self.allocation_owner_key(row) for row in current[1]}
                self._allocation_owner_inputs.update((key,value) for key,value in result.items() if key in active)
        return result

    @staticmethod
    def _queue_changes(db, revision):
        """A missing span invalidates the projection, never the underlying work."""
        current = db.execute('SELECT coalesce(max(sequence),0) FROM events').fetchone()[0]
        if revision is None or current < revision:
            return current, None
        if current == revision:
            return current, set()
        changed = set()
        for sequence, job in db.execute(
                'SELECT sequence,job_id FROM events WHERE sequence>? ORDER BY sequence', (revision,)):
            revision += 1
            if sequence != revision:
                return current, None
            changed.add(job)
        return current, changed

    def queue_invalidations(self, revision):
        with self._connection(snapshot=True) as db:
            return self._queue_changes(db, revision)

    def preparation_state_view(self, job_ids, previous=None):
        """Compact watcher projection. Include absent IDs so new reservations wake it."""
        revision, watched, states = previous or (None, frozenset(), {})
        ids = frozenset(job_ids)
        with self._connection(snapshot=True) as db:
            current, changed = self._queue_changes(db, revision)
            if changed is None:
                needed, result = ids, {}
            else:
                needed = (changed & ids) | (ids - watched)
                if not needed and ids == watched:
                    return current, watched, states
                result = states.copy()
                for job in (watched - ids) | needed:
                    result.pop(job, None)
            if needed:
                result.update((job, (method, state)) for job, method, state in db.execute(
                    f"SELECT job_id, method, CASE WHEN {_PREPARATION_RETRY_CANDIDATE} "
                    "THEN 'TECHNICAL_RETRY_CANDIDATE' ELSE state END FROM jobs "
                    "WHERE job_id IN (SELECT value FROM json_each(?))", (json.dumps(list(needed)),)))
            return current, ids, result

    def queue_rows_delta(self, job_ids, revision, known):
        """Read only queue rows whose durable state changed since the last poll.

        The event revision and returned rows are from the same SQLite read
        transaction. Claim still verifies the latest state independently.
        """
        ids = set(job_ids)
        with self._connection(snapshot=True) as db:
            current, changed = self._queue_changes(db, revision)
            if changed is None:
                changed = set(known) | ids
            needed = sorted((changed & ids) | (ids-set(known)))
            return current, changed, self._queue_rows(db, needed)

    def _queue_rows(self, db, needed):
        result = {}
        for start in range(0, len(needed), 500):
            group = needed[start:start+500]
            what = ','.join('?' for _ in group)
            result.update((row['job_id'], self._decoded(row)) for row in db.execute(
                f'SELECT * FROM {self._read_jobs} WHERE job_id IN ({what})', group))
        return result

    def active_queue_view(self, queued, previous=None):
        """One advisory generation for wait reasons, owned resources and feedback."""
        revision, known = previous or (None, {})
        with self._connection(snapshot=True) as db:
            current, changed = self._queue_changes(db, revision)
            # The state index covers this initial inventory. On later
            # observations only event-touched jobs may enter or leave it.
            if changed is None:
                active = dict(db.execute(
                    'SELECT job_id,state FROM jobs WHERE state IN (SELECT value FROM json_each(?))',
                    (json.dumps(_ACTIVE_STATES),)))
                result = {}
            else:
                # A held job can become runnable without a ledger write.
                reload = {job for job, row in known.items() if job in queued and 'request' not in row}
                if not changed and not reload:
                    return current, known
                result = {job: row for job, row in known.items() if job not in changed}
                # Filtering by both state and id lets SQLite scan every
                # queued index entry. Probe changed primary keys instead.
                active = {job: state for job, state in db.execute(
                    'SELECT job_id,state FROM jobs WHERE job_id IN (SELECT value FROM json_each(?))',
                    (json.dumps(list(changed)),)) if state in _ACTIVE_STATES}
                active.update((job, 'QUEUED') for job in reload - changed)
            # PBS method holds may not have a runnable task. Count them
            # without reading their potentially large request payloads.
            held = [job for job, state in active.items() if state == 'QUEUED' and job not in queued]
            if held:
                result.update((row['job_id'], dict(row)) for row in db.execute(
                    "SELECT job_id,method,state,host_id,started_epoch FROM jobs "
                    "WHERE job_id IN (SELECT value FROM json_each(?))", (json.dumps(held),)))
            result.update(self._queue_rows(db, sorted(active.keys() - set(held))))
            return current, result

    def preparation_adoptions_after(self, sequence):
        """Follow only the new preparation adoptions, using the event sequence."""
        with self._connection(short=True) as db:
            return [tuple(row) for row in db.execute("""
                SELECT e.sequence,j.job_id
                FROM (SELECT sequence,job_id,event FROM events WHERE sequence>? ORDER BY sequence LIMIT 256) AS e
                LEFT JOIN jobs AS j ON e.event='ADOPT' AND j.job_id=e.job_id
                  AND j.method IN ('PREPARATION:signal','PREPARATION:compile','PREPARATION:audit')
                ORDER BY e.sequence""", (sequence,))]

    def accepted_host(self, job_id, method):
        """Read the host for reuse telemetry without opening the saved request."""
        with self._connection(short=True) as db:
            row = db.execute("SELECT host_id FROM jobs WHERE job_id=? AND method=? AND state='ACCEPTED'",
                             (job_id, method)).fetchone()
            return row[0] if row is not None else None

    def record_result_reuse(self, job_id, host):
        """Persist distinct reuse telemetry independently of diagnostic logging."""
        with self._connection(write=True) as db:
            if db.execute("SELECT 1 FROM events WHERE job_id=? AND event='RESULT_REUSE'", (job_id,)).fetchone():
                return False
            self._event(db, job_id, 'RESULT_REUSE', {'host_id':host})
            return True

    def result_reuses(self):
        with self._connection() as db:
            return {row['job_id']: json.loads(row['detail'])['host_id'] for row in
                    db.execute("SELECT job_id,detail FROM events WHERE event='RESULT_REUSE'")}

    def report_ledger_sequence(self):
        """Cheap provenance watermark, not an ownership or completion decision."""
        with self._connection(short=True) as db:
            return db.execute('SELECT COALESCE(max(sequence),0) FROM events').fetchone()[0]

    def idle_revision(self):
        """Positive idle snapshot for a block handoff, not scientific completion."""
        with self._connection(short=True, snapshot=True) as db:
            if db.execute("SELECT 1 FROM jobs WHERE state IN ('QUEUED','ASSIGNED','STARTING','RUNNING',"
                          "'COMPLETED_PENDING_TRANSFER','UNKNOWN') LIMIT 1").fetchone():
                return None
            return db.execute('SELECT COALESCE(max(sequence),0) FROM events').fetchone()[0]

    def unstarted_determinations(self):
        with self._connection(short=True) as db:
            return [r[0] for r in db.execute(
                "SELECT job_id FROM jobs WHERE method='PREPARATION:determination' "
                "AND state='QUEUED' AND attempt_id IS NULL")]

    def unsettled_hchain_preparation_ids(self):
        """Owned/live preparation reservations and received, unpublished successes.

        Failed terminal attempts are handled by their existing technical
        recovery/STOP policy, not repeatedly re-added by the ordinary watcher.
        """
        with self._connection() as db:
            return [row[0] for row in db.execute(f"""
                SELECT job_id FROM jobs
                WHERE method IN ('PREPARATION:signal','PREPARATION:compile','PREPARATION:audit')
                  AND json_extract(request,'$.preparation.comparison_of') IS NULL
                  AND (state IN ('QUEUED','ASSIGNED','STARTING','RUNNING','COMPLETED_PENDING_TRANSFER')
                    OR (state='ACCEPTED' AND adopted_epoch IS NULL
                        AND json_extract(detail,'$.outcome_status')='PREPARATION_COMPLETE')
                    OR ({_PREPARATION_RETRY_CANDIDATE}))
                ORDER BY enqueued_epoch,job_id
            """)]

    def hchain_price_reissue_targets(self, owner, fixed_plan):
        """Project target names once; avoid reading large accepted receipts per wave."""
        with self._connection() as db:
            return list(db.execute("""
                SELECT job_id,json_extract(request,'$.preparation.outputs'),state,
                       json_extract(detail,'$.outcome_status'),json_extract(request,'$.preparation.reissued_preparation')
                FROM jobs WHERE method IN ('PREPARATION:compile','PREPARATION:audit')
                  AND json_extract(request,'$.preparation.comparison_of') IS NULL
                  AND json_extract(request,'$.preparation.provider')='HCHAIN_SCOPED'
                  AND json_extract(request,'$.original_contract.scope_owner')=?
                  AND json_extract(request,'$.original_contract.fixed_plan_sha256')=?
            """, (owner, fixed_plan)))

    def hchain_price_reissue_rows(self, job_ids):
        # Only identity/failure metadata; eligibility reports can be large.
        with self._connection() as db:
            result = {}
            for row in db.execute(
                    "SELECT job_id,method,state,attempt_id,request_sha256,completion_sha256,request,"
                    "json_extract(detail,'$.outcome_status') AS outcome_status "
                    "FROM jobs WHERE job_id IN (SELECT value FROM json_each(?))",
                    (json.dumps(list(job_ids)),)):
                item = dict(row)
                item['request'] = json.loads(item['request'])
                item['detail'] = {'outcome_status':item.pop('outcome_status')}
                result[item['job_id']] = item
            return result

    def preparation_states(self, job_ids, *, with_retry_candidates=False):
        """Read scheduling states without deserializing preparation payloads."""
        state_sql=(f"CASE WHEN {_PREPARATION_RETRY_CANDIDATE} THEN 'TECHNICAL_RETRY_CANDIDATE' ELSE state END"
                   if with_retry_candidates else 'state')
        ids = list(job_ids)
        if not ids:
            return {}
        with self._connection() as db:
            return {job: (method, state) for job, method, state in db.execute(
                f"SELECT job_id, method, {state_sql} FROM jobs WHERE job_id IN (SELECT value FROM json_each(?))",
                (json.dumps(ids),))}

    def cancelled_job_ids(self, job_ids):
        """Cancellation exceptions for already proven advisory preparation work.

        The existing state/enqueue index covers this query, even when job
        rows contain large request and eligibility payloads.
        """
        ids = list(job_ids)
        if not ids:
            return set()
        with self._connection() as db:
            return {row[0] for row in db.execute(
                "SELECT job_id FROM jobs INDEXED BY jobs_state_enqueue WHERE state='CANCELLED' "
                "AND job_id IN (SELECT value FROM json_each(?))", (json.dumps(ids),))}

    def rows(self):
        with self._connection() as db:
            return [self._decoded(row) for row in db.execute(f'SELECT * FROM {self._read_jobs} ORDER BY enqueued_epoch,job_id')]

    def unassigned_user_stop_q3(self):
        """Legacy user-stop cancellations that never acquired scientific ownership."""
        with self._connection() as db:
            return [self._decoded(row) for row in db.execute(f"""
                SELECT * FROM {self._read_jobs}
                WHERE state='CANCELLED' AND method NOT LIKE 'PREPARATION:%'
                AND host_id IS NULL AND attempt_id IS NULL AND assigned_epoch IS NULL
                AND started_epoch IS NULL AND completed_epoch IS NULL
                AND adopted_epoch IS NULL AND completion_sha256 IS NULL
                AND json_extract(detail,'$.cancellation.reason')='USER_STOP_REQUESTED'
                ORDER BY enqueued_epoch,job_id""")]

    def restore_handoff_reservations(self, part, *, held_methods=(), handoff_epoch=None, handoff_clock=None):
        """Restore only previously reserved, never-owned work cancelled on this handoff.

        Called by the ordinary owned PBS package Resume before the temporary
        handoff marker is removed. The original reservation already occupied
        its science budget; no new request, budget or attempt is issued.
        """
        part=Path(part)
        marker=part/'STOP_REQUESTED.json'
        if marker.is_symlink() or not marker.is_file():
            return []
        handoff=json.loads(marker.read_bytes())
        if handoff.get('reason')!='PBS_BLOCK_HANDOFF':
            return []
        # NFS timestamps need not share the worker clock. Use the recorded
        # handoff epoch/clock or the observed same-clock legacy boundary.
        boundary=handoff.get('requested_epoch') if handoff_epoch is None else handoff_epoch
        clock=handoff.get('clock_id') if handoff_clock is None else handoff_clock
        if (type(boundary) not in (int,float) or not 0<boundary<float('inf')
                or not isinstance(clock,str) or not clock):
            return []
        restored=[]
        with self._connection(write=True) as db:
            rows=[self._decoded(row) for row in db.execute(f"""
                SELECT j.* FROM {self._read_jobs} j WHERE state='CANCELLED'
                AND host_id IS NULL AND attempt_id IS NULL AND assigned_epoch IS NULL
                AND started_epoch IS NULL AND completed_epoch IS NULL
                AND adopted_epoch IS NULL AND completion_sha256 IS NULL
                AND updated_epoch>=? AND json_extract(detail,'$.cancellation.reason')
                    IN ('EXECUTOR_CLOSE','USER_STOP_REQUESTED')
                AND EXISTS (SELECT 1 FROM events WHERE events.job_id=j.job_id
                    AND event='CANCEL_QUEUED' AND epoch>=? AND json_extract(events.detail,'$.clock_id')=?
                    AND json_extract(events.detail,'$.cancellation.reason')=json_extract(j.detail,'$.cancellation.reason'))
                ORDER BY enqueued_epoch,job_id""",(boundary,boundary,clock))]
            # A handoff must not double-reserve budget freed by the close.
            # If any method actually reserved other work since the handoff,
            # its ordinary controller-side budget checks decide instead.
            changed={row[0] for row in db.execute("""
                SELECT DISTINCT jobs.method FROM events JOIN jobs USING(job_id)
                WHERE events.event='RESERVE' AND events.epoch>=? AND json_extract(events.detail,'$.clock_id')=?""",(boundary,clock))}
            for row in rows:
                job,method=row['job_id'],row['method']
                if method in changed or method in held_methods or any(Path(v).name!=v for v in (job,method)):
                    continue
                result=part/'jobs'/method/job
                if (any((result/name).exists() for name in ('LAUNCH.json','STARTING.json','OUTCOME.json','PROCESS_RETURN.json'))
                        or (part/'worker'/job).exists()
                        or digest(row['request'])!=row['request_sha256']):
                    continue
                original=row['detail']['cancellation']
                db.execute("""UPDATE jobs SET state='QUEUED',updated_epoch=?,
                           detail=json_remove(detail,'$.cancellation') WHERE job_id=?""",(time.time(),job))
                self._event(db,job,'PBS_HANDOFF_RESERVATION_RESTORED',
                            dict(cancellation=original,original_updated_epoch=row['updated_epoch']))
                restored.append(job)
        return restored

    def restore_resume_eligibility_holds(self, part, budgets, approved, evaluation, source_sha, *, held_methods=()):
        """Recover legacy cancelled *unowned* Q3 reservations lacking a current proof.

        The existing budget is reserved again before any proof or claim.
        Cost/scientific cancellations, assigned attempts and changed requests
        are excluded. The original decision remains ineligible until rechecked.
        """
        from .rpe_q3_coordinator import prefix_key
        part=Path(part)
        if not approved or (part/'STOP_REQUESTED.json').exists():return []
        restored=[]
        with self._connection(write=True) as db:
            candidates=[self._decoded(row) for row in db.execute(f"""
                SELECT * FROM {self._read_jobs} WHERE state='CANCELLED'
                AND method NOT LIKE 'PREPARATION:%'
                AND host_id IS NULL AND attempt_id IS NULL AND assigned_epoch IS NULL
                AND started_epoch IS NULL AND completed_epoch IS NULL
                AND adopted_epoch IS NULL AND completion_sha256 IS NULL
                AND (json_extract(detail,'$.cancellation') IS NULL
                     OR json_extract(detail,'$.cancellation.reason')='HOST_ELIGIBILITY_HOLD')
                AND json_extract(request,'$.route.kind')='hchain_scoped_q3'
                AND json_array_length(eligibility,'$.reasons')=1
                ORDER BY enqueued_epoch,job_id""")]
            candidates=[row for row in candidates if resume_readiness_pending(row['eligibility'])]
            if not candidates:return []
            # One event scan, not a full event-table search for every job.
            latest={job:(event,assigned,reserved) for job,event,assigned,reserved in db.execute("""
                SELECT e.job_id,e.event,t.assigned,t.reserved FROM events e JOIN
                (SELECT job_id,max(sequence) AS seq,max(event='ASSIGN') AS assigned,
                 max(event='RESERVE') AS reserved FROM events WHERE job_id IN
                 (SELECT value FROM json_each(?)) GROUP BY job_id) t ON e.sequence=t.seq""",
                (canonical([row['job_id'] for row in candidates]),))}
            used={}
            for row in candidates:
                if (part/'STOP_REQUESTED.json').exists():break
                job,method,request=row['job_id'],row['method'],row['request']
                try:
                    if (latest.get(job)!=('HOST_ELIGIBILITY_HOLD',0,1) or method in held_methods or method not in budgets
                            or any(Path(v).name!=v or v in ('','.','..') for v in (job,method))
                            or request.get('request_id')!=job or request.get('method')!=method
                            or digest(request)!=row['request_sha256']
                            or row['eligibility'].get('request_sha256')!=row['request_sha256']
                            or row['eligibility'].get('source_manifest_sha256')!=source_sha
                            or canonical(row['contract'])!=canonical(dict(evaluation=evaluation,prefix_key=prefix_key(request)))):
                        continue
                    result=part/'jobs'/method/job
                    if (any((result/name).exists() for name in ('LAUNCH.json','STARTING.json','OUTCOME.json','PROCESS_RETURN.json'))
                            or (part/'worker'/job).exists()
                            or ((result/'REQUEST.json').is_file() and canonical(json.loads((result/'REQUEST.json').read_bytes()))!=canonical(request))):
                        continue
                except (OSError,ValueError,KeyError,TypeError):
                    continue  # a damaged original remains held; do not reopen it
                budget=budgets[method]
                if budget not in (None,'UNLIMITED'):
                    if type(budget) is not int or budget<0:continue
                    if method not in used:used[method]=self._counts(db,method)
                    if used[method]>=budget:continue
                    used[method]+=1
                db.execute("UPDATE jobs SET state='QUEUED',updated_epoch=?,detail=json_remove(detail,'$.cancellation') WHERE job_id=?",(time.time(),job))
                self._event(db,job,'HOST_ELIGIBILITY_RESERVATION_RESTORED',dict(reason=row['eligibility']['reasons'][0]))
                restored.append(job)
        return restored

    def accepted_resume_job_keys(self):
        """Jobs with a definitive ledger completion, ahead of the legacy scan."""
        with self._connection() as db:
            return {(row['method'],row['job_id']) for row in db.execute(
                """SELECT method,job_id FROM jobs WHERE state='ACCEPTED'
                   AND attempt_id IS NOT NULL AND completion_sha256 IS NOT NULL""")}

    def resume_rows(self):
        """Restore outstanding requests without parsing historical accepted JSON.

        Keep the completion digest for the publication check and the host
        for local measurements. The full request and evidence stay in the
        ledger until needed.
        """
        with self._connection(snapshot=True) as db:
            active=[self._decoded(row) for row in db.execute(
                f"SELECT * FROM {self._read_jobs} WHERE state IN ('QUEUED','ASSIGNED','STARTING','RUNNING','UNKNOWN','COMPLETED_PENDING_TRANSFER') ORDER BY enqueued_epoch,job_id")]
            accepted=[dict(row) for row in db.execute(
                """SELECT job_id,method,attempt_id,state,host_id,completion_sha256,adopted_epoch
                   FROM jobs WHERE state='ACCEPTED' ORDER BY enqueued_epoch,job_id""")]
            return active,accepted

    def metric_rows(self):
        # advance_cycle still needs all rows in enqueue order.
        with self._connection() as db:
            if self._summary_ready:
                try:
                    return db.execute(f"""SELECT {_METRIC_FIELDS},is_preparation
                        FROM job_summary_v1 {_METRIC_ORDER}""").fetchall()
                except sqlite3.Error as exc:
                    self._summary_ready = False
                    _summary_diagnostic(exc)
            return db.execute(f"""SELECT {_METRIC_FIELDS},({_PREPARATION}) AS is_preparation
                FROM jobs {_METRIC_ORDER}""").fetchall()

    def metric_snapshot(self, lost):
        """Host counts and possible unresolved rows from one queue snapshot."""
        if self._summary_ready:
            try:
                with self._connection(snapshot=True) as db:
                    hosts = {row['host_id']:dict(assigned=row['assigned'], launched=row['launched'],
                             completed=row['completed'], adopted=row['adopted'], reused=0)
                             for row in db.execute('SELECT * FROM host_totals_v1 WHERE assigned>0')}
                    rows = db.execute(f"""SELECT {_METRIC_FIELDS},is_preparation FROM job_summary_v1
                        WHERE job_id IN (
                            SELECT job_id FROM job_summary_v1 INDEXED BY unknown_v1 WHERE state='UNKNOWN'
                            UNION ALL SELECT value FROM json_each(?))
                        {_METRIC_ORDER}""", (json.dumps(lost),)).fetchall()
                    return hosts, rows
            except sqlite3.Error as exc:
                self._summary_ready = False
                _summary_diagnostic(exc)
        rows = self.metric_rows()
        hosts = {}
        for row in rows:
            if row['host_id'] is None:
                continue
            counts = hosts.setdefault(row['host_id'], dict(assigned=0, launched=0, completed=0, adopted=0, reused=0))
            counts['assigned'] += 1
            counts['launched'] += row['started_epoch'] is not None
            counts['completed'] += row['state'] == 'ACCEPTED'
            counts['adopted'] += row['adopted_epoch'] is not None
        return hosts, rows

    def prelaunch_rejections(self):
        with self._connection() as db:
            return [self._decoded(row) for row in db.execute(f"""
                SELECT * FROM {self._read_jobs} WHERE state='UNKNOWN' AND completion_sha256 IS NULL
                    AND json_type(detail, '$.prelaunch_rejection') = 'object'
                    AND NOT EXISTS (SELECT 1 FROM events WHERE events.job_id=jobs.job_id
                        AND event='REDISPATCH_AFTER_DRY_CHECK')
                ORDER BY enqueued_epoch, job_id
            """)]

    def requeue_pbs_buffer(self, job_id, attempt_id):
        """Restore a reservation only after the PBS session proves no launch."""
        with self._connection(write=True) as db:
            row = self._decoded(db.execute(f'SELECT * FROM {self._read_jobs} WHERE job_id=?', (job_id,)).fetchone())
            if (not row or row['state'] != 'UNKNOWN' or row['attempt_id'] != attempt_id
                    or any(row[k] is not None for k in ('started_epoch', 'completed_epoch',
                                                        'adopted_epoch', 'completion_sha256'))):
                return False
            detail = row['detail']
            proof = detail.get('pbs_admission_exit') or {}
            deadline = detail.get('reason') == 'PBS_ADMISSION_DEADLINE_BEFORE_LAUNCH'
            fenced = (detail.get('reason') == 'PBS_SESSION_ENDED_BEFORE_LAUNCH'
                      and proof.get('kind') in ('KEEPER_SESSION_ENDED_BEFORE_LAUNCH','DIRECT_ALLOCATION_ENDED_BEFORE_LAUNCH')
                      and proof.get('token') == detail.get('pbs_allocation_token')
                      and bool(proof.get('pbs_job_id')))
            if (not (deadline or fenced)
                    or detail.get('resource_released') is not True
                    or detail.get('scientific_execution_started') is not False
                    or detail.get('automatic_retry') is not False or not proof.get('token')
                    or any(proof.get(k) != row[k] for k in ('job_id', 'attempt_id', 'request_sha256'))):
                return False
            self._event(db, job_id, 'PBS_READY_BUFFER_REQUEUED',
                        dict(host_id=row['host_id'], attempt_id=attempt_id, detail=detail))
            db.execute("""UPDATE jobs SET state='QUEUED',host_id=NULL,attempt_id=NULL,
                          assigned_epoch=NULL,updated_epoch=?,detail=? WHERE job_id=?""",
                       (time.time(), canonical(dict(prelaunch_recovery=True)), job_id))
            return True

    def requeue_prelaunch(self, job_id, attempt_id, host, eligibility, facts):
        """Reuse the original reservation after a proved non-scientific exit."""
        with self._connection(write=True) as db:
            row = self._decoded(db.execute(f'SELECT * FROM {self._read_jobs} WHERE job_id=?', (job_id,)).fetchone())
            if not row or row['state'] != 'UNKNOWN' or row['attempt_id'] != attempt_id:
                return False
            detail = row['detail']
            if (not proven_prelaunch_exit(row)
                    or db.execute("SELECT 1 FROM events WHERE job_id=? AND event='REDISPATCH_AFTER_DRY_CHECK'",
                                  (job_id,)).fetchone()):
                return False
            if (not isinstance(eligibility, dict) or not self.eligible(row['request'], eligibility, host,
                                                                      {job_id: facts}, job_id)):
                return False
            old_fingerprint = ((row['eligibility'] or {}).get('host_fingerprints') or {}).get(host)
            if host == row['host_id'] and (not old_fingerprint or old_fingerprint == digest(facts)):
                return False
            previous = dict(host_id=row['host_id'], attempt_id=attempt_id, assigned_epoch=row['assigned_epoch'],
                            started_epoch=row['started_epoch'], detail=detail)
            self._event(db, job_id, 'REDISPATCH_AFTER_DRY_CHECK',
                        dict(original=previous, replacement_host=host, replacement_fingerprint=digest(facts),
                             request_sha256=row['request_sha256']))
            persistent,transient=self._eligibility_parts(eligibility)
            db.execute("""UPDATE jobs SET state='QUEUED',host_id=NULL,attempt_id=NULL,assigned_epoch=NULL,
                          started_epoch=NULL,updated_epoch=?,detail=?,eligibility=? WHERE job_id=?""",
                       (time.time(), canonical(dict(prelaunch_recovery=True)), persistent, job_id))
            self._write_eligibility_ephemeral(db,job_id,transient)
            return True

    def technical_q3_candidates(self):
        with self._connection() as db:
            if self._summary_ready:
                try:
                    # Look up full rows through the original view so split
                    # eligibility and the exact owner evidence stay intact.
                    return [self._decoded(row) for row in db.execute(f"""
                        SELECT * FROM {self._read_jobs} WHERE job_id IN (
                            SELECT job_id FROM job_summary_v1 INDEXED BY technical_v1 WHERE technical=1)
                        ORDER BY updated_epoch,job_id""")]
                except sqlite3.Error as exc:
                    self._summary_ready = False
                    _summary_diagnostic(exc)
            return [self._decoded(row) for row in db.execute(f"""
                SELECT * FROM {self._read_jobs} WHERE {_TECHNICAL} ORDER BY updated_epoch,job_id""")]

    def plan_technical_q3_retry(self, job_id, attempt_id, directory):
        """Check cooldown before inspecting files, without holding a writer transaction."""
        from .rpe_q3_recovery import retry_proof

        with self._connection() as db:
            row = self._decoded(db.execute(f'SELECT * FROM {self._read_jobs} WHERE job_id=?', (job_id,)).fetchone())
            if (not row or row['attempt_id'] != attempt_id or row['state'] not in ('UNKNOWN', 'ACCEPTED')
                    or row['state'] == 'UNKNOWN' and row['detail'].get('resource_released') is not True):
                return None
            count, last = db.execute("SELECT count(*),max(epoch) FROM events "
                "WHERE job_id=? AND event='Q3_TECHNICAL_REQUEUED'", (job_id,)).fetchone()
        delay = min(1800, 30 * 2**min(count, 6))
        if time.time() < max(row['updated_epoch'], last or 0) + delay:
            return None
        versions = {}
        proof = retry_proof(row, directory, versions=versions)
        return (row, proof, count, versions) if proof is not None else None

    def requeue_technical_q3(self, job_id, attempt_id, budget, directory):
        plan = self.plan_technical_q3_retry(job_id, attempt_id, directory)
        return bool(plan and self.commit_technical_q3_retry(plan, budget, directory))

    def commit_technical_q3_retry(self, plan, budget, directory):
        return self._commit_attempt_retry(plan,budget,directory,event='Q3_TECHNICAL_REQUEUED')

    def commit_release_compile_retry(self, plan, budget, directory):
        from .rpe_pbs_release_interruption import release_compile
        if not release_compile(plan[0]) or plan[1].get('reason') != 'PBS_RELEASE_COMPILE_INTERRUPTED':
            return False
        return self._commit_attempt_retry(plan,budget,directory,event='PREPARATION_RELEASE_REQUEUED')

    def commit_release_audit_retry(self, plan, budget, directory):
        from .rpe_pbs_release_interruption import release_audit
        if not release_audit(plan[0]) or plan[1].get('reason') != 'PBS_RELEASE_AUDIT_INTERRUPTED':
            return False
        return self._commit_attempt_retry(plan,budget,directory,event='PREPARATION_RELEASE_REQUEUED')

    def commit_release_signal_retry(self, plan, budget, directory):
        from .rpe_pbs_release_interruption import release_signal
        if not release_signal(plan[0]) or plan[1].get('reason') != 'PBS_RELEASE_SIGNAL_INTERRUPTED':
            return False
        return self._commit_attempt_retry(plan,budget,directory,event='PREPARATION_RELEASE_REQUEUED')

    def commit_stopped_compile_retry(self, plan, budget, directory):
        from .rpe_pbs_release_interruption import release_compile
        if not release_compile(plan[0]) or plan[1].get('reason') != 'USER_RESUME_COMPILE_INTERRUPTED':
            return False
        return self._commit_attempt_retry(plan,budget,directory,event='PREPARATION_RELEASE_REQUEUED')

    def commit_interrupted_preparation_retry(self, plan, budget, directory):
        row,proof,_,_=plan
        if (row.get('method') not in ('PREPARATION:signal','PREPARATION:compile','PREPARATION:audit')
                or proof.get('reason') != 'PBS_SAME_RUN_PREPARATION_INTERRUPTED'
                or proof.get('exit_reason') not in ('WORKER_ABNORMAL_SIGNAL_2','WORKER_ABNORMAL_SIGNAL_9',
                                                    'WORKER_ABNORMAL_SIGNAL_15')
                or proof.get('operator_stop') is not False):
            return False
        return self._commit_attempt_retry(plan,budget,directory,event='PREPARATION_RELEASE_REQUEUED')

    def commit_resultless_release_retry(self, plan, budget, directory, *, event):
        row, proof, count, _ = plan
        expected = ('PREPARATION_RELEASE_REQUEUED' if row['method'].startswith('PREPARATION:')
                    else 'Q3_TECHNICAL_REQUEUED')
        if (event != expected or count or proof.get('terminal_status') != 'RESULTLESS'
                or row.get('completion_sha256') is not None or row.get('adopted_epoch') is not None
                or proof.get('reason') not in ('PBS_RESULTLESS_RELEASE', 'PBS_UNVERIFIABLE_PREPARATION')):
            return False
        return self._commit_attempt_retry(plan,budget,directory,event=event)

    def released_memory_preparation_candidates(self, after=(0., '')):
        """A bounded lookup of held local owners, including holds from older controllers."""
        with self._connection(short=True) as db:
            return [dict(row, detail=json.loads(row['detail'])) for row in db.execute("""
                SELECT job_id,attempt_id,request_sha256,host_id,method,state,detail,enqueued_epoch
                FROM jobs WHERE host_id='local' AND state='UNKNOWN' AND (enqueued_epoch,job_id)>(?,?)
                  AND method IN ('PREPARATION:signal','PREPARATION:compile','PREPARATION:audit')
                  AND json_extract(detail,'$.resource_released')=1 AND json_type(detail,?)='object'
                ORDER BY enqueued_epoch,job_id LIMIT 64""", (*after,'$.'+AuditPilot.ENDED))]

    def pending_preparation_failure_retries(self):
        with self._connection() as db:
            return [self._decoded(row) for row in db.execute(f"""SELECT * FROM {self._read_jobs}
                WHERE {_PREPARATION_RETRY_CANDIDATE}""")]

    def preparation_retry_count(self, job_id):
        with self._connection() as db:
            return db.execute("SELECT count(*) FROM events WHERE job_id=? AND event='PREPARATION_RELEASE_REQUEUED'",
                              (job_id,)).fetchone()[0]

    def commit_preparation_failure_retry(self, plan, budget, directory):
        row,proof,_,_=plan
        if (row.get('state')!='ACCEPTED' or row.get('adopted_epoch') is not None
                or not row.get('method','').startswith('PREPARATION:') or budget!='UNLIMITED'
                or proof.get('reason')!=row.get('detail',{}).get('preparation_retry_reason')):
            return False
        return self._commit_attempt_retry(plan,budget,directory,event='PREPARATION_RELEASE_REQUEUED')

    def requeue_local_pressure_audit(self, row, proof, versions, budget, directory):
        detail = row['detail']
        if (row['state'] != 'UNKNOWN' or row['method'] != AuditPilot.AUDIT or row['host_id'] != 'local'
                or detail.get(AuditPilot.ASSIGNED) is not True or detail.get(AuditPilot.NORMAL_RETRY)
                or detail.get(AuditPilot.ENDED) != proof or proof.get('drained') is not True
                or not all(proof.get(k) == row[k] for k in AuditPilot.IDENTITY)):
            return False
        cause = AuditPilot.STALLED if proof.get('reason') == AuditPilot.STALLED else 'LOCAL_AUDIT_MEMORY_PRESSURE'
        reason = dict(proof, reason=cause, scientific_execution_started=True)
        return self._commit_attempt_retry((row, reason, 0, versions), budget, directory, event=AuditPilot.REQUEUE)

    @staticmethod
    def confirm_late_audit_exit(row, proof, worker):
        """Recheck the old process group and both tags under the settlement lock."""
        from . import rpe_pbs_attempt_control as pbs
        from .rpe_q3_worker import session_has_live_members
        owner = pbs.read(worker/pbs.OWNER) or {}
        launch = pbs.read(worker/'WORKER_LAUNCH.json') or {}
        pid, group = launch.get('supervisor_pid'), launch.get('pid')
        if (row['method'] != AuditPilot.AUDIT or proof.get('reason') != 'MEMORY_EMERGENCY_BOUNDARY'
                or proof.get('drained') is not False or row['detail'].get('resource_released') is not False
                or worker.name != row['attempt_id'] or worker.parent.name != row['job_id']
                or any(type(n) is not int or n <= 0 for n in (pid, group))
                or owner.get('supervisor_pid') != pid or owner.get('clock_id') != stamp()['clock_id']
                or not owner.get('pbs_job_id') or owner['pbs_job_id'] != os.environ.get('PBS_JOBID')
                or any(proof.get(k) != owner.get(k) for k in (*pbs.IDENTITY, 'token', 'clock_id',
                                                              'supervisor_pid', 'allocation_dir', 'pbs_job_id'))
                or session_has_live_members(pid) or pbs.group_has_live_members(group)
                or pbs.detached_child_remains(owner) or AuditPilot.tagged_child_remains(row['attempt_id'])):
            return None
        return dict(stamp(), supervisor_pid=pid, adapter_group=group)

    def requeue_live_memory_task(self, row, proof, versions, budget, directory, *, event, recheck_worker=None):
        detail = row['detail']
        launch = detail.get(AuditPilot.LIVE_LAUNCH) or {}
        expected_event = ('PREPARATION_RELEASE_REQUEUED' if row['method'].startswith('PREPARATION:')
                          else 'Q3_TECHNICAL_REQUEUED')
        if (row['state'] != 'UNKNOWN' or row['host_id'] != 'local' or event != expected_event
                or detail.get(AuditPilot.ASSIGNED) is not True or detail.get(AuditPilot.UNIFIED) is not True
                or not AuditPilot.request_allows_pressure_stop(row['request'], row.get('contract'))
                or detail.get(AuditPilot.ENDED) != proof or proof.get('live_headroom') is not True
                or any(row.get(k) is not None for k in ('completion_sha256','adopted_epoch'))
                or not all(proof.get(k) == row[k] for k in AuditPilot.IDENTITY)
                or type(launch.get('free_bytes')) is not int or type(launch.get('occupied')) is not int):
            return False
        cause = AuditPilot.STALLED if proof.get('reason') == AuditPilot.STALLED else 'PBS_LIVE_MEMORY_PRESSURE'
        reason = dict(proof, reason=cause, scientific_execution_started=True)
        if proof.get('drained') is not True or detail.get('resource_released') is not True:
            if recheck_worker is None or not (exit_check := self.confirm_late_audit_exit(row, proof, recheck_worker)):
                return False
            reason['release_recheck'] = exit_check
        if row['method'].startswith('PREPARATION:'):
            reason['terminal_status'] = 'RESULTLESS'
        return self._commit_attempt_retry((row, reason, 0, versions), budget, directory, event=event)

    def hold_preparation_failure_retry(self, job_id, attempt_id, reason):
        """Expose the original failure if an exact retry proof cannot be made."""
        with self._connection(write=True) as db:
            row=self._decoded(db.execute(f'SELECT * FROM {self._read_jobs} WHERE job_id=?',(job_id,)).fetchone())
            if (not row or row['state'] not in ('ACCEPTED','UNKNOWN') or row['attempt_id']!=attempt_id
                    or row['state']=='ACCEPTED' and 'preparation_retry_reason' not in row['detail']
                    or row['state']=='UNKNOWN' and row['detail'].get('preparation_retry_hold')):
                return False
            detail=dict(row['detail']);detail.pop('preparation_retry_reason',None)
            detail['preparation_retry_hold']=reason
            db.execute('UPDATE jobs SET detail=? WHERE job_id=?',(canonical(detail),job_id))
            self._event(db,job_id,'PREPARATION_RETRY_HELD',dict(attempt_id=attempt_id,reason=reason))
            return True

    def _commit_attempt_retry(self, plan, budget, directory, *, event):
        """Revalidate the exact observed owner and budget before retiring the attempt."""
        from .rpe_q3_recovery import archive_attempt, evidence_version

        observed, proof, previous_count, versions = plan
        job_id, attempt_id = observed['job_id'], observed['attempt_id']
        directory = Path(directory)
        if any(evidence_version(path) != version for path, version in versions.items()):
            return False
        with self._connection(write=True) as db:
            row = self._decoded(db.execute(f'SELECT * FROM {self._read_jobs} WHERE job_id=?', (job_id,)).fetchone())
            fields = ('state', 'host_id', 'attempt_id', 'request_sha256', 'updated_epoch',
                      'adopted_epoch', 'completion_sha256', 'detail')
            if not row or any(row[key] != observed[key] for key in fields):
                return False
            if event == AuditPilot.REQUEUE and self._audit_pressure_requeued(db, job_id):
                return False
            archive = directory/'attempt-history'/attempt_id
            charge = int(proof.get('scientific_execution_started') is not False)
            if type(budget) is int and self._counts(db, row['method']) + charge > budget:
                return False
            # Archive locally, not on the old worker. A killed controller may
            # leave a partial archive; retry the remaining moves on Resume.
            archive_attempt(directory, archive)
            previous_attempt = {k:row[k] for k in ('host_id','attempt_id','request_sha256','assigned_epoch',
                'started_epoch','completed_epoch','adopted_epoch','completion_sha256','state','detail')}
            # The requeue may be recorded on a different node. Preserve the
            # clock of the exact assignment's first start observation, so
            # its epoch is not mistaken for the requeue observer's clock.
            try:
                assigned=db.execute("SELECT sequence,detail FROM events WHERE job_id=? AND event='ASSIGN' ORDER BY sequence DESC LIMIT 1",
                                    (job_id,)).fetchone()
                if assigned and json.loads(assigned['detail']).get('attempt_id')==attempt_id:
                    first=db.execute("SELECT event,detail FROM events WHERE job_id=? AND sequence>? AND event IN "
                        "('STARTING','RUNNING','COMPLETED_PENDING_TRANSFER') ORDER BY sequence LIMIT 1",
                        (job_id,assigned['sequence'])).fetchone()
                    if first is not None:
                        clock=json.loads(first['detail'])
                        if isinstance(clock.get('clock_id'),str) and type(clock.get('monotonic')) in (int,float):
                            previous_attempt['start_observation']=dict(event=first['event'],
                                clock_id=clock['clock_id'],monotonic=clock['monotonic'],epoch=clock.get('epoch'))
            except (ValueError,TypeError,AttributeError):
                pass  # Older events may lack diagnostic clock data; no new recovery condition.
            if proof['reason'] == 'PBS_LIVE_MEMORY_PRESSURE' or (
                    proof['reason'] == AuditPilot.STALLED and row['detail'].get(AuditPilot.UNIFIED) is True):
                launch = row['detail'][AuditPilot.LIVE_LAUNCH]
                at_stop = proof.get('interruptible_at_stop')
                competing = max(0, at_stop-1) if type(at_stop) is int else 0
                detail = {AuditPilot.LIVE_RETRY: dict(launch, occupied=max(launch['occupied'], competing))}
                previous_count = db.execute("""SELECT count(*) FROM events WHERE job_id=? AND event=?
                    AND json_extract(detail,'$.reason')=?""", (job_id,event,proof['reason'])).fetchone()[0]
            else:
                detail_key = {AuditPilot.REQUEUE: AuditPilot.NORMAL_RETRY,
                              'Q3_TECHNICAL_REQUEUED': 'technical_q3_recovery'}.get(event, 'release_compile_recovery')
                detail = {detail_key: True}
            self._event(db, job_id, event, dict(original=previous_attempt,
                        reason=proof['reason'], retry=proof, charged=charge, retry_number=previous_count+1))
            db.execute("""UPDATE jobs SET state='QUEUED',host_id=NULL,attempt_id=NULL,assigned_epoch=NULL,
                       started_epoch=NULL,completed_epoch=NULL,adopted_epoch=NULL,completion_sha256=NULL,
                       updated_epoch=?,detail=? WHERE job_id=?""",
                       (time.time(),canonical(detail),job_id))
            return True

    def unadopted_results(self, method):
        with self._connection() as db:
            return [row['job_id'] for row in db.execute(
                "SELECT job_id FROM jobs WHERE method=? AND state='ACCEPTED' AND adopted_epoch IS NULL "
                "ORDER BY completed_epoch,job_id", (method,))]

    @staticmethod
    def _adopted_scaled_rows(db, method, *, cycle_boundary_only=False, job_ids=None):
        boundary_filter = ("AND json_extract(detail,'$.scaled_cycle_boundary')=1"
                           if cycle_boundary_only else '')
        job_filter = ('AND job_id IN (' + ','.join('?' for _ in job_ids) + ')'
                      if job_ids is not None else '')
        # With an IN list SQLite otherwise chooses method_state and walks
        # the whole accepted method for each cohort on the production schema.
        job_index = 'INDEXED BY sqlite_autoindex_jobs_1' if job_ids is not None else ''
        return db.execute(f"""
                SELECT job_id,attempt_id,request_sha256,completion_sha256,
                       json_extract(detail,'$.outcome_status') AS outcome_status,
                       json_extract(detail,'$.scaled_cycle_boundary') AS scaled_cycle_boundary,
                       json_extract(request,'$.configuration_id') AS configuration_id,
                       adopted_epoch
                FROM jobs {job_index} WHERE method=? AND state='ACCEPTED' AND adopted_epoch IS NOT NULL
                AND attempt_id IS NOT NULL AND completion_sha256 IS NOT NULL
                AND json_extract(request,'$.origin.kind')='RPE_SCALED_SHOTS_V1'
                AND json_extract(detail,'$.outcome_status') IN (
                    'MODEL_BOUND_MEETS_ADOPTED_THRESHOLD','MODEL_BOUND_EXCEEDS_ADOPTED_THRESHOLD','INCONCLUSIVE')
                {boundary_filter} {job_filter}
                ORDER BY adopted_epoch,job_id""", (method, *(job_ids or ())))

    @staticmethod
    def _adopted_scaled_entry(row):
        value = dict(row)
        return (value.pop('adopted_epoch'), value['job_id']), value

    def adopted_scaled_results_for_jobs(self, method, job_ids):
        """Restore the already adopted receipts of a registered cohort."""
        ids = list(dict.fromkeys(job_ids))
        entries = []
        if ids:
            # Replay is read-only. A WAL snapshot does not need the slot used
            # by worker claims, state writes and ownership RPCs.
            with self._connection(snapshot=True) as db:
                for start in range(0, len(ids), 500):
                    entries.extend(self._adopted_scaled_entry(row) for row in self._adopted_scaled_rows(
                        db, method, job_ids=ids[start:start+500]))
        return {value['job_id']: value for _, value in sorted(entries, key=lambda item: item[0])}

    def adopted_scaled_results(self, method, *, cycle_boundary_only=False):
        """Already adopted same-RUN Q3; never recreate an owner or charge.

        Each selector boundary of a multi-horizon search asks for every
        adopted result of its method.  An adopted scientific verdict never
        changes (technical retries reset only UNKNOWN outcomes), so after one
        full read this process reads only the rows named by later ADOPT
        events.  It no longer extracts the request JSON of every adopted row
        (a shared-filesystem overflow read per row) at each boundary.
        Rows are shared with the cache: callers must not modify them.
        """
        if cycle_boundary_only:
            with self._connection() as db:
                return {row['job_id']: self._adopted_scaled_entry(row)[1]
                        for row in self._adopted_scaled_rows(db, method, cycle_boundary_only=True)}
        with self._adopted_scaled_lock:
            cached = self._adopted_scaled.get(method)
            with self._connection(snapshot=True) as db:
                sequence = db.execute('SELECT coalesce(max(sequence),0) FROM events').fetchone()[0]
                if cached is None:
                    entries = {}
                    for row in self._adopted_scaled_rows(db, method):
                        key, value = self._adopted_scaled_entry(row)
                        entries[value['job_id']] = (key, value)
                    added = []
                else:
                    seen, entries = cached
                    jobs = list(dict.fromkeys(job for (job,) in db.execute(
                        "SELECT job_id FROM events WHERE sequence>? AND sequence<=? AND event='ADOPT' "
                        "ORDER BY sequence", (seen, sequence))))
                    added = []
                    for start in range(0, len(jobs), 500):
                        added.extend(self._adopted_scaled_entry(row) for row in self._adopted_scaled_rows(
                            db, method, job_ids=jobs[start:start+500]))
            if added:
                keys = [key for key, _ in added]
                last = next(reversed(entries.values()))[0] if entries else None
                in_order = (keys == sorted(keys) and (last is None or keys[0] > last)
                            and not any(row['job_id'] in entries for _, row in added))
                entries = dict(entries)
                entries.update((row['job_id'], (key, row)) for key, row in added)
                if not in_order:
                    entries = dict(sorted(entries.items(), key=lambda item: item[1][0]))
            self._adopted_scaled[method] = (sequence, entries)
            return {job: row for job, (_, row) in entries.items()}

    def unadopted_preparation_successes(self):
        """Compact, durable inbox of successful preparation receipts."""
        with self._connection() as db:
            return [row['job_id'] for row in db.execute("""
                SELECT job_id FROM jobs WHERE method IN ('PREPARATION:signal','PREPARATION:compile','PREPARATION:audit')
                AND state='ACCEPTED' AND adopted_epoch IS NULL
                AND (json_extract(detail,'$.outcome_status')='PREPARATION_COMPLETE' OR json_extract(detail,'$.outcome_status') IS NULL)
                ORDER BY completed_epoch,job_id""")]

    def preparation_completion_revision(self):
        # This is an advisory poll. Avoid write-connection setup and leave
        # contention to the caller's next polling pass.
        uri = self.path.absolute().as_uri() + '?mode=ro'
        with closing(sqlite3.connect(uri, uri=True, timeout=0)) as db:
            row=db.execute("SELECT sequence FROM events WHERE event IN ('ACCEPT','ADOPT','PREPARATION_RELEASE_REQUEUED',"
                           "'PREPARATION_RETRY_HELD','LOCAL_AUDIT_PILOT_REQUEUED') AND job_id LIKE 'prep-%'"
                           " ORDER BY sequence DESC LIMIT 1").fetchone()
            return row[0] if row else 0

    def has_preparation_successor(self, job_id, provider):
        """Check for a durable audit owner even if a workspace marker was lost."""
        with self._connection() as db:
            return db.execute("""
                SELECT 1 FROM jobs
                WHERE method LIKE 'PREPARATION:%'
                  AND json_extract(request, '$.preparation.provider') = ?
                  AND (state != 'CANCELLED' OR attempt_id IS NOT NULL)
                  AND EXISTS (
                      SELECT 1 FROM json_each(request, '$.preparation.dependencies')
                      WHERE value = ?
                  )
                LIMIT 1
            """, (provider, job_id)).fetchone() is not None

    def completed_preparation_retry(self, job_id, attempt_id):
        with self._connection() as db:
            row = db.execute("""
                SELECT job_id FROM jobs
                WHERE method LIKE 'PREPARATION:%' AND state='ACCEPTED' AND adopted_epoch IS NOT NULL
                  AND json_extract(detail, '$.outcome_status')='PREPARATION_COMPLETE'
                  AND json_extract(request, '$.preparation.supersedes_preparation.job_id')=?
                  AND json_extract(request, '$.preparation.supersedes_preparation.attempt_id')=?
                LIMIT 1
            """, (job_id, attempt_id)).fetchone()
        return row[0] if row is not None else None

    def preparation_retry_successor(self, job_id, attempt_id):
        with self._connection() as db:
            return self._decoded(db.execute(f"""
                SELECT * FROM {self._read_jobs}
                WHERE method LIKE 'PREPARATION:%' AND (state!='CANCELLED' OR attempt_id IS NOT NULL)
                  AND json_extract(request, '$.preparation.supersedes_preparation.job_id')=?
                  AND json_extract(request, '$.preparation.supersedes_preparation.attempt_id')=?
                LIMIT 1
            """, (job_id, attempt_id)).fetchone())

    def failed_preparation_imports(self, *, legacy_h4_owner=None):
        with self._connection() as db:
            return [row[0] for row in db.execute("""
                SELECT job_id FROM jobs WHERE method LIKE 'PREPARATION:%' AND state='ACCEPTED'
                  AND json_extract(detail,'$.outcome_status')='PREPARATION_FAILED'
                  AND (json_extract(detail,'$.failure_phase')='HCHAIN_PROVIDER_IMPORT'
                    OR (? IS NOT NULL AND method IN ('PREPARATION:compile','PREPARATION:audit')
                        AND json_extract(detail,'$.failure_phase')='PROVIDER_RETURN'
                        AND json_extract(request,'$.preparation.provider')='HCHAIN_SCOPED'
                        AND json_extract(request,'$.original_contract.binding.system')='H4'
                        AND json_extract(request,'$.original_contract.scope_owner')=?))
            """,(legacy_h4_owner, legacy_h4_owner))]

    def events(self):
        with self._connection() as db:
            result = []
            for row in db.execute('SELECT * FROM events ORDER BY sequence'):
                detail = json.loads(row['detail'])
                if row['event'] in ('HOST_ELIGIBILITY_UPDATED', 'HOST_ELIGIBILITY_HOLD', 'HOST_ELIGIBILITY_RECHECK_PENDING') and 'eligibility_sha256' in detail:
                    key = detail.pop('eligibility_sha256')
                    payload = db.execute('SELECT compressed FROM eligibility_event_payloads WHERE sha256=?', (key,)).fetchone()
                    if payload is None:
                        raise ValueError('Missing saved eligibility event payload')
                    raw = zlib.decompress(payload[0])
                    if hashlib.sha256(raw).hexdigest() != key:
                        raise ValueError('Saved eligibility event payload differs')
                    detail['eligibility'] = json.loads(raw)
                result.append(dict(row, detail=detail))
            return result

    def technical_retry_charges(self, method):
        with self._connection() as db:
            return self._retry_charges(db, method)

    @staticmethod
    def _retry_totals(db, retries, method=None):
        names = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE tbl_name='events'")}
        if 'events' not in names:
            return {}  # legacy receipts without a retry event ledger

        def totals(source):
            where = '' if method is None else 'WHERE jobs.method=?'
            return dict(db.execute(f"""SELECT jobs.method,COALESCE(sum(json_extract(r.detail,'$.charged')),0)
                FROM ({source}) AS r CROSS JOIN jobs USING(job_id) {where} GROUP BY jobs.method""",
                () if method is None else (method,)))

        if all(index in names for _, index in retries):
            # Iterate only the sparse retry events, then look up each owner.
            # UNION ALL preserves repeated charges, even on the same job.
            source = ' UNION ALL '.join(
                f"SELECT job_id,detail FROM events INDEXED BY {index} WHERE event='{event}'"
                for event, index in retries)
            try:
                return totals(source)
            except sqlite3.OperationalError as exc:
                # An older partial index can have a different predicate.
                if not str(exc).startswith(('no query solution', 'no such index:')):
                    raise
        # Old or interrupted upgrade: at most one event pass per snapshot.
        events = ','.join(f"'{event}'" for event, _ in retries)
        return totals(f"SELECT job_id,detail FROM events WHERE event IN ({events})")

    @staticmethod
    def _retry_charges(db, method):
        retries = _PREPARATION_RETRIES if method.startswith('PREPARATION:') else _Q3_RETRIES
        return JobStore._retry_totals(db, retries, method).get(method, 0)

    @staticmethod
    def _audit_pressure_requeued(db, job_id):
        return db.execute('SELECT 1 FROM events WHERE job_id=? AND event=? LIMIT 1',
                          (job_id, AuditPilot.REQUEUE)).fetchone() is not None

    @staticmethod
    def _counts(db, method, condition=" AND state!='CANCELLED'"):
        current = db.execute("SELECT count(*) FROM jobs WHERE method=? AND json_extract(detail,'$.prior_partition_reuse') IS NOT 1" + condition, (method,)).fetchone()[0]
        spent = JobStore._retry_charges(db, method)
        return current + spent

    def counts(self, method, started_only=False, *, observed_only=False):
        """Reservations plus earlier charged attempts of the same allocation."""
        condition = ' AND assigned_epoch IS NOT NULL' if started_only else " AND state!='CANCELLED'"
        if observed_only:
            condition = " AND (started_epoch IS NOT NULL OR completion_sha256 IS NOT NULL)"
        with self._connection() as db:
            return self._counts(db, method, condition)

    @staticmethod
    def artificial(request):
        route = request.get('route') or {}
        if route.get('kind') == 'preparation':
            return (request.get('preparation') or {}).get('artificial') is True
        if route.get('kind') is not None:
            return route['kind'] == 'artificial'
        return request.get('artificial') is True

    @staticmethod
    def eligible(request, eligibility, host_id=None, host_fingerprints=None, job_id=None, *, request_sha256=None):
        """Validate persistent membership and a fresh, request-specific host report."""
        if eligibility is None:
            return JobStore.artificial(request)
        if eligibility.get('request_sha256') != (request_sha256 or digest(request)):
            raise ValueError('Host eligibility belongs to a different REQUEST')
        allowed = eligibility.get('eligible_host_ids')
        if not isinstance(allowed, list) or any(not isinstance(h, str) or not h for h in allowed):
            raise ValueError('Explicit eligible host IDs required')
        expected_by_host = eligibility.get('host_fingerprints') or {}
        if any(not isinstance(expected_by_host.get(h), str) or not expected_by_host[h] for h in allowed):
            raise ValueError('Every eligible host needs a current-facts fingerprint')
        if host_id is None:
            return bool(allowed)
        if host_id not in allowed:
            return False
        expected = expected_by_host.get(host_id)
        current = (host_fingerprints or {}).get(job_id)
        return isinstance(current, dict) and isinstance(expected, str) and digest(current) == expected

    def preparation_counts(self):
        """One snapshot for all three counters and stages at handoff."""
        result = {stage: dict(reserved=0, assigned=0, launched=0) for stage in ('signal','compile','audit')}
        with self._connection(snapshot=True) as db:
            for method, reserved, assigned, launched in db.execute("""
                    SELECT method, sum(state!='CANCELLED'), count(assigned_epoch),
                           sum(started_epoch IS NOT NULL OR completion_sha256 IS NOT NULL)
                    FROM jobs WHERE method IN ('PREPARATION:signal','PREPARATION:compile','PREPARATION:audit')
                    AND json_extract(detail,'$.prior_partition_reuse') IS NOT 1 GROUP BY method"""):
                result[method[12:]] = dict(reserved=reserved, assigned=assigned, launched=launched)
            charges = self._retry_totals(db, _PREPARATION_RETRIES)
        for stage, counts in result.items():
            extra = charges.get('PREPARATION:'+stage, 0)
            for key in counts:
                counts[key] += extra
        return result

    def preparation_reservations(self):
        with self._connection(snapshot=True) as db:
            reservations = dict(db.execute("""SELECT substr(method,13),count(*) FROM jobs
                WHERE method LIKE 'PREPARATION:%' AND state!='CANCELLED' AND json_extract(detail,'$.prior_partition_reuse') IS NOT 1 GROUP BY method"""))
            for method,charged in self._retry_totals(db, _PREPARATION_RETRIES).items():
                stage = method[12:]
                reservations[stage]=reservations.get(stage,0)+charged
            return reservations

    def reserve(self, method, job_id, request, budget, approved, contract=None, eligibility=None):
        with self._connection(short=True, write=True) as db:
            return self._reserve(db, method, job_id, request, budget, approved, contract, eligibility)

    @staticmethod
    def _preparation_science_key(request, contract):
        preparation = request.get('preparation') or {}
        tagged = preparation.get('scientific_job_sha256')
        if tagged is None or 'required_adapter_commit' in preparation:
            return None
        from .rpe_hchain_science_versions import preparation_science_id
        if tagged != preparation_science_id(request):
            raise ValueError('Preparation scientific job identity differs')
        return digest([tagged, contract])

    @staticmethod
    def _preparation_science_owner(db, key):
        row = db.execute("""SELECT j.job_id FROM preparation_science_owners AS o
                            JOIN jobs AS j ON j.job_id=o.job_id
                            WHERE o.science_id=? AND j.state!='CANCELLED'""", (key,)).fetchone()
        return row['job_id'] if row else None

    def preparation_science_owner(self, request, contract):
        key = self._preparation_science_key(request, contract)
        if key is None:
            return None
        with self._connection() as db:
            return self._preparation_science_owner(db, key)

    def reserve_row(self, **reservation):
        with self._connection(short=True, write=True) as db:
            return self._reserve_row(db, reservation)

    def reserve_many(self, reservations, *, current=None):
        """Reserve independent requests in order, with one durable commit.

        Each reservation still uses the single-request identity, eligibility and
        budget checks. Return its committed row, None (hold), or input error.
        """
        def reserve(db, item):
            if current is None or current(item['job_id']):
                return self._reserve_row(db, item)
            return None

        return self._write_many(reservations, reserve, short=current is None)

    def _reserve_row(self, db, item):
        if not self._reserve(db, **item):
            return None
        return self._decoded(db.execute(f'SELECT * FROM {self._read_jobs} WHERE job_id=?',
                                        (item['job_id'],)).fetchone())

    def _write_many(self, items, operation, *, timings=None, short=True):
        # Savepoints keep malformed/stale individual requests from discarding
        # unrelated valid notifications. I/O/transaction failures still fail
        # the whole group, and no success is returned before the commit.
        results = []
        with self._connection(write=True, claim_timings=timings, short=short) as db:
            for item in items:
                db.execute('SAVEPOINT item')
                try:
                    result = operation(db, item)
                except (ValueError, KeyError, TypeError) as error:
                    db.execute('ROLLBACK TO item')
                    result = error
                db.execute('RELEASE item')
                results.append(result)
        return results

    def _reserve(self, db, method, job_id, request, budget, approved, contract=None, eligibility=None):
        if not isinstance(method, str) or not method or not isinstance(job_id, str) or not job_id:
            raise ValueError('Nonempty method and scientific job_id required')
        if budget not in (None, 'UNLIMITED') and (type(budget) is not int or budget < 0):
            raise ValueError('Budget must be a nonnegative integer or UNLIMITED')
        encoded, request_sha = canonical(request), digest(request)
        encoded_contract = canonical(contract)
        old = db.execute(f'SELECT * FROM {self._read_jobs} WHERE job_id=?', (job_id,)).fetchone()
        if old is not None:
            if (old['method'] != method or old['request_sha256'] != request_sha or
                    old['contract'] != encoded_contract):
                raise ValueError('Scientific job identity/request/contract changed: ' + job_id)
            if old['state'] != 'CANCELLED':
                return True
        # Existing assigned attempts retain their owner for recovery. New
        # real jobs need at least one matching dry-check PASS before they
        # consume a scientific reservation; artificial legacy jobs remain
        # usable without a host registry.
        if not self.eligible(request, eligibility):
            return False
        if not approved:
            return False
        science_key = self._preparation_science_key(request, contract)
        if science_key and self._preparation_science_owner(db, science_key) not in (None, job_id):
            return False
        if budget not in (None, 'UNLIMITED'):
            used = self._counts(db, method)
            if used >= budget:
                return False
        now = time.time()
        persistent,transient=self._eligibility_parts(eligibility)
        if old is None:
            db.execute('''INSERT INTO jobs(job_id,method,request,request_sha256,contract,state,enqueued_epoch,updated_epoch,eligibility)
                          VALUES(?,?,?,?,?,'QUEUED',?,?,?)''',
                       (job_id, method, encoded, request_sha, encoded_contract, now, now, persistent))
        else:
            db.execute("UPDATE jobs SET state='QUEUED',enqueued_epoch=?,updated_epoch=?,eligibility=?,detail=json_remove(detail,'$.cancellation') WHERE job_id=?",
                       (now, now, persistent, job_id))
        self._write_eligibility_ephemeral(db,job_id,transient)
        if science_key:
            db.execute('INSERT OR REPLACE INTO preparation_science_owners VALUES (?,?)', (science_key, job_id))
        self._event(db, job_id, 'RESERVE')
        return True

    def set_eligibility(self, job_id, eligibility, *, retain_queued=False, _db=None):
        """Refresh an unassigned decision, optionally waiting for a fresh proof."""
        if retain_queued and not resume_readiness_pending(eligibility):
            raise ValueError('Only missing current host evidence can retain a resume reservation')
        persistent,transient=self._eligibility_parts(eligibility)
        encoded=canonical(eligibility) if self.split_eligibility else persistent
        columns='state,request,eligibility'
        if self.split_eligibility:columns+=',eligibility_ephemeral'
        query=f'SELECT {columns} FROM {self._read_jobs} WHERE job_id=?'
        def same(raw):
            return (raw['eligibility']==persistent and
                    (not self.split_eligibility or raw['eligibility_ephemeral']==transient))
        def apply(db, raw):
            if raw is None or raw['state']!='QUEUED':return False
            available=self.eligible(json.loads(raw['request']),eligibility)
            state='QUEUED' if available or retain_queued else 'CANCELLED'
            if not same(raw) or raw['state']!=state:
                if raw['eligibility']!=persistent or raw['state']!=state:
                    if state=='CANCELLED':
                        db.execute("UPDATE jobs SET eligibility=?,state=?,updated_epoch=?,"
                                   "detail=json_set(detail,'$.cancellation',json(?)) WHERE job_id=?",
                                   (persistent,state,time.time(),canonical(dict(reason='HOST_ELIGIBILITY_HOLD')),job_id))
                    else:
                        db.execute('UPDATE jobs SET eligibility=?,state=?,updated_epoch=? WHERE job_id=?',(persistent,state,time.time(),job_id))
                if self.split_eligibility and raw['eligibility_ephemeral']!=transient:
                    self._write_eligibility_ephemeral(db,job_id,transient)
                data=encoded.encode();key=hashlib.sha256(data).hexdigest()
                # Repeated host decisions already have a lossless event
                # payload; do not compress the same bytes again.
                if not db.execute('SELECT 1 FROM eligibility_event_payloads WHERE sha256=?',(key,)).fetchone():
                    db.execute('INSERT INTO eligibility_event_payloads VALUES (?,?)',(key,zlib.compress(data,level=1)))
                self._event(db,job_id,'HOST_ELIGIBILITY_UPDATED' if available else
                    'HOST_ELIGIBILITY_RECHECK_PENDING' if retain_queued else 'HOST_ELIGIBILITY_HOLD',dict(eligibility_sha256=key))
            return available

        with (self._connection() if _db is None else nullcontext(_db)) as db:
            raw=db.execute(query,(job_id,)).fetchone()
            if raw is None or raw['state']!='QUEUED':return False
            # The usual unchanged decision requires no write transaction.
            if same(raw):return self.eligible(json.loads(raw['request']),eligibility)
            if _db is not None:
                return apply(db, raw)
            # Upgrade on the same connection and re-read under the write
            # lock; another process may have claimed/cancelled the job.
            with db:
                db.execute('BEGIN IMMEDIATE')
                return apply(db, db.execute(query,(job_id,)).fetchone())

    def set_eligibility_many(self, decisions, *, current=None, preserve_prelaunch_recovery=False):
        """Refresh a bounded readiness batch in one durable transaction."""
        if not decisions:
            return {}
        with self._connection(write=True) as db:
            if preserve_prelaunch_recovery:
                protected = {row[0] for row in db.execute(
                    "SELECT job_id FROM jobs WHERE job_id IN (SELECT value FROM json_each(?)) "
                    "AND json_extract(detail, '$.prelaunch_recovery')=1", (json.dumps(list(decisions)),))}
                decisions = {job: decision for job, decision in decisions.items() if job not in protected}
            return {job:self.set_eligibility(job,decision,_db=db) for job,decision in decisions.items()
                    if current is None or current(job)}

    def cancel(self, method, job_id, *, cancellation=None):
        with self._connection(short=True, write=True) as db:
            old = db.execute('SELECT method,state,detail FROM jobs WHERE job_id=?', (job_id,)).fetchone()
            if old is None:
                return False
            if old['method'] != method:
                raise ValueError('Job method changed')
            if old['state'] != 'QUEUED':
                return False
            cancellation=dict(cancellation or {})
            cancellation.setdefault('reason','UNSTARTED_RESERVATION_RETIRED')
            detail = json.loads(old['detail'])
            detail['cancellation'] = cancellation
            db.execute("UPDATE jobs SET state='CANCELLED',updated_epoch=?,detail=? WHERE job_id=?",
                       (time.time(), canonical(detail), job_id))
            self._event(db, job_id, 'CANCEL_QUEUED', {'cancellation': cancellation})
            return True

    def claim(self, host_id, slots, cached_prefixes=(), allowed_jobs=None, host_fingerprints=None, *,
              assignment_detail=None, assignment_details=None, expected=None, expected_owners=None, timings=None,
              connection=None, offer_deadline=None, before_commit=None, offer_requests=None):
        if not isinstance(host_id, str) or not host_id:
            raise ValueError('Nonempty host_id required')
        if type(slots) is not int or slots < 0:
            raise ValueError('Nonnegative free slots required')
        if slots == 0:
            return []
        current_owners = None
        new_owners = []
        transaction = (self._connection(write=True, claim_timings=timings, short=before_commit is None) if connection is None
                       else self._transaction(connection, write=True, claim_timings=timings))
        with transaction as db:
            if offer_deadline is not None and time.monotonic() >= offer_deadline:
                # BEGIN may have waited behind another SQLite writer.
                return []
            if expected_owners is not None:
                current_owners = [dict(row) for row in db.execute(_OWNED_ROWS_SQL + ' ORDER BY rowid')]
                if not self._owner_plan_still_fits(current_owners, expected_owners):
                    revision = db.execute('SELECT coalesce(max(sequence),0) FROM events').fetchone()[0]
                    self._remember_owned_rows(revision, current_owners)
                    if timings is not None:
                        timings['ownership_snapshot_changed'] = True
                    return []
            if allowed_jobs is None:
                queued = {row['job_id']: row for row in db.execute(
                    f"SELECT * FROM {self._read_jobs} WHERE state='QUEUED' ORDER BY enqueued_epoch,job_id")}
                order = list(queued)
            else:
                order = list(dict.fromkeys(allowed_jobs))
                queued = {row['job_id']: row for row in db.execute(
                    f"SELECT * FROM {self._read_jobs} WHERE state='QUEUED' AND job_id IN (SELECT value FROM json_each(?))",
                    (json.dumps(order),))}
            selected = []
            for job_id in order:
                if offer_deadline is not None and time.monotonic() >= offer_deadline:
                    break
                if job_id not in queued:
                    continue
                # Only share a decoded request when its canonical bytes
                # exactly match this transaction. All mutable fields and the
                # worker proof below are read again for the actual claim.
                request = offer_requests.get(job_id) if offer_requests is not None else None
                request_sha = None
                if request is not None:
                    raw = queued[job_id]['request']
                    encoded = canonical(request)
                    if encoded != raw:
                        # Old ledgers may use different JSON whitespace.
                        request = json.loads(raw)
                        if canonical(request) != encoded:
                            continue
                    request_sha = hashlib.sha256(encoded.encode()).hexdigest()
                    if request_sha != queued[job_id]['request_sha256']:
                        continue
                row = self._decoded(queued[job_id], request=request)
                if expected is not None and expected.get(job_id) != (row['request_sha256'],row['eligibility'],row['detail']):
                    continue  # the resource plan belongs to the earlier exact snapshot
                contract = row.get('contract')
                dependencies = contract.get('dependencies', []) if isinstance(contract, dict) else []
                if any((lambda value: value is None or value['state'] != 'ACCEPTED')(
                        db.execute('SELECT state FROM jobs WHERE job_id=?', (dependency,)).fetchone())
                        for dependency in dependencies):
                    continue
                if not self.eligible(row['request'], row['eligibility'], host_id, host_fingerprints, job_id,
                                     request_sha256=request_sha):
                    continue
                exact = getattr(self, 'preparation_exact_stages', ())
                if exact and (spec := row['request'].get('preparation')) and spec.get('stage') in exact:
                    from .rpe_hchain_science_versions import compatible_preparation
                    profiles = (row['eligibility'] or {}).get('execution_profiles') or {}
                    if spec.get('output_versions') and not compatible_preparation(
                            spec, profiles.get(host_id, {}).get('preparation_adapter_manifest'), exact=True):
                        continue
                now, attempt = time.time(), uuid.uuid4().hex
                detail = dict(row['detail'])
                detail.pop('pbs_launch_resources',None)  # a new attempt never inherits an old launch envelope
                detail.pop('pbs_rollover_guard',None)
                if assignment_detail is not None: detail.update(assignment_detail)
                if assignment_details is not None: detail.update(assignment_details.get(job_id, {}))
                if detail.get(AuditPilot.UNIFIED) is True:
                    launch = detail.get(AuditPilot.LIVE_LAUNCH) or {}
                    if (host_id != 'local' or detail.get(AuditPilot.ASSIGNED) is not True
                            or not AuditPilot.request_allows_pressure_stop(row['request'], contract)
                            or type(launch.get('free_bytes')) is not int or type(launch.get('occupied')) is not int):
                        continue
                elif detail.get(AuditPilot.ASSIGNED) is True and (row['method'] != AuditPilot.AUDIT
                        or detail.get(AuditPilot.NORMAL_RETRY) or self._audit_pressure_requeued(db, job_id)):
                    continue
                serialized_detail = canonical(detail)
                if offer_deadline is not None and time.monotonic() >= offer_deadline:
                    break  # Any earlier selections still commit with their owners.
                db.execute("UPDATE jobs SET state='ASSIGNED',host_id=?,attempt_id=?,assigned_epoch=?,updated_epoch=?,detail=? WHERE job_id=?",
                           (host_id, attempt, now, now, serialized_detail, job_id))
                self._event(db, job_id, 'ASSIGN', dict(host_id=host_id, attempt_id=attempt))
                # The row was read and fully validated in this same write
                # transaction. Only these columns changed; return the exact
                # committed representation without decoding the REQUEST twice.
                row.update(state='ASSIGNED', host_id=host_id, attempt_id=attempt,
                           assigned_epoch=now, updated_epoch=now, detail=json.loads(serialized_detail))
                selected.append(row)
                if current_owners is not None:
                    new_owners.append({field: (serialized_detail if field == 'detail' else row[field])
                                       for field in _OWNED_FIELDS})
                if len(selected) >= slots:
                    break
            if current_owners is not None:
                revision = db.execute('SELECT coalesce(max(sequence),0) FROM events').fetchone()[0]
            if selected and before_commit is not None and not before_commit(selected):
                db.rollback()
                return []
        if current_owners is not None:
            self._remember_owned_rows(revision, (*current_owners, *new_owners), claimed=selected)
        return selected

    def _owned(self,db, host_id, job_id, attempt_id):
        row = db.execute(f'SELECT * FROM {self._read_jobs} WHERE job_id=?', (job_id,)).fetchone()
        if row is None or not attempt_id or row['host_id'] != host_id or row['attempt_id'] != attempt_id:
            raise ValueError('Unknown job or different execution host/attempt')
        return row

    def update(self, host_id, job_id, attempt_id, state, detail=None):
        if state not in _TRANSITIONS:
            raise ValueError('Unsupported worker state: ' + str(state))
        with self._connection(short=True, write=True) as db:
            old = self._owned(db, host_id, job_id, attempt_id)
            return self._decoded(self._update_worker_row(db, old, state, detail))

    def report_worker_state(self, host_id, report):
        """Validate a worker report and apply the transition in one transaction."""
        with self._connection(short=True, write=True) as db:
            return self._report_worker_state(db, host_id, report)

    def report_worker_states(self, reports):
        """Apply independent worker reports in one transaction, preserving dispositions."""
        return self._write_many(reports, lambda db, pair: self._report_worker_state(db, *pair))

    def _report_worker_state(self, db, host_id, report):
        old = db.execute(
            'SELECT job_id,method,host_id,attempt_id,request_sha256,state,detail,'
            'assigned_epoch,started_epoch,updated_epoch,completion_sha256 FROM jobs WHERE job_id=?',
            (report['job_id'],)).fetchone()
        if (old is None or not report['attempt_id']
                or (host_id, report['attempt_id']) != (old['host_id'], old['attempt_id'])
                or report.get('request_sha256', old['request_sha256']) != old['request_sha256']):
            return None
        row = old
        if old['state'] != 'ACCEPTED':
            state = report['state']
            if state not in _TRANSITIONS:
                raise ValueError('Unsupported worker state: ' + str(state))
            row = self._update_worker_row(db, old, state, report.get('detail'))
        return dict(row, detail=json.loads(row['detail']))

    def _update_worker_row(self, db, old, state, detail):
        if state != old['state'] and state not in _TRANSITIONS.get(old['state'], set()):
            raise ValueError('Worker state regression: ' + old['state'] + ' -> ' + state)
        now = time.time()
        started = old['started_epoch']
        if started is None and state in ('STARTING', 'RUNNING', 'COMPLETED_PENDING_TRANSFER'):
            started = now
        previous = json.loads(old['detail'])
        if state == old['state'] == 'UNKNOWN':
            # A later explicit STOP must not be lost just because an older
            # report included a technical exit proof. Conversely an ordinary
            # stale UNKNOWN report must not clear a current STOP.
            from .rpe_q3_recovery import retry_blocked_by_detail
            q3=not old['method'].startswith('PREPARATION:')
            if q3 and retry_blocked_by_detail(previous):
                # A STOP can be reported before the supervisor has reaped its
                # process. Preserve the STOP and accept its later exact exit.
                exit_proof = (detail or {}).get('pbs_attempt_exit') or {}
                released = ((detail or {}).get('resource_released') is True
                            and exit_proof.get('operator_stop') is True and exit_proof.get('session_ended') is True
                            and all(exit_proof.get(key) == old[key] for key in ('job_id','attempt_id','request_sha256')))
                detail = dict(previous, resource_released=True, pbs_attempt_exit=exit_proof) if released else previous
            elif not (q3 and retry_blocked_by_detail(detail)):
                for field in ('prelaunch_rejection', 'pbs_admission_exit', 'pbs_attempt_exit', 'technical_q3_exit', AuditPilot.ENDED):
                    if previous.get(field) and not (detail or {}).get(field):
                        detail = previous  # an older poll cannot discard a verified exit
                        break
        # Preserve the exact operational envelope while replay is still
        # possible. A worker's status detail is not a new assignment.
        detail = dict(detail or {})
        for pilot_field in (AuditPilot.ASSIGNED, AuditPilot.NORMAL_RETRY, AuditPilot.UNIFIED,
                            AuditPilot.LIVE_LAUNCH, AuditPilot.LIVE_RETRY):
            detail.pop(pilot_field,None)
        if previous.get(AuditPilot.ASSIGNED) is not True:
            detail.pop(AuditPilot.ENDED,None)
        if state==old['state']=='UNKNOWN' and 'preparation_retry_hold' in previous:
            detail['preparation_retry_hold']=previous['preparation_retry_hold']
        if 'preparation_workload' in previous:
            # The controller and worker must account for the same immutable
            # workload class for the entire owned attempt, not only replay.
            detail['preparation_workload'] = previous['preparation_workload']
        for field in ('pbs_launch_resources', 'pbs_allocation_token', 'storage_reservation_bytes',
                      AuditPilot.ASSIGNED, AuditPilot.NORMAL_RETRY, AuditPilot.UNIFIED,
                      AuditPilot.LIVE_LAUNCH, AuditPilot.LIVE_RETRY):
            if field in previous:
                detail[field] = previous[field]
        value = canonical(detail)
        if state == old['state'] and value == old['detail'] and started == old['started_epoch']:
            return dict(old)
        db.execute('UPDATE jobs SET state=?,detail=?,updated_epoch=?,started_epoch=? WHERE job_id=?',
                   (state, value, now, started, old['job_id']))
        if state != old['state'] or value != old['detail']:
            self._event(db, old['job_id'], state, detail)
        return dict(old, state=state, detail=value, updated_epoch=now, started_epoch=started)

    def complete(self, host_id, job_id, attempt_id, request_sha256, files):
        """Commit validated transferred artifacts exactly once.

        The caller must durably install and validate artifacts before this
        transaction.  Identical retransmissions return ``duplicate=True``;
        changed data under the same attempt is rejected.
        """
        return self.complete_hashed(host_id, job_id, attempt_id, request_sha256, digest(files))

    def complete_hashed(self, host_id, job_id, attempt_id, request_sha256, completion_sha, *, outcome_status=None,
                        failure_phase=None, preparation_retry_reason=None, timings=None):
        """Commit a receipt whose bytes the controller already validated and hashed."""
        with self._connection(short=True, write=True, claim_timings=timings) as db:
            return self._complete_hashed(db, host_id, job_id, attempt_id, request_sha256, completion_sha,
                outcome_status=outcome_status, failure_phase=failure_phase,
                preparation_retry_reason=preparation_retry_reason)

    def complete_hashed_many(self, receipts, *, timings=None):
        """Commit independently verified receipts together, checking each owner again."""
        return self._write_many(receipts, lambda db, receipt: self._complete_hashed(db, **receipt), timings=timings)

    def _complete_hashed(self, db, host_id, job_id, attempt_id, request_sha256, completion_sha, *,
                         outcome_status=None, failure_phase=None, preparation_retry_reason=None):
        old = self._owned(db, host_id, job_id, attempt_id)
        if old['request_sha256'] != request_sha256:
            raise ValueError('Completion request hash mismatch')
        if old['state'] == 'ACCEPTED':
            if old['completion_sha256'] != completion_sha:
                raise ValueError('Duplicate completion changed artifacts')
            return self._decoded(old), True
        if old['state'] not in _TRANSITIONS:
            raise ValueError('Completion has no assigned attempt')
        now = time.time()
        detail = json.loads(old['detail'])
        if old['method'].startswith('PREPARATION:'):
            # A previously held UNKNOWN can still be collected later.
            # Its new validated receipt supersedes the old hold, while
            # the original diagnostic event remains in the ledger.
            detail.pop('preparation_retry_hold',None)
        if outcome_status is not None:
            detail['outcome_status'] = outcome_status
        if failure_phase is not None:
            detail['failure_phase'] = failure_phase
        if preparation_retry_reason is not None:
            if not old['method'].startswith('PREPARATION:') or outcome_status!='PREPARATION_FAILED':
                raise ValueError('Preparation retry requires a failed preparation receipt')
            detail['preparation_retry_reason']=preparation_retry_reason
        db.execute("UPDATE jobs SET state='ACCEPTED',completion_sha256=?,completed_epoch=?,updated_epoch=?,detail=? WHERE job_id=?",
                   (completion_sha, now, now, canonical(detail), job_id))
        self._event(db, job_id, 'ACCEPT', dict(host_id=host_id, attempt_id=attempt_id))
        return self._decoded(db.execute(f'SELECT * FROM {self._read_jobs} WHERE job_id=?', (job_id,)).fetchone()), False

    def import_partition_preparation(self, job_id, method, request, contract, origin, *, resume=False):
        """Register an exact previously accepted preparation, including on retry."""
        if (not method.startswith('PREPARATION:') or request.get('request_id') != job_id
                or origin.get('request_sha256') != digest(request) or origin.get('contract') != contract
                or not origin.get('attempt_id') or not origin.get('completion_sha256')):
            return False
        detail = canonical(dict(prior_partition_reuse=True, origin=origin))
        with self._connection(write=True) as db:
            existing = db.execute("""SELECT state,method,request_sha256,completion_sha256,detail
                                    FROM jobs WHERE job_id=?""", (job_id,)).fetchone()
            if existing is not None:
                return resume and tuple(existing) == ('ACCEPTED', method, origin['request_sha256'],
                                           origin['completion_sha256'], detail)
            science_key = self._preparation_science_key(request, contract)
            if science_key and self._preparation_science_owner(db, science_key):
                return False  # never replace an existing attempt or STOP
            now = time.time()
            db.execute("""INSERT INTO jobs(job_id,method,request,request_sha256,contract,state,host_id,
                attempt_id,enqueued_epoch,completed_epoch,updated_epoch,detail,completion_sha256)
                VALUES(?,?,?,?,?,'ACCEPTED',?,?,?,?,?,?,?)""",
                (job_id,method,canonical(request),origin['request_sha256'],canonical(contract),
                 origin['host_id'],origin['attempt_id'],now,now,now,detail,origin['completion_sha256']))
            self._event(db,job_id,'REUSE_PARTITION_PREPARATION',origin)
            if science_key:
                db.execute('INSERT OR REPLACE INTO preparation_science_owners VALUES (?,?)', (science_key, job_id))
            return True

    def adopt(self, job_id, *, summary=None, scaled_cycle_boundary=False):
        with self._connection(short=True, write=True) as db:
            old = db.execute('SELECT state,adopted_epoch,detail FROM jobs WHERE job_id=?', (job_id,)).fetchone()
            if old is None or old['state'] != 'ACCEPTED':
                raise ValueError('Only an accepted result can be adopted')
            if json.loads(old['detail']).get('preparation_retry_reason') is not None:
                raise ValueError('Preparation has a pending technical retry')
            if old['adopted_epoch'] is not None:
                return False
            if scaled_cycle_boundary:
                db.execute("UPDATE jobs SET adopted_epoch=?,detail=json_set(detail,'$.scaled_cycle_boundary',1) "
                           "WHERE job_id=?", (time.time(), job_id))
            else:
                db.execute('UPDATE jobs SET adopted_epoch=? WHERE job_id=?', (time.time(), job_id))
            self._event(db, job_id, 'ADOPT', {'accepted_summary':summary} if summary is not None else None)
            return True
