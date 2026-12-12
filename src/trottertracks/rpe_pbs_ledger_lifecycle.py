"""Move the independent PBS queue under the existing part ownership lock."""
from contextlib import ExitStack, closing, contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import sqlite3
import tempfile
import time

from .rpe_pbs_ledger import (
    JOURNAL_NAME, KEEPER_LEDGER_ENV, LEDGER_PROTOCOL, LOCATION_SCHEMA, QUEUE_NAME, LedgerUnavailable, journal_options,
    local_clock_id, local_ledger_path, read_ledger_location, write_ledger_location,
)
from .rpe_pbs_ledger_journal import LedgerJournal, _fsync_directory, replay_journal, sequences


def _read(path):
    return json.loads(path.read_bytes())


def _same_job(location):
    import socket

    return (location['pbs_job_id'] == os.environ.get('PBS_JOBID')
            and location['clock_id'] == local_clock_id()
            and location['hostname'] == socket.gethostname())


def _parts_paths(part):
    distributed = part/'distributed'
    return distributed, distributed/QUEUE_NAME


def _file_identity(path):
    info = path.stat()
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns


def _copy_file(source, destination):
    """Copy once, binding exactly the bytes copied and transferred."""
    before = _file_identity(source)
    sha = hashlib.sha256()
    size = 0
    with source.open('rb') as src, destination.open('wb') as dst:
        while block := src.read(1024**2):
            dst.write(block)
            sha.update(block)
            size += len(block)
        dst.flush()
        os.fsync(dst.fileno())
    if size != before[2] or _file_identity(source) != before:
        raise LedgerUnavailable(f'Queue changed during its checkpoint copy: {source}')
    return size, sha.hexdigest()


def _checkpoint_file(distributed, sha):
    return distributed/f'LEDGER_CHECKPOINT.{sha}.sqlite3'


def _existing_checkpoint(distributed, shared, location):
    saved = _checkpoint_file(distributed, location['checkpoint_sha256'])
    # Older, stopped layouts may only have the canonical checkpoint.
    return saved if saved.is_file() else shared


def _link_or_reuse_checkpoint(source, archive):
    try:
        os.link(source, archive)
    except FileExistsError:
        if not source.samefile(archive):
            with archive.open('rb') as stream:
                sha = hashlib.file_digest(stream, 'sha256').hexdigest()
            if archive.name != _checkpoint_file(archive.parent, sha).name:
                raise ValueError('An existing PBS ledger checkpoint disagrees with its identity')


def _checkpoint_wal(path):
    """Fold a stopped queue's WAL in before copying the base file."""
    if not any(path.with_name(path.name+suffix).is_file() and
               path.with_name(path.name+suffix).stat().st_size for suffix in ('-wal', '-journal')):
        return
    with closing(sqlite3.connect(path, timeout=2, isolation_level=None)) as db:
        status = db.execute('PRAGMA wal_checkpoint(TRUNCATE)').fetchone()
        if status[0] or (path.with_name(path.name+'-journal').is_file()
                         and path.with_name(path.name+'-journal').stat().st_size):
            raise LedgerUnavailable(f'Queue still has a live SQLite journal: {path}')


@contextmanager
def _idle_part(part):
    """Keep the old controller/poller from overlapping a location transition."""
    from .rpe_pbs_file_pack import local_live_owner

    with ExitStack() as stack:
        for name in ('FAST_DRIVER.lock', 'worker/WORKER.lock'):
            try:
                lock = stack.enter_context((part/name).open('r+b'))
            except FileNotFoundError:
                continue
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise LedgerUnavailable(f'Old PBS process still holds {part/name}') from error
        if local_live_owner(part):
            raise LedgerUnavailable(f'Old PBS controller still runs: {part}')
        yield


def _session_is_ended(allocation, job):
    try:
        start = _read(allocation/'SESSION_START.json')
        end = _read(allocation/'SESSION_END.json')
    except FileNotFoundError:
        return False
    return (start.get('job_id') == job and end.get('reason') in ('WORKER_EXIT', 'WORKER_ERROR')
            and type(end.get('returncode')) is int
            and (end['reason'] == 'WORKER_EXIT') == (end['returncode'] == 0))


def _old_owner_is_ended(part, location):
    from .rpe_pbs_offline import poller_allocation_ended

    session = location.get('session')
    if session is None:
        return False
    allocation = part.parents[2]/'allocations'/session
    try:
        return poller_allocation_ended(allocation, location['pbs_job_id'])
    except FileNotFoundError:
        return False


def _remove_old_checkpoint_state(distributed, archive=None):
    for previous in distributed.glob('LEDGER_CHECKPOINT.*.sqlite3'):
        if previous != archive:
            previous.unlink(missing_ok=True)
    journal = distributed/JOURNAL_NAME
    if journal.is_dir():
        for generation in journal.iterdir():
            if not generation.is_symlink() and generation.is_dir() and generation.name.isdecimal():
                shutil.rmtree(generation)
        _fsync_directory(journal)
    _fsync_directory(distributed)


def _drop_journal_triggers(db):
    triggers = db.execute("""SELECT name FROM sqlite_master WHERE type='trigger'
                             AND (name GLOB 'ledger_outbox_*' OR name='ledger_immutable_job_request')""").fetchall()
    for (name,) in triggers:
        db.execute('DROP TRIGGER "' + name.replace('"', '""') + '"')


def _flush_local(local, distributed, location):
    if not local.is_file() or local.is_symlink():
        raise LedgerUnavailable(f'The active local queue is missing or invalid: {local}')
    journal = LedgerJournal(local, distributed, location)
    journal.sync()
    with closing(sqlite3.connect(local, timeout=2)) as db:
        durable, high = sequences(db)
        if durable != high:
            raise LedgerUnavailable(f'Queue writes are still pending: {local}')
    return durable


def open_local_ledger(part, allocation, options):
    """Prepare or reattach the local ledger while OWNER.lock is held."""
    import socket
    from .rpe_q3_store import JobStore

    part, allocation = Path(part), Path(allocation)
    options = journal_options(options)
    job = os.environ.get('PBS_JOBID')
    if (os.environ.get(KEEPER_LEDGER_ENV) != str(LEDGER_PROTOCOL)
            or _read(allocation/'SESSION_START.json').get('job_id') != job
            or allocation.parent != part.parents[2]/'allocations'):
        raise LedgerUnavailable('The active keeper/gateway has no local ledger capability')
    local = local_ledger_path(part, job)
    if not local.parents[3].is_dir():
        raise LedgerUnavailable(f'PBS job scratch is missing: {local.parents[3]}')
    distributed, shared = _parts_paths(part)
    with _idle_part(part):
        location = read_ledger_location(part, retry=True)
        generation = 1 if location is None else location['generation'] + 1
        identity = dict(schema=LOCATION_SCHEMA, mode='LOCAL', state='ACTIVE',
                        hostname=socket.gethostname(), clock_id=local_clock_id(), pbs_job_id=job,
                        local_path=str(local), generation=generation, journal_directory=JOURNAL_NAME,
                        journal_options=options, session=allocation.name)
        if location and location['mode'] == 'LOCAL' and location['state'] == 'ACTIVE':
            if _same_job(location):
                previous = location.get('session')
                if previous != allocation.name and (previous is None or
                        not _session_is_ended(allocation.parent/previous, location['pbs_job_id'])):
                    raise LedgerUnavailable('The original keeper session has not ended')
                if local.is_file():
                    _flush_local(local, distributed, location)
                    if previous == allocation.name:
                        return location
                    record = dict(location, **identity, updated_epoch=time.time())
                    write_ledger_location(part, record)
                    return record
            elif not _old_owner_is_ended(part, location):
                raise LedgerUnavailable('The previous PBS allocation has no positive scheduler-end receipt')

        local.parent.mkdir(parents=True, exist_ok=True)
        distributed.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='.ledger-open-', dir=local.parent) as scratch:
            candidate = Path(scratch)/QUEUE_NAME
            if location and location['mode'] == 'LOCAL':
                source = _existing_checkpoint(distributed, shared, location)
                sequence = location['checkpoint_sequence']
                checkpoint = _copy_file(source, candidate)
                if checkpoint != (location['checkpoint_bytes'], location['checkpoint_sha256']):
                    raise ValueError('Saved PBS ledger checkpoint differs from its location')
            else:
                if not shared.is_file():
                    JobStore(shared).close_connections()
                _checkpoint_wal(shared)
                checkpoint = _copy_file(shared, candidate)
                with closing(sqlite3.connect(candidate, isolation_level=None)) as db:
                    has_state = db.execute("SELECT 1 FROM sqlite_master WHERE name='ledger_journal_state'").fetchone()
                    sequence = sequences(db)[0] if has_state else 0
                # The canonical name can change before the subsequent ENDED
                # location is published. Retain the active base by identity.
                _link_or_reuse_checkpoint(shared, _checkpoint_file(distributed, checkpoint[1]))
                _fsync_directory(distributed)
            record = dict(identity, checkpoint_sequence=sequence, checkpoint_bytes=checkpoint[0],
                          checkpoint_sha256=checkpoint[1], updated_epoch=time.time())
            JobStore(candidate).close_connections()
            journal = LedgerJournal(candidate, distributed, record)
            with closing(sqlite3.connect(candidate, timeout=2, isolation_level=None)) as db:
                journal.initialize(db, sequence)
                if location and location['mode'] == 'LOCAL':
                    replay_journal(db, distributed/JOURNAL_NAME, checkpoint_sequence=sequence)
                db.execute('PRAGMA wal_checkpoint(TRUNCATE)')
                db.execute('PRAGMA journal_mode=DELETE')
            for suffix in ('-wal', '-shm', '-journal'):
                local.with_name(local.name+suffix).unlink(missing_ok=True)
            candidate.replace(local)
            _fsync_directory(local.parent)
            write_ledger_location(part, record)
            return record


def close_local_ledger(part, *, nfs=False):
    """Drain and publish the final checkpoint while OWNER.lock is held."""
    part = Path(part)
    location = read_ledger_location(part, retry=True)
    if location is None or location['mode'] != 'LOCAL':
        return
    distributed, shared = _parts_paths(part)
    if location['state'] == 'ENDED':
        with _idle_part(part):
            archive = _checkpoint_file(distributed, location['checkpoint_sha256'])
            if nfs:
                record = dict(location, mode='NFS', local_path=None, updated_epoch=time.time())
                write_ledger_location(part, record)
            _remove_old_checkpoint_state(distributed, None if nfs else archive)
        return
    if not _same_job(location):
        raise LedgerUnavailable('Only the owner can save an active PBS ledger')
    local = Path(location['local_path'])
    with _idle_part(part):
        sequence = _flush_local(local, distributed, location)
        with tempfile.TemporaryDirectory(prefix='.ledger-close-', dir=local.parent) as scratch:
            clean = Path(scratch)/QUEUE_NAME
            with closing(sqlite3.connect(local, timeout=2)) as old, closing(sqlite3.connect(clean, timeout=2)) as new:
                old.backup(new)
                _drop_journal_triggers(new)
                new.commit()
                new.execute('PRAGMA journal_mode=DELETE')
            _publish_checkpoint(part, location, clean, sequence, nfs=nfs)


def _publish_checkpoint(part, location, clean, sequence, *, nfs=False):
    distributed, shared = _parts_paths(part)
    with tempfile.NamedTemporaryFile(dir=distributed, prefix='.checkpoint-', delete=False) as stream:
        temporary = Path(stream.name)
    try:
        size, sha = _copy_file(clean, temporary)
        archive = _checkpoint_file(distributed, sha)
        _link_or_reuse_checkpoint(temporary, archive)
        # Retain the previous ACTIVE base alias until the new location is durable.
        temporary.replace(shared)
        _fsync_directory(distributed)
        record = dict(location, state='ENDED', mode='NFS' if nfs else 'LOCAL',
                      local_path=None if nfs else location['local_path'], checkpoint_sequence=sequence,
                      checkpoint_bytes=size, checkpoint_sha256=sha, updated_epoch=time.time())
        write_ledger_location(part, record)
        _remove_old_checkpoint_state(distributed, None if nfs else archive)
    finally:
        temporary.unlink(missing_ok=True)


def drain_local_journal(part, location):
    """Same-reservation handoff preserves the database and drains its outbox."""
    if not _same_job(location):
        raise LedgerUnavailable('Only the owner can drain an active PBS ledger')
    distributed, _ = _parts_paths(part)
    with _idle_part(part):
        _flush_local(Path(location['local_path']), distributed, location)


def recover_dead_ledger(part, location):
    """Seal an independently proved dead owner's base plus shared journal."""
    from . import rpe_pbs_ledger

    if not _old_owner_is_ended(part, location):
        raise LedgerUnavailable('The previous PBS allocation has no positive scheduler-end receipt')
    scratch_root = rpe_pbs_ledger.PBS_SCRATCH_ROOT/f"pbs.{os.environ['PBS_JOBID']}"
    distributed, shared = _parts_paths(part)
    with _idle_part(part), tempfile.TemporaryDirectory(prefix='.ledger-replay-', dir=scratch_root) as scratch:
        clean = Path(scratch)/QUEUE_NAME
        saved = _existing_checkpoint(distributed, shared, location)
        if _copy_file(saved, clean) != (location['checkpoint_bytes'], location['checkpoint_sha256']):
            raise ValueError('Saved PBS ledger checkpoint differs from its location')
        journal = LedgerJournal(clean, distributed, location)
        with closing(sqlite3.connect(clean, timeout=2, isolation_level=None)) as db:
            journal.initialize(db, location['checkpoint_sequence'])
            sequence = replay_journal(db, distributed/JOURNAL_NAME,
                                      checkpoint_sequence=location['checkpoint_sequence'])
            _drop_journal_triggers(db)
            db.execute('PRAGMA journal_mode=DELETE')
        _publish_checkpoint(part, location, clean, sequence)
