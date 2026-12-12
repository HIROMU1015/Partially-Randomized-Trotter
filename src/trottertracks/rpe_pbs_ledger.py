"""Locate an independent PBS part's queue without opening a stale checkpoint."""
import errno
from functools import cache
import json
import math
import os
from pathlib import Path
import re
import socket
import stat
import tempfile
import time


LOCATION_NAME = 'LEDGER_LOCATION.json'
LOCATION_SCHEMA = 1
QUEUE_NAME = 'QUEUE.sqlite3'
JOURNAL_NAME = 'LEDGER_JOURNAL'
LEDGER_PROTOCOL = 1
KEEPER_LEDGER_ENV = 'RPE_PBS_LEDGER_PROTOCOL'
PBS_SCRATCH_ROOT = Path('/var/tmp')


JOURNAL_OPTIONS = {
    'journal_interval_seconds': 1.0,
    'journal_update_columns': 'changed',
}
TRANSIENT_LOCATION_ERRORS = {errno.EAGAIN, errno.EBUSY, errno.EINTR, errno.EIO,
                             errno.ESTALE, errno.ETIMEDOUT, errno.ENETDOWN, errno.ENETUNREACH,
                             errno.EREMOTEIO, errno.ECONNRESET, errno.ENOTCONN}


def journal_options(options):
    if not isinstance(options, dict) or options.keys() - JOURNAL_OPTIONS.keys():
        raise ValueError('Unknown PBS ledger journal option')
    settings = JOURNAL_OPTIONS | options
    interval = settings['journal_interval_seconds']
    if (type(interval) not in (int, float) or not 0 < interval < math.inf
            or settings['journal_update_columns'] != 'changed'):
        raise ValueError('Invalid PBS ledger journal interval or update-column setting')
    return settings


class LedgerLocationBusy(BlockingIOError):
    """Retry access after a transient shared-filesystem location error."""


class LedgerUnavailable(BlockingIOError):
    """The current queue cannot be opened from this process."""


@cache
def local_clock_id():
    """The same boot-scoped clock domain used by Q3 and PBS session records."""
    boot_id = Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    return f'{socket.gethostname()}:{boot_id}'


def local_ledger_path(part, job_id):
    part = Path(part)
    if (not isinstance(job_id, str) or not re.fullmatch(r'[0-9][A-Za-z0-9_.-]*', job_id)
            or len(part.parents) < 3 or part.parent.name != 'parts'
            or part.parents[1].name != 'independent-search'
            or part.parents[2].name in ('', '..') or part.name in ('', '..')):
        raise ValueError('Expected an independent PBS part and its PBS job ID')
    return PBS_SCRATCH_ROOT / f'pbs.{job_id}' / 'rpe-ledger' / part.parents[2].name / part.name / QUEUE_NAME


def _validate_location(part, record):
    if (not isinstance(record, dict) or type(record.get('schema')) is not int
            or record['schema'] != LOCATION_SCHEMA):
        raise ValueError('Unknown PBS ledger location schema')
    mode, state = record.get('mode'), record.get('state')
    sequence, size, sha = (record.get(key) for key in ('checkpoint_sequence', 'checkpoint_bytes', 'checkpoint_sha256'))
    updated = record.get('updated_epoch')
    if (mode not in ('LOCAL', 'NFS') or state not in ('ACTIVE', 'ENDED')
            or type(record.get('generation')) is not int or record['generation'] < 0
            or type(sequence) is not int or sequence < 0
            or type(updated) not in (int, float) or not math.isfinite(updated) or updated < 0
            or record.get('journal_directory') != JOURNAL_NAME):
        raise ValueError('Invalid PBS ledger location')
    if sha is None:
        if sequence or size is not None or (mode == 'LOCAL' and state == 'ENDED'):
            raise ValueError('Missing PBS ledger checkpoint identity')
    elif (not isinstance(sha, str) or not re.fullmatch(r'[0-9a-f]{64}', sha)
          or type(size) is not int or size < 0):
        raise ValueError('Invalid PBS ledger checkpoint identity')
    journal_options(record.get('journal_options', {}))
    session = record.get('session')
    if session is not None and (not isinstance(session, str) or not re.fullmatch(r'[0-9a-f]{32}', session)):
        raise ValueError('Invalid PBS ledger session')
    if mode == 'LOCAL':
        host = record.get('hostname')
        clock = record.get('clock_id')
        if (not isinstance(host, str) or not host or not isinstance(clock, str)
                or not clock.startswith(host + ':') or clock == host + ':'
                or record.get('local_path') != str(local_ledger_path(part, record.get('pbs_job_id')))):
            raise ValueError('Invalid PBS local ledger owner or path')
    return record


def read_ledger_location(part, *, retry=False):
    """A missing record identifies a legacy queue on the shared filesystem."""
    path = Path(part) / 'distributed' / LOCATION_NAME
    delay = .1
    while True:
        try:
            data = path.read_bytes()
        except FileNotFoundError:
            return None
        except OSError as error:
            if error.errno not in TRANSIENT_LOCATION_ERRORS:
                raise
            if not retry:
                raise LedgerLocationBusy(error.errno, str(error), path) from error
            time.sleep(delay)
            delay = min(5., delay * 2)
        else:
            return _validate_location(part, json.loads(data))


def write_ledger_location(part, record):
    """Durably replace the location while the caller holds the part's OWNER lock."""
    _validate_location(part, record)
    path = Path(part) / 'distributed' / LOCATION_NAME
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent,
                                         prefix=f'.{LOCATION_NAME}.', delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(record, stream, separators=(',', ':'), allow_nan=False)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
        directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def resolve_ledger(part, *, write, require_ended=False, retry=False):
    """Return the current queue and its location record, when present.

    An ended local ledger exposes its final shared checkpoint for reads.
    Its next writer first transitions the location under OWNER.lock.
    """
    part = Path(part)
    shared = part / 'distributed' / QUEUE_NAME
    # Other execution layouts never acquire an independent PBS location record.
    if part.parent.name != 'parts' or part.parents[1].name != 'independent-search':
        return shared, None
    record = read_ledger_location(part, retry=retry)
    if record is None:
        return shared, record
    if record['mode'] == 'NFS':
        if require_ended and record['state'] != 'ENDED':
            raise LedgerUnavailable(f'{part}: ledger has an active owner')
        return shared, record
    if record['state'] == 'ENDED':
        if write:
            raise LedgerUnavailable(f'{part}: local ledger has ended; resume it before writing')
        if not shared.is_file() or shared.is_symlink():
            raise LedgerUnavailable(f'{part}: the final NFS checkpoint is missing or invalid: {shared}')
        return shared, record
    if (require_ended or record['pbs_job_id'] != os.environ.get('PBS_JOBID')
            or record['hostname'] != socket.gethostname() or record['clock_id'] != local_clock_id()):
        raise LedgerUnavailable(f"{part}: local ledger is active on {record['hostname']} "
                                f"(PBS {record['pbs_job_id']}); the NFS checkpoint is stale")
    local = Path(record['local_path'])
    try:
        info = local.lstat()
    except FileNotFoundError as error:
        raise LedgerUnavailable(f'{part}: the active local ledger is missing: {local}') from error
    if not stat.S_ISREG(info.st_mode):
        raise LedgerUnavailable(f'{part}: the active local ledger is not a regular file: {local}')
    return local, record


def ledger_path(part, *, write, require_ended=False, retry=False):
    """Find the current queue without opening a stale checkpoint."""
    return resolve_ledger(part, write=write, require_ended=require_ended, retry=retry)[0]
