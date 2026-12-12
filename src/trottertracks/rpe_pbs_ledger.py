"""Locate an independent PBS part's queue without opening a stale checkpoint."""
from functools import cache
import json
import math
import os
from pathlib import Path
import re
import socket
import stat
import tempfile


LOCATION_NAME = 'LEDGER_LOCATION.json'
LOCATION_SCHEMA = 1
QUEUE_NAME = 'QUEUE.sqlite3'
JOURNAL_NAME = 'LEDGER_JOURNAL'
PBS_SCRATCH_ROOT = Path('/var/tmp')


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
    if mode == 'LOCAL':
        host = record.get('hostname')
        clock = record.get('clock_id')
        if (not isinstance(host, str) or not host or not isinstance(clock, str)
                or not clock.startswith(host + ':') or clock == host + ':'
                or record.get('local_path') != str(local_ledger_path(part, record.get('pbs_job_id')))):
            raise ValueError('Invalid PBS local ledger owner or path')
    return record


def read_ledger_location(part):
    """A missing record identifies a legacy queue on the shared filesystem."""
    path = Path(part) / 'distributed' / LOCATION_NAME
    try:
        data = path.read_bytes()
    except FileNotFoundError:
        return None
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


def ledger_path(part, *, write, require_ended=False):
    """Return the current queue, or refuse access rather than use stale rows.

    An ended local ledger exposes its final shared checkpoint for reads.
    Its next writer first transitions the location under OWNER.lock.
    """
    part = Path(part)
    shared = part / 'distributed' / QUEUE_NAME
    # Other execution layouts never acquire an independent PBS location record.
    if part.parent.name != 'parts' or part.parents[1].name != 'independent-search':
        return shared
    record = read_ledger_location(part)
    if record is None:
        return shared
    if record['mode'] == 'NFS':
        if require_ended and record['state'] != 'ENDED':
            raise LedgerUnavailable(f'{part}: ledger has an active owner')
        return shared
    if record['state'] == 'ENDED':
        if write:
            raise LedgerUnavailable(f'{part}: local ledger has ended; resume it before writing')
        if not shared.is_file() or shared.is_symlink():
            raise LedgerUnavailable(f'{part}: the final NFS checkpoint is missing or invalid: {shared}')
        return shared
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
    return local
