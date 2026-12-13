"""End states and storage lifecycle records of independent PBS RUNs.

A RUN is OPEN while any of its allocation sessions may still run. Once every
session is closed, the RUN is

* ENDED when every session exited normally (WORKER_EXIT 0 or detached before
  start) and every part was handed off (STOP_REQUESTED PBS_BLOCK_HANDOFF);
* INTERRUPTED otherwise, i.e. some session is only closed by positive PBS F/X
  evidence (ALLOCATION_END) or a reaped managed worker error, or a part was
  never handed off.

`RUN_END.json` records that state with the evidence it was derived from. A
later session in the same RUN reopens it, which invalidates the record. An
INTERRUPTED RUN joins storage maintenance only after its hold has passed since
its last session ended, unless `RUN_HOLD.json` keeps it open for an operator or
the record waives the hold. Closing a RUN never changes attempt ownership, the
ledger, STOP receipts or reservations: maintenance only touches settled items.
"""

import hashlib
import json
import os
from pathlib import Path
import re
import time

from .rpe_pbs_ledger import ledger_path

END_RECORD = 'RUN_END.json'
HOLD_RECORD = 'RUN_HOLD.json'
LIFECYCLE_RECORD = 'RUN_LIFECYCLE.json'
END_SCHEMA = 'RPE_RUN_END_V1'
INTERRUPTED_HOLD_SECONDS = 86400
NORMAL_EXITS = ('WORKER_EXIT', 'DETACHED_BEFORE_START')
_PHYSICAL = re.compile(r'[0-9a-f]{32}')


def _read(path):
    path = Path(path)
    if path.is_symlink():
        raise ValueError('Unexpected lifecycle receipt symlink: '+str(path))
    value = json.loads(path.read_bytes())
    if not isinstance(value, dict):
        raise ValueError('Expected a JSON object: '+str(path))
    return value


def _optional(path):
    path = Path(path)
    if not path.exists() and not path.is_symlink():
        return None
    return _read(path)


def _number(value):
    return type(value) in (int, float)


def _stamp(path):
    info = Path(path).stat()
    return [Path(path).name, info.st_mtime_ns, info.st_size]


def session_closure(directory):
    """How one allocation session ended, or None while it may still run.

    The accepted evidence is the same as for ended-RUN storage subtotals: a
    normal keeper receipt, a scheduler F/X receipt bound to the session's PBS
    job and physical token, or a managed keeper's reaped worker error.
    """
    directory = Path(directory)
    if not directory.is_dir() or directory.is_symlink() or directory.resolve() != directory:
        raise ValueError('Unexpected allocation directory: '+str(directory))
    end_path, start_path = directory/'SESSION_END.json', directory/'SESSION_START.json'
    end = _optional(end_path) or {}
    reason, code = end.get('reason'), end.get('returncode')
    row = dict(token=directory.name)
    if reason == 'DETACHED_BEFORE_START' and not start_path.exists() and not start_path.is_symlink():
        return dict(row, kind='DETACHED_BEFORE_START', job_id=None,
                    ended_epoch=end.get('epoch') if _number(end.get('epoch')) else None,
                    evidence=[_stamp(end_path)])
    start = _optional(start_path)
    if not start or not start.get('job_id') or not _number(start.get('epoch')):
        return None
    row['job_id'] = start['job_id']
    if (reason == 'WORKER_EXIT' and type(code) is int and code == 0
            and _number(end.get('epoch')) and start['epoch'] <= end['epoch']):
        return dict(row, kind='WORKER_EXIT', ended_epoch=end['epoch'],
                    evidence=[_stamp(start_path), _stamp(end_path)])
    binding = _optional(directory/'PILOT.json') or {}
    physical = binding.get('token')
    proof_path = directory/'ALLOCATION_END.json'
    proof = _optional(proof_path)
    if proof is not None:
        # A scheduler receipt that does not bind this session is ambiguous;
        # it never falls back to a weaker closure.
        if (isinstance(physical, str) and _PHYSICAL.fullmatch(physical)
                and proof.get('token') == directory.name and proof.get('physical_token') == physical
                and proof.get('job_id') == start['job_id'] and proof.get('job_state') in ('F', 'X')
                and proof.get('job_name') == 'RPE'+physical[:12]):
            return dict(row, kind='SCHEDULER_END', session_end_reason=reason, job_state=proof['job_state'],
                        ended_epoch=proof.get('epoch') if _number(proof.get('epoch')) else None,
                        evidence=[_stamp(start_path), _stamp(proof_path), _stamp(directory/'PILOT.json')])
        return None
    if (reason == 'WORKER_ERROR' and type(code) is int and code != 0 and _number(end.get('epoch'))
            and start['epoch'] <= end['epoch']):
        # A managed keeper writes WORKER_ERROR only after reaping every
        # detached child; a direct worker error is not enough.
        allocation = _optional(directory/'ALLOCATION.json') or {}
        if (isinstance(physical, str) and _PHYSICAL.fullmatch(physical) and binding.get('managed_host')
                and allocation.get('job_id') == start['job_id']):
            return dict(row, kind='MANAGED_WORKER_ERROR', returncode=code, ended_epoch=end['epoch'],
                        evidence=[_stamp(start_path), _stamp(end_path), _stamp(directory/'PILOT.json')])
    return None


def run_parts(run):
    """Parts of a RUN: directories under independent-search/parts with an owner lock or ROUND."""
    root = Path(run)/'independent-search/parts'
    if not root.is_dir():
        return []
    return [part for part in sorted(root.iterdir())
            if part.is_dir() and not part.is_symlink()
            and ((part/'OWNER.lock').is_file() or (part/'ROUND.json').is_file())]


def run_state(run):
    """The RUN's current end state with its evidence generation, or None without allocations."""
    run = Path(run)
    allocations = run/'allocations'
    if not allocations.is_dir() or allocations.is_symlink():
        return None
    sessions = sorted(allocations.iterdir())
    if not sessions:
        return None
    closures = []
    for directory in sessions:
        closure = session_closure(directory)
        if closure is None:
            return dict(state='OPEN', open_session=directory.name)
        closures.append(closure)
    parts = []
    for part in run_parts(run):
        stop = _optional(part/'STOP_REQUESTED.json') or {}
        parts.append(dict(part=part.name, stop=stop.get('reason')))
    normal = (all(row['kind'] in NORMAL_EXITS for row in closures)
              and all(row['stop'] == 'PBS_BLOCK_HANDOFF' for row in parts))
    ended = [row['ended_epoch'] for row in closures if _number(row.get('ended_epoch'))]
    generation = ([[row['token'], row['kind'], *row['evidence']] for row in closures]
                  + [['part', row['part'], row['stop']] for row in parts])
    return dict(state='ENDED' if normal else 'INTERRUPTED', sessions=closures, parts=parts,
                ended_epoch=max(ended) if ended else None, generation=generation)


def current_end_record(run, state=None):
    """The saved RUN_END record when it still describes the RUN's sessions and parts."""
    run = Path(run)
    state = run_state(run) if state is None else state
    if not state or state['state'] == 'OPEN':
        return None
    try:
        record = _optional(run/END_RECORD)
    except (OSError, ValueError):
        return None
    if (not record or record.get('schema') != END_SCHEMA or record.get('state') != state['state']
            or record.get('generation') != state['generation']):
        return None
    return record


def record_end(run, *, hold_seconds=INTERRUPTED_HOLD_SECONDS, waive_hold=None):
    """Write RUN_END.json for a closed RUN; return the current record or None while OPEN.

    The caller holds the molecule storage maintenance lock. A waived hold is
    an operator decision kept with its reason in the record.
    """
    from .rpe_worker_storage import atomic_json, historical_storage_mutation

    run = Path(run)
    state = run_state(run)
    if not state or state['state'] == 'OPEN':
        return None
    previous = current_end_record(run, state)
    if previous is not None and waive_hold is None:
        return previous
    if type(hold_seconds) is not int or hold_seconds < 0:
        raise ValueError('Hold seconds must be a non-negative integer')
    record = dict(schema=END_SCHEMA, state=state['state'], sessions=state['sessions'], parts=state['parts'],
                  ended_epoch=state['ended_epoch'], generation=state['generation'],
                  hold_seconds=previous.get('hold_seconds', hold_seconds) if previous else hold_seconds,
                  recorded_epoch=previous['recorded_epoch'] if previous else time.time())
    if previous and previous.get('hold_waived'):
        record['hold_waived'] = previous['hold_waived']
    if waive_hold is not None:
        if state['state'] != 'INTERRUPTED' or not isinstance(waive_hold, str) or not waive_hold.strip():
            raise ValueError('Only an interrupted RUN can waive its hold, with a reason')
        record['hold_waived'] = dict(reason=waive_hold.strip(), epoch=time.time())
    with historical_storage_mutation(run):
        atomic_json(run/END_RECORD, record)
    return record


def maintainable_generation(run, *, now=None):
    """Evidence generation of a closed RUN whose settled data may be maintained, else None.

    ENDED needs no record here: the strict normal-exit checks already prove
    it. INTERRUPTED needs a current RUN_END record, no RUN_HOLD.json, and
    either the record's hold elapsed since the last session ended or a waived
    hold.
    """
    run = Path(run)
    try:
        state = run_state(run)
        if not state or state['state'] == 'OPEN':
            return None
        record = current_end_record(run, state)
        if state['state'] == 'INTERRUPTED':
            if record is None or (run/HOLD_RECORD).exists() or (run/HOLD_RECORD).is_symlink():
                return None
            if not record.get('hold_waived'):
                hold = record.get('hold_seconds', INTERRUPTED_HOLD_SECONDS)
                ended = state['ended_epoch'] if state['ended_epoch'] is not None else record.get('recorded_epoch')
                if (type(hold) is not int or not _number(ended)
                        or (time.time() if now is None else now)-ended < hold):
                    return None
        marker = [_stamp(run/END_RECORD)] if record is not None else []
        return [[state['state']], *marker, *state['generation']]
    except (OSError, ValueError, KeyError, TypeError):
        return None


def interrupted_generation(run, *, now=None):
    """maintainable_generation for INTERRUPTED RUNs only (ENDED ones use the strict checks)."""
    record = Path(run)/END_RECORD
    if not record.is_file() or record.is_symlink():
        return None  # Cheap answer for the many RUNs that were never recorded.
    generation = maintainable_generation(run, now=now)
    return generation if generation and generation[0] == ['INTERRUPTED'] else None


def closed_interrupted_part(part):
    """A part of an INTERRUPTED RUN that storage maintenance may treat as ended."""
    part = Path(part)
    if (part.resolve() != part or part.parent.name != 'parts'
            or part.parent.parent.name != 'independent-search'):
        return False
    run = part.parents[2]
    if interrupted_generation(run) is None:
        return False
    try:
        record = _read(run/END_RECORD)
    except (OSError, ValueError):
        return False
    return any(row.get('part') == part.name for row in record.get('parts', ()))


SETTLED_RECORD_BASES = ('distributed/q3-readiness', 'distributed/publication_checks')
SETTLED_RECORD_LABEL = 'settled-records:'


def settled_record_groups(part, relative, settled_jobs, *, jobs_per_pack=2048):
    """[(label, files)] of per-job controller records of settled jobs, for lossless file packs.

    `distributed/q3-readiness/<job>/` holds dry-check receipts and their host
    timings; the ledger keeps each eligibility decision, and a receipt is read
    again only when the same job is probed in the same RUN.
    `distributed/publication_checks/<job>/` holds advisory link-walk markers
    for a restart of the same RUN. Both are kept, packed per group of settled
    jobs. Jobs with anything but singly linked regular files stay as they are.
    """
    base = Path(part)/relative
    if relative not in SETTLED_RECORD_BASES or not base.is_dir() or base.is_symlink():
        return []
    selected = []
    for job in sorted(base.iterdir()):
        if job.name not in settled_jobs or job.is_symlink() or not job.is_dir():
            continue
        files = []
        for path in sorted(job.iterdir()):
            info = path.lstat()
            if not path.is_file() or path.is_symlink() or info.st_nlink != 1:
                files = None
                break
            files.append(path)
        if files:
            selected.append((job.name, files))
    groups = []
    for offset in range(0, len(selected), jobs_per_pack):
        group = selected[offset:offset+jobs_per_pack]
        groups.append((SETTLED_RECORD_LABEL+group[0][0], [path for _, files in group for path in files]))
    return groups


def remove_empty_job_directories(files):
    """Remove job directories left empty by a published pack; restoring recreates them."""
    removed = 0
    for directory in sorted({Path(path).parent for path in files}):
        try:
            directory.rmdir()
            removed += 1
        except OSError:
            continue
    return removed


SUPERSEDED_LOG = 'distributed/SUPERSEDED_PROOFS_REMOVED.jsonl'


def _proof_names():
    from .rpe_q3_retention import RESULTS
    return frozenset(name + suffix for name in RESULTS for suffix in ('', '.gz', '.zst', '.hexz'))


def superseded_proofs(part):
    """[(job_id, attempt_id, [proof paths])] of worker attempts replaced by another accepted attempt.

    A SUPERSEDED attempt completed on its worker but the controller requeued
    the job (technical requeue or redispatch), and a later attempt of the job
    was accepted. Its proof was never transferred: only proofs with a single
    link, from attempts without a transfer directory, are selected.
    """
    from .rpe_pbs_ended_handoff import ledger

    part = Path(part)
    worker = part/'worker'
    if not worker.is_dir() or worker.is_symlink() or not ledger_path(part, write=False).is_file():
        return []
    with ledger(part) as db:
        accepted = {row['job_id']: row['attempt_id']
                    for row in db.execute("SELECT job_id, attempt_id FROM jobs WHERE state='ACCEPTED'")}
    names = _proof_names()
    selected = []
    for job in sorted(worker.iterdir()):
        if not re.fullmatch(r'[a-f0-9]{20}', job.name) or job.name not in accepted or job.is_symlink():
            continue
        for attempt in sorted(job.iterdir()):
            if (not re.fullmatch(r'[a-f0-9]{32}', attempt.name) or attempt.name == accepted[job.name]
                    or attempt.is_symlink() or not attempt.is_dir()
                    or (part/'distributed/transfers'/job.name/attempt.name).exists()
                    or (attempt/'workspace').exists() or (attempt/'workspace').is_symlink()):
                continue  # Ended-RUN source sharing may still read an attempt with a workspace.
            try:
                if _read(attempt/'WORKER_STATE.json').get('state') != 'SUPERSEDED':
                    continue
            except (OSError, ValueError, AttributeError):
                continue
            proofs = [path for path in sorted(attempt.rglob('*')) if path.name in names
                      and not path.is_symlink() and path.is_file() and path.stat().st_nlink == 1
                      and path.resolve().is_relative_to(attempt.resolve())]
            if proofs:
                selected.append((job.name, attempt.name, proofs))
    return selected


def remove_superseded_proofs(part, items):
    """Log each proof (name, size, SHA-256, retirement record) durably, then remove it; returns bytes freed."""
    part = Path(part)
    log = part/SUPERSEDED_LOG
    freed = 0
    directories = set()
    with log.open('ab') as stream:
        for job_id, attempt_id, proofs in items:
            attempt = part/'worker'/job_id/attempt_id
            state = _read(attempt/'WORKER_STATE.json')
            if state.get('state') != 'SUPERSEDED':
                raise ValueError('Worker attempt is no longer SUPERSEDED: '+str(attempt))
            for path in proofs:
                before = path.lstat()
                with path.open('rb') as source:
                    sha = hashlib.file_digest(source, 'sha256').hexdigest()
                after = path.lstat()
                if (after.st_nlink != 1 or (before.st_ino, before.st_size, before.st_mtime_ns)
                        != (after.st_ino, after.st_size, after.st_mtime_ns)):
                    raise ValueError('Superseded proof changed: '+str(path))
                stream.write((json.dumps(dict(
                    job_id=job_id, attempt_id=attempt_id, path=path.relative_to(part).as_posix(),
                    bytes=after.st_size, allocated=after.st_blocks*512, sha256=sha,
                    retired_attempt=(state.get('detail') or {}).get('retired_attempt'),
                    removed_epoch=time.time()), separators=(',', ':'), default=str)+'\n').encode())
                stream.flush()
                os.fsync(stream.fileno())
                path.unlink()
                directories.add(path.parent)
                freed += after.st_blocks*512
    for directory in sorted(directories):
        descriptor = os.open(directory, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
    return freed
