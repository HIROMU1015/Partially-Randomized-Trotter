#!/usr/bin/env python3
"""Archive or restore accepted Q3 proof files from one ended PBS part, or convert a running part's settled proofs."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import fcntl
import json
import os
from pathlib import Path
import re
import sqlite3
import stat
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))

from trottertracks.rpe_pbs_delivery_retention import require_ended
from trottertracks.rpe_pbs_ledger import (
    LedgerLocationBusy, LedgerUnavailable, ledger_path, resolve_ledger,
)
from trottertracks.rpe_q3_coordinator import digest
from trottertracks.rpe_q3_retention import archive_accepted_proof, retained_proofs, restore_proofs
from trottertracks.rpe_worker_storage import historical_storage_mutation


def identity(path):
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or path.resolve() != path:
        raise ValueError('Unexpected saved Q3 path: '+str(path))
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def settled_queue_identity(queue):
    """Bind the committed snapshot without checkpointing the original ledger."""
    def optional_identity(path):
        try:
            return identity(path)
        except FileNotFoundError:
            return None

    return (identity(queue), *(optional_identity(queue.with_name(queue.name+suffix))
                              for suffix in ('-wal', '-journal')))


def accepted(part):
    from rpe_hchain_preparation_reuse import read_ended_pbs_queue

    queue = ledger_path(part, write=False, require_ended=True)
    before = settled_queue_identity(queue)
    with read_ended_pbs_queue(queue, require_local_snapshot=True) as connection:
        rows = connection.execute("""SELECT method,job_id,attempt_id,completion_sha256,request_sha256
             FROM jobs WHERE state='ACCEPTED' AND method NOT LIKE 'PREPARATION:%'
             ORDER BY job_id""").fetchall()
    if settled_queue_identity(queue) != before:
        raise ValueError('Ended Q3 ledger changed')
    return queue, before, rows


def hold(stack, path, timeout=60):
    identity(path)
    owner = stack.enter_context(path.open('r+b'))
    deadline = time.monotonic()+timeout
    while True:
        try:
            fcntl.flock(owner, fcntl.LOCK_EX|fcntl.LOCK_NB)
            return
        except BlockingIOError:
            if time.monotonic() >= deadline:
                raise
            time.sleep(2)


def sampler_locks(storage_lock):
    """Shared live storage sampler locks next to the molecule maintenance lock.

    The leading storage worker holds `STORAGE_COMPUTE_CLOCKED_<policy>.sampler.lock`
    for a whole scan and for its ended-RUN renewals; other allocations only
    follow its receipt while the lock is busy.
    """
    return sorted(path for path in storage_lock.parent.glob('STORAGE_COMPUTE_CLOCKED_*.sampler.lock')
                  if path.is_file() and not path.is_symlink())


def sampler_busy(storage_lock):
    """Probe without waiting whether a live storage scan of the molecule runs."""
    for path in sampler_locks(storage_lock):
        with path.open('r+b') as probe:  # NFS emulates flock with write locks.
            try:
                fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return True
    return False


RETRY_SECONDS = 5


def hold_maintenance(stack, storage_lock, before_batch=None, attempts=120, samplers=True, lock_timeout=60):
    """Take the molecule maintenance lock and every live sampler lock, yielding between tries.

    Writing an ended RUN while a live scan runs changes that RUN's mutation
    marker, so the scan cannot reuse its per-RUN subtotals and falls back to a
    full joint walk that can outlast its timeout. Holding the sampler locks
    keeps every publication between scans; a busy lock releases everything and
    waits for the gate before the next try.

    Without `samplers` only the maintenance lock is taken. Use that only where
    admission no longer depends on the storage measurement: a scan that
    overlaps a write still sees the mutation marker and never caches that RUN's
    subtotal, but it may run longer.
    """
    for attempt in range(attempts):
        trial = ExitStack()
        try:
            hold(trial, storage_lock, timeout=lock_timeout)
            for path in sampler_locks(storage_lock) if samplers else ():
                fcntl.flock(trial.enter_context(path.open('r+b')), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            trial.close()
            if before_batch is None or attempt == attempts-1:
                raise
            before_batch()
            time.sleep(RETRY_SECONDS)  # The gate may pass while the next scan is starting.
            continue
        except BaseException:
            trial.close()
            raise
        stack.enter_context(trial)
        return


def archive_bytes(proofs):
    paths = {path for proof in proofs.values() for path in (proof.marker, proof.blob)}
    return sum(path.stat().st_blocks for path in paths)*512


ZSTD_SCOPES = ('transfers', 'archives', 'all')

# A running part's attempt is settled for proof conversion only this long after
# its worker recorded the transfer, as for its packed launch receipts.
LIVE_PROOF_AGE_SECONDS = 1800


def _resolve_live_ledger(part):
    try:
        queue, location = resolve_ledger(part, write=False)
    except (LedgerLocationBusy, LedgerUnavailable):
        raise
    except (OSError, ValueError) as error:
        raise LedgerUnavailable(f'Cannot resolve the live proof ledger: {error}') from error
    if location and location['state'] == 'ENDED':
        raise LedgerUnavailable('The live proof ledger has ended')
    return queue, location


def live_rows(part, job_ids=None, *, after_job_id=None, limit=None):
    """Accepted, adopted Q3 rows of a running part, or None unless this host runs its controller.

    The part's queue is SQLite in WAL mode, read here without blocking its
    controller and only on the controller's host (`local_live_owner`). Only
    adopted rows qualify: a controller restart publishes the transfers of
    accepted rows again unless they are adopted, and adoption read the job's
    OUTCOME.json already. A local adoption must also have reached the
    shared journal. Preparation jobs are never selected.
    """
    from contextlib import closing
    from trottertracks.rpe_pbs_file_pack import local_live_owner

    if not local_live_owner(part):
        return None
    queue, location = _resolve_live_ledger(part)
    if not queue.is_file() or queue.is_symlink():
        return None
    query = """SELECT method,job_id,attempt_id,completion_sha256,request_sha256 FROM jobs
               WHERE state='ACCEPTED' AND adopted_epoch IS NOT NULL AND attempt_id IS NOT NULL
               AND completion_sha256 IS NOT NULL AND method NOT LIKE 'PREPARATION:%'"""
    args = []
    if job_ids is not None:
        job_ids = sorted(set(job_ids))
        if not job_ids:
            return []
        query += f" AND job_id IN ({','.join('?'*len(job_ids))})"
        args.extend(job_ids)
    elif after_job_id is not None:
        query += ' AND job_id > ?'
        args.append(after_job_id)
    with closing(sqlite3.connect(queue.resolve().as_uri()+'?mode=ro', uri=True, timeout=10)) as db:
        if location and location['mode'] == 'LOCAL':
            # Pin acceptance and the outbox boundary to the same WAL snapshot.
            # Only pending job mutations matter. Other jobs and journal events
            # must not prevent a durable trial from being compacted.
            db.execute('BEGIN')
            durable, = db.execute(
                'SELECT durable_sequence FROM ledger_journal_state WHERE id=1').fetchone()
            query += """ AND job_id NOT IN (
                SELECT coalesce(json_extract(change,'$[2].job_id'),
                                json_extract(change,'$[3].job_id'), '')
                FROM ledger_outbox WHERE sequence>? AND json_extract(change,'$[0]')='jobs'
            )"""
            args.append(durable)
        query += ' ORDER BY job_id'
        if limit is not None:
            query += ' LIMIT ?'
            args.append(limit)
        rows = db.execute(query, args).fetchall()
    if _resolve_live_ledger(part) != (queue, location):
        raise LedgerUnavailable('The live proof ledger location changed during the read')
    return rows


def _deferred_live_ledger(totals, error, progress, cursor):
    reason = 'LEDGER_LOCATION_BUSY' if isinstance(error, LedgerLocationBusy) else 'LEDGER_UNAVAILABLE'
    detail = str(error)[:200]
    progress(dict(event='DEFERRED', error=reason, detail=detail))
    return dict(totals, status='DEFERRED', reason=reason, detail=detail,
                next_job_id=cursor)


def settled_live_attempt(part, jid, attempt, job, *, now=None, min_age=LIVE_PROOF_AGE_SECONDS):
    """True when a running part's accepted attempt is finished on every side.

    Its worker recorded TRANSFERRED at least `min_age` ago for exactly this
    job and attempt, no source-sharing workspace remains, and the controller
    published the job's OUTCOME.json and PROCESS_RETURN.json.
    """
    worker = part/'worker'/jid/attempt
    now = time.time() if now is None else now
    try:
        workspace = worker/'workspace'
        if workspace.exists() or workspace.is_symlink():
            return False
        marker = worker/'WORKER_STATE.json'
        info = marker.lstat()
        if not stat.S_ISREG(info.st_mode) or now-info.st_mtime < min_age:
            return False
        if json.loads(marker.read_bytes()).get('state') != 'TRANSFERRED':
            return False
        assignment = json.loads((worker/'ASSIGNMENT.json').read_bytes())
        published = all(stat.S_ISREG((job/name).lstat().st_mode) for name in ('OUTCOME.json', 'PROCESS_RETURN.json'))
    except (OSError, ValueError, AttributeError):
        return False
    return (published and isinstance(assignment, dict)
            and (assignment.get('job_id'), assignment.get('attempt_id')) == (jid, attempt))


def run(part, storage_lock, *, restore=False, limit=None, workers=4, zstd=False,
        job_id=None, after_job_id=None, selected_jobs=None, before_batch=None, zstd_scope='transfers',
        batch_size=None, samplers=True, progress=None, hex=False, live=False, min_age=LIVE_PROOF_AGE_SECONDS,
        stop=None, now=None):
    """With zstd, scope selects gzipped transfer proofs, older gzip archives or both.

    With `hex` (needs `zstd`), new archives use the HEXZ encodings and, under
    scope 'all', retired Zstandard archives are re-encoded the same way.
    Use it only when every reader of the part knows the HEXZ schemas.

    A Zstandard batch is prepared before `before_batch` is consulted: preparation
    only reads the ended part and writes node-local scratch, so a live gate that
    keeps writes out of storage scans no longer idles the sweep during them.
    `samplers` is passed to `hold_maintenance`. Each DEFERRED and PROGRESS
    event goes to `progress` (default: a JSON line on stdout); PROGRESS carries
    the batch's `last_job_id`, a resume cursor for `after_job_id`.

    With `live` (needs `zstd` and `hex`), the part is still running: only the
    gzipped transfer proofs of settled, adopted attempts (`live_rows`,
    `settled_live_attempt`) become HEXZ archives, and only on the host of the
    part's controller. Its OWNER.lock stays with the controller; every
    publication re-reads the attempt's queue row under the maintenance lock.
    A pass then returns `not_local` (another host runs the part), the
    `unsettled` count and `next_job_id`, the cursor for the next pass (None
    after the last row). `stop()` ends a pass between batches.
    """
    if progress is None:
        def progress(event):
            print(json.dumps(event), flush=True)
    if zstd and restore:
        raise ValueError('Select either Zstandard compaction or restoration')
    if zstd_scope not in ZSTD_SCOPES:
        raise ValueError('Unknown Zstandard scope')
    if hex and not zstd:
        raise ValueError('Hexadecimal digits need Zstandard compaction')
    stop = stop or (lambda: False)
    totals = dict(archived=0, reclaimed_bytes=0, retained_bytes=0, restored_paths=0, failures=0)
    if live:
        if not (zstd and hex) or restore or zstd_scope != 'transfers':
            raise ValueError('A running part only converts settled transfer proofs to HEXZ')
        queue = generation = None
        totals['unsettled'] = 0
        wanted = {job_id} if job_id is not None else selected_jobs
        try:
            if wanted is not None:
                rows = live_rows(part, [jid for jid in wanted if after_job_id is None or jid > after_job_id])
            else:
                rows = live_rows(part, after_job_id=after_job_id, limit=None if limit is None else limit+1)
        except (LedgerLocationBusy, LedgerUnavailable) as error:
            return _deferred_live_ledger(totals, error, progress, after_job_id)
        except sqlite3.OperationalError as error:
            progress(dict(event='DEFERRED', error='LIVE_OWNER_READ_DEFERRED', detail=str(error)[:140]))
            return dict(totals, failures=1, next_job_id=after_job_id)
        if rows is None:
            return dict(totals, not_local=1)
    else:
        require_ended(part)
        queue, generation, rows = accepted(part)

    from trottertracks.rpe_q3_certificate_removal import DIRECTORY, record_path

    removal_records = (part/DIRECTORY).is_dir()

    def process(row, scratch=None):
        method, jid, attempt, completion, request_hash = row
        if (Path(method).name != method or Path(jid).name != jid
                or not attempt or Path(attempt).name != attempt or not completion):
            return dict(job=jid, error='INVALID_ACCEPTED_OWNER')
        job = part/'jobs'/method/jid
        stage = part/'distributed/transfers'/jid/attempt
        if live and not settled_live_attempt(part, jid, attempt, job, now=now, min_age=min_age):
            return dict(unsettled=1)
        try:
            removed = record_path(stage, job) if removal_records else None
            if removed is not None and removed.is_file():
                return {}  # The removal tool owns interrupted or completed retirements.
            archive = retained_proofs(stage, job)
            if restore and not archive:
                return {}
            request = job/'REQUEST.json'
            identity(request)
            if digest(json.loads(request.read_bytes())) != request_hash:
                raise ValueError('Published Q3 request differs from accepted owner')
            if scratch is not None:
                from rpe_hchain_pbs_history import TransferValidationCache
                from trottertracks.rpe_q3_retention import prepare_hex_upgrade, prepare_zstd_files, prepare_zstd_proof

                # New live archives check their projected transfer inside
                # prepare/publish. Other compactions retain the old signature.
                before = None
                if not live or archive:
                    before = TransferValidationCache._signature(stage, job)
                    if before is None:
                        raise ValueError('Cannot verify the accepted Q3 transfer identity')
                prepared = kind = None
                if zstd_scope != 'transfers':
                    prepared, kind = prepare_zstd_files(stage, job, completion, scratch/(jid+'.files'),
                                                        hex=hex), 'files'
                if prepared is None and zstd_scope != 'archives':
                    prepared = prepare_zstd_proof(stage, job, completion, scratch/jid, hex=hex,
                                                  remember_transfer=live)
                    kind = 'transfer'
                if prepared is None and hex and zstd_scope == 'all':
                    prepared, kind = prepare_hex_upgrade(stage, job, completion, scratch/(jid+'.hex')), 'upgrade'
                if prepared is None:
                    return {}
                if before is not None and TransferValidationCache._signature(stage, job) != before:
                    raise ValueError('Accepted Q3 transfer changed during compression')
                return dict(publication=(stage, job, before, prepared, kind), row=row)
            if restore:
                from trottertracks.rpe_q3_coordinator import verified_staged_result
                if not verified_staged_result(stage, job, completion, use_archive=True):
                    raise ValueError('Retained Q3 result does not match the accepted transfer')
                return dict(restored_paths=restore_proofs(archive))
            previous_bytes = archive_bytes(archive)
            reclaimed = archive_accepted_proof(stage, job, completion)
            if not reclaimed:
                return {}
            archive = retained_proofs(stage, job)
            return dict(reclaimed_bytes=reclaimed,
                        retained_bytes=archive_bytes(archive)-previous_bytes)
        except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as error:
            return dict(job=jid, error=type(error).__name__, detail=str(error)[:200])

    def publish(row):
        from rpe_hchain_pbs_history import TransferValidationCache
        from trottertracks.rpe_q3_retention import publish_hex_upgrade, publish_zstd_files, publish_zstd_proof

        stage, job, before, prepared, kind = row['publication']
        try:
            removed = record_path(stage, job)
            if removed is not None and removed.is_file():
                return {}
            if before is not None and TransferValidationCache._signature(stage, job) != before:
                raise ValueError('Accepted Q3 transfer changed before archive publication')
            previous_bytes = archive_bytes(retained_proofs(stage, job))
            if kind in ('files', 'upgrade'):
                # The superseded frames were part of the previous archive.
                reclaimed = (publish_zstd_files if kind == 'files' else publish_hex_upgrade)(prepared, job.parent.name)
                previous_bytes -= reclaimed
            else:
                reclaimed = publish_zstd_proof(prepared, job.parent.name)
            if not reclaimed:
                return {}
            return dict(reclaimed_bytes=reclaimed,
                        retained_bytes=archive_bytes(retained_proofs(stage, job))-previous_bytes)
        except (OSError, ValueError, KeyError, TypeError) as error:
            return dict(job=job.name, error=type(error).__name__, detail=str(error)[:200])

    if job_id is not None:
        rows = [row for row in rows if row[1] == job_id]
    if after_job_id is not None:
        rows = [row for row in rows if row[1] > after_job_id]
    if selected_jobs is not None:
        rows = [row for row in rows if row[1] in selected_jobs]
    more = limit is not None and len(rows) > limit
    if limit is not None:
        rows = rows[:limit]
    if batch_size is None:
        batch_size = 8 if zstd else 32
    if batch_size < 1:
        raise ValueError('Batch size must be positive')
    # The cursor stays out of totals: progress() also takes last_job_id.
    last_job_id = after_job_id
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for offset in range(0, len(rows), batch_size):
            if stop():
                more = True
                break
            if before_batch is not None and not zstd:
                before_batch()
            selection = rows[offset:offset+batch_size]
            with ExitStack() as scratch:
                if zstd:
                    local = Path(scratch.enter_context(tempfile.TemporaryDirectory(
                        prefix='rpe-q3-zstd-', dir='/tmp')))
                    batch = list(pool.map(lambda row: process(row, local), selection))
                    if live and stop():
                        more = True
                        break  # Yield to a scan or handoff before publishing the prepared batch.
                    # Publications re-check each transfer signature under the locks.
                    if before_batch is not None and any('publication' in result for result in batch):
                        before_batch()
                if not zstd or any('publication' in result for result in batch):
                    with ExitStack() as locks:
                        hold_maintenance(locks, storage_lock, before_batch, samplers=samplers,
                                         lock_timeout=0 if live else 60)
                        if live:
                            # The controller keeps OWNER.lock; its queue must still name each attempt.
                            try:
                                owned = live_rows(part, [result['row'][1] for result in batch
                                                         if 'publication' in result])
                                if owned is None:
                                    raise LedgerUnavailable('The live proof controller no longer owns this part')
                                current = set(owned)
                                reason = 'LIVE_OWNER_CHANGED'
                            except (LedgerLocationBusy, LedgerUnavailable) as error:
                                return _deferred_live_ledger(totals, error, progress, last_job_id)
                            except sqlite3.OperationalError as error:
                                current = set()
                                reason = 'LIVE_OWNER_READ_DEFERRED: '+str(error)[:140]
                            batch = [result if 'publication' not in result or result['row'] in current else
                                     dict(job=result['row'][1], error=reason) for result in batch]
                        else:
                            hold(locks, part/'OWNER.lock')
                            require_ended(part)
                            if settled_queue_identity(queue) != generation:
                                raise ValueError('Ended Q3 ledger changed before compaction')
                        with historical_storage_mutation(part):
                            if zstd:
                                # Each publication writes and syncs only its own attempt's paths;
                                # publishing them concurrently shortens the live sampler's wait.
                                batch = list(pool.map(
                                    lambda result: publish(result) if 'publication' in result else result, batch))
                            else:
                                batch = list(pool.map(process, selection))
            for row in batch:
                if 'error' in row:
                    totals['failures'] += 1
                    progress(dict(event='DEFERRED', **row))
                    continue
                if row.get('reclaimed_bytes'):
                    totals['archived'] += 1
                for key in ('reclaimed_bytes', 'retained_bytes', 'restored_paths', 'unsettled'):
                    if key in totals:
                        totals[key] += row.get(key, 0)
            progress(dict(event='PROGRESS', scanned=offset+len(selection),
                          last_job_id=selection[-1][1], **totals))
            if live:
                last_job_id = selection[-1][1]
    if live:
        # A resume cursor for after_job_id while rows remain; None once the last row was examined.
        totals['next_job_id'] = last_job_id if more else None
    return totals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--part', type=Path, required=True)
    parser.add_argument('--storage-lock', type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--apply', action='store_true', help='Use after archive-aware readers are in service')
    mode.add_argument('--restore', action='store_true', help='Restore original names before using a legacy reader')
    parser.add_argument('--zstd', action='store_true', help='Repack completed gzip proofs with Zstandard')
    parser.add_argument('--zstd-scope', choices=ZSTD_SCOPES, default='transfers',
                        help='transfers: gzipped transfer proofs; archives: older gzip archives; all: both')
    parser.add_argument('--hex', action='store_true',
                        help='Write long decimal runs in hexadecimal (HEXZ); readers must know the HEXZ schemas')
    parser.add_argument('--live', action='store_true',
                        help='The part still runs: convert settled, adopted transfer proofs (needs --zstd --hex); '
                             'run on the host of its controller')
    parser.add_argument('--min-age', type=int, default=LIVE_PROOF_AGE_SECONDS,
                        help='With --live: seconds since the worker recorded the transfer')
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument('--job-id')
    selection.add_argument('--after-job-id')
    parser.add_argument('--limit', type=int)
    args = parser.parse_args()
    if not os.environ.get('PBS_JOBID') or not args.part.is_absolute() or not args.storage_lock.is_absolute():
        parser.error('Use absolute paths inside an existing PBS compute allocation')
    if args.storage_lock.name != 'STORAGE_COPY_RECLAIM.lock' or args.limit is not None and args.limit < 1:
        parser.error('Use the molecule storage maintenance lock and a positive limit')
    if args.zstd and not args.apply:
        parser.error('--zstd requires --apply')
    if (args.zstd_scope != 'transfers' or args.hex) and not args.zstd:
        parser.error('--zstd-scope and --hex require --zstd')
    if args.live and not (args.hex and args.zstd_scope == 'transfers') or args.min_age < 0:
        parser.error('--live converts transfer proofs with --zstd --hex and a non-negative --min-age')
    if any(value is not None and not re.fullmatch(r'[a-f0-9]{20}', value)
           for value in (args.job_id, args.after_job_id)):
        parser.error('Expected a 20-digit hexadecimal job ID')
    from rpe_pbs_file_assignment import on_compute_node
    on_compute_node()
    os.nice(10)
    totals = run(args.part, args.storage_lock, restore=args.restore, limit=args.limit, zstd=args.zstd,
                 job_id=args.job_id, after_job_id=args.after_job_id, zstd_scope=args.zstd_scope, hex=args.hex,
                 live=args.live, min_age=args.min_age)
    print(json.dumps(dict(event='FINISHED', part=str(args.part), **totals)), flush=True)
    return bool(totals['failures'])


if __name__ == '__main__':
    raise SystemExit(main())
