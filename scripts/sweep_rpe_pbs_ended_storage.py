#!/usr/bin/env python3
"""Run ended-part storage maintenance in small batches that yield to live RUNs.

Use inside an allocated PBS compute job. Before every batch the sweep waits
while the pause file exists or a gated live session is not accepting new
jobs or is measuring storage (by default for the whole sample; with
--sample-patience only once it has run that long), and with --max-measurement
while its last measurement took longer than that. If a gated session's
measurement fails after the sweep started, the sweep creates the pause file
and stops. It refuses a
target namespace that any live session of any molecule still names in its
SPEC, PROFILE, offline PLAN or part ROUND, and re-checks that periodically.

Operations: `q3-zstd` (Zstandard Q3 proof tiers), `pf-workspace-pack` and
`attempt-records-pack` (lossless file packs of PF candidate work areas and of
settled worker-only attempt records), `file-pack-restore` (all packs, one
`--base`, or the pack holding `--attempt`) and `attempt-records-show` (copy
one attempt's packed records to `--to` without touching the part).
"""

import argparse
import fcntl
import json
import os
from pathlib import Path
import re
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))

SAMPLE_PATIENCE = 205
READER_RECHECK = 180


def read(path):
    try:
        value = json.loads(Path(path).read_bytes())
    except (OSError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


def emit(event, **values):
    print(json.dumps(dict(event=event, epoch=time.time(), **values)), flush=True)


def scheduler_ended(allocation):
    """PBS proved this session's physical allocation finished (F/X) although no SESSION_END was written.

    The same evidence the fleet accepts for ended inventories: none of the
    session's processes can still run, so it reads nothing. It is not a
    cleanup seal; require_ended() still refuses such a session's own RUN.
    """
    proof = read(allocation/'ALLOCATION_END.json')
    if not proof:
        return False
    from rpe_pbs_gateway import matches_scheduler_end
    return matches_scheduler_end(proof, allocation.name, read(allocation/'PILOT.json').get('token'),
                                 read(allocation/'SESSION_START.json').get('job_id'))


def live_references(molecules, namespace, schemas=None, skipped=None):
    """Return (live sessions checked, live sessions that would read namespace but cannot).

    A session whose SPEC/PROFILE/PLAN/ROUND names the namespace may read it.
    With `schemas`, such a session is acceptable only if its controller code
    defines every archive schema the operation can write; file packs pass
    None because no reader understands them. Sessions without SESSION_END
    whose PBS allocation provably ended are not readers; they are appended
    to `skipped` when a list is given.
    """
    rows = live_settings(molecules, skipped)
    return ([session for session, _, _ in rows],
            [session for session, allocation, text in rows
             if namespace in text and not reads_schemas(allocation, schemas)])


def live_settings(molecules, skipped=None):
    """[(session, allocation, serialized SPEC/PROFILE/PLAN/ROUND settings)] of live sessions.

    One scan serves reader checks for several namespaces; see live_references.
    """
    rows = []
    for molecule in sorted(path for path in molecules.iterdir() if path.is_dir()):
        for directory in sorted(molecule.iterdir()):
            if not re.fullmatch(r'[a-f0-9]{20}', directory.name):
                continue
            for allocation in sorted((directory/'allocations').glob('*')):
                if not (allocation/'SESSION_START.json').is_file() or (allocation/'SESSION_END.json').exists():
                    continue
                if scheduler_ended(allocation):
                    if skipped is not None:
                        skipped.append(f'{molecule.name}/{directory.name}/{allocation.name}')
                    continue
                spec = read(allocation/'SPEC.json')
                profile = spec.get('profile') or read(allocation/'PROFILE.json')
                plan = ((profile.get('pbs') or {}).get('offline_plan') or {}).get('path')
                # Reservation hand-off metadata names a predecessor without reading its files.
                spec.pop('managed_handoff', None)
                settings = [spec, profile, read(plan) if plan else {}]
                settings.extend(read(part/'ROUND.json') for part in (directory/'independent-search/parts').glob('*'))
                session = f'{molecule.name}/{directory.name}/{allocation.name}'
                rows.append((session, allocation, json.dumps(settings, default=str)))
    return rows


def reads_schemas(allocation, schemas):
    if not schemas:
        return False
    root = read(allocation/'CONTROLLER_ROLLOVER.json').get('worker_root')
    try:
        source = (Path(root)/'src/trottertracks/rpe_q3_retention.py').read_text() if root else ''
    except OSError:
        return False
    return all(repr(schema) in source for schema in schemas)


def operation_schemas(operation, scope):
    if operation != 'q3-zstd':
        return None
    from trottertracks import rpe_q3_retention as retention
    transfers = {retention.ZSTD, retention.ZSTD_LEGACY_GZIP}
    archives = {retention.ZSTD_FILES}
    return sorted(transfers if scope == 'transfers' else archives if scope == 'archives' else transfers | archives)


def lock_busy(lock):
    """Probe without waiting: live storage sampling and cleanup hold this lock."""
    with lock.open('rb') as probe:
        try:
            fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
    return False


def blocked(sessions, pause, lock=None, patience=SAMPLE_PATIENCE, max_measurement=None, samplers=True):
    if pause is not None and pause.exists():
        return 'PAUSED'
    for session in sessions:
        if (session/'SESSION_END.json').exists():
            continue  # An ended session no longer measures or admits work.
        report = read(session/'STORAGE_USAGE_GATEWAY.json').get('report') or {}
        started = read(session/'STORAGE_SAMPLE_IN_PROGRESS.json').get('started_epoch')
        if report.get('accepting_new_jobs') is not True:
            return 'NOT_ACCEPTING:'+session.name
        # Without patience any sample in progress blocks, even one stamped by a node
        # whose clock runs ahead of this one.
        if type(started) in (int, float) and (patience <= 0 or time.time()-started >= patience):
            return 'SLOW_STORAGE_SAMPLE:'+session.name
        seconds = report.get('measurement_seconds')
        if max_measurement and type(seconds) in (int, float) and seconds > max_measurement:
            return 'MEASUREMENT_STRAINED:'+session.name
    if lock is not None and lock_busy(lock):
        return 'MAINTENANCE_LOCK_BUSY'
    if lock is not None and samplers:
        from compact_rpe_pbs_q3_results import sampler_busy
        if sampler_busy(lock):
            return 'LIVE_SAMPLER_BUSY'
    return None


def sampled_epochs(sessions):
    """{session: sampled_epoch of its current gateway receipt}, on the receipt writer's own clock."""
    return {session: read(session/'STORAGE_USAGE_GATEWAY.json').get('sampled_epoch') for session in sessions}


def failed_measurement(sessions, baseline):
    """A gated live session with a failed storage measurement newer than its `baseline` receipt.

    Comparing receipts of one session with each other avoids clock offsets
    between the node running the sweep and the node that sampled.
    """
    for session in sessions:
        if (session/'SESSION_END.json').exists():
            continue
        receipt = read(session/'STORAGE_USAGE_GATEWAY.json')
        sampled, before = receipt.get('sampled_epoch'), baseline.get(session)
        if ((receipt.get('report') or {}).get('reason') == 'STORAGE_USAGE_UNAVAILABLE'
                and type(sampled) in (int, float) and (type(before) not in (int, float) or sampled > before)):
            return session.name
    return None


def gate(sessions, pause, molecules, namespace, *, timeout, lock=None, schemas=None, patience=SAMPLE_PATIENCE,
         max_measurement=None, samplers=True):
    state = dict(checked=time.monotonic(), baseline=sampled_epochs(sessions))

    def stop_if_measurement_failed():
        # Invalidated subtotals of a mutated RUN are re-measured; if the live sample
        # then fails, stop for good (pause file) instead of resuming automatically.
        failed = failed_measurement(sessions, state['baseline'])
        if failed is not None:
            if pause is not None:
                pause.touch()
            emit('STOPPED', reason='LIVE_STORAGE_MEASUREMENT_FAILED:'+failed)
            raise RuntimeError('A live storage measurement failed during maintenance: '+failed)

    def before_batch():
        start = last = time.monotonic()
        noted = None
        stop_if_measurement_failed()
        while (reason := blocked(sessions, pause, lock, patience, max_measurement, samplers)) is not None:
            stop_if_measurement_failed()
            now = time.monotonic()
            if reason != noted or now-last >= 60:
                emit('WAITING', reason=reason)
                noted, last = reason, now
            if now-start >= timeout:
                raise TimeoutError('Maintenance did not resume within its window: '+reason)
            time.sleep(10)
        if time.monotonic()-state['checked'] >= READER_RECHECK:
            _, found = live_references(molecules, namespace, schemas)
            if found:
                raise RuntimeError('A live session now references the target: '+', '.join(found))
            state['checked'] = time.monotonic()
    return before_batch


def file_pack_sweep(part, storage_lock, *, operation, before_batch, workers, limit=None, base=None,
                    attempt=None, batch_size=16, samplers=True, report=None):
    """Pack PF candidate work areas or settled worker attempt records of one ended part, or
    restore packs (all, one base directory, or the pack holding one attempt), in locked batches.

    DEFERRED and PROGRESS events go to `report(event, **values)` (default: emit)."""
    from collections import Counter
    from concurrent.futures import ThreadPoolExecutor
    from contextlib import ExitStack
    import subprocess
    import tempfile
    from compact_rpe_pbs_q3_results import hold, hold_maintenance
    from trottertracks import rpe_pbs_file_pack as packs
    from trottertracks.rpe_pbs_delivery_retention import require_ended
    from trottertracks.rpe_worker_storage import historical_storage_mutation

    report = emit if report is None else report
    require_ended(part)
    packed, held, packed_records = {}, set(), set()
    for manifest in packs.manifests(part):
        data, path, _ = packs.read_manifest(part, manifest)
        packed[(path, data.get('label'))] = manifest
        packed_records |= packs.packed_attempts(data)
        if attempt is None or any(pair[1] == attempt for pair in packs.held_attempts(data)):
            held.add(manifest)
    # Items are ((base, label), manifest or None, files or None).
    if operation == 'file-pack-restore':
        items = [(key, manifest, None) for key, manifest in sorted(packed.items(), key=lambda item: str(item[0]))
                 if (base is None or key[0] == part/base) and manifest in held]
    elif operation == 'attempt-records-pack':
        # Finish interrupted publications first (also those of the running part);
        # attempts of an ended-part pack are never selected again.
        items = [(key, manifest, None) for key, manifest in sorted(packed.items(), key=lambda item: str(item[0]))
                 if str(key[1]).startswith((packs.RECORDS, packs.LIVE_RECORDS))]
        items += [((part/'worker', label), None, files)
                  for label, files in packs.worker_record_batches(part, exclude=packed_records)]
    else:
        items = [((path, None), packed.get((path, None)), None) for path in packs.pf_workspace_bases(part)
                 if base is None or path == part/base]
    if limit is not None:
        items = items[:limit]
    if operation == 'attempt-records-pack':
        batch_size = min(batch_size, 2)  # Each pack retires thousands of small files under the locks.
    totals = Counter(scanned=0, packed=0, finished=0, restored_files=0, reclaimed_bytes=0, retained_bytes=0,
                     failures=0)

    def prepare(item, scratch):
        (path, label), manifest, files = item
        if manifest is not None or operation == 'file-pack-restore':
            return item, None, None
        try:
            directory = scratch/packs._key(part, path, label)[0]
            directory.mkdir()
            files = packs.pf_workspace_files(path) if files is None else files
            return item, packs.prepare_pack(part, path, files, directory, label=label), None
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            return item, None, error

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for offset in range(0, len(items), batch_size):
            before_batch()
            batch = items[offset:offset+batch_size]
            with tempfile.TemporaryDirectory(prefix='rpe-file-pack-', dir='/tmp') as scratch:
                results = list(pool.map(lambda item: prepare(item, Path(scratch)), batch))
                pending = [result for result in results if result[2] is None and (
                    result[1] is not None or result[0][1] is not None)]
                if pending:
                    with ExitStack() as locks:
                        # Live sampling/cleanup has priority; wait for the gate between tries.
                        hold_maintenance(locks, storage_lock, before_batch, samplers=samplers)
                        hold(locks, part/'OWNER.lock')
                        require_ended(part)
                        with historical_storage_mutation(part):
                            for (key, manifest, files), prepared, _ in pending:
                                try:
                                    if operation == 'file-pack-restore':
                                        totals['restored_files'] += packs.restore_pack(part, manifest)
                                    elif prepared is not None:
                                        reclaimed, retained = packs.publish_pack(part, prepared)
                                        totals.update(packed=1, reclaimed_bytes=reclaimed, retained_bytes=retained)
                                    else:
                                        reclaimed = packs.finish_pack(part, manifest)
                                        totals.update(finished=1 if reclaimed else 0, reclaimed_bytes=reclaimed)
                                except (OSError, ValueError, subprocess.SubprocessError) as error:
                                    results.append(((key, manifest, files), None, error))
            for ((path, label), _, _), _, error in results:
                if error is not None:
                    totals['failures'] += 1
                    report('DEFERRED', base=path.relative_to(part).as_posix(), label=label,
                           error=type(error).__name__, detail=str(error)[:200])
            totals['scanned'] = offset+len(batch)
            (path, label), _, _ = batch[-1]
            report('PROGRESS', last_base=path.relative_to(part).as_posix(), last_label=label, **totals)
    return dict(totals)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--part', type=Path, required=True)
    parser.add_argument('--storage-lock', type=Path, required=True)
    parser.add_argument('--operation', choices=('q3-zstd', 'pf-workspace-pack', 'attempt-records-pack',
                                                'file-pack-restore', 'attempt-records-show'), required=True)
    parser.add_argument('--base', help='Restrict a file-pack operation to this part-relative directory')
    parser.add_argument('--attempt', help='Attempt ID: restore the pack holding it, or show its records')
    parser.add_argument('--to', type=Path, help='Empty directory receiving attempt-records-show output')
    parser.add_argument('--zstd-scope', choices=('transfers', 'archives', 'all'), default='archives')
    parser.add_argument('--gate-session', type=Path, action='append', default=[],
                        help='Live allocation whose admission and storage sampling take priority')
    parser.add_argument('--pause-file', type=Path)
    parser.add_argument('--after-job-id')
    parser.add_argument('--job-id')
    parser.add_argument('--limit', type=int)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--batch', type=int,
                        help='q3-zstd: attempts prepared off the gate and published under one lock hold (default 8)')
    parser.add_argument('--wait-timeout', type=int, default=3600)
    parser.add_argument('--sample-patience', type=int, default=0,
                        help='Seconds a live storage sample may run before batches yield (0: always yield)')
    parser.add_argument('--max-measurement', type=int,
                        help='Wait while the last live storage measurement took longer than this (seconds)')
    parser.add_argument('--no-sampler-wait', action='store_true',
                        help='Publish while live storage samplers scan; the maintenance lock is still taken. '
                             'Only where admission no longer depends on storage measurement')
    parser.add_argument('--check-only', action='store_true', help='Only report the reader check')
    args = parser.parse_args()
    paths = (args.part, args.storage_lock, *args.gate_session, *([args.pause_file] if args.pause_file else []))
    if not os.environ.get('PBS_JOBID') or not all(path.is_absolute() for path in paths):
        parser.error('Use absolute paths inside an existing PBS compute allocation')
    if args.storage_lock.name != 'STORAGE_COPY_RECLAIM.lock' or args.limit is not None and args.limit < 1:
        parser.error('Use the molecule storage maintenance lock and a positive limit')
    if any(value is not None and not re.fullmatch(r'[a-f0-9]{20}', value)
           for value in (args.job_id, args.after_job_id)):
        parser.error('Expected a 20-digit hexadecimal job ID')
    if args.attempt is not None and not re.fullmatch(r'[a-f0-9]{32}', args.attempt):
        parser.error('Expected a 32-digit hexadecimal attempt ID')
    if args.operation == 'attempt-records-show' and (args.attempt is None or args.to is None
                                                     or not args.to.is_absolute()):
        parser.error('attempt-records-show needs --attempt and an absolute --to directory')
    part = args.part
    if part.parent.name != 'parts' or part.parent.parent.name != 'independent-search':
        parser.error('Expected <molecule>/<namespace>/independent-search/parts/<part>')
    namespace, molecules = part.parents[2].name, part.parents[4]
    from rpe_pbs_file_assignment import on_compute_node
    on_compute_node()
    os.nice(10)
    if args.operation == 'attempt-records-show':
        # Read-only for the part: no locks, no reader gate.
        from trottertracks.rpe_pbs_file_pack import extract_attempt_records
        if args.to.exists() and any(args.to.iterdir()):
            parser.error('--to must be empty or absent')
        found, written = extract_attempt_records(part, args.attempt, args.to)
        emit('ATTEMPT_RECORDS', attempt=args.attempt, manifest=str(found[0]), manifests=[str(path) for path in found],
             files=[str(path.relative_to(args.to)) for path in written])
        return 0
    schemas = operation_schemas(args.operation, args.zstd_scope)
    skipped = []
    checked, found = live_references(molecules, namespace, schemas, skipped)
    emit('READER_CHECK', namespace=namespace, live_sessions=checked, referencing=found, written_schemas=schemas,
         scheduler_ended_sessions=skipped)
    if found:
        return 3
    if args.check_only:
        return 0
    before_batch = gate(args.gate_session, args.pause_file, molecules, namespace, timeout=args.wait_timeout,
                        lock=args.storage_lock, schemas=schemas, patience=args.sample_patience,
                        max_measurement=args.max_measurement, samplers=not args.no_sampler_wait)
    if args.operation != 'q3-zstd':
        totals = file_pack_sweep(part, args.storage_lock, operation=args.operation, before_batch=before_batch,
                                 workers=args.workers, limit=args.limit, base=args.base, attempt=args.attempt,
                                 samplers=not args.no_sampler_wait)
        emit('FINISHED', part=str(part), operation=args.operation, **totals)
        return 1 if totals['failures'] else 0
    from compact_rpe_pbs_q3_results import run
    totals = run(part, args.storage_lock, zstd=True, zstd_scope=args.zstd_scope, limit=args.limit,
                 workers=args.workers, job_id=args.job_id, after_job_id=args.after_job_id,
                 before_batch=before_batch, batch_size=args.batch, samplers=not args.no_sampler_wait)
    emit('FINISHED', part=str(part), operation=args.operation, **totals)
    return 1 if totals['failures'] else 0


if __name__ == '__main__':
    raise SystemExit(main())
