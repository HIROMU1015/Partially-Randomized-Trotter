#!/usr/bin/env python3
"""Run ended-part storage maintenance in small batches that yield to live RUNs.

Use inside an allocated PBS compute job. Before every batch the sweep waits
while the pause file exists or a gated live session is not accepting new
jobs (or its storage sample has been running unusually long). It refuses a
target namespace that any live session of any molecule still names in its
SPEC, PROFILE, offline PLAN or part ROUND, and re-checks that periodically.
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


def live_references(molecules, namespace, schemas=None):
    """Return (live sessions checked, live sessions that would read namespace but cannot).

    A session whose SPEC/PROFILE/PLAN/ROUND names the namespace may read it.
    With `schemas`, such a session is acceptable only if its controller code
    defines every archive schema the operation can write; file packs pass
    None because no reader understands them.
    """
    checked, found = [], []
    for molecule in sorted(path for path in molecules.iterdir() if path.is_dir()):
        for directory in sorted(molecule.iterdir()):
            if not re.fullmatch(r'[a-f0-9]{20}', directory.name):
                continue
            for allocation in sorted((directory/'allocations').glob('*')):
                if not (allocation/'SESSION_START.json').is_file() or (allocation/'SESSION_END.json').exists():
                    continue
                spec = read(allocation/'SPEC.json')
                profile = spec.get('profile') or read(allocation/'PROFILE.json')
                plan = ((profile.get('pbs') or {}).get('offline_plan') or {}).get('path')
                # Reservation hand-off metadata names a predecessor without reading its files.
                spec.pop('managed_handoff', None)
                settings = [spec, profile, read(plan) if plan else {}]
                settings.extend(read(part/'ROUND.json') for part in (directory/'independent-search/parts').glob('*'))
                session = f'{molecule.name}/{directory.name}/{allocation.name}'
                checked.append(session)
                if namespace in json.dumps(settings, default=str) and not reads_schemas(allocation, schemas):
                    found.append(session)
    return checked, found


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


def blocked(sessions, pause, lock=None):
    if pause is not None and pause.exists():
        return 'PAUSED'
    for session in sessions:
        if (session/'SESSION_END.json').exists():
            continue  # An ended session no longer measures or admits work.
        report = read(session/'STORAGE_USAGE_GATEWAY.json').get('report') or {}
        started = read(session/'STORAGE_SAMPLE_IN_PROGRESS.json').get('started_epoch')
        if report.get('accepting_new_jobs') is not True:
            return 'NOT_ACCEPTING:'+session.name
        if type(started) in (int, float) and time.time()-started >= SAMPLE_PATIENCE:
            return 'SLOW_STORAGE_SAMPLE:'+session.name
    if lock is not None and lock_busy(lock):
        return 'MAINTENANCE_LOCK_BUSY'
    return None


def gate(sessions, pause, molecules, namespace, *, timeout, lock=None, schemas=None):
    state = dict(checked=time.monotonic())

    def before_batch():
        start = last = time.monotonic()
        noted = None
        while (reason := blocked(sessions, pause, lock)) is not None:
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
                    batch_size=16):
    """Pack (or restore) PF candidate work areas of one ended part in locked batches."""
    from collections import Counter
    from concurrent.futures import ThreadPoolExecutor
    from contextlib import ExitStack
    import subprocess
    import tempfile
    from compact_rpe_pbs_q3_results import hold
    from trottertracks import rpe_pbs_file_pack as packs
    from trottertracks.rpe_pbs_delivery_retention import require_ended
    from trottertracks.rpe_worker_storage import historical_storage_mutation

    require_ended(part)
    packed = {}
    for manifest in packs.manifests(part):
        packed[packs.read_manifest(part, manifest)[1]] = manifest
    if operation == 'file-pack-restore':
        items = [(path, manifest) for path, manifest in sorted(packed.items())
                 if base is None or path == part/base]
    else:
        items = [(path, packed.get(path)) for path in packs.pf_workspace_bases(part)
                 if base is None or path == part/base]
    if limit is not None:
        items = items[:limit]
    totals = Counter(scanned=0, packed=0, finished=0, restored_files=0, reclaimed_bytes=0, retained_bytes=0,
                     failures=0)

    def prepare(item, scratch):
        path, manifest = item
        if manifest is not None or operation == 'file-pack-restore':
            return item, None, None
        try:
            directory = scratch/packs._key(part, path)[0]
            directory.mkdir()
            return item, packs.prepare_pack(part, path, packs.pf_workspace_files(path), directory), None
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
                        for attempt in range(30):
                            try:
                                hold(locks, storage_lock)
                                break
                            except BlockingIOError:
                                # Live sampling/cleanup has priority; wait for the gate again.
                                if attempt == 29:
                                    raise
                                before_batch()
                        hold(locks, part/'OWNER.lock')
                        require_ended(part)
                        with historical_storage_mutation(part):
                            for (path, manifest), prepared, _ in pending:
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
                                    results.append(((path, manifest), None, error))
            for (path, _), _, error in results:
                if error is not None:
                    totals['failures'] += 1
                    emit('DEFERRED', base=path.relative_to(part).as_posix(), error=type(error).__name__,
                         detail=str(error)[:200])
            totals['scanned'] = offset+len(batch)
            emit('PROGRESS', last_base=batch[-1][0].relative_to(part).as_posix(), **totals)
    return dict(totals)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--part', type=Path, required=True)
    parser.add_argument('--storage-lock', type=Path, required=True)
    parser.add_argument('--operation', choices=('q3-zstd', 'pf-workspace-pack', 'file-pack-restore'),
                        required=True)
    parser.add_argument('--base', help='Restrict a file-pack operation to this part-relative directory')
    parser.add_argument('--zstd-scope', choices=('transfers', 'archives', 'all'), default='archives')
    parser.add_argument('--gate-session', type=Path, action='append', default=[],
                        help='Live allocation whose admission and storage sampling take priority')
    parser.add_argument('--pause-file', type=Path)
    parser.add_argument('--after-job-id')
    parser.add_argument('--job-id')
    parser.add_argument('--limit', type=int)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--wait-timeout', type=int, default=3600)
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
    part = args.part
    if part.parent.name != 'parts' or part.parent.parent.name != 'independent-search':
        parser.error('Expected <molecule>/<namespace>/independent-search/parts/<part>')
    namespace, molecules = part.parents[2].name, part.parents[4]
    from rpe_pbs_file_assignment import on_compute_node
    on_compute_node()
    os.nice(10)
    schemas = operation_schemas(args.operation, args.zstd_scope)
    checked, found = live_references(molecules, namespace, schemas)
    emit('READER_CHECK', namespace=namespace, live_sessions=checked, referencing=found, written_schemas=schemas)
    if found:
        return 3
    if args.check_only:
        return 0
    before_batch = gate(args.gate_session, args.pause_file, molecules, namespace, timeout=args.wait_timeout,
                        lock=args.storage_lock, schemas=schemas)
    if args.operation != 'q3-zstd':
        totals = file_pack_sweep(part, args.storage_lock, operation=args.operation, before_batch=before_batch,
                                 workers=args.workers, limit=args.limit, base=args.base)
        emit('FINISHED', part=str(part), operation=args.operation, **totals)
        return 1 if totals['failures'] else 0
    from compact_rpe_pbs_q3_results import run
    totals = run(part, args.storage_lock, zstd=True, zstd_scope=args.zstd_scope, limit=args.limit,
                 workers=args.workers, job_id=args.job_id, after_job_id=args.after_job_id,
                 before_batch=before_batch)
    emit('FINISHED', part=str(part), operation=args.operation, **totals)
    return 1 if totals['failures'] else 0


if __name__ == '__main__':
    raise SystemExit(main())
