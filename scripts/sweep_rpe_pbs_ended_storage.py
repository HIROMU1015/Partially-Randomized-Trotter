#!/usr/bin/env python3
"""Run ended-part storage maintenance in small batches that yield to live RUNs.

Use inside an allocated PBS compute job. Before every batch the sweep waits
while the pause file exists or a gated live session is not accepting new
jobs (or its storage sample has been running unusually long). It refuses a
target namespace that any live session of any molecule still names in its
SPEC, PROFILE, offline PLAN or part ROUND, and re-checks that periodically.
"""

import argparse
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


def live_references(molecules, namespace):
    """Return (live sessions checked, live sessions whose settings name namespace)."""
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
                if namespace in json.dumps(settings, default=str):
                    found.append(session)
    return checked, found


def blocked(sessions, pause):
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
    return None


def gate(sessions, pause, molecules, namespace, *, timeout):
    state = dict(checked=time.monotonic())

    def before_batch():
        start = last = time.monotonic()
        noted = None
        while (reason := blocked(sessions, pause)) is not None:
            now = time.monotonic()
            if reason != noted or now-last >= 60:
                emit('WAITING', reason=reason)
                noted, last = reason, now
            if now-start >= timeout:
                raise TimeoutError('Maintenance did not resume within its window: '+reason)
            time.sleep(10)
        if time.monotonic()-state['checked'] >= READER_RECHECK:
            _, found = live_references(molecules, namespace)
            if found:
                raise RuntimeError('A live session now references the target: '+', '.join(found))
            state['checked'] = time.monotonic()
    return before_batch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--part', type=Path, required=True)
    parser.add_argument('--storage-lock', type=Path, required=True)
    parser.add_argument('--operation', choices=('q3-zstd',), required=True)
    parser.add_argument('--zstd-scope', choices=('transfers', 'archives', 'all'), default='archives')
    parser.add_argument('--gate-session', type=Path, action='append', default=[],
                        help='Live allocation whose admission and storage sampling take priority')
    parser.add_argument('--pause-file', type=Path)
    parser.add_argument('--after-job-id')
    parser.add_argument('--job-id')
    parser.add_argument('--limit', type=int)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--wait-timeout', type=int, default=1800)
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
    checked, found = live_references(molecules, namespace)
    emit('READER_CHECK', namespace=namespace, live_sessions=checked, referencing=found)
    if found:
        return 3
    if args.check_only:
        return 0
    before_batch = gate(args.gate_session, args.pause_file, molecules, namespace, timeout=args.wait_timeout)
    from compact_rpe_pbs_q3_results import run
    totals = run(part, args.storage_lock, zstd=True, zstd_scope=args.zstd_scope, limit=args.limit,
                 workers=args.workers, job_id=args.job_id, after_job_id=args.after_job_id,
                 before_batch=before_batch)
    emit('FINISHED', part=str(part), operation=args.operation, **totals)
    return 1 if totals['failures'] else 0


if __name__ == '__main__':
    raise SystemExit(main())
