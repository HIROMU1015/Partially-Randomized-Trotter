#!/usr/bin/env python3
"""Record the end state of PBS RUNs and compact the settled storage of closed RUNs.

Stage 1 of the RUN storage lifecycle (docs/research/rpe_storage_lifecycle.md).

`lifecycle_pass` is what the storage worker's maintenance thread runs after
its regular pass; `pass` runs the same inside a PBS compute allocation. It
writes RUN_END.json for every RUN whose sessions have all closed, then
continues the oldest closed RUN whose steps are not complete for its current
end evidence:

* q3-zstd: Zstandard tiers of accepted Q3 proofs (transfers and archives);
* attempt-records-pack, pf-workspace-pack: lossless file packs of settled
  worker attempt records and of PF candidate work areas;
* reports: the part's saved ROUND_RESULT reports, gzip with verified bytes;
* readiness-pack, publication-checks-pack: file packs of the per-job
  controller dry-check receipts and advisory publication markers of settled
  (ACCEPTED) jobs.

Each step reuses the ended-part tools: require_ended (normal end, or an
INTERRUPTED RUN after its hold), the molecule maintenance lock and the live
sampler locks, OWNER.lock and the historical mutation marker. Only settled
items change and every change is lossless and restorable
(sweep_rpe_pbs_ended_storage.py `file-pack-restore`,
compact_rpe_pbs_q3_results.py `--restore`, compact_rpe_pbs_reports.py
`--restore`). A RUN that a live session names in its settings is skipped, and
a RUN that reopens or changes its end evidence stops the step. Progress and
per-step cursors live in the RUN's RUN_LIFECYCLE.json, so a pass that runs out
of time resumes where it stopped.

Commands: `status` (read-only), `hold` / `release` (operator RUN_HOLD.json),
and inside a PBS compute allocation `record`, `waive-hold` and `pass`. `record`
writes every closed RUN at once, so each needs a fresh storage subtotal; avoid
it where admission still depends on the storage measurement.
"""

import argparse
from collections import Counter
from contextlib import ExitStack
import fcntl
import json
import os
from pathlib import Path
import re
import sqlite3
import subprocess
import sys
import tempfile
import time

for _path in map(str, (Path(__file__).resolve().parent, Path(__file__).resolve().parents[1]/'src')):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from trottertracks import rpe_run_lifecycle as lifecycle

SCHEMA = 'RPE_RUN_LIFECYCLE_V1'
GUARD = 'STORAGE_RUN_LIFECYCLE.lock'
STEPS = ('q3-zstd', 'superseded-proofs', 'attempt-records-pack', 'pf-workspace-pack', 'reports', 'readiness-pack',
         'publication-checks-pack')
RECORD_BASES = {'readiness-pack': 'distributed/q3-readiness',
                'publication-checks-pack': 'distributed/publication_checks'}
RUN_NAME = re.compile(r'[a-f0-9]{20}')
FLUSH_SECONDS = 300
RECORDS_PER_PASS = 2
READER_RECHECK = 180
STEP_ERRORS = (OSError, ValueError, KeyError, TypeError, RuntimeError, sqlite3.Error,
               subprocess.SubprocessError)


class Stopped(Exception):
    """The pass ran out of time, or the RUN must be left alone for now; the step resumes later."""


def molecule_runs(molecule):
    return [path for path in sorted(Path(molecule).iterdir())
            if RUN_NAME.fullmatch(path.name) and path.is_dir() and not path.is_symlink()]


def read_progress(run, generation):
    try:
        data = json.loads((Path(run)/lifecycle.LIFECYCLE_RECORD).read_bytes())
    except (OSError, ValueError):
        data = None
    if not isinstance(data, dict) or data.get('schema') != SCHEMA or data.get('generation') != generation:
        return dict(schema=SCHEMA, generation=generation, parts={}, complete=False)
    return data


def write_progress(run, progress):
    from trottertracks.rpe_worker_storage import atomic_json, historical_storage_mutation

    progress['updated_epoch'] = time.time()
    with historical_storage_mutation(run):
        atomic_json(Path(run)/lifecycle.LIFECYCLE_RECORD, progress)


def uncheckpointed_ledger(part):
    queue = part/'distributed/QUEUE.sqlite3'
    return any(path.is_symlink() or path.exists() and path.stat().st_size
               for path in (queue.with_name(queue.name+'-wal'), queue.with_name(queue.name+'-journal')))


def accepted_jobs(part):
    from rpe_hchain_preparation_reuse import read_ended_pbs_queue

    with read_ended_pbs_queue(part/'distributed/QUEUE.sqlite3', require_local_snapshot=True) as connection:
        return {row[0] for row in connection.execute("SELECT job_id FROM jobs WHERE state='ACCEPTED'")}


class Context:
    """Locks, budget and reader checks shared by the steps of one RUN."""

    def __init__(self, run, generation, progress, storage_lock, *, stop, workers, samplers, now, live_reader,
                 steps=STEPS):
        self.run, self.generation, self.progress = run, generation, progress
        self.lock, self.stop, self.workers, self.samplers, self.now = storage_lock, stop, workers, samplers, now
        self.live_reader, self.steps = live_reader, steps
        self.checked = self.flushed = time.monotonic()

    def before_batch(self):
        if self.stop():
            raise Stopped('PASS_BUDGET')
        if time.monotonic()-self.checked >= READER_RECHECK:
            if not set(self.steps) <= set(allowed_steps(self.live_reader(self.run))):
                raise Stopped('LIVE_READER')
            self.checked = time.monotonic()
        if lifecycle.maintainable_generation(self.run, now=self.now) != self.generation:
            raise Stopped('RUN_CHANGED')

    def hold(self, stack):
        from compact_rpe_pbs_q3_results import hold_maintenance
        hold_maintenance(stack, self.lock, self.before_batch, samplers=self.samplers)

    def tick(self):
        if time.monotonic()-self.flushed >= FLUSH_SECONDS:
            self.flush()
        if self.stop():
            raise Stopped('PASS_BUDGET')

    def flush(self):
        write_progress(self.run, self.progress)
        self.flushed = time.monotonic()


def _accumulate(entry, base, values, keys):
    entry['totals'] = {key: base.get(key, 0)+values.get(key, 0) for key in keys}


def step_q3(part, entry, context):
    from compact_rpe_pbs_q3_results import run as compact_q3

    base = dict(entry.get('totals', {}))

    def progress(event):
        if event.get('event') == 'PROGRESS':
            entry['after_job_id'] = event['last_job_id']
            _accumulate(entry, base, event, ('archived', 'reclaimed_bytes', 'retained_bytes', 'failures'))
        context.tick()

    compact_q3(part, context.lock, zstd=True, zstd_scope='all', workers=context.workers,
               after_job_id=entry.get('after_job_id'), before_batch=context.before_batch,
               samplers=context.samplers, progress=progress)


def step_file_pack(operation):
    def step(part, entry, context):
        from sweep_rpe_pbs_ended_storage import file_pack_sweep

        if operation == 'attempt-records-pack' and uncheckpointed_ledger(part):
            # The worker-record selection reads the ledger without its journal.
            entry['skipped'] = 'UNCHECKPOINTED_LEDGER'
            return
        base = dict(entry.get('totals', {}))

        def report(event, **values):
            if event == 'PROGRESS':
                _accumulate(entry, base, values, ('packed', 'finished', 'reclaimed_bytes', 'retained_bytes',
                                                  'failures'))
            context.tick()

        file_pack_sweep(part, context.lock, operation=operation, before_batch=context.before_batch,
                        workers=context.workers, samplers=context.samplers, report=report)
    return step


def step_reports(part, entry, context):
    from compact_rpe_pbs_reports import run as compact_reports

    context.before_batch()
    rows = compact_reports(part, context.lock, hold_storage=context.hold, report=lambda row: None)
    totals = Counter(entry.get('totals', {}))
    compacted = [row for row in rows if 'original_bytes' in row]
    totals.update(reports=len(compacted), original_bytes=sum(row['original_bytes'] for row in compacted),
                  archive_bytes=sum(row['archive_bytes'] for row in compacted),
                  previous_archives=sum(1 for row in rows if 'previous' in row))
    entry['totals'] = dict(totals)


def step_settled_records(relative):
    def step(part, entry, context):
        from compact_rpe_pbs_q3_results import hold
        from trottertracks import rpe_pbs_file_pack as packs
        from trottertracks.rpe_pbs_delivery_retention import require_ended
        from trottertracks.rpe_worker_storage import historical_storage_mutation

        base = part/relative
        if not base.is_dir():
            return
        totals = Counter(entry.get('totals', {}))

        def publish(action):
            with ExitStack() as locks:
                context.hold(locks)
                hold(locks, part/'OWNER.lock')
                require_ended(part)
                with historical_storage_mutation(part):
                    return action()

        def finish(manifest, members):
            reclaimed = packs.finish_pack(part, manifest)
            lifecycle.remove_empty_job_directories(base/member['path'] for member in members)
            return reclaimed

        def publish_group(prepared, files):
            reclaimed, retained = packs.publish_pack(part, prepared)
            lifecycle.remove_empty_job_directories(files)
            return reclaimed, retained

        # Finish a publication that stopped after its manifest became durable.
        for manifest in packs.manifests(part):
            data, directory, _ = packs.read_manifest(part, manifest)
            if (directory == base and str(data.get('label', '')).startswith(lifecycle.SETTLED_RECORD_LABEL)
                    and any((base/member['path']).exists() for member in data['members'])):
                context.before_batch()
                totals['reclaimed_bytes'] += publish(lambda: finish(manifest, data['members']))
        for label, files in lifecycle.settled_record_groups(part, relative, accepted_jobs(part)):
            context.before_batch()
            with tempfile.TemporaryDirectory(prefix='rpe-lifecycle-pack-', dir='/tmp') as scratch:
                prepared = packs.prepare_pack(part, base, files, Path(scratch), label=label)
                if prepared is None:
                    totals['unpacked_groups'] += 1  # Not smaller than the original allocation.
                    continue
                reclaimed, retained = publish(lambda: publish_group(prepared, files))
            totals.update(packed=1, files=len(files), reclaimed_bytes=reclaimed, retained_bytes=retained)
            entry['totals'] = dict(totals)
            context.tick()
        entry['totals'] = dict(totals)
    return step


def step_superseded_proofs(part, entry, context, *, attempts_per_batch=256):
    """Remove proofs of worker attempts replaced by another accepted attempt (logged first).

    Runs before the attempt records are packed, while each attempt's state is readable.
    """
    from compact_rpe_pbs_q3_results import hold
    from trottertracks.rpe_pbs_delivery_retention import require_ended
    from trottertracks.rpe_worker_storage import historical_storage_mutation

    totals = Counter(entry.get('totals', {}))
    selected = lifecycle.superseded_proofs(part)
    for offset in range(0, len(selected), attempts_per_batch):
        batch = selected[offset:offset+attempts_per_batch]
        context.before_batch()
        with ExitStack() as locks:
            context.hold(locks)
            hold(locks, part/'OWNER.lock')
            require_ended(part)
            with historical_storage_mutation(part):
                freed = lifecycle.remove_superseded_proofs(part, batch)
        totals.update(attempts=len(batch), proofs=sum(len(proofs) for *_, proofs in batch), freed_bytes=freed)
        entry['totals'] = dict(totals)
        context.tick()
    entry['totals'] = dict(totals)


STEP_ACTIONS = {'q3-zstd': step_q3, 'superseded-proofs': step_superseded_proofs,
                'attempt-records-pack': step_file_pack('attempt-records-pack'),
                'pf-workspace-pack': step_file_pack('pf-workspace-pack'), 'reports': step_reports,
                'readiness-pack': step_settled_records(RECORD_BASES['readiness-pack']),
                'publication-checks-pack': step_settled_records(RECORD_BASES['publication-checks-pack'])}


def allowed_steps(readers):
    """Steps allowed while the live sessions `readers` [(session, allocation)] name the RUN.

    A live reader may name an ended RUN (for example as a predecessor whose
    history it reads). Q3 proofs may still be re-encoded when every such
    reader's controller code defines the archive schemas the step writes, as
    for sweep_rpe_pbs_ended_storage.py; no reader understands file packs or
    the lifecycle's other changes, so those wait until no session names it.
    """
    from sweep_rpe_pbs_ended_storage import operation_schemas, reads_schemas

    if not readers:
        return STEPS
    schemas = operation_schemas('q3-zstd', 'all')
    return ('q3-zstd',) if all(reads_schemas(allocation, schemas) for _, allocation in readers) else ()


def maintain_run(context):
    """Run the incomplete steps of one RUN; Stopped leaves the cursor for the next pass."""
    run, progress = context.run, context.progress
    try:
        for part in lifecycle.run_parts(run):
            steps = progress['parts'].setdefault(part.name, {})
            for name in STEPS:
                entry = steps.setdefault(name, {})
                if entry.get('done') or name not in context.steps:
                    continue
                context.before_batch()
                try:
                    STEP_ACTIONS[name](part, entry, context)
                except (BlockingIOError, TimeoutError) as error:
                    raise Stopped('LOCK_BUSY') from error
                except Stopped:
                    raise
                except STEP_ERRORS as error:
                    # Recorded, not retried for this evidence; a reopened RUN starts over.
                    entry['error'] = f'{type(error).__name__}: {str(error)[:300]}'
                entry.update(done=True, finished_epoch=time.time())
                context.flush()
        if context.steps != STEPS:
            context.flush()
            return dict(status='PARTIAL', steps=list(context.steps))
        progress['complete'] = True
        progress['completed_epoch'] = time.time()
        context.flush()
        return dict(status='COMPLETE')
    except Stopped as stopped:
        progress['last_stop'] = dict(reason=str(stopped), epoch=time.time())
        context.flush()
        return dict(status='STOPPED', reason=str(stopped))


def lifecycle_pass(molecule, storage_lock, *, active_namespace=None, stop=None, workers=2, samplers=True,
                   now=None):
    """One bounded pass over a molecule; returns a summary. `stop()` ends it between batches.

    Only one pass per molecule runs at a time (STORAGE_RUN_LIFECYCLE.lock next
    to the maintenance lock); a concurrent caller gets status BUSY.

    Every write to an ended RUN makes the live storage sampler measure that
    RUN again instead of reusing its subtotal. A pass therefore writes few
    RUNs: the RUN it maintains (recorded first), and RUN_END.json for at most
    RECORDS_PER_PASS interrupted RUNs, which start qualifying only with it.
    """
    from compact_rpe_pbs_q3_results import hold_maintenance
    from sweep_rpe_pbs_ended_storage import live_settings

    molecule, storage_lock = Path(molecule).resolve(), Path(storage_lock)
    active = Path(active_namespace).resolve() if active_namespace else None
    stop = stop or (lambda: False)
    guard = os.open(storage_lock.with_name(GUARD), os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    try:
        try:
            fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return dict(status='BUSY')
        summary = dict(status='IDLE', recorded=[], deferred={})
        closed = []
        for run in molecule_runs(molecule):
            if run == active:
                continue
            try:
                state = lifecycle.run_state(run)
            except (OSError, ValueError, KeyError, TypeError):
                summary['deferred'][run.name] = 'STATE_UNREADABLE'
                continue
            if state and state['state'] != 'OPEN':
                closed.append((run, state))
        unrecorded = {run for run, state in closed if lifecycle.current_end_record(run, state) is None}

        def wait():
            if stop():
                raise Stopped('PASS_BUDGET')

        def record(runs):
            with ExitStack() as stack:
                hold_maintenance(stack, storage_lock, wait, samplers=samplers)
                for run in runs:
                    saved = lifecycle.record_end(run)
                    if saved is not None:
                        unrecorded.discard(run)
                        summary['recorded'].append(dict(run=run.name, state=saved['state']))

        interrupted = sorted((state['ended_epoch'] or 0, run.name, run) for run, state in closed
                             if run in unrecorded and state['state'] == 'INTERRUPTED')
        try:
            if interrupted:
                record([run for *_, run in interrupted[:RECORDS_PER_PASS]])
        except (Stopped, BlockingIOError) as error:
            return dict(summary, status='STOPPED', reason=type(error).__name__)
        if summary['recorded']:
            summary['status'] = 'RECORDED'
        candidates = []
        for run, state in closed:
            generation = lifecycle.maintainable_generation(run, now=now)
            if generation is None:
                summary['deferred'][run.name] = 'HELD' if state['state'] == 'INTERRUPTED' else 'UNVERIFIED'
                continue
            progress = read_progress(run, generation)
            if not progress.get('complete'):
                ended = state['ended_epoch'] if state['ended_epoch'] is not None else 0
                candidates.append((ended, run.name, run, progress))
        if not candidates or stop():
            return summary
        live = live_settings(molecule.parent)

        def readers(run, rows=None):
            return [(session, allocation) for session, allocation, text in
                    (live_settings(molecule.parent) if rows is None else rows) if run.name in text]

        for _, _, run, progress in sorted(candidates, key=lambda row: row[:2]):
            steps = allowed_steps(readers(run, live))
            pending = [name for part in lifecycle.run_parts(run) for name in steps
                       if not progress['parts'].get(part.name, {}).get(name, {}).get('done')]
            if steps != STEPS and not pending:
                summary['deferred'][run.name] = 'LIVE_READER'
                continue
            try:
                if run in unrecorded:
                    record([run])
            except (Stopped, BlockingIOError) as error:
                return dict(summary, status='STOPPED', reason=type(error).__name__)
            generation = lifecycle.maintainable_generation(run, now=now)
            if generation is None:
                summary['deferred'][run.name] = 'UNVERIFIED'
                continue
            progress = read_progress(run, generation)
            context = Context(run, generation, progress, storage_lock, stop=stop, workers=workers,
                              samplers=samplers, now=now, live_reader=readers, steps=steps)
            result = maintain_run(context)
            return dict(summary, run=run.name, state=generation[0][0], **result)
        return summary
    finally:
        os.close(guard)


def status(molecule):
    rows = []
    for run in molecule_runs(molecule):
        try:
            state = lifecycle.run_state(run)
        except (OSError, ValueError, KeyError, TypeError) as error:
            rows.append(dict(run=run.name, state='UNREADABLE', error=str(error)[:200]))
            continue
        if state is None:
            continue
        row = dict(run=run.name, state=state['state'])
        if state['state'] == 'OPEN':
            row['open_session'] = state['open_session']
        else:
            record = lifecycle.current_end_record(run, state)
            generation = lifecycle.maintainable_generation(run)
            row.update(ended_epoch=state['ended_epoch'],
                       sessions=dict(Counter(session['kind'] for session in state['sessions'])),
                       recorded=record is not None, operator_hold=(run/lifecycle.HOLD_RECORD).exists(),
                       hold_waived=bool(record and record.get('hold_waived')), maintainable=generation is not None)
            if generation is not None:
                progress = read_progress(run, generation)
                row.update(complete=bool(progress.get('complete')),
                           steps_done=sum(1 for steps in progress['parts'].values()
                                          for entry in steps.values() if entry.get('done')),
                           step_errors=sum(1 for steps in progress['parts'].values()
                                           for entry in steps.values() if entry.get('error')))
        rows.append(row)
    return rows


def set_hold(run, reason=None):
    from trottertracks.rpe_q3_coordinator import atomic_json
    from trottertracks.rpe_worker_storage import historical_storage_mutation

    path = run/lifecycle.HOLD_RECORD
    with historical_storage_mutation(run):
        if reason is None:
            path.unlink(missing_ok=True)
        else:
            atomic_json(path, dict(reason=reason, epoch=time.time()))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('command', choices=('status', 'record', 'pass', 'hold', 'release', 'waive-hold'))
    parser.add_argument('--molecule', type=Path, help='<root>/<molecule> holding the PBS RUN namespaces')
    parser.add_argument('--run', type=Path, help='<root>/<molecule>/<namespace> for hold/release/waive-hold')
    parser.add_argument('--storage-lock', type=Path, help='The molecule STORAGE_COPY_RECLAIM.lock')
    parser.add_argument('--reason', help='Operator reason for hold and waive-hold')
    parser.add_argument('--seconds', type=int, default=600, help='pass: time budget')
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--no-sampler-wait', action='store_true',
                        help='Publish while live storage samplers scan (only where admission no longer '
                             'depends on storage measurement)')
    args = parser.parse_args()
    paths = [path for path in (args.molecule, args.run, args.storage_lock) if path is not None]
    if not all(path.is_absolute() for path in paths):
        parser.error('Use absolute paths')
    if args.command in ('hold', 'release', 'waive-hold'):
        if args.run is None or not RUN_NAME.fullmatch(args.run.name) or not (args.run/'allocations').is_dir():
            parser.error('--run must name a PBS RUN namespace')
        if args.command != 'release' and not (args.reason or '').strip():
            parser.error('--reason is required')
    elif args.molecule is None or not args.molecule.is_dir():
        parser.error('--molecule must name a molecule directory')
    if args.command in ('record', 'pass', 'waive-hold'):
        if args.storage_lock is None or args.storage_lock.name != 'STORAGE_COPY_RECLAIM.lock':
            parser.error('Use the molecule storage maintenance lock')
        from rpe_pbs_file_assignment import on_compute_node
        on_compute_node()
        os.nice(10)
    if args.command == 'status':
        for row in status(args.molecule):
            print(json.dumps(row), flush=True)
        return 0
    if args.command in ('hold', 'release'):
        set_hold(args.run.resolve(), args.reason.strip() if args.command == 'hold' else None)
        print(json.dumps(dict(run=str(args.run), hold=args.command == 'hold')), flush=True)
        return 0
    if args.command == 'waive-hold':
        from compact_rpe_pbs_q3_results import hold
        with ExitStack() as stack:
            hold(stack, args.storage_lock)
            record = lifecycle.record_end(args.run.resolve(), waive_hold=args.reason)
        print(json.dumps(dict(run=str(args.run), state=record and record['state'],
                              hold_waived=record and record.get('hold_waived'))), flush=True)
        return 0 if record else 1
    if args.command == 'record':
        from compact_rpe_pbs_q3_results import hold
        recorded = []
        with ExitStack() as stack:
            hold(stack, args.storage_lock)
            for run in molecule_runs(args.molecule.resolve()):
                state = lifecycle.run_state(run)
                if state and state['state'] != 'OPEN' and lifecycle.current_end_record(run, state) is None:
                    recorded.append(dict(run=run.name, state=lifecycle.record_end(run)['state']))
        print(json.dumps(dict(recorded=recorded)), flush=True)
        return 0
    deadline = time.monotonic()+args.seconds
    result = lifecycle_pass(args.molecule, args.storage_lock, stop=lambda: time.monotonic() >= deadline,
                            workers=args.workers, samplers=not args.no_sampler_wait)
    print(json.dumps(result), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
