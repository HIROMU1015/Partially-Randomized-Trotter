#!/usr/bin/env python3
"""Apply a reviewed Q3 certificate selection to a settled PBS RUN."""

import argparse
from contextlib import ExitStack
from fractions import Fraction
from functools import lru_cache
import json
import os
from pathlib import Path
import re
import sqlite3
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))

from compact_rpe_pbs_q3_results import hold, hold_maintenance
from rpe_hchain_preparation_reuse import read_ended_pbs_queue
from rpe_hchain_q3 import METHOD_LABELS, check_registered_prices
from rpe_pbs_file_assignment import on_compute_node
from trottertracks.rpe_pbs_delivery_retention import require_ended
from trottertracks.rpe_q3_certificate_removal import (
    InvalidRemoval, MEETS, _quoted_cost, _read, _sha, remove_certificate, restore_regenerated,
    strictly_costlier, successful_outcome,
)
from trottertracks.rpe_q3_coordinator import verified_staged_result
from trottertracks.rpe_q3_store import digest
from trottertracks.rpe_worker_storage import historical_storage_mutation


def _id(value, width):
    if not isinstance(value, str) or re.fullmatch(r'[0-9a-f]{%d}' % width, value) is None:
        raise ValueError('Invalid PBS result identifier')
    return value


def _owned(db, reference):
    row = db.execute("""SELECT method,attempt_id,completion_sha256,request_sha256
                        FROM jobs WHERE job_id=? AND state='ACCEPTED' AND adopted_epoch IS NOT NULL""",
                     (_id(reference['job_id'], 20),)).fetchone()
    if row is None or list(row[1:]) != [reference[key] for key in (
            'attempt_id', 'completion_sha256', 'request_sha256')]:
        raise InvalidRemoval('Accepted owner has changed')
    if row[0] not in ('FULL_PF', 'TRUNCATED_PF', 'PR_DF', 'PR_PAULI'):
        raise InvalidRemoval('Only H-chain Q3 jobs are eligible')
    _id(row[1], 32)
    return row


def _paths(part, row, reference):
    job_id = reference['job_id']
    return part/'distributed/transfers'/job_id/row[1], part/'jobs'/row[0]/job_id


def _part_plan(part):
    plan = _read(part/'ROUND.json')['hchain']['plan']
    return {'path': plan['path'], 'sha256': _id(plan['sha256'], 64)}


def _fraction(value):
    return Fraction(value['numerator'], value['denominator'])


@lru_cache(maxsize=256)
def _registered_price(path, expected_sha, size, mtime_ns, ctime_ns):
    # The stat fields bind the cache to the immutable registration.
    if _sha(path) != expected_sha:
        raise InvalidRemoval('Registered price changed')
    result = _read(path)
    info = path.stat()
    if (info.st_size, info.st_mtime_ns, info.st_ctime_ns) != (size, mtime_ns, ctime_ns):
        raise InvalidRemoval('Registered price changed during the read')
    return result


def _check_quote(part, request, quote, policy):
    """Tie reviewed costs to the exact saved allocation and compiled prices."""
    source = quote['source']
    if source == 'REQUEST.cost':
        if policy != 'point' or _quoted_cost(quote, 'value') != _fraction(request['cost']):
            raise InvalidRemoval('Quote differs from the fixed request price')
        return
    cid, method = _id(request['configuration_id'], 64), request['method']
    route = request['route']
    path = part/'cases'/cid/'REGISTERED_PRICES.json'
    info = path.stat()
    registration = _registered_price(path, _id(source['registered_sha256'], 64),
                                     info.st_size, info.st_mtime_ns, info.st_ctime_ns)
    bundle = route['configurations'][cid]
    shots = {'X': request['N_X'], 'Y': request['N_Y']}
    price = check_registered_prices(registration, bundle['signal_packet']['sha256'],
                                    route['binding']['compiler'], METHOD_LABELS[method], len(shots['X'])-1)
    if (price['configuration_id'] != cid or price['configuration_sha256'] != bundle['configuration']['sha256']
            or len(shots['X']) != len(shots['Y'])):
        raise InvalidRemoval('Price registration differs from the fixed request allocation')
    axes = price['axes']
    cost = sum(shots[axis['axis']][axis['m']]*_fraction(axis['unit_price_RZ']) for axis in axes)
    if cost != _quoted_cost(quote, 'value'):
        raise InvalidRemoval('Quote differs from the saved compiled price')
    if policy == 'conservative':
        if (method not in ('FULL_PF','TRUNCATED_PF')
                or any(axis['kind'] != 'DIRECT_COMPILED_RZ' for axis in axes)
                or any(_quoted_cost(quote, bound) != cost for bound in ('lower','upper'))):
            raise InvalidRemoval('No saved guaranteed cost interval for this allocation')


def run(parts, storage_lock, records, *, enabled=False, protected=(), progress=None):
    """Each record binds exact quotes to two adopted ledger owners in the RUN."""
    if not enabled:
        return {'enabled': False, 'removed': 0, 'reclaimed_bytes': 0, 'skipped': 0}
    progress = progress or (lambda row: print(json.dumps(row), flush=True))
    totals = {'enabled': True, 'removed': 0, 'reclaimed_bytes': 0, 'skipped': 0}
    protected = frozenset(protected)
    known_witnesses = set()
    for entry in records:
        job_id = None
        try:
            if isinstance(entry, str):
                entry = json.loads(entry)
            trial, witness = entry['trial'], entry['witness']
            job_id = trial['job_id']
            part, witness_part = parts[trial['part']], parts[witness['part']]
            scope = entry['scope']
            if job_id in protected or scope not in ('method', 'molecule'):
                raise InvalidRemoval('Report-protected trial or invalid comparison scope')
            policy = entry['price_policy']
            if not strictly_costlier(trial['quote'], witness['quote'], policy):
                raise InvalidRemoval('No strict cost separation')
            if ((part.parents[2]/'RUN_SEAL').exists() or
                    (witness_part.parents[2]/'RUN_SEAL').exists()):
                raise InvalidRemoval('Sealed RUN requires an explicit seal-preserving migration')
            with ExitStack() as stack:
                hold_maintenance(stack, storage_lock, attempts=1, lock_timeout=0)
                for path in sorted({part, witness_part}):
                    hold(stack, path/'OWNER.lock', timeout=0)
                    require_ended(path)
                if _part_plan(part) != entry['plan'] or _part_plan(witness_part) != entry['plan']:
                    raise InvalidRemoval('Cost comparison belongs to another fixed PLAN')
                # Immutable ended snapshots are reused by the caller's part
                # maintenance later. Point checks here do not scan the ledger.
                def connection(path):
                    queue = path/'distributed/QUEUE.sqlite3'
                    wal = queue.with_name(queue.name+'-wal')
                    journal = queue.with_name(queue.name+'-journal')
                    if any(p.is_file() and p.stat().st_size for p in (wal, journal)):
                        raise InvalidRemoval('Ended ledger needs a settled checkpoint before use')
                    return stack.enter_context(read_ended_pbs_queue(queue))
                db = connection(part)
                witness_db = db if witness_part == part else connection(witness_part)
                owner, winner = _owned(db, trial), _owned(witness_db, witness)
                if scope == 'method' and owner[0] != winner[0]:
                    raise InvalidRemoval('Witness is outside the trial method')
                stage, job = _paths(part, owner, trial)
                witness_stage, witness_job = _paths(witness_part, winner, witness)
                witness_request = _read(witness_job/'REQUEST.json')
                witness_outcome = _sha(witness_job/'OUTCOME.json')
                if digest(witness_request) != winner[3]:
                    raise InvalidRemoval('MEETS witness request has changed')
                witness_key = (witness_stage, winner[2], witness_outcome)
                if witness_key not in known_witnesses:
                    if not verified_staged_result(witness_stage, witness_job, winner[2]):
                        raise InvalidRemoval('MEETS witness failed its accepted transfer check')
                    known_witnesses.add(witness_key)
                trial_request = _read(job/'REQUEST.json')
                if digest(trial_request) != owner[3]:
                    raise InvalidRemoval('Trial request has changed')
                _check_quote(part, trial_request, trial['quote'], policy)
                _check_quote(witness_part, witness_request, witness['quote'], policy)
                if (trial_request['route']['binding'] != witness_request['route']['binding'] or
                        trial_request['route']['view_commit'] != witness_request['route']['view_commit']):
                    raise InvalidRemoval('MEETS witness has different fixed science')

                def confirm():
                    return (_owned(db, trial) == owner and _owned(witness_db, witness) == winner
                            and _sha(witness_job/'OUTCOME.json') == witness_outcome
                            and successful_outcome(witness_job, MEETS))

                with historical_storage_mutation(part):
                    reclaimed = remove_certificate(stage, job, owner[2], owner[3],
                                                   decision=entry, confirm=confirm, epoch=time.time())
            totals['reclaimed_bytes'] += reclaimed
            totals['removed'] += bool(reclaimed)
            progress(dict(job_id=job_id, reclaimed_bytes=reclaimed))
        except (OSError, ValueError, TypeError, KeyError, ArithmeticError, sqlite3.Error,
                subprocess.SubprocessError) as error:
            totals['skipped'] += 1
            progress(dict(job_id=job_id, skipped=str(error)))
    return totals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--storage-lock', type=Path, required=True)
    parser.add_argument('--selection', type=Path, help='JSONL with trial, witness, fixed plan and exact cost quotes')
    parser.add_argument('--protected', type=Path, help='JSON list of protected job IDs from reports and manuscripts')
    parser.add_argument('--enable-certificate-removal', action='store_true')
    parser.add_argument('--restore', type=Path, metavar='REGENERATED_PROOF')
    parser.add_argument('--part')
    parser.add_argument('--job-id')
    args = parser.parse_args()
    if not (args.enable_certificate_removal or args.restore):
        print(json.dumps(run({}, None, ())))
        return
    if (not os.environ.get('PBS_JOBID')
            or not args.run.is_absolute() or not args.storage_lock.is_absolute()
            or args.storage_lock.name != 'STORAGE_COPY_RECLAIM.lock'):
        parser.error('Use absolute paths and the existing storage lock on a PBS compute node')
    on_compute_node()
    namespace = args.run.resolve()
    if (namespace/'RUN_SEAL').exists():
        parser.error('Preserve the existing RUN seal')
    parts = {path.name: path for path in sorted((namespace/'independent-search/parts').iterdir())
             if re.fullmatch('[0-9a-f]{20}', path.name) and path.is_dir() and not path.is_symlink()}
    storage_lock = args.storage_lock.resolve()
    if args.restore:
        if args.enable_certificate_removal or not args.part or not args.job_id:
            parser.error('Restore requires --part and --job-id and takes no removal flag')
        part = parts[args.part]
        with ExitStack() as locks:
            hold_maintenance(locks, storage_lock, attempts=1, lock_timeout=0)
            hold(locks, part/'OWNER.lock', timeout=0)
            require_ended(part)
            with read_ended_pbs_queue(part/'distributed/QUEUE.sqlite3') as db:
                row = db.execute("""SELECT method,attempt_id,completion_sha256 FROM jobs
                                    WHERE job_id=? AND state='ACCEPTED'""", (_id(args.job_id, 20),)).fetchone()
                if row is None:
                    raise InvalidRemoval('No accepted Q3 owner to restore')
                stage, job = _paths(part, row, {'job_id': args.job_id})
                with historical_storage_mutation(part):
                    print(restore_regenerated(stage, job, row[2], args.restore))
        return
    if not args.selection or not args.protected:
        parser.error('Removal requires --selection and --protected')
    protected = json.loads(args.protected.read_bytes())
    if not isinstance(protected, list) or any(not re.fullmatch('[0-9a-f]{20}', key) for key in protected):
        parser.error('Expected a JSON list of protected job IDs')
    with args.selection.open() as stream:
        selections = (line for line in stream if line.strip())
        print(json.dumps(run(parts, storage_lock, selections, enabled=True, protected=protected)))


if __name__ == '__main__':
    main()
