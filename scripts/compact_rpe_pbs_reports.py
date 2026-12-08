#!/usr/bin/env python3
"""Archive or restore saved reports from closed PBS run parts."""

import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from compact_rpe_pbs_q3_results import hold
from trottertracks.rpe_pbs_delivery_retention import require_ended
from trottertracks.rpe_saved_report import ROUND_REPORTS, compact_report, restore_report
from trottertracks.rpe_worker_storage import historical_storage_mutation


def run(part, storage_lock, *, prepare=False, restore=False, check_compatible=None, hold_storage=None,
        report=None):
    """`hold_storage(stack)` takes the storage lock (default: wait for it alone);
    `report(row)` receives each changed report (default: a JSON line on stdout)."""
    results = []
    for name in sorted(ROUND_REPORTS):
        with ExitStack() as locks:
            if hold_storage is None:
                hold(locks, storage_lock)
            else:
                hold_storage(locks)
            hold(locks, part / 'OWNER.lock')
            require_ended(part)
            if check_compatible is not None:
                check_compatible()
            path = part / name
            with historical_storage_mutation(part):
                if restore:
                    data = dict(restored=True) if restore_report(path) else None
                else:
                    data = compact_report(path, prepare=prepare, check_compatible=check_compatible)
            if data is not None:
                row = dict(report=str(path), **data)
                results.append(row)
                if report is None:
                    print(json.dumps(row), flush=True)
                else:
                    report(row)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--part', type=Path, required=True)
    parser.add_argument('--storage-lock', type=Path, required=True)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--apply', action='store_true', help='Use after archive-aware readers are in service')
    action.add_argument('--prepare', action='store_true', help='Verify the compressed copy and retain the ordinary report')
    action.add_argument('--restore', action='store_true', help='Restore ordinary paths for a fixed reader')
    args = parser.parse_args()
    if (not os.environ.get('PBS_JOBID') or not args.part.is_absolute()
            or not args.storage_lock.is_absolute() or args.storage_lock.name != 'STORAGE_COPY_RECLAIM.lock'):
        parser.error('Use absolute paths and the molecule storage lock inside the existing PBS allocation')
    os.nice(10)
    run(args.part, args.storage_lock, prepare=args.prepare, restore=args.restore)


if __name__ == '__main__':
    main()
