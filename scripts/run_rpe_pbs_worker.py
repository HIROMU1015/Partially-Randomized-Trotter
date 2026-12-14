#!/usr/bin/env python3
"""Run the existing durable worker inside one explicitly allocated PBS node."""
import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from trottertracks.rpe_pbs_worker import run
from trottertracks.rpe_pbs_paths import worker_git_environment


def main():
    os.environ.update(worker_git_environment())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profile', type=Path, required=True)
    parser.add_argument('--allocation-dir', type=Path,
                        help='Persistent shared spool for this PBS allocation')
    parser.add_argument('--poll-seconds', type=float, default=1.)
    parser.add_argument('--minimal-session', action='store_true')
    parser.add_argument('--check-imports', action='store_true')
    args = parser.parse_args()
    if args.minimal_session:
        from rpe_minimal_keeper import supervise
        if args.check_imports:
            import run_rpe_minimal
            return 0
        profile = json.loads(args.profile.read_bytes())
        session = Path(profile['pbs']['allocation_dir']).resolve()
        if args.profile.resolve() != session/'PROFILE.json':
            raise ValueError('Expected keeper session profile')
        spec = json.loads((session/'SPEC.json').read_bytes())
        slot = spec['managed_reservation']['slot']
        control = ROOT.parent/'control'/(slot+'.json')
        return supervise(control, profile['host_id'], session=session)
    if args.check_imports:
        parser.error('--check-imports requires --minimal-session')
    return run(args.profile, allocation_dir=args.allocation_dir,
               poll_seconds=args.poll_seconds)


if __name__ == '__main__':
    raise SystemExit(main())
