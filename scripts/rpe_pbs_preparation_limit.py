#!/usr/bin/env python3
"""Set or clear the optional long-preparation admission limit on the owner node."""
import argparse
import json
import math
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from trottertracks.rpe_keeper_handoff import _publish


def configure(allocation, minutes):
    allocation = allocation.resolve()
    spec = json.loads((allocation/'SPEC.json').read_bytes())
    job = json.loads((allocation/'SESSION_START.json').read_bytes())['job_id']
    pbs = spec['profile']['pbs']
    if (not job or os.environ.get('PBS_JOBID') != job or spec['token'] != allocation.name
            or (allocation/'SESSION_END.json').exists() or not pbs.get('offline_common_controller')
            or not json.loads(Path(pbs['offline_plan']['path']).read_bytes())['round'].get('hchain')):
        raise ValueError('Expected the active independent H-chain session on its PBS node')
    path = allocation/'KEEPER_PREPARATION_LIMIT.json'
    if minutes is None:
        path.unlink(missing_ok=True)
        return
    if not math.isfinite(minutes*60) or minutes <= 0:
        raise ValueError('Expected positive finite minutes')
    active = json.loads((allocation/'CONTROLLER_ROLLOVER.json').read_bytes())
    if not (Path(active['worker_root'])/'src/trottertracks/rpe_keeper_handoff.py').is_file():
        raise ValueError('The current controller lacks preparation admission support')
    _publish(path, dict(session=allocation.name, job=job, seconds=minutes*60))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--allocation', type=Path, required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--minutes', type=float)
    group.add_argument('--clear', action='store_true')
    args = parser.parse_args()
    configure(args.allocation, args.minutes)
