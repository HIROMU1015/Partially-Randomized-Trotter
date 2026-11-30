"""Prepare a local history from an already transferred, ended PBS snapshot.

No network access, job submission, active-run changes or scientific evaluation.
"""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from trottertracks.rpe_pbs_ended_handoff import prepare_history


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('original-run', 'snapshot', 'scheduler-record', 'problem', 'output'):
        parser.add_argument('--'+name, type=Path, required=True)
    args = parser.parse_args()
    result = prepare_history(args.original_run,args.snapshot,args.scheduler_record,args.output,
                             json.loads(args.problem.read_bytes()))
    print(json.dumps(result,indent=2))


if __name__ == '__main__':
    main()
