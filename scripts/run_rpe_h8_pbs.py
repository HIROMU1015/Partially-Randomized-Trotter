#!/usr/bin/env python3
"""Track an H8 team through the ordinary controller's existing PBS gateway."""

import argparse
import json
from pathlib import Path
import signal
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from trottertracks.rpe_h8_pbs_entry import allocation, gateway, summary
from trottertracks.rpe_local0_search import load, write


def run_team(run, spec):
    connection = gateway(spec, run)
    job = allocation(spec, run)
    token = job["token"]
    stop_path = run / "STOP_REQUESTED.json"
    interrupted = False
    monitor = None
    storage_limit = spec["h8_pbs"].get("storage_limit_gib")

    def request_stop(_signum, _frame):
        nonlocal interrupted
        interrupted = True

    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)
    try:
        # The token is stable across controller restarts. The existing gateway
        # intent/receipt protocol owns submission and reconciles a lost answer.
        if stop_path.exists() or interrupted:
            return 2
        connection.call(dict(action="ensure", spec=job))
        while True:
            status = connection.call(dict(action="h8_status", token=token, stop=stop_path.exists() or interrupted))
            result = status.pop("result", None)
            write(run / "PBS_H8_STATUS.json", status)
            if result is not None:
                write(run / "ROUND_RESULT.json", result)
            state = status["state"]
            if storage_limit and status["job_id"] and state in ("Q", "R", "H") and monitor is None:
                script = Path(__file__).with_name("monitor_h8_pbs_output.py")
                with (run / "PBS_H8_STORAGE.log").open("a") as log:
                    monitor = subprocess.Popen([sys.executable, "-B", str(script), "--run", str(run),
                        "--job", status["job_id"], "--limit-gib", str(storage_limit)],
                        stdout=log, stderr=subprocess.STDOUT)
            if monitor is not None and monitor.poll() is not None:
                if state in ("Q", "R", "H") and not stop_path.exists():
                    write(stop_path, dict(reason="H8_STORAGE_MONITOR_EXITED", returncode=monitor.returncode))
            if state in ("F", "FINISHED_SAVED_WORKER"):
                return 0 if status["exit_status"] == 0 and result is not None else 2
            if state in ("SUBMIT_REJECTED", "SUBMIT_AMBIGUOUS_HOLD", "HISTORY_MISSING_RECONCILE_SPOOL"):
                return 2
            time.sleep(spec["h8_pbs"]["gateway"].get("poll_seconds", 5))
    finally:
        connection.close()
        if monitor is not None and monitor.poll() is None:
            monitor.terminate()
            monitor.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--problem", type=Path, required=True)
    parser.add_argument("--round", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()
    spec = load(args.round)
    if args.plan_only:
        print(json.dumps(dict(summary(spec), scientific_calls=0)))
        return 0
    return run_team(args.run_dir, spec)


if __name__ == "__main__":
    raise SystemExit(main())
