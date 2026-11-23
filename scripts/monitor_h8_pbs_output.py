#!/usr/bin/env python3
"""Measure a running H8 team's shared PBS output and stop intake at its limit."""

import argparse
import json
from pathlib import Path, PurePosixPath
import shlex
import subprocess
import sys
import time


GIB = 1024**3
TERMINAL = {"F", "FINISHED_SAVED_WORKER", "SUBMIT_REJECTED"}


def allocated_bytes(alias, directory):
    command = shlex.join(["du", "-sx", "-B1", "--", str(directory)])
    result = subprocess.check_output(
        ["ssh", "-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", alias, command],
        text=True, timeout=30,
    )
    return int(result.split(maxsplit=1)[0])


def observe(connection, token, expected_job, limit_bytes):
    status = connection.call(dict(action="h8_status", token=token))
    if status["job_id"] != expected_job or status["nodes"] != 2:
        raise ValueError("PBS job or allocation differs from the selected H8 run")
    settings = connection.settings
    output = PurePosixPath(settings["remote_root"]) / "allocations" / token
    used = allocated_bytes(settings["ssh_alias"], output)
    if status["state"] in TERMINAL:
        phase = "FINISHED"
    elif status["stop_requested"]:
        phase = "DRAINING"
    elif used >= limit_bytes:
        phase = "STORAGE_LIMIT_REACHED"
    else:
        phase = "ACCEPTING"
    return dict(job_id=expected_job, nodes=status["nodes"], used_bytes=used, limit_bytes=limit_bytes,
                output_directory=str(output), phase=phase, sampled_epoch=time.time())


def reclaim_output(report, profile, *, check=False, pending=False):
    command = ["nice", "-n", "10", profile["python"], "-B", "-", report["output_directory"],
               profile["deployment"]["code"] + "/src", str(report["reclaim_start_bytes"]),
               str(report["reclaim_target_bytes"])]
    if check:
        command.append("--check")
    if pending:
        command.append("--continue-reclaim")
    source = Path(__file__).with_name("reclaim_h8_q3_output.py").read_text()
    reply = subprocess.check_output(
        ["ssh", "-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", profile["gateway"]["ssh_alias"],
         shlex.join(command)], input=source, text=True, timeout=45,
    )
    return json.loads(reply)


def update_reclaim(report, profile, start, target, *, check=False, pending=False):
    report.update(reclaim_start_bytes=start, reclaim_target_bytes=target)
    active = report["phase"] in ("ACCEPTING", "STORAGE_LIMIT_REACHED")
    due = report["used_bytes"] >= start or (pending and report["used_bytes"] > target)
    report["reclaim_pending"] = active and pending and report["used_bytes"] > target
    if check or (active and due):
        try:
            reclaim = reclaim_output(report, profile, check=check, pending=pending)
            report.update(reclaim=reclaim, used_bytes=reclaim["used_bytes"],
                          reclaim_pending=active and reclaim["archived"] > 0 and reclaim["used_bytes"] > target)
            if report["phase"] in ("ACCEPTING", "STORAGE_LIMIT_REACHED"):
                report["phase"] = "STORAGE_LIMIT_REACHED" if report["used_bytes"] >= report["limit_bytes"] else "ACCEPTING"
        except (OSError, ValueError, KeyError, subprocess.SubprocessError) as error:
            # The preceding size observation still controls admission if cleanup fails.
            report["reclaim_error"] = type(error).__name__
            if check:
                raise


def apply_limit(report, request_stop, connection, token):
    if report["phase"] == "STORAGE_LIMIT_REACHED":
        request_stop()
        connection.call(dict(action="h8_status", token=token, stop=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--job", required=True)
    parser.add_argument("--limit-gib", type=int, required=True)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.limit_gib <= 0:
        parser.error("limit must be positive")
    run = args.run.resolve()
    boot = json.loads((run / "CONTROLLER_CONFIG.json").read_text())
    if boot["entry"] != "h8-pbs":
        parser.error("the selected run must use the H8 PBS entry")
    sys.path.insert(0, str(Path(boot["code_root"]) / "src"))
    from trottertracks.rpe_h8_pbs_entry import gateway
    from trottertracks.rpe_local0_search import Gateway, load, write
    from trottertracks.rpe_worker_storage import reclaim_watermarks

    start, target = reclaim_watermarks(args.limit_gib * GIB, proactive=True)

    spec = load(run / "ROUND.json")
    connection = gateway(spec, run)
    stop_file = run / "STOP_REQUESTED.json"
    status_file = run / "PBS_H8_STORAGE.json"

    def request_stop():
        if not stop_file.exists():
            Gateway(boot).handle(dict(action="stop", run_id=run.name))

    previous = load(status_file) if status_file.is_file() else {}
    pending = previous.get("job_id") == args.job and previous.get("reclaim_pending") is True
    try:
        while True:
            report = observe(connection, run.name, args.job, args.limit_gib * GIB)
            update_reclaim(report, spec["h8_pbs"], start, target, check=args.check, pending=pending)
            pending = report["reclaim_pending"]
            if args.check:
                print(json.dumps(report))
                return
            write(status_file, report)
            apply_limit(report, request_stop, connection, run.name)
            if report["phase"] == "FINISHED":
                return
            time.sleep(15)
    finally:
        connection.close()


if __name__ == "__main__":
    main()
