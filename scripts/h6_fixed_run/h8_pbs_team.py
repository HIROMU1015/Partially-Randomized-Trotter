"""Launch one preparation process per node of the same PBS allocation."""

from contextlib import contextmanager
import json
import os
from pathlib import Path
import subprocess
import time


def node_ranks(nodefile, hostname):
    """PBS_NODEFILE can repeat a hostname for multiple ranks on that node."""
    def short(name):
        return name.split(".", 1)[0].lower()

    nodes = {}
    for rank, node in enumerate(Path(nodefile).read_text().splitlines()):
        if node.strip():
            nodes.setdefault(short(node.strip()), rank)
    primary = short(hostname)
    if primary not in nodes or len(nodes) < 2:
        raise ValueError("H8 multi-PBS preparation requires at least two allocated nodes")
    nodes.pop(primary)
    return tuple(nodes.values())


class PreparationTeam:
    def __init__(self, primary, jobs):
        self.primary = primary
        self.jobs = jobs

    def poll(self):
        statuses = [process.poll() for process in self.jobs]
        if any(status is None for status in statuses):
            return None
        return next((status for status in statuses if status), 0)

    def wait(self):
        return next((status for status in [job.wait() for job in self.jobs] if status), 0)


@contextmanager
def preparation_team(command, secondary_command, ranks=(), *, run, pass_fds=(), env=None):
    """Reuse PBS TM rather than launching an independent second run."""
    size = len(ranks) + 1
    if ranks:
        command = [*command, "--node-workers", str(size), "--node-index", "0"]
    jobs = [subprocess.Popen(command, pass_fds=pass_fds, env=env)]
    try:
        if ranks:
            ready = run / "PBS_PREPARATION_TEAM.json"
            while not ready.is_file():
                code = jobs[0].poll()
                if code is not None:
                    raise subprocess.CalledProcessError(code or 2, command)
                time.sleep(.1)
            definition = json.loads(ready.read_text())
            if definition["job"] != os.environ.get("PBS_JOBID") or definition["count"] != size:
                raise ValueError("H8 preparation team belongs to a different PBS allocation")
        for index, rank in enumerate(ranks, 1):
            remote = ["/opt/pbs/bin/pbsdsh", "-n", str(rank), "--", *secondary_command,
                      "--node-workers", str(size), "--node-index", str(index)]
            jobs.append(subprocess.Popen(remote, env=env))
        yield PreparationTeam(jobs[0], jobs)
    except BaseException:
        if ranks and any(job.poll() is None for job in jobs):
            (run / "STOP_REQUESTED.json").touch(exist_ok=True)
        raise
    finally:
        for job in jobs:
            job.wait()


def await_team(run, index, count):
    from h6_scope import read

    ready = run / "PBS_PREPARATION_TEAM.json"
    parent = os.environ.get("PBS_JOBID")
    while not ready.is_file():
        if (run / "STOP_REQUESTED.json").exists():
            return None
        time.sleep(.2)
    team = read(ready)
    if team["count"] != count or team["job"] != parent or not parent or not 0 < index < count:
        raise ValueError("H8 PBS worker does not belong to the selected preparation team")
    return team
