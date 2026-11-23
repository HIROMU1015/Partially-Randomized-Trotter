"""Q3 reservations for a PBS allocation shared with price preparation."""

from collections import Counter, defaultdict
import math
import threading
import time

from h6_preparation_pool import GIB
from h6_scope_worker import read, write


class Q3Memory:
    def __init__(self, run, connection, preparation, cpus, cold_bytes, total_cpus, budget):
        self.connection = connection
        self.preparation = preparation
        self.cpus = cpus
        self.cold_bytes = cold_bytes
        self.total_cpus = total_cpus
        self.budget = budget
        self.lock = threading.Lock()
        self.active = {}
        self.completed = Counter()
        self.peaks = defaultdict(int)
        for path in (run / "jobs").glob("*/*/Q3_MEMORY.json"):
            self.learn(read(path))

    def learn(self, measurement):
        peak = measurement["sampled_peak_rss_bytes"]
        if peak > 0 and measurement["usable"]:
            profile = (measurement["method"], tuple(measurement["shots"]))
            self.completed[profile] += 1
            self.peaks[profile] = max(self.peaks[profile], peak)

    def send(self, message, *, reply=False):
        if self.connection is None or self.preparation.poll() is not None:
            return None
        try:
            self.connection.send(message)
            if reply:
                while not self.connection.poll(.25):
                    if self.preparation.poll() is not None:
                        return None
                return self.connection.recv()
        except (BrokenPipeError, EOFError, ConnectionResetError):
            return None

    def acquire(self, task):
        with self.lock:
            shots = tuple(task.proposal["vector"])
            profile = (task.view.method, shots)
            # Use completed results for the same method and exact shot vector.
            calibrated = self.completed[profile] >= 2
            if not self.peaks and self.active:
                return False
            if not calibrated and any(not item["calibrated"] for item in self.active.values()):
                return False
            peak = self.peaks[profile]
            memory = (max(GIB, math.ceil(1.5 * peak)) if calibrated
                      else max(self.cold_bytes, math.ceil(1.5 * peak)))
            memory = min(memory, self.budget)
            used = sum(max(item["reserved_bytes"], item["live_bytes"]) for item in self.active.values())
            if used + memory > self.budget or (len(self.active) + 1) * self.cpus > self.total_cpus:
                return False
            granted = self.send(("acquire", task.job.name, self.cpus, memory), reply=True)
            if granted is False:
                return False
            if granted is None and self.preparation is not None:
                status = self.preparation.poll()
                if status is None:
                    return False
                if status != 0:
                    raise RuntimeError(f"Price preparation exited with status {status}")
            self.active[task.job] = dict(method=profile[0], shots=list(shots), calibrated=calibrated,
                reserved_bytes=memory, live_bytes=0, sampled_peak_rss_bytes=0,
                started=time.monotonic(), last_sample_record=0)
            return True

    def started(self, job, pid):
        with self.lock:
            self.send(("started", job.name, pid))

    def sample(self, job, rss_bytes):
        with self.lock:
            item = self.active.get(job)
            if item is not None:
                item["live_bytes"] = rss_bytes
                item["sampled_peak_rss_bytes"] = max(item["sampled_peak_rss_bytes"], rss_bytes)
                now = time.monotonic()
                if now - item["last_sample_record"] >= 5 and job.is_dir():
                    item["last_sample_record"] = now
                    write(job / "Q3_MEMORY.json", dict(item, usable=False, status="RUNNING",
                                                      wall_seconds=now - item["started"]))

    def finish(self, task, code):
        with self.lock:
            item = self.active.pop(task.job, None)
            if item is None:
                return
            self.send(("done", task.job.name))
        outcome = task.job / "OUTCOME.json"
        completed = read(outcome) if code == 0 and outcome.is_file() else {}
        status = completed.get("status")
        item.update(returncode=code, wall_seconds=time.monotonic() - item.pop("started"),
            usable=status in ("MODEL_BOUND_MEETS_ADOPTED_THRESHOLD", "MODEL_BOUND_EXCEEDS_ADOPTED_THRESHOLD",
                              "INCONCLUSIVE"), outcome_status=status,
            measurement="sampled sum of owned process and child RSS; shared pages may be counted twice")
        item["status"] = "FINISHED"
        item.pop("last_sample_record", None)
        if task.job.is_dir():
            write(task.job / "Q3_MEMORY.json", item)
        with self.lock:
            self.learn(item)
