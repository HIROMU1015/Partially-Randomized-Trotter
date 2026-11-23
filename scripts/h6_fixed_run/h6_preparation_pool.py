"""Use PBS CPU slots for signals and memory-weighted slots for pricing."""

from collections import defaultdict, deque
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager
from dataclasses import dataclass
import math
import multiprocessing as mp
from multiprocessing.connection import wait
from pathlib import Path
import resource
import time


GIB = 1 << 30
PRIORITY_REFRESH_SECONDS = 30
CONTEXT = mp.get_context("fork")
AXIS_OPEN, AXIS_RESERVED, AXIS_SERIAL, AXIS_PARALLEL = range(4)
_price_phases = None
_axis_slot = None


@dataclass
class ActivePrice:
    process: object
    connection: object
    profile: tuple
    memory: int
    path: Path
    axis_slot: object
    pair_memory: int
    extra_memory: int = 0
    extra_cpu: int = 0
    rss: int = 0
    sampled_peak: int = 0


class Q3Overlap:
    """Price supervisor owns both reservations while it admits new work."""

    def __init__(self, connection, total_cpus, standby_cpus=0, standby_memory=0):
        self.connection = connection
        self.total_cpus = total_cpus
        self.standby_cpus = standby_cpus
        self.standby_memory = standby_memory
        self.cpus = self.memory = 0
        self.jobs = {}
        self.request = None

    def receive(self):
        while self.connection is not None and self.connection.poll() and self.request is None:
            try:
                message = self.connection.recv()
            except EOFError:
                self.connection.close()
                self.connection = None
                self.standby_cpus = self.standby_memory = 0
                break
            if message == "release":
                self.cpus = self.memory = 0
            elif message[0] == "started":
                self.jobs[message[1]][2] = message[2]
            elif message[0] == "done":
                cpus, memory, _ = self.jobs.pop(message[1])
                self.cpus -= cpus
                self.memory -= memory
            else:
                self.request = message

    def memory_in_use(self):
        return self.memory + sum(max(0, current_rss(pid, True) - memory)
                                 for _, memory, pid in self.jobs.values() if pid is not None)

    def grant(self, occupied, free_memory):
        if self.connection is None or self.request is None:
            return
        request, self.request = self.request, None
        if request[0] == "acquire":
            _, job, cpus, memory = request
            accepted = (occupied + self.cpus + cpus <= self.total_cpus
                        and self.memory_in_use() + memory <= free_memory)
            if accepted:
                self.jobs[job] = [cpus, memory, None]
                self.cpus += cpus
                self.memory += memory
            self.connection.send(accepted)
            return
        wanted, cpus, memory = request
        slots = max(0, min(wanted, (self.total_cpus - occupied) // cpus, free_memory // memory))
        assert not self.cpus and not self.memory
        self.cpus, self.memory = cpus * slots, memory * slots
        self.connection.send(slots)


def price_size(cell, block_bound, stages):
    head = cell["q"] * stages * block_bound
    tail = cell["q"] * (cell["R_outer"] or 0) * ((cell["K"] or 0) + 1)
    return head, tail


def price_profile(size):
    # Round to powers of two so observations apply to similarly sized circuits.
    return tuple(0 if count == 0 else 1 << (count - 1).bit_length() for count in size)


def estimated_bytes(profile):
    head, tail = profile
    return GIB + head * 1024 + tail * (128 << 10)


def reserved_bytes(forecast, measured, successful, running):
    if successful >= 2:
        return max(GIB, math.ceil(measured * 1.5))
    return max(forecast * (2 if running and not successful else 1), math.ceil(measured * 1.5))


def peak_rss():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024


def record_price_phase(name, seconds, rss):
    if _price_phases is not None:
        _price_phases[name] = (seconds, rss)


def use_spare_axis():
    if _axis_slot is None:
        return False
    with _axis_slot.get_lock():
        parallel = _axis_slot.value == AXIS_RESERVED
        _axis_slot.value = AXIS_PARALLEL if parallel else AXIS_SERIAL
        return parallel


@contextmanager
def price_phase(name):
    if _price_phases is None:
        yield
        return
    began = time.monotonic()
    yield
    record_price_phase(name, time.monotonic() - began, peak_rss())


def measured_price(connection, execute, task, axis_slot):
    global _price_phases, _axis_slot
    _price_phases = {}
    _axis_slot = axis_slot
    with connection:
        cpu_start = time.process_time()
        error = None
        try:
            execute(task)
        except Exception as failure:
            error = f"{type(failure).__name__}: {failure}"[:1024]
        child = resource.getrusage(resource.RUSAGE_CHILDREN)
        cpu = time.process_time() - cpu_start + child.ru_utime + child.ru_stime
        connection.send((error, peak_rss(), cpu, _price_phases))


def result(process, connection):
    process.join()
    try:
        if process.exitcode != 0:
            return f"Price worker exited with status {process.exitcode}", 0, 0, {}
        return connection.recv()
    except EOFError:
        return "Price worker completed without accounting", 0, 0, {}
    finally:
        connection.close()
        process.close()


def current_rss(pid, include_children=False):
    rss = 0
    directory = Path(f"/proc/{pid}")
    try:
        value = next(line for line in (directory / "status").read_text().splitlines() if line.startswith("VmRSS:"))
        rss = int(value.split()[1]) * 1024
        if include_children:
            children = (directory / "task" / str(pid) / "children").read_text().split()
            rss += sum(current_rss(child, True) for child in children)
    except (OSError, StopIteration):
        pass
    return rss


def prices(jobs, execute, slots, memory, size_for, checkpoint, pair_memory_for=None, overlap=None,
           priority=None, size_for_job=None, skipped_prices=None, claim=None, stop_requested=None,
           refresh_priority=None):
    def queue(tasks, rank):
        grouped = defaultdict(list)
        for job in tasks:
            size = size_for_job(job) if size_for_job is not None else size_for(job[1])
            tier = rank(job) if rank is not None else 0
            grouped[tier, price_profile(size)].append((estimated_bytes(size), job))
        pending = {
            profile: deque(job for _, job in sorted(group, key=lambda entry: entry[0], reverse=True))
            for profile, group in grouped.items()
        }
        forecasts = {profile: estimated_bytes(profile[1]) for profile in pending}
        profiles = sorted(pending, key=lambda profile: (profile[0], -forecasts[profile]))
        return pending, forecasts, profiles

    def memory_profile(profile):
        ranking, shape = profile
        # The first part of a refreshed rank is the original exploration tier.
        # Keep RSS measurements with the same tier and shape when scores move.
        return (ranking[0], shape) if refresh_priority is not None else profile

    pending, forecasts, profiles = queue(jobs, priority)
    short_target = slots // 2
    short_limit = memory // slots
    observed = defaultdict(int)
    successes = defaultdict(int)
    by_phase = {}
    active = {}
    in_profile = defaultdict(int)
    reserved = 0
    errors = {}
    completed = 0
    skipped_cells, skipped_jobs = set(), 0
    peak_workers = peak_reserved = peak_worker_rss = 0
    extra_cpu = parallel_completed = 0
    cpu_seconds = 0.
    begin = time.monotonic()
    next_checkpoint = begin
    next_refresh = begin + PRIORITY_REFRESH_SECONDS

    try:
        while profiles or active:
            if stop_requested is not None and stop_requested():
                profiles.clear()
            if profiles and refresh_priority is not None and time.monotonic() >= next_refresh:
                rank = refresh_priority()
                queued = (job for profile in profiles for job in pending[profile])
                pending, forecasts, profiles = queue(queued, rank)
                next_refresh = time.monotonic() + PRIORITY_REFRESH_SECONDS
            newly_skipped = set(skipped_prices()) - skipped_cells if skipped_prices is not None else set()
            if newly_skipped:
                skipped_cells.update(newly_skipped)
                for profile in profiles[:]:
                    queued = pending[profile]
                    kept = deque(task for task in queued if not (
                        task[0] == "price" and task[1]["id"] in newly_skipped
                        and not task[3].exists() and not task[3].with_suffix(".started").exists()
                    ))
                    skipped_jobs += len(queued) - len(kept)
                    pending[profile] = kept
                    if not kept:
                        profiles.remove(profile)
            overrun = 0
            for job in active.values():
                job.rss = current_rss(job.process.pid, bool(job.extra_cpu))
                job.sampled_peak = max(job.sampled_peak, job.rss)
                overrun += max(0, job.rss - job.memory - job.extra_memory)
            price_slots, price_memory = slots, memory
            if overlap is not None:
                overlap.receive()
                overlap.grant(len(active) + extra_cpu, memory - reserved - overrun)
                price_slots = min(slots, overlap.total_cpus - max(overlap.cpus, overlap.standby_cpus))
                price_memory = memory - max(overlap.memory_in_use(), overlap.standby_memory)
            while profiles and len(active) + extra_cpu < price_slots:
                if stop_requested is not None and stop_requested():
                    profiles.clear()
                    break
                free = price_memory - reserved - overrun
                selected = None
                active_short = sum(estimated_bytes(job.profile[1]) <= short_limit for job in active.values())
                order = profiles
                if active_short < min(len(active), short_target):
                    # The first long task gets a head start. While it runs,
                    # use part of the CPU allocation for shorter tasks that fit.
                    order = sorted(profiles, key=lambda p: (
                        p[0], forecasts[p] > short_limit,
                        forecasts[p] if forecasts[p] <= short_limit else -forecasts[p]))
                for profile in order:
                    history = memory_profile(profile)
                    need = reserved_bytes(forecasts[profile], observed[history], successes[history], in_profile[history])
                    idle = not active and not (overlap and overlap.cpus)
                    if need <= free or (priority is None and idle):
                        selected = profile, min(need, price_memory)
                        break
                if selected is None:
                    if not idle:
                        break
                    # Try every fitting coarse or intermediate task before letting an
                    # oversized estimate take the whole node by itself.
                    selected = order[0], price_memory
                profile, need = selected
                task = pending[profile].popleft()
                if not pending[profile]:
                    profiles.remove(profile)
                if claim is not None and not claim(task):
                    continue
                pair_memory = pair_memory_for(task[1]) if pair_memory_for else 0
                axis_slot = CONTEXT.Value("b", AXIS_OPEN) if pair_memory else None
                read_end, write_end = CONTEXT.Pipe(duplex=False)
                process = CONTEXT.Process(target=measured_price, args=(write_end, execute, task, axis_slot))
                try:
                    process.start()
                except BaseException:
                    read_end.close()
                    raise
                finally:
                    write_end.close()
                history = memory_profile(profile)
                active[process.sentinel] = ActivePrice(process, read_end, history, need, task[3], axis_slot, pair_memory)
                in_profile[history] += 1
                reserved += need
                peak_workers = max(peak_workers, len(active))
                peak_reserved = max(peak_reserved, reserved)

            # All ordinary work is in flight before reserving a second axis.
            # That keeps the extra CPU and its memory out of the path queue.
            if (not profiles and len(active) + extra_cpu < price_slots
                    and (stop_requested is None or not stop_requested())):
                for job in active.values():
                    if job.axis_slot is None or len(active) + extra_cpu >= price_slots:
                        continue
                    extra = max(0, job.pair_memory - job.memory)
                    if extra + reserved + overrun > price_memory:
                        continue
                    with job.axis_slot.get_lock():
                        if job.axis_slot.value == AXIS_OPEN:
                            job.extra_memory, job.extra_cpu = extra, 1
                            reserved += extra
                            extra_cpu += 1
                            peak_reserved = max(peak_reserved, reserved)
                            job.axis_slot.value = AXIS_RESERVED

            watched = list(active)
            if overlap is not None and overlap.connection is not None:
                watched.append(overlap.connection)
            finished = wait(watched, timeout=10) if profiles or active else ()
            for sentinel in finished:
                if sentinel not in active:
                    continue
                job = active.pop(sentinel)
                error, rss, cpu, phases = result(job.process, job.connection)
                reserved -= job.memory + job.extra_memory
                extra_cpu -= job.extra_cpu
                in_profile[job.profile] -= 1
                cpu_seconds += cpu
                peak_worker_rss = max(peak_worker_rss, rss, max((p for _, p in phases.values()), default=0))
                parallel = job.axis_slot is not None and job.axis_slot.value == AXIS_PARALLEL
                if not parallel:
                    observed[job.profile] = max(observed[job.profile], rss)
                if error is None:
                    if parallel:
                        parallel_completed += 1
                    else:
                        successes[job.profile] += 1
                    for name, (seconds, peak) in phases.items():
                        stats = by_phase.setdefault(name, dict(tasks=0, wall_seconds=0., peak_rss_bytes=0))
                        stats["tasks"] += 1
                        stats["wall_seconds"] += seconds
                        stats["peak_rss_bytes"] = max(stats["peak_rss_bytes"], peak)
                    completed += 1
                else:
                    errors[job.path.name] = error

            now = time.monotonic()
            if now >= next_checkpoint or not active and not profiles:
                checkpoint(dict(phase="price", done=completed, errors=len(errors), active=len(active),
                    worker_limit=slots, peak_workers=peak_workers, cpu_seconds=cpu_seconds,
                    wall_seconds=now-begin, memory_budget=memory, reserved_bytes=reserved,
                    peak_reserved_bytes=peak_reserved, peak_worker_rss_bytes=peak_worker_rss,
                    q3_reserved_cpus=overlap.cpus if overlap else 0, q3_reserved_bytes=overlap.memory if overlap else 0,
                    q3_standby_bytes=overlap.standby_memory if overlap else 0,
                    active_price_memory={job.path.name: dict(reserved_bytes=job.memory + job.extra_memory,
                        sampled_rss_bytes=job.rss, sampled_peak_rss_bytes=job.sampled_peak)
                        for job in active.values()},
                    completed_price_profiles={str(profile): dict(completed=successes[profile],
                        peak_rss_bytes=observed[profile]) for profile in observed},
                    extra_axis_cpus=extra_cpu, completed_parallel_prices=parallel_completed,
                    skipped_price_jobs=skipped_jobs, phase_metrics=by_phase))
                next_checkpoint = now + 30
    finally:
        for job in active.values():
            result(job.process, job.connection)
    return errors


def signals(jobs, execute, slots, checkpoint):
    if not jobs:
        return {}
    errors = {}
    completed = 0
    begin = time.monotonic()
    baseline = resource.getrusage(resource.RUSAGE_CHILDREN)
    with ProcessPoolExecutor(max_workers=min(slots, len(jobs)), mp_context=CONTEXT) as pool:
        tasks = {pool.submit(execute, job): job[3] for job in jobs}
        for future in as_completed(tasks):
            path = tasks[future]
            try:
                future.result()
            except Exception as error:
                errors[path.name] = f"{type(error).__name__}: {error}"
            else:
                completed += 1
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    checkpoint(dict(phase="signal", done=completed, errors=len(errors), worker_limit=slots,
        cpu_seconds=usage.ru_utime + usage.ru_stime - baseline.ru_utime - baseline.ru_stime,
        wall_seconds=time.monotonic()-begin, peak_worker_rss_bytes=usage.ru_maxrss * 1024))
    return errors
