"""Operational Q3 timing. Never subtract absolute clocks on different hosts.

Clock IDs are boot-scoped on Linux (shared by its forked numerical workers),
process-scoped elsewhere. Legacy controller logs are paired only within their
recorded invocation. This module makes no scientific result/price decisions.
"""
from collections import Counter, defaultdict, deque
from contextlib import closing, contextmanager
from fractions import Fraction
from functools import lru_cache
from http.client import HTTPException
import json
import math
import os
from pathlib import Path
import socket
import sqlite3
import statistics
from threading import Lock, Thread
import time
from urllib.error import HTTPError
import uuid

# The observer refreshes unchanged states every 30 seconds. Avoid assigning
# long gaps to the last state when the observer did not run.
MAX_HOST_WAIT_OBSERVATION_GAP_SECONDS = 60

try:
    _CLOCK = socket.gethostname() + ':' + Path('/proc/sys/kernel/random/boot_id').read_text().strip()
except OSError:
    _CLOCK = socket.gethostname() + ':process:' + str(os.getpid()) + ':' + uuid.uuid4().hex


def stamp():
    return dict(clock_id=_CLOCK, monotonic=time.monotonic(), epoch=time.time())


class RPCBackoffActive(OSError):
    """An earlier 503 has delayed this endpoint's next request."""


class RPCRetryBackoff:
    """Share overload backoff among the callers of each endpoint."""

    def __init__(self, *, clock=time.monotonic):
        self.clock = clock
        self.lock = Lock()
        self.cooldowns = {}

    def waiting(self, endpoint):
        with self.lock:
            entry = self.cooldowns.get(endpoint)
            return entry is not None and self.clock() < entry[0]

    def _failed(self, endpoint, previous, minimum=0):
        with self.lock:
            # Parallel responses from the same wave count as one failure.
            if self.cooldowns.get(endpoint) is previous:
                delay = min(30, max(minimum, 1 if previous is None else 2*previous[1]))
                self.cooldowns[endpoint] = (self.clock()+delay, delay)

    @contextmanager
    def request(self, endpoint):
        with self.lock:
            previous = self.cooldowns.get(endpoint)
            if previous is not None and self.clock() < previous[0]:
                raise RPCBackoffActive(f'Controller RPC {endpoint} is backing off')
        try:
            yield
        except HTTPError as error:
            if error.code == 503:
                with error:
                    retry_after = error.headers.get('Retry-After') if error.headers is not None else None
                try:
                    minimum = int(retry_after)
                except (TypeError, ValueError):
                    minimum = 0
                self._failed(endpoint, previous, minimum)
            raise
        except HTTPException as error:
            if endpoint != '/v1/poll':
                raise
            # The controller replays any unacknowledged claim on repoll.
            self._failed(endpoint, previous)
            raise OSError(f'Poll response failed: {error}') from error
        else:
            if previous is not None:
                with self.lock:
                    if self.cooldowns.get(endpoint) is previous:
                        del self.cooldowns[endpoint]


@lru_cache(maxsize=1024)
def q3_count_cells(vector):
    return sum((nx + 1) * (ny + 1) for nx, ny in zip(vector[::2], vector[1::2]))


def q3_workload_bucket(vector):
    """Rank approximate Q3 work by the total size of its X/Y count tables."""
    return q3_count_cells(vector).bit_length()


def short_q3_order(proposal):
    cost = proposal['cost']
    return q3_workload_bucket(proposal['vector']), cost is None, cost


def q3_grid_coordinates(proposal):
    """Return the grid exponents and divisors representing this shot vector."""
    origin = proposal.get('origin') or {}
    if origin.get('kind') != 'RPE_SCALED_SHOTS_V1':
        return ()
    return tuple((Fraction(a['k'], a['divisor']), a['divisor']) for a in (origin.get('aliases') or ())
                 if isinstance(a, dict) and a.get('kind') == 'GRID' and type(a.get('k')) is int
                 and type(a.get('divisor')) is int and a['divisor'] > 0)


def q3_grid_coordinate(proposal):
    """Return the smallest grid exponent and the divisor for its step size."""
    return min(q3_grid_coordinates(proposal), key=lambda point: (point[0], -point[1]), default=None)


def q3_grid_level(proposal):
    point = q3_grid_coordinate(proposal)
    return point[0] if point is not None else None


def progressive_q3_order(proposal):
    level = q3_grid_level(proposal)
    return (level is None, level, *short_q3_order(proposal))


def strict_q3_order(proposal):
    """One order for every method: shot-multiplier point, then M, then table size.

    The independent fixed-grid search fills free CPUs in this order across
    methods and configurations. It only orders ready work; it decides no
    result, price or pruning.
    """
    level = q3_grid_level(proposal)
    M = (proposal.get('origin') or {}).get('M')
    cost = proposal.get('cost')
    return (level is None, level if level is not None else 0, M if type(M) is int else math.inf,
            q3_workload_bucket(tuple(proposal.get('vector') or ())), cost is None, cost if cost is not None else 0)


def q3_horizon_lane(proposal):
    origin = proposal.get('origin') or {}
    horizon = origin.get('M')
    if (origin.get('kind') == 'RPE_SCALED_SHOTS_V1'
            and origin.get('balance_horizon_q3') is True and type(horizon) is int):
        return horizon


def q3_incumbent_leverage_scores(items, proposal, seconds, evidence, *, estimated_ids=None):
    """Count conservatively estimated savings within the shared cost scope.

    Require near/decreasing same-series MSE evidence and at least 3x potential
    savings; never promote based solely on an uncalibrated count-table proxy.
    This is a scheduling heuristic, not a PASS probability or a pruning rule.
    """
    scopes = defaultdict(list)
    adjusted = dict(seconds)
    diagnostics = {}
    estimated_ids=set(seconds) if estimated_ids is None else estimated_ids
    for item in items:
        fact = evidence(item)
        cost = proposal(item).get('cost')
        t = seconds.get(id(item))
        if (not fact or cost is None or t is None or not math.isfinite(t) or t <= 0
                or not 0 <= cost < fact['limit']):
            continue
        scopes[fact['method'], fact['limit']].append((cost, t, item, fact))
    from itertools import groupby
    for entries in scopes.values():
        cumulative = 0.
        count = 0
        for _, same_cost in groupby(sorted(entries, key=lambda e: e[0], reverse=True), key=lambda e: e[0]):
            tier = list(same_cost)
            measured=[e for e in tier if id(e[2]) in estimated_ids]
            cumulative += sum(e[1] for e in measured)
            count += len(measured)
            for _, t, item, fact in tier:
                known=id(item) in estimated_ids
                saved=max(0.,cumulative-(t if known else 0.))
                ratio=saved/t if known else 0.
                reason=fact.get('mse_reason','MISSING_MSE_EVIDENCE')
                factor=1.
                if fact.get('mse_supported') is True:
                    if not known:
                        reason='UNMEASURED_OWN_TIME'
                    elif ratio<3.:
                        reason='SAVINGS_BELOW_THREE_TIMES'
                    else:
                        factor=min(2.,1.+ratio/6.)
                        reason='PROMOTED_NEAR_MSE_AND_SAVINGS'
                        adjusted[id(item)]=t/factor
                diagnostics[id(item)]=dict(score=ratio, own_seconds=t if known else None,
                    saved_seconds=saved, competitors=count-int(known), priority_factor=factor,
                    decision=reason, mse_supported=fact.get('mse_supported') is True,
                    mse_ratio=fact.get('mse_ratio'), mse_lower_ratio=fact.get('mse_lower_ratio'),
                    trend_from_upper_ratio=fact.get('trend_from_upper_ratio'), previous_k=fact.get('previous_k'),
                    trend_from_k=fact.get('trend_from_k'), candidate_method=fact['method'],
                    time_basis='SECONDS_ESTIMATE' if known else 'COUNT_TABLE_PROXY')
    return adjusted, diagnostics


def balance_q3_horizons(items, proposal, *, estimate=None, leverage=None, on_leverage=None):
    """Keep the k order inside a horizon and compare the work of its next Q3."""
    items = list(items)
    scores = {}
    if leverage is not None and estimate is None:
        estimate = lambda item: None
    if estimate is not None:
        for item in items:
            row = proposal(item)
            cells = q3_count_cells(tuple(row['vector']))
            seconds = estimate(item)
            scores[id(item)] = (cells, seconds)
        estimated_ids={key for key,(_,seconds) in scores.items()
                       if type(seconds) in (int,float) and math.isfinite(seconds) and seconds>0}
        rates = [scores[key][1]/scores[key][0] for key in estimated_ids if scores[key][0]]
        fallback_rate = statistics.median(rates) if rates else 1.
        scores = {key: seconds if key in estimated_ids else cells * fallback_rate
                  for key, (cells, seconds) in scores.items()}
        if leverage is not None:
            scores, diagnostics = q3_incumbent_leverage_scores(items, proposal, scores, leverage,
                                                              estimated_ids=estimated_ids)
            if on_leverage is not None:
                on_leverage(diagnostics)

    lanes = defaultdict(deque)
    def within_horizon(item):
        row = proposal(item)
        if estimate is None:
            return progressive_q3_order(row)
        level = q3_grid_level(row)
        return level is None, level, scores[id(item)], *short_q3_order(row)

    for item in sorted(items, key=within_horizon):
        lanes[q3_horizon_lane(proposal(item))].append(item)

    def head_work(lane):
        row = proposal(lane[0])
        level = q3_grid_level(row)
        return level is None, q3_count_cells(row['vector']), level

    while lanes:
        if estimate is None:
            M = min(lanes, key=lambda M: head_work(lanes[M]))
        else:
            grid_heads = [M for M, lane in lanes.items() if q3_grid_level(proposal(lane[0])) is not None]
            available = grid_heads or list(lanes)
            quickest = min(scores[id(lanes[M][0])] for M in available)
            comparable = [M for M in available if scores[id(lanes[M][0])] <= 1.1 * quickest]
            M = min(comparable, key=lambda M: (
                q3_grid_level(proposal(lanes[M][0])) if grid_heads else 0,
                scores[id(lanes[M][0])], M is None, M))
        yield lanes[M].popleft()
        if not lanes[M]:
            del lanes[M]


def reorder_measured_q3(queue, grid, rows, estimates):
    """Refine times within each grid level; leave unknown slots in place."""
    from .rpe_host_profiles import q3_cpu_measurement_key

    measured = defaultdict(list)
    for index, level, _ in grid:
        task = queue[index]
        row = rows.get(task.job.name) or {}
        runtime = ((row.get('eligibility') or {}).get('execution_profiles') or {}).get('local')
        if not runtime:
            continue
        key = q3_cpu_measurement_key(row['request'], runtime, timing_class=True)
        cpu = runtime.get('task_cpu_count') or runtime.get('dp_workers')
        if (seconds := estimates.get(key, {}).get(cpu)) is not None:
            measured[level].append((index, seconds, task))
    for entries in measured.values():
        ordered = sorted(entries, key=lambda entry: (entry[1], *short_q3_order(entry[2].proposal)))
        for (index, _, _), (_, _, task) in zip(entries, ordered):
            queue[index] = task


def prioritize_kappa_q3(queue, ranks, proposal, *, lane):
    """Reorder κ work within the same grid point and dispatch lane."""
    peers = defaultdict(list)
    for index, item in enumerate(queue):
        if (key := lane(item)) is not None:
            cid = proposal(item).get('configuration_id')
            peers[key].append((index, ranks.get(cid, (math.inf,)), item))
    for entries in peers.values():
        if any(rank[0] != math.inf for _, rank, _ in entries):
            for (index, _, _), (_, _, item) in zip(entries, sorted(entries, key=lambda entry: entry[1])):
                queue[index] = item


def _count_table_workload(request):
    nx, ny = request.get('N_X', ()), request.get('N_Y', ())
    if not nx or len(nx) != len(ny) or any(type(n) is not int or n < 1 for n in (*nx, *ny)):
        return None
    vector = tuple(n for xy in zip(nx, ny) for n in xy)
    return dict(rounds=len(nx), total_shots=sum(vector), max_axis_shots=max(vector),
                count_table_cells=q3_count_cells(vector))


def _estimate_q3_wall_seconds(cells, references, *, before=None):
    by_size = defaultdict(list)
    for size, seconds, completed in references:
        if before is None or completed <= before:
            by_size[size].append(seconds)
    if not by_size:
        return dict(basis='NO_COMPATIBLE_TIMINGS', seconds=None, sample_count=0)
    lower = max((size for size in by_size if size <= cells), default=None)
    upper = min((size for size in by_size if size >= cells), default=None)
    sizes = sorted({size for size in (lower, upper) if size is not None})
    values = [seconds * cells / size for size in sizes for seconds in by_size[size]]
    basis = 'MEASURED_SIZE' if lower == upper else (
        'CELL_SCALED_EXTRAPOLATION' if None in (lower, upper) else 'CELL_SCALED_NEIGHBORS')
    return dict(basis=basis, seconds=statistics.median(values), sample_count=len(values),
                reference_sizes=sizes, observed_size_range=[min(by_size), max(by_size)],
                scaled_sample_range_seconds=[min(values), max(values)])


def _q3_forecast_profile(eligibility, host):
    profile = (eligibility.get('execution_profiles') or {}).get(host)
    evaluator = (eligibility.get('host_decisions') or {}).get(host, {}).get('evaluator')
    return profile if evaluator != 'RPE_FINITE_SUPPORT_MSE_V1' else None


def _q3_forecast_sample(raw, eligibility, host, completed, measured_key, cpus, seconds, wanted=None):
    """One accepted job's timing sample, keyed by (family, CPU width), or None."""
    from .rpe_host_profiles import q3_cpu_measurement_key

    profile = _q3_forecast_profile(json.loads(eligibility or '{}'), host)
    if profile is None or cpus != (profile.get('task_cpu_count') or profile.get('dp_workers')):
        return None
    if type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds <= 0:
        return None
    request = json.loads(raw)
    family = q3_cpu_measurement_key(request, profile, timing_family=True)
    if (wanted is not None and (family, cpus) not in wanted
            or measured_key != q3_cpu_measurement_key(request, profile, timing_class=True)):
        return None
    work = _count_table_workload(request)
    if not work:
        return None
    return (family, cpus), (work['count_table_cells'], seconds, completed)


def _q3_forecast_observations(db, history, wanted=None):
    samples = defaultdict(list)
    db.execute('ATTACH DATABASE ? AS timings', (history.resolve().as_uri() + '?mode=ro',))
    try:
        if not db.execute("SELECT 1 FROM timings.sqlite_master WHERE name='q3_performance'").fetchone():
            return samples
        rows = db.execute("""SELECT j.request,j.eligibility,j.host_id,j.completed_epoch,h.workload,h.cpu,h.seconds
            FROM timings.q3_performance h JOIN jobs j ON j.job_id=h.job
            WHERE j.state='ACCEPTED' AND j.completed_epoch IS NOT NULL AND h.serial=0""")
        for row in rows:
            if (found := _q3_forecast_sample(*row, wanted=wanted)) is not None:
                key, sample = found
                samples[key].append(sample)
        return samples
    finally:
        db.execute('DETACH DATABASE timings')


class _ForecastObservationIndex:
    """`_q3_forecast_observations` of one queue, decoding each request once.

    The node timing history is append-only (``INSERT OR IGNORE``) and an
    ACCEPTED queue row never changes, so a timing row is settled once its
    job is accepted (or the job belongs to another queue on the node).  Each
    refresh scans the small timing table and reads only the queue rows of
    unsettled timings by primary key.  Before, every 30 s refresh decoded the
    request and eligibility of every accepted job of the RUN.  The samples
    equal a full rebuild; their order within a key does not matter to the
    median/range estimates.  A changed history file starts over.  One
    advisory difference remains: a timing row recorded by another queue on
    the node is not revisited if this queue later enqueues the same
    (content-derived) job id; this process then lacks that one sample.
    """

    def __init__(self):
        self.identity = None
        self.settled = set()
        self.samples = {}

    def update(self, db, history):
        history = Path(history)
        stat = history.stat()
        if (stat.st_dev, stat.st_ino) != self.identity:
            self.identity, self.settled, self.samples = (stat.st_dev, stat.st_ino), set(), {}
        settled, added = [], defaultdict(list)
        db.execute('ATTACH DATABASE ? AS timings', (history.resolve().as_uri() + '?mode=ro',))
        try:
            if not db.execute("SELECT 1 FROM timings.sqlite_master WHERE name='q3_performance'").fetchone():
                return self.samples
            for workload, overhead, cpus, job, seconds in db.execute(
                    'SELECT workload,overhead,cpu,job,seconds FROM timings.q3_performance WHERE serial=0'):
                key = (workload, overhead, cpus, job)
                if key in self.settled:
                    continue
                row = db.execute("""SELECT state,completed_epoch,request,eligibility,host_id
                    FROM jobs WHERE job_id=?""", (job,)).fetchone()
                if row is not None and (row[0] != 'ACCEPTED' or row[1] is None):
                    continue  # read again once this queue accepts it
                settled.append(key)
                if row is None:
                    continue  # a job of another queue that shares this node's history
                state, completed, raw, eligibility, host = row
                if (found := _q3_forecast_sample(raw, eligibility, host, completed, workload,
                                                 cpus, seconds)) is not None:
                    added[found[0]].append(found[1])
        finally:
            db.execute('DETACH DATABASE timings')
        self.settled.update(settled)
        if added:
            samples = {key: list(values) for key, values in self.samples.items()}
            for key, values in added.items():
                samples.setdefault(key, []).extend(values)
            self.samples = samples  # a new object: the estimator snapshot rebuilds
        return self.samples


class Q3PriorityTimings:
    """Shared, periodically refreshed advisory timing index for one local RUN."""

    def __init__(self, run, history, *, class_only=False, queue=None):
        # The fixed Q3 adapter also loads this file standalone for clock stamps.
        from .rpe_pbs_ledger import ledger_path

        self.queue = (Path(queue) if queue is not None
                      else ledger_path(Path(run).resolve(), write=False, retry=True))
        self.history = Path(history)
        self.class_only = class_only
        self.lock = Lock()
        self.refreshed = float('-inf')
        self.refreshing = False
        self.observations = {}
        self._snapshot = None
        self._index = _ForecastObservationIndex()

    def refresh(self, *, background=False):
        with self.lock:
            now = time.monotonic()
            if self.refreshing or now - self.refreshed < 30:
                return
            self.refreshing = True
        if background:
            try:
                Thread(target=self._refresh, name='rpe-q3-timing-refresh', daemon=True).start()
            except RuntimeError:
                # A temporary thread limit should leave the last timing
                # index usable and retry on the normal refresh cadence.
                with self.lock:
                    self.refreshed = time.monotonic()
                    self.refreshing = False
        else:
            self._refresh()

    def _refresh(self):
        samples = None
        try:
            try:
                if self.class_only:
                    # H6/H8 retain large historical requests (including
                    # inline price/signal packets). For single-M ranking
                    # reuse the existing lightweight accepted class index,
                    # without re-reading every completed request.
                    from .rpe_host_profiles import q3_timing_seconds
                    samples = q3_timing_seconds(self.history)
                else:
                    with closing(sqlite3.connect(self.queue.as_uri() + '?mode=ro', uri=True, timeout=.1)) as db:
                        samples = self._index.update(db, self.history)
            except (OSError, sqlite3.Error, ValueError):
                pass
        finally:
            with self.lock:
                if samples is not None:
                    self.observations = samples
                self.refreshed = time.monotonic()
                self.refreshing = False

    def _build_estimator(self, observations):
        class_only = self.class_only

        @lru_cache(maxsize=4096)
        def estimate_cells(family, cpu, cells):
            references = observations.get((family, cpu), ())
            if not references:
                return None
            return _estimate_q3_wall_seconds(cells, references)['seconds']

        def estimate(request, profile):
            from .rpe_host_profiles import q3_cpu_measurement_key

            if profile is None:
                return None
            cpu = profile.get('task_cpu_count') or profile.get('dp_workers')
            if class_only:
                key = q3_cpu_measurement_key(request, profile, timing_class=True)
                return observations.get(key, {}).get(cpu)
            work = _count_table_workload(request)
            family = q3_cpu_measurement_key(request, profile, timing_family=True)
            if work is None or family is None or type(cpu) is not int or cpu <= 0:
                return None
            return estimate_cells(family, cpu, work['count_table_cells'])

        return estimate

    def snapshot_estimator(self):
        """Pin a completed refresh and its estimate cache for one ranking pass."""
        with self.lock:
            if self._snapshot is None or self._snapshot[0] is not self.observations:
                self._snapshot = (self.observations, self._build_estimator(self.observations))
            return self._snapshot[1]

    def estimate(self, request, profile):
        return self.snapshot_estimator()(request, profile)


def forecast_q3_queue(run, *, job_ids=()):
    """Read-only Q3 wall-time estimates before or after assignment.

    Scale nearby accepted timings by count-table cells on the same route,
    worker profile and CPU width. The estimates are advisory for operations.
    """
    from .rpe_host_profiles import q3_cpu_measurement_key

    from .rpe_pbs_ledger import ledger_path

    run = Path(run).resolve()
    directory = run / 'distributed'
    queue = ledger_path(run, write=False)
    job_ids = tuple(dict.fromkeys(job_ids))
    sql = """SELECT job_id,method,request,eligibility,state,host_id,assigned_epoch
             FROM jobs WHERE method NOT LIKE 'PREPARATION:%'"""
    sql += (" AND job_id IN (" + ','.join('?' for _ in job_ids) + ')' if job_ids else
            " AND state IN ('QUEUED','ASSIGNED','STARTING','RUNNING','UNKNOWN')")
    results = []
    with closing(sqlite3.connect(queue.as_uri() + '?mode=ro', uri=True, timeout=5)) as db:
        targets = []
        wanted = set()
        for job, method, raw, evidence, state, host, assigned in db.execute(sql + ' ORDER BY enqueued_epoch,job_id', job_ids):
            request = json.loads(raw)
            work = _count_table_workload(request)
            if work is None:
                continue
            origin = request.get('origin') or {}
            eligibility = json.loads(evidence or '{}')
            profiles = {}
            hosts = (host,) if host else (eligibility.get('execution_profiles') or {})
            for worker in hosts:
                profile = _q3_forecast_profile(eligibility, worker)
                if profile is None:
                    continue
                cpus = profile.get('task_cpu_count') or profile.get('dp_workers')
                family = q3_cpu_measurement_key(request, profile, timing_family=True)
                if family and type(cpus) is int and cpus > 0:
                    profiles[worker] = (family, cpus)
            wanted.update(profiles.values())
            result = dict(job_id=job, method=method, queue_state=state, M=origin.get('M'),
                          k=[a['k'] for a in origin.get('aliases', ()) if a.get('kind') == 'GRID'],
                          workload=work, estimates=[])
            results.append(result)
            targets.append((result, profiles, assigned))
        histories = sorted(directory.glob('Q3_CPU.*.sqlite3')) if wanted else ()
        for history in histories:
            observations = _q3_forecast_observations(db, history, wanted)
            for result, profiles, assigned in targets:
                for worker, key in profiles.items():
                    if key not in observations:
                        continue
                    estimate = _estimate_q3_wall_seconds(result['workload']['count_table_cells'],
                                                         observations[key], before=assigned)
                    if estimate['sample_count']:
                        result['estimates'].append(dict(host=worker, cpu_slots=key[1],
                                                        timing_history=history.name, **estimate))
    return dict(time_scope='Q3_EXECUTION_WALL_SECONDS', jobs=results,
                missing_job_ids=sorted(set(job_ids) - {r['job_id'] for r in results}))


def append(path, event, **fields):
    """Append small metadata; never serialize numerical DP results."""
    row = dict(stamp(), event=event, pid=os.getpid(), **fields)
    with Path(path).open('a') as stream:
        stream.write(json.dumps(row) + '\n')
    return row


@contextmanager
def body_context(module, output):
    """Observe the existing Accelerator API, preserving its return/exception.

    The original __call__, kernel AST guard, numerical inputs and cache context
    remain unchanged. The calling worker's fork inherits this wrapper.
    """
    from unittest.mock import patch
    if module is None or not hasattr(module, 'Accelerator'):
        append(Path(output)/'Q3_BODY_TIMING.jsonl', 'BODY_TIMING_UNAVAILABLE', reason='NO_SUPPORTED_ACCELERATOR')
        yield
        return
    original = module.Accelerator.__call__
    def observed(self, *args, **kwargs):
        call_id = uuid.uuid4().hex
        append(Path(output)/'Q3_BODY_TIMING.jsonl', 'Q3_BODY_START', call_id=call_id)
        try:
            result = original(self, *args, **kwargs)
        except BaseException:
            append(Path(output)/'Q3_BODY_TIMING.jsonl', 'Q3_BODY_END', call_id=call_id, completed=False)
            raise
        append(Path(output)/'Q3_BODY_TIMING.jsonl', 'Q3_BODY_END', call_id=call_id, completed=True)
        return result
    with patch.object(module.Accelerator, '__call__', observed):
        yield


def compact_queue_reasons(reasons, previous=None):
    """Losslessly record sparse changes or a common reason for the same queue."""
    full = dict(reasons=reasons)
    if previous is None or not reasons:
        return full
    counts = dict(Counter(reasons.values()))
    removed = sorted(previous.keys()-reasons.keys())
    delta = dict(reason_updates={key: value for key, value in reasons.items()
                                 if previous.get(key) != value},
                 reason_removed=removed, reason_counts=counts)
    # A capacity transition can change virtually every job's reason without
    # changing its identity. Rebase the preceding set, retaining exceptions.
    # Sparse normal updates need no second map; estimate sizes without encoding
    # a potentially huge discarded JSON candidate.
    def entries_size(mapping):
        return sum(len(key)+len(value)+8 for key,value in mapping.items())
    removed_size = sum(len(key)+4 for key in removed)
    counts_size = len(json.dumps(counts))
    best = delta
    best_size = 70 + entries_size(delta['reason_updates']) + removed_size + counts_size
    common = max(counts, key=counts.get)
    if len(delta['reason_updates']) > len(reasons)-counts[common]:
        added = sorted(reasons.keys()-previous.keys())
        exceptions = {key:value for key,value in reasons.items() if value!=common}
        size = 95 + len(common) + sum(len(key)+4 for key in added) + removed_size + entries_size(exceptions) + counts_size
        if size < best_size:
            best = dict(reason_rebase=dict(default=common,added=added,removed=removed,exceptions=exceptions),
                        reason_counts=counts)
            best_size = size
    # The choice of encoding is advisory, never an approximation of reasons.
    return best if best_size < 15 + entries_size(reasons) else full


def expand_queue_reasons(event, snapshots):
    if event.get('event') != 'QUEUE_WAIT_STATE':
        return event
    key = event.get('invocation')
    if 'reasons' in event:
        snapshots[key] = dict(event['reasons'])
    elif 'reason_rebase' in event and key in snapshots:
        change = event['reason_rebase']
        removed=set(change['removed'])
        reasons = dict.fromkeys((job for job in snapshots[key] if job not in removed),change['default'])
        reasons.update(dict.fromkeys(change['added'],change['default']))
        reasons.update(change['exceptions'])
        snapshots[key] = reasons
    elif 'reason_updates' in event and key in snapshots:
        previous = snapshots[key].copy()
        for job in event.get('reason_removed', ()):
            previous.pop(job, None)
        previous.update(event['reason_updates'])
        snapshots[key] = previous
    else:
        return event
    return dict(event, reasons=snapshots[key])


def read_lines(path, *, expand_queue=True):
    rows, snapshots = [], {}
    if not Path(path).exists():
        return rows
    with Path(path).open() as stream:
        for line in stream:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                # Only a partial final append may be ignored.
                if stream.readline():
                    raise
                break
            rows.append(expand_queue_reasons(row, snapshots) if expand_queue else row)
    return rows


def delta(start, end, legacy=False):
    if not start or not end or 'monotonic' not in start or 'monotonic' not in end:
        return None
    same = start.get('clock_id') and start.get('clock_id') == end.get('clock_id')
    same = same or (legacy and start.get('invocation') and start.get('invocation') == end.get('invocation'))
    if not same:
        return None
    value = end['monotonic'] - start['monotonic']
    return value if value >= 0 else None


def q3_body_spans(directory):
    body = read_lines(directory/'Q3_BODY_TIMING.jsonl')
    if not body:
        labels = {'ARTIFICIAL_EVALUATION_START': 'Q3_BODY_START', 'ARTIFICIAL_EVALUATION_RETURNED': 'Q3_BODY_END'}
        body = [dict(row, event=labels[row['stage']], call_id='artificial')
                for row in read_lines(directory/'JOB_STAGES.jsonl') if row.get('stage') in labels]
    starts = {row['call_id']: row for row in body if row.get('event') == 'Q3_BODY_START' and 'call_id' in row}
    ends = {row['call_id']: row for row in body if row.get('event') == 'Q3_BODY_END'
            and 'call_id' in row and row.get('completed', True)}
    pairs = [(start, ends[key]) for key, start in starts.items() if key in ends and delta(start, ends[key]) is not None]
    if not pairs or len({start['clock_id'] for start, _ in pairs}) != 1:
        return None, None, []
    return (min((start for start, _ in pairs), key=lambda row: row['monotonic']),
            max((end for _, end in pairs), key=lambda row: row['monotonic']),
            [delta(start, end) for start, end in pairs])


def union_seconds(intervals):
    total = 0.
    for domain in {d for d, _, _ in intervals}:
        values = sorted((a, b) for d, a, b in intervals if d == domain and b >= a)
        if not values:
            continue
        start, end = values[0]
        for a, b in values[1:]:
            if a <= end:
                end = max(end, b)
            else:
                total += end-start; start, end = a, b
        total += end-start
    return total


def stats(values):
    values = [v for v in values if v is not None]
    return dict(count=len(values), total=sum(values), mean=statistics.mean(values) if values else None,
                maximum=max(values) if values else None, minimum=min(values) if values else None)


def preparation_summary(run, events):
    """Typed preparation timing, kept separate from Q3 counts and body spans."""
    launches={}
    for event in events:
        if event.get('event')=='LAUNCH'and event.get('attempt_id'):
            key=(event.get('job')or event.get('job_id'),event['attempt_id'],event['host_id'])
            launches.setdefault(key,event)
    by_job=defaultdict(list)
    for key in launches:by_job[key[0]].append(key)
    grouped=defaultdict(lambda:defaultdict(list));ambiguous=[]
    for event in events:
        job=event.get('job')or event.get('job_id');attempt=event.get('attempt_id')
        choices=[key for key in by_job.get(job,[])if attempt is None or key[1]==attempt]
        if len(choices)!=1:
            if event.get('event')in('ADOPT','RESULT_RECEIVED','TRANSFER_COMPLETE'):
                ambiguous.append(dict(job_id=job,event=event.get('event'),reason='NO_UNIQUE_PREPARATION_ATTEMPT'))
            continue
        grouped[choices[0]][event.get('event')].append(event)
    rows=[];queue_intervals=[]
    for key,launch in sorted(launches.items(),key=lambda item:item[1].get('monotonic',0)):
        job,attempt,host=key;stage=launch.get('stage')or str(launch.get('method','')).split(':',1)[-1]
        ev=grouped[key];first=lambda name:next(iter(ev.get(name,[])),None)
        directory=Path(run)/'jobs'/str(launch.get('method'))/job
        marker=directory/'LAUNCH.json';artifact_ok=None
        if marker.exists():
            saved=json.loads(marker.read_text());artifact_ok=saved.get('attempt_id')==attempt and saved.get('host_id')==host
        stages=read_lines(directory/'JOB_STAGES.jsonl')if artifact_ok is True else[]
        starts=[event for event in stages if event.get('event')=='PREPARATION_BODY_START'and event.get('stage')==stage]
        ends=[event for event in stages if event.get('event')=='PREPARATION_BODY_END'and event.get('stage')==stage]
        pairs=[(start,end)for start,end in zip(starts,ends)if delta(start,end)is not None]
        body=stats([delta(start,end)for start,end in pairs])['total']if pairs else None
        received=first('RESULT_RECEIVED');persisted=first('TRANSFER_COMPLETE');adopt=first('ADOPT');end=received or persisted
        q=launch.get('queue_wait_seconds');domain=launch.get('clock_id')or launch.get('invocation')
        if q is not None:queue_intervals.append((domain,launch['monotonic']-q,launch['monotonic']))
        def transfer_metric(name):return next((event[name]for event in ev.get('TRANSFER_TIMING',[])if event.get(name)is not None),None)
        rows.append(dict(job_id=job,attempt_id=attempt,host=host,stage=stage,method=launch.get('method'),
            artifact_attempt_matches=artifact_ok,A_queue_to_assignment_seconds=q,
            A_start_scope='PREPARATION_TASK_ENQUEUED; declared dependency wait may be included before inputs are ready',
            preparation_body_seconds=body,preparation_body_calls_measured=len(pairs),
            preparation_body_scope='PREPARATION_COMMAND_PROCESS_SPAN; separate from the Q3 accelerator API',
            assignment_to_controller_receive_seconds=delta(launch,end,True),
            D_receive_to_executor_adopt_seconds=delta(end,adopt,True),
            receive_validation_persistence_seconds=(persisted or{}).get('transfer_seconds'),
            receive_boundary='RPC_BODY_RECEIVED'if received else'LEGACY_VALIDATED_PERSISTED_RESULT'if persisted else'MISSING',
            assignment_to_body_same_clock_seconds=delta(launch,pairs[0][0])if pairs else None,
            body_to_controller_receive_same_clock_seconds=delta(pairs[-1][1],received)if pairs else None,
            worker_upload_ACK_roundtrip_seconds=transfer_metric('upload_roundtrip_seconds'),
            SSH_delivery_roundtrip_seconds=transfer_metric('ssh_delivery_roundtrip_seconds'),
            SSH_status_download_roundtrip_seconds=transfer_metric('ssh_status_download_seconds')))
    keys=('A_queue_to_assignment_seconds','preparation_body_seconds','assignment_to_controller_receive_seconds',
          'D_receive_to_executor_adopt_seconds','receive_validation_persistence_seconds','worker_upload_ACK_roundtrip_seconds',
          'SSH_delivery_roundtrip_seconds','SSH_status_download_roundtrip_seconds')
    def aggregate(selected):return dict(count=len(selected),metrics={key:stats([row[key]for row in selected])for key in keys})
    return dict(schema='RPE_PREPARATION_OPERATIONAL_TIMING_V1',attempts=len(rows),rows=rows,
        by_stage={stage:aggregate([row for row in rows if row['stage']==stage])for stage in sorted({row['stage']for row in rows})},
        by_host={host:dict(aggregate([row for row in rows if row['host']==host]),
            by_stage={stage:aggregate([row for row in rows if row['host']==host and row['stage']==stage])
                      for stage in sorted({row['stage']for row in rows if row['host']==host})})for host in sorted({row['host']for row in rows})},
        missing_body_count=sum(row['preparation_body_seconds']is None for row in rows),ambiguous_joins=ambiguous,
        queue_wait_union_seconds=union_seconds(queue_intervals),
        clock_scope='Same-clock deltas only; absolute timestamps from separate hosts are never subtracted',
        scientific_H4_calls_added=0)


def summarize(run, *, timeline=None, public_summary=None):
    """One normal run directory, or a historical published timeline.

    All missing/ambiguous joins stay null. Attempt IDs on old events are filled
    only when that job has exactly one LAUNCH attempt. SEARCH_ADOPT's old
    configuration-only event is linked to the unique pending ADOPT for that
    method/configuration and explicitly labelled as a legacy inference.
    """
    run = Path(run)
    all_events = read_lines(timeline or run/'PROGRESS.jsonl', expand_queue=False)
    preparation_jobs={event.get('job')or event.get('job_id')for event in all_events
                      if str(event.get('method','')).startswith('PREPARATION:')}
    preparation_jobs.discard(None)
    preparation_events=[event for event in all_events if (event.get('job')or event.get('job_id'))in preparation_jobs
                        or str(event.get('method','')).startswith('PREPARATION:')]
    preparation=preparation_summary(run,preparation_events)
    events=[]
    for event in all_events:
        if (event.get('job')or event.get('job_id'))in preparation_jobs or str(event.get('method','')).startswith('PREPARATION:'):continue
        events.append(event)
    launches = defaultdict(list)
    candidate_ready = {}
    first_candidate_assignments = {}
    for e in events:
        candidate = (e.get('invocation'), e.get('method'), e.get('configuration'))
        if e.get('event') == 'CANDIDATE_READY':
            candidate_ready.setdefault(candidate, e)
        if e.get('event') == 'LAUNCH' and e.get('attempt_id'):
            launches[e['job']].append(e)
            if candidate in candidate_ready:
                first_candidate_assignments.setdefault(candidate, e)
    attempts = {}; ambiguous = []; waiting = defaultdict(list)
    wait_intervals = []; pending_adopt = defaultdict(list)
    for e in events:
        name = e.get('event'); job = e.get('job') or e.get('job_id')
        if name == 'DEPENDENCY_WAIT_START':
            waiting[(e.get('invocation'), job)].append(e)
        elif name == 'DEPENDENCY_WAIT_END':
            queue = waiting[(e.get('invocation'), job)]
            if queue:
                start = queue.pop(0)
                if delta(start, e, True) is not None:
                    wait_intervals.append((start.get('clock_id') or start.get('invocation'), start['monotonic'], e['monotonic'], job))
        if name == 'SEARCH_ADOPT' and not job:
            key = (e.get('invocation'), e.get('method'))
            matched = [a for a in pending_adopt[key] if a.get('configuration', '').startswith(e.get('configuration', '!'))]
            if len(matched) == 1:
                job = matched[0]['job']; pending_adopt[key].remove(matched[0])
                e = dict(e, job=job, join='LEGACY_UNIQUE_PENDING_ADOPT_CONFIGURATION')
            else:
                ambiguous.append(dict(event=name, reason='NO_UNIQUE_JOB', monotonic=e.get('monotonic')))
        if not job:
            continue
        choices = {x['attempt_id']: x for x in launches.get(job, [])}
        attempt = e.get('attempt_id')
        if not attempt and len(choices) == 1:
            attempt = next(iter(choices))
        if not attempt:
            if name in ('ADOPT', 'SEARCH_ADOPT', 'TRANSFER_COMPLETE'):
                ambiguous.append(dict(job_id=job, event=name, reason='NO_UNIQUE_ATTEMPT'))
            continue
        launch = choices.get(attempt)
        if not launch:
            continue
        key = (job, attempt, launch['host_id'])
        record = attempts.setdefault(key, dict(launch=launch, events=defaultdict(list)))
        record['events'][name].append(e)
        if name == 'ADOPT':
            pending_adopt[(e.get('invocation'), e.get('method'))].append(dict(e, job=job))
    first_dispatch=min((e['monotonic']for values in launches.values()for e in values),default=None)
    rows=[]; receive_adopt_intervals=[]; critical_intervals=[]; queue_intervals=[]
    first_by_host={}
    for (job, attempt, host), r in sorted(attempts.items(), key=lambda item:item[1]['launch'].get('monotonic', 0)):
        launch=r['launch'];ev=r['events']
        first=lambda name: next(iter(ev.get(name, [])), None)
        received=first('RESULT_RECEIVED');persisted=first('TRANSFER_COMPLETE');adopt=first('ADOPT');search=first('SEARCH_ADOPT')
        end=received or persisted
        directory=run/'jobs'/str(launch.get('method'))/job
        assignment=directory/'LAUNCH.json'
        artifact_ok=None
        if assignment.exists():
            saved=json.loads(assignment.read_text())
            artifact_ok=saved.get('attempt_id')==attempt and saved.get('host_id')==host
        bs, be, spans = q3_body_spans(directory) if artifact_ok is True else (None, None, [])
        body_seconds=delta(bs,be)
        transport=read_lines(directory/'TRANSPORT_TIMING.jsonl') if artifact_ok is True else []
        def transport_event(name,mode=None):return next((x for x in transport if x.get('event')==name and (mode is None or x.get('mode')==mode)),None)
        def transfer_metric(key):return next((x[key]for x in ev.get('TRANSFER_TIMING',[])if x.get(key) is not None),None)
        roundtrip=delta(launch,end,True)
        b=delta(launch,bs);c=delta(be,received)
        overhead=None if roundtrip is None or body_seconds is None else roundtrip-body_seconds
        if overhead is not None and overhead<0:overhead=None
        d=delta(end,adopt,True); ds=delta(end,search,True)
        q=launch.get('queue_wait_seconds');domain=launch.get('clock_id') or launch.get('invocation')
        if q is not None:queue_intervals.append((domain,launch['monotonic']-q,launch['monotonic']))
        if ds is not None:
            receive_adopt_intervals.append((domain,end['monotonic'],search['monotonic']))
            for wd,wa,wb,wjob in wait_intervals:
                a,z=max(wa,end['monotonic']),min(wb,search['monotonic'])
                if wd==domain and wjob==job and z>=a:critical_intervals.append((domain,a,z))
        first_host=host not in first_by_host;first_by_host.setdefault(host,job)
        def bounded(exact):
            if exact is not None:return dict(kind='EXACT_SAME_CLOCK',seconds=exact)
            return dict(kind='BOUNDED' if overhead is not None else 'MISSING',seconds=None,lower_seconds=0 if overhead is not None else None,
                        upper_seconds=overhead,reason='Absolute host clocks not subtracted; B+C shared upper envelope' if overhead is not None else 'Q3 body or controller receive boundary missing')
        candidate = (launch.get('invocation'), launch.get('method'), launch.get('configuration'))
        ready = candidate_ready.get(candidate) if first_candidate_assignments.get(candidate) is launch else None
        prefix_events = read_lines(directory/'DP_PREFIX_EVENTS.jsonl') if artifact_ok is True else []
        row=dict(job_id=job,attempt_id=attempt,host=host,method=launch.get('method'),
            host_phase='FIRST_ASSIGNMENT_TO_HOST' if first_host else 'FOLLOWUP_ASSIGNMENT',
            queue_phase='PRE_FIRST_DISPATCH_ENQUEUE' if q is not None and first_dispatch is not None and launch['monotonic']-q<first_dispatch else 'AFTER_DISPATCH_ENQUEUE',
            artifact_attempt_matches=artifact_ok,
            A_candidate_ready_to_first_assignment_seconds=delta(ready,launch),
            dp_prefix_hits=sum(e.get('event')=='HIT' for e in prefix_events) if prefix_events else None,
            A_queue_to_assignment_seconds=q,A_start_scope='OPTIMIZER_ALLOCATION_ENQUEUED; not physical candidate preparation READY',
            B_assignment_to_Q3_body=bounded(b),Q3_body_seconds=body_seconds,
            Q3_body_calls_measured=len(spans),Q3_body_scope='EXISTING_ACCELERATOR_API_CALL_SPAN_OR_LABELLED_ARTIFICIAL_BODY',
            Q3_API_call_seconds=spans,C_Q3_body_to_controller_receive=bounded(c),
            B_plus_C_non_body_envelope_seconds=overhead,assignment_to_controller_receive_seconds=roundtrip,
            receive_boundary='RPC_BODY_RECEIVED' if received else 'LEGACY_VALIDATED_PERSISTED_RESULT' if persisted else 'MISSING',
            D_receive_to_executor_adopt_seconds=d,D_receive_to_search_adopt_seconds=ds,
            search_join=(search or {}).get('join','EXPLICIT_JOB_ATTEMPT' if search else 'MISSING'),
            receive_validation_persistence_seconds=(persisted or {}).get('transfer_seconds'),
            worker_assignment_durable_to_body_seconds=delta(transport_event('WORKER_ASSIGNMENT_DURABLE'),bs),
            body_to_worker_bundle_ready_seconds=delta(be,transport_event('RESULT_BUNDLE_READY')),
            worker_adapter_execute_process_seconds=delta(transport_event('ADAPTER_PROCESS_START','execute'),transport_event('ADAPTER_PROCESS_END','execute')),
            worker_upload_ACK_roundtrip_seconds=transfer_metric('upload_roundtrip_seconds'),
            SSH_status_download_roundtrip_seconds=transfer_metric('ssh_status_download_seconds'),
            SSH_delivery_roundtrip_seconds=transfer_metric('ssh_delivery_roundtrip_seconds'),
            relay_response_to_submit_seconds=transfer_metric('relay_response_to_submit_seconds'),
            SSH_ACK_roundtrip_seconds=transfer_metric('ssh_ack_roundtrip_seconds'))
        rows.append(row)
    by_host={}
    for host in sorted({r['host'] for r in rows}):
        selected=[r for r in rows if r['host']==host]
        keys=['A_queue_to_assignment_seconds','A_candidate_ready_to_first_assignment_seconds','Q3_body_seconds','assignment_to_controller_receive_seconds',
              'D_receive_to_executor_adopt_seconds','D_receive_to_search_adopt_seconds','receive_validation_persistence_seconds',
              'worker_upload_ACK_roundtrip_seconds','SSH_status_download_roundtrip_seconds',
              'worker_assignment_durable_to_body_seconds','body_to_worker_bundle_ready_seconds','worker_adapter_execute_process_seconds',
              'SSH_delivery_roundtrip_seconds','relay_response_to_submit_seconds','SSH_ACK_roundtrip_seconds']
        by_host[host]=dict(count=len(selected),dp_prefix_hits=sum(r['dp_prefix_hits'] or 0 for r in selected),
            prefix_event_coverage=sum(r['dp_prefix_hits'] is not None for r in selected),
            metrics={k:stats([r[k] for r in selected]) for k in keys},
            first_assignment=[r for r in selected if r['host_phase']=='FIRST_ASSIGNMENT_TO_HOST'],
            initial_queue_metrics={k:stats([r[k] for r in selected if r['queue_phase']=='PRE_FIRST_DISPATCH_ENQUEUE'])for k in keys},
            followup_metrics={k:stats([r[k] for r in selected if r['queue_phase']=='AFTER_DISPATCH_ENQUEUE']) for k in keys},
            per_job=selected)
    # Slot observations are generated under the same controller lock as claim.
    # They classify recorded queue intervals; unobserved time stays unknown.
    slots=[e for e in events if e.get('event')=='QUEUE_WAIT_STATE']
    slot_intervals=defaultdict(list);slot_job_intervals=defaultdict(list)
    host_wait_intervals = defaultdict(lambda: defaultdict(list))
    next_by_invocation = {}
    observation_pairs = []
    for observation in reversed(slots):
        invocation = observation.get('invocation')
        observation_pairs.append((observation, next_by_invocation.get(invocation)))
        next_by_invocation[invocation] = observation
    snapshots = {}
    for raw, stop in reversed(observation_pairs):
        e = expand_queue_reasons(raw, snapshots)
        seconds = delta(e, stop, True)
        if seconds is not None:
            domain = e.get('clock_id') or e.get('invocation')
            if (0 < seconds <= MAX_HOST_WAIT_OBSERVATION_GAP_SECONDS
                    and e.get('clock_id') == stop.get('clock_id')):
                for host, observation in e.get('hosts', {}).items():
                    if host not in stop.get('hosts', {}):
                        continue
                    reason = observation.get('idle_reason')
                    cpu_supply = observation.get('cpu_supply') or {}
                    if (not reason and observation.get('capacity_wait') == 'NO_READY_DEMAND'
                            and (cpu_supply.get('available_cpu') or 0) >= 1):
                        reason = 'NO_READY_DEMAND'
                    if reason:
                        host_wait_intervals[host][reason].append((domain, e['monotonic'], stop['monotonic']))
            for job,reason in e.get('reasons',{}).items():
                if job in preparation_jobs:
                    continue
                terminal=next((x for x in launches.get(job,[]) if x.get('invocation')==e.get('invocation') and e['monotonic']<=x['monotonic']<=stop['monotonic']),None)
                z=terminal['monotonic'] if terminal else stop['monotonic']
                span=(e.get('clock_id') or e['invocation'],e['monotonic'],z)
                slot_intervals[reason].append(span);slot_job_intervals[(job,reason)].append(span)
    for row in rows:
        parts={reason:union_seconds(v)for (job,reason),v in slot_job_intervals.items()if job==row['job_id']}
        row['A_observed_wait_seconds_by_reason']=parts if slots else None
        q=row['A_queue_to_assignment_seconds']
        row['A_unattributed_seconds']=max(0,q-sum(parts.values()))if slots and q is not None else q
    return dict(schema='RPE_Q3_OPERATIONAL_TIMING_V1',scope='OPERATIONAL_LOGS_ONLY_NO_SCIENTIFIC_REANALYSIS',
        run_directory=str(run),input_timeline=str(timeline or run/'PROGRESS.jsonl'),attempts=len(rows),by_host=by_host,rows=rows,
        preparation=preparation,attempt_count_scope='Q3_ONLY; typed preparation attempts are reported separately',
        missing_counts={k:sum(r[k] is None for r in rows) for k in ['Q3_body_seconds','D_receive_to_search_adopt_seconds']},
        ambiguous_joins=ambiguous,queue_wait_job_seconds_sum=sum(r['A_queue_to_assignment_seconds'] or 0 for r in rows),
        queue_wait_union_seconds=union_seconds(queue_intervals),
        D_receive_to_search_job_seconds_sum=sum(r['D_receive_to_search_adopt_seconds'] or 0 for r in rows),
        D_receive_to_search_union_seconds=union_seconds(receive_adopt_intervals),
        D_while_optimizer_waiting_union_seconds=union_seconds(critical_intervals) if wait_intervals else None,
        D_critical_scope='Intersection with recorded demanded-job DEPENDENCY_WAIT; not sum of speculative job latency',
        total_demanded_dependency_wait_union_seconds=union_seconds([(d,a,z)for d,a,z,_ in wait_intervals]) if wait_intervals else None,
        dependency_wait_intervals_measured=len(wait_intervals),
        pre_first_dispatch_queue_seconds=None if first_dispatch is None or not queue_intervals else max(0,first_dispatch-min(a for d,a,z in queue_intervals)),
        queue_wait_state_observations=len(slots),queue_wait_observed_union_by_reason={k:union_seconds(v) for k,v in slot_intervals.items()},
        idle_slot_observations=dict(Counter(observation['idle_reason'] for slot in slots
            for observation in slot.get('hosts',{}).values() if 'idle_reason' in observation)),
        host_dispatch_wait_observed_seconds_by_reason={
            host: {reason: union_seconds(spans) for reason, spans in waits.items()}
            for host, waits in host_wait_intervals.items()},
        host_dispatch_wait_scope='Seconds between observations of the same host, invocation and clock; gaps over 60 s unclassified',
        queue_wait_state_scope='Observed controller reservation/eligibility state; no attribution if snapshots absent; first host assignment is not a proof of setup completion',
        published_summary_reference=public_summary,
        scientific_H4_calls_added=0)
