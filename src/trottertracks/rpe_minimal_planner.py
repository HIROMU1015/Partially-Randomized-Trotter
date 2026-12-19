"""Single-writer H-chain planner. Inbox replay reconstructs outstanding assignments."""
import collections
import math
import re
import time
import zlib
from pathlib import Path

from .rpe_phase2_memory import V2Memory
from .rpe_minimal_import import scientific_key
from .rpe_minimal_store import Streams, append, interval, legacy_failure, price_units, read, replace
from .rpe_minimal_worker import BACKFILL_CPU_RESERVE, archived_compile, backfill_size, large_backfill, measured_room, ordering


def precision_band(loop, source):
    case = loop.cases.get(loop.answers.rows.get(source, {}).get('configuration_id'), {})
    if case.get('method') in ('FULL_PF', 'TRUNCATED_PF'):
        return 'PF'
    if case.get('method') == 'PR_DF':
        return 'PR' if case.get('prefix') else 'RTE'


def precision_memory(loop, source, peaks, margin, default):
    # H6 V2 pilot maximum before the pure-RTE results raised the common estimate.
    band = precision_band(loop, source)
    if band not in ('PF', 'PR'):
        return default
    return math.ceil(max(1_949_753_344, peaks[band]) * margin)


def precision_case(loop, source):
    cid = loop.answers.rows.get(source, {}).get('configuration_id')
    case = loop.cases.get(cid)
    if not case and getattr(loop, 'closing', None):
        case = loop.closing.neighbors.extra.get(cid)
    return case or {}


def contender_fits(task, used, capacity):
    return not task.get('contender') or 3*(used+task['memory']) <= capacity


class Answers:
    """Ingestion never adopts a point. The selector controls the order of adoption."""
    def __init__(self):
        self.rows = {}
        self.dirty = set()
        self.adopted = {}
        self.pending = {}

    def ingest(self, row):
        key = row['key']
        self.rows[key] = row
        self.pending.pop(key, None)
        self.dirty.add((row['kind'], row.get('configuration_id', key)))

    def lookup(self, request, *, adopt=False, artifact=None):
        key = scientific_key(request)
        row = self.rows.get(key)
        if row is None:
            return None
        try:
            if artifact:
                value = (Path(row['directory'])/'artifacts'/artifact).read_bytes()
            elif 'configuration_id' in row:
                from .rpe_method_optimizer import frac
                lo, hi = map(frac, interval(row))
                value = dict(status=row['outcome_status'], MSE_lower=lo, MSE_upper=hi,
                             source=key, calls=row['scientific_evaluation_calls'])
            else:
                value = row
        except (KeyError, OSError, ValueError, EOFError, zlib.error, TypeError, ZeroDivisionError):
            self.dirty.add((row['kind'], row.get('configuration_id', key)))
            del self.rows[key]
            self.adopted.pop(key, None)
            self.offer(request)
            return None
        if adopt:
            self.adopted[key] = value
        return value

    def offer(self, request, priority=(0,), dependencies=(), **resources):
        key = scientific_key(request)
        if key in self.pending and 'preparation' in request:
            self.pending[key].update(priority=list(priority), dependencies=list(dependencies))
        elif key not in self.rows:
            kind = ('PREPARATION:'+request['preparation']['stage']
                    if 'preparation' in request else request['method'])
            self.pending[key] = dict(key=key, kind=kind, request=dict(request, request_id=key),
                                     priority=list(priority), dependencies=list(dependencies), **resources)
        return key

    def method(self, make_request):
        return MethodView(self, make_request)


class MethodView:
    def __init__(self, answers, make_request):
        self.answers, self.make_request = answers, make_request

    def answer_accepted(self, row):
        return self.answers.lookup(self.make_request(row))

    def answer(self, row):
        request = self.make_request(row)
        answer = self.answers.lookup(request, adopt=True)
        if answer is None:
            self.answers.offer(request)
            return dict(status='DISPATCH_PENDING')
        return answer

    answer_now = answer

    def prefetch(self, rows):
        for i, row in enumerate(rows):
            self.answers.offer(self.make_request(row), priority=(1, i))

    def prefetch_standby(self, choice, proposals):
        self.prefetch(proposals)

    def withdraw(self, row):
        self.answers.pending.pop(scientific_key(self.make_request(row)), None)


# H4, 009 + 017. Raw p95 tree bytes and p95 bytes per large circuit unit.
# Below 10k units the fixed startup RSS dominates the ratio.
H4_PRICE_SEED = {'PREPARATION:compile': (6390366208, 434648.419),
                 'PREPARATION:audit': (20227342336, 683595.838)}
SIGNAL = re.compile(r'killed by signal (\d+), peak_tree (\d+), phase (\S+)')


class Samples:
    def __init__(self, seed):
        self.groups = collections.defaultdict(lambda: collections.deque(maxlen=4096))
        self.extend(seed)

    def extend(self, samples):
        for sample in samples:
            self.append(sample)

    def append(self, sample):
        kind, wall, cpu, memory, *extra = sample
        if wall and wall > 0:
            self.groups[kind].append((wall, cpu, memory, extra[0] if extra else None))


def estimates(samples, margin, seed=None):
    def high(data):
        return sorted(data)[int(.95*(len(data)-1))]

    result = {}
    for kind, values in samples.groups.items():
        estimate = result[kind] = dict(seconds=high([v[0] for v in values])*margin)
        if memory := [v[2] for v in values if v[2]]:
            estimate['memory'] = math.ceil(high(memory)*margin)
        # Weight by elapsed seconds so short bursts do not dominate the reservation.
        measured = [(wall, cpu) for wall, cpu, _, _ in values if cpu is not None]
        if measured:
            wall, cpu = zip(*measured)
            estimate['cpu'] = max(1, math.ceil(10 * math.fsum(cpu) / math.fsum(wall)) / 10)
        rates = [m/u for _, _, m, u in values if m and u and u >= 10000]
        if rates:
            estimate['per_unit'] = high(rates)*margin
    for kind, (memory, rate) in (seed or {}).items():
        estimate = result.setdefault(kind, {})
        estimate.setdefault('per_unit', rate*margin)
        if not any(v[3] for v in samples.groups.get(kind, ())):
            estimate['memory'] = math.ceil(memory*margin)
    return result


def category(task):
    return 'preparation' if task['kind'].startswith('PREPARATION:') else 'q3'


def phase1_cpu_wait(tasks, assigned, live):
    """Only runnable first-phase work blocked by CPU counts, not an idle memory queue."""
    if not live:
        return False
    for key, task in tasks:
        if task['kind'] == 'PREPARATION:determination' or task.get('standby'):
            continue
        if key in assigned:
            node, issued = assigned[key]
            hb = live.get(node)
            if hb and key not in hb['running'] and issued['cpu'] > hb['cpu']:
                return True
        elif all(task['cpu'] > hb['cpu'] for hb in live.values()):
            return True
    return False


class Planner:
    def __init__(self, root, *, clock=time.monotonic, selector=None, held_compile=None):
        self.root, self.clock = root, clock
        self.run, self.ops = read(root/'RUN.json'), read(root/'OPS.json')
        if held_compile:
            self.run['held_compile'] = held_compile
        self.events = root/'plan/events.jsonl'
        self.screen_status = {}
        self.price_rule_shadow = None
        self.streams, self.answers = Streams(), Answers()
        self.state, self.selector = {}, selector
        self.beats, self.assigned, self.waiting = {}, {}, {}
        # Count failed executions, independently of the delivery sequence.
        self.count = collections.Counter()
        self.issues = {}
        self.issued = collections.Counter()
        self.differences, self.recent = [], collections.deque()
        self.prefetched = set()
        self.prefetch_counts = dict(issued=0, used=0, withdrawn=0)
        self.samples = Samples(self.run.get('samples', ()))
        self.last_error, self.retry_memory = {}, {}
        self.precision_samples = []
        self.first_samples = []
        self.precision_peaks = collections.Counter()
        self.v2_memory = V2Memory(self.run.get('molecule'))
        self.monitor_counts, self.last_q3 = collections.Counter(), {}
        self.by_minute = collections.defaultdict(collections.Counter)
        self.repeated, self.monitor = set(), None
        self.preparation_failures = collections.Counter()
        self.signal_reissued = 0
        self.displaced = set()
        self.limits = self.run['max_assignments']
        for patch in self.streams.tail(self.events):
            self.apply(patch)
        self.compile_memory = None
        if self.run.get('molecule') == 'H4' and self.state.get('cases'):
            from .rpe_minimal_memory import CompileMemory
            self.compile_memory = CompileMemory(self.state['cases'])
        for path in sorted((root/'inherited').glob('*.jsonl')):
            for row in self.streams.tail(path):
                self.answers.ingest(row)
                if hasattr(self.selector, 'changed'):
                    self.selector.changed(row)
        self.intake()
        for box in (root/'nodes').glob('*/inbox.jsonl'):
            node = box.parent.name
            for msg in self.streams.tail(box):
                self.signal_reissued += msg.get('signal_reissued', 0)
                if self.compile_memory:
                    for family in msg.get('compile_fallback', ()):
                        self.compile_memory.fallback.add(tuple(family))
                for key in msg.get('failed', ()):
                    detail = msg.get('failure_reasons', {}).get(key)
                    if detail is None:  # older inbox without diagnostics
                        self.count[key] += 1
                    elif self.failure(key, *detail):
                        before = self.assigned.get(key)
                        if before and before[0] == node and before[1].get('samer_adapter'):
                            self.restore_retry(before[1])
                for key in msg.get('withdraw', ()):
                    if self.assigned.get(key, (None,))[0] == node:
                        del self.assigned[key]
                for task in msg.get('assign', ()):
                    key = task['key']
                    if msg.get('priority_only'):
                        before = self.assigned.get(key)
                        if before and before[0] == node and before[1]['number'] == task['number']:
                            self.assigned[key] = node, task
                        continue
                    self.issued[category(task)] += 1
                    self.count.setdefault(key, 0)
                    # Restore the original packet even if the current price
                    # adapter would generate a different PLAN for this path.
                    if (node, key) in self.displaced:
                        self.displaced.remove((node, key))
                        self.raise_memory(key, task['memory'])
                        self.restore_retry(task)
                        continue
                    if key not in self.answers.rows and (key not in self.assigned or
                            task['number'] > self.assigned[key][1]['number']):
                        self.assigned[key] = node, task
        for spec in self.run.get('tasks', ()):
            self.answers.offer(**spec)

    def restore_retry(self, task):
        key = task['key']
        if key not in self.answers.rows:
            packet = {k:v for k,v in task.items() if k not in ('cpu','memory','number')}
            if units := price_units(task):
                packet['price_units'] = units
            self.answers.pending[key] = packet

    def raise_memory(self, key, previous):
        # A displaced result and its original assignment arrive separately.
        self.retry_memory[key] = max(self.retry_memory.get(key, 0), (5*previous + 3)//4)

    def at_failure_limit(self, key):
        # Keep all past failures. A named technical fix permits one more attempt.
        count = self.count[key]
        return count >= self.limits and not (
            count == self.limits and self.ops.get('technical_retry_once', {}).get(key) is True)

    def exhausted(self, key):
        return self.at_failure_limit(key) or (
            key in self.retry_memory and all(self.retry_memory[key] > n['memory']
                                              for n in self.ops['nodes'].values()))

    def failure(self, key, kind, reason, memory):
        if key in self.last_error:
            self.repeated.add(key)
        self.last_error[key] = reason[:200]
        match = SIGNAL.match(reason)
        if not match or not kind.startswith('PREPARATION:'):
            self.count[key] += 1
            return False
        _, peak, phase = match.groups()
        self.preparation_failures[kind, phase, True] += 1
        self.raise_memory(key, max(memory, int(peak)))
        return True

    def issue(self, stage, key, error):
        self.issues[stage, key] = f'{type(error).__name__}: {error}'[:240]

    def apply(self, patch):
        for name, value in patch.items():
            if name in ('models', 'model_hashes', 'entries', 'routes', 'prices', 'terminal_minima', 'priorities', 'dependencies'):
                self.state.setdefault(name, {}).update(value)
            elif name == 'new_waves':
                self.state['adaptive']['waves'].extend(value)
                self.state['cases'].extend(c for wave in value for c in wave)
            elif name in ('new_decisions', 'new_intermediate', 'new_direct'):
                self.state.setdefault(name[4:], []).extend(value)
            else:
                self.state[name] = value

    def record(self, **patch):
        append(self.events, patch)
        self.apply(patch)
        for name in ('routes', 'prices', 'terminal_minima', 'priorities', 'dependencies'):
            for cid in patch.get(name, {}):
                template = self.state.get('routes', {}).get(cid)
                if template:
                    self.answers.dirty.add((template['method'], cid))
                elif hasattr(self.selector, 'series'):
                    self.answers.dirty.update(k for k in self.selector.series if k[1] == cid)

    def intake(self):
        for path in (self.root/'index').glob('*.jsonl'):
            for row in self.streams.tail(path):
                key = row['key']
                if 'difference' in row:
                    self.differences.append(dict(key=key, **row['difference']))
                if (self.run.get('molecule') == 'H8' and row.get('precision')
                        and not row.get('diagnostic') and 'ended' in row):
                    peak = row.get('peak_tree_bytes') or row.get('peak_bytes')
                    if peak:
                        (self.first_samples if row.get('v2_frontier') == 2048 else self.precision_samples).append((row['precision'], peak))
                if row.get('outcome_status') == 'PREPARATION_FAILED':
                    if archived_compile(row, self.run.get('held_compile')):
                        self.displaced.add((row['node'], key))
                        self.raise_memory(key, row.get('peak_tree_bytes') or 0)
                        continue
                    if reason := legacy_failure(row):
                        self.displaced.add((row['node'], key))
                        self.failure(key, row['kind'], reason, 0)
                        continue
                    self.preparation_failures[row['kind'], row['failure_phase'], False] += 1
                if key in self.answers.rows:
                    continue
                if row.get('standby'):
                    self.prefetched.add(key)
                self.answers.ingest(row)
                if hasattr(self.selector, 'changed'):
                    self.selector.changed(row)
                if 'ended' in row:
                    if not row['kind'].startswith('PREPARATION:'):
                        self.recent.append(row['ended'])
                    if row['outcome_status'] != 'PREPARATION_FAILED':
                        self.repeated.discard(key)
                        if self.run.get('molecule') in ('H6','H8'):
                            self.monitor_counts[category(row)] += 1
                            self.by_minute[path.stem][int(row['ended']//60)] += 1
                            if category(row) == 'q3':
                                self.last_q3[path.stem] = row['ended']
                        if self.compile_memory and row['kind'] == 'PREPARATION:compile':
                            self.compile_memory.ingest(row)
                        if self.run.get('molecule') == 'H6' and row.get('precision') and not row.get('diagnostic'):
                            peak = row.get('peak_tree_bytes') or row.get('peak_bytes')
                            if peak:
                                (self.first_samples if row.get('v2_frontier') == 2048 else self.precision_samples).append((row['precision'], peak))
                        if row.get('serial_axes') or row.get('precision') or row.get('diagnostic'):
                            continue  # Never mix axis modes in the parallel estimates.
                        self.samples.append((row['kind'], row['ended']-row['started'],
                                             row['cpu_seconds'], row.get('peak_tree_bytes') or row['peak_bytes'],
                                             row.get('price_units')))

    def inbox(self, node):
        return self.root/'nodes'/node/'inbox.jsonl'

    def heartbeat(self, node):
        now = self.clock()
        try:
            value = read(self.inbox(node).with_name('heartbeat.json'))
        except OSError:
            value = None
        seq, changed, previous = self.beats.setdefault(node, (None, now, None))
        if value and value['seq'] != seq:
            self.beats[node] = value['seq'], now, value
            return value
        return previous if now-changed < 600 else None

    def distribute(self):
        pending, rows = self.answers.pending, self.answers.rows
        nodes = self.ops['nodes']
        beats = {n: self.heartbeat(n) for n in nodes}
        withdrawals, batches = collections.defaultdict(list), collections.defaultdict(list)
        load = collections.Counter()
        queued_keys = collections.defaultdict(list)
        skipped = set()
        failures = collections.defaultdict(dict)
        updates = collections.defaultdict(list)

        def send(node, message):
            try:
                append(self.inbox(node), message)
            except OSError as exc:
                self.issue('inbox', node, exc)
                return False
            self.issues.pop(('inbox', node), None)
            return True
        now = self.clock()
        live = {n: b for n, b in beats.items() if b and b['state'] == 'running'}
        free = {n: [b['cpu'], b['memory']] for n,b in live.items()}
        learned = estimates(self.samples, self.ops.get('margin', 1.25),
                            H4_PRICE_SEED if self.run.get('molecule') == 'H4' else None)
        effective = self.ops.get('effective_cores', True)
        ahead = min(1800, max(900, self.ops.get('ahead_seconds', 1200)))

        h6 = self.run.get('molecule') == 'H6'
        config = self.run.get('precision') or {}
        h8_grid = self.run.get('molecule') == 'H8' and 'reference_memory' in config
        capacity = max((n['memory'] for n in nodes.values()), default=0)
        margin = self.ops.get('margin', 1.25)

        def sized(item):
            kind = item['kind']
            estimate = learned.get(kind, {}).copy()
            resources = self.ops.get('resources', {}).get(kind, {})
            # The configured core count bootstraps the estimate. Keep the
            # actual thread count integral at launch, independently of packing.
            if effective and 'cpu' in estimate:
                resources = {k:v for k,v in resources.items() if k != 'cpu'}
            else:
                estimate.pop('cpu', None)
            rate = estimate.pop('per_unit', 0)
            task = {**self.ops['default'], **estimate, **resources, **item}
            if units := price_units(item):
                task['price_units'] = units
                if item.get('compile_shape') and getattr(loop,'stage1',None):
                    loop.stage1.reserve(task)
                if item.get('compile_shape') and self.compile_memory:
                    floor = estimate.get('memory', self.ops['default']['memory'])
                    task['memory'], task['serial_axes'] = self.compile_memory.reservation(
                        tuple(item['compile_shape']), units, floor, max(floor, math.ceil(rate*units)),
                        margin, capacity, item.get('serial_probe', False))
                    task['cpu'] = 1 if task['serial_axes'] else estimate.get('cpu', task['cpu'])
                elif rate:
                    task['memory'] = max(task['memory'], math.ceil(rate*units),
                                         estimate.get('memory', 0))
                if getattr(loop, 'stage1', None) and kind == 'PREPARATION:compile':
                    loop.stage1.reserve_tree(task, margin)
            if h6 and item.get('precision_adapter') and not item.get('diagnostic'):
                task.pop('pf_backfill', None)
                source = item['dependencies'][0]
                task['memory'] = precision_memory(loop, source, self.precision_peaks, margin, task['memory'])
                if group := loop.precision.open_pf(source):
                    task['pf_backfill'] = group
            if (h8_grid and kind == 'PREPARATION:determination' and task.get('precision_adapter')
                    and not task.get('diagnostic')):
                case = precision_case(loop, item['dependencies'][0])
                default = config['reference_memory']
                if case and (case['method'] != 'PR_DF' or case.get('prefix')):
                    default = config['memory']
                task['memory'] = self.v2_memory.reservation(case, margin, default)
            if task.get('v2_frontier') == 2048:
                task['memory'] = self.v2_memory.first_reservation(case, margin, task['memory'])
            if task.get('key') in self.retry_memory:
                task['memory'] = max(task['memory'], self.retry_memory[task['key']])
            return task

        def ready(item):
            return all(d in rows and rows[d]['outcome_status'] != 'PREPARATION_FAILED'
                       for d in item['dependencies'])

        def seconds(task):
            return task['cpu'] * task['seconds']

        loop = getattr(self.selector, 'loop', None)
        if (h6 or h8_grid) and self.precision_samples and getattr(loop, 'cases', None):
            # Intake precedes case restoration. Resolve only new results and
            # retain the maxima across the whole index, including on restart.
            for source, peak in self.precision_samples:
                if h6:
                    band = precision_band(loop, source)
                    self.precision_peaks[band] = max(peak, self.precision_peaks[band])
                else:
                    self.v2_memory.observe(precision_case(loop, source), peak)
            self.precision_samples.clear()
        if self.first_samples and getattr(loop, 'cases', None):
            for source, peak in self.first_samples:
                cid = loop.answers.rows.get(source, {}).get('configuration_id')
                self.v2_memory.observe_first(loop.cases.get(cid, {}), peak)
            self.first_samples.clear()
        elastic = (loop is not None and self.run.get('molecule') == 'H4'
                   and self.state.get('policy') is not None and 'screen_files' in self.run)
        if getattr(loop, 'stage1', None):
            for key, (_, task) in self.assigned.items():
                if key not in rows and task['kind'] in ('PREPARATION:compile','PREPARATION:audit'):
                    pending.setdefault(key, task.copy())
        if getattr(loop, 'samer', None):
            # Keep the preceding adapter on already running price work only.
            for key, (node, task) in self.assigned.items():
                if (task['kind'] in ('PREPARATION:compile', 'PREPARATION:audit') and key not in rows
                        and key in (beats.get(node) or {}).get('running', ())):
                    pending.setdefault(key, task.copy())
            loop.samer.fill(sized, ahead, nodes, beats)
        if elastic:
            waiting = phase1_cpu_wait(((k, sized(t)) for k, t in pending.items()
                                       if not t.get('price_deferred') and not self.exhausted(k) and ready(t)), self.assigned, live)
            if loop.check_slots is None or waiting != loop.cpu_wait:
                loop.fill_checks(cpu_wait=waiting, beats=beats)
            self.screen_status.update(check_slots=loop.check_slots, phase1_cpu_wait=waiting)

        stage = getattr(loop, 'stage1', None)
        monitor, requests = None, []
        if stage and self.run.get('monitor_version') and loop.precision:
            try:
                from .rpe_minimal_monitor import Monitor
                if self.monitor is None:
                    self.monitor = Monitor(loop)
                monitor = self.monitor
                requests = monitor.requests()
            except Exception as exc:
                print('monitor requests:', exc, flush=True)
        closing = getattr(loop,'closing',None)
        if stage and closing:
            try:
                closing.update(sized)
                self.issues.pop(('closing','retry'),None)
            except Exception as exc:
                self.issue('closing','retry',exc)
                closing.signatures.clear()
                closing.active.clear()
                closing.report.clear()
        if stage and loop.precision:
            try:
                loop.precision.dispatch(sum(n['cpu'] for n in nodes.values()), requests)
                self.issues.pop(('precision_queue','retry'),None)
            except Exception as exc:
                self.issue('precision_queue','retry',exc)
        if monitor and requests:
            monitor.add(requests, sized, ready, capacity)
        widths = getattr(stage,'widths',None)
        blocked_cells = widths and widths.blocked
        excluded = getattr(stage,'excluded_task',None) if getattr(stage,'loop',None) else None
        deferred = getattr(getattr(loop, 'precision', None), 'deferred', ())
        tasks = {k: sized(v) for k,v in pending.items()
                 if k not in deferred and not v.get('price_deferred') and not self.exhausted(k) and ready(v)
                 and not (excluded and excluded(v))
                 and not (blocked_cells and v['kind']=='PREPARATION:compile'
                          and k not in self.assigned and closing.suppressed(v))}
        if stage and self.run.get('h68_hold'):
            try:
                stage.defer(tasks, self.assigned)
                self.issues.pop(('price_defer','retry'),None)
            except Exception as exc:
                self.issue('price_defer','retry',exc)
        # The existing selector generates admissible standby rows. Never adopt on prefetch.
        supply = sum(seconds(t) for k, t in tasks.items() if k not in self.assigned)
        # Count only capacity not already committed in this window.
        demand = sum(max(0, min(1800, nodes[n].get('end', math.inf)-time.time()))
                     * nodes[n]['cpu'] for n in live)
        # The inbox is append-only and assignment numbers are monotone.
        # A newer heartbeat alone does not prove the worker read the batch.
        active = {n: set(b['running']) | set(b.get('queued', ())) for n,b in live.items()}

        def committed(n, task):
            return task['number'] > live[n].get('received', 0) or task['key'] in active[n]

        occupied = sum(min(1800, t['seconds'])*t['cpu'] for n,t in self.assigned.values()
                       if n in live and not t.get('standby') and committed(n, t))
        if (self.ops.get('prefetch', False) and supply < demand-occupied
                and hasattr(self.selector, 'prefetch_standby')):
            for item in self.selector.prefetch_standby(self):
                if excluded and excluded(item):
                    continue
                k = item['key']
                if k not in rows and k not in pending and ready(item) and (k in self.assigned or not self.exhausted(k)):
                    tasks[k] = dict(sized(item), standby=True, priority=[math.inf])

        promoted = set()
        if monitor and requests:
            try:
                monitor.refresh()
                promoted = monitor.promote(requests, tasks, beats, capacity)
            except Exception as exc:
                print('monitor promotion:', exc, flush=True)
        # Apply tighter reservations only at dispatch, after scientific holds.
        measured_nodes = {n for n, cap in nodes.items() if cap.get('measured_large_compile') is True
                          and 'task_memory' not in cap} if stage else set()
        for key, (node, task) in list(self.assigned.items()):
            hb = beats.get(node)
            failed = (hb or {}).get('errors', {}).get(key)
            lost = node not in nodes or (not hb and now-self.beats[node][1] >= 600)
            # A lost inbox can include work that never started. Only the
            # last running set or an explicit wrapper error proves execution.
            last = self.beats.get(node, (None, None, None))[2] or {}
            execution_failed = lost and key in last.get('running', ())
            reason = 'heartbeat lost'
            if failed and failed[0] == task['number']:
                skipped.add((node, key))
                reason = failed[1]
                execution_failed = (reason not in ('disk', 'memory', 'reservation', 'withdrawn', 'stopped')
                                    and not reason.startswith('launch: '))
            if execution_failed and key not in rows:
                failures[node][key] = (task['kind'], reason[:200], task['memory'])
            standby = task.get('standby')
            if standby and key in pending:
                self.prefetch_counts['used'] += 1
                task.pop('standby')
                self.prefetched.discard(key)
            needed = (key in pending and ready(pending[key])) or (standby and key in tasks)
            # The existing same-number update is ignored if the worker has
            # already started the key. A withdrawal could cancel a live wrapper.
            price = closing and widths and task['kind']=='PREPARATION:compile'
            reference = excluded and excluded(task)
            # Reuse the queued-only update. A withdrawal can race a start.
            stale = price and not needed and (task.get('contender') or
                    (task['priority'][0] == -2 and len(task['priority']) > 1
                     and getattr(stage.pr_widths, 'expansion', {}) and closing.expansion_path(task)))
            park = reference or stale or (price and closing.defer_queued(task))
            keep = reference or (price and (park or task.get('price_deferred')
                    or (blocked_cells and closing.suppressed(task))
                    or (not needed and task.get('contender') in widths.rows)))
            # On restart the neighbor results are read over several cycles.
            # Keep a running diagnostic under its original assignment meanwhile.
            if stage and task.get('diagnostic') and hb and key in hb['running']:
                needed = True
            needed = needed or keep
            if lost or (node, key) in skipped or not needed or key in rows:
                if key not in rows or (hb and key in hb['running']):
                    withdrawals[node].append(key)
                else:
                    del self.assigned[key]
                continue
            if keep and hb and key in hb.get('queued', ()):
                if bool(park) != bool(task.get('price_deferred')):
                    revised = task.copy()
                    if park:
                        revised['price_deferred'] = True
                    else:
                        revised.pop('price_deferred')
                    updates[node].append(revised)
                if park:
                    continue
            if (not keep and hb and key in hb.get('queued', ()) and key in pending and not standby
                    and task['priority'] != [2**63-1]):
                # The worker accepts a same-number refresh only while still queued.
                revised = dict(task, priority=tasks[key]['priority'] if key in promoted
                               else pending[key]['priority'])
                if pending[key].get('price_deferred'):
                    revised['price_deferred'] = True
                else:
                    revised.pop('price_deferred', None)
                fresh = tasks.get(key, {})
                if (h6 or h8_grid) and task.get('precision_adapter') and not task.get('diagnostic'):
                    if fresh.get('memory'):
                        revised['memory'] = fresh['memory']
                    revised.pop('pf_backfill', None)
                    if fresh.get('pf_backfill'):
                        revised['pf_backfill'] = fresh['pf_backfill']
                if fresh.get('compile_shape') and not task.get('contender'):
                    for field in ('cpu', 'memory', 'serial_axes', 'compile_shape'):
                        if field in fresh:
                            revised[field] = fresh[field]
                elif stage and fresh.get('price_units') and fresh['kind'] == 'PREPARATION:compile' and not task.get('contender'):
                    revised.update(memory=fresh['memory'], price_units=fresh['price_units'])
                if stage and task.get('banded') and stage.bands and fresh:
                    stage.refine(revised, margin)
                if node in measured_nodes and fresh:
                    revised['memory'] = stage.large_reservation(revised, margin)
                if revised != task:
                    updates[node].append(revised)
            if not keep and key in pending and pending[key].get('price_deferred'):
                continue
            if node in live and key not in hb['running'] and committed(node, task):
                if task.get('backfill_only'):
                    continue  # separate from the normal lookahead window
                load[node] += seconds(task)
                queued_keys[node].append(key)

        # Commit withdrawals before reusing a key on another node.
        refill = False
        for node, keys in withdrawals.items():
            message = dict(withdraw=keys)
            if node in failures:
                message.update(failed=list(failures[node]), failure_reasons=failures[node])
            signals = []
            if self.compile_memory and failures.get(node):
                stalls = (beats.get(node) or {}).get('stall_killed_keys', ())
                for key, (_, reason, _) in failures[node].items():
                    packet = self.assigned[key][1]
                    family = packet.get('compile_shape')
                    if not family and packet['kind'] == 'PREPARATION:compile':
                        outputs = packet['request']['preparation'].get('outputs', ())
                        if outputs:
                            family = self.compile_memory.cells.get(Path(outputs[0]).stem.rsplit('-', 1)[0])
                    # SIGKILL outside the stall handler is a possible OOM.
                    if family and key not in stalls and reason.startswith('killed by signal 9,'):
                        signals.append(tuple(family))
                if signals:
                    message['compile_fallback'] = sorted(self.compile_memory.fallback_after(signals))
            if not send(node, message):
                continue
            if signals:
                self.compile_memory.failures.update(signals)
                self.compile_memory.fallback.update(message['compile_fallback'])
            for key in keys:
                _, task = self.assigned.pop(key)
                if (task.get('samer_adapter') and (beats.get(node) or {}).get('errors', {}).get(key)
                        == [task['number'], 'withdrawn']):
                    # Drop the inherited packet. SameR restores the path to its
                    # regular heap on the next fill, outside the ready window.
                    pending.pop(key, None)
                    tasks.pop(key, None)
                if task.get('standby'):
                    self.prefetch_counts['withdrawn'] += 1
            for key, detail in failures[node].items():
                self.failure(key, *detail)
                if key in tasks and key in self.retry_memory:
                    tasks[key]['memory'] = max(tasks[key]['memory'], self.retry_memory[key])
                if self.exhausted(key):
                    tasks.pop(key, None)
                    if loop and key in getattr(loop, 'checks', ()):
                        refill = True
        if refill:
            if elastic:
                loop.fill_checks(cpu_wait=waiting, beats=beats)
            else:
                loop.fill_checks()
            for key in loop.checks:
                if key in pending and ready(pending[key]) and not self.exhausted(key):
                    tasks[key] = sized(pending[key])
        for node, batch in updates.items():
            for i in range(0, len(batch), 64):
                chunk = batch[i:i+64]
                if not send(node, dict(assign=chunk, priority_only=True)):
                    break
                for task in chunk:
                    key = task['key']
                    self.assigned[key] = node, task

        reserved = collections.Counter()
        for node,task in self.assigned.values():
            if task.get('contender'):
                reserved[node] += task['memory']

        # A candidate may be shared with an unflagged node. Keep the original
        # estimate there, including its per-task admission limit.
        smaller = {}
        def on_node(n, t):
            return smaller.get(t['key'], t) if n in measured_nodes else t

        def eligible(n, t):
            t = on_node(n, t)
            return (not (excluded and (t.get('standby') or t['key'] not in visible) and excluded(t))
                    and contender_fits(t, reserved[n], nodes[n]['memory'])
                    and (n,t['key']) not in skipped and t['cpu'] <= nodes[n]['cpu']
                    and t['memory'] <= nodes[n]['memory']
                    and t['memory'] <= nodes[n].get('task_memory', math.inf)
                    and time.time()+t['seconds'] <= nodes[n].get('end', math.inf))

        def fits(n, t):
            return t['cpu'] <= free[n][0] and t['memory'] <= free[n][1]

        def reserve(n, t):
            free[n][0] = round(free[n][0] - t['cpu'], 1)
            free[n][1] -= t['memory']

        # All queued work contributes to lookahead. Only jobs the worker
        # can start in priority order consume the current heartbeat's free space.
        for node, keys in queued_keys.items():
            for task in sorted((self.assigned[k][1] for k in keys), key=ordering):
                if fits(node, task):
                    reserve(node, task)

        if stage and self.run.get('h68_hold'):
            stage.manual_prices(tasks)
        # Admission holds use the original estimate. Only new assignments may shrink.
        if stage and getattr(stage, 'bands', None):
            for k, task in tasks.items():
                if k not in self.assigned:
                    stage.refine(task, margin)
        if measured_nodes:
            for k, t in tasks.items():
                if k not in self.assigned and t['memory'] > 16*2**30:
                    size = stage.large_reservation(t, margin)
                    if size < t['memory']:
                        smaller[k] = dict(t, memory=size)
        visible = tasks
        tasks = sorted((t for k,t in tasks.items() if k not in self.assigned), key=ordering)
        planned = self.issued.copy()

        def candidates():
            yield from tasks
            if getattr(loop, 'samer', None):
                yield from loop.samer.fill_gaps(sized, free)

        for task in candidates():
            key = task['key']
            self.waiting.setdefault(key, now)
            options = []
            for node in live:
                if not eligible(node, task):
                    continue
                immediate = fits(node, on_node(node, task))
                delay = load[node]/nodes[node]['cpu']
                if not immediate and (delay >= ahead or
                        time.time()+delay+task['seconds'] > nodes[node].get('end', math.inf)):
                    continue
                options.append((not immediate, delay, -free[node][0], node))
            if not options:
                continue
            queued, _, _, node = min(options)
            task = on_node(node, task)
            kind = category(task)
            if planned[kind] >= self.run.get('limits', {}).get(kind, math.inf):
                continue
            planned[kind] += 1
            if task.get('contender'):
                reserved[node] += task['memory']
            if queued:
                load[node] += seconds(task)
            else:
                reserve(node, task)
            if task.get('standby'):
                task['priority'] = [2**63-1]
            batches[node].append(task)

        def dispatch(batches):
            for node, batch in batches.items():
                for i in range(0, len(batch), 64):
                    chunk = batch[i:i+64]
                    for number, task in enumerate(chunk, sum(self.issued.values())+1):
                        task['number'] = number
                    message = dict(assign=chunk)
                    retries = sum(bool(SIGNAL.match(self.last_error.get(t['key'], ''))) for t in chunk)
                    if retries:
                        message['signal_reissued'] = retries
                    if not send(node, message):
                        break
                    self.signal_reissued += retries
                    for task in chunk:
                        key = task['key']
                        self.issued[category(task)] += 1
                        self.count.setdefault(key, 0)
                        self.assigned[key] = node, task
                        if task.get('standby'):
                            self.prefetch_counts['issued'] += 1
                        self.waiting.pop(key, None)

        dispatch(batches)
        if self.run.get('molecule') in ('H6','H8') and self.ops.get('live_memory_backfill') is True:
            # Include deliveries not yet acknowledged by a heartbeat. Running
            # work already reduced the CPU reported by the worker.
            measured = self.ops.get('live_cpu_backfill') is True
            room = {n: (measured_room(nodes[n]['cpu'], b.get('actual_cpu')) if measured
                        else b['cpu'] - BACKFILL_CPU_RESERVE) for n,b in live.items()
                    if ('inbox', n) not in self.issues and 'task_memory' not in nodes[n]}
            # Large deliveries can fill the lookahead while none fits. Reserve
            # a shortlist for short jobs too, sharing one budget at launch.
            small_room = {n: v for n,v in room.items() if measured and large_backfill(nodes[n])}
            for n,t in self.assigned.values():
                if (n in room and t.get('backfill_only')
                        and ((not measured and not t.get('pf_spare')) or backfill_size(t, h6=h6, expanded=n in small_room))
                        and not t.get('price_deferred') and t['key'] not in live[n]['running']
                        and committed(n, t)):
                    room[n] = round(room[n] - t['cpu'], 6)
                    if n in small_room and backfill_size(t, h6=h6):
                        small_room[n] = round(small_room[n] - t['cpu'], 6)
            extra = collections.defaultdict(list)
            normal = {t['key'] for batch in batches.values() for t in batch}
            candidates_extra = tasks
            slots = int(max(max(room.values(), default=0), max(small_room.values(), default=0)))
            if h6 and monitor and slots > 0 and not self.issues.get(('precision_queue','retry')):
                # These heads must never spend the normal queue's reservations.
                spare = []
                for k in loop.precision.spare_pf(slots):
                    if k in visible or k in self.assigned or self.exhausted(k) or not ready(pending[k]):
                        continue
                    t = sized(pending[k])
                    if t.get('pf_backfill'):
                        visible[k] = t
                        spare.append(dict(t, pf_spare=True))
                if spare:
                    candidates_extra = sorted(tasks + spare, key=ordering)
            for task in candidates_extra:
                if max(room.values(), default=0) < 1 and max(small_room.values(), default=0) < 1:
                    break
                key = task['key']
                if (key in normal or key in self.assigned
                        or key in self.run.get('held_compile', {}) or task.get('price_deferred')):
                    continue
                kind = category(task)
                if planned[kind] >= self.run.get('limits', {}).get(kind, math.inf):
                    continue
                small = backfill_size(task, h6=h6)
                if not small and not small_room and key not in smaller:
                    continue
                node = max((n for n in room if task['cpu'] <= room[n]
                            and (small or backfill_size(on_node(n, task), h6=h6, expanded=n in small_room))
                            and eligible(n, task)), key=room.get, default=None)
                if node is None and small_room and (small or key in smaller):
                    node = max((n for n in small_room if task['cpu'] <= small_room[n]
                                and backfill_size(on_node(n, task), h6=h6)
                                and eligible(n, task)), key=small_room.get, default=None)
                if node is None:
                    continue
                task = on_node(node, task)
                small = backfill_size(task, h6=h6)
                planned[kind] += 1
                if task.get('contender'):
                    reserved[node] += task['memory']
                if task['cpu'] <= room[node]:
                    room[node] = round(room[node] - task['cpu'], 6)
                if node in small_room and small:
                    small_room[node] = round(small_room[node] - task['cpu'], 6)
                extra[node].append(dict(task, backfill_only=True))
            dispatch(extra)
        cutoff = time.time()-3600
        self.recent = collections.deque(t for t in self.recent if t >= cutoff)
        self.waiting = {k:v for k,v in self.waiting.items() if k in pending}
        # Include a larger learned estimate as well as the mandatory retry floor.
        retries = (self.retry_memory.keys() & pending.keys()) - self.assigned.keys()
        oversized = {k for k in retries if all(sized(pending[k])['memory'] > n['memory']
                                                  for n in nodes.values())}
        exhausted = [k for k in pending if k not in self.assigned and
                     (self.at_failure_limit(k) or k in oversized)]
        retry_waiting = [k for k in self.retry_memory if k in retries and k not in oversized
                         and not self.at_failure_limit(k)]
        status = dict(accepted=len(rows), assigned=len(self.assigned), pending=len(pending),
                      idle_cpu={n:b['cpu'] for n,b in beats.items() if b},
                      wait_seconds=max((self.clock()-t for t in self.waiting.values()), default=0),
                      q3_last_hour=len(self.recent), reissued=sum(self.issued.values())-len(self.count),
                      overdue={n:b['overdue'] for n,b in beats.items() if b and b.get('overdue')},
                      issue_count=len(self.issues),
                      issues=[dict(stage=stage, key=key, reason=why)
                              for (stage,key),why in list(self.issues.items())[:10]],
                      exhausted=exhausted[:10], exhausted_count=len(exhausted),
                      exhausted_reasons={k:('signal retry memory exceeds node' if k in oversized
                                            else self.last_error.get(k, 'unknown')) for k in exhausted[:10]},
                      preparation_failures=[dict(kind=k, phase=p, signal=sig, count=n)
                                            for (k,p,sig),n in self.preparation_failures.most_common(20)],
                      stall_killed=sum(b.get('stall_killed', 0) for b in beats.values() if b),
                      stall_killed_keys=[key for b in beats.values() if b
                                         for key in b.get('stall_killed_keys', ())][:10],
                      signal_reissued=self.signal_reissued, signal_waiting_count=len(retry_waiting),
                      signal_waiting=retry_waiting[:10],
                      stalled=[n for n in nodes if not beats[n] and self.clock()-self.beats[n][1]>=600],
                      differences=self.differences, prefetch=self.prefetch_counts.copy(),
                      effective_cores={k:v['cpu'] for k,v in learned.items() if 'cpu' in v} if effective else {})
        status['leaders'] = self.state.get('leaders', {})
        status['kappa_price_screen'] = self.screen_status
        if getattr(loop, 'stage1', None):
            status['h68_stage1'] = loop.stage1.status
        if getattr(loop, 'precision', None):
            status['precision'] = loop.precision.report()
            if h8_grid:
                status['precision']['peak_bytes'] = dict(self.v2_memory.parents)
        if getattr(loop, 'leader_prices', None):
            status['leader_prices'] = loop.leader_prices.status
            status['leader_price_seconds'] = loop.leader_prices.seconds
            if flags := getattr(loop.leader_prices,'neighbors',None):
                status['neighbor_q3'] = dict(requested=len(flags.requests),
                    accepted=sum(k in rows for k in flags.requests), reading=len(flags.reads))
        if getattr(loop, 'samer', None):
            status['samer_price'] = loop.samer.status
            if self.compile_memory:
                status['samer_price']['fallback_shapes'] = sorted(self.compile_memory.fallback)
        if self.run.get('price_rule'):
            if self.price_rule_shadow is None:
                from .rpe_h4_q_extrapolation import status as shadow_status
                self.price_rule_shadow = shadow_status(self, sized)
            status['price_rule_shadow'] = self.price_rule_shadow
        status['wave'] = len(self.state.get('adaptive', {}).get('waves', ()))
        if closing:
            status['closing_seconds'] = getattr(closing,'last',None)
        if monitor:
            try:
                large = {t['key'] for t in tasks if t['memory'] > capacity}
                monitor.report(visible, beats, tasks, large, requests, status)
            except Exception as exc:
                print('monitor summary:', exc, flush=True)
                self.monitor = None
        # report() adds the reference groups, PR cells and deferred queue to stage1.
        replace(self.root/'status.json', status)
        return status

    def tick(self, *, paused=False):
        self.ops = read(self.root/'OPS.json')
        self.intake()
        if paused:
            return
        if self.answers.dirty:
            self.price_rule_shadow = None
            for stage, key in self.issues:
                if stage in ('series', 'decision_result', 'standby'):
                    self.answers.dirty.add(key)
                elif stage in ('price', 'decision') and isinstance(key, str):
                    self.answers.dirty.add(('PR_DF', key))
        if self.selector:
            self.selector(self)
        else:
            self.answers.dirty.clear()
        used = self.prefetched.intersection(self.answers.adopted)
        self.prefetch_counts['used'] += len(used)
        self.prefetched.difference_update(used)
        return self.distribute()
