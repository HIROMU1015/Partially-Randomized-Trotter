"""Single-writer H-chain planner. Inbox replay reconstructs outstanding assignments."""
import collections
import math
import time
import zlib
from pathlib import Path

from .rpe_minimal_import import scientific_key
from .rpe_minimal_store import Streams, append, interval, read, replace
from .rpe_minimal_worker import ordering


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


def estimates(samples, margin):
    groups = collections.defaultdict(list)
    for kind, wall, cpu, memory in samples:
        if wall and wall > 0:
            groups[kind].append((wall, cpu, memory))
    result = {}
    for kind, values in groups.items():
        def high(data):
            return sorted(data)[int(.95*(len(data)-1))]
        result[kind] = dict(seconds=high([s for s, _, _ in values])*margin)
        if memory := [v for _, _, v in values if v]:
            result[kind]['memory'] = math.ceil(high(memory)*margin)
        if ratios := [c/s for s, c, _ in values if c]:
            result[kind]['cpu'] = max(1, math.ceil(10 * high(ratios)) / 10)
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
    def __init__(self, root, *, clock=time.monotonic, selector=None):
        self.root, self.clock = root, clock
        self.run, self.ops = read(root/'RUN.json'), read(root/'OPS.json')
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
        self.samples = collections.deque(self.run.get('samples', ()), maxlen=4096)
        self.limits = self.run['max_assignments']
        for patch in self.streams.tail(self.events):
            self.apply(patch)
        for path in sorted((root/'inherited').glob('*.jsonl')):
            for row in self.streams.tail(path):
                self.answers.ingest(row)
                if hasattr(self.selector, 'changed'):
                    self.selector.changed(row)
        self.intake()
        for box in (root/'nodes').glob('*/inbox.jsonl'):
            node = box.parent.name
            for msg in self.streams.tail(box):
                self.count.update(msg.get('failed', ()))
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
                    if key not in self.answers.rows and (key not in self.assigned or
                            task['number'] > self.assigned[key][1]['number']):
                        self.assigned[key] = node, task
        for spec in self.run.get('tasks', ()):
            self.answers.offer(**spec)

    def issue(self, stage, key, error):
        self.issues[stage, key] = f'{type(error).__name__}: {error}'[:240]

    def apply(self, patch):
        for name, value in patch.items():
            if name in ('models', 'model_hashes', 'entries', 'routes', 'prices', 'terminal_minima', 'priorities', 'dependencies'):
                self.state.setdefault(name, {}).update(value)
            elif name == 'new_waves':
                self.state['adaptive']['waves'].extend(value)
                self.state['cases'].extend(c for wave in value for c in wave)
            elif name in ('new_decisions', 'new_direct'):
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
                        self.samples.append((row['kind'], row['ended']-row['started'],
                                             row['cpu_seconds'], row['peak_bytes']))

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
        skipped = set()
        failures = collections.defaultdict(list)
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
        learned = estimates(self.samples, self.ops.get('margin', 1.25))
        effective = self.ops.get('effective_cores', True)
        ahead = min(1800, max(900, self.ops.get('ahead_seconds', 1200)))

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
            return {**self.ops['default'], **estimate, **resources, **item}

        def ready(item):
            return all(d in rows and rows[d]['outcome_status'] != 'PREPARATION_FAILED'
                       for d in item['dependencies'])

        def seconds(task):
            return task['cpu'] * task['seconds']

        loop = getattr(self.selector, 'loop', None)
        elastic = (loop is not None and self.run.get('molecule') == 'H4'
                   and self.state.get('policy') is not None and 'screen_files' in self.run)
        if getattr(loop, 'samer', None):
            # Keep the preceding adapter on already running price work only.
            for key, (node, task) in self.assigned.items():
                if (task['kind'] in ('PREPARATION:compile', 'PREPARATION:audit') and key not in rows
                        and key in (beats.get(node) or {}).get('running', ())):
                    pending.setdefault(key, task)
            loop.samer.fill(sized, ahead, nodes, beats)
        if elastic:
            waiting = phase1_cpu_wait(((k, sized(t)) for k, t in pending.items()
                                       if self.count[k] < self.limits and ready(t)), self.assigned, live)
            if loop.check_slots is None or waiting != loop.cpu_wait:
                loop.fill_checks(cpu_wait=waiting, beats=beats)
            self.screen_status.update(check_slots=loop.check_slots, phase1_cpu_wait=waiting)

        tasks = {k: sized(v) for k,v in pending.items()
                 if self.count[k] < self.limits and ready(v)}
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
                k = item['key']
                if k not in rows and k not in pending and ready(item) and (k in self.assigned or self.count[k] < self.limits):
                    tasks[k] = dict(sized(item), standby=True, priority=[math.inf])

        for key, (node, task) in list(self.assigned.items()):
            hb = beats.get(node)
            failed = (hb or {}).get('errors', {}).get(key)
            lost = node not in nodes or (not hb and now-self.beats[node][1] >= 600)
            # A lost inbox can include work that never started. Only the
            # last running set or an explicit wrapper error proves execution.
            last = self.beats.get(node, (None, None, None))[2] or {}
            execution_failed = lost and key in last.get('running', ())
            if failed and failed[0] == task['number']:
                skipped.add((node, key))
                reason = failed[1]
                execution_failed = (reason not in ('disk', 'memory', 'reservation', 'withdrawn', 'stopped')
                                    and not reason.startswith('launch: '))
            if execution_failed and key not in rows:
                failures[node].append(key)
            standby = task.get('standby')
            if standby and key in pending:
                self.prefetch_counts['used'] += 1
                task.pop('standby')
                self.prefetched.discard(key)
            needed = (key in pending and ready(pending[key])) or (standby and key in tasks)
            if lost or (node, key) in skipped or not needed or key in rows:
                if key not in rows or (hb and key in hb['running']):
                    withdrawals[node].append(key)
                else:
                    del self.assigned[key]
                continue
            if (hb and key in hb.get('queued', ()) and key in pending and not standby
                    and task['priority'] != [2**63-1] and task['priority'] != pending[key]['priority']):
                # The worker ignores a same-number update if it has begun.
                updates[node].append(dict(task, priority=pending[key]['priority']))
            if node in live and key not in hb['running'] and committed(node, task):
                load[node] += seconds(task)
                for i, name in enumerate(('cpu','memory')):
                    free[node][i] = max(0, round(free[node][i]-task[name], 1))

        # Commit withdrawals before reusing a key on another node.
        refill = False
        for node, keys in withdrawals.items():
            message = dict(withdraw=keys)
            if node in failures:
                message['failed'] = failures[node]
            if not send(node, message):
                continue
            for key in keys:
                _, task = self.assigned.pop(key)
                if task.get('standby'):
                    self.prefetch_counts['withdrawn'] += 1
            for key in failures[node]:
                self.count[key] += 1
                if self.count[key] >= self.limits:
                    tasks.pop(key, None)
                    if loop and key in getattr(loop, 'checks', ()):
                        refill = True
        if refill:
            if elastic:
                loop.fill_checks(cpu_wait=waiting, beats=beats)
            else:
                loop.fill_checks()
            for key in loop.checks:
                if key in pending and ready(pending[key]) and self.count[key] < self.limits:
                    tasks[key] = sized(pending[key])
        for node, batch in updates.items():
            for i in range(0, len(batch), 64):
                chunk = batch[i:i+64]
                if not send(node, dict(assign=chunk, priority_only=True)):
                    break
                for task in chunk:
                    key = task['key']
                    self.assigned[key] = node, task

        def eligible(n, t):
            return ((n,t['key']) not in skipped and t['cpu'] <= nodes[n]['cpu']
                    and t['memory'] <= nodes[n]['memory']
                    and time.time()+t['seconds'] <= nodes[n].get('end', math.inf))

        def fits(n, t):
            return t['cpu'] <= free[n][0] and t['memory'] <= free[n][1]

        tasks = sorted((t for k,t in tasks.items() if k not in self.assigned), key=ordering)
        planned = self.issued.copy()
        for task in tasks:
            key = task['key']
            self.waiting.setdefault(key, now)
            options = []
            for node in live:
                if not eligible(node, task):
                    continue
                immediate = fits(node, task)
                delay = load[node]/nodes[node]['cpu']
                if not immediate and (delay >= ahead or
                        time.time()+delay+task['seconds'] > nodes[node].get('end', math.inf)):
                    continue
                options.append((not immediate, delay, -free[node][0], node))
            if not options:
                continue
            queued, _, _, node = min(options)
            kind = category(task)
            if planned[kind] >= self.run.get('limits', {}).get(kind, math.inf):
                continue
            planned[kind] += 1
            if queued:
                load[node] += seconds(task)
            else:
                free[node][0] = round(free[node][0] - task['cpu'], 1)
                free[node][1] -= task['memory']
            if task.get('standby'):
                task['priority'] = [2**63-1]
            batches[node].append(task)
        for node, batch in batches.items():
            for i in range(0, len(batch), 64):
                chunk = batch[i:i+64]
                for number, task in enumerate(chunk, sum(self.issued.values())+1):
                    task['number'] = number
                if not send(node, dict(assign=chunk)):
                    break
                for task in chunk:
                    key = task['key']
                    self.issued[category(task)] += 1
                    self.count.setdefault(key, 0)
                    self.assigned[key] = node, task
                    if task.get('standby'):
                        self.prefetch_counts['issued'] += 1
                    self.waiting.pop(key, None)
        cutoff = time.time()-3600
        self.recent = collections.deque(t for t in self.recent if t >= cutoff)
        self.waiting = {k:v for k,v in self.waiting.items() if k in pending}
        status = dict(accepted=len(rows), assigned=len(self.assigned), pending=len(pending),
                      idle_cpu={n:b['cpu'] for n,b in beats.items() if b},
                      wait_seconds=max((self.clock()-t for t in self.waiting.values()), default=0),
                      q3_last_hour=len(self.recent), reissued=sum(self.issued.values())-len(self.count),
                      overdue={n:b['overdue'] for n,b in beats.items() if b and b.get('overdue')},
                      issue_count=len(self.issues),
                      issues=[dict(stage=stage, key=key, reason=why)
                              for (stage,key),why in list(self.issues.items())[:10]],
                      exhausted=[k for k in pending if self.count[k]>=self.limits and k not in self.assigned],
                      stalled=[n for n in nodes if not beats[n] and self.clock()-self.beats[n][1]>=600],
                      differences=self.differences, prefetch=self.prefetch_counts.copy(),
                      effective_cores={k:v['cpu'] for k,v in learned.items() if 'cpu' in v} if effective else {})
        status['leaders'] = self.state.get('leaders', {})
        status['kappa_price_screen'] = self.screen_status
        if getattr(loop, 'samer', None):
            status['samer_price'] = loop.samer.status
        if self.run.get('price_rule'):
            if self.price_rule_shadow is None:
                from .rpe_h4_q_extrapolation import status as shadow_status
                self.price_rule_shadow = shadow_status(self, sized)
            status['price_rule_shadow'] = self.price_rule_shadow
        status['wave'] = len(self.state.get('adaptive', {}).get('waves', ()))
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
            self.issues.clear()
        if self.selector:
            self.selector(self)
        else:
            self.answers.dirty.clear()
        used = self.prefetched.intersection(self.answers.adopted)
        self.prefetch_counts['used'] += len(used)
        self.prefetched.difference_update(used)
        return self.distribute()
