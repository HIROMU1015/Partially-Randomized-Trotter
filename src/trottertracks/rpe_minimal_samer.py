"""Transient H4 PR-DF prices, rebuilt from accepted paths on each planner start."""
from collections import Counter, defaultdict
import heapq
import json
import math
from pathlib import Path
import time

import run_rpe_hchain_round as rnd

from .rpe_h4_q_extrapolation import NonpositivePrice, load_rule, quote
from .rpe_hchain_mapper import family_key
from .rpe_hchain_price_wave import PASS
from .rpe_price_policy import fraction
from .rpe_minimal_memory import shape


def historical_costs(loop, prices):
    """Only the imported PASS rows predate the same-R price change on this RUN."""
    series = loop.search.series
    costs = {}
    for cid, record in prices.items():
        if loop.cases[cid]['method'] != 'PR_DF':
            continue
        for row in series.get(('PR_DF', cid), {}).values():
            if 'ended' in row or row.get('outcome_status') != PASS:
                continue
            try:
                axes = record['methods']['PR-DF']['axes']
                if len(axes) != 2 * len(loop.cases[cid]['rounds']):
                    continue
                value = sum(fraction(a['unit_price_RZ']) * row['N_'+a['axis']][a['m']] for a in axes)
            except (KeyError, IndexError, TypeError, ValueError, ZeroDivisionError):
                continue
            if value > 0:
                costs[cid] = min(costs.get(cid, value), value)
    return costs


class SameR:
    def __init__(self, loop):
        self.loop = loop
        run = loop.planner.run
        self.spec = run['samer_price']
        self.data = load_rule(dict(run, price_rule=self.spec))
        layers = run['kappa_price_screen']
        layers['model_layers'] = [k for k in layers['layers'] if any(
            a['formula'] == k[1] and k[2] in a['LD'] and a.get('delta') is not None
            for a in self.data['layers'])]
        self.samples = {}
        self.current = {}
        self.jobs = {}
        self.needed = {}
        self.backlog = defaultdict(list)
        # Keep in-flight physical paths across a restart, even if the price
        # that first requested the calibration has since become direct.
        packets = {key: item for key, (_, item) in loop.planner.assigned.items()}
        packets.update(loop.answers.pending)
        for key, item in packets.items():
            if item['kind'] not in ('PREPARATION:compile', 'PREPARATION:audit'):
                continue
            for output in item['request']['preparation']['outputs']:
                if output.startswith('prices/') and output.endswith('.json'):
                    pid, index = Path(output).stem.rsplit('-', 1)
                    self.jobs[pid, int(index)] = key
        self.status = {}
        self.seed = {c['id'] for c in loop.fixed['cases']}
        self.active = set()
        prices = loop.state['prices']
        self.costs = historical_costs(loop, prices)
        self.families = {}
        for cid in sorted(self.costs, key=lambda k: (self.costs[k], k)):
            self.families.setdefault(family_key(loop.cases[cid]), []).append(cid)
        self.promoted = {}
        for cid in list(prices):
            if loop.cases[cid]['method'] == 'PR_DF':
                self.active.add(cid)
                del prices[cid]

    def priorities(self, missing):
        # Keep a family's original position even after its cheapest member finishes.
        promoted = {}
        rank = 0
        for members in self.families.values():
            paths = {cid: {pair for cell in self.loop.cases[cid]['rounds']
                           for pair in missing.get(cell['id'], ())} for cid in members}
            for cid in sorted(members, key=lambda k: (self.costs[k], len(paths[k]), k)):
                for pair in paths[cid]:
                    promoted.setdefault(pair, rank)
                rank += 1
        return promoted

    def priority(self, case, probe, index, size=None):
        pair = probe['id'], index
        size = size or rnd.dispatch_preparation_order('price', probe, (0, 1))
        # Use the front of the existing price band, after signals and Q3.
        rank = self.promoted.get(pair)
        prefix = [self.first_m, 0, rank] if rank is not None else [len(case['rounds'])-1]
        return [*prefix, *size, *pair]

    def sample(self, pid, index):
        key = pid, index
        if key in self.p4_paths and key not in self.loop.paid:
            if key not in self.samples:
                axes = json.loads(Path(self.p4_paths[key]).read_bytes())['axes']
                self.samples[key] = {a: axes[a]['rz'] for a in 'XY'}
            return self.samples[key]
        if key not in self.loop.paid:
            return None
        if key not in self.samples:
            name = f'prices/{pid}-{index}.json'
            row = self.loop.outputs[name]
            axes = row.get('price', {}).get('artifacts/'+name)
            if axes is None:
                axes = json.loads((Path(row['directory'])/'artifacts'/name).read_bytes())['axes']
            self.samples[key] = {a: axes[a]['rz'] for a in 'XY'}
        return self.samples[key]

    def enqueue(self, pair):
        case, _, probe, index = self.needed[pair]
        priority = self.priority(case, probe, index)
        units = rnd.circuit_size(probe)[0]
        heapq.heappush(self.backlog[shape(probe), units], (priority, pair))

    def fill(self, sized, ahead, nodes, beats):
        loop = self.loop
        capacity = sum(n['cpu'] for n in nodes.values())
        limit = max(n['memory'] for n in nodes.values())
        task = sized(dict(kind='PREPARATION:compile'))
        parallel = math.ceil(capacity/task['cpu'])
        window = parallel + math.ceil(capacity*ahead/(task['seconds']*task['cpu']))
        pending = loop.answers.pending
        count = held = 0
        running = {k for b in beats.values() if b for k in b.get('running', ())}
        for pair, key in list(self.jobs.items()):
            if key in loop.planner.assigned and key not in loop.answers.rows:
                node, job = loop.planner.assigned[key]
                if pair in self.needed and (job.get('samer_adapter') or
                        key in (beats.get(node) or {}).get('running', ())):
                    pending.setdefault(key, job.copy())
            if key in pending and pair in self.needed:
                # Restore just the resource hints on older, immutable packets.
                item = pending[key]
                if item.get('samer_adapter') and 'compile_shape' not in item:
                    probe = self.needed[pair][2]
                    item['compile_shape'] = shape(probe)
                    item['price_units'] = rnd.circuit_size(probe)[0]
                if key not in running and sized(item)['memory'] > limit:
                    held += 1
                elif key not in loop.planner.assigned:
                    count += 1
            elif pair in self.needed and key not in loop.answers.rows:
                del self.jobs[pair]
                self.enqueue(pair)

        # One heap head per distinct shape and size, not one scan per free slot.
        self.minimum = task['memory']
        self.heads = []
        self.retry = []
        for (family, units), group in self.backlog.items():
            if not group:
                continue
            item = sized(dict(kind='PREPARATION:compile', compile_shape=family, price_units=units))
            if item['memory'] > limit:
                held += len(group)
            else:
                self.heads.append((group[0], item['cpu'], item['memory'], group))
        heapq.heapify(self.heads)
        self.status['memory_held'] = held
        self.status['memory_hold_reason'] = 'compile reservation exceeds node memory' if held else None
        while self.heads and count < window:
            if self.next_job() in pending:
                count += 1

    def next_job(self):
        (_, pair), cpu, memory, group = heapq.heappop(self.heads)
        heapq.heappop(group)
        if group:
            heapq.heappush(self.heads, (group[0], cpu, memory, group))
        try:
            key = self.offer(*self.needed[pair])
        except (OSError, KeyError, ValueError, TypeError) as exc:
            self.loop.planner.issue('price_offer', pair, exc)
            self.retry.append(pair)
            return None
        getattr(self.loop.planner, 'issues', {}).pop(('price_offer', pair), None)
        self.jobs[pair] = key
        return key

    def fill_gaps(self, sized, free):
        # The planner debits free after each yield. A skipped group cannot
        # fit later in this pass and stays intact for the next heartbeat.
        while self.heads and any(c >= 1 and m >= self.minimum for c,m in free.values()):
            _, cpu, memory, _ = self.heads[0]
            if not any(cpu <= c and memory <= m for c,m in free.values()):
                heapq.heappop(self.heads)
                continue
            key = self.next_job()
            planner = self.loop.planner
            if key in self.loop.answers.pending and key not in planner.assigned and not planner.exhausted(key):
                task = sized(self.loop.answers.pending[key])
                if any(task['cpu'] <= c and task['memory'] <= m for c,m in free.values()):
                    yield task
        for pair in self.retry:
            self.enqueue(pair)

    def offer(self, case, target, probe, index):
        loop = self.loop
        packet = dict(loop.plan, matched_pr_price=True, adaptive_price_calibration=True,
                      samer_calibration=target, adaptive_case_definitions=[] if case['id'] in self.seed else [case])
        adapter = self.spec['adapter']
        from types import SimpleNamespace
        executor = SimpleNamespace(artifact_cache=loop.artifact_cache, distributed=dict(
            stage_adapter_roots=dict(compile=Path(__file__).resolve().parents[2])))
        task = rnd.batch_definition(executor, packet, [('compile', probe, index)], loop.settings, loop.budgets)
        req = task['request']
        size = rnd.dispatch_preparation_order('price', probe, (0, 1))
        priority = self.priority(case, probe, index, size)
        loop.dependencies = ()
        key = loop.submit_preparation(req)
        item = loop.answers.pending.get(key)
        if item is not None:
            item.update(priority=priority, samer_adapter=adapter, compile_shape=shape(probe))
            item['price_units'] = size[2] if size[0] == 2 else size[1]
            if size[0] == 2:
                item['seconds'] = max(60, 15 + size[2]*loop.planner.ops.get('price_seconds_per_unit', .05))
        return key

    def update(self, candidates):
        start = time.monotonic()
        loop = self.loop
        self.active.update(candidates)
        prices = loop.state['prices']
        # Independent P4 wins over any calibration or earlier price registration.
        direct = {(r['physical_id'], r['axis']): r for r in loop.state['direct'] if r['stage'] == 'P4'}
        self.p4_paths = {(pid, i): e['path'] for (pid, axis), rec in direct.items()
                         if axis == 'X' and rec['basis']['paths'] >= 8
                         for i,e in enumerate(rec.get('evidence', ()))}
        available = loop.paid | self.p4_paths.keys()
        current, missing, invalid, failed = {}, {}, set(), set()
        needed = {}
        holds = Counter()
        waiting = 0
        n = loop.plan['scope']['price_paths']
        for cid in sorted(self.active, key=lambda k: (len(loop.cases[k]['rounds']), k)):
            case = loop.cases[cid]
            axes = []
            wait, reason = False, None
            for m, cell in enumerate(case['rounds']):
                pid = cell['id']
                if pid in failed:
                    reason = 'input'
                    continue
                if pid in invalid:
                    reason = 'nonpositive'
                    continue
                if pid in missing:
                    wait = True
                    continue
                if (pid, 'X') not in current:
                    try:
                        if all((pid, a) in direct for a in 'XY'):
                            current.update({(pid, a): direct[pid, a] for a in 'XY'})
                        else:
                            records, jobs = quote(self.data, self.spec['sha256'], cell, self.sample, n,
                                                  production=True, available=available)
                            if jobs:
                                missing[pid] = []
                                wait = True
                                for _, probe, i in jobs:
                                    pair = probe['id'], i
                                    needed.setdefault(pair, (case, pid, probe, i))
                                    missing[pid].append(pair)
                                continue
                            current.update(records)
                    except NonpositivePrice:
                        invalid.add(pid)
                        reason = 'nonpositive'
                        continue
                    except (OSError, KeyError, ValueError, TypeError) as exc:
                        failed.add(pid)
                        loop.planner.issue('price_input', pid, exc)
                        reason = 'input'
                        continue
                for a in 'XY':
                    rec = current[pid, a]
                    axes.append(dict(m=m, axis=a, physical_id=pid, unit_price_RZ=fraction(rec['point']),
                                     kind='DIRECT_COMPILED_RZ' if rec['stage']=='P4' else 'SAME_R_AFFINE_OLS'))
            if reason:
                holds[reason] += 1
            elif wait:
                waiting += 1
            if wait or reason:
                loop.rows[cid] = dict(prices=None, M=len(case['rounds'])-1)
                if reason:
                    loop.rows[cid]['preparation_hold'] = reason
                if cid not in prices:
                    continue
                del prices[cid]
            else:
                record = dict(methods={'PR-DF':dict(axes=axes)})
                if prices.get(cid) == record:
                    continue
                prices[cid] = record
                loop.rows[cid] = dict(prices=True, price_axes=axes, M=len(case['rounds'])-1)
            loop.answers.dirty.add(('PR_DF', cid))
        loop.rebuild |= self.current != current
        self.current = current
        elapsed = time.monotonic()-start
        # Keep the previous owner and its requests on a transient read failure.
        # No price from the failed cell is included in current.
        issues = getattr(loop.planner, 'issues', {})
        for stage, pid in list(issues):
            if stage == 'price_input' and pid not in failed and (
                    pid in missing or pid in invalid or (pid, 'X') in current):
                del issues[stage, pid]
        if failed:
            for pair in self.jobs:
                args = self.needed.get(pair)
                if args and args[1] in failed:
                    needed.setdefault(pair, args)
                    missing.setdefault(args[1], []).append(pair)
        for pair in self.jobs.keys() - needed.keys():
            loop.answers.pending.pop(self.jobs.pop(pair), None)
        promoted = self.priorities(missing)
        if self.needed.keys() != needed.keys() or self.promoted != promoted:
            self.promoted = promoted
            self.first_m = min((len(loop.cases[k]['rounds'])-1 for k in self.active), default=0)
            for pair, key in self.jobs.items():
                if key not in loop.planner.assigned and key in loop.answers.pending:
                    case, _, probe, i = needed[pair]
                    loop.answers.pending[key]['priority'] = self.priority(case, probe, i)
            self.needed = needed
            self.backlog.clear()
            for pair in needed:
                if pair not in self.jobs and not any((stage, *pair) in loop.seen for stage in ('compile', 'audit')):
                    self.enqueue(pair)
        self.needed = needed
        # Accepted failed attempts retain their original retry/STOP state.
        failed_paths = sum(pair in needed and pair not in available
                           for stage, pid, i in loop.seen for pair in [(pid, i)])
        self.status = dict(version=self.data['validation_version'], sha256=self.spec['sha256'],
            configurations=len(self.active), waiting=waiting, preparation_hold=dict(holds),
            nonpositive_cells=len(invalid), missing_paths=len(needed), failed_paths=failed_paths, price_seconds=round(elapsed, 3),
            wave_seconds=round(time.monotonic()-start, 3),
            cells=dict(Counter('direct' if r['stage']=='P4' else 'interval' if r['hi'] is not None else 'point'
                               for (_,a),r in current.items() if a=='X')))
