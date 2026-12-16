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
from .rpe_scaled_shots import TERMINAL_MSE_PRUNED


# One waiting H4 physical path, never a new calibration or a replacement key.
SERIAL_PATH = ('7be3503557b32eb708f6', 0)
PREFETCH_BYTES = 16 * 2**30


def above_leader(screen, row):
    return bool(price_deferral(screen, row))


def price_deferral(screen, row):
    """The first surviving vector minimizes every nonnegative price dot product."""
    cid = row['configuration_id']
    case = screen.cases.get(cid)
    if (not case or screen.leader_key(case) not in screen.leaders or row.get('execution_hold')
            or row.get('technical_recovery_only') or screen.shots.get('adaptive_bounds')
            or screen.shots.get('adaptive_boundaries')):
        return False
    failed = set()
    for a in row.get('allocations', ()):
        if a.get('conflicting_results'):
            return False
        if a.get('status') == TERMINAL_MSE_PRUNED:
            failed.add(tuple(a['vector']))
    # Unreported vectors remain undecided, including old cost cutoffs.
    vector = next((v for v in screen._grid(case['M']) if v not in failed), None)
    return screen.allocation(cid, vector) if vector is not None else None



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
    allfail_paths = frozenset()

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
        self.p4_paths = {}
        self.current = {}
        self.jobs = {}
        self.released = set()
        self.wait_shapes = set()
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
        self.passed_m = {}
        self.slots = {}
        self.deferred = set()
        self.missing = {}
        self.reprice = True
        self.last_leaders = None
        self.unreadable = set()
        self.decision_seconds = 0
        for cid in list(prices):
            if loop.cases[cid]['method'] == 'PR_DF':
                self.active.add(cid)
                del prices[cid]

    def passed_paths(self, missing):
        """Earliest passing consumer, independent of the physical representative."""
        rows = getattr(self.loop.search, 'allocations', {})
        passed = {}
        for cid in self.active:
            # Same feasible grid as scaled_shots.summarize, before it has a cost.
            if not any(a['status'] == PASS and a.get('smallest_grid_k') is not None
                       for a in rows.get(cid, {}).get('allocations', ())):
                continue
            rounds = self.loop.cases[cid]['rounds']
            m = len(rounds) - 1
            for cell in rounds:
                for pair in missing.get(cell['id'], ()):
                    if pair not in passed or m < passed[pair]:
                        passed[pair] = m
        return passed

    def priorities(self, missing):
        # Keep a family's original position even after its cheapest member finishes.
        promoted = {}
        self.rank_family = {}
        rank = 0
        for family, members in self.families.items():
            paths = {cid: {pair for cell in self.loop.cases[cid]['rounds']
                           for pair in missing.get(cell['id'], ())} for cid in members}
            for cid in sorted(members, key=lambda k: (self.costs[k], len(paths[k]), k)):
                self.rank_family[rank] = family
                for pair in paths[cid]:
                    promoted.setdefault(pair, rank)
                rank += 1
        return promoted

    def promote(self, cids):
        """Only the groups containing a newly passing owner's paths change."""
        moves = defaultdict(set)
        for cid in cids:
            rounds = self.loop.cases[cid]['rounds']
            m = len(rounds)-1
            for cell in rounds:
                for pair in self.missing.get(cell['id'], ()):
                    old = self.passed_m.get(pair)
                    if old is not None and old <= m:
                        continue
                    case, _, probe, i = self.needed[pair]
                    slot = self.priority(case,probe,i)
                    self.slots[pair] = [1, m, *(slot if old is None else slot[2:])]
                    self.passed_m[pair] = m
                    group = shape(probe), rnd.circuit_size(probe)[0], pair == SERIAL_PATH
                    if group in self.wait_shapes:
                        self.released.add(pair)
                    if pair not in self.jobs and pair not in self.deferred:
                        moves[(*group,old is not None)].add(pair)
        for group,pairs in moves.items():
            heap = self.backlog[group]
            removed = [p for _,p in heap if p in pairs]
            heap[:] = [entry for entry in heap if entry[1] not in pairs]
            heapq.heapify(heap)
            for pair in removed:
                self.enqueue(pair)
        self.status['passed_paths'] = len(self.passed_m)

    def order_family_slots(self, missing):
        # Retain exactly the v2 slots of each family. Shared paths use the
        # first v2 owner for ordering only. No representative is changed.
        self.slots = {}
        members = defaultdict(list)
        for cid in self.active:
            case = self.loop.cases[cid]
            if 'kappa' in case:
                members[family_key(case)].append(case)
        family_of = {}
        earliest = {}
        for family, group in members.items():
            if len(group) < 2:
                continue
            for case in group:
                family_of[case['id']] = family
                kappa = fraction(case['kappa'])
                for cell in case['rounds']:
                    for pid in dict.fromkeys(p for p,_ in missing.get(cell['id'], ())):
                        key = family, pid
                        if key not in earliest or kappa < earliest[key]:
                            earliest[key] = kappa
        groups = defaultdict(list)
        for pair, (case, _, probe, i) in self.needed.items():
            family = self.rank_family.get(self.promoted.get(pair), family_of.get(case['id']))
            kappa = earliest.get((family, pair[0]))
            if kappa is not None:
                priority = self.priority(case, probe, i)
                groups[priority[0], family].append((priority, kappa, pair))
        for group in groups.values():
            group.sort()
            for (slot, _, _), (prior, _, pair) in zip(group, sorted(group, key=lambda r:r[1])):
                if slot != prior:
                    # Preserve the real size and physical path at the tail,
                    # including for old inbox readers which infer price_units.
                    self.slots[pair] = [*slot, *prior[-6:]]

    def reconsider(self, screen):
        if screen is not None and not self.reprice and self.last_leaders == screen.leaders:
            return
        start = time.monotonic()
        loop = self.loop
        # A shared probe stays live if even one of its physical targets has
        # an undecided owner. Failed reads and absent allocations stay live.
        live, unproven = set(), set()
        failed = getattr(loop, 'all_failed', ())
        for cid in self.active:
            case = loop.cases[cid]
            targets = [x['id'] for x in case['rounds'] if x['id'] in self.missing]
            if not targets:
                continue
            if cid in failed and not any(x['id'] in self.unreadable for x in case['rounds']):
                continue
            unproven.update(targets)
            try:
                if (screen is not None and not any(x['id'] in self.unreadable for x in case['rounds'])
                        and above_leader(screen, loop.search.allocations[cid])):
                    continue
            except (OSError, KeyError, TypeError, ValueError, ArithmeticError):
                pass
            live.update(targets)
        keep = {pair for pid in live for pair in self.missing[pid]}
        held = self.needed.keys() - keep
        # Work is keyed by (physical probe, path), even across distinct target cells.
        self.allfail_paths = held.difference(pair for pid in unproven-live for pair in self.missing[pid])
        if held != self.deferred:
            for pair in self.deferred - held:
                if pair in self.needed and pair not in self.jobs and not any(
                        (stage, *pair) in loop.seen for stage in ('compile','audit')):
                    self.enqueue(pair)
            for group in self.backlog.values():
                if group and any(pair in held for _, pair in group):
                    group[:] = [item for item in group if item[1] not in held]
                    heapq.heapify(group)
            self.deferred = held
        self.bands = Counter(len(case['rounds']) - 1
                             for pair, (case, *_) in self.needed.items()
                             if pair not in held and case.get('id') not in getattr(loop,'reference_ids',()))
        from .rpe_minimal_screen import comparison_group
        self.by_group = dict(Counter(comparison_group(self.needed[pair][0])
                                     for pair in held-self.allfail_paths))
        self.last_leaders = screen.leaders.copy() if screen else None
        self.reprice = screen is None
        self.decision_seconds = time.monotonic()-start

    def priority(self, case, probe, index, size=None):
        pair = probe['id'], index
        if slot := getattr(self, 'slots', {}).get(pair):
            return slot
        size = size or rnd.dispatch_preparation_order('price', probe, (0, 1))
        # Use the front of the existing price band, after signals and Q3.
        rank = self.promoted.get(pair)
        m = len(case['rounds']) - 1
        prefix = [m, 0, rank] if rank is not None else [m]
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
        if case.get('id') in getattr(self.loop,'reference_ids',()):
            return
        priority = self.priority(case, probe, index)
        units = rnd.circuit_size(probe)[0]
        passed = pair in getattr(self, 'passed_m', {})
        heapq.heappush(self.backlog[shape(probe), units, pair == SERIAL_PATH, passed], (priority, pair))

    def fill(self, sized, ahead, nodes, beats):
        gated = bool(getattr(self.loop, 'precision', None))
        try:
            return self._fill(sized, ahead, nodes, beats, gated)
        except (KeyError, ValueError, TypeError, ArithmeticError, OSError) as exc:
            if not gated:
                raise
            self.loop.planner.issue('memory_classification','retry',exc)
            self.status.pop('precision_wait',None)
            return self._fill(sized, ahead, nodes, beats, False)

    def _fill(self, sized, ahead, nodes, beats, gated):
        loop = self.loop
        deferred = getattr(self, 'deferred', set())
        if SERIAL_PATH in self.needed:
            case, _, probe, i = self.needed[SERIAL_PATH]
            self.status['serial_path_priority'] = self.priority(case, probe, i)
        priced = len(deferred) - len(self.allfail_paths)
        self.status.update(terminal_allfail_paths=len(self.allfail_paths),
            terminal_allfail_configurations=len(getattr(loop, 'all_failed', ())),
            price_deferred_by_group=getattr(self,"by_group",{}), price_deferred=priced, price_defer_reason=(
            'remaining dependent configurations have estimated L > U within their method/formula' if priced else None),
            price_defer_seconds=round(getattr(self, 'decision_seconds', 0), 4))
        capacity = sum(n['cpu'] for n in nodes.values())
        limit = max(n['memory'] for n in nodes.values())
        task = sized(dict(kind='PREPARATION:compile'))
        parallel = math.ceil(capacity/task['cpu'])
        window = parallel + math.ceil(capacity*ahead/(task['seconds']*task['cpu']))
        pending = loop.answers.pending
        count = held = 0
        blocked = blocked_fit = 0
        wait_shapes = set()
        gate_start = time.monotonic()
        def postpone(item, passed, number):
            nonlocal blocked, blocked_fit
            if not gated or passed or item['memory'] <= PREFETCH_BYTES:
                return False
            blocked += number
            if item['memory'] <= limit:
                blocked_fit += number
            return True
        running = {k for b in beats.values() if b for k in b.get('running', ())}
        waiting = getattr(self, 'bands', Counter()).copy()
        for pair, key in list(self.jobs.items()):
            if pair in self.needed and self.needed[pair][0].get('id') in getattr(loop,'reference_ids',()):
                if key not in running:
                    pending.pop(key,None)
                continue
            if key in running and pair in self.needed and pair not in deferred:
                waiting[len(self.needed[pair][0]['rounds']) - 1] -= 1
            if key in loop.planner.assigned and key not in loop.answers.rows:
                node, job = loop.planner.assigned[key]
                if pair in self.needed and (job.get('samer_adapter') or pair in self.allfail_paths or
                        key in (beats.get(node) or {}).get('running', ())):
                    pending.setdefault(key, job.copy())
            if key in pending and pending[key].get('leader_price'):
                continue
            if key in pending and pair in self.needed:
                # Restore just the resource hints on older, immutable packets.
                item = pending[key]
                if item.get('samer_adapter') and 'compile_shape' not in item:
                    probe = self.needed[pair][2]
                    item['compile_shape'] = shape(probe)
                    item['price_units'] = rnd.circuit_size(probe)[0]
                if key not in running and (item.get('samer_adapter') or pair in self.allfail_paths
                                           or item.get('price_deferred')):
                    if item.get('samer_adapter'):
                        case, _, probe, i = self.needed[pair]
                        item['priority'] = self.priority(case, probe, i)
                    if pair in deferred and not (pair in self.allfail_paths and key in loop.planner.assigned):
                        item['price_deferred'] = True
                        continue
                    item.pop('price_deferred', None)
                    if gated and pair not in deferred and postpone(sized(item), pair in self.passed_m, 1):
                        item['price_deferred'] = True
                        if 'compile_shape' in item:
                            wait_shapes.add((tuple(item['compile_shape']), item['price_units'], pair == SERIAL_PATH))
                        continue
                if key not in running and sized(item)['memory'] > limit:
                    held += 1
                elif key not in loop.planner.assigned:
                    count += 1
            elif pair in self.needed and key not in loop.answers.rows:
                del self.jobs[pair]
                if pair not in deferred:
                    self.enqueue(pair)

        self.status['waiting_by_m'] = dict(+waiting)
        # One heap head per distinct shape and size, not one scan per free slot.
        self.minimum = task['memory']
        self.heads = []
        self.retry = []
        for (family, units, serial_path, passed), group in self.backlog.items():
            if not group:
                continue
            item = sized(dict(kind='PREPARATION:compile', compile_shape=family, price_units=units,
                              serial_probe=serial_path))
            if postpone(item, passed, len(group)):
                wait_shapes.add((family, units, serial_path))
            elif item['memory'] > limit:
                held += len(group)
            else:
                self.heads.append((group[0], item['cpu'], item['memory'], group))
        heapq.heapify(self.heads)
        if gated:
            self.wait_shapes = wait_shapes
            self.status.update(precision_wait=blocked, precision_wait_fit=blocked_fit,
                               precision_released=len(self.released),
                               fill_prepare_seconds=round(time.monotonic()-gate_start,6))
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
        if pair in self.jobs and self.jobs[pair] in self.loop.answers.pending:
            return self.jobs[pair]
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
            (_, pair), cpu, memory, _ = self.heads[0]
            if pair == SERIAL_PATH or not any(cpu <= c and memory <= m for c,m in free.values()):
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

    def offer(self, case, target, probe, index, *, leader=None):
        loop = self.loop
        packet = dict(loop.plan, matched_pr_price=True, adaptive_price_calibration=True,
                      samer_calibration=target, adaptive_case_definitions=[] if case['id'] in self.seed else [case])
        adapter = self.spec['adapter']
        root = Path(__file__).resolve().parents[2]
        if leader:
            packet.pop('samer_calibration')
            packet['leader_direct'] = True
            if case['method'] != 'PR_DF':
                packet.pop('matched_pr_price')
                packet.pop('adaptive_case_definitions')
            adapter = leader
        elif getattr(loop, 'leader_prices', None):
            root = Path(adapter['preparation_adapter_root'])
        from types import SimpleNamespace
        executor = SimpleNamespace(artifact_cache=loop.artifact_cache, distributed=dict(
            stage_adapter_roots=dict(compile=root)))
        task = rnd.batch_definition(executor, packet, [('compile', probe, index)], loop.settings, loop.budgets)
        req = task['request']
        size = rnd.dispatch_preparation_order('price', probe, (0, 1))
        priority = self.priority(case, probe, index, size)
        loop.dependencies = ()
        key = loop.submit_preparation(req)
        item = loop.answers.pending.get(key)
        if item is not None:
            item.update(priority=priority, samer_adapter=adapter, compile_shape=shape(probe))
            if leader:
                item.update(priority=[0, -1, *size, probe['id'], index], leader_price=[probe['id'],index])
            if (probe['id'], index) == SERIAL_PATH:
                item['serial_probe'] = True  # sizing only, after ordinary selection
            item['price_units'] = size[2] if size[0] == 2 else size[1]
            if size[0] == 2:
                item['seconds'] = max(60, 15 + size[2]*loop.planner.ops.get('price_seconds_per_unit', .05))
        return key

    def update(self, candidates):
        start = time.monotonic()
        loop = self.loop
        previous_count = len(self.active)
        self.active.update(candidates)
        prices = loop.state['prices']
        # Independent P4 wins over any calibration or earlier price registration.
        direct = {(r['physical_id'], r['axis']): r for r in loop.state['direct'] if r['stage'] == 'P4'}
        self.p4_paths = {(pid, i): e['path'] for (pid, axis), rec in direct.items()
                         if axis == 'X' and rec['basis']['paths'] >= 8
                         for i,e in enumerate(rec.get('evidence', ()))}
        available = loop.paid | self.p4_paths.keys()
        current, missing, invalid, failed = {}, {}, set(), set()
        outside = Counter()
        self.outside_r = defaultdict(set)
        self.outside_ld = defaultdict(set)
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
                            # Each physical cell is quoted once, even across shared rounds.
                            rec = records[pid, 'X']
                            if rec['basis'].get('outside_r'):
                                self.outside_r['PR_DF/' + cell['formula']].add(pid)
                            elif rec['basis'].get('outside_ld'):
                                self.outside_ld['PR_DF/' + cell['formula']].add(pid)
                            if rec['basis'].get('outside_validation'):
                                outside['PR_DF/' + cell['formula']] += 1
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
        changed = self.current != current
        if changed and getattr(loop,'closing',None):
            # Also refresh partially quoted configurations with no aggregate price yet.
            touched = {pid for pid,axis in self.current.keys()|current.keys()
                       if self.current.get((pid,axis))!=current.get((pid,axis))}
            for cid in self.active:
                if any(c['id'] in touched for c in loop.cases[cid]['rounds']):
                    loop.closing.dirty.add(cid)
        loop.rebuild |= changed
        self.reprice |= changed or len(self.active) != previous_count or self.unreadable != (failed | invalid)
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
        self.deferred.intersection_update(needed.keys())
        self.allfail_paths = self.allfail_paths.intersection(self.deferred)
        self.unreadable = failed | invalid
        self.missing = missing
        promoted = self.priorities(missing)
        begin_pass = time.monotonic()
        passed_m = self.passed_paths(missing)
        pass_seconds = time.monotonic() - begin_pass
        if (self.needed.keys() != needed.keys() or self.promoted != promoted
                or len(self.active) != previous_count or self.passed_m != passed_m):
            self.reprice = True
            self.promoted = promoted
            self.needed = needed
            self.order_family_slots(missing)
            # H4 signal/Q3 heads use 0, ordinary calibration starts at M=8.
            # Preserve the full previous order (including the size suffix).
            begin_pass = time.monotonic()
            if getattr(loop, 'precision', None):
                for pair in passed_m.keys() - self.passed_m.keys():
                    probe = needed[pair][2]
                    if (shape(probe), rnd.circuit_size(probe)[0], pair == SERIAL_PATH) in self.wait_shapes:
                        self.released.add(pair)
            self.passed_m = passed_m
            for pair, m in passed_m.items():
                case, _, probe, i = needed[pair]
                self.slots[pair] = [1, m, *self.priority(case, probe, i)]
            pass_seconds += time.monotonic() - begin_pass
            for pair, key in self.jobs.items():
                if key not in loop.planner.assigned and key in loop.answers.pending:
                    case, _, probe, i = needed[pair]
                    loop.answers.pending[key]['priority'] = self.priority(case, probe, i)
            self.backlog.clear()
            for pair in needed:
                if (pair not in self.deferred and pair not in self.jobs and
                        not any((stage, *pair) in loop.seen for stage in ('compile', 'audit'))):
                    self.enqueue(pair)
        self.needed = needed
        # Accepted failed attempts retain their original retry/STOP state.
        failed_paths = sum(pair in needed and pair not in available
                           for stage, pid, i in loop.seen for pair in [(pid, i)])
        self.status = dict(version=self.data['validation_version'], sha256=self.spec['sha256'],
            passed_paths=len(passed_m), passed_order_seconds=round(pass_seconds, 6),
            configurations=len(self.active), waiting=waiting, preparation_hold=dict(holds),
            nonpositive_cells=len(invalid), missing_paths=len(needed), failed_paths=failed_paths, price_seconds=round(elapsed, 3),
            wave_seconds=round(time.monotonic()-start, 3),
            outside_validation_by_group=dict(outside),
            cells=dict(Counter('direct' if r['stage']=='P4' else 'interval' if r['hi'] is not None else 'point'
                               for (_,a),r in current.items() if a=='X')))
