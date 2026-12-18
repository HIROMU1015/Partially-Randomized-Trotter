"""Transient H6/H8 price frontier. Never register a fitted point as a bound."""
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path
import json
import math
import time

from .rpe_hchain_adaptive_price import samer_designs
from .rpe_hchain_mapper import family_key
from .rpe_hchain_determination import FAIL
from .rpe_hchain_matched_price import prediction_weights
from .rpe_hchain_price_wave import PASS, shot_weights
from .rpe_minimal_det_width import Widths
from .rpe_minimal_pr_width import PRWidths, PATHS, EXTENDED
from .rpe_minimal_memory import CompileMemory, shape
from .rpe_minimal_samer import PREFETCH_BYTES, PricePaths
from .rpe_minimal_screen import comparison_group
from .rpe_minimal_wave import TerminalAllFail
from .rpe_phase2_set_closing import outside_window
from .rpe_price_policy import direct_interval, fraction


# (size, peak GiB, wall seconds/unit) from H6 jobs6.csv and the H8
# ee/e9 compile runs. Bootstrap only until this exact shape has measurements.
H6_SEED = {
    'FULL': ((140,2.54,.933), (580,8.96,1.911), (80,6.63,8.277)),
    'B0I': ((76,1.97,.86), (133,3.78,1.872), (589,26.19,6.204)),
    'PR': ((68,1.73,.705), (92,3.27,1.588), (184248,267.33,.146)),
}


def fit(q, means):
    design = [[Fraction(1), Fraction(x)] for x in (1, 2, 4)]
    weights = prediction_weights(design, [Fraction(1), Fraction(q)])
    points = {a:sum(w*m[a] for w,m in zip(weights, means, strict=True)) for a in 'XY'}
    if min(points.values()) <= 0:
        raise ValueError('Nonpositive same-R prediction')
    return points


def target_key(case, cell):
    return (cell['system'], case['formula'], case['prefix'], cell['K'],
            cell['R_outer'], Fraction(**cell['actual_step']))


def path_name(pair):
    return 'prices/%s-%d.json' % pair


def price_id(spec):
    outputs = spec.get('outputs')
    if outputs and outputs[0].startswith('prices/'):
        return outputs[0][7:].rsplit('-', 1)[0]


class CompileBands:
    """Use only the measured size bands selected for this RUN, with no rolling window."""
    def __init__(self, enabled):
        self.enabled = {role: set(bounds) for role, bounds in enabled.items()}
        self.history = {}
        self.large_peaks = {}

    def band(self, task):
        role = 'direct' if task.get('leader_price') else 'sameR' if task.get('compile_shape') else 'base'
        units = task['price_units']
        low = 1 << (units.bit_length()-1)
        if low in self.enabled.get(role, ()):
            return role, low

    def observe(self, row, family=None):
        # The old bands pool methods. Keep large price measurements separate
        # by method and formula, using the same power-of-two unit boundaries.
        if family:
            units = row['price_units']
            for size in (units, -units.bit_length()):
                key = (*family[:2], size)
                count, peak = self.large_peaks.get(key, (0, 0))
                self.large_peaks[key] = (count + (row.get('outcome_status') == 'PREPARATION_COMPLETE'),
                                         max(peak, row['peak_tree_bytes']))
        key = self.band(row)
        if not key:
            return
        count, sizes, peak = self.history.setdefault(key, (0, set(), 0))
        if row.get('outcome_status') == 'PREPARATION_COMPLETE':
            sizes.add(row['price_units'])
            count += 1
        self.history[key] = count, sizes, max(peak, row['peak_tree_bytes'])

    def measured(self, family, units, physical, margin, memory):
        # Exact sizes take precedence when there are ten completed samples.
        for size in (units, -units.bit_length()):
            count, peak = self.large_peaks.get((*family[:2], size), (0, 0))
            if count >= 10:
                return min(memory, math.ceil(max(peak, physical)*max(margin, 1.25)))
        return memory

    def reservation(self, task, physical, margin):
        old = task['memory']
        band = self.history.get(self.band(task))
        if not band or band[0] < 20 or task['price_units'] not in band[1]:
            return old
        high = max(band[2], physical)
        return min(old, max(math.ceil(4.08*2**30), math.ceil(high*max(1.25,margin))))


class StageOne(PricePaths):
    b0i = ()
    cut_ids = frozenset()

    def reference(self, case):
        return ((case['method']=='PR_DF' and case['prefix']==0)
                or (case['method']=='TRUNCATED_PF' and case['prefix'] in self.b0i))

    def cut_task(self, task):
        from .rpe_minimal_monitor import output_id
        req = task['request']
        source = task.get('diagnostic')
        if not source and task.get('precision_adapter'):
            source = task['dependencies'][0]
        cid = (self.loop.answers.rows.get(source,{}).get('configuration_id')
               if source else req.get('configuration_id'))
        if cid:
            return cid in self.cut_ids
        # Physical B0I circuit IDs fix the prefix. Keep the whole batch if
        # even one output has a retained (or still unknown) consumer.
        outputs = req.get('preparation',{}).get('outputs',())
        for name in outputs:
            pid = output_id(name)
            owners = self.consumers.get(pid)
            if owners and not self.cut_ids.issuperset(owners):
                return False
            family = self.memory.cells.get(pid) or task.get('compile_shape')
            if family:
                if family[0]!='B0I' or family[2] not in self.b0i:
                    return False
            elif not owners:
                return False
        return bool(outputs)

    def excluded_task(self, task):
        # Use the same physical owners as monitor.json, including old-model
        # probes and V2 jobs whose source is an accepted Q3.
        from .rpe_minimal_monitor import work
        monitor = getattr(self.loop.planner,'monitor',None)
        if monitor:
            _,groups = monitor.describe(task['key'],task)
        else:
            _,groups = work(self.loop,task)
        # The H8 compile queue has tens of thousands of PR rows. Use
        # the monitor's cached owners before decoding physical outputs.
        if self.b0i and (not groups or any(g.startswith('TRUNCATED_PF/') for g in groups)):
            if self.cut_task(task):
                return True
        return bool(groups) and all(g.startswith('RTE/') for g in groups)

    bands = None

    def __init__(self, loop, adapter):
        self.loop, self.spec = loop, dict(adapter=adapter)
        from .rpe_phase2_b0i import excluded_prefixes
        self.b0i = excluded_prefixes(loop.planner.run,
                    loop.state['problem'].get('accuracy',{}).get('epsilon_E_decimal'))
        if self.b0i:
            self.cut_ids = {cid for cid,c in loop.cases.items()
                            if c['method']=='TRUNCATED_PF' and c['prefix'] in self.b0i}
            loop.excluded.update((cid,dict(configuration_id=cid,minimum_status='B0I_OFFSET_OVER_10E'))
                                 for cid in self.cut_ids)
        self.seed = set(loop.state['adaptive']['seed_ids'])
        self.p4_paths, self.samples = {}, {}
        self.grid = TerminalAllFail(loop)
        self.peaks = {}
        self.memory = CompileMemory((), seed_h4=False)
        self.mapped = set()
        self.consumers = defaultdict(set)
        self.monitor_dirty, self.monitor_bounds = set(), set()
        self.floor_excluded = set()
        self.withdrawn = Counter()
        self.compile_templates = {}
        self.physical_peaks = {}
        self.predictions = {}
        bands = (loop.planner.run.get('precision') or {}).get('reservation_bands')
        self.bands = CompileBands(bands) if bands else None
        self.first_dispatch = True
        self.shots = self.grid.policy
        self.allowed_methods = ('FULL_PF', 'TRUNCATED_PF')
        self.exact = {}
        self.widths = Widths()
        self.pr_widths = PRWidths(loop.planner.run.get('molecule'))
        self.ranking = {}
        self.updated = set()
        self.cohorts = defaultdict(set)
        for cid,c in loop.cases.items():
            self.cohorts[comparison_group(c)].add(cid)
        self.passed, self.pass_cells = set(), set()
        self.ordinary, self.paths, self.wanted = {}, {}, {}
        self.costs, self.intervals, self.upper, self.closure = {}, {}, {}, {}
        self.probes, self.previous = {}, {}
        self.changes = Counter()
        self.status = {}
        self.stopped = 0
        self.retiring = set()
        self.waiting = set()
        self.returned = 0
        self.pass_consumers = set()
        self.shared = set()
        self.classified = False
        self.retry = True
        self.started = False

    def map_prices(self, changed):
        # Old index rows have a physical id but no family. Resolve each
        # configuration once, through the same fixed mapper as the requests.
        from .rpe_hchain_adaptive_price import designs, matched_designs
        loop = self.loop
        ids = {cid for kind,cid in changed if not kind.startswith('PREPARATION:')}
        if not self.started:
            ids.update(loop.search.allocations)
        ids.difference_update(self.mapped)
        ids.intersection_update(loop.cases.keys())
        if not ids:
            return
        cases = [loop.cases[cid] for cid in ids]
        cells = self.memory.cells
        families = {}
        for case in cases:
            for cell in case['rounds']:
                family = shape(cell)
                cells[cell['id']] = families.setdefault(family, family)
        matches = matched_designs(cases, loop.worker, all_formulas=True)
        if loop.planner.run.get('held_compile'):
            # A failed sibling can remove a whole matched-R design from the
            # ready frontier. Retain its actual consumers for a manual hold.
            watched = {price_id(t['request']['preparation']) for _,t in loop.planner.assigned.values()
                       if t['kind'] == 'PREPARATION:compile'}
            watched.update(x['output'][7:].rsplit('-',1)[0] for x in loop.planner.run['held_compile'].values())
            probes = {key: d['anchors'][-1]['id'] for key,d in matches.items()
                      if d['anchors'][-1]['id'] in watched}
            if probes:
                for case in cases:
                    for cell in case['rounds']:
                        if cell['method'] == 'PR':
                            pid = probes.get((loop.worker.group_key(cell), cell['R_outer']))
                            if pid:
                                self.consumers[pid].add(case['id'])
        for group in (designs(cases, loop.worker), matches.values()):
            for d in group:
                for cell in d['anchors'] + d['adaptive_holdouts']:
                    family = shape(cell)
                    cells[cell['id']] = families.setdefault(family, family)
        self.mapped.update(ids)

    def observe(self, rows):
        for row in rows:
            units, peak = row.get('price_units'), row.get('peak_tree_bytes')
            if not (units and peak) or row.get('serial_axes'):
                continue
            self.predictions.clear()
            pid = price_id(row)
            if pid:
                self.physical_peaks[pid] = max(peak, self.physical_peaks.get(pid, 0))
            family = tuple(row.get('compile_shape') or ()) or self.memory.cells.get(pid)
            if self.bands and row.get('kind') == 'PREPARATION:compile':
                self.bands.observe(row, family if pid else None)
            if row.get('compile_shape'):
                size, high = self.peaks.get(family, (0,0))
                self.peaks[family] = max(size,units), max(high,peak)
            # A killed tree is a lower bound, never a completed calibration.
            if row.get('outcome_status') != 'PREPARATION_FAILED':
                self.memory.observe(None, units, peak)
                if family:
                    self.memory.observe(family, units, peak)

    def reserve_tree(self, task, margin):
        pid = price_id(task['request']['preparation'])
        family = tuple(task.get('compile_shape') or ()) or self.memory.cells.get(pid)
        units = task['price_units']
        key = family, units
        if key not in self.predictions:
            # Unseen families borrow the pooled size curve of this RUN only.
            self.predictions[key] = (self.memory.predict(family, units)
                                     or self.memory.predict(None, units) or 0)
        peak = max(self.predictions[key], self.physical_peaks.get(pid, 0))
        # Both axes still run in parallel. Do not apply H4's serial discount.
        task['memory'] = max(task['memory'], math.ceil(4.08*2**30),
                             math.ceil(peak*max(margin, 1.25)))

    def large_reservation(self, task, margin):
        memory = task['memory']
        if (not 16*2**30 < memory <= 340*2**30 or not self.bands
                or task['kind'] != 'PREPARATION:compile' or not task.get('price_units')
                or task.get('serial_axes') or task.get('price_deferred')
                or task['key'] in self.loop.planner.retry_memory
                or task['key'] in self.loop.planner.run.get('held_compile', {})):
            return memory
        pid = price_id(task['request']['preparation'])
        family = task.get('compile_shape') or self.memory.cells.get(pid)
        if not pid or not family:
            return memory
        return self.bands.measured(family, task['price_units'], self.physical_peaks.get(pid, 0),
                                   margin, memory)

    def refine(self, task, margin):
        if task['kind'] != 'PREPARATION:compile' or not task.get('price_units'):
            return
        planner = self.loop.planner
        key = task['key']
        if (key in planner.retry_memory or key in planner.run.get('held_compile', {})
                or task.get('contender') or task.get('serial_axes')):
            return
        pid = price_id(task['request']['preparation'])
        if pid:
            reduced = self.bands.reservation(task, self.physical_peaks.get(pid, 0), margin)
            if reduced < task['memory']:
                task.update(memory=reduced, banded=True)

    def reserve(self, task):
        shape = tuple(task['compile_shape'])
        kind,formula,prefix = shape
        units = task['price_units']
        if self.loop.planner.run['molecule'] == 'H6':
            size,gb,rate = H6_SEED[kind][('2nd','4th','4th(m5_best)').index(formula)]
            if kind == 'PR' and formula == '4th(m5_best)' and prefix:
                # The largest pure-RTE observations have very different costs.
                size,gb,rate = 589,26.19,4.83
        else:
            size,gb,rate = 300,11.69,14.67
        n, peak = self.peaks.get(shape,(size,gb*2**30))
        margin = self.loop.planner.ops.get('margin',1.25)
        task['memory'] = max(task['memory'], math.ceil(peak*max(1,units/n)*margin))
        task['seconds'] = max(task['seconds'], math.ceil(units*rate))
        task['serial_axes'] = False

    def prepare(self, ids):
        # Count only unissued leaves actually withdrawn from a previous
        # frontier. Already absent work at startup saves no additional CPU.
        loop = self.loop
        previous = (getattr(loop,'eligible',None) or set()) & loop.all_failed
        self.retiring.clear()
        if previous:
            retired = {c['id'] for cid in previous for c in loop.cases[cid]['rounds']}
            from .rpe_hchain_adaptive_price import designs
            for design in designs([loop.cases[cid] for cid in previous],loop.worker):
                retired.update(c['id'] for c in design['anchors'] + design['adaptive_holdouts'])
            self.retiring = {name for name,key in self.ordinary.items()
                             if name.endswith('.json') and name[7:].rsplit('-',1)[0] in retired
                             and key not in loop.planner.assigned and key not in loop.answers.rows}
        self.ordinary.clear()
        self.compile_templates.clear()
        self.unresolved = set()
        self.pass_cells = {r['id'] for cid in ids & self.passed for r in self.loop.cases[cid]['rounds']}

        if loop.planner.run.get('h68_hold'):
            self.classified = False
            try:
                self.shared_prices()
                self.classified = self.started
                loop.planner.issues.pop(('price_consumers','retry'), None)
            except Exception as exc:
                loop.planner.issue('price_consumers','retry',exc)

    def shared_prices(self):
        # Older matched-R audits may be shared with a configuration whose
        # ordinary price is already registered and absent from this wave.
        from .rpe_hchain_adaptive_price import designs, matched_designs
        if self.pass_consumers - self.passed:
            self.pass_consumers.clear()
            self.shared.clear()
        added = self.passed - self.pass_consumers
        if added:
            cases = [self.loop.cases[cid] for cid in added]
            cells = {x['id'] for case in cases for x in case['rounds']}
            for group in (designs(cases, self.loop.worker),
                          matched_designs(cases, self.loop.worker, all_formulas=True).values()):
                for d in group:
                    cells.update(x['id'] for x in d['anchors'] + d['adaptive_holdouts'])
            self.shared.update(cells)
            self.pass_consumers.update(added)
        self.pass_cells.update(self.shared)

    def defer(self, tasks, assigned):
        # Work on the dispatch snapshot only. Pending keys and their
        # dependencies remain intact, including all old-model requests.
        if self.first_dispatch:
            # The one-time mapper creates many short-lived probe dictionaries.
            # Finish their full collection at startup, outside subsequent waves.
            import gc
            self.first_dispatch = False
            gc.collect()
        if not self.classified:
            self.status['hold'] = dict(available=False, returned=self.returned)
            return
        waiting = set()
        large = small = 0.
        released = 0
        count = 0
        for key, task in tasks.items():
            if key in assigned or task['kind'] not in ('PREPARATION:compile','PREPARATION:audit'):
                continue
            if task['priority'][0] < 0:
                released += key in self.waiting
                continue
            if key not in self.unresolved:
                continue
            cost = task['seconds'] * task['cpu']
            if task['memory'] > PREFETCH_BYTES:
                waiting.add(key)
                large += cost
            else:
                count += 1
                small += cost
        self.returned += released
        self.waiting = waiting
        self.status['hold'] = dict(available=True, waiting=len(waiting), cpu_hours=large/3600,
                                   returned=self.returned, small=count, small_cpu_hours=small/3600)
        for key in waiting:
            del tasks[key]

    def manual_prices(self, tasks):
        # A manual stop is not a scientific failure or an automatic retry.
        # Report the actual admission estimate even for inherited running work.
        planner = self.loop.planner
        held = planner.run.get('held_compile', {})
        if not held:
            return
        live, waiting = {}, {}
        for key, (_, task) in planner.assigned.items():
            if (task['kind'] != 'PREPARATION:compile' or task.get('samer_adapter')
                    or task.get('leader_price') or task.get('compile_shape')):
                continue
            fresh = tasks.get(key)
            if not (self.classified and fresh and fresh['priority'][0] >= 0
                    and fresh['memory'] > PREFETCH_BYTES):
                continue
            spec = task['request']['preparation']
            pid = price_id(spec)
            users = self.consumers.get(pid, set()) - self.loop.all_failed
            if (pid and (key in self.unresolved or users) and not users.intersection(self.passed)
                    and pid not in self.pass_cells and not any(p == pid for p, i in self.wanted)):
                live[key] = dict(output=spec['outputs'][0], number=task['number'],
                                 units=fresh['price_units'], memory=fresh['memory'],
                                 source=spec['source']['commit'])
        blocked = set()
        for key, record in held.items():
            name = record['output']
            pid = name[7:].rsplit('-',1)[0]
            row = self.loop.answers.rows.get(key, {})
            if row.get('outcome_status') == 'PREPARATION_COMPLETE':
                continue
            item = dict(request=dict(preparation=dict(outputs=[name])),
                        price_units=record['units'], memory=record['memory'])
            self.reserve_tree(item, planner.ops.get('margin', 1.25))
            passed = self.classified and (pid in self.pass_cells or
                                          bool(self.passed.intersection(self.consumers.get(pid, ()))))
            waiting[key] = dict(output=name, memory=item['memory'], passed=passed,
                                assigned=key in planner.assigned)
            # Release needs both an explicit selection and a current consumer.
            blocked.add(name)
            task = tasks.get(key)
            if task:
                spec = task['request']['preparation']
                if (record.get('release') and passed and name in spec['outputs']
                        and spec['source']['commit'] == record['source']):
                    task['memory'] = max(task['memory'], item['memory'])
                else:
                    del tasks[key]
        for key in list(tasks):
            task = tasks[key]
            if (key not in held and task['kind'] == 'PREPARATION:compile'
                    and task['request']['preparation']['outputs'][0] in blocked):
                del tasks[key]
        self.status.update(oversized_old=live, manual_hold=waiting)

    def rank(self, key, item):
        if self.loop.planner.run.get('monitor_version') and item['kind']=='PREPARATION:compile':
            self.compile_templates[key] = item
        for name in item['request']['preparation']['outputs']:
            self.ordinary[name] = key
            if name[7:].rsplit('-', 1)[0] in self.pass_cells and item['priority'][0] >= 0:
                item['priority'].insert(0, -1)
        if item['priority'][0] >= 0:
            self.unresolved.add(key)

    def classify(self, touched):
        loop = self.loop
        for cid in touched:
            row = loop.search.allocations.get(cid, {})
            self.passed.discard(cid)
            self.grid.failed.discard(cid)
            if row.get('minimum_status') == 'NO_GRID_POINT_MEETS_LIMIT':
                if self.grid.covered(cid, row, known_only=True):
                    self.grid.failed.add(cid)
            elif any(a['status'] == PASS for a in row.get('allocations', ())):
                self.passed.add(cid)
        loop.all_failed = self.grid.failed

    def direct(self, cell, intervals):
        pid = cell['id']
        if (pid, 'X') in self.intervals:
            for a in 'XY':
                intervals[pid,a] = self.intervals[pid,a]
        elif all((pid,i) in self.loop.paid for i in range(8)):
            samples = [self.sample(pid,i) for i in range(8)]
            for a in 'XY':
                point, (lo, hi), _ = direct_interval([v[a] for v in samples])
                intervals[pid,a] = dict(stage='P4', state='ADMITTED', basis=dict(paths=8),
                                        point=point, lo=lo, hi=hi)
        else:
            return None
        return {a:intervals[pid,a]['point'] for a in 'XY'}

    def require(self, wanted, case, target, probe, n, level):
        missing = False
        for i in range(n):
            pair = probe['id'], i
            if pair in self.loop.paid:
                continue
            missing = True
            if pair not in wanted or level < wanted[pair][0]:
                wanted[pair] = level, case, target, probe
        return missing

    def calibrate(self, cases, wanted, intervals):
        groups = defaultdict(dict)
        for case, best in cases:
            for cell, x, y in zip(case['rounds'], best['N_X'], best['N_Y'], strict=True):
                if x or y:
                    groups[target_key(case,cell)][cell['id']] = case, cell
        # First enumerate missing leaves. Do not open inherited receipts until
        # a complete comparison is possible, including both neighbouring spans.
        complete, pending, campaigns = [], False, []
        for key, targets in groups.items():
            missing = []
            for pid, (case, cell) in targets.items():
                if all((pid,i) in self.loop.paid for i in range(8)):
                    complete.append(cell)
                else:
                    missing.append((case,cell))
            if not missing:
                continue
            if max(c['q'] for _,c in targets.values()) <= 4:
                for case,cell in missing:
                    pending |= self.require(wanted, case, None, cell, 8, -2)
                continue
            case, cell = missing[0]
            pid = cell['id']
            if key not in self.probes:
                self.probes[key] = samer_designs([case], pid, self.loop.worker)[0]['anchors']
            anchors = self.probes[key]
            work = [(p,n) for p,n in zip(anchors, PATHS, strict=True)]
            for p,n in work:
                pending |= self.require(wanted, case, pid, p, n, -2)
            campaigns.append((work, missing))
        if pending:
            return {}
        points = {c['id']:self.direct(c,intervals) for c in complete}
        for work,missing in campaigns:
            means = [{a:sum(fraction(self.sample(p['id'],i)[a]) for i in range(n))/n
                      for a in 'XY'} for p,n in work]
            for _,target in missing:
                points[target['id']] = fit(target['q'], means)
                if self.pr_widths.width(target):
                    self.pr_widths.quotes[target['id']] = points[target['id']]
        return points

    def extend_calibration(self, formula, wanted):
        # The snapshot fixes the cases and cells once. A shared physical probe
        # has one owner, but other configurations retain the standard fit.
        w = self.pr_widths
        spec = w.expansion[formula]
        for cid, targets in spec['cases']:
            case = self.loop.cases[cid]
            if case['method'] != 'PR_DF' or case['formula'] != formula:
                raise ValueError('PR calibration case mismatch')
            for cell in case['rounds']:
                pid = cell['id']
                if (pid not in targets or (cid, pid) in w.extended or not w.width(cell)
                        or all((pid, i) in self.loop.paid for i in range(8))):
                    continue
                key = target_key(case, cell)
                if key not in self.probes:
                    self.probes[key] = samer_designs([case], pid, self.loop.worker)[0]['anchors']
                anchors = self.probes[key]
                if [p['id'] for p in anchors] != targets[pid]:
                    raise ValueError('PR calibration probe mismatch')
                work = list(zip(anchors, EXTENDED, strict=True))
                # Retain completed fits. Only buy more paths for unresolved comparisons.
                demand = getattr(self.loop.closing, 'expand', None)
                if demand is not None and cid not in demand.get(formula, ()):
                    if any((p['id'],i) not in self.loop.paid for p,n in work for i in range(n)):
                        continue
                missing = False
                for probe, n in work:
                    missing |= self.require(wanted, case, pid, probe, n, -2)
                if missing:
                    continue
                means = [{a:sum(fraction(self.sample(p['id'], i)[a]) for i in range(n))/n
                          for a in 'XY'} for p, n in work]
                w.extended[cid, pid] = fit(cell['q'], means)
                group = comparison_group(case)
                self.monitor_dirty.add(cid)
                self.updated.add(group)
                self.loop.closing.dirty.add(cid)
                self.loop.closing.signatures.pop(group, None)
                self.monitor_bounds.add(group)
                self.loop.rebuild = True

    def prediction(self, case, cell, wanted=None):
        """Use the same fitted point for both endpoints and the P4 comparison."""
        pid = cell['id']
        w = self.pr_widths
        if pid in w.quotes:
            return w.quotes[pid]
        key = target_key(case,cell)
        if key not in self.probes:
            self.probes[key] = samer_designs([case],pid,self.loop.worker)[0]['anchors']
        work = list(zip(self.probes[key],PATHS,strict=True))
        pending = False
        for probe,n in work:
            if wanted is not None:
                pending |= self.require(wanted,case,pid,probe,n,-2)
            if not all((probe['id'],i) in self.loop.paid for i in range(n)):
                pending = True
                w.dependents[probe['id']].add(pid)
        if not pending:
            means = [{a:sum(fraction(self.sample(p['id'],i)[a]) for i in range(n))/n
                      for a in 'XY'} for p,n in work]
            w.quotes[pid] = fit(cell['q'],means)
            return w.quotes[pid]

    def pr_upper(self, case, best, wanted, intervals):
        w = self.pr_widths
        need, covered, upper = set(), set(), {}
        for cell in case['rounds']:
            pid = cell['id']
            if self.direct(cell,intervals):
                for a in 'XY':
                    upper[pid,a] = intervals[pid,a]['hi']
                continue
            need.add(pid)
            delta = w.width(cell, case['id'])
            if not delta:
                self.require(wanted,case,None,cell,8,-3)
                continue
            covered.add(pid)
            point = w.extended.get((case['id'], pid)) or self.prediction(case,cell,wanted)
            if point:
                for a in 'XY':
                    upper[pid,a] = point[a]*(1+delta)
        w.provisional[case['id']] = covered
        weights = [(k,n) for k,n in shot_weights(case,best) if n]
        if need == covered and all(k in upper for k,n in weights):
            return sum(n*upper[k] for k,n in weights),need
        return None,need

    def closure_statuses(self, case):
        entries = self.loop.state.get('entries', {}).get(case['id'], {}).get('signal_closure', {})
        for i,cell in enumerate(case['rounds']):
            pid = cell['id']
            status = entries.get(str(i), {}).get('status') or self.closure.get(pid)
            if not status:
                name = 'signals/'+pid+'.json'
                row = getattr(self.loop,'outputs',{}).get(name)
                if row:
                    from rpe_hchain_q3 import verify_signal_input
                    plan = self.loop.plan
                    raw = json.loads((Path(row['directory'])/'artifacts'/name).read_bytes())
                    _, record = verify_signal_input(raw, cell, plan['owner'], plan.get('provider_contract'), case['method'])
                    status = self.closure[pid] = record['status']
            yield status or 'UNMEASURED'

    def strict(self, case):
        return all(s == 'WITHIN_STRICT_TOLERANCE' for s in self.closure_statuses(case))

    def closure_summary(self, case):
        # Reporting only. A read failure cannot affect the selected price.
        counts = Counter()
        try:
            counts.update(self.closure_statuses(case))
        except (OSError, KeyError, ValueError, TypeError, ArithmeticError) as exc:
            return dict(cid=case['id'],rounds=len(case['rounds']),strict=counts['WITHIN_STRICT_TOLERANCE'],
                        unmeasured=counts['UNMEASURED'],unread=len(case['rounds'])-sum(counts.values()),
                        error=str(exc)[:120])
        return dict(cid=case['id'],rounds=len(case['rounds']),strict=counts['WITHIN_STRICT_TOLERANCE'],
                    unmeasured=counts['UNMEASURED'],exploratory=counts['WITHIN_EXPLORATORY_TOLERANCE'],
                    outside=counts['OUTSIDE_TOLERANCE'])

    def deterministic(self, case, best, wanted, leader=False):
        record = self.loop.state['prices'][case['id']]
        axes = next(iter(record['methods'].values()))['axes']
        values = {}
        need = set()
        for a in axes:
            pid, axis = a['physical_id'], a['axis']
            value = fraction(a['unit_price_RZ'])
            if a['kind'] == 'DIRECT_COMPILED_RZ':
                self.exact[pid,axis] = value
            else:
                if (pid,0) in self.loop.paid:
                    value = self.sample(pid,0)[axis]
                    self.exact[pid,axis] = value
                else:
                    need.add(pid)
            values[pid,axis] = value
        if leader:
            high = self.widths.endpoint(case,shot_weights(case,best),values,need)
            if high is not None:
                self.widths.provisional[case['id']] = high,need
                return sum(n*values[k] for k,n in shot_weights(case,best)), need
            self.widths.provisional.pop(case['id'],None)
            for cell in case['rounds']:
                if cell['id'] in need:
                    self.require(wanted,case,None,cell,1,-3)
        return sum(n*values[k] for k,n in shot_weights(case,best)), need

    def select(self, group, members, wanted, costs, intervals, upper):
        loop = self.loop
        original = min(best['cost'] for case,best in members)
        pr = group.startswith('PR_DF/')
        ranked = []
        ready = True
        families = set()
        if pr:
            formula = group.split('/')[1]
            if formula in self.pr_widths.expansion:
                self.extend_calibration(formula, wanted)
            # Keep the original cohort until the new points are comparable.
            # If they expose a cheaper outside family include its neighbours
            # before sending any leader-only P4.
            families = {family_key(c) for c,b in members if b['cost']*5 <= original*6}
            all_members = members
            members = [(c,b) for c,b in members if family_key(c) in families]
            points = self.calibrate(members, wanted, intervals)
        for case,best in members:
            cid = case['id']
            if pr:
                weights = [(k,n) for k,n in shot_weights(case,best) if n]
                if any(pid not in points for (pid,_),_ in weights):
                    ready = False
                    price = best['cost']
                else:
                    price = sum(n*self.pr_widths.extended.get((cid,pid),points[pid])[a]
                                for (pid,a),n in weights)
                    costs[cid] = price
            else:
                price, _ = self.deterministic(case,best,wanted)
                self.ranking[cid] = price
            ranked.append((price,best['M'],cid))
        if pr and not ready:
            # No partial reordering of a family while other endpoints lack prices.
            for c,_ in members:
                costs.pop(c['id'],None)
            ranked = [(b['cost'],b['M'],c['id']) for c,b in members]
        if pr and ready:
            threshold = min(ranked)[0]
            extra = [(c,b) for c,b in all_members if family_key(c) not in families
                     and b['cost']*5 <= threshold*6]
            if extra:
                broader = families | {family_key(c) for c,_ in extra}
                for family in broader - families:
                    cohort = [(c,b) for c,b in all_members if family_key(c) == family]
                    quotes = self.calibrate(cohort,wanted,intervals)
                    if not quotes:
                        ready = False
                        continue
                    for c,b in cohort:
                        price = sum(n*self.pr_widths.extended.get((c['id'],pid),quotes[pid])[a]
                                    for (pid,a),n in shot_weights(c,b) if n)
                        costs[c['id']] = price
                        ranked.append((price,b['M'],c['id']))
                families = broader
        price,m,cid = min(ranked)
        case = loop.cases[cid]
        best = loop.search.results[case['method'],cid]
        need = set()
        high = None
        if ready and pr:
            high,need = self.pr_upper(case,best,wanted,intervals)
            if high is not None:
                upper[group] = high, bool(need), cid
        elif not pr:
            price, need = self.deterministic(case,best,wanted,True)
            if not need or cid in self.widths.provisional:
                high = self.widths.provisional[cid][0] if need else price
                upper[group] = high, bool(need), cid
        if ready:
            initial = min((b['cost'],b['M'],c['id']) for c,b in members)[2]
            if self.previous.get(group,initial) != cid:
                self.changes[group] += 1
            self.previous[group] = cid
        return dict(configuration_id=cid, M=m, cost=str(price), families=len(families),
                    **({'provisional':True} if (pr and need and high is not None) or (not pr and cid in self.widths.provisional) else {}),
                    **({'closure':self.closure_summary(case)} if pr else {}),
                    ready=ready, direct_missing=len(need) if ready else None,
                    price_upper=str(high) if high is not None else None,
                    upper=str(high) if group in upper else None, changes=self.changes[group])

    def refresh(self, changed):
        loop = self.loop
        touched = {cid for method,cid in changed if not method.startswith('PREPARATION:')}
        if not self.started:
            touched.update(loop.search.allocations)
        widths = self.widths
        if widths.rows:
            index = touched.copy()
            for g in widths.changed:
                index.update(self.cohorts[g])
            for cid in index:
                case = loop.cases[cid]
                if case['method'] in self.allowed_methods:
                    widths.index(self,case)
            for kind,key in changed:
                if kind.startswith('PREPARATION:'):
                    pid = price_id(loop.answers.rows.get(key,{}))
                    if pid and (pid,0) in loop.paid:
                        for _,cid in loop.closing.prices.owners.get(pid,()):
                            widths.floors.pop(cid,None)
                        widths.receive(self,pid)
        revised_width = widths.changed.copy()
        widths.changed.clear()
        if getattr(loop,'closing',None):
            arrivals = {price_id(loop.answers.rows.get(k,{})) for kind,k in changed
                        if kind.startswith('PREPARATION:')}
            arrivals.discard(None)
            revised_width.update(self.pr_widths.observe(self,touched,arrivals))
        if revised_width:
            self.retry = True
            for g in revised_width:
                loop.closing.signatures.pop(g,None)
                loop.closing.ranks.pop(g,None)
        start = time.monotonic()
        try:
            self.monitor_dirty.update(touched)
            self.classify(touched)
            for cid in touched:
                self.cohorts[comparison_group(loop.cases[cid])].add(cid)
            if not touched and not self.retry and not any(pair in loop.paid for pair in self.wanted):
                return set()
            groups = defaultdict(list)
            for (method,cid),best in loop.search.results.items():
                if best and (method in ('FULL_PF','TRUNCATED_PF') or
                             (method == 'PR_DF' and loop.cases[cid]['prefix'] > 0)):
                    c = loop.cases[cid]
                    groups[comparison_group(c)].append((c,best))
            wanted, intervals, upper, costs, leaders = {}, {}, {}, {}, {}
            self.retry = False
            for group, members in groups.items():
                requests, points, direct, bounds = {}, {}, {}, {}
                try:
                    leaders[group] = self.select(group,members,requests,points,direct,bounds)
                    loop.planner.issues.pop(('h68_group',group),None)
                except Exception as exc:
                    loop.planner.issue('h68_group',group,exc)
                    self.retry = True
                    continue
                wanted.update(requests)
                costs.update(points)
                intervals.update(direct)
                upper.update(bounds)
            if getattr(loop,'closing',None):
                try:
                    loop.closing.connect(leaders,wanted,costs,upper,groups)
                    loop.planner.issues.pop(('closing','leaders'),None)
                except Exception as exc:
                    loop.planner.issue('closing','leaders',exc)
                    loop.closing.prices.status.clear()
                    self.retry = True
            self.started = True
            loop.planner.issues.pop(('h68','selection'),None)
        except Exception as exc:
            self.classified = False
            loop.planner.issue('h68','selection',exc)
            self.retry = True
            self.started = False
            loop.all_failed = frozenset()
            wanted, intervals, upper, costs, leaders = {}, {}, {}, {}, {}
        revised = {cid for cid in self.costs.keys() | costs.keys() if self.costs.get(cid) != costs.get(cid)}
        changed_groups = {g for g in upper.keys() | self.upper.keys() if upper.get(g) != self.upper.get(g)}
        changed_groups.update(revised_width)
        if intervals.keys() != self.intervals.keys():
            changed_groups.update(g for g in upper if g.startswith('PR_DF/'))
        self.monitor_bounds.update(changed_groups)
        self.updated.update(changed_groups)
        if changed_groups:
            loop.rebuild = True
            for group in changed_groups:
                revised.update(self.cohorts[group])
        self.wanted, self.costs, self.intervals, self.upper = wanted, costs, intervals, upper
        self.status = dict(all_failed=len(loop.all_failed), stopped=self.stopped, leaders=leaders,
                           repriced=len(costs), revised=len(revised), seconds=time.monotonic()-start)
        return revised

    def project(self, rows):
        if not self.costs:
            return rows
        return [self.project_one(r) if r['configuration_id'] in self.costs else r for r in rows]

    def project_one(self, row):
        cid = row['configuration_id']
        case = self.loop.cases[cid]
        if row.get('best'):
            row = dict(row,best=dict(row['best'],cost=self.costs[cid]))
        evidence = dict(row.get('signal_closure',{}))
        for i,cell in enumerate(case['rounds']):
            if cell['id'] in self.closure:
                evidence[str(i)] = dict(status=self.closure[cell['id']])
        return dict(row,signal_closure=evidence) if evidence else row

    def lower(self, case, vector):
        if case['method'] != 'PR_DF':
            if self.widths.rows and comparison_group(case) in self.widths.rows:
                floors = self.widths.floors
                cid = case['id']
                if cid not in floors:
                    floors[cid] = tuple(lo+extra for lo,extra,_,_ in self.loop.closing.axes(case))
                return sum(n*lo for n,lo in zip(vector,floors[cid],strict=True))
            prices = (self.exact.get((c['id'],a),0) for c in case['rounds'] for a in 'XY')
        else:
            screen = self.loop.search.price_screen
            if case['prefix'] and case['id'] in screen.cases and screen._eligible(screen.cases[case['id']]):
                explicit = screen.cases[case['id']]
                prices = screen._prices(explicit,explicit)
            else:
                prices = (self.intervals.get((c['id'],a),{}).get('lo',0) for c in case['rounds'] for a in 'XY')
            w = self.pr_widths
            if case['prefix'] and w.quotes:
                prices = w.lower(case,prices,self.loop.paid)
        return sum(n*p for n,p in zip(vector,prices,strict=True))

    def allocation(self, cid, vector):
        case = self.loop.cases[cid]
        incumbent = self.upper.get(comparison_group(case))
        if incumbent:
            high,model,winner = incumbent
            low = self.lower(case, vector)
            # Only the legacy screen without set closing uses a 5% gap.
            if not getattr(self.loop, 'closing', None) and comparison_group(case) in self.widths.rows:
                defer = low * 21 > high * 20
            else:
                defer = outside_window(low, high)
            if defer:
                return dict(lower=str(low),upper=str(high),leader=winner,
                            model_upper=model,status='ESTIMATED_PRICE_DEFERRED')

    def closed(self, group, high):
        # The grid is nested componentwise. Its first surviving vector gives
        # the cheapest possible competitor, including an unanswered point.
        return not any(self.blocks(group, cid, high) for cid in self.cohorts[group])

    def blocks(self, group, cid, high):
        from .rpe_schedule_search import KAPPA_FAMILY_CLOSED
        loop = self.loop
        screen = loop.search.price_screen
        if cid in loop.all_failed or cid in loop.excluded or cid in loop.adaptive.aliases:
            return False
        case = loop.cases[cid]
        row = loop.search.allocations.get(cid)
        if not row or row.get('execution_hold') or row.get('technical_recovery_only'):
            return True
        if case['method'] == 'PR_DF':
            progress = getattr(loop.adaptive,'family_progress',{})
            if family_key(case) not in progress or progress[family_key(case)][0] not in KAPPA_FAMILY_CLOSED:
                return True
        failed = {tuple(a['vector']) for a in row['allocations'] if a['status'] == FAIL
                  and not a.get('conflicting_results')}
        grid = screen._grid(len(case['rounds'])-1)
        first = next((v for v in grid if v not in failed),None)
        if first is None or self.lower(case,first)*21 <= high*20:
            return True
        return False

    def bind(self, screen):
        # The ordinary screen indexes direct endpoints and never uses a fitted point.
        screen.leaders = {g:u for g,u in self.upper.items() if g.startswith('PR_DF/')}
        for g,(_,_,cid) in screen.leaders.items():
            best = self.loop.search.results['PR_DF',cid]
            screen._winning_shots[g] = tuple(best['N_X']),tuple(best['N_Y'])

    def priority(self, case, probe, index, size):
        spec = self.pr_widths.expansion.get(case['formula'])
        if spec and index >= {1:8, 2:8, 4:24}.get(probe['q'], 96):
            for rank, (cid, _) in enumerate(spec['cases']):
                if case['id'] == cid:
                    return [-2, rank, *size, probe['id'], index]
        return [-2, *size, probe['id'], index]

    def schedule(self):
        loop = self.loop
        pending = loop.answers.pending
        owned = {n:k for k,(_,t) in loop.planner.assigned.items()
                 for n in t.get('request',{}).get('preparation',{}).get('outputs',())}
        counts = Counter()
        # One owner per physical path even when a late ordinary campaign
        # requests a leaf that is already in flight as a direct measurement.
        for name,key in owned.items():
            other = self.ordinary.get(name)
            if other and other != key and name.startswith('prices/'):
                pending.pop(other,None)
        for pair,key in list(self.paths.items()):
            if pair not in self.wanted or path_name(pair) in self.ordinary and key not in loop.planner.assigned:
                pending.pop(key,None)
                del self.paths[pair]
        for pair,(level,case,target,probe) in self.wanted.items():
            name = path_name(pair)
            key = owned.get(name) or self.ordinary.get(name) or self.paths.get(pair)
            if not key:
                try:
                    key = self.offer(case,target,probe,pair[1],
                                     leader=self.spec['adapter'] if target is None else None)
                    self.paths[pair] = key
                    if key in pending and level == -2:
                        pending[key].pop('leader_price', None)
                    loop.planner.issues.pop(('h68_path',pair),None)
                except Exception as exc:
                    loop.planner.issue('h68_path',pair,exc)
                    continue
            if key in pending:
                item = pending[key]
                item.pop('contender', None)
                if self.paths.get(pair) == key:
                    item['priority'][0] = level
                else:
                    if item['priority'][0] < 0:
                        item['priority'][0] = level
                    else:
                        item['priority'].insert(0,level)
                counts['direct' if level == -3 else 'calibration'] += 1
        self.status.update(direct=counts['direct'],calibration=counts['calibration'])
        if getattr(loop,'closing',None):
            return
        for g,(high,_,_) in self.upper.items():
            self.status['leaders'][g]['closed_eta_5'] = self.closed(g,high)
