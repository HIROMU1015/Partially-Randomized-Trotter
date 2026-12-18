"""H6/H8 PR-DF widths for same-R calibration."""
from collections import defaultdict
from fractions import Fraction

from .rpe_hchain_price_lowering import CONTROLLED_ZZ

PATHS = (8, 8, 24)
EXTENDED = (32, 32, 96)
M5 = '4th(m5_best)'
# The two previously validated rows are replaced, never extended, by the table.
INITIAL = (('2nd', 'minimum', 1, 1, Fraction(9,100), 64),
           ('4th', 'minimum', 3, 3, Fraction(1,100), 64))


def sections(table, run, plan, worker, pending=None):
    system = run['molecule']
    binding = plan['binding']
    route = worker.__name__ + '.' + worker.price.__name__
    if not (system in ('H6','H8') and system == binding['system']
            and table['price_function'] == route == 'h6_scope_worker.price'
            and table['compiler'] == binding['compiler'] == plan['compiler']
            and table['control'] == binding.get('control','symmetric_directional') == 'symmetric_directional'
            and table['lowering'] == plan['pr_df_price_lowering'] == CONTROLLED_ZZ):
        raise ValueError('PR price route mismatch')
    rows = []
    for r in table['sections']:
        if (r['molecule'] != system or r['method'] != 'PR_DF' or r['K'] != 2
                or r['fixed_plan_sha256'] != run['fixed_plan_sha256']
                or r['calibration_q'] != [1,2,4] or tuple(r['calibration_paths']) != PATHS
                or any(r[k] != table[k] for k in ('compiler','control','price_function','lowering'))):
            continue
        formula, band = r['formula'], r['band']
        lo, hi = r['r_min'], r['r_max']
        if (formula not in ('2nd','4th','4th(m5_best)') or type(lo) != int or type(hi) != int
                or not 0 < lo <= hi or any(f == formula and (b == band or (lo <= y and x <= hi))
                                           for f,b,x,y,_,_ in rows)):
            raise ValueError('invalid or overlapping PR layer')
        delta = None
        if r['status']=='complete' and r['verdict']=='合格':
            delta = Fraction(r['delta'])
            if not 0 < delta < 1:
                raise ValueError('invalid PR width')
        if pending is not None and r['status']=='pending':
            pending.add(formula+'/'+band)
        rows.append((formula,band,lo,hi,delta,r['q_max']))
    return rows


class PRWidths:
    def __init__(self, system):
        self.system = system
        self.config = None
        self.fallback = None
        self.standard = {}
        self.expansion = {}
        self.extended = {}
        self.refined = set()
        self.invalid, self.errors, self.checked = {}, {}, {}
        self.cells, self.dependents = {}, defaultdict(set)
        self.provisional = {}
        self.pending = set()
        self.changed = set()
        self.load(INITIAL if system == 'H6' else ())

    def load(self, rows):
        self.rows = defaultdict(list)
        self.outside = {}
        for formula, band, lo, hi, delta, qmax in rows:
            self.rows[formula].append((lo,hi,formula+'/'+band,delta,qmax))
        self.quotes = {}
        self.layers = {}
        self.provisional.clear()

    def configure(self, loop):
        cfg = loop.planner.ops.get('pr_width')
        extra = loop.planner.ops.get('pr_width_fallback', {})
        fallback = dict(extra.get(self.system, {}))
        standard = loop.planner.ops.get('pr_width_standard', {}).get(self.system, {})
        expansion = loop.planner.ops.get('pr_width_expansion', {}).get(self.system, {})
        if (cfg == self.config and fallback == self.fallback and standard == self.standard
                and expansion == self.expansion):
            return False
        self.config = cfg
        self.fallback = fallback
        self.standard = dict(standard)
        self.expansion = expansion
        self.extended.clear()
        self.refined.clear()
        self.errors.clear()
        self.pending.clear()
        groups = set(self.rows)
        try:
            rows = (INITIAL if self.system=='H6' else ()) if cfg is None else sections(
                cfg, loop.planner.run, loop.plan, loop.worker, self.pending)
        except (KeyError,TypeError,ValueError,AttributeError,ArithmeticError) as exc:
            self.pending.clear()
            rows = ()
            self.errors['table'] = str(exc)[:140]
        self.load(rows)
        for formula, value in fallback.items():
            if not cfg or formula not in self.rows:
                continue
            try:
                delta = Fraction(value)
                if not 0 < delta < 1 or (formula == M5 and self.system == 'H6'
                                         and delta != Fraction(3,50)):
                    raise ValueError('invalid PR fallback')
            except (TypeError, ValueError, ArithmeticError) as exc:
                self.errors[formula+'/fallback'] = str(exc)[:140]
                continue
            # Keep all unvalidated R values in one comparison group per formula.
            qmax = max(r[4] or 0 for r in self.rows[formula])
            self.outside[formula] = (None, None, formula+'/fallback', delta, qmax)
        self.changed.update('PR_DF/'+f for f in groups | set(self.rows))
        return True

    def layer(self, c):
        pid = c['id']
        if pid not in self.layers:
            row = None
            if c['system']==self.system and c['method']=='PR' and c['K']==2 and c['prefix']:
                row = next((r for r in self.rows.get(c['formula'],()) if r[0]<=c['R_outer']<=r[1]),None)
                # H8 new 4th has no validated layer yet: its pending and cut
                # layers use the formula fallback like 2nd and Yoshida (user
                # 12-18). H6 keeps its measured new 4th layers unchanged.
                if row is None or (row[3] is None and (c['formula'] != M5 or self.system == 'H8')):
                    row = self.outside.get(c['formula'],row)
            self.layers[pid] = row
        return self.layers[pid]

    def width(self, c, cid=None):
        row = self.layer(c)
        if row and row[2] not in self.invalid and row[2] not in self.errors:
            if (cid, c['id']) in self.extended:
                return Fraction(self.expansion[c['formula']]['delta'])
            if cid in self.refined and row[3]:
                return min(row[3], Fraction(self.standard[c['formula']]))
            return row[3]

    def observe(self, stage, touched, arrivals):
        """Check existing and incoming complete P4s, never request probes for this."""
        loop = stage.loop
        changed = self.changed
        self.changed = set()
        todo = set()
        for g in changed:
            todo.update(stage.cohorts[g])
        if not stage.started:
            todo.update(cid for g,ids in stage.cohorts.items() if g.startswith('PR_DF/') for cid in ids)
        candidates = set()
        for cid in todo | touched:
            case = loop.cases[cid]
            if case['method'] != 'PR_DF' or not case['prefix']:
                continue
            for cell in case['rounds']:
                pid = cell['id']
                if pid not in self.cells or changed:
                    self.cells[pid] = case,cell
                    if (pid,7) in loop.paid:
                        candidates.add(pid)
        for pid in arrivals:
            if pid in self.cells:
                candidates.add(pid)
            candidates.update(self.dependents.get(pid,()))
        for pid in candidates:
            case,cell = self.cells[pid]
            if not all((pid,i) in loop.paid for i in range(8)):
                continue
            group = 'PR_DF/'+case['formula']
            if arrivals and pid in arrivals:
                stage.retry = True
                stage.monitor_bounds.add(group)
                if pid in self.quotes or self.width(cell):
                    changed.add(group)
            delta = self.width(cell)
            if not delta:
                continue
            layer = self.layer(cell)[2]
            if self.checked.get(pid)==(layer,delta):
                continue
            try:
                forecast = stage.prediction(case,cell)
                if not forecast:
                    continue
                actual = stage.direct(cell,{})
                self.checked[pid] = layer,delta
                for axis in 'XY':
                    predicted = forecast[axis]
                    if abs(actual[axis]-predicted) > delta*predicted:
                        self.invalid[layer] = dict(physical_id=pid,axis=axis,actual=str(actual[axis]),
                                                   predicted=str(predicted),delta=str(delta),
                                                   version=(self.config or {}).get('version','initial'))
                        changed.add(group)
                        break
            except (TypeError,KeyError,OSError,ArithmeticError,ValueError) as exc:
                self.errors[layer] = str(exc)[:140]
                changed.add(group)
        return changed

    def lower(self, case, prices, paid):
        values = iter(prices)
        for cell in case['rounds']:
            pid = cell['id']
            quote = self.extended.get((case['id'], pid), self.quotes.get(pid))
            delta = quote and self.width(cell, case['id'])
            if delta and all((pid,i) in paid for i in range(8)):
                delta = None
            for axis in 'XY':
                lo = next(values)
                yield max(lo,quote[axis]*(1-delta)) if delta else lo

    def summary(self):
        cfg = self.config or {}
        layers = list(self.rows.values())
        if self.outside:
            layers.append(self.outside.values())
        return dict(version=cfg.get('version'),sha256=cfg.get('sha256'),
                    **(dict(standard=self.standard,refined=len(self.refined)) if self.standard else {}),
                    **(dict(extended_cells=len(self.extended)) if self.expansion else {}),
                    checked=len(self.checked),violations=self.invalid,errors=self.errors,
                    active=sorted(k for rows in layers for _,_,k,d,_ in rows
                                  if d and k not in self.invalid and k not in self.errors))

    def counts(self, ids, paid, rounds):
        counts = dict(covered=0,no_width=0,outside=0)
        for pid in ids:
            if (pid,7) in paid and all((pid,i) in paid for i in range(7)):
                continue
            cell = rounds[pid]
            row = self.layer(cell)
            if self.width(cell):
                key = 'fallback' if row[2].endswith('/fallback') else 'covered'
            else:
                key = 'no_width' if row else 'outside'
            counts[key] = counts.get(key, 0) + 1
        return counts
