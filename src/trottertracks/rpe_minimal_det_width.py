"""Conditional deterministic prices, scoped to a fixed H6/H8 PLAN.

The operator copies only the selected table's semantic fields into OPS. The
file digest records provenance. It is never a substitute for matching a row.
"""
from collections import defaultdict
from fractions import Fraction

from .rpe_minimal_screen import comparison_group
from .rpe_price_policy import fraction


def sections(table, run, plan, worker, pending=None):
    molecule = run['molecule']
    fixed = run['fixed_plan_sha256']
    binding = plan['binding']
    compiler = plan['compiler']
    # H8's frozen binding has no control key. Its h6_scope_worker.price
    # uses the same symmetric_directional lowering as H6.
    route = worker.__name__ + '.' + worker.price.__name__
    if not (molecule in ('H6','H8') and binding['system'] == molecule
            and table['version'] and table['sha256']
            and table['price_function'] == route == 'h6_scope_worker.price'
            and table['compiler'] == compiler == binding['compiler']
            and table['lowering'] == binding.get('control','symmetric_directional') == 'symmetric_directional'):
        raise ValueError('deterministic price route mismatch')
    rows = {}
    seen = set()
    for row in table['sections']:
        try:
            if row['molecule'] != molecule:
                continue
            method, formula = row['method'], row['formula']
            if method not in ('FULL_PF','TRUNCATED_PF') or formula not in ('2nd','4th','4th(m5_best)'):
                continue
            g = method + '/' + formula
            if g in seen:
                rows.pop(g,None)
                if pending is not None:
                    pending.discard(g)
                continue
            seen.add(g)
            if any(row.get(k,table[k]) != table[k] for k in ('compiler','lowering','price_function')):
                continue
            if row['fixed_plan_sha256'] != fixed:
                continue
            # The measured verdict and q range remain those of the publication.
            # A later pass supersedes the provisional H8 policy automatically.
            if (molecule == 'H8' and formula == '4th(m5_best)'
                    and (row.get('status') == 'pending' or row.get('verdict') == '幅なし')
                    and row.get('reference_width')):
                width = Fraction(row['reference_width'])
                if Fraction(1,20) <= width < 1:
                    rows[g] = row.get('q_min'),row.get('q_max'),width
                    continue
            if row.get('status') == 'pending':
                if pending is not None:
                    pending.add(g)
                continue
            if row['verdict'] != '合格':
                continue
            width = Fraction(row['delta'])
            lo,hi = row['q_min'],row['q_max']
            if type(lo) is int and type(hi) is int and 0 < lo <= hi and 0 < width < 1:
                rows[g] = lo,hi,width
        except (TypeError,KeyError,ValueError,ArithmeticError):
            continue
    return rows


class Widths:
    def __init__(self):
        self.config = None
        self.rows = {}
        self.errors = {}
        self.changed = set()
        self.quotes = {}
        self.pending = set()
        self.checked = {}
        self.invalid = {}
        self.provisional = {}
        self.blocked = set()
        self.floors = {}
        self.above = defaultdict(set)
        self.previous = {}

    def configure(self, loop):
        cfg = loop.planner.ops.get('det_width')
        if cfg == self.config:
            return False
        self.config = cfg
        self.changed.update(self.rows)
        self.rows = {}
        self.errors = {}
        self.quotes.clear()
        self.above.clear()
        self.floors.clear()
        self.pending.clear()
        if cfg is not None:
            try:
                self.rows = sections(cfg,loop.planner.run,loop.plan,loop.worker,self.pending)
                for g in self.invalid:
                    self.rows.pop(g,None)
            except (KeyError,TypeError,ValueError,AttributeError) as exc:
                self.errors['table'] = str(exc)[:140]
        self.changed.update(self.rows)
        self.provisional.clear()
        self.previous = {g: dict(loop.closing.wanted.get(g,{})) for g in self.rows}
        return True

    def summary(self):
        cfg = self.config if isinstance(self.config,dict) else {}
        reference = {g:str(self.rows[g][2]) for row in cfg.get('sections',()) if row.get('reference_width')
                     and (g := row['method']+'/'+row['formula']) in self.rows
                     and (row.get('status') == 'pending' or row.get('verdict') == '幅なし')}
        return dict(version=cfg.get('version'),sha256=cfg.get('sha256'),
                    **({'reference_widths':reference} if reference else {}),
                    active=sorted(self.rows),pending=sorted(self.pending),errors=self.errors,violations=self.invalid,
                    above_verified_q={g:len(self.above[g]) for g in self.rows},
                    checked=len(self.checked))

    def index(self, stage, case):
        g = comparison_group(case)
        if g not in self.rows:
            return
        _,hi,delta = self.rows[g]
        # q_max describes the observations, not the scope of the price model.
        if hi is not None:
            self.above[g].update(c['id'] for c in case['rounds'] if c['q']>hi)
        record = stage.loop.state['prices'].get(case['id'])
        if not record or record.get('compiler') != stage.loop.plan['compiler']:
            return
        cells = {c['id'] for c in case['rounds']}
        self.floors.pop(case['id'],None)
        for a in next(iter(record['methods'].values()))['axes']:
            pid = a['physical_id']
            if pid not in cells or a['kind'] != 'CONDITIONAL_COMPILED_PRICE_MODEL':
                continue
            point = fraction(a['unit_price_RZ'])
            if point > 0:
                self.quotes[pid,a['axis']] = g,point,point*(1-delta),point*(1+delta)

        # A table can arrive after the receipt. Compare only after indexing
        # both axes, using the same cached physical sample as the selector.
        for pid in cells:
            if (pid,0) in stage.loop.paid:
                self.receive(stage,pid)

    def bounds(self, g, pid, axis, point):
        q = self.quotes.get((pid,axis))
        if g in self.rows and q and q[0] == g and q[1] == point:
            return q[2:]

    def receive(self, stage, pid):
        quote = self.quotes.get((pid,'X')) or self.quotes.get((pid,'Y'))
        if not quote or quote[0] not in self.rows:
            return
        g = quote[0]
        # Later partial publications often leave this same interval in place.
        interval = g,self.rows[g][2]
        if self.checked.get(pid) == interval:
            return
        self.changed.add(g)
        self.floors.clear()
        try:
            direct = stage.sample(pid,0)
            for axis in 'XY':
                q = self.quotes.get((pid,axis))
                if not q:
                    continue
                value = direct[axis]
                if not q[2] <= value <= q[3]:
                    self.invalid[g] = dict(physical_id=pid,axis=axis,actual=str(value),
                                           predicted=str(q[1]),delta=str(self.rows[g][2]),
                                           version=self.config['version'])
                    self.rows.pop(g)
                    break
            self.checked[pid] = interval
        except (KeyError,TypeError,ValueError,OSError,ArithmeticError) as exc:
            self.errors[g] = str(exc)[:140]
            self.rows.pop(g)

    def endpoint(self, case, weights, values, need):
        g = comparison_group(case)
        if not need or g not in self.rows:
            return None
        upper = {}
        for k,value in values.items():
            if k[0] in need:
                interval = self.bounds(g,*k,value)
                if not interval:
                    return None
                value = interval[1]
            upper[k] = value
        return sum(n*upper[k] for k,n in weights)
