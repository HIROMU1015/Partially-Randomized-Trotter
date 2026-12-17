"""H4 fixed-R prices for shadow reporting and opt-in production selection."""
from collections import Counter, defaultdict
from fractions import Fraction
import hashlib
import json
from pathlib import Path

from .rpe_hchain_matched_price import prediction_weights
from .rpe_hchain_price_wave import PASS, shot_weights
from .rpe_hchain_prices import price_axes
from .rpe_hchain_schedule import physical_id
from .rpe_price_policy import fraction, model_interval


RULE = 'h4_q_extrapolation_v1'
MODEL = dict(form='affine_ols', q=[1, 2, 4], paths=[8, 8, 24])


def load_rule(run):
    spec = run.get('price_rule')
    if not spec:
        return None
    if spec['name'] != RULE or run['molecule'] != 'H4':
        raise ValueError('Expected an H4 fixed-R rule')
    raw = Path(spec['artifact']).read_bytes()
    if hashlib.sha256(raw).hexdigest() != spec['sha256']:
        raise ValueError('Price validation hash differs')
    data = json.loads(raw)
    if (data['validation_version'] != spec['validation_version'] or data['model'] != MODEL
            or data['fixed_plan_sha256'] != run['fixed_plan_sha256']):
        raise ValueError('Price validation model, version or PLAN differs')
    return data


def _step(value):
    if isinstance(value, float):
        raise ValueError('Use an exact fraction for the physical step')
    return fraction(value)


def in_validation_range(layer, cell):
    """Recorded coverage of the validation samples, independent of the fit."""
    q = cell['q']
    if not layer['q'][0] <= q <= layer['q'][1] or ('q_values' in layer and q not in layer['q_values']):
        return False
    step = _step(cell['actual_step'])
    if 'steps' in layer:
        return step in map(_step, layer['steps'])
    low, high = layer['step_range']
    return _step(low) <= step <= _step(high)


def applicable(data, cell, *, production=False):
    if not data or (cell['system'], cell['method'], cell['K']) != ('H4', 'PR', 2):
        return None
    # Retain the original scope for historical shadow comparisons and pure RTE.
    extend = production and cell['prefix'] >= 1
    matches = []
    in_layer = False
    for layer in data['layers']:
        if layer.get('delta') is None or layer.get('status') != 'VALIDATED':
            continue
        if layer['formula'] != cell['formula']:
            continue
        if not layer['R'][0] <= cell['R_outer'] <= layer['R'][1]:
            continue
        in_layer = True
        if not extend and cell['prefix'] not in layer['LD']:
            continue
        if not extend and (cell['q'] <= 4 or not in_validation_range(layer, cell)):
            continue
        if 0 <= fraction(layer['delta']) < 1:
            matches.append(layer)
    if extend and not in_layer:
        fallback = data.get('fallback', {}).get(cell['formula'])
        if fallback:
            if cell['formula'] in ('2nd', '4th') and 0 < fraction(fallback['delta']) < 1:
                return fallback
            if (cell['formula'] == '4th(m5_best)' and cell['R_outer'] > 11
                    and cell['prefix'] in fallback['LD'] and fraction(fallback['delta']) == Fraction(3, 50)):
                return fallback
    return matches[0] if len(matches) == 1 else None


def probes(cell):
    """Same physical mapper as the fixed-R validation layout. Only the calibration time is binary64."""
    step = _step(cell['actual_step'])
    for q, count in zip(MODEL['q'], MODEL['paths']):
        t = float(q * step)
        if t / q != float(step):
            raise ValueError('Calibration changes physical step')
        probe = dict(cell, q=q, T=t, m=None, delta=float(step), calibration_only=True)
        probe['id'] = physical_id(probe)
        yield probe, count


def quote(data, sha256, cell, sample, direct_paths, *, production=False, available=None):
    """Return (axis prices, missing compile leaves). sample(id, i) reads both RZs."""
    def direct():
        return {}, [('compile', cell, i) for i in range(direct_paths) if sample(cell['id'], i) is None]

    layer = applicable(data, cell, production=production)
    if production:
        rows = ([sample(cell['id'], i) for i in range(direct_paths)]
                if available is None or all((cell['id'],i) in available for i in range(direct_paths)) else [])
        if rows and all(row is not None for row in rows):
            from .rpe_price_policy import direct_interval
            records = {}
            for axis in 'XY':
                point, (lo, hi), _ = direct_interval([row[axis] for row in rows])
                records[cell['id'], axis] = dict(physical_id=cell['id'], axis=axis, stage='P4',
                    mode='APPLY', state='ADMITTED', point=point, lo=lo, hi=hi, basis=dict(paths=direct_paths))
            return records, []
    elif layer is None or all(sample(cell['id'], i) is not None for i in range(direct_paths)):
        return direct()
    means, missing, ids = [], [], []
    calibration = list(probes(cell))
    if available is not None:
        # No receipt reads for incomplete cohorts in an inherited NFS index.
        missing = [('compile', p, i) for p, n in calibration for i in range(n) if (p['id'],i) not in available]
        if missing:
            return {}, missing
    for probe, count in calibration:
        pid = probe['id']
        ids.append(pid)
        rows = [sample(pid, i) for i in range(count)]
        missing.extend(('compile', probe, i) for i, row in enumerate(rows) if row is None)
        if not missing:
            means.append({a: sum(fraction(r[a]) for r in rows) / count for a in 'XY'})
    if missing:
        return {}, missing
    weights = prediction_weights([[Fraction(1), Fraction(q)] for q in MODEL['q']],
                                 [Fraction(1), Fraction(cell['q'])])
    records = {}
    for axis in 'XY':
        point = sum(w * r[axis] for r, w in zip(means, weights, strict=True))
        if point <= 0:
            if production:
                raise NonpositivePrice(cell['id'])
            return direct()
        if layer is None:
            records[cell['id'], axis] = dict(physical_id=cell['id'], axis=axis, stage='P3',
                mode='APPLY', state='UNRESOLVED', point=point, lo=None, hi=None,
                basis=dict(calibration=ids, sha256=sha256))
            continue
        lo, hi = model_interval(point, layer['delta'])
        basis = dict(delta=str(fraction(layer['delta'])), q=cell['q'],
                     layer=layer['id'], conditions=layer, validation_version=data['validation_version'],
                     sha256=sha256, model=MODEL, calibration=ids, fixed_plan_sha256=data['fixed_plan_sha256'])
        if layer is data.get('fallback', {}).get(cell['formula']):
            basis['outside_r'] = True
        else:
            basis['validated_q'] = layer['q'][1]
            if production and cell['prefix'] not in layer['LD']:
                basis['outside_ld'] = True
            if production and cell['prefix'] >= 1 and not in_validation_range(layer, cell):
                basis['outside_validation'] = True
        records[cell['id'], axis] = dict(stage='P3', mode='APPLY' if production else 'SHADOW',
            state='ADMITTED' if production else 'SHADOW', policy=RULE,
            physical_id=cell['id'], axis=axis, basis=basis, point=str(point), lo=str(lo), hi=str(hi))
    return records, []


class NonpositivePrice(ValueError):
    pass


def _order(costs):
    return sorted(costs, key=lambda k: (costs[k], k))


def _ranking(old, new):
    before, after = _order(old), _order(new)
    index = {cid: i for i, cid in enumerate(before)}
    return dict(current=next(iter(before), None), shadow=next(iter(after), None),
                changed=sum(index.get(cid) != i for i, cid in enumerate(after)),
                added=len(new.keys() - old.keys()), removed=len(old.keys() - new.keys()))


def compare(loop, data, spec, sized):
    """Read accepted prices and saved grid classifications only. No selector calls."""
    samples = {}

    def sample(pid, i):
        key = pid, i
        if key not in loop.paid:
            return None
        if key not in samples:
            name = f'prices/{pid}-{i}.json'
            row = loop.outputs[name]
            axes = row.get('price', {}).get('artifacts/'+name)
            if axes is None:
                axes = json.loads((Path(row['directory'])/'artifacts'/name).read_bytes())['axes']
            samples[key] = {a: axes[a]['rz'] for a in 'XY'}
        return samples[key]

    existing = loop.state['prices']
    direct_axes = {(r['physical_id'], r['axis']) for r in loop.state['direct'] if r['stage'] == 'P4'}
    proposals = {}
    for job in loop.answers.pending.values():
        if job['kind'] == 'PREPARATION:compile':
            for path in job['request']['preparation']['outputs']:
                if path.startswith('prices/') and path.endswith('.json'):
                    pid, i = Path(path).stem.rsplit('-', 1)
                    proposals[pid, int(i)] = job

    old, new = defaultdict(dict), defaultdict(dict)
    # Plan the alternative once per physical cell. Do not offer its leaves to a worker.
    quotes, needed, avoided, modeled_ids = {}, set(), set(), set()
    complete = Counter()
    invalid = {}
    for cid, record in existing.items():
        try:
            direct_axes.update(
                (a['physical_id'], a['axis'])
                for method in record['methods'].values() for a in method['axes']
                if a.get('kind') == 'DIRECT_COMPILED_RZ' and 'physical_id' in a
            )
        except (AttributeError, KeyError, TypeError) as exc:
            invalid[cid] = type(exc).__name__
    holds = Counter()
    n = loop.plan['scope']['price_paths']
    skipped = Counter()

    def compare_case(cid, row):
        # Commit contributions only after all cells and both rankings succeeded.
        required, saved, used, ranked = set(), set(), set(), []

        case = loop.cases[cid]
        m = case['method']
        registered = existing.get(cid)
        axes = next(iter(registered['methods'].values()))['axes'] if registered else ()
        base = {(case['rounds'][a['m']]['id'], a['axis']): fraction(a['unit_price_RZ']) for a in axes}
        revised = dict(base)
        for cell in (case['rounds'] if m == 'PR_DF' else ()):
            pid = cell['id']
            if pid not in quotes:
                if not applicable(data, cell) or any((pid, a) in direct_axes for a in 'XY'):
                    quotes[pid] = {}, []
                else:
                    quotes[pid] = quote(data, spec['sha256'], cell, sample, n)
            records, jobs = quotes[pid]
            calibration = {(c['id'], i) for _, c, i in jobs if c['id'] != pid}
            required.update(calibration)
            if records or calibration:
                saved.update((pid, i) for i in range(n) if (pid, i) in proposals)
            if records:
                used.add(pid)
                revised.update({k: fraction(v['point']) for k, v in records.items()})
        if used and not registered:
            # A held case may have ordinary prices on all remaining cells.
            for cell in case['rounds']:
                if (cell['id'], 'X') in revised:
                    continue
                part = price_axes(loop, loop.root, dict(case, rounds=[cell]), loop.models,
                                  matched_recovery=loop.recovery)
                revised.update({(cell['id'], a['axis']): fraction(a['unit_price_RZ']) for a in part})
        for name, prices, costs in (('current', base, old), ('shadow', revised, new)):
            if not prices or not all((c['id'], a) in prices for c in case['rounds'] for a in 'XY'):
                continue
            feasible = [sum(prices[k] * w for k, w in shot_weights(case, x))
                        for x in row['allocations'] if x['status'] == PASS]
            ranked.append((name, costs, min(feasible, default=None)))
        reason = (loop.rows.get(cid, {}).get('preparation_hold') or 'unregistered').split(' at ')[0]
        needed.update(required)
        avoided.update(saved)
        modeled_ids.update(used)
        for name, costs, cost in ranked:
            complete[name] += 1
            if name == 'shadow' and not registered:
                holds[reason] += 1
            if cost is not None:
                costs[m, len(case['rounds'])-1][cid] = cost

    for cid, row in loop.search.allocations.items():
        if cid in invalid:
            skipped[invalid[cid]] += 1
            continue
        try:
            compare_case(cid, row)
        except Exception as exc:
            skipped[type(exc).__name__] += 1
    avoided -= needed
    # A mixed batch cannot be counted as an entire saved job. Estimate the
    # counterfactual cost at proposal time, even if dispatch has since started.
    remaining = {job['key'] for key, job in proposals.items() if key not in avoided}
    savings = {proposals[key]['key']: proposals[key] for key in avoided if proposals[key]['key'] not in remaining}
    times = [job['seconds'] * job['cpu'] for job in map(sized, savings.values())]
    # Report added calibration separately. Gross avoided time does not price
    # the missing calibration or any required final P4 measurement.
    groups = old.keys() | new.keys()
    by_m = {str(k[1]): _ranking(old[k], new[k]) for k in sorted(groups) if k[0] == 'PR_DF'}

    def methods(costs):
        return {m: min(min(items.values()) for (method, _), items in costs.items() if m == method and items)
                for m in {k[0] for k, v in costs.items() if v}}

    current_methods, shadow_methods = methods(old), methods(new)
    return dict(name=RULE, validation_version=data['validation_version'], sha256=spec['sha256'],
                avoided_compile=len(savings), avoided_paths=len(avoided),
                estimated_cpu_hours=sum(times) / 3600 if all(times) else None,
                additional_calibration_paths=len(needed - proposals.keys()),
                skipped_cases=sum(skipped.values()), skipped_reasons=dict(skipped),
                modeled_cells=len(modeled_ids), complete_current=complete['current'],
                complete_shadow=complete['shadow'], newly_complete=dict(holds), PR_DF=by_m,
                method_order=dict(current=_order(current_methods), shadow=_order(shadow_methods)))


def status(planner, sized):
    try:
        data = load_rule(planner.run)
        return compare(planner.selector.loop, data, planner.run['price_rule'], sized)
    except Exception as exc:
        # As with other reporting failures, leave all scientific decisions intact.
        return dict(disabled=True, reason=str(exc)[:300])
