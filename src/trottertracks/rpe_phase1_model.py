"""Conditional phase-one comparisons using a separately validated fixed-R fit."""
from collections import defaultdict
from fractions import Fraction
from functools import lru_cache
import hashlib
import json
from pathlib import Path

from .rpe_hchain_price_wave import shot_weights
from .rpe_phase2_candidate_reduction import PASS
from .rpe_price_policy import cost_interval, fraction, model_interval


def load_model(spec, plan_sha):
    """Only a pinned FINAL, never a development proposal or legacy point quote."""
    directory = Path(spec['directory'])
    def read(name, sha):
        raw = (directory/name).read_bytes()
        if hashlib.sha256(raw).hexdigest() != sha:
            raise ValueError('Changed fixed-R input ' + name)
        return json.loads(raw)
    final = read('FINAL.json', spec['final_sha256'])
    design = read('DESIGN.json', final['design'])
    if (design['plan'] != plan_sha or not final.get('report') or not final.get('sources')
            or not isinstance(final['widths_pp'], dict)):
        raise ValueError('Unconfirmed or incompatible fixed-R result')
    # Require an explicit subset of the confirmed formula/band pairs.
    widths = {}
    for key in spec['groups']:
        width = final['widths_pp'].get(key)
        if type(width) is not int or not 0 <= width < 100:
            continue
        widths[key] = Fraction(width, 100)
    model = dict(widths=widths, source=spec['final_sha256'])
    if 'calibration_sha256' in spec:
        # A compact, separately frozen export of the validation anchors.
        # Never import holdouts into the RUN price ledger.
        samples = read('CALIBRATION.json', spec['calibration_sha256'])
        sources = read('sources.json', final['sources'])
        if samples['design'] != final['design']:
            raise ValueError('Different calibration design')
        anchors = {}
        for g in design['groups']:
            for q in ('1','2','4'):
                c = g['cells'][q]
                pid = c['id']
                rows = samples['paths'].get(pid, [])
                if len(rows) != 8:
                    continue
                if c['q'] != int(q) or any(not row['sha256'] or
                        row['sha256'] != sources.get(f'{pid}-{i}') or
                        any(type(row[ax]) is not int or row[ax] <= 0 for ax in 'XY')
                        for i,row in enumerate(rows)):
                    raise ValueError('Unmatched fixed-R calibration path')
                means = {ax:Fraction(sum(row[ax] for row in rows),8) for ax in 'XY'}
                anchors[pid] = c, means
        model.update(anchors=anchors, calibration=spec['calibration_sha256'])
    return model


def family(cell):
    if (cell.get('system') != 'H4' or cell.get('method') != 'PR' or cell.get('K') != 2
            or type(cell.get('R_outer')) is not int or type(cell.get('q')) is not int
            or not cell.get('actual_step')):
        return None
    if (cell.get('formula') not in ('2nd','4th','4th(m5_best)') or type(cell.get('prefix')) is not int
            or not isinstance(cell['actual_step'], dict)):
        return None
    try:
        step = fraction(cell['actual_step'])
    except (KeyError, TypeError, ValueError, ArithmeticError):
        return None
    return (cell['formula'], cell['prefix'], step, cell['R_outer']) if step > 0 else None


def domain(key):
    formula, _, _, r = key
    if r == {'2nd':1, '4th':3, '4th(m5_best)':11}.get(formula):
        return formula + '/minimum', (8, 64)
    for name, lo, hi, far in [('mid',60,180,64), ('large',600,1400,16), ('tail',8000,16000,16)]:
        if lo <= r <= hi:
            return formula + '/' + name, (8, far)
    return None, ()


@lru_cache(maxsize=3)
def fit_weights(q):
    from .rpe_hchain_matched_price import prediction_weights
    return prediction_weights([[Fraction(1),Fraction(k)] for k in (1,2,4)], [Fraction(1),Fraction(q)])


def estimates(cases, prices, model):
    # Both axes use the same three independently registered eight-path cells.
    # A duplicate key with inconsistent evidence cannot supply a calibration.
    cells = {c['id']:c for case in cases.values() if case['method']=='PR_DF' for c in case['rounds']}
    anchors = defaultdict(dict)
    intervals, sources, means = {}, {}, {}
    def calibrate(pid, c, pair):
        key = family(c)
        if not key or c['q'] not in (1,2,4):
            return
        ids = anchors[key]
        if ids.setdefault(c['q'], pid) != pid or means.setdefault(pid, pair) != pair:
            ids[c['q']] = None
    for pid, (cell, pair) in model.get('anchors', {}).items():
        calibrate(pid, cell, pair)
    for pid, c in cells.items():
        pair = [prices.get((pid, axis), {}) for axis in 'XY']
        for axis, p in zip('XY', pair):
            if (p.get('stage') == 'P4' and p.get('basis', {}).get('paths', 0) >= 8
                    and p.get('hi') is not None):
                intervals[pid,axis] = (fraction(p['lo']), fraction(p['hi']))
        if all((pid,ax) in intervals and p.get('point') is not None
               and p['basis']['paths'] == 8 for ax,p in zip('XY',pair)):
            calibrate(pid, c, {ax:fraction(p['point']) for ax,p in zip('XY',pair)})
    for pid, c in cells.items():
        key = family(c)
        if not key or key not in anchors or any((pid,ax) in intervals for ax in 'XY'):
            continue
        group, qs = domain(key)
        q = c['q']
        if q not in qs or group not in model['widths']:
            continue
        ids = [anchors[key].get(k) for k in (1,2,4)]
        if not all(ids):
            continue
        # Equal-weight least squares with intercept for q = 1, 2, 4.
        predicted = {ax:sum(w*means[i][ax] for w,i in zip(fit_weights(q),ids)) for ax in 'XY'}
        if min(predicted.values()) <= 0:
            continue
        for ax, point in predicted.items():
            intervals[pid,ax] = model_interval(point, model['widths'][group])
        sources[pid] = dict(group=group, anchors=ids, width=str(model['widths'][group]))
    return intervals, sources


def narrow(result, cases, prices, closure, model):
    """Keep every saved allocation, including provisional exclusions, for replay."""
    intervals, sources = estimates(cases, prices, model)
    if not sources:
        return
    leaders = {}
    for a in result['details'].values():
        cid, group = a['configuration_id'], a['cohort']
        if a['reason'] not in ('ACTIVE','INCUMBENT') or cases[cid]['method'] != 'PR_DF':
            continue
        lo, hi = cost_interval(shot_weights(cases[cid], a), intervals)
        if hi is None:
            continue
        a['conditional'] = dict(lo=str(lo), hi=str(hi), source=model['source'],
                                cells={c['id']:sources[c['id']] for c in cases[cid]['rounds']
                                       if c['id'] in sources})
        if 'calibration' in model:
            a['conditional']['calibration'] = model['calibration']
        if a['mse'] == PASS and closure.get(cid) == 'PASS':
            candidate = (hi, a['allocation'])
            leaders[group] = min(leaders.get(group, candidate), candidate)
    result['conditional_leaders'] = leaders
    for a in result['details'].values():
        leader = leaders.get(a['cohort'])
        if not leader or 'conditional' not in a:
            continue
        hi, aid = leader
        a['conditional'].update(leader=aid, upper=str(hi))
        if a['reason'] == 'ACTIVE' and fraction(a['conditional']['lo']) > hi:
            a['reason'] = 'PRICE_MODEL_CONDITIONAL'
        elif a['reason'] == 'ACTIVE' and a['allocation'] == aid:
            a['reason'] = 'MODEL_INCUMBENT_CONDITIONAL'
