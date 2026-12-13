"""Wave-boundary handoff from a fixed shot grid to method/horizon determination."""
from collections import Counter, defaultdict
import hashlib
import json
import sqlite3

from .rpe_df_closure_screening import confirmation_rounds
from .rpe_hchain_price_wave import PASS, shot_weights
from .rpe_price_policy import cost_interval, fraction

FAIL = 'MODEL_BOUND_EXCEEDS_ADOPTED_THRESHOLD'
TERMINAL = {PASS, FAIL, 'INCONCLUSIVE', 'COST_PRUNED', 'INCONCLUSIVE_AT_MAX_PRECISION', 'PHASE2_MSE_FAIL'}
QUIESCENT = 'QUIESCENT_EXCEPT_INCONCLUSIVE'


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def price_inputs(current, minimum_direct_paths=0):
    intervals, points = {}, {}
    for key, record in current.items():
        if (record['stage'] == 'P1' or (record['stage']=='P4' and
                record.get('basis', {}).get('paths', 0) < minimum_direct_paths)):
            intervals[key] = (0, None)
            continue
        intervals[key] = (fraction(record['lo']), None if record['hi'] is None else fraction(record['hi']))
        if record.get('point') is not None:
            points[key] = fraction(record['point'])
    return intervals, points


def wave_price_inputs(current, minimum_direct_paths=0):
    intervals, points = price_inputs(current)
    decisive = intervals
    if minimum_direct_paths:
        decisive = dict(intervals)
        for key, record in current.items():
            if record['stage']=='P4' and record.get('basis', {}).get('paths', 0)<minimum_direct_paths:
                decisive[key] = (0, None)
    return intervals, points, decisive


def allocation_summary(case, allocation, intervals, points, closure):
    weights = list(shot_weights(case, allocation))
    lo, hi = cost_interval(weights, intervals)
    priced = all(key in intervals for key, n in weights if n)
    point = (sum(points[key]*n for key, n in weights if n)
             if all(key in points for key, n in weights if n) else None)
    return dict(configuration_id=case['id'], N_X=allocation['N_X'], N_Y=allocation['N_Y'],
                k=allocation.get('smallest_grid_k'), mse=allocation['status'], closure=closure,
                lower=str(lo), upper=None if hi is None else str(hi), prices_present=priced,
                point=None if point is None else str(point))


def phase1_wave(cases, rows, current, *, historical_incumbents=None, minimum_direct_paths=0, inputs=None):
    intervals, points, decisions = inputs if inputs is not None else wave_price_inputs(current, minimum_direct_paths)
    decisive = {}
    entries, states, upper, projected = defaultdict(list), defaultdict(dict), {}, []
    indexed = {row['configuration_id']:row for row in rows}
    for cid, case in cases.items():
        key = case['method'] + '/' + str(case['M'])
        row = indexed.get(cid, {})
        allocations = row.get('allocations') or []
        settled = bool(allocations) and not (
            (row.get('adaptive_shots') or {}).get('wait') or row.get('execution_hold')
            or row.get('technical_recovery_only'))
        closure = (confirmation_rounds(case['M'], row.get('signal_closure') or {},
                                       row.get('closure_screening_rounds') or {}) if case['method']=='PR_DF' else {})
        for a in allocations:
            if a['status'] not in TERMINAL:
                settled = False
            if a['status'] not in (PASS, 'INCONCLUSIVE'):
                continue
            entry = allocation_summary(case, a, intervals, points, closure)
            entries[key].append(entry)
            settled &= entry['prices_present']
            lower, high = cost_interval(shot_weights(case, a), decisions)
            decisive[id(entry)] = lower
            if a['status'] == PASS and not closure and high is not None:
                rank = (high, cid, tuple(a['N_X']), tuple(a['N_Y']))
                if key not in upper or rank < upper[key][0]:
                    upper[key] = (rank, entry)
        states[key][cid] = QUIESCENT if settled else 'WAITING_FOR_INPUT_OR_WORK'

    groups = {}
    for key, configs in states.items():
        leader = upper.get(key)
        ceiling = leader[0][0] if leader else None
        shortlist, dominated, excluded = [], [], []
        contenders = defaultdict(list)
        for entry in entries[key]:
            lo = decisive[id(entry)]
            if entry['mse'] == 'INCONCLUSIVE' and ceiling is not None and lo >= ceiling:
                dominated.append(entry)
                continue
            if ceiling is None or lo <= ceiling:
                shortlist.append(entry)
            else:
                excluded.append(entry)
            contenders[entry['configuration_id']].append(entry)
        for cid, status in configs.items():
            if cid not in indexed:
                continue
            row = indexed[cid]
            if status != QUIESCENT:
                row = dict(row, determination_kappa=dict(status='PENDING', closure_screening_cost=None))
            else:
                eligible = [e for e in contenders[cid] if e['k'] is not None]
                priced = [fraction(e['point']) for e in eligible if e['point'] is not None]
                if eligible:
                    row = dict(row, determination_kappa=dict(status='PROVISIONAL_INCONCLUSIVE'
                        if any(e['mse']=='INCONCLUSIVE' for e in eligible) else 'PROVISIONAL_FEASIBLE',
                        closure_screening_cost=str(min(priced)) if priced else None))
                elif any(a['status']=='INCONCLUSIVE' for a in row.get('allocations', [])):
                    row = dict(row, determination_kappa=dict(status='DOMINATED_KAPPA_POINT',closure_screening_cost=None))
            projected.append(row)
        provisional = min((e for e in entries[key] if e['mse']==PASS and e['upper'] is not None),
                          key=lambda e: (fraction(e['upper']), e['configuration_id'], e['N_X'], e['N_Y']), default=None)
        incumbent_id = (historical_incumbents or {}).get(key)
        anchor = min((e for e in entries[key] if e['configuration_id']==incumbent_id and e['mse']==PASS),
                     key=lambda e:(e['k'] is None,e['k'],e['N_X'],e['N_Y']), default=None)
        payload = dict(incumbent=leader[1] if leader else None, provisional_incumbent=provisional,
                       historical_incumbent=anchor,
                       allocations=shortlist, eliminated_by_bound=excluded,
                       dominated_inconclusive=dominated, phase1_complete=all(s==QUIESCENT for s in configs.values()),
                       configuration_states=dict(Counter(configs.values())))
        groups[key] = dict(payload, version=digest(payload))
    return groups, projected


def record_wave(directory, policy_hash, groups):
    """Idempotent append per method/horizon and observed change, including reversions."""
    with sqlite3.connect(directory/'PHASE2_SHORTLIST.sqlite3') as db:
        db.execute('CREATE TABLE IF NOT EXISTS waves (number INTEGER PRIMARY KEY, policy TEXT, cohort TEXT, version TEXT, payload TEXT)')
        db.execute('BEGIN IMMEDIATE')
        for key, group in groups.items():
            previous = db.execute('SELECT version FROM waves WHERE policy=? AND cohort=? ORDER BY number DESC LIMIT 1',
                                  (policy_hash,key)).fetchone()
            if previous != (group['version'],):
                db.execute('INSERT INTO waves(policy,cohort,version,payload) VALUES(?,?,?,?)',
                           (policy_hash,key,group['version'], json.dumps(group, separators=(',',':'))))


def replay_phase1(snapshot, prices, current):
    from .rpe_hchain_adaptive_scope import kappa_frontier
    from .rpe_hchain_decision_replay import replay_kappa_settings
    cells = prices['cells']
    cases = {cid: dict(c, rounds=[cells[i] for i in c['rounds']]) for cid,c in prices['physical_cases'].items()}
    anchors = {f'PR_DF/{m}':cid for m,cid in prices.get('leaders',{}).items()}
    rule = replay_kappa_settings(snapshot)
    for cid in rule['extra_ids']:
        cases.pop(cid, None)
    groups, rows = phase1_wave(cases, snapshot['rows'], current,historical_incumbents=anchors)
    frontier = kappa_frontier([c for c in snapshot['cases'] if c['id'] not in rule['extra_ids']],
                              {'PR_DF':dict(by_configuration=rows)}, snapshot['aliases'],
                              relative_percent=rule['relative_percent'])
    apply_frontier(groups,frontier)
    return groups, frontier


def apply_frontier(groups, frontier):
    from .rpe_schedule_search import KAPPA_FAMILY_CLOSED
    open_families = Counter(f'PR_DF/{r["M"]}' for r in frontier
                            if r.get('M') is not None and r['status'] not in KAPPA_FAMILY_CLOSED)
    for key,g in groups.items():
        g['open_kappa_families'] = open_families[key]
        if key.startswith('PR_DF/') and frontier and 'relative_percent' in frontier[0]:
            g['adaptive_kappa_rule'] = dict(version=1, relative_percent=frontier[0]['relative_percent'])
        if open_families[key]:
            g['phase1_complete'] = False
        g['version'] = digest({k:v for k,v in g.items() if k!='version'})


def grid_geometry(cases, rows, aliases=None):
    from .rpe_hchain_mapper import family_key
    aliases=aliases or {}
    grids=defaultdict(list)
    for case in cases:
        if case['method']=='PR_DF':
            grids[family_key(case)].append(case['kappa'])
    shots={r['configuration_id']:[a['smallest_grid_k'] for a in r.get('allocations',[])
                                   if a.get('smallest_grid_k') is not None] for r in rows}
    return {c['id']:dict(kappa=c['kappa'], family_grid=grids[family_key(c)], shot_grid=shots[c['id']])
            for c in cases if c['method']=='PR_DF' and c['id'] not in aliases and c['id'] in shots}
