"""Replay exploratory PR-DF decisions from saved Q3 classifications and unit prices."""
from collections import Counter, defaultdict

from . import rpe_method_optimizer as opt
from .rpe_hchain_adaptive_scope import _kappa_grid_blockers, kappa_frontier
from .rpe_hchain_mapper import family_key
from .rpe_kappa_schedule import _frac
from .rpe_scaled_shots import exploratory_order, exploratory_verdict, own_grid_prune_reason

UNRESOLVED = frozenset({'PENDING', 'INPUT_WAITING', 'TECHNICAL_HOLD', 'IN_PROGRESS', 'UNKNOWN', 'INCONCLUSIVE'})


def allocation_cost(allocation, prices):
    """Exact known contribution and the physical axes whose unit price is missing."""
    nx, ny = allocation['N_X'], allocation['N_Y']
    if len(nx) != len(ny) or len(prices) != 2 * len(nx):
        raise ValueError('Shot allocation differs from the registered round axes')
    vector = opt.interleave(nx, ny)
    if any(type(n) is not int or n < 0 for n in vector):
        raise ValueError('Invalid shot count')
    missing = {axis for n, (axis, price) in zip(vector, prices) if n and price is None}
    lower = opt.cost(vector, [0 if price is None else price for _, price in prices])
    return lower, missing


def replay_grid(row, prices, *, baseline=False):
    """Compare the same accepted allocations; an unresolved price has a zero lower bound."""
    allocations, candidates = [], []
    for original in row['allocations']:
        allocation = dict(original)
        lower, missing = (None, set()) if prices is None else allocation_cost(allocation, prices)
        cost = None if missing else lower
        if baseline and cost != (None if allocation['cost'] is None else _frac(allocation['cost'])):
            raise ValueError(f"Old allocation cost differs: {row['configuration_id']}, k={allocation['smallest_grid_k']}")
        allocation['cost'] = cost
        allocations.append(allocation)
        k = allocation['smallest_grid_k']
        if allocation['status'] == opt.PASS and k is not None:
            candidates.append((allocation, lower, missing))
    out = dict(row, allocations=allocations)
    # A fixed nonnegative scaled grid orders shots component by component. This also
    # fixes the cheapest accepted grid vector if some common unit prices are missing.
    chosen = min(candidates, key=lambda x: (x[0]['smallest_grid_k'], x[0]['N_X'], x[0]['N_Y']), default=None)
    if chosen:
        for allocation, _, _ in candidates:
            for axis in ('N_X', 'N_Y'):
                if any(a>b for a,b in zip(chosen[0][axis],allocation[axis],strict=True)):
                    raise ValueError('Incomparable accepted allocations require separate cost intervals')
    best = chosen[0] if chosen and chosen[0]['cost'] is not None else None
    out['best'] = best
    blockers = _kappa_grid_blockers(out, UNRESOLVED)
    status = exploratory_verdict(best, chosen, blockers, (row.get('adaptive_shots') or {}).get('wait'))
    if row.get('closure_screening_best') or row.get('adaptive_cost_lower_bound') is not None:
        raise ValueError('Replay needs the recorded closure or method-cutoff input for this grid')
    out.update(minimum_status=status, unresolved_competitors=len(blockers))
    cutoff = Counter()
    for a in allocations:
        if a['status']=='COST_PRUNED':
            reason = a.get('reason')
            if chosen is None or reason != own_grid_prune_reason(
                    a['smallest_grid_k'], a['cost'], chosen[0]['smallest_grid_k'], best):
                raise ValueError('Cannot reproduce recorded grid cost exclusion')
            for axis in ('N_X','N_Y'):
                if any(x<y for x,y in zip(a[axis],chosen[0][axis],strict=True)):
                    raise ValueError('Grid exclusion conflicts with accepted shot counts')
            cutoff[reason] += 1
    if baseline:
        saved = row.get('best')
        if (saved is None) != (best is None) or (saved is not None and
                (_frac(saved['cost']),saved['N_X'],saved['N_Y']) != (best['cost'],best['N_X'],best['N_Y'])):
            raise ValueError(f"Old winner differs: {row['configuration_id']}")
        if (status,len(blockers)) != (row['minimum_status'], row['unresolved_competitors']):
            raise ValueError(f"Old cutoff differs: {row['configuration_id']}")
    return out, (chosen[1], chosen[2]) if chosen else (None,set()), cutoff


def replay_kappa_settings(snapshot):
    from .rpe_pbs_paths import adaptive_kappa_percent
    if 'adaptive_kappa_rules' in snapshot or 'adaptive_kappa_activations' in snapshot:
        rules = snapshot.get('adaptive_kappa_rules', {})
        activations = snapshot.get('adaptive_kappa_activations', {})
        owners = rules.keys() | activations.keys()
        owner = snapshot.get('partition_owner')
        if owner is None and len(owners) == 1:
            owner, = owners
        if owner not in owners:
            raise ValueError('Expected a single partition_owner for κ replay')
        rule = rules.get(owner)
        if rule is None and owner in activations:
            raise ValueError('Missing κ rule for activated partition')
        snapshot = dict(adaptive_kappa_activation=activations.get(owner, {}))
        if rule is not None:
            snapshot['adaptive_kappa_rule'] = rule
    activation = snapshot.get('adaptive_kappa_activation', {})
    return dict(relative_percent=adaptive_kappa_percent(snapshot),
                prior_waves=activation.get('prior_waves', 0),
                extra_ids=set(activation.get('extra_case_ids', ())))


def comparison_rows(rows, extra_ids):
    # The full logical case list and wave membership remain available for
    # historical proposals. Retired acceptances are preservation-only.
    return [r for r in rows if r['configuration_id'] not in extra_ids] if extra_ids else rows


def replay_decisions(cases, aliases, rows, *, relative_percent=None, extra_ids=()):
    """Run the same method/horizon shortlist and κ selector used by the controller."""
    rows = comparison_rows(rows, extra_ids)
    order = exploratory_order((r['best']['cost'],r['M'],r['configuration_id']) for r in rows if r.get('best'))
    frontier = kappa_frontier([c for c in cases if c['id'] not in extra_ids],
                              {'PR_DF': {'by_configuration':rows}}, aliases, relative_percent=relative_percent)
    return order, frontier


def wave_choices(cases, waves, aliases, rows, *, relative_percent=None, prior_waves=0, extra_ids=()):
    """Re-run the selector at each observed expansion, using only its then-existing κ points.

    The caller supplies a fixed snapshot of evaluation evidence. This is a retrospective
    prefix comparison and does not infer outcomes for counterfactual, unobserved points.
    """
    added = {cid for wave in waves for cid in wave}
    indexed = defaultdict(list)
    by_id = {c['id']: c for c in cases}
    for case in cases:
        if case['id'] not in added:
            indexed[family_key(case)].append(case)
    results = {'PR_DF': {'by_configuration': rows}}
    choices = []
    for number, wave in enumerate(waves):
        families = defaultdict(list)
        for cid in wave:
            case = by_id[cid]
            families[family_key(case)].append(case)
        for family, new in families.items():
            previous = {p['id'] for p in indexed[family]}
            if previous.intersection(c['id'] for c in new):
                raise ValueError('Duplicate κ point in recorded waves')
            # The switch takes effect only after the last legacy wave.
            active = number >= prior_waves
            prefix = [c for c in indexed[family] if not active or c['id'] not in extra_ids]
            decision, = kappa_frontier(prefix, results, aliases,
                                       relative_percent=relative_percent if active else None)
            choices.append(dict(wave=number, family=family,
                                recorded=[str(_frac(c['kappa'])) for c in new],
                                proposed=decision['next'], status=decision['status']))
            indexed[family].extend(new)
    return choices


def replay_snapshot(snapshot):
    """Verify a saved exploratory snapshot first, then evaluate its revised axis prices."""
    cases, aliases = snapshot['cases'], snapshot['aliases']
    rule = replay_kappa_settings(snapshot)
    rows = comparison_rows(snapshot['rows'], rule['extra_ids'])

    def evaluate(prices, *, baseline):
        evaluated = []
        intervals = {}
        cutoffs = Counter()
        for row in rows:
            cid = row['configuration_id']
            entries = prices.get(cid)
            units = (None if entries is None else
                     [((pid, axis), None if v is None else _frac(v)) for pid, axis, v in entries])
            candidate, (lower, missing), counts = replay_grid(row, units, baseline=baseline)
            evaluated.append(candidate)
            cutoffs.update(counts)
            if lower is not None:
                intervals[cid] = dict(lower=str(lower), upper=None if missing else str(lower),
                                      missing_axes=sorted(missing))
        order, frontier = replay_decisions(cases, aliases, evaluated, relative_percent=rule['relative_percent'],
                                           extra_ids=rule['extra_ids'])
        order = [dict(item, cost=str(item['cost'])) for item in order]
        history = wave_choices(cases, snapshot['waves'], aliases, evaluated, **rule)
        return dict(order=order, frontier=frontier, history=history, intervals=intervals, cutoffs=dict(cutoffs))

    for prices in (snapshot['old_prices'], snapshot['revised_prices']):
        for entries in prices.values():
            for i, (pid, axis, value) in enumerate(entries):
                if axis != ('X', 'Y')[i % 2] or (i % 2 and entries[i - 1][0] != pid):
                    raise ValueError('Price axes must be ordered X/Y for each physical round')
                if value is not None and (isinstance(value, (bool, float)) or _frac(value) <= 0):
                    raise ValueError('Expected an exact positive unit price')
    before, after = snapshot['old_prices'], snapshot['revised_prices']
    if before.keys() != after.keys() or any(
            [p[:2] for p in before[cid]] != [p[:2] for p in after[cid]] for cid in before):
        raise ValueError('Price revisions must preserve historical registration and axis identities')
    old = evaluate(snapshot['old_prices'], baseline=True)
    if old['order'] != snapshot['order'] or old['frontier'] != snapshot['frontier']:
        raise ValueError('Old shortlist or κ frontier differs from the saved report')
    for entry in old['history']:
        if set(entry['recorded']) != {p['kappa'] for p in entry['proposed']}:
            raise ValueError(f"Old κ choice differs at wave {entry['wave']}")
    return old, evaluate(snapshot['revised_prices'], baseline=False)


def decision_changes(old, revised, cases, aliases):
    """Compare resolved shortlists, bound possible challengers and locate divergent κ choices."""
    def leaders(order):
        winners = {}
        for row in order:
            for key in ('all', str(row['M'])):
                values = winners.setdefault(key, [])
                if not values or values[0]['cost'] == row['cost']:
                    values.append(row)
        return winners

    horizons = {row['configuration_id']: str(row['M']) for row in old['order']}
    winners = leaders(revised['order'])
    missing = {cid: v for cid, v in revised['intervals'].items() if v['upper'] is None}
    challenges = {}
    for key in sorted(set(leaders(old['order'])) | set(winners)):
        incumbent = winners.get(key, [])
        challenges[key] = sorted(cid for cid, interval in missing.items()
                                 if (key == 'all' or horizons.get(cid) == key)
                                 and (not incumbent or _frac(interval['lower']) <= _frac(incumbent[0]['cost'])))
    ordered = [v['configuration_id'] for v in revised['order']]
    new_ranks = {cid: i for i, cid in enumerate(ordered, 1)}
    comparable = (r['configuration_id'] for r in old['order'] if r['configuration_id'] in new_ranks)
    ranks = {cid: [i, new_ranks[cid]] for i, cid in enumerate(comparable, 1) if i != new_ranks[cid]}
    families = defaultdict(set)
    for c in cases:
        cid = aliases.get(c['id'], c['id'])
        if cid in missing:
            families[family_key(c)].add(cid)
    history = [dict(original=a, revised=b) for a, b in zip(old['history'], revised['history'], strict=True)
               if a['proposed'] != b['proposed'] or a['status'] != b['status']]
    changed_frontiers = [dict(original=a, revised=b) for a,b in zip(old['frontier'], revised['frontier'], strict=True)
                         if a['status'] != b['status'] or a['next'] != b['next']]
    return dict(old_leaders=leaders(old['order']), resolved_leaders=winners, possible_challengers=challenges,
                rank_changes=ranks, unresolved_ranks=sorted(missing), frontier_changes=changed_frontiers,
                history_changes=history, incomplete_price_families=[
                    dict(family=key, candidates=sorted(ids)) for key, ids in sorted(families.items())])
