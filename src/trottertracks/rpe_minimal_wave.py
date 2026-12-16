"""Pure H-chain wave decisions and the translation from round packets to offers."""
from collections import defaultdict
from fractions import Fraction

from .rpe_hchain_adaptive_scope import family_key, kappa_frontier, physical_schedule
from .rpe_hchain_determination import FAIL, phase1_wave
from .rpe_hchain_price_wave import decide_price_groups
from .rpe_minimal_screen import comparison_group
from .rpe_phase1_screening import TERMINAL, VERSION, check_action, plan_checks, terminal_failed
from .rpe_phase2_decision import allocation_id
from .rpe_scaled_shots import EPSILON, allocation_menu


class TerminalAllFail:
    """A transient projection of accepted checks on the current RUN's fixed grid."""
    def __init__(self, loop):
        self.loop = loop
        self.policy = loop.state['problem']['search']['scaled_shots']
        self.grids = {}
        self.proofs = {}
        # SameR replaces imported prices. Keep their signal binding, not the price.
        self.signals = {cid:p['signal_packet_sha256'] for cid,p in loop.state['prices'].items()
                        if 'signal_packet_sha256' in p}
        self.failed = set()
        self.initial = True

    def update(self, changed, additions):
        loop = self.loop
        touched = {cid for method,cid in changed if not method.startswith('PREPARATION:')}
        for proof in loop.state['decisions'] if self.initial else additions:
            if 'terminal_version' not in proof:
                continue
            source = proof.get('source') or {}
            cid = source.get('configuration_id')
            if cid and proof.get('allocation'):
                self.proofs[proof['allocation']] = proof
                touched.add(cid)
        if not touched:
            return set()
        rows = loop.search.allocations
        before = self.failed.intersection(touched)
        after = set()
        for cid in touched:
            try:
                if cid in rows and self.covered(cid, rows[cid]):
                    after.add(cid)
            except (KeyError, ValueError, TypeError, ArithmeticError, OSError):
                # A missing binding cannot certify this grid. Independent checks
                # still see the original Q3 rows and enforce their own invariants.
                continue
        self.initial = False
        self.failed.difference_update(before)
        self.failed.update(after)
        return before ^ after

    def covered(self, cid, row, *, known_only=False):
        precision = getattr(self.loop, 'precision', None)
        refined = bool(precision and any(a.get('job') in precision.overrides
                                        for a in row.get('allocations', ())))
        expected = 'NO_GRID_POINT_MEETS_LIMIT' if known_only else 'NO_CONFIRMED_GRID_POINT'
        if ((row.get('minimum_status') != expected and not (
                refined and row.get('minimum_status') == 'NO_GRID_POINT_MEETS_LIMIT')) or row.get('best')
                or row.get('execution_hold') or row.get('technical_recovery_only')
                or (row.get('adaptive_shots') or {}).get('wait')):
            return False
        loop = self.loop
        case = loop.cases[cid]
        m = len(case['rounds']) - 1
        if m not in self.grids:
            self.grids[m] = set(allocation_menu(m, self.policy))
        grid = self.grids[m]
        allocations = row['allocations']
        if (len(allocations) != len(grid) or row['configuration_id'] != cid
                or {tuple(a['vector']) for a in allocations} != grid):
            return False
        signal = loop.state.get('entries', {}).get(cid, {}).get('signal_packet_sha256', self.signals.get(cid))
        seen = refined or known_only
        for a in allocations:
            if (a.get('conflicting_results') or a.get('smallest_grid_k') is None
                    or any(type(n) is not int for axis in ('N_X', 'N_Y') for n in a[axis])
                    or tuple(a['N_X']) != tuple(a['vector'][::2]) or tuple(a['N_Y']) != tuple(a['vector'][1::2])):
                return False
            if known_only:
                from .rpe_scaled_shots import TERMINAL_MSE_PRUNED
                floor = loop.state['terminal_minima'].get(cid, 1)
                if (a['status'] == TERMINAL_MSE_PRUNED and a.get('reason') == 'TERMINAL_SHOT_FLOOR'
                        and a.get('minimum_terminal_shots') == floor and a['vector'][-1] < floor):
                    continue
                job = loop.answers.rows.get(a.get('job'), {})
                status = job.get('outcome_status')
                if precision and status == 'INCONCLUSIVE':
                    status = precision.overrides.get(a['job'], status)
                if (status != FAIL or job.get('configuration_id') != cid
                        or job.get('kind') != case['method'] or job['N_X'] != a['N_X'] or job['N_Y'] != a['N_Y']):
                    return False
            if a['status'] == FAIL:
                continue
            if known_only or a['status'] != 'INCONCLUSIVE':
                return False
            job = loop.answers.rows[a['job']]
            aid = allocation_id(dict(a, configuration_id=cid))
            proof = self.proofs.get(aid)
            if (not proof or job['configuration_id'] != cid or job['outcome_status'] != 'INCONCLUSIVE'
                    or job['kind'] != case['method'] or allocation_id(job) != aid):
                return False
            # The accepting worker checks the Q3 identity and physical rounds
            # against this PLAN. Never use a receipt as its own signal reference.
            import rpe_hchain_q3 as q3
            source = proof['source']
            if not signal:
                # Only inherited, unpriced grids may lack both in-memory links.
                # Recover their original Q3 reference at most once per grid.
                from pathlib import Path
                from .rpe_minimal_import import scientific_key
                from .rpe_minimal_store import read
                request = read(Path(job['directory'])/'REQUEST.json')
                if scientific_key(request) != a['job'] or request['route']['binding'] != loop.plan['binding']:
                    return False
                signal = request['route']['configurations'][cid]['signal_packet']['sha256']
                self.signals[cid] = signal
            if (not signal or source['signal_packet_sha256'] != signal or source['configuration_id'] != cid
                    or source['source_job'] != loop.plan['owner'] or source['view_commit'] != q3.RISK_COMMIT
                    or source['route'] != q3.KIND or source['evaluator'] != 'rpe_total_risk'
                    or proof['evaluator'] != VERSION or proof['terminal_version'] != TERMINAL):
                return False
            action = check_action(dict(job, allocation=aid), 'TERMINAL', terminal_version=TERMINAL)
            if (action['id'] != proof['request_id']
                    or not terminal_failed(proof, a['status'], loop.upper(a['job']), Fraction(EPSILON)**2)):
                return False
            seen = True
        return seen


def aliases(cases, adaptive):
    by_id = {c['id']: c for c in cases}
    protected = set(adaptive.get('protected_seed_ids') or ())
    retired = set((adaptive.get('adaptive_kappa_activation') or {}).get('extra_case_ids', ()))
    owners, result = {}, {}
    for cid in [*(adaptive.get('protected_seed_ids') or ()), *by_id]:
        c = by_id[cid]
        if c['method'] != 'PR_DF' or cid in retired:
            continue
        owner = owners.setdefault((family_key(c), physical_schedule(c)), cid)
        if cid != owner and cid not in protected:
            result[cid] = owner
    return result


def completed_checks(decisions):
    for item in decisions:
        if 'terminal_version' in item:
            yield dict(kind='TERMINAL', allocation=item['allocation']), item
        elif 'rounds' in item:
            yield dict(kind='STRICT_CLOSURE', allocation=item['allocation'], rounds=list(item['rounds']),
                       physical_rounds=[r['physical_id'] for r in item['rounds'].values()]), item


def price_cohorts(cases, rows, state, frontier, *, all_failed=()):
    """Only PR_DF requests P4. Use the selection frontier, never a P4-only projection."""
    from .rpe_hchain_determination import PASS, TERMINAL
    from .rpe_schedule_search import KAPPA_FAMILY_CLOSED

    complete, waiting = set(), set()
    for group, status in frontier:
        (complete if status in KAPPA_FAMILY_CLOSED else waiting).add(group)
    complete -= waiting
    # A registered price already suffices for ordinary selection. Requiring
    # final P4 here would deadlock the transition to direct confirmation.
    for row in rows:
        cid = row['configuration_id']
        case = cases[cid]
        group = comparison_group(case)
        if group not in complete or cid in all_failed:
            continue
        allocations = row.get('allocations', ())
        if (not allocations or row.get('execution_hold') or row.get('technical_recovery_only')
                or (row.get('adaptive_shots') or {}).get('wait')
                or any(a['status'] not in TERMINAL or
                       (a['status'] in (PASS, 'INCONCLUSIVE') and a.get('cost') is None
                        and cid not in state['prices']) for a in allocations)):
            complete.discard(group)
    return complete


def screen(cases, rows, state, paths, upper, price_groups=None, *, refined=(), ceilings=None):
    """Read an exact upper endpoint only for a terminal proof which uses it."""
    checks = list(completed_checks(state.get('decisions', ())))
    if refined:
        checks = [(a,p) for a,p in checks if a['kind'] != 'TERMINAL' or a['allocation'] not in refined]
    proofs = {a['allocation'] for a, _ in checks if a['kind'] == 'TERMINAL'}
    unavailable = set()
    for row in rows:
        for a in row.get('allocations', ()):
            if a['status'] != 'INCONCLUSIVE':
                continue
            aid = allocation_id(dict(a, configuration_id=row['configuration_id']))
            if aid in proofs:
                try:
                    a['MSE_upper'] = upper(a['job'])
                except (KeyError, OSError):
                    unavailable.add(aid)
    if unavailable:
        checks = [(a, proof) for a, proof in checks
                  if a['kind'] != 'TERMINAL' or a['allocation'] not in unavailable]
    current = {(x['physical_id'], x['axis']): x for x in state.get('direct', ())}
    settings = state['round']['hchain']['phase1_screening']
    return plan_checks(cases, rows, current, checks, actions=settings['actions'], paths=paths,
                       threshold=Fraction(EPSILON)**2, price_cohorts=price_groups, cohort=comparison_group,
                       ceilings=ceilings)


def grid_exclusions(plan, policy, cases, minima):
    """Missing results remain pending unless the fixed terminal grid proves infeasibility."""
    from .rpe_price_policy import fraction
    from .rpe_q3_evaluation import terminal_shot_minimum
    from .rpe_scaled_shots import fixed_grid_start

    if (not policy.get('grid') or policy.get('compare_paper') or policy.get('adaptive_bounds')
            or policy.get('adaptive_boundaries') or not plan.get('terminal_shot_floor')):
        return {}
    # The compact import retains individual floors only for series with Q3.
    # For a physical signal |Re*Im| <= 1/2, the capped noise term is always
    # 1/2. Evaluate this common bound once per horizon, without reading signals.
    h = float(fraction(plan['scope']['h']))
    by_m, excluded = {}, {}
    for c in cases:
        if c['method'] != 'PR_DF':
            continue
        m, cid = len(c['rounds']) - 1, c['id']
        if m not in by_m:
            minimum = terminal_shot_minimum(m, h, EPSILON, dict(real=0, imag=0))
            by_m[m] = fixed_grid_start(dict(M=m, terminal_shot_minimum=minimum), policy)[0]
        start = by_m[m]
        if cid in minima:
            start = fixed_grid_start(dict(M=m, terminal_shot_minimum=minima[cid]), policy)[0]
        if start == float('inf'):
            excluded[cid] = dict(configuration_id=cid, minimum_status='NO_GRID_POINT_MEETS_LIMIT')
    return excluded


def kappa_rows(plan, indexed, rows, current, excluded, *, projected=None, all_failed=()):
    """Independent screening supplies evidence to checks, not replacement selection rows."""
    if (plan.get('phase2_policy') or {}).get('mode') == 'APPLY':
        if projected is None:
            _, projected = phase1_wave(indexed, rows, current)
        rows = projected
    elif all_failed:
        rows = [dict(configuration_id=r['configuration_id'], minimum_status='NO_GRID_POINT_MEETS_LIMIT')
                if r['configuration_id'] in all_failed else r for r in rows]
    if not excluded:
        return rows
    present = {r['configuration_id'] for r in rows}
    return rows + [r for cid, r in excluded.items() if cid not in present]


def frontier(cases, rows, current, adaptive, scope, *, state=None):
    """Use the ordinary comparison and κ policies, without publishing a new wave."""
    indexed = {c['id']: dict(c, M=c.get('M', len(c['rounds'])-1)) for c in cases}
    groups, projected = phase1_wave(indexed, rows, current)
    state = state or {}
    plan = state.get('plan', {})
    policy = state.get('problem', {}).get('search', {}).get('scaled_shots', {})
    excluded = grid_exclusions(plan, policy, cases, state.get('terminal_minima', {}))
    projected = kappa_rows(plan, indexed, rows, current, excluded, projected=projected)
    prices = decide_price_groups({k:v for k,v in indexed.items() if v['method']=='PR_DF'}, rows, current,
                                 cohort=comparison_group)
    rule = adaptive.get('adaptive_kappa_rule') or {}
    maximum = scope.get('maximum_kappa')
    retired = set((adaptive.get('adaptive_kappa_activation') or {}).get('extra_case_ids', ()))
    active = [c for c in cases if c['id'] not in retired]
    following = kappa_frontier(active, dict(PR_DF=dict(by_configuration=projected)), aliases(cases, adaptive),
                               maximum=Fraction(str(maximum)) if maximum is not None else None,
                               relative_percent=rule.get('relative_percent'))
    return groups, prices, following


def prepare(planner, plan, ordered_batches, *, cache=None, adapter_root=None):
    """Translate already selected round batches. A replay never writes input packets."""
    import base64
    from run_rpe_hchain_round import preparation_packet, dispatch_preparation_order
    from run_rpe_hchain_preparation import preparation_request
    settings = planner.state['round']['hchain']
    keys = defaultdict(list)
    for priority, batch, dependencies in ordered_batches:
        packet, stage, targets, raw, checksum = preparation_packet(plan, batch)
        request = preparation_request(packet, checksum, stage, targets, source=settings['provider_source'],
                                      adapter_root=adapter_root, assets=settings['assets'], fixed_plan_sha256=settings['plan']['sha256'],
                                      spectral_signals=settings.get('spectral_signals', False),
                                      openblas_coretype=settings.get('openblas_coretype'))
        kind = 'signal' if stage == 'signal' else 'price'
        rank = dispatch_preparation_order(kind, batch[0][1], priority)
        if cache is not None:
            cache.put({checksum: base64.b64encode(raw).decode()})
            cache.publish()
        key = planner.answers.offer(request, priority=rank, dependencies=dependencies)
        for cell, index in targets:
            keys[cell, index].append(key)
    return keys
