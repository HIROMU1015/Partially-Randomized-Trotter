"""Pure H-chain wave decisions and the translation from round packets to offers."""
from collections import defaultdict
from fractions import Fraction

from .rpe_hchain_adaptive_scope import family_key, kappa_frontier, physical_schedule
from .rpe_hchain_determination import phase1_wave
from .rpe_hchain_price_wave import decide_price_groups
from .rpe_phase1_screening import plan_checks
from .rpe_phase2_decision import allocation_id
from .rpe_scaled_shots import EPSILON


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


def screen(cases, rows, state, paths, upper):
    """Read an exact upper endpoint only for a terminal proof which uses it."""
    checks = list(completed_checks(state.get('decisions', ())))
    proofs = {a['allocation'] for a, _ in checks if a['kind'] == 'TERMINAL'}
    for row in rows:
        for a in row.get('allocations', ()):
            if a['status'] == 'INCONCLUSIVE' and allocation_id(dict(
                    a, configuration_id=row['configuration_id'])) in proofs:
                a['MSE_upper'] = upper(a['job'])
    current = {(x['physical_id'], x['axis']): x for x in state.get('direct', ())}
    settings = state['round']['hchain']['phase1_screening']
    return plan_checks(cases, rows, current, checks, actions=settings['actions'], paths=paths,
                       threshold=Fraction(EPSILON)**2)


def frontier(cases, rows, current, adaptive, scope):
    """Use the ordinary comparison and κ policies, without publishing a new wave."""
    indexed = {c['id']: dict(c, M=c.get('M', len(c['rounds'])-1)) for c in cases}
    groups, projected = phase1_wave(indexed, rows, current)
    prices = decide_price_groups({k:v for k,v in indexed.items() if v['method']=='PR_DF'}, rows, current)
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
        key = planner.answers.offer(request, priority=rank, dependencies=dependencies)
        if cache is not None and key in planner.answers.pending:
            cache.put({checksum: base64.b64encode(raw).decode()})
        for cell, index in targets:
            keys[cell, index].append(key)
    return keys
