"""Pure fixed-provider case mapping; safe to load beside a pinned scientific provider."""
from copy import deepcopy
from fractions import Fraction
from functools import lru_cache
import hashlib
from pathlib import Path


H4_SIGNAL_ADAPTER_FILES = tuple('src/trottertracks/'+name+'.py' for name in (
    'rpe_h4_raw_inputs', 'rpe_hchain_mapper', 'rpe_q3_evaluation', 'pr_rpe_signal_provider',
    'pr_rpe_signal_plan', 'pr_rpe_rmse', 'pr_df_descriptor_extension', 'pr_df_max_width', 'rpe_scope_map',
    'baseline_signal_numerics', 'baseline_signal_pipeline', 'pf_pr_rpe_pipeline',
    'r_price_phase1_science', 'r_price_phase1_runner', 'rpe_df_closure_screening', 'h4_pr_rmse_completion',
    'h4_pr_m1_rmse', 'pr_rpe_power_mean', 'h4_df10_rpe_connection', 'h4_df10_rpe_batch_provider',
    'h6_df19_rpe_d2', 'h4_four_method_screen')
) + ('src/trotterlib/rte.py',)


@lru_cache(maxsize=8)
def adapter_capability_files(root, *, mapper=False, price=False, h4_raw=False, lowering=False, validate=False,
                             signal_backend=False, early_signal=False, shared_signal_primitives=False, price_policy=False):
    """The few new transport dependencies, for ordinary fixed adapter binding."""
    names = ['scripts/run_rpe_hchain_preparation.py']
    version_source = 'src/trottertracks/rpe_hchain_science_versions.py'
    if (Path(root)/version_source).is_file():
        names.append(version_source)
    if mapper or h4_raw:names.append('src/trottertracks/rpe_hchain_mapper.py')
    if price:
        names.append('src/trottertracks/rpe_hchain_adaptive_price.py')
        if price_policy:
            names.append('src/trottertracks/rpe_price_policy.py')
    if lowering:names.append('src/trottertracks/rpe_hchain_price_lowering.py')
    if validate:
        names.extend(('src/trottertracks/rpe_hchain_preparation_validation.py',
                      'src/trottertracks/rpe_q3_evaluation.py'))
    if h4_raw:
        names.extend(H4_SIGNAL_ADAPTER_FILES)
    if signal_backend:
        names.append('src/trottertracks/rpe_hchain_signal.py')
    if early_signal:
        names.append('src/trottertracks/rpe_hchain_signal_startup.py')
    if shared_signal_primitives:
        names.append('src/trottertracks/rpe_hchain_signal_primitives.py')
    return {name:hashlib.sha256((Path(root)/name).read_bytes()).hexdigest() for name in dict.fromkeys(names)}


def _frac(value):
    if isinstance(value, dict):
        return Fraction(value['numerator'], value['denominator'])
    return Fraction(value)


def family_key(case):
    return case['formula'], case['prefix'], _frac(case['width_over_h']), case.get('K'), case.get('M')


def shorter_case(case, M, binding, digest):
    """Give the prefix its own Q3 identity while keeping every physical leaf."""
    row = dict(case, M=M, rounds=case['rounds'][:M + 1])
    row.pop('id', None)
    return dict(row, id=digest(dict(binding=binding, case=row)))


def horizon_cases(scope, cases, binding, digest):
    """Expand the fixed maximum schedules into their requested shorter cases."""
    if scope.get('explicit_horizon_ids') is True:
        # The old H2 search stored an explicit horizon even on its longest
        # candidate. Use the same identity to retain its exact Q3 evidence.
        return [shorter_case(case, M, binding, digest) for case in cases
                for M in scope.get('horizons', [scope['M']])]
    if 'horizons' not in scope:
        return cases
    shorter = [M for M in scope['horizons'] if M < scope['M']]
    return [*cases, *(shorter_case(case, M, binding, digest) for case in cases for M in shorter)]


def physical_schedule(case):
    return tuple(cell['id'] for cell in case['rounds'])


def encode(value):
    value = _frac(value)
    return dict(numerator=value.numerator, denominator=value.denominator)


def mapped_case(plan, seed, kappa, worker, lambdas):
    """Extend only κ through the provider's original exact physical mapper."""
    kappa = _frac(kappa)
    if seed['method'] != 'PR_DF' or kappa <= 0 or (kappa * 10).denominator != 1:
        raise ValueError('Adaptive κ must be a positive exact decimal tenth')
    limit = plan['scope'].get('maximum_kappa')
    if limit is not None and kappa > _frac(limit):
        raise ValueError('Adaptive κ exceeds the fixed PLAN limit')
    row = {k: deepcopy(v) for k, v in seed.items() if k not in ('rounds', 'id')}
    row['kappa'] = encode(kappa)
    scope = plan['scope']
    if 'horizons' in scope and 'M' in row:
        if row['M'] not in scope['horizons']:
            raise ValueError('Adaptive case horizon differs from the fixed PLAN')
        scope = dict(scope, M=row['M'])
    row['rounds'] = list(worker.rounds(scope, row, _frac(lambdas[str(row['prefix'])])))
    row['id'] = worker.digest({'binding': plan['binding'], 'case': row})
    return row


def mapper_from_startup(plan, state, worker):
    """Export exact lambda values from an already identity-checked startup.

    No independent numerical calculation is done by the adaptive selector.
    """
    prefixes = {c['prefix'] for c in plan['cases'] if c['method'] == 'PR_DF'}
    mapping = {str(prefix): encode(state.lambdas[prefix]) for prefix in sorted(prefixes)}
    verify_mapper(plan, worker, mapping)
    return mapping


def verify_mapper(plan, worker, mapping):
    if not isinstance(mapping, dict):
        raise ValueError('Adaptive H-chain scope requires fixed exact mapper metadata')
    for case in plan['cases']:
        if case['method'] != 'PR_DF':
            continue
        if mapped_case(plan, case, case['kappa'], worker, mapping) != case:
            raise ValueError('Adaptive mapper does not reproduce the fixed seed case')


def restore_worker_cases(packet, state, worker):
    """Rederive every additional signal cell from the verified worker state."""
    extra = packet.get('adaptive_cases', [])
    if not extra:
        return state.cases
    original = {family_key(c): c for c in state.cases if c['method'] == 'PR_DF'}
    lambdas = {str(p): encode(v) for p, v in state.lambdas.items()}
    checked = []
    for case in extra:
        key = family_key(case)
        seed = original.get(key)
        horizons = packet['scope'].get('horizons')
        if horizons is None and packet['scope'].get('explicit_horizon_ids') is True:
            horizons = (packet['scope']['M'],)
        if seed is None and horizons is not None and case.get('M') in horizons:
            base = original.get((*key[:-1], None))
            if base is not None:
                seed = shorter_case(base, case['M'], packet['binding'], worker.digest)
        if seed is None or mapped_case(packet, seed, case['kappa'], worker, lambdas) != case:
            raise ValueError('Adaptive case differs from the fixed provider family or mapper')
        checked.append(case)
    return [*state.cases, *checked]
