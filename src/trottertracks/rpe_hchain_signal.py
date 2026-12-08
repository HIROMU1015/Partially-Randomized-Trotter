"""Select a scoped signal implementation from the fixed inputs and PLAN."""
from collections.abc import MutableMapping
from functools import partial
import math
from types import SimpleNamespace


SIGNAL_MODES = ('auto', 'dense', 'state_vector')
SIGNAL_ENGINE_FILE = 'src/trottertracks/rpe_hchain_signal.py'
SIGNAL_PRIMITIVES_FILE = 'src/trottertracks/rpe_hchain_signal_primitives.py'
DEFAULT_SIGNAL_BACKEND = {'mode': 'auto', 'spectral_tail': False}
EARLY_SIGNAL_STARTUP = 'HCHAIN_SIGNAL_BEFORE_OPERATORS_V1'
LIVE_SIGNAL_STARTUP = 'HCHAIN_SIGNAL_BEFORE_OPERATORS_V2'
EARLY_SIGNAL_STARTUP_FILE = 'src/trottertracks/rpe_hchain_signal_startup.py'
FIXED_H68_SIGNAL_SOURCE = '9aa6d186b45201fda02178edd62e2a5d89cc8d7c'
SIGNAL_SNAPSHOT_FILES = {'H2': 'tol_only_snapshot.npz', 'H4': 'tol_only_snapshot.npz',
                         'H6': 'payload-bound/inputs/H6_snapshot.npz', 'H8': 'inputs/h8_input_snapshot.npz'}
# Limit of the frozen provider's native phase-cached action.
NATIVE_PHASE_CACHE_KEYS = 32


def signal_snapshot_file(plan, assets):
    name = SIGNAL_SNAPSHOT_FILES[plan['scope']['system']]
    if name not in assets.get('files', {}):
        raise ValueError('Early signal choice requires the declared fixed snapshot: '+name)
    return name


def fixed_raw_signal(plan):
    contract = plan.get('provider_contract') or {}
    return bool(contract.get('pr_df_signal_recipe') or contract.get('pf_signal_recipe'))


def uses_fixed_signal_primitives(plan):
    policy = plan['signal_backend']
    return not fixed_raw_signal(plan) and not (policy.get('dense_only') or policy.get('shared_primitives'))


def uses_live_signal_startup(policy):
    startup = policy.get('startup')
    return isinstance(startup, dict) and startup.get('rule') == LIVE_SIGNAL_STARTUP


def declared_signal_backend(plan, source=None):
    if 'signal_backend' not in plan:
        return None
    policy = plan['signal_backend']
    required = DEFAULT_SIGNAL_BACKEND.keys()
    if (not isinstance(policy, dict) or not required <= policy.keys()
            or policy.keys() - required - {'dense_only', 'startup', 'manage_phase_cache', 'shared_primitives'}
            or policy['mode'] not in SIGNAL_MODES or type(policy['spectral_tail']) is not bool
            or type(policy.get('dense_only', False)) is not bool
            or type(policy.get('manage_phase_cache', False)) is not bool
            or type(policy.get('shared_primitives', False)) is not bool):
        raise ValueError('Invalid fixed H-chain signal backend')
    contract = plan.get('provider_contract') or {}
    if fixed_raw_signal(plan) and not policy.get('shared_primitives'):
        if policy != DEFAULT_SIGNAL_BACKEND:
            raise ValueError('Fixed raw signal recipe requires automatic non-spectral selection')
        return policy
    if fixed_raw_signal(plan) and (policy['spectral_tail'] or 'startup' not in policy
            or contract.get('pr_df_signal_recipe') and not contract.get('h4_scoped_pr_df_requests')):
        raise ValueError('Shared H4 propagation requires scoped inputs and non-spectral selection')
    if policy.get('dense_only'):
        if (policy['mode'] == 'state_vector' or policy['spectral_tail'] or 'startup' in policy
                or policy.get('manage_phase_cache') or policy.get('shared_primitives')):
            raise ValueError('Fixed provider supports dense non-spectral signal evaluation only')
        return policy
    directory = contract.get('provider_directory', 'scripts/h6_fixed_run')
    if (source is not None and uses_fixed_signal_primitives(plan)
            and directory+'/h8_scope_backend.py' not in source.get('files', {})):
        raise ValueError('Fixed provider SOURCE does not include the shared signal primitives')
    if policy.get('manage_phase_cache') and source is not None and source.get('commit') != FIXED_H68_SIGNAL_SOURCE:
        raise ValueError('Phase-cache management requires the supported fixed signal primitives')
    if 'startup' in policy:
        startup = policy['startup']
        if uses_live_signal_startup(policy):
            if set(startup) != {'rule'} or not policy.get('shared_primitives') or 'manage_phase_cache' in policy:
                raise ValueError('Live signal startup requires shared primitives and automatic phase-cache handling')
        elif (not isinstance(startup, dict) or set(startup) != {'rule', 'dense_working_bytes'}
                or startup['rule'] != EARLY_SIGNAL_STARTUP
                or type(startup['dense_working_bytes']) is not int or startup['dense_working_bytes'] <= 0):
            raise ValueError('Invalid fixed H-chain signal startup policy')
        system = plan['scope'].get('system')
        if not (contract.get('worker_module') == 'h2_df_worker' and system == 'H2'
                or fixed_raw_signal(plan) and policy.get('shared_primitives') and system == 'H4'
                or system in ('H6', 'H8') and (source is None or source.get('commit') == FIXED_H68_SIGNAL_SOURCE)):
            raise ValueError('Early signal choice requires a supported fixed input provider')
    return policy


def raw_signal_normalizer(tau, order):
    """Validate the paired Taylor sampling normalization before using it."""
    from trotterlib.rte import finite_rte_distribution

    if not math.isfinite(tau):
        raise ValueError('Invalid raw signal normalizer')
    normalizer = finite_rte_distribution(tau, order).exact_finite_distribution
    if not math.isfinite(normalizer) or normalizer < 1.:
        raise ValueError('Invalid raw signal normalizer')
    return normalizer


def dense_signal(state, cell, *, head_blocks, scalar):
    """Evaluate the normalized dense propagation in fixed stage order."""
    import numpy as np
    from trotterlib.rte import finite_taylor_operator

    prefix, T, q = cell['prefix'], cell['T'], cell['q']
    normalized = np.eye(len(state.state), dtype=complex)
    core = state.helpers['core']
    weights = core.weights(cell['formula'])
    repetitions = cell['R_outer']
    if repetitions is None:
        counts = [None] * len(weights)
    else:
        counts = (repetitions,) if len(weights) == 1 else core.allocation(weights, repetitions)
    for weight, count in zip(weights, counts, strict=True):
        interval = T * weight / q
        forward, reverse = head_blocks(prefix, interval)
        part = forward
        if count is not None:
            lam = state.lambdas[prefix]
            scaled = lam * (interval / count)
            norm = raw_signal_normalizer(scaled, cell['K'])
            step = finite_taylor_operator(state.tail[prefix] / lam, scaled, cell['K'])
            part = np.linalg.matrix_power(step / norm, count) @ forward
        normalized = (reverse @ part) @ normalized
    raw = complex(np.vdot(state.state, np.linalg.matrix_power(normalized, q) @ state.state)
                  * np.exp(-1j * T * scalar(cell)))
    if not np.isfinite(abs(raw)) or abs(raw) > 1 + 1e-9:
        raise ValueError('RAW_OUTCOME_RANGE')
    return dict(candidate=cell, signal={'raw': {'real': raw.real, 'imag': raw.imag}})


def dense_spectral_signal(provider, state, cells, backend, *, fallback=None):
    from scipy.sparse import csr_matrix

    fallback = provider.signal if fallback is None else fallback
    eligible = [cell for cell in cells if cell['method'] == 'PR' and cell['R_outer'] is not None
                and backend.spectral_work(cell, backend.signal_stages(state, cell)) >= backend.SPECTRAL_COLD_MIN_TOTAL]
    if not eligible:
        return fallback
    tails = SimpleNamespace(helpers=state.helpers, tails={
        prefix: csr_matrix(state.tail[prefix]) for prefix in {cell['prefix'] for cell in eligible}})
    backend.prepare_tail_spectra(tails, eligible)
    eligible_ids = {cell['id'] for cell in eligible}

    def evaluate(cell):
        if cell['id'] not in eligible_ids:
            return fallback(cell)
        import numpy as np
        from trotterlib.rte import finite_taylor_operator

        prefix, q = cell['prefix'], cell['q']
        spectrum = tails.tail_spectra[prefix]
        lam = state.lambdas[prefix]
        normalized = np.eye(len(state.state), dtype=complex)
        for weight, count in backend.signal_stages(state, cell):
            interval = cell['T'] * weight / q
            forward, reverse = provider.head_blocks(prefix, interval)
            part = forward
            if count is not None:
                delta = interval / count
                scaled = lam * delta
                norm = raw_signal_normalizer(scaled, cell['K'])
                if count >= backend.SPECTRAL_MIN_REPETITIONS:
                    values, basis = spectrum.get()
                    powers = backend.taylor_power(values, delta, cell['K'] + 1, norm, count)
                    if spectrum.real:
                        part = backend.real_action(basis, powers[:, None] * backend.real_action(basis.T, forward))
                    else:
                        part = basis @ (powers[:, None] * (basis.conj().T @ forward))
                else:
                    step = finite_taylor_operator(state.tail[prefix] / lam, scaled, cell['K'])
                    part = np.linalg.matrix_power(step / norm, count) @ forward
            normalized = (reverse @ part) @ normalized
        raw = complex(np.vdot(state.state, np.linalg.matrix_power(normalized, q) @ state.state)
                      * np.exp(-1j * cell['T'] * provider.scalar(cell)))
        if not np.isfinite(abs(raw)) or abs(raw) > 1 + 1e-9:
            raise ValueError('RAW_OUTCOME_RANGE')
        return dict(candidate=cell, signal={'raw': {'real': raw.real, 'imag': raw.imag}},
                    signal_kernel='hchain_spectral_taylor_tail_v1')

    return evaluate


def sparse_action(matrix):
    from scipy.sparse import csr_matrix
    from scipy.sparse.linalg import expm_multiply

    generator = -1j * csr_matrix(matrix)
    trace = generator.diagonal().sum()

    def apply(vector, time):
        return expm_multiply(time * generator, vector, traceA=time * trace)

    return apply


def prune_native_phase_caches(context, cell, stages):
    # The primitive caches the half-step phases by exact binary64 time.
    required = {cell['T'] * weight / cell['q'] / 2 for weight, _ in stages}
    for action in context.actions[:cell['prefix'] + 1]:
        cached = getattr(action, 'phases', None)
        if not isinstance(cached, MutableMapping):
            continue
        excess = len(cached.keys() | required) - NATIVE_PHASE_CACHE_KEYS
        if excess > 0:
            for time in tuple(cached):
                if time not in required:
                    del cached[time]
                    excess -= 1
                    if not excess:
                        break


def state_vector_signal(provider, state, cells, backend, *, spectral, manage_phase_cache=False):
    from scipy.sparse import csr_matrix

    actions = getattr(state, 'actions', None)
    if actions is None:
        limit = max(cell['prefix'] for cell in cells) + 1
        actions = tuple(sparse_action(matrix) for matrix in state.matrices[:limit])
        tails = {prefix: csr_matrix(state.tail[prefix]) for prefix in
                 {cell['prefix'] for cell in cells if cell['R_outer'] is not None}}
    else:
        tails = state.tails
    direct = SimpleNamespace(actions=actions, tails=tails, state=state.state,
                             lambdas=state.lambdas, helpers=state.helpers,
                             tail_normalizer=raw_signal_normalizer)
    if manage_phase_cache is None:
        # Only native actions exposing the mutable cache use half-step eviction.
        # This is decided from the prepared input, independently of its molecule.
        manage_phase_cache = any(isinstance(getattr(action, 'phases', None), MutableMapping)
                                 for action in actions)
    # Decide before forking so a finished spectrum never changes another cell's route.
    candidate = getattr(backend, 'spectral_candidate', None)
    if candidate is None:
        def candidate(context, cell):
            return (cell['R_outer'] is not None and
                    backend.spectral_work(cell, backend.signal_stages(context, cell)) >= backend.SPECTRAL_COLD_MIN_TOTAL)
    accelerated = [cell for cell in cells if spectral and candidate(direct, cell)]
    use_spectra = {cell['id'] for cell in accelerated}
    with_spectra = SimpleNamespace(**vars(direct))
    if accelerated:
        backend.prepare_tail_spectra(with_spectra, accelerated)

    def evaluate(cell, *, outer_threads=1):
        use_spectrum = cell['id'] in use_spectra
        context = with_spectra if use_spectrum else direct
        if manage_phase_cache:
            prune_native_phase_caches(context, cell, backend.signal_stages(context, cell))
        if outer_threads > 1 and use_spectrum:
            result = backend.signal(context, cell, provider.scalar(cell), outer_threads=outer_threads)
        else:
            result = backend.signal(context, cell, provider.scalar(cell))
        result.setdefault('signal_kernel', 'hchain_state_vector_spectral_v1' if use_spectrum else 'hchain_state_vector_v1')
        return result

    outer_resources = getattr(backend, 'outer_power_resources', None)
    if accelerated and outer_resources is not None:
        def available_outer_resources(cell, cpus):
            if cell['id'] in use_spectra:
                return outer_resources(with_spectra, cell, cpus)

        evaluate.outer_resources = available_outer_resources

    return evaluate


def select_signal_mode(provider, state, policy, *, raw=False):
    if raw:
        return 'fixed_raw'
    native_vector = getattr(state, 'actions', None) is not None
    dense = getattr(state, 'matrices', None) is not None and callable(getattr(provider, 'head_blocks', None))
    mode = policy['mode']
    if mode == 'auto':
        mode = 'state_vector' if native_vector and not policy.get('dense_only') else 'dense'
    if (mode == 'state_vector' and (native_vector or dense)) or (mode == 'dense' and dense):
        return mode
    raise ValueError(f'Fixed provider inputs do not support the {mode} signal backend')


def evaluate_batch(provider, state, cells, backend, mode, *, spectral, fixed_evaluator=None,
                   manage_phase_cache=False):
    if mode == 'fixed_raw':
        return fixed_evaluator if fixed_evaluator is not None else provider.signal
    if mode == 'state_vector':
        return state_vector_signal(provider, state, cells, backend, spectral=spectral,
                                   manage_phase_cache=manage_phase_cache)
    primary = partial(dense_signal, state, head_blocks=provider.head_blocks, scalar=provider.scalar)
    if spectral:
        primary = dense_spectral_signal(provider, state, cells, backend, fallback=primary)
    return partial(_record_dense_kernel, primary)


def _record_dense_kernel(primary, cell):
    result = primary(cell)
    result.setdefault('signal_kernel', 'hchain_dense_v1')
    return result


def fixed_raw_propagation(mode, primitives, context, cell, weights, counts=None, tail=None):
    """Propagate the validated H4 head, tail law and phase with the common kernels."""
    prefix = cell['prefix']
    matrices = context.matrices[:prefix + 1]
    coefficient = context.constant
    state = SimpleNamespace(state=context.state, matrices=matrices, lambdas={}, tail={},
        helpers={'core': SimpleNamespace(weights=lambda _: weights, allocation=lambda *_: counts)})
    if tail is not None:
        coefficient += tail['scalar']
        lam = tail['lambda_R']
        state.lambdas, state.tail = {prefix: lam}, {prefix: tail['matrix']}
    elif cell['method'] == 'B0I':
        coefficient += context.tail_scalar(prefix)

    if mode == 'state_vector':
        provider = SimpleNamespace(scalar=lambda _: coefficient)
        result = evaluate_batch(provider, state, [cell], primitives, mode, spectral=False)(cell)
        return complex(**result['signal']['raw']), None

    import numpy as np
    from scipy.linalg import expm

    identity = np.eye(len(context.state), dtype=complex)
    maximum_error = 0.
    half_steps = context.heads if tail is not None else context.half

    def head_blocks(_, time):
        nonlocal maximum_error
        forward, reverse = identity, identity
        for index, matrix in enumerate(matrices):
            key = ('shared_signal', index, time)
            if key not in half_steps:
                half_steps[key] = expm(-.5j * time * matrix)
            factor = half_steps[key]
            error = float(np.linalg.norm(factor.conj().T @ factor - identity, 'fro'))
            if not math.isfinite(error):
                raise ValueError('Nonfinite raw signal head diagnostic')
            maximum_error = max(maximum_error, error)
            forward, reverse = factor @ forward, reverse @ factor
        return forward, reverse

    provider = SimpleNamespace(head_blocks=head_blocks, scalar=lambda _: coefficient)
    result = evaluate_batch(provider, state, [cell], primitives, mode, spectral=False)(cell)
    return complex(**result['signal']['raw']), maximum_error
