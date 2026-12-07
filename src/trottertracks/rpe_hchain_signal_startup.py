"""Choose a signal representation before constructing the sector operators."""
from types import SimpleNamespace


# The fixed providers use different input layouts. The choice below receives
# only the coefficients and shape, with the same rule for either layout.
SNAPSHOT_FILES = {'H6': 'H6_snapshot.npz', 'H8': 'h8_input_snapshot.npz'}


def choose_mode(policy, scope, dimension, one_body, fragments):
    import numpy as np

    if policy['mode'] != 'auto':
        return policy['mode']
    methods = scope['methods']
    tails = len(methods.get('PR_DF', {}).get('prefixes', ()))
    # Retained head and tail blocks plus the workspace for exponentials and
    # powers. Use the PLAN's memory estimate, so a retry makes the same choice.
    dense_bytes = 16 * dimension**2 * (1 + len(fragments) + tails + 6)
    if dense_bytes > policy['startup']['dense_working_bytes']:
        return 'state_vector'
    # One off-diagonal one-body coefficient contributes at most one edge to
    # an occupation column. Use the squared degree for a DF fragment and the
    # longest dyadic interrogation as a stable proxy for repeated work.
    degree = max(1 + np.count_nonzero(matrix) - np.count_nonzero(matrix.diagonal())
                 for matrix in (one_body, *fragments))
    vector_degree = min(dimension, degree**2)
    repeat_scale = 1 << scope['M']
    return 'dense' if dimension**2 <= vector_degree * repeat_scale else 'state_vector'


def sparse_blocks(one_body, fragments, weights, basis):
    """Assemble sector blocks using the fixed occupation ordering and signs."""
    from scipy.sparse import csr_matrix
    from trottertracks.resource_applicability.ax2b_independent_reference import _one_body

    basis = tuple(int(index) for index in basis)
    positions = {index: row for row, index in enumerate(basis)}

    def one(matrix):
        rows, columns, values = [], [], []
        for column, index in enumerate(basis):
            for target, value in _one_body(matrix, {index: 1.+0j}).items():
                if value == 0:
                    continue
                if target not in positions:
                    raise ValueError('ONE_BODY_SECTOR_LEAKAGE')
                rows.append(positions[target])
                columns.append(column)
                values.append(value)
        return csr_matrix((values, (rows, columns)), shape=(len(basis), len(basis)), dtype=complex)

    yield one(one_body)
    for weight, matrix in zip(weights, fragments, strict=True):
        block = one(matrix)
        yield weight * (block @ block)


def corrected_tails(blocks, preparations, lambdas, *, identity, zero):
    return {prefix: sum(blocks[prefix + 1:], zero)
            - preparations[prefix].extracted_identity_coefficient * identity
            for prefix in lambdas}


def h6_sparse_startup(provider, assets, scope, sparse_action):
    """The fixed H6 startup inputs and identities with sparse sector blocks."""
    from scipy.sparse import eye, csr_matrix

    fixed, (_, helpers, _, inputs, full, _) = provider.fixed_inputs(assets)
    from h6_price_acceleration import CircuitPieces
    from run_signals import b0i_identity
    from trottertracks.resource_applicability.ax2b_h6_saved_completion_loader_v1 import load_h6_snapshot

    saved = assets / 'payload-bound/inputs'
    ham, sector, _, state, metadata, _ = load_h6_snapshot(
        saved/'H6_snapshot.npz', provider.read(saved/'H6_snapshot_receipt.json'),
        provider.read(saved/'H6_df_receipt.json'))
    rank = len(full.deterministic_blocks) - 1
    cases = list(provider.case_rows(scope, rank))
    prefixes = {case['prefix'] for case in cases}
    preparations = {p: helpers['prepare'](ham, p) for p in sorted(prefixes - {rank})}
    binding = inputs['scientific_binding']
    if any(p.hamiltonian_hash != binding['hamiltonian'] for p in preparations.values()):
        raise ValueError('Prepared H6 blocks disagree with the frozen Hamiltonian')
    if rank in prefixes:
        preparations[rank] = full
    lambdas = {p: preparations[p].rte_preparation.symbolic_tail.lambda_r
               for p in {case['prefix'] for case in cases if case['method'] == 'PR_DF'}}
    identity = {p: b0i_identity(ham, p)
                for p in {case['prefix'] for case in cases if case['method'] == 'TRUNCATED_PF'}}
    for case in cases:
        case['rounds'] = list(provider.rounds(scope, case, lambdas.get(case['prefix'])))
        case['id'] = provider.digest(dict(binding=binding, case=case))
    blocks = tuple(sparse_blocks(ham.one_body, ham.g_matrices, ham.lambdas, sector.basis_indices))
    unit = eye(len(state), dtype=complex, format='csr')
    tails = corrected_tails(blocks, preparations, lambdas, identity=unit,
                            zero=csr_matrix(unit.shape, dtype=complex))
    return SimpleNamespace(cases=cases, binding=binding, target=metadata['solver_energy'],
        compiler=fixed.COMPILER_HASH, helpers=helpers, preparations=preparations,
        pieces={p: CircuitPieces(value) for p, value in preparations.items()},
        state=state, actions=tuple(sparse_action(matrix) for matrix in blocks),
        tails=tails, lambdas=lambdas, identity=identity, constant=ham.constant)


def startup(provider, assets, scope, policy, sparse_action):
    import numpy as np

    layout = scope['system']
    snapshot = assets / 'payload-bound/inputs' / SNAPSHOT_FILES[layout]
    with np.load(snapshot, allow_pickle=False) as raw:
        dimension = raw['sector_state_vector'].size
        mode = choose_mode(policy, scope, dimension, raw['one_body'], raw['g_matrices'])
    # The frozen H8 input reader already constructs a sparse representation.
    # The frozen H6 input reader also has a direct sparse startup here.
    if mode == 'state_vector' and layout == 'H6':
        state = h6_sparse_startup(provider, assets, scope, sparse_action)
    else:
        state = provider.startup(assets, scope)
    if state.state.size != dimension:
        raise ValueError('Chosen signal sector differs from verified startup')
    if mode == 'dense' and getattr(state, 'matrices', None) is None:
        # The native sparse reader has already validated its snapshot and
        # saved preparations. Use the same checked inputs for the dense view.
        from trottertracks.resource_applicability.h8_signal_preflight_port_v1 import load_h8_snapshot

        ham, sector, _, _, _, _ = load_h8_snapshot(snapshot,
            provider.read(snapshot.with_name('snapshot_receipt.json')),
            provider.read(snapshot.with_name('df_receipt.json')))
        state.matrices = tuple(block.toarray() for block in sparse_blocks(
            ham.one_body, ham.g_matrices, ham.lambdas, sector.basis_indices))
        unit = np.eye(dimension, dtype=complex)
        state.tail = corrected_tails(state.matrices, state.preparations, state.lambdas,
                                     identity=unit, zero=np.zeros_like(unit))
    return state, mode


def dense_leaf(provider, state, backend, cell):
    import numpy as np
    from trotterlib.rte import finite_rte_distribution, finite_taylor_operator

    prefix, q = cell['prefix'], cell['q']
    normalized = np.eye(len(state.state), dtype=complex)
    for weight, count in backend.signal_stages(state, cell):
        interval = cell['T'] * weight / q
        forward, reverse = provider.head_blocks(prefix, interval)
        part = forward
        if count is not None:
            lam = state.lambdas[prefix]
            scaled = lam * (interval / count)
            norm = finite_rte_distribution(scaled, cell['K']).exact_finite_distribution
            step = finite_taylor_operator(state.tail[prefix] / lam, scaled, cell['K'])
            part = np.linalg.matrix_power(step / norm, count) @ forward
        normalized = (reverse @ part) @ normalized
    raw = complex(np.vdot(state.state, np.linalg.matrix_power(normalized, q) @ state.state)
                  * np.exp(-1j * cell['T'] * provider.scalar(cell)))
    if not np.isfinite(abs(raw)) or abs(raw) > 1 + 1e-9:
        raise ValueError('RAW_OUTCOME_RANGE')
    return dict(candidate=cell, signal={'raw': {'real': raw.real, 'imag': raw.imag}})
