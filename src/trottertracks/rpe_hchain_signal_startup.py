"""Choose a signal representation before constructing the sector operators."""
import json
import os
from tempfile import NamedTemporaryFile
from types import SimpleNamespace


SIGNAL_MODE_FILE = 'HCHAIN_SIGNAL_MODE.json'
SIGNAL_MODE_ENV = 'RPE_HCHAIN_SIGNAL_MODE_RECORD'


def dense_memory_estimate(scope, dimension, fragments, *, workers=1, cells=None, fixed_raw=False):
    prefixes = scope['methods'].get('PR_DF', {}).get('prefixes', ())
    tails = fragments if prefixes == 'all' else len(set(prefixes))
    blocks = 1 + fragments
    if cells is None:
        return 16 * dimension**2 * (blocks + tails + 6)
    # Work arrays are private after fork. Frozen providers cache head products
    # or half steps; an H4 raw batch can also hold one context per PR prefix.
    if fixed_raw:
        contexts = len({cell['prefix'] for cell in cells if cell['method'] == 'PR'})
        contexts += any(cell['method'] != 'PR' for cell in cells)
        retained = max(1, contexts) * blocks + tails
        cached = 6 * len(cells) * blocks
    else:
        retained = blocks + tails
        cached = 2 * min(24, 6 * len(cells))
    return 16 * dimension**2 * (retained + workers * (6 + cached))


def choose_mode(policy, scope, dimension, one_body, fragments, *, available_bytes=None,
                workers=1, cells=None, fixed_raw=False):
    import numpy as np

    if policy['mode'] != 'auto':
        return policy['mode']
    dense_bytes = dense_memory_estimate(scope, dimension, len(fragments), workers=workers,
                                        cells=cells, fixed_raw=fixed_raw)
    budget = policy['startup'].get('dense_working_bytes', available_bytes)
    if budget is None or dense_bytes > budget:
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


def snapshot_mode(snapshot, scope, policy):
    import numpy as np
    with np.load(snapshot, allow_pickle=False) as raw:
        dimension = raw['sector_state_vector'].size
        mode = choose_mode(policy, scope, dimension, raw['one_body'], raw['g_matrices'])
    return dimension, mode


def live_snapshot_mode(snapshot, scope, policy, cells, workers, resource_snapshot, *, fixed_raw,
                       record=None, identity=None):
    """Publish the representation before numerical startup and reuse it on re-entry."""
    import numpy as np

    def recorded(value):
        if (value.get('input') != identity or value.get('mode') not in ('dense', 'state_vector')
                or type(value.get('dimension')) is not int or value['dimension'] < 1
                or policy['mode'] not in ('auto', value['mode'])):
            raise ValueError('Saved signal representation belongs to different preparation inputs')
        return value['dimension'], value['mode']

    if record is not None and record.exists():
        return recorded(json.loads(record.read_bytes()))
    with np.load(snapshot, allow_pickle=False) as raw:
        dimension = raw['sector_state_vector'].size
        one_body, fragments = raw['one_body'], raw['g_matrices']
        resources = resource_snapshot()
        available = min((resources[key] for key in ('machine_mem_available_bytes', 'remaining_group_memory_bytes')
                         if resources.get(key) is not None), default=None)
        mode = choose_mode(policy, scope, dimension, one_body, fragments, available_bytes=available,
                           cells=cells, workers=workers, fixed_raw=fixed_raw)
    if record is None:
        return dimension, mode
    data = dict(input=identity, dimension=dimension, mode=mode, workers=workers, available_bytes=available,
                dense_estimate_bytes=dense_memory_estimate(scope, dimension, len(fragments), workers=workers,
                                                          cells=cells, fixed_raw=fixed_raw))
    record.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=record.parent, mode='w', delete=False) as temporary:
        try:
            json.dump(data, temporary, sort_keys=True)
            temporary.flush()
            os.fsync(temporary.fileno())
            try:
                os.link(temporary.name, record)
            except FileExistsError:
                return recorded(json.loads(record.read_bytes()))
        finally:
            os.unlink(temporary.name)
    return dimension, mode


def startup(provider, assets, snapshot, scope, policy, sparse_action, *, selection=None):
    import numpy as np

    layout = scope['system']
    dimension, mode = snapshot_mode(snapshot, scope, policy) if selection is None else selection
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
