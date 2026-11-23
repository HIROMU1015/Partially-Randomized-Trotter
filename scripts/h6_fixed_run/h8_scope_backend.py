"""Restore the verified H8 input and evaluate its finite RPE signals."""

from dataclasses import asdict
import fcntl
from functools import partial
import hashlib
import json
import math
import mmap
import multiprocessing
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace

from h6_scope import case_rows, digest, exact, read, rounds


EXPECTED = {
    "h8_input_snapshot.npz": "d4c4346127e97c241439ae1c4ae010962b0456b19f461cfd3d9b06e7d4a50955",
    "snapshot_receipt.json": "d660f949a28256ba7a69b5bd21b2d6eb70d9f8543873616767200087baf03958",
    "df_receipt.json": "4911d1f5faab5fe81bfb70c6c2ef01265e3085107a513d4c990e1f39b44a7e0f",
    "h8_preparation_export.json": "771137828552b858361b6e2b25d2b675fb83f908aad6209f757e46464b817420",
}
HAMILTONIAN = "1a5ebefa18fc1c9f01ad644b81d13f49c7bf944bccfe3837d459c35d3325dbe2"
STATE_HASH = "50a8fcb4cd29d60349db8e8fe728cb609eaaa903d9531833ef63e2711fa363fb"
SPECTRAL_MIN_REPETITIONS = 128
# The fixed H8 comparison measured about 15 seconds of first-use setup per
# split. Leave short jobs on the sparse kernel while the spectrum is cold.
SPECTRAL_COLD_MIN_TOTAL = 4096


def binding_inputs(assets, scope):
    saved = assets / "inputs"
    for name, expected in EXPECTED.items():
        if hashlib.sha256((saved / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"H8 fixed input differs: {name}")
    metadata = read(saved / "snapshot_receipt.json")["metadata"]
    target = metadata["solver_energy"]
    initial_phase = -float(exact(scope["h"])) * target
    if not math.isfinite(initial_phase) or not -math.pi < initial_phase < math.pi:
        raise ValueError("H8 target is outside the initial principal phase branch")
    print(f"H8_INPUT_CHECK_PASS target={target:.16g} initial_phase={initial_phase:.16g}", flush=True)
    return saved, target


def startup(assets, scope):
    saved, target = binding_inputs(assets, scope)
    pinned = assets / "payload-bound"
    provider = pinned / "provider"
    scripts = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(provider / "src"), str(pinned / "dependency/scripts"),
                    str(scripts), str(assets / "representatives")]
    os.environ["H6_SCOPED_FINGERPRINT_SOURCE"] = str(scripts / "h46_b3_fast_fingerprint.py")

    import numpy as np
    import qiskit
    import h8_ab_native as loader
    import h8_b0_anchor_adapter as restore
    import h8_strengthened_export as exported
    import run_h6_df19_price_v2_q4 as q4
    from h6_price_acceleration import CircuitPieces
    from run_signals import b0i_identity
    from qiskit.circuit.library import RZGate, XXPlusYYGate
    from trotterlib.df_partial_s2 import DFDeterministicFragmentSpec, DFDeterministicOneBodySpec, df_hamiltonian_hash
    from trotterlib.df_rte_tail import describe_basis_change_operations
    from trottertracks.resource_applicability.h8_signal_preflight_port_v1 import load_h8_snapshot
    from trotterlib import rte_compiled_cost as costs
    from trottertracks.resource_applicability.h8_sparse_reference_v1 import OccupationCSR, SpinPrimitive

    pilot = q4.p
    if (np.__version__, qiskit.__version__) != ("1.26.4", "1.3.0"):
        raise ValueError("H8 scoped execution requires the pinned NumPy and Qiskit runtime")
    if not Path(costs.__file__).resolve().is_relative_to(provider.resolve()):
        raise ValueError("H8 compiler was imported outside the frozen provider")
    pilot.PROVIDER_ROOT = provider
    locations = {pilot.CARRIER: pinned / "carrier", pilot.PROVIDER: provider}
    pilot.blob = lambda ref, path: (locations[ref] / path).read_bytes()
    helpers = pilot.helpers()
    costs.transpile = partial(qiskit.transpile, num_processes=1)
    rank = 28
    cases = list(case_rows(scope, rank))
    prefixes = {c["prefix"] for c in cases}
    export_path = saved / "h8_preparation_export.json"
    export = read(export_path)
    ham, sector, _, state, metadata, _ = load_h8_snapshot(
        saved / "h8_input_snapshot.npz", read(saved / "snapshot_receipt.json"), read(saved / "df_receipt.json"))
    if (metadata["hamiltonian_hash"], metadata["state_hash"], metadata["solver_energy"]) != (
            HAMILTONIAN, STATE_HASH, target):
        raise ValueError("H8 frozen Hamiltonian, state, or solver target differs")
    exported.validate_export(export)

    class RestoreOnce:
        decoded = False

        def require(self, scope):
            if scope != restore.c.SCOPE:
                raise ValueError("Unexpected scope for the saved-block decoder")

        def take(self, operation):
            if operation != "saved_preparation_decode" or self.decoded:
                raise ValueError("Expected one decode of the saved H8 blocks")
            self.decoded = True

    def inspect(operations):
        descriptions = describe_basis_change_operations(operations)
        return descriptions, json.loads(json.dumps([asdict(row) for row in descriptions]))

    gates = {"rz": RZGate, "xx_plus_yy": XXPlusYYGate}
    blocks = restore.restore(export, RestoreOnce(), factory=lambda name, args: gates[name](*args),
        inspect=inspect, one_type=DFDeterministicOneBodySpec, fragment_type=DFDeterministicFragmentSpec)
    if any(float(weight).hex() != block.lam.hex() for weight, block in zip(ham.lambdas, blocks[1:], strict=True)):
        raise ValueError("Saved H8 fragment order or coefficient differs")
    bridge = SimpleNamespace(np=np, df_hamiltonian_hash=df_hamiltonian_hash)
    preps = {p: loader.prefix_preparation(ham, blocks, p, bridge) for p in sorted(prefixes - {rank})}

    # The export predates this scoped preparation identity. Reuse its verified
    # blocks and check every saved component and basis, keeping both identities.
    preparation_sources = {}
    for prefix, preparation in preps.items():
        key = f"faithful:p{prefix}"
        if key not in export:
            continue
        archived = export[key]
        observed = loader.preparation_export(preparation)
        new_hash = observed.pop("preparation_hash")
        if (observed != {name: archived[name] for name in observed}
                or archived["blocks"] != export["faithful:p28"]["blocks"][:prefix + 1]):
            raise ValueError(f"H8 saved preparation differs for prefix {prefix}")
        preparation_sources[prefix] = dict(saved=archived["preparation_hash"], scoped=new_hash)
    if rank in prefixes:
        preps[rank] = SimpleNamespace(deterministic_blocks=blocks, num_system_qubits=ham.n_qubits,
            preparation_hash=export["faithful:p28"]["preparation_hash"], extracted_identity_coefficient=0.)
    print(f"H8_PREPARATION_BOUND {len(preps)} prefixes, {len(preparation_sources)} saved partial identities checked",
          flush=True)
    pr_prefixes = {c["prefix"] for c in cases if c["method"] == "PR_DF"}
    lambdas = {p: preps[p].rte_preparation.symbolic_tail.lambda_r for p in pr_prefixes}
    identity = {p: b0i_identity(ham, p) for p in {c["prefix"] for c in cases if c["method"] == "TRUNCATED_PF"}}
    binding = dict(system="H8", rank=rank, hamiltonian=HAMILTONIAN, state=STATE_HASH,
        snapshot=EXPECTED["h8_input_snapshot.npz"], df=EXPECTED["df_receipt.json"], compiler=pilot.COMPILER,
        geometry="linear_1Angstrom", basis="STO-3G", df_policy="tol-only1e-8", sector_dimension=4900)
    for row in cases:
        row["rounds"] = list(rounds(scope, row, lambdas.get(row["prefix"])))
        row["id"] = digest({"binding": binding, "case": row})

    actions = (SpinPrimitive(ham.one_body, sector),) + tuple(
        SpinPrimitive(g, sector, weight=w) for g, w in zip(ham.g_matrices, ham.lambdas, strict=True))
    tails = {}
    if pr_prefixes:
        from scipy.sparse import csr_matrix, eye

        topology = OccupationCSR(sector.basis_indices, ham.n_qubits)
        tail = csr_matrix((len(state), len(state)), dtype=complex)
        unit = eye(len(state), dtype=complex, format="csr")
        for p in range(rank - 1, min(pr_prefixes) - 1, -1):
            block = topology.one(ham.g_matrices[p])
            tail = tail + ham.lambdas[p] * (block @ block)
            if p in pr_prefixes:
                tails[p] = (tail - preps[p].extracted_identity_coefficient * unit).tocsr()

    return SimpleNamespace(cases=cases, binding=binding, target=target, compiler=pilot.COMPILER,
        helpers=helpers, preparations=preps, pieces={p: CircuitPieces(v) for p, v in preps.items()},
        state=state, actions=actions, tails=tails, lambdas=lambdas, identity=identity, constant=ham.constant,
        preparation_sources=preparation_sources)


class TailSpectrum:
    """One lazily populated eigensystem shared by the forked workers on a node."""

    def __init__(self, tail):
        import numpy as np

        self.tail = tail
        dimension = tail.shape[0]
        self.real = not np.any(tail.data.imag)
        dtype = np.float64 if self.real else np.complex128
        values_bytes = dimension * np.dtype(np.float64).itemsize
        self.nbytes = values_bytes + dimension**2 * np.dtype(dtype).itemsize
        memory = mmap.mmap(-1, self.nbytes)
        self.values = np.ndarray(dimension, dtype=np.float64, buffer=memory)
        self.vectors = np.ndarray((dimension, dimension), dtype=dtype, order="F",
                                  buffer=memory, offset=values_bytes)
        # A process-owned lock is released even if a forked worker is killed
        # during LAPACK. Another worker can populate the unfinished cache.
        self.lock = tempfile.TemporaryFile()
        self.ready = multiprocessing.get_context("fork").RawValue("b", False)

    def get(self):
        import numpy as np
        from scipy.linalg import eigh

        fcntl.lockf(self.lock, fcntl.LOCK_EX)
        try:
            if not self.ready.value:
                matrix = (self.tail.real if self.real else self.tail).toarray(order="F")
                if not np.all(np.isfinite(matrix)):
                    raise ValueError("Nonfinite H8 RTE tail")
                # The sparse reference uses both triangles. Eigh uses one.
                scale = max(1., float(np.max(np.abs(matrix))))
                if not np.allclose(matrix, matrix.conj().T, rtol=0.,
                                   atol=8 * np.finfo(matrix.real.dtype).eps * scale):
                    raise ValueError("H8 RTE tail is not Hermitian to roundoff")
                self.values[:], self.vectors[:] = eigh(matrix, driver="evr", overwrite_a=True,
                                                       check_finite=False)
                self.ready.value = True
        finally:
            fcntl.lockf(self.lock, fcntl.LOCK_UN)
        return self.values, self.vectors


def signal_stages(state, cell):
    weights = state.helpers["core"].weights(cell["formula"])
    repetitions = cell["R_outer"]
    counts = ([None] * len(weights) if repetitions is None else
              (repetitions,) if len(weights) == 1 else state.helpers["core"].allocation(weights, repetitions))
    return tuple(zip(weights, counts, strict=True))


def spectral_work(cell, stages):
    return cell["q"] * sum(count for _, count in stages
                           if count is not None and count >= SPECTRAL_MIN_REPETITIONS)


def prepare_tail_spectra(state, cells):
    prefixes = {cell["prefix"] for cell in cells if cell["R_outer"] is not None
                and spectral_work(cell, signal_stages(state, cell)) >= SPECTRAL_COLD_MIN_TOTAL}
    state.tail_spectra = {prefix: TailSpectrum(state.tails[prefix]) for prefix in sorted(prefixes)}
    return sum(spectrum.nbytes for spectrum in state.tail_spectra.values())


def taylor_power(values, delta, order, normalization, count):
    """Evaluate the same normalized Taylor polynomial to the requested power."""
    import numpy as np

    argument = (-1j * delta) * values
    term = argument
    correction = term.copy()
    for degree in range(2, order + 1):
        term = term * argument / degree
        correction += term
    # Keep deviations from one before multiplying the logarithm by a large
    # count. Forming (1 + correction) first loses small radial changes.
    modulus_squared_change = 2 * correction.real + correction.real**2 + correction.imag**2
    phase = np.arctan2(correction.imag, 1 + correction.real)
    with np.errstate(divide="ignore", invalid="ignore"):
        log_magnitude = 0.5 * np.log1p(modulus_squared_change) - math.log(normalization)
    # If the polynomial nearly cancels, the direct modulus avoids cancellation
    # in the expression for its squared change from one.
    near_zero = modulus_squared_change < -0.5
    if np.any(near_zero):
        with np.errstate(divide="ignore"):
            log_magnitude[near_zero] = np.log(np.abs(1 + correction[near_zero])) - math.log(normalization)
    return np.exp(count * log_magnitude + 1j * (count * phase))


def sparse_taylor(vector, tail, delta, order, normalization, count):
    for _ in range(count):
        term = vector
        value = vector
        for degree in range(1, order + 1):
            term = (-1j * delta / degree) * (tail @ term)
            value = value + term
        vector = value / normalization
    return vector


def real_action(basis, vector):
    # A mixed-dtype matrix product would copy the real basis to complex.
    return (basis @ vector.real) + 1j * (basis @ vector.imag)


def signal(state, cell, scalar):
    """Apply the paired finite Taylor operator in the original PF stage order."""
    import numpy as np
    from trotterlib.rte import finite_rte_distribution

    vector = state.state.copy()
    prefix = cell["prefix"]
    actions = state.actions[:prefix + 1]
    q = cell["q"]
    order = (cell["K"] or 0) + 1
    spectrum = getattr(state, "tail_spectra", {}).get(prefix)
    schedule = signal_stages(state, cell)
    use_spectrum = spectrum is not None and (
        spectrum.ready.value or spectral_work(cell, schedule) >= SPECTRAL_COLD_MIN_TOTAL)
    stages = []
    for weight, count in schedule:
        time = cell["T"] * weight / q
        if count is None:
            stages.append((time, count, None, None, None))
            continue
        delta = time / count
        normalization = finite_rte_distribution(state.lambdas[prefix] * delta,
                                                cell["K"]).exact_finite_distribution
        power = None
        if use_spectrum and count >= SPECTRAL_MIN_REPETITIONS:
            values, basis = spectrum.get()
            power = taylor_power(values, delta, order, normalization, count)
        stages.append((time, count, delta, normalization, power))
    accelerated = any(power is not None for _, _, _, _, power in stages)
    if accelerated:
        adjoint = basis.T if spectrum.real else basis.conj().T

    for _ in range(q):
        for time, count, delta, normalization, power in stages:
            for action in actions:
                vector = action(vector, time / 2)
            if power is not None:
                if spectrum.real:
                    vector = real_action(basis, power * real_action(adjoint, vector))
                else:
                    vector = basis @ (power * (adjoint @ vector))
            elif count is not None:
                vector = sparse_taylor(vector, state.tails[prefix], delta, order, normalization, count)
            for action in reversed(actions):
                vector = action(vector, time / 2)
    z = complex(np.vdot(state.state, vector) * np.exp(-1j * cell["T"] * scalar))
    if not math.isfinite(abs(z)) or abs(z) > 1 + 1e-9:
        raise ValueError("Invalid normalized H8 raw measurement mean")
    payload = dict(candidate=cell, signal={"raw": {"real": z.real, "imag": z.imag}})
    if accelerated:
        payload["signal_kernel"] = "h8_spectral_taylor_power_v1"
    return payload
