"""Common propagation primitives derived from the fixed H8 signal kernel."""
import fcntl
import math
import mmap
import multiprocessing
import tempfile


SPECTRAL_MIN_REPETITIONS = 128
SPECTRAL_COLD_MIN_TOTAL = 4096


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
                    raise ValueError("Nonfinite RTE tail")
                # The sparse reference uses both triangles. Eigh uses one.
                scale = max(1., float(np.max(np.abs(matrix))))
                if not np.allclose(matrix, matrix.conj().T, rtol=0.,
                                   atol=8 * np.finfo(matrix.real.dtype).eps * scale):
                    raise ValueError("RTE tail is not Hermitian to roundoff")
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
        raise ValueError("RAW_OUTCOME_RANGE")
    return dict(candidate=cell, signal={"raw": {"real": z.real, "imag": z.imag}})
