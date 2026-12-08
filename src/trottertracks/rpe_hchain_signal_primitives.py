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


def spectral_stage_minimum(tail, order):
    """Compare a dense basis action with the degree-weighted sparse matvec."""
    if not tail.nnz:
        return SPECTRAL_MIN_REPETITIONS
    return min(SPECTRAL_MIN_REPETITIONS, math.ceil(tail.shape[0]**2 / (order * tail.nnz)))


def spectral_candidate(state, cell):
    if cell["R_outer"] is None:
        return False
    stages = signal_stages(state, cell)
    minimum = spectral_stage_minimum(state.tails[cell["prefix"]], cell["K"] + 1)
    saved_work = sum(max(0, count - minimum) for _, count in stages)
    return max(cell["q"] * saved_work, spectral_work(cell, stages)) >= SPECTRAL_COLD_MIN_TOTAL


def prepare_tail_spectra(state, cells):
    prefixes = {cell["prefix"] for cell in cells if spectral_candidate(state, cell)}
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


def outer_power_resources(state, cell, cpus):
    """Return minimum threads, private bytes and vector work for a viable dense leaf."""
    import numpy as np

    if cell["R_outer"] is None or cpus < 2 or cell["q"] < 4:
        return None
    stages = signal_stages(state, cell)
    if stages != stages[::-1]:
        return None
    prefix = cell["prefix"]
    spectrum = state.tail_spectra.get(prefix)
    if spectrum is None or not spectrum.real:
        return None
    actions = state.actions[:prefix + 1]
    first = actions[0]
    if type(first).__name__ != "SpinPrimitive":
        return None
    spin_fields = ("flat", "signs", "vectors", "energies", "side")
    if any(type(action) is not type(first) or not all(hasattr(action, field) for field in spin_fields)
           or not np.array_equal(action.flat, first.flat)
           or not np.array_equal(action.signs, first.signs)
           or np.any(action.vectors.imag)
           for action in actions):
        return None
    dimension = state.state.size
    # Compare dense multiplications with streamed basis applications. Each
    # symmetric square scales cubically, and each additional paired stage
    # adds a basis rotation and two products. Calibrated on the fixed
    # dimension-4900 signals; CPU and memory budgets are imposed separately.
    squares = cell["q"].bit_length() - 2
    dense_work = dimension * (squares + 2 + 3 * (len(stages) // 2))
    vector_work = 16 * cell["q"] * len(stages)
    threads = max(2, (dense_work + vector_work - 1) // vector_work)
    if threads > cpus:
        return None
    return threads, 7 * np.dtype(np.complex128).itemsize * dimension**2, cell["q"] * len(stages)


def symmetric_product(matrix, pool):
    """Compute A A^T by disjoint triangle tiles with single-threaded BLAS."""
    import numpy as np

    dimension = matrix.shape[0]
    blocks = [slice(start, start + 512) for start in range(0, dimension, 512)]
    rows = [np.ascontiguousarray(matrix[block, :]) for block in blocks]
    result = np.empty_like(matrix, order="F")

    def tile(indices):
        a, b = indices
        # ndarray matmul releases the GIL. The SciPy BLAS wrappers in the
        # preparation environment serialize these calls across Python threads.
        value = rows[a] @ rows[b].T
        if a == b:
            value = np.triu(value) + np.triu(value, 1).T
        else:
            result[blocks[b], blocks[a]] = value.T
        result[blocks[a], blocks[b]] = value

    list(pool.map(tile, ((a, b) for a in range(len(blocks)) for b in range(a, len(blocks)))))
    return result


def spin_outer_power(state, cell, basis, stages, threads):
    """Build and power the same macrostep in the native spin-grid ordering."""
    from concurrent.futures import ThreadPoolExecutor
    import numpy as np

    actions = state.actions[:cell["prefix"] + 1]
    first = actions[0]
    n = state.state.size
    transformed = np.empty((n, n), dtype=np.complex128, order="F")
    ground = np.empty(n, dtype=np.complex128)
    ground[first.flat] = first.signs * state.state
    columns = [slice(start, start + 64) for start in range(0, n, 64)]
    product_columns = [slice(start, start + 256) for start in range(0, n, 256)]

    def rotate(time, power):
        rotations = [(action.vectors.real.astype(complex), np.exp(-.5j * time * action.energies))
                     for action in reversed(actions)]
        root = np.sqrt(power)

        def block(band):
            target = transformed[:, band]
            target[first.flat, :] = first.signs[:, None] * basis[:, band]
            grids = target.T.reshape(-1, first.side, first.side)
            for u, phase in rotations:
                grids = u @ ((u.T @ grids @ u) * phase) @ u.T
            target[:] = grids.reshape(-1, n).T * root[band]

        list(pool.map(block, columns))

    with ThreadPoolExecutor(max_workers=threads) as pool:
        center = len(stages) // 2
        rotate(stages[center][0], stages[center][-1])
        factor = transformed
        if center:
            # For a palindrome U = C U_center C^T. Compose its left factor
            # and use one symmetric product, keeping all signed stages.
            factor = transformed.copy(order="F")
            for time, _, _, _, power in reversed(stages[:center]):
                rotate(time, power)
                stage = symmetric_product(transformed, pool)
                updated = np.empty_like(factor, order="F")

                def multiply(band):
                    updated[:, band] = stage @ factor[:, band]

                list(pool.map(multiply, product_columns))
                factor = updated
                del stage
        step = symmetric_product(factor, pool)
        del factor, transformed
        remaining = cell["q"]
        vector = ground
        while remaining > 3:
            if remaining & 1:
                vector = step @ vector
            step = symmetric_product(step, pool)
            remaining >>= 1
        for _ in range(remaining):
            vector = step @ vector
    return np.vdot(ground, vector)


def signal(state, cell, scalar, *, outer_threads=1):
    """Apply the paired finite Taylor operator in the original PF stage order."""
    import numpy as np

    vector = state.state.copy()
    prefix = cell["prefix"]
    actions = state.actions[:prefix + 1]
    q = cell["q"]
    order = (cell["K"] or 0) + 1
    spectrum = getattr(state, "tail_spectra", {}).get(prefix)
    schedule = signal_stages(state, cell)
    use_spectrum = spectrum is not None and spectral_candidate(state, cell)
    minimum = spectral_stage_minimum(state.tails[prefix], order) if use_spectrum else None
    stages = []
    for weight, count in schedule:
        time = cell["T"] * weight / q
        if count is None:
            stages.append((time, count, None, None, None))
            continue
        delta = time / count
        normalization = state.tail_normalizer(state.lambdas[prefix] * delta, cell["K"])
        power = None
        if use_spectrum and (outer_threads > 1 or count >= minimum):
            values, basis = spectrum.get()
            power = taylor_power(values, delta, order, normalization, count)
        stages.append((time, count, delta, normalization, power))
    accelerated = any(power is not None for _, _, _, _, power in stages)
    if accelerated:
        adjoint = basis.T if spectrum.real else basis.conj().T

    if outer_threads > 1 and use_spectrum:
        try:
            overlap = spin_outer_power(state, cell, basis, stages, outer_threads)
        except MemoryError:
            pass
        else:
            z = complex(overlap * np.exp(-1j * cell["T"] * scalar))
            if math.isfinite(abs(z)) and abs(z) <= 1 + 1e-9:
                return dict(candidate=cell, signal={"raw": {"real": z.real, "imag": z.imag}},
                            signal_kernel="hchain_spin_outer_power_v1")
        # Preserve the ordinary normalized signal and its range decision.
        return signal(state, cell, scalar)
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
