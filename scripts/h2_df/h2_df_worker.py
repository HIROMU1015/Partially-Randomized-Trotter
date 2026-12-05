"""H2 preparation leaves for the common H-chain optimizer."""
from functools import lru_cache
import hashlib
import json
import lzma
import math
import os

import h2_df_axes as pool
import h2_scope_backend as backend
from h2_df_schedule import calibration_design, design_key, digest, group_key, path_count, price_cells, read, rounds


def write(path, data):
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, allow_nan=False) + "\n")
    tmp.replace(path)


def write_price(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    events = data["events"]
    if events:
        archive = path.with_suffix(".events.json.xz")
        tmp = archive.with_suffix(f".{os.getpid()}.tmp")
        encoded = {}
        try:
            with tmp.open("xb") as raw, lzma.LZMAFile(raw, "wb", preset=1) as out:
                out.write(b"[")
                for batch_index, batch in enumerate(events):
                    out.write(b", [" if batch_index else b"[")
                    for event_index, event in enumerate(batch):
                        key = id(event)
                        if key not in encoded:
                            if len(encoded) == 256:
                                encoded.clear()
                            item = event if isinstance(event, dict) else event.to_dict()
                            encoded[key] = json.dumps(item, allow_nan=False).encode("ascii")
                        if event_index:
                            out.write(b", ")
                        out.write(encoded[key])
                    out.write(b"]")
                out.write(b"]\n")
            with tmp.open("rb") as stream:
                checksum = hashlib.file_digest(stream, "sha256").hexdigest()
            info = dict(file=archive.name, size_bytes=tmp.stat().st_size, sha256=checksum)
            tmp.replace(archive)
        finally:
            tmp.unlink(missing_ok=True)
        data = dict(data, events=info)
    # Publish the small receipt last so consumers only see a completed pair.
    write(path, data)


def read_price(path):
    receipt = read(path)
    events = receipt.get("events")
    if isinstance(events, dict):
        archive = path.with_suffix(".events.json.xz")
        if events["file"] != archive.name or archive.stat().st_size != events["size_bytes"]:
            raise ValueError(f"H2 price event archive differs for {path.name}")
    return receipt


STATE = None


def startup(assets, scope):
    head_blocks.cache_clear()
    return backend.startup(assets, scope)


@lru_cache(maxsize=24)
def head_blocks(prefix, time):
    import numpy as np
    from scipy.linalg import expm

    matrices = STATE.matrices[:prefix + 1]
    forward, reverse = (np.eye(len(matrices[0]), dtype=complex) for _ in range(2))
    for block in matrices:
        step = expm(-0.5j * time * block)
        forward = step @ forward
        reverse = reverse @ step
    return forward, reverse


def scalar(cell):
    prefix = cell["prefix"]
    if cell["method"] == "PR":
        return STATE.constant + STATE.preparations[prefix].extracted_identity_coefficient
    return STATE.constant + (STATE.identity[prefix] if cell["method"] == "B0I" else 0.0)


def signal(cell):
    import numpy as np
    from trotterlib.rte import finite_rte_distribution, finite_taylor_operator

    prefix, T, q = cell["prefix"], cell["T"], cell["q"]
    state = STATE.state
    normalized = np.eye(len(state), dtype=complex)
    core = STATE.helpers["core"]
    weights = core.weights(cell["formula"])
    r = cell["R_outer"]
    counts = [None] * len(weights)
    if r is not None:
        counts = (r,) if len(weights) == 1 else core.allocation(weights, r)
    for weight, count in zip(weights, counts, strict=True):
        t = T * weight / q
        forward, reverse = head_blocks(prefix, t)
        part = forward
        if count is not None:
            lam = STATE.lambdas[prefix]
            scaled = lam * (t / count)
            norm = finite_rte_distribution(scaled, cell["K"]).exact_finite_distribution
            step = finite_taylor_operator(STATE.tail[prefix] / lam, scaled, cell["K"])
            part = np.linalg.matrix_power(step / norm, count) @ forward
        normalized = (reverse @ part) @ normalized
    z = complex(np.vdot(state, np.linalg.matrix_power(normalized, q) @ state) * np.exp(-1j * T * scalar(cell)))
    if not math.isfinite(abs(z)) or abs(z) > 1 + 1e-9:
        raise ValueError("Invalid normalized H2 raw measurement mean")
    return dict(candidate=cell, signal={"raw": {"real": z.real, "imag": z.imag}})


def native_price(state, cell, index, cohort, scalar):
    from h2_df.h2_df_circuits import PriceFingerprints, fingerprint_context, hadamard_wrapper, reuse_sampled_events
    from trotterlib.rte import CompilerSettings
    from trotterlib.rte_compiled_cost import transpile_and_measure_cost

    prep = state.preparations[cell["prefix"]]
    if cell["R_outer"] is None:
        requests, seeds, laws = [], [], []
    else:
        with reuse_sampled_events():
            requests, seeds, laws = state.helpers["sample_requests"](cell, prep, cohort, index)
    compiler = CompilerSettings(("rz", "sx", "x", "cx"), None, None, 1, None, None, 17, "1.3.0")
    with fingerprint_context()() as session:
        fp = PriceFingerprints(session)
        evolution = state.pieces[cell["prefix"]].assemble(
            cell, state.helpers["core"], requests, scalar, fp.prepare,
        )
        def compile_axis(native, evolution, fp):
            wrapper = hadamard_wrapper(evolution.circuit, native)
            cost = transpile_and_measure_cost(wrapper, compiler, actual_circuit_fingerprint=fp.axes[native])
            if (cost.compiler_settings_hash != state.compiler or session.fingerprint(wrapper) != fp.axes[native]
                    or cost.rz_count <= 0):
                raise ValueError("Compiled native receipt fails compiler, fingerprint or price binding")
            receipt = dict(rz=cost.rz_count, fingerprint=fp.axes[native],
                metrics={key: getattr(cost, key) for key in ("rz_depth", "cx_count", "cx_depth", "total_depth", "circuit_size")})
            return receipt

        axes = (("X", "cosine"), ("Y", "sine"))
        if pool.use_spare_axis():
            prices = backend.compile_axis_pair(compile_axis, evolution, fp)
        else:
            prices = {native: compile_axis(native, evolution, fp) for _, native in axes}
        result = {axis: prices[native] for axis, native in axes}
    events = [request.rte_occurrence.events for request in requests]
    return dict(candidate=cell, index=index, cohort=cohort, axes=result, compiler=state.compiler,
                preparation_hash=prep.preparation_hash, seeds=seeds, laws=laws, events=events)


def price(cell, index, cohort):
    return native_price(STATE, cell, index, cohort, scalar(cell))


def preparation_priority(plan, run, size):
    """Rank pending preparation by the remaining work of the nearest Q3 candidate."""
    signals = {path.stem for path in (run / "signals").glob("*.json")}
    prices = {path.stem for path in (run / "prices").glob("*.json")}
    coarse = plan.get("exploration_priority", {})
    first = [case for case in plan["cases"] if coarse.get(case["id"], 0) == 0]
    first_signals = {cell["id"] for case in first for cell in case["rounds"]}
    first_groups = {group_key(cell) for case in first for cell in case["rounds"]}
    first_prices = {cell["id"] for design in plan["designs"] if design_key(design) in first_groups
                    for cell in (*design["anchors"], design["holdout"]) if cell is not None}
    missing_prices = {}
    price_effort = {}
    for cid, cell in price_cells(plan).items():
        remaining = sum(f"{cid}-{index}" not in prices for index in range(path_count(plan, cell)))
        if remaining:
            missing_prices[cid] = ("price", cid)
            price_effort[cid] = remaining * max(1, sum(size(cell)).bit_length())

    price_dependencies = {}
    for design in plan["designs"]:
        key = design_key(design)
        anchors = tuple(cell["id"] for cell in design["anchors"])
        if design["mode"] == "DIRECT":
            price_dependencies[key] = (frozenset(anchors), None)
        else:
            required = (*anchors, design["holdout"]["id"]) if design["holdout"] is not None else anchors
            price_dependencies[key] = (None, tuple(cid for cid in required if cid in missing_prices))

    scores = {}
    for case in plan["cases"]:
        required = {}
        for cell in case["rounds"]:
            cid = cell["id"]
            direct, fitted = price_dependencies[group_key(cell)]
            if direct is not None and cid not in direct:
                break
            if cid not in signals:
                # A long PR signal can occupy a CPU well beyond one short signal.
                repeats = cell["q"] * (cell["R_outer"] or 0)
                required["signal", cid] = cell["q"].bit_length() + repeats.bit_length()
            for dependency in (cid,) if direct is not None else fitted:
                if dependency in missing_prices:
                    required[missing_prices[dependency]] = price_effort[dependency]
        else:
            # Geometric buckets keep jobs with similar remaining work together
            # and limit the number of memory profiles scanned by the supervisor.
            score = sum(required.values()).bit_length()
            for key in required:
                scores[key] = min(scores.get(key, score), score)

    fallback = max(scores.values(), default=0) + 1

    def priority(job):
        kind, cell, _, _, _ = job
        first_ids = first_signals if kind == "signal" else first_prices
        return int(cell["id"] not in first_ids), scores.get((kind, cell["id"]), fallback)

    return priority
