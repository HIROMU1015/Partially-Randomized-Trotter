"""PBS preparation worker for H6 candidates. The planned scope owns every call."""

import argparse
from functools import lru_cache
import hashlib
import json
import lzma
import math
import os
from pathlib import Path
import subprocess
from types import SimpleNamespace
import sys
import time

import h6_preparation_pool as pool
from h6_price_pruning import design_key, path_count, price_cells as planned_price_cells, pruning_state
from h6_scope import FORMULAS, calibration_design, case_rows, coarse_priorities, digest, exact, group_key, read, rounds


def write(path, data):
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, allow_nan=False) + "\n")
    tmp.replace(path)


def write_price(path, data):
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
            raise ValueError(f"H6 price event archive differs for {path.name}")
    return receipt


def fixed_inputs(assets):
    sys.path[:0] = [str(assets / "payload-bound"), str(assets / "representatives")]
    import run_full_m7 as fixed
    os.environ["H6_SCOPED_FINGERPRINT_SOURCE"] = str(assets / "optimizer-source/scripts/h46_b3_fast_fingerprint.py")
    return fixed, fixed.check()


def startup(assets, scope):
    if scope["system"] == "H8":
        from h8_scope_backend import startup as h8_startup
        return h8_startup(assets, scope)
    fixed, (q4, helpers, _, inputs, full, _) = fixed_inputs(assets)
    from run_signals import b0i_identity
    from h6_price_acceleration import CircuitPieces
    from trottertracks.resource_applicability.ax2b_h6_saved_completion_loader_v1 import load_h6_snapshot

    saved = assets / "payload-bound/inputs"
    ham, sector, _, state, metadata, _ = load_h6_snapshot(
        saved / "H6_snapshot.npz", read(saved / "H6_snapshot_receipt.json"), read(saved / "H6_df_receipt.json"),
    )
    cases = list(case_rows(scope, len(full.deterministic_blocks) - 1))
    prefixes = {c["prefix"] for c in cases}
    rank = len(full.deterministic_blocks) - 1
    preps = {p: helpers["prepare"](ham, p) for p in sorted(prefixes - {rank})}
    if any(p.hamiltonian_hash != inputs["scientific_binding"]["hamiltonian"] for p in preps.values()):
        raise ValueError("Prepared H6 blocks disagree with the frozen Hamiltonian")
    if rank in prefixes:
        preps[rank] = full
    lambdas = {p: preps[p].rte_preparation.symbolic_tail.lambda_r
               for p in {c["prefix"] for c in cases if c["method"] == "PR_DF"}}
    identity = {p: b0i_identity(ham, p) for p in {c["prefix"] for c in cases if c["method"] == "TRUNCATED_PF"}}
    for c in cases:
        c["rounds"] = list(rounds(scope, c, lambdas.get(c["prefix"])))
        c["id"] = digest({"binding": inputs["scientific_binding"], "case": c})  # logical scope, not the physical cache key
    # Reuse the archived occupation-basis kernel with exactly the same fragment ordering.
    scope_ = {}
    import numpy as np
    scope_["np"] = np
    q4.p.functions(q4.p.CARRIER, "scripts/h46_new2_core.py", ["occupation_one_body"], scope_)
    one_body = scope_["occupation_one_body"]
    matrices = [one_body(ham.one_body, sector)]
    for weight, fragment in zip(ham.lambdas, ham.g_matrices, strict=True):
        block = one_body(fragment, sector)
        matrices.append(weight * (block @ block))
    tail = {p: sum(matrices[p + 1:], np.zeros_like(matrices[0]))
            - preps[p].extracted_identity_coefficient * np.eye(len(state))
            for p in lambdas}
    return SimpleNamespace(cases=cases, binding=inputs["scientific_binding"], target=metadata["solver_energy"],
        compiler=fixed.COMPILER_HASH, helpers=helpers, preparations=preps,
        pieces={p: CircuitPieces(v) for p, v in preps.items()}, state=state, matrices=matrices,
        tail=tail, lambdas=lambdas, identity=identity, constant=ham.constant)


STATE = None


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
    if cell.get("system") == "H8":
        from h8_scope_backend import signal as h8_signal
        return h8_signal(STATE, cell, scalar(cell))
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
        raise ValueError("Invalid normalized H6 raw measurement mean")
    return dict(candidate=cell, signal={"raw": {"real": z.real, "imag": z.imag}})


def measured_pair_memory(cell):
    # The separate PBS comparison measured these two H6 PR-DF shapes.
    if cell.get("system", "H6") != "H6":
        return 0
    settings = (cell["method"], cell["formula"], cell["prefix"], cell["K"], cell["q"], cell["T"])
    if settings == ("PR", "2nd", 4, 2, 7, 3.2) and cell["R_outer"] in (169, 337):
        return 8 * pool.GIB  # 4.98 GiB observed peak plus 50% headroom, rounded up.
    return 0


def price(cell, index, cohort):
    from h6_price_acceleration import PriceFingerprints, fingerprint_context, hadamard_wrapper, reuse_sampled_events
    from trotterlib.rte import CompilerSettings
    from trotterlib.rte_compiled_cost import transpile_and_measure_cost

    prep = STATE.preparations[cell["prefix"]]
    if cell["R_outer"] is None:
        requests, seeds, laws = [], [], []
    else:
        with pool.price_phase("sample_events"), reuse_sampled_events():
            requests, seeds, laws = STATE.helpers["sample_requests"](cell, prep, cohort, index)
    compiler = CompilerSettings(("rz", "sx", "x", "cx"), None, None, 1, None, None, 17, "1.3.0")
    result = {}
    with fingerprint_context()() as session:
        with pool.price_phase("assemble_and_fingerprint"):
            fp = PriceFingerprints(session)
            evolution = STATE.pieces[cell["prefix"]].assemble(
                cell, STATE.helpers["core"], requests, scalar(cell), fp.prepare,
            )
        def compile_axis(native, _directory, evolution, fp):
            began = time.monotonic()
            wrapper = hadamard_wrapper(evolution.circuit, native)
            cost = transpile_and_measure_cost(wrapper, compiler, actual_circuit_fingerprint=fp.axes[native])
            if (cost.compiler_settings_hash != STATE.compiler or session.fingerprint(wrapper) != fp.axes[native]
                    or cost.rz_count <= 0):
                raise ValueError("Compiled H6 receipt fails compiler, fingerprint or price binding")
            receipt = dict(rz=cost.rz_count, fingerprint=fp.axes[native],
                metrics={key: getattr(cost, key) for key in ("rz_depth", "cx_count", "cx_depth", "total_depth", "circuit_size")})
            return receipt, time.monotonic() - began, pool.peak_rss()

        axes = (("X", "cosine"), ("Y", "sine"))
        if pool.use_spare_axis():
            from unittest.mock import patch
            import run_h6_df19_price_v2_q4 as fork_axes

            with patch.object(fork_axes, "price_axis", compile_axis):
                prices = fork_axes.parallel_axes(None, evolution, fp)
        else:
            prices = {native: compile_axis(native, None, evolution, fp) for _, native in axes}
        for axis, native in axes:
            result[axis], seconds, rss = prices[native]
            pool.record_price_phase(f"compile_{axis}", seconds, rss)
    events = [request.rte_occurrence.events for request in requests]
    return dict(candidate=cell, index=index, cohort=cohort, axes=result, compiler=STATE.compiler,
                preparation_hash=prep.preparation_hash, seeds=seeds, laws=laws, events=events)


def completed(job):
    kind, cell, index, path, owner = job
    if not path.exists():
        return False
    old = read_price(path) if kind == "price" else read(path)
    if (old["owner"] != owner or old["candidate"] != cell
            or kind == "price" and old["index"] != index):
        raise ValueError("Saved H6 preparation receipt belongs to a different input")
    return True


def mark_started(job, node=None):
    _, cell, _, path, owner = job
    try:
        with path.with_suffix(".started").open("x") as marker:
            record = dict(owner=owner, job=os.environ.get("PBS_JOBID"), candidate=cell["id"])
            if node is not None:
                record["node"] = node
            json.dump(record, marker)
    except FileExistsError:
        return False
    return True


def claim_preparation(job, node):
    return not completed(job) and mark_started(job, node)


def execute(job, *, node=None):
    kind, cell, index, path, owner = job
    if node is None:
        if completed(job):
            return
        if not mark_started(job):
            raise FileExistsError(f"Preparation already started: {path}")
    else:
        marker = read(path.with_suffix(".started"))
        if marker != dict(owner=owner, job=os.environ.get("PBS_JOBID"), candidate=cell["id"], node=node):
            raise ValueError("Preparation is owned by a different PBS worker")
    if kind == "price":
        cohort = getattr(STATE, "price_cohort", "H6_SCOPE_" + owner)
        receipt = dict(price(cell, index, cohort), owner=owner)
        with pool.price_phase("write_receipt"):
            write_price(path, receipt)
    else:
        write(path, dict(signal(cell), owner=owner))



def resume_plan(plan, previous, run, *, continue_q3=False):
    invalid = ("STOP.json", "ROUND_RESULT.json") if continue_q3 else ("STOP.json", "cases", "ROUND_RESULT.json")
    if previous == run or any((previous / name).exists() for name in invalid):
        raise ValueError("H6 predecessor must be a separate preparation-stage run without a STOP")
    raw = (previous / "PLAN.json").read_bytes()
    old = json.loads(raw)
    if any(old[key] != plan[key] for key in ("scope", "binding", "target", "compiler", "cases", "designs")):
        raise ValueError("H6 predecessor plan differs from the new physical schedule")
    source = dict(run=str(previous), owner=old["owner"], plan_sha256=hashlib.sha256(raw).hexdigest())
    cohort = old.get("price_cohort", "H6_SCOPE_" + old["owner"])
    result = dict(plan, owner=digest(dict(owner=plan["owner"], source=source, price_cohort=cohort)),
                  continued_from=source, price_cohort=cohort)
    if continue_q3:
        if plan["scope"]["system"] != "H8" or not (previous / "STOP_REQUESTED.json").is_file():
            raise ValueError("H8 Q3 continuation requires a normal Stop on its predecessor")
        result["q3_predecessors"] = [*old.get("q3_predecessors", []), str(previous)]
    return result


def inherit_jobs(jobs, plan, preparations):
    source = Path(plan["continued_from"]["run"])
    old_owner = plan["continued_from"]["owner"]
    pending, inherited = [], 0
    for job in jobs:
        kind, cell, index, path, owner = job
        origin = source / path.parent.name / path.name
        if completed(job):
            continue
        if not origin.is_file():
            pending.append(job)
            continue
        raw = origin.read_bytes()
        receipt = json.loads(raw)
        if receipt["owner"] != old_owner or receipt["candidate"] != cell:
            raise ValueError(f"H6 predecessor result identity differs: {origin}")
        if kind == "price" and (
            receipt["compiler"] != plan["compiler"] or receipt["index"] != index
            or receipt["cohort"] != plan["price_cohort"]
            or receipt["preparation_hash"] != preparations[cell["prefix"]].preparation_hash
        ):
            raise ValueError(f"H6 predecessor price source differs: {origin}")
        receipt.update(owner=owner, reused_source=dict(path=str(origin), owner=old_owner,
                                                       sha256=hashlib.sha256(raw).hexdigest()))
        if kind == "price" and isinstance(receipt["events"], dict):
            read_price(origin)
            old_archive = origin.with_suffix(".events.json.xz")
            with old_archive.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != receipt["events"]["sha256"]:
                    raise ValueError(f"H6 predecessor event archive checksum differs: {old_archive}")
            dest = path.with_suffix(".events.json.xz")
            if not dest.exists():
                os.link(old_archive, dest)
            elif not dest.samefile(old_archive):
                raise ValueError(f"H6 continuation event archive already exists: {dest}")
            write(path, receipt)
        elif kind == "price":
            write_price(path, receipt)
        else:
            write(path, receipt)
        inherited += 1
    return pending, inherited


def h8_preparation_priority(plan, run, size):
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
    for cid, cell in planned_price_cells(plan).items():
        remaining = sum(f"{cid}-{index}" not in prices for index in range(path_count(plan, cell)))
        if remaining:
            missing_prices[cid] = ("price", cid)
            price_effort[cid] = remaining * (pool.estimated_bytes(pool.price_profile(size(cell))) // pool.GIB)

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


def collect(scope, assets, run, signal_workers, price_workers, price_memory, saved_signal_path=None,
            previous=None, overlap=None, *, node=None, node_workers=1, continue_q3=False, spectral_signals=False):
    import fcntl

    run.mkdir(parents=True, exist_ok=True)
    if node_workers > 1 and (scope["system"] != "H8" or node is None or not 0 <= node < node_workers
                            or not os.environ.get("PBS_JOBID")):
        raise ValueError("H8 PBS team requires an allocated node and a valid worker index")
    lock_name = ".preparation.lock" if not node else f".preparation.node-{node}.lock"
    with (run / lock_name).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if previous is None:
            return collect_owned(scope, assets, run, signal_workers, price_workers, price_memory, saved_signal_path,
                                 overlap=overlap, node=node, node_workers=node_workers,
                                 spectral_signals=spectral_signals)
        with (previous / ".h6_scope.lock").open("rb") as predecessor:
            fcntl.flock(predecessor, fcntl.LOCK_SH | fcntl.LOCK_NB)
            return collect_owned(scope, assets, run, signal_workers, price_workers, price_memory,
                                 saved_signal_path, previous, overlap, node=node, node_workers=node_workers,
                                 continue_q3=continue_q3, spectral_signals=spectral_signals)


def collect_owned(scope, assets, run, signal_workers, price_workers, price_memory, saved_signal_path,
                  previous=None, overlap=None, *, node=None, node_workers=1,
                  continue_q3=False, spectral_signals=False):
    global STATE
    team = node_workers > 1
    secondary = team and node != 0
    if secondary:
        from h8_pbs_team import await_team
        membership = await_team(run, node, node_workers)
        if membership is None:
            write(run / f"PREPARATION_ERRORS.node-{node}.json", {})
            return 0
    STATE = startup(assets, scope)
    cases, binding, target, compiler = STATE.cases, STATE.binding, STATE.target, STATE.compiler
    designs = calibration_design(cases, scope)
    source_files = ["h6_scope_worker.py", "h6_scope.py", "run_h6_scope.py", "h6_price_acceleration.py",
                    "h6_preparation_pool.py", "h6_q3_memory.py"]
    h8 = scope.get("system") == "H8"
    if h8:
        from h8_pure_rte_pruning import FORECAST

        source_files += ["h8_scope_backend.py", "h6_price_pruning.py", "h8_q3_history.py",
                         "h8_pure_rte_pruning.py", "q3-pilot/h6_q3_adapter.py"]
        if Path(__file__).with_name(FORECAST).is_file():
            source_files.append(FORECAST)
    if team:
        source_files.append("h8_pbs_team.py")
    sources = {name: digest((Path(__file__).parent / name).read_text()) for name in source_files}
    controller = Path(__file__).resolve().parents[2] / "src/trottertracks/rpe_optimizer_concurrent.py"
    sources[controller.name] = digest(controller.read_text())
    owner = digest(dict(scope=scope, binding=binding, sources=sources,
                        preparations={str(p): pre.preparation_hash for p, pre in STATE.preparations.items()}))
    plan = dict(owner=owner, cases=cases, binding=binding, target=target, compiler=compiler, scope=scope,
                designs=list(designs.values()))
    if h8:
        plan["verified_saved_preparations"] = {str(k): v for k, v in STATE.preparation_sources.items()}
    coarse = None
    if scope.get("exploration_order") == "coarse_then_intermediate":
        coarse = coarse_priorities(scope, cases)
        plan["exploration_priority"] = coarse
        print(f"Exploration plan: {len(cases)} candidates, {list(coarse.values()).count(0)} coarse", flush=True)
    if previous is not None:
        plan = resume_plan(plan, previous, run, continue_q3=continue_q3)
        owner = plan["owner"]
        STATE.price_cohort = plan["price_cohort"]
    plan_path = run / "PLAN.json"
    if plan_path.exists() and read(plan_path) != plan:
        raise ValueError("PBS work belongs to a different frozen H6 scope")
    if secondary and membership["owner"] != owner:
        raise ValueError("H8 preparation worker has a different scientific binding")
    if not secondary:
        write(plan_path, plan)
        if continue_q3 and previous is not None and (previous / "PRICE_PRUNING.json").is_file():
            destination = run / "PRICE_PRUNING.json"
            prior_pruning = pruning_state(previous, plan["continued_from"]["owner"])
            if not destination.exists():
                write(destination, dict(prior_pruning, scope_owner=owner))
    for directory in ("signals", "prices"):
        (run / directory).mkdir(exist_ok=True)
    cells = {cell["id"]: cell for case in cases for cell in case["rounds"]}
    # A saved bundle must carry the same fixed scientific binding. PR also checks
    # its exact round candidate rather than borrowing a result from another kappa.
    if saved_signal_path and not secondary:
        saved = read(saved_signal_path)
        if (saved["target"] != target or saved["compiler"] != compiler or saved["h"] != float(exact(scope["h"]))
                or saved.get("scientific_binding") != binding):
            raise ValueError("Saved H6 signals differ from the frozen physical input")
        for rows in saved["methods"].values():
            for row in rows:
                candidate = row.get("candidate")
                if not candidate or candidate["id"] not in cells:
                    continue
                cell = cells[candidate["id"]]
                if any(candidate[key] != cell[key] for key in candidate if key in cell):
                    raise ValueError("Saved H6 signal has a foreign physical schedule")
                path = run / "signals" / f"{cell['id']}.json"
                if not path.exists() and not path.with_suffix(".started").exists():
                    write(path, dict(candidate=cell, signal=row["signal"], owner=owner,
                                     reused_source=str(saved_signal_path)))
    signal_jobs = [("signal", c, 0, run / "signals" / f"{c['id']}.json", owner) for c in cells.values()]
    price_cells = planned_price_cells(plan)
    price_jobs = [("price", cell, i, run / "prices" / f"{cell['id']}-{i}.json", owner)
                  for cell in price_cells.values() for i in range(path_count(plan, cell))]

    if previous is not None and not secondary:
        signal_total, price_total = len(signal_jobs), len(price_jobs)
        signal_jobs, signals = inherit_jobs(signal_jobs, plan, STATE.preparations)
        price_jobs, prices = inherit_jobs(price_jobs, plan, STATE.preparations)
        write(run / "CONTINUED_PREPARATION.json", dict(source=plan["continued_from"],
            price_cohort=STATE.price_cohort, imported_signals=signals, imported_prices=prices,
            existing_signals=signal_total-len(signal_jobs), existing_prices=price_total-len(price_jobs),
            pending_signals=len(signal_jobs), pending_prices=len(price_jobs)))

    if team and not secondary:
        team_path = run / "PBS_PREPARATION_TEAM.json"
        team_definition = dict(job=os.environ["PBS_JOBID"], count=node_workers, owner=owner)
        if team_path.exists() and read(team_path) != team_definition:
            raise ValueError("H8 preparation team differs from its saved allocation")
        write(team_path, team_definition)

    cache_bytes = 0

    def checkpoint(metrics):
        suffix = f".node-{node}" if secondary else ""
        if cache_bytes:
            metrics["h8_tail_spectrum_cache_bytes"] = cache_bytes
        write(run / f"{metrics['phase'].upper()}_PREPARATION_METRICS{suffix}.json", metrics)

    def size(cell):
        return pool.price_size(cell, STATE.pieces[cell["prefix"]].bound, FORMULAS[cell["formula"]])

    if h8:
        def refresh_priority():
            return h8_preparation_priority(plan, run, size)

        if spectral_signals or os.environ.get("H8_SPECTRAL_SIGNALS") == "1":
            from h8_scope_backend import prepare_tail_spectra

            cache_bytes = prepare_tail_spectra(STATE, (job[1] for job in signal_jobs if not job[3].is_file()))
            if cache_bytes:
                workspace = max(pool.estimated_bytes(pool.price_profile((4 * s.nbytes // 1024, 0)))
                                for s in STATE.tail_spectra.values())
                standby = overlap.standby_memory if overlap else 0
                if cache_bytes + workspace + standby > price_memory:
                    raise ValueError("H8 spectral cache and workspace exceed the preparation memory budget")
                price_memory -= cache_bytes

        def mixed_size(job):
            kind, cell, _, _, _ = job
            if kind == "price":
                return size(cell)
            spectrum = getattr(STATE, "tail_spectra", {}).get(cell["prefix"])
            # Reserve transient dense work arrays as well as the shared cache.
            return (4 * spectrum.nbytes // 1024, 0) if spectrum and cell["R_outer"] is not None else (0, 0)

        execute_options = {"node": node} if team else {}

        def measured_execute(job):
            kind = job[0]
            if kind == "signal":
                with pool.price_phase("signal"):
                    return execute(job, **execute_options)
            return execute(job, **execute_options)

        # Single supervisor accounts for both preparation types and Q3 reservations.
        errors = pool.prices(signal_jobs + price_jobs, measured_execute, price_workers, price_memory, size,
                             checkpoint, overlap=overlap, priority=refresh_priority(), size_for_job=mixed_size,
                             refresh_priority=refresh_priority,
                             skipped_prices=lambda: pruning_state(run, owner)["skip_price_cells"],
                             claim=(lambda job: claim_preparation(job, node)) if team else None,
                             stop_requested=(lambda: (run / "STOP_REQUESTED.json").is_file()) if team else None)
    else:
        errors = pool.signals(signal_jobs, execute, signal_workers, checkpoint)
        errors.update(pool.prices(price_jobs, execute, price_workers, price_memory, size, checkpoint,
                                  pair_memory_for=measured_pair_memory, overlap=overlap))
    error_name = f"PREPARATION_ERRORS.node-{node}.json" if secondary else "PREPARATION_ERRORS.json"
    write(run / error_name, errors)
    return 0


def node_resources(requested):
    # Resource discovery uses the controller package. Keep it in its own
    # process so the H8 preparation worker can import its fixed provider.
    src = str(Path(__file__).resolve().parents[2] / "src")
    probe = (
        "import json, sys\n"
        "sys.path.insert(0, sys.argv[1])\n"
        "from trottertracks.rpe_q3_resources import resource_snapshot\n"
        "print(json.dumps(resource_snapshot({})))\n"
    )
    caps = json.loads(subprocess.check_output([sys.executable, "-B", "-c", probe, src], text=True))
    cpus = min(len(os.sched_getaffinity(0)), caps["allowed_cpu_count"])
    memory = min([requested[2], *[caps[key] * 9 // 10 for key in
        ("allowed_memory_bytes", "remaining_group_memory_bytes") if caps[key] is not None]])
    return min(requested[0], cpus), min(requested[1], cpus), memory


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope", type=Path)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--run", type=Path)
    parser.add_argument("--saved-signals", type=Path)
    parser.add_argument("--continue-from", type=Path)
    parser.add_argument("--continue-q3", action="store_true")
    parser.add_argument("--spectral-signals", action="store_true")
    parser.add_argument("--signal-workers", type=int)
    parser.add_argument("--price-workers", type=int)
    parser.add_argument("--price-memory-bytes", type=int)
    parser.add_argument("--q3-overlap-fd", type=int)
    parser.add_argument("--allocated-cpus", type=int)
    parser.add_argument("--node-workers", type=int, default=1)
    parser.add_argument("--node-index", type=int)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.check:
        _, (_, _, _, inputs, full, runtime) = fixed_inputs(args.assets.resolve())
        from h6_price_acceleration import CircuitPieces
        from run_signals import b0i_identity
        from trotterlib.rte import finite_rte_distribution, finite_taylor_operator

        if not all(map(callable, (b0i_identity, finite_rte_distribution, finite_taylor_operator))):
            raise ValueError("H6 preparation helpers are unavailable")
        CircuitPieces(full)
        print(json.dumps(dict(status="H6_INPUT_CHECK_PASS", binding=inputs["scientific_binding"], runtime=runtime)))
        raise SystemExit(0)
    resources = (args.signal_workers, args.price_workers, args.price_memory_bytes)
    if args.scope is None or args.run is None or any(value is None or value < 1 for value in resources):
        parser.error("Preparation needs a scope, output directory, positive worker counts and a price memory budget")
    previous = args.continue_from.resolve() if args.continue_from else None
    overlap = None
    if args.q3_overlap_fd is not None:
        from multiprocessing.connection import Connection

        overlap = pool.Q3Overlap(Connection(args.q3_overlap_fd), args.allocated_cpus,
            standby_cpus=int(os.environ.get("H6_Q3_STANDBY_CPUS", "0")),
            standby_memory=int(os.environ.get("H6_Q3_STANDBY_BYTES", "0")))
    if args.node_workers > 1:
        resources = node_resources(resources)
        if min(resources) < 1:
            parser.error("H8 PBS worker has no available CPU or memory")
    raise SystemExit(collect(read(args.scope), args.assets.resolve(), args.run.resolve(), *resources,
                             args.saved_signals, previous, overlap,
                             node=args.node_index, node_workers=args.node_workers,
                             continue_q3=args.continue_q3, spectral_signals=args.spectral_signals))
