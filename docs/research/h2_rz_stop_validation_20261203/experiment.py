"""Run the isolated H2 stopping-rule experiment through the fixed price worker."""
import argparse
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from functools import partial
from fractions import Fraction
import gzip
from hashlib import sha256
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import resource
from time import monotonic, sleep
from types import SimpleNamespace

import h2_df_worker as worker
import h2_scope_backend as backend
from h2_df_schedule import AXES, enc, exact, group_key, physical_id, read
from trottertracks.rpe_hchain_adaptive_price import VALIDATION_Q

ROOT = Path(__file__).resolve().parent
SOURCE = "d76335a6566bed7abd3c16c6df57a2acfd183c17"
OLD_SOURCE = "f36402f90bcfcbcc4d556c7a952837dc5d7dd291"
OLD_PATH = "artifacts/resource_applicability/track_a_pf_common_H2_results/2026-10-22/native_results.json.gz"
GIB = 1024**3
MEMORY_BUDGET = 8 * GIB
HOST_RESERVE = 16 * GIB
PAIR_LIMIT = min(12, len(os.sched_getaffinity(0)))
HISTORY = {}
PLAN = None
RUN = None


def probe(template, q, r):
    step = exact(template["actual_step"])
    cell = dict(template, m=None, T=float(q * step), q=q, R_outer=r, calibration_only=True)
    return dict(cell, id=physical_id(cell))


def plan_experiment():
    state = worker.STATE
    fixed = backend.fixed_plan(backend.read(ROOT / "source/scripts/h2_df/scope.json"), state)
    series = {}
    for c in state.cases:
        method, ld, width = c["method"], c["prefix"], int(exact(c["width_over_h"]))
        pr = method == "PR_DF"
        widths = ({0: (1, 2), 1: (2, 8), 2: (2, 8)}[ld] if pr else (2, 16))
        if width not in widths:
            continue
        template = next(x for x in c["rounds"] if x["q"] == 64)
        if not math.isclose(template["delta"], width / 10, rel_tol=1e-15):
            continue
        scope = [x for x in c["rounds"] if group_key(x) == group_key(template) and x["q"] >= 64]
        label = f"{method}:{c['formula']}:{ld}:{width}h"
        if label not in series:
            anchors = [probe(template, 1, 1 if pr else None), probe(template, 2, 1 if pr else None)]
            if pr:
                anchors.append(probe(template, 1, 2))
            holdouts = [probe(template, q, 2 if pr else None) for q in VALIDATION_Q]
            series[label] = dict(method=method, formula=c["formula"], prefix=ld, width_over_h=width,
                                 step=template["actual_step"], anchors=anchors, holdouts=holdouts,
                                 fixed_target=probe(template, 64, 2 if pr else None),
                                 actual_targets=[], stability_targets=[])
        group = series[label]
        k = int(exact(c["kappa"])) if pr else None
        group["stability_targets"].extend(dict(cell=x, kappa=k) for x in scope)
        if k in (1, None):
            group["actual_targets"].append(dict(cell=template, kappa=k))
    assert len(series) == 30 and sum(s["method"] == "PR_DF" for s in series.values()) == 6
    assert all(len(s["actual_targets"]) == 1 for s in series.values())
    return dict(source=SOURCE, scope=fixed["scope"], compiler=fixed["compiler"], binding=fixed["binding"],
                preparation_hashes=state.preparation_sources, original_price_cohort=fixed["price_cohort"],
                cohort=fixed["price_cohort"], series=series, historic_native=OLD_SOURCE,
                historic_native_sha256=sha256((ROOT / "historical-pf.json.gz").read_bytes()).hexdigest(),
                validation_q=list(VALIDATION_Q), direct_target_q=64,
                plan_basis={
                    "PF": "Two well-separated exact dyadic requested widths, at all available prefixes and formulas.",
                    "PR": "Both low and higher step widths at every prefix. The largest tail (prefix 0) uses narrow widths because its actual qR rises rapidly. The actual q64 verification uses initial kappa=1; kappa=1,2,4 through m12 are used for the stability comparison.",
                    "paths": "Current provider indices 0..7 for the short ladder. The built-in seed includes physical ID, so each new q/R is a distinct sample. Separate indices 8..15 for q64. X/Y share sampled events.",
                    "rule_A": "Exact current estimate from anchors and prior failed probes; first 5% point match on both axes retains the pre-observation model.",
                    "rule_B": "Compare the pre-observation and updated exact OLS fits on all genuine q>=64 same-step optimization targets through m12 and the fixed q64 target. Stop only if both axes meet the 5% holdout criterion and both fits are positive and differ by at most 5% of the old prediction at every target. Retain the updated estimate at the stop.",
                    "PR_uncertainty": "Report point replay (for A/B parity), with separate approximate Welch intervals for 5% contrasts and explicit zero-variance qualification. Each fit uses cell-average paired X/Y prices with separate axis statistics.",
                    "chronology": "Freeze all q<=32 fits, first-stop decisions and q64 predictions before starting q64. No q128 measurement.",
                })


def history():
    historical = {}
    with gzip.open(ROOT / "historical-pf.json.gz", "rt") as stream:
        rows = json.load(stream)
    for row in rows:
        c = row["candidate"]
        if c["method"] not in {"FULL", "B0I"} or row["status"] != "PASS":
            continue
        for axis, cost in row["prices"].items():
            if (cost["compiler"] != PLAN["compiler"] or row["hamiltonian"] != PLAN["binding"]["hamiltonian"]
                    or row["state"] != PLAN["binding"]["state"] or
                    row["preparation_hash"] != PLAN["preparation_hashes"][str(c["prefix"])]
                    or not cost.get("phase_guard", {}).get("unchanged_gate_stream")):
                continue
            historical[(c["method"], c["formula"], c["prefix"], c["q"], axis)] = cost
    return historical


def observation_path(cell, index):
    return RUN / "prices" / f"{cell['id']}-{index}.json"


def measure(task):
    from trotterlib import rte_compiled_cost

    cell, index = task
    original_cost = rte_compiled_cost.transpile_and_measure_cost
    axes_charge = {}
    started = monotonic()
    prefix = cell["prefix"]
    print(f"BEGIN id={cell['id']} method={cell['method']} prefix={prefix} q={cell['q']} R={cell['R_outer']} path={index}",
          flush=True)

    def timed_cost(circuit, compiler, **kwargs):
        native_axis = ("cosine", "sine")[len(axes_charge)]
        current = monotonic()
        key = (cell["method"], cell["formula"], prefix, cell["q"], native_axis)
        old = HISTORY.get(key) if cell["T"] == 0.8 else None
        fingerprint_equal = bool(old and old["fingerprint"] == kwargs["actual_circuit_fingerprint"])
        if fingerprint_equal:
            cost = SimpleNamespace(**old["metrics"], compiler_settings_hash=old["compiler"])
            source = {"commit": OLD_SOURCE, "path": OLD_PATH, "axis": native_axis, "candidate": list(key[:-1])}
        else:
            cost = original_cost(circuit, compiler, **kwargs)
            source = None
        axes_charge[native_axis] = dict(seconds=monotonic() - current,
                                       reused=source, historical_fingerprint=old["fingerprint"] if old else None,
                                       current_fingerprint=kwargs["actual_circuit_fingerprint"])
        return cost

    rte_compiled_cost.transpile_and_measure_cost = timed_cost
    try:
        r = worker.price(cell, index, PLAN["cohort"])
    finally:
        rte_compiled_cost.transpile_and_measure_cost = original_cost
    events = Counter(event.taylor_order for batch in r.pop("events") for event in batch)
    if sum(events.values()) != cell["q"] * (cell["R_outer"] or 0):
        raise ValueError("Realized event count differs from the fixed schedule")
    r.update(owner=PLAN["cohort"], timing=axes_charge, path_wall_seconds=monotonic() - started,
             rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024, event_order_counts=dict(events))
    worker.write(observation_path(cell, index), r)
    print(f"DONE id={cell['id']} q={cell['q']} R={cell['R_outer']} path={index} "
          f"X={r['axes']['X']['rz']} Y={r['axes']['Y']['rz']} {r['path_wall_seconds']:.2f}s RSS={r['rss_bytes']/GIB:.3f}GiB",
          flush=True)
    return r["rss_bytes"]


def task_key(task):
    cell, index = task
    pieces = backend.RANK
    formula_factor = {"2nd": 1, "4th": 3, "4th(m5_best)": 11}[cell["formula"]]
    return cell["q"] * (formula_factor * (pieces + cell["prefix"]) + 6 * (cell["R_outer"] or 0)), index


def available_memory():
    with open("/proc/meminfo") as stream:
        return int(next(line.split()[1] for line in stream if line.startswith("MemAvailable:"))) * 1024


def compile_phase(kind):
    if kind == "long":
        forecasts = RUN / "frozen_predictions.json"
        if not forecasts.is_file() or read(forecasts)["plan_sha256"] != sha256((RUN / "plan.json").read_bytes()).hexdigest():
            raise ValueError("The q64 phase needs the original, frozen small-q predictions")
    cells = {}
    for group in PLAN["series"].values():
        selected = (group["anchors"] + group["holdouts"] if kind == "short" else
                    [group["fixed_target"], *(x["cell"] for x in group["actual_targets"])])
        for c in selected:
            cells[c["id"]] = c
    tasks = {}
    for c in cells.values():
        indices = (range(8) if kind == "short" else range(8, 16)) if c["R_outer"] is not None else (0,)
        for index in indices:
            path = observation_path(c, index)
            if path.is_file():
                old = read(path)
                if (old["candidate"]["id"] != c["id"] or old["cohort"] != PLAN["cohort"]
                        or old["index"] != index or old["compiler"] != PLAN["compiler"]):
                    raise ValueError(f"Incompatible saved observation: {path}")
            else:
                tasks[c["id"], index] = (c, index)
    todo = sorted(tasks.values(), key=task_key, reverse=True)
    if not todo:
        return
    initial = [next((t for t in todo if t[0]["method"] == method), None) for method in ("PR", "FULL")]
    started = monotonic()
    largest_measured = 0
    for t in filter(None, initial):
        while available_memory() < HOST_RESERVE + 2 * GIB:
            print("WAIT_MEMORY pilot", flush=True)
            sleep(15)
        with ProcessPoolExecutor(max_workers=1, mp_context=mp.get_context("fork")) as pool:
            largest_measured = max(largest_measured, pool.submit(measure, t).result())
        todo.remove(t)
    # The largest PR and Full PF representatives run alone. Reserve twice the
    # observed peak per subsequent worker and keep independent host headroom.
    reserve = max(512 * 1024**2, 2 * largest_measured)
    width = max(1, min(PAIR_LIMIT, MEMORY_BUDGET // reserve))
    print(f"MEMORY phase={kind} pilot_peak={largest_measured/GIB:.3f}GiB workers={width} "
          f"reservation={reserve/GIB:.3f}GiB", flush=True)
    pending = set()
    with ProcessPoolExecutor(max_workers=width, mp_context=mp.get_context("fork"),
                             initializer=None) as pool:
        while todo or pending:
            while todo and len(pending) < min(width, max(1, MEMORY_BUDGET // reserve)):
                if available_memory() < HOST_RESERVE + reserve * (len(pending) + 1):
                    break
                pending.add(pool.submit(measure, todo.pop(0)))
            if pending:
                done, pending = wait(pending, timeout=15, return_when=FIRST_COMPLETED)
                for f in done:
                    reserve = max(reserve, 2 * f.result())
            elif todo:
                print("WAIT_MEMORY batch", flush=True)
                sleep(15)
    worker.write(RUN / f"{kind}_execution.json", dict(new_pairs=len(tasks), seconds=monotonic() - started,
                                                      maximum_working_processes=width, memory_planning_bytes=MEMORY_BUDGET))


def main():
    global PLAN, RUN, HISTORY
    from qiskit import transpile
    from trotterlib import rte_compiled_cost

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("short", "long"))
    parser.add_argument("--run", type=Path, default=ROOT / "run01")
    opts = parser.parse_args()
    RUN = opts.run.resolve()
    (RUN / "prices").mkdir(parents=True, exist_ok=True)
    rte_compiled_cost.transpile = partial(transpile, num_processes=1)
    worker.STATE = worker.startup(ROOT / "assets", read(ROOT / "source/scripts/h2_df/scope.json"))
    PLAN = plan_experiment()
    plan_path = RUN / "plan.json"
    if plan_path.exists() and read(plan_path) != PLAN:
        raise ValueError("Frozen experimental plan differs")
    if not plan_path.exists():
        worker.write(plan_path, PLAN)
    HISTORY = history()
    compile_phase(opts.phase)


if __name__ == "__main__":
    main()
