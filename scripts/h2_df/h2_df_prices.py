"""RZ observations and Q3 input registration for the common H-chain runner."""
from collections import Counter
from fractions import Fraction
import hashlib
import sys

from trottertracks import rpe_hchain_preparation_validation as validation
from trottertracks.rpe_hchain_prices import features, fit_models, observation as read_observation, price_axes, register_prices
from h2_df_schedule import AXES, LABELS, design_key, digest, enc, exact, group_key, path_count, read, requested_width, select_cases
from h2_df_worker import read_price, write


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def receipt_counts(plan, cell, path, index):
    receipt = read_price(path)
    if validation.enabled(plan):
        return validation.price_counts(plan, cell, receipt, index)
    prefix = str(cell["prefix"])
    if "price_input_sources" in plan:
        identity = (receipt.get("price_input_source") == plan["price_input_sources"][prefix]
                    and bool(receipt.get("preparation_hash")))
    else:
        identity = receipt["preparation_hash"] == plan["verified_saved_preparations"][prefix]
    if (receipt["owner"] != plan["owner"] or receipt["compiler"] != plan["compiler"]
            or receipt["candidate"] != cell or receipt["index"] != index
            or receipt["cohort"] != plan["price_cohort"]
            or not identity):
        raise ValueError("Calibration receipt identity differs")
    values = {axis: receipt["axes"][axis]["rz"] for axis in AXES}
    if any(type(value) is not int or value <= 0 for value in values.values()):
        raise ValueError("H2 calibration receipt contains an invalid RZ count")
    return values


def observation(plan, cell, run, axis):
    return read_observation(sys.modules[__name__], plan, cell, run, axis)


def ready_batch(plan, run, methods, completed, require_all=()):
    """Return candidate inputs whose direct prices or entire fitted group have arrived."""
    signals = {p.stem for p in (run / "signals").glob("*.json")}
    prices = {p.stem for p in (run / "prices").glob("*.json")}

    def covered(cell):
        paths = path_count(plan, cell)
        return all(f"{cell['id']}-{i}" in prices for i in range(paths))

    direct, fitted = set(), set()
    for design in plan["designs"]:
        if design["mode"] == "DIRECT":
            direct.update(cell["id"] for cell in design["anchors"] if covered(cell))
        else:
            dependencies = [cell for cell in (*design["anchors"], design["holdout"]) if cell is not None]
            if all(covered(cell) for cell in dependencies):
                fitted.add(design_key(design))
    cases = [case for case in plan["cases"] if case["id"] not in completed and case["method"] in methods
             and all(cell["id"] in signals and (cell["id"] in direct or group_key(cell) in fitted)
                     for cell in case["rounds"])]
    outstanding = Counter(case["method"] for case in plan["cases"] if case["id"] not in completed)
    ready_counts = Counter(case["method"] for case in cases)
    cases = [case for case in cases if case["method"] not in require_all
             or ready_counts[case["method"]] == outstanding[case["method"]]]
    if cases and not require_all and (priority := plan.get("exploration_priority")):
        tier = min(priority[case["id"]] for case in cases)
        cases = [case for case in cases if priority[case["id"]] == tier]
    return select_cases(plan, cases)


def price_models(plan, run, *, require_holdout=False):
    return fit_models(sys.modules[__name__], plan, run, require_holdout=require_holdout)


def retain(path, data):
    if path.exists():
        if read(path) != data:
            raise ValueError(f"Frozen H2 input changed: {path.name}")
    else:
        write(path, data)


def candidate_inputs(run, plan, case, models):
    cid, method = case["id"], case["method"]
    folder = run / "cases" / cid
    folder.mkdir(parents=True, exist_ok=True)
    scope = plan["scope"]
    h = float(exact(scope["h"]))
    M = scope["M"]
    axes = price_axes(sys.modules[__name__], run, case, models)
    signals, canonical = [], []
    for cell in case["rounds"]:
        m = cell["m"]
        raw = read(run / "signals" / f"{cell['id']}.json")
        if raw["candidate"] != cell or raw["owner"] != plan["owner"]:
            raise ValueError("H2 signal belongs to a different physical schedule")
        signals.append(dict(m=m, candidate=raw["candidate"], signal=raw["signal"]))
        canonical.append(dict(m=m, q_PF=cell["q"], R_outer=cell["R_outer"], actual_delta_pf=cell["actual_step"]))
    evaluation = dict(binding=plan["binding"], M=M, formula=case["formula"], L_D=case["prefix"],
                      h=enc(Fraction(h)), delta_pf=enc(requested_width(scope, case)))
    config_path = folder / "CONFIGURATION.json"
    retain(config_path, dict(id=cid, spec=evaluation, rounds=canonical))
    signal_path = folder / "SIGNALS.json"
    retain(signal_path, dict(status="SIGNAL_PACKETS_READY", target=plan["target"], h=h, M=M,
                            compiler=plan["compiler"], run_id=plan["owner"], scope_owner=plan["owner"],
                            methods={LABELS[method]: signals}))
    entry = dict(configuration_id=cid, configuration=str(config_path), configuration_sha256=sha(config_path),
                 signal_packet=str(signal_path), signal_packet_sha256=sha(signal_path))
    price_path = register_prices(sys.modules[__name__], plan, LABELS[method], entry, axes)
    return axes, entry, price_path
