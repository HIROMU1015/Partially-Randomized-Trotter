"""RZ observations and Q3 input registration for the common H-chain runner."""
from collections import Counter
from fractions import Fraction
import hashlib
from trottertracks import price_model_validation as linear
from trottertracks import rpe_hchain_preparation_validation as validation
from h2_df_schedule import AXES, LABELS, design_key, digest, enc, exact, group_key, path_count, read, requested_width, select_cases
from h2_df_worker import read_price, write


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def features(cell):
    q = cell["q"]
    return {"one": 1, "q": q, "qR": q * (cell["R_outer"] or 0)}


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
    n_paths = path_count(plan, cell)
    values, sources = [], []
    for i in range(n_paths):
        path = run / "prices" / f"{cell['id']}-{i}.json"
        values.append(receipt_counts(plan, cell, path, i)[axis])
        sources.append(dict(path=str(path), sha256=sha(path)))
    return Fraction(sum(values), n_paths), sources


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
    models, errors = {}, {}
    for design in plan["designs"]:
        key = design_key(design)
        calibration_step = design["calibration_step"]
        names = ("one", "q", "qR") if design["mode"] == "AFFINE_QR" else ("one", "q")
        for axis in AXES:
            try:
                if calibration_step != design["target_step"]:
                    raise ValueError("H2 price calibration must match the target physical step")
                direct = {}
                for cell in design["anchors"]:
                    if group_key(cell) != key:
                        raise ValueError("H2 calibration anchor belongs to a different price group")
                    try:
                        mean, proof = observation(plan, cell, run, axis)
                    except (OSError, ValueError, KeyError) as error:
                        if design["mode"] != "DIRECT":
                            raise
                        errors[str((key, axis, cell["id"]))] = str(error)
                        continue
                    direct[cell["id"]] = dict(price=enc(mean), source=proof)
                holdout = design["holdout"]
                if holdout is not None and group_key(holdout) != key:
                    raise ValueError("H2 holdout belongs to a different price group")
                if design["mode"] == "DIRECT":
                    models[key, axis] = dict(direct=direct, estimate=None, holdout=None)
                    if design.get("reason"):
                        errors[str((key, axis))] = design["reason"]
                    continue
                route = dict(binding=plan["binding"], mode=key[0], formula=key[1], prefix=key[2],
                             actual_step=calibration_step, K=key[4])
                pr = key[0] == "PR"
                records = [
                    linear.record(cell_id=cell["id"], role="CALIBRATION", route=route, axis=axis,
                        features={name: features(cell)[name] for name in names},
                        rz_count=direct[cell["id"]]["price"],
                        kind="DIRECT_COMPILED_FINITE_SAMPLE" if pr else "DIRECT_COMPILED_DETERMINISTIC",
                        source=direct[cell["id"]]["source"], implementation={"lowering_id": "symmetric_directional"},
                        profile={"compiler": plan["compiler"]}, n_paths=plan["scope"]["price_paths"] if pr else None,
                        law={"model": "ideal_finite_RTE_law", "K": key[4]} if pr else None)
                    for cell in design["anchors"]
                ]
                estimate = linear.fit(records, features=names,
                                      design_source={"maximum_direct_round": plan["scope"]["calibration_max_m"],
                                                     "target_step": design["target_step"]})
                estimate["extrapolation_scope"] = "CONDITIONAL_SAME_STEP"
                comparison = None
                if holdout is not None:
                    try:
                        observed, proof = observation(plan, holdout, run, axis)
                        predicted = linear.predict(estimate, features(holdout))
                        direct[holdout["id"]] = dict(price=enc(observed), source=proof)
                        comparison = dict(observed=enc(observed), predicted=enc(predicted),
                            relative_error=enc((predicted-observed)/observed), source=proof, refit=False)
                    except (OSError, ValueError) as error:
                        if require_holdout:
                            raise
                        comparison = dict(status="HOLDOUT_UNAVAILABLE", reason=str(error), refit=False)
                models[key, axis] = dict(direct=direct, estimate=estimate, holdout=comparison)
            except (OSError, ValueError, KeyError) as error:
                errors[str((key, axis))] = str(error)
    return models, errors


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
    axes, signals, canonical = [], [], []
    for cell in case["rounds"]:
        m = cell["m"]
        raw = read(run / "signals" / f"{cell['id']}.json")
        if raw["candidate"] != cell or raw["owner"] != plan["owner"]:
            raise ValueError("H2 signal belongs to a different physical schedule")
        signals.append(dict(m=m, candidate=raw["candidate"], signal=raw["signal"]))
        canonical.append(dict(m=m, q_PF=cell["q"], R_outer=cell["R_outer"], actual_delta_pf=cell["actual_step"]))
        for axis in AXES:
            model = models[group_key(cell), axis]
            if cell["id"] in model["direct"]:
                axis_price = model["direct"][cell["id"]]
                price = exact(axis_price["price"])
                kind, evidence = "DIRECT_COMPILED_RZ", axis_price["source"]
            else:
                estimate = model["estimate"]
                if estimate is None:
                    raise ValueError(f"H2 price missing at {m}/{axis}: insufficient same-step calibration")
                step = estimate["domain"]["route"]["actual_step"]
                if step != cell["actual_step"]:
                    raise ValueError(f"H2 price model step differs from the physical step at {m}/{axis}")
                price = linear.predict(estimate, features(cell))
                kind = "CONDITIONAL_COMPILED_PRICE_MODEL"
                proof = run / "price_models" / f"{digest(str((group_key(cell), axis)))}.json"
                evidence = dict(path=str(proof), sha256=sha(proof), direct_observation=False,
                                calibration_step=step,
                                target_step=cell["actual_step"])
            if price <= 0:
                raise ValueError(f"Nonpositive H2 price prediction at {m}/{axis}")
            axes.append(dict(m=m, axis=axis, kind=kind, status="ADMITTED", qualified_E_C=False,
                             unit_price_RZ=enc(price), price_evidence=evidence, physical_id=cell["id"]))
    evaluation = dict(binding=plan["binding"], M=M, formula=case["formula"], L_D=case["prefix"],
                      h=enc(Fraction(h)), delta_pf=enc(requested_width(scope, case)))
    config_path = folder / "CONFIGURATION.json"
    retain(config_path, dict(id=cid, spec=evaluation, rounds=canonical))
    signal_path = folder / "SIGNALS.json"
    retain(signal_path, dict(status="SIGNAL_PACKETS_READY", target=plan["target"], h=h, M=M,
                            compiler=plan["compiler"], run_id=plan["owner"], scope_owner=plan["owner"],
                            methods={LABELS[method]: signals}))
    price_path = folder / "REGISTERED_PRICES.json"
    entry = dict(configuration_id=cid, configuration=str(config_path), configuration_sha256=sha(config_path))
    retain(price_path, dict(scope=scope["system"] + "_SCOPED_CONDITIONAL_COST", compiler=plan["compiler"],
                           signal_packet_sha256=sha(signal_path), methods={LABELS[method]: dict(entry, axes=axes)}))
    return axes, dict(entry, signal_packet=str(signal_path), signal_packet_sha256=sha(signal_path)), price_path
