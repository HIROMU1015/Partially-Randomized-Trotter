"""RZ observations and Q3 input registration for the common H-chain runner."""
from collections import Counter
from fractions import Fraction
import hashlib
from statistics import variance
from trottertracks import price_model_validation as linear
from trottertracks.rpe_hchain_scope import H2_MAX_Q3_HORIZON
from h2_df_schedule import (AXES, LABELS, design_key, digest, enc, exact, group_key,
                            path_count, price_key, read, select_cases)
from h2_df_worker import read_price, write
import h2_df_price_stopping as stopping


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def features(cell):
    q = cell["q"]
    return {"one": 1, "q": q, "qR": q * (cell["R_outer"] or 0)}


def receipt_counts(plan, cell, path, index):
    receipt = read_price(path)
    if (receipt["owner"] != plan["owner"] or receipt["compiler"] != plan["compiler"]
            or receipt["candidate"] != cell or receipt["index"] != index
            or receipt["cohort"] != plan["price_cohort"]
            or receipt["preparation_hash"] != plan["verified_saved_preparations"][str(cell["prefix"])]):
        raise ValueError("H2 calibration receipt identity differs")
    values = {axis: receipt["axes"][axis]["rz"] for axis in AXES}
    if any(type(value) is not int or value <= 0 for value in values.values()):
        raise ValueError("H2 calibration receipt contains an invalid RZ count")
    return values


def observation(plan, cell, run, axis, n_paths=None, *, samples=None):
    if n_paths is None:
        n_paths = path_count(plan, cell)
    values, sources = [], []
    for i in range(n_paths):
        path = run / "prices" / f"{cell['id']}-{i}.json"
        values.append(receipt_counts(plan, cell, path, i)[axis])
        sources.append(dict(path=str(path), sha256=sha(path)))
    if samples is not None:
        samples[cell['id']] = values
    return Fraction(sum(values), n_paths), sources


def prediction_variance(anchors, holdout, names, samples):
    design = [[Fraction(features(cell)[name]) for name in names] for cell in anchors]
    columns = list(zip(*design, strict=True))
    gram = [[sum(a*b for a, b in zip(i, j, strict=True)) for j in columns] for i in columns]
    probe = [Fraction(features(holdout)[name]) for name in names]
    solution = linear._solve(gram, probe)
    weights = [sum(a*b for a, b in zip(row, solution, strict=True)) for row in design]
    variances = [variance(samples[c['id']]) / len(samples[c['id']]) for c in anchors]
    return sum(float(weight**2 * component) for weight, component in zip(weights, variances, strict=True))


def freeze_validation_forecast(plan, design, run):
    """Record the exact fit and prediction before its held-out work is requested."""
    holdout = design['holdout']
    path = run / 'price_forecasts' / (holdout['id'] + '.json')
    if not path.is_file() and any((run/'prices'/f"{holdout['id']}-{i}.json").is_file()
                                  for i in range(stopping.LOOKS[-1])):
        raise ValueError('H2 matched-R validation receipts lack their frozen prediction')
    fitted, errors = price_models(dict(plan, designs=[dict(design, holdout=None)]), run)
    if len(fitted) != len(AXES):
        raise ValueError(f'H2 matched-R calibration unavailable: {errors}')
    models = {axis: model['estimate'] for (_, axis), model in fitted.items()}
    predicted = {axis: enc(linear.predict(model, features(holdout))) for axis, model in models.items()}
    path.parent.mkdir(exist_ok=True)
    retain(path, dict(candidate=holdout, models=models, predicted=predicted))
    return predicted


def ready_batch(plan, run, methods, completed, require_all=()):
    """Return candidate inputs whose direct prices or entire fitted group have arrived."""
    signals = {p.stem for p in (run / "signals").glob("*.json")}
    prices = {p.stem for p in (run / "prices").glob("*.json")}

    def covered(cell, counts):
        paths = counts.get(cell['id'], path_count(plan, cell))
        return all(f"{cell['id']}-{i}" in prices for i in range(paths))

    direct, fitted = set(), set()
    for design in plan["designs"]:
        if plan.get('h2_price_stopping') is True and design.get('adaptive_status') not in ('DIRECT', 'VALIDATED'):
            continue
        counts = design.get('path_counts', {})
        if design["mode"] == "DIRECT":
            direct.update(cell["id"] for cell in design["anchors"] if covered(cell, counts))
        else:
            dependencies = [cell for cell in (*design["anchors"], design["holdout"]) if cell is not None]
            if all(covered(cell, counts) for cell in dependencies):
                fitted.add(design_key(design))
    cases = [case for case in plan["cases"] if case["id"] not in completed and case["method"] in methods
             and all(cell["id"] in signals and (cell["id"] in direct or price_key(plan, cell) in fitted)
                     for cell in case["rounds"])]
    def q3_horizon(case):
        return case.get("M", plan["scope"]["M"]) <= H2_MAX_Q3_HORIZON

    outstanding = Counter(case["method"] for case in plan["cases"]
                          if case["id"] not in completed and q3_horizon(case))
    ready_counts = Counter(case["method"] for case in cases if q3_horizon(case))
    cases = [case for case in cases if case["method"] not in require_all
             or not q3_horizon(case)
             or ready_counts[case["method"]] == outstanding[case["method"]]]
    if cases and not require_all and (priority := plan.get("exploration_priority")):
        tier = min(priority[case["id"]] for case in cases)
        cases = [case for case in cases if priority[case["id"]] == tier]
    return select_cases(plan, cases)


def price_models(plan, run, *, require_holdout=False):
    models, errors = {}, {}
    for design in plan["designs"]:
        key = design_key(design)
        family = key[:5]
        calibration_step = design["calibration_step"]
        names = ("one", "q", "qR") if design["mode"] == "AFFINE_QR" else ("one", "q")
        counts = design.get('path_counts', {})
        for axis in AXES:
            try:
                if calibration_step != design["target_step"]:
                    raise ValueError("H2 price calibration must match the target physical step")
                direct = {}
                samples = {} if 'matched_R' in design else None
                for cell in design["anchors"]:
                    if group_key(cell) != family:
                        raise ValueError("H2 calibration anchor belongs to a different price group")
                    try:
                        mean, proof = observation(plan, cell, run, axis, counts.get(cell['id']), samples=samples)
                    except (OSError, ValueError, KeyError) as error:
                        if design["mode"] != "DIRECT":
                            raise
                        errors[str((key, axis, cell["id"]))] = str(error)
                        continue
                    direct[cell["id"]] = dict(price=enc(mean), source=proof)
                holdout = design["holdout"]
                if holdout is not None and price_key(plan, holdout) != key:
                    raise ValueError("H2 holdout belongs to a different price group")
                if design["mode"] == "DIRECT":
                    models[key, axis] = dict(direct=direct, estimate=None, holdout=None)
                    if design.get("reason"):
                        errors[str((key, axis))] = design["reason"]
                    continue
                route = dict(binding=plan["binding"], mode=key[0], formula=key[1], prefix=key[2],
                             actual_step=calibration_step, K=key[4])
                pr = key[0] == "PR"
                if 'matched_R' in design:
                    route['R_outer'] = design['matched_R']

                def record(cell):
                    return linear.record(cell_id=cell["id"], role="CALIBRATION", route=route, axis=axis,
                        features={name: features(cell)[name] for name in names},
                        rz_count=direct[cell["id"]]["price"],
                        kind="DIRECT_COMPILED_FINITE_SAMPLE" if pr else "DIRECT_COMPILED_DETERMINISTIC",
                        source=direct[cell["id"]]["source"], implementation={"lowering_id": "symmetric_directional"},
                        profile={"compiler": plan["compiler"]},
                        n_paths=counts.get(cell['id'], path_count(plan, cell)) if pr else None,
                        law={"model": "ideal_finite_RTE_law", "K": key[4]} if pr else None)

                records = [record(cell) for cell in design['anchors']]
                design_source = dict(target_step=design['target_step'])
                if plan.get('h2_price_stopping') is True:
                    design_source['maximum_direct_q'] = max(c['q'] for c in
                                                           (*design['anchors'], *design['adaptive_holdouts']))
                else:
                    design_source['maximum_direct_round'] = plan['scope']['calibration_max_m']
                estimate = linear.fit(records, features=names, design_source=design_source)
                estimate["extrapolation_scope"] = "CONDITIONAL_SAME_STEP"
                comparison = None
                if holdout is not None:
                    try:
                        observed, proof = observation(plan, holdout, run, axis, counts.get(holdout['id']), samples=samples)
                        predicted = linear.predict(estimate, features(holdout))
                        direct[holdout["id"]] = dict(price=enc(observed), source=proof)
                        comparison = dict(observed=enc(observed), predicted=enc(predicted),
                            relative_error=enc((predicted-observed)/observed), source=proof, refit=False)
                        if samples is not None:
                            fitted = prediction_variance(design['anchors'], holdout, names, samples)
                            comparison.update(stopping.assess(predicted, observed, samples[holdout['id']], fitted))
                        if design.get('refit_holdout'):
                            estimate = linear.fit([*records, record(holdout)], features=names, design_source=design_source)
                            estimate['extrapolation_scope'] = 'CONDITIONAL_SAME_STEP'
                            comparison['refit'] = True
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


def registration_root(run, plan):
    """Keep earlier registrations readable when the frozen scope changes price policy."""
    return run / 'h2-price-stop' if plan.get('h2_price_continuation') is True else run


def candidate_inputs(run, plan, case, models):
    cid, method = case["id"], case["method"]
    registered = registration_root(run, plan)
    folder = registered / 'cases' / cid
    folder.mkdir(parents=True, exist_ok=True)
    scope = plan["scope"]
    h = float(exact(scope["h"]))
    M = case.get("M", scope["M"])
    axes, signals, canonical = [], [], []
    for cell in case["rounds"]:
        m = cell["m"]
        raw = read(run / "signals" / f"{cell['id']}.json")
        if raw["candidate"] != cell or raw["owner"] != plan["owner"]:
            raise ValueError("H2 signal belongs to a different physical schedule")
        signals.append(dict(m=m, candidate=raw["candidate"], signal=raw["signal"]))
        canonical.append(dict(m=m, q_PF=cell["q"], R_outer=cell["R_outer"], actual_delta_pf=cell["actual_step"]))
        for axis in AXES:
            key = price_key(plan, cell)
            model = models[key, axis]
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
                proof = registered / 'price_models' / f"{digest(str((key, axis)))}.json"
                evidence = dict(path=str(proof), sha256=sha(proof), direct_observation=False,
                                calibration_step=step,
                                target_step=cell["actual_step"])
            if price <= 0:
                raise ValueError(f"Nonpositive H2 price prediction at {m}/{axis}")
            axes.append(dict(m=m, axis=axis, kind=kind, status="ADMITTED", qualified_E_C=False,
                             unit_price_RZ=enc(price), price_evidence=evidence, physical_id=cell["id"]))
    evaluation = dict(binding=plan["binding"], M=M, formula=case["formula"], L_D=case["prefix"],
                      h=enc(Fraction(h)), delta_pf=enc(Fraction(h) * exact(case["width_over_h"])))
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
