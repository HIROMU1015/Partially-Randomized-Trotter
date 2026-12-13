"""Fit and register fixed H-chain receipts through the provider's evidence readers."""
from copy import deepcopy
from fractions import Fraction
import hashlib
import json
from pathlib import Path

from . import price_model_validation as linear


class PriceModelHold(ValueError):
    def __init__(self, kind, detail):
        super().__init__(detail)
        self.kind = kind


class PriceModels(dict):
    """Preserve the provider's calibration diagnosis until a case needs that axis."""

    def __init__(self, models, errors):
        super().__init__(models)
        self.r_bounds = {}
        self.errors = {key: ('CALIBRATION_UNAVAILABLE', reason)
                       for key, reason in (errors or {}).items()}

    def __missing__(self, key):
        error = self.errors.get(str(key))
        if error is not None:
            raise PriceModelHold(*error)
        raise PriceModelHold('MODEL_UNAVAILABLE', f'Price model unavailable for {key}')


def same_receipts(previous, current, run, cell):
    """Verify changed locations against the attested receipt name, bytes and other fields."""
    if len(previous) != len(current):
        return False
    for i, (old, new) in enumerate(zip(previous, current)):
        if old == new:
            continue
        name = f'{cell}-{i}.json'
        path = run / 'prices' / name
        if (path.name != name or Path(old['path']).parts[-2:] != ('prices', name)
                or new['path'] != str(path) or dict(old, path=str(path)) != new):
            return False
        with path.open('rb') as file:
            if hashlib.file_digest(file, 'sha256').hexdigest() != old['sha256']:
                return False
    return True


def same_relocated_model(saved, current, run):
    """Only rebase receipt locations attested by the saved and currently verified observations."""
    def identical(document):
        # JSON scalar types and signed floating-point zeros are part of fixed inputs.
        return json.dumps(document, sort_keys=True, allow_nan=False, separators=(',', ':'))

    if saved == current:
        return identical(saved) == identical(current)
    if not isinstance(saved, dict):
        return False
    rebased = deepcopy(saved)
    locations = {}
    for cell, measurement in rebased['direct'].items():
        fresh = current['direct'].get(cell)
        if fresh is None or not same_receipts(measurement['source'], fresh['source'], run, cell):
            return False
        for old, new in zip(measurement['source'], fresh['source']):
            locations[old['path'], old['sha256']] = new['path']
            old['path'] = new['path']

    def relocate_sources(record):
        for item in record.get('source', ()):
            key = item['path'], item['sha256']
            if key in locations:
                item['path'] = locations[key]

    for anchor in (rebased.get('estimate') or {}).get('calibration', ()):
        relocate_sources(anchor)
    if rebased.get('holdout'):
        relocate_sources(rebased['holdout'])
    return rebased == current and identical(rebased) == identical(current)


def features(cell):
    q = cell["q"]
    return {"one": 1, "q": q, "qR": q * (cell["R_outer"] or 0)}


def observation(provider, plan, cell, run, axis):
    n_paths = provider.path_count(plan, cell)
    values, sources = [], []
    for i in range(n_paths):
        path = run / "prices" / f"{cell['id']}-{i}.json"
        values.append(provider.receipt_counts(plan, cell, path, i)[axis])
        sources.append(dict(path=str(path), sha256=provider.sha(path)))
    return Fraction(sum(values), n_paths), sources


def fit_models(provider, plan, run, *, require_holdout=False):
    models, errors = {}, {}
    for design in plan["designs"]:
        key = provider.design_key(design)
        calibration_step = design["calibration_step"]
        names = ("one", "q", "qR") if design["mode"] == "AFFINE_QR" else ("one", "q")
        for axis in ("X", "Y"):
            try:
                if calibration_step != design["target_step"]:
                    raise ValueError("H-chain price calibration must match the target physical step")
                direct = {}
                for cell in design["anchors"]:
                    if provider.group_key(cell) != key:
                        raise ValueError("H-chain calibration anchor belongs to a different price group")
                    try:
                        mean, proof = observation(provider, plan, cell, run, axis)
                    except (OSError, ValueError, KeyError) as error:
                        if design["mode"] != "DIRECT":
                            raise
                        errors[str((key, axis, cell["id"]))] = str(error)
                        continue
                    direct[cell["id"]] = dict(price=provider.enc(mean), source=proof)
                holdout = design["holdout"]
                if holdout is not None and provider.group_key(holdout) != key:
                    raise ValueError("H-chain holdout belongs to a different price group")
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
                        observed, proof = observation(provider, plan, holdout, run, axis)
                        predicted = linear.predict(estimate, features(holdout))
                        direct[holdout["id"]] = dict(price=provider.enc(observed), source=proof)
                        comparison = dict(observed=provider.enc(observed), predicted=provider.enc(predicted),
                            relative_error=provider.enc((predicted-observed)/observed), source=proof, refit=False)
                    except (OSError, ValueError) as error:
                        if require_holdout:
                            raise
                        comparison = dict(status="HOLDOUT_UNAVAILABLE", reason=str(error), refit=False)
                models[key, axis] = dict(direct=direct, estimate=estimate, holdout=comparison)
            except (OSError, ValueError, KeyError) as error:
                errors[str((key, axis))] = str(error)
    return models, errors



def _saved_direct_price(provider, plan, run, cell, axis):
    """Read an already compiled physical cell through the normal receipt checks."""
    if plan is None or not (run / 'prices' / f"{cell['id']}-0.json").is_file():
        return None
    try:
        return observation(provider, plan, cell, run, axis)
    except FileNotFoundError:
        return None  # Complete cohorts, including every PR path, are required.


def _registered_matched_price(provider, plan, run, cell, axis, registered):
    evidence = registered['price_evidence']
    recorded = Path(evidence['path'])
    decision_path = run/'matched_price_models'/recorded.parent.name/recorded.name
    if provider.sha(decision_path) != evidence['sha256']:
        raise ValueError('Registered matched price decision changed')
    decision = provider.read(decision_path)
    forecast_path = decision_path.with_name(Path(decision['prediction']).name)
    if decision['status'] != 'VALIDATED' or provider.sha(forecast_path) != decision['prediction_sha256']:
        raise ValueError('Registered matched price forecast changed')
    forecast = provider.read(forecast_path)
    model = forecast['models'][axis]
    domain = model['domain']
    reference = forecast['checks'][-1]['cell']
    lower, upper = model['design_source']['R_endpoints']
    price = linear.predict(model, features(cell))
    if (provider.group_key(reference) != provider.group_key(cell) or not lower <= cell['R_outer'] <= upper
            or domain['axis'] != axis or domain['route']['binding'] != plan['binding']
            or domain['profile']['compiler'] != plan['compiler'] or registered['physical_id'] != cell['id']
            or evidence['target_step'] != cell['actual_step'] or price != provider.exact(registered['unit_price_RZ'])):
        raise ValueError('Registered matched price differs from its physical round')
    return price


def price_axes(provider, run, case, models, *, plan=None, nonpositive=None, matched_recovery=None,
               registered_axes=()):
    if nonpositive is None:
        nonpositive = {}
    recovered = {}
    matched_recovery = matched_recovery or {}
    previous = {(row['m'], row['axis']): row for row in registered_axes}
    check = getattr(models, 'check_inputs', None)
    domain_enabled = (bool(getattr(models, 'r_bounds', {}))
                      or (plan or {}).get('pr_price_domain_validation') is True)

    def previous_kind(cell, axis):
        row = previous.get((cell['m'], axis), {})
        evidence = row.get('price_evidence')
        if isinstance(evidence, dict) and evidence.get('path'):
            if Path(evidence['path']).parent.parent.name == 'matched_price_models':
                return 'MATCHED_MODEL'
        return row.get('kind')

    def outside_domain(cell):
        bounds = getattr(models, 'r_bounds', {}).get(provider.group_key(cell))
        return bounds is not None and not bounds[0] <= cell['R_outer'] <= bounds[1]

    def failure_signature(cell, axis, model):
        # The recovery queue uses (physical cell, axis); its presence alone
        # must never suppress a new candidate, design or calibration proof.
        # Snapshot values, not mutable model dictionaries. Direct receipts
        # are always checked separately, even for an identical prediction.
        group = provider.group_key(cell)
        policy = plan or {}
        inputs = (case.get('id'), case.get('kappa'), case.get('K'), cell, axis,
                  group, model, getattr(models, 'r_bounds', {}).get(group),
                  getattr(models, 'designs', {}).get(group), domain_enabled,
                  policy.get('price_policy'), policy.get('adaptive_kappa'),
                  policy.get('matched_pr_all_formulas'), previous.get((cell['m'], axis)),
                  matched_recovery.get(cell['id']))
        return hashlib.sha256(json.dumps(inputs, sort_keys=True, default=str,
                                         separators=(',', ':')).encode()).digest()

    def hold_reason(cell, axis, outside):
        if check is not None:
            check(publish=True)
        if outside:
            return PriceModelHold('OUTSIDE_CALIBRATED_R',
                                  f"PR price outside calibrated R at {cell['m']}/{axis} (R={cell['R_outer']})")
        return ValueError(f"Nonpositive H-chain price prediction at {cell['m']}/{axis}")

    # A held case can share most of its axes and model files with other cases.
    # Test its known failed axes first, before reconstructing positive evidence.
    if nonpositive:
        for cell in case["rounds"]:
            for axis in ("X", "Y"):
                key = cell['id'], axis
                if key not in nonpositive:
                    continue
                model = models.get((provider.group_key(cell), axis))
                estimate = (model or {}).get('estimate')
                if (not estimate or failure_signature(cell, axis, model) != nonpositive[key]
                        or estimate['domain']['route']['actual_step'] != cell['actual_step']
                        or cell['id'] in model['direct']):
                    continue
                preferred = previous_kind(cell, axis)
                if preferred is not None or cell['id'] in matched_recovery:
                    continue
                saved = _saved_direct_price(provider, plan, run, cell, axis)
                if saved is None:
                    raise hold_reason(cell, axis, outside_domain(cell))
                recovered[key] = saved
    axes = []
    for cell in case["rounds"]:
        if check is not None:
            check()
        m = cell["m"]
        for axis in ("X", "Y"):
            model = models[provider.group_key(cell), axis]
            preferred = previous_kind(cell, axis)
            if (cell['id'], axis) in recovered:
                price, evidence = recovered[cell['id'], axis]
                kind = "DIRECT_COMPILED_RZ"
            elif cell["id"] in model["direct"] and preferred in (None, 'DIRECT_COMPILED_RZ'):
                axis_price = model["direct"][cell["id"]]
                price = provider.exact(axis_price["price"])
                kind, evidence = "DIRECT_COMPILED_RZ", axis_price["source"]
            elif preferred == 'DIRECT_COMPILED_RZ':
                saved = _saved_direct_price(provider, plan, run, cell, axis)
                if saved is None:
                    raise ValueError(f"Registered direct H-chain price unavailable at {m}/{axis}")
                price, evidence = saved
                kind = "DIRECT_COMPILED_RZ"
            elif preferred == 'MATCHED_MODEL' and Path(previous[m, axis]['price_evidence']['path']).parent.name.startswith(('domain-v1-', 'domain-v2-')):
                registered = previous[m, axis]
                evidence = registered['price_evidence']
                price = _registered_matched_price(provider, plan, run, cell, axis, registered)
                kind = registered['kind']
            elif cell['id'] in matched_recovery and preferred in (None, 'MATCHED_MODEL'):
                proof = matched_recovery[cell['id']]
                price = linear.predict(proof['models'][axis], features(cell))
                kind = "CONDITIONAL_COMPILED_PRICE_MODEL"
                evidence = dict(path=proof['path'], sha256=proof['sha256'], direct_observation=False,
                                calibration_step=cell["actual_step"], target_step=cell["actual_step"])
            else:
                estimate = model["estimate"]
                if estimate is None and isinstance(models, PriceModels):
                    key = provider.group_key(cell), axis
                    error = models.errors.get(str((*key, cell['id']))) or models.errors.get(str(key))
                    if error is not None:
                        raise PriceModelHold(*error)
                if estimate is None:
                    raise ValueError(f"H-chain price missing at {m}/{axis}: insufficient same-step calibration")
                step = estimate["domain"]["route"]["actual_step"]
                if step != cell["actual_step"]:
                    raise ValueError(f"H-chain price model step differs from the physical step at {m}/{axis}")
                price = linear.predict(estimate, features(cell))
                outside = preferred is None and outside_domain(cell)
                if price <= 0 or outside:
                    # Reconstruct the original registration on Resume, even
                    # if a different price receipt has since been published.
                    saved = None if preferred == 'MATCHED_MODEL' else _saved_direct_price(provider, plan, run, cell, axis)
                    if saved is None:
                        reason = hold_reason(cell, axis, outside)
                        nonpositive[cell['id'], axis] = failure_signature(cell, axis, model)
                        raise reason
                    price, evidence = saved
                    kind = "DIRECT_COMPILED_RZ"
                else:
                    kind = "CONDITIONAL_COMPILED_PRICE_MODEL"
                    proof = run / "price_models" / f"{provider.digest(str((provider.group_key(cell), axis)))}.json"
                    evidence = dict(path=str(proof), sha256=provider.sha(proof), direct_observation=False,
                                    calibration_step=step, target_step=cell["actual_step"])
            if price <= 0:
                raise ValueError(f"Nonpositive H-chain price prediction at {m}/{axis}")
            entry = dict(m=m, axis=axis, kind=kind, status="ADMITTED", qualified_E_C=False,
                         unit_price_RZ=provider.enc(price), price_evidence=evidence, physical_id=cell["id"])
            registered = previous.get((m, axis))
            if (registered and kind == 'DIRECT_COMPILED_RZ' and registered != entry
                    and dict(registered, price_evidence=evidence) == entry
                    and same_receipts(registered['price_evidence'], evidence, run, cell['id'])):
                # Preserve the immutable registration after verifying its relocated receipts.
                entry = registered
            axes.append(entry)
    if check is not None:
        check(publish=True)  # Before the driver writes immutable registered prices.
    return axes


def register_prices(provider, plan, method, entry, axes):
    scope = plan["scope"]
    registered = ("configuration_id", "configuration", "configuration_sha256")
    registered_entry = {key: entry[key] for key in registered}
    price_path = Path(entry["configuration"]).with_name("REGISTERED_PRICES.json")
    provider.retain(price_path, dict(scope=scope["system"] + "_SCOPED_CONDITIONAL_COST",
        compiler=plan["compiler"], signal_packet_sha256=entry["signal_packet_sha256"],
        methods={method: dict(registered_entry, axes=axes)}))
    return price_path
