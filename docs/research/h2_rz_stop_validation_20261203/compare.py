"""Freeze the small-q replay before comparing it to independent q64 prices."""
import argparse
from collections import Counter
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
from statistics import mean, variance

import h2_df_prices as provider
from h2_df_schedule import AXES, enc, exact, group_key, read
from h2_df_worker import write
from scipy.stats import t
from trottertracks import price_model_validation as linear
from trottertracks import rpe_hchain_adaptive_price as adaptive

from experiment import ROOT

LIMIT = adaptive.VALIDATION_TOLERANCE
CRITICAL = float(t.ppf(0.9875, 7))


def receipt(run, cell, i):
    return read(run / "prices" / f"{cell['id']}-{i}.json")


def estimate(plan, run, group, cells, holdout):
    pr = group["method"] == "PR_DF"
    design = dict(mode="AFFINE_QR" if pr else "AFFINE_Q", anchors=cells,
                  holdout=holdout, target_step=group["step"], calibration_step=group["step"])
    models, errors = provider.price_models(dict(plan, designs=[design]), run, require_holdout=True)
    if errors or len(models) != 2:
        raise ValueError(errors)
    key = group_key(cells[0])
    return {axis: models[key, axis] for axis in AXES}


def targets(group):
    return {"fixed_R" if group["method"] == "PR_DF" else "fixed_step": group["fixed_target"],
            **({"actual_kappa1": group["actual_targets"][0]["cell"]} if group["method"] == "PR_DF" else {})}


def prediction(model, cell):
    return linear.predict(model, provider.features(cell))


def prices_at(models, cells):
    return {name: {axis: enc(prediction(models[axis], cell)) for axis in AXES}
            for name, cell in cells.items()}


def freeze(plan, run):
    frozen = {}
    for label, group in plan["series"].items():
        check_targets = [r["cell"] for r in group["stability_targets"]] + [group["fixed_target"]]
        small = group["anchors"].copy()
        steps = []
        a_stop = b_stop = None
        for point in group["holdouts"]:
            old = estimate(plan, run, group, small, point)
            old_models = {axis: old[axis]["estimate"] for axis in AXES}
            updated = estimate(plan, run, group, [*small, point], None)
            new_models = {axis: updated[axis]["estimate"] for axis in AXES}
            checks = {axis: old[axis]["holdout"] for axis in AXES}
            small_pass = all(abs(exact(c["relative_error"])) <= LIMIT for c in checks.values())
            changes = {}
            for axis in AXES:
                for dest in check_targets:
                    previous, revised = (prediction(models[axis], dest) for models in (old_models, new_models))
                    changes[axis, dest["id"]] = abs((revised - previous) / previous) if min(previous, revised) > 0 else None
            max_change = {axis: None if any(v is None for (a, _), v in changes.items() if a == axis)
                          else enc(max(v for (a, _), v in changes.items() if a == axis)) for axis in AXES}
            stable = all(v is not None and exact(v) <= LIMIT for v in max_change.values())
            q = point["q"]
            step = dict(q=q, checks=checks, max_relative_prediction_change=max_change, small_pass=small_pass,
                        stable=stable, rule_B_pass=small_pass and stable, old=old_models, updated=new_models,
                        forecasts_before=prices_at(old_models, targets(group)),
                        forecasts_after=prices_at(new_models, targets(group)),
                        cal_before=[c["id"] for c in small], cal_after=[c["id"] for c in (*small, point)])
            steps.append(step)
            if a_stop is None and small_pass:
                a_stop = q
            if b_stop is None and small_pass and stable:
                b_stop = q
            small.append(point)
        # Check the exact first stop with the shipped policy, including promotion
        # of failed holdouts and whether it retains the pre-observation estimate.
        base = dict(mode="AFFINE_QR" if group["method"] == "PR_DF" else "AFFINE_Q",
                    anchors=group["anchors"], holdout=group["holdouts"][0], adaptive_holdouts=group["holdouts"],
                    calibration_step=group["step"], target_step=group["step"])
        actual = adaptive.progress(provider, dict(plan, designs=[base]), run)["designs"][0]
        assert a_stop == (actual["holdout"]["q"] if actual["adaptive_status"] == "VALIDATED" else None)
        frozen[label] = dict(A_stop=a_stop, B_stop=b_stop, A_provider_status=actual["adaptive_status"], steps=steps)
    return dict(plan_sha256=sha256((run / "plan.json").read_bytes()).hexdigest(), series=frozen)


def cost(run, group, stop):
    cells = group["anchors"] + [x for x in group["holdouts"] if stop is None or x["q"] <= stop]
    n = 8 if group["method"] == "PR_DF" else 1
    paths = [receipt(run, c, i) for c in cells for i in range(n)]
    times = [p["timing"][axis] for p in paths for axis in ("cosine", "sine")]
    return dict(cells=len(cells), paired_paths=len(paths), axes=len(times),
                extra_R_calibration_cells=sum(c["q"] in (1, 2) and c["R_outer"] == 2 for c in cells),
                net_new_compiles=sum(not item["reused"] for item in times),
                compile_seconds=sum(item["seconds"] for item in times if not item["reused"]),
                observed_path_seconds=sum(p["path_wall_seconds"] for p in paths))


def sample(run, cell, axis, start, count):
    return [receipt(run, cell, i)["axes"][axis]["rz"] for i in range(start, start + count)]


def prediction_variance(run, cell, calibrators, axis):
    names = ("one", "q", "qR")
    x = [[Fraction(provider.features(c)[f]) for f in names] for c in calibrators]
    xt = list(zip(*x))
    z = [Fraction(provider.features(cell)[f]) for f in names]
    # Each weight multiplies one independent cell mean in the fitted prediction.
    vector = linear._solve([[sum(a*b for a, b in zip(i, j)) for j in xt] for i in xt], z)
    weights = [sum(a*b for a, b in zip(row, vector)) for row in x]
    return sum(float(w**2) * float(variance(sample(run, c, axis, 0, 8))) / 8 for c, w in zip(calibrators, weights))


def compare_price(run, group, cell, frozen_prices, calibration_ids):
    pr = cell["method"] == "PR"
    anchors = {x["id"]: x for x in group["anchors"] + group["holdouts"]}
    comparisons = {}
    for axis in AXES:
        observations = sample(run, cell, axis, 8 if pr else 0, 8 if pr else 1)
        actual = Fraction(sum(observations), len(observations))
        predicted = exact(frozen_prices[axis])
        error = (predicted - actual) / actual
        result = dict(predicted=enc(predicted), observed=enc(actual), relative_error=enc(error),
                      paths=observations, point_within_5pct=abs(error) <= LIMIT, variance=None,
                      decision="PASS" if abs(error) <= LIMIT else "FAIL")
        if pr:
            vobs = float(variance(observations))
            vpred = prediction_variance(run, cell, [anchors[k] for k in calibration_ids], axis)
            bands = {}
            for k in (0.95, 1.05):
                level = float(predicted) - k * float(actual)
                half = CRITICAL * (vpred + k*k*vobs/8)**0.5
                bands[str(k)] = [level - half, level + half]
            lo, hi = bands["0.95"], bands["1.05"]
            result.update(variance=vobs, prediction_mean_variance=vpred, contrast_intervals=bands,
                          decision=("PASS" if lo[0] >= 0 >= hi[1] else "FAIL" if lo[1] < 0 or hi[0] > 0 else "HOLD"),
                          zero_observed_variance=(vobs == vpred == 0))
        comparisons[axis] = result
    return dict(q=cell["q"], R_outer=cell["R_outer"], qR=cell["q"] * (cell["R_outer"] or 0), axes=comparisons)


def grade(test):
    decisions = {axis["decision"] for axis in test["axes"].values()}
    return "FAIL" if "FAIL" in decisions else "HOLD" if "HOLD" in decisions else "PASS"


def summarize(plan, run, frozen):
    comparisons, counts = {}, Counter()
    for label, group in plan["series"].items():
        stages = frozen["series"][label]
        results = {}
        for rule, when in (("A", "before"), ("B", "after")):
            stop = stages[f"{rule}_stop"]
            step = next((s for s in stages["steps"] if s["q"] == stop), None)
            observed = {}
            if step:
                for name, cell in targets(group).items():
                    observed[name] = compare_price(run, group, cell, step[f"forecasts_{when}"][name], step[f"cal_{when}"])
                    counts[rule, name, grade(observed[name])] += 1
            else:
                counts[rule, "no_stop", "HOLD"] += 1
            results[rule] = dict(stop_q=stop, q64=observed, cost=cost(run, group, stop))
        all_q = {}
        for s in stages["steps"]:
            all_q[s["q"]] = {
                when: {name: compare_price(run, group, cell, s[f"forecasts_{when}"][name], s[f"cal_{when}"])
                       for name, cell in targets(group).items()}
                for when in ("before", "after")
            }
        comparisons[label] = dict(method=group["method"], formula=group["formula"], prefix=group["prefix"],
                                  step=group["step"], A=results["A"], B=results["B"], every_stage=all_q)
    return dict(series=comparisons, counts=[dict(rule=k[0], target=k[1], result=k[2], count=v)
                                           for k, v in sorted(counts.items())],
                blind_predictions_sha256=sha256((run / "frozen_predictions.json").read_bytes()).hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("freeze", "compare"))
    parser.add_argument("--run", type=Path, default=ROOT / "run01")
    args = parser.parse_args()
    run = args.run.resolve()
    plan = read(run / "plan.json")
    plan.update(owner=plan["cohort"], price_cohort=plan["cohort"],
                verified_saved_preparations=plan["preparation_hashes"])
    path = run / "frozen_predictions.json"
    if args.phase == "freeze":
        if path.exists():
            raise FileExistsError(path)
        if not (run / "short_execution.json").is_file():
            raise ValueError("The short phase must be complete")
        write(path, freeze(plan, run))
    else:
        frozen = read(path)
        assert frozen["plan_sha256"] == sha256((run / "plan.json").read_bytes()).hexdigest()
        write(run / "results.json", summarize(plan, run, frozen))


if __name__ == "__main__":
    main()
