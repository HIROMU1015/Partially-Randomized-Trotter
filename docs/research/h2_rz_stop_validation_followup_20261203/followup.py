"""H2 price validation on fixed saved evidence and independently sampled new paths."""
import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from fractions import Fraction
from functools import lru_cache, partial
from hashlib import sha256
import multiprocessing as mp
from pathlib import Path
from statistics import variance
from time import monotonic, sleep
from zipfile import ZipFile

import compare
import experiment as runner
import h2_df_worker as worker
from h2_df_schedule import AXES, enc, exact, read
from scipy.stats import t
from trottertracks import price_model_validation as linear

ROOT = Path(__file__).resolve().parent
OLD = ROOT / "previous"
RUN = ROOT / "run02"
PREVIOUS_COMMIT = "143339fbcbed74e7cac729b1cbc3dd2c6aacd205"
OLD_PLAN_HASH = "6b075fa74ce1aa33bfd0ebada74a0d56662a19a70d19155f594b2e27b6332a71"
OLD_FROZEN_HASH = "aa2f08ccbe50526c31646223f4b6eef6f5c05a74d556b8daf35006b9ab048e80"
PILOT_SERIES = "PR_DF:2nd:0:2h"
LOOKS = (8, 16, 32)
COHORT = "H2_RZ_STOP_VALIDATION_FOLLOWUP_20261203"
PARTITION = {"pilot": 32, "model_probes": 80, "final": 128}


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def freeze_file(path, data):
    if path.is_file():
        if read(path) != data:
            raise ValueError(f"Existing freeze differs: {path.name}")
    else:
        worker.write(path, data)


@lru_cache(maxsize=2048)
def observation(cell_id, index, previous):
    return read((OLD if previous else RUN) / "prices" / f"{cell_id}-{index}.json")


def addresses(cells, previous=True, start=0, n=8):
    return [dict(cell=c, previous=previous, start=start, n=n if c["method"] == "PR" else 1) for c in cells]


def values(sample, axis):
    return [observation(sample["cell"]["id"], i, sample["previous"])["axes"][axis]["rz"]
            for i in range(sample["start"], sample["start"] + sample["n"])]


def proof(sample):
    base = OLD if sample["previous"] else RUN
    return [dict(file=f"prices/{sample['cell']['id']}-{i}.json",
                 sha256=digest(base / "prices" / f"{sample['cell']['id']}-{i}.json"),
                 origin=PREVIOUS_COMMIT if sample["previous"] else "followup")
            for i in range(sample["start"], sample["start"] + sample["n"])]


def average(items):
    return Fraction(sum(items), len(items))


def design(cells, names):
    features = compare.provider.features
    return [[Fraction(features(cell)[name]) for name in names] for cell in cells]


def gram(matrix):
    cols = list(zip(*matrix, strict=True))
    return [[sum(a*b for a, b in zip(i, j, strict=True)) for j in cols] for i in cols]


def fit(samples):
    names = ["one", "q", "qR"]
    matrix = design([s["cell"] for s in samples], names)
    normal = gram(matrix)
    result = {}
    for axis in AXES:
        means = [average(values(s, axis)) for s in samples]
        rhs = [sum(a*b for a, b in zip(col, means, strict=True)) for col in zip(*matrix, strict=True)]
        coeffs = linear._solve(normal, rhs)
        result[axis] = dict(features=names, coefficients={key: enc(value)
                                                           for key, value in zip(names, coeffs, strict=True)})
    return result


def fitted_variance(cell, calibrators, axis, model):
    names = model["features"]
    x = design([s["cell"] for s in calibrators], names)
    z, = design([cell], names)
    vector = linear._solve(gram(x), z)
    weights = [sum(a*b for a, b in zip(row, vector, strict=True)) for row in x]
    return sum(float(w**2) * float(variance(values(s, axis))) / s["n"] for s, w in zip(calibrators, weights, strict=True))


def assess(sample, predicted, models, calibrators, *, quantile=.9875, df=7):
    cell = sample["cell"]
    critical = float(t.ppf(quantile, df))
    axes = {}
    for axis in AXES:
        paths = values(sample, axis)
        actual = average(paths)
        price = exact(predicted[axis])
        error = (price-actual)/actual
        data = dict(observed=enc(actual), predicted=enc(price), relative_error=enc(error),
                    point_within_5pct=abs(error)<=compare.LIMIT, paths=paths)
        if cell["method"] == "PR":
            between_paths = float(variance(paths))
            fitted = fitted_variance(cell, calibrators, axis, models[axis])
            data.update(path_sd=between_paths**.5, model_mean_variance=fitted)
            for stage, predictor_variance in (("conditional", 0), ("with_fit", fitted)):
                intervals = {}
                for margin in (.95, 1.05):
                    delta = float(price) - margin*float(actual)
                    half = critical * (predictor_variance + margin**2 * between_paths / sample["n"])**.5
                    intervals[str(margin)] = [delta-half, delta+half]
                lo, hi = intervals["0.95"], intervals["1.05"]
                grade = "PASS" if lo[0]>=0>=hi[1] else "FAIL" if lo[1]<0 or hi[0]>0 else "HOLD"
                data[stage] = dict(grade=grade, intervals=intervals)
        else:
            grade = "PASS" if data["point_within_5pct"] else "FAIL"
            data.update(conditional=dict(grade=grade), with_fit=dict(grade=grade), path_sd=None)
        axes[axis] = data
    overall = {}
    for key in ("conditional", "with_fit"):
        decisions = {d[key]["grade"] for d in axes.values()}
        overall[key] = "FAIL" if "FAIL" in decisions else "HOLD" if "HOLD" in decisions else "PASS"
    return dict(axes=axes, grade=overall, sample=sample, receipt_refs=proof(sample))


def stage_at(frozen, q):
    return next(s for s in frozen["steps"] if s["q"] == q)


def base_bundle(group, stage, after):
    phase = "after" if after else "before"
    cells = {c["id"]:c for c in group["anchors"] + group["holdouts"]}
    model = stage["updated" if after else "old"]
    fitted = addresses([cells[i] for i in stage[f"cal_{phase}"]])
    return model, fitted


def dev_replay(plan, frozen, results):
    rows = []
    for label, group in plan["series"].items():
        if group["method"] != "PR_DF":
            continue
        f = frozen["series"][label]
        r = results["series"][label]
        for regime, cell in compare.targets(group).items():
            for role in ("A", "B"):
                q = f[f"{role}_stop"]
                for form in ("before", "after"):
                    values = r["every_stage"][str(q)][form][regime]
                    rows.append(dict(label=label, regime=regime, R_outer=cell["R_outer"],
                                     stop_rule=role, q=q, form=form, verdict=compare.grade(values), axes=values["axes"]))
    return rows


def metadata():
    plan = read(OLD / "plan.json")
    frozen = read(OLD / "frozen_predictions.json")
    if digest(OLD/"plan.json") != OLD_PLAN_HASH or digest(OLD/"frozen_predictions.json") != OLD_FROZEN_HASH:
        raise ValueError("Previous frozen evidence differs from the published bytes")
    return plan, frozen


def scope_cells(plan):
    cells = {}
    for label, group in plan["series"].items():
        actual, = (item["cell"] for item in group["stability_targets"]
                   if item["cell"]["q"] == 128 and item["kappa"] in (None,1))
        if group["method"]=="PR_DF":
            cells[label] = {"fixed_R":runner.probe(actual,128,2), "actual_kappa1":actual}
        else:
            cells[label] = {"fixed_step":actual}
    return cells


def prepare(archive):
    plan, frozen = metadata()
    all_cells = [c for regimes in scope_cells(plan).values() for c in regimes.values()]
    group = plan["series"][PILOT_SERIES]
    template = group["actual_targets"][0]["cell"]
    pilot = [runner.probe(template, q,37) for q in (4,9)]
    saved_path = OLD/"prices"
    with ZipFile(archive) as z:
        paths = sorted(saved_path.glob("*.json"))
        assert len(paths)==744==len(z.namelist())
        assert all(z.read(f"prices/{p.name}")==p.read_bytes() for p in paths)
    pilot_mask = {(c["id"]) for c in pilot}
    final_mask = {(c["id"]) for c in all_cells}
    old_ids = {read(p)["candidate"]["id"] for p in paths}
    assert not old_ids & (pilot_mask|final_mask)
    replay = dev_replay(plan, frozen, read(OLD/"results.json"))
    assert len(replay) == 48
    freeze_file(RUN/"development_q64_replay.json", replay)
    stop = frozen["series"][PILOT_SERIES]
    stage = stage_at(stop, stop["B_stop"])
    model, cal = base_bundle(group,stage,True)
    cases = {str(c["q"]):dict(cell=c, prediction=compare.prices_at(model, {"pilot":c})["pilot"]) for c in pilot}
    data = dict(previous_commit=PREVIOUS_COMMIT, old_plan_sha256=OLD_PLAN_HASH, old_frozen_sha256=OLD_FROZEN_HASH,
                previous_archive_sha256=digest(archive), historical_pf_sha256=plan["historic_native_sha256"],
                previous_receipts=744, new_cohort=COHORT,
                overlap_prior_physical_id=0, q128_conditions=len(all_cells),
                old_model=model, calibrators=cal, cases=cases, q128_cells=scope_cells(plan),
                inspected_sources=[
                    "Published run01 plan, frozen predictions, full receipt archive and results.",
                    "Historical PF native comparison, T=.8 and q=1,2,4,8. No new target matches T, q, R and wrapper.",
                    "H2 diagnostics T=.8 and mixed prior S2/Y4; old PR K=4 and outer32 comparison use different law, preparation or R.",
                    "Current H2 provider, fixed scope, existing branch inventory and H2 historical research reports."
                ],
                looks=list(LOOKS), primary="fixed pre-run forecast; per-axis 5% contrasts of independent path means",
                quantile=1-.05/(2*2*len(LOOKS)*len(pilot)), secondary="same contrasts plus frozen-fit variance",
                action="FAIL q4: add q4 to calibration and compare against saved q64; PASS q4: test q9; HOLD: add same-cell paths up to 32.")
    freeze_file(RUN/"pilot_predictions.json", data)


def run_compile(plan, label, pairs):
    from qiskit import transpile
    from trotterlib import rte_compiled_cost

    if not pairs:
        return
    runner.RUN = RUN
    runner.PLAN = dict(plan, cohort=COHORT)
    runner.HISTORY = {}
    rte_compiled_cost.transpile = partial(transpile, num_processes=1)
    worker.STATE = worker.startup(ROOT/"assets", read(ROOT/"source/scripts/h2_df/scope.json"))
    assert worker.STATE.compiler == plan["compiler"]
    assert worker.STATE.preparation_sources == plan["preparation_hashes"]
    todo = []
    for cell, path_index in sorted(pairs,key=runner.task_key,reverse=True):
        receipt_path = runner.observation_path(cell,path_index)
        if receipt_path.is_file():
            old = read(receipt_path)
            assert old["candidate"]==cell and old["index"]==path_index and old["cohort"]==COHORT
        else:
            todo.append((cell,path_index))
    if not todo:
        return
    started=monotonic()
    task_count=len(todo)
    pilot_tasks = [next((x for x in todo if x[0]["method"]==m),None) for m in ("PR","FULL","B0I")]
    peak = 0
    with ProcessPoolExecutor(max_workers=1,mp_context=mp.get_context("fork")) as pool:
        for task in filter(None,pilot_tasks):
            while runner.available_memory()<runner.HOST_RESERVE+2*runner.GIB:
                sleep(10)
            peak=max(peak,pool.submit(runner.measure,task).result())
            todo.remove(task)
    reserved=max(512*1024**2,2*peak)
    width=max(1,min(runner.PAIR_LIMIT,runner.MEMORY_BUDGET//reserved))
    print(f"MEMORY {label} workers={width} pilot_rss={peak/runner.GIB:.3f} GiB",flush=True)
    pending=set()
    with ProcessPoolExecutor(max_workers=width,mp_context=mp.get_context("fork")) as pool:
        while todo or pending:
            capacity = min(width, max(1,runner.MEMORY_BUDGET//reserved))
            while todo and len(pending)<capacity and runner.available_memory()>=runner.HOST_RESERVE+reserved*(len(pending)+1):
                pending.add(pool.submit(runner.measure,todo.pop(0)))
            if pending:
                done,pending=wait(pending,timeout=10,return_when=FIRST_COMPLETED)
                for job in done:
                    reserved = max(reserved,2*job.result())
            elif todo:
                sleep(10)
    worker.write(RUN/f"{label}_execution.json",dict(pairs=task_count,seconds=monotonic()-started,max_workers=width))


def pilot_phase():
    plan,_ = metadata()
    frozen = read(RUN/"pilot_predictions.json")
    outcomes = {}
    for q_s, case in frozen["cases"].items():
        q = int(q_s)
        if q==9 and outcomes["4"][-1]["grade"]["conditional"]!="PASS":
            break
        cell = case["cell"]
        start = PARTITION["pilot"]
        verdicts = []
        previous = 0
        for n in LOOKS:
            run_compile(plan,f"pilot_q{q}_n{n}",[(cell,i) for i in range(start+previous,start+n)])
            sample, = addresses([cell],False,start,n)
            check = assess(sample,case["prediction"],frozen["old_model"],frozen["calibrators"],
                           quantile=frozen["quantile"],df=7)
            verdicts.append(check)
            if check["grade"]["conditional"]!="HOLD":
                break
            previous=n
        outcomes[q_s] = verdicts
    group = plan["series"][PILOT_SERIES]
    q64 = addresses([group["actual_targets"][0]["cell"]],True,8)[0]
    old = frozen["old_model"]
    cal = frozen["calibrators"]
    base = assess(q64,compare.prices_at(old,{"target":q64["cell"]})["target"],old,cal)
    changed = None
    if outcomes["4"][-1]["grade"]["conditional"]=="FAIL":
        augmented = cal+[outcomes["4"][-1]["sample"]]
        model = fit(augmented)
        changed = assess(q64,compare.prices_at(model,{"target":q64["cell"]})["target"],model,augmented)
        changed.update(model=model,calibrators=augmented)
    worker.write(RUN/"pilot_results.json",dict(observations=outcomes,old_q64=base,augmented_q64=changed,
                                             pilot_predictions_sha256=digest(RUN/"pilot_predictions.json")))


MATCHED_PLAN = {
    "ordinary_pr": "Use the first A-admissible small q at R=2. Retain its post-update affine q,qR model.",
    "out_of_range_pr": "When target R>2, use prior q=4 post-update at low R as the initial fit. Add q=4 at exactly the target R, then verify at q=9 with that same R. On conditional FAIL at q=9, add that point and verify at q=14, again at the same R.",
    "matched_gate": "Require both axes to pass intervals including fitted and validation uncertainty. HOLD adds independent paths first, with cumulative n=8,16,32. With continued HOLD, with-fit FAIL, or a conditional FAIL at q=14, abstain. A conditional FAIL at q=9 triggers the separately specified refit.",
    "matched_quantile": 1-.05/(2*2*2*len(LOOKS)),
    "matched_calibration_n": 8,
    "pf": "Same as previous A. From q=1,2, predict q=4 before fitting it. If X/Y both match within 5%, stop at q=4 with the pre-update model.",
    "validation": "Final q=128 uses 8 fresh paths at each PR point and the previous study's per-condition .9875 quantile, df=7. Report both conditional fixed-forecast and calibration-aware grades. HOLD/abstention shadow forecasts are also fixed and scored descriptively.",
}


def target_price(models, cell):
    return compare.prices_at(models, {"target":cell})["target"]


def standard_forecast(f, group, cell, rule):
    q = f[f"{rule}_stop"]
    stage = stage_at(f,q)
    after = rule == "B"
    model, fit_cells = base_bundle(group,stage,after)
    observed = addresses(group["anchors"]+[c for c in group["holdouts"] if c["q"]<=q])
    return dict(stop_q=q, max_compiled_q=q, status="STOP", fit=model, calibrators=fit_cells,
                price=target_price(model,cell), observed=observed)


def period_checks(plan, todo, q):
    candidates = dict(todo)
    summary = {}
    for n in LOOKS:
        pairs=[]
        for row in candidates.values():
            cell=row["validation"]
            first=PARTITION["model_probes"]
            pairs.extend((cell,i) for i in range(first,first+n))
        run_compile(plan,f"matched_q{q}_n{n}",pairs)
        for label, row in list(candidates.items()):
            sample, = addresses([row["validation"]],False,PARTITION["model_probes"],n)
            value = assess(sample,row["validation_forecast"],row["model"],row["calibrators"],
                           quantile=MATCHED_PLAN["matched_quantile"],df=7)
            summary.setdefault(label,[]).append(value)
            print(f"MATCH q={q} series={label} n={n} grade={value['grade']}",flush=True)
            # Conditional evidence suffices to reject the stored forecast. Passing
            # the gate requires both sources of uncertainty to fit inside 5%.
            if value["grade"]["conditional"]=="FAIL" or value["grade"]["with_fit"]!="HOLD":
                del candidates[label]
        if not candidates:
            break
    return summary


def design_and_freeze():
    plan, frozen = metadata()
    prior = read(RUN/"pilot_predictions.json")
    dev = read(RUN/"pilot_results.json")
    assert dev["pilot_predictions_sha256"]==digest(RUN/"pilot_predictions.json")
    targets = prior["q128_cells"]
    sequences = {}
    for label, regimes in targets.items():
        if "actual_kappa1" not in regimes:
            continue
        target = regimes["actual_kappa1"]
        R = target["R_outer"]
        if R>2:
            group=plan["series"][label]
            model, cal=base_bundle(group,stage_at(frozen["series"][label],4),True)
            probes={str(q):runner.probe(target,q,R) for q in (4,9,14)}
            sequences[label] = dict(R_outer=R, probes=probes, calibration_forecast=target_price(model,probes["4"]),
                                    base_fit=model, base_calibrators=cal)
    freeze_file(RUN/"stopping_rules.json",dict(rules=MATCHED_PLAN, target_probes=sequences,
                development_pilot_sha256=digest(RUN/"pilot_results.json"),
                source_sha256=digest(Path(__file__)), design_replay_sha256=digest(RUN/"development_q64_replay.json")))
    old_ids={read(p)["candidate"]["id"] for p in (OLD/"prices").glob("*.json")}
    assert not old_ids & {c["id"] for row in sequences.values() for c in row["probes"].values()}
    count=MATCHED_PLAN["matched_calibration_n"]
    first=PARTITION["model_probes"]
    run_compile(plan,"matched_q4",[(row["probes"]["4"],i) for row in sequences.values() for i in range(first,first+count)])
    pending={}
    for label,row in sequences.items():
        sample, = addresses([row["probes"]["4"]],False,first,count)
        cal=row["base_calibrators"]+[sample]
        model=fit(cal)
        cell=row["probes"]["9"]
        pending[label]=dict(model=model,calibrators=cal,validation=cell,validation_forecast=target_price(model,cell))
    freeze_file(RUN/"matched_q9_forecasts.json",pending)
    q9=period_checks(plan,pending,9)
    q14_pending={}
    for label,evidence in q9.items():
        last=evidence[-1]
        if last["grade"]["conditional"]=="FAIL":
            cal=pending[label]["calibrators"]+[last["sample"]]
            model=fit(cal)
            cell=sequences[label]["probes"]["14"]
            q14_pending[label]=dict(model=model,calibrators=cal,validation=cell,
                                    validation_forecast=target_price(model,cell))
    freeze_file(RUN/"matched_q14_forecasts.json",q14_pending)
    q14=period_checks(plan,q14_pending,14) if q14_pending else {}
    worker.write(RUN/"matched_probes.json",dict(q9=q9,q14=q14))
    strategies={}
    for label, regimes in targets.items():
        f=frozen["series"][label]
        group=plan["series"][label]
        strategies[label]={}
        for name,target in regimes.items():
            a=standard_forecast(f,group,target,"A")
            b=standard_forecast(f,group,target,"B")
            selected=a.copy()
            if target["method"]=="PR":
                if name=="actual_kappa1" and label in sequences:
                    source=q14_pending[label] if label in q14 else pending[label]
                    last=q14[label][-1] if label in q14 else q9[label][-1]
                    cal=source["calibrators"]
                    model=source["model"]
                    q = last["sample"]["cell"]["q"]
                    passed = last["grade"]["with_fit"]=="PASS"
                    selected=dict(stop_q=q if passed else None,max_compiled_q=q,
                                  status="STOP" if passed else "HOLD",
                                  reason=None if passed else f"Matched-R q={q} independent evidence {last['grade']}",
                                  extra_R_outer=target["R_outer"], fit=model,calibrators=cal,
                                  price=target_price(model,target), observed=cal+[last["sample"]])
                else:
                    stage=stage_at(f,a["stop_q"])
                    model,cal=base_bundle(group,stage,True)
                    selected=dict(a,fit=model,calibrators=cal,price=target_price(model,target))
            # The final cohort will check all three models against exactly the same paths.
            strategies[label][name]=dict(target=target,A=a,B=b,chosen=selected)
    lock_hashes={x:digest(RUN/x) for x in ("stopping_rules.json","matched_q9_forecasts.json","matched_q14_forecasts.json",
                                         "matched_probes.json","pilot_predictions.json","pilot_results.json")}
    freeze_file(RUN/"q128_frozen_predictions.json",dict(previous_commit=PREVIOUS_COMMIT,
                source_sha256=digest(Path(__file__)), locks=lock_hashes, strategies=strategies))


def final_compile():
    plan,_=metadata()
    p = read(RUN/"q128_frozen_predictions.json")
    assert p["source_sha256"]==digest(Path(__file__))
    assert all(digest(RUN/name)==expected for name,expected in p["locks"].items())
    planned = read(RUN/"pilot_predictions.json")["q128_cells"]
    assert {name:{k:r["target"] for k,r in v.items()} for name,v in p["strategies"].items()}==planned
    pairs = []
    for regimes in planned.values():
        for target in regimes.values():
            indices=range(PARTITION["final"],PARTITION["final"]+8) if target["method"]=="PR" else (0,)
            pairs.extend((target,i) for i in indices)
    assert len({(c["id"],i) for c,i in pairs})==len(pairs)==120
    run_compile(plan,"q128",pairs)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=["prepare","pilot","freeze","final"])
    p.add_argument("--archive",type=Path)
    args=p.parse_args()
    if args.phase=="prepare":
        prepare(args.archive)
    elif args.phase=="pilot":
        pilot_phase()
    elif args.phase=="freeze":
        design_and_freeze()
    else:
        final_compile()


if __name__ == "__main__":
    main()
