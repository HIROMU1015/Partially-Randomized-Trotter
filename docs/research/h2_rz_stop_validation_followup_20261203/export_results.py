"""Turn the frozen H2 follow-up and the completed independent sample into tables."""
import csv
import gzip
from collections import Counter
from pathlib import Path

from followup import (
    AXES, OLD, PARTITION, PREVIOUS_COMMIT, RUN, addresses, assess, digest, exact, observation, read, worker,
)


def csv_file(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        output = csv.DictWriter(stream,fieldnames=rows[0].keys(),lineterminator="\n")
        output.writeheader()
        output.writerows(rows)


def format_axis(axis):
    return {"observed_RZ":str(exact(axis["observed"])), "predicted_RZ":str(exact(axis["predicted"])),
            "signed_error_percent":float(100*exact(axis["relative_error"])),
            "recorded_mean_within_5pct":axis["point_within_5pct"], "path_sd_RZ":axis.get("path_sd")}


def replay_csv():
    replay = read(RUN/"development_q64_replay.json")
    rows=[]
    for row in replay:
        record={k:v for k,v in row.items() if k!="axes"}
        for axis in AXES:
            block = row["axes"][axis]
            metrics=format_axis(dict(block,path_sd=block["variance"]**.5))
            metrics.update(with_fit_grade=block["decision"])
            record.update({f"{axis}_{k}":v for k,v in metrics.items()})
        rows.append(record)
    csv_file(RUN/"development_q64_replay.csv",rows)


def unique_observations(samples):
    return {(s["cell"]["id"],i,s["previous"]) for s in samples for i in range(s["start"],s["start"]+s["n"])}


def costs(samples):
    entries=unique_observations(samples)
    paths=[observation(*e) for e in sorted(entries)]
    calls=[t for path in paths for t in path["timing"].values()]
    return dict(paired_paths=len(paths), axis_prices=len(calls), actual_compile_calls=sum(not t["reused"] for t in calls),
                measured_compile_seconds=sum(t["seconds"] for t in calls if not t["reused"]),
                measured_pair_seconds=sum(p["path_wall_seconds"] for p in paths))


def validate_chronology(before, records):
    fixed=before.stat().st_mtime_ns
    first = min(p.stat().st_mtime_ns for p in records)
    if first <= fixed:
        raise ValueError(f"Measured before predictions were locked: {before.name}")
    return {"prediction_mtime_ns": fixed, "first_receipt_mtime_ns": first}


def main():
    freeze = RUN/"q128_frozen_predictions.json"
    frozen = read(freeze)
    execution=read(RUN/"q128_execution.json")
    replay_csv()
    labels=frozen["strategies"]
    rows, detailed, final_files = [], {}, set()
    samples_by_policy, grades = {}, Counter()
    for label, regimes in labels.items():
        method, formula, split, width = label.split(":")
        detailed[label]={}
        for regime,item in regimes.items():
            c=item["target"]
            pr=c["method"]=="PR"
            sample,=addresses([c],False,PARTITION["final"] if pr else 0)
            key = dict(method=method,formula=formula,L_D=int(split),requested_width=width,
                       regime=regime,m=c["m"],q=128,R_outer=c["R_outer"],
                       qR=128*c["R_outer"] if pr else None,exact_step=str(exact(c["actual_step"])),id=c["id"])
            out={}
            csv_row=key.copy()
            for name in ("A","B","chosen"):
                strategy=item[name]
                case=assess(sample,strategy["price"],strategy["fit"],strategy["calibrators"])
                out[name]=case
                grades[method,regime,name,strategy["status"],case["grade"]["with_fit"]]+=1
                samples_by_policy.setdefault((method,name),[]).extend(strategy["observed"])
                fields=dict(stop_q=strategy["stop_q"],highest_small_q=strategy["max_compiled_q"],
                            added_R_outer=strategy.get("extra_R_outer"),stop_decision=strategy["status"],
                            hold_reason=strategy.get("reason"),
                            q128_hold_reason="Calibration and independent-cohort interval overlaps the 5% boundary"
                            if case["grade"]["with_fit"] == "HOLD" else None,
                            **case["grade"],**costs(strategy["observed"]))
                csv_row.update({f"{name}_{k}":v for k,v in fields.items()})
                for axis in AXES:
                    metrics=format_axis(case["axes"][axis])
                    csv_row.update({f"{name}_{axis}_{k}":v for k,v in metrics.items()})
            refs=out["chosen"]["receipt_refs"]
            csv_row["q128_receipts"]="|".join(r["file"]+":"+r["sha256"] for r in refs)
            csv_row["previous_commit"]=PREVIOUS_COMMIT
            rows.append(csv_row)
            detailed[label][regime]=out
            final_files.update(RUN/r["file"] for r in refs)
    assert len(rows)==36 and len(final_files)==120
    assert execution["pairs"]==120
    chronology = {"q128": validate_chronology(freeze, final_files)}
    pilot=read(RUN/"pilot_results.json")
    pilot_files={RUN/ref["file"] for seq in pilot["observations"].values() for s in seq for ref in s["receipt_refs"]}
    chronology["pilot"] = validate_chronology(RUN/"pilot_predictions.json",pilot_files)
    checks=read(RUN/"matched_probes.json")
    for stage, data in checks.items():
        paths={RUN/ref["file"] for seq in data.values() for check in seq for ref in check["receipt_refs"]}
        if paths:
            chronology[stage] = validate_chronology(RUN/f"matched_{stage}_forecasts.json",paths)
    actual_files=set((RUN/"prices").glob("*.json"))
    assert not final_files & pilot_files
    all_new=[read(path) for path in sorted(actual_files)]
    previous_seeds={s for path in (OLD/"prices").glob("*.json") for s in read(path)["seeds"]}
    new_seed_vector=[s for row in all_new for s in row["seeds"]]
    assert len(set(new_seed_vector))==len(new_seed_vector)
    assert not previous_seeds & set(new_seed_vector)
    phase_files=sorted(RUN.glob("*_execution.json"))
    phases={path.stem:read(path) for path in phase_files}
    assert sum(v["pairs"] for v in phases.values())==len(all_new)
    experiment={}
    for phase,files in (("pilot",pilot_files),("matched_rule",actual_files-final_files-pilot_files),("q128",final_files)):
        records=[read(path) for path in sorted(files)]
        timings=[tt for row in records for tt in row["timing"].values()]
        assert all(not t["reused"] for t in timings)
        experiment[phase]=dict(pairs=len(records),axis_compiles=len(timings),compile_seconds=sum(x["seconds"] for x in timings),
                               max_worker_rss_gib=max(r["rss_bytes"] for r in records)/1024**3)
    worker.write(RUN/"final_results.json",dict(frozen_sha256=digest(freeze),comparisons=detailed))
    worker.write(RUN/"cost_and_verdicts.json",dict(phase_times=phases,experiment=experiment,chronology=chronology,
                    policies={f"{method}:{policy}":costs(samples) for (method,policy),samples in samples_by_policy.items()},
                    grades=[dict(method=k[0],regime=k[1],policy=k[2],stop=k[3],grade=k[4],n=v) for k,v in sorted(grades.items())],
                    unique_new_seeds=len(new_seed_vector),unique_previous_seeds=len(previous_seeds)))
    csv_file(RUN/"conditions.csv",rows)


if __name__=="__main__":
    main()
