"""Export the fixed H2 results and a reproducible analysis of the stopping decisions."""
import csv
from collections import Counter
from fractions import Fraction
from hashlib import file_digest

from h2_df_schedule import AXES, exact, read
from h2_df_worker import write
from compare import ROOT, grade, receipt, targets

RUN = ROOT / "run01"
Q = (4, 6, 9, 14, 21, 32)
RULE_MODELS = (("A", "before"), ("B", "after"))


def exact_text(value):
    return str(exact(value))


def counted(values):
    return {str(k): v for k, v in Counter(values).items()}


def new_time_rows(run, cells):
    receipts = {}
    for cell, indices in cells:
        for i in indices:
            path = run / "prices" / f"{cell['id']}-{i}.json"
            record = receipt(run, cell, i)
            if record["index"] != i or record["candidate"]["id"] != cell["id"]:
                raise ValueError(f"Wrong price receipt identity: {path}")
            with path.open("rb") as stream:
                data_hash = file_digest(stream, "sha256").hexdigest()
            receipts[path.name] = (record, data_hash)
    timing = [entry for record, _ in receipts.values() for entry in record["timing"].values()]
    summary = dict(pairs=len(receipts), axes=len(timing), newly_compiled=sum(not a["reused"] for a in timing),
                   reused=sum(bool(a["reused"]) for a in timing),
                   compile_seconds=sum(a["seconds"] for a in timing if not a["reused"]),
                   max_worker_rss_bytes=max(r["rss_bytes"] for r, _ in receipts.values()))
    return receipts, summary


def fixed_q_summary(series):
    all_stages = {}
    for rule, model in RULE_MODELS:
        stage_summaries = {}
        for q in Q:
            tests = [t for row in series for t in row["every_stage"][str(q)][model].values()]
            stage_summaries[str(q)] = dict(
                by_decision=counted(grade(t) for t in tests),
                both_axes_within_point_5pct=sum(all(axis["point_within_5pct"] for axis in t["axes"].values())
                                                for t in tests),
                max_abs_relative_error=max(float(abs(exact(axis["relative_error"])))
                                           for t in tests for axis in t["axes"].values()))
        all_stages[rule] = stage_summaries
    return all_stages


def main():
    plan = read(RUN / "plan.json")
    frozen = read(RUN / "frozen_predictions.json")
    summary = read(RUN / "results.json")["series"]
    short_cells, long_cells = [], []
    for group in plan["series"].values():
        pr = group["method"] == "PR_DF"
        short_cells.extend((c, range(8) if pr else (0,)) for c in (*group["anchors"], *group["holdouts"]))
        long_cells.extend((c, range(8, 16) if pr else (0,)) for c in targets(group).values())
    short, short_total = new_time_rows(RUN, short_cells)
    long, long_total = new_time_rows(RUN, long_cells)
    assert len(short) == 624 and len(long) == 120 and not short.keys() & long.keys()
    assert {p.name for p in (RUN / "prices").glob("*.json")} == short.keys() | long.keys()
    for name, (row, _) in (short | long).items():
        assert row["cohort"] == plan["cohort"] and row["compiler"] == plan["compiler"]
        assert row["preparation_hash"] == plan["preparation_hashes"][str(row["candidate"]["prefix"])]
        assert set(row["axes"]) == set(AXES) and all(row["axes"][a]["rz"] > 0 for a in AXES)
    early_seeds = {seed for row, _ in short.values() for seed in row["seeds"]}
    late_seeds = {seed for row, _ in long.values() for seed in row["seeds"]}
    assert early_seeds and late_seeds and not early_seeds & late_seeds

    rows = []
    by_method = {}
    for label, result in summary.items():
        group = plan["series"][label]
        method, formula = result["method"], result["formula"]
        steps = {s["q"]: s for s in frozen["series"][label]["steps"]}
        for name, cell in targets(group).items():
            columns = dict(method=method, formula=formula, prefix_LD=group["prefix"],
                           requested_width_over_h=group["width_over_h"], step_exact=exact_text(result["step"]),
                           step_h=float(exact(result["step"])), q64_target=name, physical_id=cell["id"], q=64,
                           m=cell["m"], R_outer=cell["R_outer"],
                           qR=cell["q"] * cell["R_outer"] if cell["R_outer"] is not None else None)
            data = result["every_stage"]["4"]["before"][name]
            pr = method == "PR_DF"
            receipt_names = [f"{cell['id']}-{i}.json" for i in (range(8, 16) if pr else (0,))]
            columns["source_sha256"] = "|".join(f"prices/{file}:{long[file][1]}" for file in receipt_names)
            for axis, item in data["axes"].items():
                columns[axis + "_observed_RZ"] = exact_text(item["observed"])
                columns[axis + "_observed_path_sd_RZ"] = item["variance"]**0.5 if pr else None
            for rule, model_phase in RULE_MODELS:
                columns[f"{rule}_first_fixed_q_within_5pct"] = next(
                    (q for q in Q if grade(result["every_stage"][str(q)][model_phase][name]) == "PASS"), None)
                state = result[rule]
                q_stop = state["stop_q"]
                columns[f"{rule}_stop_q"] = q_stop
                columns[f"{rule}_stop_stage"] = Q.index(q_stop) + 1 if q_stop else None
                columns.update({f"{rule}_{k}": v for k, v in state["cost"].items()})
                test = state["q64"].get(name)
                columns[f"{rule}_q64_verdict"] = grade(test) if test else "NO_STOP_BY_32"
                change = steps[q_stop]["max_relative_prediction_change"] if q_stop else {}
                for axis in AXES:
                    outcome = test["axes"][axis] if test else None
                    columns[f"{rule}_{axis}_predicted_RZ"] = exact_text(outcome["predicted"]) if outcome else None
                    columns[f"{rule}_{axis}_relative_error_pct"] = 100 * float(exact(outcome["relative_error"])) if outcome else None
                    columns[f"{rule}_{axis}_q64_verdict"] = outcome["decision"] if outcome else None
                    columns[f"{rule}_{axis}_q_stop_probe_error_pct"] = 100 * float(
                        exact(steps[q_stop]["checks"][axis]["relative_error"])) if q_stop else None
                    columns[f"{rule}_{axis}_q_stop_max_drift_pct"] = 100 * float(
                        exact(change[axis])) if q_stop and change[axis] is not None else None
            rows.append(columns)
        by_method.setdefault(method, []).append(result)
    with (RUN / "stopping_comparison.csv").open("w", newline="", encoding="utf-8") as stream:
        csv_writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
        csv_writer.writeheader()
        csv_writer.writerows(rows)

    stats = {}
    for method, series in by_method.items():
        cohorts = [x for x in rows if x["method"] == method]
        metric_keys = ("cells", "paired_paths", "axes", "extra_R_calibration_cells", "net_new_compiles",
                       "compile_seconds", "observed_path_seconds")
        stats[method] = dict(series=len(series), fixed_q=fixed_q_summary(series))
        for rule, _ in RULE_MODELS:
            stats[method][rule] = dict(
                stop_q=counted(x[rule]["stop_q"] for x in series),
                time={k: sum(x[rule]["cost"][k] for x in series) for k in metric_keys},
                q64_verdict_by_regime={name: counted(x[f"{rule}_q64_verdict"] for x in cohorts
                                                    if x["q64_target"] == name)
                                      for name in sorted({x["q64_target"] for x in cohorts})})
        stats[method]["B_delays_when_A_suffices"] = [
            dict(series=x["formula"], prefix=x["prefix_LD"], width=x["requested_width_over_h"],
                 regime=x["q64_target"], A=x["A_stop_q"], B=x["B_stop_q"])
            for x in cohorts if x["A_q64_verdict"] == "PASS" and (x["B_stop_q"] or 33) > x["A_stop_q"]
        ]
    write(RUN / "statistics.json", dict(methods=stats, short=short_total, long=long_total,
                                        short_seconds=read(RUN / "short_execution.json")["seconds"],
                                        long_seconds=read(RUN / "long_execution.json")["seconds"]))


if __name__ == "__main__":
    main()
