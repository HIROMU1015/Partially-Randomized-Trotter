"""Reuse settled Q3 attempts and their frozen inputs across an H8 PBS cutover."""

from collections import Counter
from pathlib import Path
import sys

from h6_scope import AXES, LABELS, read


def memory_stopped_parent(parent, pbs_job):
    if not pbs_job:
        return None
    from rpe_h8_pbs_gateway import qstat

    team = read(parent / "PBS_PREPARATION_TEAM.json")
    plan = read(parent / "PLAN.json")
    state = qstat(pbs_job).get(pbs_job, {})
    if (team["job"] != pbs_job or team["owner"] != plan["owner"]
            or not (parent / "STOP_REQUESTED.json").is_file()
            or state.get("job_state") != "F" or state.get("Exit_status") != -27
            or "exceeded resource mem" not in state.get("comment", "")):
        raise ValueError("H8 predecessor PBS memory termination is unconfirmed")
    return parent


def read_history(plan, parents, problem, *, memory_stopped=None):
    """Find the unchanged Q3 inputs and every launch charged to this scope."""
    from trottertracks import rpe_method_optimizer as optimizer

    adapter_path = str(Path(__file__).with_name("q3-pilot"))
    if adapter_path not in sys.path:
        sys.path.insert(0, adapter_path)
    from h6_q3_adapter import request_inputs

    cases = {case["id"]: case for case in plan["cases"]}
    case_inputs = {}
    spent = Counter()
    unfinished, held = [], []
    keys = set()
    for parent in map(Path, parents):
        old = read(parent / "PLAN.json")
        if any(old[k] != plan[k] for k in ("scope", "binding", "target", "compiler", "cases", "designs")):
            raise ValueError("Prior H8 Q3 belongs to a different physical scope")
        overlap_file = parent / "Q3_OVERLAP.json"
        if (parent / "STOP.json").exists() or overlap_file.is_file() and read(overlap_file).get("failure"):
            raise ValueError("Prior H8 Q3 requires STOP or failure reconciliation")
        for folder in sorted((parent / "jobs").glob("*/*")):
            if not folder.is_dir():
                continue
            launched = (folder / "LAUNCH.json").is_file()
            starting = (folder / "STARTING.json").is_file()
            outcome_path, exit_path = folder / "OUTCOME.json", folder / "PROCESS_RETURN.json"
            if not (launched or starting or outcome_path.exists() or exit_path.exists()):
                continue  # A saved request alone never acquired a scientific attempt.
            request = read(folder / "REQUEST.json")
            cid, method, route = request["configuration_id"], request["method"], request["route"]
            case = cases[cid]
            entry = route["configurations"][cid]
            case_dir = parent / "cases" / cid
            expected = dict(M=plan["scope"]["M"], signal_source=entry["signal_packet"], configuration_id=cid)
            if (method != case["method"] or method != folder.parent.name
                    or route["kind"] != "h8_df28_scoped_q3" or route["target_energy"] != plan["target"]
                    or request["optimizer_source"] != old["owner"]
                    or route["configuration_ids"] != [cid] or request["expected"] != expected):
                raise ValueError(f"Prior H8 Q3 request identity differs: {folder.name}")
            # An earlier ancestor may own the canonical inputs after a prior
            # cutover. Only reuse the very same route already checked there.
            if cid not in case_inputs:
                if (route["scope_owner"] != old["owner"]
                        or Path(entry["configuration"]) != case_dir / "CONFIGURATION.json"
                        or Path(entry["signal_packet"]) != case_dir / "SIGNALS.json"
                        or Path(route["registered_prices"]) != case_dir / "REGISTERED_PRICES.json"):
                    raise ValueError(f"Prior H8 canonical inputs differ: {folder.name}")
            elif (entry, route) != case_inputs[cid][:2]:
                raise ValueError(f"Prior H8 Q3 changed a fixed route: {folder.name}")
            _, signals, rows, shots, source, identity = request_inputs(request)
            if (signals["compiler"] != plan["compiler"] or signals["target"] != plan["target"]
                    or signals["scope_owner"] != route["scope_owner"]
                    or [r["candidate"] for r in rows] != case["rounds"]):
                raise ValueError(f"Prior H8 Q3 uses a different fixed signal packet: {folder.name}")
            config = read(Path(entry["configuration"]))
            if config["spec"]["binding"] != plan["binding"]:
                raise ValueError(f"Prior H8 Q3 configuration binds different input: {folder.name}")
            registry = read(Path(route["registered_prices"]))["methods"][LABELS[method]]
            axes = sorted(registry["axes"], key=lambda axis: (axis["m"], AXES.index(axis["axis"])))
            previous = optimizer.Executor(parent, parent, {method: [route]}, {cid: expected}, problem).for_method(method)
            proposal = dict(configuration_id=cid, vector=optimizer.interleave(shots, shots), origin=request["origin"])
            if (previous.job_dir(proposal).name != folder.name or request["request_id"] != folder.name
                    or not previous.same_route(folder, cid) or folder.name in keys):
                raise ValueError(f"Prior H8 Q3 key is inconsistent or duplicated: {folder.name}")
            keys.add(folder.name)
            case_inputs[cid] = (entry, route, axes)
            spent[method] += 1
            if not (launched and outcome_path.is_file() and exit_path.is_file()):
                # PBS ended the allocation after this adapter began. Keep the
                # original files and the spent attempt, with no outcome or retry.
                started_file = folder / "H6_STARTED.json"
                if (parent == memory_stopped and launched and started_file.is_file()
                        and not outcome_path.exists() and not exit_path.exists()
                        and read(started_file) == dict(source=source, identity=identity, request_id=folder.name)):
                    held.append(dict(configuration_id=cid, method=method, N_X=request["N_X"], N_Y=request["N_Y"],
                                     parent_directory=str(parent), job_id=folder.name,
                                     reason="PBS_MEMORY_TERMINATION_WITHOUT_Q3_OUTCOME"))
                else:
                    unfinished.append(folder.name)
                continue
            started = read(folder / "H6_STARTED.json")
            outcome, exited = read(outcome_path), read(exit_path)
            if (started != dict(source=source, identity=identity, request_id=folder.name)
                    or outcome.get("request_id") != folder.name or outcome.get("identity") != identity
                    or outcome.get("route") != route["kind"] or outcome.get("scientific_evaluation_calls") != 1
                    or exited.get("returncode") != 0 or exited.get("signal") is not None
                    or exited.get("automatic_retry") is not False
                    or previous.ingest(folder, proposal, calls=0)["status"] not in
                    (optimizer.PASS, optimizer.FAIL, "INCONCLUSIVE")):
                raise ValueError(f"Prior H8 Q3 is not a reusable completed attempt: {folder.name}")
    return case_inputs, dict(spent), unfinished, held
