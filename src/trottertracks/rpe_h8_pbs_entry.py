"""Bind the ordinary controller to the existing H8 PBS scope runner."""

from copy import deepcopy
import importlib.util
from pathlib import Path

from .rpe_pbs import Gateway


def scope_module(code):
    source = Path(code) / "scripts/h6_fixed_run/h6_scope.py"
    spec = importlib.util.spec_from_file_location("_fixed_hchain_scope", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def resolve(config, request):
    from .rpe_local0_search import RequestError, keys, load

    keys(request, {"scope", "instruction", "action", "release", "run_id"}, "request")
    incoming = request["scope"]
    keys(incoming, {"system", "methods", "h8_scope"}, "scope")
    if incoming.get("system") != "H8":
        raise RequestError("scope.system", "The selected PBS route requires H8")
    profile = config["h8_pbs"]
    scope = deepcopy(incoming["h8_scope"]) if "h8_scope" in incoming else load(profile["scope"])
    if not isinstance(scope, dict) or scope.get("system") != "H8":
        raise RequestError("scope.h8_scope", "An H8 scoped optimization is required")
    try:
        if "methods" in incoming:
            methods = incoming["methods"]
            if not isinstance(methods, list) or not methods or any(m not in scope["methods"] for m in methods):
                raise RequestError("scope.methods", "Choose methods in the H8 scope")
            scope["methods"] = {m: scope["methods"][m] for m in dict.fromkeys(methods)}
        from .rpe_scaled_shots import settings
        settings(dict(scope["scaled_shots"], M=[scope["M"]]))
        rows = list(scope_module(profile["local_code"]).case_rows(scope, 28))
    except RequestError:
        raise
    except (OSError, ValueError, KeyError, TypeError, OverflowError) as error:
        raise RequestError("scope.h8_scope", str(error)) from error
    if type(profile["nodes"]) is not int or profile["nodes"] < 2:
        raise RequestError("h8_pbs.nodes", "The H8 PBS team requires at least two assigned nodes")
    # Put the physical input in the evaluation identity so two overlapping
    # requests for this input see each other's ownership. The exact search
    # scope is retained separately in the round and its run signature.
    problem = dict(problem=dict(system="H8"), binding=profile["deployment"]["binding"])
    spec = dict(methods=list(scope["methods"]), h8_scope=scope, h8_pbs=deepcopy(profile),
                counts={m: sum(c["method"] == m for c in rows) for m in scope["methods"]})
    return problem, spec, dict(system="H8", methods=spec["methods"], h8_scope=scope)


def summary(spec):
    profile = spec["h8_pbs"]
    return dict(system="H8", methods=spec["methods"], counts=spec["counts"],
                method_settings=spec["h8_scope"]["methods"], pbs_nodes=profile["nodes"], resources_per_node=profile["resources"],
                h8_scope=spec["h8_scope"])


def gateway(spec, run):
    settings = dict(spec["h8_pbs"]["gateway"])
    settings["remote_root"] = settings["remote_root"].rstrip("/") + "/" + run.name
    return Gateway(settings)


def allocation(spec, run):
    profile = spec["h8_pbs"]
    return dict(token=run.name, profile=dict(host_id="h8-pbs-team"),
                nodes=profile["nodes"], resources=profile["resources"],
                python=profile["python"], h8=dict(profile["deployment"], scope=spec["h8_scope"]))


def preflight(run, spec):
    connection = gateway(spec, run)
    try:
        return connection.call(dict(action="h8_check", spec=allocation(spec, run)))
    finally:
        connection.close()
