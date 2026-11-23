"""Exercise the ordinary H8 entrance and PBS submission without launching a job."""

import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from trottertracks import rpe_h8_pbs_entry as H
from trottertracks.rpe_local0_search import Gateway, RequestError

loader = importlib.util.spec_from_file_location("pbs_gateway_h8_test", ROOT / "scripts/rpe_h8_pbs_gateway.py")
PBS = importlib.util.module_from_spec(loader)
loader.loader.exec_module(PBS)
loader = importlib.util.spec_from_file_location("h8_team_broker_test", ROOT / "scripts/run_rpe_h8_pbs.py")
BROKER = importlib.util.module_from_spec(loader)
loader.loader.exec_module(BROKER)


@pytest.fixture
def h8_config(tmp_path):
    code = tmp_path / "code"
    assets = tmp_path / "assets"
    scripts = code / "scripts/h6_fixed_run"
    scripts.mkdir(parents=True)
    assets.mkdir()
    planner = scripts / "h6_scope.py"
    planner.write_text("def case_rows(scope, rank):\n    return [{'method': m} for m in scope['methods']]\n")
    runner = scripts / "run_h6_scope.py"
    runner.write_text("# fake PBS runner, never executed\n")
    input_file = assets / "input"
    input_file.write_text("artificial")
    profile = dict(scope=str(tmp_path / "scope.json"), local_code=str(code), nodes=2,
                   resources=dict(queue="workq", ncpus=96, mem="350gb", walltime="72:00:00"),
                   gateway=dict(remote_root=str(tmp_path / "remote"), poll_seconds=0), python=sys.executable,
                   deployment=dict(code=str(code), assets=str(assets), binding=dict(system="H8"),
                                   files={
                                       "code": {str(runner.relative_to(code)): hashlib.sha256(runner.read_bytes()).hexdigest()},
                                       "assets": {"input": hashlib.sha256(input_file.read_bytes()).hexdigest()},
                                   }))
    scope = dict(system="H8", M=1, methods={"PR_DF": {}},
                 scaled_shots=dict(grid=dict(min_k=0, max_k=0, divisor=1), compare_paper=False))
    Path(profile["scope"]).write_text(json.dumps(scope))
    return dict(code_root=str(ROOT), code_source="test-source", computation_source="test-computation",
                state_directory=str(tmp_path / "state"), h8_pbs=profile, readiness_metadata={"H8": {}})


def test_ordinary_h8_start_pins_two_nodes_after_preview(h8_config):
    requests = []

    def launch(run, problem, spec):
        requests.append((problem["problem"]["system"], spec["h8_pbs"]["nodes"]))
        (run / "LAUNCH.json").write_text(json.dumps({"invocation_id": "fake"}))

    gateway = Gateway(h8_config, preflight=lambda *_: dict(status="PASS", scientific_calls=0), launch=launch)
    preview = gateway.handle(dict(action="preview", scope={"system": "H8"}))
    assert preview["status"] == "PREVIEW" and preview["applied"]["pbs_nodes"] == 2
    assert not requests
    with pytest.raises(RequestError, match="explicit start"):
        gateway.handle(dict(action="start", scope={"system": "H8"}))
    result = gateway.handle(dict(action="start", scope={"system": "H8"}, instruction="artificial check"))
    assert result["run_id"] == preview["run_id"]
    assert result["status"] == "STARTED" and requests == [("H8", 2)]
    assert gateway.handle(dict(action="status", run_id=result["run_id"]))["applied"]["pbs_nodes"] == 2


def test_overlapping_h8_ranges_see_prior_ownership(h8_config):
    gateway = Gateway(h8_config)
    baseline = gateway.handle(dict(action="prepare", scope={"system": "H8"}))
    scope = json.loads(Path(h8_config["h8_pbs"]["scope"]).read_text())
    scope["M"] = 2
    changed = gateway.handle(dict(action="prepare", scope={"system": "H8", "h8_scope": scope}))
    run = Path(h8_config["state_directory"]) / "runs" / changed["run_id"]
    prior = Path(h8_config["state_directory"]) / "runs" / baseline["run_id"]
    assert run != prior
    settings = json.loads((run / "ROUND.requested.json").read_text())
    assert settings["executor"]["prior_run_dirs"] == [str(prior)]


def test_gateway_allows_submission_receipt_to_arrive(h8_config, tmp_path, monkeypatch):
    profile = h8_config["h8_pbs"]
    scope = json.loads(Path(profile["scope"]).read_text())
    spec = H.allocation(dict(h8_pbs=profile, h8_scope=scope), tmp_path / "h8-submit")
    directory = tmp_path / "allocations" / spec["token"]
    PBS.atomic(directory / "SPEC.json", spec)
    PBS.atomic(directory / "QSUB_STARTED.json", {"epoch": 100})
    monkeypatch.setattr(PBS, "qstat", lambda *_: {})
    monkeypatch.setattr(PBS.time, "time", lambda: 101)
    payload = dict(action="h8_status", token=spec["token"])
    assert PBS.handle(tmp_path, payload)["state"] == "SUBMIT_PENDING"
    monkeypatch.setattr(PBS.time, "time", lambda: 161)
    assert PBS.handle(tmp_path, payload)["state"] == "SUBMIT_AMBIGUOUS_HOLD"


def test_gateway_h8_intent_is_checked_and_submitted_once(h8_config, tmp_path, monkeypatch):
    profile = h8_config["h8_pbs"]
    scope = json.loads(Path(profile["scope"]).read_text())
    scope["methods"] = {"FULL_PF": {}, "TRUNCATED_PF": {}, "PR_DF": {}}
    spec = H.allocation(dict(h8_pbs=profile, h8_scope=scope), tmp_path / "h8-test")
    root = tmp_path / "remote"
    calls = []

    def fake_submit(command, **kwargs):
        calls.append(command)
        PBS.atomic(Path(command[-1]) / "QSUB_STARTED.json", {"artificial": True})

    monkeypatch.setattr(PBS.subprocess, "Popen", fake_submit)
    assert PBS.handle(root, dict(action="h8_check", spec=spec))["status"] == "PASS"
    assert PBS.ensure(root, spec)["existing"] is False
    assert PBS.ensure(root, spec)["existing"] is True
    assert len(calls) == 1
    allocation = root / "allocations" / spec["token"]
    text = (allocation / "worker.pbs").read_text()
    assert "#PBS -l select=2:ncpus=96:mem=350gb" in text and "#PBS -l place=scatter" in text
    assert "--multi-pbs" in text and "--execute" in text
    assert "--record-allocation" not in text
    written_scope = json.loads((allocation / "SCOPE.json").read_text())
    assert written_scope == scope
    assert list(written_scope["methods"]) == list(scope["methods"])


def test_gateway_holds_active_predecessor(h8_config, tmp_path, monkeypatch):
    profile = h8_config["h8_pbs"]
    spec = H.allocation(dict(h8_pbs=profile, h8_scope={"system": "H8"}), tmp_path / "h8-test")
    spec["h8"]["previous_jobs"] = ["10.example"]
    monkeypatch.setattr(PBS, "qstat", lambda *ids: {"10.example": {"job_state": "R"}})
    assert PBS.handle(tmp_path, dict(action="h8_check", spec=spec))["status"] == "HOLD"
    with pytest.raises(ValueError, match="PREDECESSOR"):
        PBS.ensure(tmp_path, spec)
    assert not list(tmp_path.glob("allocations/*/SPEC.json"))


def test_broker_adopts_combined_h8_result(h8_config, tmp_path, monkeypatch):
    run = tmp_path / "run"
    run.mkdir()
    calls = []

    class GatewayFixture:
        def call(self, value):
            calls.append(value)
            if value["action"] == "ensure":
                return {"existing": False}
            if len(calls) == 2:
                return {"state": "R", "nodes": 2, "preparation": {"node0": 2, "node1": 3}}
            return dict(state="F", exit_status=0, result={"methods": {"PR_DF": {"stop_reason": "COMPLETE"}}})

        def close(self):
            pass

    monkeypatch.setattr(BROKER, "gateway", lambda *_: GatewayFixture())
    monkeypatch.setattr(BROKER.signal, "signal", lambda *_: None)
    profile = h8_config["h8_pbs"]
    assert BROKER.run_team(run, dict(h8_pbs=profile, h8_scope={"system": "H8"})) == 0
    assert [row["action"] for row in calls] == ["ensure", "h8_status", "h8_status"]
    assert json.loads((run / "ROUND_RESULT.json").read_text())["methods"]["PR_DF"]["stop_reason"] == "COMPLETE"
