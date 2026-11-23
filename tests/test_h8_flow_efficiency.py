"""Check the H8 acceleration and scheduling against artificial inputs."""

import multiprocessing
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.sparse import csr_matrix

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/h6_fixed_run"))
from h6_preparation_pool import GIB, prices
from h6_scope import case_rows, enc, rounds
from h6_scope_worker import h8_preparation_priority, write
from h8_scope_backend import SPECTRAL_MIN_REPETITIONS, prepare_tail_spectra, signal, taylor_power


@pytest.mark.parametrize("complex_tail", [False, True])
@pytest.mark.parametrize("order", [0, 2, 4])
def test_signal_power_matches_sparse_reference_with_signed_stages(complex_tail, order, monkeypatch):
    monkeypatch.setattr("h8_scope_backend.SPECTRAL_COLD_MIN_TOTAL", 1)
    off_diagonal = .16 + .05j if complex_tail else .16
    tail = csr_matrix(np.array([[.2, off_diagonal], [np.conj(off_diagonal), -.2]]))
    core = SimpleNamespace(weights=lambda _: (1.2, -.2),
                           allocation=lambda _weights, repeats: (repeats - 150, 150))

    def head(vector, time):
        return np.exp(1j * time * np.array([.27, -.38])) * vector

    state = SimpleNamespace(state=np.array([.6, .8j]), helpers={"core": core}, actions=(head,),
                            tails={0: tail}, lambdas={0: .5})
    cell = dict(prefix=0, formula="signed", T=2.7, q=4, K=order, R_outer=420)
    reference = signal(state, cell, -.21)
    assert prepare_tail_spectra(state, [cell]) > 0
    result = signal(state, cell, -.21)
    assert result["candidate"] == reference["candidate"]
    assert result["signal_kernel"] == "h8_spectral_taylor_power_v1"
    for key, value in reference["signal"]["raw"].items():
        assert result["signal"]["raw"][key] == pytest.approx(value, rel=0., abs=2e-12)
    assert state.tail_spectra[0].ready.value


def test_long_taylor_power_preserves_small_radial_change():
    # K=0 has polynomial 1 + i*x and an exactly representable normalization.
    # This long artificial recurrence would lose the radial change if 1+x*x
    # were rounded to binary64 before taking the logarithm.
    count = 2**32
    delta = 2**-29
    value = taylor_power(np.array([1.]), delta, 1, 1., count)[0]
    expected_magnitude = np.exp(.5 * count * np.log1p(delta**2))
    assert abs(value) == pytest.approx(expected_magnitude, rel=0., abs=4e-16)
    assert abs(value - expected_magnitude * np.exp(-8j)) < 2e-15


def test_forked_workers_share_one_tail_spectrum(monkeypatch):
    monkeypatch.setattr("h8_scope_backend.SPECTRAL_COLD_MIN_TOTAL", 1)
    context = multiprocessing.get_context("fork")
    state = SimpleNamespace(tails={0: csr_matrix(np.diag([-.5, .5]))},
                            helpers={"core": SimpleNamespace(weights=lambda _: (1.,))})
    cell = dict(prefix=0, formula="S2", q=1, R_outer=SPECTRAL_MIN_REPETITIONS)
    assert prepare_tail_spectra(state, [cell, cell]) == 48
    spectrum = state.tail_spectra[0]
    receive, send = context.Pipe(duplex=False)

    def load():
        values, vectors = spectrum.get()
        send.send((values.tolist(), abs(vectors).tolist()))
        send.close()

    first = context.Process(target=load)
    second = context.Process(target=load)
    first.start()
    second.start()
    send.close()
    try:
        assert receive.poll(10)
        assert receive.recv() == ([-.5, .5], [[1., 0.], [0., 1.]])
        assert receive.poll(10)
        assert receive.recv() == ([-.5, .5], [[1., 0.], [0., 1.]])
    finally:
        receive.close()
        first.join(10)
        second.join(10)
    assert first.exitcode == second.exitcode == 0
    assert spectrum.ready.value
    np.testing.assert_array_equal(spectrum.values, [-.5, .5])


def test_preparation_prioritizes_q3_dependencies_without_dropping_any_job(tmp_path):
    signal_dir, price_dir = tmp_path / "signals", tmp_path / "prices"
    signal_dir.mkdir()
    price_dir.mkdir()

    def cell(name, prefix, kind, repeats, size=(0, 0)):
        return dict(id=name, method=kind, formula="S2", prefix=prefix, actual_step=enc(1),
                    q=1, K=2 if repeats else None, R_outer=repeats, size=size)

    cheap = cell("cheap", 4, "PF", None)
    middle = cell("intermediate", 5, "PF", None)
    expensive = cell("expensive", 0, "PR", 350238, (0, 2**13))
    holdout = cell("holdout", 0, "PR", 1)
    modeled = cell("modeled", 0, "PR", 200)
    plan = dict(scope={"price_paths": 2}, exploration_priority={"cheap": 0, "expensive": 0, "intermediate": 1},
                cases=[dict(id=row["id"], rounds=[row]) for row in (expensive, cheap, middle)],
                designs=[dict(mode="DIRECT", anchors=[row], target_step=enc(1), holdout=None)
                         for row in (cheap, middle)])
    plan["cases"][0]["rounds"].append(modeled)
    plan["designs"].append(dict(mode="AFFINE_QR", anchors=[expensive], holdout=holdout, target_step=enc(1)))
    (signal_dir / "cheap.json").write_text("{}")

    jobs = [("signal", row, 0, signal_dir / f"{row['id']}.json", "scope")
            for row in (expensive, middle, modeled)]
    jobs += [("price", row, index, price_dir / f"{row['id']}-{index}.json", "scope")
             for row in (expensive, holdout, cheap, middle) for index in range(2 if row["method"] == "PR" else 1)]
    size = lambda row: row["size"]
    priority = h8_preparation_priority(plan, tmp_path, size)
    by_id = {job[1]["id"]: priority(job) for job in jobs}
    assert by_id["cheap"] < by_id["expensive"] == by_id["holdout"] < by_id["intermediate"]
    order = []

    def claim(job):
        order.append(job[3].name)
        return True

    def execute(job):
        write(job[3], {"owner": job[4], "index": job[2]})

    assert not prices(jobs, execute, 1, 8 * GIB, size, lambda _: None, priority=priority,
                      size_for_job=lambda job: size(job[1]) if job[0] == "price" else (0, 0),
                      claim=claim)
    assert order[0] == "cheap-0.json"
    assert set(order) == {job[3].name for job in jobs} and len(order) == len(jobs)
    assert all(job[3].is_file() for job in jobs)


def test_queue_refresh_uses_new_receipts_only_to_reorder_pending_tasks(tmp_path, monkeypatch):
    import h6_preparation_pool as pool

    monkeypatch.setattr(pool, "PRIORITY_REFRESH_SECONDS", 0)
    jobs = [("price", {}, i, tmp_path / f"{i}.json", "scope") for i in range(3)]
    started, metrics = [], []

    def refresh():
        if jobs[0][3].is_file():
            return lambda job: (0, -job[2])
        return lambda job: (0, job[2])

    def claim(job):
        started.append(job[2])
        return True

    def execute(job):
        write(job[3], {"owner": job[4], "index": job[2]})

    assert not prices(jobs, execute, 1, 8 * GIB, lambda _: (0, 0), metrics.append,
                      priority=refresh(), refresh_priority=refresh, claim=claim)
    assert started == [0, 2, 1]
    assert len(metrics[-1]["completed_price_profiles"]) == 1
    assert next(iter(metrics[-1]["completed_price_profiles"].values()))["completed"] == 3


def test_h8_q3_cutover_preserves_original_outcome_key_route_and_budget(tmp_path, monkeypatch):
    import sys

    from h6_scope_worker import resume_plan
    from run_h6_scope import candidate_inputs, check_q3_history, scope_problem, sha
    from trottertracks import rpe_method_optimizer as optimizer
    from trottertracks.rpe_optimizer_concurrent import ConcurrentExecutor

    method = "FULL_PF"
    scope = dict(system="H8", h=".1", M=0, calibration_max_m=0, price_paths=1,
                 scaled_shots={}, methods={method: dict(formulas=["2nd"], width_over_h=[1])})
    case, = case_rows(scope, 28)
    case.update(id="frozen-full", rounds=list(rounds(scope, case)))
    cell, = case["rounds"]
    old, new = tmp_path / "before", tmp_path / "after"
    (old / "signals").mkdir(parents=True)
    new.mkdir()
    plan = dict(owner="previous-owner", scope=scope, cases=[case], designs=[], binding=dict(system="H8", rank=28),
                target=-4.3, compiler="fixed")
    write(old / "PLAN.json", plan)
    write(old / "signals" / f"{cell['id']}.json", dict(owner=plan["owner"], candidate=cell,
          signal={"raw": {"real": .6, "imag": .2}}))
    from h6_scope import group_key
    models = {(group_key(cell), axis): dict(direct={cell["id"]: dict(price=enc(20), source=[{"saved": "price"}])})
              for axis in ("X", "Y")}
    axes, entry, registry = candidate_inputs(old, plan, case, models)
    rule = dict(kind="h8_df28_scoped_q3", scope_owner=plan["owner"], target_energy=plan["target"],
                interpreter=sys.executable, view_commit="cbc471c913072de45c25a0ed22d51dff8a9b7034",
                risk_source="fixed-risk", allocated_cpus=1, configuration_ids=[case["id"]],
                configurations={case["id"]: entry}, registered_prices=str(registry),
                registered_prices_sha256=sha(registry))
    expected = {case["id"]: dict(M=0, signal_source=entry["signal_packet"])}
    problem = scope_problem(plan)
    old_executor = optimizer.Executor(tmp_path, old, {method: [rule]}, expected, problem,
                                      optimizer_source=plan["owner"]).for_method(method)
    proposal = dict(configuration_id=case["id"], vector=(2, 2), cost=80, origin={"kind": "RPE_SCALED_SHOTS_V1"})
    job = old_executor.job_dir(proposal)
    job.mkdir(parents=True)
    request = old_executor.request(proposal, job, rule)
    write(job / "REQUEST.json", request)
    write(job / "STARTING.json", {})
    write(job / "LAUNCH.json", {"pid": 1})
    assert check_q3_history(old, scope)["unfinished"] == [job.name]

    from h6_q3_adapter import request_inputs

    _, _, _, _, source, identity = request_inputs(request)
    write(job / "H6_STARTED.json", dict(source=source, identity=identity, request_id=job.name))
    pbs_job = "123.example"
    write(old / "PBS_PREPARATION_TEAM.json", dict(job=pbs_job, owner=plan["owner"]))
    with monkeypatch.context() as fixture:
        fixture.setattr("rpe_h8_pbs_gateway.qstat", lambda _: {pbs_job: {
            "job_state": "F", "Exit_status": -27, "comment": "exceeded resource mem"}})
        with pytest.raises(ValueError, match="memory termination is unconfirmed"):
            check_q3_history(old, scope, pbs_job)
        stop = old / "STOP_REQUESTED.json"
        write(stop, {"reason": "USER_REQUESTED_STOP"})
        checked = check_q3_history(old, scope, pbs_job)
        assert checked["status"] == "PASS" and checked["spent"] == {method: 1}
        assert checked["interrupted"] == [job.name]
        assert not (job / "OUTCOME.json").exists()
        stop.unlink()

    write(job / "OUTCOME.json", dict(request_id=job.name, route=rule["kind"], identity=identity,
                                    status=optimizer.FAIL, scientific_evaluation_calls=1,
                                    MSE_lower=enc(1), MSE_upper=enc(1)))
    write(job / "PROCESS_RETURN.json", dict(returncode=0, signal=None, automatic_retry=False))
    history = check_q3_history(old, scope)
    assert history == dict(status="PASS", spent={method: 1}, configurations=1, unfinished=[], scientific_calls=0)
    with pytest.raises(ValueError, match="normal Stop"):
        resume_plan(dict(plan, owner="next"), old, new, continue_q3=True)
    write(old / "STOP_REQUESTED.json", {"reason": "USER_REQUESTED_STOP"})
    resumed = resume_plan(dict(plan, owner="next"), old, new, continue_q3=True)
    assert resumed["q3_predecessors"] == [str(old)]
    executor = ConcurrentExecutor(tmp_path, new, {method: [rule]}, expected, problem, budgets={method: 1},
                                  prior_run_dirs=resumed["q3_predecessors"], prior_consumed=history["spent"])
    try:
        view = executor.for_method(method)
        answer = view.answer(proposal)
        assert answer["status"] == optimizer.FAIL and answer["calls"] == 0
        assert view.launched(method) == 1
        assert view._enqueue(dict(proposal, vector=(4, 4))) is False
        assert not (new / "jobs").exists()
    finally:
        executor.finish()
