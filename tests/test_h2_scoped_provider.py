"""Route artificial four-mode DF data through the H2 provider."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts/h2_df"), str(ROOT / "src"), str(ROOT / "scripts")]
import h2_scope_backend as backend
import h2_df_worker as worker
import h2_df_prices as entry


def test_metadata_menu():
    scope = backend.read(ROOT / "scripts/h2_df/scope.json")
    rows = backend.scope_cases(scope)
    assert Counter(c["method"] for c in rows) == {"FULL_PF": 60, "TRUNCATED_PF": 180, "PR_DF": 180}
    assert set(c["formula"] for c in rows if c["method"] == "PR_DF") == {"2nd"}
    for method, expected in (("FULL_PF", {3}), ("TRUNCATED_PF", {0, 1, 2}), ("PR_DF", {0, 1, 2})):
        assert {c["prefix"] for c in rows if c["method"] == method} == expected
    with pytest.raises(ValueError, match="H2 scope"):
        backend.scope_cases(dict(scope, system="H6"))
    scope["methods"]["PR_DF"]["prefixes"] = [3]
    with pytest.raises(ValueError):
        backend.scope_cases(scope)


def test_h2_independent_pbs_profile(tmp_path, monkeypatch):
    snapshot = tmp_path / backend.SNAPSHOT
    snapshot.write_bytes(b"synthetic input")
    source = tmp_path / "synthetic.py"
    source.write_text("# synthetic provider\n")
    sha = hashlib.sha256(snapshot.read_bytes()).hexdigest()
    monkeypatch.setattr(backend, "ROOT", tmp_path)
    monkeypatch.setattr(backend, "SNAPSHOT_SHA", sha)
    monkeypatch.setattr(backend, "SOURCE_FILES", [source.name])
    monkeypatch.setattr(backend, "subprocess", SimpleNamespace(
        check_output=lambda *args, **kwargs: "fixture-revision",
        run=lambda *args, **kwargs: SimpleNamespace(returncode=0, stdout=source.read_bytes())))
    plan, settings, template = (tmp_path / name for name in ("plan.json", "offline.json", "round.json"))
    plan.write_text(json.dumps(dict(scope=dict(system="H2", methods=["PR_DF"], price_paths=8), binding=dict(snapshot=sha),
                                    provider_files=backend.source_hashes(),
                                    provider_contract=dict(startup_source_files=[source.name]))))
    template.write_text(json.dumps(dict(executor=dict(scheduler="concurrent"), max_new_q3_per_method=dict(PR_DF=1))))
    offline = dict(mode="independent", code_root="/synthetic/compute")
    settings.write_text(json.dumps(offline))
    profile = backend.deployment_profile(plan, tmp_path, template, settings)["hchain_profiles"]["H2"]["hchain"]
    assert profile['h2_price_stopping'] is True
    assert profile["pbs_nodes"] == 1 and profile["pbs_offline_search"] == offline
    settings.write_text("{}")
    with pytest.raises(ValueError, match="independent"):
        backend.deployment_profile(plan, tmp_path, template, settings)


def synthetic_input(tmp_path, monkeypatch, *, mixed=False):
    from trotterlib.df_hamiltonian import DFHamiltonian, PhysicalSector
    from trotterlib.df_partial_randomized_pf import df_hamiltonian_hash
    from trotterlib.pr2_s0_s1_validation import _state_hash

    sector = PhysicalSector.spin_sector(n_qubits=4, nelec_alpha=1, nelec_beta=1)
    matrices = np.array([np.diag(values) for values in ((1, 2, 1, 2), (3, 1, 3, 1), (1, -1, 1, -1))], dtype=complex)
    if mixed:
        for spin in (0, 1):
            matrices[0, spin, spin + 2] = matrices[0, spin + 2, spin] = .25
    ham = DFHamiltonian(0.125, np.diag([.1,.2,.1,.2]).astype(complex), np.array([.25,-.125,.125]), tuple(matrices), {})
    full = np.zeros(16, complex)
    full[sector.basis_indices[0]] = 1
    if mixed:
        full[sector.basis_indices[0]] = 2.0**-.5
        full[sector.basis_indices[-1]] = 1j * 2.0**-.5
    state = full[sector.basis_indices]
    path = tmp_path / backend.SNAPSHOT
    np.savez(path, constant=[ham.constant], one_body=ham.one_body, lambdas=ham.lambdas, g_matrices=matrices,
             state_vector=full, sector_state_vector=state, sector_basis_indices=sector.basis_indices)
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    record = dict(sha256=sha, hamiltonian_metadata={}, hamiltonian_hash=df_hamiltonian_hash(ham),
                  state_hash=_state_hash(full, state), state_energy=-.125, raw_df_receipt=dict(sha256="fixture"))
    receipt = tmp_path / "synthetic.json"
    receipt.write_text(json.dumps({"old_snapshot_receipt": {"saved": record}}))
    load_json = backend.read
    monkeypatch.setattr(backend, "read", lambda path: load_json(receipt if path == ROOT / backend.RECORD else path))
    monkeypatch.setattr(backend, "SNAPSHOT_SHA", sha)
    return ham, sector, full


@pytest.mark.parametrize("formula,prefix", [("2nd", 1), ("4th", 0), ("4th(m5_best)", 2)])
def test_synthetic_preparation_and_prices(tmp_path, monkeypatch, formula, prefix):
    import rpe_hchain_q3 as q3
    import run_rpe_hchain_preparation as preparation
    from trotterlib.rte import finite_rte_distribution

    ham, sector, _ = synthetic_input(tmp_path, monkeypatch)
    occupations = np.array([[i >> j & 1 for j in range(4)] for i in range(16)])
    occupied = sector.basis_indices[0]
    one = (occupations @ ham.one_body.diagonal()).real
    fragment = np.array([lam * (occupations @ g.diagonal()).real**2
                         for lam, g in zip(ham.lambdas, ham.g_matrices, strict=True)])
    scope = backend.read(ROOT / "scripts/h2_df/scope.json")
    scope.update(M=1, calibration_max_m=1, price_paths=1)
    for method, spec in scope["methods"].items():
        spec.update(formulas=[formula], width_over_h=[1])
        if method != "FULL_PF":
            spec["prefixes"] = [prefix]
        if method == "PR_DF":
            spec["kappas"] = [1]
    state = worker.startup(tmp_path, scope)
    monkeypatch.setattr(worker, "STATE", state)
    plan = backend.fixed_plan(scope, state)
    assert plan["provider_contract"]["rank"] == 3
    assert set(plan["adaptive_kappa_mapper"]) == {str(prefix)}
    worker.write(tmp_path / "PLAN.json", plan)
    identity = preparation.run(plan, None, None, tmp_path, tmp_path, worker,
                               check_startup=True, check_full_startup=True)
    assert identity["status"] == "HCHAIN_STARTUP_IDENTITY_PASS"
    # The distributed stage may be the first writer in a fresh work directory.
    probe = plan["designs"][0]["anchors"][0]
    scratch = tmp_path / "fresh-worker"
    preparation.run(plan, "compile", [[probe["id"], 0]], tmp_path, scratch, worker, cpus=2)
    assert entry.receipt_counts(plan, probe, scratch / "prices" / (probe["id"] + "-0.json"), 0)
    (tmp_path / "signals").mkdir()
    for case in plan["cases"]:
        for cell in case["rounds"]:
            signal = worker.signal(cell)
            assert cell["system"] == "H2"
            raw = signal["signal"]["raw"]
            p = cell["prefix"]
            head = ham.constant + one[occupied] + fragment[:p, occupied].sum()
            tail = fragment[p:, occupied].sum()
            identity = fragment[p:].sum(axis=0).mean()
            expected = np.exp(-1j * cell["T"] * (head + identity))
            if cell["method"] == "PR":
                # Independently evaluate the normalized K=2 cubic on a DF eigenstate.
                weights = state.helpers["core"].weights(formula)
                counts = state.helpers["core"].allocation(weights, cell["R_outer"])
                for weight, count in zip(weights, counts, strict=True):
                    dt = weight * cell["T"] / (cell["q"] * count)
                    z = -1j * dt * (tail - identity)
                    norm = finite_rte_distribution(dt * state.lambdas[p], 2).exact_finite_distribution
                    expected *= ((1 + z + z*z/2 + z**3/6) / norm)**(count * cell["q"])
            assert complex(raw["real"], raw["imag"]) == pytest.approx(expected, abs=2e-12)
            worker.write(tmp_path / "signals" / (cell["id"] + ".json"), dict(signal, owner=plan["owner"]))
            monkeypatch.setattr(worker.pool, "use_spare_axis", lambda: case["method"] == "PR_DF")
            price = worker.price(cell, 0, plan["price_cohort"])
            worker.write_price(tmp_path / "prices" / (cell["id"] + "-0.json"), dict(price, owner=plan["owner"]))
    models, errors = entry.price_models(plan, tmp_path)
    assert not errors
    for case in plan["cases"]:
        prices, config, route = q3.prepared_case(entry, tmp_path, plan, case, models, interpreter=sys.executable)
        counts = [1, 2]
        cost = sum(counts[p["m"]] * entry.exact(p["unit_price_RZ"]) for p in prices)
        request = dict(method=case["method"], configuration_id=case["id"], route=route, N_X=counts, N_Y=counts,
                       expected=dict(configuration_id=case["id"]), cost=backend.enc(cost))
        assert q3.request_inputs(request)[2] == counts
        assert [p["axis"] for p in prices] == ["X", "Y"] * 2
        assert entry.read(Path(config["configuration"]))["spec"]["binding"] == state.binding
    (tmp_path / backend.SNAPSHOT).write_bytes(b"foreign")
    with pytest.raises(ValueError, match="checksum"):
        worker.startup(tmp_path, scope)


def test_mixed_orbitals_signal_matches_controlled_circuit(tmp_path, monkeypatch):
    from qiskit.quantum_info import Statevector

    _, _, psi = synthetic_input(tmp_path, monkeypatch, mixed=True)
    scope = backend.read(ROOT / "scripts/h2_df/scope.json")
    scope.update(M=1, calibration_max_m=1)
    del scope["methods"]["PR_DF"]
    for spec in scope["methods"].values():
        spec["width_over_h"] = [1]
    scope["methods"]["TRUNCATED_PF"]["prefixes"] = [1]
    state = worker.startup(tmp_path, scope)
    monkeypatch.setattr(worker, "STATE", state)
    initial = Statevector(np.concatenate((psi, psi)) / np.sqrt(2))
    for case in state.cases:
        cell = case["rounds"][-1]
        evo = state.pieces[case["prefix"]].assemble(cell, state.helpers["core"], [],
                                                    worker.scalar(cell), lambda _: "artificial")
        lo, hi = np.split(initial.evolve(evo.circuit).data, 2)
        raw = worker.signal(cell)["signal"]["raw"]
        assert complex(raw["real"], raw["imag"]) == pytest.approx(2 * np.vdot(lo, hi), abs=2e-11)


def test_h2_fleet_scope_preview_adaptation_and_resume(tmp_path, monkeypatch):
    from trottertracks import rpe_local0_search as central
    from trottertracks.rpe_hchain_adaptive_scope import AdaptiveCases
    from trottertracks.rpe_hchain_mapper import restore_worker_cases
    from trottertracks.rpe_scaled_shots import allocation_menu
    from test_rpe_hchain_normal_entry import pool, transport
    import run_rpe_hchain_round as runner

    synthetic_input(tmp_path, monkeypatch)
    scope = backend.read(ROOT / "scripts/h2_df/scope.json")
    state = worker.startup(tmp_path, scope)
    plan = backend.fixed_plan(scope, state)
    path = tmp_path / "PLAN.json"
    worker.write(path, plan)
    fixed_sha = hashlib.sha256(path.read_bytes()).hexdigest()
    settings = dict(plan=dict(path=str(path), sha256=fixed_sha), provider_root=str(ROOT),
                    provider_directory=backend.WORKER_DIR, provider_source=dict(commit="test", files=plan["provider_files"]),
                    assets=dict(controller_path=str(tmp_path), files={backend.SNAPSHOT: backend.SNAPSHOT_SHA}),
                    pbs_nodes=1, adaptive_kappa=True, adaptive_price_calibration=True, adaptive_kappa_planning=True)
    offline = dict(mode="independent", code_root="/artificial/compute")
    settings["pbs_offline_search"] = offline
    pbs = pool(tmp_path)
    pbs["workers"] = pbs["workers"][:1]
    template = tmp_path / "ROUND.json"
    central.write(template, dict(executor=dict(scheduler="concurrent", distributed=transport(pbs)),
                                 max_new_q3_per_method={m: 0 for m in scope["methods"]}))
    config = dict(state_directory=str(tmp_path / "state"), code_root=str(ROOT), python=sys.executable,
                  code_source="test", computation_source="test",
                  hchain_profiles={"H2": dict(entry="method", round=str(template), hchain=settings)})
    preview = central.Gateway(config).handle(dict(action="preview", scope=dict(system="H2", widths_to_two=1)))
    assert preview["status"] == "PREVIEW" and not preview["started"]
    shots = preview["applied"]["search"]["scaled_shots"]
    assert shots["adaptive_bounds"] and len(allocation_menu(12, shots)) == 29
    real_entry, real_worker = runner.load_provider(ROOT / backend.WORKER_DIR, plan["provider_contract"])
    assert (real_entry, real_worker) == (entry, worker)
    file = tmp_path / "adaptive.json"
    args = (plan, plan["cases"], worker, file, fixed_sha)
    adaptive = AdaptiveCases(*args)
    simulated = [dict(configuration_id=c["id"], minimum_status="GRID_MINIMUM_CONFIRMED",
                      best=dict(cost=10-backend.exact(c["kappa"]).numerator))
                 for c in adaptive.physical_cases if c["method"] == "PR_DF"]
    additional = adaptive.advance({"PR_DF": {"by_configuration": simulated}})
    assert len(adaptive.families) == 60
    assert any(backend.exact(c["kappa"]) == 8 for c in additional)
    assert restore_worker_cases(dict(plan, adaptive_cases=additional), state, worker) == plan["cases"] + additional
    assert AdaptiveCases(*args).waves == adaptive.waves


def test_adaptive_prices_require_matching_cohort_and_holdout(tmp_path, monkeypatch):
    from trottertracks import rpe_hchain_adaptive_price as calibration
    import run_rpe_hchain_round as runner

    synthetic_input(tmp_path, monkeypatch)
    scope = backend.read(ROOT / "scripts/h2_df/scope.json")
    scope.update(M=3, calibration_max_m=2, price_paths=2)
    scope["methods"] = {"PR_DF": dict(formulas=["2nd"], prefixes=[1], width_over_h=[1], K=2, kappas=[1])}
    state = worker.startup(tmp_path, scope)
    plan = backend.fixed_plan(scope, state)
    case, = state.cases
    plan.update(adaptive_price_calibration=True, designs=calibration.designs([case], worker))
    design, = plan["designs"]
    (tmp_path / "prices").mkdir()
    (tmp_path / "signals").mkdir()
    for cell in case["rounds"]:
        worker.write(tmp_path / "signals" / (cell["id"] + ".json"),
                     dict(candidate=cell, signal=dict(raw=dict(real=.9, imag=.1)), owner=plan["owner"]))
    for c in [*design["anchors"], design["holdout"]]:
        for index in range(2):
            base = 7 + c["q"] + c["q"] * c["R_outer"] + index
            last = tmp_path / "prices" / f"{c['id']}-{index}.json"
            receipt = dict(candidate=c, owner=plan["owner"], cohort=plan["price_cohort"], compiler=plan["compiler"],
                           preparation_hash=state.preparation_sources["1"], index=index, axes={"X": {"rz": base}, "Y": {"rz": base+2}})
            worker.write(last, receipt)
    worker.write(last, dict(receipt, cohort="foreign"))
    rejected = calibration.progress(entry, plan, tmp_path)
    assert rejected["designs"][0]["adaptive_status"] == "CALIBRATION_OR_VALIDATION_UNADMITTED"
    worker.write(last, receipt)
    accepted = calibration.progress(entry, plan, tmp_path)
    assert accepted["designs"][0]["adaptive_status"] == "VALIDATED"
    rows = {case["id"]: runner.candidate(plan, case)}
    routes = {"PR_DF": []}
    settings = dict(methods=["PR_DF"], max_new_q3_per_method={"PR_DF": "UNLIMITED"})
    assert runner.install_ready(entry, accepted, tmp_path, rows, routes, {}, settings, final=False) == {"PR_DF"}
    axes = rows[case["id"]]["price_axes"]
    assert any(axis["kind"] == "CONDITIONAL_COMPILED_PRICE_MODEL" for axis in axes)
    for axis in axes:
        c = case["rounds"][axis["m"]]
        expected = 7.5 + c["q"] + c["q"]*c["R_outer"] + (2 if axis["axis"] == "Y" else 0)
        assert entry.exact(axis["unit_price_RZ"]) == expected


@pytest.mark.parametrize('verdict', ['PASS', 'HOLD', 'REFIT'])
def test_h2_matched_r_stopping_through_preparation_and_q3(tmp_path, monkeypatch, verdict):
    from base64 import b64decode
    from h2_df_schedule import physical_id
    from h2_df_price_stopping import active_matches, progress
    import run_rpe_hchain_preparation as preparation
    import run_rpe_hchain_round as runner

    synthetic_input(tmp_path, monkeypatch)
    scope = backend.read(ROOT / 'scripts/h2_df/scope.json')
    scope.update(M=1, calibration_max_m=1, price_paths=8)
    scope['methods'] = {'PR_DF': dict(formulas=['2nd'], prefixes=[1], width_over_h=[1], K=2, kappas=[1])}
    state = worker.startup(tmp_path, scope)
    case, = state.cases
    rounds = [dict(cell, R_outer=19) for cell in case['rounds']]
    for cell in rounds:
        cell['id'] = physical_id(cell)
    case = dict(case, rounds=rounds)
    state.cases = [case]
    monkeypatch.setattr(worker, 'startup', lambda *_: state)
    fixed = backend.fixed_plan(scope, state)
    plan = runner.h2_stopping_plan(fixed, [case], worker.stopping)
    plan['h2_price_continuation'] = True
    assert callable(worker.preparation_priority(plan, tmp_path, runner.circuit_size))
    before = runner.frozen_preparation_priority_plan(fixed, worker)
    assert callable(worker.preparation_priority(before, tmp_path, runner.circuit_size))
    assert set(preparation.planned_inputs(before, 'compile')) != set(preparation.planned_inputs(plan, 'compile'))
    old_price = tmp_path / 'cases' / case['id'] / 'REGISTERED_PRICES.json'
    old_price.parent.mkdir(parents=True)
    old_price.write_bytes(b'original registration')
    design, = plan['designs']
    assert design['matched_R'] == 19
    assert {(c['q'], c['R_outer']) for c in design['anchors']} == {(1, 1), (2, 1), (1, 2), (4, 2), (4, 19)}
    assert [(c['q'], c['R_outer']) for c in design['adaptive_holdouts']] == [(9, 19), (14, 19)]
    assert active_matches(plan, tmp_path, None, {}) == set()
    for folder in ('prices', 'signals'):
        (tmp_path / folder).mkdir()
    for cell in rounds:
        worker.write(tmp_path / 'signals' / (cell['id'] + '.json'),
                     dict(candidate=cell, signal=dict(raw=dict(real=.9, imag=.1)), owner=fixed['owner']))
    cutoff_scope = dict(scope, scaled_shots=dict(h2_mk_expansion=True, grid={'divisor': 4}))
    assert active_matches(dict(plan, scope=cutoff_scope), tmp_path, 1, {}) == set()
    active = active_matches(plan, tmp_path, None, {})
    assert active == {entry.design_key(design)}

    artifacts, submitted, seen, pending, requests = {}, [], set(), set(), {}

    def submit(request, **_):
        submitted.append(request)
        return str(len(submitted))

    executor = SimpleNamespace(artifact_cache=SimpleNamespace(put=artifacts.update),
                               _user_stop_requested=lambda: False, submit_preparation=submit)
    settings = dict(provider_source={}, assets={}, plan={'sha256': 'fixed'})
    budgets = dict(compile='UNLIMITED', audit='UNLIMITED')
    forecasts = {}
    marks = []

    def advance():
        updated, work = progress(entry, plan, tmp_path, active_matched=active, cache={}, forecasts=forecasts)
        runner.submit_price_probes(executor, updated, work, settings, budgets, seen, pending, requests, {})
        return updated, work

    def receive(work):
        for (_, _, index), cell in work.items():
            q = cell['q']
            if q < 9:
                x, y = (100 + 5*q + q*cell['R_outer'] + offset for offset in (0, 2))
            else:
                forecast = entry.read(tmp_path / 'price_forecasts' / (cell['id'] + '.json'))
                assert cell == forecast['candidate']
                noise = 300 if verdict == 'REFIT' and q == 9 else 110*(-1)**index if verdict == 'HOLD' else 0
                x, y = (round(entry.exact(forecast['predicted'][axis])) + noise for axis in ('X', 'Y'))
            receipt = dict(candidate=cell, index=index, owner=fixed['owner'], compiler=fixed['compiler'],
                           cohort=fixed['price_cohort'], preparation_hash=state.preparation_sources['1'],
                           axes={'X': {'rz': x}, 'Y': {'rz': y}})
            worker.write(tmp_path / 'prices' / f"{cell['id']}-{index}.json", receipt)

    result, work = advance()
    assert set(c['q'] for c in work.values()) == {1, 2, 4}
    receive(work)
    while True:
        result, work = advance()
        if not work:
            break
        marks.append((next(iter(work.values()))['q'], sorted(index for _, _, index in work)))
        receive(work)
    assert marks == {
        'PASS': [(9, list(range(8)))],
        'HOLD': [(9, list(range(8))), (9, list(range(8, 16))), (9, list(range(16, 32)))],
        'REFIT': [(9, list(range(8))), (14, list(range(8)))],
    }[verdict]
    expected = 'VALIDATION_HELD' if verdict == 'HOLD' else 'VALIDATED'
    assert result['designs'][0]['adaptive_status'] == expected
    resumed, missing = progress(entry, plan, tmp_path, active_matched=active, cache={}, forecasts={})
    assert resumed == result and not missing
    last = submitted[-1]
    packet = json.loads(b64decode(artifacts[last['preparation']['inputs']['PLAN.json']]))
    command = last['preparation']['command']
    targets = json.loads(command[command.index('--targets') + 1])
    assert preparation.run(packet, 'audit', targets, tmp_path, tmp_path, worker,
                           check_startup=True)['status'] == 'HCHAIN_STARTUP_IDENTITY_PASS'
    with pytest.raises(ValueError, match='path index'):
        list(preparation.leaves(packet, 'audit', [[targets[0][0], 32]]))
    rows, routes, expected_inputs = {case['id']: runner.candidate(fixed, case)}, {'PR_DF': []}, {}
    selected = runner.install_ready(entry, result, tmp_path, rows, routes, expected_inputs,
                                    dict(methods=['PR_DF'], max_new_q3_per_method={'PR_DF': 'UNLIMITED'}), final=True)
    assert selected == (set() if verdict == 'HOLD' else {'PR_DF'})
    assert old_price.read_bytes() == b'original registration'
    if selected:
        registered = tmp_path / 'h2-price-stop' / 'cases' / case['id']
        assert expected_inputs[case['id']]['signal_source'] == str(registered / 'SIGNALS.json')
        assert (registered / 'REGISTERED_PRICES.json').is_file()

    store = SimpleNamespace(
        metric_rows=lambda: [dict(method='PREPARATION:audit', job_id='held-receipt', state='ACCEPTED', adopted_epoch=None)],
        rows_for=lambda jobs: {job: {'request': last} for job in jobs})
    restored_seen, restored_pending, restored_requests = set(), set(), {}
    runner.rewatch_h2_price_probes(store, restored_seen, restored_pending, restored_requests)
    assert restored_pending == {'held-receipt'}
    assert restored_seen == {('audit', *targets[0])}

    (tmp_path / 'price_forecasts' / (design['holdout']['id'] + '.json')).unlink()
    missing_forecast, work = progress(entry, plan, tmp_path, active_matched=active, cache={}, forecasts={})
    assert missing_forecast['designs'][0]['adaptive_status'] == 'CALIBRATION_OR_VALIDATION_UNADMITTED'
    assert not work


@pytest.mark.parametrize('mode', ['FULL', 'B0I'])
def test_h2_fixed_pf_step_uses_q4_as_its_only_holdout(mode):
    from h2_df_price_stopping import designs

    cell = dict(id='pf', system='H2', method=mode, formula='4th', prefix=3 if mode == 'FULL' else 1,
                actual_step=backend.enc(1.6), q=128, R_outer=None, K=None)
    design, = designs([dict(rounds=[cell])])
    assert [c['q'] for c in design['anchors']] == [1, 2]
    assert [c['q'] for c in design['adaptive_holdouts']] == [4]


def test_h2_matched_price_worker_reconstructs_an_adaptive_kappa_case(tmp_path, monkeypatch):
    from base64 import b64decode
    from trottertracks.rpe_hchain_mapper import mapped_case
    import run_rpe_hchain_preparation as preparation
    import run_rpe_hchain_round as runner

    synthetic_input(tmp_path, monkeypatch)
    scope = backend.read(ROOT / 'scripts/h2_df/scope.json')
    scope.update(M=1, calibration_max_m=1)
    scope['methods'] = {'PR_DF': dict(formulas=['2nd'], prefixes=[1], width_over_h=[1], K=2, kappas=[1])}
    state = worker.startup(tmp_path, scope)
    monkeypatch.setattr(worker, 'startup', lambda *_: state)
    fixed = backend.fixed_plan(scope, state)
    case, = state.cases
    added = mapped_case(fixed, case, '1000000', worker, fixed['adaptive_kappa_mapper'])
    target = added['rounds'][-1]
    plan = runner.h2_stopping_plan(fixed, [case, added], worker.stopping)
    design = next(d for d in plan['designs'] if d.get('matched_R') == target['R_outer'])
    holdout = design['holdout']
    assert plan['price_case_support'][holdout['id']] == added
    artifacts = {}
    executor = SimpleNamespace(artifact_cache=SimpleNamespace(put=artifacts.update))
    task = runner.batch_definition(executor, plan, [('audit', holdout, 0)],
                                   dict(provider_source={}, assets={}, plan={'sha256': 'fixed'}),
                                   {'audit': 'UNLIMITED'})
    digest = task['request']['preparation']['inputs']['PLAN.json']
    packet = json.loads(b64decode(artifacts[digest]))
    targets = [[holdout['id'], 0]]
    assert preparation.run(packet, 'audit', targets, tmp_path, tmp_path, worker,
                           check_startup=True)['status'] == 'HCHAIN_STARTUP_IDENTITY_PASS'
    with pytest.raises(preparation.StartupMismatch, match='schedule'):
        preparation.run(dict(packet, adaptive_cases=[]), 'audit', targets, tmp_path, tmp_path, worker,
                        check_startup=True)


def test_h2_probe_queue_yields_for_collection_and_preserves_validation_priority(monkeypatch):
    import run_rpe_hchain_round as runner

    monkeypatch.setattr(runner, 'batch_definition', lambda _ex, _plan, batch, *_:
                        dict(request=batch[0][1], budget='UNLIMITED', contract={}))
    issued = []

    def submit(request, **_):
        issued.append(request['id'])
        return request['id']

    executor = SimpleNamespace(_user_stop_requested=lambda: False, submit_preparation=submit)
    work = {('audit', 'validation', 0): {'id': 'validation'}, ('compile', 'calibration', 0): {'id': 'calibration'}}
    seen, pending, requests = set(), set(), {}
    budgets = {'audit': 'UNLIMITED', 'compile': 'UNLIMITED'}
    assert runner.submit_price_probes(executor, {}, work, {}, budgets, seen, pending, requests, None, pending_limit=1)
    assert issued == ['validation']
    pending.remove('validation')
    assert not runner.submit_price_probes(executor, {}, work, {}, budgets, seen, pending, requests, None, pending_limit=1)
    assert issued == ['validation', 'calibration']


def test_h2_price_provider_loads_before_numerical_startup():
    import subprocess

    script = ('import sys; sys.path.insert(0, sys.argv[1]); import h2_df_worker; '
              "assert 'trottertracks' not in sys.modules")
    subprocess.run([sys.executable, '-I', '-B', '-c', script, str(ROOT/'scripts/h2_df')], check=True)


def test_h2_price_cutover_retires_only_unstarted_superseded_work():
    from threading import Condition
    from run_rpe_hchain_round import retire_superseded_h2_price_readiness

    records = {job: {'request': {'preparation': dict(stage='compile', source={'commit': source})}}
               for job, source in [('old-unclaimed', 'old'), ('old-owned', 'old'), ('current', 'current'),
                                   ('fixed', 'fixed')]}
    row = dict(attempt_id='attempt', state='RUNNING')
    executor = SimpleNamespace(preparation_pending=records, state=SimpleNamespace(cv=Condition()),
                               store=SimpleNamespace(row=lambda job: row if job == 'old-owned' else None),
                               discard_pending_preparation=records.pop)
    settings = dict(provider_source={'commit': 'current'}, h2_frozen_plan_provider={'provider_source': {'commit': 'fixed'}})
    retire_superseded_h2_price_readiness(executor, settings)
    assert set(records) == {'old-owned', 'current', 'fixed'}


def test_h2_price_import_failure_retries_the_same_target_with_corrected_source(tmp_path):
    import run_rpe_hchain_preparation as preparation
    from trottertracks.rpe_q3_store import digest

    old, new = {'commit': 'old', 'files': {}}, {'commit': 'new', 'files': {}}
    job, attempt, key = 'prep-fixture', 'old-attempt', 'plan-hash'
    cell = dict(id='fixture', method='PR', q=4, R_outer=7)
    plan = dict(owner='H2', binding={}, scope=dict(system='H2', price_paths=8), h2_price_stopping=True,
                designs=[dict(anchors=[], holdout=cell)])
    request = preparation.preparation_request(plan, key, 'audit', [['fixture', 0]], source=old, assets={})
    request['preparation']['dependencies'] = []
    request['request_id'] = job
    sha = digest(request)
    row = dict(job_id=job, method='PREPARATION:audit', state='ACCEPTED', host_id='local', attempt_id=attempt,
               request=request, request_sha256=sha, completion_sha256='received')
    folder = tmp_path/'jobs'/row['method']/job
    folder.mkdir(parents=True)
    summary = "ModuleNotFoundError: No module named 'trottertracks'"
    outcome = dict(status='PREPARATION_FAILED', request_id=job, request_sha256=sha, source_manifest=old,
                   stage='audit', failure_summary=summary, artifacts={}, failure_diagnostic=dict(
                       phase='PROVIDER_RETURN', provider='HCHAIN_SCOPED', scientific_body_started=True,
                       returncode=1, signal=None))
    ended = dict(returncode=1, signal=None, automatic_retry=False)
    for name, value in {'LAUNCH': dict(host_id='local', attempt_id=attempt), 'OUTCOME': outcome,
                        'PROCESS_RETURN': ended, 'PREPARATION_RECEIPT': dict(ended, source=old,
                                                                         provider_session_drained=True)}.items():
        worker.write(folder/(name+'.json'), value)
    work = tmp_path/'worker'/job/attempt
    work.mkdir(parents=True)
    log = work/'PREPARATION_BODY.log'
    log.write_text('  File "/fixed/run_rpe_hchain_preparation.py", line 1, in main\n'
                   '  File "/fixed/h2_df_price_stopping.py", line 7, in <module>\n'
                   '    from trottertracks.rpe_hchain_adaptive_price import VALIDATION_Q, VALIDATION_TOLERANCE\n'
                   + summary + '\n')
    packet = tmp_path/'plan.json'
    worker.write(packet, plan)
    issued = []

    def submit(request, **options):
        issued.append((request, options))
        return 'successor'

    executor = SimpleNamespace(run_dir=tmp_path, store=SimpleNamespace(row=lambda _: row),
                               artifact_cache=SimpleNamespace(missing=lambda _: [], path=lambda _: packet,
                                                               read_verified_bytes=lambda _: packet.read_bytes()),
                               _user_stop_requested=lambda: False, state=SimpleNamespace(approved=True),
                               submit_preparation=submit)
    recovery = dict(failed_source='old', worker_dir=tmp_path/'worker', replacement_source=new)
    budgets = {'audit': 'UNLIMITED'}
    assert preparation.recover_failed_batch(executor, job, tmp_path, budgets) is None
    stopped = preparation.recover_failed_batch(executor, job, tmp_path, budgets, h2_bootstrap_recovery=recovery)
    assert stopped['job_id'] == 'successor'
    replacement, _ = issued[0]
    assert replacement['original_contract'] == request['original_contract']
    for name in ('command', 'inputs', 'outputs'):
        assert replacement['preparation'][name] == request['preparation'][name]
    assert replacement['preparation']['source'] == new
    assert replacement['preparation']['supersedes_preparation']['attempt_id'] == attempt
    assert digest(request) == sha
    executor.store.completed_preparation_retry = lambda *_: 'successor'
    for name in replacement['preparation']['outputs']:
        output = tmp_path / name
        output.parent.mkdir(exist_ok=True)
        output.touch()
    recovered = preparation.recover_failed_batch(executor, job, tmp_path, budgets, h2_bootstrap_recovery=recovery)
    assert recovered == {'status': 'PREPARATION_COMPLETE', 'job_id': 'successor', 'predecessor': job}
    log.write_text('  File "/fixed/h2_df_worker.py", line 1, in price\n' + log.read_text())
    assert preparation.recover_failed_batch(executor, job, tmp_path, budgets, h2_bootstrap_recovery=recovery) is None
    assert len(issued) == 1


def test_h2_price_admission_ranks_inside_validation_look_before_reserving(monkeypatch):
    import run_rpe_hchain_round as runner
    from trottertracks.rpe_q3_resources import hchain_price_workload_from_cells
    def cell(name, q, outer):
        return dict(id=name, method='PR',formula='2nd',prefix=0,q=q,R_outer=outer)
    slow=cell('slow',9,10000);fast=cell('fast',9,5);anchor=cell('anchor',1,1)
    plan=dict(h2_price_stopping=True,scope={'system':'H2','price_paths':8},designs=[
        dict(adaptive_status='WAITING_FOR_VALIDATION',holdout=slow,anchors=[]),
        dict(adaptive_status='WAITING_FOR_VALIDATION',holdout=fast,anchors=[])])
    source='fixed-worker'; settings={'provider_source':{'commit':source}}
    observations=[dict(host='local',completed=True,cpu_count=2,elapsed_seconds=t,
        workload=hchain_price_workload_from_cells(plan,'audit',source,[c]))
        for c,t in ((slow,500.),(fast,2.))]
    work={('audit','slow',0):slow,('audit','fast',31):fast,('compile','anchor',0):anchor}
    issued=[]
    monkeypatch.setattr(runner,'batch_definition',lambda _e,_p,b,*_:dict(request=b[0][1],budget='UNLIMITED',contract={}))
    executor=SimpleNamespace(_user_stop_requested=lambda:False,submit_preparation=lambda request,**_:issued.append(request['id']) or request['id'],
        distributed={'preparation_resource_observations':observations})
    seen,pending,requests=set(),set(),{}
    budgets={'audit':'UNLIMITED','compile':'UNLIMITED'}
    assert runner.submit_price_probes(executor,plan,work,settings,budgets,seen,pending,requests,None,pending_limit=1)
    assert issued==['fast']
    pending.clear()
    assert runner.submit_price_probes(executor,plan,work,settings,budgets,seen,pending,requests,None,pending_limit=1)
    assert issued==['fast','slow']
    pending.clear()
    assert not runner.submit_price_probes(executor,plan,work,settings,budgets,seen,pending,requests,None,pending_limit=1)
    assert issued==['fast','slow','anchor']
    assert hchain_price_workload_from_cells(plan,'audit',source,[fast])['peak_units']==54
    from run_rpe_hchain_preparation import leaves
    assert list(leaves(plan,'audit',[['fast',31]]))[0][1]==31
    # Scientific path validation remains in the fixed preparation transport.
    with pytest.raises(ValueError):list(leaves(plan,'audit',[['fast',32]]))
