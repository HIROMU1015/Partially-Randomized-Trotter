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


@pytest.mark.parametrize('nodes', [1, 2])
def test_h2_independent_pbs_profile(tmp_path, monkeypatch, nodes):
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
    plan.write_text(json.dumps(dict(scope=dict(system="H2", methods=["PR_DF"]), binding=dict(snapshot=sha),
                                    provider_files=backend.source_hashes(),
                                    provider_contract=dict(startup_source_files=[source.name]))))
    workers = [{'host_id': f'pbs-{index}'} for index in range(nodes)]
    template.write_text(json.dumps(dict(executor=dict(scheduler='concurrent', distributed={'pbs': {'workers': workers}}),
                                        max_new_q3_per_method=dict(PR_DF=1))))
    offline = dict(mode="independent", code_root="/synthetic/compute")
    settings.write_text(json.dumps(dict(offline, node_q3_cpu_learning=False)))
    profile = backend.deployment_profile(plan, tmp_path, template, settings)["hchain_profiles"]["H2"]
    assert profile["new_scoped_pbs_policy"] is True
    assert profile["scoped_deployment_input"] is True
    assert profile["hchain"]["pbs_nodes"] == nodes and profile["hchain"]["pbs_offline_search"] == offline
    settings.write_text("{}")
    with pytest.raises(ValueError, match="independent"):
        backend.deployment_profile(plan, tmp_path, template, settings)


def test_h2_profile_cli_can_build_the_fixed_deployment(tmp_path, monkeypatch):
    import prepare_hchain_exploratory_profile as common

    plan, settings, template = (tmp_path/name for name in ('plan.json', 'offline.json', 'round.json'))
    plan.write_text('{"owner": "fixed"}')
    template.write_text('{"executor": "fixture"}')
    inputs = {'pbs_offline_search': {'mode': 'independent'}}
    monkeypatch.setattr(backend, 'deployment_profile', lambda *_: {'hchain_profiles': {'H2': {'hchain': inputs}}})
    deployed = []
    monkeypatch.setattr(common, 'prepare_profile', lambda *args, **kwargs: deployed.append((args, kwargs)))
    monkeypatch.setattr(sys, 'argv', ['h2_scope_backend.py', '--profile-for-plan', str(plan),
        '--assets', str(tmp_path), '--round', str(template), '--pbs-settings', str(settings),
        '--output', str(tmp_path/'built'), '--remote-plan', '/pbs/PLAN.json', '--remote-transport', '/pbs/code',
        '--q3-python', '/pbs/python', '--preparation-python', '/pbs/preparation',
        '--preparation-openblas-core', 'HASWELL'])
    backend.main()
    assert deployed == [((inputs, {'executor': 'fixture'}, {'mode': 'independent'},
                          {'owner': 'fixed'}, tmp_path/'built', Path('/pbs/PLAN.json'), Path('/pbs/code')),
                         {'preparation_python': Path('/pbs/preparation'), 'preparation_openblas_core': 'HASWELL',
                          'q3_python': Path('/pbs/python')})]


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


@pytest.mark.parametrize("formula,prefix,M", [("2nd", 1, 0), ("2nd", 1, 2), ("4th", 0, 2), ("4th(m5_best)", 2, 2)])
def test_synthetic_preparation_and_prices(tmp_path, monkeypatch, formula, prefix, M):
    import rpe_hchain_q3 as q3
    import run_rpe_hchain_preparation as preparation
    from trottertracks.rpe_hchain_signal import LIVE_SIGNAL_STARTUP
    from trotterlib.rte import finite_rte_distribution

    ham, sector, _ = synthetic_input(tmp_path, monkeypatch)
    occupations = np.array([[i >> j & 1 for j in range(4)] for i in range(16)])
    occupied = sector.basis_indices[0]
    one = (occupations @ ham.one_body.diagonal()).real
    fragment = np.array([lam * (occupations @ g.diagonal()).real**2
                         for lam, g in zip(ham.lambdas, ham.g_matrices, strict=True)])
    scope = backend.read(ROOT / "scripts/h2_df/scope.json")
    scope.update(M=M, calibration_max_m=M, price_paths=1)
    if M:
        scope["horizons"] = [0, M]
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
    assert plan["signal_backend"] == dict(mode="auto", spectral_tail=False, shared_primitives=True,
                                         startup=dict(rule=LIVE_SIGNAL_STARTUP))
    assert set(plan["adaptive_kappa_mapper"]) == {str(prefix)}
    worker.write(tmp_path / "PLAN.json", plan)
    identity = preparation.run(plan, None, None, tmp_path, tmp_path, worker,
                               check_startup=True, check_full_startup=True)
    assert identity["status"] == "HCHAIN_STARTUP_IDENTITY_PASS"
    assert identity["restored_cases"] == (6 if M else 3)
    assert identity["schedules"]["signal"] == 3 * (M + 1)
    # The distributed stage may be the first writer in a fresh work directory.
    probe = next(cell for design in plan["designs"] for cell in design["anchors"] if cell["method"] == "PR")
    scratch = tmp_path / "fresh-worker"
    preparation.run(plan, "compile", [[probe["id"], 0]], tmp_path, scratch, worker, cpus=2)
    receipt_path = scratch / "prices" / (probe["id"] + "-0.json")
    assert entry.receipt_counts(plan, probe, receipt_path, 0)
    priced = worker.read_price(receipt_path)
    assert priced["pr_df_price_lowering"] == plan["pr_df_price_lowering"]
    legacy = worker.price(probe, 0, plan["price_cohort"])
    assert priced["seeds"] == legacy["seeds"] and priced["laws"] == legacy["laws"]
    (tmp_path / "signals").mkdir()
    for case in state.cases:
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
            preparation.run(plan, "signal", [[cell["id"], 0]], tmp_path, tmp_path, worker)
            saved = worker.read(tmp_path / "signals" / (cell["id"] + ".json"))
            assert saved["owner"] == plan["owner"] and saved["candidate"] == signal["candidate"]
            assert saved["signal_kernel"] in {"hchain_dense_v1", "hchain_state_vector_v1"}
            assert complex(**saved["signal"]["raw"]) == pytest.approx(expected, abs=2e-12)
            preparation.run(plan, "compile", [[cell["id"], 0]], tmp_path, tmp_path, worker)
    models, errors = entry.price_models(plan, tmp_path)
    assert not errors
    for case in plan["cases"]:
        prices, config, route = q3.prepared_case(entry, tmp_path, plan, case, models, interpreter=sys.executable)
        counts = list(range(1, case.get("M", scope["M"]) + 2))
        cost = sum(counts[p["m"]] * entry.exact(p["unit_price_RZ"]) for p in prices)
        request = dict(method=case["method"], configuration_id=case["id"], route=route, N_X=counts, N_Y=counts,
                       expected=dict(configuration_id=case["id"]), cost=backend.enc(cost))
        assert q3.request_inputs(request)[2] == counts
        common_prices, _, common_route = q3.prepared_case(
            entry, tmp_path, plan, case, models, interpreter=sys.executable, common_prices=True)
        assert common_prices == prices and common_route == route
        assert q3.request_inputs(dict(request, route=common_route)) == q3.request_inputs(request)
        assert [p["axis"] for p in prices] == ["X", "Y"] * len(counts)
        assert entry.read(Path(config["configuration"]))["spec"]["binding"] == state.binding
        signal_config, _ = q3.prepared_signals(entry, tmp_path, plan, case, interpreter=sys.executable)
        assert config["terminal_shot_minimum"] == signal_config["terminal_shot_minimum"] > 1
    (tmp_path / backend.SNAPSHOT).write_bytes(b"foreign")
    with pytest.raises(ValueError, match="checksum"):
        worker.startup(tmp_path, scope)


@pytest.mark.parametrize(('mode', 'spectral', 'kappa', 'kernel'), [
    ('state_vector', False, 1, 'hchain_state_vector_v1'),
    ('state_vector', True, 524288, 'hchain_state_vector_spectral_v1'),
    ('dense', True, 524288, 'hchain_spectral_taylor_tail_v1'),
])
def test_h2_shared_signal_primitives(tmp_path, monkeypatch, mode, spectral, kappa, kernel):
    import run_rpe_hchain_preparation as preparation
    from trottertracks.rpe_hchain_signal import SIGNAL_PRIMITIVES_FILE

    synthetic_input(tmp_path, monkeypatch, mixed=True)
    scope = backend.read(ROOT / 'scripts/h2_df/scope.json')
    scope.update(M=1, calibration_max_m=1, price_paths=1,
                 methods=dict(PR_DF=dict(formulas=['2nd'], prefixes=[1], width_over_h=[1], kappas=[kappa], K=2)))
    state = worker.startup(tmp_path, scope)
    monkeypatch.setattr(worker, 'STATE', state)
    plan = backend.fixed_plan(scope, state, signal_mode=mode, spectral_tail=spectral)
    cell = state.cases[0]['rounds'][-1]
    request = preparation.preparation_request(plan, '0'*64, 'signal', [[cell['id'], 0]],
                    source=dict(commit='a'*40, files=plan['provider_files']),
                    assets={'files': {backend.SNAPSHOT: backend.SNAPSHOT_SHA}})
    assert SIGNAL_PRIMITIVES_FILE in request['preparation']['required_adapter_files']
    expected = worker.signal(cell)['signal']['raw']
    preparation.run(plan, 'signal', [[cell['id'], 0]], tmp_path, tmp_path, worker)
    receipt = worker.read(tmp_path/'signals'/(cell['id']+'.json'))
    assert receipt['signal_kernel'] == kernel
    assert complex(**receipt['signal']['raw']) == pytest.approx(complex(**expected), abs=2e-9)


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


@pytest.mark.parametrize("horizons", [None, [8, 12]])
def test_h2_fleet_scope_preview_adaptation_and_resume(tmp_path, monkeypatch, horizons):
    from trottertracks import rpe_local0_search as central
    from trottertracks.rpe_hchain_adaptive_scope import AdaptiveCases
    from trottertracks.rpe_hchain_mapper import restore_worker_cases
    from trottertracks.rpe_pbs_offline import part_documents, pbs_units, prepare_plan
    from trottertracks.rpe_scaled_shots import allocation_menu
    from trottertracks.rpe_schedule_search import scoped_coarse_priorities
    from test_rpe_hchain_normal_entry import pool, transport
    import run_rpe_hchain_round as runner

    synthetic_input(tmp_path, monkeypatch)
    scope = backend.read(ROOT / "scripts/h2_df/scope.json")
    if horizons:
        scope['horizons'] = horizons
    state = worker.startup(tmp_path, scope)
    plan = backend.fixed_plan(scope, state)
    path = tmp_path / "PLAN.json"
    worker.write(path, plan)
    fixed_sha = hashlib.sha256(path.read_bytes()).hexdigest()
    settings = dict(plan=dict(path=str(path), sha256=fixed_sha), provider_root=str(ROOT),
                    provider_directory=backend.WORKER_DIR, provider_source=dict(commit="test", files=plan["provider_files"]),
                    assets=dict(controller_path=str(tmp_path), files={backend.SNAPSHOT: backend.SNAPSHOT_SHA}),
                    pbs_nodes=1, adaptive_kappa=True, adaptive_price_calibration=True, adaptive_kappa_planning=True)
    fixed = backend.read(path)
    priorities = scoped_coarse_priorities(fixed['cases'])
    assert set(priorities.values()) == {0, 1}
    assert runner.prioritize_scoped_cases(fixed, settings, unlimited=False)['exploration_priority'] == priorities
    offline = dict(mode="independent", code_root="/artificial/compute")
    settings["pbs_offline_search"] = offline
    pbs = pool(tmp_path)
    pbs["workers"] = pbs["workers"][:1]
    pbs["workers"][0]['profile'].update(dp_workers=7, task_cpu_count=8)
    template = tmp_path / "ROUND.json"
    central.write(template, dict(round_id='synthetic-h2',
                                 executor=dict(scheduler="concurrent", distributed=transport(pbs)),
                                 max_new_q3_per_method={m: 0 for m in scope["methods"]}))
    config = dict(state_directory=str(tmp_path / "state"), code_root=str(ROOT), python=sys.executable,
                  code_source="test", computation_source="test",
                  hchain_profiles={"H2": dict(entry="method", round=str(template), hchain=settings,
                                               new_scoped_pbs_policy=True)})
    preview = central.Gateway(config).handle(dict(action="preview", scope=dict(system="H2", widths_to_two=1)))
    assert preview["status"] == "PREVIEW" and not preview["started"]
    _, spec, canonical = central.resolve(central.request_service(config, {'scope': {'system': 'H2'}}),
                                         {'action': 'preview', 'scope': {'system': 'H2'}})
    assert spec['hchain']['exploratory_cost'] is True and spec['hchain']['matched_pr_price'] is True
    assert spec['hchain']['common_price_registration'] is True
    assert spec['hchain']['parallel_price_axes'] is True
    assert spec['hchain']['compressed_round_reports'] is True
    assert spec['hchain']['hex_report_integers'] is True
    transport_settings = spec['executor']['distributed']
    assert transport_settings['hchain_cas_inputs'] is True and transport_settings['hchain_compressed_proof'] is True
    assert 'node_q3_cpu_learning' not in spec['hchain']['pbs_offline_search']
    worker_profile = transport_settings['pbs']['workers'][0]['profile']
    assert worker_profile['dp_workers'] == 2 and 'task_cpu_count' not in worker_profile
    assert central.load(template)['executor']['distributed']['pbs']['workers'][0]['profile']['task_cpu_count'] == 8
    assert 'node_q3_cpu_learning' not in offline
    start_profile = dict(config['hchain_profiles']['H2'], release_worker_policy={
        'pbs_offline_search': dict(offline, node_q3_cpu_learning=False)})
    problem, start_spec, _ = central.resolve(start_profile, {
        'action': 'prepare', 'scope': {'system': 'H2'}})
    central.write(tmp_path/'PROBLEM.json', problem)
    central.write(tmp_path/'APPLIED_SCOPE.json', {'run_id': 'synthetic-h2', 'scope': {}})
    partition_settings = dict(start_spec['hchain']['pbs_offline_search'], interpreter=sys.executable,
                              source='a'*40, node_q3_cpu_learning=False)
    partition = prepare_plan(tmp_path, partition_settings, round_spec=start_spec)
    assert 'node_q3_cpu_learning' not in partition['settings']
    profile = start_spec['executor']['distributed']['pbs']['workers'][0]['profile']
    _, child = part_documents(partition, pbs_units(partition)[0], profile, tmp_path/'part')
    assert child['executor']['distributed']['local_worker']['q3_cpu_policy']['independent_auto'] is True
    assert child['hchain']['compressed_round_reports'] is True
    assert child['hchain']['hex_report_integers'] is True

    assert spec['max_steps_per_method'] is None
    assert preview['applied']['search']['max_steps_per_method'] is None
    older_profile = dict(config['hchain_profiles']['H2'], new_scoped_pbs_policy=False)
    _, unchanged, _ = central.resolve(older_profile, {'action': 'preview', 'scope': {'system': 'H2'}})
    assert 'hchain_cas_inputs' not in unchanged['executor']['distributed']
    unchanged_worker = unchanged['executor']['distributed']['pbs']['workers'][0]['profile']
    assert unchanged_worker['dp_workers'] == 7 and unchanged_worker['task_cpu_count'] == 8
    assert unchanged['max_steps_per_method'] == 100000
    assert 'common_price_registration' not in unchanged['hchain']
    assert 'parallel_price_axes' not in unchanged['hchain']
    assert 'compressed_round_reports' not in unchanged['hchain']
    assert 'hex_report_integers' not in unchanged['hchain']
    new_profile = config['hchain_profiles']['H2']
    central.write(template, dict(central.load(template), max_steps_per_method=72))
    problem, spec, _ = central.resolve(new_profile, {'action': 'preview', 'scope': {'system': 'H2'}})
    assert problem['search']['max_steps_per_method'] == spec['max_steps_per_method'] == 72
    problem, spec, _ = central.resolve(new_profile, {'action': 'prepare', 'scope': {
        'system': 'H2', 'stop': {'max_steps_per_method': 31}}})
    assert problem['search']['max_steps_per_method'] == spec['max_steps_per_method'] == 31
    assert canonical['q3_evaluation_policy'] == 'ADAPTIVE_BOUNDED_COUNT_SUPPORT_V2'
    assert canonical['pr_df_price_lowering'] == 'CONTROLLED_ZZ_CX_CRZ_CX_V1'
    shots = preview["applied"]["search"]["scaled_shots"]
    assert shots['M'] == (horizons or [12])
    menu = allocation_menu(12, shots)
    assert shots["adaptive_bounds"] and len(menu) == 29
    common = tuple(11 + 4 * (12 - m) for m in range(13) for _ in ('X', 'Y'))
    old_h2 = tuple(6 + 2 * (12 - m) for m in range(13) for _ in ('X', 'Y'))
    assert [alias['k'] for alias in menu[common] if alias['kind'] == 'GRID'] == [0]
    assert [alias['k'] for alias in menu[old_h2] if alias['kind'] == 'GRID'] == [-4]
    real_entry, real_worker = runner.load_provider(ROOT / backend.WORKER_DIR, plan["provider_contract"])
    assert (real_entry, real_worker) == (entry, worker)
    file = tmp_path / "adaptive.json"
    args = (plan, plan["cases"], worker, file, fixed_sha)
    adaptive = AdaptiveCases(*args)
    simulated = [dict(configuration_id=c["id"], minimum_status="GRID_MINIMUM_CONFIRMED",
                      best=dict(cost=10-backend.exact(c["kappa"]).numerator))
                 for c in adaptive.physical_cases if c["method"] == "PR_DF"]
    additional = adaptive.advance({"PR_DF": {"by_configuration": simulated}})
    assert len(adaptive.families) == 60 * len(shots['M'])
    assert any(backend.exact(c["kappa"]) == 8 for c in additional)
    restored = restore_worker_cases(dict(plan, adaptive_cases=additional), state, worker)
    assert restored == state.cases + additional
    assert {c['id'] for case in restored for c in case['rounds']} == {
        c['id'] for case in plan["cases"] + additional for c in case['rounds']}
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
                           preparation_hash=state.preparation_sources["1"], index=index,
                           pr_df_price_lowering=plan["pr_df_price_lowering"],
                           axes={"X": {"rz": base}, "Y": {"rz": base+2}})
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


def test_common_zz_lowering_keeps_control_phase_and_restores_builder():
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import Operator
    from trottertracks.rpe_hchain_price_lowering import controlled_zz
    from h2_df import h2_df_circuits as circuits

    original = circuits.QiskitDFRTEEventCircuitBuilder
    event = SimpleNamespace(unsigned_rotation_angle=.11)
    application = SimpleNamespace(role='rotation', diagonal_pauli_support=(0, 1))
    previous, revised = QuantumCircuit(3), QuantumCircuit(3)
    original._append_central_application(previous,event,application,controlled=True,ancilla_qubit=2)
    with controlled_zz(circuits):
        circuits.QiskitDFRTEEventCircuitBuilder._append_central_application(
            revised,event,application,controlled=True,ancilla_qubit=2)
    assert [gate.operation.name for gate in revised.data] == ['cx','crz','cx']
    assert np.allclose(Operator(previous).data, Operator(revised).data, rtol=0, atol=1e-14)
    assert circuits.QiskitDFRTEEventCircuitBuilder is original
