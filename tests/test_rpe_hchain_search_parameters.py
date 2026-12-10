"""Check shared PLAN selection and regeneration without numerical startup."""
from copy import deepcopy
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'src'), str(ROOT/'scripts')]

from trottertracks import rpe_hchain_schedule as schedule
from prepare_h4_scoped_pbs import SCOPED_BATCH_SIZES
from prepare_hchain_exploratory_profile import with_search_parameters
from trottertracks.rpe_hchain_scope import apply_new_scoped_pbs_policy, pin_scoped_pbs_runtime
from trottertracks.rpe_pbs_offline import FIXED_H68_PROVIDER
from trottertracks.rpe_hchain_search_parameters import configure
from trottertracks.rpe_q3_resources import runtime_cpu_footprint
from trottertracks.rpe_scaled_shots import scope_coverage


def base_scope(system):
    return dict(system=system, M=12, h='0.1', calibration_max_m=5, price_paths=8,
                methods=dict(FULL_PF=dict(formulas=['2nd'], width_over_h=[1]),
                             PR_DF=dict(formulas=['2nd'], prefixes=[1],
                                        width_over_h=[1], kappas=[1, 2, 4], K=2)),
                scaled_shots=dict(grid=dict(min_k=-12, max_k=16, divisor=4), adaptive_bounds=True))


def test_new_profile_can_share_preparation_python_without_changing_q3_or_blas():
    scoped = dict(provider='HCHAIN_SCOPED', stage='signal',
                  profile=dict(interpreter='/pbs/old/bin/python', openblas_coretype='HASWELL'))
    legacy = dict(provider='PF_SIGNAL', stage='signal', profile=dict(interpreter='/pbs/legacy/bin/python'))
    profile = dict(interpreter='/pbs/q3/bin/python', preparation_profiles=[scoped, legacy])
    distributed = dict(pbs=dict(workers=[dict(host_id='worker', profile=profile)]))

    pin_scoped_pbs_runtime(distributed, Path('/pbs/new'), {'commit': 'prep'}, {'commit': 'q3'},
                           preparation_python=Path('/pbs/common/bin/python'))
    assert scoped['profile']['interpreter'] == '/pbs/common/bin/python'
    assert scoped['profile']['openblas_coretype'] == 'HASWELL'
    assert legacy['profile']['interpreter'] == '/pbs/legacy/bin/python'
    assert profile['interpreter'] == '/pbs/q3/bin/python'
    assert distributed['preparation_profiles']['worker'] == profile

    pin_scoped_pbs_runtime(distributed, Path('/pbs/new'), {'commit': 'prep'}, {'commit': 'q3'},
                           q3_python=Path('/pbs/unified/bin/python'))
    assert profile['interpreter'] == '/pbs/unified/bin/python'
    assert distributed['preparation_profiles']['worker']['interpreter'] == profile['interpreter']
    assert scoped['profile']['interpreter'] == '/pbs/common/bin/python'
    assert scoped['profile']['openblas_coretype'] == 'HASWELL'
    assert legacy['profile']['interpreter'] == '/pbs/legacy/bin/python'
    with pytest.raises(ValueError, match='Q3 Python must be an absolute'):
        pin_scoped_pbs_runtime(distributed, Path('/pbs/new'), {'commit': 'prep'}, {'commit': 'q3'},
                               q3_python=Path('relative/python'))


def test_legacy_h2_mk_plan_keeps_all_fixed_case_ids_including_the_longest():
    from trottertracks.rpe_hchain_mapper import shorter_case

    scope = base_scope('H2')
    scope['M'] = 2
    scope['calibration_max_m'] = 2
    scope['scaled_shots'].update(M=[0, 1, 2], adaptive_bounds=False, h2_mk_expansion=True)
    binding = dict(system='H2', rank=3)
    cases = [schedule.bind_rounds(scope, case, binding, 1 if case['method']=='PR_DF' else None)
             for case in schedule.case_rows(scope, binding['rank'])]
    old = dict(scope=scope, binding=binding, owner='legacy', designs=[],
               cases=[shorter_case(case, M, binding, schedule.digest) for case in cases for M in (0,1,2)],
               adaptive_kappa_mapper={'1': '1'})

    migrated = with_search_parameters(old, {})
    assert migrated['scope']['horizons'] == [0, 1, 2]
    assert migrated['scope']['scaled_shots']['adaptive_bounds'] is True
    assert 'h2_mk_expansion' not in migrated['scope']['scaled_shots']
    assert migrated['cases'] == old['cases']
    assert old['scope']['scaled_shots']['h2_mk_expansion'] is True


def test_h4_legacy_template_converts_each_new_worker(tmp_path, monkeypatch):
    import prepare_h4_scoped_pbs as builder
    from test_rpe_hchain_normal_entry import pool, transport

    pbs = pool(tmp_path)
    for count, worker in enumerate(pbs['workers'], 2):
        worker['profile']['preparation_profiles'] = [
            dict(stage='compile', provider='DF_CALIBRATION', profile=dict(task_cpu_count=count))]
    old = dict(executor=dict(distributed={'preparation': {'budgets': {'compile': 11}}}),
               max_new_q3_per_method={'PR_DF': 19})
    placement = dict(executor=dict(distributed=transport(pbs)))
    monkeypatch.setattr(builder, 'source_manifest', lambda commit, files: dict(commit=commit, files={}))
    result = builder.round_template({'round': old}, dict(commit='b'*40, files={}), Path('/pbs/code'),
                                    Path('/pbs/assets'), pbs_round=placement)
    distributed = result['executor']['distributed']
    assert result['max_new_q3_per_method'] == old['max_new_q3_per_method']
    assert distributed['preparation']['budgets'] == {'compile': 11}
    assert distributed['preparation_provider_hosts']['HCHAIN_SCOPED'] == [w['host_id'] for w in pbs['workers']]
    for count, worker in enumerate(distributed['pbs']['workers'], 2):
        compile_rule = next(rule for rule in worker['profile']['preparation_profiles'] if rule['stage'] == 'compile')
        assert compile_rule['provider'] == 'HCHAIN_SCOPED' and compile_rule['profile']['task_cpu_count'] == count
        assert compile_rule['profile']['host_id'] == worker['host_id']


@pytest.mark.parametrize('system', ['H2', 'H4', 'H6', 'H8'])
def test_molecule_independent_search_choices(system):
    original = base_scope(system)
    original.update(maximum_kappa=64, exploration_order='coarse_then_intermediate')
    saved = deepcopy(original)
    parameters = dict(M=[8, 0], scaled_shots=dict(grid=dict(max_k=19)),
                      methods=dict(PR_DF=dict(formulas=['2nd', '4th', '4th(m5_best)'], K=[2])))
    scope = configure(original, parameters)
    assert scope['M'] == 8 and scope['horizons'] == [0, 8]
    assert scope['calibration_max_m'] == 5
    assert scope['scaled_shots'] == dict(grid=dict(min_k=-12, max_k=19, divisor=4), adaptive_bounds=True)
    assert scope['methods']['FULL_PF'] == original['methods']['FULL_PF']
    rows = list(schedule.case_rows(scope, 3))
    assert {row['formula'] for row in rows if row['method'] == 'PR_DF'} == set(parameters['methods']['PR_DF']['formulas'])
    assert {row['K'] for row in rows if row['method'] == 'PR_DF'} == {2}
    assert 'maximum_kappa' not in scope and 'exploration_order' not in scope
    assert original == saved
    assert configure(original, dict(scaled_shots=dict(grid={'max_k': 20}, adaptive_bounds=True)))['scaled_shots']['adaptive_bounds']


@pytest.mark.parametrize('system', ['H2', 'H4', 'H6', 'H8'])
def test_new_step_cap_is_applied_to_widths_the_frozen_provider_reads(system):
    original = base_scope(system)
    original['methods']['TRUNCATED_PF'] = dict(formulas=['2nd'], prefixes=[1], width_over_h=[1])
    for method in original['methods'].values():
        method['width_over_h'] = [1, 20, 32, 40]
    scope = configure(original, {})
    assert scope['requested_step_cap'] == '2'
    assert original['methods']['FULL_PF']['width_over_h'] == [1, 20, 32, 40]
    # H6/H8's pinned mapper reads the widths and ignores the cap field.
    uncapped_mapper_scope = {key: value for key, value in scope.items() if key != 'requested_step_cap'}
    for rule in scope['methods'].values():
        assert list(map(schedule.exact, rule['width_over_h'])) == [1, 20]
    for case in schedule.case_rows(scope, 3):
        capped = list(schedule.rounds(scope, case, 1))
        assert capped == list(schedule.rounds(uncapped_mapper_scope, case, 1))
        assert all(schedule.exact(cell['actual_step']) <= 2 for cell in capped)


def test_provider_schedule_loads_from_its_own_fixed_source(tmp_path):
    from importlib import import_module
    from runpy import run_path

    relative_shim = Path('scripts/h2_df/h2_df_schedule.py')
    relative_schedule = Path('src/trottertracks/rpe_hchain_schedule.py')
    for relative in (relative_shim, relative_schedule):
        (tmp_path/relative).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path/relative).write_bytes((ROOT/relative).read_bytes())
    with (tmp_path/relative_schedule).open('a') as provider_file:
        provider_file.write('\nFORMULAS["2nd"] = 2\n')
    fixed = run_path(str(tmp_path/relative_shim))
    assert fixed['FORMULAS']['2nd'] == 2 and schedule.FORMULAS['2nd'] == 1
    assert import_module(fixed['calibration_design'].__module__).FORMULAS == fixed['FORMULAS']


def test_profile_regenerates_schedule_after_step_cap_changes():
    scope = base_scope('H4')
    scope['methods'] = {'FULL_PF': dict(formulas=['2nd'], width_over_h=[20])}
    scope['requested_step_cap'] = '1'
    binding = dict(system='H4', rank=3)
    case, = schedule.case_rows(scope, 3)
    case['rounds'] = list(schedule.rounds(scope, case))
    case['id'] = schedule.digest(dict(binding=binding, case=case))
    original = dict(scope=scope, binding=binding, owner='original', cases=[case], designs=[])
    revised = with_search_parameters(original, {})
    assert revised['scope']['requested_step_cap'] == '2'
    assert revised['cases'][0]['id'] != case['id']
    assert max(schedule.exact(cell['actual_step']) for cell in case['rounds']) <= 1
    assert 1 < max(schedule.exact(cell['actual_step']) for cell in revised['cases'][0]['rounds']) <= 2


@pytest.mark.parametrize('system', ['H4', 'H6', 'H8'])
def test_new_profile_defaults_extend_grid_without_inheriting_kappa_limit(system):
    scope = base_scope(system)
    scope['maximum_kappa'] = 64
    scope['scaled_shots'].pop('adaptive_bounds')
    original = dict(scope=scope, owner='original', cases=[], designs=[])
    revised = with_search_parameters(original, {})
    assert revised['scope']['scaled_shots']['adaptive_bounds'] is True
    assert 'maximum_kappa' not in revised['scope']
    assert revised['cases'] == original['cases'] and revised['designs'] == original['designs']
    assert original['scope']['maximum_kappa'] == 64
    assert not configure(scope, {'scaled_shots': {'adaptive_bounds': False}})['scaled_shots']['adaptive_bounds']


@pytest.mark.parametrize(('system', 'choices', 'error'), [
    ('H8', dict(M=13), 'Unsupported M'),
    ('H6', dict(M=[8, 8]), 'distinct'),
    ('H6', dict(scaled_shots=dict(grid=dict(min_k=19))), 'min_k <= max_k'),
    ('H4', dict(methods=dict(PR_DF=dict(K=[2, 8]))), 'New PR-DF searches use K=2'),
    ('H4', dict(methods=dict(PR_DF=dict(K=True))), 'New PR-DF searches use K=2'),
    ('H6', dict(methods=dict(FULL_PF=dict(K=2))), 'Unsupported search parameters for FULL_PF'),
    ('H8', dict(methods=dict(PR_DF=dict(formulas=['Yoshida']))), 'Choose distinct product formulas'),
])
def test_invalid_search_choices_fail_before_startup(system, choices, error):
    contract = {'pr_df_taylor_orders': [2, 4, 6]} if system == 'H4' else None
    with pytest.raises(ValueError, match=error):
        configure(base_scope(system), choices, contract=contract)


@pytest.mark.parametrize('system', ['H2', 'H4', 'H6', 'H8'])
def test_new_plan_uses_k2_with_a_compatible_fixed_provider(system):
    scope = base_scope(system)
    scope['methods']['PR_DF']['K'] = [2, 4, 6]
    assert configure(scope, {}, contract={'pr_df_taylor_orders': [2, 4, 6]})['methods']['PR_DF']['K'] == 2
    assert scope['methods']['PR_DF']['K'] == [2, 4, 6]
    with pytest.raises(ValueError, match='New PR-DF searches use K=2'):
        configure(scope, {'methods': {'PR_DF': {'K':8}}})
    with pytest.raises(ValueError, match='does not support K=2'):
        configure(scope, {}, contract={'pr_df_taylor_orders': [4, 6]})


@pytest.mark.parametrize('previous_width,cpu_count,initial_width', [(2, 96, 2), (7, 96, 2), (16, 96, 2), (1, 1, 1)])
def test_scoped_pbs_policy_preserves_workload_sizes_and_uses_dynamic_q3(previous_width, cpu_count, initial_width):
    measurements = {'fixed': [{'task_cpu_count': 2}]}
    profile = dict(dp_workers=previous_width, task_cpu_count=previous_width+1,
                  q3_cpu_policy=dict(classes={'FULL_PF:4': 4}, from_dp_workers=previous_width,
                  measurements=measurements), storage_limit=dict(limit_bytes=5000, roots=['/fixed/runs']),
                  slot_policy=dict(resource_limits=dict(cpu_count=cpu_count)),
                  preparation_profiles=[
        dict(provider='HCHAIN_SCOPED', stage=stage, profile=dict(task_cpu_count=1))
        for stage in SCOPED_BATCH_SIZES])
    profile['preparation_profiles'].append(dict(provider='PF_SIGNALS', profile=dict(task_cpu_count=8)))
    sizing = {'q3_startup_memory_bytes_per_task': 252 * 1024**3, 'per_task_resources': True}
    configured = {'pbs_live_headroom_scheduling': False, 'pbs': {'offline_controller_supply': {'live_ready_refill': False}}}
    distributed = dict(pbs=dict(remote_root='/fixed/runs', workers=[dict(host_id='node', profile=profile)],
                               allocation_sizing=sizing), preparation_profiles={'node': configured},
                       controller_queue_first=False, live_ready_refill=False, ready_queue_waves=1)
    offline = dict(mode='independent', memory_bytes_per_task=123, node_q3_cpu_learning=False)
    apply_new_scoped_pbs_policy(distributed, offline, 'H2')
    assert distributed['hchain_cas_inputs'] is True and distributed['hchain_compressed_proof'] is True
    assert distributed['hchain_zstd_proof'] is True and distributed['publication_check_index'] is True
    assert distributed['hchain_hexz_proof'] is True
    assert all(distributed[key] is True for key in (
        'work_conserving_search', 'pbs_ready_buffer', 'pbs_q3_memory_backfill', 'common_preparation_priority',
        'finish_small_scaled_points'))
    assert profile['storage_limit'] == dict(limit_bytes=100 * 1024**3, roots=['/fixed/runs/molecules/H2'],
        reclaim_start_bytes=40 * 1024**3, reclaim_target_bytes=35 * 1024**3,
        cleanup_on_completion=True, reclaim_ended_provider_sources=True,
        sample_path='/fixed/runs/operational-launchers/storage-limits/usage.json')
    assert sizing == {'per_task_resources': True}
    assert profile['pbs_live_headroom_scheduling'] is True
    assert configured == {'pbs_live_headroom_scheduling': True, 'pbs': {}}
    assert distributed['controller_queue_first'] is True and distributed['live_ready_refill'] is True
    assert distributed['ready_queue_waves'] == 2
    profile['storage_limit']['sample_path'] = '/fixed/existing/usage.json'
    profile['storage_limit']['cleanup_on_completion'] = False
    profile['storage_limit']['reclaim_ended_provider_sources'] = False
    profile['pbs_live_headroom_scheduling'] = False
    sizing['q3_startup_memory_bytes_per_task'] = 160 * 1024**3
    apply_new_scoped_pbs_policy(distributed, offline, 'H2')
    assert sizing == {'per_task_resources': True}
    assert profile['storage_limit']['sample_path'] == '/fixed/existing/usage.json'
    assert profile['storage_limit']['cleanup_on_completion'] and profile['storage_limit']['reclaim_ended_provider_sources']
    assert profile['pbs_live_headroom_scheduling'] is True
    assert offline == dict(mode='independent', memory_bytes_per_task=123)
    assert profile['dp_workers'] == initial_width and profile['q3_cpu_policy'] == {'measurements': measurements}
    assert 'task_cpu_count' not in profile
    assert runtime_cpu_footprint(profile) == initial_width
    assert [rule['profile']['task_cpu_count'] for rule in profile['preparation_profiles']] == [1, 1, 1, 8]


def test_coverage_distinguishes_selected_taylor_orders():
    scope = base_scope('H4')
    scope['methods']['PR_DF']['K'] = [2, 4]  # Saved PLANs retain their declared orders.
    rows = [dict(M=12, configuration_id='seed', configuration=dict(formula='2nd', K=2))]
    assert scope_coverage(scope['methods']['PR_DF'], [12], rows)['missing_sample'] == [
        dict(M=12, formula='2nd', K=4)]


@pytest.mark.parametrize('system,rank', [('H6', 19), ('H8', 28)])
def test_fixed_h68_recreates_leaf_and_case_identities(system, rank):
    binding = dict(system=system, rank=rank, hamiltonian='synthetic')
    old = dict(scope=base_scope(system), binding=binding, owner='original', compiler='fixed',
               adaptive_kappa_mapper={'1': schedule.enc('0.9')}, cases=[], designs=[],
               continued_from={'owner': 'older'}, exploration_priority={'old': 0})
    original = deepcopy(old)
    choices = dict(M=[3, 6], methods=dict(FULL_PF=dict(formulas=['4th']),
                                     PR_DF=dict(formulas=['4th', '4th(m5_best)'], K=2)))
    provider = dict(provider_source=dict(commit=FIXED_H68_PROVIDER))
    result = with_search_parameters(old, choices, provider_settings=provider)
    assert old == original
    assert result['owner'] != old['owner'] and result['price_cohort'] == 'H6_SCOPE_original'
    assert result['binding'] == binding and result['compiler'] == 'fixed'
    assert 'continued_from' not in result and 'exploration_priority' not in result
    assert len(result['cases']) == 14
    full = {}
    for row in result['cases']:
        key = row['method'], row['formula'], row['K'], str(row['kappa'])
        horizon = row.get('M', 6)
        assert [cell['m'] for cell in row['rounds']] == list(range(horizon + 1))
        if horizon == 6:
            full[key] = row['rounds']
        else:
            assert row['rounds'] == full[key][:horizon + 1]
        assert row['id'] == schedule.digest(dict(binding=binding, case={k: v for k, v in row.items() if k != 'id'}))
        if row['method'] == 'PR_DF':
            assert min(cell['R_outer'] for cell in row['rounds']) >= schedule.FORMULAS[row['formula']]
    assert result['designs'] == list(schedule.calibration_design(
        [row for row in result['cases'] if 'M' not in row], result['scope']).values())

    shot_only = with_search_parameters(old, {'scaled_shots': {'grid': {'max_k': 20}}})
    assert shot_only['cases'] == old['cases'] and shot_only['designs'] == old['designs']
    assert shot_only['owner'] != old['owner']
    with pytest.raises(ValueError, match='fixed exact PR-DF tail mapper'):
        with_search_parameters(dict(old, adaptive_kappa_mapper={}), choices)


@pytest.mark.parametrize('system', ['H2', 'H4', 'H6', 'H8'])
@pytest.mark.parametrize('nodes', [1, 2])
def test_fresh_fixed_profile_prepares_common_pbs_runtime(tmp_path, monkeypatch, system, nodes):
    import json
    from hashlib import sha256
    from subprocess import check_output

    import prepare_hchain_exploratory_profile as builder
    from test_rpe_hchain_normal_entry import fixed_scope, pool, transport

    plan, settings = fixed_scope(tmp_path)
    plan_path = Path(settings['plan']['path'])
    plan['scope']['system'] = plan['binding']['system'] = system
    plan_path.write_text(json.dumps(plan))
    settings['plan']['sha256'] = sha256(plan_path.read_bytes()).hexdigest()
    revision = check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    settings['provider_root'] = str(ROOT)
    settings['provider_source'] = dict(commit=revision, files={})
    settings['pbs_nodes'] = 1
    settings['case_ids'] = [plan['cases'][0]['id']]
    settings['case_exclusions'] = {
        case['id']: {'reason': 'OUTSIDE_REQUESTED_CASE_IDS'} for case in plan['cases'][1:]
    }
    pbs = pool(tmp_path)
    for worker in pbs['workers']:
        worker['profile']['pbs'] = dict(q3_storage_adapter={'legacy': True},
                                        offline_controller_overlay={'legacy': True})
        worker['profile']['preparation_profiles'] = [
            dict(stage=stage, provider='HCHAIN_SCOPED', source_commit='previous',
                 profile=dict(task_cpu_count=3, openblas_coretype='NEHALEM'))
            for stage in SCOPED_BATCH_SIZES]
    hosts = [worker['host_id'] for worker in pbs['workers']]
    template = dict(executor=dict(scheduler='concurrent', distributed=transport(pbs)),
                    max_new_q3_per_method=dict(FULL_PF=0), max_steps_per_method=7)
    offline = dict(mode='independent', code_root='/previous', source='previous')
    monkeypatch.setattr(builder, 'source_manifest',
                        lambda commit, names: dict(commit=commit, files={
                            name: sha256((ROOT/name).read_bytes()).hexdigest() for name in names}))
    payload = []
    monkeypatch.setattr(builder, 'build_payload', lambda *args, **kwargs: payload.append((args, kwargs)))

    round_path = tmp_path/'input-round.json'
    base = deepcopy(template)
    base['executor']['distributed']['pbs']['workers'] = pbs['workers'][:1]
    base['executor']['distributed']['preparation'] = {'budgets': {'signal': 2}}
    round_path.write_text(json.dumps(base))
    placement_path = tmp_path/'pbs-round.json'
    template['executor']['distributed']['pbs']['workers'] = pbs['workers'][:nodes]
    template['executor']['distributed']['preparation'] = {'budgets': {'signal': 5}}
    template['executor']['distributed']['preparation_provider_hosts'] = {'HCHAIN_SCOPED': hosts[:nodes]}
    placement_path.write_text(json.dumps(template))
    fixed_profile = tmp_path/'fixed-profile.json'
    from trottertracks.rpe_hchain_scope import new_scoped_pbs_profile, resolve

    fixed_profile.write_text(json.dumps({'hchain_profiles': {
        system: new_scoped_pbs_profile(round_path, settings, offline)}}))
    output = tmp_path/'launch'
    monkeypatch.setattr(sys, 'argv', ['prepare_hchain_exploratory_profile.py', '--fixed-profile', str(fixed_profile),
                                     '--output', str(output), '--remote-plan', '/pbs/PLAN.json',
                                     '--remote-transport', '/pbs/current', '--pbs-round-template', str(placement_path)])
    if nodes == 1:
        sys.argv.extend(['--preparation-python', '/pbs/prep/python', '--preparation-openblas-core', 'HASWELL'])
    builder.main()
    assert (output/'PLAN.json').read_bytes() == plan_path.read_bytes()
    profile = json.loads((output/'PROFILE.json').read_bytes())['hchain_profiles'][system]
    assert profile['new_scoped_pbs_policy'] is True
    assert profile['hchain']['provider_source'] == settings['provider_source']
    assert profile['hchain']['case_ids'] == settings['case_ids']
    assert profile['hchain']['case_exclusions'] == settings['case_exclusions']
    assert json.loads((output/'PREVIEW.json').read_bytes())['cases'] == len(settings['case_ids'])
    assert profile['hchain']['pbs_nodes'] == nodes
    assert profile['hchain']['pbs_offline_search']['code_root'] == '/pbs/current'
    assert profile['hchain']['pbs_offline_search']['source'] == revision
    assert offline['source'] == 'previous'
    template = json.loads((output/'ROUND.json').read_bytes())
    assert template['max_steps_per_method'] == 7
    distributed = template['executor']['distributed']
    assert distributed['preparation']['budgets'] == {'signal': 2}
    for row in distributed['pbs']['workers']:
        worker = row['profile']
        assert worker['adapter_root'] == '/pbs/current'
        assert 'q3_storage_adapter' not in worker['pbs'] and 'offline_controller_overlay' not in worker['pbs']
        for rule in worker['preparation_profiles']:
            assert rule['profile']['openblas_coretype'] == ('HASWELL' if nodes == 1 else 'NEHALEM')
            if nodes == 1:
                assert rule['profile']['interpreter'] == '/pbs/prep/python'
            assert rule['source_commit'] == revision
            assert rule['profile']['task_cpu_count'] == 3
            assert rule['profile']['preparation_sources'][revision] == '/pbs/current'
    assert payload[0][0][2] == dict(worker_root='/pbs/current', worker_source=revision)
    _, selected, _ = resolve(profile, dict(action='preview', scope=dict(system=system)))
    assert selected['hchain']['common_price_registration'] is True
    assert selected['hchain']['openblas_coretype'] == ('HASWELL' if nodes == 1 else 'NEHALEM')
    profile['release_worker_policy'] = {'pbs_q3_cpu_policies': {host: {} for host in hosts[:nodes]},
        'pbs_q3_memory_learning': {'preferred_methods_by_host': {host: ['FULL_PF'] for host in hosts[:nodes]}}}
    reservation = {'action': 'preview', 'scope': {'system': system, 'pbs_reservations': {hosts[0]: 'fixture'}}}
    _, selected, _ = resolve(profile, reservation)
    assert selected['hchain']['pbs_nodes'] == 1
    distributed = selected['executor']['distributed']
    assert distributed['preparation_provider_hosts'] == {'HCHAIN_SCOPED': [hosts[0]]}
    assert distributed['pbs']['q3_memory_learning']['preferred_methods_by_host'] == {hosts[0]: ['FULL_PF']}
