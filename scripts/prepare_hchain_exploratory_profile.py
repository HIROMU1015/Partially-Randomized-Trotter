"""Prepare a shared exploration profile from a fixed independent PBS PLAN locally."""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

from rpe_pbs_file_assignment import encode
from rpe_pbs_rollout_stage import build_payload, file_sha
from prepare_h4_scoped_pbs import (PREPARATION, Q3, prepare as prepare_width_predecessor,
                                  source_manifest)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))

from trottertracks import rpe_hchain_scope as scope
from trottertracks.rpe_hchain_mapper import adapter_capability_files, horizon_cases
from trottertracks.rpe_hchain_schedule import bind_rounds, calibration_design, case_rows, digest, exact
from trottertracks.rpe_hchain_price_lowering import exploratory_plan
from trottertracks.rpe_hchain_preparation_validation import (bind_plan, legacy_preparation_declarations,
                                                           legacy_signal_phase_cache_policy)
from trottertracks.rpe_hchain_search_parameters import MAX_STEP, configure
from trottertracks.rpe_hchain_signal import (DEFAULT_SIGNAL_BACKEND, LIVE_SIGNAL_STARTUP, SIGNAL_MODES,
                                             declared_signal_backend, fixed_raw_signal)
from trottertracks.rpe_kappa_schedule import _frac
from trottertracks.rpe_q3_evaluation import archived_provider_contract
from trottertracks.rpe_pbs_offline import uses_fixed_h68_provider
from trottertracks.rpe_schedule_search import scoped_coarse_priorities


def with_search_parameters(plan, choices, *, provider_settings=None):
    fixed = plan['scope']
    base = fixed
    if fixed['system'] == 'H2' and fixed['scaled_shots'].get('h2_mk_expansion') is True:
        # The old grid used its own shot formula and put the selected horizons
        # in scaled_shots.M. Keep the horizons for this new PLAN. The stored
        # PLAN and its evaluated allocations retain the original rule.
        base = deepcopy(fixed)
        shots = base['scaled_shots']
        shots.pop('h2_mk_expansion')
        horizons = shots.pop('M')
        shots['adaptive_bounds'] = True
        base['explicit_horizon_ids'] = True
        choices = dict({'M': horizons}, **choices)
    parameters = configure(base, choices, contract=plan.get('provider_contract'))
    if parameters == fixed:
        return plan
    owner = plan['owner']
    system = fixed['system']
    cohort_system = 'H6' if system in ('H6', 'H8') else system
    scope_owner = hashlib.sha256(encode(dict(base_plan_owner=owner, scope=parameters))).hexdigest()
    revised = dict(plan, scope=parameters,
                   owner=scope_owner,
                   price_cohort=plan.get('price_cohort', f'{cohort_system}_SCOPE_{owner}'))
    revised.pop('continued_from', None)
    old_methods = deepcopy(fixed['methods'])
    if pr := old_methods.get('PR_DF'):
        if pr.get('K', 2) in (2, [2]):
            pr['K'] = 2
    same_geometry = (all(parameters.get(key) == fixed.get(key) for key in ('M', 'horizons'))
                     and parameters['methods'] == old_methods)
    if same_geometry and _frac(fixed.get('requested_step_cap', MAX_STEP)) == MAX_STEP:
        return revised
    if provider_settings is not None and not (
            uses_fixed_h68_provider(provider_settings, system)
            or system in ('H2', 'H4') and provider_settings.get('provider_directory') == 'scripts/h2_df'):
        raise ValueError('Search parameter selection needs a supported fixed scoped provider')
    contract = plan.get('provider_contract') or {}
    if (contract.get('pr_df_signal_recipe') and not contract.get('h4_scoped_pr_df_requests')
            and 'PR_DF' in parameters['methods']):
        raise ValueError('Changing an H4 PR-DF schedule requires a scoped prefix input index')
    mapping = plan.get('adaptive_kappa_mapper', {})
    cases = []
    binding = plan['binding']
    for case in case_rows(parameters, binding['rank']):
        tail = None
        if case['method'] == 'PR_DF':
            prefix = str(case['prefix'])
            if prefix not in mapping:
                raise ValueError(f'A fixed exact PR-DF tail mapper is required for prefix {prefix}')
            tail = exact(mapping[prefix])
        cases.append(bind_rounds(parameters, case, binding, tail))
    revised.update(cases=horizon_cases(parameters, cases, binding, digest),
                   designs=list(calibration_design(cases, parameters).values()))
    revised.pop('exploration_priority', None)
    return revised


def prepare(prior, directory, remote_plan, remote_transport, *, search_parameters=None,
            signal_mode=None, spectral_tail=None, early_signal=False, preparation_python=None,
            preparation_openblas_core=None, q3_python=None, pbs_operating_round=None, pbs_round=None,
            q3_history=None):
    old = prior['round']
    original = old['hchain']
    _, plan = scope.fixed_plan(original)
    legacy_h2_grid = plan['scope']['system'] == 'H2' and plan['scope']['scaled_shots'].get('h2_mk_expansion') is True
    legacy_owner = plan['owner']
    system = plan['scope']['system']
    if prior['settings']['mode'] != 'independent':
        raise ValueError('Use a fixed independent PBS PLAN')
    if not remote_plan.is_absolute() or not remote_transport.is_absolute():
        raise ValueError('Use absolute compute-node paths')
    plan_path = directory/'PLAN.json'
    if search_parameters is not None and plan_path.exists():
        raise FileExistsError(plan_path)
    provider_directory = (plan.get('provider_contract') or {}).get('provider_directory')
    if provider_directory:
        original = dict(original, provider_directory=provider_directory)
    scope.provider_root(original)
    plan = with_search_parameters(plan, {} if search_parameters is None else search_parameters,
                                  provider_settings=original)
    if legacy_h2_grid and 'case_ids' in original:
        ids = {case['id'] for case in plan['cases']}
        if not set(original['case_ids']) <= ids:
            raise ValueError('The new H2 PLAN must preserve the fixed selection of historical candidates')
    if legacy_h2_grid:
        # The old H2 provider expects its historical grid during startup.
        # Bind the successor to the current H2 provider using the same
        # snapshot, physical schedules and compiler identity.
        from h2_df.h2_scope_backend import SNAPSHOT, SNAPSHOT_SHA, SOURCE_FILES, WORKER_DIR

        if (plan['binding']['snapshot'] != SNAPSHOT_SHA
                or original['assets']['files'].get(SNAPSHOT) != SNAPSHOT_SHA):
            raise ValueError('The H2 successor requires the published fixed snapshot')
        revision = subprocess.check_output(['git','rev-parse','HEAD'], cwd=ROOT, text=True).strip()
        source = source_manifest(revision, SOURCE_FILES)
        common_contract = dict(plan['provider_contract'], startup_source_files=SOURCE_FILES)
        plan.update(provider_files=source['files'], provider_contract=common_contract,
                    h2_q3_predecessor=dict(plan_sha256=original['plan']['sha256'], owner=legacy_owner))
        old = deepcopy(old)
        distributed = old['executor']['distributed']
        # The predecessor is an effective compute-node ROUND. Its live host
        # documents and local cache paths do not belong to a fresh RUN.
        for key in ('host_admission', 'host_eligibility', 'independent_local_search',
                    'exclusive_non_pbs_hosts', 'local_prior_artifact_caches',
                    'q3_incumbent_leverage_methods'):
            distributed.pop(key, None)
        distributed.update(computation_root=str(remote_transport), computation_source=revision)
        for worker in distributed['pbs']['workers']:
            profile = worker['profile']
            profile['preparation_profiles'] = [rule for rule in profile['preparation_profiles']
                if rule['provider'] != 'HCHAIN_SCOPED' or rule.get('source_commit') == original['provider_source']['commit']]
        original = dict(original, provider_root=str(ROOT), provider_directory=WORKER_DIR, provider_source=source)
    plan = bind_plan(exploratory_plan(plan))
    if q3_history is not None:
        if (not isinstance(q3_history, list) or not q3_history or any(not isinstance(ref, dict)
                or not Path(ref.get('session_directory', '')).is_absolute() or not ref.get('package')
                for ref in q3_history)):
            raise ValueError('Use ended PBS session and package references for Q3 history')
        if not legacy_h2_grid:
            # A PLAN migrated from the old H2 grid keeps that grid's
            # declaration. Its history then remains readable in a later
            # PLAN, alongside the history of the migrated PLAN itself.
            plan['q3_predecessor'] = dict(plan_sha256=original['plan']['sha256'], owner=legacy_owner)
        original = dict(original, pbs_q3_predecessors=q3_history)
    plan.update(terminal_shot_floor=True, refine_price_uncertainty=True, matched_pr_all_formulas=True)
    plan['exploration_priority'] = scoped_coarse_priorities(plan['cases'])
    fixed_h68 = uses_fixed_h68_provider(original, system)
    if fixed_h68:
        plan = dict(plan, **legacy_preparation_declarations(plan))
        if 'provider_contract' not in plan:
            contract = archived_provider_contract(plan['binding'])
            if contract is None:
                raise ValueError('Fixed provider binding has no archived contract')
            plan['provider_contract'] = contract
    primitives = original.get('provider_directory', 'scripts/h6_fixed_run') + '/h8_scope_backend.py'
    contract = plan.get('provider_contract') or {}
    h2_primitives = contract.get('worker_module') == 'h2_df_worker'
    raw_signals = fixed_raw_signal(plan)
    scoped_raw = raw_signals and (not contract.get('pr_df_signal_recipe') or contract.get('h4_scoped_pr_df_requests'))
    # Retained Q3 requires the exact signal policy of the predecessor PLAN.
    live_signal = q3_history is None and (early_signal or h2_primitives or fixed_h68 or scoped_raw)
    retain_fixed_h68_signal = q3_history is not None and fixed_h68
    if retain_fixed_h68_signal and (signal_mode is not None or spectral_tail is not None or early_signal):
        raise ValueError('Saved PBS Q3 history requires the original signal policy')
    if not retain_fixed_h68_signal and (
            'signal_backend' in plan or early_signal or raw_signals
            or primitives in original['provider_source']['files'] or (h2_primitives and q3_history is None)
            or signal_mode is not None or spectral_tail is not None):
        policy = dict(plan.get('signal_backend', DEFAULT_SIGNAL_BACKEND))
        if signal_mode is not None:
            policy['mode'] = signal_mode
        if spectral_tail is not None:
            policy['spectral_tail'] = spectral_tail
        if live_signal or (q3_history is None and (fixed_h68 or h2_primitives)):
            policy.pop('dense_only', None)
            policy['shared_primitives'] = True
        phase_policy = plan.get('signal_phase_cache_policy')
        if live_signal:
            policy['startup'] = dict(rule=LIVE_SIGNAL_STARTUP)
            policy.pop('manage_phase_cache', None)
            if ('signal_phase_cache_policy' not in contract
                    and (phase_policy is None or phase_policy == legacy_signal_phase_cache_policy(plan))):
                plan.pop('signal_phase_cache_policy', None)
        plan['signal_backend'] = policy
    # A predecessor supplies the PBS template. Its former search step limit
    # belongs to that RUN, while the new request can supply an explicit limit.
    old = {key: old[key] for key in ('executor', 'max_new_q3_per_method')}
    predecessor = dict(run_id=prior['run_id'], plan_sha256=hashlib.sha256(encode(prior)).hexdigest())
    return prepare_profile(original, old, prior['settings'], plan, directory, remote_plan, remote_transport,
                           predecessor=predecessor, preparation_python=preparation_python,
                           preparation_openblas_core=preparation_openblas_core, q3_python=q3_python,
                           pbs_operating_round=pbs_operating_round, pbs_round=pbs_round)


def prepare_profile(original, old, offline, plan, directory, remote_plan, remote_transport, *,
                    predecessor=None, preparation_python=None, preparation_openblas_core=None,
                    q3_python=None, pbs_operating_round=None, pbs_round=None):
    if offline.get('mode') != 'independent' or old['executor'].get('scheduler') != 'concurrent':
        raise ValueError('Use an independent PBS template with a concurrent executor')
    if not remote_plan.is_absolute() or not remote_transport.is_absolute():
        raise ValueError('Use absolute compute-node paths')
    system = plan['scope']['system']
    policy = declared_signal_backend(plan, original['provider_source'])
    directory.mkdir(parents=True)
    plan_path = directory/'PLAN.json'
    # New deployments of an already fixed PLAN retain the original bytes.
    raw = Path(original['plan']['path']).read_bytes() if predecessor is None else encode(plan)
    if predecessor is None and hashlib.sha256(raw).hexdigest() != original['plan']['sha256']:
        raise ValueError('Fixed PLAN differs from the registered input')
    plan_path.write_bytes(raw)
    commit = subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    contract = plan.get('provider_contract') or {}
    raw_signals = bool(contract.get('pr_df_signal_recipe') or contract.get('pf_signal_recipe'))
    adapter = source_manifest(commit, (*PREPARATION, *adapter_capability_files(
        ROOT, mapper=True, price=True, price_policy=True, h4_raw=raw_signals, lowering=True, validate=True,
        signal_backend=policy is not None, early_signal=policy is not None and 'startup' in policy,
        shared_signal_primitives=policy is not None and policy.get('shared_primitives', False))))
    q3 = source_manifest(commit,Q3)
    distributed = scope.scoped_pbs_placement(old['executor']['distributed'], pbs_round)
    distributed.pop('pbs_offline_search', None)
    h2_migration = (plan.get('h2_q3_predecessor') or {}).get('plan_sha256') == original['plan']['sha256']
    if h2_migration:
        pbs = distributed['pbs']
        # The old deployment translated RomuTail's interpreter through an
        # allocation-specific wrapper. Use its PBS Python directly.
        node_python = pbs.get('gateway_python') or offline['interpreter']
        pbs['python'] = node_python
        for worker in pbs['workers']:
            worker['profile'].update(root=str(remote_transport), interpreter=node_python)
        offline = dict(offline, interpreter=node_python)
    storage_watermarks = None
    if pbs_operating_round is not None:
        reference = pbs_operating_round['executor']['distributed']
        for key in ('pbs_dispatch_gateway','pbs_gateway_storage_launcher','pbs_gateway_completion_workers',
                    'pbs_collection_workers'):
            distributed[key] = deepcopy(reference[key])
        reference_worker = reference['pbs']['workers'][0]['profile']
        storage_watermarks = {key: reference_worker['storage_limit'][key]
                              for key in ('limit_bytes', 'reclaim_start_bytes', 'reclaim_target_bytes')}
        widths = {rule['stage']: rule['profile']['task_cpu_count']
                  for rule in reference_worker['preparation_profiles'] if rule['provider'] == 'HCHAIN_SCOPED'}
        for worker in distributed['pbs']['workers']:
            profile = worker['profile']
            if h2_migration:
                resources = distributed['pbs']['resources']
                reference_resources = reference['pbs']['resources']
                if all(resources.get(key) == reference_resources.get(key) for key in ('ncpus', 'mem')):
                    profile['slot_policy'] = deepcopy(reference_worker['slot_policy'])
            for rule in profile['preparation_profiles']:
                if rule['provider'] == 'HCHAIN_SCOPED':
                    rule['profile']['task_cpu_count'] = widths[rule['stage']]
    offline = deepcopy(offline)
    offline['common_controller'] = True
    path_map = offline.setdefault('path_map', {})
    path_map[str(plan_path)] = str(remote_plan)
    local_source = original['provider_source']['commit'] == commit
    if local_source:
        # The new fixed provider lives in the same runtime pack. Bind it as
        # the source for the scoped stages while retaining their CPU placement.
        path_map[original['provider_root']] = str(remote_transport)
        for worker in distributed['pbs']['workers']:
            for rule in worker['profile'].get('preparation_profiles', ()):
                if rule['provider'] == 'HCHAIN_SCOPED':
                    rule['source_commit'] = commit
                    rule['profile'].setdefault('preparation_sources', {})[commit] = str(remote_transport)
    if h2_migration:
        assets = original['assets']
        asset_source = Path(assets['controller_path'])
        copied = directory/'assets'
        copied.mkdir()
        remote_assets = remote_plan.parent/'assets'
        for name, sha in assets['files'].items():
            shutil.copyfile(asset_source/name, copied/name)
            if file_sha(copied/name) != sha:
                raise ValueError('Copied H2 asset differs: '+name)
        original = dict(original, assets=dict(assets, controller_path=str(copied)))
        path_map[str(copied)] = str(remote_assets)
        offline['input_repositories'] = [str(remote_transport)]
        for worker in distributed['pbs']['workers']:
            for rule in worker['profile']['preparation_profiles']:
                if rule['provider'] == 'HCHAIN_SCOPED':
                    rule['profile']['root'] = str(remote_transport)
                    rule['profile'].setdefault('preparation_paths', {})['hchain_assets'] = str(remote_assets)
    if predecessor is None or h2_migration:
        offline.update(code_root=str(remote_transport), source=commit)
    scope.pin_scoped_pbs_runtime(distributed, remote_transport, adapter, q3,
        preparation_python=preparation_python, preparation_openblas_core=preparation_openblas_core,
        q3_python=q3_python)
    scope.apply_new_scoped_pbs_policy(distributed, offline, system, storage_watermarks=storage_watermarks)
    template = dict(old, round_id=system+'_SHARED_EXPLORATION',
                    executor=dict(old['executor'], distributed=distributed))
    template.setdefault('max_steps_per_method', None)
    settings = {name: original[name] for name in ('provider_root','provider_directory','provider_source','assets',
        'adaptive_kappa','adaptive_kappa_planning','openblas_coretype','spectral_signals') if name in original}
    # Repackaging the same PLAN must keep the registered candidate subset.
    if predecessor is None or plan['scope'].get('explicit_horizon_ids'):
        if 'case_ids' in original:
            settings['case_ids'] = original['case_ids']
        if 'case_exclusions' in original:
            ids = {case['id'] for case in plan['cases']}
            settings['case_exclusions'] = {
                cid: reason for cid, reason in original['case_exclusions'].items() if cid in ids}
    if original.get('pbs_q3_predecessors'):
        if plan.get('h2_q3_predecessor'):
            settings['pbs_q3_predecessors'] = original['pbs_q3_predecessors']
        elif prior_q3 := plan.get('q3_predecessor'):
            settings['pbs_q3_predecessors'] = [dict(ref, price_independent_plan_sha256=prior_q3['plan_sha256'])
                                                for ref in original['pbs_q3_predecessors']]
    if policy is not None:
        settings.pop('spectral_signals', None)
    if preparation_openblas_core is not None:
        settings['openblas_coretype'] = preparation_openblas_core
    settings.update(plan=dict(path=str(plan_path),sha256=file_sha(plan_path)))
    template_path = directory/'ROUND.json'
    template_path.write_bytes(encode(template))
    config = scope.new_scoped_pbs_profile(template_path, settings, offline)
    if storage_watermarks is not None:
        config['scoped_storage_watermarks'] = storage_watermarks
    problem, spec, canonical = scope.resolve(config,dict(action='preview',scope={'system':system}))
    from run_rpe_hchain_round import preflight_context
    inspected = preflight_context(problem,spec)
    (directory/'PROFILE.json').write_bytes(encode({'hchain_profiles': {system:config}}))
    preview = dict(scope=canonical, source=commit, plan_sha256=settings['plan']['sha256'],
                   cases=len(inspected['candidates']), scientific_calls=0)
    if predecessor is not None:
        preview['predecessor'] = predecessor
    (directory/'PREVIEW.json').write_bytes(encode(preview))
    provider_files = original['provider_source']['files'] if local_source else ()
    build_payload(directory, ROOT, dict(worker_root=str(remote_transport), worker_source=commit),
                  git_inputs=plan.get('startup_git_inputs', ()),
                  extra_files=[name for name in provider_files if name.startswith('artifacts/')])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--prior-plan', type=Path)
    source.add_argument('--fixed-profile', type=Path, help='PBS profile for a fixed PLAN without a predecessor RUN')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--remote-plan', type=Path, required=True)
    parser.add_argument('--remote-transport', type=Path, required=True)
    parser.add_argument('--assets', type=Path, help='Verified fixed assets for a legacy width-search PLAN')
    parser.add_argument('--search-parameters', type=Path, help='Shared M, shot grid, PR-DF K and formula choices (JSON)')
    parser.add_argument('--preparation-python', type=Path, help='Use a fixed compute-node interpreter for preparation')
    parser.add_argument('--q3-python', type=Path, help='Use a fixed compute-node interpreter for Q3')
    parser.add_argument('--q3-history', type=Path, help='Ended PBS session/package references for the preceding PLAN (JSON)')
    parser.add_argument('--preparation-openblas-core', help='Pin the OpenBLAS core for the new preparation profile')
    parser.add_argument('--pbs-operating-round', type=Path, help='Reuse PBS transport, preparation CPU widths and storage thresholds')
    parser.add_argument('--pbs-round-template', type=Path, help='ROUND with worker placements for the new PBS RUN')
    parser.add_argument('--signal-backend', choices=SIGNAL_MODES, help='Fix a common signal backend in the new PLAN')
    parser.add_argument('--spectral-tail', action=argparse.BooleanOptionalAction,
                        help='Set the common PR-DF spectrum option in the new PLAN')
    parser.add_argument('--early-signal-selection', action='store_true', help=argparse.SUPPRESS)
    args=parser.parse_args()
    pbs_round = json.loads(args.pbs_round_template.read_bytes()) if args.pbs_round_template else None
    if args.fixed_profile:
        if (args.search_parameters or args.q3_history or args.assets or args.signal_backend is not None
                or args.spectral_tail is not None or args.early_signal_selection or args.pbs_operating_round is not None):
            parser.error('--fixed-profile supplies the fixed PLAN and inputs')
        profiles = json.loads(args.fixed_profile.read_bytes())['hchain_profiles']
        if len(profiles) != 1:
            parser.error('--fixed-profile must identify exactly one fixed PLAN')
        profile, = profiles.values()
        original = profile['hchain']
        _, plan = scope.fixed_plan(original)
        scope.provider_root(original)
        template = json.loads(Path(profile['round']).read_bytes())
        prepare_profile(original, template, original['pbs_offline_search'], plan, args.output.resolve(),
                        args.remote_plan, args.remote_transport, preparation_python=args.preparation_python,
                        preparation_openblas_core=args.preparation_openblas_core, q3_python=args.q3_python,
                        pbs_round=pbs_round)
        return
    prior = json.loads(args.prior_plan.read_bytes())
    choices = json.loads(args.search_parameters.read_bytes()) if args.search_parameters else None
    if prior['round'].get('hchain'):
        prepare(prior, args.output.resolve(), args.remote_plan, args.remote_transport, search_parameters=choices,
                signal_mode=args.signal_backend, spectral_tail=args.spectral_tail,
                early_signal=args.early_signal_selection, preparation_python=args.preparation_python,
                preparation_openblas_core=args.preparation_openblas_core, q3_python=args.q3_python,
                pbs_operating_round=json.loads(args.pbs_operating_round.read_bytes()) if args.pbs_operating_round else None,
                pbs_round=pbs_round, q3_history=json.loads(args.q3_history.read_bytes()) if args.q3_history else None)
    else:
        if args.q3_history is not None:
            parser.error('--q3-history requires a previously scoped PLAN')
        if args.pbs_operating_round is not None:
            parser.error('The legacy H4 entry uses its fixed PBS operating template')
        if args.signal_backend not in (None, DEFAULT_SIGNAL_BACKEND['mode']) or args.spectral_tail is True:
            parser.error('The fixed H4 signal recipe requires automatic non-spectral selection')
        if args.assets is None or args.remote_plan.name != 'PLAN.json':
            parser.error('A legacy width-search PLAN needs --assets and a --remote-plan ending in PLAN.json')
        prepare_width_predecessor(prior, args.assets.resolve(), args.output.resolve(), args.remote_transport,
                                  args.remote_plan.parent, price_paths=8, calibration_max_m=5,
                                  search_parameters=choices, preparation_python=args.preparation_python,
                                  preparation_openblas_core=args.preparation_openblas_core,
                                  q3_python=args.q3_python, pbs_round=pbs_round)


if __name__ == '__main__':
    main()
