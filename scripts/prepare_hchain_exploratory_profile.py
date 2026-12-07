"""Prepare a shared exploration profile from a fixed independent PBS PLAN locally."""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import runpy
import subprocess
import sys

from rpe_pbs_file_assignment import encode
from rpe_pbs_rollout_stage import build_payload, file_sha
from prepare_h4_scoped_pbs import (PREPARATION, Q3, SCOPED_BATCH_SIZES, prepare as prepare_width_predecessor,
                                  source_manifest)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))

from trottertracks import rpe_hchain_scope as scope
from trottertracks.rpe_hchain_mapper import adapter_capability_files, horizon_cases
from trottertracks.rpe_hchain_price_lowering import exploratory_plan
from trottertracks.rpe_hchain_preparation_validation import bind_plan, legacy_preparation_declarations
from trottertracks.rpe_hchain_search_parameters import MAX_STEP, configure
from trottertracks.rpe_hchain_signal import (DEFAULT_SIGNAL_BACKEND, EARLY_SIGNAL_STARTUP, SIGNAL_MODES,
                                             declared_signal_backend, fixed_raw_signal)
from trottertracks.rpe_kappa_schedule import _frac
from trottertracks.rpe_pbs_offline import uses_fixed_h68_provider


def with_search_parameters(plan, choices, schedules):
    fixed = plan['scope']
    parameters = configure(fixed, choices, contract=plan.get('provider_contract'))
    parameters.pop('maximum_kappa', None)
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
    same_geometry = all(parameters.get(key) == fixed.get(key) for key in ('M', 'horizons', 'methods'))
    if same_geometry and _frac(fixed.get('requested_step_cap', MAX_STEP)) == MAX_STEP:
        return revised
    if callable(schedules):
        schedules = schedules()
    contract = plan.get('provider_contract') or {}
    if (contract.get('pr_df_signal_recipe') and not contract.get('h4_scoped_pr_df_requests')
            and 'PR_DF' in parameters['methods']):
        raise ValueError('Changing an H4 PR-DF schedule requires a scoped prefix input index')
    mapping = plan.get('adaptive_kappa_mapper', {})
    cases = list(schedules['case_rows'](parameters, plan['binding']['rank']))
    for case in cases:
        tail = None
        if case['method'] == 'PR_DF':
            prefix = str(case['prefix'])
            if prefix not in mapping:
                raise ValueError(f'A fixed exact PR-DF tail mapper is required for prefix {prefix}')
            tail = schedules['exact'](mapping[prefix])
        case['rounds'] = list(schedules['rounds'](parameters, case, tail))
        case['id'] = schedules['digest'](dict(binding=plan['binding'], case=case))
    revised.update(cases=horizon_cases(parameters, cases, plan['binding'], schedules['digest']),
                   designs=list(schedules['calibration_design'](cases, parameters).values()))
    revised.pop('exploration_priority', None)
    return revised


def fixed_schedule(settings, system, directory):
    if uses_fixed_h68_provider(settings, system):
        name = 'scripts/h6_fixed_run/h6_scope.py'
    elif system in ('H2', 'H4') and settings.get('provider_directory') == 'scripts/h2_df':
        name = 'scripts/h2_df/h2_df_schedule.py'
    else:
        raise ValueError('Search parameter selection needs a supported fixed scoped provider')
    source = directory/Path(name).name
    commit = settings['provider_source']['commit']
    archived = subprocess.check_output(['git', 'show', f'{commit}:{name}'], cwd=directory)
    if source.read_bytes() != archived:
        raise ValueError('Schedule module differs from the fixed provider')
    return runpy.run_path(str(source))


def prepare(prior, directory, remote_plan, remote_transport, *, search_parameters=None,
            signal_mode=None, spectral_tail=None, early_signal=False):
    old = prior['round']
    original = old['hchain']
    _, plan = scope.fixed_plan(original)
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
    provider = scope.provider_root(original)

    def schedules():
        return fixed_schedule(original, system, provider)

    plan = with_search_parameters(plan, {} if search_parameters is None else search_parameters, schedules)
    plan = bind_plan(exploratory_plan(plan))
    plan.update(terminal_shot_floor=True, refine_price_uncertainty=True, matched_pr_all_formulas=True)
    if uses_fixed_h68_provider(original, system):
        plan = dict(plan, **legacy_preparation_declarations(plan))
    primitives = original.get('provider_directory', 'scripts/h6_fixed_run') + '/h8_scope_backend.py'
    if ('signal_backend' in plan or early_signal or fixed_raw_signal(plan) or primitives in original['provider_source']['files']
            or signal_mode is not None or spectral_tail is not None):
        policy = dict(plan.get('signal_backend', DEFAULT_SIGNAL_BACKEND))
        if signal_mode is not None:
            policy['mode'] = signal_mode
        if spectral_tail is not None:
            policy['spectral_tail'] = spectral_tail
        if early_signal:
            policy['startup'] = dict(rule=EARLY_SIGNAL_STARTUP,
                                     dense_working_bytes=prior['settings']['memory_bytes_per_task'])
        plan['signal_backend'] = policy
    policy = declared_signal_backend(plan, original['provider_source'])
    directory.mkdir(parents=True)
    plan_path.write_bytes(encode(plan))
    commit = subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    contract = plan.get('provider_contract') or {}
    raw_signals = bool(contract.get('pr_df_signal_recipe') or contract.get('pf_signal_recipe'))
    adapter = source_manifest(commit, (*PREPARATION, *adapter_capability_files(
        ROOT, mapper=True, price=True, h4_raw=raw_signals, lowering=True, validate=True,
        signal_backend=policy is not None, early_signal=policy is not None and 'startup' in policy)))
    q3 = source_manifest(commit,Q3)
    distributed = deepcopy(old['executor']['distributed'])
    pbs = distributed['pbs']
    pbs.update(transport_root=str(remote_transport), transport_source=commit)
    distributed.pop('pbs_offline_search', None)
    offline = deepcopy(prior['settings'])
    offline['common_controller'] = True
    scope.apply_new_scoped_pbs_policy(distributed, offline)
    offline['path_map'][str(plan_path)] = str(remote_plan)
    distributed['worker_script'] = str(remote_transport/'scripts/run_rpe_q3_worker.py')
    for worker in pbs['workers']:
        host, profile = worker['host_id'], worker['profile']
        for rule in profile['preparation_profiles']:
            if rule['provider'] == 'HCHAIN_SCOPED':
                rule['profile'].update(preparation_adapter_root=str(remote_transport),
                                       preparation_adapter_manifest=adapter)
        profile.update(adapter_root=str(remote_transport), adapter_manifest=q3, route_profiles=[])
        distributed['preparation_profiles'][host] = deepcopy(profile)
    template = dict(round_id=system+'_SHARED_EXPLORATION',
                    executor=dict(scheduler='concurrent', distributed=distributed),
                    max_new_q3_per_method=old['max_new_q3_per_method'],
                    max_steps_per_method=None)
    settings = {name: original[name] for name in ('provider_root','provider_directory','provider_source','assets','pbs_nodes',
        'adaptive_kappa','adaptive_kappa_planning','openblas_coretype','spectral_signals') if name in original}
    if policy is not None:
        settings.pop('spectral_signals', None)
    settings.update(plan=dict(path=str(plan_path),sha256=file_sha(plan_path)),
                    pbs_offline_search=offline,batch_sizes=dict(SCOPED_BATCH_SIZES))
    template_path = directory/'ROUND.json'
    template_path.write_bytes(encode(template))
    config = dict(entry='method', round=str(template_path), hchain=settings)
    problem, spec, canonical = scope.resolve(config,dict(action='preview',scope={'system':system}))
    from run_rpe_hchain_round import preflight_context
    inspected = preflight_context(problem,spec)
    (directory/'PROFILE.json').write_bytes(encode({'hchain_profiles': {system:config}}))
    (directory/'PREVIEW.json').write_bytes(encode(dict(scope=canonical, source=commit,
        predecessor=dict(run_id=prior['run_id'], plan_sha256=hashlib.sha256(encode(prior)).hexdigest()),
        plan_sha256=file_sha(plan_path), cases=len(inspected['candidates']), scientific_calls=0)))
    build_payload(directory, ROOT, dict(worker_root=str(remote_transport), worker_source=commit),
                  git_inputs=plan.get('startup_git_inputs', ()))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prior-plan', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--remote-plan', type=Path, required=True)
    parser.add_argument('--remote-transport', type=Path, required=True)
    parser.add_argument('--assets', type=Path, help='Verified fixed assets for a legacy width-search PLAN')
    parser.add_argument('--search-parameters', type=Path, help='Shared M, shot grid, PR-DF K and formula choices (JSON)')
    parser.add_argument('--signal-backend', choices=SIGNAL_MODES, help='Fix a common signal backend in the new PLAN')
    parser.add_argument('--spectral-tail', action=argparse.BooleanOptionalAction,
                        help='Set the common PR-DF spectrum option in the new PLAN')
    parser.add_argument('--early-signal-selection', action='store_true',
                        help='Select the H6/H8 signal representation before building sector operators')
    args=parser.parse_args()
    prior = json.loads(args.prior_plan.read_bytes())
    choices = json.loads(args.search_parameters.read_bytes()) if args.search_parameters else None
    if prior['round'].get('hchain'):
        prepare(prior, args.output.resolve(), args.remote_plan, args.remote_transport, search_parameters=choices,
                signal_mode=args.signal_backend, spectral_tail=args.spectral_tail,
                early_signal=args.early_signal_selection)
    else:
        if args.early_signal_selection or args.signal_backend not in (None, DEFAULT_SIGNAL_BACKEND['mode']) or args.spectral_tail is True:
            parser.error('The fixed H4 signal recipe requires automatic non-spectral selection')
        if args.assets is None or args.remote_plan.name != 'PLAN.json':
            parser.error('A legacy width-search PLAN needs --assets and a --remote-plan ending in PLAN.json')
        prepare_width_predecessor(prior, args.assets.resolve(), args.output.resolve(), args.remote_transport,
                                  args.remote_plan.parent, price_paths=8, calibration_max_m=5, search_parameters=choices)


if __name__ == '__main__':
    main()
