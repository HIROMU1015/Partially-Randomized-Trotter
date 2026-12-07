"""Prepare a shared exploration profile from a fixed independent PBS PLAN locally."""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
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
from trottertracks.rpe_hchain_signal import (DEFAULT_SIGNAL_BACKEND, EARLY_SIGNAL_STARTUP, SIGNAL_MODES,
                                             declared_signal_backend, fixed_raw_signal)
from trottertracks.rpe_kappa_schedule import _frac
from trottertracks.rpe_q3_evaluation import archived_provider_contract
from trottertracks.rpe_pbs_offline import uses_fixed_h68_provider
from trottertracks.rpe_schedule_search import scoped_coarse_priorities


def with_search_parameters(plan, choices, *, provider_settings=None):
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
            signal_mode=None, spectral_tail=None, early_signal=False, preparation_python=None):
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
    scope.provider_root(original)
    plan = with_search_parameters(plan, {} if search_parameters is None else search_parameters,
                                  provider_settings=original)
    plan = bind_plan(exploratory_plan(plan))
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
        contract = plan.get('provider_contract') or {}
        if fixed_h68 or (system == 'H2' and contract.get('worker_module') == 'h2_df_worker'):
            policy.pop('dense_only', None)
            policy['shared_primitives'] = True
        phase_policy = plan.get('signal_phase_cache_policy')
        if (fixed_h68 and not policy.get('dense_only') and not fixed_raw_signal(plan)
                and 'signal_phase_cache_policy' not in contract
                and (phase_policy is None or phase_policy == legacy_signal_phase_cache_policy(plan))):
            # The shared worker evicts unused keys from cached primitives.
            # Leave explicit provider limits intact for other contracts.
            policy['manage_phase_cache'] = True
            plan['signal_phase_cache_policy'] = None
        plan['signal_backend'] = policy
    # A predecessor supplies the PBS template. Its former search step limit
    # belongs to that RUN, while the new request can supply an explicit limit.
    old = {key: old[key] for key in ('executor', 'max_new_q3_per_method')}
    predecessor = dict(run_id=prior['run_id'], plan_sha256=hashlib.sha256(encode(prior)).hexdigest())
    return prepare_profile(original, old, prior['settings'], plan, directory, remote_plan, remote_transport,
                           predecessor=predecessor, preparation_python=preparation_python)


def prepare_profile(original, old, offline, plan, directory, remote_plan, remote_transport, *,
                    predecessor=None, preparation_python=None):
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
        ROOT, mapper=True, price=True, h4_raw=raw_signals, lowering=True, validate=True,
        signal_backend=policy is not None, early_signal=policy is not None and 'startup' in policy,
        shared_signal_primitives=policy is not None and policy.get('shared_primitives', False))))
    q3 = source_manifest(commit,Q3)
    distributed = deepcopy(old['executor']['distributed'])
    distributed.pop('pbs_offline_search', None)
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
    if predecessor is None:
        offline.update(code_root=str(remote_transport), source=commit)
    scope.pin_scoped_pbs_runtime(distributed, remote_transport, adapter, q3, preparation_python=preparation_python)
    scope.apply_new_scoped_pbs_policy(distributed, offline)
    template = dict(old, round_id=system+'_SHARED_EXPLORATION',
                    executor=dict(old['executor'], distributed=distributed))
    template.setdefault('max_steps_per_method', None)
    settings = {name: original[name] for name in ('provider_root','provider_directory','provider_source','assets','pbs_nodes',
        'adaptive_kappa','adaptive_kappa_planning','openblas_coretype','spectral_signals') if name in original}
    if policy is not None:
        settings.pop('spectral_signals', None)
    settings.update(plan=dict(path=str(plan_path),sha256=file_sha(plan_path)))
    template_path = directory/'ROUND.json'
    template_path.write_bytes(encode(template))
    config = scope.new_scoped_pbs_profile(template_path, settings, offline)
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
    parser.add_argument('--signal-backend', choices=SIGNAL_MODES, help='Fix a common signal backend in the new PLAN')
    parser.add_argument('--spectral-tail', action=argparse.BooleanOptionalAction,
                        help='Set the common PR-DF spectrum option in the new PLAN')
    parser.add_argument('--early-signal-selection', action='store_true',
                        help='Select the H6/H8 signal representation before building sector operators')
    args=parser.parse_args()
    if args.fixed_profile:
        if (args.search_parameters or args.assets or args.signal_backend is not None
                or args.spectral_tail is not None or args.early_signal_selection or args.preparation_python is not None):
            parser.error('--fixed-profile supplies the fixed PLAN, inputs and preparation interpreter')
        profiles = json.loads(args.fixed_profile.read_bytes())['hchain_profiles']
        if len(profiles) != 1:
            parser.error('--fixed-profile must identify exactly one fixed PLAN')
        profile, = profiles.values()
        original = profile['hchain']
        _, plan = scope.fixed_plan(original)
        scope.provider_root(original)
        template = json.loads(Path(profile['round']).read_bytes())
        prepare_profile(original, template, original['pbs_offline_search'], plan, args.output.resolve(),
                        args.remote_plan, args.remote_transport)
        return
    prior = json.loads(args.prior_plan.read_bytes())
    choices = json.loads(args.search_parameters.read_bytes()) if args.search_parameters else None
    if prior['round'].get('hchain'):
        prepare(prior, args.output.resolve(), args.remote_plan, args.remote_transport, search_parameters=choices,
                signal_mode=args.signal_backend, spectral_tail=args.spectral_tail,
                early_signal=args.early_signal_selection, preparation_python=args.preparation_python)
    else:
        if args.early_signal_selection or args.signal_backend not in (None, DEFAULT_SIGNAL_BACKEND['mode']) or args.spectral_tail is True:
            parser.error('The fixed H4 signal recipe requires automatic non-spectral selection')
        if args.assets is None or args.remote_plan.name != 'PLAN.json':
            parser.error('A legacy width-search PLAN needs --assets and a --remote-plan ending in PLAN.json')
        prepare_width_predecessor(prior, args.assets.resolve(), args.output.resolve(), args.remote_transport,
                                  args.remote_plan.parent, price_paths=8, calibration_max_m=5,
                                  search_parameters=choices, preparation_python=args.preparation_python)


if __name__ == '__main__':
    main()
