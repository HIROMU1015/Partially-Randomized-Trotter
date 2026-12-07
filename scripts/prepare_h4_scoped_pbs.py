"""Prepare local H4 PLAN, PBS profile and fixed runtime pack without launching a RUN."""
import argparse
from copy import deepcopy
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

from rpe_pbs_file_assignment import encode
from rpe_pbs_rollout_stage import build_payload, file_sha

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts/h2_df')]
import h4_scope_worker as provider
from h2_scope_backend import SOURCE_FILES
from trottertracks import baseline_signal_numerics as pf, rpe_hchain_scope, rpe_scaled_shots
from trottertracks.rpe_h4_raw_inputs import REQUEST_INDEX
from trottertracks.rpe_hchain_mapper import adapter_capability_files
from trottertracks.rpe_hchain_search_parameters import configure
from trottertracks.rpe_q3_evaluation import FIXED_RAW_TAYLOR_ORDERS
from trottertracks.rpe_hchain_signal import DEFAULT_SIGNAL_BACKEND, EARLY_SIGNAL_STARTUP
from trottertracks.rpe_schedule_search import INITIAL_ABSOLUTE_KAPPA, scoped_coarse_priorities

Q3 = ('scripts/rpe_hchain_q3.py', 'scripts/run_rpe_optimizer_q3_job.py',
      'src/trottertracks/rpe_q3_evidence.py', 'src/trottertracks/rpe_q3_round_tables.py',
      'src/trottertracks/rpe_q3_timing.py', 'src/trottertracks/rpe_q3_evaluation.py')
PREPARATION = ('scripts/run_rpe_preparation_job.py', 'src/trottertracks/rpe_preparation_worker.py')
SCOPED_BATCH_SIZES = rpe_hchain_scope.SCOPED_BATCH_SIZES


def scoped_parameters(prior, price_paths, calibration_max_m):
    applied = prior['scope']['applied']
    fixed = applied['fixed']
    if (fixed['problem']['system'] != 'H4' or fixed['rpe']['M'] != 12
            or fixed['accuracy']['epsilon_E_decimal'] != rpe_scaled_shots.EPSILON
            or fixed['target']['energy_ha'] != provider.descriptor.read(ROOT, provider.TARGET)['reference_solver_energy_ha']):
        raise ValueError('Use the fixed H4 DF10 twelve-round-index PBS scope')
    spec = provider.descriptor.read(ROOT, provider.PROTOTYPE)['spec']
    snapshot = fixed['problem']['hamiltonian_data']['snapshot']['sha256']
    if spec['binding']['snapshot'] != snapshot:
        raise ValueError('PBS plan and H4 provider bind different snapshots')
    methods = {}
    for name in applied['methods']:
        old = applied['method_settings'][name]
        pr = name == 'PR_DF'
        widths = old['generation']['delta_over_h_values'] if pr else old['delta_over_h_values']
        formulas = old['generation']['formulas'] if pr else old['formulas']
        row = dict(formulas=formulas, width_over_h=[provider.enc(Fraction(w)) for w in widths])
        row['prefixes'] = old['L_D_values'] if pr else old['p_values']
        if pr:
            row.update(K=spec['finite_K'], kappas=[provider.enc(k) for k in INITIAL_ABSOLUTE_KAPPA])
        methods[name] = row
    shots = deepcopy(applied['search']['scaled_shots'])
    return dict(system='H4', M=12, h=spec['h'], methods=methods,
                scaled_shots=shots, price_paths=price_paths,
                calibration_max_m=calibration_max_m)


def source_files():
    return sorted(set(SOURCE_FILES[1:]) |
                  set(adapter_capability_files(ROOT, mapper=True, price=True, h4_raw=True, lowering=True,
                                               validate=True, signal_backend=True)) |
                  {'scripts/h2_df/h4_scope_worker.py', 'scripts/run_pr_df_candidate_prices.py'})


def source_manifest(commit, names):
    source = {name: file_sha(ROOT / name) for name in names}
    for name, sha in source.items():
        raw = subprocess.check_output(['git', 'show', f'{commit}:{name}'], cwd=ROOT)
        if hashlib.sha256(raw).hexdigest() != sha:
            raise ValueError(f'Fixed checkout has working changes to {name}')
    return dict(commit=commit, files=source)


def git_inputs(state):
    return [
        provider.PROTOTYPE, provider.TARGET, provider.descriptor.INDEX,
        *(row['tail_descriptor'] for row in state.raw_sources.values() if 'tail_descriptor' in row),
        *state.scalar_sources.values(),
        dict(commit=pf.CORE, path='scripts/h46_new2_core.py'),
        dict(commit=pf.EXPM, path='src/trottertracks/pf_power_stability.py'),
        dict(commit=pf.SHARED, path='src/trottertracks/h6_df19_rpe_d2.py'),
        dict(commit=pf.RTE, path='src/trotterlib/rte.py'),
        dict(commit=pf.SNAPSHOT, path='scripts/h46_m5_tol_saved_input.py'),
        dict(commit='ac873e7fcc42e937084fa153476cbd87565702b4',
             path='src/trottertracks/h4_df10_rpe_batch_provider.py'),
    ]


def round_template(prior, source, code, inputs, *, preparation_python=None,
                   preparation_openblas_core=None, q3_python=None, early_signal=False, pbs_round=None):
    old = prior['round']
    distributed = rpe_hchain_scope.scoped_pbs_placement(old['executor']['distributed'], pbs_round)
    pbs = distributed['pbs']
    workers = pbs['workers']
    if not workers or distributed.get('local_worker') or (distributed.get('relay') or {}).get('workers'):
        raise ValueError('Use a PBS-only H4 profile with at least one worker')
    commit = source['commit']
    for worker in workers:
        profile = worker['profile']
        stage = dict(host_id=worker['host_id'], interpreter=profile['interpreter'], root=str(code),
                     preparation_paths={'hchain_assets': str(inputs)}, preparation_sources={commit: str(code)})
        stage_cpus = {rule['stage']: rule['profile']['task_cpu_count']
                      for rule in profile.get('preparation_profiles', ())
                      if rule.get('provider') in ('DF_SIGNALS', 'DF_CALIBRATION', 'DF_HOLDOUT_COMPARE', 'HCHAIN_SCOPED')
                      and rule['profile'].get('task_cpu_count')}
        stages = []
        for kind in SCOPED_BATCH_SIZES:
            runtime = deepcopy(stage)
            if kind in stage_cpus:
                runtime['task_cpu_count'] = stage_cpus[kind]
            stages.append(dict(stage=kind, provider='HCHAIN_SCOPED', source_commit=commit, profile=runtime))
        profile.update(root=str(code), preparation_paths={}, preparation_sources={}, preparation_profiles=stages)
    distributed.update(computation_root=str(code), computation_source=commit,
                       preparation_profiles={},
                       preparation_provider_hosts={'HCHAIN_SCOPED': [worker['host_id'] for worker in workers]},
                       preparation={'budgets': distributed['preparation'].get('budgets', {})})
    adapter_files = tuple(adapter_capability_files(ROOT, h4_raw=True, signal_backend=True,
        early_signal=True, shared_signal_primitives=True)) if early_signal else ()
    rpe_hchain_scope.pin_scoped_pbs_runtime(distributed, code,
        source_manifest(commit, (*PREPARATION, *source['files'], *adapter_files)), source_manifest(commit, Q3),
        preparation_python=preparation_python, preparation_openblas_core=preparation_openblas_core,
        q3_python=q3_python)
    for field in ('live_q3_input_base', 'pbs_offline_search'):
        distributed.pop(field, None)
    return dict(round_id='H4_DF10_SHARED', executor=dict(scheduler='concurrent', distributed=distributed),
                max_new_q3_per_method=old['max_new_q3_per_method'],
                max_steps_per_method=None)


def prepare(prior, assets, output, code, remote_assets, *, price_paths, calibration_max_m,
            search_parameters=None, preparation_python=None, preparation_openblas_core=None,
            q3_python=None, early_signal=False, pbs_round=None):
    if prior['settings']['mode'] != 'independent' or not code.is_absolute() or not remote_assets.is_absolute():
        raise ValueError('Require the independent template and absolute compute-side paths')
    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True, cwd=ROOT).strip()
    source = source_manifest(commit, source_files())
    scope = configure(scoped_parameters(prior, price_paths, calibration_max_m),
                      {} if search_parameters is None else search_parameters,
                      contract={'pr_df_taylor_orders': list(FIXED_RAW_TAYLOR_ORDERS)})
    plan, signals = provider.scoped_plan(assets, scope, source['files'])
    plan['exploration_priority'] = scoped_coarse_priorities(plan['cases'])
    plan['signal_backend'] = dict(DEFAULT_SIGNAL_BACKEND)
    if early_signal:
        plan['signal_backend'].update(shared_primitives=True, startup=dict(
            rule=EARLY_SIGNAL_STARTUP, dense_working_bytes=prior['settings']['memory_bytes_per_task']))
    locations = list({(item['commit'], item['path']): dict(commit=item['commit'], path=item['path'])
                      for item in git_inputs(provider.source_inputs(assets, scope))}.values())
    from trottertracks.rpe_q3_coordinator import fixed_git_blob_sha
    plan['startup_git_inputs'] = [
        dict(item, sha256=fixed_git_blob_sha(ROOT, item['commit'], item['path'])) for item in locations]
    if set(plan['scope']['methods']) != set(prior['round']['max_new_q3_per_method']):
        raise ValueError('Fixed PBS method budgets differ')
    output.mkdir(parents=True)
    copied = output/'assets'
    copied.mkdir()
    files = provider.asset_files()
    for name, sha in files.items():
        shutil.copyfile(assets/name, copied/name)
        if file_sha(copied/name) != sha:
            raise ValueError('Copied H4 asset differs: '+name)
    if signals is not None:
        (copied/REQUEST_INDEX).write_bytes(encode(signals))
        files[REQUEST_INDEX] = file_sha(copied/REQUEST_INDEX)
    plan_path = copied/'PLAN.json'
    plan_path.write_bytes(encode(plan))
    offline = deepcopy(prior['settings'])
    offline.update(code_root=str(code), source=commit, input_repositories=[str(code)],
                   common_controller=True,
                   path_map={str(ROOT): str(code), str(copied): str(remote_assets)})
    template = round_template(prior, source, code, remote_assets, preparation_python=preparation_python,
                              preparation_openblas_core=preparation_openblas_core, early_signal=early_signal,
                              q3_python=q3_python, pbs_round=pbs_round)
    rpe_hchain_scope.apply_new_scoped_pbs_policy(template['executor']['distributed'], offline, 'H4')
    template_path = output/'ROUND.json'
    template_path.write_bytes(encode(template))
    hchain = dict(plan=dict(path=str(plan_path), sha256=file_sha(plan_path)), provider_root=str(ROOT),
                  provider_directory=provider.WORKER_DIR, provider_source=source,
                  assets=dict(kind='directory', controller_path=str(copied), files=files),
                  adaptive_kappa=True, adaptive_kappa_planning=True, adaptive_price_calibration=True,
                  exploratory_cost=True, matched_pr_price=True)
    if preparation_openblas_core is not None:
        hchain['openblas_coretype'] = preparation_openblas_core
    config = rpe_hchain_scope.new_scoped_pbs_profile(template_path, hchain, offline)
    request = dict(action='preview', scope=dict(system='H4'))
    problem, selected, canonical = rpe_hchain_scope.resolve(config, request)
    from run_rpe_hchain_round import preflight_context
    inspected = preflight_context(problem, selected)
    from trottertracks.rpe_pbs_offline import partition_round
    parts = partition_round(selected, problem, independent=True)
    if sum(len(block['case_ids']) for block in parts) != len(inspected['candidates']):
        raise ValueError('PBS partition did not cover the entire fixed H4 scope')
    update = dict(worker_root=str(code), worker_source=commit,
                  runtime_inputs=dict(git_inputs=locations,
                                      extra_files=[name for name in source['files'] if name.startswith('artifacts/')]))
    build_payload(output, ROOT, update)
    (output/'PROFILE.json').write_bytes(encode(
        {'hchain_profiles': {'H4': config}}))
    (output/'PREVIEW.json').write_bytes(encode(dict(status='PASS', source=commit, actions=['preview'],
        scope=canonical, cases=len(inspected['candidates']), parts=len(parts),
        assets=files, plan_sha256=file_sha(plan_path), remote_assets=str(remote_assets),
        predecessor=dict(run_id=prior['run_id'], plan_sha256=hashlib.sha256(encode(prior)).hexdigest()),
        remote_plan=str(remote_assets/'PLAN.json'), scientific_calls=0)))
    return plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prior-plan', required=True, type=Path, help='Saved H4 OFFLINE_PLAN.json')
    parser.add_argument('--assets', required=True, type=Path, help='Directory with the verified original DF10 inputs')
    parser.add_argument('--output', required=True, type=Path, help='New local output directory')
    parser.add_argument('--remote-code', required=True, type=Path, help='Intended fixed compute-node code checkout')
    parser.add_argument('--remote-assets', required=True, type=Path, help='Intended compute-node input directory')
    parser.add_argument('--price-paths', type=int, default=8)
    parser.add_argument('--calibration-max-m', type=int, default=5)
    parser.add_argument('--search-parameters', type=Path, help='Shared M, shot grid, PR-DF K and formula choices (JSON)')
    parser.add_argument('--preparation-python', type=Path, help='Use a fixed compute-node interpreter for preparation')
    parser.add_argument('--q3-python', type=Path, help='Use a fixed compute-node interpreter for Q3')
    parser.add_argument('--preparation-openblas-core', help='Pin the OpenBLAS core for the new preparation profile')
    parser.add_argument('--early-signal-selection', action='store_true')
    parser.add_argument('--pbs-round-template', type=Path, help='ROUND with worker placements for the new PBS RUN')
    args = parser.parse_args()
    prior = json.loads(args.prior_plan.read_bytes())
    choices = json.loads(args.search_parameters.read_bytes()) if args.search_parameters else None
    pbs_round = json.loads(args.pbs_round_template.read_bytes()) if args.pbs_round_template else None
    prepare(prior, args.assets.resolve(), args.output.resolve(), args.remote_code,
            args.remote_assets, price_paths=args.price_paths, calibration_max_m=args.calibration_max_m,
            search_parameters=choices, preparation_python=args.preparation_python,
            preparation_openblas_core=args.preparation_openblas_core, early_signal=args.early_signal_selection,
            q3_python=args.q3_python, pbs_round=pbs_round)


if __name__ == '__main__':
    main()
