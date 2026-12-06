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
from prepare_h4_scoped_pbs import PREPARATION, Q3, source_manifest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))

from trottertracks import rpe_hchain_scope as scope
from trottertracks.rpe_hchain_mapper import adapter_capability_files
from trottertracks.rpe_hchain_price_lowering import exploratory_plan
from trottertracks.rpe_hchain_preparation_validation import bind_plan


def prepare(prior, directory, remote_plan, remote_transport):
    old = prior['round']
    original = old['hchain']
    _, plan = scope.fixed_plan(original)
    system = plan['scope']['system']
    if prior['settings']['mode'] != 'independent':
        raise ValueError('Use a fixed independent PBS PLAN')
    if not remote_plan.is_absolute() or not remote_transport.is_absolute():
        raise ValueError('Use absolute compute-node paths')
    scope.provider_root(original)
    plan = bind_plan(exploratory_plan(plan))
    directory.mkdir(parents=True)
    plan_path = directory/'PLAN.json'
    plan_path.write_bytes(encode(plan))
    commit = subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    contract = plan.get('provider_contract') or {}
    raw_signals = bool(contract.get('pr_df_signal_recipe') or contract.get('pf_signal_recipe'))
    adapter = source_manifest(commit, (*PREPARATION, *adapter_capability_files(
        ROOT, mapper=True, price=True, h4_raw=raw_signals, lowering=True, validate=True)))
    q3 = source_manifest(commit,Q3)
    distributed = deepcopy(old['executor']['distributed'])
    distributed.update(hchain_cas_inputs=True, hchain_compressed_proof=True)
    pbs = distributed['pbs']
    pbs.update(transport_root=str(remote_transport), transport_source=commit)
    distributed.pop('pbs_offline_search', None)
    offline = deepcopy(prior['settings'])
    offline['common_controller'] = True
    offline['node_q3_cpu_learning'] = True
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
                    max_steps_per_method=old['max_steps_per_method'])
    settings = {name: original[name] for name in ('provider_root','provider_directory','provider_source','assets','pbs_nodes','batch_sizes',
        'adaptive_kappa','adaptive_kappa_planning','openblas_coretype','spectral_signals') if name in original}
    settings.update(plan=dict(path=str(plan_path),sha256=file_sha(plan_path)),
                    pbs_offline_search=offline)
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
    args=parser.parse_args()
    prior = json.loads(args.prior_plan.read_bytes())
    if prior['round'].get('hchain'):
        prepare(prior, args.output.resolve(), args.remote_plan, args.remote_transport)
    else:
        from prepare_h4_scoped_pbs import prepare as prepare_width_predecessor

        if args.assets is None or args.remote_plan.name != 'PLAN.json':
            parser.error('A legacy width-search PLAN needs --assets and a --remote-plan ending in PLAN.json')
        prepare_width_predecessor(prior, args.assets.resolve(), args.output.resolve(), args.remote_transport,
                                  args.remote_plan.parent, price_paths=8, calibration_max_m=5)


if __name__ == '__main__':
    main()
