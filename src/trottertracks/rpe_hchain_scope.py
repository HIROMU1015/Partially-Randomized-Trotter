"""Resolve a fixed H-chain plan for the ordinary RPE Start and Resume."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path, PurePosixPath
import subprocess

from . import rpe_scaled_shots as scaled


STAGES = ("signal", "compile", "audit")


def fixed_plan(settings):
    record = settings["plan"]
    path = Path(record["path"])
    try:
        raw = path.read_bytes()
    except FileNotFoundError:
        # Ended PBS packages can still name the controller-side PLAN.
        from .rpe_pbs_ended_handoff import source_path
        mapped = source_path(path)
        if mapped == path:
            raise
        raw = mapped.read_bytes()
    if hashlib.sha256(raw).hexdigest() != record["sha256"]:
        raise ValueError("H-chain fixed PLAN.json changed")
    plan = json.loads(raw)
    if not plan["cases"] or plan["scope"]["system"] != plan["binding"]["system"]:
        raise ValueError("H-chain plan lacks a consistent physical scope")
    return raw, plan


def provider_root(settings):
    path = Path(settings["provider_root"]).resolve()
    source = settings["provider_source"]
    if subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=path, text=True).strip() != source["commit"]:
        raise ValueError("H-chain provider HEAD differs")
    for name, expected in source["files"].items():
        relative = PurePosixPath(name)
        if relative.is_absolute() or ".." in relative.parts or hashlib.sha256((path / relative).read_bytes()).hexdigest() != expected:
            raise ValueError(f"H-chain provider source differs: {name}")
    return path / settings.get("provider_directory","scripts/h6_fixed_run")


def pbs_profiles(distributed, node_count):
    # Explicit local-only deployments need no PBS gateway. Existing PBS
    # ownership is not migrated by this new-scope configuration.
    if type(node_count) is int and node_count == 0:
        if (distributed.get("pbs") or {}).get("workers"):
            raise ValueError("Zero PBS nodes conflicts with configured PBS workers")
        from .rpe_run_hosts import non_pbs_hosts
        local = distributed.get("local_worker") or {}
        selected = distributed.get("execution_hosts")
        if selected is None:
            if not local.get("host_id") or local.get("slots", 0) < 1:
                raise ValueError("A local-only H-chain scope requires a local worker")
            return [local["host_id"]]
        available = non_pbs_hosts(distributed)
        if (not isinstance(selected, list) or not selected
                or any(not isinstance(host, str) for host in selected)
                or len(set(selected)) != len(selected) or len(set(available)) != len(available)
                or not set(selected) <= set(available)):
            raise ValueError("Non-PBS H-chain hosts must select configured enabled workers")
        return list(selected)
    pbs = distributed["pbs"]
    workers = pbs["workers"]
    hosts = [worker["host_id"] for worker in workers]
    if type(node_count) is not int or node_count < 1 or len(hosts) != node_count or len(set(hosts)) != len(hosts):
        raise ValueError("The fixed PBS allocation requires distinct worker profiles")
    if node_count > 1 and distributed.get("pbs_hold_node") is True:
        raise ValueError("The shared single-node pilot cannot own these allocations")
    dispatch = distributed["pbs_dispatch_gateway"]
    if (not all(dispatch.get(key) for key in ("compute_storage_sampling", "bounded_results", "defer_q3_evidence",
                                               "split_exchange", "selective_harvest"))
            or not distributed.get("pbs_gateway_storage_launcher")
            or not distributed.get("pbs_gateway_completion_workers")):
        raise ValueError("PBS compute storage and bounded completion transport must be configured together")
    sizing = pbs.setdefault("allocation_sizing", {})
    if sizing.get("per_task_resources") is not True:
        raise ValueError("The fixed PBS worker profiles require per-task CPU and memory accounting")
    sizing["fixed_node_resources"] = True
    if not all(worker["profile"].get("storage_limit") for worker in workers):
        raise ValueError("All PBS workers require the run's storage limit")
    return hosts


SCOPED_BATCH_SIZES = {'signal': 16, 'compile': 1, 'audit': 1}


def new_scoped_pbs_profile(round_path, settings, offline):
    """Register a verified fixed PLAN for a new common independent search."""
    if offline.get('mode') != 'independent':
        raise ValueError('The shared scoped PBS policy requires an independent RUN')
    template = json.loads(Path(round_path).read_bytes())
    workers = template['executor'].get('distributed', {}).get('pbs', {}).get('workers', ())
    if not workers:
        raise ValueError('An independent H-chain PBS profile requires at least one worker')
    offline = dict(offline)
    offline.pop('node_q3_cpu_learning', None)
    return dict(entry='method', round=str(round_path), new_scoped_pbs_policy=True,
                hchain=dict(settings, pbs_nodes=len(workers), pbs_offline_search=offline,
                            batch_sizes=dict(SCOPED_BATCH_SIZES)))


def scoped_pbs_placement(distributed, pbs_round):
    """Copy a new worker placement while keeping the source ROUND's search rules."""
    distributed = deepcopy(distributed)
    if pbs_round is None:
        return distributed
    placement = pbs_round['executor']['distributed']
    pbs = placement.get('pbs') or {}
    if not pbs.get('workers') or placement.get('local_worker') or (placement.get('relay') or {}).get('workers'):
        raise ValueError('The PBS ROUND template requires only PBS workers')
    distributed['pbs'] = deepcopy(pbs)
    for key in ('local_worker', 'relay', 'pbs_hold_node', 'preparation_profiles', 'required_hosts',
                'execution_hosts', 'preparation_provider_hosts', 'preparation_request_hosts',
                'host_stage_capabilities', 'preparation_host_preference'):
        distributed.pop(key, None)
        if key in placement:
            distributed[key] = deepcopy(placement[key])
    for key in ('pbs_dispatch_gateway', 'pbs_gateway_storage_launcher', 'pbs_gateway_completion_workers'):
        if key in placement:
            distributed[key] = deepcopy(placement[key])
    return distributed


def pin_scoped_pbs_runtime(distributed, root, preparation_manifest, q3_manifest, *,
                           preparation_python=None, preparation_openblas_core=None, q3_python=None):
    """Record the same controller and adapter release in each worker placement."""
    if preparation_python is not None and not Path(preparation_python).is_absolute():
        raise ValueError('Preparation Python must be an absolute compute-node path')
    if q3_python is not None and not Path(q3_python).is_absolute():
        raise ValueError('Q3 Python must be an absolute compute-node path')
    distributed.pop('pbs_pinned_settings', None)
    pbs = distributed['pbs']
    pbs.update(transport_root=str(root), transport_source=q3_manifest['commit'])
    distributed['worker_script'] = str(root/'scripts/run_rpe_q3_worker.py')
    profiles = distributed.setdefault('preparation_profiles', {})
    for worker in pbs['workers']:
        profile = worker['profile']
        for rule in profile.get('preparation_profiles', ()):
            if rule['provider'] == 'HCHAIN_SCOPED':
                stage = rule['profile']
                stage.update(preparation_adapter_root=str(root),
                             preparation_adapter_manifest=preparation_manifest)
                if preparation_python is not None:
                    stage['interpreter'] = str(preparation_python)
                if preparation_openblas_core is not None:
                    stage['openblas_coretype'] = preparation_openblas_core
        profile.update(adapter_root=str(root), adapter_manifest=q3_manifest, route_profiles=[])
        if q3_python is not None:
            profile['interpreter'] = str(q3_python)
        profiles[worker['host_id']] = deepcopy(profile)


def apply_new_scoped_pbs_policy(distributed, offline, system, *, storage_watermarks=None):
    """Resolve the shared execution and cleanup policy for new independent RUNs."""
    from .rpe_local_audit_pilot import UNIFIED
    from .rpe_pbs_paths import MOLECULES_DIRECTORY, hydrogen_chain
    from .rpe_worker_storage import RECLAIM_WATERMARK_FIELDS

    if offline.get('mode') != 'independent':
        raise ValueError('The shared scoped PBS policy requires an independent RUN')
    distributed.update(hchain_cas_inputs=True, hchain_compressed_proof=True, hchain_zstd_proof=True,
                       hchain_hexz_proof=True,
                       work_conserving_search=True, pbs_ready_buffer=True, pbs_q3_memory_backfill=True,
                       common_preparation_priority=True, finish_small_scaled_points=True,
                       controller_parallel=True, controller_queue_first=True, live_ready_refill=True,
                       ready_queue_waves=2, live_readiness_max_workers=8, preparation_time_priority=True,
                       publication_check_index=True, readiness_record_store=True)
    offline.pop('node_q3_cpu_learning', None)
    pbs = distributed['pbs']
    if not hydrogen_chain(system):
        raise ValueError('Expected a hydrogen-chain system for scoped PBS storage')
    storage_fields = ('limit_bytes', *RECLAIM_WATERMARK_FIELDS)
    if storage_watermarks is None:
        storage_watermarks = dict(zip(storage_fields, (100 * 1024**3, 40 * 1024**3, 35 * 1024**3)))
    # A fresh scoped RUN already has its own manifest-bound Q3 adapter.
    legacy_bindings = ('q3_storage_adapter', 'offline_controller_overlay', 'offline_fixed_controller',
                       'offline_controller_supply', 'offline_shadow_determination', 'offline_phase1_screening',
                       'preparation_common_release')
    for key in legacy_bindings:
        pbs.pop(key, None)
    for worker in pbs['workers']:
        profile = worker['profile']
        configured = (distributed.get('preparation_profiles') or {}).get(worker.get('host_id'))
        for key in legacy_bindings:
            (profile.get('pbs') or {}).pop(key, None)
            if isinstance(configured, dict):
                (configured.get('pbs') or {}).pop(key, None)
        # The method optimizer uses the same measured admission as the
        # older PBS width entry when it starts inside its allocation.
        profile[UNIFIED] = True
        if isinstance(configured, dict):
            configured[UNIFIED] = True
        if storage := profile.get('storage_limit'):
            if pbs.get('remote_root'):
                storage['roots'] = [str(Path(pbs['remote_root']) / MOLECULES_DIRECTORY / system)]
                storage.pop('include_run_root', None)
            if storage.get('filesystem_only') is not True:
                storage.update({key: storage_watermarks[key] for key in storage_fields})
            storage.update(cleanup_on_completion=True, reclaim_ended_provider_sources=True)
            if 'sample_path' not in storage and pbs.get('remote_root'):
                # The launcher keys shared receipts by the accounting policy.
                storage['sample_path'] = str(Path(pbs['remote_root']) /
                    'operational-launchers' / 'storage-limits' / 'usage.json')
        if (pbs.get('library_threads', 1) != 1
                or profile.get('library_threads', 1) != 1):
            continue
        # Start with a serial-versus-parallel comparison. The learner can
        # grow beyond this seed within the actual allocation.
        cpu_count = (profile.get('slot_policy') or {}).get('resource_limits', {}).get('cpu_count')
        profile['dp_workers'] = 1 if cpu_count == 1 else 2
        profile.pop('task_cpu_count', None)
        policy = profile.get('q3_cpu_policy') or {}
        policy.pop('classes', None)
        policy.pop('from_dp_workers', None)
    (pbs.get('allocation_sizing') or {}).pop('q3_startup_memory_bytes_per_task', None)


def scoped_preparation_openblas_core(workers):
    # Only infer a fixed runtime from a complete, unanimous stage declaration.
    cores = []
    for worker in workers:
        scoped = [rule['profile'].get('openblas_coretype')
                  for rule in worker['profile'].get('preparation_profiles', ())
                  if rule['provider'] == 'HCHAIN_SCOPED']
        if not scoped:
            return None
        cores.extend(scoped)
    return cores[0] if cores and all(core == cores[0] for core in cores) else None


def verify_startup_contract(settings,plan,distributed):
    """Static declaration/placement check; no provider startup or leaf execution."""
    declaration=plan.get('provider_contract') or {}
    if 'signal_backend' in plan:
        from .rpe_hchain_signal import declared_signal_backend, signal_snapshot_file
        if 'startup' in declared_signal_backend(plan, settings['provider_source']):
            signal_snapshot_file(plan, settings['assets'])
    from .rpe_q3_evaluation import EXPLORATORY_SIGNAL_RECIPES, scoped_horizon
    if 'M' in plan['scope'] and not scoped_horizon(plan['scope']['M'], declaration):
        raise ValueError('Scoped H-chain PLAN requires matching fixed evaluator support for its horizon')
    if 'horizons' in plan['scope']:
        frozen = plan['scope']
        horizons = frozen['horizons']
        if (not isinstance(horizons, list) or len(horizons) < 2
                or any(not scoped_horizon(M, declaration) for M in horizons)
                or horizons != sorted(set(horizons)) or horizons[-1] != frozen['M']
                or {c.get('M', frozen['M']) for c in plan['cases']} != set(horizons)):
            raise ValueError('Fixed H-chain cases must cover the declared horizons')
    for field, recipe in EXPLORATORY_SIGNAL_RECIPES.items():
        if field in declaration and (declaration[field] != recipe or plan['binding'].get('system') != 'H4'
                or settings.get('exploratory_cost') is not True):
            raise ValueError('H4 raw signal recipes require a scoped exploratory run')
    if index := declaration.get('h4_signal_request_index'):
        from .rpe_h4_raw_inputs import signal_index_name, verify_scoped_index

        index = signal_index_name(index)
        assets = settings.get('assets', {})
        if index not in assets.get('files', {}):
            raise ValueError('The H4 signal request index is missing from the fixed assets')
        if declaration.get('h4_scoped_pr_df_requests') is True:
            raw = (Path(assets['controller_path']) / index).read_bytes()
            if hashlib.sha256(raw).hexdigest() != assets['files'][index]:
                raise ValueError('The H4 signal request index differs from the fixed assets')
            verify_scoped_index(plan, json.loads(raw), Path(settings['provider_root']), asset_files=assets['files'])
        elif settings.get('adaptive_kappa') is True:
            raise ValueError('Adaptive H4 κ needs a provider that binds new PR-DF requests beyond the fixed index')
    from .rpe_hchain_preparation_validation import declared_preparation_openblas_core, saved_preparation_archive

    archive = saved_preparation_archive(plan)
    core = settings.get('openblas_coretype')
    declared_core = declared_preparation_openblas_core(plan, core, archive)
    if core is not None:
        from .rpe_preparation_worker import valid_openblas_core
        if not valid_openblas_core(core, declared_core):
            raise ValueError('Unsupported fixed H-chain OpenBLAS core')
        profiles=distributed.get('preparation_profiles') or {}
        if not profiles:raise ValueError('Missing H-chain preparation profiles for fixed OpenBLAS core')
        allowed=(distributed.get('preparation_provider_hosts') or {}).get('HCHAIN_SCOPED',profiles.keys())
        for host in allowed:
            profile=profiles.get(host)
            if profile is None:raise ValueError('Missing fixed H-chain preparation profile')
            rules=[rule['profile'] for rule in profile.get('preparation_profiles',())
                   if rule.get('provider')=='HCHAIN_SCOPED']
            if not rules and profile.get('preparation_provider')=='HCHAIN_SCOPED':rules=[profile]
            if not rules or any(p.get('openblas_coretype')!=core for p in rules):
                raise ValueError('H-chain preparation profile OpenBLAS differs: '+host)
    for field,declared in (('provider_source','startup_source_files'),('assets','startup_asset_files')):
        required=declaration.get(declared,())
        if not set(required)<=settings.get(field,{}).get('files',{}).keys():
            raise ValueError('H-chain startup file declaration is not fully bound: '+field)
    if declaration.get('provider_directory'):
        settings['provider_directory']=declaration['provider_directory']
    # The archived side of startup identity is fixed, so verify it once at
    # Start without invoking the numerical provider. Remote readiness still
    # checks the host's actual declared file bytes.
    if archive:
        from .rpe_preparation_worker import verify_saved_preparation_metadata
        assets = settings['assets']
        verify_saved_preparation_metadata({'saved_preparation_export': archive,
                                           'runtime_requirements': {'openblas_coretype': core}},
            {'hchain_assets': dict(path=assets['controller_path'], files=assets['files'])}, verify_file_hash=True)


def preparation_capabilities(root, settings, budgets, methods, plan, *, stage_roots=None):
    """Capability files used by the enabled stages of this fixed H-chain plan."""
    from .rpe_hchain_mapper import adapter_capability_files
    from .rpe_hchain_price_lowering import selected as price_lowering
    from .rpe_hchain_preparation_validation import enabled as shared_validation
    required = {}
    roots = stage_roots or {}
    contract = (plan or {}).get('provider_contract') or {}
    mapper = ('horizons' in (plan or {}).get('scope', {})
              or settings.get('adaptive_kappa') is True and 'PR_DF' in methods)
    h4_raw = bool(('PR_DF' in methods and contract.get('pr_df_signal_recipe'))
                  or ({'FULL_PF', 'TRUNCATED_PF'}.intersection(methods) and contract.get('pf_signal_recipe')))
    validate = shared_validation(plan or {})
    signal_policy = (plan or {}).get('signal_backend')
    shared_signal = signal_policy is not None
    if budgets.get('signal') and (mapper or h4_raw or validate or shared_signal):
        required['signal'] = adapter_capability_files(roots.get('signal', root), mapper=mapper, h4_raw=h4_raw, validate=validate,
                                                      signal_backend=shared_signal,
                                                      early_signal=shared_signal and 'startup' in signal_policy,
                                                      shared_signal_primitives=shared_signal and
                                                          signal_policy.get('shared_primitives', False))
    lowering = 'PR_DF' in methods and price_lowering(plan or {}) is not None
    price = settings.get('adaptive_price_calibration') is True
    price_mapper = mapper and settings.get('matched_pr_price') is True
    if price or lowering or validate or price_mapper:
        for stage in ('compile','audit'):
            if budgets.get(stage):
                required[stage] = adapter_capability_files(roots.get(stage, root), mapper=price_mapper, price=price, lowering=lowering, validate=validate,
                    price_policy=bool((plan or {}).get('price_policy', {}).get('revision_mode', 'OFF') != 'OFF'
                                      or settings.get('price_policy', {}).get('revision_mode', 'OFF') != 'OFF'
                                      or settings.get('shadow_determination')))
    return required


def verify_adaptive_adapter_profiles(settings, distributed, budgets, methods, *, plan=None):
    """New capabilities require a matching worker before ordinary Start."""
    required = preparation_capabilities(Path(__file__).resolve().parents[2], settings, budgets, methods, plan)
    if not required:return
    profiles = distributed.get('preparation_profiles') or {}
    hosts = (distributed.get('preparation_provider_hosts') or {}).get('HCHAIN_SCOPED', profiles)
    source = settings['provider_source']['commit']
    for stage, files in required.items():
        checked = []
        for host in hosts:
            base = profiles.get(host, {})
            matches = [r['profile'] for r in base.get('preparation_profiles', [])
                       if r.get('provider')=='HCHAIN_SCOPED' and r.get('stage')==stage
                       and r.get('source_commit') in (None, source)]
            if base.get('preparation_provider')=='HCHAIN_SCOPED' and base.get('preparation_stage')==stage:
                matches.append(base)
            for profile in matches:
                manifest = (profile.get('preparation_adapter_manifest') or {}).get('files', {})
                if any(manifest.get(name)!=sha for name,sha in files.items()):
                    raise ValueError(f'{host}: fixed {stage} adapter lacks the selected common H-chain capability')
                checked.append(host)
        if not checked:
            raise ValueError(f'No selected preparation profile for adaptive H-chain {stage}')



def verify_node_preparation(plan, profile):
    """Read the effective stage profiles on the assigned node before draining or starting."""
    from . import rpe_pbs_offline as offline
    from .rpe_host_profiles import validate_adapter_profile
    from .rpe_preparation_worker import check_required_adapter, select_preparation_profile, common_preparation_request_root

    host = profile['host_id']
    root = offline.common_controller_root(plan, profile)
    unit = offline.pbs_units(plan)[0]
    part = Path(profile['pbs']['independent_root'])/'parts'/unit['id']
    _, spec = offline.part_documents(plan, unit, profile, part)
    settings = spec['hchain']
    _, fixed = fixed_plan(settings)
    distributed = spec['executor']['distributed']
    local = distributed['local_worker']
    if profile['pbs'].get('use_common_preparation_adapter'):
        original = next(rule['profile'] for rule in plan['round']['executor']['distributed']['pbs']['workers']
                        if rule['host_id'] == host)
        for key in ('adapter_root', 'adapter_manifest', 'route_profiles'):
            if profile.get(key) != original.get(key):
                raise ValueError(f'{host}: preparation update changed fixed Q3 {key}')
        for binding in [local, *(rule['profile'] for rule in local.get('route_profiles', ()))]:
            validate_adapter_profile(binding)
    stage_roots = {stage: Path(adapter_root) for stage in ('signal','compile','audit')
                   if (adapter_root := common_preparation_request_root(local, stage,
                       legacy_spectral=settings.get('spectral_signals', False) and 'signal_backend' not in fixed))}
    caps = preparation_capabilities(root, settings, distributed['preparation']['budgets'],
                                    plan['round']['methods'], fixed, stage_roots=stage_roots)
    directory = (fixed.get('provider_contract') or {}).get('provider_directory', 'scripts/h6_fixed_run')
    for stage, files in caps.items():
        command = ['@PYTHON@', '-B', '@TRANSPORT@/scripts/run_rpe_hchain_preparation.py',
                   '--provider', '@SOURCE@/'+directory, '--targets', '[[0,0]]']
        if stage == 'signal' and settings.get('spectral_signals') and 'signal_backend' not in fixed:
            command.append('--spectral-signals')
        prep = dict(stage=stage, provider='HCHAIN_SCOPED', source=settings['provider_source'],
                    required_adapter_files=files, command=command)
        selected = select_preparation_profile(local, {'preparation': prep})
        manifest = selected.get('preparation_adapter_manifest') or {}
        try:
            check_required_adapter(prep, manifest, local)
        except ValueError as exc:
            different = [n for n, sha in files.items() if manifest.get('files', {}).get(n) != sha]
            raise ValueError(f'{host} {stage}: preparation adapter capability mismatch: {", ".join(different)}') from exc
        release = offline.preparation_common_release(plan, profile['pbs'])
        if (profile['pbs'].get('use_common_preparation_adapter')
                and stage in local.get('common_preparation_stages', caps) and '--spectral-signals' not in command
                and (selected.get('preparation_adapter_root') != release['worker_root']
                     or manifest.get('commit') != release['worker_source'])):
            raise ValueError(f'{host} {stage}: preparation adapter must use the selected preparation release')
        validate_adapter_profile(dict(adapter_root=selected.get('preparation_adapter_root') or str(root),
                                      adapter_manifest=manifest))

def price_domain_validation(settings, plan):
    """Select the per-RUN endpoint-price contract, not exploratory defaults.

    Legacy SHADOW attachments were explicitly selected and PLAN-bound; they
    already used endpoint validation in the running controller. Preserve that
    opt-in (including H2's existing attachment) without inferring it from the
    ordinary price/search feature flags or from the molecule name.
    """
    key = 'pr_price_domain_validation'
    choices = [source[key] for source in (settings, plan) if key in source]
    if any(type(value) is not bool for value in choices):
        raise ValueError(key + ' must be a boolean')
    if choices:
        if any(value != choices[0] for value in choices):
            raise ValueError(key + ' differs from the fixed PLAN')
        return choices[0]
    shadow = settings.get('shadow_determination')
    if shadow is not None:
        from .rpe_hchain_live_shadow import validate_shadow_settings
        try:
            validate_shadow_settings(shadow)
            return shadow['plan_sha256'] == settings['plan']['sha256']
        except (KeyError, TypeError, ValueError):
            # An invalid optional SHADOW declaration cannot enable a new
            # legacy campaign; the existing SHADOW guard handles its error.
            return False
    return False


def effective_price_domain_plan(settings, plan):
    effective = dict(plan)
    if price_domain_validation(settings, plan):
        effective['pr_price_domain_validation'] = True
    else:
        # Do not add false to old preparation packets or change their hash.
        effective.pop('pr_price_domain_validation', None)
    return effective


def exploratory_price_defaults(settings):
    """Apply the same pricing defaults to the two normal exploration entries."""
    if settings.get('exploratory_cost') is True:
        if settings.get('adaptive_price_calibration') is False or settings.get('saved_price_screen'):
            raise ValueError('Exploratory cost requires adaptive price calibration without a legacy price screen')
        settings['adaptive_price_calibration'] = True
        settings.setdefault('matched_pr_price', True)


def scoped_start_request(scope, settings, plan):
    """Use the common exploration procedure and read search choices from the fixed PLAN."""
    from .rpe_local0_search import RequestError
    from .rpe_q3_evaluation import BOUNDED

    settings.update(exploratory_cost=True, adaptive_price_calibration=True, matched_pr_price=True,
                    reuse_preparation_leaves=True, compact_intermediate_reports=True)
    adaptive_kappa = settings.get('adaptive_kappa') is True
    fixed_choices = dict(exploratory_cost=True, adaptive_price_calibration=True, matched_pr_price=True,
                         q3_evaluation_policy=BOUNDED,
                         adaptive_kappa=adaptive_kappa,
                         adaptive_kappa_planning=adaptive_kappa or settings.get('adaptive_kappa_planning') is True,
                         adaptive_shots=plan['scope']['scaled_shots'].get('adaptive_bounds') is True)
    for key, expected in fixed_choices.items():
        if key in scope and (type(scope[key]) is not type(expected) or scope[key] != expected):
            where = ('the fixed search profile'
                     if key in ('adaptive_shots', 'adaptive_kappa', 'adaptive_kappa_planning')
                     else 'the common release')
            raise RequestError('scope.' + key, 'Selected by ' + where + ' for new independent PBS RUNs')
    # Older request writers can repeat the resolved value during migration.
    return {key: value for key, value in scope.items() if key not in fixed_choices}


def resolve(config, requested):
    from .rpe_local0_search import RequestError, keys, load

    keys(requested, {"scope", "placement", "instruction", "action", "release", "run_id"}, "request")
    scope = requested["scope"]
    keys(scope, {"system", "methods", "stop", "preparation_budgets", "execution_hosts", "pbs_reservations",
                 "adaptive_shots", "adaptive_price_calibration", "adaptive_kappa_planning", "adaptive_kappa", "widths_to_two",
                 "q3_evaluation_policy", "exploratory_cost", "matched_pr_price", "price_policy",
                 "pr_price_domain_validation"}, "scope")
    try:
        settings = deepcopy(config["hchain"])
        _, plan = fixed_plan(settings)
        new_pbs_run = (config.get('new_scoped_pbs_policy') is True
                       and requested['action'] in ('preview', 'prepare', 'start'))
        if new_pbs_run:
            scope = scoped_start_request(scope, settings, plan)
        if 'placement' in requested:
            if not new_pbs_run:
                raise RequestError('placement', 'Requires the common independent PBS profile')
            placement = requested['placement']
            keys(placement, {'pbs_reservations', 'execution_hosts'}, 'placement')
            for key, value in placement.items():
                if key in scope and scope[key] != value:
                    raise RequestError('placement.' + key, 'Conflicts with the old scope field')
            scope.update(placement)
        from .rpe_hchain_price_lowering import selected as price_lowering
        if price_lowering(plan):
            if settings.get('saved_price_screen'):
                raise ValueError('The legacy price screen cannot use the scoped PR-DF lowering')
            settings.setdefault("exploratory_cost", True)
        if 'exploratory_cost' in scope:
            if type(scope['exploratory_cost']) is not bool:
                raise ValueError('exploratory_cost must be a boolean')
            settings['exploratory_cost'] = scope['exploratory_cost']
        if "adaptive_price_calibration" in scope:
            if type(scope["adaptive_price_calibration"]) is not bool:
                raise ValueError("adaptive_price_calibration must be a boolean")
            settings["adaptive_price_calibration"] = scope["adaptive_price_calibration"]
        if "adaptive_kappa_planning" in scope:
            if type(scope["adaptive_kappa_planning"]) is not bool:
                raise ValueError("adaptive_kappa_planning must be a boolean")
            settings["adaptive_kappa_planning"] = scope["adaptive_kappa_planning"]
        if "adaptive_kappa" in scope:
            if type(scope['adaptive_kappa']) is not bool:
                raise ValueError('adaptive_kappa must be a boolean')
            settings['adaptive_kappa'] = scope['adaptive_kappa']
        if settings.get('adaptive_kappa') is True:
            if scope.get('adaptive_price_calibration') is False:
                raise ValueError('Adaptive κ requires the common same-step price model for new schedules')
            settings.update(adaptive_price_calibration=True, adaptive_kappa_planning=True)
        exploratory_price_defaults(settings)
        if 'pr_price_domain_validation' in scope:
            settings['pr_price_domain_validation'] = scope['pr_price_domain_validation']
        price_domain_validation(settings, plan)
        if 'price_policy' in scope:
            from dataclasses import asdict
            from .rpe_price_policy import PricePolicy
            settings['price_policy'] = asdict(PricePolicy(**scope['price_policy']))
        if 'matched_pr_price' in scope:
            if type(scope['matched_pr_price']) is not bool:
                raise ValueError('matched_pr_price must be a boolean')
            settings['matched_pr_price'] = scope['matched_pr_price']
        if settings.get('matched_pr_price') is True and settings.get('exploratory_cost') is not True:
            raise ValueError('Matched PR prices require the Q3-first exploratory scope')
        from .rpe_release_registry import common_worker_policy
        policy = common_worker_policy(config.get("release_worker_policy"))
        if config.get('scoped_deployment_input') and requested['action'] in ('prepare', 'start'):
            raise ValueError('Build the shared PBS deployment from this fixed profile before starting')
        if settings.get("pbs_nodes", 0) > 0 and "pbs_offline_search" in policy:
            if new_pbs_run:
                settings.get('pbs_offline_search', {}).pop('node_q3_cpu_learning', None)
                policy['pbs_offline_search'].pop('node_q3_cpu_learning', None)
            if "pbs_offline_search" in settings and settings["pbs_offline_search"] != policy["pbs_offline_search"]:
                raise ValueError("Conflicting independent PBS deployment settings")
            settings["pbs_offline_search"] = policy["pbs_offline_search"]
        frozen = plan["scope"]
        system = frozen["system"]
        methods = scope.get("methods", list(frozen["methods"]))
        if scope.get("system", system) != system or not isinstance(methods, list) or not methods:
            raise ValueError("Choose methods and system in the fixed H-chain plan")
        if len(set(methods)) != len(methods) or any(m not in frozen["methods"] for m in methods):
            raise ValueError("Requested methods differ from the fixed H-chain plan")
        if settings.get('adaptive_kappa') is True and 'PR_DF' in methods:
            from .rpe_hchain_mapper import family_key, _frac
            from .rpe_schedule_search import INITIAL_ABSOLUTE_KAPPA
            mapping = plan.get('adaptive_kappa_mapper')
            families = {}
            wanted = set(settings.get('case_ids', (c['id'] for c in plan['cases'])))
            for case in plan['cases']:
                if case['method'] == 'PR_DF' and case['id'] in wanted:
                    if not isinstance(mapping, dict) or str(case['prefix']) not in mapping:
                        raise ValueError('Adaptive PLAN must retain exact mapper values from fixed provider startup')
                    families.setdefault(family_key(case), set()).add(_frac(case['kappa']))
            if not families or any(values != set(INITIAL_ABSOLUTE_KAPPA) for values in families.values()):
                raise ValueError('Adaptive κ requires a complete seed family (κ=1,2,4) in the selected fixed PLAN')
        if "widths_to_two" in scope:
            from .rpe_hchain_adaptive_scope import seed_scope
            from .rpe_kappa_schedule import _frac
            target = seed_scope(frozen, width_increment=scope['widths_to_two'])
            for method in methods:
                if set(map(_frac, frozen['methods'][method]['width_over_h'])) != set(map(_frac, target['methods'][method]['width_over_h'])):
                    raise ValueError('The fixed PLAN must first be generated with widths_to_two')
            if any(_frac(cell['actual_step']) > 2 for case in plan['cases'] if case['method'] in methods for cell in case['rounds']):
                raise ValueError('The fixed PLAN includes a physical step greater than two')
        spec = load(config["round"])
        distributed = spec["executor"]["distributed"]
        if spec["executor"].get("scheduler") != "concurrent":
            raise ValueError("A shared distributed executor is required")
        configured_preparation = set((distributed.get('preparation_profiles') or {}).keys())
        if "pbs_reservations" in scope:
            from .rpe_pbs import select_named_pbs_reservations
            configured_hosts = {worker['host_id'] for worker in distributed['pbs']['workers']}
            selected = select_named_pbs_reservations(distributed, scope["pbs_reservations"],
                                                     scope.get("execution_hosts"))
            settings["pbs_nodes"] = len(selected)
            excluded_hosts = configured_hosts.difference(selected)
            for key in ('pbs_preparation_resources', 'pbs_q3_measured_memory'):
                if policy.get(key):
                    policy[key] = [row for row in policy[key] if row.get('host') not in excluded_hosts]
            if isinstance(cpu_policies := policy.get('pbs_q3_cpu_policies'), dict):
                policy['pbs_q3_cpu_policies'] = {
                    host: value for host, value in cpu_policies.items() if host not in excluded_hosts}
            memory = policy.get('pbs_q3_memory_learning')
            if isinstance(memory, dict) and isinstance(preferences := memory.get('preferred_methods_by_host'), dict):
                memory['preferred_methods_by_host'] = {
                    host: value for host, value in preferences.items() if host not in excluded_hosts}
        elif "execution_hosts" in scope:
            if settings.get("pbs_nodes", 0) != 0:
                raise ValueError("Explicit non-PBS host partitions require a non-PBS deployment")
            distributed["execution_hosts"] = scope["execution_hosts"]
        host_ids = pbs_profiles(distributed, settings.get("pbs_nodes", 0))
        uses_pbs = bool((distributed.get("pbs") or {}).get("workers"))
        if not uses_pbs:
            from .rpe_run_hosts import select_non_pbs_hosts
            settings.pop("pbs_offline_search", None)
            select_non_pbs_hosts(distributed, host_ids)
        if uses_pbs and new_pbs_run:
            apply_new_scoped_pbs_policy(distributed, settings['pbs_offline_search'], system,
                                        storage_watermarks=config.get('scoped_storage_watermarks'))
            spec.setdefault('max_steps_per_method', None)
            spec['executor']['wait_for_running_jobs'] = False
            settings['common_price_registration'] = True
            settings['parallel_price_axes'] = True
            # Each PBS part saves its final report only as the lossless archive.
            settings['compressed_round_reports'] = True
            # Report integers above 1000 digits are saved in linear-time hexadecimal.
            settings['hex_report_integers'] = True
        if uses_pbs and policy.get("pbs_preparation_resources"):
            from .rpe_pbs import apply_preparation_resources
            apply_preparation_resources(distributed, policy["pbs_preparation_resources"])
        if uses_pbs and policy.get("pbs_q3_cpu_policies"):
            from .rpe_host_profiles import apply_pbs_q3_cpu_policies
            apply_pbs_q3_cpu_policies(distributed, policy["pbs_q3_cpu_policies"])
        if uses_pbs and policy.get("pbs_q3_measured_memory"):
            from .rpe_pbs import apply_q3_measured_memory
            apply_q3_measured_memory(distributed,policy["pbs_q3_measured_memory"])
        if uses_pbs and "pbs_q3_memory_learning" in policy:
            from .rpe_q3_memory import apply_policy
            apply_policy(distributed,policy["pbs_q3_memory_learning"])
        # Apply the same policy knobs that the H-chain shared executor consumes.
        # H4-specific provider/route choices are deliberately not substituted.
        applied = {k for k in ('pbs_offline_search', 'pbs_preparation_resources',
                               'pbs_q3_cpu_policies', 'pbs_q3_measured_memory',
                               'pbs_q3_memory_learning') if uses_pbs and k in policy}
        for field in ('ready_queue_waves', 'live_readiness_max_workers', 'live_readiness_refill_seconds',
                      'controller_queue_first', 'preparation_host_preference'):
            if field in policy:
                distributed[field] = deepcopy(policy[field]); applied.add(field)
        if policy.get('controller_parallel') is True:
            spec.setdefault('search_overrides', {})['controller_parallel'] = True
            if 'live_readiness_max_workers' not in policy:
                distributed.pop('live_readiness_max_workers', None)
            applied.add('controller_parallel')
        if uses_pbs:
            from .rpe_pbs import apply_common_worker_knobs, apply_common_artifact_staging
            applied.update(apply_common_worker_knobs(distributed,policy))
            if apply_common_artifact_staging(distributed,policy):
                applied.add('pbs_stage_artifacts_over_ssh')
        placements = policy.get('preparation_provider_hosts') or {}
        if 'HCHAIN_SCOPED' in placements:
            hosts = placements['HCHAIN_SCOPED']
            configured = distributed.get('preparation_profiles') or {}
            if not isinstance(hosts, list) or not hosts or not set(hosts) <= configured_preparation:
                raise ValueError('H-chain preparation placement requires configured hosts')
            selected = [host for host in hosts if host in configured]
            if not selected: raise ValueError('Selected hosts have no H-chain preparation placement')
            distributed.setdefault('preparation_provider_hosts', {})['HCHAIN_SCOPED'] = selected
            applied.add('preparation_provider_hosts')
        if policy:
            settings['worker_policy_disposition'] = dict(applied=sorted(applied),
                not_applied=sorted(set(policy)-applied))
        if uses_pbs and new_pbs_run and settings.get('openblas_coretype') is None:
            if core := scoped_preparation_openblas_core(distributed['pbs']['workers']):
                settings['openblas_coretype'] = core
        verify_startup_contract(settings,plan,distributed)
        prep = distributed.setdefault("preparation", {}).setdefault("budgets", {})
        changes = scope.get("preparation_budgets", {})
        keys(changes, set(STAGES), "scope.preparation_budgets")
        prep.update(changes)
        stop = scope.get("stop", {})
        keys(stop, {"max_new_q3_per_method", "max_steps_per_method"}, "scope.stop")
        budgets = stop.get("max_new_q3_per_method", {m: spec["max_new_q3_per_method"][m] for m in methods})
        if not isinstance(budgets, dict):
            budgets = {m: budgets for m in methods}
        if set(budgets) != set(methods) or any(
                value != "UNLIMITED" and (type(value) is not int or value < 0)
                for value in (*budgets.values(), *prep.values())):
            raise ValueError("Use nonnegative task budgets or UNLIMITED")
        verify_adaptive_adapter_profiles(settings,distributed,prep,methods,plan=plan)
        max_steps = stop.get("max_steps_per_method", spec.get("max_steps_per_method", 100000))
        if (max_steps is not None or "max_steps_per_method" in stop) and (
                type(max_steps) is not int or max_steps < 1):
            raise ValueError("An explicit optimization step limit must be a positive integer")
        policy = scaled.settings(dict(frozen["scaled_shots"], M=frozen.get('horizons', [frozen["M"]])))
        if "adaptive_shots" in scope:
            if type(scope["adaptive_shots"]) is not bool:
                raise ValueError("adaptive_shots must be a boolean")
            policy["adaptive_bounds"] = scope["adaptive_shots"]
        problem = dict(problem=dict(system=system, binding=plan["binding"]), rpe=dict(M=frozen["M"]),
                       target=dict(energy_ha=plan["target"]), accuracy=dict(epsilon_E_decimal=scaled.EPSILON),
                       methods={m: dict(frozen["methods"][m], family="PR" if m == "PR_DF" else "PF") for m in methods},
                       execution_routes={}, search=dict(rule=scaled.RULE, scaled_shots=policy,
                           work_conserving_search=True, max_steps_per_method=max_steps))
        risk_source = (plan.get('provider_contract') or {}).get('horizon_risk_source')
        problem['search']['scoped_q3_evaluation'] = {} if risk_source is None else {'horizon_risk_source': risk_source}
        if 'horizons' in frozen:
            problem['search']['native_hchain_horizons'] = True
        spec.update(hchain=settings, methods=methods, max_new_q3_per_method=budgets,
                    max_steps_per_method=max_steps, science_approved=requested["action"] in ("start", "prepare"))
        settings.setdefault("batch_sizes", {})
        if any(type(n) is not int or n < 1 for n in settings["batch_sizes"].values()):
            raise ValueError("Preparation batch sizes must be positive")
        required_stages={'signal'} if plan.get('cases') else set()
        if any(design.get('anchors') for design in plan.get('designs',())):required_stages.add('compile')
        if any(design.get('holdout') for design in plan.get('designs',())):required_stages.add('audit')
        if any(prep.get(stage,0) and stage not in settings['batch_sizes'] for stage in required_stages):
            raise ValueError('Declare batch_sizes for the fixed preparation stages')
        canonical = dict(system=system, methods=methods, hchain_scope=frozen, execution_hosts=host_ids,
                         preparation_budgets=prep, stop=stop)
        if price_lowering(plan) and 'PR_DF' in methods:
            canonical['pr_df_price_lowering'] = price_lowering(plan)
        if 'price_policy' in settings:
            canonical['price_policy'] = settings['price_policy']
        if 'pr_price_domain_validation' in settings or 'pr_price_domain_validation' in plan:
            canonical['pr_price_domain_validation'] = price_domain_validation(settings, plan)
        if 'exploratory_cost' in settings:
            canonical['exploratory_cost'] = settings['exploratory_cost']
        if settings.get('exploratory_cost') is True:
            problem['search']['exploratory_cost'] = True
            canonical['adaptive_price_calibration'] = True
            canonical['matched_pr_price'] = settings['matched_pr_price']
        if "q3_evaluation_policy" in scope or settings.get('exploratory_cost') is True:
            from .rpe_q3_evaluation import BOUNDED, policy as evaluation_policy
            selected_evaluation = evaluation_policy(scope.get('q3_evaluation_policy', BOUNDED))
            spec['executor']['q3_evaluation_policy'] = selected_evaluation
            canonical['q3_evaluation_policy'] = selected_evaluation
        if "adaptive_shots" in scope:
            canonical["adaptive_shots"] = scope["adaptive_shots"]
        if "adaptive_price_calibration" in scope:
            canonical["adaptive_price_calibration"] = scope["adaptive_price_calibration"]
        if "adaptive_kappa_planning" in scope:
            canonical["adaptive_kappa_planning"] = scope["adaptive_kappa_planning"]
        if settings.get('adaptive_kappa') is True or 'adaptive_kappa' in scope:
            canonical['adaptive_kappa'] = settings.get('adaptive_kappa') is True
            if canonical['adaptive_kappa']:
                canonical.update(adaptive_price_calibration=True, adaptive_kappa_planning=True)
        if "widths_to_two" in scope:
            canonical["widths_to_two"] = scope["widths_to_two"]
        if "pbs_reservations" in scope:
            canonical["pbs_reservations"] = scope["pbs_reservations"]
        return problem, spec, canonical
    except (OSError, KeyError, ValueError, TypeError) as error:
        if isinstance(error, RequestError):
            raise
        raise RequestError("scope.hchain", str(error)) from error
