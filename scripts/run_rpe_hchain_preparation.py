"""Run a batch of planned H-chain preparation leaves via the common worker."""
import argparse
from collections import Counter, deque
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, as_completed, wait
from contextlib import contextmanager
from functools import lru_cache, partial
import multiprocessing as mp
import json
import hashlib
import os
import re
from pathlib import Path
import subprocess
import sys
from tempfile import NamedTemporaryFile
import time


@lru_cache(maxsize=8)
def transport_module(name):
    """Load pure transport helpers without shadowing the scientific package.

    A pinned provider can change its import path during startup. Do not
    import its older trottertracks copy for new orchestration capabilities.
    """
    from importlib.util import spec_from_file_location, module_from_spec
    path = Path(__file__).resolve().parents[1]/'src'/'trottertracks'/(name+'.py')
    spec = spec_from_file_location('_rpe_transport_'+name, path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@lru_cache(maxsize=4)
def transport_package_module(name):
    from importlib import import_module
    from types import ModuleType

    directory = Path(__file__).resolve().parents[1] / 'src' / 'trottertracks'
    loaded = sys.modules.get('trottertracks')
    if loaded is not None and str(directory) in loaded.__path__:
        return import_module('trottertracks.' + name)
    # A pinned older provider can import its own trottertracks package during
    # startup. Load transport-relative modules without altering that package.
    package_name = '_rpe_h4_transport'
    if package_name not in sys.modules:
        package = ModuleType(package_name)
        package.__path__ = [str(directory)]
        sys.modules[package_name] = package
    return import_module(package_name + '.' + name)


def h4_raw_adapter():
    return transport_package_module('rpe_h4_raw_inputs')


def planned_inputs(plan, stage):
    if stage == "signal":
        return {cell["id"]: cell for case in plan["cases"] for cell in case["rounds"]}
    if stage not in ("compile", "audit"):
        raise ValueError("Unknown H-chain preparation stage")
    anchors = {cell["id"]: cell for design in plan["designs"] for cell in design["anchors"]}
    if stage == "compile":
        return anchors
    return {cell["id"]: cell for design in plan["designs"] if (cell := design["holdout"]) is not None
            and cell["id"] not in anchors}


def leaves(plan, stage, targets):
    inputs = planned_inputs(plan, stage)
    if not targets:
        raise ValueError("An H-chain preparation batch must have targets")
    if len({tuple(target) for target in targets}) != len(targets):
        raise ValueError("Duplicate H-chain preparation target")
    for physical_id, index in targets:
        if physical_id not in inputs:
            raise ValueError("Preparation target is outside the specified plan and stage")
        cell = inputs[physical_id]
        paths = plan["scope"]["price_paths"] if stage != "signal" and cell["method"] == "PR" else 1
        if (plan.get('leader_direct') and cell['system'] in ('H6','H8') and cell['method']=='PR'
                and (not cell['prefix'] or paths != 8 or cell['K'] != 2)):
            raise ValueError('Expected a non-RTE eight-path PR leader')
        if plan.get('samer_calibration'):
            if ((stage, cell['method'], cell['K']) != ('compile', 'PR', 2)
                    or cell['system'] not in ('H4','H6','H8')
                    or (cell['system'] != 'H4' and (not cell['prefix'] or cell['system'] != plan['binding']['system']))):
                raise ValueError('Expected a same-R probe')
            paths = {1: 8, 2: 8, 4: 24}[cell['q']]
            if 'samer_paths' in plan:
                if (cell['system'] != 'H8' or cell['formula'] != '4th'
                        or plan['samer_paths'] != [32, 32, 96] or plan.get('leader_direct')):
                    raise ValueError('Invalid extended PR calibration')
                paths *= 4
        if type(index) is not int or not 0 <= index < paths:
            raise ValueError("Preparation path index is outside the fixed plan")
        name = f"signals/{physical_id}.json" if stage == "signal" else f"prices/{physical_id}-{index}.json"
        yield cell, index, name


def preparation_request(plan, plan_sha, stage, targets, *, source, assets, spectral_signals=False, openblas_coretype=None, fixed_plan_sha256=None, adapter_root=None):
    """Build a request for configure_preparation_graph or submit_preparation.

    The plan must already be deposited in the existing artifact cache.
    Target order and batching come from the caller's approved scope and
    preparation policy. The provider does no independent dispatch.
    """
    if type(spectral_signals) is not bool:
        raise ValueError('spectral_signals must be a boolean')
    outputs = []
    selected = list(leaves(plan, stage, targets))
    for cell, _, name in selected:
        outputs.append(name)
        if stage != "signal" and cell["R_outer"] is not None and cell["R_outer"] > 0:
            outputs.append(str(Path(name).with_suffix(".events.json.xz")))
    runtime = {"packages": {"qiskit": "1.3.0", "numpy": "1.26.4"}}
    if plan.get('provider_contract') is not None:
        from rpe_hchain_q3 import declared_provider_contract
        contract = declared_provider_contract(plan['binding'], plan['provider_contract'])
        runtime['packages'] = contract['packages']
        if 'startup_imports' in contract:
            runtime['imports'] = contract['startup_imports']
        if (stage == 'signal' and (index := contract.get('h4_signal_request_index'))
                and index not in assets.get('files', {})):
            raise ValueError('The H4 signal request index is missing from the fixed assets')
    elif plan['scope'].get('system') in ('H6', 'H8'):
        # Historical frozen providers eagerly import these dependencies via
        # trotterlib.__init__. Check them before starting numerical startup.
        runtime['imports'] = ['matplotlib.pyplot', 'openfermionpyscf']
    checks = transport_module('rpe_hchain_preparation_validation')
    archive = checks.saved_preparation_archive(plan)
    declared_core = checks.declared_preparation_openblas_core(plan, openblas_coretype, archive)
    if openblas_coretype is not None:
        from trottertracks.rpe_preparation_worker import valid_openblas_core
        if not valid_openblas_core(openblas_coretype, declared_core):
            raise ValueError("Unsupported fixed H-chain OpenBLAS core")
        runtime.update(openblas_coretype=openblas_coretype,
                       imports=[*runtime.get('imports', []), "numpy", "scipy.linalg"])
        if declared_core is not None:runtime['declared_openblas_coretype']=declared_core
    request = dict(method="HCHAIN", route=dict(kind="preparation"),
                original_contract=dict(scope_owner=plan["owner"], binding=plan["binding"], plan_sha256=plan_sha),
                preparation=dict(stage=stage, provider="HCHAIN_SCOPED", source=source,
                    inputs={"PLAN.json": plan_sha}, outputs=outputs,
                    required_paths={"hchain_assets": assets}, runtime_requirements=runtime,
                    command=["@PYTHON@", "-B", "@TRANSPORT@/scripts/run_rpe_hchain_preparation.py",
                             "--provider", "@SOURCE@/"+(plan.get("provider_contract") or {}).get("provider_directory","scripts/h6_fixed_run"), "--assets", "@PATH:hchain_assets@",
                             "--plan", "@INPUTS@/PLAN.json", "--output", "@WORK@",
                             "--stage", stage, "--targets", json.dumps(targets, separators=(",", ":"))]))
    if startup_git := plan.get('startup_git_inputs'):
        request['preparation']['input_hashes'] = startup_git
    mapper = bool(plan.get('adaptive_cases')) and (stage == 'signal' or plan.get('matched_pr_price') is True)
    price = stage != 'signal' and plan.get('adaptive_price_calibration') is True
    declaration = plan.get('provider_contract') or {}
    h4_raw = stage == 'signal' and bool(declaration.get('pr_df_signal_recipe') or declaration.get('pf_signal_recipe'))
    lowering = (stage != 'signal' and bool(plan.get('pr_df_price_lowering'))
                and any(cell['method'] == 'PR' for cell, _, _ in selected))
    validate = ('preparation_validation' in plan
                and transport_module('rpe_hchain_preparation_validation').enabled(plan))
    shared_signal = stage == 'signal' and 'signal_backend' in plan
    signal_policy = {}
    if shared_signal:
        engine = transport_module('rpe_hchain_signal')
        signal_policy = engine.declared_signal_backend(plan, source)
        if 'startup' in signal_policy:
            engine.signal_snapshot_file(plan, assets)
        if engine.uses_fixed_signal_primitives(plan) or signal_policy.get('shared_primitives'):
            runtime.setdefault('imports', []).append('scipy.sparse.linalg')
    if mapper or price or h4_raw or lowering or validate or shared_signal:
        request['preparation']['required_adapter_files'] = dict(transport_module('rpe_hchain_mapper').adapter_capability_files(
            Path(adapter_root) if adapter_root is not None else Path(__file__).resolve().parents[1],
            mapper=mapper, price=price, h4_raw=h4_raw, lowering=lowering,
            price_policy=bool(plan.get('price_policy') and plan['price_policy'].get('revision_mode', 'OFF') != 'OFF'),
            validate=validate, signal_backend=shared_signal, early_signal='startup' in signal_policy,
            shared_signal_primitives=signal_policy.get('shared_primitives', False)))
        if adapter_root is not None:
            versions = transport_module('rpe_hchain_science_versions')
            selected_versions = versions.stage_versions(versions.output_versions(adapter_root), stage)
            if selected_versions:
                request['preparation']['output_versions'] = selected_versions
    if fixed_plan_sha256 is not None:
        request['original_contract']['fixed_plan_sha256']=fixed_plan_sha256
    if archive:
        if checks.declared_saved_preparation_export(plan) is None:
            # Preserve request identity when replaying a frozen legacy H8 PLAN.
            request['preparation']['h8_saved_preparation_hashes'] = archive['hashes']
        else:
            request['preparation']['saved_preparation_export'] = archive
    if stage == "signal" and spectral_signals and not shared_signal:
        request["preparation"]["command"].append("--spectral-signals")
    return request


def preparation_graph(plan, plan_sha, ordered_batches, *, source, assets, budgets, approved):
    """Turn ordered, disjoint batches into the normal frozen round graph."""
    seen = set()
    tasks = []
    for stage, targets in ordered_batches:
        request = preparation_request(plan, plan_sha, stage, targets, source=source, assets=assets)
        outputs = set(request["preparation"]["outputs"])
        if seen & outputs:
            raise ValueError("H-chain preparation target appears in more than one batch")
        seen.update(outputs)
        tasks.append(dict(name=f"hchain-{stage}-{len(tasks)}", request=request, budget=budgets.get(stage, 0),
                          approved=approved, contract=request["original_contract"]))
    return dict(tasks=tasks)


def replacement_adapter(distributed, row, spec, failed_commit, *, repair_runner=False, local_transport=False):
    """Find updated transport that preserves the fixed provider and evaluator."""
    from trottertracks.rpe_preparation_worker import select_preparation_profile

    required = dict(spec.get('required_adapter_files') or {})
    runner = 'scripts/run_rpe_hchain_preparation.py'
    if 'src/trottertracks/rpe_h4_raw_inputs.py' in required:
        # Older H4 requests omitted some evaluator dependencies. Recover their
        # original hashes from the failed adapter's fixed commit before retrying.
        known = transport_module('rpe_hchain_mapper').H4_SIGNAL_ADAPTER_FILES
        missing = [name for name in known if name not in required]
        if missing:
            from trottertracks.rpe_q3_coordinator import fixed_git_blob_sha

            if len(failed_commit) != 40 or any(c not in '0123456789abcdef' for c in failed_commit):
                return None
            root = Path(__file__).resolve().parents[1]
            try:
                required.update({name: fixed_git_blob_sha(root, failed_commit, name) for name in missing})
            except (OSError, ValueError, subprocess.SubprocessError):
                return None

    profiles = dict(distributed.get('preparation_profiles') or {})
    local = distributed.get('local_worker') or {}
    if local.get('host_id'):
        profiles.setdefault(local['host_id'], local)
    hosts = set(profiles)
    for placement in (
        (distributed.get('preparation_provider_hosts') or {}).get('HCHAIN_SCOPED'),
        distributed.get('execution_hosts'),
        (distributed.get('preparation_request_hosts') or {}).get(row['job_id']),
    ):
        if placement is not None:
            hosts.intersection_update(placement)
    # A retry's previous adapter pin must not prevent inspecting the new profile.
    request = {'preparation': {k: v for k, v in spec.items() if k != 'required_adapter_commit'}}
    for host in sorted(hosts, key=lambda host: (host != row['host_id'], host)):
        try:
            manifest = select_preparation_profile(profiles[host], request).get('preparation_adapter_manifest')
        except ValueError:
            continue
        if not manifest or not manifest.get('commit') or manifest['commit'] == failed_commit:
            continue
        files = manifest['files']
        if repair_runner and files.get(runner) == required.get(runner):
            continue
        if required.keys() <= files.keys() and all(
                name == runner or files[name] == sha for name, sha in required.items()):
            return dict(commit=manifest['commit'], files={name: files[name] for name in required})

    # Independent PBS can keep the old adapter pinned and prepare the missing
    # import through the current local transport, alongside the fixed entry.
    local_script = distributed.get('worker_script')
    if (repair_runner and local_transport and 'local' in hosts
            and local_script and Path(local_script).resolve() == Path(__file__).resolve().with_name('run_rpe_q3_worker.py')):
        from trottertracks.rpe_preparation_queue import needs_fixed_h4_price_bootstrap

        try:
            profile = select_preparation_profile(profiles['local'], request)
        except ValueError:
            return None
        manifest = profile.get('preparation_adapter_manifest') or {}
        files = manifest.get('files', {})
        if (manifest.get('commit') == failed_commit and all(files.get(name) == sha for name,sha in required.items())
                and needs_fixed_h4_price_bootstrap(dict(row['request'], preparation=spec), profile)):
            return dict(commit=manifest['commit'], files=required)


def recover_failed_batch(executor, job_id, directory, budgets, *, skip=None):
    """Preserve complete leaves and queue the missing targets of one ended failure."""
    from trottertracks.rpe_preparation_queue import (
        PROVIDER_IMPORT_FAILURE, ended_technical_preparation, preparation_job_id, technical_preparation_successor)

    failure = ended_technical_preparation(executor, job_id, allow_provider_import=True)
    if failure is None:
        return None
    row = failure['row']
    if row['request']['original_contract'].get('automatic_retry') is False:
        return None
    request = technical_preparation_successor(failure)
    spec = request['preparation']
    if spec['provider'] != 'HCHAIN_SCOPED':
        return None
    budget = budgets.get(spec['stage'], 0)
    try:
        plan_sha = spec['inputs']['PLAN.json']
        plan = json.loads(executor.artifact_cache.read_verified_bytes(plan_sha))
        targets_pos = spec['command'].index('--targets') + 1
        targets = json.loads(spec['command'][targets_pos])
        selected = list(leaves(plan, spec['stage'], targets))
    except (OSError, KeyError, IndexError, TypeError, ValueError):
        return None
    import_failure = failure['reason'] == PROVIDER_IMPORT_FAILURE
    if import_failure:
        successor = executor.store.preparation_retry_successor(job_id, row['attempt_id'])
        if successor is not None:
            if successor['state'] == 'ACCEPTED' and successor['adopted_epoch'] is not None:
                return dict(status='PREPARATION_COMPLETE', job_id=successor['job_id'])
            return dict(status='TECHNICAL_RETRY_PENDING', job_id=successor['job_id'], request=successor['request'])
        if skip is not None and skip(request):
            return dict(status='PREPARATION_PRUNED', job_id=job_id)
        if (budget == 0 or not executor.state.approved or executor._user_stop_requested()
                or any((directory / name).exists() for name in spec['outputs'])):
            return None
        repair_runner = failure.get('repair_runner', False)
        local_transport = repair_runner and getattr(executor, '_independent_local_host', lambda _: False)('local')
        adapter = replacement_adapter(executor.distributed, row, spec, failure['adapter_commit'],
                                      repair_runner=repair_runner, local_transport=local_transport)
        if adapter is None:
            return dict(status='PREPARATION_RETRY_WAITING_FOR_SOURCE', job_id=job_id,
                        adapter_commit=failure['adapter_commit'], reason=failure['reason'])
        spec['required_adapter_commit'] = adapter['commit']
        spec['required_adapter_files'] = adapter['files']
    saved = failure['artifacts']
    if not set(saved) <= set(spec['outputs']):
        return None
    missing, reused, remaining = [], {}, []
    for target, (cell, index, name) in zip(targets, selected, strict=True):
        event_name = str(Path(name).with_suffix('.events.json.xz'))
        outputs = [name, event_name] if event_name in spec['outputs'] else [name]
        if all(path in saved for path in outputs):
            try:
                value = json.loads(executor.artifact_cache.read_verified_bytes(saved[name]))
                if value.get('owner') != plan['owner']:
                    return None
                if plan.get('preparation_validation'):
                    if spec['stage']=='signal':
                        transport_module('rpe_q3_evaluation').validate_prepared_signal(value, cell)
                    else:
                        transport_module('rpe_hchain_preparation_validation').price_counts(plan, cell, value, index)
            except (OSError, ValueError, KeyError, TypeError, AttributeError):
                return None
            reused.update((path, saved[path]) for path in reversed(outputs))
        else:
            missing.append(target)
            remaining.extend(outputs)
    if reused:
        try:
            if spec['stage'] == 'signal':
                materialize_scoped_signals(executor.artifact_cache, directory, reused, spec)
            else:
                executor.artifact_cache.materialize(reused, directory, immutable=True)
        except (OSError, ValueError):
            return None
    if not missing:
        return dict(status='PREPARATION_COMPLETE', job_id=job_id, artifacts=reused)
    if ((row['request']['preparation'].get('supersedes_preparation') and not import_failure) or executor._user_stop_requested()
            or not executor.state.approved or budget == 0):
        return None
    spec['command'][targets_pos] = json.dumps(missing, separators=(',', ':'))
    spec['outputs'] = remaining
    if skip is not None and skip(request):
        replacement = preparation_job_id(request)
        if (executor.store.row(replacement) or {}).get('state') in (None, 'CANCELLED'):
            return dict(status='PREPARATION_PRUNED', job_id=job_id)
    replacement = executor.submit_preparation(request, budget=budget, approved=True,
        contract=request['original_contract'], dependencies=spec['dependencies'])
    # Let the normal watcher process the replacement under its own identity,
    # even if its outcome is already available on Resume.
    return dict(status='TECHNICAL_RETRY_PENDING', job_id=replacement, request=request)


SIGNAL_PROGRESS_FILE = 'HCHAIN_SIGNAL_PROGRESS.json'
SIGNAL_PROGRESS_ENV = 'RPE_HCHAIN_SIGNAL_PROGRESS'
SIGNAL_REUSE_ENV = 'RPE_HCHAIN_SIGNAL_REUSE_ROOT'
SIGNAL_REUSE_FILE = 'HCHAIN_REUSED_SIGNALS.json'


def verify_scoped_signal(raw, cell, owner):
    value = json.loads(raw)
    if not isinstance(value, dict) or value.get('owner') != owner:
        raise ValueError('Scoped signal belongs to a different physical schedule')
    transport_module('rpe_q3_evaluation').validate_prepared_signal(value, cell)


def scoped_signal_plan(cache, request):
    plan = json.loads(cache.read_verified_bytes(request['inputs']['PLAN.json']))
    command = request['command']
    targets = json.loads(command[command.index('--targets')+1])
    return plan['owner'], {name: cell for cell, _, name in leaves(plan, 'signal', targets)}


def reuse_published_signals(plan, targets, output):
    """Carry the exact RUN evidence into a retry's complete output set."""
    source = os.environ.get(SIGNAL_REUSE_ENV)
    if not source:
        return targets
    source = Path(source).resolve()
    if not (source/'signals').is_dir():
        return targets
    reused = {}
    missing = []
    for target, (cell, _, name) in zip(targets, leaves(plan, 'signal', targets), strict=True):
        path = source/name
        try:
            if not path.is_file() or path.is_symlink() or path.resolve() != path:
                missing.append(target)
                continue
            raw = path.read_bytes()
            verify_scoped_signal(raw, cell, plan['owner'])
        except (OSError, ValueError, KeyError, TypeError):
            missing.append(target)
            continue
        target_path = output/name
        # Attempts get private copies of a RUN's immutable inputs.
        target_path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=target_path.parent, delete=False) as stream:
            pending = Path(stream.name)
            try:
                stream.write(raw)
                stream.close()
                try:
                    os.link(pending, target_path)
                except FileExistsError:
                    if target_path.is_symlink() or target_path.read_bytes() != raw:
                        raise ValueError('Conflicting retained H-chain signal: '+name)
            finally:
                pending.unlink(missing_ok=True)
        reused[name] = hashlib.sha256(raw).hexdigest()
    if reused:
        transport_package_module('rpe_preparation_worker').put(output/SIGNAL_REUSE_FILE, reused)
    return missing


def matches_published_signal_scope(cache, run, name, checksum, cells, owner):
    """Check both inputs before retaining the RUN's earlier signal."""
    path = run/name
    if path.is_symlink() or path.resolve() != run.resolve()/name or name not in cells:
        return False
    try:
        verify_scoped_signal(path.read_bytes(), cells[name], owner)
        verify_scoped_signal(cache.read_verified_bytes(checksum), cells[name], owner)
    except (OSError, ValueError, KeyError, TypeError):
        return False
    return True


def signal_progress(output, selected):
    progress = os.environ.get(SIGNAL_PROGRESS_ENV)
    if not progress:
        return None
    targets = {output / name: name for _, _, name in selected}
    completed = {}
    transport = transport_package_module('rpe_preparation_worker')

    def saved(path):
        if path not in targets:
            return
        try:
            completed[targets[path]] = transport.file_digest(path)
            transport.put(progress, completed)
        except OSError:
            # Terminal result handling still captures every declared output.
            pass

    return saved


def publish_live_signals(executor, run, requests, seen):
    """Expose individually checked signals from active local PBS attempts."""
    if executor._user_stop_requested():
        return ()
    transport = transport_package_module('rpe_preparation_worker')
    spool = Path((executor.distributed.get('local_worker') or {}).get('work_dir') or run/'worker')
    owners = [row for row in executor.store.owned_rows() if row['host_id'] == 'local'
              and row['state'] == 'RUNNING' and row['method'] == 'PREPARATION:signal'
              and row['attempt_id'] and row['job_id'] in requests]
    current = {(row['job_id'], row['attempt_id']) for row in owners}
    for key in seen.keys() - current:
        del seen[key]
    published = []
    for row in owners:
        job, attempt = key = row['job_id'], row['attempt_id']
        request = requests[job]['preparation']
        if request['provider'] != 'HCHAIN_SCOPED':
            continue
        directory = spool/job/attempt
        accepted = seen.setdefault(key, set())
        try:
            progress = json.loads((directory/SIGNAL_PROGRESS_FILE).read_bytes())
            if not isinstance(progress, dict):
                continue
            pending = progress.keys() - accepted
            if not pending or not progress.keys() <= set(request['outputs']):
                continue
            assignment = transport.read(directory/'ASSIGNMENT.json')
            if (not isinstance(assignment, dict) or assignment.get('job_id') != job
                    or assignment.get('attempt_id') != attempt
                    or assignment.get('request_sha256') != row['request_sha256']):
                continue
            plan_owner, selected = scoped_signal_plan(executor.artifact_cache, request)
        except (OSError, KeyError, ValueError, TypeError):
            continue  # An unfinished or retired producer is still handled by the normal terminal path.
        manifest = {}
        for name in pending:
            try:
                checksum = progress[name]
                source = directory/name
                if source.is_symlink() or not source.resolve().is_relative_to(directory.resolve()):
                    continue
                raw = source.read_bytes()
                if hashlib.sha256(raw).hexdigest() != checksum:
                    continue
                verify_scoped_signal(raw, selected[name], plan_owner)
                executor.artifact_cache.put_stream(checksum, lambda output: output.write(raw))
                manifest[name] = checksum
            except (OSError, KeyError, ValueError, TypeError):
                continue
        if not manifest or executor._user_stop_requested():
            continue
        owner = executor.store.attempt_owner(job)
        if not owner or any(owner[field] != row[field] for field in
                            ('host_id', 'attempt_id', 'request_sha256', 'state')):
            continue
        for name, checksum in sorted(manifest.items()):
            try:
                already_published = (run/name).is_file()
                executor.artifact_cache.materialize({name: checksum}, run, immutable=True)
            except OSError:
                continue  # Keep retrying transient I/O.
            except ValueError:
                if not matches_published_signal_scope(executor.artifact_cache, run, name, checksum, selected, plan_owner):
                    raise
                already_published = True
            accepted.add(name)
            if not already_published:
                published.append(name)
    return tuple(published)


def publish_preparation(executor, job_id, directory, *, wait=False):
    """Expose an accepted batch to the existing scoped candidate assembler."""
    result = executor.preparation_result(job_id, wait=wait, adopt=False)
    if result is not None and result['status'] == 'PREPARATION_FAILED':
        return publish_partial_signals(executor, job_id, directory, result)
    if result is None or result["status"] != "PREPARATION_COMPLETE":
        return result
    spec = executor.store.row(job_id)["request"]["preparation"]
    if spec["provider"] != "HCHAIN_SCOPED" or spec.get("comparison_of"):
        raise ValueError("Expected an ordinary H-chain preparation batch")
    artifacts = result["artifacts"]
    if set(artifacts) != set(spec["outputs"]):
        raise ValueError("Accepted H-chain output names differ from the batch")
    # Consumers use the price JSON as the marker that its event file is ready.
    names = sorted(artifacts, key=lambda name: (not name.endswith(".events.json.xz"), name))
    manifest = {name: artifacts[name] for name in names}
    if spec.get('stage') == 'signal':
        materialize_scoped_signals(executor.artifact_cache, directory, manifest, spec)
    else:
        executor.artifact_cache.materialize(manifest, directory, immutable=True)
    executor.adopt_preparation(job_id)
    return result


def materialize_scoped_signals(cache, run, artifacts, spec):
    try:
        cache.materialize(artifacts, run, immutable=True)
    except ValueError:
        owner, cells = scoped_signal_plan(cache, spec)
        for name, checksum in artifacts.items():
            try:
                cache.materialize({name: checksum}, run, immutable=True)
            except ValueError:
                if not matches_published_signal_scope(cache, run, name, checksum, cells, owner):
                    raise


def interrupted_signal_pool(outcome):
    """Recognize the runner's terminal pool exception, not a generic exit."""
    diagnostic = outcome.get('failure_diagnostic')
    summary = outcome.get('failure_summary')
    return (isinstance(summary, str) and isinstance(diagnostic, dict)
            and summary.startswith('concurrent.futures.process.BrokenProcessPool: ')
            and diagnostic.get('phase') == 'PROVIDER_RETURN'
            and diagnostic.get('provider') == 'HCHAIN_SCOPED'
            and diagnostic.get('scientific_body_started') is True
            and diagnostic.get('signal') is None and not diagnostic.get('field')
            and type(diagnostic.get('returncode')) is int and diagnostic['returncode'] > 0)


def partial_signal_outputs(cache, plan, spec, outcome, *, receipt=None):
    """Identify completed outputs in a terminal signal batch and retain its holds."""
    checks = transport_module('rpe_hchain_preparation_validation')
    if (outcome.get('status') != 'PREPARATION_FAILED'
            or spec['provider'] != 'HCHAIN_SCOPED' or spec['stage'] != 'signal'
            or not checks.enabled(plan) or outcome.get('git_bundles')):
        return None
    artifacts = outcome.get('artifacts', {})
    command = spec['command']
    targets = json.loads(command[command.index('--targets') + 1])
    selected = {name: cell for cell, _, name in leaves(plan, 'signal', targets)}
    if set(selected) != set(spec['outputs']):
        return None
    expected = set(selected)
    if checks.SIGNAL_RANGE_HOLD in artifacts:
        held = json.loads(cache.read_verified_bytes(artifacts[checks.SIGNAL_RANGE_HOLD]))
        if (not isinstance(held, list) or not held or not all(isinstance(name, str) for name in held)
                or len(set(held)) != len(held) or not set(held) <= expected
                or set(artifacts) != (expected - set(held)) | {checks.SIGNAL_RANGE_HOLD}):
            return None
        status = 'PREPARATION_SIGNAL_RANGE_HOLD'
    elif (interrupted_signal_pool(outcome) and receipt
          and receipt.get('provider_session_drained') is True and receipt.get('signal') is None
          and receipt.get('source') == spec['source']
          and type(receipt.get('returncode')) is int
          and receipt.get('returncode') == outcome['failure_diagnostic']['returncode']
          and artifacts and set(artifacts) < expected):
        held = [name for name in selected if name not in artifacts]
        status = 'PREPARATION_SIGNAL_BATCH_INTERRUPTED'
    else:
        return None
    held_ids = [selected[name]['id'] for name in held]
    excluded = set(held)
    return status, held_ids, {name: cell for name, cell in selected.items() if name not in excluded}


def publish_partial_signals(executor, job_id, directory, result):
    """Adopt verified signals while keeping the failed batch and its holds."""
    checks = transport_module('rpe_hchain_preparation_validation')
    artifacts = result.get('artifacts', {})
    if checks.SIGNAL_RANGE_HOLD not in artifacts and not interrupted_signal_pool(result):
        return result
    spec = executor.store.row(job_id)['request']['preparation']
    if spec['provider'] != 'HCHAIN_SCOPED' or spec['stage'] != 'signal':
        return result
    cache = executor.artifact_cache
    try:
        plan = json.loads(cache.read_verified_bytes(spec['inputs']['PLAN.json']))
        receipt = None
        if checks.SIGNAL_RANGE_HOLD not in artifacts:
            receipt = json.loads((Path(result['job'])/'PREPARATION_RECEIPT.json').read_bytes())
        partial_result = partial_signal_outputs(cache, plan, spec, result, receipt=receipt)
        if partial_result is None:
            return result
        status, held_ids, accepted = partial_result
        validate = transport_module('rpe_q3_evaluation').validate_prepared_signal
        for name, cell in accepted.items():
            value = json.loads(cache.read_verified_bytes(artifacts[name]))
            if value.get('owner') != plan['owner']:
                return result
            validate(value, cell)
    except (AttributeError, IndexError, KeyError, OSError, TypeError, ValueError):
        return result
    materialize_scoped_signals(cache, directory, {name: artifacts[name] for name in sorted(accepted)}, spec)
    executor.adopt_preparation(job_id)
    return dict(result, status=status, held_signal_ids=held_ids)


# The provider's fixed state (including H8 shared TailSpectrum buffers) is
# initialized once before fork. Each child computes only its assigned leaf.
_SIGNAL_EVALUATOR = None
# The measured dense scale-up used up to four single-BLAS worker threads.
MAX_OUTER_POWER_THREADS = 4


def _signal_leaf(cell):
    return _SIGNAL_EVALUATOR(cell)


def _powered_signal_leaf(cell, threads):
    return _SIGNAL_EVALUATOR(cell, outer_threads=threads)


def signal_memory_headroom():
    resources = transport_package_module('rpe_q3_resources').resource_snapshot({})
    observed = [resources[key] for key in ('machine_mem_available_bytes', 'remaining_group_memory_bytes')
                if resources.get(key) is not None]
    # Share node headroom with other attempts and the ordinary signal workers.
    return min(observed, default=0) // 2


def mixed_signal_results(pool, cells, cpus, power, memory_headroom, *, indexed=False):
    ordinary = deque(index for index in range(len(cells)) if index not in power)
    powered = sorted(power, key=lambda i: power[i][2], reverse=True)
    active, finished = {}, {}
    next_result = 0
    remaining = len(cells)
    while remaining:
        idle = cpus - sum(width for _, width, _ in active.values())
        extra_bytes = (memory_headroom() - sum(size for _, _, size in active.values())) if powered else 0
        while idle and (ordinary or powered):
            # Start an ordinary candidate alongside the dense work whenever
            # the batch contains both. The following offers can refill either.
            index = threads = size = None
            if not ordinary or any(width == 1 for _, width, _ in active.values()):
                for candidate in powered:
                    required, scratch, _ = power[candidate]
                    if required <= idle and scratch <= extra_bytes:
                        index, threads, size = candidate, min(idle, MAX_OUTER_POWER_THREADS), scratch
                        powered.remove(candidate)
                        break
            if index is None:
                if ordinary:
                    index = ordinary.popleft()
                elif not active or all(power[i][1] > extra_bytes for i in powered):
                    # No credible memory fit. Keep feeding the ordinary
                    # evaluator instead of waiting for optional acceleration.
                    index = powered.pop(0)
                else:
                    break
                threads, size = 1, 0
            if threads == 1:
                dispatched = pool.submit(_signal_leaf, cells[index])
            else:
                dispatched = pool.submit(_powered_signal_leaf, cells[index], threads)
            active[dispatched] = (index, threads, size)
            idle -= threads
            extra_bytes -= size
        completed, _ = wait(active, return_when=FIRST_COMPLETED)
        for result in completed:
            index, _, _ = active.pop(result)
            value = result.result()
            if indexed:
                yield index, value
            else:
                finished[index] = value
            remaining -= 1
        while next_result in finished:
            yield finished.pop(next_result)
            next_result += 1


def signal_results(provider, cells, cpus, *, evaluate=None, memory_headroom=None, indexed=False):
    global _SIGNAL_EVALUATOR
    signal = provider.signal if evaluate is None else evaluate
    workers = min(cpus, len(cells))
    limit = min(cpus, MAX_OUTER_POWER_THREADS)
    requirements = getattr(signal, 'outer_resources', None) if limit > 1 else None
    power = ({index: need for index, cell in enumerate(cells)
              if (need := requirements(cell, limit)) is not None} if requirements is not None else {})
    if workers <= 1 and not power:
        values = map(signal, cells)
        yield from (enumerate(values) if indexed else values)
        return
    previous = _SIGNAL_EVALUATOR
    _SIGNAL_EVALUATOR = signal
    try:
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("fork")) as pool:
            if power:
                yield from mixed_signal_results(pool, cells, cpus, power,
                                                memory_headroom or signal_memory_headroom, indexed=indexed)
            elif indexed:
                futures = {pool.submit(_signal_leaf, cell): index for index, cell in enumerate(cells)}
                for future in as_completed(futures):
                    yield futures[future], future.result()
            else:
                yield from pool.map(_signal_leaf, cells)
    finally:
        _SIGNAL_EVALUATOR = previous


def declared_signal(provider, contract, inputs, cell, *, propagation=None):
    """Run the shared lightweight checks with the provider's fixed H4 inputs."""
    options = {} if propagation is None else {'propagation': propagation}
    if cell['method'] == 'PR' and contract.get('pr_df_signal_recipe'):
        from importlib import import_module
        evaluator = import_module(h4_raw_adapter().__package__ + '.pr_rpe_signal_provider')
        context, job = inputs(cell)
        if propagation is not None and job.get('kind') != h4_raw_adapter().SCOPED_REQUEST:
            options = {}
        evaluate, arguments = evaluator.scoped_exploratory_signal, (context, job, cell)
    elif cell['method'] in ('FULL', 'B0I') and contract.get('pf_signal_recipe'):
        from importlib import import_module
        evaluator = import_module(h4_raw_adapter().__package__ + '.baseline_signal_numerics')
        evaluate, arguments = evaluator.scoped_exploratory_pf_signal, (inputs(cell), cell)
    else:
        return provider.signal(cell)
    try:
        return evaluate(*arguments, **options)
    except FloatingPointError as error:
        raise ValueError('RAW_OUTCOME_RANGE') from error


def validate_signal_leaf(evaluate, system, cell, *, legacy=False, outer_threads=1):
    """Keep a range failure local while other errors still fail the batch."""
    try:
        value = evaluate(cell, outer_threads=outer_threads) if outer_threads > 1 else evaluate(cell)
        transport_module('rpe_q3_evaluation').validate_prepared_signal(value, cell)
        return value
    except (ValueError, FloatingPointError) as error:
        reason = str(error)
        normalization_error = reason in ('Invalid raw signal normalizer', 'Nonfinite raw signal head diagnostic')
        if legacy:
            if isinstance(error, FloatingPointError):
                if system == 'H4':
                    return None
                raise
            if reason in ('RAW_OUTCOME_RANGE', 'Invalid normalized H8 raw measurement mean',
                          f'Invalid normalized {system} raw measurement mean') or (system == 'H4' and normalization_error):
                return None
            raise
        if (normalization_error or reason == 'RAW_OUTCOME_RANGE'
                or re.fullmatch(r'Invalid normalized H[0-9]+ raw measurement mean', reason)):
            return None
        raise


@contextmanager
def price_axis_slot(provider, cpus):
    """Use the fixed provider's existing two-axis fork path, not a new compiler."""
    if cpus <= 1:
        yield
        return
    pool = getattr(provider, "pool", None)
    if (pool is None or not hasattr(pool, "_axis_slot") or not hasattr(pool, "AXIS_RESERVED")
            or not callable(getattr(pool, "use_spare_axis", None))):
        raise ValueError("Fixed H-chain provider does not support reserved parallel price axes")
    prior = pool._axis_slot
    pool._axis_slot = mp.get_context("fork").Value("i", pool.AXIS_RESERVED)
    try:
        yield
    finally:
        pool._axis_slot = prior


def preparation_cpus():
    """Only the worker's selected per-attempt CPU reservation may enable parallelism."""
    value = int(os.environ.get("RPE_HCHAIN_PREPARATION_CPUS", "1"))
    if value < 1:
        raise ValueError("H-chain preparation CPU reservation must be positive")
    affinity = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
    return min(value, affinity)


class StartupMismatch(ValueError):
    """The numerical startup did execute; no preparation leaf may follow."""

    def __init__(self, field, expected, observed):
        self.field = field
        self.expected = expected
        self.observed = observed
        super().__init__('HCHAIN_STARTUP_MISMATCH: '+field)


def run(plan, stage, targets, assets, output, provider, *, prepare_spectra=None, signal_primitives=None, cpus=1,
        check_startup=False, check_full_startup=False, export_adaptive_plan=False, on_validated=None):
    if check_full_startup and (stage is not None or targets is not None or not check_startup):
        raise ValueError('Full startup check is identity-only and has no individual targets')
    if stage == 'signal' and not check_startup and targets:
        targets = reuse_published_signals(plan, targets, output)
        if not targets:
            return
    selected = [] if check_full_startup else list(leaves(plan, stage, targets))
    progress_file = os.environ.get('RPE_HCHAIN_PRICE_PROGRESS') if stage == 'audit' else None

    def price_progress(phase, target=None):
        if not progress_file:
            return
        try:
            with Path(progress_file).open('a', encoding='utf-8') as log:
                log.write(json.dumps(dict(stage=phase, target=target, monotonic=time.monotonic()))+'\n')
        except OSError:
            pass  # Progress telemetry cannot change a scientific outcome.

    price_progress('PROVIDER_STARTUP')
    validation = None
    if 'preparation_validation' in plan:
        checks = transport_module('rpe_hchain_preparation_validation')
        if checks.enabled(plan):
            validation = checks
    # Only a new provider explicitly declaring this interface may choose a
    # prefix-scoped startup. Full identity checks and historical providers
    # retain the existing complete startup path and comparisons.
    prefixes = None
    scoped_prices = (stage in ('compile', 'audit') and validation is not None
                     and plan['preparation_validation'] == validation.COMMON
                     and 'methods' in plan['scope'] and 'rank' in plan['binding'])
    startup_scope = plan['scope']
    if scoped_prices:
        prefixes = tuple(sorted({cell['prefix'] for cell, _, _ in selected}))
        startup_scope = validation.price_startup_scope(startup_scope, plan['binding']['rank'], prefixes)
    signal_mode = None
    policy = None
    startup_engine = None
    raw_propagation_mode = None
    selection = None
    live_signal = False
    if (stage == 'signal' or check_full_startup) and 'signal_backend' in plan:
        engine = transport_module('rpe_hchain_signal')
        policy = engine.declared_signal_backend(plan)
        if 'startup' in policy:
            startup_engine = transport_module('rpe_hchain_signal_startup')
            snapshot = assets / engine.SIGNAL_SNAPSHOT_FILES[plan['scope']['system']]
            raw_input = engine.fixed_raw_signal(plan)
            live_signal = engine.uses_live_signal_startup(policy)
            if live_signal:
                resources = transport_package_module('rpe_q3_resources')
                cells = [cell for cell, _, _ in selected]
                identity = hashlib.sha256(json.dumps([plan, targets], sort_keys=True,
                    separators=(',', ':'), allow_nan=False).encode()).hexdigest()
                record = None
                if not check_startup:
                    assigned_record = os.environ.get(startup_engine.SIGNAL_MODE_ENV)
                    record = (Path(assigned_record) if assigned_record
                              else output/'signal-startup'/(identity + '.json'))
                selection = startup_engine.live_snapshot_mode(snapshot, plan['scope'], policy,
                    cells, max(1, min(cpus, len(cells))), lambda: resources.resource_snapshot({}),
                    fixed_raw=raw_input, record=record, identity=identity)
    try:
        if startup_engine is not None:
            if raw_input:
                _, raw_propagation_mode = (startup_engine.snapshot_mode(snapshot, plan['scope'], policy)
                                            if selection is None else selection)
                state = provider.startup(assets, startup_scope)
            else:
                state, signal_mode = startup_engine.startup(provider, assets, snapshot, plan['scope'], policy,
                                                            engine.sparse_action, selection=selection)
        elif not check_full_startup and (plan.get('provider_contract') or {}).get('startup_prefixes') is True:
            prefixes=tuple(sorted({cell['prefix'] for cell,_,_ in selected}))
            state=provider.startup(assets,startup_scope,prefixes=prefixes)
        else:
            state = provider.startup(assets, startup_scope)
    except StartupMismatch:
        raise
    except Exception as error:
        # Startup has entered the numerical provider. Preserve its failure as
        # a consumed attempt, not as a prelaunch rejection or retry grant.
        print(json.dumps(dict(event='HCHAIN_STARTUP_EXCEPTION', error=type(error).__name__,
                              detail=str(error)), default=str), flush=True)
        field = 'startup_io_error' if isinstance(error, OSError) else 'startup_exception'
        raise StartupMismatch(field, 'successful fixed startup', str(error)) from error
    def mismatch(field, expected, observed):
        if observed != expected:
            # Keep exact evidence in the body log; no tolerance or retry.
            print(json.dumps(dict(event='HCHAIN_STARTUP_MISMATCH', field=field,
                                  expected=expected, observed=observed), default=str), flush=True)
            raise StartupMismatch(field, expected, observed)
    for field in ('binding', 'target', 'compiler'):
        mismatch(field, plan[field], getattr(state, field))
    if policy is not None:
        try:
            selected_policy = policy if signal_mode is None else dict(policy, mode=signal_mode)
            signal_mode = engine.select_signal_mode(provider, state, selected_policy, raw=engine.fixed_raw_signal(plan))
        except ValueError as error:
            mismatch('signal_backend', policy['mode'], str(error))
    if 'verified_saved_preparations' in plan:
        expected = plan['verified_saved_preparations']
        if prefixes is not None:
            requested = {str(prefix) for prefix in prefixes}
            expected = {key: value for key, value in expected.items() if key in requested}
        sources = getattr(state, 'preparation_sources', None)
        if sources is not None:
            mismatch('verified_saved_preparations', expected, {str(key): value for key, value in sources.items()})
        elif expected:
            for key, value in expected.items():
                prepared = state.preparations.get(int(key))
                mismatch('verified_saved_preparations', value.get('scoped', value['saved']),
                         getattr(prepared, 'preparation_hash', None))
    restored_plan = {"cases": state.cases}
    if check_full_startup:
        # The adopted plan may be a retained subset of the full scope. Check
        # every case and every complete calibration design, not just one
        # batch, against the same single numerical startup.
        restored_plan["designs"] = list(provider.calibration_design(state.cases,plan["scope"]).values())
        expected_cases=plan["cases"]
        verified_cases = state.cases
        if 'horizons' in plan['scope']:
            mapper = transport_module('rpe_hchain_mapper')
            verified_cases = mapper.horizon_cases(plan['scope'], state.cases, state.binding, provider.digest)
        actual_cases={case["id"]:case for case in verified_cases}
        if len(actual_cases)!=len(verified_cases) or len({case["id"] for case in expected_cases})!=len(expected_cases):
            raise ValueError('Duplicate case ID in full startup check')
        for case in expected_cases:
            mismatch('case:'+case['id'],case,actual_cases.get(case['id']))
        def canonical(value):
            return json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)
        restored_designs=Counter(map(canonical,restored_plan["designs"]))
        for design in plan["designs"]:
            encoded=canonical(design)
            if restored_designs[encoded]<=0:
                mismatch('calibration_design',design,None)
            restored_designs[encoded]-=1
        counts={}
        for kind in ('signal','compile','audit'):
            expected_inputs=planned_inputs(plan,kind)
            actual_inputs=planned_inputs(restored_plan,kind)
            for cid,cell in expected_inputs.items():
                mismatch(kind+':'+cid,cell,actual_inputs.get(cid))
            counts[kind]=len(expected_inputs)
        exported = {}
        if export_adaptive_plan:
            mapping=transport_module('rpe_hchain_mapper').mapper_from_startup(plan, state, provider)
            output.mkdir(parents=True, exist_ok=True)
            path=output/'ADAPTIVE_PLAN.json'
            value=dict(plan, adaptive_kappa_mapper=mapping)
            if path.exists():
                if json.loads(path.read_bytes()) != value:
                    raise ValueError('Existing adaptive seed PLAN differs')
            else:
                provider.write(path,value)
            exported = dict(adaptive_plan=dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
        return dict(status='HCHAIN_STARTUP_IDENTITY_PASS',leaf_calls=0,numerical_startup=True,
                    full_plan=True,cases=len(expected_cases),designs=len(plan["designs"]),
                    restored_cases=len(verified_cases),restored_designs=len(restored_plan["designs"]),
                    schedules=counts,**exported)
    if (stage == 'signal' or plan.get('matched_pr_price') is True) and plan.get('adaptive_cases'):
        try:
            packet = plan
            if scoped_prices:
                packet = dict(plan, adaptive_cases=[case for case in plan['adaptive_cases'] if case['prefix'] in prefixes])
            restored_plan['cases'] = transport_module('rpe_hchain_mapper').restore_worker_cases(packet,state,provider)
        except (ValueError, KeyError, TypeError) as error:
            raise StartupMismatch('adaptive_case', 'verified fixed family and mapper', str(error)) from error
    if stage != "signal":
        if plan.get('adaptive_price_calibration') is True:
            pricing = transport_module('rpe_hchain_adaptive_price')
            if plan.get('leader_direct'):
                if stage != 'compile' or plan['binding']['system'] not in ('H4','H6','H8') or plan.get('samer_calibration'):
                    raise ValueError('Expected a direct leader compile')
                # Only exact cells of independently restored schedules can match.
                ids = {cell['id'] for cell,_,_ in selected}
                restored_plan['designs'] = [dict(anchors=[c for case in restored_plan['cases']
                    for c in case['rounds'] if c['id'] in ids], holdout=None)]
            elif plan.get('samer_calibration'):
                # Restore from the same verified case, including minimum R.
                restored_plan['designs'] = pricing.samer_designs(restored_plan['cases'],
                                                                  plan['samer_calibration'], provider)
            else:
                restored_plan["designs"] = pricing.allowed_designs(state.cases, provider)
            if plan.get('matched_pr_price') is True and not plan.get('samer_calibration') and not plan.get('leader_direct'):
                policy = (transport_package_module('rpe_price_policy').PricePolicy(**plan['price_policy'])
                          if plan.get('price_policy') else None)
                for design in pricing.matched_designs(restored_plan['cases'], provider,
                        **({'policy':policy} if policy is not None else {}),
                        all_formulas=plan.get('matched_pr_all_formulas') is True,
                        domain_validation=plan.get('pr_price_domain_validation') is True).values():
                    refinement = plan.get('price_refinement')
                    if refinement:
                        if not policy or design['holdout']['id']!=refinement['root']:
                            continue
                        for failed, campaign in refinement['trace']:
                            point, = [p for cohort in design['domain_checks'] for p in cohort if p['id']==failed]
                            children = pricing.refined_domains(design,point,provider,policy.for_cell(point))
                            design, = [child for child in children if child['campaign_id']==campaign]
                    restored_plan['designs'].append(dict(anchors=design['anchors'], holdout=None))
                    restored_plan['designs'].extend(dict(anchors=[], holdout=point)
                                                     for point in design['adaptive_holdouts'])
        else:
            restored_plan["designs"] = provider.calibration_design(state.cases, plan["scope"]).values()
    if stage != 'signal' and plan.get('adaptive_price_calibration') is True:
        # A probe can be an anchor in one campaign and a holdout in another.
        # Check the requested role without excluding proofs used by other fits.
        restored = {}
        for design in restored_plan['designs']:
            role = design['anchors'] if stage == 'compile' else (design['holdout'],)
            for cell in role:
                if cell is not None:
                    restored.setdefault(cell['id'], []).append(cell)
        for cell, _, _ in selected:
            choices = restored.get(cell['id'], [])
            if cell not in choices:
                mismatch('schedule:'+cell['id'], cell, choices)
    else:
        restored = planned_inputs(restored_plan, stage)
        for cell, _, _ in selected:
            mismatch('schedule:'+cell['id'], cell, restored.get(cell['id']))
    if on_validated is not None:
        if not check_startup or stage != 'signal':
            raise ValueError('Determination requires a verified physical signal scope')
        provider.STATE = state
        return on_validated(state)
    if check_startup:
        return dict(status='HCHAIN_STARTUP_IDENTITY_PASS',leaf_calls=0, numerical_startup=True)
    previous_state = getattr(provider, 'STATE', None) if scoped_prices else None
    provider.STATE = state
    owner = plan["owner"]
    cohort = plan.get("price_cohort", "H6_SCOPE_" + owner)
    if type(cpus) is not int or cpus < 1:
        raise ValueError("H-chain preparation CPU reservation must be positive")
    if stage == "signal":
        cells = [cell for cell, _, _ in selected]
        evaluate = None
        if signal_mode is None and prepare_spectra is not None:
            if getattr(state, 'tail', None) is not None and getattr(state, 'actions', None) is None:
                import h8_scope_backend
                evaluate = transport_module('rpe_hchain_signal').dense_spectral_signal(provider, state, cells, h8_scope_backend)
            elif getattr(state, 'actions', None) is not None and callable(getattr(provider, 'scalar', None)):
                # Legacy spectral PLANs already select this Taylor law. The
                # common transport accelerates it without altering the PLAN.
                engine = transport_module('rpe_hchain_signal')
                evaluate = engine.state_vector_signal(provider, state, cells,
                    transport_module('rpe_hchain_signal_primitives'), spectral=True, manage_phase_cache=None)
            else:
                prepare_spectra(state, iter(cells))
        fixed_evaluator = None
        contract = dict(plan.get('provider_contract') or {})
        if contract.get('pr_df_signal_recipe') or contract.get('pf_signal_recipe'):
            inputs = getattr(provider, 'h4_raw_signal_input', None)
            index = contract.get('h4_signal_request_index')
            if index or (inputs is None and contract.get('pf_signal_recipe')):
                source_root = Path(subprocess.check_output(['git', 'rev-parse', '--show-toplevel'],
                    cwd=Path(provider.__file__).resolve().parent, text=True).strip())
                lambdas = state.lambdas if contract.get('h4_scoped_pr_df_requests') is True else None
                adapter = h4_raw_adapter()
                M = plan['scope']['M']
                sparse_blocks = startup_engine.sparse_blocks if raw_propagation_mode == 'state_vector' else None
                inputs = adapter.FixedH4RawInputs(source_root, assets, plan['binding'], index, lambdas=lambdas,
                    terminal_round=M == 13 and adapter.scoped_horizon(M, contract), sparse_blocks=sparse_blocks)
                for cell in cells:
                    if ((cell['method'] == 'PR' and index)
                            or (cell['method'] in ('FULL', 'B0I') and contract.get('pf_signal_recipe'))):
                        context = inputs(cell)  # Share validated contexts with forked workers.
                        if live_signal:
                            if cell['method'] == 'PR':
                                context, _ = context
                            mismatch('signal_dimension', selection[0], context.state.size)
            if contract.get('pr_df_signal_recipe') and any(cell['method'] == 'PR' for cell in cells):
                if inputs is None or (not index and not callable(getattr(provider, 'h4_raw_signal_input', None))):
                    raise ValueError('Declared H4 PR-DF recipe requires fixed worker inputs')
            if inputs is not None:
                propagation = None
                if raw_propagation_mode is not None:
                    primitives = transport_module('rpe_hchain_signal_primitives')
                    propagation = partial(engine.fixed_raw_propagation, raw_propagation_mode, primitives)
                fixed_evaluator = partial(declared_signal, provider, contract, inputs, propagation=propagation)
        if signal_mode is not None:
            if policy.get('shared_primitives') and (signal_mode == 'state_vector' or policy['spectral_tail']):
                signal_primitives = transport_module('rpe_hchain_signal_primitives')
            evaluate = engine.evaluate_batch(provider, state, cells, signal_primitives, signal_mode,
                                             spectral=policy['spectral_tail'], fixed_evaluator=fixed_evaluator,
                                             manage_phase_cache=None if live_signal else policy.get('manage_phase_cache', False))
        elif fixed_evaluator is not None:
            evaluate = fixed_evaluator
        if validation is not None:
            original = evaluate or provider.signal
            evaluate = partial(validate_signal_leaf, original, plan['scope'].get('system'),
                               legacy=plan['preparation_validation'] == validation.LEGACY)
            if hasattr(original, 'outer_resources'):
                evaluate.outer_resources = original.outer_resources
        progress = signal_progress(output, selected)
        values = signal_results(provider, cells, cpus, evaluate=evaluate, indexed=progress is not None)
        indexed_values = values if progress is not None else enumerate(values)
        held = []
        for index, value in indexed_values:
            _, _, name = selected[index]
            if validation is not None and value is None:
                held.append(name)
                continue
            path = output / name
            path.parent.mkdir(parents=True, exist_ok=True)
            provider.write(path, dict(value, owner=owner))
            if progress is not None:
                progress(path)
        if held:
            output.mkdir(parents=True, exist_ok=True)
            provider.write(output / validation.SIGNAL_RANGE_HOLD, held)
            raise ValueError('RAW_OUTCOME_RANGE')
    else:
        from contextlib import nullcontext

        try:
            if scoped_prices and hasattr(provider, 'prepare_price_prefixes'):
                provider.prepare_price_prefixes(state, prefixes)
            for cell, index, name in selected:
                path = output / name
                path.parent.mkdir(parents=True, exist_ok=True)
                price_progress('PRICE_MEASUREMENT', name)
                context = nullcontext()
                if plan.get('pr_df_price_lowering'):
                    context = transport_module('rpe_hchain_price_lowering').price_context(plan, provider, state, cell)
                with price_axis_slot(provider, cpus), context as lowering:
                    value = provider.price(cell, index, cohort)
                price_progress('PRICE_VALIDATION', name)
                if lowering is not None:
                    value['pr_df_price_lowering'] = lowering
                receipt = dict(value, owner=owner)
                if validation is not None:
                    prepared = state.preparations[cell['prefix']]
                    if receipt.get('preparation_hash') != prepared.preparation_hash:
                        raise ValueError('Scoped price receipt differs from the worker preparation')
                    validation.price_counts(plan, cell, receipt, index)
                price_progress('PRICE_WRITE', name)
                provider.write_price(path, receipt)
                price_progress('PRICE_SAVED', name)
        finally:
            if scoped_prices:
                provider.STATE = previous_state


def write_startup_failure(output, plan_bytes, stage, field, *, numerical_startup):
    # The provider can add its own packages to sys.path during startup.
    receipt = dict(schema='HCHAIN_STARTUP_FAILURE_V1', plan_sha256=hashlib.sha256(plan_bytes).hexdigest(),
                   stage=stage, field=field, numerical_startup=numerical_startup, leaf_started=False,
                   automatic_retry=False,
                   budget_disposition='CONSUMED_STARTUP' if numerical_startup else 'NOT_STARTED')
    try:
        output.mkdir(parents=True, exist_ok=True)
        path = output/'HCHAIN_STARTUP_FAILURE.json'
        temporary = path.with_name(path.name+'.tmp-'+str(os.getpid()))
        temporary.write_text(json.dumps(receipt, indent=2)+'\n')
        temporary.replace(path)
    except OSError as error:
        print('Startup diagnostic write failed: '+str(error), file=sys.stderr, flush=True)


def load_fixed_h4_price_dependencies(provider, stage):
    if (stage not in ('compile', 'audit') or provider.__name__ != 'h4_scope_worker'
            or not hasattr(provider, 'prepare_price_prefixes')):
        return
    # Older fixed H4 workers import CircuitPieces before registering their
    # archived provider. Do the registration before any numerical startup.
    import importlib

    fixed_scripts = Path(provider.__file__).resolve().parent
    backend = importlib.import_module('h2_scope_backend')
    if Path(backend.__file__).resolve() != fixed_scripts/'h2_scope_backend.py':
        raise ValueError('H4 fingerprint loader is outside the fixed provider view')
    backend.use_archived_fingerprint()
    circuits = importlib.import_module('h2_df.h2_df_circuits')
    if Path(circuits.__file__).resolve() != fixed_scripts/'h2_df_circuits.py':
        raise ValueError('H4 circuit dependencies are outside the fixed provider view')
    return circuits


def fixed_price_provider(provider, stage):
    """Use the saved H4 phase in both preparation and determination."""
    circuits = load_fixed_h4_price_dependencies(provider, stage)
    prices = transport_package_module('rpe_hchain_price_lowering')
    if hashlib.sha256(Path(provider.__file__).read_bytes()).hexdigest() == prices.ARCHIVED_H4_PRICE_PROVIDER_SHA256:
        original_price = provider.price

        def price(cell, index, cohort):
            if cell['method'] != 'PR':
                return original_price(cell, index, cohort)
            state = provider.STATE
            provider.prepare_price_prefixes(state, (cell['prefix'],))
            return prices.price_fixed_pr(state, cell, index, cohort, native_price=provider.native_price,
                                         lowering=provider.controlled_zz(circuits))

        return price
    return getattr(provider, 'price', None)


def run_fixed_price_entry():
    """Run the pinned entry with the supported archived-provider compatibility fixes."""
    import importlib
    import runpy

    entry = Path(sys.argv[2]).resolve()
    args = sys.argv[3:]
    provider_path = Path(args[args.index('--provider')+1]).resolve()
    stage = args[args.index('--stage')+1]
    plan_bytes = Path(args[args.index('--plan')+1]).read_bytes()
    output = Path(args[args.index('--output')+1])
    if (entry.name != Path(__file__).name or stage not in ('compile','audit')
            or (json.loads(plan_bytes).get('provider_contract') or {}).get('worker_module') != 'h4_scope_worker'):
        raise ValueError('Fixed price bootstrap requires the legacy H4 price entry')
    sys.path[:1] = [str(provider_path), str(entry.parent)]
    try:
        provider = importlib.import_module('h4_scope_worker')
        if Path(provider.__file__).resolve().parent != provider_path:
            raise ValueError('H4 preparation worker is outside the fixed provider view')
        if (price := fixed_price_provider(provider, stage)) is not None:
            provider.price = price
    except ImportError:
        write_startup_failure(output, plan_bytes, stage, 'provider_import', numerical_startup=False)
        raise
    sys.argv = [str(entry), *args]
    runpy.run_path(str(entry), run_name='__main__')


def run_fixed_signal_entry():
    """Apply the common signal receipt checks in the selected old runner."""
    from importlib.util import module_from_spec, spec_from_file_location

    entry = Path(sys.argv[2]).resolve(strict=True)
    args = sys.argv[3:]
    if entry.name != Path(__file__).name or args[args.index('--stage')+1] != 'signal':
        raise ValueError('Fixed signal bootstrap requires a scoped signal entry')
    evaluation = transport_module('rpe_q3_evaluation')
    sys.path[0] = str(entry.parent)
    sys.argv = [str(entry), *args]
    spec = spec_from_file_location('_rpe_fixed_signal_entry', entry)
    runner = module_from_spec(spec)
    # The fixed runner sends named functions through its fork pool.
    sys.modules[spec.name] = runner
    spec.loader.exec_module(runner)
    fixed = vars(runner)
    load_transport = fixed.get('transport_module')
    if load_transport is not None:
        def load(name):
            if name == 'rpe_q3_evaluation':
                module = load_transport(name)
                module.valid_raw_mean = evaluation.valid_raw_mean
                return module
            return load_transport(name)

        fixed['transport_module'] = load
    load_package = fixed.get('transport_package_module')
    if load_package is not None:
        def load_scoped_package(name):
            module = load_package(name)
            # A fixed producer can import the validator in its package before
            # it creates a receipt. Keep that check aligned with the leaf check.
            if module.__package__ and name != 'rpe_q3_evaluation':
                package_evaluation = load_package('rpe_q3_evaluation')
                if module.__package__ == package_evaluation.__package__:
                    package_evaluation.valid_raw_mean = evaluation.valid_raw_mean
            return module

        fixed['transport_package_module'] = load_scoped_package
    needs_leaf_validation = 'validate_signal_leaf' not in fixed
    fixed_signal_results = fixed.get('signal_results')
    if needs_leaf_validation and fixed_signal_results is not None:
        def validated_results(provider, cells, *args, **kwargs):
            for cell, value in zip(cells, fixed_signal_results(provider, cells, *args, **kwargs), strict=True):
                evaluation.validate_prepared_signal(value, cell)
                yield value

        fixed['signal_results'] = validated_results
    if (os.environ.get(SIGNAL_PROGRESS_ENV) or os.environ.get(SIGNAL_REUSE_ENV)) and (
            fixed_run := fixed.get('run')) is not None:
        def run_with_progress(plan, stage, targets, assets, output, provider, **kwargs):
            if kwargs.get('check_startup') or kwargs.get('check_full_startup') or not targets:
                return fixed_run(plan, stage, targets, assets, output, provider, **kwargs)
            targets = reuse_published_signals(plan, targets, output)
            if not targets:
                return
            selected = list(leaves(plan, stage, targets))
            progress = signal_progress(output, selected)
            if progress is None:
                return fixed_run(plan, stage, targets, assets, output, provider, **kwargs)
            write = provider.write
            original_results = fixed.get('signal_results')
            prewritten = set()

            def write_signal(path, value, **options):
                if path in prewritten:
                    prewritten.remove(path)
                    return  # Its exact value was written before yielding in the fixed order.
                result = write(path, value, **options)
                progress(path)
                return result

            # The fixed plain fork pool returns in input order. Keep that
            # iterator contract, but write each result as its evaluator returns.
            if original_results and '_SIGNAL_EVALUATOR' in fixed and 'mixed_signal_results' not in fixed:
                paths = {cell['id']: output/name for cell, _, name in selected}

                def emit_results(provider, cells, cpus, *, evaluate=None):
                    evaluate = provider.signal if evaluate is None else evaluate
                    finished = {}
                    next_result = 0
                    # A plain wrapper retains the fixed evaluator's CPU model.
                    # The common completion iterator associates each value with its input index.
                    for index, value in signal_results(provider, cells, cpus,
                                                       evaluate=lambda cell: evaluate(cell), indexed=True):
                        cell = cells[index]
                        if needs_leaf_validation:
                            evaluation.validate_prepared_signal(value, cell)
                        if value is not None:
                            path = paths[cell['id']]
                            path.parent.mkdir(parents=True, exist_ok=True)
                            write_signal(path, dict(value, owner=plan['owner']))
                            prewritten.add(path)
                        finished[index] = value
                        while next_result in finished:
                            yield finished.pop(next_result)
                            next_result += 1

                fixed['signal_results'] = emit_results
            provider.write = write_signal
            try:
                return fixed_run(plan, stage, targets, assets, output, provider, **kwargs)
            finally:
                provider.write = write
                if original_results is not None:
                    fixed['signal_results'] = original_results

        fixed['run'] = run_with_progress
    return runner.main()


def main():
    os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
                      QISKIT_PARALLEL="FALSE", RAYON_NUM_THREADS="1")
    if sys.argv[1:2] == ['--fixed-price-entry']:
        return run_fixed_price_entry()
    if sys.argv[1:2] == ['--fixed-signal-entry']:
        return run_fixed_signal_entry()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", type=Path, required=True)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stage", choices=("signal", "compile", "audit"))
    parser.add_argument("--targets", type=json.loads)
    parser.add_argument("--spectral-signals", action="store_true")
    parser.add_argument("--check-startup", action="store_true",
                        help="Run numerical provider startup and compare identity only; requires scientific execution permission")
    parser.add_argument("--check-full-startup",action="store_true",
                        help="One numerical startup, check every planned case/design and no leaves")
    parser.add_argument('--export-adaptive-plan', action='store_true',
                        help='Retain the exact mapper from the approved full startup; do not execute additional leaves')
    args = parser.parse_args()
    if args.check_full_startup:
        if not args.check_startup or args.stage is not None or args.targets is not None or args.spectral_signals:
            parser.error("Full startup requires --check-startup and no stage/targets/spectral signals")
    elif args.stage is None or args.targets is None:
        parser.error("--stage and --targets are required for a batch")
    if args.export_adaptive_plan and not args.check_full_startup:
        parser.error('--export-adaptive-plan requires --check-full-startup')
    sys.path.insert(0, str(args.provider))
    import importlib
    plan_bytes=args.plan.read_bytes()
    plan=json.loads(plan_bytes)
    if args.spectral_signals and 'signal_backend' in plan:
        parser.error('The fixed signal backend already specifies the spectral tail setting')
    prepare_spectra = None
    signal_primitives = None
    try:
        h6_scope_worker = importlib.import_module((plan.get('provider_contract') or {}).get('worker_module','h6_scope_worker'))
        if Path(h6_scope_worker.__file__).resolve().parent != args.provider.resolve():
            raise ValueError("H-chain preparation worker is outside the fixed provider view")
        load_fixed_h4_price_dependencies(h6_scope_worker, args.stage)
        if args.stage == 'signal' and 'signal_backend' in plan:
            engine = transport_module('rpe_hchain_signal')
            engine.declared_signal_backend(plan)
            if engine.uses_fixed_signal_primitives(plan):
                import h8_scope_backend as signal_primitives
                if Path(signal_primitives.__file__).resolve().parent != args.provider.resolve():
                    raise ValueError('H-chain signal primitives are outside the fixed provider view')
        elif args.spectral_signals:
            from h8_scope_backend import prepare_tail_spectra as prepare_spectra
    except ImportError:
        if not args.check_startup:
            write_startup_failure(args.output, plan_bytes, args.stage, 'provider_import', numerical_startup=False)
        raise

    try:
        result = run(plan, args.stage, args.targets, args.assets, args.output, h6_scope_worker,
            prepare_spectra=prepare_spectra, signal_primitives=signal_primitives, cpus=preparation_cpus(),
            check_startup=args.check_startup,check_full_startup=args.check_full_startup,
            export_adaptive_plan=args.export_adaptive_plan)
    except StartupMismatch as error:
        write_startup_failure(args.output, plan_bytes, args.stage, error.field, numerical_startup=True)
        raise
    if args.check_startup:
        print(json.dumps(result),flush=True)


if __name__ == "__main__":
    main()
