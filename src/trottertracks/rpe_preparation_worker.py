"""Source-bound signal/compile/audit adapter used by the ordinary pull worker.

Only the command supplied by the central planner is executed. Paths, Python and
compiler resolve from a stage profile; output workspaces and Git publications
are owned by one attempt. Dry-check probes identities, never scientific leaves.
"""
from contextlib import ExitStack
from copy import deepcopy
from functools import lru_cache
import errno
import hashlib
import fcntl
import importlib.metadata
import json
import os
import re
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from .rpe_preparation_artifacts import (
    ArtifactCache, artifact_path, artifact_hash, df_calibration_receipt, input_manifest, worker_cache, file_digest,
)
from .rpe_q3_timing import append as timing_append
from .rpe_hchain_science_versions import compatible_preparation, output_versions

STAGES = ('signal', 'compile', 'audit')
HCHAIN_OUTER_POWER_CPU_BUDGET = 4  # Width used in the fixed-input throughput comparison.
FIXED_H68_SIGNAL_COMMAND = ('@TRANSPORT@/scripts/run_rpe_hchain_preparation.py',
                            '--provider', '@SOURCE@/scripts/h6_fixed_run')
# Transport files a pinned fixed H6/H8 spectral signal may take from the common
# runner. The signal stage calls the evaluator only to check the raw range, and
# the live transport already applies its roundoff policy to pinned runners.
PINNED_SIGNAL_TRANSPORT_FILES = frozenset(('scripts/run_rpe_hchain_preparation.py',
                                           'src/trottertracks/rpe_q3_evaluation.py'))


def pinned_fixed_signal_transport(spec, adapter):
    """Whether a pinned fixed H6/H8 spectral signal may run on this common adapter.

    The fixed provider, its SOURCE and inputs are unchanged. Every pinned file
    other than the runner and its range check must match the adapter exactly.
    """
    required = spec.get('required_adapter_files') or {}
    command = spec.get('command') or ()
    files = ((adapter or {}).get('preparation_adapter_manifest') or {}).get('files') or {}
    return (bool(required) and not spec.get('required_adapter_commit')
            and spec.get('provider') == 'HCHAIN_SCOPED' and spec.get('stage') == 'signal'
            and '--spectral-signals' in command and tuple(command[2:5]) == FIXED_H68_SIGNAL_COMMAND
            and required.keys() <= files.keys()
            and all(files[name] == sha for name, sha in required.items()
                    if name not in PINNED_SIGNAL_TRANSPORT_FILES))


def check_required_adapter(spec, adapter, base_profile):
    """Require the pinned capability, or the configured common signal runner."""
    required = spec.get('required_adapter_files') or {}
    if not required and not spec.get('output_versions'):
        return
    common_runner = any(
        option and option.get('preparation_adapter_manifest') == adapter
        and pinned_fixed_signal_transport(spec, option)
        for option in (base_profile.get('common_signal_adapter'),
                       *base_profile.get('previous_common_signal_adapters', ())))
    exact = spec.get('stage') in base_profile.get('preparation_exact_stages', ())
    if not compatible_preparation(spec, adapter, exact=exact) and (not common_runner or spec.get('output_versions')):
        raise ValueError('Selected preparation adapter does not provide the requested common capability')


def rewrite_bound_argument(argument, bindings):
    """Apply one longest-match rewrite, never rewrite a newly bound path."""
    if not bindings:
        return argument
    pattern = re.compile('|'.join(re.escape(old) for old in sorted(bindings,key=len,reverse=True)))
    return pattern.sub(lambda match: bindings[match.group(0)], argument)


def pf_snapshot_runtime_bindings(bindings, directory, materialized):
    """Keep materialized snapshots local when the fixed loader resolves them again."""
    runtime = dict(bindings)
    bound_paths = set(bindings.values())
    for relative in materialized:
        if relative.startswith('private/df-snapshot/'):
            path = str(directory / relative)
            if path in bound_paths:
                runtime.setdefault(path, path)
    return runtime


PAULI_BINDING_ORIGIN = 'git@github.com:HIROMU1015/Partially-Randomized-Trotter.git'


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),default=str).encode()).hexdigest()


def read(path):return json.loads(Path(path).read_text())


def put(path, value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(path.name+'.tmp-'+str(os.getpid()))
    temporary.write_text(json.dumps(value,indent=2,default=str)+'\n');temporary.replace(path)


def is_preparation(value):return (value.get('request',value).get('route')or{}).get('kind')=='preparation'


def bind_df_signal_workers(command, workers):
    if (type(workers) is not int or workers < 1 or len(command) < 3
            or Path(command[2]).name != 'run_pr_df_candidate_signal_jobs.py'):
        raise ValueError('DF signal reservation requires a fixed runner and positive CPU count')
    if '--workers' in command:
        index = command.index('--workers')
        if command[index+1:index+2] != [str(workers)]:
            raise ValueError('DF signal worker count differs from its reserved CPUs')
        return command
    return [*command, '--workers', str(workers)]


def preparation_profile_core(profile):
    excluded={'work_dir','slots','slot_policy','route_profiles','preparation_profiles','artifact_cache_directory',
              'preparation_metadata_cache_directory','prior_artifact_cache_directories','prefix_cache_budget_bytes',
              'pbs','deployment','task_deployments','common_signal_adapter','previous_common_signal_adapters'}
    return {key:deepcopy(value) for key,value in profile.items() if key not in excluded}


@lru_cache(maxsize=4096)
def _parallel_signal_batch(cache, sha, targets, legacy_spectral):
    """Estimate CPU demand from the fixed PLAN packet, without numerical startup."""
    from .rpe_hchain_signal_primitives import SPECTRAL_COLD_MIN_TOTAL

    plan = json.loads(cache.read_verified_bytes(sha))
    policy = plan.get('signal_backend')
    if policy is None:
        if not legacy_spectral:
            return False
    elif (policy.get('spectral_tail') is not True or policy.get('shared_primitives') is not True
            or policy.get('mode') not in ('auto', 'state_vector') or policy.get('dense_only')):
        return False
    selected = {cell for cell, index in json.loads(targets) if type(index) is int and index == 0}
    # The fixed-input throughput comparison included profitable powering at
    # q=512. The runner still checks the actual basis, stage symmetry and memory.
    return any(cell['id'] in selected and cell.get('R_outer') and cell['q'] >= 512
               and cell['q'] * cell['R_outer'] >= SPECTRAL_COLD_MIN_TOTAL
               for case in plan['cases'] for cell in case['rounds'])


def _shared_signal_power_transport(selected, common_signal, alternatives):
    files = (selected.get('preparation_adapter_manifest') or {}).get('files', {})
    power_files = ('scripts/run_rpe_hchain_preparation.py',
                   'src/trottertracks/rpe_hchain_signal.py',
                   'src/trottertracks/rpe_hchain_signal_primitives.py')
    return any(all(files.get(name) and files[name] == candidate['preparation_adapter_manifest']['files'].get(name)
                   for name in power_files)
               for candidate in (common_signal, *alternatives))


def common_preparation_request_root(base, stage, *, legacy_spectral=False):
    """Use the fixed preparation release, not the controller checkout, for new requests."""
    if stage == 'signal' and legacy_spectral:
        option = base.get('common_signal_adapter')
    elif stage in base.get('common_preparation_stages', STAGES):
        option = base.get('common_preparation_adapter')
    else:
        option = None
    return option['preparation_adapter_root'] if option else None


def _exact_historical_preparation_option(base, spec, option):
    required = spec.get('required_adapter_files')
    manifest = option.get('preparation_adapter_manifest') or {}
    return (spec.get('provider') == 'HCHAIN_SCOPED' and spec.get('stage') in ('compile', 'audit')
            and isinstance(required, dict) and bool(required)
            and spec.get('required_adapter_commit', manifest.get('commit')) == manifest.get('commit')
            and all(manifest.get('files', {}).get(name) == sha for name, sha in required.items()))


def _historical_common_preparation_option(base, request, proof):
    """Only exact saved compile/audit capabilities, never a generic fallback."""
    spec = request.get('preparation') or {}
    required = spec.get('required_adapter_files')
    if (spec.get('provider') != 'HCHAIN_SCOPED' or spec.get('stage') not in ('compile', 'audit')
            or not isinstance(required, dict) or not required
            or not isinstance(proof, dict) or proof.get('host_id') != base.get('host_id')
            or proof.get('request_sha256') != digest(request)
            or not re.fullmatch(r'[0-9a-f]{64}', proof.get('fingerprint_sha256') or '')):
        return None
    option = proof.get('adapter')
    if not isinstance(option, dict) or option not in base.get('previous_common_preparation_adapters', ()):
        return None
    if not _exact_historical_preparation_option(base, spec, option):
        return None
    return option


def saved_preparation_adapter_pass(base, record, host):
    """Select a prior exact host PASS from the durable pending readiness record.

    This only selects the old adapter for a *new* ordinary fingerprint probe.
    It is not an eligibility decision or authorization to launch.
    """
    if not base.get('previous_common_preparation_adapters'):
        return None
    try:
        request, decision = record['request'], record['decision']
        spec = request['preparation']
        if (host != base.get('host_id') or spec.get('provider') != 'HCHAIN_SCOPED'
                or spec.get('stage') not in ('compile', 'audit')
                or host not in decision['eligible_host_ids']
                or decision['request_sha256'] != digest(request)):
            return None
        failure = (record.get('failures') or {}).get(host)
        if failure and failure.removeprefix('ValueError: ') != (
                'Selected preparation adapter does not provide the requested common capability'):
            return None
        report = record['reports'][host]
        prior_profile = decision['execution_profiles'][host]
        fingerprint = decision['host_fingerprints'][host]
        if (report.get('schema') != 'RPE_PREPARATION_CURRENT_HOST_FINGERPRINT_V1'
                or report.get('request_sha256') != decision['request_sha256']
                or report.get('stage') != spec['stage'] or report.get('provider') != spec['provider']
                or report.get('source_manifest') != spec['source']
                or report.get('profile') != prior_profile or prior_profile.get('host_id') != host
                or digest(report) != fingerprint):
            return None
        option = {name:prior_profile[name] for name in ('preparation_adapter_root','preparation_adapter_manifest')}
        proof = dict(host_id=host, request_sha256=decision['request_sha256'],
                     fingerprint_sha256=fingerprint, adapter=option)
        if _historical_common_preparation_option(base, request, proof) is not None:
            return proof
    except (KeyError, TypeError, ValueError, AttributeError):
        pass
    return None


def select_preparation_profile(base, assignment, *, artifact_cache=None):
    request=assignment.get('request',assignment);spec=request['preparation']
    matches=[rule for rule in base.get('preparation_profiles',[]) if
        rule.get('stage')==spec.get('stage') and rule.get('provider')==spec.get('provider') and
        (not rule.get('source_commit') or rule['source_commit']==spec['source']['commit'])]
    if len(matches)>1:raise ValueError('Ambiguous preparation stage/provider profile')
    scoped_profile = (not matches and base.get('preparation_stage') == spec.get('stage')
                      and base.get('preparation_provider') == spec.get('provider'))
    if matches:selected=deepcopy(matches[0]['profile'])
    elif scoped_profile:selected=deepcopy(base)
    elif spec.get('artificial') is True:selected=deepcopy(base)
    else:raise ValueError('No verified preparation profile for stage/provider')
    if selected.get('host_id')!=base.get('host_id'):raise ValueError('Preparation profile belongs to another host')
    for name in ('work_dir','slots','slot_policy','artifact_cache_directory',
                 'preparation_metadata_cache_directory','prior_artifact_cache_directories','pbs'):
        if name in base:selected[name]=deepcopy(base[name])
    selected.pop('route_profiles',None);selected.pop('preparation_profiles',None)
    selected['preparation_stage']=spec.get('stage');selected['preparation_provider']=spec.get('provider')
    bound=assignment.get('host_execution_profile')
    common_signal = base.get('common_signal_adapter')
    assigned = assignment.get('attempt_id') and isinstance(bound, dict)
    alternatives = base.get('previous_common_signal_adapters', ()) if assigned else ()
    adapter = None
    scoped_signal = spec.get('provider') == 'HCHAIN_SCOPED' and spec.get('stage') == 'signal'
    legacy_spectral = scoped_signal and '--spectral-signals' in spec.get('command', ())
    exact = spec.get('stage') in base.get('preparation_exact_stages', ())
    selected.pop('preparation_exact_stages', None)
    def usable(option):
        if spec.get('output_versions'):
            return compatible_preparation(spec, option.get('preparation_adapter_manifest'), exact=exact)
        return not spec.get('required_adapter_files') or pinned_fixed_signal_transport(spec, option)

    if common_signal and legacy_spectral and not spec.get('required_adapter_commit'):
        if bound is None:
            adapter = common_signal if usable(common_signal) else None
        elif isinstance(bound, dict):
            adapter = next((option for option in (common_signal, *alternatives)
                            if usable(option) and all(bound.get(key) == value for key, value in option.items())),
                           None)
    elif (spec.get('provider') == 'HCHAIN_SCOPED'
          and spec.get('stage') in base.get('common_preparation_stages', STAGES)
          and not legacy_spectral and base.get('common_preparation_adapter')):
        # A replay keeps its assigned root and manifest. Historical requests
        # with different required bytes still use their original stage profile.
        options = [base['common_preparation_adapter']]
        if assigned:
            options.extend(base.get('previous_common_preparation_adapters', ()))
        elif not exact:
            # An unowned request can select any configured historical adapter
            # that supplies its exact required bytes. Fresh request-specific
            # fingerprint validation is still mandatory before assignment.
            # Prefer the immediately preceding release if more than one
            # historical manifest supplies the exact requested capability.
            history = base.get('previous_common_preparation_adapters', ())
            options.extend(option for option in reversed(history)
                           if _exact_historical_preparation_option(base, spec, option))
        missing_historical = False
        for option in options:
            manifest = option['preparation_adapter_manifest']
            if (compatible_preparation(spec, manifest, exact=exact)
                    and (bound is None or all(bound.get(k) == v for k, v in option.items()))):
                if not assigned and option != base['common_preparation_adapter']:
                    # Check actual fixed files in normal fingerprint validation
                    # (including Git HEAD); do not accept an absent old root.
                    if not Path(option['preparation_adapter_root']).is_dir():
                        missing_historical = True
                        continue
                adapter = option
                break
        if adapter is None and missing_historical:
            raise ValueError('Historical preparation adapter root missing')
    if adapter is not None:
        # Legacy spectral requests retain their exact scientific provider and
        # input hashes. Unpinned transport may select the common runner, and
        # so may a pinned fixed H6/H8 signal whose other pinned files match.
        selected.update(deepcopy(adapter))
    if ('required_adapter_commit' in spec
            and (selected.get('preparation_adapter_manifest') or {}).get('commit') != spec['required_adapter_commit']):
        raise ValueError('Preparation requires the selected replacement adapter')
    power_width = 0
    if scoped_signal and common_signal and (legacy_spectral and adapter is not None or (
            not legacy_spectral and _shared_signal_power_transport(selected, common_signal, alternatives))):
        if isinstance(bound, dict):
            # Use the controller's reservation during the check and launch.
            # The worker may receive the PLAN only after profile selection.
            width = bound.get('task_cpu_count')
            if type(width) is int and 2 <= width <= HCHAIN_OUTER_POWER_CPU_BUDGET:
                power_width = width
        elif bound is None and artifact_cache is not None:
            command = spec['command']
            try:
                if _parallel_signal_batch(artifact_cache, spec['inputs']['PLAN.json'],
                                          command[command.index('--targets')+1], legacy_spectral):
                    power_width = HCHAIN_OUTER_POWER_CPU_BUDGET
            except (OSError, KeyError, TypeError, ValueError, IndexError, AttributeError):
                pass  # The ordinary readiness check still requires the exact input.
        if power_width > (selected.get('task_cpu_count') or 1):
            selected['task_cpu_count'] = power_width
    if spec.get('provider') == 'HCHAIN_SCOPED' and (selected.get('task_cpu_count') or 1) > 1:
        # Signal leaves and the two price axes are the usable parallel work.
        # Clamp new work to the worker's actual node allocation as well.
        if spec['stage'] == 'signal':
            command = spec['command']
            target_count = len(json.loads(command[command.index('--targets')+1]))
            if target_count < 1:
                raise ValueError('H-chain signal batch has no fixed targets')
            # A worker-spool profile already records the exact reserved width.
            if not power_width and not (legacy_spectral and adapter is not None) and not (scoped_profile and assigned):
                selected['task_cpu_count'] = min(selected['task_cpu_count'], target_count)
        elif spec['stage'] in ('compile', 'audit'):
            selected['task_cpu_count'] = min(selected['task_cpu_count'], 2)
        cpus = (base.get('slot_policy') or {}).get('resource_limits', {}).get('cpu_count')
        if type(cpus) is int and cpus > 0:
            selected['task_cpu_count'] = min(selected['task_cpu_count'], cpus)
        # Preserve a durable attempt's exact width if the node can still
        # provide it. This also supports a previously one-CPU compile.
        if assigned:
            previous = bound.get('task_cpu_count')
            if type(previous) is int and 1 <= previous <= selected['task_cpu_count']:
                selected['task_cpu_count'] = previous
    if bound is not None:
        from .rpe_local_audit_pilot import ASSIGNED, PBS_POLICY, UNIFIED

        core = preparation_profile_core(selected)
        if isinstance(bound, dict):
            # The worker appends scheduler fields after selecting the verified
            # profile. Any fields already in the binding still match exactly.
            if assignment.get(UNIFIED) is True and core.get(UNIFIED) is True and UNIFIED not in bound:
                del core[UNIFIED]
            if (assignment.get(UNIFIED) is True or assignment.get(ASSIGNED) is True) and PBS_POLICY not in bound:
                core.pop(PBS_POLICY, None)
        if digest(bound)!=assignment.get('host_execution_profile_sha256') or core!=bound:
            raise ValueError('Preparation requires another verified stage profile; fallback forbidden')
    return selected


def _head(root):return subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip()


def _file_identity(path):
    info=Path(path).stat()
    return (info.st_dev,info.st_ino,info.st_size,info.st_mtime_ns,info.st_ctime_ns)


def _read_fixed_file_sha(path, identity):
    sha=file_digest(path)
    if _file_identity(path)!=identity:
        raise ValueError('Fixed runtime file changed during hash verification: '+str(path))
    return sha


_cached_fixed_file_sha=lru_cache(maxsize=8192)(_read_fixed_file_sha)


def fixed_file_sha(path):
    path=Path(path).resolve()
    identity=_file_identity(path)
    if time.time_ns()-max(identity[-2:])<1_000_000_000:
        return _read_fixed_file_sha(path,identity)
    return _cached_fixed_file_sha(path,identity)


def _source(profile, source):
    root=(profile.get('preparation_sources')or{}).get(source['commit'])
    if isinstance(root,dict):root=root.get('root')
    if root is None and _head(profile['root'])==source['commit']:root=profile['root']
    if root is None:raise ValueError('Preparation SOURCE view missing: '+source['commit'])
    root=Path(root).resolve()
    if _head(root)!=source['commit']:raise ValueError('Preparation SOURCE HEAD differs')
    if not isinstance(source.get('files'),dict) or not source['files']:
        raise ValueError('Preparation requires fixed scientific SOURCE files')
    for name,sha in source['files'].items():
        path=root.joinpath(*artifact_path(name).parts)
        if not path.is_file() or path.is_symlink() or fixed_file_sha(path)!=sha:
            raise ValueError('Preparation SOURCE hash differs: '+name)
    return root


def valid_openblas_core(core,declared=None):
    return core in ('HASWELL','NEHALEM') or (isinstance(core,str) and core==declared
                     and re.fullmatch(r'[A-Z][A-Z0-9_]{0,31}',core) is not None)


def preparation_environment(profile,*,declared_core=None):
    """Select an explicitly pinned BLAS kernel before importing NumPy."""
    env = dict(os.environ)
    core = profile.get('openblas_coretype')
    if core is not None:
        if not valid_openblas_core(core,declared_core):
            raise ValueError('Unsupported fixed preparation OpenBLAS core')
        env.update(OPENBLAS_CORETYPE=core, OPENBLAS_NUM_THREADS='1',
                   OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
    return env


def use_local_compiler_temporary_files(stack, env):
    """Move only tool-managed temporary files to an available PBS-local directory."""
    if env.get('RPE_PBS_INDEPENDENT_PREPARATION') != '1':
        return
    from .rpe_worker_storage import _local_storage_roots

    for name in dict.fromkeys(filter(None, (env.get('PBS_JOBFS'), env.get('TMPDIR')))):
        root = Path(name)
        if not root.is_absolute() or not root.is_dir() or not _local_storage_roots([root]):
            continue
        try:
            scratch = stack.enter_context(tempfile.TemporaryDirectory(
                prefix='rpe-compile-', dir=root, ignore_cleanup_errors=True))
        except OSError:
            continue
        env.update(TMPDIR=scratch, TEMP=scratch, TMP=scratch)
        return


def _runtime(profile, requirements, *, runtime_cache=None):
    python=profile['interpreter']
    if not Path(python).is_absolute() or not Path(python).is_file():raise ValueError('Preparation Python missing: '+python)
    probe = """
import contextlib
import importlib
import importlib.metadata
import json
import platform
import sys
requirements = json.load(sys.stdin)
packages = {name: importlib.metadata.version(name) for name in requirements['packages']}
with contextlib.redirect_stdout(sys.stderr):
    for name in requirements['imports']:
        importlib.import_module(name)
numpy_build = None
numpy_cpu_features = None
if 'numpy' in sys.modules:
    import io
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        sys.modules['numpy'].__config__.show()
    numpy_build = output.getvalue()
    # Metadata only: report the CPU dispatcher actually available to NumPy;
    # do not disable features or change the scientific runtime.
    try:
        features = sys.modules['numpy'].core._multiarray_umath.__cpu_features__
        numpy_cpu_features = sorted(name for name,enabled in features.items() if enabled)
    except (AttributeError, TypeError):
        pass
runtime = dict(executable=sys.executable, version=sys.version,
    version_info=list(sys.version_info), platform=platform.platform(), packages=packages,numpy_build=numpy_build)
if numpy_cpu_features is not None:
    runtime['numpy_cpu_features'] = numpy_cpu_features
print(json.dumps(runtime))
"""
    core=requirements.get('openblas_coretype')
    declared=requirements.get('declared_openblas_coretype')
    env=preparation_environment(profile,declared_core=declared)
    imports=list(requirements.get('imports', []))
    if core is not None:
        if not valid_openblas_core(core,declared) or profile.get('openblas_coretype')!=core:
            raise ValueError('Preparation fixed OpenBLAS profile differs')
        if 'numpy' not in imports:imports.append('numpy')
        env['OPENBLAS_VERBOSE']='2'
    def inspect_runtime():
        result=subprocess.run([python,'-B','-c',probe],input=json.dumps(dict(
            packages=list(requirements.get('packages', {})), imports=imports)),
            text=True,capture_output=True,env=env)
        if result.returncode:raise ValueError('Preparation runtime/package probe failed: '+result.stderr.strip()[-1500:])
        runtime=json.loads(result.stdout)
        if core is not None:
            # Metadata-only import probe: require actual OpenBLAS dispatch
            # evidence, not merely the environment variable selecting it.
            observed=[line.split(':',1)[1].strip().upper() for line in result.stderr.splitlines()
                      if line.startswith('Core:')]
            if not observed or any(value!=core for value in observed):
                raise ValueError('Preparation actual OpenBLAS core differs or unavailable')
            runtime['openblas_coretype']=core
        if runtime['executable']!=python:
            actual=Path(runtime['executable']).resolve()
            runtime.update(interpreter_invocation=python,launcher_sha256=hashlib.sha256(Path(python).read_bytes()).hexdigest(),actual_executable_realpath=str(actual),actual_binary_sha256=hashlib.sha256(actual.read_bytes()).hexdigest())
        return runtime
    if runtime_cache is None:
        runtime = inspect_runtime()
    else:
        # Share metadata only within a single readiness/supervision batch.
        # Include the effective environment and imports, not just Python.
        key = ('preparation', tuple(requirements.get('packages', {})), tuple(imports),
               digest(env), core)
        runtime = runtime_cache.get(python, key, inspect_runtime)
    prefix=requirements.get('version_info_prefix',[])
    if runtime['version_info'][:len(prefix)]!=prefix:raise ValueError('Preparation Python version differs')
    for name,expected in requirements.get('packages',{}).items():
        if expected is not None and runtime['packages'][name]!=expected:raise ValueError('Preparation package version differs: '+name)
    expected=profile.get('runtime')or{}
    for name,value in expected.items():
        if runtime.get(name)!=value:raise ValueError('Preparation runtime contract differs: '+name)
    tools={}
    for name,requirement in requirements.get('tools',{}).items():
        configured=(profile.get('preparation_tools')or{}).get(name)
        configured={'path':configured}if isinstance(configured,str)else configured
        if not configured or not Path(configured['path']).is_file():raise ValueError('Preparation compiler/tool missing: '+name)
        path=Path(configured['path']).resolve();version=subprocess.check_output([str(path),*configured.get('version_args',['--version'])],text=True,stderr=subprocess.STDOUT)
        sha=hashlib.sha256(path.read_bytes()).hexdigest()
        needed=requirement if isinstance(requirement,dict)else {'version_contains':requirement}
        if needed.get('sha256') and sha!=needed['sha256']:raise ValueError('Preparation compiler/tool hash differs: '+name)
        if configured.get('sha256') and sha!=configured['sha256']:raise ValueError('Profile compiler/tool hash differs: '+name)
        if needed.get('version_contains') and needed['version_contains']not in version:raise ValueError('Preparation compiler/tool version differs: '+name)
        tools[name]=dict(path=str(path),sha256=sha,version=version.strip())
    return runtime,tools


def _required_path_facts(profile, requirements):
    facts={};configured=profile.get('preparation_paths')or{}
    for alias,required in requirements.items():
        if not alias.replace('_','').replace('-','').isalnum():raise ValueError('Unsafe required runtime path alias')
        target=configured.get(alias,configured.get(required['controller_path']))
        if isinstance(target,dict):target=target.get('path')
        if not target:raise ValueError('Required runtime path is not mapped in this host profile: '+required['controller_path'])
        root=Path(target).resolve();kind=required.get('kind')
        if kind=='file':
            if not root.is_file():raise ValueError('Required runtime file missing: '+str(root))
            actual=fixed_file_sha(root)
            if actual!=required['sha256']:raise ValueError('Required runtime file hash differs: '+required['controller_path'])
            facts[alias]=dict(path=str(root),kind=kind,sha256=actual)
        elif kind=='directory':
            if not root.is_dir():raise ValueError('Required runtime provider directory missing: '+str(root))
            if not required.get('files'):raise ValueError('Required runtime provider source manifest missing: '+required['controller_path'])
            for name,sha in required['files'].items():
                path=root.joinpath(*artifact_path(name).parts)
                if not path.is_file()or fixed_file_sha(path)!=sha:
                    raise ValueError('Required runtime provider SOURCE differs: '+name)
            facts[alias]=dict(path=str(root),kind=kind,files=deepcopy(required['files']))
        else:raise ValueError('Unknown required runtime path type')
    return facts


def verify_saved_preparation_metadata(spec, path_facts, *, verify_file_hash=False):
    """Check archived preparation identities for the selected fixed PLAN."""
    declaration=spec.get('saved_preparation_export')
    expected=spec.get('h8_saved_preparation_hashes')
    if declaration is None and not expected:return
    if declaration is None:
        from .rpe_hchain_preparation_validation import legacy_saved_preparation_export
        declaration=dict(legacy_saved_preparation_export(),hashes=expected)
    if (core := declaration.get('openblas_coretype')) is not None:
        if spec.get('runtime_requirements', {}).get('openblas_coretype') != core:
            raise ValueError('Preparation fixed OpenBLAS core differs from the saved preparation export')
    name=declaration['path'];expected=declaration['hashes']
    from pathlib import PurePosixPath
    if PurePosixPath(name).is_absolute() or '..' in PurePosixPath(name).parts:raise ValueError('Invalid saved preparation export path')
    facts = path_facts.get('hchain_assets') or {}
    if name not in facts.get('files', {}):
        raise ValueError('Saved preparation export is not declared in fixed runtime inputs')
    root = Path(facts['path']).resolve()
    path = root/name
    if not path.resolve().is_relative_to(root):
        raise ValueError('Saved preparation export escapes assets')
    raw = path.read_bytes()
    if verify_file_hash and hashlib.sha256(raw).hexdigest()!=facts['files'][name]:
        raise ValueError('Saved preparation export hash differs from the fixed assets')
    exported = json.loads(raw)
    for prefix, saved in expected.items():
        observed = (exported.get(declaration['key_prefix']+prefix) or {}).get(declaration['hash_field'])
        if observed != saved:
            raise ValueError('Saved preparation identity differs for prefix '+prefix+': expected '+str(saved)+', observed '+str(observed))


verify_h8_saved_preparation_metadata = verify_saved_preparation_metadata


def pauli_calibration_runtime(profile):
    publication = profile.get('pauli_binding_publication') or {}
    mounts = publication.get('legacy_runtime')
    if not mounts:
        raise ValueError('Fixed Pauli calibration runtime paths are missing')
    paths = {}
    declarations = {}
    for alias, mount in mounts.items():
        original = Path(mount['controller_path'])
        if not original.is_relative_to('/home/AbeHiromu/projects') or '..' in original.parts:
            raise ValueError('Unexpected fixed Pauli runtime path: '+str(original))
        paths[alias] = mount['path']
        declarations[alias] = {key: value for key, value in mount.items() if key != 'path'}
    if not shutil.which('bwrap'):
        raise ValueError('Dedicated Pauli calibration runtime needs bubblewrap')
    facts = _required_path_facts({'preparation_paths': paths}, declarations)
    return {mounts[alias]['controller_path']: fact for alias, fact in facts.items()}


def pauli_calibration_command(command, runtime_paths, directory, source):
    """Expose the verified legacy inputs only inside this worker attempt."""
    home = Path.home()
    cache = directory/'runtime-cache'
    cache.mkdir(exist_ok=False)
    launcher = ['bwrap', '--die-with-parent', '--ro-bind', '/', '/', '--dev', '/dev',
                '--tmpfs', '/home', '--ro-bind', str(home), str(home),
                '--bind', str(directory), str(directory), '--chdir', str(source)]
    for name in ('TMPDIR', 'MPLCONFIGDIR', 'NUMBA_CACHE_DIR'):
        launcher += ['--setenv', name, str(cache)]
    for original, fact in runtime_paths.items():
        launcher += ['--ro-bind', fact['path'], original]
    return [*launcher, '--', *command]


def metadata_bundles(spec):
    return [*spec.get('input_git_bundles', []),
            *(bundle for workspace in spec.get('workspaces', {}).values()
              for bundle in workspace.get('input_git_bundles', []))]


def metadata_bundle_hashes(assignment):
    spec = assignment.get('request', assignment)['preparation']
    return list(dict.fromkeys(artifact_hash(bundle['sha256']) for bundle in metadata_bundles(spec)))


def _metadata_repository_path(profile, root):
    common=Path(subprocess.check_output(['git','rev-parse','--git-common-dir'],cwd=root,text=True).strip())
    if not common.is_absolute():common=Path(root)/common
    directory=Path(profile.get('preparation_metadata_cache_directory')or Path(profile['work_dir']).parent/'preparation-metadata-cache')
    return directory.resolve()/digest(str(common.resolve()))[:16]/'objects.git'


def _bundle_receipts(repo):
    path = repo.parent/'BUNDLE_HEADS.json'
    try:
        value = read(path)
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError):
        return {}


def imported_bundle_heads(repo, bundle, receipts=None):
    """A receipt binds original bundle ref names to actual retained Git objects."""
    sha = artifact_hash(bundle['sha256'])
    receipts = _bundle_receipts(repo) if receipts is None else receipts
    heads = receipts.get(sha)
    if not repo.is_dir() or not isinstance(heads, list) or not heads:
        return None
    try:
        if not all(isinstance(row, list) and len(row) == 2 and
                   isinstance(row[0], str) and len(row[0]) in (40, 64) and
                   all(c in '0123456789abcdef' for c in row[0]) and isinstance(row[1], str)
                   for row in heads):
            return None
        if sum(name == bundle.get('ref', 'HEAD') for _, name in heads) != 1:
            return None
        refs = subprocess.check_output(['git', 'for-each-ref', '--format=%(refname) %(objectname)',
                  'refs/rpe-metadata/'+sha+'/'], cwd=repo, text=True, stderr=subprocess.PIPE)
        expected = {'refs/rpe-metadata/'+sha+'/'+str(i): oid for i, (oid, _) in enumerate(heads)}
        if dict(line.split() for line in refs.splitlines()) != expected:
            return None
        checked = subprocess.check_output(['git', 'cat-file', '--batch-check'], cwd=repo,
                  input=''.join(oid+'\n' for oid in expected.values()), text=True, stderr=subprocess.PIPE)
        rows = checked.splitlines()
        if len(rows) != len(heads) or any(row.endswith(' missing') for row in rows):
            return None
        return heads
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def missing_metadata_bundle_hashes(assignment, base_profile):
    """Only bundles not already usable in this exact source's metadata store."""
    spec = assignment.get('request', assignment)['preparation']
    bundles = metadata_bundles(spec)
    if not bundles:
        return []
    try:
        profile = select_preparation_profile(base_profile, assignment)
        manifest = spec['source']
        root = (profile.get('preparation_sources') or {}).get(manifest['commit'])
        if isinstance(root, dict): root = root.get('root')
        root = root or profile['root']
        repo = _metadata_repository_path(profile, root)
        receipts = _bundle_receipts(repo)
        return list(dict.fromkeys(artifact_hash(b['sha256']) for b in bundles
                                  if imported_bundle_heads(repo, b, receipts) is None))
    except (OSError, KeyError, ValueError, subprocess.SubprocessError):
        return metadata_bundle_hashes(assignment)


def cached_metadata_bundle_hashes(profile):
    """Optimistic delivery hints. The worker checks exact refs before reuse."""
    root = Path(profile.get('preparation_metadata_cache_directory') or
                Path(profile['work_dir']).parent/'preparation-metadata-cache')
    hashes = set()
    for path in root.glob('*/BUNDLE_HEADS.json'):
        hashes.update(sha for sha, heads in _bundle_receipts(path.parent/'objects.git').items() if heads)
    return sorted(hashes)


def _invalidate_bundle_receipts(profile, root, spec):
    if not metadata_bundles(spec):
        return
    repo = _metadata_repository_path(profile, root)
    if not repo.is_dir():
        return
    with (repo.parent/'IMPORT.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        receipts = _bundle_receipts(repo)
        changed = False
        for bundle in metadata_bundles(spec):
            sha = artifact_hash(bundle['sha256'])
            if receipts.get(sha) is not None:
                receipts[sha] = None
                changed = True
        if changed:
            put(repo.parent/'BUNDLE_HEADS.json', receipts)


def remember_imported_bundle(repo, path, sha):
    """Migrate old IMPORTED.json entries before discarding a verified raw copy."""
    from .rpe_metadata_bundle import bundle_heads
    with (repo.parent/'IMPORT.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return False
        receipts = _bundle_receipts(repo)
        if sha in receipts:
            return True  # Includes invalidated receipts; do not revive them.
        heads = bundle_heads(path, repo)
        if imported_bundle_heads(repo, dict(sha256=sha, ref=heads[0][1]), {sha:heads}) is not None:
            receipts[sha] = heads
            put(repo.parent/'BUNDLE_HEADS.json', receipts)
        return True  # Missing refs can be repaired by retrieving the original.


def _metadata_input_repository(profile, root, spec):
    bundles = metadata_bundles(spec)
    if not bundles: return root
    target = _metadata_repository_path(profile, root)
    directory = target.parent
    import_lock = directory/'IMPORT.lock'
    if target.is_dir():
        try:
            ready_lock = import_lock.open('rb')
        except FileNotFoundError:
            pass
        else:
            with ready_lock:
                fcntl.flock(ready_lock, fcntl.LOCK_SH)
                receipts = _bundle_receipts(target)
                if all(imported_bundle_heads(target, bundle, receipts) is not None for bundle in bundles):
                    return target
    cache = worker_cache(profile)
    directory.mkdir(parents=True, exist_ok=True)
    marker = directory/'IMPORTED.json'
    from .rpe_metadata_bundle import bundle_heads, restore_bundle
    with import_lock.open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not target.exists():
            subprocess.run(['git','clone','--shared','--bare',str(root),str(target)],check=True,capture_output=True)
            from .rpe_metadata_bundle import flatten_new_clone_alternates
            flatten_new_clone_alternates(target)
        imported = read(marker) if marker.exists() else []
        receipts = _bundle_receipts(target)
        changed = False
        for bundle in bundles:
            sha = artifact_hash(bundle['sha256'])
            if imported_bundle_heads(target, bundle, receipts) is not None:
                continue
            if cache.missing([sha]):
                if receipts.get(sha) is not None:
                    receipts[sha] = None
                    put(directory/'BUNDLE_HEADS.json', receipts)
                raise ValueError('Preparation metadata Git bundle missing before preflight: '+sha)
            path = cache.path(sha)
            heads = bundle_heads(path, target)
            if (sha in receipts or imported_bundle_heads(target, bundle, {sha: heads}) is None):
                restore_bundle(target, path, sha, required_ref=bundle.get('ref', 'HEAD'))
            receipts[sha] = heads
            changed = True
            if sha not in imported: imported.append(sha)
        if changed:
            put(marker, imported)
            put(directory/'BUNDLE_HEADS.json', receipts)
    return target


def _verify_fixed_git_inputs(root, locators):
    if not locators:
        return
    # A single Git process shares pack indexes between all locators. Keep
    # hashing the full blob bytes without retaining large blobs in memory.
    with subprocess.Popen(['git', 'cat-file', '--batch'], cwd=root,
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE) as git:
        for locator in locators:
            path = locator['path']
            artifact_path(path)
            expression = locator['commit'] + ':' + path
            kind = None
            if '\n' not in expression:
                git.stdin.write(expression.encode() + b'\n')
                git.stdin.flush()
                header = git.stdout.readline().split()
                if len(header) != 3:
                    raise ValueError('Preparation fixed Git input is unavailable: ' + path)
                kind = header[1]
                remaining = int(header[2])
                digest = hashlib.sha256()
                while remaining:
                    raw = git.stdout.read(min(remaining, 1024 * 1024))
                    if not raw:
                        raise ValueError('Truncated fixed Git input: ' + path)
                    remaining -= len(raw)
                    digest.update(raw)
                if git.stdout.read(1) != b'\n':
                    raise ValueError('Missing fixed Git input boundary: ' + path)
            if kind == b'blob':
                observed = digest.hexdigest()
            else:
                # Saved tree locators hash the listing rendered by git show.
                # Preserve that contract instead of hashing the binary tree.
                raw = subprocess.check_output(['git', 'show', expression], cwd=root)
                observed = hashlib.sha256(raw).hexdigest()
            if observed != locator['sha256']:
                raise ValueError('Preparation fixed Git input differs: ' + path)


def hchain_startup_failure(directory, request, summary):
    """Distinguish an import exit from an exited numerical startup."""
    spec = request['preparation']
    if spec.get('provider') != 'HCHAIN_SCOPED':
        return None
    marker = directory/'HCHAIN_STARTUP_FAILURE.json'
    field = None
    if marker.is_file() and not marker.is_symlink():
        try:
            row = read(marker)
            if (row.get('schema') == 'HCHAIN_STARTUP_FAILURE_V1'
                    and row.get('plan_sha256') == spec.get('inputs', {}).get('PLAN.json')
                    and row.get('stage') == spec.get('stage')
                    and row.get('leaf_started') is False and row.get('automatic_retry') is False):
                if (row.get('field') == 'provider_import' and row.get('numerical_startup') is False
                        and row.get('budget_disposition') == 'NOT_STARTED'):
                    return dict(phase='HCHAIN_PROVIDER_IMPORT', field='provider_import', scientific_body_started=False,
                                numerical_startup=False, leaf_started=False, automatic_retry=False,
                                budget_disposition='NOT_STARTED')
                if (row.get('numerical_startup') is True and row.get('budget_disposition') == 'CONSUMED_STARTUP'
                        and isinstance(row.get('field'), str) and row['field']):
                    field = row['field']
        except (OSError, ValueError, AttributeError):
            pass
    elif 'StartupMismatch: HCHAIN_STARTUP_MISMATCH: ' in summary:
        # Historical fixed providers emitted just the traceback.
        field = summary.split('HCHAIN_STARTUP_MISMATCH: ', 1)[1]
    if field:
        phase = 'HCHAIN_STARTUP_IO' if field == 'startup_io_error' else 'HCHAIN_STARTUP_IDENTITY'
        return dict(phase=phase, field=field, leaf_started=False,
                    numerical_startup=True, automatic_retry=False, budget_disposition='CONSUMED_STARTUP')
    return None


def hchain_startup_hold(profile, request, fingerprint):
    """Hold the same host/plan/runtime after an observed startup identity failure.

    This is an operational exclusion, not a result or an absence proof. A
    different fixed runtime or input has a different key.
    """
    spec = request['preparation']
    if spec.get('provider') != 'HCHAIN_SCOPED' or not profile.get('work_dir'):
        return None
    contract = request.get('original_contract') or {}
    # The worker spool is run-local. PLAN.json is split into different batch
    # packets; a plan-wide startup mismatch must hold their shared owner,
    # not just the single packet that first detected it.
    plan = dict(owner=contract.get('scope_owner'), binding=contract.get('binding'),
                fixed_plan=contract.get('fixed_plan_sha256'))
    if not plan['owner']:
        plan['packet'] = fingerprint['input_artifacts'].get('PLAN.json')
    key = digest(dict(host=os.environ.get('RPE_Q3_MEASUREMENT_HOST_ID') or profile['host_id'], source=spec['source'], plan=plan,
                      assets=fingerprint['runtime_paths'], runtime=fingerprint['runtime'],
                      tools=fingerprint['tools'], interpreter=profile.get('interpreter'),
                      adapter=profile.get('preparation_adapter_manifest')))
    return Path(profile['work_dir'])/'HCHAIN_STARTUP_HOLDS'/(key+'.json')


def requires_signal_range_hold(spec):
    return (spec.get('provider') == 'HCHAIN_SCOPED' and spec.get('stage') == 'signal'
            and 'src/trottertracks/rpe_hchain_preparation_validation.py' in (spec.get('required_adapter_files') or {}))


def current_preparation_fingerprint(assignment, base_profile, *, check_workspace=False, runtime_cache=None):
    request=assignment['request'];spec=request['preparation'];profile=select_preparation_profile(base_profile,assignment)
    pauli_calibration_manifest(spec)
    if spec.get('stage') not in STAGES and (spec.get('stage'),spec.get('provider'))!=('determination','HCHAIN_DETERMINATION'):
        raise ValueError('Unknown preparation stage')
    if spec.get('publish_pauli_binding') is True:
        publication = profile.get('pauli_binding_publication') or {}
        reference = publication.get('base_ref', '')
        if (spec.get('stage') != 'compile' or spec.get('provider') != 'PAULI_COMPILE'
                or publication.get('origin') != PAULI_BINDING_ORIGIN
                or not isinstance(reference, str) or not reference.startswith('refs/heads/codex/')
                or subprocess.run(['git', 'check-ref-format', reference], capture_output=True).returncode):
            raise ValueError('Fixed Pauli binding publication profile is missing')
    if spec.get('parallel_df_price_axes') is True:
        if spec.get('provider') not in ('DF_CALIBRATION', 'DF_HOLDOUT'):
            raise ValueError('Parallel DF price execution requires a calibration or holdout request')
        if type(profile.get('task_cpu_count')) is not int or profile['task_cpu_count'] < 1:
            raise ValueError('Parallel DF price execution requires a fixed CPU reservation')
    if spec.get('inspection_blockers'):raise ValueError('Saved inspection input dependencies unresolved: '+'; '.join(spec['inspection_blockers']))
    requirements=spec.get('runtime_requirements',{})
    if spec.get('stage')=='compile'and spec.get('artificial')is not True and not requirements.get('packages',{}).get('qiskit') and not requirements.get('tools'):
        raise ValueError('Compile requires the fixed compiler version/package or tool contract')
    if request['request_id']!=assignment['job_id'] or digest(request)!=assignment['request_sha256']:raise ValueError('Preparation task identity differs')
    source=spec['source']
    if assignment.get('source_manifest')not in (None,source):raise ValueError('Preparation assignment SOURCE differs')
    root=_source(profile,source)
    views={source['commit']:str(root)}
    for alias,workspace in spec.get('workspaces',{}).items():views[alias]=str(_source(profile,workspace['source']))
    for alias,required in spec.get('required_views',{}).items():
        if not alias.replace('_','').replace('-','').isalnum():raise ValueError('Unsafe required SOURCE alias')
        views['view:'+alias]=str(_source(profile,required['source']))
    path_facts=_required_path_facts(profile,spec.get('required_paths',{}))
    if spec.get('provider') == 'HCHAIN_SCOPED':
        verify_saved_preparation_metadata(spec,path_facts)
    pauli_runtime=pauli_calibration_runtime(profile) if spec.get('publish_pauli_binding') is True else None
    input_root=_metadata_input_repository(profile,root,spec)
    try:
        _verify_fixed_git_inputs(input_root, spec.get('input_hashes', []))
    except (ValueError, subprocess.CalledProcessError) as error:
        if 'unavailable' in str(error) or 'Truncated fixed Git input' in str(error) or isinstance(error, subprocess.CalledProcessError):
            _invalidate_bundle_receipts(profile, root, spec)
        raise
    declared=input_manifest(request)
    for locator in spec.get('working_input_hashes',[]):
        if declared.get(locator['path'])!=locator['sha256']:raise ValueError('Preparation WORKING input is not bound to its immutable artifact')
    adapter = profile.get('preparation_adapter_manifest')
    if spec.get('artificial') is not True and not adapter:
        raise ValueError('Fixed preparation adapter manifest missing for this stage')
    check_required_adapter(spec, adapter, base_profile)
    if adapter:
        adapter_root=Path(profile.get('preparation_adapter_root') or Path(__file__).resolve().parents[2]).resolve()
        if _head(adapter_root)!=adapter['commit']:raise ValueError('Preparation adapter SOURCE HEAD differs')
        for name,sha in adapter['files'].items():
            path=adapter_root.joinpath(*artifact_path(name).parts)
            if not path.is_file()or fixed_file_sha(path)!=sha:raise ValueError('Preparation adapter SOURCE hash differs: '+name)
        if adapter.get('output_versions') and adapter['output_versions'] != output_versions(adapter_root):
            raise ValueError('Preparation adapter scientific output declarations differ')
    runtime,tools=_runtime(profile,spec.get('runtime_requirements',{}),
                           **({'runtime_cache': runtime_cache} if runtime_cache is not None else {}))
    inputs=input_manifest(request)
    for bundle in spec.get('input_git_bundles',[]):artifact_hash(bundle['sha256'])
    command=spec.get('command')
    if not isinstance(command,list)or not command or any(not isinstance(v,str)for v in command):raise ValueError('Preparation command must be explicit argv')
    if not spec.get('outputs'):raise ValueError('Declared preparation outputs required')
    for name in spec['outputs']:artifact_path(name)
    if check_workspace and (spec.get('source_workspace') or spec.get('workspaces')):
        try:
            _check_owned_workspaces(spec, profile, views)
        except ValueError as error:
            if 'missing object' in str(error) or 'not a tree' in str(error) or 'unable to read' in str(error):
                _invalidate_bundle_receipts(profile, root, spec)
            raise
    facts = dict(schema='RPE_PREPARATION_CURRENT_HOST_FINGERPRINT_V1',stage=spec['stage'],provider=spec.get('provider'),request_sha256=assignment['request_sha256'],source_manifest=source,input_hashes=spec.get('input_hashes',[]),working_input_hashes=spec.get('working_input_hashes',[]),required_views=spec.get('required_views',{}),required_paths=spec.get('required_paths',{}),runtime_paths=path_facts,input_artifacts=inputs,profile=preparation_profile_core(profile),views=views,runtime=runtime,tools=tools)
    if requires_signal_range_hold(spec):
        facts['hchain_signal_range_hold'] = True
    if pauli_runtime is not None:
        facts['pauli_calibration_runtime'] = pauli_runtime
    hold = hchain_startup_hold(profile, request, facts)
    if hold is not None and hold.is_file():
        raise ValueError('HCHAIN_STARTUP_IDENTITY_HOLD: '+str(hold))
    return facts


def dry_check(request, profile, source_manifest=None, *, assignment=None):
    if assignment is None:
        assignment=dict(request=request,request_sha256=digest(request),job_id=request['request_id'],source_manifest=source_manifest or request['preparation']['source'])
    fingerprint=current_preparation_fingerprint(assignment,profile,check_workspace=True)
    return dict(status='DRY_CHECK_PASS',mode='dry-check',request_id=request['request_id'],route='preparation',stage=request['preparation']['stage'],fingerprint=fingerprint,scientific_calls=0)


def assigned_artifacts(assignment):
    manifest=input_manifest(assignment['request'])
    for name,sha in assignment.get('artifact_manifest',{}).items():
        name=str(artifact_path(name));artifact_hash(sha)
        if name in manifest and manifest[name]!=sha:raise ValueError('Assignment changed an explicit input artifact')
        manifest[name]=sha
    return manifest


def _guard_owned_source(root, source):
    for name,sha in source['files'].items():
        path=Path(root).joinpath(*artifact_path(name).parts)
        if not path.is_file()or path.is_symlink()or hashlib.sha256(path.read_bytes()).hexdigest()!=sha:
            raise ValueError('Imported workspace changed fixed scientific SOURCE: '+name)


def checkout_directories(source_files):
    directories={'scripts','src','configs','schemas','references'}
    for name in source_files:
        relative=artifact_path(name)
        if len(relative.parts)>1 and relative.parts[0]not in directories:
            directories.add(relative.parent.as_posix())
    return directories


def output_directories(outputs, prefix, workspace):
    directories=set()
    for name in outputs:
        relative=Path(*artifact_path(name).parts)
        try:relative=relative.relative_to(prefix)
        except ValueError:continue
        if not relative.parts:continue
        target=workspace/relative
        cone=relative if target.is_dir()or (not target.exists()and not relative.suffix) else relative.parent
        if cone.parts:directories.add(cone.as_posix())
    return directories


def _clone(source, destination, bundles, cache, checkout_input_head=True, source_files=(), *, metadata_repository=None):
    destination=Path(destination)
    if destination.exists():raise ValueError('Preparation workspace already exists; never retry science')
    clone=['git','clone','--shared','--no-checkout']
    if bundles and metadata_repository is not None:
        # Preflight already imported and pinned these objects on this host.
        # The working tree and new commits still belong to this attempt.
        clone.extend(['--reference',str(metadata_repository)])
    subprocess.run(clone+[str(source),str(destination)],check=True,capture_output=True)
    from .rpe_metadata_bundle import flatten_new_clone_alternates
    flatten_new_clone_alternates(destination)
    commit=_head(source)
    directories=checkout_directories(source_files)
    # Older supported Git versions interpret --cone after set as a path.
    # Keep untouched directories as sparse tree entries. A preparation commit
    # should not require the blobs beneath every unrelated archive subtree.
    subprocess.run(['git','sparse-checkout','init','--cone','--sparse-index'],
                   cwd=destination,check=True,capture_output=True)
    subprocess.run(['git','sparse-checkout','set','--stdin'],input='\n'.join(sorted(directories))+'\n',
                   text=True,cwd=destination,check=True,capture_output=True)
    subprocess.run(['git','remote','remove','origin'],cwd=destination,check=True,capture_output=True)
    subprocess.run(['git','config','user.name','HIROMU1015'],cwd=destination,check=True)
    subprocess.run(['git','config','user.email','u411612g@ecs.osaka-u.ac.jp'],cwd=destination,check=True)
    receipts = _bundle_receipts(metadata_repository) if metadata_repository else {}
    for bundle in bundles:
        sha = bundle['sha256']; ref = bundle.get('ref', 'HEAD')
        heads = imported_bundle_heads(metadata_repository, bundle, receipts) if metadata_repository else None
        if heads is None:
            path = cache.path(sha)
            if cache.missing([sha]): raise ValueError('Missing source Git bundle: '+sha)
            subprocess.run(['git','bundle','verify',str(path)],cwd=destination,check=True,capture_output=True)
            heads = [line.split(maxsplit=1) for line in subprocess.check_output(
                     ['git','bundle','list-heads',str(path)],cwd=destination,text=True).splitlines()]
            if metadata_repository is None:
                subprocess.run(['git','bundle','unbundle',str(path),ref],cwd=destination,check=True,capture_output=True)
        tips = [oid for oid, name in heads if name == ref]
        if len(tips) != 1: raise ValueError('Preparation bundle does not declare its unique checkout ref: '+ref)
        tip = tips[0]
        subprocess.run(['git','cat-file','-e',tip+'^{commit}'],cwd=destination,check=True,capture_output=True)
        if checkout_input_head and bundle.get('checkout_input_head',True): commit=tip
    subprocess.run(['git','checkout','-b','preparation-owned',commit],cwd=destination,check=True,capture_output=True)
    return destination


def pf_signal_checkout_paths(spec):
    """Select the output subtree of the fixed PF provider that publishes with git add --sparse."""
    if ((spec.get('stage'), spec.get('provider')) != ('signal', 'PF_SIGNALS')
            or not spec.get('source_workspace') or spec.get('workspaces')
            or spec.get('optional_outputs') or len(spec['outputs']) != 1):
        return ()
    from .pf_candidate_space import PORT_SOURCE

    script = next((Path(arg).name for arg in spec['command'] if arg.endswith('.py')), None)
    output, = spec['outputs']
    if (spec['source']['commit'] != PORT_SOURCE or script != 'run_pf_preparation_stage.py'
            or not re.fullmatch(r'workspace/docs/research/distributed_selected_pf/[0-9a-f]{64}', output)):
        return ()
    inputs = spec.get('inputs', {})
    if output + '/PF_SIGNALS.INPUT.json' not in inputs:
        return ()
    for name in (*inputs, *(spec.get('materialize_inputs') or {}).values()):
        if name.startswith('workspace/') and not name.startswith(output + '/'):
            return ()
    relative = Path(output).relative_to('workspace')
    # Preserve Git's per-directory publication and checkout rules as well.
    return (relative.as_posix(), *(str(parent / name) for parent in relative.parents if parent != Path('.')
                                  for name in ('.gitattributes', '.gitignore')))


def _include_declared_outputs(owned, directory, outputs, *, pf_signal_paths=()):
    """Prepare the provider's declared paths for writing and publishing results."""
    for alias,(workspace,source)in owned.items():
        if alias == 'source' and pf_signal_paths:
            # Keep tracked inputs and any existing evidence within this candidate.
            # Other docs remain accessible from Git without widening the checkout.
            tracked = subprocess.check_output(
                ['git', '--literal-pathspecs', 'ls-files', '-z', '--', *pf_signal_paths],
                cwd=workspace, stderr=subprocess.PIPE)
            if tracked:
                subprocess.run(['git', '--literal-pathspecs', 'restore', '--source=HEAD', '--worktree',
                                '--ignore-skip-worktree-bits', '--pathspec-from-file=-',
                                '--pathspec-file-nul'], cwd=workspace, input=tracked,
                               check=True, capture_output=True)
            continue
        directories=output_directories(outputs,workspace.relative_to(directory),workspace)
        if directories:
            subprocess.run(['git','sparse-checkout','add','--stdin'],input='\n'.join(sorted(directories))+'\n',
                           text=True,cwd=workspace,check=True,capture_output=True)


def _clone_owned_workspaces(spec, profile, views, directory, cache):
    source = Path(views[spec['source']['commit']])
    metadata = _metadata_repository_path(profile, source) if metadata_bundle_hashes({'preparation': spec}) else None
    owned = {}
    if spec.get('source_workspace'):
        source = _clone(source, directory/'workspace', spec.get('input_git_bundles', []), cache,
                        source_files=spec['source']['files'], metadata_repository=metadata)
        owned['source'] = (source, spec['source'])
    for alias, workspace in spec.get('workspaces', {}).items():
        if not alias.replace('_', '').replace('-', '').isalnum():
            raise ValueError('Unsafe preparation workspace alias')
        manifest = workspace['source']
        target = _clone(views[alias], directory/'workspaces'/alias, workspace.get('input_git_bundles', []),
                        cache, workspace.get('checkout_input_head', True), manifest['files'],
                        metadata_repository=metadata)
        owned[alias] = (target, manifest)
    return source, owned


def _check_owned_workspaces(spec, profile, views):
    """Validate the same sparse cones without writing a second working tree."""
    source = Path(views[spec['source']['commit']])
    metadata = _metadata_repository_path(profile, source) if metadata_bundles(spec) else None
    entries = []
    signal_paths = pf_signal_checkout_paths(spec)
    if spec.get('source_workspace'):
        entries.append((Path('workspace'), source, spec, True))
    for alias, workspace in spec.get('workspaces', {}).items():
        if not alias.replace('_', '').replace('-', '').isalnum():
            raise ValueError('Unsafe preparation workspace alias')
        entries.append((Path('workspaces')/alias, Path(views[alias]), workspace,
                        workspace.get('checkout_input_head', True)))
    try:
        for prefix, root, workspace, checkout_input_head in entries:
            repo = metadata if workspace.get('input_git_bundles') else root
            env = dict(os.environ)
            if repo != root:
                objects = subprocess.check_output(
                    ['git', 'rev-parse', '--git-path', 'objects'], cwd=root, text=True).strip()
                objects = str((root/objects).resolve())
                env['GIT_ALTERNATE_OBJECT_DIRECTORIES'] = os.pathsep.join(
                    filter(None, (objects, env.get('GIT_ALTERNATE_OBJECT_DIRECTORIES'))))
            commit = workspace['source']['commit']
            receipts = _bundle_receipts(repo) if repo == metadata else {}
            for bundle in workspace.get('input_git_bundles', []):
                heads = imported_bundle_heads(repo, bundle, receipts)
                if heads is None:
                    raise ValueError('Preparation metadata Git bundle missing before preflight: '+bundle['sha256'])
                if checkout_input_head and bundle.get('checkout_input_head', True):
                    commit = next(oid for oid, ref in heads if ref == bundle.get('ref', 'HEAD'))

            def tree(*args):
                raw = subprocess.check_output(['git', '--literal-pathspecs', 'ls-tree', '-z', *args],
                                              cwd=repo, env=env, stderr=subprocess.PIPE)
                return [(mode, kind, oid, os.fsdecode(name)) for row in raw.split(b'\0') if row
                        for header, name in [row.split(b'\t', 1)]
                        for mode, kind, oid in [header.decode().split()]]

            initial_cones = checkout_directories(workspace['source']['files'])
            cones = set(initial_cones)
            exact = signal_paths if prefix == Path('workspace') else ()
            outputs = [] if exact else list(spec['outputs']) + list(spec.get('optional_outputs', []))
            for name in outputs:
                try:
                    relative = Path(*artifact_path(name).parts).relative_to(prefix)
                except ValueError:
                    continue
                if not relative.parts:
                    continue
                # A file outside the initial sparse cones is not present in
                # the old checkout. Account for its initial visibility.
                visible = any(relative.is_relative_to(Path(cone)) for cone in initial_cones)
                visible |= any(Path(cone).is_relative_to(relative.parent) for cone in initial_cones)
                rows = tree(commit, '--', relative.as_posix()) if visible else []
                kind = rows[0][1] if rows else None
                cone = relative if kind == 'tree' or (kind is None and not relative.suffix) else relative.parent
                if cone.parts:
                    cones.add(cone.as_posix())
            parents = {'.'}
            for cone in cones:
                parents.update(p.as_posix() for p in Path(cone).parents)
            # Cone mode includes immediate sibling files at each ancestor,
            # but not the contents of unrelated archive directories.
            oids = {oid for _, kind, oid, _ in tree(commit) if kind == 'blob'}
            for parent in sorted(parents - {'.'}):
                rows = tree(commit, '--', parent)
                if rows and rows[0][1] == 'tree':
                    oids.update(oid for _, kind, oid, _ in tree(commit+':'+parent) if kind == 'blob')
            paths = sorted(cones.union(exact))
            if paths:
                oids.update(oid for _, kind, oid, _ in tree('-r', commit, '--', *paths) if kind == 'blob')
            if oids:
                checked = subprocess.check_output(['git', 'cat-file', '--batch-check'],
                    cwd=repo, env=env, input=''.join(oid+'\n' for oid in sorted(oids)),
                    text=True, stderr=subprocess.PIPE).splitlines()
                if len(checked) != len(oids) or any(row.endswith(' missing') for row in checked):
                    raise ValueError('Preparation Git workspace preflight failed at git sparse-checkout add: missing object')
    except subprocess.CalledProcessError as error:
        detail = error.stderr or ''
        if isinstance(detail, bytes):
            detail = detail.decode(errors='replace')
        raise ValueError('Preparation Git workspace preflight failed at git sparse-checkout add: '+detail.strip()[:500]) from error


def _export_bundle(root, source, output, input_head=None):
    base=source['commit']
    result=dict(ref='HEAD',head=_head(root),base=base)
    if input_head and input_head!=base:
        ancestry=subprocess.run(['git','merge-base','--is-ancestor',input_head,result['head']],
                                cwd=root,capture_output=True)
        if ancestry.returncode not in (0,1):ancestry.check_returncode()
        if ancestry.returncode==0:
            result['input_head']=input_head
            if input_head==result['head']:return result
            base=input_head
    if not subprocess.check_output(['git','rev-list','-1','HEAD','^'+base],cwd=root,text=True).strip():
        return None
    subprocess.run(['git','bundle','create',str(output),'HEAD','^'+base],cwd=root,check=True,capture_output=True)
    return dict(result,path=output.name)


def pauli_calibration_manifest(spec):
    from .rpe_preparation_paths import (
        PAULI_CALIBRATION_FILES, PAULI_CALIBRATION_SOURCE, PAULI_CALIBRATION_VIEW,
    )
    if spec.get('artificial') is True or spec.get('provider') not in ('PAULI_COMPILE', 'PAULI_AUDIT'):
        return None
    manifest = spec.get('required_views', {}).get(PAULI_CALIBRATION_VIEW, {}).get('source', {})
    if (manifest.get('commit') != PAULI_CALIBRATION_SOURCE
            or set(manifest.get('files', {})) != set(PAULI_CALIBRATION_FILES)
            or (not spec.get('dry_check_only') and 'provider' not in spec.get('workspaces', {}))):
        raise ValueError('Fixed Pauli calibration SOURCE view declaration missing')
    return manifest


def materialize_pauli_calibration_view(spec, fingerprint, directory):
    from .rpe_preparation_paths import PAULI_CALIBRATION_VIEW

    manifest = pauli_calibration_manifest(spec)
    if manifest is None:
        return
    expected = Path(fingerprint['views']['view:' + PAULI_CALIBRATION_VIEW]).resolve(strict=True)
    _guard_owned_source(expected, manifest)
    if not (directory/'workspaces'/'provider').is_dir():
        raise ValueError('Fixed Pauli calibration requires an owned provider workspace')
    alias = directory/'workspaces'/PAULI_CALIBRATION_VIEW
    alias.symlink_to(expected, target_is_directory=True)


def prepare_pauli_binding_publication(profile, assignment, workspace, base):
    """Give the legacy binding check an independently published, scoped ref."""
    publication = profile['pauli_binding_publication']
    origin, reference = publication['origin'], publication['base_ref']
    if _head(workspace) != base:
        raise ValueError('Pauli publication workspace does not start at its fixed public base')
    env = dict(os.environ, GIT_TERMINAL_PROMPT='0', GIT_SSH_COMMAND='ssh -o BatchMode=yes')
    result = subprocess.check_output(['git', 'ls-remote', '--exit-code', '--refs', origin, reference],
                                     cwd=workspace, env=env, text=True, timeout=25).splitlines()
    if len(result) != 1 or result[0].split()[1] != reference:
        raise ValueError('Pauli publication base ref is unavailable')
    published = result[0].split()[0]
    if published != base:
        raise ValueError('Pauli publication base ref differs from the fixed provider')
    ids = (assignment['job_id'], assignment['attempt_id'])
    if any(not v or any(c not in 'abcdefghijklmnopqrstuvwxyz0123456789-' for c in v) for v in ids):
        raise ValueError('Invalid Pauli publication attempt identity')
    branch = 'codex/rpe-pauli-binding-' + '-'.join(ids)
    subprocess.run(['git', 'branch', '-m', branch], cwd=workspace, check=True)
    subprocess.run(['git', 'remote', 'add', 'origin', origin], cwd=workspace, check=True)
    return dict(RPE_PAULI_BINDING_PUBLIC_BASE=base, GIT_SSH_COMMAND=env['GIT_SSH_COMMAND'],
                GIT_TERMINAL_PROMPT=env['GIT_TERMINAL_PROMPT'])


def execute(assignment, base_profile, directory):
    directory=Path(directory).resolve();directory.mkdir(parents=True,exist_ok=True)
    request=assignment['request'];spec=request['preparation'];profile=select_preparation_profile(base_profile,assignment)
    if spec.get('dry_check_only') is True:raise ValueError('Inspection-only saved-input task cannot execute a scientific leaf')
    fingerprint=current_preparation_fingerprint(assignment,base_profile)
    marker=directory/'PREPARATION_STARTED.json'
    with marker.open('x')as stream:json.dump(dict(request_sha256=assignment['request_sha256'],automatic_retry=False),stream)
    cache=worker_cache(profile);artifact_inputs=assigned_artifacts(assignment)
    stage_inputs=spec.get('stage_inputs',True)
    if stage_inputs:
        cache.materialize(artifact_inputs,directory/'inputs')
    elif cache.missing(artifact_inputs.values()):
        raise ValueError('Missing fixed preparation input artifact')
    execution_profile = assignment.get('host_execution_profile')
    if execution_profile is None:
        execution_profile = preparation_profile_core(profile)
    outcome=dict(route='preparation',request_id=request['request_id'],task_id=request['request_id'],
                 request_sha256=assignment['request_sha256'],stage=spec['stage'],source=spec['source'],
                 source_manifest=spec['source'],execution_profile_sha256=digest(execution_profile),
                 automatic_retry=False)
    try:
        source,owned=_clone_owned_workspaces(spec,profile,fingerprint['views'],directory,cache)
    except subprocess.CalledProcessError as error:
        return failed_git_workspace(directory, outcome, 'git owned workspace', error)
    # Transport releases may change without changing the verified provider
    # wrapper that a preparation command actually imports or executes.
    provider_transport=profile.get('preparation_adapter_root') or Path(__file__).resolve().parents[2]
    replacements={'@PYTHON@':profile['interpreter'],'@SOURCE@':str(source),'@WORK@':str(directory),'@INPUTS@':str(directory/'inputs'),'@TRANSPORT@':str(provider_transport)}
    for alias in spec.get('workspaces',{}):
        replacements['@WORKSPACE:'+alias+'@']=str(owned[alias][0])
    materialize_pauli_calibration_view(spec, fingerprint, directory)
    for alias in spec.get('required_views',{}):replacements['@VIEW:'+alias+'@']=fingerprint['views']['view:'+alias]
    for alias,facts in fingerprint.get('runtime_paths',{}).items():replacements['@PATH:'+alias+'@']=facts['path']
    for name,tool in fingerprint['tools'].items():replacements['@TOOL:'+name+'@']=tool['path']
    def resolve(value):
        for token,path in replacements.items():value=value.replace(token,path)
        return value
    bindings={str(old):resolve(value)for old,value in spec.get('path_bindings',{}).items()}
    for alias,required in spec.get('required_views',{}).items():
        if required.get('controller_path'):bindings[required['controller_path']]=replacements['@VIEW:'+alias+'@']
    for alias,required in spec.get('required_paths',{}).items():
        bindings[required['controller_path']]=replacements['@PATH:'+alias+'@']
    command=[resolve(rewrite_bound_argument(argument, bindings)) for argument in spec['command']]
    if spec.get('provider') == 'DF_SIGNALS' and profile.get('task_cpu_count') is not None:
        command = bind_df_signal_workers(command, profile['task_cpu_count'])
    if command[0]!=profile['interpreter'] and command[0]not in {t['path']for t in fingerprint['tools'].values()}:raise ValueError('Command does not use verified Python/compiler')
    outcome['resolved_path_bindings'] = bindings
    signal_paths = pf_signal_checkout_paths(spec)
    try:
        _include_declared_outputs(owned,directory,list(spec['outputs'])+list(spec.get('optional_outputs',[])),
                                  pf_signal_paths=signal_paths)
    except subprocess.CalledProcessError as error:
        # Git has already exited and the provider has not started. Return the
        # failure with the original attempt so recovery need not infer it.
        step = 'git owned workspace' if signal_paths else 'git sparse-checkout add'
        return failed_git_workspace(directory, outcome, step, error)
    # Inputs may contain prior owned workspace outputs. Materialize after clone.
    target_inputs=spec.get('materialize_inputs')
    if target_inputs is None:
        target_inputs={name:name for name in artifact_inputs if name.startswith(('workspace/','workspaces/','private/'))}
    materialized = {}
    for input_name, destination in target_inputs.items():
        relative = artifact_path(destination).as_posix()
        sha = artifact_inputs[input_name]
        if relative in materialized and materialized[relative] != sha:
            raise ValueError('Different input artifacts use the same working destination')
        materialized[relative] = sha
    # Use the existing streaming, atomic, private-copy path for both staged
    # and unstaged input contracts. The original bytes are already in the CAS.
    try:
        cache.materialize(materialized, directory)
    except ValueError as error:
        raise ValueError('Input would replace different fixed workspace bytes: '+str(error)) from error
    _guard_owned_source(source,spec['source'])
    for alias,(workspace,manifest)in owned.items():_guard_owned_source(workspace,manifest)
    input_heads={}
    if spec.get('return_git_delta') is True:
        input_heads={alias:_head(workspace) for alias,(workspace,_) in owned.items()}
    runtime_bindings = bindings
    if spec.get('provider') == 'PF_SIGNALS':
        runtime_bindings = pf_snapshot_runtime_bindings(bindings, directory, materialized)
    env=dict(preparation_environment(profile,declared_core=spec.get('runtime_requirements',{}).get('declared_openblas_coretype')),PYTHONDONTWRITEBYTECODE='1',RPE_PREPARATION_PATH_MAP=json.dumps(runtime_bindings),
             RPE_PREPARATION_PYTHON=profile['interpreter'])
    if spec.get('publish_pauli_binding') is True:
        provider, manifest = owned['provider']
        if ('--no-push' not in command or '--phase' not in command
                or command[command.index('--phase')+1:command.index('--phase')+2] != ['compile']):
            raise ValueError('Pauli binding publication requires the fixed compile command')
        try:
            env.update(prepare_pauli_binding_publication(profile, assignment, provider, manifest['commit']))
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            outcome.update(status='PREPARATION_FAILED', artifacts={}, git_bundles=[],
                           workspace_error=dict(step='Pauli binding publication preflight',
                                                reason=str(error), scientific_body_started=False))
            put(directory/'ARTIFACT_MANIFEST.json', {})
            put(directory/'OUTCOME.json', outcome)
            return outcome
        command.append('--publish-binding')
        command = pauli_calibration_command(command, fingerprint['pauli_calibration_runtime'], directory, source)
    signal_mode_record = None
    if spec.get('provider') == 'HCHAIN_SCOPED':
        cpus = profile.get('task_cpu_count', 1)
        if type(cpus) is not int or cpus < 1:
            raise ValueError('H-chain preparation requires a positive CPU reservation')
        env['RPE_HCHAIN_PREPARATION_CPUS'] = str(cpus)
        if spec['stage'] == 'signal':
            from .rpe_hchain_signal_startup import SIGNAL_MODE_ENV, SIGNAL_MODE_FILE

            signal_mode_record = directory/SIGNAL_MODE_FILE
            env[SIGNAL_MODE_ENV] = str(signal_mode_record)
            if profile.get('host_id') == 'local' and env.get('RPE_PBS_INDEPENDENT_PREPARATION') == '1':
                from .rpe_pbs_attempt_control import independent_worker_part

                env['RPE_HCHAIN_SIGNAL_PROGRESS'] = str(directory/'HCHAIN_SIGNAL_PROGRESS.json')
                if part := independent_worker_part(directory.resolve().parents[1]):
                    env['RPE_HCHAIN_SIGNAL_REUSE_ROOT'] = str(part)
        if spec['stage'] == 'audit':
            from .rpe_local_audit_pilot import PRICE_PROGRESS, PRICE_PROGRESS_ENV

            env[PRICE_PROGRESS_ENV] = str(directory/PRICE_PROGRESS)
    if spec.get('provider') in ('PF_COMPILE', 'PF_HOLDOUT_COMPILE'):
        reservation = assignment.get('pbs_launch_resources') or {}
        cpus = reservation.get('cpu', profile.get('task_cpu_count') or profile.get('dp_workers') or 1)
        if type(cpus) is not int or cpus < 1:
            raise ValueError('PF compilation requires a positive CPU reservation')
        env['RPE_PF_COMPILE_CPUS'] = str(cpus)
    if spec.get('parallel_df_price_axes') is True:
        env.update(RPE_DF_PRICE_AXIS_WORKERS=str(profile['task_cpu_count']),
                   OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
                   RAYON_NUM_THREADS='1', QISKIT_NUM_PROCS='1')
    from .rpe_preparation_queue import fixed_hchain_preparation_entry, needs_fixed_h4_price_bootstrap

    launch = command
    transport = Path(__file__).resolve().parents[2]/'scripts/run_rpe_hchain_preparation.py'
    signal_roundoff = (spec['stage'] == 'signal' and fixed_hchain_preparation_entry(request)
                       and Path(command[2]).resolve() != transport)
    if needs_fixed_h4_price_bootstrap(request, profile):
        launch = [*command[:2], str(transport), '--fixed-price-entry', *command[2:]]
    elif signal_roundoff:
        launch = [*command[:2], str(transport), '--fixed-signal-entry', *command[2:]]
    start=time.monotonic();timing_append(directory/'JOB_STAGES.jsonl','PREPARATION_BODY_START',stage=spec['stage'])
    # Sample this attempt's aggregate process tree, including parallel wrapper
    # children. A sampled peak is observation, not a certified memory limit.
    sample_stop=threading.Event();measurement={'peak_sampled_rss_bytes':0,'samples':0}
    def sample_resources():
        from .rpe_q3_resources import owned_tree_sample
        while not sample_stop.is_set():
            try:
                value=owned_tree_sample(os.getpid())
                measurement['peak_sampled_rss_bytes']=max(measurement['peak_sampled_rss_bytes'],value['rss_bytes'])
                measurement['samples']+=1
            except (OSError,ValueError):
                pass
            sample_stop.wait(.25)
    sampler=None
    if not spec.get('artificial'):
        sampler=threading.Thread(target=sample_resources,name='preparation-resource-sample',daemon=True)
        sampler.start()
    with ExitStack() as resources:
        try:
            if spec['stage'] == 'compile' and profile.get('host_id') == 'local':
                use_local_compiler_temporary_files(resources, env)
            log = resources.enter_context((directory/'PREPARATION_BODY.log').open('xb'))
            process = subprocess.run(launch, cwd=source, env=env, stdout=log, stderr=subprocess.STDOUT)
        except OSError as error:
            if error.errno != errno.E2BIG:
                raise
            timing_append(directory/'JOB_STAGES.jsonl', 'PREPARATION_EXEC_REJECTED', stage=spec['stage'],
                          errno=error.errno, scientific_body_started=False)
            outcome.update(status='PREPARATION_FAILED', artifacts={}, git_bundles=[],
                           workspace_error=dict(step='exec', error='E2BIG', scientific_body_started=False))
            put(directory/'ARTIFACT_MANIFEST.json', {})
            put(directory/'OUTCOME.json', outcome)
            return outcome
        finally:
            sample_stop.set()
            if sampler is not None:sampler.join()
    timing_append(directory/'JOB_STAGES.jsonl','PREPARATION_BODY_END',stage=spec['stage'],returncode=process.returncode)
    receipt=dict(command=command,source=spec['source'],runtime=fingerprint['runtime'],tools=fingerprint['tools'],returncode=process.returncode if process.returncode>=0 else None,signal=-process.returncode if process.returncode<0 else None,wall_seconds=time.monotonic()-start,automatic_retry=False)
    if launch is not command:
        receipt['fixed_signal_bootstrap' if signal_roundoff else 'fixed_price_bootstrap'] = launch[2]
    receipt['numerical_environment']={key:env.get(key) for key in
        ('OPENBLAS_CORETYPE','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','RAYON_NUM_THREADS','QISKIT_NUM_PROCS')}
    if signal_mode_record is not None and signal_mode_record.is_file():
        receipt['signal_startup'] = read(signal_mode_record)
        outcome['signal_startup'] = receipt['signal_startup']
    if (spec.get('provider') == 'HCHAIN_SCOPED' and spec['stage'] == 'signal'
            and (reused_signals := directory/'HCHAIN_REUSED_SIGNALS.json').is_file()):
        receipt['reused_signals'] = read(reused_signals)
    if measurement['samples']:
        measurement.update(scope='OWNED_PROCESS_TREE_SAMPLED_NOT_UPPER_BOUND',sample_period_seconds=.25,
                           task_cpu_count=profile.get('task_cpu_count'),provider=spec.get('provider'),
                           source=spec['source']['commit'],host_id=profile['host_id'])
        receipt['resource_measurement']=measurement
        outcome['resource_measurement']=measurement
    if process.returncode != 0:
        receipt['provider_session_drained'] = calibration_session_drained(directory)
    put(directory/'PREPARATION_RECEIPT.json',receipt)
    outputs=list(spec['outputs']);bundles=[]
    # The fixed PF wrapper can write to the attempt, while the worker daemon
    # owns the delivery cache outside that mount namespace.
    defer_capture = (spec.get('provider') or '').startswith('PF_') and bool(os.environ.get('RPE_PF_LEGACY_RUNTIME'))
    if defer_capture:
        outcome['deferred_artifact_capture'] = True
    for name in spec.get('optional_outputs',[]):
        artifact_path(name)
        if directory.joinpath(*Path(name).parts).exists():outputs.append(name)
    if process.returncode==0:
        for alias,(workspace,manifest)in owned.items():
            path=directory/(alias+'-output.bundle');bundle=_export_bundle(workspace,manifest,path,input_heads.get(alias))
            if bundle:
                bundle['workspace']='workspace'if alias=='source'else'workspaces/'+alias
                if 'path' in bundle:outputs.append(path.name)
                bundles.append(bundle)
        artifacts=cache.capture(directory,outputs,manifest_only=defer_capture)
    else:
        artifacts = cache.capture(directory, failed_preparation_outputs(directory, spec),manifest_only=defer_capture)
        # Every provider reports enough information to classify an exited
        # body, even when it produces no stdout or result artifacts. Do not
        # infer numerical failure from a generic process exit code.
        with (directory/'PREPARATION_BODY.log').open('rb') as body:
            body.seek(-min(os.fstat(body.fileno()).st_size, 4096), os.SEEK_END)
            tail = body.read().decode(errors='replace').strip().splitlines()
        outcome['failure_summary'] = tail[-1][:600] if tail else 'Provider returned without diagnostic output'
        outcome['failure_diagnostic'] = dict(phase='PROVIDER_RETURN', provider=spec.get('provider'),
            returncode=process.returncode if process.returncode>=0 else None,
            signal=-process.returncode if process.returncode<0 else None,
            scientific_body_started=True, returned_artifacts=len(artifacts))
        startup_failure = hchain_startup_failure(directory, request, outcome['failure_summary'])
        if startup_failure:
            field = startup_failure['field']
            outcome['failure_diagnostic'].update(startup_failure)
            if startup_failure['phase'] == 'HCHAIN_PROVIDER_IMPORT':
                outcome['failure_diagnostic']['adapter_commit'] = (profile.get('preparation_adapter_manifest') or {}).get('commit')
            # Only a plan-wide binding mismatch blocks other batches. A single
            # schedule mismatch does not prove that other cells are invalid.
            hold = hchain_startup_hold(profile, request, fingerprint)
            if hold is not None and field in ('binding', 'target', 'compiler', 'verified_saved_preparations',
                                              'signal_backend', 'startup_exception'):
                put(hold, dict(job_id=request['request_id'], request_sha256=assignment['request_sha256'],
                               field=field, automatic_retry=False))
    outcome.update(status='PREPARATION_COMPLETE'if process.returncode==0 else'PREPARATION_FAILED',
                   artifacts=artifacts,git_bundles=bundles)
    put(directory/'ARTIFACT_MANIFEST.json',artifacts);put(directory/'OUTCOME.json',outcome)
    return outcome


def failed_git_workspace(directory, outcome, step, error):
    outcome.update(status='PREPARATION_FAILED', artifacts={}, git_bundles=[],
                   workspace_error=dict(step=step, returncode=error.returncode,
                                        scientific_body_started=False))
    print(str(error), error.stderr or '', file=sys.stderr)
    put(directory/'ARTIFACT_MANIFEST.json', {})
    put(directory/'OUTCOME.json', outcome)
    return outcome


def calibration_session_drained(directory):
    """The adapter and its detached supervisor may remain after the provider."""
    from .rpe_q3_worker import session_has_live_members

    try:
        supervisor = read(directory/'SUPERVISOR_STARTED.json')
        owner = supervisor['pid']
        session = os.getsid(0)
        if (owner != os.getppid() or session != owner or supervisor['session_id'] != session):
            return False
        return not session_has_live_members(session, exclude=(owner, os.getpid()))
    except (OSError, ValueError, KeyError, IndexError, TypeError):
        return False


def failed_preparation_outputs(directory, spec):
    """Return small failure evidence from owned output paths. Keep it unadmitted."""
    provider = spec.get('provider')
    paths = set()
    if provider == 'HCHAIN_SCOPED' and spec.get('stage') == 'signal':
        from .rpe_hchain_preparation_validation import SIGNAL_RANGE_HOLD
        paths.add(directory / SIGNAL_RANGE_HOLD)
    for output in spec['outputs']:
        base = directory/artifact_path(output)
        if provider == 'DF_CALIBRATION':
            acquisition = base/'df_prices/calibration/acquisition'
            for receipt in acquisition.glob('m*/p*/**/PATH_RECEIPT.json'):
                if not df_calibration_receipt(receipt.relative_to(directory).as_posix(), output):
                    continue
                paths.update((receipt, receipt.with_name('cosine.json'), receipt.with_name('sine.json')))
            paths.add(acquisition/'RESULT.json')
        elif provider == 'DF_SIGNALS':
            paths.update((base/'df_signals/RESULT.json', base/'df_signals/STOP.json'))
            paths.update((base/'df_signals/raw').glob('m[0-9]*.json'))
        elif provider == 'HCHAIN_SCOPED':
            paths.add(base)
        elif provider in ('PF_COMPILE', 'PF_HOLDOUT_COMPILE'):
            phase = 'calibration' if provider == 'PF_COMPILE' else 'holdout'
            raw = base/phase/'run01'
            paths.update(raw/name for name in (
                'RESULT.json', 'PRICES.json', 'SIDECARS_UNBOUND.json', 'IMPLEMENTATION_EVIDENCE.json'))
    return sorted(path.relative_to(directory).as_posix() for path in paths
                  if path.is_file() and not path.is_symlink() and path.resolve().is_relative_to(directory))


def collect(assignment, profile, directory):
    directory=Path(directory);outcome=read(directory/'OUTCOME.json')
    if outcome.get('request_id')!=assignment['job_id']or outcome.get('request_sha256')!=assignment['request_sha256']:raise ValueError('Preparation outcome identity differs')
    if outcome.get('status')not in ('PREPARATION_COMPLETE','PREPARATION_FAILED'):raise ValueError('No established preparation outcome')
    cache=worker_cache(profile)
    if outcome.get('deferred_artifact_capture') is not True and cache.missing(outcome.get('artifacts',{}).values()):
        raise ValueError('Completed preparation artifact missing')
    for path,sha in outcome.get('artifacts',{}).items():
        actual=directory.joinpath(*artifact_path(path).parts)
        if not actual.is_file()or hashlib.sha256(actual.read_bytes()).hexdigest()!=sha:raise ValueError('Completed preparation output differs: '+path)
    return outcome


def cache_deferred_artifacts(assignment, directory, outcome, cache, missing):
    if outcome.get('deferred_artifact_capture') is not True or not missing:
        return
    spec = assignment['request']['preparation']
    if (not (spec.get('provider') or '').startswith('PF_')
            or outcome['request_id'] != assignment['job_id']
            or outcome['request_sha256'] != assignment['request_sha256']):
        raise ValueError('Deferred preparation artifacts have a different owner')
    remaining = set(missing)
    directory = Path(directory).resolve()
    for relative, sha in outcome['artifacts'].items():
        if sha not in remaining:
            continue
        path = directory / artifact_path(relative)
        if path.resolve() != path or not path.is_file():
            raise ValueError('Deferred artifact is outside its owned workspace or missing: ' + relative)
        cache.put_file(path, sha)
        remaining.remove(sha)
    if remaining:
        raise ValueError('Deferred preparation manifest is incomplete')


def validate_preparation_fingerprint(assignment, base_profile, fingerprint):
    """Bind a fresh metadata-only host report to the central stage contract.

    The host's existing source/runtime probes establish actual facts; this pure
    check compares those facts with the configured profile and exact REQUEST.
    It never starts a provider or treats Q3 readiness as preparation readiness.
    """
    request=assignment['request'];spec=request['preparation']
    if requires_signal_range_hold(spec) and fingerprint.get('hchain_signal_range_hold') is not True:
        raise ValueError('Worker transport does not preserve H-chain signal range holds')
    selected=select_preparation_profile(base_profile,assignment)
    expected=dict(schema='RPE_PREPARATION_CURRENT_HOST_FINGERPRINT_V1',stage=spec['stage'],
        provider=spec.get('provider'),request_sha256=assignment['request_sha256'],source_manifest=spec['source'],
        input_hashes=spec.get('input_hashes',[]),working_input_hashes=spec.get('working_input_hashes',[]),
        required_views=spec.get('required_views',{}),required_paths=spec.get('required_paths',{}),
        input_artifacts=input_manifest(request),profile=preparation_profile_core(selected))
    for key,value in expected.items():
        if fingerprint.get(key)!=value:raise ValueError('Current preparation fingerprint differs: '+key)
    if digest(request)!=assignment['request_sha256']or request['request_id']!=assignment['job_id']:
        raise ValueError('Current preparation REQUEST identity differs')
    expected_views={}
    sources=[(spec['source']['commit'],spec['source'])]+[(name,item['source'])for name,item in spec.get('workspaces',{}).items()]
    sources += [('view:'+name,item['source'])for name,item in spec.get('required_views',{}).items()]
    for alias,source in sources:
        configured=(selected.get('preparation_sources')or{}).get(source['commit'],selected.get('root'))
        if isinstance(configured,dict):configured=configured.get('root')
        expected_views[alias]=str(configured)
    if fingerprint.get('views')!=expected_views:raise ValueError('Current preparation SOURCE views differ')
    declared=input_manifest(request)
    for locator in spec.get('working_input_hashes',[]):
        name=str(artifact_path(locator['path']));sha=artifact_hash(locator['sha256'])
        if declared.get(name)!=sha:raise ValueError('Current preparation WORKING input is not bound to its immutable artifact')
    runtime_paths={};configured_paths=selected.get('preparation_paths')or{}
    for alias,required in spec.get('required_paths',{}).items():
        configured=configured_paths.get(alias,configured_paths.get(required['controller_path']))
        if isinstance(configured,dict):configured=configured.get('path')
        if not isinstance(configured,str)or not configured:raise ValueError('Required runtime path is not configured: '+alias)
        kind=required.get('kind')
        if kind=='file':
            runtime_paths[alias]=dict(path=configured,kind=kind,sha256=artifact_hash(required['sha256']))
        elif kind=='directory':
            files=required.get('files')
            if not isinstance(files,dict)or not files:raise ValueError('Required runtime provider SOURCE manifest missing: '+alias)
            files={str(artifact_path(name)):artifact_hash(sha)for name,sha in files.items()}
            runtime_paths[alias]=dict(path=configured,kind=kind,files=files)
        else:raise ValueError('Unknown required runtime path type')
    if fingerprint.get('runtime_paths')!=runtime_paths:raise ValueError('Current preparation runtime paths differ')
    if spec.get('publish_pauli_binding') is True:
        mounts = selected['pauli_binding_publication']['legacy_runtime']
        expected_mounts = {mount['controller_path']: {key: value for key, value in mount.items()
                                                    if key != 'controller_path'}
                           for mount in mounts.values()}
        if fingerprint.get('pauli_calibration_runtime') != expected_mounts:
            raise ValueError('Pauli calibration runtime path fingerprint differs')
    if spec.get('artificial')is not True and not selected.get('preparation_adapter_manifest'):
        raise ValueError('Fixed preparation adapter manifest missing')
    runtime=fingerprint.get('runtime')or{}
    python=selected['interpreter']
    if runtime.get('executable')!=python:
        if runtime.get('interpreter_invocation')!=python or not runtime.get('actual_executable_realpath'):
            raise ValueError('Current preparation actual interpreter differs')
        artifact_hash(runtime.get('launcher_sha256'));artifact_hash(runtime.get('actual_binary_sha256'))
    if not runtime.get('version')or not isinstance(runtime.get('version_info'),list):raise ValueError('Current preparation runtime observation missing')
    requirements=spec.get('runtime_requirements',{})
    if spec.get('stage')=='compile'and spec.get('artificial')is not True and not requirements.get('packages',{}).get('qiskit')and not requirements.get('tools'):
        raise ValueError('Compile requires the fixed compiler version/package or tool contract')
    prefix=requirements.get('version_info_prefix',[])
    if runtime['version_info'][:len(prefix)]!=prefix:raise ValueError('Current preparation Python version differs')
    for name,version in requirements.get('packages',{}).items():
        observed=runtime.get('packages',{}).get(name)
        if not isinstance(observed,str)or(version is not None and observed!=version):raise ValueError('Current preparation package differs: '+name)
    for name,value in (selected.get('runtime')or{}).items():
        if runtime.get(name)!=value:raise ValueError('Current preparation runtime contract differs: '+name)
    tools=fingerprint.get('tools')or{}
    if set(tools)!=set(requirements.get('tools',{})):raise ValueError('Current preparation compiler/tool set differs')
    for name,requirement in requirements.get('tools',{}).items():
        observed=tools[name];configured=(selected.get('preparation_tools')or{}).get(name)
        configured={'path':configured}if isinstance(configured,str)else configured
        if not configured or observed.get('path')!=configured.get('path'):raise ValueError('Current preparation compiler/tool path differs: '+name)
        artifact_hash(observed.get('sha256'))
        requirement=requirement if isinstance(requirement,dict)else{'version_contains':requirement}
        for item in (requirement,configured):
            if item.get('sha256')and observed['sha256']!=item['sha256']:raise ValueError('Current preparation compiler/tool hash differs: '+name)
        if requirement.get('version_contains')and requirement['version_contains']not in observed.get('version',''):
            raise ValueError('Current preparation compiler/tool version differs: '+name)
    return preparation_profile_core(selected)
