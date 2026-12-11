"""Canonical preparation identities, shared by planning, dry-check and dispatch."""
from copy import deepcopy
import json
from pathlib import Path
from .rpe_hchain_price_lowering import ARCHIVED_H4_PRICE_PROVIDER_SHA256
from .rpe_q3_coordinator import digest
from .rpe_q3_recovery import technical_exception_reason
from .rpe_preparation_artifacts import input_manifest,artifact_path


def normalize_preparation_request(request, *, source_manifest=None, dependencies=()):
    request=deepcopy(request)
    if request.get('route',{}).get('kind')!='preparation':raise ValueError('Preparation route required')
    preparation=request.get('preparation')
    if not isinstance(preparation,dict) or (preparation.get('stage') not in ('signal','compile','audit')
            and (preparation.get('stage'),preparation.get('provider'))!=('determination','HCHAIN_DETERMINATION')):
        raise ValueError('Preparation stage must be signal, compile, or audit')
    optional = preparation.get('optional_price_validation', False)
    if type(optional) is not bool or (optional and preparation['stage'] != 'compile'):
        raise ValueError('Optional price validation must be a compile preparation')
    if dependencies:preparation['dependencies']=list(dict.fromkeys(dependencies))
    preparation.setdefault('dependencies',[])
    preparation.setdefault('inputs',{})
    if not preparation.get('source'):
        if preparation.get('artificial')is not True or not source_manifest:
            raise ValueError('Fixed preparation SOURCE manifest required')
        preparation['source']=deepcopy(source_manifest)
    if not isinstance(preparation['source'].get('commit'),str)or not isinstance(preparation['source'].get('files'),dict):
        raise ValueError('Preparation SOURCE must pin commit and files')
    preparation['inputs']=input_manifest(request)
    for name in preparation.get('outputs',[]):artifact_path(name)
    # The derived ID is excluded from its own seed; all execution/scientific
    # fields, including source, inputs, dependencies and command, remain bound.
    if 'output_versions' in preparation or 'scientific_job_sha256' in preparation:
        from .rpe_hchain_science_versions import preparation_science_id
        existing = preparation.get('scientific_job_sha256')
        scientific = preparation_science_id(request)
        if scientific is None or existing not in (None, scientific):
            raise ValueError('Preparation scientific job identity differs')
        preparation['scientific_job_sha256'] = scientific
    provided=request.pop('request_id',None)
    identity='prep-'+digest(request)[:24]
    if provided is not None and provided!=identity:raise ValueError('Preparation request ID differs from its full definition')
    request['request_id']=identity
    return request


def preparation_job_id(request, *, source_manifest=None, dependencies=()):
    return normalize_preparation_request(request,source_manifest=source_manifest,dependencies=dependencies)['request_id']


PROVIDER_IMPORT_FAILURE = 'HCHAIN_PROVIDER_IMPORT'
_LEGACY_H4_FINGERPRINT_IMPORT = "ModuleNotFoundError: No module named 'trottertracks.resource_applicability.h6_hash_reuse_v1'"
_LEGACY_H4_PRICE_RUNNER_SHA256 = '98a7274c38fc0f213b3dd21e001170d3cb3dc9217eafbdf82d25bf2705d39a93'
_HCHAIN_PREPARATION_RUNNER = 'scripts/run_rpe_hchain_preparation.py'


def fixed_hchain_preparation_entry(request):
    prep = request['preparation']
    return (prep.get('provider') == 'HCHAIN_SCOPED'
            and (prep.get('command') or [])[2:4] == ['@TRANSPORT@/'+_HCHAIN_PREPARATION_RUNNER, '--provider'])


def fixed_h4_price_request(request):
    prep = request['preparation']
    return (request.get('original_contract', {}).get('binding', {}).get('system') == 'H4'
            and fixed_hchain_preparation_entry(request) and prep.get('stage') in ('compile', 'audit')
            and prep['command'][4:5] == ['@SOURCE@/scripts/h2_df'])


def needs_fixed_h4_price_bootstrap(request, profile):
    prep = request['preparation']
    if not fixed_hchain_preparation_entry(request) or prep.get('stage') not in ('compile', 'audit'):
        return False
    if (prep['command'][4:5] == ['@SOURCE@/scripts/h2_df']
            and prep['source']['files'].get('scripts/h2_df/h4_scope_worker.py') == ARCHIVED_H4_PRICE_PROVIDER_SHA256):
        return True
    required = prep.get('required_adapter_files') or {}
    files = (profile.get('preparation_adapter_manifest') or {}).get('files', {})
    return (fixed_h4_price_request(request)
            and required.get(_HCHAIN_PREPARATION_RUNNER) == _LEGACY_H4_PRICE_RUNNER_SHA256
            and files.get(_HCHAIN_PREPARATION_RUNNER) == _LEGACY_H4_PRICE_RUNNER_SHA256)


def legacy_h4_price_import_failure(request, outcome):
    """Identify the one old H4 load-order failure from the saved outcome."""
    diagnostic = outcome.get('failure_diagnostic') or {}
    return (fixed_h4_price_request(request)
            and outcome.get('status') == 'PREPARATION_FAILED'
            and outcome.get('request_id') == request['request_id']
            and outcome.get('failure_summary') == _LEGACY_H4_FINGERPRINT_IMPORT
            and diagnostic.get('phase') == 'PROVIDER_RETURN'
            and diagnostic.get('returned_artifacts') == 0
            and not outcome.get('artifacts') and not outcome.get('git_bundles'))


def ended_technical_preparation(executor, job_id, *, allow_provider_import=False):
    """Return an evidenced operational failure of a completed queue attempt."""
    row = executor.store.row(job_id)
    if (not row or row['state'] != 'ACCEPTED' or not row['attempt_id'] or not row['completion_sha256']
            or digest(row['request']) != row['request_sha256']):
        return None
    request = row['request']
    preparation = request['preparation']
    if (preparation.get('optional_price_validation') or preparation.get('dry_check_only')
            or preparation.get('artificial')):
        return None
    directory = executor.run_dir/'jobs'/row['method']/job_id
    try:
        launch, outcome, adapter = (json.loads((directory/name).read_bytes()) for name in (
            'LAUNCH.json', 'OUTCOME.json', 'PROCESS_RETURN.json'))
        if ((launch['host_id'], launch['attempt_id']) != (row['host_id'], row['attempt_id'])
                or outcome.get('status') != 'PREPARATION_FAILED' or outcome.get('request_id') != job_id
                or outcome.get('request_sha256') != row['request_sha256']
                or outcome.get('source_manifest') != preparation['source']
                or outcome.get('stage') != preparation['stage']
                or type(adapter.get('returncode')) is not int or adapter['returncode'] == 0
                or adapter.get('signal') is not None or adapter.get('automatic_retry') is not False
                or outcome.get('git_bundles')):
            return None
        artifacts = outcome.get('artifacts', {})
        if any(Path(name).name.endswith('STOP.json') for name in artifacts):
            return None
        workspace_error = outcome.get('workspace_error') or {}
        if (workspace_error.get('scientific_body_started') is False
                and workspace_error.get('step') in ('git owned workspace', 'git sparse-checkout add')
                and type(workspace_error.get('returncode')) is int and workspace_error['returncode'] > 0
                and not artifacts):
            return dict(row=row, reason='VERIFIED_PRE_SCIENCE_WORKSPACE_FAILURE', artifacts=artifacts)
        provider = json.loads((directory/'PREPARATION_RECEIPT.json').read_bytes())
        if (provider.get('source') != preparation['source'] or provider.get('provider_session_drained') is not True
                or type(provider.get('returncode')) is not int or provider['returncode'] == 0
                or provider.get('signal') is not None or provider.get('automatic_retry') is not False):
            return None
        diagnostic = outcome.get('failure_diagnostic') or {}
        if (diagnostic.get('provider') != preparation.get('provider')
                or diagnostic.get('returncode') != provider['returncode'] or diagnostic.get('signal') is not None):
            return None
        if (allow_provider_import and preparation['provider'] == 'HCHAIN_SCOPED' and not artifacts
                and diagnostic.get('phase') == PROVIDER_IMPORT_FAILURE
                and diagnostic.get('field') == 'provider_import'
                and diagnostic.get('scientific_body_started') is False and diagnostic.get('numerical_startup') is False
                and diagnostic.get('leaf_started') is False and diagnostic.get('automatic_retry') is False
                and diagnostic.get('budget_disposition') == 'NOT_STARTED'
                and isinstance(diagnostic.get('adapter_commit'), str) and diagnostic['adapter_commit']):
            return dict(row=row, reason=PROVIDER_IMPORT_FAILURE, artifacts=artifacts,
                        adapter_commit=diagnostic['adapter_commit'])
        if (allow_provider_import and legacy_h4_price_import_failure(request, outcome)
                and not provider.get('fixed_price_bootstrap')
                and not (directory/'HCHAIN_PRICE_PROGRESS.jsonl').exists()):
            profile = ((row.get('eligibility') or {}).get('execution_profiles') or {}).get(row['host_id'])
            manifest = (profile or {}).get('preparation_adapter_manifest') or {}
            commit = manifest.get('commit')
            runner = _HCHAIN_PREPARATION_RUNNER
            expected_runner = (preparation.get('required_adapter_files') or {}).get(runner)
            actual_runner = (manifest.get('files') or {}).get(runner)
            if (isinstance(commit, str) and len(commit) == 40 and all(c in '0123456789abcdef' for c in commit)
                    and expected_runner is not None and expected_runner == actual_runner
                    and digest(profile) == outcome.get('execution_profile_sha256')
                    and provider.get('command', [])[2:3] == [
                        str(Path(profile['preparation_adapter_root'])/runner)]):
                return dict(row=row, reason=PROVIDER_IMPORT_FAILURE, artifacts=artifacts, adapter_commit=commit,
                            repair_runner=True)
        if (diagnostic.get('phase') != 'PROVIDER_RETURN' or diagnostic.get('field')
                or diagnostic.get('scientific_body_started') is not True):
            return None
        # Use the terminal exception, never infer OOM from SIGKILL or a
        # nonzero exit code. Numerical/implementation gates keep their STOP.
        summary = outcome.get('failure_summary', '')
        reason = technical_exception_reason(summary, preparation=True)
        if reason is None:
            return None
        return dict(row=row, reason=reason, artifacts=artifacts)
    except (OSError, KeyError, TypeError, ValueError, AttributeError):
        return None


def technical_preparation_successor(failure):
    """Use the normal queue's deterministic successor identity."""
    row = failure['row']
    request = deepcopy(row['request'])
    request.pop('request_id')
    request['preparation']['supersedes_preparation'] = dict(
        job_id=row['job_id'], attempt_id=row['attempt_id'], reason=failure['reason'],
        inherit_host_placement=True)
    return request


def submit_registered_horizons(runtime, candidates, policy, source_M):
    """Start fixed, scoped extension work while the shorter horizon is running."""
    from .rpe_scaled_shots import projection_id

    bindings = (runtime.settings.get('horizon_extensions') or {}).get('bindings', {})
    requests = []
    for candidate in candidates:
        # Reinstatement of a previously attempted allocation does not
        # authorize preparation of a different horizon for that candidate.
        if candidate.get('technical_recovery_only') or candidate.get('closure_screening_rounds'):
            continue
        cid = candidate.get('configuration_id')
        binding = bindings.get(cid)
        if not binding or candidate.get('M', source_M) != binding['source_M']:
            continue
        for horizon in policy['M']:
            if str(horizon) not in binding.get('rounds', {}):
                continue
            rounds = list(range(binding['source_M'] + 1, horizon + 1))
            if rounds:
                requests.append(dict(source_configuration_id=cid, source_M=binding['source_M'],
                    configuration_id=projection_id(cid, binding['source_M'], horizon), M=horizon,
                    extension_rounds=rounds))
    return submit_horizon_preparation(runtime, requests, exploratory=policy.get('exploratory_cost') is True)


def submit_horizon_preparation(runtime, requests, *, exploratory=False):
    """Resolve only the requested extension rounds against a fixed provider catalog.

    The catalog belongs to the release's preparation settings. Candidate aliases
    can point to the same physical round and task name. The normal ledger derives
    the final job identity from the same fixed request with its dependencies.
    """
    catalog = runtime.settings.get('horizon_extensions') or {}
    bindings, tasks = catalog.get('bindings', {}), catalog.get('tasks', {})
    pf_terminal_prices = runtime.settings.get('pf_terminal_price_leaves', {})
    submitted = {}
    budgets = runtime.settings.get('budgets', {})

    def validate(name, order, visiting=()):
        if name in order:
            return
        if name in visiting:
            raise ValueError('Cyclic horizon preparation dependencies')
        task = tasks[name]
        request = task['request']
        stage = request['preparation']['stage']
        if stage not in ('signal', 'compile', 'audit') or request['route']['kind'] != 'preparation':
            raise ValueError('Horizon task requires a fixed preparation provider')
        if not isinstance(request['original_contract'], dict):
            raise ValueError('Horizon task requires a fixed preparation contract')
        parents = task.get('dependencies', ())
        if set(request['preparation'].get('dependency_inputs', {})) - set(parents):
            raise ValueError('Horizon dependency input has no declared producer')
        for dep in parents:
            validate(dep, order, (*visiting, name))
        order[name] = task

    def submit(name, task):
        if name in submitted:
            return
        request = deepcopy(task['request'])
        stage = request['preparation']['stage']
        dependencies = {dep: submitted[dep] for dep in task.get('dependencies', ())}
        if request['preparation'].get('dependency_inputs'):
            request['preparation']['dependency_inputs'] = {
                dependencies[dep]: paths for dep, paths in request['preparation']['dependency_inputs'].items()}
        job = runtime.executor.submit_preparation(request, budget=budgets.get(stage, 0),
            approved=runtime.approved, contract=request['original_contract'], dependencies=dependencies.values())
        submitted[name] = job

    reports = []
    for request in requests:
        rounds = request.get('extension_rounds', ())
        if not rounds:
            continue
        configuration = request.get('source_configuration_id')
        binding = bindings.get(configuration)
        report = dict(configuration_id=request['configuration_id'], source_configuration_id=configuration,
                      M=request['M'], status='HORIZON_PROVIDER_NOT_CONFIGURED', jobs={})
        reports.append(report)
        if binding is None or binding.get('source_M') != request.get('source_M'):
            continue
        incomplete = {}
        for m in rounds:
            entry = binding.get('rounds', {}).get(str(m))
            if not entry:
                incomplete[str(m)] = {'round': 'HORIZON_ROUND_PROVIDER_NOT_CONFIGURED'}
                continue
            if m == request['M']:
                report['terminal_physical_id'] = entry['physical_id']
            successes, failures = {}, {}
            for role, allowed in (('signal', ('signal',)), ('X', ('compile', 'audit')), ('Y', ('compile', 'audit'))):
                if exploratory and role != 'signal':
                    continue
                try:
                    if (m == request['M'] and role != 'signal' and configuration in pf_terminal_prices
                            and pf_terminal_prices[configuration].get('M', 13) == m):
                        leaf = pf_terminal_prices[configuration]
                        if leaf['physical_id'] != entry['physical_id']:
                            raise ValueError('PF model price and horizon provider bind different physical rounds')
                        failures[role] = 'HORIZON_PRICE_FROM_ADOPTED_PARENT_MODEL'
                        continue
                    name = entry.get(role)
                    if name is None:
                        failures[role] = 'HORIZON_ROLE_PROVIDER_NOT_CONFIGURED'
                        continue
                    preparation = tasks[name]['request']['preparation']
                    if (preparation['stage'] not in allowed or
                            preparation['horizon_round'] != {'m': m, 'physical_id': entry['physical_id']} or
                            (role != 'signal' and role not in preparation.get('price_axes', ()))):
                        raise ValueError('Horizon task does not bind the selected physical round and axis')
                    ordered = {}
                    validate(name, ordered)
                    if exploratory and any(task['request']['preparation']['stage'] != 'signal'
                                           for task in ordered.values()):
                        raise ValueError('Signal provider depends on detailed price work')
                    for dependency, task in ordered.items():
                        submit(dependency, task)
                    successes[role] = submitted[name]
                except (KeyError, TypeError, ValueError) as error:
                    failures[role] = str(error)
            if successes:
                report['jobs'][str(m)] = successes
            if failures:
                incomplete[str(m)] = failures
        if not incomplete:
            report['status'] = 'HORIZON_PREPARATION_REQUESTED'
        else:
            report.update(status='HORIZON_PREPARATION_PARTIAL' if report['jobs'] else
                          'HORIZON_PROVIDER_CONTRACT_HOLD', incomplete=incomplete)
    return reports


def save_horizon_preparation(path, reports, store):
    """Keep discoveries from both the early and final optimizer passes."""
    import json
    from .rpe_release_registry import write

    previous = json.loads(path.read_bytes()) if path.is_file() else []
    terminal_path = path.parent/'pf_auto'/'TERMINAL_PRICES.json'
    terminal_prices = json.loads(terminal_path.read_bytes()) if terminal_path.is_file() else {}
    pf_preparation_path = path.parent/'PF_PREPARATION_STATUS.json'
    pf_parents = (json.loads(pf_preparation_path.read_bytes()).get('records', {})
                  if pf_preparation_path.is_file() else {})
    rows = {(row['source_configuration_id'], row['M']): row for row in previous}
    rows.update(((row['source_configuration_id'], row['M']), row) for row in reports)
    for row in rows.values():
        parent = row['source_configuration_id']
        horizon = row['M']
        terminal = terminal_prices.get(parent)
        # Run-owned dynamic producers use the same stage marker and adopted
        # outcome as the rest of preparation. Do not relabel an owned signal
        # as an absent provider when a later optimizer pass refreshes this row.
        if isinstance(parent, str) and parent not in ('', '.', '..') and Path(parent).name == parent:
            folder = path.parent/'pf_auto'/'horizon'
            marker = folder/'signal-provider'/'horizon-inputs'/parent/'PF_SIGNALS.DISTRIBUTED.json'
            if marker.is_file():
                owned = json.loads(marker.read_bytes())
                physical = owned['request']['preparation']['horizon_round']
                if physical['m'] == horizon:
                    row['terminal_physical_id'] = physical['physical_id']
                    roles = row['jobs'].setdefault(str(horizon), {})
                    if roles.get('signal', owned['job_id']) != owned['job_id']:
                        raise ValueError('Conflicting horizon preparation owners')
                    roles['signal'] = owned['job_id']
                    row['status'] = 'HORIZON_PREPARATION_PARTIAL'
                    row.setdefault('incomplete', {}).setdefault(str(horizon), {}).update(
                        {axis: 'AWAITING_ADOPTED_PRICE_EVIDENCE' for axis in ('X','Y')})
            if horizon == 13:
                pf_detail = folder/parent/'PREPARATION.json'
                df_detail = path.parent/'completion'/'horizons'/parent/'STATUS.json'
                if df_detail.is_file():
                    row['preparation_detail'] = json.loads(df_detail.read_bytes())
                    row['status'] = row['preparation_detail']['status']
                    if job := row['preparation_detail'].get('job_id'):
                        roles = row['jobs'].setdefault(str(horizon), {})
                        if roles.get('signal', job) != job:
                            raise ValueError('Conflicting horizon preparation owners')
                        roles['signal'] = job
                elif pf_detail.is_file():
                    row['preparation_detail'] = json.loads(pf_detail.read_bytes())
                    if row['preparation_detail']['status'] == 'WAITING_FOR_PARENT_PRICES':
                        row['status'] = 'WAITING_FOR_PARENT_PRICES'
                        row.get('incomplete', {}).get(str(horizon), {}).pop('signal', None)
                elif (row.get('status') in ('HORIZON_PROVIDER_NOT_CONFIGURED', 'WAITING_FOR_PARENT_SIGNAL')
                        and parent in pf_parents
                        and pf_parents[parent]['status'] != 'READY_RETURNED_TO_SAME_OPTIMIZER'):
                    parent_row = pf_parents[parent]
                    row['status'] = 'WAITING_FOR_PARENT_SIGNAL'
                    reason = (parent_row.get('reason') or '').split(':{', 1)[0]
                    row['preparation_detail'] = dict(status=parent_row['status'], reason=reason)
                leaf = folder/parent/'LEAF.json'
                if not row.get('terminal_physical_id') and leaf.is_file():
                    row['terminal_physical_id'] = json.loads(leaf.read_bytes())['physical_id']
        if terminal:
            terminal_axes = terminal.get('verified_terminal_axes') or {}
            expected = row.get('terminal_physical_id')
            if (not expected and terminal.get('entry', {}).get('horizon_source_configuration_id') == parent
                    and terminal.get('entry', {}).get('horizon_parent')):
                expected = terminal_axes.get('physical_id')
                row['terminal_physical_id'] = expected
            if (terminal['status'] == 'READY' and terminal_axes.get('m') == horizon
                    and expected and terminal_axes.get('physical_id') == expected
                    and set(terminal_axes.get('axes', ())) == {'X', 'Y'}):
                row['terminal_prices'] = dict(status='READY', source=terminal['entry']['prices'])
                for axis in ('X', 'Y'):
                    row.get('incomplete', {}).get(str(horizon), {}).pop(axis, None)
                if not row.get('incomplete', {}).get(str(horizon)):
                    row.get('incomplete', {}).pop(str(horizon), None)
                if not row.get('incomplete'):
                    row['status'] = 'HORIZON_TERMINAL_PRICES_READY'
                    row.pop('preparation_detail', None)
            elif terminal['status'] == 'WAITING':
                row['terminal_prices'] = dict(status='WAITING', reason=terminal.get('reason'))
        progress = {}
        for round_number, roles in row['jobs'].items():
            progress[round_number] = {}
            for role, job_id in roles.items():
                job = store.row(job_id)
                if job is None:
                    progress[round_number][role] = {'state': 'NOT_RESERVED'}
                    continue
                status = job['detail'].get('outcome_status')
                if status is None and job['state'] == 'ACCEPTED':
                    outcome_path = path.parent/'jobs'/job['method']/job_id/'OUTCOME.json'
                    if outcome_path.is_file():
                        outcome = json.loads(outcome_path.read_bytes())
                        if outcome.get('request_sha256') == job['request_sha256']:
                            status = outcome.get('status')
                progress[round_number][role] = dict(
                    state=job['state'], host_id=job['host_id'], attempt_id=job['attempt_id'],
                    outcome_status=status, adopted=job['adopted_epoch'] is not None)
        row['job_progress'] = progress
    write(path, list(rows.values()))


def pack_preparation_graph(settings):
    """Losslessly share immutable repeated task inputs in a new graph layout."""
    from collections import Counter
    fields=('source','required_paths','runtime_requirements')
    counts=Counter();values={}
    for task in settings.get('tasks',()):
        prep=task['request']['preparation']
        for field in fields:
            if field in prep:
                sha=digest(prep[field]);counts[sha]+=1;values[sha]=prep[field]
    shared={sha:value for sha,value in values.items() if counts[sha]>1}
    result=deepcopy(settings)
    for task in result.get('tasks',()):
        prep=task['request']['preparation']
        for field in fields:
            if field in prep and (sha:=digest(prep[field])) in shared:
                prep[field]={'graph_shared_sha256':sha}
    return {'schema':'RPE_SHARED_PREPARATION_GRAPH_V1','shared':shared,'graph':result}


def load_preparation_graph(path):
    import json
    value=json.loads(Path(path).read_bytes())
    if value.get('schema')!='RPE_SHARED_PREPARATION_GRAPH_V1':return value
    shared=value['shared'];graph=value['graph']
    for sha,item in shared.items():
        if digest(item)!=sha:raise ValueError('Shared preparation graph input hash differs')
    for task in graph.get('tasks',()):
        prep=task['request']['preparation']
        for field in ('source','required_paths','runtime_requirements'):
            item=prep.get(field)
            if isinstance(item,dict) and set(item)=={'graph_shared_sha256'}:
                prep[field]=deepcopy(shared[item['graph_shared_sha256']])
    return graph
