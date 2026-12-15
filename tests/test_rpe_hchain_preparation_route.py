"""A fixed H-chain plan yields the ordinary preparation graph and leaf outputs."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]
import run_rpe_hchain_preparation as hchain
from trottertracks.rpe_preparation_queue import normalize_preparation_request


def test_frontier_diagnostics_join_only_sampled_signal_jobs():
    from run_rpe_hchain_round import log_q3_frontier_diagnostics

    records, looked_up = [], []

    def states(jobs):
        looked_up.extend(jobs)
        return {'signal-job': ('PREPARATION:signal', 'COMPLETED_PENDING_TRANSFER')}

    executor = SimpleNamespace(store=SimpleNamespace(preparation_states=states), state=SimpleNamespace())
    executor.for_method = lambda method: SimpleNamespace(log=lambda **record: records.append(record))
    readiness = SimpleNamespace(signals={'present'}, by_id={
        'blocked': (0, {'rounds': [{'id': 'present'}, {'id': 'missing'}]})})
    sample = [dict(configuration='blocked', condition='register:candidate_not_ready')]
    snapshot = dict(reason='INPUT_WAITING', M=0, grid_k=-12, inputs=sample)
    log_q3_frontier_diagnostics(executor, ('PR_DF',), {'PR_DF': snapshot}, None,
                                {'blocked': {'ready': False}}, readiness,
                                {'signals/missing.json': 'signal-job', 'signals/present.json': 'done'},
                                {}, plan={}, worker=None, pending=set())

    assert looked_up == ['signal-job']
    assert snapshot['inputs'] == sample
    assert records[0]['inputs'] == [dict(
        kind='signal', key='missing', configuration='blocked', condition='register:candidate_not_ready',
        job='signal-job', producer='NOT_PUBLISHED', state='COMPLETED_PENDING_TRANSFER')]


def test_frontier_diagnostic_clock_does_not_depend_on_signal_publication(monkeypatch):
    import run_rpe_hchain_round as round_controller

    calls = []
    delays = []

    class StopEvent:
        def wait(self, delay):
            delays.append(delay)
            return len(delays) == 2

        def set(self):
            calls.append('stop')

    monkeypatch.setattr(round_controller, 'Event', StopEvent)
    monkeypatch.setattr(round_controller, 'Thread', lambda *, target, **_: SimpleNamespace(start=target))
    monkeypatch.setattr(round_controller.time, 'monotonic', lambda: 100.)
    with round_controller.periodic_q3_frontier_diagnostics(SimpleNamespace(), True, lambda: calls.append('report')):
        assert calls == ['report']
    assert delays[0] == 300.
    assert calls == ['report', 'stop']


def test_fixed_batches_reuse_signal_price_and_audit_provider(tmp_path, monkeypatch):
    signal = dict(id="physical-signal", method="PR", R_outer=2)
    anchor = dict(id="physical-anchor", method="PR", R_outer=5, m=None)
    holdout = dict(id="physical-holdout", method="PR", R_outer=8, m=None)
    designs = {"model": dict(anchors=[anchor], holdout=holdout)}
    cases = [dict(rounds=[signal])]
    plan = dict(cases=cases, designs=list(designs.values()), scope=dict(price_paths=4),
                owner="owner", binding={"system": "H8"}, target=-1, compiler="fixed",
                price_cohort="retained-cohort")
    batches = [("signal", [[signal["id"], 0]]), ("audit", [[holdout["id"], 1]]),
               ("compile", [[anchor["id"], 0], [anchor["id"], 1]])]
    settings = dict(source=dict(commit="a"*40, files={}), assets=dict(controller_path="assets"),
                    budgets=dict(signal=1, audit=1, compile=1), approved=True)
    graph = hchain.preparation_graph(plan, "b"*64, batches, **settings)
    requests = [normalize_preparation_request(task["request"]) for task in graph["tasks"]]
    assert len({request["request_id"] for request in requests}) == len(batches)
    assert requests[1]["preparation"]["outputs"] == [
        "prices/physical-holdout-1.json", "prices/physical-holdout-1.events.json.xz"]
    calls = []
    state = SimpleNamespace(cases=cases, binding=plan["binding"], target=plan["target"], compiler=plan["compiler"])

    def price(cell, index, cohort):
        calls.append((cell, index, cohort))
        return {"rz": 10}

    provider = SimpleNamespace(startup=lambda *args: state, calibration_design=lambda *args: designs,
                              signal=lambda cell: {"candidate": cell["id"]}, price=price,
                              write=lambda path, data: path.write_text(str(data)),
                              write_price=lambda path, data: path.write_text(str(data)))
    progress = tmp_path/'HCHAIN_PRICE_PROGRESS.jsonl'
    monkeypatch.setenv('RPE_HCHAIN_PRICE_PROGRESS', str(progress))
    for stage, targets in batches:
        hchain.run(plan, stage, targets, tmp_path, tmp_path, provider)
    assert [json.loads(line)['stage'] for line in progress.read_text().splitlines()] == [
        'PROVIDER_STARTUP', 'PRICE_MEASUREMENT', 'PRICE_VALIDATION', 'PRICE_WRITE', 'PRICE_SAVED']
    assert calls == [(holdout, 1, "retained-cohort"), (anchor, 0, "retained-cohort"),
                     (anchor, 1, "retained-cohort")]
    assert (tmp_path / "signals/physical-signal.json").is_file()
    assert (tmp_path / "prices/physical-anchor-1.json").is_file()
    with pytest.raises(ValueError, match="more than one batch"):
        hchain.preparation_graph(plan, "b"*64, [*batches, batches[0]], **settings)
    with pytest.raises(ValueError, match="outside the specified plan and stage"):
        list(hchain.leaves(plan, "compile", [[holdout["id"], 1]]))
    assert len(calls) == 3


def test_publish_preparation_adopts_after_the_complete_price_pair(tmp_path):
    artifacts = {"prices/round-0.json": "receipt", "prices/round-0.events.json.xz": "events"}
    spec = dict(provider="HCHAIN_SCOPED", outputs=list(artifacts))
    calls = []
    executor = SimpleNamespace(
        store=SimpleNamespace(row=lambda job: {"request": {"preparation": spec}}),
        preparation_result=lambda *args, **kwargs: dict(status="PREPARATION_COMPLETE", artifacts=artifacts),
        artifact_cache=SimpleNamespace(materialize=lambda files, *args, **kwargs: calls.extend(files.values())),
        adopt_preparation=lambda job: calls.append(job))
    hchain.publish_preparation(executor, "job", tmp_path)
    assert calls == ["events", "receipt", "job"]
    calls.clear()
    spec["outputs"].append("extra-output")
    with pytest.raises(ValueError, match="output names differ"):
        hchain.publish_preparation(executor, "job", tmp_path)
    assert calls == []


@pytest.mark.parametrize('current_owner', [True, False])
def test_verified_signal_is_published_before_the_batch_ends(tmp_path, monkeypatch, current_owner):
    from trottertracks.rpe_preparation_artifacts import ArtifactCache

    run, spool = tmp_path/'run', tmp_path/'worker'
    attempt = spool/'prep-job'/'attempt'
    (attempt/'signals').mkdir(parents=True)
    cache = ArtifactCache(tmp_path/'cas')
    first, second = (dict(id=key, method='FULL') for key in ('slow', 'fast'))
    plan = dict(owner='fixed-owner', cases=[dict(rounds=[first, second])])
    path = tmp_path/'plan.json'
    path.write_text(json.dumps(plan))
    targets = [[cell['id'], 0] for cell in (first, second)]
    spec = dict(provider='HCHAIN_SCOPED', outputs=['signals/slow.json', 'signals/fast.json'],
                command=['--targets', json.dumps(targets)], inputs={'PLAN.json': cache.put_file(path)})
    owner = dict(job_id='prep-job', method='PREPARATION:signal', state='RUNNING', host_id='local',
                 attempt_id='attempt', request_sha256='request')
    (attempt/'ASSIGNMENT.json').write_text(json.dumps(owner))
    monkeypatch.setenv(hchain.SIGNAL_PROGRESS_ENV, str(attempt/hchain.SIGNAL_PROGRESS_FILE))
    saved = hchain.signal_progress(attempt, hchain.leaves(plan, 'signal', targets))
    value = dict(owner=plan['owner'], candidate=second, signal=dict(raw=dict(real=.2, imag=.3)))
    fast = attempt/'signals/fast.json'
    fast.write_text(json.dumps(value))
    saved(fast)
    # The slow result has not been published by the provider.
    (attempt/'signals/slow.json').write_text('{}')
    current = owner if current_owner else dict(owner, attempt_id='retry')
    executor = SimpleNamespace(distributed={'local_worker': {'work_dir': str(spool)}}, artifact_cache=cache,
                               _user_stop_requested=lambda: False,
                               store=SimpleNamespace(owned_rows=lambda: [owner], attempt_owner=lambda _: current))
    seen = {}
    assert hchain.publish_live_signals(executor, run, {'prep-job': {'preparation': spec}}, seen) == (
        ('signals/fast.json',) if current_owner else ())
    assert not (run/'signals/slow.json').exists()
    assert not (attempt/'OUTCOME.json').exists()
    if current_owner:
        assert json.loads((run/'signals/fast.json').read_bytes()) == value
        assert hchain.publish_live_signals(executor, run, {'prep-job': {'preparation': spec}}, seen) == ()
    else:
        assert not (run/'signals/fast.json').exists()


def test_retried_signal_keeps_published_input_and_archives_its_own_result(tmp_path):
    from math import nextafter
    from trottertracks.rpe_preparation_artifacts import ArtifactCache

    run = tmp_path/'run'
    cache = ArtifactCache(tmp_path/'cas')
    cell = dict(id='round', method='FULL')
    plan = dict(owner='fixed-owner', cases=[dict(rounds=[cell])])
    path = tmp_path/'input.json'

    def store(value):
        path.write_text(json.dumps(value))
        return cache.put_file(path)

    name = 'signals/round.json'
    spec = dict(provider='HCHAIN_SCOPED', stage='signal', outputs=[name],
                command=['--targets', '[["round",0]]'], inputs={'PLAN.json': store(plan)})
    earlier = dict(owner=plan['owner'], candidate=cell, signal=dict(raw=dict(real=.2, imag=.3)))
    archived = store(earlier)
    cache.materialize({name: archived}, run, immutable=True)
    retried = dict(earlier, signal=dict(raw=dict(real=nextafter(.2, 1.), imag=.3)))
    alternative = store(retried)
    response = dict(status='PREPARATION_COMPLETE', artifacts={name: alternative})
    adopted = []
    executor = SimpleNamespace(store=SimpleNamespace(row=lambda job: {'request': {'preparation': spec}}),
                               preparation_result=lambda *a, **k: response, adopt_preparation=adopted.append,
                               artifact_cache=cache)
    assert hchain.publish_preparation(executor, 'retried-job', run) is response
    assert adopted == ['retried-job']
    assert (run/name).read_bytes() == cache.read_verified_bytes(archived)
    assert json.loads(cache.read_verified_bytes(alternative)) == retried
    response['artifacts'][name] = store(dict(retried, owner='different-run'))
    with pytest.raises(ValueError, match='Changed immutable input artifact'):
        hchain.publish_preparation(executor, 'unrelated-job', run)
    assert adopted == ['retried-job']


def test_fully_published_signal_retry_reuses_bytes_without_startup(tmp_path, monkeypatch):
    run, attempt = tmp_path/'run', tmp_path/'attempt'
    cell = dict(id='round', method='FULL')
    plan = dict(owner='same-run', cases=[dict(rounds=[cell])])
    path = run/'signals/round.json'
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(dict(owner='same-run', candidate=cell,
                               signal=dict(raw=dict(real=.2, imag=.3))), indent=3)+'\n')
    monkeypatch.setenv(hchain.SIGNAL_REUSE_ENV, str(run))
    # This provider has no numerical startup or evaluator.
    hchain.run(plan, 'signal', [[cell['id'], 0]], tmp_path, attempt, SimpleNamespace())
    assert (attempt/'signals/round.json').read_bytes() == path.read_bytes()
    assert not (attempt/'signals/round.json').samefile(path)
    assert set(json.loads((attempt/hchain.SIGNAL_REUSE_FILE).read_bytes())) == {'signals/round.json'}


@pytest.mark.parametrize('system,stage', [('H4', 'signal'), ('H6', 'audit'), ('H8', 'compile')])
@pytest.mark.parametrize('retry_fails', [False, True])
def test_technical_recovery_queues_only_missing_targets_and_keeps_original(tmp_path, system, stage, retry_fails):
    from run_rpe_hchain_round import pruned_price_batch, rewatch_preparations
    from trottertracks.rpe_preparation_artifacts import ArtifactCache
    from trottertracks.rpe_q3_coordinator import digest

    cache = ArtifactCache(tmp_path/'cas')

    def save(value):
        path = tmp_path/'input.json'
        path.write_text(json.dumps(value))
        return cache.put_file(path)

    cells = [dict(id=name, method='FULL', R_outer=2) for name in ('a', 'b', 'c')]
    designs = [dict(anchors=[cell] if stage == 'compile' else [],
                    holdout=cell if stage == 'audit' else None) for cell in cells]
    plan = dict(cases=[dict(rounds=cells)], designs=designs,
                scope=dict(system=system, price_paths=1), owner='fixed', binding={'system':system})
    request = normalize_preparation_request(hchain.preparation_request(
        plan, save(plan), stage, [[cell['id'], 0] for cell in cells], source={'commit':'a'*40, 'files':{}}, assets={}))
    job = request['request_id']
    spec = request['preparation']
    mid = len(spec['outputs']) // len(cells)
    complete_outputs, missing_outputs = spec['outputs'][:mid], spec['outputs'][mid:]
    row = dict(job_id=job, method='PREPARATION:'+stage, state='ACCEPTED',
               attempt_id='first', host_id='local', completion_sha256='receipt',
               request=request, request_sha256=digest(request))
    original = tmp_path/'jobs'/row['method']/job
    original.mkdir(parents=True)
    receipt = dict(returncode=1, signal=None, automatic_retry=False)
    artifact = save(dict(owner=plan['owner'], signal=[1,2]))
    partial = dict.fromkeys(complete_outputs, artifact)
    if mid == 2:  # A price receipt alone is unusable without its event sidecar.
        partial[missing_outputs[0]] = artifact
    outcome = dict(status='PREPARATION_FAILED', request_id=job, request_sha256=row['request_sha256'],
                   source_manifest=spec['source'], stage=stage, artifacts=partial,
                   failure_summary='OSError: [Errno 28] No space left on device',
                   failure_diagnostic=dict(phase='PROVIDER_RETURN', provider='HCHAIN_SCOPED',
                       returncode=1, signal=None, scientific_body_started=True))

    def record(name, value):
        (original/name).write_text(json.dumps(value))

    record('LAUNCH.json', dict(host_id='local', attempt_id='first'))
    record('PROCESS_RETURN.json', receipt)
    record('PREPARATION_RECEIPT.json', dict(receipt, source=spec['source'], provider_session_drained=True))
    record('OUTCOME.json', outcome)
    reservations, results, adopted = {}, {job:outcome}, []
    rows = {job:row}

    def submit(request, *, budget, approved, contract, dependencies):
        assert (budget, approved, contract, dependencies) == (3, True, row['request']['original_contract'], [])
        request = normalize_preparation_request(request)
        job = request['request_id']
        reservations.setdefault(job, request)
        rows.setdefault(job, dict(request=request, state='QUEUED'))
        return job

    store = SimpleNamespace(row=rows.get, preparation_states=lambda jobs: {
        key:(row['method'], rows[key]['state']) for key in jobs})
    executor = SimpleNamespace(run_dir=tmp_path, store=store, artifact_cache=cache,
        state=SimpleNamespace(approved=True), _user_stop_requested=lambda:False,
        preparation_result=lambda job, **kwargs:results.get(job), submit_preparation=submit,
        adopt_preparation=adopted.append)
    output = tmp_path/'results'
    budgets = {stage:3}

    def skip(request):
        return pruned_price_batch(request, {'b', 'c'})

    if stage != 'signal':
        assert not skip(request)
        assert hchain.recover_failed_batch(executor, job, output, budgets, skip=skip)['status'] == 'PREPARATION_PRUNED'
        assert not reservations
    retry = hchain.recover_failed_batch(executor, job, output, budgets)
    replacement = retry['job_id']
    assert retry['status'] == 'TECHNICAL_RETRY_PENDING'
    assert all((output/name).is_file() for name in complete_outputs)
    assert not any((output/name).exists() for name in missing_outputs)
    saved = reservations[replacement]['preparation']
    assert saved['outputs'] == missing_outputs
    assert json.loads(saved['command'][saved['command'].index('--targets')+1]) == [['b', 0], ['c', 0]]
    assert saved['inputs'] == spec['inputs']
    assert saved['supersedes_preparation'] == dict(job_id=job, attempt_id='first', reason='TECHNICAL_ERRNO_28',
                                                  inherit_host_placement=True)
    results[replacement] = dict(status='UNKNOWN', job_id=replacement)
    rows[replacement]['state'] = 'UNKNOWN'
    resumed = hchain.recover_failed_batch(executor, job, output, budgets, skip=skip)
    assert (resumed['status'], resumed['job_id']) == ('TECHNICAL_RETRY_PENDING', replacement)
    withheld = {replacement:hchain.publish_preparation(executor, replacement, output)}
    assert not rewatch_preparations(store, withheld, set())
    assert len(reservations) == 1
    rows[replacement]['state'] = 'ACCEPTED'
    pending = set()
    assert rewatch_preparations(store, withheld, pending) and pending == {replacement}
    if retry_fails:
        replacement_dir = original.with_name(replacement)
        replacement_dir.mkdir()
        for name in ('LAUNCH.json', 'PROCESS_RETURN.json', 'PREPARATION_RECEIPT.json'):
            (replacement_dir/name).write_bytes((original/name).read_bytes())
        retry_request = reservations[replacement]
        retry_sha = digest(retry_request)
        rows[replacement] = dict(row, job_id=replacement, request=retry_request, request_sha256=retry_sha)
        failed_retry = dict(outcome, request_id=replacement, request_sha256=retry_sha,
                            artifacts=dict.fromkeys(missing_outputs[:mid], artifact))
        (replacement_dir/'OUTCOME.json').write_text(json.dumps(failed_retry))
        assert hchain.recover_failed_batch(executor, replacement, output, budgets) is None
        assert all((output/name).is_file() for name in missing_outputs[:mid])
        assert not any((output/name).exists() for name in missing_outputs[mid:])
        assert len(reservations) == 1 and not adopted
    else:
        results[replacement] = dict(status='PREPARATION_COMPLETE', artifacts=dict.fromkeys(missing_outputs, artifact))
        assert hchain.publish_preparation(executor, replacement, output)['status'] == 'PREPARATION_COMPLETE'
        assert all((output/name).is_file() for name in missing_outputs)
        assert adopted == [replacement]
    assert json.loads((original/'OUTCOME.json').read_text()) == outcome

    results.pop(replacement)
    reservations.clear()
    executor._user_stop_requested = lambda:True
    assert hchain.recover_failed_batch(executor, job, output, budgets) is None
    executor._user_stop_requested = lambda:False
    for explanation in ('ValueError: NUMERICAL_GATE', 'ValueError: Native STOP; preserve partial results, no retry'):
        record('OUTCOME.json', dict(outcome, failure_summary=explanation))
        assert hchain.recover_failed_batch(executor, job, output, budgets) is None
    record('OUTCOME.json', outcome)
    row['state'] = 'UNKNOWN'
    assert hchain.recover_failed_batch(executor, job, output, budgets) is None
    row['state'] = 'ACCEPTED'
    assert hchain.recover_failed_batch(executor, job, output, {stage:0}) is None
    record('PREPARATION_RECEIPT.json', dict(receipt, source=spec['source'], provider_session_drained=False))
    assert hchain.recover_failed_batch(executor, job, output, budgets) is None
    assert not reservations


def test_startup_mismatch_reports_exact_values_before_any_leaf(tmp_path, capsys):
    cell = dict(id='signal', method='FULL', R_outer=None)
    plan = dict(cases=[dict(rounds=[cell])], scope=dict(price_paths=1), owner='owner',
                binding={'system':'H8'}, target=-1, compiler='fixed',
                verified_saved_preparations={'1':'expected'})
    state = SimpleNamespace(binding=plan['binding'], target=-1, compiler='fixed',
                            preparation_sources={1:'different'})
    provider = SimpleNamespace(startup=lambda *_:state,
        signal=lambda *_:pytest.fail('must not start leaf'))
    with pytest.raises(hchain.StartupMismatch, match='verified_saved_preparations') as error:
        hchain.run(plan, 'signal', [['signal',0]], tmp_path, tmp_path, provider)
    assert error.value.expected == {'1':'expected'}
    assert error.value.observed == {'1':'different'}
    assert 'HCHAIN_STARTUP_MISMATCH' in capsys.readouterr().out
    assert not (tmp_path/'signals').exists()


def test_legacy_provider_dependency_checks_preserve_blas_probe():
    cell=dict(id='signal',method='FULL',R_outer=None)
    plan=dict(cases=[dict(rounds=[cell])],scope=dict(system='H8',price_paths=1),
              owner='fixture',binding={'system':'H8'})
    request=hchain.preparation_request(plan,'a'*64,'signal',[['signal',0]],
        source={'commit':'b'*40},assets={},openblas_coretype='HASWELL')
    runtime=request['preparation']['runtime_requirements']
    assert runtime['imports']==['matplotlib.pyplot','openfermionpyscf','numpy','scipy.linalg']
    assert runtime['packages']=={'numpy':'1.26.4','qiskit':'1.3.0'}


def test_cli_preserves_startup_failure_even_with_provider_package_shadowing(tmp_path):
    import hashlib,json,os,subprocess
    provider=tmp_path/'provider';provider.mkdir()
    (provider/'trottertracks').mkdir()
    (provider/'trottertracks/__init__.py').write_text('')
    (provider/'h6_scope_worker.py').write_text(
        'def startup(*args):\n    import trottertracks\n    raise ModuleNotFoundError("fixture original dependency missing")\n')
    plan=tmp_path/'PLAN.json'
    plan.write_text(json.dumps(dict(cases=[dict(rounds=[dict(id='leaf',method='FULL',R_outer=None)])],
                        scope=dict(price_paths=1),owner='fixture')))
    output=tmp_path/'out'
    env=dict(os.environ);env.pop('PYTHONPATH',None)
    result=subprocess.run([sys.executable,'-B',str(ROOT/'scripts/run_rpe_hchain_preparation.py'),
        '--provider',str(provider),'--assets',str(tmp_path),'--plan',str(plan),'--output',str(output),
        '--stage','signal','--targets','[["leaf",0]]'],env=env,capture_output=True,text=True)
    assert result.returncode!=0
    assert 'fixture original dependency missing' in result.stderr
    assert 'StartupMismatch: HCHAIN_STARTUP_MISMATCH: startup_exception' in result.stderr
    receipt=json.loads((output/'HCHAIN_STARTUP_FAILURE.json').read_text())
    assert receipt['plan_sha256']==hashlib.sha256(plan.read_bytes()).hexdigest()
    assert receipt['budget_disposition']=='CONSUMED_STARTUP' and not receipt['automatic_retry']
    assert not (output/'signals').exists()


def test_cli_passes_spectral_signal_callback_from_provider(tmp_path, monkeypatch):
    plan = tmp_path / 'PLAN.json'
    plan.write_text('{}')
    provider = SimpleNamespace(__file__=str(tmp_path / 'h6_scope_worker.py'))

    def prepare_tail_spectra():
        pytest.fail('The CLI must pass the callback to run')

    monkeypatch.setitem(sys.modules, 'h6_scope_worker', provider)
    monkeypatch.setitem(sys.modules, 'h8_scope_backend', SimpleNamespace(prepare_tail_spectra=prepare_tail_spectra))
    monkeypatch.setattr(sys, 'path', list(sys.path))
    monkeypatch.setattr(sys, 'argv', [
        'prepare', '--provider', str(tmp_path), '--assets', str(tmp_path), '--plan', str(plan),
        '--output', str(tmp_path / 'output'), '--stage', 'signal', '--targets', '[["leaf",0]]', '--spectral-signals',
    ])
    monkeypatch.setattr(hchain, 'os', SimpleNamespace(environ={}))
    monkeypatch.setattr(hchain, 'preparation_cpus', lambda: 1)
    callbacks = []
    monkeypatch.setattr(hchain, 'run', lambda *args, **kwargs: callbacks.append(kwargs['prepare_spectra']))

    hchain.main()

    assert callbacks == [prepare_tail_spectra]


@pytest.mark.parametrize('route', ['modern', 'legacy_h4', 'legacy_h4_fixed_adapter'])
def test_provider_import_retry_keeps_the_fixed_preparation_and_waits_for_a_replacement(tmp_path, monkeypatch, route):
    import subprocess
    from run_rpe_hchain_round import rewatch_preparation_imports
    from trottertracks.rpe_preparation_artifacts import ArtifactCache
    from trottertracks.rpe_preparation_queue import _LEGACY_H4_PRICE_RUNNER_SHA256
    from trottertracks.rpe_preparation_worker import hchain_startup_failure, select_preparation_profile
    from trottertracks.rpe_q3_coordinator import digest
    from trottertracks.rpe_q3_store import JobStore

    provider = tmp_path/'provider'
    provider.mkdir()
    (provider/'h6_scope_worker.py').write_text('import unavailable_hchain_fixture_dependency\n')
    legacy_h4 = route != 'modern'
    local_transport = route == 'legacy_h4_fixed_adapter'
    plan = dict(owner='fixture', binding={'system': 'H4' if legacy_h4 else 'H6'}, scope={'price_paths': 1},
                adaptive_price_calibration=True,
                designs=[dict(anchors=[dict(id='leaf', method='FULL', R_outer=None)], holdout=None)])
    plan_path = tmp_path/'plan.json'
    plan_path.write_text(json.dumps(plan))
    cache = ArtifactCache(tmp_path/'cas')
    source = dict(commit='a'*40, files={})
    request = hchain.preparation_request(plan, cache.put_file(plan_path), 'compile', [['leaf', 0]],
                                        source=source, assets={})
    runner = 'scripts/run_rpe_hchain_preparation.py'
    if legacy_h4:
        request['preparation']['command'][4] = '@SOURCE@/scripts/h2_df'
    if local_transport:
        request['preparation']['required_adapter_files'][runner] = _LEGACY_H4_PRICE_RUNNER_SHA256
    request = normalize_preparation_request(request)
    evaluator = 'src/trottertracks/rpe_hchain_adaptive_price.py'
    fixed_files = request['preparation']['required_adapter_files']
    old_commit = 'e'*40 if legacy_h4 else 'old'

    def profile(host, commit, *, evaluator_changed=False):
        files = dict(fixed_files)
        if commit != old_commit:
            files[runner] = '0'*64
        if evaluator_changed:
            files[evaluator] = '1'*64
        return dict(host_id=host, preparation_provider='HCHAIN_SCOPED', preparation_stage='compile',
                    preparation_adapter_manifest=dict(commit=commit, files=files),
                    preparation_adapter_root=str(tmp_path/'old-runtime'))

    job = request['request_id']
    method = 'PREPARATION:compile'
    queue = JobStore(tmp_path/'queue.sqlite3')
    monkeypatch.setattr(queue, 'eligible', lambda *_, request_sha256=None: True)
    host = 'local' if local_transport else 'original-host'
    recorded_profile = profile(host, old_commit)
    assert queue.reserve(method, job, request, 3, True,
                         eligibility={'execution_profiles': {host: recorded_profile}})
    launch, = queue.claim(host, 1)
    attempt = launch['attempt_id']
    folder = tmp_path/'jobs'/method/job
    folder.mkdir(parents=True)
    command = [sys.executable, '-I', '-B', str(ROOT/'scripts/run_rpe_hchain_preparation.py'),
               '--provider', str(provider), '--assets', str(tmp_path), '--plan', str(plan_path), '--output', str(folder),
               '--stage', 'compile', '--targets', '[["leaf",0]]']
    process = subprocess.run(command, capture_output=True, text=True)
    assert process.returncode == 1
    summary = process.stderr.strip().splitlines()[-1]
    assert summary.startswith('ModuleNotFoundError:')
    diagnostic = hchain_startup_failure(folder, request, summary)
    assert diagnostic['phase'] == 'HCHAIN_PROVIDER_IMPORT'
    assert diagnostic['scientific_body_started'] is False
    if legacy_h4:
        summary = "ModuleNotFoundError: No module named 'trottertracks.resource_applicability.h6_hash_reuse_v1'"
        diagnostic = dict(phase='PROVIDER_RETURN', returned_artifacts=0, scientific_body_started=True)
    outcome = dict(status='PREPARATION_FAILED', request_id=job, request_sha256=launch['request_sha256'],
                   source_manifest=source, stage='compile', artifacts={}, failure_summary=summary,
                   execution_profile_sha256=digest(recorded_profile),
                   failure_diagnostic=dict(diagnostic, provider='HCHAIN_SCOPED', returncode=1, signal=None))
    if not legacy_h4:
        outcome['failure_diagnostic']['adapter_commit'] = old_commit
    ended = dict(returncode=1, signal=None, automatic_retry=False)
    for name, document in {
        'LAUNCH': {'host_id': launch['host_id'], 'attempt_id': attempt},
        'OUTCOME': outcome, 'PROCESS_RETURN': ended,
        'PREPARATION_RECEIPT': dict(ended, source=source, provider_session_drained=True,
            command=[sys.executable, '-B', str(Path(recorded_profile['preparation_adapter_root'])/runner)]),
    }.items():
        (folder/(name+'.json')).write_text(json.dumps(document))
    queue.complete_hashed(launch['host_id'], job, attempt, launch['request_sha256'], 'received',
                          outcome_status='PREPARATION_FAILED', failure_phase=diagnostic['phase'])
    original = queue.row(job)
    pending, requests, audits, signals = set(), {}, set(), set()
    rewatch_preparation_imports(queue, 'fixture', pending, requests, audits, signals, legacy_h4_run=tmp_path)
    assert pending == {job} and audits == {('compile', 'leaf', 0)} and not signals

    issued = []

    def submit(request, *, budget, approved, contract, dependencies):
        request = normalize_preparation_request(request, dependencies=dependencies)
        issued.append(request)
        replacement = request['request_id']
        assert queue.reserve(method, replacement, request, budget, approved, contract)
        return replacement

    executor = SimpleNamespace(store=queue, run_dir=tmp_path, artifact_cache=cache,
        distributed={'preparation_profiles': {host: recorded_profile}},
        _independent_local_host=lambda name: local_transport and name == 'local',
        state=SimpleNamespace(approved=True), _user_stop_requested=lambda: False, submit_preparation=submit)
    budgets = {'compile': 3}
    output = tmp_path/'results'
    assert hchain.recover_failed_batch(executor, job, output, budgets)['status'] == 'PREPARATION_RETRY_WAITING_FOR_SOURCE'
    assert not issued
    executor.distributed['preparation_profiles']['replacement-host'] = profile(
        'replacement-host', 'changed-evaluator', evaluator_changed=True)
    assert hchain.recover_failed_batch(executor, job, output, budgets)['status'] == 'PREPARATION_RETRY_WAITING_FOR_SOURCE'
    assert not issued
    executor.distributed['preparation_profiles']['replacement-host'] = profile('replacement-host', 'corrected')
    if legacy_h4:
        from trottertracks.rpe_preparation_queue import ended_technical_preparation

        replacement_files = executor.distributed['preparation_profiles']['replacement-host'][
            'preparation_adapter_manifest']['files']
        replacement_files[runner] = fixed_files[runner]
        assert hchain.recover_failed_batch(executor, job, output, budgets)['status'] == 'PREPARATION_RETRY_WAITING_FOR_SOURCE'
        replacement_files[runner] = '0'*64
        progress = folder/'HCHAIN_PRICE_PROGRESS.jsonl'
        progress.write_text('{}\n')
        assert ended_technical_preparation(executor, job, allow_provider_import=True) is None
        progress.unlink()
        altered = dict(outcome, execution_profile_sha256='0'*64)
        (folder/'OUTCOME.json').write_text(json.dumps(altered))
        assert ended_technical_preparation(executor, job, allow_provider_import=True) is None
        (folder/'OUTCOME.json').write_text(json.dumps(outcome))
    if local_transport:
        executor.distributed['preparation_profiles'].pop('replacement-host')
        assert hchain.recover_failed_batch(executor, job, output, budgets)['status'] == 'PREPARATION_RETRY_WAITING_FOR_SOURCE'
        executor.distributed['worker_script'] = str(ROOT/'scripts/run_rpe_q3_worker.py')
    retry = hchain.recover_failed_batch(executor, job, output, budgets)
    assert retry['status'] == 'TECHNICAL_RETRY_PENDING'
    replacement, = issued
    assert replacement['original_contract'] == request['original_contract']
    for field in ('command', 'inputs', 'outputs', 'source'):
        assert replacement['preparation'][field] == request['preparation'][field]
    expected_runner = fixed_files[runner] if local_transport else '0'*64
    assert replacement['preparation']['required_adapter_files'] == dict(fixed_files, **{runner:expected_runner})
    assert replacement['preparation']['required_adapter_files'][evaluator] == fixed_files[evaluator]
    assert replacement['preparation']['supersedes_preparation']['attempt_id'] == attempt
    assert queue.row(job) == original
    if local_transport:
        assert select_preparation_profile(recorded_profile, replacement) == recorded_profile
    else:
        with pytest.raises(ValueError, match='selected replacement adapter'):
            select_preparation_profile(recorded_profile, replacement)
    assert hchain.recover_failed_batch(executor, job, output, budgets)['job_id'] == retry['job_id']
    assert len(issued) == 1


def test_fixed_h4_price_entry_preloads_archive_then_runs_the_pinned_script(tmp_path):
    import subprocess

    scripts = tmp_path/'scripts'
    provider = scripts/'h2_df'
    provider.mkdir(parents=True)
    (provider/'h4_scope_worker.py').write_text('def prepare_price_prefixes(): pass\n')
    (provider/'h2_scope_backend.py').write_text(
        'def use_archived_fingerprint():\n    import os\n    os.environ["FIXTURE_ARCHIVE_READY"] = "1"\n')
    (provider/'h2_df_circuits.py').write_text(
        'import os\nassert os.environ["FIXTURE_ARCHIVE_READY"] == "1"\n')
    entry = scripts/'run_rpe_hchain_preparation.py'
    entry.write_text(
        'from pathlib import Path\nimport os, sys\n'
        'from h2_df import h2_df_circuits\n'
        'assert sys.argv[0] == __file__ and os.environ["OMP_NUM_THREADS"] == "1"\n'
        'assert Path(h2_df_circuits.__file__).parent.parent == Path(__file__).parent\n'
        'print("fixed entry")\n')
    plan = tmp_path/'PLAN.json'
    plan.write_text(json.dumps({'provider_contract': {'worker_module': 'h4_scope_worker'}}))
    result = subprocess.run([sys.executable, '-B', str(ROOT/'scripts'/entry.name),
        '--fixed-price-entry', str(entry), '--provider', str(provider), '--stage', 'compile',
        '--plan', str(plan), '--output', str(tmp_path/'work')], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == 'fixed entry'


@pytest.mark.parametrize('has_leaf_validator', [True, False])
def test_fixed_signal_entry_keeps_raw_evidence_and_the_original_fork_pool(tmp_path, has_leaf_validator):
    import hashlib
    import math
    import subprocess

    scripts = tmp_path/'scripts'
    scripts.mkdir()
    entry = scripts/'run_rpe_hchain_preparation.py'
    source = """
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from types import SimpleNamespace
import json
import math
import sys

def exact(value):
    return all(-1 <= component <= 1 for component in value.values())

def validate(value, cell):
    if value['candidate'] != cell or not evaluation.valid_raw_mean(value['signal']['raw']):
        raise ValueError('RAW_OUTCOME_RANGE')

evaluation = SimpleNamespace(valid_raw_mean=exact, validate_prepared_signal=validate)
package_evaluation = SimpleNamespace(__package__='pinned', valid_raw_mean=exact)

def transport_module(name):
    assert name == 'rpe_q3_evaluation'
    return evaluation

def transport_package_module(name):
    return package_evaluation if name == 'rpe_q3_evaluation' else SimpleNamespace(__package__='pinned')

def run(cell):
    transport_package_module('fixed_signal_input')
    adjacent = math.nextafter(1., math.inf)
    raw = {'real': adjacent, 'imag': -adjacent}
    assert package_evaluation.valid_raw_mean(raw)
    pair = {'candidate': cell, 'signal': {'raw': raw}}
    check = transport_module('rpe_q3_evaluation').validate_prepared_signal
    check(pair, cell)
    try:
        check({'candidate': cell, 'signal': {'raw': {'real': math.nextafter(adjacent, math.inf), 'imag': 0}}}, cell)
    except ValueError as error:
        assert str(error) == 'RAW_OUTCOME_RANGE'
    else:
        raise AssertionError('two steps outside the endpoint were accepted')
    return pair

def signal_results(provider, cells):
    with ProcessPoolExecutor(max_workers=2, mp_context=get_context('fork')) as pools:
        yield from pools.map(run, cells)

def main():
    assert __file__ == sys.argv[0]
    cells = [{'system': system} for system in ('H2', 'H4', 'H6', 'H8')]
    print(json.dumps(list(signal_results(None, cells))))
"""
    entry.write_text(source + ('\nvalidate_signal_leaf = validate\n' if has_leaf_validator else ''))
    before = hashlib.sha256(entry.read_bytes()).hexdigest()
    process = subprocess.run([sys.executable, '-B', str(hchain.__file__), '--fixed-signal-entry',
                              str(entry), '--stage', 'signal'], capture_output=True, text=True)
    assert process.returncode == 0, process.stderr
    rows = json.loads(process.stdout)
    edge = math.nextafter(1., math.inf)
    assert [row['candidate']['system'] for row in rows] == ['H2', 'H4', 'H6', 'H8']
    assert all(row['signal']['raw'] == {'real': edge, 'imag': -edge} for row in rows)
    assert hashlib.sha256(entry.read_bytes()).hexdigest() == before



def test_fixed_signal_entry_emits_progress_from_the_pinned_writer(tmp_path, monkeypatch):
    from hashlib import sha256
    import subprocess

    entry = tmp_path/'run_rpe_hchain_preparation.py'
    entry.write_text("""
import json
from pathlib import Path
from sys import argv
from types import SimpleNamespace


def run(plan, stage, targets, assets, output, provider):
    path = output/'signals/fast.json'
    path.parent.mkdir(parents=True)
    provider.write(path, {'fixed_writer': True})
    assert (output/'HCHAIN_SIGNAL_PROGRESS.json').is_file()


def main():
    cell = dict(id='fast', method='FULL')
    writer = SimpleNamespace(write=lambda path, data: path.write_text(json.dumps(data)))
    run({'cases': [{'rounds': [cell]}]}, 'signal', [['fast', 0]], None, Path(argv[-1]), writer)
""")
    output = tmp_path/'attempt'
    monkeypatch.setenv(hchain.SIGNAL_PROGRESS_ENV, str(output/hchain.SIGNAL_PROGRESS_FILE))
    process = subprocess.run([sys.executable, '-B', str(hchain.__file__), '--fixed-signal-entry',
                              str(entry), '--stage', 'signal', str(output)], capture_output=True, text=True)
    assert process.returncode == 0, process.stderr
    signal = output/'signals/fast.json'
    assert json.loads((output/hchain.SIGNAL_PROGRESS_FILE).read_bytes()) == {
        'signals/fast.json': sha256(signal.read_bytes()).hexdigest(),
    }


def test_fixed_signal_retry_publishes_fast_round_before_slow_round(tmp_path, monkeypatch):
    import subprocess

    entry = tmp_path/'run_rpe_hchain_preparation.py'
    entry.write_text("""
from concurrent.futures import ProcessPoolExecutor
import json
from multiprocessing import get_context
from pathlib import Path
from sys import argv
from time import monotonic, sleep
from types import SimpleNamespace

_SIGNAL_EVALUATOR = None


def signal_results(provider, cells, cpus, *, evaluate=None):
    global _SIGNAL_EVALUATOR
    _SIGNAL_EVALUATOR = evaluate or provider.signal
    with ProcessPoolExecutor(max_workers=cpus, mp_context=get_context('fork')) as pool:
        yield from pool.map(_signal_leaf, cells)


def _signal_leaf(cell):
    return _SIGNAL_EVALUATOR(cell)


def run(plan, stage, targets, assets, output, provider):
    selected = [cell for key, _ in targets for cell in plan['cases'][0]['rounds'] if cell['id'] == key]
    for cell, result in zip(selected, signal_results(provider, selected, 2), strict=True):
        path = output/'signals'/(cell['id']+'.json')
        path.parent.mkdir(parents=True, exist_ok=True)
        provider.write(path, dict(result, owner=plan['owner']))


def main():
    output = Path(argv[-1])
    signals = [dict(id=key, method='FULL') for key in ('slow', 'fast', 'saved')]
    plan = dict(owner='same-run', cases=[dict(rounds=signals)])

    def evaluate(cell):
        if cell['id'] == 'saved':
            raise AssertionError('The published round must not be recalculated')
        if cell['id'] == 'slow':
            progress = output/'HCHAIN_SIGNAL_PROGRESS.json'
            deadline = monotonic()+5
            while not (progress.is_file() and 'signals/fast.json' in json.loads(progress.read_bytes())):
                if monotonic() > deadline:
                    raise AssertionError('Fast round was held behind slow round')
                sleep(.01)
        return dict(candidate=cell, signal=dict(raw=dict(real=.2, imag=0.)))

    def write(path, value):
        with path.open('x') as stream:
            json.dump(value, stream)

    provider = SimpleNamespace(signal=evaluate, write=write)
    run(plan, 'signal', [[cell['id'], 0] for cell in signals], None, output, provider)
""")
    output, run = tmp_path/'attempt', tmp_path/'run'
    published = run/'signals/saved.json'
    published.parent.mkdir(parents=True)
    saved = dict(owner='same-run', candidate=dict(id='saved', method='FULL'),
                 signal=dict(raw=dict(real=-.2, imag=0.)))
    published.write_text(json.dumps(saved, indent=3)+'\n')
    monkeypatch.setenv(hchain.SIGNAL_PROGRESS_ENV, str(output/hchain.SIGNAL_PROGRESS_FILE))
    monkeypatch.setenv(hchain.SIGNAL_REUSE_ENV, str(run))
    process = subprocess.run([sys.executable, '-B', str(hchain.__file__), '--fixed-signal-entry',
                              str(entry), '--stage', 'signal', str(output)], capture_output=True, text=True, timeout=10)
    assert process.returncode == 0, process.stderr
    assert (output/'signals/saved.json').read_bytes() == published.read_bytes()
    for key in ('slow', 'fast'):
        assert json.loads((output/f'signals/{key}.json').read_bytes())['candidate']['id'] == key
    assert set(json.loads((output/hchain.SIGNAL_REUSE_FILE).read_bytes())) == {'signals/saved.json'}


@pytest.mark.parametrize('stage', ['compile', 'audit'])
def test_archived_price_entry_uses_common_roundoff_policy(tmp_path, monkeypatch, stage):
    from contextlib import nullcontext
    from hashlib import sha256
    from types import ModuleType

    prices = hchain.transport_package_module('rpe_hchain_price_lowering')
    scripts = tmp_path/'scripts'
    provider = ModuleType('h4_scope_worker')
    provider_file = scripts/'h2_df'/'h4_scope_worker.py'
    provider_file.parent.mkdir(parents=True)
    provider_file.write_bytes(b'# synthetic archived H4 provider\n')
    provider.__file__ = str(provider_file)
    monkeypatch.setitem(sys.modules, provider.__name__, provider)
    archived_sha = sha256(provider_file.read_bytes()).hexdigest()
    monkeypatch.setattr(prices, 'ARCHIVED_H4_PRICE_PROVIDER_SHA256', archived_sha)
    import trottertracks.rpe_preparation_queue as queue

    monkeypatch.setattr(queue, 'ARCHIVED_H4_PRICE_PROVIDER_SHA256', archived_sha)
    request = dict(original_contract={'binding': {'system': 'H4'}}, preparation=dict(
        source={'files': {'scripts/h2_df/h4_scope_worker.py': archived_sha}},
        provider='HCHAIN_SCOPED', stage=stage, command=['python', '-B',
            '@TRANSPORT@/scripts/run_rpe_hchain_preparation.py', '--provider', '@SOURCE@/scripts/h2_df']))
    assert queue.needs_fixed_h4_price_bootstrap(request, {})
    assert queue.needs_fixed_h4_price_bootstrap(dict(request, original_contract={'binding': {'system': 'H8'}}), {})
    assert not queue.needs_fixed_h4_price_bootstrap(dict(request, preparation=dict(request['preparation'], stage='signal')), {})

    entry = scripts/'run_rpe_hchain_preparation.py'
    entry.write_text(
        'import h4_scope_worker as provider\n'
        'from pathlib import Path\n'
        'import json, sys\n'
        'cell = dict(prefix=7, method="PR")\n'
        'value = provider.price(cell, 2, "archive")\n'
        'assert provider.price(dict(cell, method="B0I"), 2, "archive") == {"original": "B0I"}\n'
        'Path(sys.argv[sys.argv.index("--output")+1]).write_text(json.dumps(value))\n')
    plan = tmp_path/'PLAN.json'
    plan.write_text(json.dumps({'provider_contract': {'worker_module': 'h4_scope_worker'}}))
    output = tmp_path/'price.json'
    args = [str(hchain.__file__), '--fixed-price-entry', str(entry), '--provider', str(provider_file.parent),
            '--stage', stage, '--plan', str(plan), '--output', str(output)]
    monkeypatch.setattr(sys, 'path', sys.path.copy())
    monkeypatch.setattr(sys, 'argv', args)
    circuits = object()
    monkeypatch.setattr(hchain, 'load_fixed_h4_price_dependencies', lambda *args: circuits)
    provider.controlled_zz = lambda selected: nullcontext() if selected is circuits else pytest.fail('wrong circuits')
    saved_lambda = float.fromhex('0x1.5d3f2ff8b67ffp-14')
    observed_lambda = float.fromhex('0x1.5d3f2ff8b6806p-14')
    tail = SimpleNamespace(lambda_r=observed_lambda)
    prep = SimpleNamespace(rte_preparation=SimpleNamespace(symbolic_tail=tail),
                           extracted_identity_coefficient=float.fromhex('0x1.0000000000001p-2'))
    provider.STATE = SimpleNamespace(ham=SimpleNamespace(constant=.125), preparations={7: prep},
                                     tails={'7': {'lambda_R': saved_lambda, 'scalar': .25}},
                                     prices={'7': 'pinned'})
    provider.prepare_price_prefixes = lambda state, prefixes: None
    provider.native_price = lambda state, cell, index, cohort, scalar: dict(scalar=scalar.hex(), index=index, cohort=cohort)

    def strict_price(cell, index, cohort):
        if cell['method'] == 'PR':
            raise ValueError('EXACT_BINARY64')
        return dict(original=cell['method'])

    provider.price = strict_price
    import run_rpe_hchain_phase2_worker as determination
    prep.preparation_hash = None
    monkeypatch.setattr(determination, 'request_inputs', lambda req: (
        None, [], [1], None, None, None, dict(configuration_id='c')))
    monkeypatch.setattr(determination, 'run', lambda *args, **kw: kw['on_validated'](provider.STATE))
    packet = dict(action=dict(kind='PRICE',stage='P4',id='mock',physical_id='p',allocation='a',
                               evaluator=determination.VERSION,configuration_id='c',N_X=[1],N_Y=[1]),
                  request=dict(route={}), case=dict(rounds=[dict(id='p',prefix=7,method='PR')]),
                  plan=dict(provider_contract=dict(worker_module='h4_scope_worker'),
                            owner='test',price_cohort='archive'),indices=[2])
    expected, = determination.execute(packet, provider_file.parent, tmp_path, tmp_path, tmp_path)['receipts']
    hchain.run_fixed_price_entry()
    assert expected == dict(json.loads(output.read_text()),owner='test')
    assert json.loads(output.read_text()) == dict(scalar=(.375).hex(), index=2, cohort='archive',
                                                 price_input_source='pinned')
    tail.lambda_r += 1e-15
    with pytest.raises(ValueError, match='RELATIVE_ROUNDOFF_1E-12_ABS_FLOOR_1E-16'):
        provider.price(dict(prefix=7, method='PR'), 2, 'archive')
    provider.price = strict_price
    monkeypatch.setattr(sys, 'argv', args)
    provider_file.write_bytes(b'# other provider version\n')
    with pytest.raises(ValueError, match='EXACT_BINARY64'):
        hchain.run_fixed_price_entry()


def test_h4_import_retry_recovers_missing_dependency_hashes_from_fixed_git(monkeypatch):
    from trottertracks import rpe_q3_coordinator as coordinator

    failed = 'a'*40
    dependencies = ['src/trottertracks/h6_df19_rpe_d2.py', 'src/trottertracks/h4_four_method_screen.py']
    adapter = hchain.transport_module('rpe_hchain_mapper')
    original = adapter.adapter_capability_files(ROOT, h4_raw=True)
    assert all(name in original for name in dependencies)
    before = {name: sha for name, sha in original.items() if name not in dependencies}
    spec = dict(provider='HCHAIN_SCOPED', stage='signal', source={'commit':'c'*40,'files':{}},
                required_adapter_files=before)
    row = dict(job_id='fixture', host_id='host')
    manifest = dict(commit='b'*40, files=dict(original))
    distributed = dict(preparation_profiles={'host':dict(host_id='host', preparation_provider='HCHAIN_SCOPED',
        preparation_stage='signal', preparation_adapter_manifest=manifest)})

    def fixed_hash(root, commit, name):
        assert root == ROOT and commit == failed and name in dependencies
        return original[name]

    monkeypatch.setattr(coordinator, 'fixed_git_blob_sha', fixed_hash)
    for name in dependencies:
        manifest['files'][name] = '0'*64
        assert hchain.replacement_adapter(distributed, row, spec, failed) is None
        manifest['files'][name] = original[name]
    assert hchain.replacement_adapter(distributed, row, spec, failed) == manifest
    assert spec['required_adapter_files'] == before

    def missing(*_):
        raise coordinator.FixedGitBlobMissing('Unverified old adapter dependency')

    monkeypatch.setattr(coordinator, 'fixed_git_blob_sha', missing)
    assert hchain.replacement_adapter(distributed, row, spec, failed) is None


def test_startup_hold_is_shared_by_batches_of_the_same_fixed_owner(tmp_path):
    from trottertracks.rpe_preparation_worker import hchain_startup_hold
    profile = dict(work_dir=str(tmp_path), host_id='local', interpreter='fixed-python')
    request = dict(preparation=dict(provider='HCHAIN_SCOPED',source={'commit':'fixed'}),
                   original_contract=dict(scope_owner='owner',binding={'system':'H8'},fixed_plan_sha256='plan-a'))
    fingerprint = dict(input_artifacts={'PLAN.json':'batch-a'},runtime_paths={},runtime={},tools={})
    first = hchain_startup_hold(profile,request,fingerprint)
    second = hchain_startup_hold(profile,request,dict(fingerprint,input_artifacts={'PLAN.json':'batch-b'}))
    assert first == second
    different=dict(request,original_contract=dict(request['original_contract'],fixed_plan_sha256='plan-b'))
    assert hchain_startup_hold(profile,different,fingerprint)!=first
    other = dict(request,original_contract=dict(scope_owner='other',binding={'system':'H8'}))
    assert hchain_startup_hold(profile,other,fingerprint) != first


def test_h8_archived_preparation_identity_checked_without_startup(tmp_path):
    from trottertracks.rpe_preparation_worker import verify_h8_saved_preparation_metadata
    import json
    path=tmp_path/'inputs'/'h8_preparation_export.json';path.parent.mkdir()
    path.write_text(json.dumps({'faithful:p2':{'preparation_hash':'expected'}}))
    spec={'h8_saved_preparation_hashes':{'2':'expected'}}
    facts={'hchain_assets':{'path':str(tmp_path),'files':{'inputs/h8_preparation_export.json':'fixture'}}}
    verify_h8_saved_preparation_metadata(spec,facts)
    with pytest.raises(ValueError,match='prefix 2'):
        verify_h8_saved_preparation_metadata({'h8_saved_preparation_hashes':{'2':'wrong'}},facts)
    with pytest.raises(ValueError,match='not declared'):
        verify_h8_saved_preparation_metadata(spec,{'hchain_assets':{'path':str(tmp_path)}})


def test_check_startup_only_does_not_start_leaf(tmp_path):
    cell=dict(id='signal',method='FULL',R_outer=None)
    plan=dict(cases=[dict(rounds=[cell])],scope=dict(price_paths=1),owner='owner',binding={'system':'H8'},target=-1,compiler='fixed')
    state=SimpleNamespace(binding=plan['binding'],target=-1,compiler='fixed',cases=plan['cases'])
    provider=SimpleNamespace(startup=lambda *_:state,signal=lambda *_:pytest.fail('leaf'))
    assert hchain.run(plan,'signal',[['signal',0]],tmp_path,tmp_path,provider,check_startup=True)['leaf_calls']==0


def test_hchain_fixed_kernel_changes_request_identity_without_changing_old_contract():
    cell=dict(id='fixture',method='FULL',R_outer=None)
    plan=dict(cases=[dict(rounds=[cell])],scope=dict(price_paths=1,system='H8'),
              owner='fixture',binding={'system':'H8'})
    kwargs=dict(source={'commit':'a'*40,'files':{}},assets={'controller_path':'fixture'})
    prior=normalize_preparation_request(hchain.preparation_request(plan,'b'*64,'signal',[['fixture',0]],**kwargs))
    fixed=normalize_preparation_request(hchain.preparation_request(plan,'b'*64,'signal',[['fixture',0]],
                                             openblas_coretype='HASWELL',**kwargs))
    assert 'openblas_coretype' not in prior['preparation']['runtime_requirements']
    assert fixed['preparation']['runtime_requirements']['openblas_coretype']=='HASWELL'
    assert fixed['request_id']!=prior['request_id']


def test_full_startup_checks_every_case_and_design_with_one_startup(tmp_path):
    cells=[dict(id='first',method='FULL',R_outer=None),dict(id='late',method='FULL',R_outer=None)]
    cases=[dict(id=cell['id']+'-case',rounds=[cell]) for cell in cells]
    design=dict(anchors=[cells[0]],holdout=cells[1])
    plan=dict(cases=cases,designs=[design],scope=dict(price_paths=1),binding={'fixture':1},
              owner='owner',target=1,compiler='fixed')
    calls=[]
    state=SimpleNamespace(cases=cases,binding=plan['binding'],target=1,compiler='fixed')
    provider=SimpleNamespace(startup=lambda *_:(calls.append('startup'),state)[1],
                            calibration_design=lambda *_:{'fixture':design},
                            signal=lambda *_:pytest.fail('leaf'),
                            price=lambda *_:pytest.fail('leaf'))
    result=hchain.run(plan,None,None,tmp_path,tmp_path,provider,check_startup=True,check_full_startup=True)
    assert result['schedules']=={'signal':2,'compile':1,'audit':1}
    assert result['leaf_calls']==0 and calls==['startup']
    changed=dict(plan,designs=[dict(anchors=[cells[1]],holdout=cells[0])])
    with pytest.raises(hchain.StartupMismatch,match='calibration_design'):
        hchain.run(changed,None,None,tmp_path,tmp_path,provider,check_startup=True,check_full_startup=True)


def test_provider_contract_versions_are_fixed_by_plan_not_system_name():
    from rpe_hchain_q3 import supported_binding
    cell=dict(id='fixture',method='FULL',R_outer=None)
    binding={'system':'synthetic','rank':3}
    contract=dict(system='synthetic',rank=3,packages={'qiskit':'fixture-Q','numpy':'fixture-N'})
    plan=dict(cases=[dict(rounds=[cell])],scope=dict(price_paths=1,system='synthetic'),owner='fixture',
              binding=binding,provider_contract=contract)
    kwargs=dict(source={'commit':'a'*40,'files':{}},assets={'controller_path':'fixture'})
    request=hchain.preparation_request(plan,'b'*64,'signal',[['fixture',0]],**kwargs)
    assert request['preparation']['runtime_requirements']['packages']==contract['packages']
    assert supported_binding(binding,contract) and not supported_binding(binding)
    assert supported_binding({'system':'H8','rank':28})
    with pytest.raises(ValueError,match='fixed binding'):
        hchain.preparation_request(dict(plan,provider_contract=dict(contract,rank=4)),
                                   'b'*64,'signal',[['fixture',0]],**kwargs)


def test_declared_prefix_startup_retains_exact_schedule_checks(tmp_path):
    cell=dict(id='signal',method='FULL',R_outer=None,prefix=7)
    plan=dict(cases=[dict(rounds=[cell])],scope=dict(price_paths=1),owner='owner',binding={'system':'FAKE'},target=-1,compiler='fixed',provider_contract={'startup_prefixes':True})
    state=SimpleNamespace(binding=plan['binding'],target=-1,compiler='fixed',cases=plan['cases'])
    def startup(*args,prefixes):
        assert prefixes==(7,);return state
    provider=SimpleNamespace(startup=startup,signal=lambda *_:pytest.fail('leaf'))
    assert hchain.run(plan,'signal',[['signal',0]],tmp_path,tmp_path,provider,check_startup=True)['leaf_calls']==0


def test_generic_saved_export_metadata(tmp_path):
    from trottertracks.rpe_preparation_worker import verify_saved_preparation_metadata
    import json
    p=tmp_path/'exports.json';p.write_text(json.dumps({'key:7':{'hash':'fixture'}}))
    spec={'saved_preparation_export':dict(path='exports.json',key_prefix='key:',hash_field='hash',hashes={'7':'fixture'})}
    verify_saved_preparation_metadata(spec,{'hchain_assets':{'path':str(tmp_path),'files':{'exports.json':'fixture'}}})


@pytest.mark.parametrize('system', ['H6', 'H8'])
def test_archive_openblas_core_is_fixed_in_startup_and_request(tmp_path, system):
    from hashlib import sha256
    from rpe_hchain_q3 import declared_provider_contract
    from trottertracks.rpe_hchain_scope import verify_startup_contract
    from trottertracks.rpe_preparation_worker import verify_saved_preparation_metadata

    path = tmp_path/'export.json'
    path.write_text(json.dumps({'p:7': {'hash': 'saved-fixture'}}))
    assets = dict(controller_path=str(tmp_path), files={'export.json': sha256(path.read_bytes()).hexdigest()})
    facts = {'hchain_assets': {'path': str(tmp_path), 'files': assets['files']}}
    cell = dict(id='signal', method='FULL', R_outer=None)
    location = dict(path='export.json', key_prefix='p:', hash_field='hash')
    archive = dict(location, openblas_coretype='HASWELL')
    contract = dict(system=system, rank=1, packages={'numpy':'1.26.4', 'qiskit':'1.3.0'},
                    saved_preparation_export=location)
    plan = dict(owner='fixture', binding={'system': system, 'rank': 1}, scope={'system': system, 'price_paths': 1},
                cases=[dict(rounds=[cell])], provider_contract=contract,
                saved_preparation_export=archive, verified_saved_preparations={'7': {'saved': 'saved-fixture'}})
    assert declared_provider_contract(plan['binding'], contract)['saved_preparation_export'] == location
    profiles = {'preparation_profiles': {'fixed': {'preparation_provider': 'HCHAIN_SCOPED',
                                                   'openblas_coretype': 'HASWELL'}}}
    source = {'commit': 'a'*40, 'files': {}}
    def request(core):
        return hchain.preparation_request(plan, 'b'*64, 'signal', [['signal',0]],
                                         source=source, assets=assets, openblas_coretype=core)['preparation']

    verify_startup_contract(dict(assets=assets, openblas_coretype='HASWELL'), plan, profiles)
    for core in (None, 'NEHALEM'):
        with pytest.raises(ValueError, match='OpenBLAS core differ'):
            verify_startup_contract(dict(assets=assets, openblas_coretype=core), plan, profiles)
        with pytest.raises(ValueError, match='OpenBLAS core differ'):
            request(core)
    spec = request('HASWELL')
    assert spec['runtime_requirements']['openblas_coretype'] == 'HASWELL'
    assert spec['runtime_requirements']['declared_openblas_coretype'] == 'HASWELL'
    verify_saved_preparation_metadata(spec, facts)
    with pytest.raises(ValueError, match='OpenBLAS core differs from the saved'):
        verify_saved_preparation_metadata(dict(spec, runtime_requirements={}), facts)
    with pytest.raises(ValueError, match='provider and saved preparation export OpenBLAS cores differ'):
        verify_startup_contract(dict(assets=assets, openblas_coretype='HASWELL'),
                                dict(plan, provider_contract=dict(contract, openblas_coretype='NEHALEM')), profiles)
    malformed = dict(archive, openblas_coretype='haswell')
    with pytest.raises(ValueError, match='Invalid OpenBLAS core'):
        verify_startup_contract(dict(assets=assets, openblas_coretype='HASWELL'),
                                dict(plan, saved_preparation_export=malformed), profiles)
    with pytest.raises(ValueError, match='Saved preparation export differs from the fixed provider'):
        verify_startup_contract(dict(assets=assets, openblas_coretype='HASWELL'),
                                dict(plan, saved_preparation_export=dict(archive, path='other.json')), profiles)


def test_legacy_export_uses_fixed_profile_core_before_request(tmp_path):
    from hashlib import sha256
    from trottertracks.rpe_hchain_preparation_validation import legacy_saved_preparation_export
    from trottertracks.rpe_hchain_scope import verify_startup_contract

    archive = legacy_saved_preparation_export()
    path = tmp_path/archive['path']
    path.parent.mkdir()
    path.write_text(json.dumps({'faithful:p7': {'preparation_hash': 'saved-fixture'}}))
    assets = dict(controller_path=str(tmp_path), files={archive['path']: sha256(path.read_bytes()).hexdigest()})
    profiles = {'preparation_profiles': {'fixed': {'preparation_provider': 'HCHAIN_SCOPED',
                                                   'openblas_coretype': 'HASWELL'}}}
    cell = dict(id='signal', method='FULL', R_outer=None)
    base = dict(owner='fixture', cases=[dict(rounds=[cell])],
                verified_saved_preparations={'7': {'saved': 'saved-fixture'}})
    legacy = dict(base, binding={'system':'H8'}, scope={'system':'H8', 'price_paths':1})
    explicit = dict(base, binding={'system':'H6'}, scope={'system':'H6', 'price_paths':1},
                    saved_preparation_export=archive)
    for plan in (legacy, explicit):
        with pytest.raises(ValueError, match='requires a declared OpenBLAS core'):
            verify_startup_contract({'assets': assets}, plan, profiles)
        verify_startup_contract(dict(assets=assets, openblas_coretype='HASWELL'), plan, profiles)
        args = dict(source={'commit': 'a'*40}, assets=assets)
        with pytest.raises(ValueError, match='requires a declared OpenBLAS core'):
            hchain.preparation_request(plan, 'b'*64, 'signal', [['signal',0]], **args)
        spec = hchain.preparation_request(plan, 'b'*64, 'signal', [['signal',0]],
                                          openblas_coretype='HASWELL', **args)['preparation']
        assert spec['runtime_requirements']['openblas_coretype'] == 'HASWELL'
        assert 'declared_openblas_coretype' not in spec['runtime_requirements']
        assert ('h8_saved_preparation_hashes' in spec) == (plan is legacy)


def test_h6_saved_preparation_checks_archive_and_reconstructed_identity(tmp_path):
    from hashlib import sha256
    from trottertracks.rpe_hchain_scope import verify_startup_contract
    from trottertracks.rpe_preparation_worker import verify_saved_preparation_metadata

    export = tmp_path/'exports.json'
    export.write_text(json.dumps({'p:7': {'hash': 'saved-fixture'}}))
    assets = {'controller_path': str(tmp_path), 'files': {'exports.json': sha256(export.read_bytes()).hexdigest()}}
    cell = dict(id='signal', method='FULL', R_outer=None, prefix=7)
    plan = dict(cases=[dict(rounds=[cell])], scope=dict(system='H6', price_paths=1), owner='owner',
                binding={'system': 'H6'}, target=-1, compiler='fixed',
                saved_preparation_export=dict(path='exports.json', key_prefix='p:', hash_field='hash'),
                verified_saved_preparations={'7': {'saved': 'saved-fixture', 'scoped': 'scoped-fixture'}})
    verify_startup_contract({'assets': assets}, plan, {})
    task = hchain.preparation_request(plan, 'b'*64, 'signal', [['signal',0]],
                                      source=dict(commit='a'*40, files={}), assets=assets)
    spec = task['preparation']
    assert spec['saved_preparation_export']['hashes'] == {'7': 'saved-fixture'}
    assert 'h8_saved_preparation_hashes' not in spec
    verify_saved_preparation_metadata(spec, {'hchain_assets': {'path': str(tmp_path), 'files': assets['files']}})
    preparation = SimpleNamespace(preparation_hash='scoped-fixture')
    state = SimpleNamespace(cases=plan['cases'], binding=plan['binding'], target=-1, compiler='fixed',
                            preparations={7: preparation})
    provider = SimpleNamespace(startup=lambda *_:state, signal=lambda *_:pytest.fail('unexpected leaf'))
    assert hchain.run(plan, 'signal', [['signal',0]], tmp_path, tmp_path, provider, check_startup=True)['leaf_calls']==0
    preparation.preparation_hash = 'changed'
    with pytest.raises(hchain.StartupMismatch, match='verified_saved_preparations'):
        hchain.run(plan, 'signal', [['signal',0]], tmp_path, tmp_path, provider, check_startup=True)


@pytest.mark.parametrize(('method', 'prefix'), [('FULL', 1), ('B0I', 0)])
def test_h4_fixed_pf_can_use_state_vector_propagation(method, prefix):
    import numpy as np
    from trottertracks import rpe_hchain_signal_primitives
    from trottertracks.rpe_hchain_signal import fixed_raw_propagation

    context = SimpleNamespace(state=np.array([1., 1j])/np.sqrt(2),
                              matrices=(np.array([[0., .1], [.1, 0.]]), np.diag([.08, -.05])),
                              half={}, constant=.06, tail_scalar=lambda _: .02)
    cell = dict(id='pf-fixture', method=method, prefix=prefix, formula='2nd',
                T=.3, q=3, R_outer=None, K=None)
    dense, _ = fixed_raw_propagation('dense', rpe_hchain_signal_primitives, context, cell, (1.,))
    sparse, _ = fixed_raw_propagation('state_vector', rpe_hchain_signal_primitives, context, cell, (1.,))
    assert sparse == pytest.approx(dense, abs=2e-13)


def test_h4_pr_state_vector_does_not_build_a_dense_head_for_diagnostics(monkeypatch):
    import numpy as np
    from scipy import linalg
    from trottertracks import pr_rpe_signal_provider

    engine = hchain.transport_module('rpe_hchain_signal')
    primitives = hchain.transport_module('rpe_hchain_signal_primitives')
    context = SimpleNamespace(state=np.array([1., 0.]), source={}, heads={}, constant=.06,
                              matrices=(np.array([[0., .1], [.1, 0.]]),))
    cell = dict(id='pr-fixture', method='PR', prefix=0, formula='2nd',
                T=.3, q=3, R_outer=2, K=2)
    tail = dict(scalar=.01, lambda_R=.2, matrix=np.diag([.1, -.1]))
    structure = dict(signed_weights=(1.,), allocation=(2,))

    dense = pr_rpe_signal_provider._exploratory_raw_mean(context, cell, structure, tail,
        propagation=lambda *args: engine.fixed_raw_propagation('dense', primitives, *args))
    assert 'signal_diagnostics' in dense
    context.heads.clear()
    monkeypatch.setattr(linalg, 'expm', lambda *_: pytest.fail('built a dense head'))
    sparse = pr_rpe_signal_provider._exploratory_raw_mean(context, cell, structure, tail,
        propagation=lambda *args: engine.fixed_raw_propagation('state_vector', primitives, *args))
    assert sparse['signal']['raw'] == pytest.approx(dense['signal']['raw'], abs=2e-13)
    assert 'signal_diagnostics' not in sparse
    assert sparse['signal_closure'] == {'status': 'UNMEASURED', 'residual': None}
    assert not context.heads


@pytest.mark.parametrize('mode', ['dense', 'state_vector', 'dense_spectral'])
def test_common_pr_backends_hold_an_invalid_taylor_normalizer(monkeypatch, mode):
    import numpy as np
    from trotterlib import rte

    engine = hchain.transport_module('rpe_hchain_signal')
    primitives = hchain.transport_module('rpe_hchain_signal_primitives')
    cell = dict(id='pr-fixture', method='PR', prefix=0, formula='2nd',
                T=.3, q=8, R_outer=512, K=2)
    state = SimpleNamespace(state=np.array([1., 0.]), matrices=(np.zeros((2, 2)),),
                            tail={0: np.diag([.1, -.1])}, lambdas={0: .2},
                            helpers=dict(core=SimpleNamespace(weights=lambda _: (1.,))))
    provider = SimpleNamespace(scalar=lambda _: 0., head_blocks=lambda *_: (np.eye(2), np.eye(2)))
    evaluate = engine.evaluate_batch(provider, state, [cell], primitives,
                                     'dense' if mode == 'dense_spectral' else mode,
                                     spectral=mode == 'dense_spectral')
    monkeypatch.setattr(rte, 'finite_rte_distribution',
                        lambda *_: SimpleNamespace(exact_finite_distribution=float('inf')))
    assert hchain.validate_signal_leaf(evaluate, 'H6', cell) is None


@pytest.mark.parametrize('imaginary', [0., .04])
def test_h6_spectral_tail_preserves_dense_head_and_low_count_fallback(tmp_path, monkeypatch, imaginary):
    import math
    import numpy as np
    from scipy.linalg import expm
    from trottertracks.rpe_hchain_signal import dense_spectral_signal
    from trotterlib.rte import finite_rte_distribution, finite_taylor_operator

    tail = np.array([[.15, .07+imaginary*1j], [.07-imaginary*1j, -.11]])
    state = SimpleNamespace(state=np.array([1., 1j])/np.sqrt(2), tail={1:tail}, lambdas={1:.27}, helpers={})
    stages = ((1.5, 8), (-.5, 2))
    cell = dict(id='accelerated', method='PR', prefix=1, q=3, R_outer=10, T=.2, K=2)
    small = dict(cell, id='small', R_outer=2)
    full = dict(cell, id='full', method='FULL', R_outer=None)
    fallbacks = []

    def head_blocks(prefix, interval):
        assert prefix == 1
        first = expm(-.5j*interval*np.array([[0.,.1],[.1,0.]]))
        second = expm(-.5j*interval*np.diag([.08,-.05]))
        return second@first, first@second

    def prepare_tail_spectra(context, cells):
        assert cells == [cell]
        assert np.array_equal(context.tails[1].toarray(), tail)
        real = not imaginary
        values, basis = np.linalg.eigh(tail.real if real else tail)
        context.tail_spectra = {1:SimpleNamespace(real=real, get=lambda:(values, basis))}

    def taylor_power(values, interval, degree, normalizer, count):
        polynomial = sum((-1j*interval*values)**n/math.factorial(n) for n in range(degree+1))
        return (polynomial/normalizer)**count

    provider = SimpleNamespace(signal=lambda c:fallbacks.append(c['id']), head_blocks=head_blocks, scalar=lambda c:.08)
    backend = SimpleNamespace(prepare_tail_spectra=prepare_tail_spectra,
        spectral_work=lambda c, _:c['q']*c['R_outer'], signal_stages=lambda *_:stages,
        SPECTRAL_MIN_REPETITIONS=4, SPECTRAL_COLD_MIN_TOTAL=10, taylor_power=taylor_power,
        real_action=lambda basis, vector:basis@vector.real+1j*(basis@vector.imag))
    evaluate = dense_spectral_signal(provider, state, [cell,small,full], backend)
    actual = evaluate(cell)
    dense = np.eye(2, dtype=complex)
    for weight, count in stages:
        time = cell['T']*weight/cell['q']
        scaled = state.lambdas[1]*(time/count)
        norm = finite_rte_distribution(scaled,cell['K']).exact_finite_distribution
        step = finite_taylor_operator(tail/state.lambdas[1],scaled,cell['K'])
        forward, reverse = head_blocks(1,time)
        dense = (reverse @ (np.linalg.matrix_power(step/norm,count) @ forward)) @ dense
    ref = np.vdot(state.state, np.linalg.matrix_power(dense,cell['q']) @ state.state)*np.exp(-1j*cell['T']*.08)
    assert complex(**actual['signal']['raw']) == pytest.approx(ref, abs=2e-13)
    assert actual['signal_kernel'] == 'hchain_spectral_taylor_tail_v1'
    evaluate(small)
    evaluate(full)
    assert fallbacks == ['small','full']
    monkeypatch.setitem(sys.modules, 'h8_scope_backend', backend)
    plan = dict(cases=[dict(rounds=[cell])], scope=dict(system='H6', price_paths=1),
                owner='fixture', binding={'system': 'H6'}, target=-1, compiler='fixture')
    state.cases, state.binding, state.target, state.compiler = plan['cases'], plan['binding'], -1, 'fixture'
    provider.startup = lambda *_:state
    provider.write = lambda path, value:path.write_text(json.dumps(value))
    hchain.run(plan, 'signal', [[cell['id'],0]], tmp_path, tmp_path, provider,
               prepare_spectra=backend.prepare_tail_spectra)
    saved = json.loads((tmp_path/'signals/accelerated.json').read_text())
    assert saved == dict(actual, owner=plan['owner'])


@pytest.mark.parametrize('weights,counts,q,symmetric', [
    ((1.,), (73,), 65, True),
    ((.6, -.2, .6), (62, 41, 62), 29, True),
    ((.6, -.2, .6), (62, 41, 63), 29, False),
])
def test_shared_signal_speeds_fixed_signed_stages_without_changing_the_mean(weights, counts, q, symmetric):
    import numpy as np
    from scipy.sparse import csr_matrix
    from trottertracks.rpe_hchain_signal import raw_signal_normalizer
    from trottertracks import rpe_hchain_signal_primitives as kernel

    class SpinPrimitive:
        def __init__(self, rotation, energies):
            self.side = 2
            self.flat = np.array([2, 0, 3, 1])
            self.signs = np.array([1, -1, -1, 1])
            self.vectors = rotation
            self.energies = energies[:, None] + energies[None, :]

        def __call__(self, vector, time):
            reordered = np.empty_like(vector)
            reordered[self.flat] = self.signs * vector
            grid = reordered.reshape(2, 2)
            u = self.vectors
            transformed = u @ ((u.T @ grid @ u) * np.exp(-1j * time * self.energies)) @ u.T
            return self.signs * transformed.ravel()[self.flat]

    initial = np.array([1., 1j, 1., -1j]) / 2
    tail = np.diag([.2, -.1, .02, .11]) + .03
    rotation = np.array([[.8, -.6], [.6, .8]])
    state = SimpleNamespace(state=initial, tails={1: csr_matrix(tail)}, lambdas={1: .7},
        actions=(SpinPrimitive(np.eye(2), np.array([.1, -.23])),
                 SpinPrimitive(rotation, np.array([.07, .16]))),
        tail_normalizer=raw_signal_normalizer,
        helpers={'core': SimpleNamespace(weights=lambda _: weights, allocation=lambda *_: counts)})
    cell = dict(id='test', method='PR', prefix=1, T=.73, q=q, K=2, formula='fixed', R_outer=sum(counts))
    reference = kernel.signal(state, cell, .03)
    assert kernel.spectral_candidate(state, cell)
    kernel.prepare_tail_spectra(state, [cell])
    resource = kernel.outer_power_resources(state, cell, 2)
    assert (resource is not None) is symmetric
    spectral = kernel.signal(state, cell, .03)
    assert spectral['signal']['raw'] == pytest.approx(reference['signal']['raw'], abs=1e-11)
    if symmetric:
        powered = kernel.signal(state, cell, .03, outer_threads=2)
        assert powered['signal_kernel'] == 'hchain_spin_outer_power_v1'
        assert powered['signal']['raw'] == pytest.approx(spectral['signal']['raw'], abs=1e-12)


def test_mixed_signal_dispatch_preserves_cpu_memory_and_output_order(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event, Lock

    ordinary_started, powered_started = Event(), Event()
    lock = Lock()
    active = {}
    cells = [dict(id=i, q=20+i, R_outer=2) for i in range(5)]

    def evaluate(cell, *, outer_threads=1):
        key = cell['id']
        with lock:
            active[key] = outer_threads
            assert sum(active.values()) <= 6
            assert sum(width > 1 for width in active.values()) <= 1
        if key == 0:
            ordinary_started.set()
            assert powered_started.wait(5)
        if outer_threads > 1:
            assert ordinary_started.wait(5)
            powered_started.set()
        with lock:
            del active[key]
        return key

    monkeypatch.setattr(hchain, '_SIGNAL_EVALUATOR', evaluate)
    with ThreadPoolExecutor(max_workers=5) as pool:
        results = list(hchain.mixed_signal_results(pool, cells, 6, {1: (2, 70, 2), 3: (2, 70, 3)}, lambda: 100))
    assert results == list(range(5))

    monkeypatch.setattr(hchain, '_SIGNAL_EVALUATOR', lambda cell:cell['id'])
    with ThreadPoolExecutor(max_workers=5) as pool:
        assert list(hchain.mixed_signal_results(pool, cells, 6, {1: (2, 70, 2)}, lambda: 0)) == list(range(5))


@pytest.mark.parametrize('cpus,free,expected_width', [(4, 70, 4), (2, 70, 2), (4, 69, 1), (1, 100, 1)])
def test_single_signal_uses_outer_power_only_with_cpu_and_memory_headroom(cpus, free, expected_width):
    def evaluate(cell, *, outer_threads=1):
        return cell['id'], outer_threads

    evaluate.outer_resources = lambda cell, limit: (2, 70, 1)
    assert list(hchain.signal_results(SimpleNamespace(), [{'id':'one'}], cpus,
                                    evaluate=evaluate, memory_headroom=lambda:free)) == [('one', expected_width)]


@pytest.mark.parametrize('system', ['first-fixture', 'second-fixture'])
@pytest.mark.parametrize('native_actions,mode,expected', [
    (False, 'auto', 'hchain_dense_v1'), (False, 'dense', 'hchain_dense_v1'),
    (False, 'state_vector', 'hchain_state_vector_v1'), (True, 'auto', 'hchain_state_vector_v1'),
])
def test_signal_backend_uses_available_representation_not_molecule(tmp_path, system, native_actions, mode, expected):
    import numpy as np
    from scipy.linalg import expm

    matrix = np.array([[.17, .04+.08j], [.04-.08j, -.11]])
    initial = np.array([1., 1j])/np.sqrt(2)
    cell = dict(id='signal', method='FULL', formula='2nd', prefix=0, q=3, T=.2, K=None, R_outer=None)
    cases = [dict(rounds=[cell])]
    plan = dict(cases=cases, scope=dict(system=system, price_paths=1), owner='fixture',
                binding={'system': system}, target=-1, compiler='fixture',
                signal_backend=dict(mode=mode, spectral_tail=False))
    state = SimpleNamespace(cases=cases, binding=plan['binding'], target=-1, compiler='fixture',
                            state=initial, helpers={'core': SimpleNamespace(weights=lambda _: (1.,))}, lambdas={})
    if native_actions:
        state.actions = (lambda vector, dt: expm(-1j*dt*matrix) @ vector,)
        state.tails = {}
    else:
        state.matrices, state.tail = [matrix], {}

    def raw(target, vector):
        value = np.vdot(initial, vector)
        return dict(candidate=target, signal={'raw': {'real': value.real, 'imag': value.imag}})

    def apply(context, target, phase):
        assert phase == 0
        vector = context.state
        for _ in range(target['q']):
            vector = context.actions[0](vector, target['T']/target['q'])
        return raw(target, vector)

    reference = expm(-1j*cell['T']*matrix) @ initial
    def head(_, dt):
        step = expm(-.5j*dt*matrix)
        return step, step

    provider = SimpleNamespace(startup=lambda *_:state, scalar=lambda _:0, head_blocks=head,
                               write=lambda path, value:path.write_text(json.dumps(value)))
    hchain.run(plan, 'signal', [['signal',0]], tmp_path, tmp_path, provider,
               signal_primitives=SimpleNamespace(signal=apply))
    receipt = json.loads((tmp_path/'signals/signal.json').read_text())
    assert receipt['signal_kernel'] == expected
    assert complex(**receipt['signal']['raw']) == pytest.approx(np.vdot(initial, reference), abs=2e-13)


def test_common_signal_request_binds_numeric_adapter_and_fixed_primitives():
    from trottertracks.rpe_hchain_signal import (EARLY_SIGNAL_STARTUP, EARLY_SIGNAL_STARTUP_FILE,
                                                 FIXED_H68_SIGNAL_SOURCE, SIGNAL_ENGINE_FILE,
                                                 SIGNAL_SNAPSHOT_FILES)

    cell = dict(id='signal', method='FULL', prefix=0, R_outer=None)
    plan = dict(cases=[dict(rounds=[cell])], scope=dict(system='H6', price_paths=1),
                binding={'system':'H6'}, owner='fixture', signal_backend=dict(mode='auto', spectral_tail=True))
    source = dict(commit='a'*40, files={'scripts/h6_fixed_run/h8_scope_backend.py':'b'*64})
    spec = hchain.preparation_request(plan, 'c'*64, 'signal', [['signal',0]], source=source,
                                      assets={}, spectral_signals=True)['preparation']
    assert SIGNAL_ENGINE_FILE in spec['required_adapter_files']
    assert '--spectral-signals' not in spec['command']
    with pytest.raises(ValueError, match='SOURCE does not include'):
        hchain.preparation_request(plan, 'c'*64, 'signal', [['signal',0]], source=dict(source, files={}), assets={})

    dense_plan = dict(plan, signal_backend=dict(mode='auto', spectral_tail=False, dense_only=True))
    dense_source = dict(source, files={})
    spec = hchain.preparation_request(dense_plan, 'c'*64, 'signal', [['signal',0]],
                                      source=dense_source, assets={})['preparation']
    assert SIGNAL_ENGINE_FILE in spec['required_adapter_files']
    assert 'scipy.sparse.linalg' not in spec['runtime_requirements'].get('imports', [])
    dense_plan['signal_backend']['mode'] = 'state_vector'
    with pytest.raises(ValueError, match='dense non-spectral'):
        hchain.preparation_request(dense_plan, 'c'*64, 'signal', [['signal',0]], source=dense_source, assets={})

    plan['signal_backend']['startup'] = dict(rule=EARLY_SIGNAL_STARTUP, dense_working_bytes=1000)
    with pytest.raises(ValueError, match='supported fixed input provider'):
        hchain.preparation_request(plan, 'c'*64, 'signal', [['signal',0]], source=source, assets={})
    source = dict(source, commit=FIXED_H68_SIGNAL_SOURCE)
    with pytest.raises(ValueError, match='requires the declared fixed snapshot'):
        hchain.preparation_request(plan, 'c'*64, 'signal', [['signal',0]], source=source, assets={})
    spec = hchain.preparation_request(plan, 'c'*64, 'signal', [['signal',0]], source=source,
                                      assets=dict(files={SIGNAL_SNAPSHOT_FILES['H6']: 'd'*64}))['preparation']
    assert EARLY_SIGNAL_STARTUP_FILE in spec['required_adapter_files']


def test_early_signal_choice_depends_on_shape_and_fixed_memory():
    import numpy as np
    from trottertracks.rpe_hchain_signal_startup import choose_mode

    policy = dict(mode='auto', startup=dict(dense_working_bytes=2**31))
    one = np.eye(12) + np.ones((12, 12))
    fragments = [one] * 19
    for label in ('H6', 'H8'):
        scope = dict(system=label, M=12, methods={'PR_DF': {'prefixes': list(range(19))}})
        assert choose_mode(policy, scope, 400, one, fragments) == 'dense'
        assert choose_mode(policy, scope, 4900, one, fragments) == 'state_vector'
        assert choose_mode(policy, dict(scope, M=0), 400, one, fragments) == 'state_vector'
        constrained = dict(policy, startup=dict(dense_working_bytes=90_000_000))
        assert choose_mode(constrained, scope, 400, one, fragments) == 'state_vector'
        all_prefixes = dict(scope, methods={'PR_DF': {'prefixes': 'all'}})
        assert choose_mode(constrained, all_prefixes, 400, one, fragments) == 'state_vector'


@pytest.mark.parametrize(('system', 'mode'), [('H6', 'auto'), ('H8', 'auto'), ('H6', 'dense')])
def test_early_signal_uses_selected_startup_and_writes_normal_receipt(tmp_path, monkeypatch, system, mode):
    import numpy as np
    from scipy.linalg import expm
    from trottertracks.rpe_hchain_signal import EARLY_SIGNAL_STARTUP, SIGNAL_SNAPSHOT_FILES, sparse_action

    matrix = np.array([[.17, .04+.08j], [.04-.08j, -.11]])
    initial = np.array([1., 1j])/np.sqrt(2)
    snapshot = tmp_path/SIGNAL_SNAPSHOT_FILES[system]
    snapshot.parent.mkdir(parents=True)
    np.savez(snapshot, sector_state_vector=initial, one_body=matrix, g_matrices=[])
    cell = dict(id='fixture', method='FULL', prefix=0, formula='2nd', q=3, T=.2, K=None, R_outer=None)
    scope = dict(system=system, price_paths=1, M=5, methods={})
    policy = dict(mode=mode, spectral_tail=False,
                  startup=dict(rule=EARLY_SIGNAL_STARTUP, dense_working_bytes=1))
    plan = dict(cases=[dict(rounds=[cell])], scope=scope, owner='fixture', binding={'system': system},
                target=-1, compiler='fixture', signal_backend=policy)
    state = SimpleNamespace(cases=plan['cases'], binding=plan['binding'], target=-1, compiler='fixture',
                            state=initial, actions=(sparse_action(matrix),), helpers={}, lambdas={}, tails={})
    if mode == 'dense':
        state.matrices, state.tail = [matrix], {}
        state.helpers['core'] = SimpleNamespace(weights=lambda _: (1.,))
    calls = []

    def sparse(*args):
        calls.append('sparse')
        return state

    def native(*args):
        assert system == 'H8' or mode == 'dense', 'Sparse H6 must skip native dense startup'
        calls.append('native')
        return state

    def head(_, dt):
        step = expm(-.5j * dt * matrix)
        return step, step

    def evaluate(context, target, phase):
        vector = context.state
        for _ in range(target['q']):
            vector = context.actions[0](vector, target['T']/target['q'])
        value = np.vdot(initial, vector)
        return dict(candidate=target, signal={'raw': dict(real=value.real, imag=value.imag)})

    monkeypatch.setattr(hchain.transport_module('rpe_hchain_signal_startup'), 'h6_sparse_startup', sparse)
    provider = SimpleNamespace(startup=native, head_blocks=head, scalar=lambda _: 0,
                               write=lambda path, value: path.write_text(json.dumps(value)))
    hchain.run(plan, 'signal', [['fixture', 0]], tmp_path, tmp_path, provider,
               signal_primitives=SimpleNamespace(signal=evaluate))
    receipt = json.loads((tmp_path/'signals/fixture.json').read_bytes())
    assert calls == ['sparse' if system == 'H6' and mode == 'auto' else 'native']
    assert receipt['signal_kernel'] == ('hchain_dense_v1' if mode == 'dense' else 'hchain_state_vector_v1')
    assert complex(**receipt['signal']['raw']) == pytest.approx(
        np.vdot(initial, expm(-1j*cell['T']*matrix) @ initial), abs=2e-13)


def test_early_sparse_df_blocks_keep_occupation_order_and_square():
    import numpy as np
    from trottertracks.rpe_hchain_signal_startup import sparse_blocks

    matrix = np.array([[.3, .2+.1j], [.2-.1j, -.2]])
    one, fragment = sparse_blocks(matrix, [matrix], [.5], [1, 2])
    # Occupation integers are in the reverse order of the orbital indices.
    expected = matrix[::-1, ::-1]
    np.testing.assert_allclose(one.toarray(), expected)
    np.testing.assert_allclose(fragment.toarray(), .5 * (expected @ expected))


@pytest.mark.parametrize('manage_phase_cache', [True, None])
def test_shared_vector_signal_keeps_native_phase_cache_bounded_across_full_batch(manage_phase_cache):
    import cmath

    from trottertracks.rpe_hchain_signal import NATIVE_PHASE_CACHE_KEYS, state_vector_signal

    class CachedAction:
        def __init__(self):
            self.phases = {}

        def __call__(self, value, time):
            if time not in self.phases:
                assert len(self.phases) < NATIVE_PHASE_CACHE_KEYS
                self.phases[time] = cmath.exp(1j * time)
            return value * self.phases[time]

    action = CachedAction()
    weights = (1, -1, 2, -2, 3, -3)
    cells = [dict(id=str(n), method='FULL', prefix=0, T=float(100*n), q=1, R_outer=None)
             for n in range(1, 17)]

    def stages(context, cell):
        return tuple((weight, None) for weight in weights)

    def signal(context, cell, scalar):
        value = 1+0j
        for weight, _ in stages(context, cell):
            time = cell['T'] * weight / cell['q'] / 2
            value = context.actions[0](value, time)
        return {'raw': value}

    state = SimpleNamespace(actions=(action,), tails={}, state=None, helpers={}, lambdas={})
    backend = SimpleNamespace(signal=signal, signal_stages=stages)
    provider = SimpleNamespace(scalar=lambda _: 0)
    evaluate = state_vector_signal(provider, state, cells, backend, spectral=False,
                                   manage_phase_cache=manage_phase_cache)
    for cell in cells:
        assert evaluate(cell)['raw'] == pytest.approx(1+0j)
        assert len(action.phases) <= NATIVE_PHASE_CACHE_KEYS


@pytest.mark.parametrize('system', ['H2', 'H4', 'H6', 'H8'])
def test_live_signal_startup_keeps_attempt_mode_and_accounts_for_group_and_workers(tmp_path, system):
    import numpy as np

    from trottertracks.rpe_hchain_signal import LIVE_SIGNAL_STARTUP
    from trottertracks.rpe_hchain_signal_startup import SIGNAL_MODE_FILE, live_snapshot_mode

    snapshot = tmp_path/'snapshot.npz'
    np.savez(snapshot, sector_state_vector=np.ones(32), one_body=np.ones((6, 6)),
             g_matrices=np.ones((2, 6, 6)))
    policy = dict(mode='auto', startup=dict(rule=LIVE_SIGNAL_STARTUP))
    scope = dict(system=system, M=12, methods={})
    cells = [dict(method='FULL', prefix=1), dict(method='B0I', prefix=1)]
    fixed_raw = system == 'H4'
    mode_record = tmp_path/SIGNAL_MODE_FILE
    resources = dict(machine_mem_available_bytes=100_000_000, remaining_group_memory_bytes=0)
    assert live_snapshot_mode(snapshot, scope, policy, cells, 2, lambda: resources,
                              fixed_raw=fixed_raw, record=mode_record, identity='attempt-a') == (32, 'state_vector')
    assert json.loads(mode_record.read_bytes())['available_bytes'] == 0
    resources['remaining_group_memory_bytes'] = 100_000_000
    assert live_snapshot_mode(snapshot, scope, policy, cells, 2, lambda: resources,
                              fixed_raw=fixed_raw, record=mode_record, identity='attempt-a') == (32, 'state_vector')
    with pytest.raises(ValueError, match='different preparation inputs'):
        live_snapshot_mode(snapshot, scope, policy, cells, 2, lambda: resources,
                           fixed_raw=fixed_raw, record=mode_record, identity='attempt-b')

    from trottertracks.rpe_hchain_signal_startup import dense_memory_estimate

    resources['remaining_group_memory_bytes'] = dense_memory_estimate(
        scope, 32, 2, workers=1, cells=cells, fixed_raw=fixed_raw)
    assert live_snapshot_mode(snapshot, scope, policy, cells, 2, lambda: resources,
                              fixed_raw=fixed_raw) == (32, 'state_vector')
    assert live_snapshot_mode(snapshot, scope, policy, cells, 1, lambda: resources,
                              fixed_raw=fixed_raw) == (32, 'dense')


def test_startup_failure_is_consumed_not_prelaunch(tmp_path):
    from trottertracks.rpe_preparation_worker import hchain_startup_failure, put
    request = {'preparation': {'provider':'HCHAIN_SCOPED','stage':'signal','inputs':{'PLAN.json':'fixed'}}}
    marker = tmp_path/'HCHAIN_STARTUP_FAILURE.json'
    record = dict(schema='HCHAIN_STARTUP_FAILURE_V1', plan_sha256='fixed', stage='signal',
                  field='binding', numerical_startup=True, leaf_started=False,
                  automatic_retry=False, budget_disposition='CONSUMED_STARTUP')
    put(marker, record)
    result = hchain_startup_failure(tmp_path, request, 'unrelated tail')
    assert result['budget_disposition']=='CONSUMED_STARTUP' and result['automatic_retry'] is False
    put(marker, dict(record, plan_sha256='other'))
    assert hchain_startup_failure(tmp_path, request, 'unrelated tail') is None
    marker.unlink()
    assert hchain_startup_failure(tmp_path, request, 'StartupMismatch: HCHAIN_STARTUP_MISMATCH: binding') == result


def test_legacy_startup_hold_groups_batch_packets(tmp_path):
    from trottertracks.rpe_preparation_worker import hchain_startup_hold
    profile=dict(work_dir=str(tmp_path),host_id='local',interpreter='python')
    request=dict(preparation=dict(provider='HCHAIN_SCOPED',source={'commit':'fixed'}),
                 original_contract=dict(scope_owner='owner',binding={'system':'H8'},plan_sha256='a'))
    facts=dict(input_artifacts={'PLAN.json':'a'},runtime_paths={},runtime={},tools={})
    first=hchain_startup_hold(profile,request,facts)
    request['original_contract']['plan_sha256']='b'
    facts['input_artifacts']['PLAN.json']='b'
    assert hchain_startup_hold(profile,request,facts)==first


def test_prefix_startup_compares_only_declared_selected_prefix(tmp_path):
    cell=dict(id='signal',method='FULL',R_outer=None,prefix=7)
    plan=dict(cases=[dict(rounds=[cell])],scope=dict(price_paths=1),owner='owner',binding={'system':'FAKE'},target=-1,compiler='fixed',provider_contract={'startup_prefixes':True}, verified_saved_preparations={'7':'a','8':'b'})
    state=SimpleNamespace(binding=plan['binding'],target=-1,compiler='fixed',cases=plan['cases'],preparation_sources={7:'a'})
    provider=SimpleNamespace(startup=lambda *args,**kw:state)
    assert hchain.run(plan,'signal',[['signal',0]],tmp_path,tmp_path,provider,check_startup=True)['leaf_calls']==0
    def fail(*args,**kw):raise ValueError('fixture startup mismatch')
    provider.startup=fail
    with pytest.raises(hchain.StartupMismatch,match='startup_exception'):
        hchain.run(plan,'signal',[['signal',0]],tmp_path,tmp_path,provider,check_startup=True)


def test_prefix_startup_allows_unsaved_prefix_but_requires_exact_saved_key_set(tmp_path):
    cells = [dict(id=str(p), method='FULL', R_outer=None, prefix=p) for p in (7, 8)]
    plan = dict(cases=[dict(rounds=cells)], scope=dict(price_paths=1), owner='fixture',
                binding={'system': 'FAKE'}, target=-1, compiler='fixed',
                provider_contract={'startup_prefixes': True}, verified_saved_preparations={'7': 'fixed'})
    state = SimpleNamespace(binding=plan['binding'], target=-1, compiler='fixed',
                            cases=plan['cases'], preparation_sources={7: 'fixed'})

    def startup(*args, prefixes):
        assert prefixes == (7, 8)
        return state

    args = (plan, 'signal', [['7', 0], ['8', 0]], tmp_path, tmp_path, SimpleNamespace(startup=startup))
    assert hchain.run(*args, check_startup=True)['leaf_calls'] == 0
    for sources in ({}, {7: 'fixed', 8: 'not in plan'}):
        state.preparation_sources = sources
        with pytest.raises(hchain.StartupMismatch, match='verified_saved_preparations'):
            hchain.run(*args, check_startup=True)


def test_startup_oserror_is_consumed_with_io_diagnostic(tmp_path):
    from trottertracks.rpe_preparation_worker import hchain_startup_failure
    cell = dict(id='fixture', method='FULL', R_outer=None, prefix=7)
    plan = dict(cases=[dict(rounds=[cell])], scope=dict(price_paths=1), owner='fixture')

    def startup(*args):
        raise OSError('fixture transient I/O')

    with pytest.raises(hchain.StartupMismatch, match='startup_io_error') as failure:
        hchain.run(plan, 'signal', [['fixture', 0]], tmp_path, tmp_path, SimpleNamespace(startup=startup))
    result = hchain_startup_failure(tmp_path, {'preparation': {'provider': 'HCHAIN_SCOPED'}},
                                   'StartupMismatch: ' + str(failure.value))
    assert result['phase'] == 'HCHAIN_STARTUP_IO'
    assert result['budget_disposition'] == 'CONSUMED_STARTUP'
    assert result['automatic_retry'] is False


def test_adaptive_audit_can_share_probe_with_matched_price_anchor(tmp_path, monkeypatch):
    shared = dict(id='same-probe', method='PR', q=4, R_outer=2)
    anchor = dict(id='other-probe', method='PR', q=2, R_outer=1)
    worker = SimpleNamespace(
        startup=lambda *_: SimpleNamespace(cases=[], binding={'system': 'H4'}, target=-1, compiler='fixed'))
    model = SimpleNamespace(
        allowed_designs=lambda *_: [dict(anchors=[anchor], holdout=shared)],
        matched_designs=lambda *_, all_formulas, domain_validation: {'matched': dict(anchors=[shared], adaptive_holdouts=[])})
    monkeypatch.setattr(hchain, 'transport_module', lambda _: model)
    plan = dict(cases=[], designs=[dict(anchors=[], holdout=shared)], scope=dict(price_paths=1),
                owner='fixture', binding={'system': 'H4'}, target=-1, compiler='fixed',
                adaptive_price_calibration=True, matched_pr_price=True)
    result = hchain.run(plan, 'audit', [(shared['id'], 0)], tmp_path, tmp_path, worker, check_startup=True)
    assert result['status'] == 'HCHAIN_STARTUP_IDENTITY_PASS'
    forged = dict(plan, designs=[dict(anchors=[], holdout=dict(shared, R_outer=3))])
    with pytest.raises(hchain.StartupMismatch, match='schedule:same-probe'):
        hchain.run(forged, 'audit', [(shared['id'], 0)], tmp_path, tmp_path, worker, check_startup=True)


@pytest.mark.parametrize('system', ['H2','H6','H8'])
def test_new_scoped_signal_rejects_out_of_range_before_publish(tmp_path, system):
    from trottertracks.rpe_hchain_preparation_validation import bind_plan

    cell = dict(id='raw', method='PR', R_outer=1)
    cases = [dict(rounds=[cell])]
    original = dict(owner='fixture', cases=cases, scope=dict(price_paths=1),
                    binding=dict(system=system), compiler='compiler', target=-1)
    plan = bind_plan(original)
    state = SimpleNamespace(cases=cases, binding=plan['binding'], compiler='compiler', target=-1)
    worker = SimpleNamespace(startup=lambda *_: state, write=lambda path, value: path.write_text(json.dumps(value)),
                             signal=lambda _: dict(candidate=cell, signal=dict(raw=dict(real=1.00000000001, imag=0))))
    with pytest.raises(ValueError, match='RAW_OUTCOME_RANGE'):
        hchain.run(plan, 'signal', [(cell['id'], 0)], tmp_path, tmp_path, worker)
    path=tmp_path/'signals/raw.json'
    assert not path.exists()
    hchain.run(original, 'signal', [(cell['id'], 0)], tmp_path, tmp_path, worker)
    assert json.loads(path.read_bytes())['owner']=='fixture'


@pytest.mark.parametrize('wrong', ['cohort','preparation_hash','pr_df_price_lowering','price_input_source'])
def test_archived_provider_uses_common_receipt_verification_only_for_new_scope(wrong):
    from trottertracks.rpe_hchain_preparation_validation import bind_archived_prices, bind_plan

    prefix=4
    cell=dict(id='pr', method='PR', prefix=prefix, R_outer=3)
    plan=bind_plan(dict(owner='old', compiler='fixture', pr_df_price_lowering='CONTROLLED_ZZ_CX_CRZ_CX_V1',
                        verified_saved_preparations={str(prefix):dict(saved='a'*64,scoped='b'*64)},
                        price_input_sources={str(prefix):'fixed-input'}))
    receipt=dict(owner=plan['owner'], compiler='fixture', candidate=cell, index=0, cohort='H6_SCOPE_old',
                 preparation_hash='b'*64, price_input_source='fixed-input',
                 pr_df_price_lowering=plan['pr_df_price_lowering'], axes={'X':dict(rz=3),'Y':dict(rz=4)})
    archived=SimpleNamespace(receipt_counts=lambda *_: {'X':1,'Y':1},read_price=lambda _: receipt)
    bind_archived_prices(archived)
    bind_archived_prices(archived)
    assert archived.receipt_counts(plan,cell,None,0)=={'X':3,'Y':4}
    receipt[wrong]='a'*64 if wrong=='preparation_hash' else 'different'
    with pytest.raises(ValueError,match=wrong):
        archived.receipt_counts(plan,cell,None,0)
    assert archived.receipt_counts(dict(owner='old'),cell,None,0)=={'X':1,'Y':1}


@pytest.mark.parametrize('cpus,system,error', [(1, 'H6', None), (2, 'H6', ValueError), (2, 'H4', FloatingPointError)])
def test_range_hold_publishes_valid_neighbors_and_keeps_original(tmp_path, cpus, system, error):
    from trottertracks.rpe_hchain_preparation_validation import SIGNAL_RANGE_HOLD, bind_plan
    from trottertracks.rpe_preparation_artifacts import ArtifactCache
    from trottertracks.rpe_preparation_worker import failed_preparation_outputs

    cells = [dict(id=name, method='FULL', R_outer=None) for name in ('first', 'bad', 'last')]
    plan = bind_plan(dict(cases=[dict(rounds=cells)], designs=[], scope=dict(system=system, price_paths=1),
                          owner='fixture', binding={'system':system}, target=-1, compiler='fixed'))
    state = SimpleNamespace(cases=plan['cases'], binding=plan['binding'], target=-1, compiler='fixed')

    def evaluate(cell):
        bad = cell['id'] == 'bad'
        if bad and error:
            raise error('Invalid normalized H6 raw measurement mean')
        return dict(candidate=cell, signal={'raw': {'real': 1.00000000001 if bad else .5, 'imag': 0}})

    worker = SimpleNamespace(startup=lambda *_:state, signal=evaluate,
                             write=lambda path, value: path.write_text(json.dumps(value)))
    targets = [[cell['id'], 0] for cell in cells]
    output = tmp_path/'attempt'
    with pytest.raises(ValueError, match='RAW_OUTCOME_RANGE'):
        hchain.run(plan, 'signal', targets, tmp_path, output, worker, cpus=cpus)
    assert json.loads((output/SIGNAL_RANGE_HOLD).read_text()) == ['signals/bad.json']
    cache = ArtifactCache(tmp_path/'cas')
    fixed = tmp_path/'plan.json'
    fixed.write_text(json.dumps(plan))
    request = hchain.preparation_request(plan, cache.put_file(fixed), 'signal', targets,
                                         source={'commit':'fixture', 'files':{}}, assets={})
    spec = request['preparation']
    captured = failed_preparation_outputs(output, spec)
    assert set(captured) == {'signals/first.json', 'signals/last.json', SIGNAL_RANGE_HOLD}
    result = dict(status='PREPARATION_FAILED', artifacts={name:cache.put_file(output/name) for name in captured})
    adopted = []
    executor = SimpleNamespace(store=SimpleNamespace(row=lambda _:dict(request=request)),
        preparation_result=lambda *args, **kwargs: result, artifact_cache=cache, adopt_preparation=adopted.append)
    destination = tmp_path/'adopted'
    # An incomplete or inconsistent declaration must not admit any leaves.
    marker = output/SIGNAL_RANGE_HOLD
    marker.write_text(json.dumps(['signals/first.json','signals/bad.json']))
    correct_hash = result['artifacts'][SIGNAL_RANGE_HOLD]
    result['artifacts'][SIGNAL_RANGE_HOLD] = cache.put_file(marker)
    assert hchain.publish_preparation(executor, 'test', destination) == result
    assert not adopted and not destination.exists()
    result['artifacts'][SIGNAL_RANGE_HOLD] = correct_hash
    for _ in range(2):
        published = hchain.publish_preparation(executor, 'test', destination)
        assert published['status'] == 'PREPARATION_SIGNAL_RANGE_HOLD'
        assert published['held_signal_ids'] == ['bad']
    assert {path.stem for path in (destination/'signals').iterdir()} == {'first','last'}
    assert not (destination/SIGNAL_RANGE_HOLD).exists()
    assert result['status'] == 'PREPARATION_FAILED' and adopted == ['test', 'test']


@pytest.mark.parametrize('method', ['FULL', 'PR'])
def test_h4_raw_recipe_overflow_keeps_other_signals(tmp_path, monkeypatch, method):
    import numpy as np

    from trottertracks import pr_rpe_signal_provider
    from trottertracks.rpe_hchain_preparation_validation import SIGNAL_RANGE_HOLD, bind_plan

    cells = [dict(id=name, system='H4', method=method, prefix=3, formula='2nd', q=2,
                  R_outer=1 if method == 'PR' else None, m=0, T=.1)
             for name in ('first', 'bad', 'last')]
    plan = bind_plan(dict(cases=[dict(rounds=cells)], designs=[], scope=dict(system='H4', price_paths=1),
                          owner='fixture', binding=dict(system='H4', rank=3), target=-1, compiler='fixed'))
    context = SimpleNamespace(binding=plan['binding'], state=np.array([1+0j]), constant=0., source={},
        pf_step=lambda cell, weights: np.array([[1e200 if cell['id'] == 'bad' else 1]], dtype=complex))

    def fixed_propagation(ctx, cell, weights, allocation, tail):
        if cell['id'] == 'bad':
            np.multiply(np.float64(1e200), np.float64(1e200))
        return .5+0j, 0.

    def pr_signal(ctx, _job, cell):
        return dict(pr_rpe_signal_provider._exploratory_raw_mean(ctx, cell,
                    dict(signed_weights=[1.], allocation=[]), {}, propagation=fixed_propagation), candidate=cell)

    monkeypatch.setattr(pr_rpe_signal_provider, 'scoped_exploratory_signal', pr_signal)
    monkeypatch.setattr(hchain, 'h4_raw_adapter', lambda: pr_rpe_signal_provider)
    contract = {'pr_df_signal_recipe': 'fixed'} if method == 'PR' else {'pf_signal_recipe': 'fixed'}
    state = SimpleNamespace(cases=plan['cases'], binding=plan['binding'], target=-1, compiler='fixed')
    worker = SimpleNamespace(startup=lambda *_:state, write=lambda path, value: path.write_text(json.dumps(value)))

    def inputs(_):
        return (context, {}) if method == 'PR' else context

    worker.signal = lambda cell: hchain.declared_signal(worker, contract, inputs, cell)
    output = tmp_path/'attempt'
    with pytest.raises(ValueError, match='RAW_OUTCOME_RANGE'):
        hchain.run(plan, 'signal', [[cell['id'], 0] for cell in cells], tmp_path, output, worker, cpus=2)
    assert json.loads((output/SIGNAL_RANGE_HOLD).read_text()) == ['signals/bad.json']
    assert {path.stem for path in (output/'signals').iterdir()} == {'first', 'last'}


@pytest.mark.parametrize('system', ['H4', 'H6', 'H8'])
def test_pr_numerical_failure_holds_a_round_but_preserves_the_scope_stop(system):
    from trottertracks.pr_rpe_signal_provider import NumericalFailure

    def evaluate(_):
        raise NumericalFailure(reason, {})

    for reason in ('Invalid raw signal normalizer', 'Nonfinite raw signal head diagnostic'):
        assert hchain.validate_signal_leaf(evaluate, system, {}) is None
    reason = 'Finite-normalizer scope exhausted'
    with pytest.raises(NumericalFailure, match=reason):
        hchain.validate_signal_leaf(evaluate, system, {})

    def unexpected(_):
        raise FloatingPointError('Unexpected numerical failure')

    with pytest.raises(FloatingPointError, match='Unexpected numerical failure'):
        hchain.validate_signal_leaf(unexpected, system, {})


@pytest.mark.parametrize('system', ['H4', 'H6', 'H8'])
def test_price_worker_starts_only_targeted_prefixes_and_keeps_full_identity_check(tmp_path, system):
    from trottertracks import rpe_hchain_schedule as schedule
    from trottertracks.rpe_hchain_preparation_validation import bind_plan

    prefixes_seen = []
    binding = dict(system=system, rank=4)
    scope = dict(system=system, h='1/2', M=2, calibration_max_m=2, price_paths=1,
                 methods=dict(FULL_PF=dict(formulas=['2nd'], width_over_h=[1]),
                              PR_DF=dict(prefixes=[1, 2], formulas=['2nd'], width_over_h=[1], kappas=[1])))
    identities = {str(p): dict(saved=f'old-{p}', scoped=f'new-{p}') for p in (1, 2, 4)}

    def startup(_, active):
        cases = [schedule.bind_rounds(active, case, binding, lambda_R=1)
                 for case in schedule.case_rows(active, binding['rank'])]
        prefixes = {case['prefix'] for case in cases}
        prefixes_seen.append(prefixes)
        return SimpleNamespace(cases=cases, binding=binding, target=-1, compiler='fixed',
                               preparation_sources={p: identities[str(p)] for p in prefixes})

    original = startup(tmp_path, scope)
    cases = original.cases
    designs = list(schedule.calibration_design(cases, scope).values())
    plan = bind_plan(dict(cases=cases, designs=designs, scope=scope, owner='fixture', binding=binding,
                          target=-1, compiler='fixed', verified_saved_preparations=identities))
    worker = SimpleNamespace(startup=startup, calibration_design=schedule.calibration_design)
    target = next(cell for d in designs for cell in d['anchors'] if cell['prefix'] == 1)
    result = hchain.run(plan, 'compile', [(target['id'], 0)], tmp_path, tmp_path, worker, check_startup=True)
    assert result['status'] == 'HCHAIN_STARTUP_IDENTITY_PASS' and prefixes_seen[-1] == {1}
    result = hchain.run(plan, None, None, tmp_path, tmp_path, worker, check_startup=True, check_full_startup=True)
    assert result['status'] == 'HCHAIN_STARTUP_IDENTITY_PASS' and prefixes_seen[-1] == {1, 2, 4}


def test_dead_pool_child_preserves_earlier_verified_signal(tmp_path):
    from concurrent.futures.process import BrokenProcessPool
    import multiprocessing
    import os
    import traceback
    from trottertracks.rpe_hchain_preparation_validation import bind_plan
    from trottertracks.rpe_preparation_artifacts import ArtifactCache
    from trottertracks.rpe_preparation_worker import failed_preparation_outputs

    cells = [dict(id=name, method='FULL', R_outer=None) for name in ('saved', 'lost', 'next')]
    plan = bind_plan(dict(cases=[dict(rounds=cells)], designs=[], scope=dict(system='H8', price_paths=1),
                          owner='fixture', binding={'system':'H8'}, target=-1, compiler='fixed'))
    state = SimpleNamespace(cases=plan['cases'], binding=plan['binding'], target=-1, compiler='fixed')
    saved = multiprocessing.get_context('fork').Event()
    parent_pid = os.getpid()

    def evaluate(cell):
        if cell['id'] == 'lost':
            assert os.getpid() != parent_pid and saved.wait(timeout=10)
            os._exit(29)
        return dict(candidate=cell, signal={'raw':{'real':.5, 'imag':0}})

    def write(path, value):
        path.write_text(json.dumps(value))
        saved.set()

    worker = SimpleNamespace(startup=lambda *_:state, signal=evaluate, write=write)
    targets = [[cell['id'], 0] for cell in cells]
    attempt = tmp_path/'attempt'
    with pytest.raises(BrokenProcessPool) as failure:
        hchain.run(plan, 'signal', targets, tmp_path, attempt, worker, cpus=2)
    summary = traceback.format_exception_only(failure.type, failure.value)[-1].strip()
    cache = ArtifactCache(tmp_path/'cas')
    fixed = tmp_path/'plan.json'
    fixed.write_text(json.dumps(plan))
    source = {'commit':'fixture', 'files':{}}
    request = hchain.preparation_request(plan, cache.put_file(fixed), 'signal', targets, source=source, assets={})
    captured = failed_preparation_outputs(attempt, request['preparation'])
    assert captured == ['signals/saved.json']
    result = dict(status='PREPARATION_FAILED', job=str(attempt), failure_summary=summary,
                  failure_diagnostic=dict(phase='PROVIDER_RETURN', provider='HCHAIN_SCOPED',
                                          scientific_body_started=True, returncode=1, signal=None),
                  artifacts={name:cache.put_file(attempt/name) for name in captured})
    adopted = []
    executor = SimpleNamespace(store=SimpleNamespace(row=lambda _:dict(request=request)),
        preparation_result=lambda *args, **kwargs: result, artifact_cache=cache, adopt_preparation=adopted.append)
    receipt = attempt/'PREPARATION_RECEIPT.json'
    destination = tmp_path/'adopted'
    receipt.write_text(json.dumps(dict(source=source, returncode=1, signal=None, provider_session_drained=False)))
    assert hchain.publish_preparation(executor, 'test', destination) == result
    assert not adopted and not destination.exists()
    receipt.write_text(json.dumps(dict(source=source, returncode=1, signal=None, provider_session_drained=True)))
    result['failure_summary'] = 'ValueError: unexpected provider failure'
    assert hchain.publish_preparation(executor, 'test', destination) == result
    assert not adopted and not destination.exists()
    result['failure_summary'] = summary
    published = hchain.publish_preparation(executor, 'test', destination)
    assert published['status'] == 'PREPARATION_SIGNAL_BATCH_INTERRUPTED'
    assert published['held_signal_ids'] == ['lost','next']
    assert list((destination/'signals').iterdir()) == [destination/'signals/saved.json']
    assert result['status'] == 'PREPARATION_FAILED' and adopted == ['test']


def test_new_preparation_request_binds_pinned_release_not_controller_and_off_policy(tmp_path):
    from trottertracks.rpe_hchain_mapper import adapter_capability_files
    import hashlib
    files=['scripts/run_rpe_hchain_preparation.py','src/trottertracks/rpe_hchain_adaptive_price.py',
           'src/trottertracks/rpe_price_policy.py']
    for name in files:
        p=tmp_path/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text('fixed '+name)
    target=dict(id='price',method='PR',R_outer=2)
    plan=dict(owner='owner',binding={},scope=dict(price_paths=4),target=-1,compiler='fixed',cases=[],
              designs=[dict(anchors=[target],holdout=None)],adaptive_price_calibration=True)
    for mode in ('OFF','SHADOW','APPLY'):
        packet=dict(plan,price_policy=dict(revision_mode=mode))
        req=hchain.preparation_request(packet,'a'*64,'compile',[['price',0]],
               source=dict(commit='b'*40,files={}),assets=dict(controller_path='assets'),adapter_root=tmp_path)
        required=req['preparation']['required_adapter_files']
        assert ('src/trottertracks/rpe_price_policy.py' in required)==(mode!='OFF')
        assert required[files[0]]==hashlib.sha256((tmp_path/files[0]).read_bytes()).hexdigest()
def test_versioned_preparation_accepts_different_transport_with_the_same_science(tmp_path):
    from trottertracks.rpe_hchain_science_versions import OUTPUT_VERSIONS, VERSION_SOURCE, stage_versions
    from trottertracks.rpe_preparation_worker import check_required_adapter, select_preparation_profile

    commit = 'a'*40
    files = {VERSION_SOURCE:'a'*64, 'scripts/run_rpe_hchain_preparation.py':'b'*64}
    required = {VERSION_SOURCE:'c'*64, 'scripts/run_rpe_hchain_preparation.py':'d'*64}
    manifest = dict(commit=commit, files=files, output_versions=OUTPUT_VERSIONS)
    base = dict(host_id='local', preparation_stage='signal', preparation_provider='HCHAIN_SCOPED',
                common_preparation_adapter={'preparation_adapter_root':str(tmp_path),
                                            'preparation_adapter_manifest':manifest})
    spec = dict(stage='signal',provider='HCHAIN_SCOPED',source={'commit':'source'},
                required_adapter_files=required,output_versions=stage_versions(OUTPUT_VERSIONS,'signal'))
    selected = select_preparation_profile(base, {'preparation':spec})
    assert selected['preparation_adapter_manifest'] == manifest
    check_required_adapter(spec, manifest, base)
    with pytest.raises(ValueError, match='requested common capability'):
        check_required_adapter(dict(spec,output_versions={'signal':2}),manifest,base)
    with pytest.raises(ValueError, match='requested common capability'):
        check_required_adapter(dict(spec,required_adapter_commit=commit),manifest,base)
    with pytest.raises(ValueError, match='requested common capability'):
        check_required_adapter(dict(spec,output_versions=None),manifest,base)


@pytest.mark.parametrize('stage', ['signal', 'compile', 'audit'])
@pytest.mark.parametrize('existing', [False, True], ids=['rebuild', 'adopt-alternative'])
def test_obsolete_preparation_is_reissued_once_only_when_demanded(tmp_path, stage, existing):
    from threading import Condition
    from run_rpe_hchain_round import reissue_demanded_preparations
    from copy import deepcopy
    from trottertracks.rpe_hchain_science_versions import OUTPUT_VERSIONS, VERSION_SOURCE, stage_versions
    from trottertracks.rpe_optimizer_concurrent import DistributedExecutor
    from trottertracks.rpe_q3_store import JobStore

    store = JobStore(tmp_path/'QUEUE.sqlite3')
    request = normalize_preparation_request(dict(method='HCHAIN', route={'kind':'preparation'},
        original_contract=dict(fixed_plan_sha256='f'*64, binding={'system':'H4'}), preparation=dict(
            stage=stage, provider='HCHAIN_SCOPED', inputs={'PLAN.json':'b'*64}, outputs=['leaf.json'],
            source={'commit':'a'*40,'files':{}}, command=['fixed-runner'],
            required_adapter_files={'runner.py':'a'*64}, artificial=True)))
    job = request['request_id']
    original = dict(request=request, approved=True, budget=8, contract={'fixed':'scope'},
                    failures={'local':'Selected preparation adapter does not provide the requested common capability'})
    store.save_preparation_readiness({job:original})
    local = dict(host_id='local', common_preparation_adapter=dict(preparation_adapter_root=str(ROOT),
        preparation_adapter_manifest=dict(commit='b'*40, output_versions=OUTPUT_VERSIONS,
                                          files={'runner.py':'b'*64, VERSION_SOURCE:'c'*64})))
    executor = SimpleNamespace(store=store, source_manifest=None, preparation_pending={job:original},
        _configured_preparation_profile=lambda host: local, _user_stop_requested=lambda: False,
        distributed={'local_worker':local}, state=SimpleNamespace(cv=Condition()), log=lambda **kw: None,
        preparation_compat_reissues={}, preparation_holds={}, eligibility_holds={})
    executor.reissue_held_preparation = lambda job: DistributedExecutor.reissue_held_preparation(executor, job)
    pending, requests, withheld = set(), {job:request}, {job:original}
    assert reissue_demanded_preparations(executor, [], pending, requests, withheld) == {}
    assert store.preparation_compat_reissues() == {}
    if existing:
        candidate = deepcopy(request)
        candidate.pop('request_id')
        candidate['preparation'].update(output_versions=stage_versions(OUTPUT_VERSIONS, stage),
                                        required_adapter_files={'runner.py':'b'*64})
        candidate = normalize_preparation_request(candidate)
        candidate_id = candidate['request_id']
        assert store.reserve('PREPARATION:'+stage,candidate_id,candidate,8,True,
                             contract={'evaluation':original['contract'],'dependencies':[]})
        owner, = store.claim('local',1,allowed_jobs=[candidate_id])
        store.complete_hashed('local',candidate_id,owner['attempt_id'],owner['request_sha256'],'c'*64)
    (new,) = reissue_demanded_preparations(executor, [job], pending, requests, withheld).values()
    assert new != job and pending == {new} and withheld == {}
    assert store.preparation_compat_reissues() == {job:new}
    assert executor.reissue_held_preparation(job) == new
    rebuilt = requests[new]
    assert rebuilt['original_contract'] == request['original_contract']
    for key in ('source', 'command', 'inputs', 'outputs'):
        assert rebuilt['preparation'][key] == request['preparation'][key]
    assert rebuilt['preparation']['required_adapter_files']['runner.py'] == 'b'*64
    if existing:
        assert new == candidate_id and new not in executor.preparation_pending
        assert store.adopt(new) and not store.adopt(new)
        assert store.row(new)['completion_sha256'] == 'c'*64
    else:
        assert rebuilt['preparation']['reissued_preparation'][0]['job_id'] == job
        assert executor.preparation_pending[new]['budget'] == original['budget']


def test_cross_version_sample_disables_only_its_stage(tmp_path):
    import hashlib
    from trottertracks.rpe_hchain_science_samples import ScienceSamples, first_difference, recheck_limit
    from trottertracks.rpe_hchain_science_versions import OUTPUT_VERSIONS, VERSION_SOURCE, stage_versions
    from trottertracks.rpe_q3_store import JobStore

    store = JobStore(tmp_path/'distributed/QUEUE.sqlite3')
    manifest = dict(output_versions=OUTPUT_VERSIONS, files={'runner':'f'*64, VERSION_SOURCE:'e'*64})
    leaves = {}

    def artifact(stage, value):
        name = 'signals/physical.json' if stage == 'signal' else 'prices/physical-0.json'
        output = dict(candidate='fixed', signal=dict(raw=dict(real=value, imag=0.))) if stage == 'signal' else dict(rz=value)
        raw = json.dumps(output).encode()
        sha = hashlib.sha256(raw).hexdigest()
        leaves[sha] = raw
        return {name:sha}

    original = dict(signal=artifact('signal', .5), audit=artifact('audit', 15))
    rechecked = dict(signal=artifact('signal', .51), audit=artifact('audit', 15))
    rounded = artifact('signal', .5000000000000001)
    cached = SimpleNamespace(read_verified_bytes=leaves.__getitem__)
    assert first_difference('signal', original['signal'], rounded, cached) is None
    assert first_difference('audit', original['audit'], artifact('audit', 16), cached)
    assert [recheck_limit(x) for x in (1, 50, 500, 501, 1000)] == [10,10,10,11,20]

    stage_by_job, outcomes, logs = {}, {}, []
    def submit(sample, **kw):
        assert kw == {'budget':'UNLIMITED','approved':True,'contract':{'scope':'fixed'}}
        stage = sample['preparation']['stage']
        job = sample['request_id']
        assert sample['preparation']['comparison_of']['job_id'] in stage_by_job
        assert sample['original_contract']['fixed_plan_sha256'] == 'b'*64
        assert sample['preparation']['required_adapter_files']['runner'] == 'f'*64
        outcomes[job] = dict(status='PREPARATION_COMPLETE', artifacts=rechecked[stage])
        return job

    executor = SimpleNamespace(store=store, artifact_cache=cached,
        _configured_preparation_profile=lambda _: dict(common_preparation_adapter=dict(preparation_adapter_manifest=manifest)),
        _user_stop_requested=lambda: False, prepare_stop=False,
        submit_preparation=submit, preparation_result=lambda job, **kw: outcomes.get(job), log=lambda **kw: logs.append(kw))
    samples = ScienceSamples(executor,tmp_path,dict(signal='UNLIMITED', audit='UNLIMITED'))

    for stage in ('signal','audit'):
        task = normalize_preparation_request(dict(method='HCHAIN', route={'kind':'preparation'},
            original_contract={'fixed_plan_sha256':'b'*64}, preparation=dict(stage=stage,
                provider='HCHAIN_SCOPED', artificial=True, command=[],
                source={'commit':'a'*40,'files':{}}, required_adapter_files={'runner':'d'*64},
                output_versions=stage_versions(OUTPUT_VERSIONS,stage))))
        job = task['request_id']
        stage_by_job[job] = stage
        from trottertracks.rpe_q3_coordinator import digest
        eligibility = dict(request_sha256=digest(task), eligible_host_ids=['local'], host_fingerprints={'local':digest({})},
            execution_profiles={'local':{'preparation_adapter_manifest':manifest}})
        assert store.reserve('PREPARATION:'+stage,job,task,'UNLIMITED',True,
                              contract={'evaluation':{'scope':'fixed'}},eligibility=eligibility)
        owner, = store.claim('local',1,allowed_jobs=[job],host_fingerprints={job:{}})
        store.complete_hashed('local',job,owner['attempt_id'],owner['request_sha256'],'a'*64,
                              outcome_status='PREPARATION_COMPLETE')
        assert store.adopt(job)
        outcomes[job] = dict(status='PREPARATION_COMPLETE', artifacts=original[stage])
    samples.tick()
    assert len(samples.saved['pending']) == 2
    samples.tick()
    assert store.preparation_exact_stages == {'signal'}
    assert {log['stage'] for log in logs if log['event']=='HCHAIN_SCIENTIFIC_SAMPLE_DIFFERENCE'} == {'signal'}
    assert not (tmp_path/'STOP_REQUESTED.json').exists()
    assert all(store.row(job)['completion_sha256'] == 'a'*64 for job in stage_by_job)
    ScienceSamples(executor,tmp_path,dict(signal='UNLIMITED', audit='UNLIMITED'))
    assert store.preparation_exact_stages == {'signal'}


@pytest.mark.parametrize('system', ['H6','H8'])
def test_same_r_and_direct_paths(system):
    from trottertracks.rpe_hchain_adaptive_price import samer_designs

    cell = dict(id='target', method='PR', K=2, prefix=3, R_outer=7, system=system,
                actual_step=dict(numerator=1, denominator=4), q=16)
    case = dict(method='PR_DF',rounds=[cell])
    mapper = SimpleNamespace(physical_id=lambda c: str((c['q'],c['R_outer'],c['T'])))
    from unittest.mock import patch
    with patch('trottertracks.rpe_hchain_adaptive_price.import_module',return_value=mapper):
        designs = samer_designs([case],'target',SimpleNamespace(calibration_design=lambda: None))
    plan = dict(binding=dict(system=system),scope=dict(price_paths=8),designs=designs,
                samer_calibration='target')
    for probe,n in zip(designs[0]['anchors'],(8,8,24),strict=True):
        assert (probe['R_outer'],probe['T']/probe['q']) == (7,.25)
        assert next(hchain.leaves(plan,'compile',[(probe['id'],n-1)]))[1] == n-1
        with pytest.raises(ValueError):
            list(hchain.leaves(plan,'compile',[(probe['id'],n)]))
    del plan['samer_calibration']
    plan.update(leader_direct=True, designs=[dict(anchors=[cell])])
    assert next(hchain.leaves(plan,'compile',[('target',7)]))[1] == 7
    cell['prefix'] = 0
    with pytest.raises(ValueError):
        list(hchain.leaves(plan,'compile',[('target',0)]))
