"""Synthetic H-chain input transfer and collection through the common Q3 adapter."""
import base64
from fractions import Fraction
import hashlib
import json
import math
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]
import rpe_hchain_q3 as hchain
from trottertracks import rpe_method_optimizer as optimizer
from trottertracks import rpe_q3_coordinator as transport
from trottertracks import rpe_q3_worker as worker
from trottertracks.rpe_optimizer_concurrent import DistributedExecutor


def write(path, data):
    raw = json.dumps(data).encode()
    path.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


def prepared(tmp_path, cid, *, owner="fixture", horizon=0, raw_real=1.0, price_independent=False,
             provider_contract=None, requested_step=None):
    inputs = tmp_path / cid
    inputs.mkdir()
    config, signals, prices = (inputs / name for name in ("configuration", "signals", "prices"))
    binding = dict(system="H8", rank=28, hamiltonian="synthetic")
    spec = dict(binding=binding, M=horizon, formula="S2", L_D=4, h=optimizer.enc(Fraction(0.1)))
    if requested_step is not None:
        spec['delta_pf'] = optimizer.enc(requested_step)
    config_sha = write(config, dict(id=cid, spec=spec,
                                   rounds=[dict(m=m, q_PF=1, R_outer=1, actual_delta_pf=0.1)
                                           for m in range(horizon + 1)]))
    signals_sha = write(signals, dict(M=horizon, h=0.1, target=-1.0, status="SIGNAL_PACKETS_READY",
                                    scope_owner=owner, run_id=owner, compiler="test",
                                    methods={"PR-DF": [dict(m=m, candidate=dict(q=1, R_outer=1,
                                        formula="S2", prefix=4, m=m, actual_step=0.1),
                                        signal=dict(raw=dict(real=raw_real, imag=0.0)))
                                        for m in range(horizon + 1)]}))
    entry = dict(configuration=str(config), configuration_sha256=config_sha,
                 configuration_id=cid, signal_packet=str(signals), signal_packet_sha256=signals_sha)
    axes = [dict(m=m, axis=axis, kind="DIRECT_COMPILED_RZ", price_evidence={"fixture": True},
                 status="ADMITTED", unit_price_RZ=10) for m in range(horizon + 1) for axis in ("X", "Y")]
    write(prices, dict(compiler="test", signal_packet_sha256=signals_sha,
                       methods={"PR-DF": dict(entry, axes=axes)}))
    route = hchain.prepared_route(entry, None if price_independent else prices, owner=owner, target=-1.0, binding=binding,
                                  interpreter=sys.executable, provider_contract=provider_contract)
    shutil.rmtree(inputs)
    return route


@pytest.mark.parametrize('endpoint', [-1., 1.])
def test_scoped_q3_accepts_one_ulp_outside_the_physical_endpoint(tmp_path, endpoint):
    raw = math.nextafter(endpoint, 2 * endpoint)
    route = prepared(tmp_path, 'roundoff', raw_real=raw, price_independent=True)
    request = dict(configuration_id='roundoff', method='PR_DF', route=route,
                   N_X=[1], N_Y=[1], cost=None, expected=dict(configuration_id='roundoff'))
    original = json.dumps(route, sort_keys=True)
    _, rows, *_ = hchain.request_inputs(request)
    assert rows[0]['signal']['raw'] == {'real': endpoint, 'imag': 0.}
    assert json.dumps(route, sort_keys=True) == original

    request.update(configuration_id='outside', expected=dict(configuration_id='outside'),
                   route=prepared(tmp_path, 'outside', raw_real=math.nextafter(raw, 2 * endpoint),
                                  price_independent=True))
    with pytest.raises(ValueError, match='Invalid binary64 raw measurement mean'):
        hchain.request_inputs(request)


@pytest.mark.parametrize(('shots', 'evaluator'), [(1, 'RPE_COUNT_DP'), (128, 'RPE_FINITE_SUPPORT_MSE_V1')])
def test_scoped_q3_binds_fourteen_rounds_to_the_fixed_risk_source(tmp_path, monkeypatch, shots, evaluator):
    from trottertracks import rpe_host_eligibility as eligibility
    from trottertracks.rpe_plan_readiness import dry_check_fingerprint
    from trottertracks.rpe_hchain_scope import verify_startup_contract

    risk = hchain.EVALUATION.M13_RISK
    contract = dict(system='H8', rank=28, packages=dict(numpy='test', qiskit='test'),
                    horizon_risk_source=dict(risk))
    plan = dict(scope=dict(system='H8', M=13), binding=dict(system='H8'), provider_contract=contract)
    verify_startup_contract({}, plan, {})
    with pytest.raises(ValueError, match='matching fixed evaluator'):
        verify_startup_contract({}, dict(plan, provider_contract={}), {})
    with pytest.raises(ValueError, match='matching fixed evaluator'):
        prepared(tmp_path, 'unqualified', horizon=13)
    route = prepared(tmp_path, 'qualified', horizon=13, price_independent=True, provider_contract=contract)
    request = dict(request_id='fixture', configuration_id='qualified', method='PR_DF',
                   N_X=[shots]*14, N_Y=[shots]*14, expected=dict(configuration_id='qualified', M=13),
                   cost=None, route=route)
    _, rows, _, _, _, source, identity = hchain.request_inputs(request)
    assert len(rows) == 14 and identity['M'] == 13 and source['horizon_risk_source'] == risk
    with pytest.raises(ValueError, match='fixed horizon risk SOURCE'):
        hchain.request_inputs(dict(request, route=dict(route, horizon_risk_source={})))

    if view := os.environ.get('RPE_M13_FIXED_VIEW'):
        from test_rpe_large_shot_bounds import FIXTURE

        request['origin'] = dict(kind='RPE_SCALED_SHOTS_V1', M=13)
        request['execution_profile'] = dict(q3_evaluation_policy=hchain.EVALUATION.BOUNDED)
        profile = dict(host_id='local', root=str(ROOT), interpreter=sys.executable,
                       route_views={hchain.RISK_COMMIT:str(FIXTURE), risk['commit']:view})
        manifest = dict(commit=worker.head(ROOT), files={})
        assignment = dict(request=request, request_sha256=worker.digest(request),
                          job_id='fixture', method='PR_DF', source_manifest=manifest)
        resolved = worker.validate_assignment(profile, assignment)
        assert resolved == eligibility._resolved_request(assignment, profile)
        assert eligibility._effective_profile(profile, assignment)['horizon_risk_view'] == {risk['commit']:view}
        runtime = dict(executable=sys.executable, version=sys.version)
        facts = dry_check_fingerprint(ROOT, assignment, profile, verified_assignment=True, runtime=runtime)
        assert {item['head'] for item in facts['views']} == {hchain.RISK_COMMIT, risk['commit']}
        with monkeypatch.context() as patches:
            patches.setattr('trottertracks.rpe_preparation_worker.fixed_file_sha', lambda _: 'wrong')
            with pytest.raises(ValueError, match='fixed risk SOURCE'):
                dry_check_fingerprint(ROOT, assignment, profile, verified_assignment=True, runtime=runtime)
        with pytest.raises(ValueError, match='missing from the assigned host'):
            worker.validate_assignment(dict(profile, route_views={hchain.RISK_COMMIT: str(FIXTURE)}), assignment)
        request_path, views_path = tmp_path/'REQUEST.json', tmp_path/'VIEWS.json'
        write(request_path, resolved)
        write(views_path, {risk['commit']: view})
        output = tmp_path/'q3'
        command = [sys.executable, '-B', str(ROOT/'scripts/run_rpe_optimizer_q3_job.py'),
                   '--request', str(request_path), '--output', str(output)]
        if shots == 1:
            command.extend(['--route-views', str(views_path)])
        subprocess.run([*command, '--mode', 'dry-check'], check=True, timeout=30)
        dry = json.loads((output/'DRY_CHECK.json').read_bytes())
        assert dry['source']['horizon_risk_source'] == risk and dry['evaluator'] == evaluator
        assert (dry['request_id'], dry['route'], dry['mode']) == ('fixture', hchain.KIND, 'dry-check')
        subprocess.run([*command, '--mode', 'execute'], check=True, timeout=30)
        before = (output/'OUTCOME.json').read_bytes()
        result = json.loads(before)
        assert result['identity']['M'] == 13 and result['horizon_risk_source'] == risk
        assert result['evaluator'] == evaluator
        assert result['MSE_lower'] is not None and result['MSE_upper'] is not None
        subprocess.run([*command, '--mode', 'collect'], check=True, timeout=30)
        assert (output/'OUTCOME.json').read_bytes() == before


def test_h4_scoped_signal_prepares_the_original_terminal_request(tmp_path, monkeypatch):
    from run_rpe_hchain_preparation import run as prepare, transport_module
    from test_pr_df_candidate_signal_jobs import ExploratoryRawSignalTests as fixture
    from trottertracks import pr_df_descriptor_extension as descriptor
    from trottertracks.rpe_h4_raw_inputs import REQUEST_INDEX

    context = fixture.artificial_context()
    job = fixture.artificial_job(context, 1, '2nd')
    job.update(m=13, q_RPE=8192)
    job['B_identity'].update(m=13, q_RPE=8192)
    physical = job['physical_context']['physical_candidate']
    cell = dict(physical, m=13, actual_step=physical['delta'])
    configuration = dict(id=job['B_configuration_id'], spec=dict(
        binding=context.binding, M=13, L_D=1, split=job['physical_context']['split']))
    terminal = dict(m=13, job=job, decision='REQUEST')
    original = dict(configuration=configuration, plan=dict(configuration_id=configuration['id'],
                    terminal_reference={'fixture': '14-round reference'}, rounds=[None] * 13 + [terminal]))
    locator = dict(commit='a'*40, path='fixed/DF_SIGNAL_REQUEST.json')
    write(tmp_path/REQUEST_INDEX, dict(binding=context.binding, requests={cell['id']:locator}))
    monkeypatch.setattr(descriptor, 'read', lambda root, ref: {locator['path']: original}[ref['path']])
    monkeypatch.setattr(descriptor, 'context', lambda *args, **kwargs: context)
    context.target, context.compiler, context.cases = -1., 'fixture', [dict(rounds=[cell])]
    provider = SimpleNamespace(startup=lambda *_: context, __file__=__file__, write=write)
    contract = dict(pr_df_signal_recipe=hchain.EVALUATION.EXPLORATORY_RAW_RECIPE,
                    h4_signal_request_index=REQUEST_INDEX, horizon_risk_source=hchain.EVALUATION.M13_RISK)
    packet = dict(owner='fixture', binding=context.binding, target=context.target, compiler=context.compiler,
                  scope=dict(M=13), provider_contract=contract, cases=context.cases)
    targets = [(cell['id'], 0)]
    prepare(packet, 'signal', targets, tmp_path, tmp_path, provider)
    receipt = json.loads((tmp_path/'signals'/(cell['id']+'.json')).read_bytes())
    assert receipt['m'] == 13 and receipt['signal_closure']['status'] == 'UNMEASURED'
    assert receipt['B_identity'] == job['B_identity']
    engine = transport_module('rpe_hchain_signal')
    original_evaluate_batch = engine.evaluate_batch
    modes = []

    def evaluate_batch(provider, state, cells, backend, mode, **options):
        modes.append(mode)
        assert callable(options['fixed_evaluator'])
        return original_evaluate_batch(provider, state, cells, backend, mode, **options)

    monkeypatch.setattr(engine, 'evaluate_batch', evaluate_batch)
    automatic = dict(packet, signal_backend={'mode': 'auto', 'spectral_tail': False})
    prepare(automatic, 'signal', targets, tmp_path, tmp_path/'automatic', provider)
    assert modes == ['fixed_raw']
    repeated = json.loads((tmp_path/'automatic/signals'/(cell['id']+'.json')).read_bytes())
    assert {key: value for key, value in repeated.items() if key != 'macro_cache_hit'} == {
        key: value for key, value in receipt.items() if key != 'macro_cache_hit'}
    with pytest.raises(ValueError, match='automatic non-spectral selection'):
        prepare(dict(automatic, signal_backend={'mode': 'auto', 'spectral_tail': True}),
                'signal', targets, tmp_path, tmp_path, provider)
    with pytest.raises(ValueError, match='fixed fourteen-round scope'):
        prepare(dict(packet, scope=dict(M=12)), 'signal', targets, tmp_path, tmp_path, provider)


def test_unlimited_signal_route_publication_starts_before_later_candidates(tmp_path, monkeypatch):
    import run_rpe_hchain_round as runner

    method = 'FULL_PF'
    (tmp_path/'signals').mkdir()
    (tmp_path/'signals/signal.json').touch()
    cases = [dict(id=str(i), method=method, rounds=[dict(id='signal')]) for i in range(92)]
    rows = {c['id']: dict(ready=False, M=0) for c in cases}
    actions = []

    def prepare(provider, run, plan, case, **kwargs):
        actions.append(('verify', case['id']))
        return dict(configuration_id=case['id'], signal_packet='packet'), dict(configuration_ids=[case['id']])

    monkeypatch.setattr(runner, 'prepared_signals', prepare)
    routes, expected = {method: []}, {}
    spec = dict(methods=[method], max_new_q3_per_method={method: 'UNLIMITED'})
    assert runner.install_signal_ready(None, dict(cases=cases), tmp_path, rows, routes, expected, spec, (), final=False,
                publish=lambda candidates, *_: actions.append(('publish', tuple(candidates)))) == {method}
    batches = [(0, 1), (1, 3), (3, 7), (7, 15), (15, 31), (31, 63), (63, 92)]
    assert actions == [action for start, end in batches for action in [
        *(('verify', str(i)) for i in range(start, end)), ('publish', tuple(str(i) for i in range(start, end)))]]
    assert all(row['ready'] for row in rows.values())


def test_candidate_ready_marks_time_each_first_q3_launch(tmp_path, monkeypatch):
    import time
    from types import SimpleNamespace
    import run_rpe_hchain_round as runner
    from trottertracks.rpe_optimizer_concurrent import ConcurrentExecutor

    method = 'FULL_PF'
    (tmp_path/'signals').mkdir()
    (tmp_path/'signals/signal.json').touch()
    cases = [dict(id=str(i), method=method, rounds=[dict(id='signal')]) for i in range(3)]
    rows = {c['id']: dict(ready=False, M=0) for c in cases}
    monkeypatch.setattr(runner, 'prepared_signals', lambda provider, run, plan, case, **kwargs: (
        dict(configuration_id=case['id'], signal_packet='packet'), dict(configuration_ids=[case['id']])))
    executor = SimpleNamespace()
    marks = runner.candidate_ready_marks(executor)
    assert runner.candidate_ready_marks(executor) is marks
    spec = dict(methods=[method], max_new_q3_per_method={method: 'UNLIMITED'})
    published = {'signal': time.monotonic()-5}
    runner.install_signal_ready(None, dict(cases=cases[:2]), tmp_path, rows, {method: []}, {}, spec, (), final=False,
                                signal_published=published, ready_marks=marks)
    runner.install_signal_ready(None, dict(cases=cases), tmp_path, rows, {method: []}, {}, spec, (), final=False,
                                ready_marks=marks)
    assert set(marks) == {'0', '1', '2'}
    assert marks['0'][1] >= 5 and marks['2'][1] is None
    fields = ConcurrentExecutor._candidate_ready_fields(executor, '0')
    assert fields['candidate_ready_to_launch_seconds'] >= 0 and fields['signal_to_candidate_ready_seconds'] >= 5
    # Only the first launch of a candidate is timed.
    assert ConcurrentExecutor._candidate_ready_fields(executor, '0') == {}
    assert set(ConcurrentExecutor._candidate_ready_fields(executor, '2')) == {'candidate_ready_to_launch_seconds'}
    assert ConcurrentExecutor._candidate_ready_fields(SimpleNamespace(), '1') == {}


@pytest.mark.parametrize('budget', ['UNLIMITED', 2])
def test_signal_publication_clears_the_smallest_horizon_across_methods(tmp_path, monkeypatch, budget):
    import run_rpe_hchain_round as runner

    methods = ['FULL_PF', 'TRUNCATED_PF', 'PR_DF']
    (tmp_path/'signals').mkdir()
    (tmp_path/'signals/signal.json').touch()
    cases = [dict(id=f'{method}-{M}', method=method, rounds=[dict(id='signal')])
             for method in methods for M in (1, 0)]
    rows = {c['id']: dict(ready=False, M=int(c['id'][-1])) for c in cases}
    routes = {method: [] for method in methods}
    expected, verified, published = {}, [], []
    spec = dict(methods=methods, max_new_q3_per_method=dict.fromkeys(methods, budget),
                executor=dict(distributed=dict(finish_small_scaled_points=True)))

    def prepare(provider, run, plan, case, **kwargs):
        cid = case['id']
        verified.append(cid)
        return dict(configuration_id=cid, signal_packet='packet'), dict(configuration_ids=[cid])

    def publish(candidates, candidate_routes, candidate_expected):
        assert set(candidates) == set(candidate_expected)
        assert {rule['configuration_ids'][0] for rules in candidate_routes.values() for rule in rules} == set(candidates)
        published.append((list(candidates), list(verified)))

    monkeypatch.setattr(runner, 'prepared_signals', prepare)
    assert runner.install_signal_ready(None, dict(cases=cases), tmp_path, rows, routes, expected, spec, (),
                                       final=False, publish=publish) == set(methods)
    lower, upper = ([f'{method}-{M}' for method in methods] for M in (0, 1))
    if budget == 'UNLIMITED':
        assert published == [(lower[:1], lower[:1]), (lower[1:], lower),
                             (upper[:1], lower + upper[:1]), (upper[1:], lower + upper)]
    else:
        assert verified == [case['id'] for case in cases]
        assert published == []


def test_live_signals_recheck_only_affected_candidates_and_retry_a_failed_receipt(tmp_path, monkeypatch):
    import run_rpe_hchain_round as runner

    method = 'PR_DF'
    signals = tmp_path/'signals'
    signals.mkdir()
    (signals/'shared.json').touch()
    cases = [dict(id=cid, method=method, rounds=[dict(id=name) for name in names]) for cid, names in (
        ('first', ['shared']), ('late', ['shared', 'late']), ('retry', ['shared']), ('unrelated', ['elsewhere']))]
    rows = {c['id']: dict(ready=False, M=0) for c in cases}
    seen, published = [], []
    attempts = {'retry'}

    def prepare(provider, run, plan, case, *, interpreter, signal_cache):
        identifier = case['id']
        seen.append(identifier)
        assert signal_cache is readiness.cache
        if identifier in attempts:
            attempts.remove(identifier)
            raise ValueError('incomplete receipt')
        return dict(configuration_id=identifier, signal_packet='packet'), dict(configuration_ids=[identifier])

    monkeypatch.setattr(runner, 'prepared_signals', prepare)
    readiness = runner.ScopedSignalReadiness(None)
    routes, expected = {method: []}, {}
    spec = dict(methods=[method], max_new_q3_per_method={method: 'UNLIMITED'})

    def install(active_cases=cases):
        return runner.install_signal_ready(None, dict(cases=active_cases), tmp_path, rows, routes, expected, spec, (),
            final=False, publish=lambda candidates, *_: published.extend(candidates), readiness=readiness)

    assert install() == {method}
    assert (seen, published) == (['first', 'retry'], ['first'])
    assert rows['retry']['preparation_hold'] == 'incomplete receipt'
    (signals/'late.json').touch()
    assert install() == {method}
    assert (seen, published) == (['first', 'retry', 'late', 'retry'], ['first', 'late', 'retry'])
    assert install() == set()
    # A changed case plan can refer to an input already present on disk.
    added = dict(id='added', method=method, rounds=[dict(id='shared')])
    rows['added'] = dict(ready=False, M=0)
    assert install([*cases, added]) == {method}
    assert published[-1] == 'added'


@pytest.mark.parametrize('fallback', [False, True])
def test_pbs_price_readiness_uses_priority_as_order_without_excluding_ready_cases(tmp_path, monkeypatch, fallback):
    from types import SimpleNamespace
    import run_rpe_hchain_round as runner

    method = 'FULL_PF'
    cases = [dict(id=cid, method=method) for cid in ('later', 'first', 'waiting')]
    plan = dict(cases=cases, exploration_priority=dict(first=0, waiting=0, later=1))
    spec = dict(methods=[method], max_new_q3_per_method={method: 'UNLIMITED'})
    rows = {c['id']: dict(ready=False, M=0) for c in cases}
    routes, expected = {method: []}, {}
    monkeypatch.setenv('RPE_PBS_INDEPENDENT_PREPARATION', '1')

    def batch(probe, run, methods, installed, require_all):
        assert 'exploration_priority' not in probe
        assert not require_all
        if fallback and len(probe['cases']) > 1:
            raise OSError('fixture: try each candidate separately')
        return dict(probe, cases=[c for c in probe['cases'] if c['id'] != 'waiting'])

    provider = SimpleNamespace(ready_batch=batch, price_models=lambda *args, **kwargs: ({}, {}),
                               select_cases=lambda plan, cases: dict(plan, cases=cases))
    monkeypatch.setattr(runner, 'prepared_case', lambda _, run, bound, case, models, **kwargs:
                        ([dict(unit_price_RZ='1')], dict(signal_packet='signal'), case['id']))
    assert runner.install_ready(provider, plan, tmp_path, rows, routes, expected, spec, final=False) == {method}
    assert routes[method] == ['first', 'later']
    assert not rows['waiting']['ready']


def _prepared_item(run, document, *, inline):
    raw = json.dumps(document, sort_keys=inline).encode('utf-8')
    sha = hashlib.sha256(raw).hexdigest()
    if inline:
        return dict(sha256=sha, json=raw.decode('utf-8'))
    path = Path(run)/'distributed/artifacts'/sha[:2]/sha
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)
    return dict(sha256=sha)


def _priced_route(run, cid, *, owner, signal, delta=2, inline=True, extra=None):
    configuration = dict(spec=dict(delta_pf=optimizer.enc(delta), M=0),
                         rounds=[dict(m=0, q_PF=1, R_outer=1, actual_delta_pf=0.1)])
    rounds = [dict(m=0, q=1, R_outer=1, signal=dict(raw=[signal, 0.25]),
                   signal_diagnostics=dict(spread=signal))]
    packet = dict(run_id=owner, scope_owner=owner, kind='fixture', methods={'Full PF': rounds})
    items = dict(configuration=_prepared_item(run, configuration, inline=inline),
                 signal_packet=_prepared_item(run, packet, inline=inline), **(extra or {}))
    return dict(configuration_ids=[cid], configurations={cid: items})


@pytest.mark.parametrize('inline', [True, False])
def test_prices_apply_to_an_earlier_owner_route_with_the_same_circuits(tmp_path, inline):
    import run_rpe_hchain_round as runner

    priced = _priced_route(tmp_path, 'a', owner='current', signal=0.5, inline=inline)
    assert runner.same_priced_circuits(tmp_path, 'a', priced, priced)
    history = _priced_route(tmp_path, 'a', owner='earlier', signal=0.5 + 2 ** -52, inline=not inline)
    assert history['configurations']['a']['signal_packet'] != priced['configurations']['a']['signal_packet']
    assert runner.same_priced_circuits(tmp_path, 'a', priced, history)
    changed = _priced_route(tmp_path, 'a', owner='earlier', signal=0.5, delta=2 + 2 ** -51, inline=not inline)
    assert not runner.same_priced_circuits(tmp_path, 'a', priced, changed)
    rounds = _priced_route(tmp_path, 'a', owner='earlier', signal=0.5, inline=not inline)
    packet = runner._prepared_document(tmp_path, rounds['configurations']['a']['signal_packet'])
    packet['methods']['Full PF'][0]['q'] = 2
    rounds['configurations']['a']['signal_packet'] = _prepared_item(tmp_path, packet, inline=not inline)
    assert not runner.same_priced_circuits(tmp_path, 'a', priced, rounds)
    pinned = _priced_route(tmp_path, 'a', owner='earlier', signal=0.5, extra=dict(registered_prices=dict(sha256='x')))
    assert not runner.same_priced_circuits(tmp_path, 'a', priced, pinned)
    forged = _priced_route(tmp_path, 'a', owner='earlier', signal=0.75, inline=True)
    forged['configurations']['a']['signal_packet']['sha256'] = '0' * 64
    with pytest.raises(ValueError, match='differ from their hash'):
        runner.same_priced_circuits(tmp_path, 'a', priced, forged)


@pytest.mark.parametrize('inline', [True, False])
def test_same_binary64_requested_step_still_requires_the_exact_physical_rounds(tmp_path, inline):
    import run_rpe_hchain_round as runner

    current = _priced_route(tmp_path, 'a', owner='current', signal=0.5, inline=inline)
    history = _priced_route(tmp_path, 'a', owner='earlier', signal=0.5, inline=not inline,
                            delta=2 + Fraction(1, 2**53))
    assert runner.same_priced_circuits(tmp_path, 'a', current, history)
    bundle = history['configurations']['a']
    config = runner._prepared_document(tmp_path, bundle['configuration'])
    for change in (dict(actual_delta_pf=math.nextafter(0.1, 1)), dict(q_PF=2), dict(R_outer=2)):
        different = dict(config, rounds=[dict(config['rounds'][0], **change)])
        bundle['configuration'] = _prepared_item(tmp_path, different, inline=not inline)
        assert not runner.same_priced_circuits(tmp_path, 'a', current, history)


def test_price_install_accepts_history_route_and_logs_real_holds(tmp_path, monkeypatch):
    import run_rpe_hchain_round as runner

    method = 'PR_DF'
    cases = [dict(id=cid, method=method) for cid in ('history', 'changed', 'nonpositive')]
    plan = dict(cases=cases, exploratory_price_cases=[case['id'] for case in cases])
    spec = dict(methods=[method], max_new_q3_per_method={method: 'UNLIMITED'})
    rows = {case['id']: dict(ready=True, M=0, prices=None) for case in cases}
    rows['history']['preparation_hold'] = 'Prepared prices and accepted Q3 use different signals'
    routes = {method: [prepared(tmp_path, cid, owner='earlier', raw_real=0.5 + 2 ** -52,
                                requested_step=step, price_independent=True)
                       for cid, step in [('history', 2 + Fraction(1, 2**53)), ('changed', 3), ('nonpositive', 2)]]}
    expected = {case['id']: dict(M=0) for case in cases}
    logged = []
    monkeypatch.setattr(runner, 'install_signal_ready', lambda *args, **kwargs: set())

    def priced_case(provider, run, bound, case, models, **kwargs):
        if case['id'] == 'nonpositive':
            raise ValueError('Nonpositive H-chain price prediction at 1/X')
        route = prepared(run, case['id'], owner='current', raw_real=0.5, requested_step=2)
        registry = json.loads(route['configurations'][case['id']]['registered_prices']['json'])
        return registry['methods']['PR-DF']['axes'], dict(signal_packet='current'), route

    monkeypatch.setattr(runner, 'prepared_case', priced_case)
    provider = SimpleNamespace(ready_batch=lambda probe, *args, **kwargs: probe,
                               price_models=lambda *args, **kwargs: ({}, {}),
                               select_cases=lambda plan, cases: dict(plan, cases=cases))
    assert runner.install_ready(provider, plan, tmp_path, rows, routes, expected, spec, final=False,
                                log=lambda **event: logged.append(event)) == {method}
    assert rows['history']['prices'] == [10, 10] and 'preparation_hold' not in rows['history']
    assert routes[method][0]['scope_owner'] == 'earlier' and len(routes[method]) == 3
    assert rows['changed']['prices'] is None and rows['nonpositive']['prices'] is None
    assert rows['changed']['preparation_hold'] == 'Prepared prices and accepted Q3 use different signals'
    assert logged == [dict(event='HCHAIN_PRICE_INSTALL_HOLDS', candidates=2, reasons={
        'CIRCUIT_MISMATCH': 1, 'NONPOSITIVE_PRICE': 1}, examples={
        'CIRCUIT_MISMATCH': {'changed': 'Prepared prices and accepted Q3 use different signals'},
        'NONPOSITIVE_PRICE': {'nonpositive': 'Nonpositive H-chain price prediction at 1/X'}}, changed_holds={
        'changed': 'Prepared prices and accepted Q3 use different signals',
        'nonpositive': 'Nonpositive H-chain price prediction at 1/X'})]


def test_price_model_move_preserves_evidence_and_explains_each_rejection(tmp_path, monkeypatch):
    from copy import deepcopy
    import run_rpe_hchain_round as runner
    from trottertracks.rpe_hchain_prices import price_axes

    method = 'FULL_PF'
    key = ('FULL', 'formula', 1, Fraction(1), None)
    cell = dict(id='cell', m=0, actual_step=1, q=1, R_outer=1)
    case = dict(id='candidate', method=method, rounds=[cell])
    plan = dict(cases=[case], adaptive_price_calibration=True, designs=[])
    spec = dict(methods=[method], max_new_q3_per_method={method: 'UNLIMITED'})
    prices = tmp_path/'prices'
    prices.mkdir()
    receipt = prices/'cell-0.json'
    raw = b'{"owner":"original","binding":"binding","rz":3}'
    receipt.write_bytes(raw)
    checksum = hashlib.sha256(raw).hexdigest()

    def model(path):
        source = [dict(path=str(path), sha256=checksum)]
        return dict(direct={'cell': dict(price=3, source=source)},
                    estimate=dict(design_source={'maximum_direct_q': 32},
                                  coefficients={'one': 3}, domain=dict(axis='X', binding='binding',
                                  actual_step=1, source='fixed', compiler='compiler'),
                                  calibration=[dict(cell_id='cell', source=deepcopy(source))]),
                    holdout=dict(observed=3, source=deepcopy(source)))

    saved = model(Path('/ended/part/prices/cell-0.json'))
    current = model(receipt)
    models = tmp_path/'price_models'
    models.mkdir()
    paths = {}
    for axis in ('X', 'Y'):
        path = models/(axis+'.json')
        write(path, saved)
        paths[axis] = path.read_bytes()
    diagnoses = {}
    fitted = {(key, axis): current for axis in ('X', 'Y')}
    provider = SimpleNamespace(ready_batch=lambda *args, **kwargs: plan, exact=Fraction, enc=str,
        read=lambda p: json.loads(p.read_text()), digest=lambda k: 'X' if k.endswith("'X')") else 'Y',
        group_key=lambda cell: key, price_models=lambda *a, **kw: (deepcopy(fitted), diagnoses))
    admitted = []
    def prepare(provider, run, plan, case, models, **kwargs):
        axes = price_axes(provider, run, case, models, plan=plan)
        admitted.extend(axes)
        return axes, {'signal_packet': 'signal'}, {}
    monkeypatch.setattr(runner, 'prepared_case', prepare)

    def install():
        events = []
        row = {'ready': False, 'M': 0}
        changed = runner.install_ready(provider, plan, tmp_path, {case['id']: row},
                                       {method: []}, {}, spec, final=False, log=lambda **kw: events.append(kw))
        return changed, row, events

    assert install()[0] == {method}
    assert all(a['price_evidence'] == [dict(path=str(receipt), sha256=checksum)] for a in admitted)
    registered = deepcopy(admitted)
    for entry in registered:
        entry['price_evidence'] = saved['direct']['cell']['source']
    assert price_axes(provider, tmp_path, case, fitted, plan=plan, registered_axes=registered) == registered
    for change in (lambda v: v['estimate']['coefficients'].update(one=4),
                   lambda v: v['estimate']['domain'].update(actual_step=True),
                   lambda v: v['estimate']['domain'].update(actual_step=2),
                   lambda v: v['estimate']['domain'].update(binding='other'),
                   lambda v: v['estimate']['domain'].update(source='other'),
                   lambda v: v['estimate']['domain'].update(axis='Y'),
                   lambda v: v['estimate']['domain'].update(compiler='other'),
                   lambda v: v['estimate']['calibration'][0].update(cell_id='other'),
                   lambda v: v['holdout'].update(observed=2),
                   lambda v: v['direct']['cell']['source'][0].update(sha256='0'*64),
                   lambda v: v['direct']['cell']['source'][0].update(path=str(prices/'cell-1.json'))):
        bad = deepcopy(current)
        change(bad)
        fitted[key, 'X'] = bad
        changed, row, events = install()
        assert not changed and 'differs from the validated' in row['preparation_hold']
        assert events[0]['reasons'] == {'MODEL_MISMATCH': 1}
    fitted[key, 'X'] = current
    receipt.write_bytes(raw.replace(b'original', b'newowner'))
    assert install()[2][0]['reasons'] == {'MODEL_MISMATCH': 1}
    receipt.write_bytes(raw)
    fitted.pop((key, 'X'))
    diagnoses[str((key, 'X'))] = 'holdout step differs'
    _, row, events = install()
    assert row['preparation_hold'] == 'holdout step differs'
    assert events[0]['reasons'] == {'CALIBRATION_UNAVAILABLE': 1}
    assert all((models/(axis+'.json')).read_bytes() == original for axis, original in paths.items())


def test_price_hold_counts_include_all_kinds_and_bound_examples(tmp_path, monkeypatch):
    import run_rpe_hchain_round as runner
    import subprocess

    failures = [OSError('stale'), KeyError('input'), subprocess.CalledProcessError(2, 'provider'),
                ValueError('Prepared prices and accepted Q3 use different signals'),
                ValueError('H-chain price missing at 2/X'), ValueError('malformed')]
    failures.extend(runner.PriceModelHold(kind, 'x'*160 + kind)
                    for kind in ('MODEL_UNAVAILABLE', 'MODEL_EVIDENCE_UNAVAILABLE', 'MODEL_MISMATCH'))
    failures.extend(ValueError(f'Nonpositive H-chain price prediction at {i}/X') for i in range(18))
    method = 'FULL_PF'
    cases = [dict(id=str(i), method=method) for i in range(len(failures))]
    plan = dict(cases=cases)
    spec = dict(methods=[method], max_new_q3_per_method={method: 'UNLIMITED'})
    def fail(provider, run, plan, case, *args, **kwargs):
        raise failures[int(case['id'])]
    monkeypatch.setattr(runner, 'prepared_case', fail)
    provider = SimpleNamespace(ready_batch=lambda *a, **kw: plan, price_models=lambda *a, **kw: ({}, {}))
    rows = {c['id']: dict(ready=False) for c in cases}
    events = []
    for _ in range(2):
        assert not runner.install_ready(provider, plan, tmp_path, rows, {method: []}, {}, spec,
                                        final=False, log=lambda **kw: events.append(kw))
    for event in events:
        assert sum(event['reasons'].values()) == event['candidates'] == len(cases)
        assert len(event['reasons']) == 10 and event['reasons']['NONPOSITIVE_PRICE'] == 18
        assert set(event['examples']) == set(event['reasons'])
        assert max(map(len, event['examples'].values())) == 3
    assert events[1]['changed_holds'] == {}


def test_nonpositive_price_waits_for_complete_exact_receipts_or_changed_model(tmp_path, monkeypatch):
    from trottertracks import rpe_hchain_prices as prices

    cell = dict(id='fixed', m=12, q=4096, R_outer=1002, actual_step='1/10')
    group = ('PR', '4th(m5_best)', 1, Fraction(1, 10), 2)
    estimate = dict(domain=dict(route=dict(actual_step='1/10')),
                    features=['one'], coefficients={'one': dict(numerator=-1, denominator=1)})
    models = {(group, axis): dict(estimate=estimate, direct={}) for axis in ('X', 'Y')}
    case = dict(rounds=[cell])
    plan = {'owner': 'fixed'}
    predicted = []
    predict = prices.linear.predict

    def track(*args):
        predicted.append(1)
        return predict(*args)

    def receipt_counts(plan, expected, path, index):
        assert plan['owner'] == 'fixed' and expected == cell
        return json.loads(path.read_bytes())

    provider = SimpleNamespace(group_key=lambda cell: group, path_count=lambda plan, cell: 2,
                               receipt_counts=receipt_counts, enc=str, sha=lambda path: 'verified',
                               digest=lambda contents: 'estimate')
    monkeypatch.setattr(prices.linear, 'predict', track)
    held = {}
    for _ in range(2):
        with pytest.raises(ValueError, match='Nonpositive H-chain price prediction at 12/X'):
            prices.price_axes(provider, tmp_path, case, models, plan=plan, nonpositive=held)
    assert len(predicted) == 1
    receipts = tmp_path/'prices'
    receipts.mkdir()
    write(receipts/'fixed-0.json', {'X': 10, 'Y': 16})
    with pytest.raises(ValueError, match='Nonpositive H-chain price prediction at 12/X'):
        prices.price_axes(provider, tmp_path, case, models, plan=plan, nonpositive=held)
    write(receipts/'fixed-1.json', {'X': 12, 'Y': 18})
    recovered = prices.price_axes(provider, tmp_path, case, models, plan=plan, nonpositive=held)
    assert [row['unit_price_RZ'] for row in recovered] == ['11', '17']
    assert {row['kind'] for row in recovered} == {'DIRECT_COMPILED_RZ'}
    assert all(len(row['price_evidence']) == 2 for row in recovered)
    changed = dict(estimate, coefficients={'one': dict(numerator=3, denominator=1)})
    models[group, 'X'] = dict(estimate=changed, direct={})
    updated = prices.price_axes(provider, tmp_path, case, models, plan=plan, nonpositive=held)
    assert updated[0]['unit_price_RZ'] == '3'
    assert updated[0]['kind'] == 'CONDITIONAL_COMPILED_PRICE_MODEL'


def test_registered_price_source_survives_new_receipts_and_resume(tmp_path, monkeypatch):
    from trottertracks import rpe_hchain_prices as prices

    cell = dict(id='fixed', m=0, q=64, R_outer=4, actual_step='1')
    case = dict(id='candidate', method='PR_DF', rounds=[cell])
    plan = dict(owner='fixed', target=-1, binding={}, compiler='fixed',
                scope=dict(system='H2', M=0))
    estimate = dict(domain=dict(route=dict(actual_step='1')),
                    features=['one'], coefficients={'one': dict(numerator=-1, denominator=1)})
    models = {('group', axis): dict(estimate=estimate, direct={}) for axis in ('X', 'Y')}
    provider = SimpleNamespace(group_key=lambda _: 'group', path_count=lambda *args: 1,
                               receipt_counts=lambda p, c, path, i: json.loads(path.read_bytes()),
                               enc=str, sha=lambda path: 'verified')
    provider.read = lambda path: json.loads(path.read_bytes())

    def retain(path, value):
        if path.exists():
            assert provider.read(path) == value
        else:
            write(path, value)

    provider.retain = retain
    folder = tmp_path/'cases'/'candidate'
    folder.mkdir(parents=True)
    entry = dict(configuration_id='candidate', configuration=str(folder/'CONFIGURATION.json'),
                 configuration_sha256='configuration', signal_packet_sha256='signal')
    monkeypatch.setattr(hchain, 'prepared_signal_inputs', lambda *args: entry)
    monkeypatch.setattr(hchain, 'prepared_route', lambda *args, **kwargs: {})
    matched = {'fixed': dict(path=str(tmp_path/'matched_price_models'/'probe'/'initial.decision.json'),
                            sha256='verified', models={axis: dict(features=['one'], coefficients={
                                'one': dict(numerator=8, denominator=1)}) for axis in ('X', 'Y')})}
    def prepare(**options):
        return hchain.prepared_case(provider, tmp_path, plan, case, models, interpreter=sys.executable,
                                    common_prices=True, **options)[0]

    registered = prepare(matched_recovery=matched)
    original = (folder/'REGISTERED_PRICES.json').read_bytes()
    receipts = tmp_path/'prices'
    receipts.mkdir()
    write(receipts/'fixed-0.json', {'X': 12, 'Y': 13})
    held = {}
    with pytest.raises(ValueError, match='Nonpositive H-chain price prediction'):
        prepare(nonpositive=held)
    assert prepare(nonpositive=held, matched_recovery=matched) == registered
    assert (folder/'REGISTERED_PRICES.json').read_bytes() == original
    direct = prices.price_axes(provider, tmp_path, case, models, plan=plan)
    assert prices.price_axes(provider, tmp_path, case, models, plan=plan,
                            matched_recovery=matched, registered_axes=direct) == direct


def test_scoped_route_snapshot_preserves_order_and_job_identity(tmp_path):
    ex = optimizer.Executor.__new__(optimizer.Executor)
    ex.method, ex.run_dir, ex.contract = 'FULL_PF', tmp_path, 'fixture'
    ex.pf_template_reader = None
    first = dict(kind='hchain_scoped_q3', configuration_ids=['a'])
    duplicate = dict(first, price_independent=True, configurations={'a': {'signal': {'sha256': 'test'}}})
    fallback = dict(kind='fixture', configuration_ids='*')
    proposal = dict(configuration_id='a', vector=(1, 1))
    rules = [first, duplicate]
    ex.routes = {ex.method: rules}
    original_job = ex.job_dir(proposal)
    snapshot = optimizer.snapshot_q3_routes(rules)
    rules.reverse()
    ex.routes = {ex.method: snapshot}
    assert ex.route('a') is first and ex.job_dir(proposal) == original_job
    assert ex.route('b') is None
    ex.routes = {ex.method: optimizer.prepend_q3_routes(optimizer.snapshot_q3_routes([duplicate]), snapshot)}
    assert ex.route('a') is duplicate and ex.job_dir(proposal) != original_job
    ex.routes = {ex.method: optimizer.prepend_q3_routes([fallback], snapshot)}
    assert ex.route('a') is fallback and ex.route('b') is fallback


def test_shared_signal_receipt_keeps_exact_route_and_rechecks_changed_file(tmp_path, monkeypatch):
    method = 'FULL_PF'
    cell = dict(id='same-cell', m=0, q=1, R_outer=1, actual_step=0.1)
    case = dict(id='a', method=method, formula='2nd', prefix=4, width_over_h=1, rounds=[cell])
    plan = dict(owner='fixture', binding=dict(system='H8', rank=28), scope=dict(M=0, h=0.1),
                compiler='test', target=-1.0)
    folder = tmp_path/'signals'
    folder.mkdir()
    receipt = folder/'same-cell.json'
    original = dict(owner=plan['owner'], candidate=cell, signal=dict(raw=dict(real=0.2, imag=0.3)))
    write(receipt, original)
    reads = []

    def read(path):
        reads.append(path)
        return json.loads(path.read_bytes())

    def retain(path, data):
        if path.exists():
            assert read(path) == data
        else:
            write(path, data)

    provider = SimpleNamespace(read=read, retain=retain, sha=lambda p: hashlib.sha256(p.read_bytes()).hexdigest())
    baseline = hchain.prepared_signal_inputs(provider, tmp_path, plan, case)
    old_route = hchain.prepared_route(baseline, None, owner=plan['owner'], target=plan['target'],
                                     binding=plan['binding'], interpreter=sys.executable)
    reads.clear()
    checks = []
    verify = hchain.verify_signal_input

    def validate(raw, cell, *args):
        checks.append(cell)
        return verify(raw, cell, *args)

    monkeypatch.setattr(hchain, 'verify_signal_input', validate)
    cache = hchain.ScopedSignalInputCache(provider)
    assert hchain.prepared_signals(provider, tmp_path, plan, case, interpreter=sys.executable,
                                   signal_cache=cache) == (baseline, old_route)
    hchain.prepared_signals(provider, tmp_path, plan, dict(case, id='b'), interpreter=sys.executable,
                           signal_cache=cache)
    assert reads == [receipt]
    assert checks == [cell]
    with pytest.raises(ValueError, match='differs from the selected round'):
        hchain.prepared_signals(provider, tmp_path, plan, dict(case, id='bad', rounds=[dict(cell, actual_step=0.2)]),
                                interpreter=sys.executable, signal_cache=cache)

    identities = []
    identify = hchain.INPUTS.ArtifactCache._identity

    def observed_identity(path):
        identities.append(path)
        return identify(path)

    monkeypatch.setattr(hchain.INPUTS.ArtifactCache, '_identity', staticmethod(observed_identity))
    with cache.published_scan():
        assert hchain.prepared_signals(provider, tmp_path, plan, case, interpreter=sys.executable,
                                       signal_cache=cache) == (baseline, old_route)
        hchain.prepared_signals(provider, tmp_path, plan, dict(case, id='b'), interpreter=sys.executable,
                                signal_cache=cache)
    assert identities == [receipt]
    replacement = folder/'replacement.json'
    write(replacement, dict(original, owner='different'))
    replacement.replace(receipt)
    with cache.published_scan(), pytest.raises(ValueError, match='different physical schedule'):
        hchain.prepared_signals(provider, tmp_path, plan, case, interpreter=sys.executable, signal_cache=cache)
    assert reads == [receipt, receipt]


@pytest.mark.parametrize(('residual','allowance','reason'), [
    (None, None, None),
    (1e-9, 1e-9, None),
    (2e-8, None, 'Missing independently measured signal closure'),
    (2e-8, 1e-11, 'Inconsistent independently measured signal closure'),
    (2e-8, 2e-8, 'Scoped Q3 requires a provider-bound allowance'),
])
def test_scoped_signal_admission_holds_bad_declared_closure(tmp_path, residual, allowance, reason):
    from run_rpe_hchain_round import install_signal_ready

    method = 'PR_DF'
    cell = dict(id='cell', m=0, q=1, R_outer=30, actual_step=0.1)
    case = dict(id='case', method=method, formula='2nd', prefix=4, width_over_h=1, rounds=[cell])
    plan = dict(cases=[case], owner='fixture', binding=dict(system='H8', rank=28),
                scope=dict(M=0, h=0.1), compiler='test', target=-1.0)
    raw = dict(owner=plan['owner'], candidate=cell, signal=dict(raw=dict(real=0.2, imag=0.3)))
    if residual is not None:
        raw.update(raw_corrected_independent_propagation=True, numerical=dict(closure=residual))
    if allowance is not None:
        raw['signal']['allowance_evidence'] = dict(raw_corrected_vector_closure=allowance)
    folder = tmp_path/'signals'
    folder.mkdir()
    write(folder/'cell.json', raw)
    provider = SimpleNamespace(read=lambda p: json.loads(p.read_bytes()), retain=write,
                               sha=lambda p: hashlib.sha256(p.read_bytes()).hexdigest())
    rows, routes, expected = {'case': dict(ready=False, M=0)}, {method: []}, {}
    spec = dict(methods=[method], max_new_q3_per_method={method: 'UNLIMITED'})
    changed = install_signal_ready(provider, plan, tmp_path, rows, routes, expected, spec, (), final=False)
    if reason:
        assert not changed and not routes[method] and not expected
        assert not rows['case']['ready'] and reason in rows['case']['preparation_hold']
        assert not (tmp_path/'cases').exists()
    else:
        status = 'UNMEASURED' if residual is None else 'WITHIN_STRICT_TOLERANCE'
        assert changed == {method} and rows['case']['ready'] and len(routes[method]) == 1
        assert rows['case']['signal_closure']['0'] == dict(status=status, residual=residual)


def test_h4_raw_signal_uses_normal_scoped_q3_and_resume(tmp_path, monkeypatch):
    from run_rpe_hchain_preparation import preparation_request, run as prepare
    from run_rpe_hchain_round import candidate, install_signal_ready
    from run_rpe_method_optimizer import resume_input
    from test_pr_df_candidate_signal_jobs import ExploratoryRawSignalTests as fixture
    from test_rpe_large_shot_bounds import FIXTURE
    from trottertracks import pr_df_descriptor_extension as descriptor
    from trottertracks import pr_rpe_signal_provider as raw_provider, rpe_scaled_shots as scaled
    from trottertracks.rpe_h4_raw_inputs import REQUEST_INDEX, exploratory_plan
    from trottertracks.rpe_hchain_scope import verify_startup_contract
    from trottertracks.rpe_q3_evaluation import BOUNDED

    context = fixture.artificial_context()
    job = fixture.artificial_job(context, 1, '2nd')
    physical = job['physical_context']['physical_candidate']
    cell = dict(physical, m=0, actual_step=physical['delta'])
    binding = context.binding
    case = dict(id='case', method='PR_DF', formula='2nd', prefix=1, width_over_h=1,
                rounds=[cell], kappa=1, K=2)
    plan = dict(cases=[case], owner='fixture', binding=binding,
                provider_contract=dict(system='H4', rank=binding['rank'],
                                       packages=dict(numpy='1.26.4', qiskit='fixture')),
                scope=dict(system='H4', M=0, h=.11), compiler='fixture', target=-1.0)
    source = dict(commit='a'*40, path='fixed/DF_SIGNAL_REQUEST.json')
    with pytest.raises(ValueError, match='cover exactly'):
        exploratory_plan(plan, {})
    plan, index = exploratory_plan(plan, {cell['id']: source})
    context.target, context.compiler, context.cases = plan['target'], plan['compiler'], plan['cases']
    provider = SimpleNamespace(read=lambda p: json.loads(p.read_bytes()), retain=write, write=write,
                               sha=lambda p: hashlib.sha256(p.read_bytes()).hexdigest(),
                               startup=lambda *_: context, __file__=__file__)
    configuration = dict(id=job['B_configuration_id'],
                         spec=dict(binding=binding, L_D=1, split=job['physical_context']['split']))
    frozen = dict(configuration=configuration, plan=dict(configuration_id=configuration['id'],
                  rounds=[dict(m=0, job=job, decision='REQUEST')]))
    monkeypatch.setattr(descriptor, 'read', lambda root, loc: {source['path']: frozen}[loc['path']])
    def load_context(root, config, tail, numerical_provider, *, path_for):
        assert config == configuration and numerical_provider is raw_provider and tail is None
        assert path_for('/old/site/H4_tol_snapshot.npz') == tmp_path/'H4_tol_snapshot.npz'
        return context
    monkeypatch.setattr(descriptor, 'context', load_context)
    assets = dict(files={REQUEST_INDEX: write(tmp_path/REQUEST_INDEX, index)})
    spec = dict(methods=['PR_DF'], max_new_q3_per_method={'PR_DF': 'UNLIMITED'})
    verify_startup_contract(dict(exploratory_cost=True, assets=assets), plan, {})
    with pytest.raises(ValueError, match='require a scoped exploratory run'):
        verify_startup_contract({}, plan, {})
    with pytest.raises(ValueError, match='binds new PR-DF requests'):
        verify_startup_contract(dict(exploratory_cost=True, assets=assets, adaptive_kappa=True), plan, {})
    plan['signal_backend'] = dict(mode='auto', spectral_tail=False)
    targets = [(cell['id'], 0)]
    package = preparation_request(plan, 'fixed', 'signal', targets, source={}, assets=assets)
    assert 'src/trottertracks/rpe_h4_raw_inputs.py' in package['preparation']['required_adapter_files']
    assert 'src/trottertracks/rpe_hchain_signal.py' in package['preparation']['required_adapter_files']
    prepare(plan, 'signal', targets, tmp_path, tmp_path, provider)
    signal_path = tmp_path/'signals'/(cell['id']+'.json')
    raw = provider.read(signal_path)
    raw['signal_diagnostics'] = dict(maximum_head_unitarity=2e-9, head_unitarity_exceeds_tolerance=True)
    signal_sha = write(signal_path, raw)
    with pytest.raises(ValueError, match='differs from the fixed scoped cell'):
        raw_provider.scoped_exploratory_signal(context, job, dict(cell, actual_step=.12))

    def install(selected_plan=plan):
        rows, routes, expected = {'case': candidate(plan, case)}, {'PR_DF': []}, {}
        changed = install_signal_ready(provider, selected_plan, tmp_path, rows, routes, expected, spec, (), final=False)
        return changed, rows['case'], routes['PR_DF'], expected

    changed, rejected, _, _ = install(dict(plan, provider_contract=None))
    assert not changed and 'Invalid H4 exploratory raw signal receipt' in rejected['preparation_hold']
    changed, row, [route], expected = install()
    assert changed == {'PR_DF'}
    assert row['signal_closure'] == {'0': dict(status='UNMEASURED', residual=None)}
    request = dict(request_id='fixture', configuration_id='case', method='PR_DF', route=route,
                   N_X=[1], N_Y=[1], cost=None, expected=dict(expected['case'], configuration_id='case'),
                   origin=dict(kind=scaled.RULE, M=0),
                   execution_profile=dict(q3_evaluation_policy=BOUNDED))
    _, [retained], _, _, _, source, _ = hchain.request_inputs(request)
    assert retained['signal'] == raw['signal']
    assert retained['signal_diagnostics'] == raw['signal_diagnostics']
    assert source['signal_packet_sha256'] == route['configurations']['case']['signal_packet']['sha256']
    if (FIXTURE/'src/trottertracks/rpe_total_risk.py').is_file():
        request['route'] = dict(route, view=str(FIXTURE))
        output = tmp_path/'q3'
        output.mkdir()
        request_file = tmp_path/'REQUEST.json'
        write(request_file, request)
        command = [sys.executable, '-B', str(ROOT/'scripts/run_rpe_optimizer_q3_job.py'),
                   '--request', str(request_file), '--output', str(output), '--mode']
        subprocess.run([*command, 'dry-check'], check=True, timeout=30)
        assert json.loads((output/'DRY_CHECK.json').read_bytes())['status'] == 'DRY_CHECK_PASS'
        subprocess.run([*command, 'execute'], check=True, timeout=30)
        first_outcome = (output/'OUTCOME.json').read_bytes()
        subprocess.run([*command, 'collect'], check=True, timeout=30)
        assert (output/'OUTCOME.json').read_bytes() == first_outcome

    # Independently exercise a qualifying MSE result so this fixture always
    # verifies the final-confirmation output as well as adapter collection.
    tau = Fraction(scaled.EPSILON)**2
    search = dict(scaled_shots=dict(M=[0], grid=dict(min_k=0, max_k=0, divisor=1),
                  compare_paper=False), exploratory_cost=True)
    accepted = {}
    result = scaled.run('PR_DF', [row], accepted, optimizer.FixtureBackend(lambda *_: (tau/4, tau/2), tau),
                        search, tau, 1)
    [confirmation] = result['scaled_shots']['closure_validation_candidates']
    assert confirmation['rounds'] == row['signal_closure']
    assert confirmation['configuration_id'] == 'case'
    exported = tmp_path/'ROUND_RESULT.json'
    summary = optimizer.summarize_method('PR_DF', [row], result, accepted, tau)
    write(exported, dict(methods={'PR_DF': {'resume_records': summary['resume_records']}}))
    _, resumed, [restored_route], _ = install()
    assert restored_route == route
    assert provider.sha(signal_path) == signal_sha
    recovered = optimizer.ingest({}, [resumed], resume_input([exported]))
    resumed_result = scaled.run('PR_DF', [resumed], recovered, None, search, tau, 0)
    assert resumed_result['new_calls'] == 0
    assert resumed_result['scaled_shots']['closure_validation_candidates'] == [confirmation]
    restored = candidate(plan, case)
    hchain.install_history_route('case', 'PR_DF', route, 'fixture/REQUEST.json#signal_packet',
                                 restored, {'PR_DF': []}, {})
    assert restored['signal_closure'] == resumed['signal_closure']


@pytest.mark.parametrize("source_kind", ["configuration", "prototype"])
@pytest.mark.parametrize('formula,order', [('2nd', 2), ('4th', 4), ('4th(m5_best)', 2)])
def test_h4_adaptive_kappa_binds_a_new_pr_df_signal_request(tmp_path, monkeypatch, source_kind, formula, order):
    from h2_df import h2_df_schedule as schedule
    from run_rpe_hchain_preparation import StartupMismatch, run as prepare
    from run_rpe_hchain_round import batch_definition
    from test_pr_df_candidate_signal_jobs import ExploratoryRawSignalTests as fixture
    from trottertracks import pr_df_descriptor_extension as descriptor
    from trottertracks.rpe_h4_raw_inputs import REQUEST_INDEX, SCOPED_REQUEST, exploratory_plan
    from trottertracks.rpe_hchain_mapper import mapped_case
    from trottertracks.rpe_hchain_scope import verify_startup_contract

    context = fixture.artificial_context()
    binding = context.binding
    lam = context.tails[1]['lambda_R']
    physical = fixture.artificial_job(context, 1, '2nd')['physical_context']
    saved = dict(path='H4_context.json', sha256='b'*64)
    context.tails[1]['source'] = dict(index=descriptor.INDEX, context_sha256=saved['sha256'],
                                     selector=['prefixes', '1'])
    physical['split']['lambda_source'] = context.tails[1]['source']
    law = dict(physical['law'], source={'fixture': 'finite DF law'})
    config = dict(schema='PR_RPE_RMSE_V2', id='saved-configuration',
                  spec=dict(binding=binding, L_D=1, method='PR', split=physical['split'], law=law))
    locator = dict(commit='a'*40, path='fixed/CONFIGURATION.json')
    prefix_inputs = {'1': {source_kind: locator}}
    sources = {locator['path']: config, descriptor.INDEX['path']: dict(
        T20_reference_files={'H4': saved}, saved_inputs={'H4': dict(inputs={})})}
    reads = []
    monkeypatch.setattr(descriptor, 'read', lambda root, ref: sources[ref['path']])

    def context_for(root, configuration, tail, provider, *, path_for):
        reads.append(configuration['id'])
        assert tail is None
        if source_kind == 'configuration':
            assert configuration == config
        else:
            assert configuration['id'] != config['id']
            assert configuration['spec']['split']['lambda_source'] == context.tails[1]['source']
        return context

    monkeypatch.setattr(descriptor, 'context', context_for)
    context.compiler, context.target, context.lambdas = 'fixture', -.1, {1: lam}
    provider = SimpleNamespace(read=lambda p: json.loads(p.read_bytes()), write=write, retain=write,
                               sha=lambda p: hashlib.sha256(p.read_bytes()).hexdigest(),
                               rounds=schedule.rounds, digest=schedule.digest, startup=lambda *_: context,
                               __file__=__file__)
    setup = dict(owner='fixture', binding=binding, target=context.target, compiler=context.compiler,
                 provider_contract=dict(system='H4', rank=2, packages=dict(numpy='test', qiskit='test')),
                 scope=dict(system='H4', M=1, h=1.0, maximum_kappa=64), adaptive_kappa_mapper={'1': schedule.enc(lam)})
    family = dict(method='PR_DF', prefix=1, formula=formula, K=order, width_over_h=1)
    setup['cases'] = [mapped_case(setup, family, k, provider, setup['adaptive_kappa_mapper']) for k in (1, 2, 4)]
    plan, index = exploratory_plan(setup, {}, prefix_inputs=prefix_inputs)
    context.cases = setup['cases']
    assert plan['provider_contract']['h4_scoped_pr_df_requests'] is True and not index['requests']
    asset_path = tmp_path / REQUEST_INDEX
    assets = dict(controller_path=str(tmp_path), files={REQUEST_INDEX: write(asset_path, index),
                                                        saved['path']: saved['sha256']})
    settings = dict(exploratory_cost=True, adaptive_kappa=True, assets=assets, provider_root=ROOT,
                    provider_source={}, plan={'sha256': 'a'*64})
    verify_startup_contract(settings, plan, {})
    assert not reads
    write(asset_path, dict(index, binding={'system': 'H8'}))
    with pytest.raises(ValueError, match='differs from the fixed assets'):
        verify_startup_contract(settings, plan, {})
    assets['files'][REQUEST_INDEX] = write(asset_path, index)
    sources[locator['path']] = dict(config, spec=dict(config['spec'], law=dict(law, model='WRONG')))
    with pytest.raises(ValueError, match='fixed binding, law or lambda'):
        verify_startup_contract(settings, plan, {})
    sources[locator['path']] = config

    with pytest.raises(ValueError, match='exceeds the fixed PLAN limit'):
        mapped_case(plan, family, 65, provider, plan['adaptive_kappa_mapper'])
    kappa = Fraction(32) if formula == '4th(m5_best)' else Fraction(51, 10)
    adaptive = mapped_case(plan, family, kappa, provider, plan['adaptive_kappa_mapper'])
    fresh = adaptive['rounds'][1]
    assert fresh['id'] not in {c['id'] for seed in setup['cases'] for c in seed['rounds']}
    plan['adaptive_case_definitions'] = [adaptive]
    packets = {}
    executor = SimpleNamespace(artifact_cache=SimpleNamespace(put=packets.update))
    batch = [('signal', cell, 0) for cell in adaptive['rounds']]
    request = batch_definition(executor, plan, batch, settings, {'signal': 2})['request']
    packet = json.loads(base64.b64decode(packets[request['original_contract']['plan_sha256']]))
    assert packet['adaptive_cases'] == [adaptive]
    targets = [(cell['id'], 0) for cell in adaptive['rounds']]
    prepare(packet, 'signal', targets, tmp_path, tmp_path, provider, cpus=2)
    assert len(reads) == 1
    if source_kind == 'configuration':
        assert reads == ['saved-configuration']
    receipt = provider.read(tmp_path/'signals'/(fresh['id']+'.json'))
    assert receipt['scoped_request']['kind'] == SCOPED_REQUEST
    assert receipt['scoped_request']['prefix_configuration'] == (
        locator if source_kind == 'configuration' else {'binding_template': locator})
    assert receipt['candidate'] == fresh and receipt['signal_closure']['status'] == 'UNMEASURED'
    assert 'B_candidate_id' not in receipt
    _, route = hchain.prepared_signals(provider, tmp_path, plan, adaptive, interpreter=sys.executable)
    bundle = route['configurations'][adaptive['id']]
    packet_rows = json.loads(bundle['signal_packet']['json'])['methods']['PR-DF']
    assert packet_rows[1]['scoped_request'] == receipt['scoped_request']
    assert packet_rows[1]['signal'] == receipt['signal']

    from run_rpe_phase2_raw_closure import check
    provider.ROOT = ROOT
    req = dict(route=route, method='PR_DF', configuration_id=adaptive['id'], cost=None,
               expected=dict(configuration_id=adaptive['id']), N_X=[1, 1], N_Y=[1, 1])
    proof, = check(plan, adaptive, req, tmp_path, provider, [1])
    assert proof['strict']['status'] == 'WITHIN_STRICT_TOLERANCE'
    assert proof['physical_id'] == fresh['id']
    assert proof['expected'] == receipt['signal']['raw']
    if source_kind == 'configuration' and formula == '2nd':
        from run_rpe_phase2_screen import plan as screen_plan
        req['request_id'] = 'offline'
        job = tmp_path / 'jobs' / 'PR_DF' / 'mock'
        job.mkdir(parents=True)
        write(job / 'RESOLVED_REQUEST.json', req)
        write(job / 'OUTCOME.json', dict(request_id='offline', status='MODEL_BOUND_MEETS_ADOPTED_THRESHOLD',
              MSE_lower=0, MSE_upper=0, identity=hchain.request_inputs(req)[-1]))
        from run_rpe_phase1_screen_worker import execute
        from trottertracks.rpe_phase1_screening import plan_checks
        from trottertracks.rpe_phase2_candidate_reduction import PASS
        a = dict(status=PASS, N_X=[1,1], N_Y=[1,1], job='mock')
        jobs, _, _ = plan_checks({adaptive['id']:adaptive},
            [dict(configuration_id=adaptive['id'], allocations=[a])], {}, [],
            actions=['STRICT_CLOSURE'], paths=8, threshold=Fraction(1,4))
        action = jobs[0][1]
        from copy import deepcopy
        request = deepcopy(req)
        screen_packet = dict(action=action, request=request, plan=plan, case=adaptive,
                             outcome=json.loads((job/'OUTCOME.json').read_bytes()))
        monkeypatch.setitem(sys.modules, 'mock_provider', provider)
        plan['provider_contract']['worker_module'] = 'mock_provider'
        request['route']['provider_contract']['worker_module'] = 'mock_provider'
        measured = execute(screen_packet, ROOT/'tests', tmp_path, ROOT, tmp_path)
        assert set(measured['rounds']) == {'0','1'}
        assert measured['rounds']['1'] == proof
        del plan['provider_contract']['worker_module']
        index = tmp_path / 'jobs.jsonl'
        write(index, dict(method='PR_DF', job='mock', request_id='offline'))
        closure = tmp_path / 'closure.jsonl'
        write(closure, proof)
        args = SimpleNamespace(run=tmp_path, jobs=index, owner=plan['owner'], closure=closure,
                               prices=None, terminal=None)
        result, checks, tasks = screen_plan(args)
        assert not tasks and not result['incumbents'] and checks[0]['rounds'] == [0]
        first, = check(plan, adaptive, req, tmp_path, provider, [0])
        closure.write_text(json.dumps(proof) + '\n' + json.dumps(first))
        args.prices = tmp_path / 'prices.jsonl'
        args.prices.write_text('\n'.join(json.dumps(dict(owner=plan['owner'], physical_id=cell['id'],
            axis=ax, stage='P4', point=2, lo=1, hi=3, basis=dict(paths=8), source='fixture'))
            for cell in adaptive['rounds'] for ax in 'XY'))
        result, checks, tasks = screen_plan(args)
        assert not tasks and not checks
        assert result['incumbents']['PR_DF/1']['cost']['direct_upper'] == 12

    context.lambdas = {1: .5}
    with pytest.raises(StartupMismatch, match='adaptive_case'):
        prepare(packet, 'signal', targets, tmp_path, tmp_path, provider)
    seed = setup['cases'][0]
    with pytest.raises(ValueError, match='worker lambda differs'):
        prepare(dict(plan, cases=[seed]), 'signal', [(seed['rounds'][0]['id'], 0)], tmp_path, tmp_path, provider)


@pytest.mark.parametrize('formula', ['2nd', '4th'])
@pytest.mark.parametrize(('method', 'physical', 'prefix'), [('FULL_PF', 'FULL', 2), ('TRUNCATED_PF', 'B0I', 1)])
def test_h4_raw_pf_worker_reuses_the_fixed_signal_and_q3_intake(tmp_path, monkeypatch, method, physical, prefix, formula):
    from run_rpe_hchain_preparation import run as prepare
    from run_rpe_hchain_round import candidate, install_signal_ready
    from test_pr_df_candidate_signal_jobs import ExploratoryRawSignalTests as fixture
    from trottertracks import baseline_signal_numerics as pf, pf_pr_rpe_pipeline as pipeline
    from trottertracks import pr_df_descriptor_extension as descriptor
    from trottertracks.rpe_h4_raw_inputs import H4_B0I_SCALAR_SOURCE, exploratory_plan
    from trottertracks.rpe_q3_evaluation import EXPLORATORY_PF_RECIPE

    pr = fixture.artificial_context()
    saved = SimpleNamespace(state=pr.state, matrices=pr.matrices, ham=SimpleNamespace(constant=pr.constant))
    metadata = dict(prefixes={'1': dict(scalar=-.11)})
    ctx = pf.Context(ROOT, saved, pr.binding, metadata)
    cell = dict(id='cell', m=0, system='H4', method=physical, prefix=prefix, q=2,
                T=.11, actual_step=.055, R_outer=None, K=None, formula=formula)
    case = dict(id='case', method=method, prefix=prefix, formula=formula, width_over_h=1, rounds=[cell])
    plan = dict(owner='fixture', binding=pr.binding, scope=dict(system='H4', M=0, h=.11),
                target=-1.0, compiler='fixture', cases=[case],
                provider_contract=dict(system='H4', rank=2, packages=dict(numpy='1.26.4', qiskit='fixture')))
    plan, index = exploratory_plan(plan, {})
    assert index is None
    reference = dict(T=.11, binding=pr.binding, source={'fixture': 'reference'}, signal_difference=0.,
                     reference=dict(real=1., imag=0.), independent_reference=dict(real=1., imag=0.))
    strict = pf.evaluate(ctx, dict(domain=dict(reference=reference), physical_candidate=cell,
                                  comparison_method=method, structure=pipeline.structure(cell)),
                         reference, source={'fixture': 'strict'})
    assert strict['status'] == 'NUMERICAL_MEAN_AVAILABLE'
    startup = SimpleNamespace(binding=pr.binding, target=plan['target'], compiler=plan['compiler'], cases=[case])
    def read_scalar(root, locator):
        assert method == 'TRUNCATED_PF'
        assert locator['commit'] == H4_B0I_SCALAR_SOURCE and locator['selector'] == ['tail_coefficients', 'used_c_tail']
        return -.11
    monkeypatch.setattr(descriptor, 'read', read_scalar)
    def load_pf_context(root, binding, *, path_for):
        assert binding == pr.binding and path_for('/old/H4_tol_snapshot.npz') == tmp_path/'H4_tol_snapshot.npz'
        return saved, binding, dict(prefixes={'1': dict(scalar=.17)})
    monkeypatch.setattr(pf, 'load_shared_h4', load_pf_context)
    provider = SimpleNamespace(startup=lambda *_: startup, __file__=__file__, write=write,
                               retain=write, read=lambda p: json.loads(p.read_bytes()),
                               sha=lambda p: hashlib.sha256(p.read_bytes()).hexdigest())

    targets = [(cell['id'], 0)]
    prepare(plan, 'signal', targets, tmp_path, tmp_path/'legacy', provider)
    plan['signal_backend'] = dict(mode='auto', spectral_tail=False)
    prepare(plan, 'signal', targets, tmp_path, tmp_path, provider)
    round_result = provider.read(tmp_path/'signals'/'cell.json')
    assert round_result == provider.read(tmp_path/'legacy'/'signals'/'cell.json')
    assert round_result['recipe'] == EXPLORATORY_PF_RECIPE
    assert round_result['signal'] == {'raw': strict['signal']['raw']}
    assert 'signal_closure' not in round_result
    rows, routes, expected = {'case': candidate(plan, case)}, {method: []}, {}
    spec = dict(methods=[method], max_new_q3_per_method={method: 'UNLIMITED'})
    assert install_signal_ready(provider, plan, tmp_path, rows, routes, expected, spec, (), final=False) == {method}
    request = dict(method=method, route=routes[method][0], configuration_id='case',
                   cost=None, N_X=[1], N_Y=[1], expected=dict(expected['case'], configuration_id='case'))
    _, [retained], *_ = hchain.request_inputs(request)
    assert retained['signal'] == round_result['signal']

    from run_rpe_phase2_raw_closure import check
    provider.ROOT = ROOT
    proof, = check(plan, case, request, tmp_path, provider, [0])
    assert proof['strict']['status'] == 'WITHIN_STRICT_TOLERANCE'
    assert proof['expected'] == retained['signal']['raw']


@pytest.mark.parametrize('live_startup', [False, True])
def test_h4_shared_sparse_blocks_feed_pf_and_scoped_pr_q3(tmp_path, monkeypatch, live_startup):
    from copy import deepcopy
    from functools import partial

    import numpy as np
    from scipy.sparse import isspmatrix_csr
    from h46_new2_core import occupation_one_body
    from run_rpe_hchain_preparation import run as prepare
    from test_rpe_large_shot_bounds import FIXTURE
    from trottertracks import baseline_signal_numerics as pf, pr_df_descriptor_extension as descriptor
    from trottertracks import pr_rpe_signal_provider as pr
    from trottertracks import rpe_hchain_signal, rpe_hchain_signal_primitives
    from trottertracks.pf_pr_rpe_pipeline import structure
    from trottertracks.rpe_h4_raw_inputs import REQUEST_INDEX, exploratory_plan, H4_B0I_SCALAR_SOURCE
    from trottertracks.rpe_hchain_signal import EARLY_SIGNAL_STARTUP, LIVE_SIGNAL_STARTUP

    binding = dict(system='H4', rank=2)
    scope = dict(system='H4', M=0, h=.25, methods={})
    one_body = np.array([[.12, .08 + .09j], [.08 - .09j, -.05]])
    fragments = np.array([[[.36, -.17], [-.17, .1]], [[.21, .13], [.13, .16]]])
    ham = SimpleNamespace(one_body=one_body, g_matrices=fragments, lambdas=[.7, .9], constant=.08)
    sector = SimpleNamespace(basis_indices=[1, 2])
    state = np.array([1., 1j]) / np.sqrt(2)
    snapshot = tmp_path/'tol_only_snapshot.npz'
    np.savez(snapshot, sector_state_vector=state, one_body=one_body, g_matrices=fragments)
    scalar, lam = .12, .5
    prefix, prefix_record = '1', dict(scalar=scalar, lambda_R=lam)
    saved = tmp_path/'H4_context.json'
    saved_sha = write(saved, dict(binding=binding, prefixes={prefix: prefix_record}))
    receipt_path = tmp_path/'H4_tol_receipt.json'
    write(receipt_path, dict(state_energy=-.1, state_residual=0))
    tail_source = dict(index=descriptor.INDEX, context_sha256=saved_sha, selector=['prefixes', prefix])
    loc = dict(commit='a'*40, path='fixed/configuration.json')
    split = dict(L_D=1, randomized_scope='TAIL_AFTER_PREFIX', deterministic_scope='PREFIX',
                 lambda_R=lam, lambda_source=tail_source)
    law = dict(model='ideal_finite_RTE_law', source={'fixture': 'law'})
    cfg = dict(schema='PR_RPE_RMSE_V2', id='fixed-prefix',
               spec=dict(binding=binding, L_D=1, method='PR', split=split, law=law))
    index_source = dict(T20_reference_files={'H4': dict(path=str(saved), sha256=saved_sha)},
        saved_inputs={'H4': dict(inputs={'H4_tol_receipt.json': dict(path=str(receipt_path))})})

    def saved_document(_, locator):
        if locator == loc:
            return cfg
        if locator == descriptor.INDEX:
            return deepcopy(index_source)
        if locator['commit'] == H4_B0I_SCALAR_SOURCE:
            return scalar
        return dict(binding=binding)

    monkeypatch.setattr(descriptor, 'read', saved_document)
    opened = []

    def read_snapshot(root, selected, *, path_for):
        assert selected == binding and path_for('/old/tol_only_snapshot.npz') == snapshot
        opened.append(snapshot)
        return ham, sector, state, dict(source={'fixed': 'fixture'})

    monkeypatch.setattr(pf, 'load_h4_snapshot', read_snapshot)
    dense_blocks = [occupation_one_body(one_body, sector)]
    for weight, fragment in zip(ham.lambdas, fragments, strict=True):
        block = occupation_one_body(fragment, sector)
        dense_blocks.append(weight * (block @ block))
    original = descriptor.context

    def df_context(root, config, tail, provider, *, path_for, sparse_snapshot=None):
        assert sparse_snapshot is not None, 'Sparse PR-DF called the dense snapshot loader'
        context = original(root, config, tail, provider, path_for=path_for, sparse_snapshot=sparse_snapshot)
        assert all(isspmatrix_csr(block) for block in context.matrices)
        assert isspmatrix_csr(context.tails[1]['matrix'])
        for sparse, dense in zip(context.matrices, dense_blocks, strict=True):
            assert np.allclose(sparse.toarray(), dense, atol=1e-15, rtol=0)
        return context

    monkeypatch.setattr(descriptor, 'context', df_context)
    cases = []
    for name, method, prefix_num in [('FULL_PF', 'FULL', 2), ('TRUNCATED_PF', 'B0I', 1), ('PR_DF', 'PR', 1)]:
        randomized = method == 'PR'
        cell = dict(id=name, m=0, system='H4', method=method, prefix=prefix_num, formula='4th',
                    q=2, T=.25, delta=.125, actual_step=.125, R_outer=12 if randomized else None,
                    K=2 if randomized else None)
        cases.append(dict(id=f'case-{name}', method=name, formula=cell['formula'], prefix=prefix_num,
                          rounds=[cell], width_over_h=1, K=cell['K'], kappa=1 if randomized else None))
    plan = dict(cases=cases, owner='fixture', binding=binding, scope=scope, target=-.1, compiler='fixture',
                adaptive_kappa_mapper={prefix: lam},
                provider_contract=dict(system='H4', rank=2, packages=dict(numpy='test', qiskit='test')))
    plan, index = exploratory_plan(plan, {}, prefix_inputs={prefix: {'configuration': loc}})
    write(tmp_path/REQUEST_INDEX, index)
    startup = SimpleNamespace(binding=binding, target=plan['target'], compiler=plan['compiler'],
                              cases=cases, lambdas={1: lam})
    provider = SimpleNamespace(startup=lambda *_: startup, __file__=__file__, write=write, retain=write,
                               read=hchain.read, sha=lambda p: hashlib.sha256(p.read_bytes()).hexdigest())
    startup_policy = (dict(rule=LIVE_SIGNAL_STARTUP) if live_startup else
                      dict(rule=EARLY_SIGNAL_STARTUP, dense_working_bytes=1024))
    plan['signal_backend'] = dict(mode='state_vector', shared_primitives=True, spectral_tail=False,
                                 startup=startup_policy)
    prepare(plan, 'signal', [(case['rounds'][0]['id'], 0) for case in cases], tmp_path, tmp_path, provider)
    assert len(opened) == 1
    dense = pr.make_context(dense_blocks, state, ham.constant,
                            {1: dict(prefix_record, source=tail_source)}, binding=binding, source={'fixture': 'dense'})
    pf_dense = pf.Context(ROOT, SimpleNamespace(state=state, matrices=dense_blocks, ham=ham),
                          binding, dict(prefixes={prefix: prefix_record}))
    propagation = partial(rpe_hchain_signal.fixed_raw_propagation, 'dense', rpe_hchain_signal_primitives)
    compare_q3 = (FIXTURE/'src/trottertracks/rpe_total_risk.py').is_file()
    dense_run = tmp_path/'dense'
    (dense_run/'signals').mkdir(parents=True)
    for case in cases:
        cell = case['rounds'][0]
        _, route = hchain.prepared_signals(provider, tmp_path, plan, case, interpreter=sys.executable)
        request = dict(method=case['method'], route=route, configuration_id=case['id'],
                       cost=None, N_X=[2], N_Y=[2], expected=dict(configuration_id=case['id']))
        _, [row], shots, *_ = hchain.request_inputs(request)
        if case['method'] == 'PR_DF':
            expected = pr._exploratory_raw_mean(dense, cell, structure(cell, allow_pr_yoshida=True),
                                                dense.tails[1], propagation=propagation)
            assert row['scoped_request']['prefix_configuration'] == loc
        else:
            expected = pf.scoped_exploratory_pf_signal(pf_dense, cell, propagation=propagation)
        assert row['signal']['raw'] == pytest.approx(expected['signal']['raw'], abs=2e-13)
        assert shots == [2]
        if compare_q3:
            leaf = Path('signals') / (cell['id'] + '.json')
            write(dense_run/leaf, dict(provider.read(tmp_path/leaf), signal=expected['signal']))
            _, dense_route = hchain.prepared_signals(provider, dense_run, plan, case, interpreter=sys.executable)
            results = []
            for mode, selected_route in [('sparse', route), ('dense', dense_route)]:
                output = tmp_path/f"q3-{case['method']}-{mode}"
                output.mkdir()
                request_file = output/'REQUEST.json'
                write(request_file, dict(request, request_id=output.name, route=dict(selected_route, view=str(FIXTURE))))
                subprocess.run([sys.executable, '-B', str(ROOT/'scripts/run_rpe_optimizer_q3_job.py'),
                    '--request', str(request_file), '--output', str(output), '--mode', 'execute'],
                    check=True, timeout=30)
                results.append(hchain.read(output/'OUTCOME.json'))
            sparse_result, dense_result = results
            assert sparse_result['status'] == dense_result['status']
            for bound in ('MSE_lower', 'MSE_upper'):
                assert float(hchain.exact_price(sparse_result[bound])) == pytest.approx(
                    float(hchain.exact_price(dense_result[bound])), abs=2e-13, rel=0)


@pytest.mark.parametrize(("shots", "evaluator"), [(2, "RPE_COUNT_DP"), (128, "RPE_FINITE_SUPPORT_MSE_V1")])
def test_adaptive_scoped_q3_executes_and_collects_the_same_evaluator(tmp_path, shots, evaluator):
    from test_rpe_large_shot_bounds import FIXTURE
    from trottertracks.rpe_q3_evaluation import ADAPTIVE

    if not (FIXTURE/'src/trottertracks/rpe_total_risk.py').is_file():
        pytest.skip('requires the fixed risk SOURCE')
    route = dict(prepared(tmp_path, "case", horizon=1), view=str(FIXTURE))
    request = dict(request_id="synthetic", method="PR_DF", configuration_id="case", route=route,
                   N_X=[shots]*2, N_Y=[shots]*2, cost=40*shots, expected=dict(configuration_id="case", M=1),
                   origin=dict(kind="RPE_SCALED_SHOTS_V1", M=1),
                   execution_profile=dict(q3_evaluation_policy=ADAPTIVE))
    request_path, output = tmp_path/'request.json', tmp_path/'output'
    write(request_path,request)
    output.mkdir()
    command = [sys.executable, '-B', str(ROOT/'scripts/run_rpe_optimizer_q3_job.py'),
               '--request', str(request_path), '--output', str(output), '--mode']
    subprocess.run([*command,'dry-check'], check=True, timeout=30)
    dry = json.loads((output/'DRY_CHECK.json').read_bytes())
    assert dry['scientific_evaluation_calls'] == 0
    assert (dry['q3_evaluation_policy'], dry['evaluator']) == (ADAPTIVE, evaluator)
    subprocess.run([*command,'execute'], check=True, timeout=60)
    outcome = (output/'OUTCOME.json').read_bytes()
    assert json.loads(outcome)['evaluator'] == evaluator
    subprocess.run([*command,'collect'], check=True, timeout=30)
    assert (output/'OUTCOME.json').read_bytes() == outcome
    if shots == 128:
        proof_path = output/'HCHAIN_RESULT.json'
        proof = json.loads(proof_path.read_bytes())
        proof['result']['MSE_upper'] = 0
        write(proof_path,proof)
        failed = subprocess.run([*command,'collect'], capture_output=True, text=True, timeout=30)
        assert failed.returncode != 0
        assert 'Collected scoped Q3 finite-support proof differs' in failed.stderr


def test_historical_q3_uses_the_shared_workload_in_an_adaptive_request():
    from trottertracks.rpe_q3_evaluation import ADAPTIVE

    adapter = runpy.run_path(str(ROOT/'scripts/run_rpe_optimizer_q3_job.py'))
    options = dict(maximum_round_outcomes=4225, maximum_verification_pairs=55043173,
                   total_state_refinement=dict(maximum_frontier_states=8192,
                                               maximum_transition_pairs=141559036))
    request = dict(origin=dict(kind='RPE_SCALED_SHOTS_V1', M=1),
                   execution_profile=dict(q3_evaluation_policy=ADAPTIVE))
    for n, expected in ((65,(True,False)),(128,(False,True))):
        shots = [dict(m=m,N_X=n,N_Y=n) for m in range(2)]
        case = dict(allocation=dict(shots=shots))
        bounds = adapter['count_bounds'](shots)
        inputs = dict(options=options)
        assert adapter['select_evaluator'](request,case,inputs,bounds) == expected
        if n == 65:
            assert inputs['options']['maximum_round_outcomes'] == 4356
            assert options['maximum_round_outcomes'] == 4225
            assert adapter['select_evaluator']({},case,dict(options=options),bounds) == (False,False)


@pytest.mark.parametrize(('shots','evaluator'), [(1024,'RPE_FINITE_SUPPORT_MSE_V1'),(1025,'RPE_COUNT_DP')])
@pytest.mark.parametrize('bounded',[False, True])
def test_scoped_dry_check_uses_integer_size_before_selecting_evaluator(tmp_path, shots, evaluator, bounded):
    from test_rpe_large_shot_bounds import FIXTURE
    from trottertracks.rpe_q3_evaluation import ADAPTIVE, BOUNDED

    if not (FIXTURE/'src/trottertracks/rpe_total_risk.py').is_file():
        pytest.skip('requires the fixed risk SOURCE')
    # The probability (1 + 2**-1023) / 2 has a denominator of 2**1024.
    route = dict(prepared(tmp_path,'case',horizon=1,raw_real=2.0**-1023), view=str(FIXTURE))
    request_path, output = tmp_path/'request.json', tmp_path/'output'
    write(request_path, dict(request_id='synthetic', method='PR_DF', configuration_id='case', route=route,
        N_X=[shots]*2, N_Y=[shots]*2, cost=40*shots, expected=dict(configuration_id='case', M=1),
        origin=dict(kind='RPE_SCALED_SHOTS_V1', M=1), execution_profile=dict(
            q3_evaluation_policy=BOUNDED if bounded else ADAPTIVE)))
    output.mkdir()
    command = [sys.executable,'-B',str(ROOT/'scripts/run_rpe_optimizer_q3_job.py'),
               '--request',str(request_path),'--output',str(output),'--mode']
    held = bounded and evaluator == 'RPE_COUNT_DP'
    assert subprocess.run([*command,'dry-check'], timeout=30).returncode == (2 if held else 0)
    dry = json.loads((output/'DRY_CHECK.json').read_bytes())
    if held:
        assert dry['reason'] == 'FINITE_SUPPORT_INTEGER_SCOPE_EXCEEDED'
        assert subprocess.run([*command,'execute'], timeout=30).returncode == 2
        assert subprocess.run([*command,'collect'], timeout=30).returncode == 2
        assert not (output/'HCHAIN_STARTED.json').exists()
    else:
        assert dry['evaluator'] == evaluator
    assert dry['scientific_evaluation_calls'] == 0


@pytest.mark.parametrize('count_allowed',[True,False])
@pytest.mark.parametrize('bounded',[False, True])
def test_historical_dry_check_handles_finite_support_integer_limit(tmp_path, monkeypatch, count_allowed, bounded):
    from trottertracks.rpe_q3_evaluation import ADAPTIVE, BOUNDED

    adapter = runpy.run_path(str(ROOT/'scripts/run_rpe_optimizer_q3_job.py'))['main']
    globals_ = adapter.__globals__
    shots = [dict(m=m,N_X=1025,N_Y=1025) for m in range(2)]
    rows = [dict(shot,raw=dict(real=2.0**-1023,imag=0.0)) for shot in shots]
    case = dict(label='synthetic', allocation=dict(shots=shots))
    bounds = globals_['count_bounds'](shots)
    options = dict(maximum_round_outcomes=bounds['maximum_round_outcomes'] if count_allowed else 4225,
                   maximum_verification_pairs=bounds['verification_pairs_upper'],
                   total_state_refinement=dict(maximum_frontier_states=8192,
                                               maximum_transition_pairs=bounds['transition_pairs_upper']),
                   probability_rule='TEST_EXACT')
    risk = SimpleNamespace(_axis_probability=lambda raw, _: (1+Fraction(raw))/2)
    route = SimpleNamespace(runtime=None, bounds=lambda _: bounds, metadata=lambda _: ({},{}),
                            binding=SimpleNamespace(Q=SimpleNamespace(D=risk)))
    monkeypatch.setitem(globals_,'scoped_case',lambda *_: (case,dict(options=options,template_source='fixture')))
    monkeypatch.setitem(globals_,'route',lambda *a,**k: route)
    monkeypatch.setitem(globals_,'finite_support_input',lambda *_: (rows,0.1,-1.0,Fraction(hchain.EPSILON)**2))
    request_path, output = tmp_path/'request.json', tmp_path/'output'
    write(request_path, dict(request_id='synthetic',method='FULL_PF',N_X=[1025]*2,N_Y=[1025]*2,
        route=dict(kind='pf_b_pf6',view=str(tmp_path),view_commit='fixture'),
        origin=dict(kind='RPE_SCALED_SHOTS_V1',M=1),execution_profile=dict(
            q3_evaluation_policy=BOUNDED if bounded else ADAPTIVE)))
    monkeypatch.setattr(sys,'argv',['worker','--request',str(request_path),'--output',str(output),'--mode','dry-check'])
    count_allowed = count_allowed and not bounded
    assert adapter() == (0 if count_allowed else 2)
    dry=json.loads((output/'DRY_CHECK.json').read_bytes())
    assert dry['status'] == ('DRY_CHECK_PASS' if count_allowed else 'UNKNOWN')
    if not count_allowed:
        assert dry['reason'] == 'FINITE_SUPPORT_INTEGER_SCOPE_EXCEEDED'
        assert dry['scientific_evaluation_calls'] == 0


@pytest.mark.parametrize("cas", [False, True])
@pytest.mark.parametrize("price_independent", [False, True])
def test_prepared_q3_uses_shared_assignment_and_completion_on_two_workers(tmp_path, monkeypatch, cas,
                                                                         price_independent):
    cids = ("early", "later")
    routes = {"PR_DF": [prepared(tmp_path, cid, price_independent=price_independent) for cid in cids]}
    expected = {cid: dict(M=0) for cid in cids}
    problem = dict(accuracy=dict(epsilon_E_decimal=hchain.EPSILON), target=dict(energy_ha=-1.0), rpe=dict(M=0))
    if price_independent:
        problem['search'] = {'exploratory_cost': True}
    source = worker.head(ROOT)
    server = SimpleNamespace(server_address=("127.0.0.1", 1), shutdown=lambda: None, server_close=lambda: None)
    monkeypatch.setattr(transport, "serve", lambda *args: (server, SimpleNamespace(join=lambda: None)))
    executor = DistributedExecutor(ROOT, tmp_path / "run", routes, expected, problem,
                                   optimizer_source=source, max_concurrent=2, budgets={"PR_DF": 2},
                                   distributed=dict(port=0, affinity_wait_seconds=0, hchain_cas_inputs=cas))
    try:
        method = executor.for_method("PR_DF")
        proposals = [dict(configuration_id=cid, vector=(1, 1), cost=Fraction(20),
                          origin=dict(kind="RPE_SCALED_SHOTS_V1", M=0)) for cid in cids]
        eligibility, fingerprints = {}, {}
        for proposal, host in zip(proposals, ("pbs-a", "pbs-b"), strict=True):
            job = method.job_dir(proposal)
            request = method.request(proposal, job, method.route(proposal["configuration_id"]))
            fingerprint = dict(host_id=host, fixture=True)
            record = dict(method="PR_DF", request_sha256=transport.digest(request), input_hashes=[],
                          source_manifest=executor.source_manifest,
                          source_manifest_sha256=transport.digest(executor.source_manifest), eligible_host_ids=[host],
                          hosts={host: dict(status="PASS", current_host_fingerprint_sha256=transport.digest(fingerprint))})
            record["decision_sha256"] = transport.digest(record)
            eligibility[job.name] = record
            fingerprints[host] = {job.name: fingerprint}
        executor.distributed["host_eligibility"] = dict(schema="RPE_Q3_HOST_ELIGIBILITY_V1", jobs=eligibility)
        for proposal in proposals:
            assert method._enqueue(proposal, demand=True)
        for host, proposal in zip(("pbs-a", "pbs-b"), proposals, strict=True):
            assignment, = executor.rpc("/v1/poll", dict(host_id=host, slots=1, source_sha=source,
                                                         host_fingerprints=fingerprints[host]))["assignments"]
            assert assignment["request"]["configuration_id"] == proposal["configuration_id"]
            profile = dict(host_id=host, root=str(ROOT), interpreter=sys.executable,
                           route_views={hchain.RISK_COMMIT: str(ROOT)})
            # The synthetic worker skips the real risk checkout. Its only task
            # is reconstructing the result envelope from synthetic evidence.
            request = assignment["request"]
            if cas:
                from trottertracks.rpe_preparation_artifacts import hchain_q3_hashes, worker_cache, resolve_hchain_q3
                profile["work_dir"] = str(tmp_path / host / "work")
                hashes = hchain_q3_hashes(request)
                assert len(hashes) == (2 if price_independent else 3)
                assert all("json" not in entry for entry in request["route"]["configurations"][request["configuration_id"]].values())
                cache = worker_cache(profile)
                cache.put(executor.rpc("/v1/artifacts/get", dict(host_id=host, hashes=list(hashes.values())))["blobs"])
                request = resolve_hchain_q3(dict(request), profile)
            name, *_, provenance, identity = hchain.request_inputs(request)
            out = tmp_path / host
            out.mkdir(exist_ok=True)
            request_path = out / "request.json"
            write(request_path, request)
            proof_path = out / "HCHAIN_RESULT.json"
            proof = dict(request_id=request["request_id"], source=provenance, identity=identity,
                         result=dict(method=name, status=optimizer.PASS, MSE_lower=0, MSE_upper=0))
            write(proof_path, proof)
            command = [profile["interpreter"], "-B", str(ROOT / "scripts/run_rpe_optimizer_q3_job.py"),
                       "--request", str(request_path), "--output", str(out), "--mode", "collect"]
            subprocess.run(command, check=True)
            write(out / "PROCESS_RETURN.json", {"returncode": 0, "signal": None})
            completion = dict(host_id=host, job_id=assignment["job_id"], attempt_id=assignment["attempt_id"],
                              request_sha256=assignment["request_sha256"], files={
                                  filename: base64.b64encode((out / filename).read_bytes()).decode()
                                  for filename in ("OUTCOME.json", "HCHAIN_RESULT.json", "PROCESS_RETURN.json")})
            assert executor.rpc("/v1/complete", completion) == {"ok": True, "duplicate": False}
            assert executor.rpc("/v1/complete", completion) == {"ok": True, "duplicate": True}
            assert method.answer(proposal)["status"] == optimizer.PASS
        if price_independent:
            for proposal in proposals:
                repriced = dict(proposal, cost=Fraction(100))
                result = method.answer(repriced)
                assert result['status'] == optimizer.PASS and result['calls'] == 0
            return
        from rpe_hchain_legacy import method_cost_incumbents, method_cost_incumbents_with_peers

        incumbent_job = method.job_dir(proposals[0])
        scoped_problem = dict(problem, search={'scaled_shots': {'M': [0]}})
        settings = dict(method_cost_incumbent_jobs=[str(incumbent_job)], adaptive_kappa=True)
        plan = dict(binding=routes['PR_DF'][0]['binding'], compiler='test', target=-1.0, scope={'h': '0.1'})
        incumbent = method_cost_incumbents(ROOT, settings, plan, scoped_problem, ['PR_DF'])['PR_DF']
        assert incumbent['cost'] == 20 and incumbent['retain_adaptive_frontier']
        peers = dict(adaptive_kappa=True,offline_peer_cost_incumbent_jobs=[
            str(incumbent_job.parent/'unavailable'),str(incumbent_job)])
        assert method_cost_incumbents_with_peers(ROOT,peers,plan,scoped_problem,['PR_DF'])['PR_DF']==incumbent
        assert method_cost_incumbents_with_peers(ROOT,peers,dict(plan,compiler='another'),
                                                scoped_problem,['PR_DF'])=={}
        with pytest.raises(ValueError, match='compiler'):
            method_cost_incumbents(ROOT, settings, dict(plan, compiler='another'), scoped_problem, ['PR_DF'])
        # A successor reads every ended predecessor package's cheapest adopted
        # PASS through the same exact gate, and only ever lowers a ceiling.
        from rpe_hchain_legacy import merge_cost_hints, predecessor_cost_hints
        part = incumbent_job.parents[2]
        hints = predecessor_cost_hints([part, tmp_path/'missing-part'], ['PR_DF'])
        assert hints == [str(part/'jobs/PR_DF'/min(method.job_dir(p).name for p in proposals))]
        assert predecessor_cost_hints([part], ['FULL_PF']) == []
        ceilings = {'PR_DF': dict(cost=Fraction(30), job='explicit')}
        assert merge_cost_hints(ceilings, hints, ROOT, dict(adaptive_kappa=True), plan, scoped_problem,
                                ['PR_DF'], ended=True) == 1
        assert ceilings['PR_DF']['cost'] == 20 and ceilings['PR_DF']['job'] == hints[0]
        lower = {'PR_DF': dict(cost=Fraction(10), job='explicit')}
        merge_cost_hints(lower, hints, ROOT, {}, plan, scoped_problem, ['PR_DF'], ended=True)
        assert lower == {'PR_DF': dict(cost=Fraction(10), job='explicit')}
        for other_plan, other_problem in ((dict(plan, compiler='another'), scoped_problem),
                                          (plan, dict(problem, search={'scaled_shots': {'M': [0, 1]}}))):
            unchanged = {}
            assert merge_cost_hints(unchanged, hints, ROOT, {}, other_plan, other_problem,
                                    ['PR_DF'], ended=True) == 0
            assert unchanged == {}
    finally:
        with executor.state.cv:
            for task in executor.state.tasks.values():
                if task.status == "RUNNING":
                    task.status = "DONE"
                    task.event.set()
            executor.state.active = 0
            executor.state.cv.notify_all()
        executor.finish()


def test_packed_input_binds_cost_and_signal(tmp_path):
    route = prepared(tmp_path, "candidate")
    request = dict(route=route, configuration_id="candidate", method="PR_DF", cost="21",
                   N_X=[1], N_Y=[1], expected=dict(configuration_id="candidate"))
    with pytest.raises(ValueError, match="do not reproduce"):
        hchain.request_inputs(request)
    request["cost"] = "20"
    route["configurations"]["candidate"]["signal_packet"]["json"] += " "
    with pytest.raises(ValueError, match="signal_packet bytes differ"):
        hchain.request_inputs(request)


def test_hchain_proof_compact_json_preserves_exact_integer_values(tmp_path):
    from rpe_hchain_q3 import write
    import json
    data={'integers':[10**1000,10**700,0],'nested':{'exact':True}}
    pretty=tmp_path/'pretty.json';compact=tmp_path/'compact.json'
    write(pretty,data);write(compact,data,compact=True)
    assert json.loads(compact.read_text())==json.loads(pretty.read_text())==data
    assert compact.stat().st_size<pretty.stat().st_size


def test_hchain_cas_exact_input_equivalence_and_missing_corrupt_bytes(tmp_path):
    from trottertracks.rpe_preparation_artifacts import ArtifactCache, reference_hchain_q3, resolve_hchain_q3
    route = prepared(tmp_path, "candidate")
    inline = dict(route=route, configuration_id="candidate", method="PR_DF", cost="20",
                  N_X=[1], N_Y=[1], expected=dict(configuration_id="candidate"))
    cache = ArtifactCache(tmp_path/"cas")
    ref = reference_hchain_q3(inline, cache)
    assert len(list(cache.root.glob("*/*"))) == 3
    assert reference_hchain_q3(inline, cache) == ref
    assert len(json.dumps(ref)) < len(json.dumps(inline))
    profile = dict(work_dir=str(tmp_path/"work"), artifact_cache_directory=str(cache.root))
    resolved = resolve_hchain_q3(dict(ref), profile)
    assert hchain.request_inputs(resolved) == hchain.request_inputs(inline)
    sha = ref["route"]["configurations"]["candidate"]["signal_packet"]["sha256"]
    path = cache.path(sha)
    original = path.read_bytes()
    path.unlink()
    with pytest.raises(ValueError, match="not available"):
        resolve_hchain_q3(dict(ref), profile)
    path.write_bytes(original+b" ")
    with pytest.raises(ValueError, match="signal_packet bytes differ"):
        hchain.request_inputs(resolved)
    with pytest.raises(ValueError, match="Corrupt cached artifact"):
        resolve_hchain_q3(dict(ref), profile)


def test_price_independent_q3_request_is_stable_after_repricing(tmp_path):
    cid = 'unpriced'
    route = prepared(tmp_path, cid, price_independent=True)
    problem = dict(accuracy=dict(epsilon_E_decimal=hchain.EPSILON), target=dict(energy_ha=-1), rpe=dict(M=0))
    executor = optimizer.Executor(ROOT, tmp_path/'run', {'PR_DF': [route]}, {cid: dict(M=0)}, problem)
    executor.method = 'PR_DF'
    proposal = dict(configuration_id=cid, vector=(1, 1), cost=None, origin=dict(M=0))
    repriced = dict(proposal, cost=40)
    job = executor.job_dir(proposal)
    request = executor.request(proposal, job, route)
    assert executor.job_dir(repriced) == job
    assert executor.request(repriced, job, route) == request
    assert request['cost'] is None
    assert hchain.request_inputs(request)[-1]['contract_matches']
    with pytest.raises(ValueError, match='signal contract'):
        hchain.request_inputs(dict(request, cost=40))


@pytest.mark.parametrize("pipeline", [False, True])
def test_worker_acquires_cas_once_before_durable_attempt(tmp_path, monkeypatch, pipeline):
    from trottertracks import _pipeline_pbs_q3_worker
    from trottertracks.rpe_preparation_artifacts import ArtifactCache, reference_hchain_q3, hchain_q3_hashes
    w = _pipeline_pbs_q3_worker if pipeline else worker
    route = prepared(tmp_path, "candidate")
    inline = dict(route=route, configuration_id="candidate", method="PR_DF", cost="20",
                  N_X=[1], N_Y=[1], expected=dict(configuration_id="candidate"), request_id="j")
    central=ArtifactCache(tmp_path/"central")
    request=reference_hchain_q3(inline,central)
    daemon=object.__new__(w.Worker)
    daemon.work=tmp_path/"worker"
    daemon.profile=dict(work_dir=str(daemon.work),host_id="fixture",root=str(ROOT),interpreter=sys.executable)
    daemon.records={}
    calls=[]
    def fetch(endpoint, payload):
        assert endpoint=="/v1/artifacts/get"
        calls.extend(payload["hashes"])
        return {"blobs":central.get(payload["hashes"])}
    daemon._post=fetch
    daemon._validate_acquisition=lambda assignment:None
    monkeypatch.setattr(w,"event",lambda *a,**k:None)
    assignment=dict(request=request,request_sha256=transport.digest(request),job_id="j",
                    attempt_id="attempt",method="PR_DF")
    daemon._acquire(assignment)
    assert set(calls)==set(hchain_q3_hashes(request).values()) and len(calls)==3
    attempt=daemon.work/"j"/"attempt"
    assert json.loads((attempt/"ORIGINAL_REQUEST.json").read_text())==request
    daemon._acquire(assignment)
    assert len(calls)==3


def test_prior_route_inline_hash_cache_is_exact_and_bounded(tmp_path):
    from copy import deepcopy
    route=prepared(tmp_path,'candidate')
    ex=optimizer.Executor.__new__(optimizer.Executor)
    cache=optimizer._inline_input_sha256
    cache.cache_clear()
    try:
        expected=ex.prior_route_fields(route,'candidate')
        assert cache.cache_info().misses==3
        assert ex.prior_route_fields(deepcopy(route),'candidate')==expected
        assert cache.cache_info().hits==3
        changed=deepcopy(route);entry=changed['configurations']['candidate']['signal_packet']
        entry['json']+=' '
        with pytest.raises(ValueError,match='input hash differs'):
            ex.prior_route_fields(changed,'candidate')
        entry['json']+=' '*(256*1024)
        entry['sha256']=hashlib.sha256(entry['json'].encode()).hexdigest()
        before=cache.cache_info()
        ex.prior_route_fields(changed,'candidate')
        assert cache.cache_info().misses==before.misses
        assert cache.cache_info().currsize<=12
        entry['sha256']='0'*64
        with pytest.raises(ValueError,match='input hash differs'):
            ex.prior_route_fields(changed,'candidate')
    finally:cache.cache_clear()


def test_history_input_cache_shares_documents_but_checks_each_request(tmp_path, monkeypatch):
    from copy import deepcopy

    route = prepared(tmp_path, 'candidate')
    request = dict(route=route, configuration_id='candidate', method='PR_DF',
                   cost=20, N_X=[1], N_Y=[1], expected=dict(configuration_id='candidate'))
    decoded = []
    original = hchain.verified_input_document

    def observe(name, sha, raw):
        decoded.append((name, sha))
        return original(name, sha, raw)

    monkeypatch.setattr(hchain, 'verified_input_document', observe)
    inputs = hchain.Q3HistoryInputCache()
    assert hchain.request_inputs(request, read_inline_input=inputs.inline)[2] == [1]
    second = dict(deepcopy(request), cost=40, N_X=[2], N_Y=[2])
    assert hchain.request_inputs(second, read_inline_input=inputs.inline)[2] == [2]
    assert len(decoded) == 3
    with pytest.raises(ValueError, match='request cost'):
        hchain.request_inputs(dict(second, cost=20), read_inline_input=inputs.inline)
    assert len(decoded) == 3
    second['route']['configurations']['candidate']['signal_packet']['json'] += ' '
    with pytest.raises(ValueError, match='signal_packet bytes differ'):
        hchain.request_inputs(second, read_inline_input=inputs.inline)


def test_history_cas_cache_checks_each_distinct_file_and_detects_changes(tmp_path, monkeypatch):
    import os
    import time

    raw = b'{"value":1}'
    sha = hashlib.sha256(raw).hexdigest()
    item = dict(sha256=sha)
    first_root, linked_root, copied_root = (tmp_path/name for name in ('first', 'linked', 'copied'))
    first, linked, copied = (root/sha[:2]/sha for root in (first_root, linked_root, copied_root))
    for path in (first, linked, copied):
        path.parent.mkdir(parents=True)
    first.write_bytes(raw)
    linked.hardlink_to(first)
    copied.write_bytes(raw)
    read = Path.read_bytes
    reads = []

    def observe(path):
        reads.append(path)
        return read(path)

    monkeypatch.setattr(Path, 'read_bytes', observe)
    clock = time.time_ns
    now = clock() + 2_000_000_000
    monkeypatch.setattr(hchain.time, 'time_ns', lambda: now)
    inputs = hchain.Q3HistoryInputCache()
    expected = (dict(sha256=sha, json=raw.decode('utf-8')), {'value': 1})
    assert inputs.cas(first_root, 'configuration', item) == expected
    assert inputs.cas(first_root, 'configuration', item) == expected
    assert inputs.cas(linked_root, 'configuration', item) == expected
    assert inputs.cas(copied_root, 'configuration', item) == expected
    assert reads == [first, copied]
    stamp = copied.stat()
    now = clock()
    copied.write_bytes(b'{"value":2}')
    os.utime(copied, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
    with pytest.raises(ValueError, match='configuration bytes differ'):
        inputs.cas(copied_root, 'configuration', item)
    copied.unlink()
    with pytest.raises(FileNotFoundError):
        inputs.cas(copied_root, 'configuration', item)
    assert inputs.cas(first_root, 'configuration', item) == expected


def test_migrated_h2_reuses_the_exact_shot_vector_without_legacy_prices(tmp_path, monkeypatch):
    import rpe_hchain_pbs_history as history

    cid = 'fixed-candidate'
    route = dict(scope_owner='old-h2', binding={'system':'H2'}, target_energy=-1,
                 configurations={cid:{'configuration':{'sha256':'configuration'},
                                      'signal_packet':{'sha256':'signal'},
                                      'registered_prices':{'sha256':'legacy-price'}}})
    request = dict(configuration_id=cid, method='PR_DF', route=route)
    accepted = dict(configuration_id=cid, N_X=[3, 2], N_Y=[3, 2], job=str(tmp_path/'old'))
    monkeypatch.setattr(history, 'raw_history', lambda *args, **kw: iter([(cid, request, accepted, None, 1)]))
    installed = []
    monkeypatch.setattr(history, 'install_history_route', lambda cid, method, route, *args: installed.append(route))

    records, holds, charges = history.recover(dict(binding={'system':'H2'}, target=-1, owner='new-h2'),
        [({'h2_q3_owner':'old-h2'}, tmp_path, (), None)], {cid:{}}, {'PR_DF':[]}, {}, [])

    assert records == [accepted] and not holds
    assert charges == {'PR_DF':1}
    assert installed[0]['price_independent'] is True
    assert set(installed[0]['configurations'][cid]) == {'configuration','signal_packet'}
    assert 'registered_prices' in route['configurations'][cid]


def test_prior_scoped_q3_matches_across_pbs_paths_only(tmp_path):
    from copy import deepcopy
    from types import SimpleNamespace

    cid = 'same'
    route = prepared(tmp_path, cid, price_independent=True)
    expected = dict(configuration_id=cid, M=0)
    method = optimizer.Executor
    view = SimpleNamespace(route=lambda _: route, expected_for=lambda *_: expected,
                           q3_evaluation_policy=hchain.EVALUATION.BOUNDED)
    view.prior_route_fields = method.prior_route_fields.__get__(view)
    request = dict(configuration_id=cid, expected=expected, origin=dict(kind='RPE_SCALED_SHOTS_V1'),
                   execution_profile=dict(q3_evaluation_policy=hchain.EVALUATION.BOUNDED),
                   route=dict(deepcopy(route), interpreter='/old/bin/python', view='/old/view'))

    assert method.same_route(view, tmp_path, cid, request=request)
    for field, changed in (('view_commit', '0'*40), ('scope_owner', 'other')):
        assert not method.same_route(view, tmp_path, cid, request=dict(request, route=dict(request['route'], **{field:changed})))
    assert not method.same_route(view, tmp_path, cid, request=dict(request, execution_profile={}))
    request['route']['configurations'][cid]['signal_packet']['sha256'] = '0' * 64
    assert not method.same_route(view, tmp_path, cid, request=request)


def test_scoped_successor_recovers_only_exact_candidates_and_evaluator(tmp_path, monkeypatch):
    import rpe_hchain_pbs_history as history

    routes = {cid: prepared(tmp_path, cid, owner='before')
              for cid in ('match', 'removed', 'different-evaluator', 'different-step')}
    accepted = {}
    items = []
    for cid, route in routes.items():
        request = dict(configuration_id=cid, method='PR_DF', route=route,
                       N_X=[3], N_Y=[3], expected=dict(configuration_id=cid),
                       execution_profile=dict(q3_evaluation_policy=(
                           hchain.EVALUATION.ADAPTIVE if cid == 'different-evaluator' else hchain.EVALUATION.BOUNDED)))
        accepted[cid] = dict(configuration_id=cid, N_X=[3], N_Y=[3], job=str(tmp_path/cid/'old-job'))
        items.append((cid, request, accepted[cid], None, 1))
    monkeypatch.setattr(history, 'raw_history', lambda *args, **kw: iter(items))
    plan = dict(binding=routes['match']['binding'], target=-1, compiler='test', owner='after')
    cells = {cid: json.loads(route['configurations'][cid]['signal_packet']['json'])['methods']['PR-DF'][0]['candidate']
             for cid, route in routes.items() if cid != 'removed'}
    cells['different-step']['actual_step'] = .125
    ref = dict(q3_owner='before', matching_q3_cases={cid: [cell] for cid, cell in cells.items()},
               q3_charge_seed_ids=set(cells), q3_evaluation_policy=hchain.EVALUATION.BOUNDED,
               q3_charges=dict.fromkeys(routes, 1))
    installed = {'PR_DF': []}
    recovered, holds, charged = history.recover(
        plan, [(ref, tmp_path, (), None)], {cid: {'M': 0} for cid in routes}, installed, {}, [])

    assert recovered == [accepted['match']] and holds == []
    assert charged == {'PR_DF': 3}
    assert len(installed['PR_DF']) == 1
    selected = installed['PR_DF'][0]
    assert selected['scope_owner'] == 'before' and selected['price_independent'] is True
    assert set(selected['configurations']['match']) == {'configuration','signal_packet'}


def test_scoped_successor_assigns_history_charges_to_its_selected_seeds(tmp_path, monkeypatch):
    import rpe_hchain_pbs_history as history

    cases = [dict(id=cid, method='FULL_PF', rounds=[cid]) for cid in ('local', 'other-node')]
    binding = dict(system='H8', rank=28)
    old = dict(owner='before', binding=binding, target=-1, compiler='test', scope=dict(system='H8', h='1/8'), cases=cases)
    path = tmp_path/'OLD_PLAN.json'
    sha = write(path, old)
    source = dict(commit='a'*40, files={})
    write(tmp_path/'ROUND.json', dict(hchain=dict(plan=dict(path=str(path), sha256=sha), provider_source=source,
                    case_ids=[case['id'] for case in cases])))
    monkeypatch.setattr(history, 'ended_pbs_preparation_part', lambda _: tmp_path)
    plan = dict(old, owner='after', q3_predecessor=dict(owner='before', plan_sha256=sha))
    settings = dict(provider_source=source, pbs_q3_predecessors=[dict(price_independent_plan_sha256=sha)])
    (ref, _, _, _), = history.predecessors(settings, plan, None, selected_seed_ids=['local'])
    assert ref['q3_charge_seed_ids'] == {'local'}
    assert ref['matching_q3_cases'] == {'local': ['local']}


def test_old_h2_grid_requires_compatible_signal_settings(tmp_path, monkeypatch):
    import rpe_hchain_pbs_history as history

    case = dict(id='kept', method='FULL_PF', rounds=['kept'])
    old = dict(owner='old-grid', binding={'system': 'H2'}, target=-1, compiler='test', cases=[case],
               scope=dict(system='H2', h='1/8', scaled_shots={'h2_mk_expansion': True}))
    path = tmp_path/'OLD_PLAN.json'
    sha = write(path, old)
    prior = dict(case_ids=['kept'], plan=dict(path=str(path), sha256=sha))
    successor = dict(old, owner='new', h2_q3_predecessor=dict(owner=old['owner'], plan_sha256=sha))
    settings = dict(pbs_q3_predecessors=[{}], spectral_signals=False)
    monkeypatch.setattr(history, 'ended_pbs_preparation_part', lambda _: tmp_path)
    write(tmp_path/'ROUND.json', dict(hchain=prior))
    assert len(list(history.predecessors(settings, successor, None))) == 1
    for flag in (True, None, 0, 'false'):
        write(tmp_path/'ROUND.json', dict(hchain=dict(prior, spectral_signals=flag)))
        with pytest.raises(ValueError, match='fixed signal policy'):
            list(history.predecessors(settings, successor, None))
        with pytest.raises(ValueError, match='fixed signal policy'):
            history.legacy_h2_contract(settings, successor)
    write(tmp_path/'ROUND.json', dict(hchain=dict(prior, spectral_signals=False)))
    with pytest.raises(ValueError, match='fixed signal policy'):
        list(history.predecessors(settings, dict(successor, signal_backend=dict(mode='state_vector', spectral_tail=False)), None))


def test_chained_h2_plan_reads_each_generation_by_its_package_plan(tmp_path, monkeypatch):
    import rpe_hchain_pbs_history as history

    cases = [dict(id='kept', method='FULL_PF', rounds=['kept'])]
    legacy_grid = dict(owner='old-grid', plan_sha256='g'*64)
    migrated = dict(owner='migrated', h2_q3_predecessor=legacy_grid, cases=cases)
    parts = {}
    for name, sha in (('grid', legacy_grid['plan_sha256']), ('migrated', 'm'*64), ('other', 'o'*64)):
        parts[name] = tmp_path/name
        parts[name].mkdir()
        write(parts[name]/'ROUND.json', dict(hchain=dict(plan=dict(sha256=sha), case_ids=['kept'])))
    monkeypatch.setattr(history, 'ended_pbs_preparation_part', lambda ref: parts[ref['package']])
    checked = []
    def scoped(old, settings, plan, sha):
        checked.append(('scoped', old['plan']['sha256'], sha))
        return migrated
    def grid(old, plan, settings):
        checked.append(('grid', old['plan']['sha256']))
        return dict(owner='old-grid', cases=cases)
    monkeypatch.setattr(history, 'scoped_q3_predecessor', scoped)
    monkeypatch.setattr(history, 'migrated_h2_q3_source', grid)
    plan = dict(owner='fixed', cases=cases, h2_q3_predecessor=legacy_grid,
                q3_predecessor=dict(owner='migrated', plan_sha256='m'*64))
    settings = dict(pbs_q3_predecessors=[dict(package='grid'), dict(package='migrated')])

    (grid_ref, *_), (migrated_ref, *_) = history.predecessors(settings, plan, None)

    assert checked == [('grid', 'g'*64), ('scoped', 'm'*64, 'm'*64)]
    assert grid_ref['h2_q3_owner'] == 'old-grid' and 'q3_owner' not in grid_ref
    assert migrated_ref['q3_owner'] == 'migrated'
    assert migrated_ref['q3_route_owners'] == ['migrated', 'old-grid']
    assert migrated_ref['matching_q3_cases'] == {'kept': ['kept']}
    assert migrated_ref['q3_route_contracts'] == {'old-grid': None}
    # Listed first, the migrated package reads the old grid's contract from its package.
    checked.clear()
    settings['pbs_q3_predecessors'] = [dict(package='migrated'), dict(package='grid')]
    (migrated_ref, *_), (grid_ref, *_) = history.predecessors(settings, plan, None)
    assert checked == [('scoped', 'm'*64, 'm'*64), ('grid', 'g'*64), ('grid', 'g'*64)]
    assert migrated_ref['q3_route_contracts'] == {'old-grid': None} and grid_ref['h2_q3_owner'] == 'old-grid'
    settings['pbs_q3_predecessors'] = [dict(package='other')]
    with pytest.raises(ValueError, match='neither declared H2 PLAN'):
        list(history.predecessors(settings, plan, None))


def test_chained_h2_plan_reads_its_own_earlier_run_with_retained_route_owners(tmp_path, monkeypatch):
    import rpe_hchain_pbs_history as history

    cases = [dict(id='kept', method='FULL_PF', rounds=['kept'])]
    legacy_grid = dict(owner='old-grid', plan_sha256='g'*64)
    parts = {}
    for name, sha in (('grid', legacy_grid['plan_sha256']), ('own', 'f'*64)):
        parts[name] = tmp_path/name
        parts[name].mkdir()
        write(parts[name]/'ROUND.json', dict(hchain=dict(plan=dict(sha256=sha), case_ids=['kept'])))
    monkeypatch.setattr(history, 'ended_pbs_preparation_part', lambda ref: parts[ref['package']])
    monkeypatch.setattr(history, 'migrated_h2_q3_source',
                        lambda old, plan, settings: (dict(owner='old-grid', cases=cases, provider_contract={'grid': 1})
                                           if old['plan']['sha256'] == 'g'*64 else None))
    compared = []
    monkeypatch.setattr(history, 'compatible_fixed_plan',
                        lambda old, settings, current_plan: compared.append(old['plan']['sha256']) or True)
    plan = dict(owner='fixed', cases=cases, h2_q3_predecessor=legacy_grid,
                q3_predecessor=dict(owner='migrated', plan_sha256='m'*64))
    # Listed first, the own RUN reads the old grid's contract from its package.
    settings = dict(plan=dict(sha256='f'*64), pbs_q3_predecessors=[dict(package='own'), dict(package='grid')])

    (own_ref, _, seeds, _), (grid_ref, *_) = history.predecessors(settings, plan, None)

    assert compared == ['f'*64] and seeds == cases
    assert 'q3_owner' not in own_ref and 'matching_q3_cases' not in own_ref
    assert own_ref['q3_route_owners'] == ['migrated', 'old-grid']
    assert own_ref['q3_route_contracts'] == {'old-grid': {'grid': 1}}
    assert grid_ref['h2_q3_owner'] == 'old-grid'
    # Without the declared PLAN, a package of another PLAN is not its own RUN.
    settings['plan'] = dict(sha256='e'*64)
    with pytest.raises(ValueError, match='neither declared H2 PLAN'):
        list(history.predecessors(settings, plan, None))


def test_own_h2_run_recovers_retained_and_own_routes_with_their_contracts(tmp_path, monkeypatch):
    import rpe_hchain_pbs_history as history

    current = dict(system='H8', rank=28, packages={'numpy': '1', 'qiskit': '1'}, startup_source_files=['new.py'])
    old = dict(current, startup_source_files=['old.py'])
    routes = {'own': prepared(tmp_path, 'own', owner='fixed', provider_contract=current),
              'migrated': prepared(tmp_path, 'migrated', owner='migrated', provider_contract=current),
              'grid': prepared(tmp_path, 'grid', owner='old-grid', provider_contract=old)}
    items, accepted = [], {}
    for cid, route in routes.items():
        request = dict(configuration_id=cid, method='PR_DF', route=route, N_X=[3], N_Y=[3],
                       expected=dict(configuration_id=cid),
                       execution_profile=dict(q3_evaluation_policy=hchain.EVALUATION.BOUNDED))
        accepted[cid] = dict(configuration_id=cid, N_X=[3], N_Y=[3], job=str(tmp_path/cid/'old-job'))
        items.append((cid, request, accepted[cid], None, 1))
    monkeypatch.setattr(history, 'raw_history', lambda *args, **kw: iter(items))
    plan = dict(binding=routes['own']['binding'], target=-1, compiler='test', owner='fixed',
                provider_contract=current)
    ref = dict(q3_route_owners=['migrated', 'old-grid'], q3_route_contracts={'old-grid': old})
    installed = {'PR_DF': []}
    recovered, holds, charged = history.recover(
        plan, [(ref, tmp_path, (), None)], {cid: {'M': 0} for cid in routes}, installed, {}, [])

    assert recovered == [accepted['own'], accepted['migrated'], accepted['grid']] and holds == []
    # The same PLAN charges its own earlier attempts as usual.
    assert charged == {'PR_DF': 3}
    assert [route['scope_owner'] for route in installed['PR_DF']] == ['fixed', 'migrated', 'old-grid']


def test_single_prior_plan_keeps_only_its_own_route_owner(tmp_path, monkeypatch):
    import rpe_hchain_pbs_history as history

    cases = [dict(id='kept', method='FULL_PF', rounds=['kept'])]
    write(tmp_path/'ROUND.json', dict(hchain=dict(plan=dict(sha256='m'*64), case_ids=['kept'])))
    monkeypatch.setattr(history, 'ended_pbs_preparation_part', lambda _: tmp_path)
    monkeypatch.setattr(history, 'scoped_q3_predecessor',
                        lambda *_: dict(owner='before', cases=cases,
                                        h2_q3_predecessor=dict(owner='old-grid', plan_sha256='g'*64)))
    plan = dict(owner='after', cases=cases, q3_predecessor=dict(owner='before', plan_sha256='m'*64))
    settings = dict(pbs_q3_predecessors=[dict(price_independent_plan_sha256='m'*64)])
    (ref, *_), = history.predecessors(settings, plan, None)
    assert ref['q3_route_owners'] == ['before']


def test_chained_h2_successor_recovers_retained_grid_routes_of_the_migrated_run(tmp_path, monkeypatch):
    import rpe_hchain_pbs_history as history

    routes = {'own': prepared(tmp_path, 'own', owner='migrated'),
              'grid': prepared(tmp_path, 'grid', owner='old-grid'),
              'foreign': prepared(tmp_path, 'foreign', owner='foreign')}
    items, accepted = [], {}
    for cid, route in routes.items():
        request = dict(configuration_id=cid, method='PR_DF', route=route, N_X=[3], N_Y=[3],
                       expected=dict(configuration_id=cid),
                       execution_profile=dict(q3_evaluation_policy=hchain.EVALUATION.BOUNDED))
        accepted[cid] = dict(configuration_id=cid, N_X=[3], N_Y=[3], job=str(tmp_path/cid/'old-job'))
        items.append((cid, request, accepted[cid], None, 1))
    monkeypatch.setattr(history, 'raw_history', lambda *args, **kw: iter(items))
    plan = dict(binding=routes['own']['binding'], target=-1, compiler='test', owner='fixed')
    cells = {cid: [json.loads(route['configurations'][cid]['signal_packet']['json'])['methods']['PR-DF'][0]['candidate']]
             for cid, route in routes.items()}
    ref = dict(q3_owner='migrated', q3_route_owners=['migrated', 'old-grid'], matching_q3_cases=cells,
               q3_charge_seed_ids=set(cells), q3_evaluation_policy=hchain.EVALUATION.BOUNDED)
    installed = {'PR_DF': []}
    recovered, holds, charged = history.recover(
        plan, [(ref, tmp_path, (), None)], {cid: {'M': 0} for cid in routes}, installed, {}, [])

    assert recovered == [accepted['own'], accepted['grid']] and holds == []
    assert charged == {'PR_DF': 3}
    assert [route['scope_owner'] for route in installed['PR_DF']] == ['migrated', 'old-grid']
    assert all(route['price_independent'] is True for route in installed['PR_DF'])


@pytest.mark.parametrize('declared', [True, False])
def test_chained_h2_grid_routes_keep_the_old_grid_contract(tmp_path, monkeypatch, declared):
    import rpe_hchain_pbs_history as history

    current = dict(system='H8', rank=28, packages={'numpy': '1', 'qiskit': '1'}, startup_source_files=['new.py'])
    old = dict(current, startup_source_files=['old.py'])
    routes = {'own': prepared(tmp_path, 'own', owner='migrated', provider_contract=current),
              'grid': prepared(tmp_path, 'grid', owner='old-grid', provider_contract=old)}
    items, accepted = [], {}
    for cid, route in routes.items():
        request = dict(configuration_id=cid, method='PR_DF', route=route, N_X=[3], N_Y=[3],
                       expected=dict(configuration_id=cid),
                       execution_profile=dict(q3_evaluation_policy=hchain.EVALUATION.BOUNDED))
        accepted[cid] = dict(configuration_id=cid, N_X=[3], N_Y=[3], job=str(tmp_path/cid/'old-job'))
        items.append((cid, request, accepted[cid], None, 1))
    monkeypatch.setattr(history, 'raw_history', lambda *args, **kw: iter(items))
    plan = dict(binding=routes['own']['binding'], target=-1, compiler='test', owner='fixed',
                provider_contract=current)
    cells = {cid: [json.loads(route['configurations'][cid]['signal_packet']['json'])['methods']['PR-DF'][0]['candidate']]
             for cid, route in routes.items()}
    ref = dict(q3_owner='migrated', q3_route_owners=['migrated', 'old-grid'], matching_q3_cases=cells,
               q3_charge_seed_ids=set(cells), q3_evaluation_policy=hchain.EVALUATION.BOUNDED)
    if declared:
        ref['q3_route_contracts'] = {'old-grid': old}
    installed = {'PR_DF': []}
    args = (plan, [(ref, tmp_path, (), None)], {cid: {'M': 0} for cid in routes}, installed, {}, [])
    if not declared:
        with pytest.raises(ValueError, match='differs from fixed scope'):
            history.recover(*args)
        return
    recovered, holds, _ = history.recover(*args)
    assert recovered == [accepted['own'], accepted['grid']] and holds == []


@pytest.mark.parametrize('journal', ['checkpointed', 'wal', 'changed-wal'])
def test_ended_pbs_history_keeps_charges_without_shared_sqlite_locks(tmp_path, monkeypatch, journal):
    import os
    import sqlite3
    from contextlib import closing
    import rpe_hchain_pbs_history as history
    import rpe_hchain_preparation_reuse as reuse
    from trottertracks.rpe_q3_store import digest

    queue = tmp_path/'distributed/QUEUE.sqlite3'
    queue.parent.mkdir()
    wal = queue.with_name(queue.name+'-wal')
    seed = dict(id='candidate', method='PR_DF', formula='S2', prefix=1, width_over_h=1)
    jid = 'prior-job'
    request = dict(request_id=jid, configuration_id=seed['id'], method=seed['method'])
    folder = tmp_path/'jobs'/seed['method']/jid
    folder.mkdir(parents=True)
    write(folder/'REQUEST.json', request)
    connect = sqlite3.connect

    openings = []

    def connect_with_shared_lock_error(database, *args, **kwargs):
        if database == queue.as_uri()+'?mode=ro':
            raise sqlite3.OperationalError('locking protocol')
        openings.append(database)
        return connect(database, *args, **kwargs)

    with closing(connect(queue)) as source:
        source.execute('PRAGMA journal_mode=WAL')
        source.execute('CREATE TABLE events(job_id, event, detail)')
        source.execute('CREATE TABLE jobs(method, job_id, state, request, request_sha256, attempt_id, completion_sha256)')
        source.execute('PRAGMA wal_checkpoint(TRUNCATE)')
        source.execute('INSERT INTO jobs VALUES (?,?,?,?,?,?,?)',
                       (seed['method'], jid, 'QUEUED', json.dumps(request), digest(request), None, None))
        source.execute('INSERT INTO events VALUES (?,?,?)', (jid, 'Q3_TECHNICAL_REQUEUED', '{"charged":1}'))
        source.commit()
        if journal == 'checkpointed':
            source.execute('PRAGMA wal_checkpoint(TRUNCATE)')
        original = queue.read_bytes(), wal.read_bytes()
        monkeypatch.setattr(reuse.sqlite3, 'connect', connect_with_shared_lock_error)
        if journal == 'changed-wal':
            copyfile = reuse.shutil.copyfile

            def copy_and_touch_wal(path, target):
                copyfile(path, target)
                if path == wal:
                    info = wal.stat()
                    os.utime(wal, ns=(info.st_atime_ns, info.st_mtime_ns + 1_000_000_000))

            monkeypatch.setattr(reuse.shutil, 'copyfile', copy_and_touch_wal)
            with pytest.raises(ValueError, match='Ended predecessor queue changed while being read'):
                list(history.raw_history(tmp_path, [seed], None))
            assert not openings
        else:
            assert list(history.raw_history(tmp_path, [seed], None)) == [(seed['id'], request, None, None, 1)]
            opened, = openings
            if journal == 'checkpointed':
                assert opened == queue.as_uri()+'?mode=ro&immutable=1'
            else:
                assert isinstance(opened, Path) and opened != queue and not opened.parent.exists()
        assert (queue.read_bytes(), wal.read_bytes()) == original


def test_pbs_successor_charges_completed_standby_before_adoption(tmp_path, monkeypatch):
    import sqlite3
    import rpe_hchain_pbs_history as history
    from trottertracks.rpe_q3_store import digest

    seed = dict(id='standby-case', method='PR_DF', formula='S2', prefix=1, width_over_h='1')
    route = prepared(tmp_path, seed['id'])
    request = dict(request_id='standby', method='PR_DF', configuration_id=seed['id'], N_X=[1], N_Y=[1],
                   cost=20, expected=dict(configuration_id=seed['id'],M=0), route=route,
                   origin={'defer_until_selected':True})
    stage = tmp_path/'distributed/transfers/standby/attempt'
    stage.mkdir(parents=True)
    job = tmp_path/'jobs/PR_DF/standby'
    job.mkdir(parents=True)
    write(job/'REQUEST.json', request)
    write(stage/'PROCESS_RETURN.json', dict(returncode=0, signal=None))
    write(stage/'OUTCOME.json', dict(request_id='standby', route=route['kind'], status=optimizer.PASS,
                                    MSE_lower=0, MSE_upper=0, identity=hchain.request_inputs(request)[-1]))
    for name in ('PROCESS_RETURN.json','OUTCOME.json'):
        (job/name).hardlink_to(stage/name)
    queue = tmp_path/'distributed/QUEUE.sqlite3'
    with sqlite3.connect(queue) as db:
        db.execute('CREATE TABLE jobs(method,job_id,state,request,request_sha256,attempt_id,completion_sha256,detail,host_id,adopted_epoch)')
        db.execute('INSERT INTO jobs VALUES(?,?,?,?,?,?,?,?,?,NULL)', ('PR_DF','standby','ACCEPTED',json.dumps(request),
                   digest(request),'attempt',digest(worker.result_bundle(stage)),'{}','pbs-old'))
        db.execute('CREATE TABLE events(job_id,event,detail)')
        db.execute('INSERT INTO events VALUES(?,?,?)', ('standby','Q3_TECHNICAL_REQUEUED','{"charged":1}'))
    expected = [(seed['id'], request, None, None, 2)]
    sources = [({}, tmp_path, [seed], None)]
    successor = tmp_path/'successor'
    successor.mkdir()
    cache = history.predecessor_transfer_cache(successor, sources)
    assert list(history.raw_history(tmp_path, [seed], None, transfer_cache=cache)) == expected
    cache.save()
    sealed = history.predecessor_transfer_cache(successor, sources)
    with monkeypatch.context() as patches:
        def unexpected_receipt(*args, **kwargs):
            raise AssertionError('sealed standby receipt reopened')

        patches.setattr(history, '_accepted_receipt', unexpected_receipt)
        assert list(history.raw_history(tmp_path, [seed], None, transfer_cache=sealed)) == expected
    assert sealed.sealed.hits == 1
    with sqlite3.connect(queue) as db:
        db.execute('UPDATE jobs SET adopted_epoch=200')
    (_, _, record, hold, charge), = history.raw_history(tmp_path, [seed], None)
    assert record['status'] == optimizer.PASS and hold is None and charge == 2


@pytest.mark.parametrize('cas',[False, True])
@pytest.mark.parametrize('legacy_owner',[False, True])
@pytest.mark.parametrize('price_independent',[False, True])
def test_pbs_successor_restores_adaptive_raw_result(tmp_path, cas, legacy_owner, price_independent):
    """No solver: preserve an exact old adaptive allocation after a repartition."""
    import sqlite3
    from trottertracks.rpe_q3_store import digest
    from trottertracks.rpe_hchain_mapper import mapped_case
    from trottertracks.rpe_hchain_adaptive_scope import AdaptiveCases
    from trottertracks.rpe_preparation_artifacts import ArtifactCache, reference_hchain_q3
    import rpe_hchain_pbs_history as history

    mapper = SimpleNamespace(digest=digest,rounds=lambda scope,row,lam:
                             [dict(id=digest([row['prefix'],row['kappa']]))])
    plan=dict(binding=dict(system="H8",rank=28,hamiltonian="synthetic"),owner='fixture',target=-1.,
              scope={},adaptive_kappa_mapper={'4':'1','5':'1'})
    seeds=[mapped_case(plan,dict(method='PR_DF',formula='S2',prefix=p,width_over_h='1',K=1),
                       k,mapper,plan['adaptive_kappa_mapper']) for p in (4,5) for k in (1,2,4)]
    plan['cases']=seeds
    settings=dict(plan=dict(sha256='fixed'),legacy={'fixture':True})
    part=tmp_path/'part';part.mkdir()
    old=AdaptiveCases(plan,seeds,mapper,part/'ADAPTIVE_CASES.json','fixed',preserve_seed=True)
    dynamic=mapped_case(plan,seeds[0],'1.5',mapper,plan['adaptive_kappa_mapper'])
    other=mapped_case(plan,seeds[3],'1.5',mapper,plan['adaptive_kappa_mapper'])
    for case in (dynamic,other):old._add(case)
    old.waves=[[dynamic,other]]
    cid=dynamic['id']
    route=prepared(tmp_path,cid,owner='legacy-case-owner' if legacy_owner else plan['owner'],
                   price_independent=price_independent)
    request=dict(request_id='oldjob',method='PR_DF',configuration_id=cid,N_X=[1],N_Y=[1],
                 cost=None if price_independent else 20,
                 expected=dict(configuration_id=cid,M=0),route=route)
    identity=hchain.request_inputs(request)[-1]
    distributed=part/'distributed';distributed.mkdir()
    if cas:request=reference_hchain_q3(request,ArtifactCache(distributed/'artifacts'))
    folder=part/'jobs/PR_DF/oldjob';folder.mkdir(parents=True)
    stage=distributed/'transfers/oldjob/attempt';stage.mkdir(parents=True)
    write(folder/'REQUEST.json',request)
    write(stage/'PROCESS_RETURN.json',dict(returncode=0,signal=None))
    write(stage/'OUTCOME.json',dict(request_id='oldjob',route=route['kind'],status=optimizer.PASS,
                                  MSE_lower=0,MSE_upper=0,identity=identity))
    for name in ('PROCESS_RETURN.json','OUTCOME.json'):(folder/name).hardlink_to(stage/name)
    if cas:
        nested = Path('collection-history/123/WORKER_COLLECT_RETURN.json')
        (stage/nested).parent.mkdir(parents=True)
        write(stage/nested, dict(returncode=3, signal=None))
        (folder/nested).parent.mkdir(parents=True)
        (folder/nested).hardlink_to(stage/nested)
    with sqlite3.connect(distributed/'QUEUE.sqlite3') as db:
        db.execute('CREATE TABLE jobs(method,job_id,state,request,request_sha256,attempt_id,completion_sha256,detail,host_id)')
        db.execute('INSERT INTO jobs VALUES(?,?,?,?,?,?,?,?,?)',('PR_DF','oldjob','ACCEPTED',json.dumps(request),
                   digest(request),'attempt',digest(worker.result_bundle(stage)),'{}','pbs-old'))
        db.execute('CREATE TABLE events(job_id,event,detail)')
        db.execute('INSERT INTO events VALUES(?,?,?)',('oldjob','Q3_TECHNICAL_REQUEUED','{"charged":1}'))
    sources=[({'q3_charges':{seeds[0]['id']:2}},part,seeds,old)]
    target=tmp_path/'ADAPTIVE_CASES.json'
    new,inherited=history.restore_adaptive(plan,seeds[:3],mapper,target,settings,sources)
    assert inherited and new.waves==[[dynamic]] and other['id'] not in new.ids
    new,inherited=history.restore_adaptive(plan,seeds[:3],mapper,target,settings,sources)
    assert inherited and new.waves==[[dynamic]]
    # An independently configured PLAN retains charges against its selected
    # seed without restoring the predecessor's adaptive case or its result.
    seed_id = seeds[0]['id']
    scoped_ref = dict(q3_owner=plan['owner'], q3_charge_seed_ids={seed_id},
                      q3_charges={seed_id: 2}, matching_q3_cases={seed_id: seeds[0]['rounds']},
                      q3_evaluation_policy=None)
    scoped_sources = [(scoped_ref, part, seeds, old)]
    fresh, _ = history.restore_adaptive(plan, seeds[:3], mapper, tmp_path/'NEW_ADAPTIVE_CASES.json',
                                        settings, scoped_sources)
    assert not fresh.waves and cid not in fresh.ids
    fresh_rows = {seed_id: dict(method='PR_DF', M=0, ready=False)}
    fresh_routes = {'PR_DF': []}
    assert history.recover(plan, scoped_sources, fresh_rows, fresh_routes, {}, []) == ([], [], {'PR_DF': 2})
    assert not fresh_routes['PR_DF']
    scoped_sources = [(dict(scoped_ref, q3_charge_seed_ids=set(), matching_q3_cases={}), part, seeds, old)]
    assert history.recover(plan, scoped_sources, {}, {'PR_DF': []}, {}, []) == ([], [], {})

    rows={cid:dict(method='PR_DF',M=0,ready=False)}
    routes={'PR_DF':[]};expected={}
    with pytest.raises(ValueError,match='evidence belongs to an aliased candidate'):
        history.recover(plan,sources,rows,routes,expected,[],seed_aliases={cid:'wrong-owner'})
    if legacy_owner:
        # Only the already verified route for this very candidate may
        # authorize its historical owner. A different owner or input hash
        # still fails the ordinary scope and prepared-packet checks.
        with pytest.raises(ValueError, match='route differs from fixed scope'):
            history.recover(plan,sources,rows,{'PR_DF':[]},{},[])
        wrong = dict(route, scope_owner='unrelated-owner')
        with pytest.raises(ValueError, match='route differs from fixed scope'):
            history.recover(plan,sources,rows,{'PR_DF':[wrong]},{},[])
        different = json.loads(json.dumps(route))
        different['configurations'][cid]['signal_packet']['sha256'] = '0'*64
        with pytest.raises(ValueError, match='prepared inputs conflict'):
            history.recover(plan,sources,rows,{'PR_DF':[different]},{},[])
        routes['PR_DF'].append(route)
        rows[cid]['ready'] = True
    import time
    time.sleep(1.05)
    (tmp_path/'ROUND.json').write_text('{}')
    cached=history.TransferValidationCache(tmp_path/'transfer-cache.json')
    records,holds,spent=history.recover(plan,sources,rows,routes,expected,[],transfer_cache=cached)
    assert len(records)==1 and not holds and spent=={'PR_DF':2}
    assert (cached.hits,cached.misses)==(0,1)
    cached.save()
    assert records[0]['MSE_lower']==0 and rows[cid]['ready']
    if price_independent and not legacy_owner:
        assert rows[cid]['prices'] is None
    assert routes['PR_DF'][0]['configurations']==route['configurations']
    cached=history.TransferValidationCache(tmp_path/'transfer-cache.json')
    assert history.recover(plan,sources,rows,routes,expected,records,transfer_cache=cached)==([],[],{'PR_DF':2})
    assert (cached.hits,cached.misses)==(1,0)
    # The other family does not own this result or spend its budget.
    assert history.recover(plan,sources,{}, {'PR_DF':[]},{},[])==([],[],{})
    # The original ended ledger's adopted summary may avoid reopening
    # unchanged original receipts on the next same-RUN startup.
    from unittest.mock import patch
    with sqlite3.connect(distributed/'QUEUE.sqlite3') as db:
        db.execute("INSERT INTO events VALUES(?,?,?)", ('oldjob','ADOPT',json.dumps(
            dict(accepted_summary=dict(status=optimizer.PASS,MSE_lower=0,MSE_upper=0)))))
    memo_cache=history.predecessor_transfer_cache(tmp_path,sources)
    assert history.recover(plan,sources,rows,routes,expected,records,transfer_cache=memo_cache)==([],[],{'PR_DF':2})
    memo_cache.save()
    assert len(memo_cache.adopted.entries)==1
    assert memo_cache.sealed.misses==1 and len(history.read(memo_cache.sealed.path)['entries'])==1
    # The content seal of the unchanged ended ledger needs no receipt, CAS
    # identity or file-identity check, so it also holds on another node
    # (different NFS device numbers) and with cold transfer caches.
    sealed=history.predecessor_transfer_cache(tmp_path,sources)
    sealed_rows={cid:dict(rows[cid],ready=legacy_owner)};sealed_routes={'PR_DF':list(routes['PR_DF'][:1 if legacy_owner else 0])}
    sealed_expected={}
    with patch.object(optimizer,'job_outcome',side_effect=AssertionError('sealed receipt reopened')), \
         patch.object(history.TransferValidationCache,'_signature',side_effect=AssertionError('sealed stat walk')), \
         patch.object(history,'request_inputs',side_effect=AssertionError('sealed identity recomputed')):
        sealed_records,sealed_holds,sealed_spent=history.recover(plan,sources,sealed_rows,sealed_routes,
                                                                 sealed_expected,[],transfer_cache=sealed)
    assert (sealed.sealed.hits,sealed.sealed.misses)==(1,0) and sealed.hits==0
    assert [{**r,'MSE_lower':optimizer.frac(r['MSE_lower']),'MSE_upper':optimizer.frac(r['MSE_upper'])}
            for r in sealed_records]==[{**r,'MSE_lower':optimizer.frac(r['MSE_lower']),
                                        'MSE_upper':optimizer.frac(r['MSE_upper'])} for r in records]
    assert (sealed_holds,sealed_spent)==([],{'PR_DF':2})
    assert sealed_routes['PR_DF'][0]['configurations']==route['configurations']
    assert sealed_rows[cid]['ready'] and (legacy_owner or sealed_expected==expected)
    rounded = dict(records[0], MSE_upper=optimizer.enc(
        optimizer.frac(records[0]['MSE_upper']) + Fraction('1e-16')))
    assert history.recover(plan,sources,rows,routes,expected,[rounded],
                           transfer_cache=history.predecessor_transfer_cache(tmp_path,sources)) == ([],[],{'PR_DF':2})
    # A conflicting existing record is still rejected on the sealed path.
    with pytest.raises(ValueError,match='Conflicting accepted PBS Q3 result'):
        history.recover(plan,sources,rows,routes,expected,[dict(records[0],MSE_upper=7)],
                        transfer_cache=history.predecessor_transfer_cache(tmp_path,sources))
    # An unreadable or obsolete seal is only a miss.
    memo_cache.sealed.path.write_text('{"version":"obsolete","entries":{}}')
    assert not history.predecessor_transfer_cache(tmp_path,sources).sealed.entries
    memo_cache.sealed.dirty=True;memo_cache.sealed.save()
    warm=history.predecessor_transfer_cache(tmp_path,sources);warm.sealed=None
    with patch.object(optimizer,'job_outcome',side_effect=AssertionError('unchanged receipt reopened')):
        assert history.recover(plan,sources,rows,routes,expected,records,transfer_cache=warm)==([],[],{'PR_DF':2})
    assert warm.adopted.hits==1
    # An advisory proof with the wrong identity does not make the otherwise
    # valid original result a HOLD.
    damaged=history.predecessor_transfer_cache(tmp_path,sources);damaged.sealed=None
    next(iter(damaged.adopted.entries.values()))['identity_sha']='0'*64
    assert history.recover(plan,sources,rows,routes,expected,records,transfer_cache=damaged)==([],[],{'PR_DF':2})
    assert damaged.adopted.hits==0 and not damaged.adopted.entries
    # A changed ledger summary must not become a new scientific result.
    with sqlite3.connect(distributed/'QUEUE.sqlite3') as db:
        db.execute("UPDATE events SET detail=? WHERE event='ADOPT'",(json.dumps(
            dict(accepted_summary=dict(status=optimizer.PASS,MSE_lower=99,MSE_upper=99))),))
    changed=history.predecessor_transfer_cache(tmp_path,sources)
    assert history.recover(plan,sources,rows,routes,expected,records,transfer_cache=changed)==([],[],{'PR_DF':2})
    assert changed.adopted.hits==0 and not changed.adopted.entries
    # The changed ledger content is a seal miss, and its unmatched summary
    # cannot be sealed either.
    assert (changed.sealed.hits,changed.sealed.misses)==(0,1) and not changed.sealed.dirty
    # A same-RUN restart imports the same history beside executor startup.
    # The caller's rows, routes and expected identities change only at join.
    import threading
    from run_rpe_hchain_round import PredecessorQ3Recovery
    executor=SimpleNamespace(state=SimpleNamespace(cv=threading.Condition()))
    results={}
    for background in (False,True):
        fresh_rows={cid:dict(rows[cid],ready=legacy_owner,marker='kept')}
        fresh_routes={'PR_DF':list(routes['PR_DF'][:1 if legacy_owner else 0])};fresh_expected={}
        from copy import deepcopy
        before=deepcopy([fresh_rows,fresh_routes,fresh_expected])
        started=PredecessorQ3Recovery(history,plan,sources,tmp_path,fresh_rows,fresh_routes,fresh_expected,[],
                                      seed_aliases=(),input_cache=None,background=background)
        if background:
            started.future.result()
            assert [fresh_rows,fresh_routes,fresh_expected]==before
            fresh_rows[cid]['marker']='changed meanwhile'
        result=started.join(executor if background else None)
        results[background]=(result,fresh_rows[cid]['ready'],fresh_routes,fresh_expected)
        assert fresh_rows[cid]['marker']==('changed meanwhile' if background else 'kept')
    assert results[True]==results[False] and results[True][1]
    failing=PredecessorQ3Recovery(history,plan,sources,tmp_path,rows,routes,expected,
                                  [dict(records[0],MSE_upper=7)],seed_aliases=(),input_cache=None,background=True)
    with pytest.raises(ValueError,match='Conflicting accepted PBS Q3 result'):
        failing.join(executor)
    # Exact accepted receipt cannot be replaced by an incompatible verdict.
    outcome=json.loads((stage/'OUTCOME.json').read_text());outcome['identity']['configuration_id']='different'
    write(stage/'OUTCOME.json',outcome)
    with pytest.raises(ValueError,match='accepted transfer digest differs'):
        history.recover(plan,sources,rows,routes,expected,[],transfer_cache=cached)


def test_history_seal_version_pins_the_elided_acceptance_rules():
    """A sealed import skips these checks; changing them requires a new seal version.

    Update HISTORY_SEAL_VERSION (and this digest) together whenever any of
    these rules change, so that no older seal vouches for a different rule.
    """
    import hashlib
    import inspect
    import rpe_hchain_pbs_history as history
    from trottertracks import rpe_q3_coordinator as coordinator, rpe_q3_retention as retention
    rules = (history._accepted_receipt, history._adopted_summary, history._same_bound_pair,
             history.raw_history, hchain.request_inputs, hchain.declared_provider_contract,
             hchain.EVALUATION.scoped_horizon, hchain.validate_request_price,
             hchain.validate_raw_mean, hchain.EVALUATION.valid_raw_mean, hchain.EVALUATION.bounded_raw_mean,
             hchain.INPUTS.hchain_q3_input_names, coordinator.verified_staged_result,
             coordinator.staged_result_digest, retention.retained_proofs, retention._proof_paths,
             retention._blob_path, retention._legacy_gzip_header, retention.RetainedProof.open,
             retention.checked_hexz_transfer, retention._transfer_snapshot, retention._archive_identity,
             optimizer.job_outcome)
    # v11 also covers the merged a42657 _same_bound_pair: it reads decimal text exactly as
    # before and only adds 0x text (new RUNs), so every history an existing v11 seal
    # vouches for still passes (2026-12-10 merge of the HEXZ and hex-report branches).
    # Ended queues use ledger_path with identical row and proof checks.
    # Live HEXZ preserves the original bytes. Attempts with removal records
    # take the receipt path even on a v11 seal hit. All other v11 receipts
    # keep their existing validation, so the persisted format is unchanged.
    pinned = {'hchain-pbs-history-seal-v11': 'a0bcfdd75a7601e8c00b81faae9acaabb1f17a6afd8e1d842c22c089c64468c1'}
    source = hashlib.sha256('\n'.join(inspect.getsource(f) for f in rules).encode()).hexdigest()
    assert pinned.get(history.HISTORY_SEAL_VERSION) == source


def test_empty_live_signal_scan_tracks_notifications_retries_and_exclusion(tmp_path, monkeypatch):
    import run_rpe_hchain_round as runner

    directory = tmp_path/'signals'
    directory.mkdir()
    method = 'PR_DF'
    cases = [dict(id=name, method=method, rounds=[dict(id=name)]) for name in ('one', 'two')]
    rows = {c['id']: dict(ready=False, M=0) for c in cases}
    spec = dict(methods=[method], max_new_q3_per_method={method: 'UNLIMITED'})
    readiness = runner.ScopedSignalReadiness(None)
    published, scans = {}, []
    scandir = runner.os.scandir

    def count(path):
        scans.append(path)
        return scandir(path)

    def install(excluded=(), final=False):
        return runner.install_signal_ready(None, dict(cases=cases), tmp_path, rows, {method: []}, {}, spec,
                                           excluded, final=final, readiness=readiness, signal_published=published)

    def prepare(provider, run, plan, case, **kwargs):
        if case['id'] == 'one' and not rows['one'].get('preparation_hold'):
            raise OSError('temporary')
        return dict(configuration_id=case['id'], signal_packet='fixture'), {}

    monkeypatch.setattr(runner, 'prepared_signals', prepare)
    monkeypatch.setattr(runner.os, 'scandir', count)
    assert not install() and not install()
    assert len(scans) == 1
    (directory/'one.json').touch()
    published['one'] = 1
    assert not install()
    assert install() == {method}
    (directory/'two.json').touch()  # Partial recovery without a notification.
    assert not install({'two'})
    assert install() == {method}
    assert len(scans) == 5
    assert not install() and len(scans) == 5
    assert not install(final=True) and len(scans) == 6
