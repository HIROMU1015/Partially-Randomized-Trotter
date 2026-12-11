"""Synthetic coverage of the separate exploratory and strict PR-DF paths."""
from copy import deepcopy
from fractions import Fraction
import hashlib
import json
from types import SimpleNamespace

import pytest

from trottertracks import rpe_df_closure_screening as closure
from trottertracks import rpe_method_optimizer as optimizer
from trottertracks import rpe_scaled_shots as scaled
from trottertracks.rpe_schedule_search import plan_adaptive_kappa
from trottertracks.rpe_preparation_bridge import DistributedPreparationBridge
from trottertracks.rpe_q3_coordinator import digest


def failure(residual):
    return dict(status='NUMERICAL_FAILURE', numerical_failure_reasons=[closure.FAILURE],
                numerical=dict(closure=residual, gate_pass=False, exact_tail_gate_pass=True),
                raw_corrected_independent_propagation=True, scalar_once=True,
                signal=dict(raw=[.2, .1], allowance_evidence=dict(raw_corrected_vector_closure=residual)),
                allowance=dict(u=10 * residual))


@pytest.mark.parametrize(('residual', 'eligible'), [(1e-9, False), (1.01e-9, True),
                                                    (1e-8, True), (1.01e-8, False)])
def test_screening_limits_preserve_evidence(residual, eligible):
    original = failure(residual)
    assert closure.closure_only_failure(original) == eligible
    if eligible:
        source = dict(commit='a'*40, path='df_signals/raw/m12.json')
        provisional = closure.screening_copy(original, source)
        assert provisional['signal'] == original['signal']
        assert provisional['allowance'] == original['allowance']
        assert provisional['numerical'][closure.MARKER]['original'] == source
        assert original['numerical']['gate_pass'] is False
        assert original['numerical_failure_reasons'] == [closure.FAILURE]
    original['numerical_failure_reasons'].append('HEAD_UNITARITY_GATE')
    assert not closure.closure_only_failure(original)


def test_read_the_accepted_signal_failure_without_reopening_the_attempt(tmp_path):
    directory = tmp_path/'candidate'
    workspace = 'workspace/candidate'
    source = dict(commit='a'*40)
    job_id = 'prep-'+'b'*24
    job = dict(m=12, B_configuration_id='configured', B_candidate_id='candidate',
               B_identity=dict(round=12), B_law_binding=dict(policy='fixture'),
               physical_context=dict(binding=dict(system='H4')))
    plan = dict(configuration_id='configured',
                rounds=[dict(m=m, decision='REUSE') for m in range(12)]
                + [dict(m=12, decision='REQUEST', job=job)])
    request_file = dict(plan=plan, output_directory='candidate/df_signals')
    raw = dict(failure(1e-8), **job)
    raw_path = 'candidate/df_signals/raw/m12.json'
    execution = dict(schema='PR_DF_CANDIDATE_SIGNAL_EXECUTION_V1', status='PARTIAL_OR_HELD_NO_RETRY',
                     automatic_retry=False, configuration_id='configured', requested_rounds=[12],
                     unknown_provider_calls=0, rows=[dict(m=12, status='NUMERICAL_OR_INPUT_GATE_FAILED',
                                                          raw_path=raw_path)])
    blobs = {}

    def save(value):
        data = json.dumps(value).encode()
        sha = hashlib.sha256(data).hexdigest()
        blobs[sha] = data
        return sha

    request = dict(request_id=job_id, preparation=dict(
        stage='signal', provider='DF_SIGNALS', source=source, controller_root=str(tmp_path),
        inputs={workspace+'/DF_SIGNAL_REQUEST.json': save(request_file)}, outputs=[workspace]))
    row = dict(job_id=job_id, method='PR_DF', state='ACCEPTED', host_id='fixture',
               request_sha256=digest(request), completion_sha256='c'*64, request=request)
    library = tmp_path/'jobs'/'PR_DF'/job_id
    library.mkdir(parents=True)
    receipt = dict(returncode=2, signal=None, source=source, automatic_retry=False)
    (library/'PREPARATION_RECEIPT.json').write_text(json.dumps(receipt))
    outcome = dict(status='PREPARATION_FAILED', request_id=job_id, request_sha256=row['request_sha256'],
                   stage='signal', source_manifest=source,
                   artifacts={workspace+'/df_signals/RESULT.json': save(execution),
                              'workspace/'+raw_path: save(raw)})
    outcome_path = library/'OUTCOME.json'
    outcome_path.write_text(json.dumps(outcome))
    executor = SimpleNamespace(run_dir=tmp_path, store=SimpleNamespace(row=lambda _: row),
                               _user_stop_requested=lambda: False,
                               artifact_cache=SimpleNamespace(read_verified_bytes=blobs.__getitem__))
    bridge = DistributedPreparationBridge(executor, tmp_path)
    settings = dict(exploratory_cost=True, closure_screening=True)
    assert bridge.df_closure_screening(directory, job_id, settings) == [12]
    assert bridge.df_closure_screening(directory, job_id, {}) == []
    assert closure.screening_enabled(settings, plan)
    assert not closure.screening_enabled(settings, dict(plan, terminal_reference='fixed'))
    other = deepcopy(plan)
    other['rounds'][-1]['job']['physical_context']['binding']['system'] = 'H8'
    assert not closure.screening_enabled(settings, other)
    raw['numerical_failure_reasons'].append('HEAD_UNITARITY_GATE')
    outcome['artifacts']['workspace/'+raw_path] = save(raw)
    outcome_path.write_text(json.dumps(outcome))
    assert bridge.df_closure_screening(directory, job_id, settings) == []


@pytest.mark.parametrize('system', ['H2', 'H4', 'H6', 'H8'])
def test_raw_only_pr_df_keeps_plausible_allocations_for_separate_confirmation(system):
    tau = Fraction(scaled.EPSILON)**2
    policy = dict(M=[0], grid=dict(min_k=0, max_k=0, divisor=4), compare_paper=False)
    strict = dict(configuration_id='strict', name='strict', method='PR_DF', M=0,
                  key=dict(system=system), ready=True, needs=[], prices=[20, 20],
                  signal_closure={'0': closure.closure_observation(1e-9)})
    cases = [strict, dict(strict, configuration_id='raw-only', prices=[2, 2], signal_closure={}),
             dict(strict, configuration_id='boundary', prices=None, signal_closure={}),
             dict(strict, configuration_id='failed', prices=[1, 1], signal_closure={})]
    bounds = {'strict': (tau/4, tau/2), 'raw-only': (tau/4, tau/2),
              'boundary': (tau/2, 2*tau), 'failed': (2*tau, 3*tau)}
    knowledge = {}
    backend = optimizer.FixtureBackend(lambda cid, _: bounds[cid], tau)
    search = dict(scaled_shots=policy, exploratory_cost=True)
    result = scaled.run('PR_DF', cases, knowledge, backend, search, tau, 4)
    summary = result['scaled_shots']
    assert summary['all_M_best']['configuration_id'] == 'raw-only'
    confirmations = summary['closure_validation_candidates']
    assert [row['configuration_id'] for row in confirmations] == ['raw-only', 'boundary']
    assert all(row['rounds'] == {'0': closure.closure_observation()} for row in confirmations)
    assert [row['allocation']['status'] for row in confirmations] == [optimizer.PASS, 'INCONCLUSIVE']
    restored = scaled.run('PR_DF', cases, knowledge, None, search, tau, 0)
    assert restored['scaled_shots']['closure_validation_candidates'] == confirmations
    assert restored['new_calls'] == 0


def test_provisional_q3_is_shortlisted_without_becoming_the_best(tmp_path):
    tau = Fraction(scaled.EPSILON)**2
    policy = dict(M=[12], grid=dict(min_k=0, max_k=0, divisor=4), compare_paper=False)
    search = dict(scaled_shots=policy, exploratory_cost=True)
    strict = dict(configuration_id='strict', name='strict', method='PR_DF', M=12,
                  key={}, ready=True, needs=[], prices=[100]*26,
                  signal_closure={str(m): closure.closure_observation(0) for m in range(13)})
    signal = dict(commit='a'*40, path='candidate/DF_SCREENING_BUNDLE.json')
    provisional = dict(strict, configuration_id='provisional', name='provisional', prices=[1]*26,
                       signal_source=signal, closure_screening_rounds={'12': {'closure': 1e-8}})
    knowledge = {}
    backend = optimizer.FixtureBackend(lambda *_: (tau/4, tau/2), tau)
    result = scaled.run('PR_DF', [strict, provisional], knowledge, backend, search, tau, 4)
    summary = result['scaled_shots']
    assert summary['all_M_best']['configuration_id'] == 'strict'
    assert result['stop_reason'] == 'UNRESOLVED_SCALED_SCOPE'
    assert summary['all_M_minimum_status'] == 'PROVISIONAL_EVALUATED_MINIMUM'
    [confirmation] = summary['closure_validation_candidates']
    assert confirmation['configuration_id'] == 'provisional'
    assert confirmation['rounds']['12'] == provisional['closure_screening_rounds']['12']
    selection = dict(provisional)
    selection.pop('closure_screening_rounds')
    next_result = scaled.run('PR_DF', [selection], knowledge, None, search, tau, 0)
    assert next_result['scaled_shots']['all_M_best'] is None

    proposal = dict(configuration_id='provisional', vector=(1,)*26)
    rule = dict(kind='prdf_d2_common_entry', configurations={'provisional': dict(signal_packet=signal)},
                closure_screening_rounds=provisional['closure_screening_rounds'])
    executor = object.__new__(optimizer.Executor)
    executor.method, executor.contract, executor.run_dir = 'PR_DF', 'fixture', tmp_path
    executor.route = lambda _: rule
    first = optimizer.Executor.job_dir(executor, proposal)
    rule.pop('closure_screening_rounds')
    assert optimizer.Executor.job_dir(executor, proposal) != first


def test_provisional_point_guides_kappa_without_replacing_the_strict_bracket():
    points = [dict(family='family', kappa=Fraction(kappa), status=status, **cost)
              for kappa, status, cost in (
                  (1, 'NO_FEASIBLE_FOUND', {}),
                  (2, 'FEASIBLE', {'best': 20}),
                  (4, 'CLOSURE_SCREENING_FEASIBLE', {'closure_screening_cost': 10}))]
    proposals, _, report = plan_adaptive_kappa({'family': None}, points, {'per_decision': 8})
    assert [p['kappa'] for p in proposals] == [Fraction(3, 2), Fraction(3), Fraction(8)]
    assert proposals[-1]['reason'] == 'REFINE_CLOSURE_SCREENING_KAPPA'
    assert report['global_best'] == 20


def test_closure_observation_requires_matching_independent_evidence():
    from trottertracks.rpe_df_closure_screening import recorded_closure

    def record(residual):
        return dict(raw_corrected_independent_propagation=True, numerical={'closure': residual},
                    signal={'allowance_evidence': {'raw_corrected_vector_closure': residual}})

    assert recorded_closure({}) == {'status': 'UNMEASURED', 'residual': None}
    for residual, status in [(1e-9, 'WITHIN_STRICT_TOLERANCE'), (1e-8, 'WITHIN_EXPLORATORY_TOLERANCE'),
                             (2e-8, 'OUTSIDE_TOLERANCE')]:
        assert recorded_closure(record(residual)) == {'status': status, 'residual': residual}
    assert recorded_closure(dict(record(1e-9), raw_corrected_independent_propagation=False))['status'] == 'UNMEASURED'


def test_common_kappa_uses_estimates_for_refinement_without_a_confirmed_minimum():
    from trottertracks.rpe_schedule_search import adaptive_kappa_points

    points = [dict(family='family', kappa=Fraction(k), status='PROVISIONAL_FEASIBLE',
                   closure_screening_cost=unit_cost) for k, unit_cost in [(1, 20), (2, 10), (4, 5)]]
    assert adaptive_kappa_points(points) == ([(Fraction(8), 'ADAPTIVE_PROVISIONAL_REFINEMENT')], 'OPEN')
    proposals, _, report = plan_adaptive_kappa({'family': None}, points, {'per_decision': 8})
    assert [p['kappa'] for p in proposals] == [Fraction(8)]
    assert report['global_best'] is None
