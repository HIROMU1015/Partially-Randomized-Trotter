"""Artificial gateway/controller/worker acceptance for the finite multiplier rule."""
from contextlib import redirect_stdout
from copy import deepcopy
from fractions import Fraction as F
import io
import json
import os
from pathlib import Path
import sqlite3
from types import SimpleNamespace
import sys
import tempfile
import threading
import time
import unittest
import pytest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
from trottertracks import rpe_method_optimizer as O
from trottertracks import rpe_scaled_shots as S
from trottertracks.rpe_local0_search import Gateway, load, write
from trottertracks.rpe_release_registry import register

import run_rpe_schedule_search as entry
from test_rpe_optimizer_concurrent import fixture
from test_rpe_large_shot_bounds import FIXED as DECODER_SOURCE, FIXTURE as DECODER_VIEW

TAU = F(S.EPSILON)**2
METHODS = ['FULL_PF', 'TRUNCATED_PF', 'PR_PAULI', 'PR_DF']


@pytest.mark.parametrize('producer_priority', [False, True])
def test_later_small_ready_batch_passes_unstarted_larger_history(tmp_path, monkeypatch, producer_priority):
    from run_rpe_hchain_round import HChainReadySource
    from trottertracks.rpe_optimizer_concurrent import ConcurrentExecutor, optimize
    from trottertracks.rpe_preparation_round import ReadySnapshotSource

    method = 'FULL_PF'
    problem, context, routes = fixture([method], configurations=6)
    problem['rpe'] = {'M': 0}
    policy = dict(M=[0], grid=dict(min_k=0, max_k=1, divisor=1), compare_paper=False)
    problem['search'].update(rule=S.RULE, work_conserving_search=True, controller_parallel=True,
                             finish_small_scaled_points=True, exploratory_cost=True, max_steps_per_method=None,
                             native_hchain_horizons=producer_priority, scaled_shots=policy)
    context['tau'] = TAU
    context['saved'].table.clear()
    *earlier, smaller = context['candidates']
    for candidate in earlier:
        candidate.update(prices=[F(1), F(1)], terminal_shot_minimum=12)
    smaller['prices'] = [F(1), F(1)]
    context['candidates'] = []
    executor = ConcurrentExecutor(ROOT, tmp_path/'run', routes, {}, problem, budgets={method: None},
                                  science_approved=True, prior_run_dirs=[tmp_path/'previous'])
    executor.optimizer_history_directory = tmp_path/'history'
    executor.hchain_candidate_ready = {c['configuration_id']: (time.monotonic(), None) for c in earlier}
    source = (HChainReadySource if producer_priority else ReadySnapshotSource)(executor, {})
    source.publish({c['configuration_id']: c for c in earlier}, routes, {}, set())
    second_started, published = threading.Event(), threading.Event()
    events = []

    def prior(view, candidates):
        ids = {row['configuration_id'] for row in candidates}
        if earlier[0]['configuration_id'] in ids:
            assert second_started.wait(5)
            executor.hchain_candidate_ready[smaller['configuration_id']] = (time.monotonic(), None)
            source.publish({smaller['configuration_id']: smaller}, routes, {}, set())
            source.finish_registration()
            published.set()
        elif earlier[1]['configuration_id'] in ids:
            second_started.set()
            assert published.wait(5)
        record = dict(status=O.PASS, MSE_lower=F(0), MSE_upper=F(0),
                      source='PRIOR_ROUND_JOB', allocation_rule=S.RULE)
        return {(cid, vector): record for cid in ids for vector in S.allocation_menu(0, policy)}, []

    monkeypatch.setenv('RPE_PBS_INDEPENDENT_PREPARATION', '1')
    monkeypatch.setattr('trottertracks.rpe_q3_resources.controller_cpu_count', lambda: 8)
    monkeypatch.setattr(executor.prior_history_inventory, 'configurations_without_prior_jobs', lambda *_: set())
    monkeypatch.setattr(ConcurrentExecutor, 'prior_records', prior)
    monkeypatch.setattr(ConcurrentExecutor, 'log', lambda _, **fields: events.append(fields))
    result = optimize(ROOT, problem, context=context, executor=executor, methods=[method],
                      max_new={method: 'UNLIMITED'}, ready_source=source)[method]
    starts = [row for row in events if row['event'] == 'PRIOR_READY_INGEST_START']
    assert [row['grid_k'] for row in starts] == [1, 1, 0, 1]
    assert all(row['oldest_ready_seconds'] >= row['delivery_to_submit_seconds'] >= 0 for row in starts)
    if producer_priority:
        assert starts[2]['oldest_producer_ready_seconds'] >= starts[2]['delivery_to_submit_seconds']
    assert {row['batch'] for row in starts} == {
        row['batch'] for row in events if row['event'] == 'PRIOR_READY_INGEST_END' and row['pool_wait_seconds'] >= 0}
    assert {row['batch'] for row in starts} == {
        batch for row in events if row['event'] == 'PRIOR_READY_HISTORY_AVAILABLE' for batch in row['batches']}
    assert result['evaluated_count'] == 6 * len(S.allocation_menu(0, policy))
    assert result['new_calls'] == 0


def test_late_ready_wave_reuses_the_index_warmed_by_its_first_candidate(tmp_path, monkeypatch):
    from trottertracks.rpe_optimizer_concurrent import ConcurrentExecutor, optimize
    from trottertracks.rpe_plan_history_cache import HistoryCache

    method = 'FULL_PF'
    problem, context, routes = fixture([method], configurations=8)
    problem['rpe'] = {'M': 0}
    problem['search'].update(rule=S.RULE, work_conserving_search=True, finish_small_scaled_points=True,
        exploratory_cost=True, max_steps_per_method=None,
        scaled_shots=dict(M=[0], grid=dict(min_k=0, max_k=0, divisor=1), compare_paper=False))
    context['tau'] = TAU
    context['saved'].table.clear()
    arrived = context['candidates']
    for candidate in arrived:
        candidate['prices'] = [F(1)] * 2
    context['candidates'] = []
    pending = [arrived]
    historical = arrived[0]['configuration_id']
    checked, launched = [], []
    previous = tmp_path/'previous'
    jobs = previous/'jobs'/method
    (jobs/'saved').mkdir(parents=True)
    (jobs/'saved'/'REQUEST.json').write_text(json.dumps({'configuration_id': historical}))
    executor = ConcurrentExecutor(ROOT, tmp_path/'run', routes, {}, problem, budgets={method: None},
                                  science_approved=True, prior_run_dirs=[previous])
    executor.optimizer_history_directory = tmp_path/'history'

    def prior(view, candidates):
        checked.extend(c['configuration_id'] for c in candidates)
        with HistoryCache(view.optimizer_history_directory/(method+'.sqlite3')) as cache:
            view.prior_history_inventory.index(jobs, cache)
        return {(historical, (11, 11)): dict(status=O.PASS, MSE_lower=F(0),
                MSE_upper=F(0), source='PRIOR_ROUND_JOB', allocation_rule=S.RULE)}, []

    def answer(view, proposal):
        launched.append(proposal['configuration_id'])
        return dict(status=O.PASS, MSE_lower=F(0), MSE_upper=F(0), source='ARTIFICIAL', calls=1)

    ready_source = SimpleNamespace(subscribe=lambda *args: (lambda: bool(pending), lambda: (pending.pop(), None)),
                                   has_new=lambda _: bool(pending))
    monkeypatch.setenv('RPE_PBS_INDEPENDENT_PREPARATION', '1')
    monkeypatch.setattr(ConcurrentExecutor, 'prior_records', prior)
    monkeypatch.setattr(ConcurrentExecutor, 'answer', answer)
    result = optimize(ROOT, problem, context=context, executor=executor, methods=[method],
                      max_new={method: 'UNLIMITED'}, ready_source=ready_source)
    assert checked == [historical]
    assert sorted(launched) == sorted(c['configuration_id'] for c in arrived[1:])
    assert result[method]['evaluated_count'] == len(arrived)


def test_independent_selector_submits_first_point_before_registering_later_points(monkeypatch):
    method = 'FULL_PF'
    registered = []
    offered = []
    published = []
    search = dict(exploratory_cost=True, finish_small_scaled_points=True,
                  scaled_shots=dict(M=[0], grid=dict(min_k=-1, max_k=0, divisor=1), compare_paper=False))
    earlier = dict(configuration_id='earlier', name='earlier', method=method, ready=True,
                       key={}, needs=[], M=0, prices=[F(1)] * 2, terminal_shot_minimum=6)
    later = dict(earlier, configuration_id='later', name='later', terminal_shot_minimum=11)
    copies = []

    def answer(proposal):
        offered.append((proposal['configuration_id'], proposal['smallest_grid_k'], list(registered)))
        return dict(status=O.PASS, MSE_lower=F(0), MSE_upper=F(0), calls=1, source='ARTIFICIAL')

    def unexpected_owner_lookup(*args):
        pytest.fail('initial absence was established before this candidate was registered')

    menu = S.allocation_menu

    def build_menu(*args, **kwargs):
        copies.append(1)
        return menu(*args, **kwargs)

    monkeypatch.setattr(S, 'allocation_menu', build_menu)
    result = S.run(method, [later, earlier], {}, SimpleNamespace(answer=answer), search, TAU, None,
        small_point_admission=lambda point, *, wait: published.append(point) or True,
        allocation_owners=unexpected_owner_lookup, empty_initial_history={'earlier', 'later'},
        on_input_registration=registered.append)
    assert offered[0] == ('earlier', -1, [])
    assert published[0] == (-1, 0)
    assert registered == [2]
    assert [(cid, k) for cid, k, _ in offered] == [('earlier', -1), ('later', 0)]
    assert copies == [1]
    assert len(result['by_configuration']) == 2


def test_independent_selector_keeps_an_owned_allocation_below_the_shot_floor():
    method = 'FULL_PF'
    search = dict(exploratory_cost=True, finish_small_scaled_points=True,
                  scaled_shots=dict(M=[0], grid=dict(min_k=-1, max_k=0, divisor=1), compare_paper=False))
    candidate = dict(configuration_id='owned', name='owned', method=method, ready=True,
                     key={}, needs=[], M=0, prices=[F(1)] * 2, terminal_shot_minimum=11)
    checked, offered = [], []

    def owners(cid, vectors):
        checked.append((cid, vectors))
        return {(6, 6)}

    def answer(proposal):
        offered.append(proposal['vector'])
        return dict(status=O.PASS, MSE_lower=F(0), MSE_upper=F(0), calls=0, source='ARTIFICIAL')

    S.run(method, [candidate], {}, SimpleNamespace(answer=answer), search, TAU, None,
          small_point_admission=lambda *args, **kwargs: True, allocation_owners=owners)
    assert checked == [('owned', [(6, 6)])]
    assert offered == [(6, 6)]


@pytest.mark.parametrize('late_arrival', [False, True])
def test_independent_selector_refills_before_a_large_registration_finishes(late_arrival):
    method = 'FULL_PF'
    search = dict(exploratory_cost=True, finish_small_scaled_points=True, q3_execute_during_input_wait=True,
                  scaled_shots=dict(M=[0], grid=dict(min_k=-1, max_k=0, divisor=1), compare_paper=False))
    base = dict(method=method, ready=True, key={}, needs=[], M=0, prices=[F(1)] * 2)
    wave = [dict(base, configuration_id=f'candidate-{i}', name=f'candidate-{i}', terminal_shot_minimum=11)
            for i in range(130)]
    wave.append(dict(base, configuration_id='earlier', name='earlier', terminal_shot_minimum=6))
    pending = [wave] if late_arrival else []
    registered, offered, adopted = [], [], []

    def owners(configuration_id, vectors):
        registered.append(configuration_id)
        return set()

    def standby(choice, proposals):
        if choice is None and proposals:
            offered.append(len(registered))
            assert all(row['origin']['defer_until_selected'] is True for row in proposals)

    def answer(proposal):
        assert 'defer_until_selected' not in proposal['origin']
        adopted.append((proposal['configuration_id'], len(registered)))
        return dict(status=O.PASS, MSE_lower=F(0), MSE_upper=F(0), calls=1, source='ARTIFICIAL')

    def refresh():
        return (pending.pop() if pending else []), {}

    S.run(method, [] if late_arrival else wave, {}, SimpleNamespace(answer=answer), search, TAU, None,
          small_point_admission=lambda point, *, wait: True, allocation_owners=owners,
          refresh_ready=refresh, submit_standby=standby)

    assert offered and 0 < offered[0] < len(wave) - 1
    assert adopted[0] == ('earlier', len(wave) - 1)


def test_new_ready_releases_the_first_point_during_higher_tier_registration():
    method = 'PR_DF'
    search = dict(exploratory_cost=True, finish_small_scaled_points=True, q3_execute_during_input_wait=True,
                  scaled_shots=dict(M=[0, 1], grid=dict(min_k=-1, max_k=0, divisor=1), compare_paper=False))
    first = dict(method=method, configuration_id='first', name='first', M=0, ready=False,
                 needs=['SIGNAL'], key={}, prices=[F(1)] * 2)
    higher = [dict(first, M=1, configuration_id=f'higher-{i}', name=f'higher-{i}', ready=True,
                   needs=[], prices=[F(2)] * 4, terminal_shot_minimum=11) for i in range(130)]
    released = dict(first, ready=True, needs=[])
    arrivals = [higher]
    seen, focus, adopted = [], [], []

    def lookup(needs):
        if not seen:
            assert focus == [frozenset({'first'})]
            arrivals.append([released])
        seen.extend(cid for cid, _ in needs)
        return {cid: set() for cid, _ in needs}

    def answer(proposal):
        if not adopted:
            assert proposal['configuration_id'] == 'first'
            assert 0 < len(seen) < len(higher)
        adopted.append((proposal['configuration_id'], proposal['vector']))
        return dict(status=O.PASS, MSE_lower=F(0), MSE_upper=F(0), calls=1, source='ARTIFICIAL')

    S.run(method, [first], {}, SimpleNamespace(answer=answer), search, TAU, None,
          small_point_admission=lambda point, *, wait: True, allocation_owners=lambda *_: set(),
          allocation_owner_batch=lookup, await_ready=lambda: False,
          submit_standby=lambda choice, rows: None,
          refresh_ready=lambda: (arrivals.pop(0) if arrivals else [], {}),
          ready_updates_pending=lambda: bool(arrivals),
          on_preparation_input_wait=lambda _, ids: focus.append(ids))
    assert focus[-1] == frozenset()
    assert len(seen) == len(higher)


def test_frontier_diagnostics_sample_a_wait_without_changing_selection():
    search = dict(exploratory_cost=True, finish_small_scaled_points=True,
                  scaled_shots=dict(M=[0], grid=dict(min_k=-1, max_k=0, divisor=1), compare_paper=False))
    method = 'PR_DF'
    candidates = [dict(method=method, configuration_id=f'wait-{i}', name=f'wait-{i}', M=0,
                       ready=False, needs=['SIGNAL_OR_PRICE_EVIDENCE'], key={}) for i in range(25)]
    candidates[0]['history_pending'] = True
    events = []

    def unexpected_answer(*_):
        pytest.fail('A waiting candidate must not be dispatched')

    def run(observe=None):
        return S.run(method, deepcopy(candidates), {}, SimpleNamespace(answer=unexpected_answer),
                     search, TAU, None, await_ready=lambda: False,
                     on_frontier_diagnostic=observe)

    expected = run()
    actual = run(events.append)
    assert actual == expected
    wait = next(row for row in events if row['reason'] == 'INPUT_WAITING')
    assert (wait['grid_k'], wait['M']) == (-1, 0)
    assert (wait['ready_candidates'], wait['missing_candidates'], wait['blocking_at_point']) == (0, 25, 25)
    assert len(wait['inputs']) == 20
    assert wait['inputs'][0]['condition'] == 'stage_history:prior_validation_pending'
    assert wait['inputs'][1]['condition'] == 'register:candidate_not_ready'


def test_independent_selector_offers_verified_ready_before_reading_another_cohort():
    method = 'PR_DF'
    search = dict(exploratory_cost=True, finish_small_scaled_points=True, q3_execute_during_input_wait=True,
                  scaled_shots=dict(M=[0, 1], grid=dict(min_k=-1, max_k=0, divisor=1), compare_paper=False))
    earlier = [dict(method=method, configuration_id=f'input-{i}', name=f'input-{i}', M=0,
                    ready=False, needs=['SIGNAL'], key={}, prices=None) for i in range(130)]
    ready = dict(method=method, configuration_id='ready', name='ready', M=1, ready=True,
                 needs=[], key={}, prices=None)
    arrivals = [[ready], [dict(earlier[0], ready=True, needs=[])]]
    offered, selected = [], []

    def refresh():
        if len(arrivals) == 1:
            assert offered
            assert not selected
        return (arrivals.pop(0) if arrivals else []), {}

    def standby(choice, proposals):
        for row in proposals:
            if choice is None and row['configuration_id'] == 'ready':
                assert row['origin']['defer_until_selected']
                offered.append(row['vector'])

    def answer(proposal):
        selected.append((proposal['configuration_id'], proposal['vector']))
        return dict(status=O.PASS, MSE_lower=F(0), MSE_upper=F(0), calls=1, source='ARTIFICIAL')

    S.run(method, earlier, {}, SimpleNamespace(answer=answer), search, TAU, None,
          small_point_admission=lambda point, *, wait: True, allocation_owners=lambda *_: set(),
          allocation_owner_batch=lambda needs: {cid: set() for cid, _ in needs},
          refresh_ready=refresh, ready_updates_pending=lambda: bool(arrivals),
          await_ready=lambda: bool(arrivals), submit_standby=standby,
          input_registrations_pending=lambda: bool(arrivals))
    assert [cid for cid, _ in selected] == ['input-0', 'ready']
    assert offered[0] == selected[1][1]


@pytest.mark.parametrize('throttled', [False, True])
def test_resumed_registration_bounds_slow_waiting_standby_reoffers(monkeypatch, throttled):
    method = 'FULL_PF'
    search = dict(exploratory_cost=True, finish_small_scaled_points=True, q3_execute_during_input_wait=True,
                  scaled_shots=dict(M=[0], grid=dict(min_k=-1, max_k=0, divisor=1), compare_paper=False))
    base = dict(method=method, ready=True, key={}, needs=[], M=0, prices=[F(1)] * 2)
    wave = [dict(base, configuration_id=f'candidate-{i}', name=f'candidate-{i}', terminal_shot_minimum=11)
            for i in range(1000)]
    wave.append(dict(base, configuration_id='earlier', name='earlier', terminal_shot_minimum=6))
    pending = [wave]
    registered, offered, adopted = [], [], []
    clock = [0.]
    monkeypatch.setattr(S, 'monotonic', lambda: clock[0])

    def owners(configuration_id, vectors):
        registered.append(configuration_id)
        return set()

    def standby(choice, proposals):
        if choice is None and proposals:
            # A re-offer that reads the queue ledger takes ten seconds.
            clock[0] += 10
            offered.append(len(registered))

    def answer(proposal):
        adopted.append((proposal['configuration_id'], len(registered)))
        return dict(status=O.PASS, MSE_lower=F(0), MSE_upper=F(0), calls=1, source='ARTIFICIAL')

    def refresh():
        return (pending.pop() if pending else []), {}

    S.run(method, [], {}, SimpleNamespace(answer=answer), search, TAU, None,
          small_point_admission=lambda point, *, wait: True, allocation_owners=owners,
          refresh_ready=refresh, submit_standby=standby,
          history_catchup=(lambda: True) if throttled else None)

    during = [count for count in offered if count < len(wave) - 1]
    if throttled:
        # Registration proceeds without waiting for a re-offer per batch,
        # but the first batch is still offered to the queue.
        assert len(during) == 1
    else:
        assert len(during) >= 10
    assert adopted[0] == ('earlier', len(wave) - 1)


@pytest.mark.parametrize('common_controller',[False,True])
def test_width_report_child_resumes_without_waiting_for_report_generation(tmp_path, monkeypatch, common_controller):
    if common_controller:
        old = tmp_path/'old-evidence'
        (old/'scripts').mkdir(parents=True)
        (old/'scripts/run_rpe_method_optimizer.py').write_text('raise RuntimeError("OLD REPORT ENTRY IMPORTED")\n')
        monkeypatch.setattr(entry,'ROOT',old)
        monkeypatch.setattr(entry,'COMMON_CONTROLLER_SOURCE','a'*40)
    driver = entry.WidthDriver.__new__(entry.WidthDriver)
    driver.run, driver.spec, driver.scaled_shots = tmp_path, {}, True
    write(tmp_path/'NORMAL_DRIVER.json', dict(pid=os.getpid()))
    row = dict(best=None, pending_request=None, stop_reason='WAITING_FOR_INPUTS',
               ready_candidates=[], not_ready_candidates=[], evaluated_count=0)
    result = {'FULL_PF': row}
    with patch.object(entry, 'FIXED_RUN_WORKER_TRIAL', {}, create=True):
        driver.report(result)
        row['evaluated_count'] = 1
        driver.report(result)
        assert driver._report is not None
        assert driver._report[0].wait(timeout=10) == 0
        driver.finish_report()
    assert load(tmp_path/'ROUND_RESULT.json')['methods']['FULL_PF']['evaluated_count'] == 1
    assert 'WIDTH_QUEUE_REPORT' in (tmp_path/'ROUND_STAGES.jsonl').read_text()


def test_width_report_reuses_exact_display_bounds_across_renderers(tmp_path):
    cli = entry.K.CLI
    row = dict(best=None, pending_request=None, stop_reason='WAITING_FOR_INPUTS',
               ready_candidates=[], not_ready_candidates=[], evaluated_count=0,
               bounds={'numerator': str(2**2048), 'denominator': str(3**2048)})
    result = {'FULL_PF': row}
    entry.write_width_report(tmp_path, cli, {}, result, 'fixed')
    expected = (tmp_path/'ROUND_RESULT.json').read_bytes()
    with patch.object(cli, '_decimal_parts', side_effect=AssertionError('cached bounds must be reused')):
        entry.write_width_report(tmp_path, cli, {}, result, 'new-evidence-head')
    round_report = load(tmp_path/'ROUND_RESULT.json')
    assert round_report['optimizer_source'] == 'new-evidence-head'
    assert round_report['methods'] == json.loads(expected)['methods']


def test_pbs_continuing_width_report_leaves_controller_available_and_checks_owner(tmp_path, monkeypatch):
    from trottertracks.rpe_pbs_attempt_control import CONTROLLER_ROLLOVER_ENV

    monkeypatch.setenv(CONTROLLER_ROLLOVER_ENV, str(tmp_path))
    driver = entry.WidthDriver.__new__(entry.WidthDriver)
    driver.run, driver.spec, driver.scaled_shots = tmp_path, {}, True
    directory = tmp_path/'distributed'
    directory.mkdir()
    write(directory/'ENDPOINT.json', dict(pid=os.getpid()))
    row = dict(best=None, pending_request=None, stop_reason='WORK_SLICE_YIELDED',
               ready_candidates=[], not_ready_candidates=[], evaluated_count=0)
    result = {'PR_DF': row}
    cli = entry.K.CLI
    entry.write_width_report(tmp_path, cli, {}, result, 'fixed')
    row['evaluated_count'] = 1
    driver.report(result)
    assert driver._report[0].wait(timeout=10) == 0
    driver.finish_report()
    assert load(tmp_path/'ROUND_RESULT.json')['methods']['PR_DF']['evaluated_count'] == 1

    write(directory/'ENDPOINT.json', dict(pid=os.getpid() + 1))
    row['evaluated_count'] = 2
    entry.write_width_report(tmp_path, cli, {}, result, 'fixed',
                             owner=('distributed/ENDPOINT.json', os.getpid()))
    assert load(tmp_path/'ROUND_RESULT.json')['methods']['PR_DF']['evaluated_count'] == 1

    row['stop_reason'] = 'UNKNOWN_RESULT'
    driver.report(result)
    assert load(tmp_path/'ROUND_RESULT.json')['methods']['PR_DF']['stop_reason'] == 'UNKNOWN_RESULT'


def test_width_report_defers_only_pending_display_on_live_rollover(tmp_path, monkeypatch):
    from trottertracks.rpe_pbs_attempt_control import CONTROLLER_ROLLOVER_ENV

    monkeypatch.setenv(CONTROLLER_ROLLOVER_ENV, str(tmp_path))
    driver = entry.WidthDriver.__new__(entry.WidthDriver)
    driver.run = tmp_path
    driver._deferred_report = io.BytesIO(b'display')
    snapshot = driver._deferred_report
    write(tmp_path/'STOP_REQUESTED.json', dict(reason='PBS_BLOCK_HANDOFF',
          controller_rollover=dict(protocol=1)))
    with patch.object(driver, 'render_snapshot') as render:
        driver.finish_report()
        render.assert_not_called()
    assert snapshot.closed
    assert driver._deferred_report is None

    driver._deferred_report = io.BytesIO(b'display')
    write(tmp_path/'STOP_REQUESTED.json', dict(reason='USER_REQUESTED_STOP'))
    with patch.object(driver, 'render_snapshot') as render:
        driver.finish_report()
        render.assert_called_once()


def test_retired_rollover_snapshot_cannot_publish_over_its_replacement(tmp_path):
    pending = tmp_path/entry.ROLLOVER_WIDTH_REPORT
    pending.write_bytes(b'older snapshot')
    newer = tmp_path/'replacement'
    newer.write_bytes(b'newer snapshot')
    with pending.open('rb') as snapshot:
        newer.replace(pending)
        entry.write_width_report(tmp_path, entry.K.CLI, {}, {}, 'fixed',
                                 pending=os.fstat(snapshot.fileno()))
    assert pending.read_bytes() == b'newer snapshot'
    assert not (tmp_path/'ROUND_RESULT.json').exists()


def test_report_cache_keeps_working_set_above_old_limit():
    cli = entry.K.CLI
    # The synthetic values exercise a working set larger than the old FIFO.
    values = [F(2**300+i, 3**300) for i in range(16400)]
    cache = {}
    first = cli.slim(values, bound_cache=cache)
    assert len(cache) == len(set(values))
    with patch.object(cli, '_decimal_parts', side_effect=AssertionError('second report must reuse bounds')):
        assert cli.slim(values, bound_cache=cache) == first
    cli.slim(values[:2], bound_cache=cache)
    assert len(cache) == 2


def test_shorter_horizon_uses_its_registered_route_when_base_route_is_missing():
    base = dict(configuration_id='base', name='base', method='FULL_PF', key={}, ready=True,
                needs=[], execution_needs=['Q3_ROUTE_CONFIGURATION_OR_TEMPLATE'], prices=[F(1)]*26,
                terminal_shot_minimum=200)
    short_id = S.projection_id('base', 12, 11)
    execution = SimpleNamespace(route=lambda cid: {'configuration_ids': [short_id]} if cid == short_id else None,
                                refresh_execution_hold=lambda cid: None)
    base_result, short = S.horizon_candidates([base], {'rpe': {'M': 12}}, small_policy((11,12)), execution)
    assert base_result['execution_needs'] == ['Q3_ROUTE_CONFIGURATION_OR_TEMPLATE']
    assert short['configuration_id'] == short_id and not short['execution_needs']
    assert len(short['prices']) == 24
    assert base_result['terminal_shot_minimum'] == 200
    assert 'terminal_shot_minimum' not in short


def small_policy(horizons=(11,12,13)):
    return S.settings(dict(M=list(horizons), grid=dict(min_k=-12,max_k=-11,divisor=4), compare_paper=False))


class ScaleTests(unittest.TestCase):
    def test_horizon_request_does_not_repeat_the_base_preparation(self):
        problem = {'rpe': {'M': 12}, 'problem': {'system': 'H4'}}
        policy = small_policy()
        base = dict(configuration_id='saved-base', name='saved-base', method='FULL_PF',
                    key={}, ready=False, needs=['SIGNAL'], M=12)
        candidates = S.horizon_candidates([base], problem, policy)
        outcome = S.run('FULL_PF', candidates, {}, lambda *args: self.fail('Unprepared Q3 dispatched'),
                        dict(scaled_shots=policy), TAU, 4)
        extension = next(r for r in outcome['input_requests'] if r['M'] == 13)
        self.assertEqual(extension['base_preparation_needs'], ['SIGNAL'])
        self.assertEqual(extension['signal_rounds'], [13])
        self.assertEqual(extension['price_round_axes'], [{'m': 13, 'axis': axis} for axis in ('X', 'Y')])
        self.assertEqual(extension['evaluator_preflight_needs'], ['OUTSIDE_VALIDATED_R3_SCALAR_EQUIVALENCE_DOMAIN'])
        self.assertEqual(next(r for r in outcome['input_requests'] if r['M'] == 11)['signal_rounds'], [])
        self.assertEqual(outcome['new_calls'], 0)

    @unittest.skipUnless((DECODER_VIEW/'src/trottertracks/rpe_total_risk.py').is_file(),
                         'requires the fixed Z1+T1 source view')
    def test_normal_start_and_resume_with_large_shot_evidence(self):
        for horizon in (12, 13):
            with self.subTest(M=horizon):
                self.normal_start_and_resume_with_large_shot_evidence(horizon)

    @unittest.skipUnless((DECODER_VIEW/'src/trottertracks/rpe_total_risk.py').is_file(),
                         'requires the fixed Z1+T1 source view')
    def test_exploratory_start_and_resume_without_prices(self):
        self.normal_start_and_resume_with_large_shot_evidence(13, exploratory=True)

    def normal_start_and_resume_with_large_shot_evidence(self, horizon, *, exploratory=False):
        method = 'FULL_PF'
        with tempfile.TemporaryDirectory(prefix='artificial-large-shots-') as tmp:
            root = Path(tmp)
            problem, context, routes = fixture([method], configurations=1, steps=100)
            problem.update(problem=dict(system='ARTIFICIAL_SCALED_SHOTS',
                                        hamiltonian_data=dict(expected=dict(fragment_count=10))),
                           rpe=dict(M=horizon), execution_routes=routes)
            problem['accuracy']['epsilon_E_decimal'] = S.EPSILON
            context['saved'].table.clear()
            context['tau'] = TAU
            context['candidates'][0].update(M=horizon, prices=None if exploratory else [1]*(2*(horizon+1)))
            routes[method][0]['artificial'].update(tau=str(TAU), finite_support_fixture=dict(
                view=str(DECODER_VIEW), commit=DECODER_SOURCE, target=0.0))
            profile = dict(host_id='local',root=str(ROOT),interpreter=sys.executable,
                           slots=1,route_views={},work_dir=str(root/'worker'))
            spec = dict(round_id='TEMPLATE',methods=[method],science_approved=False,
                        max_new_q3_per_method={method:2},
                        executor=dict(scheduler='concurrent',max_concurrent_jobs=1,large_shot_bounds=True,
                                      distributed=dict(port=0,local_worker=profile)))
            if exploratory:
                spec['search_overrides'] = dict(exploratory_cost=True, controller_parallel=True)
            write(root/'PROBLEM.json',problem)
            write(root/'ROUND.json',spec)
            config = dict(problem=str(root/'PROBLEM.json'), round=str(root/'ROUND.json'),
                          entry='schedule',state_directory=str(root/'state'),code_root=str(ROOT),
                          code_source='ARTIFICIAL_TEST',computation_source='ARTIFICIAL_FIXED',
                          python=sys.executable)

            def launch(run, problem, selected):
                launch_receipt = dict(invocation_id='artificial-large-shot')
                write(run/'LAUNCH.json', launch_receipt)
                with redirect_stdout(io.StringIO()):
                    entry.main(['--problem',str(run/'PROBLEM.json'),'--round',str(run/'ROUND.json'),
                                '--run-dir',str(run)])
                write(run/'EXIT.json',dict(launch_receipt,returncode=0))

            gateway=Gateway(config,preflight=lambda *a:dict(status='PASS',artificial=True),launch=launch)
            scope = dict(methods=[method],scaled_shots=dict(M=[horizon],grid=dict(min_k=16,max_k=16,divisor=4),
                                                           compare_paper=False))
            with patch.object(O,'prepare',return_value=context):
                result = gateway.handle(dict(action='start',instruction='Artificial finite support',scope=scope))
                run = Path(result['run_directory'])
                outcomes = {p: p.read_bytes() for p in run.glob('jobs/*/*/OUTCOME.json')}
                self.assertTrue(outcomes)
                if exploratory:
                    report = load(run/'ROUND_RESULT.json')['methods'][method]
                    self.assertIsNone(report['best'])
                    self.assertEqual(report['stop_reason'], 'UNRESOLVED_SCALED_SCOPE')
                    self.assertEqual(report['by_configuration'][0]['minimum_status'], 'MSE_PASS_COST_UNAVAILABLE')
                    self.assertTrue(all(load(p.with_name('REQUEST.json'))['cost'] is None for p in outcomes))
                expected = [16*n for n in S.base_shots(horizon)]
                large = [load(p) for p in outcomes if load(p)['identity']['allocation'][0]['N_X'] == expected[0]]
                self.assertEqual(len(large), 1)
                self.assertEqual(large[0]['status'], O.PASS)
                self.assertEqual(large[0]['evaluator'], 'RPE_FINITE_SUPPORT_MSE_V1')
                self.assertEqual(large[0]['identity']['M'], horizon)
                for axis in ('N_X', 'N_Y'):
                    self.assertEqual([row[axis] for row in large[0]['identity']['allocation']], expected)
                with sqlite3.connect(run/'distributed/QUEUE.sqlite3') as store:
                    before = store.execute('select job_id,attempt_id,state from jobs order by job_id').fetchall()
                self.assertTrue(all(state == 'ACCEPTED' for _, _, state in before))
                events = root/'worker'/'WORKER_EVENTS.jsonl'

                def worker_launches():
                    return [row for row in map(json.loads, events.read_text().splitlines()) if row['event'] == 'LAUNCH']

                started = worker_launches()
                self.assertCountEqual([(row['job_id'], row['attempt_id']) for row in started],
                                      [(job, attempt) for job, attempt, _ in before])
                gateway.handle(dict(action='resume', run_id=result['run_id'], instruction='Artificial finite support'))
                self.assertEqual(outcomes, {p:p.read_bytes() for p in run.glob('jobs/*/*/OUTCOME.json')})
                with sqlite3.connect(run/'distributed/QUEUE.sqlite3') as store:
                    after = store.execute('select job_id,attempt_id,state from jobs order by job_id').fetchall()
                self.assertEqual(before,after)
                resumed = worker_launches()
                self.assertEqual(started, resumed)
                resources = []
                for path in (root/'worker').rglob('ARTIFICIAL_RESOURCE.json'):
                    outcome = load(path.with_name('OUTCOME.json'))
                    first_shot = outcome['identity']['allocation'][0]['N_X']
                    resources.append(dict(load(path), first_axis_shots=first_shot))
                self.assertEqual(len(resources), len(before))
                return dict(M=horizon, shots=expected, launches=len(started), launches_on_resume=len(resumed)-len(started),
                            status=large[0]['status'], upper=large[0]['MSE_upper'],
                            worker_resources=sorted(resources, key=lambda row: row['first_axis_shots']))

    def test_ceil_exact_even_around_integer_and_aliases(self):
        self.assertEqual(S.base_shots(11), list(range(55, 10, -4)))
        self.assertEqual(S.base_shots(12), list(range(59, 10, -4)))
        self.assertEqual(S.base_shots(13), list(range(63, 10, -4)))
        self.assertEqual(S.dyadic_count(64, -12, 4), 8)
        self.assertEqual(S.dyadic_count(64, -11, 4), 10)
        self.assertEqual(S.paper_counts([59,11], F(2)), [161,30])
        self.assertEqual(S.paper_counts([11], F(10**45)), [12])
        p = S.settings(dict(M=[0], grid=dict(min_k=-17,max_k=-13,divisor=4)))
        menu = S.allocation_menu(0,p)
        self.assertLess(len(menu),6)
        self.assertEqual(sum(len(rows) for rows in menu.values()),6)
        p = S.settings(dict(M=[0], grid=dict(min_k=0,max_k=0,divisor=4)))
        panel = S.allocation_menu(0,p,kappa=F(2))
        self.assertEqual([x['kind'] for x in panel[11,11]],['GRID','UNIT_REFERENCE'])
        self.assertEqual([x['kind'] for x in panel[30,30]],['PAPER_REFERENCE'])

    @staticmethod
    def candidate(cid, prices, *, M=0, kappa='4'):
        return dict(configuration_id=cid,name=cid,method='PR_PAULI',key={'L_D':3,'formula':'2nd'},M=M,
                    kappa_value=kappa,ready=True,needs=[],labels=[],prices=prices)

    @staticmethod
    def bounds(pass_):
        n=TAU/2 if pass_ else 2*TAU
        return n,n

    def test_same_kappa_several_allocations_and_comparison_excluded(self):
        # Grid shot counts are 6, 8, 11. The exact paper reference has 19.
        candidate=self.candidate('c', [1,1])
        asks=[]
        def answer(cid, vector):
            asks.append(vector)
            return self.bounds(vector[0] in (6,19))
        policy = S.settings(dict(M=[0],grid=dict(min_k=-2,max_k=0,divisor=2)))
        result=S.run('PR_PAULI',[candidate],{},O.FixtureBackend(answer,TAU),dict(scaled_shots=policy),TAU,None)
        self.assertEqual(asks,[(6,6),(19,19)])
        row,=result['by_configuration']
        self.assertEqual(row['best']['N_X'],[6])
        self.assertEqual(row['comparison_best']['N_X'],[19])
        self.assertEqual(row['minimum_status'],'GRID_MINIMUM_CONFIRMED')
        self.assertEqual({x['status'] for x in row['allocations']},{O.PASS,'COST_PRUNED'})
        pass_which=[(6,6),(8,8),(11,11)]
        flaky = [False,True,False]
        calls=[]
        def nonmonotone(cid, vector):
            calls.append(vector)
            return self.bounds(flaky[pass_which.index(vector)])
        result=S.run('PR_PAULI',[candidate],{},O.FixtureBackend(nonmonotone,TAU),
            dict(scaled_shots=dict(policy,compare_paper=False)),TAU,None)
        self.assertEqual(calls,pass_which[:2])
        self.assertEqual(result['by_configuration'][0]['best']['N_X'],[8])

    def test_user_stop_keeps_the_pending_multiplier_and_reason(self):
        p = S.settings(dict(M=[0], grid=dict(min_k=0, max_k=0, divisor=4)))
        c = self.candidate('c', [2, 2])
        result = S.run('PR_PAULI', [c], {}, None, dict(scaled_shots=p), TAU, 1,
                       flagged_stop=lambda: True)
        self.assertEqual(result['stop_reason'], 'USER_REQUESTED_STOP')
        self.assertEqual(result['pending_request']['status'], 'PENDING')
        self.assertEqual(result['new_calls'], 0)

    def test_rollover_does_not_refresh_or_rank_a_new_selector_wave(self):
        policy = S.settings(dict(M=[0], grid=dict(min_k=0, max_k=0, divisor=4)))
        candidate = self.candidate('c', [2, 2])
        def unexpected():
            self.fail('selector started another history or priority wave after rollover')
        result = S.run('PR_PAULI', [candidate], {}, None, dict(scaled_shots=policy), TAU, 1,
                       refresh_ready=unexpected, proposal_estimator=unexpected, rollover_requested=lambda: True)
        self.assertEqual(result['stop_reason'], 'USER_REQUESTED_STOP')
        self.assertEqual(result['new_calls'], 0)

    def test_rollover_wakes_deferrals_as_a_resumable_stop(self):
        policy = S.settings(dict(M=[0], grid=dict(min_k=0, max_k=0, divisor=4)))
        candidate = self.candidate('c', [2, 2])
        rolling = False
        def await_dispatch(_):
            nonlocal rolling
            rolling = True
            return False
        result = S.run('PR_PAULI', [candidate], {}, None, dict(scaled_shots=policy), TAU, 1,
                       answer_now=lambda _: dict(status='DISPATCH_PENDING', job_id='owned', calls=0),
                       await_dispatch=await_dispatch, rollover_requested=lambda: rolling)
        self.assertTrue(rolling)
        self.assertEqual(result['stop_reason'], 'USER_REQUESTED_STOP')
        self.assertEqual(result['new_calls'], 0)

    def test_independent_rollover_skips_grid_report_after_dispatch_wait(self):
        policy = S.settings(dict(M=[0], grid=dict(min_k=0, max_k=0, divisor=4)))
        rolling = False

        def await_dispatch(_):
            nonlocal rolling
            rolling = True
            return False

        for may_defer, budget in ((True, None), (False, None), (True, 1)):
            with self.subTest(may_defer=may_defer, budget=budget):
                rolling = False
                report = []
                result = S.run('PR_PAULI', [self.candidate('c', [2, 2])], {}, None,
                    dict(scaled_shots=policy), TAU, budget,
                    answer_now=lambda _: dict(status='DISPATCH_PENDING', job_id='owned', calls=0),
                    await_dispatch=await_dispatch, rollover_requested=lambda: rolling,
                    defer_rollover_report=lambda: may_defer, after_drain=report.append)
                self.assertTrue(rolling)
                self.assertEqual(result['stop_reason'], 'USER_REQUESTED_STOP')
                self.assertEqual(result['new_calls'], 0)
                if may_defer and budget is None:
                    self.assertTrue(result['rollover_report_deferred'])
                    self.assertNotIn('by_configuration', result)
                    self.assertFalse(report)
                else:
                    self.assertTrue(result['by_configuration'])
                    self.assertTrue(report)

    def test_concurrent_selector_propagates_independent_rollover(self):
        from trottertracks.rpe_optimizer_concurrent import ConcurrentExecutor, optimize

        method = 'FULL_PF'
        problem, context, routes = fixture([method], configurations=1, steps=None)
        problem['rpe']['M'] = 0
        problem['search'].update(rule=S.RULE, scaled_shots=dict(
            M=[0], grid=dict(min_k=0, max_k=0, divisor=1), compare_paper=False))
        context['saved'].table.clear()
        context['tau'] = TAU
        context['candidates'][0]['prices'] = [F(1), F(1)]
        budgets = {method: 'UNLIMITED'}
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            executor = ConcurrentExecutor(ROOT, run, routes, {}, problem,
                                          budgets=budgets, science_approved=True)
            executor._controller_rollover_part = run
            write(run/'STOP_REQUESTED.json',
                  dict(reason='PBS_BLOCK_HANDOFF', controller_rollover=dict(protocol=1)))
            with patch.object(O, 'summarize_method', side_effect=AssertionError('retired report rebuilt')):
                result = optimize(ROOT, problem, context=context, executor=executor,
                                  max_new=budgets, defer_rollover_report=True)
            self.assertTrue(result[method]['rollover_report_deferred'])
            self.assertEqual(executor.launched(method), 0)

    def test_fleet_supplies_independent_paper_comparison_before_grid_answer(self):
        policy = S.settings(dict(M=[0], grid=dict(min_k=-2, max_k=0, divisor=2)))
        search = dict(scaled_shots=policy, prefetch_independent_references=True)
        candidate = self.candidate('c', [1, 1])
        for budget, expected in ((None, [(19, 19)]), (2, [])):
            waves = []
            answer = O.FixtureBackend(lambda cid, vector: self.bounds(True), TAU)
            result = S.run('PR_PAULI', [candidate], {}, answer, search, TAU, budget,
                submit_standby=lambda first, rest: waves.append((first['vector'], [r['vector'] for r in rest])))
            self.assertEqual(waves[0], ((6, 6), expected))
            self.assertEqual(result['by_configuration'][0]['best']['N_X'], [6])

    def test_saved_light_head_reveals_next_head_before_expensive_standby(self):
        light=self.candidate('light',[1]*4,M=1)
        heavy=self.candidate('heavy',[1]*6,M=2)
        policy=dict(M=[1,2],grid=dict(min_k=-2,max_k=0,divisor=1),compare_paper=False,
                    balance_horizon_q3=True)
        waves=[]
        def complete(p):
            status=O.FAIL if p['configuration_id']=='light' and p['smallest_grid_k']==-2 else O.PASS
            return dict(status=status,MSE_lower=TAU*2 if status==O.FAIL else TAU/2,
                        MSE_upper=TAU*3 if status==O.FAIL else TAU/2,calls=0,source='fixture')
        S.run('PR_PAULI',[light,heavy],{},None,dict(scaled_shots=policy,work_conserving_search=True),
              TAU,None,free=lambda p:p['configuration_id']=='light' and p['smallest_grid_k']==-2,
              answer_now=complete,submit_standby=lambda head,rest:waves.append(
                  (head['configuration_id'],head['smallest_grid_k']) if head else None),
              proposal_estimator=lambda:lambda p: 1. if p['configuration_id']=='light' else 100.)
        self.assertEqual(waves[0],('light',-1))
        # A bulk-restored point reveals the same next head, without adding a
        # second copy of its exact bound to this invocation's trace.
        waves.clear();sent=False
        def read_completed(proposal_for):
            nonlocal sent
            if sent:return []
            sent=True
            vector=next(v for v,aliases in S.allocation_menu(1,S.settings(policy)).items()
                         if any(a.get('k')==-2 for a in aliases))
            key=('light',vector); row=proposal_for(key)
            assert row is not None
            return [(key,dict(complete(row),same_run_adopted_history=True))]
        result=S.run('PR_PAULI',[light,heavy],{},None,dict(scaled_shots=policy,work_conserving_search=True),
              TAU,None,answer_now=complete,read_completed=read_completed,
              submit_standby=lambda head,rest:waves.append((head['configuration_id'],head['smallest_grid_k']) if head else None),
              proposal_estimator=lambda:lambda p: 1. if p['configuration_id']=='light' else 100.)
        self.assertEqual(waves[0],('light',-1))
        self.assertFalse(any(r['configuration_id']=='light' and r['smallest_grid_k']==-2 for r in result['trace']))

    def test_single_m_time_priority_orders_heads_without_changing_origin(self):
        policy = S.settings(dict(M=[0], grid=dict(min_k=-2, max_k=0, divisor=1), compare_paper=False))
        candidates=[self.candidate('cheap',[1,1]),self.candidate('quick',[2,2])]
        search=dict(scaled_shots=policy,progressive_scaled_q3=True,work_conserving_search=True)
        def order(estimate, cap=None):
            heads=[]
            def answer(p):
                heads.append(p)
                return dict(status=O.FAIL,MSE_lower=2*TAU,MSE_upper=3*TAU,calls=1,source='fixture')
            S.run('PR_PAULI',candidates,{},None,search,TAU,cap,answer_now=answer,
                proposal_estimator=estimate)
            return heads
        normal=order(None)
        timed=order(lambda:lambda p:1. if p['configuration_id']=='quick' else 100.)
        self.assertEqual(normal[0]['configuration_id'],'cheap')
        self.assertEqual(timed[0]['configuration_id'],'quick')
        self.assertEqual(timed[0]['smallest_grid_k'],normal[0]['smallest_grid_k'])
        self.assertNotIn('balance_horizon_q3',timed[0]['origin'])
        self.assertEqual({(p['configuration_id'],p['vector']) for p in normal},
                         {(p['configuration_id'],p['vector']) for p in timed})
        self.assertEqual(order(lambda:lambda p:1. if p['configuration_id']=='quick' else 100.,1)[0]
                         ['configuration_id'],'cheap')

    def test_standby_visits_series_heads_before_deeper_points(self):
        policy = S.settings(dict(M=[0], grid=dict(min_k=-2, max_k=0, divisor=2), compare_paper=False))
        first, second = self.candidate('a', [1, 1]), self.candidate('b', [2, 2])
        search = dict(scaled_shots=policy, work_conserving_search=True, lookahead=2)
        for budget, expected in ((None, [('b', 6), ('a', 8), ('b', 8)]), (2, [('b', 6)])):
            waves = []
            answer = O.FixtureBackend(lambda cid, vector: self.bounds(True), TAU)
            result = S.run('PR_PAULI', [first, second], {}, answer, search, TAU, budget,
                submit_standby=lambda head, rest: waves.append([(r['configuration_id'], r['vector'][0]) for r in rest]))
            self.assertEqual(waves[0], expected)
            self.assertEqual([r['best']['N_X'] for r in result['by_configuration']], [[6], [6]])
            if budget is None:
                self.assertEqual(waves[-1], [])  # retire unclaimed, obsolete allocations at exhaustion

    def test_standby_ranks_from_current_jobs_before_checking_the_selected_history(self):
        policy = S.settings(dict(M=[0], grid=dict(min_k=0, max_k=0, divisor=1), compare_paper=False))
        candidates = [self.candidate(str(i), [i, i]) for i in range(1, 20)]
        search = dict(scaled_shots=policy, work_conserving_search=True, lookahead=2)
        history_checks = []
        offers = []
        def free(proposal):
            history_checks.append(proposal['configuration_id'])
            return proposal['configuration_id'] == '19'
        def submit(head, standby):
            if head is not None:
                offers.append((head['configuration_id'], list(history_checks)))
        S.run('PR_PAULI', candidates, {}, None, search, TAU, None, free=free,
              reservation_free=lambda row: row['configuration_id'] == '19', submit_standby=submit,
              answer_now=lambda proposal: dict(status='STOP_REQUESTED'))
        self.assertEqual(offers, [('19', [])])
        offers.clear()
        batches = []

        def current_batch(rows):
            batches.append(len(rows))
            return {(row['configuration_id'], row['vector']) for row in rows if row['configuration_id'] == '19'}

        S.run('PR_PAULI', candidates, {}, None, search, TAU, None, free=free,
              reservation_free=lambda _: self.fail('ranking performed an individual lookup'),
              reservation_free_many=current_batch, submit_standby=submit,
              answer_now=lambda proposal: dict(status='STOP_REQUESTED'))
        self.assertEqual(offers, [('19', [])])
        self.assertEqual(batches, [19])

        # A finite budget still checks which older proposals may be recovered
        # at the cap. The ranking-only hint may never deny that recovery.
        history_checks.clear()
        selected = []
        S.run('PR_PAULI', candidates, {}, None, search, TAU, 1, spent=1, free=free,
              reservation_free=lambda row: False,
              answer_now=lambda proposal: selected.append(proposal['configuration_id']))
        self.assertEqual(selected, ['19'])

    def test_short_q3_preference_interleaves_configurations_and_keeps_circuit_minimum(self):
        for historical in (False, True):
            with self.subTest(historical=historical):
                policy = dict(M=[0], grid=dict(min_k=0, max_k=2, divisor=1), compare_paper=False)
                if historical:
                    policy['adaptive_boundaries'] = True
                cheap = self.candidate('cheap', [1, 1])
                costly = self.candidate('costly', [100, 100])
                calls = []

                def evaluate(cid, vector):
                    calls.append((cid, vector[0]))
                    return self.bounds(vector[0] == 44)

                result = S.run('PR_PAULI', [cheap, costly], {}, O.FixtureBackend(evaluate, TAU),
                               dict(scaled_shots=policy, prefer_short_q3=True), TAU, None)
                self.assertEqual(calls, [(cid, n) for n in (11, 22, 44) for cid in ('cheap', 'costly')])
                self.assertEqual(result['scaled_shots']['all_M_best']['configuration_id'], 'cheap')
                self.assertEqual(result['scaled_shots']['all_M_best']['cost'], 88)

    def test_progressive_grid_fills_light_points_then_returns_to_a_skip_after_pass(self):
        for historical in (False, True):
            with self.subTest(historical=historical):
                policy = dict(M=[0], grid=dict(min_k=-2, max_k=5, divisor=1), compare_paper=False)
                if historical:
                    policy['adaptive_boundaries'] = True
                calls = []

                def evaluate(cid, vector):
                    calls.append(vector[0])
                    # k=2 fails although the skipped k=1 passes.
                    return self.bounds(vector[0] in (22, 176))

                result = S.run('PR_PAULI', [self.candidate('a', [1, 1])], {},
                    O.FixtureBackend(evaluate, TAU), dict(scaled_shots=policy,
                        progressive_scaled_q3=True, exploratory_cost=historical,
                        feasibility_first=True), TAU, None)
                self.assertEqual(calls, [3, 6, 11, 44, 176, 22])
                self.assertEqual(result['by_configuration'][0]['best']['N_X'], [22])

    def test_progressive_grid_fallback_keeps_skipped_points_when_probes_fail(self):
        policy = dict(M=[0], grid=dict(min_k=0, max_k=5, divisor=1), compare_paper=False)
        search = dict(scaled_shots=policy, progressive_scaled_q3=True)
        for passing_shots in (88, 352):
            with self.subTest(passing_shots=passing_shots):
                calls = []

                def evaluate(cid, vector):
                    calls.append(vector[0])
                    return self.bounds(vector[0] == passing_shots)

                result = S.run('PR_PAULI', [self.candidate('a', [1, 1])], {},
                    O.FixtureBackend(evaluate, TAU), search, TAU, None)
                # The odd endpoint is still considered, after cheaper gaps.
                expected = [11, 44, 176, 22, 88]
                if passing_shots == 352:
                    expected.append(352)
                self.assertEqual(calls, expected)
                self.assertEqual(result['by_configuration'][0]['best']['N_X'], [passing_shots])

    def test_progressive_grid_can_prune_an_unstarted_expensive_retry_after_light_pass(self):
        policy = dict(M=[0], grid=dict(min_k=0, max_k=5, divisor=1), compare_paper=False)
        search = dict(scaled_shots=policy, progressive_scaled_q3=True)
        hold = dict(configuration_id='a', N_X=[352], N_Y=[352], job_id='interrupted',
                    technical_recovery=True)
        calls = []

        def evaluate(cid, vector):
            calls.append(vector[0])
            return self.bounds(vector[0] == 11)

        result = S.run('PR_PAULI', [self.candidate('a', [1, 1])], {},
            O.FixtureBackend(evaluate, TAU), search, TAU, None, held=[hold])
        self.assertEqual(calls, [11])
        retry, = [row for row in result['by_configuration'][0]['allocations']
                  if row.get('recovery_job_id') == 'interrupted']
        self.assertEqual(retry['status'], 'COST_PRUNED')

    def test_method_cutoff_prunes_only_same_method_horizon_and_fixed_prices(self):
        for historical in (False, True):
            policy = dict(M=[0, 1], grid=dict(min_k=-2, max_k=0, divisor=2), compare_paper=False)
            if historical:
                policy['adaptive_boundaries'] = True
            candidates = [
                self.candidate('cheap', [1, 1]),
                self.candidate('expensive', [100, 100]),
                self.candidate('other-horizon', [100]*4, M=1),
                self.candidate('other-policy', [100, 100]),
            ]
            for c in candidates:
                c['method'] = 'FULL_PF'
                c['price_quote'] = {'policy': 'OTHER' if c['name'] == 'other-policy' else 'FIXED'}
            calls, retired = [], set()
            def evaluate(cid, vector):
                calls.append(cid)
                return self.bounds(True)
            result = S.run('FULL_PF', candidates, {}, O.FixtureBackend(evaluate, TAU),
                           dict(scaled_shots=policy, prune_method_cost_dominated=True), TAU, None,
                           retire_allocations=retired.update)
            # Historical adaptive lower extensions may make several calls;
            # one shot per axis of expensive is already dearer than cheap.
            self.assertIn('cheap', calls)
            self.assertNotIn('expensive', calls)
            self.assertIn('other-horizon', calls)
            self.assertIn('other-policy', calls)
            row = next(r for r in result['by_configuration'] if r['configuration_id'] == 'expensive')
            self.assertEqual(row['minimum_status'], 'METHOD_COST_DOMINATED_CONFIGURATION_UNRESOLVED')
            self.assertTrue(all(a['reason'] == S.METHOD_COST_LIMIT for a in row['allocations']))
            self.assertTrue(all(('expensive', a['vector']) in retired for a in row['allocations']))
            self.assertEqual(result['scaled_shots']['all_M_best']['configuration_id'], 'cheap')

    def test_method_cutoff_finds_each_methods_minimum_without_other_method_cutoffs(self):
        policy = dict(M=[0], grid=dict(min_k=-2,max_k=0,divisor=2),compare_paper=False)
        for method, price in [('FULL_PF', 1), ('TRUNCATED_PF', 10), ('PR_DF', 100)]:
            candidates = [dict(self.candidate('cheap',[price]*2),method=method),
                          dict(self.candidate('expensive',[price*100]*2),method=method)]
            calls=[]
            def evaluate(cid,vector):
                calls.append(cid)
                return self.bounds(True)
            result = S.run(method,candidates,{},O.FixtureBackend(evaluate,TAU),
                           dict(scaled_shots=policy,prune_method_cost_dominated=True),TAU,None)
            self.assertEqual(calls,['cheap'])
            self.assertEqual(result['scaled_shots']['all_M_best']['cost'],12*price)
            self.assertEqual(result['incumbent_scope'],'METHOD_AND_HORIZON')

    def test_adopted_method_cutoff_preserves_cheaper_lower_grid_extension(self):
        policy = dict(M=[0], grid=dict(min_k=1, max_k=2, divisor=1), compare_paper=False, adaptive_bounds=True)
        candidates = [dict(self.candidate(cid, prices), method='FULL_PF', price_status='SOURCE_BOUND_HCHAIN_PRICES')
                      for cid, prices in [('cheaper-tail', [1, 1]), ('dominated-floor', [100, 100])]]
        calls = []

        def evaluate(cid, vector):
            calls.append((cid, 2 * vector[0]))
            return self.bounds(vector[0] == 1)

        result = S.run('FULL_PF', candidates, {}, O.FixtureBackend(evaluate, TAU),
                       dict(scaled_shots=policy, adaptive_kappa=True), TAU, None,
                       external_incumbent=dict(cost=10, job='adopted'))
        self.assertTrue(calls)
        self.assertTrue(all(cid == 'cheaper-tail' and cost < 10 for cid, cost in calls))
        self.assertEqual(result['scaled_shots']['method_cost_incumbent']['job'], 'adopted')
        self.assertEqual(result['scaled_shots']['all_M_best']['cost'], 2)

    def test_scoped_estimate_does_not_retire_lower_shots(self):
        policy = dict(M=[0], grid=dict(min_k=0, max_k=0, divisor=1), compare_paper=False, adaptive_bounds=True)
        candidates = [dict(self.candidate(cid, [price, price]), method='FULL_PF',
                           price_status='SOURCE_BOUND_HCHAIN_PRICES')
                      for cid, price in [('cheap', 1), ('provisional', 100)]]
        calls = []

        def evaluate(cid, vector):
            calls.append((cid, vector[0]))
            return self.bounds(True)

        result = S.run('FULL_PF', candidates, {}, O.FixtureBackend(evaluate, TAU),
                       dict(scaled_shots=policy, exploratory_cost=True), TAU, None)
        self.assertIn(('provisional', 6), calls)
        self.assertIn(('provisional', 1), calls)
        second = next(row for row in result['by_configuration'] if row['configuration_id'] == 'provisional')
        self.assertIsNone(second['adaptive_shots']['stop'])

    def test_historical_exploration_continues_lower_shots_with_estimated_prices(self):
        policy = dict(M=[0], grid=dict(min_k=0, max_k=0, divisor=1), compare_paper=False, adaptive_boundaries=True)
        candidates = [dict(self.candidate(cid, [price, price]), method='FULL_PF')
                      for cid, price in [('cheap', 1), ('provisional', 100)]]
        result = S.run('FULL_PF', candidates, {}, O.FixtureBackend(lambda *_: self.bounds(True), TAU),
                       dict(scaled_shots=policy, exploratory_cost=True), TAU, None)
        second = next(row for row in result['by_configuration'] if row['configuration_id'] == 'provisional')
        self.assertEqual(second['best']['vector'], (1, 1))
        self.assertEqual(second['adaptive_boundary_status'], 'ALL_AXES_ONE_SHOT')

    def test_scoped_upper_price_work_uses_a_local_same_horizon_comparison(self):
        from run_rpe_hchain_round import exploratory_price_candidates

        method = 'FULL_PF'
        policy = dict(M=[0], grid=dict(min_k=0, max_k=0, divisor=1), compare_paper=False, adaptive_bounds=True)
        candidate = dict(self.candidate('unpriced', None), method=method,
                         price_status='WAITING_FOR_SCOPED_EXPLORATORY_PRICE')
        peer = dict(cost=10000, M=0, configuration_id='peer', job='adopted-peer')
        result = S.run(method, [candidate], {}, O.FixtureBackend(lambda *_: self.bounds(False), TAU),
                       dict(scaled_shots=policy, exploratory_cost=True), TAU, None, external_incumbent=peer)
        self.assertEqual(exploratory_price_candidates({method: result}, adaptive=True), set())
        result['by_configuration'].append(dict(configuration_id='local', M=1, prices=[1] * 4, best={'cost': 10}))
        self.assertEqual(exploratory_price_candidates({method: result}, adaptive=True), set())
        result['by_configuration'][-1].update(M=0, prices=[1, 1])
        self.assertEqual(exploratory_price_candidates({method: result}, adaptive=True), {'unpriced'})

    def test_preparation_progress_uses_adopted_prices_and_independently_settled_grids(self):
        method = 'PR_DF'
        candidates = [dict(self.candidate(cid, prices), method=method) for cid, prices in
                      [('settled', [1, 1]), ('uncertain', [5, 5]), ('unpriced', None)]]
        policy = dict(M=[0], grid=dict(min_k=0, max_k=0, divisor=1), compare_paper=False)
        events = []

        def evaluate(cid, _):
            events.append(('q3', cid))
            return (TAU/2, 2*TAU) if cid == 'uncertain' else self.bounds(True)

        def observe(name, row):
            self.assertEqual(name, method)
            events.append(('prepare', row['configuration_id']))
            if row['configuration_id'] == 'settled':
                self.assertEqual(row['minimum_status'], 'PROVISIONAL_GRID_MINIMUM')
            else:
                self.assertTrue(row['price_needed'])

        S.run(method, candidates, {}, O.FixtureBackend(evaluate, TAU),
              dict(scaled_shots=policy, exploratory_cost=True, finish_small_scaled_points=True), TAU, None,
              on_preparation_progress=observe)
        self.assertEqual(events, [('q3', 'settled'), ('prepare', 'settled'), ('q3', 'uncertain'),
                                  ('q3', 'unpriced'), ('prepare', 'unpriced')])

    def test_kappa_priority_gets_inconclusive_competitor_before_wave_finishes(self):
        method = 'PR_DF'
        candidate = dict(self.candidate('uncertain', [5, 5]), method=method)
        policy = dict(M=[0], grid=dict(min_k=0, max_k=0, divisor=1), compare_paper=False)
        events = []
        backend = O.FixtureBackend(lambda *_: (TAU/2, 2*TAU), TAU)
        S.run(method, [candidate], {}, backend, dict(scaled_shots=policy, exploratory_cost=True,
              finish_small_scaled_points=True), TAU, None, kappa_priorities=lambda: {},
              on_preparation_progress=lambda _, row: events.append(row))
        assert events == [dict(configuration_id='uncertain', kappa_hold=True)]

    def test_preparation_progress_does_not_price_saved_distant_allocation(self):
        method = 'PR_DF'
        candidate = dict(self.candidate('c', None), method=method)
        policy = dict(M=[0], grid=dict(min_k=-1,max_k=0,divisor=1), compare_paper=False)
        allocations = S.allocation_menu(0, S.settings(policy))
        last = next(vector for vector, aliases in allocations.items()
                    if any(a['kind'] == 'GRID' and a['k'] == 0 for a in aliases))
        saved = {('c', last): dict(status=O.PASS, MSE_lower=TAU/2, MSE_upper=TAU/2, source='SAVED')}
        observed = []
        S.run(method, [candidate], saved, O.FixtureBackend(lambda *_: self.bounds(False), TAU),
              dict(scaled_shots=policy, exploratory_cost=True, finish_small_scaled_points=True), TAU, None,
              on_preparation_progress=lambda _, row: observed.append(row))
        self.assertEqual(observed, [])

    def test_pr_cost_limited_endpoint_can_still_propose_next_kappa(self):
        from trottertracks.rpe_hchain_adaptive_scope import kappa_frontier

        policy = dict(M=[0], grid=dict(min_k=0, max_k=0, divisor=1), compare_paper=False)
        kappas = (1, 2, 4)
        candidates = [dict(self.candidate(str(k), [price, price]), method='PR_DF',
                           price_status='SOURCE_BOUND_HCHAIN_PRICES')
                      for k, price in zip(kappas, (10, 11, 100))]
        calls = []

        def evaluate(cid, vector):
            calls.append(cid)
            return self.bounds(True)

        result = S.run('PR_DF', candidates, {}, O.FixtureBackend(evaluate, TAU),
                       dict(scaled_shots=policy, adaptive_kappa=True), TAU, None,
                       external_incumbent=dict(cost=50, retain_adaptive_frontier=True))
        self.assertNotIn('4', calls)
        cases = [dict(id=str(k), method='PR_DF', formula='2nd', prefix=1, width_over_h=1, K=2, kappa=k)
                 for k in kappas]
        family, = kappa_frontier(cases, {'PR_DF': result})
        self.assertIn(dict(kappa='8', reason='ADAPTIVE_EXTEND_UP'), family['next'])

    def test_method_cutoff_keeps_unpriced_exploration_and_adaptive_PR(self):
        policy = dict(M=[0], grid=dict(min_k=-2,max_k=0,divisor=2),compare_paper=False)
        for exploratory, adaptive in ((True,False),(False,True)):
            candidates = [self.candidate('cheap',[1,1]),self.candidate('expensive',[100,100])]
            calls=[]
            def evaluate(cid, vector):
                calls.append(cid)
                return self.bounds(True)
            S.run('PR_PAULI', candidates, {}, O.FixtureBackend(evaluate,TAU),
                  dict(scaled_shots=dict(policy, adaptive_bounds=adaptive), exploratory_cost=exploratory,
                       prune_method_cost_dominated=True), TAU,None)
            self.assertIn('expensive',calls)

    def test_method_cutoff_keeps_lower_boundary_and_reopens_on_incumbent_loss(self):
        search = dict(prune_method_cost_dominated=True)
        cutoff = S.MethodCostCutoff('FULL_PF', search, True)
        def group(cid,price,rows,method='FULL_PF'):
            return dict(candidate=dict(self.candidate(cid,[price]*2),method=method),rows=rows)
        passed = dict(cost=12,status=O.PASS,smallest_grid_k=0)
        low = dict(cost=16,status='PENDING',smallest_grid_k=-2)
        high = dict(cost=32,status='PENDING',smallest_grid_k=0)
        groups = {'a':group('a',1,[passed]),'b':group('b',2,[low,high]),
                  'other':group('other',100,[dict(passed,cost=1)],method='TRUNCATED_PF')}
        cutoff.refresh(groups)
        self.assertFalse(cutoff.prune(groups['b'],low))  # can unlock cheaper k
        self.assertTrue(cutoff.prune(groups['b'],high))
        passed['status']='TECHNICAL_HOLD'
        cutoff.invalidate()
        cutoff.refresh(groups)
        self.assertEqual(high['status'],'PENDING')  # unrelated method minimum cannot keep it pruned

    def test_optional_feasibility_probe_prefetch_keeps_default_and_finite_contract(self):
        policy=S.settings(dict(M=[0],grid=dict(min_k=-2,max_k=2,divisor=2),compare_paper=False))
        for enabled,budget,expected in ((False,None,0),(True,None,1),(True,2,0)):
            candidate=self.candidate('fixture',None)
            waves=[];done=threading.Event()
            search=dict(scaled_shots=policy,exploratory_cost=True,feasibility_first=True,
                        work_conserving_search=True,lookahead=2,feasibility_probe_prefetch=enabled)
            S.run('PR_PAULI',[candidate],{},O.FixtureBackend(lambda *_:self.bounds(True),TAU),search,TAU,budget,
                  submit_standby=lambda head,rest:waves.append([row['vector'] for row in rest]),
                  on_feasible=lambda *_:done.set(),price_work_pending=done.is_set)
            self.assertEqual(len(waves[0]),expected)

    def test_active_series_runs_while_late_candidate_history_is_being_checked(self):
        self._check_active_series_during_history(initial=False)

    def test_pbs_late_candidate_runs_while_earlier_arrival_history_is_open(self):
        from trottertracks.rpe_optimizer_concurrent import ConcurrentExecutor, optimize

        method = 'FULL_PF'
        problem, context, routes = fixture([method], configurations=3)
        problem['rpe'] = {'M': 0}
        problem['search'].update(rule=S.RULE, work_conserving_search=True, controller_parallel=True,
                                 scaled_shots=dict(M=[0], grid=dict(min_k=0, max_k=0, divisor=1),
                                                   compare_paper=False))
        context['saved'].table.clear()
        context['tau'] = TAU
        first, slow, fast = context['candidates']
        for candidate in context['candidates']:
            candidate['prices'] = [F(1), F(1)]
        context['candidates'] = [first]
        routes[method][0]['artificial'].update(weights=[1], scale='1/1000000000', tau=str(TAU))
        arrivals = [slow, fast]
        slow_started, fast_finished = threading.Event(), threading.Event()

        def take():
            ready = list(arrivals)
            arrivals.clear()
            return ready, None

        def prior(view, candidates):
            cid, = (c['configuration_id'] for c in candidates)
            if cid == fast['configuration_id']:
                self.assertTrue(slow_started.wait(5))
                return {}, []
            if cid == slow['configuration_id']:
                slow_started.set()
                self.assertTrue(fast_finished.wait(5))
            lo, up = self.bounds(True)
            return {(cid, (11, 11)): dict(status=O.PASS, MSE_lower=lo, MSE_upper=up,
                                          source='PRIOR_ROUND_JOB', allocation_rule=S.RULE)}, []

        original_answer = ConcurrentExecutor.answer

        def answer(view, proposal):
            value = original_answer(view, proposal)
            if proposal['configuration_id'] == fast['configuration_id'] and value['status'] == O.PASS:
                fast_finished.set()
            return value

        ready_source = SimpleNamespace(subscribe=lambda *args: (lambda: bool(arrivals), take),
                                       has_new=lambda _: bool(arrivals))
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            executor = ConcurrentExecutor(ROOT, run, routes, {}, problem, budgets={method: None},
                                          science_approved=True, prior_run_dirs=[run])
            executor.optimizer_history_directory = run/'history'
            with (patch.object(ConcurrentExecutor, 'prior_records', prior),
                  patch.object(ConcurrentExecutor, 'answer', answer),
                  patch('trottertracks.rpe_q3_resources.controller_cpu_count', return_value=8),
                  patch.dict(os.environ, {'RPE_PBS_INDEPENDENT_PREPARATION': '1'})):
                result = optimize(ROOT, problem, context=context, executor=executor, methods=[method],
                                  max_new={method: 'UNLIMITED'}, ready_source=ready_source)
            self.assertTrue(fast_finished.is_set())
            self.assertEqual(result[method]['evaluated_count'], 3)
            self.assertEqual(len(list(run.glob('jobs/*/*/LAUNCH.json'))), 1)

    def test_first_series_runs_while_other_initial_history_is_being_checked(self):
        self._check_active_series_during_history(initial=True)

    def _late_history_batches(self, configurations, receipt_count=0):
        from trottertracks.rpe_optimizer_concurrent import ConcurrentExecutor, optimize

        method = 'FULL_PF'
        problem, context, routes = fixture([method], configurations=configurations)
        problem['rpe'] = {'M': 0}
        problem['search'].update(rule=S.RULE, work_conserving_search=True, controller_parallel=True,
                                 finish_small_scaled_points=True, exploratory_cost=True, max_steps_per_method=None,
                                 scaled_shots=dict(M=[0], grid=dict(min_k=0, max_k=0, divisor=1),
                                                   compare_paper=False))
        context['saved'].table.clear()
        context['tau'] = TAU
        arrivals = list(context['candidates'])
        for candidate in arrivals:
            candidate['prices'] = [F(1), F(1)]
        context['candidates'] = []
        batches, events = [], []

        def take():
            ready = list(arrivals)
            arrivals.clear()
            return ready, None

        def prior(view, candidates):
            batches.append(len(candidates))
            time.sleep(.01)
            lo, up = self.bounds(True)
            return {(c['configuration_id'], (11, 11)): dict(status=O.PASS, MSE_lower=lo, MSE_upper=up,
                    source='PRIOR_ROUND_JOB', allocation_rule=S.RULE) for c in candidates}, []

        ready_source = SimpleNamespace(subscribe=lambda *args: (lambda: bool(arrivals), take),
                                       has_new=lambda _: bool(arrivals))
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            executor = ConcurrentExecutor(ROOT, run, routes, {}, problem, budgets={method: None},
                                          science_approved=True, prior_run_dirs=[run])
            executor.optimizer_history_directory = run/'history'
            with (patch.object(ConcurrentExecutor, 'prior_records', prior),
                  patch.object(ConcurrentExecutor, 'log', lambda _, **info: events.append(info)),
                  patch.object(executor.prior_history_inventory, 'configurations_without_prior_jobs', return_value=set()),
                  patch.object(executor.prior_history_inventory, 'candidate_history_sizes',
                         lambda _, ids=None: {} if ids is None else dict.fromkeys(ids, receipt_count)),
                  patch('trottertracks.rpe_q3_resources.controller_cpu_count', return_value=8),
                  patch.dict(os.environ, {'RPE_PBS_INDEPENDENT_PREPARATION': '1'})):
                result = optimize(ROOT, problem, context=context, executor=executor, methods=[method],
                                  max_new={method: 'UNLIMITED'}, ready_source=ready_source)
            self.assertEqual(result[method]['evaluated_count'], configurations)
            self.assertEqual(sum(batches), configurations)
            self.assertTrue(any(r.get('event') == 'PRIOR_HISTORY_IO_WINDOW' and r.get('lane') == 'late'
                                and r['new'] > 2 for r in events))
            self.assertEqual(len(list(run.glob('jobs/*/*/LAUNCH.json'))), 0)
        return batches

    def test_independent_late_history_batches_grow_after_fast_reads(self):
        self.assertEqual(max(self._late_history_batches(100)), 16)

    def test_resumed_late_history_backlog_uses_larger_batches(self):
        # A resumed controller publishes its whole READY backlog at once.
        batches = self._late_history_batches(600)
        self.assertEqual(max(batches), 128)
        self.assertLess(len(batches), 600 // 16)

    def test_resumed_late_history_backlog_bounds_indexed_receipts(self):
        batches = self._late_history_batches(600, receipt_count=18)
        self.assertEqual(max(batches), 7)

    def test_late_candidate_history_runs_before_waiting_initial_batches(self):
        from trottertracks.rpe_optimizer_concurrent import ConcurrentExecutor, optimize

        method = 'FULL_PF'
        problem, context, routes = fixture([method], configurations=3)
        problem['rpe'] = {'M': 0}
        problem['search'].update(rule=S.RULE, work_conserving_search=True, scaled_shots=dict(
            M=[0], grid=dict(min_k=0, max_k=0, divisor=1), compare_paper=False))
        context['saved'].table.clear()
        context['tau'] = TAU
        first, tail, late = context['candidates']
        for candidate in (first, tail, late):
            candidate['prices'] = [F(1), F(1)]
        context['candidates'] = [first, tail]
        notifications, verified = [], []

        def take():
            pending = list(notifications)
            notifications.clear()
            return pending, None

        def prior(view, candidates):
            known = {}
            for candidate in candidates:
                cid = candidate['configuration_id']
                verified.append(cid)
                if cid == first['configuration_id']:
                    notifications.append(late)
                known[cid, (11, 11)] = dict(status=O.PASS, MSE_lower=TAU/2, MSE_upper=TAU/2,
                                             source='PRIOR_ROUND_JOB', allocation_rule=S.RULE)
            return known, []

        ready_source = SimpleNamespace(subscribe=lambda *args: (lambda: bool(notifications), take),
                                       has_new=lambda _: False)
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            executor = ConcurrentExecutor(ROOT, run, routes, {}, problem, budgets={method: None},
                                          science_approved=True, prior_run_dirs=[run])
            executor.optimizer_history_directory = run/'history'
            with patch.object(ConcurrentExecutor, 'prior_records', prior):
                result = optimize(ROOT, problem, context=context, executor=executor, methods=[method],
                                  max_new={method: 'UNLIMITED'}, ready_source=ready_source)
            self.assertEqual(verified[0], first['configuration_id'])
            self.assertCountEqual(verified[1:], [late['configuration_id'], tail['configuration_id']])
            self.assertEqual(result[method]['evaluated_count'], 3)
            self.assertFalse(list(run.glob('jobs/*/*/LAUNCH.json')))

    def test_independent_ready_candidates_skip_only_unmatched_history(self):
        from trottertracks.rpe_optimizer_concurrent import ConcurrentExecutor, optimize
        from trottertracks.rpe_plan_history_cache import HistoryCache

        method = 'FULL_PF'
        problem, context, routes = fixture([method], configurations=3)
        problem['rpe'] = {'M': 0}
        problem['search'].update(rule=S.RULE, work_conserving_search=True, finish_small_scaled_points=True,
            exploratory_cost=True, max_steps_per_method=None,
            scaled_shots=dict(M=[0], grid=dict(min_k=0, max_k=0, divisor=1), compare_paper=False))
        context['saved'].table.clear()
        context['tau'] = TAU
        first, historical, late = context['candidates']
        for candidate in (first, historical, late):
            candidate['prices'] = [F(1), F(1)]
        context['candidates'] = [historical, first]
        pending = []
        checked = []
        launched = []

        def take():
            return [pending.pop()], None

        def prior(view, candidates):
            checked.extend(c['configuration_id'] for c in candidates)
            self.assertEqual(checked, [historical['configuration_id']])
            with HistoryCache(view.optimizer_history_directory/(method+'.sqlite3')) as cache:
                view.prior_history_inventory.index(jobs, cache)
            pending.append(late)
            return {(historical['configuration_id'], (11, 11)): dict(
                status=O.PASS, MSE_lower=TAU/2, MSE_upper=TAU/2, source='PRIOR_ROUND_JOB',
                allocation_rule=S.RULE)}, []

        def answer(view, proposal):
            launched.append(proposal['configuration_id'])
            return dict(status=O.PASS, MSE_lower=TAU/2, MSE_upper=TAU/2, source='ARTIFICIAL', calls=1)

        ready_source = SimpleNamespace(subscribe=lambda *args: (lambda: bool(pending), take),
                                       has_new=lambda _: bool(pending))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run, previous = root/'run', root/'previous'
            jobs = previous/'jobs'/method
            (jobs/'saved').mkdir(parents=True)
            (jobs/'saved'/'REQUEST.json').write_text(json.dumps({'configuration_id':historical['configuration_id']}))
            executor = ConcurrentExecutor(ROOT, run, routes, {}, problem, budgets={method: None},
                                          science_approved=True, prior_run_dirs=[previous])
            executor.optimizer_history_directory = run/'history'
            with (patch.object(ConcurrentExecutor, 'prior_records', prior),
                  patch.object(ConcurrentExecutor, 'answer', answer),
                  patch.dict(os.environ, {'RPE_PBS_INDEPENDENT_PREPARATION': '1'})):
                result = optimize(ROOT, problem, context=context, executor=executor, methods=[method],
                                  max_new={method:'UNLIMITED'}, ready_source=ready_source)
            self.assertEqual(result[method]['evaluated_count'], 3)
            self.assertEqual(checked, [historical['configuration_id']])
            self.assertCountEqual(launched, [first['configuration_id'], late['configuration_id']])

    def test_late_candidate_runs_while_unrelated_saved_history_is_still_open(self):
        from trottertracks.rpe_optimizer_concurrent import ConcurrentExecutor, optimize

        method = 'FULL_PF'
        problem, context, routes = fixture([method], configurations=8)
        problem['rpe'] = {'M': 0}
        problem['search'].update(rule=S.RULE, work_conserving_search=True, controller_parallel=True, scaled_shots=dict(
            M=[0], grid=dict(min_k=0, max_k=0, divisor=1), compare_paper=False))
        context['saved'].table.clear()
        context['tau'] = TAU
        first, late, *remaining = context['candidates']
        for candidate in context['candidates']:
            candidate['prices'] = [F(1), F(1)]
        context['candidates'] = [first, *remaining]
        routes[method][0]['artificial'].update(weights=[1], scale='1/1000000000', tau=str(TAU))
        arrived, late_done = threading.Event(), threading.Event()
        initial_activity = []

        def take():
            if not arrived.is_set():
                return [], None
            arrived.clear()
            return [late], None

        def prior(view, candidates):
            if candidates[0]['configuration_id'] == late['configuration_id']:
                return {}, []
            if candidates[0]['configuration_id'] == first['configuration_id']:
                with view.state.cv:
                    arrived.set()
                    view.state.cv.notify_all()
            if not late_done.is_set():
                initial_activity.append(candidates[0]['configuration_id'])
            self.assertTrue(late_done.wait(5))
            lo, up = self.bounds(True)
            return {(c['configuration_id'], (11, 11)): dict(status=O.PASS,
                MSE_lower=lo, MSE_upper=up, source='PRIOR_ROUND_JOB', allocation_rule=S.RULE) for c in candidates}, []

        original_answer = ConcurrentExecutor.answer

        def answer(view, proposal):
            value = original_answer(view, proposal)
            if proposal['configuration_id'] == late['configuration_id'] and value['status'] == O.PASS:
                late_done.set()
            return value

        ready_source = SimpleNamespace(subscribe=lambda *args: (arrived.is_set, take),
                                       has_new=lambda _: arrived.is_set())
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            executor = ConcurrentExecutor(ROOT, run, routes, {}, problem, budgets={method: None},
                                          science_approved=True, prior_run_dirs=[run])
            executor.optimizer_history_directory = run/'history'
            with (patch.object(ConcurrentExecutor, 'prior_records', prior),
                  patch.object(ConcurrentExecutor, 'answer', answer),
                  patch('trottertracks.rpe_q3_resources.controller_cpu_count', return_value=16),
                  patch.dict(os.environ, {'RPE_PBS_INDEPENDENT_PREPARATION': '1'})):
                results = optimize(ROOT, problem, context=context, executor=executor, methods=[method],
                                   max_new={method: 'UNLIMITED'}, ready_source=ready_source)
            self.assertTrue(late_done.is_set())
            self.assertLessEqual(len(initial_activity), 2)
            self.assertEqual(results[method]['evaluated_count'], 8)
            self.assertEqual(len(list(run.glob('jobs/*/*/LAUNCH.json'))), 1)

    def _check_active_series_during_history(self, *, initial):
        from trottertracks.rpe_optimizer_concurrent import ConcurrentExecutor, optimize

        method = 'FULL_PF'
        problem, context, routes = fixture([method])
        problem['rpe'] = {'M': 0}
        problem['search'].update(rule=S.RULE, scaled_shots=dict(
            M=[0], grid=dict(min_k=0, max_k=0, divisor=1), compare_paper=False))
        if initial:
            problem['search']['work_conserving_search'] = True
        context['saved'].table.clear()
        context['tau'] = TAU
        first, late = context['candidates']
        for candidate in (first, late):
            candidate['prices'] = [F(1), F(1)]
        context['candidates'] = [first, late] if initial else [first]
        routes[method][0]['artificial'].update(weights=[1], scale='1/1000000000', tau=str(TAU))
        head_done, history_started = threading.Event(), threading.Event()
        notifications = [] if initial else [late]

        def take():
            announced = list(notifications)
            notifications.clear()
            return announced, None

        ready_source = SimpleNamespace(
            subscribe=lambda *args: (lambda: bool(notifications), take),
            has_new=lambda _: False)
        original_answer = ConcurrentExecutor.answer

        def answer(view, proposal):
            result = original_answer(view, proposal)
            if proposal['configuration_id'] == first['configuration_id'] and result['status'] == O.PASS:
                self.assertTrue(history_started.wait(3))
                head_done.set()
            return result

        def prior(view, candidates):
            if candidates[0]['configuration_id'] == late['configuration_id']:
                history_started.set()
                self.assertTrue(head_done.wait(3))
                lo, up = self.bounds(True)
                return {(late['configuration_id'], (11, 11)): dict(status=O.PASS, MSE_lower=lo,
                    MSE_upper=up, source='PRIOR_ROUND_JOB', allocation_rule=S.RULE)}, []
            return {}, []

        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            executor = ConcurrentExecutor(ROOT, run, routes, {}, problem, budgets={method: None},
                                          science_approved=True, prior_run_dirs=[run])
            executor.optimizer_history_directory = run/'history'
            with patch.object(ConcurrentExecutor, 'prior_records', prior), patch.object(ConcurrentExecutor, 'answer', answer):
                results = optimize(ROOT, problem, context=context, executor=executor, methods=[method],
                                   max_new={method: 'UNLIMITED'}, ready_source=ready_source)
            self.assertTrue(head_done.is_set())
            self.assertEqual(results[method]['evaluated_count'], 2)
            self.assertEqual(len(list(run.glob('jobs/*/*/LAUNCH.json'))), 1)

    def test_late_ready_wakeup_preserves_owned_allocation_and_adopts_it_once(self):
        first = self.candidate('a', [2, 2])
        late = self.candidate('b', [1, 1])
        policy = S.settings(dict(M=[0], grid=dict(min_k=0, max_k=0, divisor=1), compare_paper=False))
        answers = []
        class Backend:
            def answer(_, row):
                answers.append(row['configuration_id'])
                if len(answers) == 1:
                    return dict(status='RESELECT_READY', calls=0)
                return dict(status=O.PASS, MSE_lower=TAU/2, MSE_upper=TAU/2, calls=1, source='fixture')
        delivered = [False]
        def refresh():
            if answers and not delivered[0]:
                delivered[0] = True
                return [late], {}
            return [], {}
        result = S.run('PR_PAULI', [first], {}, Backend(), dict(scaled_shots=policy), TAU, None,
                       refresh_ready=refresh)
        self.assertEqual(answers, ['a', 'b', 'a'])
        self.assertEqual(result['new_calls'], 2)
        self.assertTrue(all(r['minimum_status'] == 'GRID_MINIMUM_CONFIRMED' for r in result['by_configuration']))

    def test_work_slice_keeps_due_jobs_but_explicit_limit_still_stops(self):
        policy = S.settings(dict(M=[0], grid=dict(min_k=0, max_k=0, divisor=1), compare_paper=False))
        candidates = [self.candidate(k, [1, 1]) for k in 'abcd']
        for mode, hard_limit, initial, expected in [('drain', None, 'bc', 'abc'),
                ('refill', None, 'bc', 'abcd'), ('refill', None, '', 'abdc'), ('refill', 2, 'bc', 'ab')]:
            owned = set()
            choices = []
            def supply(first, rest):
                choices.append(first['configuration_id'])
                # Two more jobs already passed input checks at the first yield.
                if len(choices) == 1:
                    owned.update(initial)
                elif mode == 'refill' and rest:
                    owned.add(rest[-1]['configuration_id'])
            search = dict(scaled_shots=policy, work_slice_steps=1, max_steps_per_method=hard_limit,
                          prefetch_independent_references=True, ready_work_at_slice=mode)
            answer = O.FixtureBackend(lambda cid, vector: self.bounds(True), TAU)
            S.run('PR_PAULI', candidates, {}, answer, search, TAU, None,
                  submit_standby=supply, free=lambda row: row['configuration_id'] in owned)
            self.assertEqual(''.join(choices), expected)

    def test_adaptive_drain_can_offer_new_q3_after_replaying_old_results(self):
        policy = S.settings(dict(M=[0], grid=dict(min_k=0, max_k=0, divisor=1), compare_paper=False))
        first, late = self.candidate('a', [1, 1]), self.candidate('b', [2, 2])
        search = dict(scaled_shots=policy, ready_work_at_slice='drain', work_slice_steps=1,
                      work_conserving_search=True, lookahead=2)
        for source in ('SAVED', 'PRIOR_ROUND_JOB', 'ACCEPTED_CENTRAL_SUMMARY', 'Q3_JOB'):
            for limits, expected in (({}, ['a', 'b']), ({'max_steps_per_method': 1}, ['a'])):
                chosen = []
                offered = []
                delivered = False

                def answer(proposal):
                    cid = proposal['configuration_id']
                    chosen.append(cid)
                    return dict(status=O.PASS, MSE_lower=0, MSE_upper=TAU/2,
                                source=source if cid == 'a' else 'ARTIFICIAL_FIXTURE',
                                calls=0 if cid == 'a' else 1,
                                same_run_adopted_history=cid == 'a' and source == 'Q3_JOB')

                def refresh():
                    nonlocal delivered
                    if chosen and not delivered:
                        delivered = True
                        return [late], {}
                    return [], {}

                def offer(head, _remaining):
                    if head is not None:
                        offered.append(head['configuration_id'])

                result = S.run('PR_PAULI', [first], {}, None, dict(search, **limits), TAU, None,
                               free=lambda row: row['configuration_id'] == 'a', answer_now=answer,
                               refresh_ready=refresh, submit_standby=offer)
                self.assertEqual(chosen, expected)
                self.assertEqual(offered, expected)
                self.assertEqual(result['new_calls'], int('b' in expected))
                self.assertEqual(result['scaled_shots']['work_slice'],
                                 {'completed': int('b' in expected), 'replayed': 1})

    def test_adaptive_replan_keeps_the_shared_queue_supplied(self):
        policy = S.settings(dict(M=[0], grid=dict(min_k=0, max_k=0, divisor=1), compare_paper=False))
        search = dict(scaled_shots=policy, work_slice_steps=1, ready_work_at_slice='refill',
                      replan_at_work_slice=True, work_conserving_search=True, lookahead=2)
        for delayed in (False, True):
            offered = []
            queued = set()
            candidates = [self.candidate(cid, [i, i]) for i, cid in enumerate('abc', 1)]

            def submit(head, standby):
                if head is not None:
                    offered.append(head['configuration_id'])
                    if not delayed or len(offered) > 1:
                        queued.add(standby[0]['configuration_id'])

            answer = O.FixtureBackend(lambda *_: self.bounds(True), TAU)
            result = S.run('PR_PAULI', candidates, {}, answer, search, TAU, None,
                           submit_standby=submit, ready_wave_queued=lambda: bool(queued))
            self.assertEqual(offered, ['a', 'b'] if delayed else ['a'])
            self.assertEqual(queued, {'c'} if delayed else {'b'})
            self.assertEqual(result['stop_reason'], 'WORK_SLICE_YIELDED')

    def test_adaptive_replan_counts_new_async_results_toward_its_soft_slice(self):
        policy = S.settings(dict(M=[0], grid=dict(min_k=0, max_k=0, divisor=1), compare_paper=False))
        search = dict(scaled_shots=policy, work_slice_steps=1, ready_work_at_slice='refill',
                      replan_at_work_slice=True, work_conserving_search=True)
        candidates = [self.candidate(cid, [i, i]) for i, cid in enumerate('abc', 1)]
        saved = dict(status=O.PASS, MSE_lower=0, MSE_upper=TAU/2,
                     source='PRIOR_ROUND_JOB', calls=0, same_run_adopted_history=True)
        result = dict(saved, source='ARTIFICIAL_FIXTURE', calls=1, same_run_adopted_history=False)
        vector, = S.allocation_menu(0, policy)
        pending = [(('a', vector), saved), (('b', vector), result)]
        for stopped, reason in ((False, 'WORK_SLICE_YIELDED'), (True, 'USER_REQUESTED_STOP')):
            offered = []
            summary = S.run('PR_PAULI', candidates, {}, None, search, TAU, None,
                            read_completed=lambda _: iter(pending), ready_wave_queued=lambda: True,
                            submit_standby=lambda head, standby: offered.append(head),
                            flagged_stop=lambda: stopped)
            self.assertFalse(offered)
            self.assertEqual(summary['stop_reason'], reason)
            self.assertEqual(summary['scaled_shots']['work_slice'], {'completed': 1, 'replayed': 1})

    def test_received_point_prunes_only_costlier_allocations_of_its_own_configuration(self):
        policy = S.settings(dict(M=[0], grid=dict(min_k=-2, max_k=0, divisor=2), compare_paper=False))
        first = self.candidate('a', [1, 1])
        second = self.candidate('b', [4, 4])
        pending = {('a', (8, 8)): dict(status=O.PASS, MSE_lower=TAU/2, MSE_upper=TAU/2,
                                     source='accepted', calls=0, same_run_adopted_history=True,
                                     scaled_cycle_boundary_attempt='existing-attempt')}

        def completed(proposal_for):
            for key in tuple(pending):
                self.assertIsNotNone(proposal_for(key))
                yield key, pending.pop(key)

        asked = []
        applied = []

        def answer(cid, vector):
            asked.append((cid, vector))
            return self.bounds(cid == 'b')

        result = S.run('PR_PAULI', [first, second], {}, O.FixtureBackend(answer, TAU),
                       dict(scaled_shots=policy), TAU, None, read_completed=completed,
                       on_boundary_result=lambda key, answer: applied.append((key, answer['scaled_cycle_boundary_attempt'])))
        self.assertEqual(applied, [(('a', (8, 8)), 'existing-attempt')])
        self.assertEqual(asked, [('a', (6, 6)), ('b', (6, 6))])
        self.assertEqual(result['by_configuration'][0]['best']['N_X'], [8])
        self.assertEqual(result['by_configuration'][0]['minimum_status'], 'GRID_MINIMUM_CONFIRMED')
        self.assertEqual(result['by_configuration'][1]['best']['N_X'], [6])

    def test_off_grid_reference_costs_less_without_becoming_grid_best(self):
        p = S.settings(dict(M=[0], grid=dict(min_k=2, max_k=2, divisor=1)))
        c = self.candidate('c', [2, 2], kappa='2')
        answer = O.FixtureBackend(lambda cid, vector: self.bounds(True), TAU)
        result = S.run('PR_PAULI', [c], {}, answer, dict(scaled_shots=p), TAU, None)
        summary = result['scaled_shots']
        self.assertEqual(summary['all_M_best']['N_X'], [44])
        self.assertEqual(summary['comparison_only_best']['N_X'], [11])
        self.assertEqual(summary['comparison_only_delta_RZ'], -132)

    def test_technical_hold_and_equal_cost_smaller_multiplier_are_unresolved(self):
        a=self.candidate('zero', [0,0]);b=self.candidate('independent',[3,3], kappa='8')
        class Backend:
            def answer(self, row):
                if row['configuration_id']=='zero' and row['N_X']==[6]:
                    return dict(status='UNKNOWN',failure_kind='PRE_API_SCOPE_REJECTION',reason='COUNT_ONLY_SCOPE_EXCEEDED',calls=1)
                return dict(status=O.PASS,MSE_lower=0,MSE_upper=TAU,calls=1,source='ARTIFICIAL')
        policy=dict(M=[0],grid=dict(min_k=-2,max_k=-1,divisor=2),compare_paper=False)
        out=S.run('PR_PAULI',[a,b],{},Backend(),dict(scaled_shots=policy),TAU,None)
        rows={r['configuration_id']:r for r in out['by_configuration']}
        self.assertEqual(rows['zero']['minimum_status'],'EVALUATED_MINIMUM')
        self.assertEqual(rows['zero']['best']['N_X'],[8])
        self.assertEqual(rows['zero']['allocations'][0]['status'],'TECHNICAL_HOLD')
        self.assertEqual(rows['independent']['minimum_status'],'GRID_MINIMUM_CONFIRMED')

    def test_no_host_does_not_consume_the_work_slice_or_repeat_a_proposal(self):
        candidates = [self.candidate('a', [1, 1]), self.candidate('b', [3, 3])]
        asked = []

        class NoHost:
            def answer(self, row):
                asked.append((row['configuration_id'], row['vector']))
                return dict(status='HOST_ELIGIBILITY_HOLD', reason='NO_MATCHING_ELIGIBLE_HOST', calls=0)

        policy = dict(M=[0], grid=dict(min_k=-2, max_k=0, divisor=1), compare_paper=False)
        result = S.run('PR_PAULI', candidates, {}, NoHost(), dict(scaled_shots=policy, work_slice_steps=1), TAU, 5)
        self.assertEqual(len(asked), 6)
        self.assertEqual(len(set(asked)), len(asked))
        self.assertEqual(result['stop_reason'], 'UNRESOLVED_SCALED_SCOPE')
        self.assertEqual(result['new_calls'], 0)
        self.assertTrue(all(row['reason'] == 'NO_MATCHING_ELIGIBLE_HOST' for row in result['held']))

    def test_normal_schedule_batches_and_input_hold_resume(self):
        method = 'FULL_PF'
        for case, total_budget in [('batch', 5), ('capped', 2), ('input_hold', 5), ('host_hold', 5)]:
            with self.subTest(case=case), tempfile.TemporaryDirectory(prefix='artificial-scaled-schedule-') as tmp:
                staged = Path(tmp)
                problem, context, routes = fixture([method], configurations=1, lookahead=1)
                problem.update(problem=dict(system='ARTIFICIAL_SCALED_SHOTS', hamiltonian_data=dict(
                    expected=dict(fragment_count=10))), rpe=dict(M=1), execution_routes=routes)
                problem['accuracy']['epsilon_E_decimal'] = S.EPSILON
                context['tau'] = TAU
                context['saved'].table.clear()
                base, = context['candidates']
                base['prices'] = [F(1)] * 4
                routes[method][0]['artificial'].update(weights=[1]*3, scale='1', tau=str(TAU))
                executor = dict(scheduler='concurrent', max_concurrent_jobs=1)
                if case == 'host_hold':
                    hosts = staged/'HOST_ELIGIBILITY.json'
                    write(hosts, dict(schema='RPE_Q3_HOST_ELIGIBILITY_V1', jobs={}))
                    executor['distributed'] = dict(port=0, host_eligibility=str(hosts))
                spec = dict(round_id='ARTIFICIAL', methods=[method], science_approved=True,
                            max_new_q3_per_method={method: total_budget}, executor=executor, search_to_rule_stop=True)
                write(staged/'PROBLEM.json', problem)
                write(staged/'ROUND.json', spec)

                def driver_factory(args):
                    # Supply only the candidate discovery and immutable inputs for this fixture.
                    d = entry.WidthDriver.__new__(entry.WidthDriver)
                    d.run, d.a = args.run_dir, args
                    d.state_file = d.run/'KAPPA_STATE.json'
                    d.state = load(d.state_file) if d.state_file.exists() else dict(cycle=0, families={}, points=[])
                    d.spec, d.problem = load(args.round), load(args.problem)
                    d.methods, d.widths = [method], {}
                    d.rule_stop = d.scaled_shots = True
                    d.live_ready_refill = False
                    d.wide = dict(per_decision=1 if case == 'host_hold' else 8)
                    d.bootstrap_families = d.complete_points = lambda: None
                    d.plan = lambda: ([], {})
                    d.context = lambda _: deepcopy(context)
                    d.completion_api = lambda: SimpleNamespace(state={'records': {}},
                        install=lambda _, scoped, records: scoped['execution_routes'])
                    return d

                invocations = []
                def launch(run, problem, active):
                    invocations.append(str(len(invocations)))
                    identity = dict(invocation_id=invocations[-1])
                    write(run/'LAUNCH.json', identity)
                    with redirect_stdout(io.StringIO()):
                        entry.main(['--problem', str(run/'PROBLEM.json'), '--round', str(run/'ROUND.json'),
                                    '--run-dir', str(run), '--batch', '1', '--max-cycles', '6'],
                                   driver_factory=driver_factory)
                    write(run/'EXIT.json', dict(identity, returncode=0))

                config = dict(problem=str(staged/'PROBLEM.json'), round=str(staged/'ROUND.json'), entry='schedule',
                              state_directory=str(staged/'state'), code_root=str(ROOT), code_source='ARTIFICIAL',
                              computation_source='ARTIFICIAL_FIXED', python=sys.executable)
                gateway = Gateway(config, preflight=lambda *args: dict(status='PASS'), launch=launch)
                policy = dict(M=[1, 2] if case == 'input_hold' else [1],
                              grid=dict(min_k=0 if case == 'input_hold' else -2, max_k=0, divisor=1),
                              compare_paper=False)
                initial = gateway.handle(dict(action='start', instruction='Artificial only',
                    scope=dict(methods=[method], scaled_shots=policy)))
                run = Path(initial['run_directory'])
                final = run/'SEARCH_TERMINATION.json'
                first_stop = load(run/'KAPPA_STATE.json')['stop']
                def launches():
                    return {p: p.read_bytes() for p in run.glob('jobs/*/*/LAUNCH.json')}
                before = launches()
                resume = dict(action='resume', instruction='Artificial resume', run_id=initial['run_id'])

                if case == 'host_hold':
                    self.assertEqual(first_stop['reason'], 'SCOPE_HELD_Q3')
                    self.assertFalse(final.exists())
                    self.assertFalse(before)
                    self.assertEqual(load(run/'KAPPA_STATE.json')['cycle'], 1)
                    rows = load(run/'ROUND_RESULT.json')['methods'][method]['held']
                    self.assertEqual(len(rows), 3)
                    self.assertTrue(all(r['reason'] == 'NO_MATCHING_ELIGIBLE_HOST' for r in rows))
                    self.assertEqual(gateway.handle(resume)['status'], 'STARTED')
                    self.assertFalse(launches())
                    from trottertracks.rpe_optimizer_concurrent import DistributedExecutor
                    from test_rpe_distributed_controller import ControllerFailures

                    enqueue = DistributedExecutor._enqueue
                    worker = ControllerFailures()

                    def complete_on_available_host(view, proposal, demand=False):
                        task = enqueue(view, proposal, demand)
                        if task and task.status == 'QUEUED':
                            assigned, = view.rpc('/v1/poll', dict(host_id='server1', slots=1, capacity=1,
                                                                  source_sha=view.optimizer_source))['assignments']
                            self.assertEqual(assigned['job_id'], task.job.name)
                            view.rpc('/v1/complete', worker.completion(assigned))
                        return task

                    with patch.object(DistributedExecutor, '_eligibility_for', return_value=None), \
                         patch.object(DistributedExecutor, '_enqueue', complete_on_available_host):
                        self.assertEqual(gateway.handle(resume)['status'], 'STARTED')
                    self.assertEqual(len(launches()), 3)

                elif case == 'input_hold':
                    self.assertEqual(first_stop['reason'], 'SCOPE_HELD_INPUTS')
                    self.assertFalse(final.exists())
                    self.assertEqual(len(before), 1)
                    # Resume still works with a suspension marker from the older release.
                    write(final, first_stop)
                    context['candidates'].append(dict(base, name='new-inputs', M=2, prices=[F(1)]*6,
                        configuration_id=base['configuration_id']+'-M2', source_configuration_id=base['configuration_id']))
                    self.assertEqual(gateway.handle(resume)['status'], 'STARTED')
                    archived, = (run/'stop-history').glob('legacy-search-termination-*.json')
                    self.assertEqual(load(archived), first_stop)
                    self.assertEqual(len(launches()), 2)
                    self.assertEqual({p: launches()[p] for p in before}, before)
                else:
                    self.assertEqual(len(before), 2 if case == 'capped' else 3)
                self.assertEqual(load(final)['reason'],
                    'Q3_BUDGET_EXHAUSTED' if case == 'capped' else 'REQUESTED_WIDTH_RULE_EXHAUSTED')
                before = launches()
                self.assertEqual(gateway.handle(resume)['status'], 'REUSED_COMPLETED')
                self.assertEqual(launches(), before)

    def test_normal_schedule_rechecks_wait_without_a_second_start(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            driver = entry.WidthDriver.__new__(entry.WidthDriver)
            driver.run, driver.state_file = run, run/'KAPPA_STATE.json'
            driver.a = SimpleNamespace(max_cycles=None, plan_only=False)
            driver.state = dict(cycle=0, points=[], families={})
            driver.methods, driver.widths = ['FULL_PF', 'PR_DF'], {}
            driver.rule_stop = driver.scaled_shots = driver.work_conserving_search = True
            driver.spec = dict(science_approved=True, executor=dict(distributed=dict(port=0)))
            driver.completion = SimpleNamespace(df_price_waiting_for_owner=lambda: False)
            driver.bootstrap_families = driver.complete_points = lambda: None
            driver.plan = lambda: ([], {})
            completed = dict(stop_reason='SCALED_SHOT_GRID_COMPLETE', new_calls=0)
            held = dict(stop_reason='UNRESOLVED_SCALED_SCOPE', new_calls=0,
                        held=[dict(status='TECHNICAL_HOLD', reason='NO_MATCHING_ELIGIBLE_HOST')])
            driver.batch = lambda: dict(FULL_PF=completed, PR_DF=held if driver.state['cycle'] == 1 else completed)
            real_wait = driver.wait_for_recovery

            def wait(reasons, seconds):
                self.assertEqual(reasons, ['ELIGIBLE_HOST'])
                self.assertEqual(seconds, 15)
                real_wait(reasons, 0)
                self.assertEqual(load(driver.state_file)['recovery_wait']['reasons'], reasons)

            with patch.object(driver, 'wait_for_recovery', side_effect=wait) as wait_for_recovery:
                driver.loop()
            self.assertEqual(wait_for_recovery.call_count, 1)
            self.assertEqual(driver.state['cycle'], 2)
            self.assertNotIn('recovery_wait', driver.state)
            self.assertEqual(driver.state['stop']['reason'], 'REQUESTED_WIDTH_RULE_EXHAUSTED')

    def test_feasible_point_wakes_price_work_before_remaining_grid_and_replays_once(self):
        with tempfile.TemporaryDirectory() as directory:
            work = entry.LivePriceWork(Path(directory), {})
            c = self.candidate('c', None)
            c['source_configuration_id'] = 'parent'
            policy = S.settings(dict(M=[0], grid=dict(min_k=-2,max_k=0,divisor=2), compare_paper=False))
            knowledge = {}
            first = S.run('PR_PAULI', [c], knowledge, O.FixtureBackend(lambda *_: self.bounds(True), TAU),
                          dict(scaled_shots=policy, exploratory_cost=True, feasibility_first=True),
                          TAU, None, on_feasible=work.observe, price_work_pending=work.pending.is_set)
            self.assertEqual(first['stop_reason'], 'WORK_SLICE_YIELDED')
            self.assertEqual(work.snapshot(), {'PR_PAULI': ['parent']})
            self.assertEqual(len(first['trace']), 1)
            replay = entry.LivePriceWork(Path(directory), {})
            self.assertFalse(replay.pending.is_set())
            self.assertEqual(replay.snapshot(), work.snapshot())
            replay.observe('PR_PAULI', c, dict(M=0, cost=None))
            self.assertFalse(replay.pending.is_set())
            replay.observe('PR_PAULI', dict(c, prices=[1, 1]), dict(M=0, cost=F(22)))
            self.assertEqual(load(replay.path)['points'][0]['estimated_total_RZ'], O.enc(F(22)))

    def test_shortlist_rechecks_track_the_fixed_pricing_candidate(self):
        methods = dict(PR_DF=dict(scaled_shots=dict(unpriced_feasible=[dict(configuration_id='projected', M=11)]),
                                  by_configuration=[dict(configuration_id='projected', M=11,
                                                         source_configuration_id='original'),
                                                    dict(configuration_id='priced', M=12)]),
                       FULL_PF=dict(by_configuration=[dict(configuration_id='ordinary')]))
        self.assertEqual(entry.shortlist_price_ids(methods), dict(PR_DF=['original'], FULL_PF=[]))

    def test_idle_recovery_wakes_for_original_queue_event(self):
        from trottertracks.rpe_q3_store import JobStore
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            driver = entry.WidthDriver.__new__(entry.WidthDriver)
            driver.run, driver.state_file = run, run/'KAPPA_STATE.json'
            driver.state = {'cycle': 1}
            store = JobStore(run/'distributed/QUEUE.sqlite3')
            driver.waiting_executor = SimpleNamespace(store=store, hosts={}, state=SimpleNamespace(failure=None))
            driver.waiting_revision = driver.recovery_revision(driver.waiting_executor)
            store.reserve('FULL_PF', 'fixture', {'route': {'kind': 'artificial'}}, 1, True)
            with patch.object(entry.time, 'sleep', side_effect=AssertionError('new event is already available')):
                driver.wait_for_recovery(['OWNED_ATTEMPT'], 15)

    def test_unchanged_current_owner_does_not_restart_full_search_on_timer(self):
        with tempfile.TemporaryDirectory() as directory:
            driver = entry.WidthDriver.__new__(entry.WidthDriver)
            driver.run = Path(directory)
            driver.state_file = driver.run/'KAPPA_STATE.json'
            driver.state = {'cycle': 1}
            driver.waiting_revision = 'unchanged'
            driver.waiting_executor = SimpleNamespace(prior_q3_holds=[], state=SimpleNamespace(failure=None))
            now = [0]
            def sleep(_):
                now[0] += 1000
            with patch.object(driver, 'recovery_revision', side_effect=lambda _: 'changed' if now[0] >= 2000 else 'unchanged'), \
                 patch.object(entry.time, 'monotonic', side_effect=lambda: now[0]), \
                 patch.object(entry.time, 'sleep', side_effect=sleep):
                driver.wait_for_recovery(['OWNED_ATTEMPT'], 15)
            self.assertEqual(now[0], 2000)

    def test_previous_run_owner_receipt_wakes_only_its_waiting_search(self):
        from trottertracks.rpe_q3_store import JobStore
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            driver = entry.WidthDriver.__new__(entry.WidthDriver)
            driver.run = root/'current'
            store = JobStore(driver.run/'distributed/QUEUE.sqlite3')
            prior = root/'previous'
            previous = JobStore(prior/'distributed/QUEUE.sqlite3')
            hold = dict(parent_directory=str(prior), method='FULL_PF', job_id='original')
            executor = SimpleNamespace(store=store, hosts={}, prior_q3_holds=[hold])
            initial = driver.recovery_revision(executor)
            previous.reserve('FULL_PF', 'unrelated', {'route': {'kind': 'artificial'}}, 1, True)
            self.assertEqual(initial, driver.recovery_revision(executor))
            receipt = prior/'jobs/FULL_PF/original/OUTCOME.json'
            receipt.parent.mkdir(parents=True)
            write(receipt, {'finished': True})
            self.assertNotEqual(initial, driver.recovery_revision(executor))

    def test_artificial_normal_start_queue_resume_and_legacy_pin(self):
        with tempfile.TemporaryDirectory(prefix='artificial-scaled-rpe-') as tmp:
            root=Path(tmp)
            problem, context, routes=fixture(METHODS, configurations=2, steps=100)
            problem['problem']=dict(system='ARTIFICIAL_SCALED_SHOTS',hamiltonian_data=dict(expected=dict(fragment_count=10)))
            problem['accuracy']['epsilon_E_decimal']=S.EPSILON
            problem['rpe']={'M':12}
            problem['execution_routes']=routes
            context['tau']=TAU
            context['saved'].table.clear()
            for m in METHODS:
                routes[m][0]['artificial'].update(weights=[1]*14,scale='1/1000000000',tau=str(TAU))
                a,b=[c for c in context['candidates'] if c['method']==m]
                a['prices']=[2]*24+[1,1]
                b['prices']=[1]*24+[100,100]
                a['kappa_value']='4'
                b['kappa_value']='8'
                native=dict(b,configuration_id=b['configuration_id']+'-M13',name=b['name']+'-M13',
                            source_configuration_id=b['configuration_id'],M=13,prices=[10]*28)
                context['candidates'].append(native)
            problem['search']['lookahead']=2
            spec=dict(round_id='TEMPLATE',methods=METHODS,science_approved=False,
                      max_new_q3_per_method={m:100 for m in METHODS},
                      executor=dict(scheduler='concurrent',max_concurrent_jobs=4))
            for label,data in [('PROBLEM.json',problem),('ROUND.json',spec)]:
                write(root/label,data)
            config=dict(problem=str(root/'PROBLEM.json'),round=str(root/'ROUND.json'),entry='schedule',
                state_directory=str(root/'state'),code_root=str(ROOT),code_source='OLD',
                computation_source='ARTIFICIAL_FIXED',python=sys.executable)
            old_service=root/'old.json';new_service=root/'new.json';registry=root/'releases.json'
            write(old_service,config)
            write(new_service,dict(config,code_source='NEW',scaled_shots_default=True))
            register(registry,'old',old_service,activate=True)
            launch_log=[]
            def launch(run,problem,spec):
                if spec.get('search_overrides', {}).get('rule') != S.RULE:
                    launch_log.append(('old',spec))
                    return
                launch_log.append(('new',spec))
                argv=['--problem',str(run/'PROBLEM.json'),'--round',str(run/'ROUND.json'),'--run-dir',str(run)]
                with redirect_stdout(io.StringIO()):
                    entry.main(argv)
            gateway=Gateway(dict(config,release_registry=str(registry)),preflight=lambda *a:dict(status='PASS',artificial=True),launch=launch)
            req=dict(action='start',instruction='Artificial only',scope=dict(methods=METHODS))
            first=gateway.handle(req)
            old_run=Path(first['run_directory'])
            old_round=(old_run/'ROUND.json').read_bytes()
            register(registry,'new',new_service,activate=True)
            preview=gateway.handle(dict(req,action='preview'))
            self.assertEqual(preview['applied']['search']['scaled_shots'],S.settings())
            balanced = dict(small_policy(), balance_horizon_q3=True)
            prepared = gateway.handle(dict(req, action='preview', scope=dict(req['scope'], scaled_shots=balanced)))
            self.assertEqual(prepared['applied']['search']['scaled_shots'], balanced)
            selected=dict(req,scope=dict(req['scope'],scaled_shots=small_policy()))
            with patch.object(O,'prepare',return_value=context):
                result=gateway.handle(selected)
                run=Path(result['run_directory'])
                stored=load(run/'ROUND_RESULT.json')['methods']
                jobs={p:p.read_bytes() for p in run.glob('jobs/*/*/LAUNCH.json')}
                self.assertTrue(jobs)
                again=gateway.handle(dict(action='resume',instruction='Artificial resume',run_id=result['run_id']))
                self.assertEqual(again['run_id'],result['run_id'])
                self.assertEqual(jobs,{p:p.read_bytes() for p in run.glob('jobs/*/*/LAUNCH.json')})
                old=gateway.handle(dict(action='resume',instruction='Old pinned resume',run_id=first['run_id']))
                self.assertEqual(old['release']['id'],'old')
                self.assertEqual(launch_log[-1][0], 'old')
                self.assertNotIn('scaled_shots', launch_log[-1][1].get('search_overrides', {}))
                self.assertEqual((old_run/'ROUND.json').read_bytes(),old_round)
            for method, row in stored.items():
                summary=row['scaled_shots']
                self.assertEqual(summary['all_M_best']['M'],11)
                self.assertEqual(summary['M12_best']['M'],12)
                self.assertIn('_1',summary['all_M_best']['configuration_id'] and
                    next(c['source_configuration_id'] for c in row['by_configuration']
                         if c['configuration_id']==summary['all_M_best']['configuration_id']))
                self.assertTrue(summary['M12_best']['configuration_id'].endswith('_0'))
                for case in row['by_configuration']:
                    for allocation in case['allocations']:
                        self.assertEqual(len(allocation['N_X']),case['M']+1)
                        self.assertEqual(allocation['N_X'],allocation['N_Y'])
                self.assertTrue(any(g['required_rounds']==[13] for g in row['by_configuration']))
                self.assertTrue(any(g['M']==13 and g['best'] for g in row['by_configuration']))
                self.assertEqual(summary['all_M_minimum_status'],'EVALUATED_MINIMUM')


@pytest.mark.parametrize('history_floor, budget, expected_order', [
    (100, None, ['run', 'history']),
    (1, None, ['history', 'run']),
    (100, 1, ['history', 'run']),
])
def test_small_point_wait_respects_known_floor_without_losing_saved_history(history_floor, budget, expected_order):
    method = 'FULL_PF'
    policy = dict(M=[0], grid=dict(min_k=-1, max_k=1, divisor=1), compare_paper=False)
    search = dict(scaled_shots=policy, exploratory_cost=True, finish_small_scaled_points=True)
    template = dict(method=method, M=0, ready=True, key={}, needs=[], prices=[F(1), F(1)])
    active = dict(template, configuration_id='active', name='active', terminal_shot_minimum=12)
    historical = dict(template, configuration_id='old', name='old', terminal_shot_minimum=history_floor)
    placeholder = dict(historical, ready=False, history_pending=True)
    events = []
    waits = []
    retired = {}

    def answer(row):
        assert row['configuration_id'] == 'active'
        events.append('run')
        return dict(status=O.PASS, MSE_lower=TAU/2, MSE_upper=TAU/2, source='ARTIFICIAL', calls=1)

    def await_ready():
        if 'history' in events:
            return False
        events.append('history')
        return True

    def refresh_ready():
        if 'history' in events and not retired.get(('old', (6, 6))):
            return [historical], {('old', (6, 6)): dict(status=O.PASS, MSE_lower=TAU/2, MSE_upper=TAU/2,
                                                         source='PRIOR_ROUND_JOB')}
        return [], {}

    result = S.run(method, [active, placeholder], {}, SimpleNamespace(answer=answer), search, TAU, budget,
                   refresh_ready=refresh_ready, await_ready=await_ready, on_small_point_wait=waits.append,
                   retire_allocations=retired.update)
    assert events == expected_order
    assert retired['old', (6, 6)]['status'] == O.PASS
    assert result['scaled_shots']['all_M_best']['configuration_id'] == 'old'
    assert [wait['reason'] for wait in waits] == ([] if expected_order[0] == 'run' else ['PRIOR_HISTORY_PENDING'])
    assert S.fixed_grid_start(historical, S.settings(policy)) == (
        (float('inf'), 0) if history_floor > 22 else (-1, 0))


def test_closed_input_registrations_do_not_block_a_ready_higher_point():
    method = 'FULL_PF'
    policy = dict(M=[0], grid=dict(min_k=-1, max_k=1, divisor=1), compare_paper=False)
    template = dict(method=method, M=0, key={}, needs=[], prices=[F(1), F(1)])
    active = dict(template, configuration_id='active', name='active', ready=True, terminal_shot_minimum=12)
    missing = dict(template, configuration_id='missing', name='missing', ready=False, needs=['SIGNAL'])
    order = []

    def answer(row):
        order.append('run')
        return dict(status=O.PASS, MSE_lower=TAU/2, MSE_upper=TAU/2, source='ARTIFICIAL', calls=1)

    def await_ready():
        order.append('wait')
        return False

    result = S.run(method, [active, missing], {}, SimpleNamespace(answer=answer),
                   dict(scaled_shots=policy, exploratory_cost=True, finish_small_scaled_points=True),
                   TAU, None, await_ready=await_ready, input_registrations_pending=lambda: False)
    assert order == ['run', 'wait']
    assert next(row for row in result['by_configuration'] if row['configuration_id'] == 'missing')['needs'] == ['SIGNAL']


@pytest.mark.parametrize('related', [True, False])
def test_higher_ready_point_waits_only_for_a_matching_candidate(related):
    method = 'FULL_PF'
    policy = dict(M=[0], grid=dict(min_k=-1, max_k=1, divisor=1), compare_paper=False)
    template = dict(method=method, M=0, key={}, needs=[], prices=[F(1), F(1)])
    active = dict(template, configuration_id='active', name='active', ready=True, terminal_shot_minimum=12)
    missing = dict(template, configuration_id='missing', name='missing', ready=False, needs=['SIGNAL'])
    pending = {'missing' if related else 'unrelated'}
    order = []

    def await_ready():
        if not pending:
            return False
        order.append('preparation_finished')
        pending.clear()
        return True

    def answer(row):
        order.append('q3_started')
        return dict(status=O.PASS, MSE_lower=TAU/2, MSE_upper=TAU/2, source='ARTIFICIAL', calls=1)

    result = S.run(method, [active, missing], {}, SimpleNamespace(answer=answer),
                   dict(scaled_shots=policy, exploratory_cost=True, finish_small_scaled_points=True),
                   TAU, None, await_ready=await_ready, input_registrations_pending=lambda: bool(pending),
                   input_registration_scope=lambda: frozenset(pending))
    expected = ['preparation_finished', 'q3_started']
    assert order == (expected if related else expected[::-1])
    assert next(row for row in result['by_configuration'] if row['configuration_id'] == 'missing')['needs'] == ['SIGNAL']


def test_ready_standby_can_run_during_earlier_input_wait_without_adoption():
    method = 'FULL_PF'
    policy = dict(M=[0], grid=dict(min_k=-1, max_k=1, divisor=1), compare_paper=False)
    base = dict(method=method, M=0, key={}, needs=[], prices=[F(1), F(1)])
    active = dict(base, configuration_id='active', name='active', ready=True, terminal_shot_minimum=12)
    missing = dict(base, configuration_id='missing', name='missing', ready=False, needs=['SIGNAL'])
    pending = {'missing'}
    events = []

    def standby(choice, proposals):
        if choice is None and proposals and pending:
            assert all(row['origin']['defer_until_selected'] is True for row in proposals)
            events.append(('offer', proposals[0]['configuration_id']))

    def await_ready():
        if not pending:
            return False
        events.append(('prepared', 'missing'))
        pending.clear()
        return True

    def answer(row):
        assert 'defer_until_selected' not in row['origin']
        events.append(('adopt', row['configuration_id']))
        return dict(status=O.PASS, MSE_lower=TAU/2, MSE_upper=TAU/2, source='ARTIFICIAL', calls=1)

    S.run(method, [active, missing], {}, SimpleNamespace(answer=answer),
          dict(scaled_shots=policy, exploratory_cost=True, finish_small_scaled_points=True,
               q3_execute_during_input_wait=True), TAU, None, await_ready=await_ready,
          input_registrations_pending=lambda: bool(pending), input_registration_scope=lambda: frozenset(pending),
          submit_standby=standby)
    assert events == [('offer', 'active'), ('prepared', 'missing'), ('adopt', 'active')]


@pytest.mark.parametrize('arrival, blocked', [(False, False), (True, False), (True, True)])
def test_arrival_adoption_advances_a_series_during_an_earlier_input_wait(arrival, blocked):
    """Adopting later-point standby results as they arrive changes no outcome.

    Without it the series runs only its next point during the wait. With it
    the series also runs and adopts its following points, and the selector
    passes the cross-method point gate without waiting. While another
    selector still registers its inputs, the selector behaves as without it.
    """
    adopting = arrival and not blocked
    method = 'FULL_PF'
    policy = dict(M=[0], grid=dict(min_k=-1, max_k=2, divisor=1), compare_paper=False)
    base = dict(method=method, M=0, key={}, needs=[], prices=[F(1), F(1)])
    active = dict(base, configuration_id='active', name='active', ready=True, terminal_shot_minimum=12)
    missing = dict(base, configuration_id='missing', name='missing', ready=False, needs=['SIGNAL'])
    pending = {'missing'}
    events, completed = [], []
    verdicts = {0: O.FAIL, 1: O.FAIL, 2: O.PASS}

    def result(row):
        status = verdicts[row['smallest_grid_k']]
        mse = TAU/2 if status == O.PASS else TAU*2
        return dict(status=status, MSE_lower=mse, MSE_upper=mse, source='ARTIFICIAL', calls=0)

    def standby(choice, proposals):
        # The queue runs each offered allocation once.
        for row in proposals:
            if row['configuration_id'] == 'active' and ('run', row['smallest_grid_k']) not in events:
                events.append(('run', row['smallest_grid_k']))
                completed.append(row)

    def read_completed(proposal_for):
        while completed:
            row = completed.pop(0)
            key = row['configuration_id'], row['vector']
            if proposal_for(key) is not None and (adopting or not row['origin'].get('defer_until_selected')):
                events.append(('arrive', row['smallest_grid_k']))
                yield key, result(row)

    def await_ready():
        if adopting and completed:
            return True
        if not pending:
            return False
        events.append('prepared')
        pending.clear()
        return True

    def answer(row):
        assert 'defer_until_selected' not in row['origin']
        events.append(('select', row['smallest_grid_k']))
        return result(row)

    out = S.run(method, [active, missing], {}, SimpleNamespace(answer=answer),
                dict(scaled_shots=policy, exploratory_cost=True, finish_small_scaled_points=True,
                     q3_execute_during_input_wait=True), TAU, None, await_ready=await_ready,
                input_registrations_pending=lambda: bool(pending), input_registration_scope=lambda: frozenset(pending),
                submit_standby=standby, read_completed=read_completed,
                # The gate never admits a waiting selector: only arrival adoption passes it.
                small_point_admission=lambda point, *, wait: not (wait and adopting),
                enable_arrival_adoption=(lambda enabled: events.append(('enabled', enabled))) if arrival else None,
                arrival_blocked=(lambda: blocked) if arrival else None)
    if adopting:
        assert events == [('enabled', True), ('run', 1), ('arrive', 1), ('run', 2), ('arrive', 2), 'prepared']
    else:
        assert events == [('enabled', False)] * arrival + [('run', 1), 'prepared', ('select', 1), ('select', 2)]
    best = next(row for row in out['by_configuration'] if row['configuration_id'] == 'active')['best']
    assert (best['smallest_grid_k'], best['vector']) == (2, (44, 44))


@pytest.mark.parametrize('search, budget', [
    (dict(exploratory_cost=True), 5),          # a finite Q3 budget
    (dict(), None),                            # fixed prices: method-cost cutoff can depend on order
])
def test_arrival_adoption_stays_off_where_adoption_order_can_matter(search, budget):
    method = 'FULL_PF'
    policy = dict(M=[0], grid=dict(min_k=-1, max_k=0, divisor=1), compare_paper=False)
    candidate = dict(method=method, M=0, key={}, needs=[], prices=[F(1), F(1)], configuration_id='only',
                     name='only', ready=True, terminal_shot_minimum=1)
    enabled = []

    def answer(row):
        return dict(status=O.PASS, MSE_lower=TAU/2, MSE_upper=TAU/2, source='ARTIFICIAL', calls=1)

    S.run(method, [candidate], {}, SimpleNamespace(answer=answer),
          dict(search, scaled_shots=policy, finish_small_scaled_points=True, q3_execute_during_input_wait=True),
          TAU, budget, submit_standby=lambda choice, proposals: None, read_completed=lambda proposal_for: iter(()),
          small_point_admission=lambda point, *, wait: True, enable_arrival_adoption=enabled.append)
    assert enabled == [False]


def test_arrival_adoption_resumes_once_other_selectors_have_registered_inputs():
    method = 'FULL_PF'
    policy = dict(M=[0], grid=dict(min_k=-1, max_k=0, divisor=1), compare_paper=False)
    candidate = dict(method=method, M=0, key={}, needs=[], prices=[F(1), F(1)], configuration_id='only',
                     name='only', ready=True, terminal_shot_minimum=1)
    enabled, registering = [], [True]

    def answer(row):
        return dict(status=O.PASS, MSE_lower=TAU/2, MSE_upper=TAU/2, source='ARTIFICIAL', calls=1)

    def blocked():
        # The other selector finishes its registration after the first check.
        return registering.pop() if registering else False

    S.run(method, [candidate], {}, SimpleNamespace(answer=answer),
          dict(exploratory_cost=True, scaled_shots=policy, finish_small_scaled_points=True,
               q3_execute_during_input_wait=True),
          TAU, None, submit_standby=lambda choice, proposals: None, read_completed=lambda proposal_for: iter(()),
          small_point_admission=lambda point, *, wait: True, enable_arrival_adoption=enabled.append,
          arrival_blocked=blocked)
    assert enabled == [False, True]


def test_accepted_head_is_adopted_before_refilling_standby_at_the_next_point():
    method = 'FULL_PF'
    base = dict(method=method, M=0, key={}, needs=[], prices=[F(1), F(1)])
    active = dict(base, configuration_id='active', name='active', ready=True, terminal_shot_minimum=11)
    waiting = dict(base, configuration_id='waiting', name='waiting', ready=False, needs=['SIGNAL'])
    pending = {'waiting'}
    events = []

    def await_ready():
        if not pending:
            return False
        pending.clear()
        events.append('inputs_resolved')
        return True

    def accepted(row):
        if row['smallest_grid_k'] == 0:
            events.append('accepted')
            return dict(status=O.FAIL, MSE_lower=TAU*2, MSE_upper=TAU*3, calls=0, source='ARTIFICIAL')
        return None

    def answer(row):
        events.append(('new', row['smallest_grid_k']))
        return dict(status=O.PASS, MSE_lower=F(0), MSE_upper=F(0), calls=1, source='ARTIFICIAL')

    def standby(choice, proposals):
        if choice is not None:
            events.append(('refill', choice['smallest_grid_k']))

    search = dict(exploratory_cost=True, finish_small_scaled_points=True, q3_execute_during_input_wait=True,
                  scaled_shots=dict(M=[0], grid=dict(min_k=-1, max_k=1, divisor=1), compare_paper=False))
    S.run(method, [active, waiting], {}, SimpleNamespace(answer=answer), search, TAU, None,
          submit_standby=standby, answer_accepted=accepted, await_ready=await_ready,
          input_registrations_pending=lambda: bool(pending), input_registration_scope=lambda: frozenset(pending))
    assert events == ['inputs_resolved', 'accepted', ('refill', 1), ('new', 1)]


def test_ready_independent_series_refill_across_horizons_in_priority_order():
    method = 'FULL_PF'
    policy = dict(M=[0, 1, 2], grid=dict(min_k=0, max_k=1, divisor=1), compare_paper=False)
    template = dict(method=method, key={}, terminal_shot_minimum=1)
    ready = [dict(template, configuration_id=f'ready-{M}', name=f'ready-{M}',
                  ready=True, needs=[], prices=[F(1)]*(2*(M+1)), M=M) for M in (2, 1)]
    missing = dict(template, configuration_id='missing', name='missing', ready=False,
                   needs=['SIGNAL'], prices=[F(1)]*2, M=0)
    pending, offered, adopted = {'missing'}, [], []

    def standby(choice, proposals):
        if choice is None and pending:
            offered.append([(row['configuration_id'], row['origin'].get('defer_until_selected'))
                            for row in proposals])

    def await_ready():
        was_pending = bool(pending)
        pending.clear()
        return was_pending

    def answer(row):
        adopted.append(row['configuration_id'])
        assert 'defer_until_selected' not in row['origin']
        return dict(status=O.PASS, MSE_lower=TAU/2, MSE_upper=TAU/2, source='ARTIFICIAL', calls=1)

    S.run(method, [*ready, missing], {}, SimpleNamespace(answer=answer),
          dict(scaled_shots=policy, exploratory_cost=True, finish_small_scaled_points=True,
               q3_execute_during_input_wait=True), TAU, None, await_ready=await_ready,
          input_registrations_pending=lambda: bool(pending), input_registration_scope=lambda: frozenset(pending),
          submit_standby=standby)
    assert offered[0] == [('ready-1', True), ('ready-2', True)]
    assert adopted == ['ready-1', 'ready-2']


def test_prior_history_requires_adoption_for_a_deferred_result(tmp_path):
    import sqlite3

    from trottertracks.rpe_accepted_history import can_import_q3_history
    from trottertracks.rpe_q3_store import digest

    job = tmp_path/'jobs'/'FULL_PF'/'job-id'
    ledger = tmp_path/'distributed'/'QUEUE.sqlite3'
    ledger.parent.mkdir()
    request = dict(origin={'defer_until_selected':True})
    with sqlite3.connect(ledger) as db:
        db.execute('CREATE TABLE jobs(job_id, state, request_sha256, adopted_epoch)')
        db.execute('INSERT INTO jobs VALUES (?, ?, ?, NULL)', (job.name, 'ACCEPTED', digest(request)))
    assert not can_import_q3_history(job, request)
    with sqlite3.connect(ledger) as db:
        db.execute('UPDATE jobs SET adopted_epoch = 200')
    assert can_import_q3_history(job, request)
    assert not can_import_q3_history(job, dict(request, configuration_id='different'))


def test_input_wait_rechecks_a_finished_preparation_without_a_ready_candidate(tmp_path, monkeypatch):
    """A terminal or retired producer can shrink the wait without publishing READY."""
    from concurrent.futures import ThreadPoolExecutor
    from trottertracks.rpe_optimizer_concurrent import ConcurrentExecutor, optimize
    from trottertracks.rpe_preparation_round import ReadySnapshotSource

    method = 'FULL_PF'
    problem, context, routes = fixture([method], configurations=2)
    problem['rpe'] = dict(M=0)
    problem['search'].update(rule=S.RULE, work_conserving_search=True, finish_small_scaled_points=True,
        exploratory_cost=True, max_steps_per_method=None,
        scaled_shots=dict(M=[0], grid=dict(min_k=-1, max_k=1, divisor=1), compare_paper=False))
    context['saved'].table.clear()
    context['tau'] = TAU
    ready, waiting = context['candidates']
    ready.update(terminal_shot_minimum=12, prices=[F(1), F(1)])
    waiting.update(ready=False, needs=['SIGNAL'])
    routes[method][0]['artificial'].update(weights=[1], scale=str(TAU), tau=str(TAU))
    original_candidates = deepcopy(context['candidates'])
    executor = ConcurrentExecutor(ROOT, tmp_path/'run', routes, context['expected'], problem,
                                  budgets={method: None}, science_approved=True)
    source = ReadySnapshotSource(executor, {c['configuration_id']: c for c in context['candidates']})
    source.set_preparing(frozenset({waiting['configuration_id'], 'unrelated'}))
    sleeping, started = threading.Event(), threading.Event()
    calls = []
    original_wait = ConcurrentExecutor.await_selector_inputs
    original_answer = ConcurrentExecutor.answer

    def await_inputs(view, ready, stopped):
        sleeping.set()
        return original_wait(view, ready, stopped)

    def answer(view, proposal):
        calls.append((proposal['configuration_id'], proposal['vector']))
        answer = original_answer(view, proposal)
        started.set()
        return answer

    monkeypatch.setattr(ConcurrentExecutor, 'await_selector_inputs', await_inputs)
    monkeypatch.setattr(ConcurrentExecutor, 'answer', answer)
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(optimize, ROOT, problem, context=context, executor=executor,
                             methods=[method], max_new={method: 'UNLIMITED'}, ready_source=source)
        try:
            assert sleeping.wait(5)
            assert not started.is_set()
            source.set_preparing(frozenset({'unrelated'}))
            assert started.wait(2), 'Finished preparation still blocks Q3 on the next verified point'
        finally:
            source.finish_registration()
            result = future.result(timeout=5)[method]

    assert calls == [(ready['configuration_id'], (22, 22))]
    assert result['scaled_shots']['all_M_best']['configuration_id'] == ready['configuration_id']
    assert result['new_calls'] == 1
    assert list((executor.run_dir/'jobs'/method).glob('*/OUTCOME.json'))
    assert context['candidates'] == original_candidates


def test_published_history_for_another_candidate_does_not_hold_the_ready_q3(tmp_path, monkeypatch):
    from trottertracks.rpe_optimizer_concurrent import ConcurrentExecutor, optimize
    from trottertracks.rpe_preparation_round import ReadySnapshotSource

    method = 'FULL_PF'
    problem, context, routes = fixture([method], configurations=3)
    problem['rpe'] = dict(M=0)
    problem['search'].update(rule=S.RULE, work_conserving_search=True, finish_small_scaled_points=True,
        exploratory_cost=True, max_steps_per_method=None,
        scaled_shots=dict(M=[0], grid=dict(min_k=-1, max_k=1, divisor=1), compare_paper=False))
    context['saved'].table.clear()
    context['tau'] = TAU
    active, missing, late = context['candidates']
    for candidate in (active, missing, late):
        candidate['prices'] = [F(1), F(1)]
    active['terminal_shot_minimum'] = 12
    missing.update(ready=False, needs=['SIGNAL'])
    context['candidates'] = [active, missing]

    run = tmp_path/'run'
    executor = ConcurrentExecutor(ROOT, run, routes, context['expected'], problem, budgets={method: None},
                                  science_approved=True, prior_run_dirs=[tmp_path/'previous'])
    executor.optimizer_history_directory = run/'history'
    source = ReadySnapshotSource(executor, {c['configuration_id']: c for c in context['candidates']})
    source.finish_registration()
    source.publish({late['configuration_id']: late}, routes, context['expected'], set())
    checking, dispatched = threading.Event(), threading.Event()
    starts = []

    def prior(view, candidates):
        assert [c['configuration_id'] for c in candidates] == [late['configuration_id']]
        checking.set()
        assert dispatched.wait(5), 'Unrelated input blocked the ready Q3'
        return {}, []

    def answer(view, proposal):
        assert checking.is_set()
        starts.append(proposal['configuration_id'])
        dispatched.set()
        return dict(status=O.PASS, MSE_lower=TAU/2, MSE_upper=TAU/2, source='ARTIFICIAL', calls=1)

    monkeypatch.setenv('RPE_PBS_INDEPENDENT_PREPARATION', '1')
    monkeypatch.setattr(ConcurrentExecutor, 'prior_records', prior)
    monkeypatch.setattr(ConcurrentExecutor, 'answer', answer)
    monkeypatch.setattr(executor.prior_history_inventory, 'configurations_without_prior_jobs',
        lambda directories, ids: set(ids) & {active['configuration_id']})
    optimize(ROOT, problem, context=context, executor=executor, methods=[method],
             max_new={method: 'UNLIMITED'}, ready_source=source)
    assert starts[0] == active['configuration_id']

def test_blocked_method_prefetches_readiness_before_reserving_or_evaluating():
    method = 'FULL_PF'
    candidate = dict(method=method, configuration_id='ready', name='ready', M=0, key={},
                     needs=[], prices=[F(1), F(1)], ready=True)
    policy = dict(M=[0], grid=dict(min_k=0, max_k=0, divisor=1), compare_paper=False)
    events = []

    def gate(point, *, wait):
        return not wait or 'probe' in events

    def probe(rows):
        assert [row['configuration_id'] for row in rows] == ['ready']
        events.append('probe')

    def submit(choice, _):
        if choice is not None:
            events.append('reserve')

    def evaluate(_):
        events.append('evaluate')
        return dict(status=O.PASS, MSE_lower=TAU/2, MSE_upper=TAU/2, source='ARTIFICIAL', calls=1)

    S.run(method, [candidate], {}, None, dict(scaled_shots=policy, exploratory_cost=True,
          finish_small_scaled_points=True, work_conserving_search=True), TAU, None,
          answer_now=evaluate, submit_standby=submit, prefetch_readiness=probe, small_point_admission=gate)
    assert events == ['probe', 'reserve', 'evaluate']


def test_small_point_reports_missing_signals_and_clears_focus_on_arrival():
    method = 'FULL_PF'
    policy = dict(M=[0], grid=dict(min_k=-1, max_k=1, divisor=1), compare_paper=False)
    template = dict(method=method, M=0, key={}, needs=[], prices=[F(1), F(1)])
    active = dict(template, configuration_id='active', name='active', ready=True, terminal_shot_minimum=12)
    missing = dict(template, configuration_id='missing', name='missing', ready=False, needs=['SIGNAL'])
    pending_history = dict(template, configuration_id='history', name='history', ready=False,
                           history_pending=True, terminal_shot_minimum=100)
    waits = []
    arrived = False
    delivered = False

    def await_ready():
        nonlocal arrived
        if arrived:
            return False
        arrived = True
        return True

    def refresh_ready():
        nonlocal delivered
        if arrived and not delivered:
            delivered = True
            return [dict(missing, ready=True, needs=[])], {}
        return [], {}

    def answer(row):
        return dict(status=O.PASS, MSE_lower=TAU/2, MSE_upper=TAU/2, source='ARTIFICIAL', calls=1)

    S.run(method, [active, missing, pending_history], {}, SimpleNamespace(answer=answer),
          dict(scaled_shots=policy, exploratory_cost=True, finish_small_scaled_points=True),
          TAU, None, await_ready=await_ready, refresh_ready=refresh_ready,
          input_registrations_pending=lambda: not delivered,
          on_preparation_input_wait=lambda method, ids: waits.append((method, ids)))
    assert waits == [(method, {'missing'}), (method, set())]


@pytest.mark.parametrize('adaptive, owned', [(False, False), (True, False), (False, True)])
def test_terminal_shot_floor_skips_only_unowned_impossible_allocations(adaptive, owned):
    from trottertracks.rpe_q3_evaluation import terminal_shot_minimum

    raw = dict(real=0.8, imag=0.3)
    assert terminal_shot_minimum(12, 0.1, S.EPSILON, raw) == 1
    floor = terminal_shot_minimum(8, 0.1, S.EPSILON, raw)
    assert floor > 11
    shots = dict(M=[8], grid=dict(min_k=0, max_k=0, divisor=4), compare_paper=False, adaptive_bounds=adaptive)
    candidate = dict(configuration_id='floor', method='FULL_PF', name='floor', M=8, key={}, ready=True,
                     needs=[], prices=[F(1)] * 18, terminal_shot_minimum=floor,
                     price_status='SOURCE_BOUND_HCHAIN_PRICES')
    calls = []
    def answer(row):
        calls.append(row['vector'][-1])
        return dict(status=O.FAIL, MSE_lower=2*TAU, MSE_upper=2*TAU, source='ARTIFICIAL', calls=1)
    result = S.run('FULL_PF', [candidate], {}, SimpleNamespace(answer=answer),
                   dict(scaled_shots=shots), TAU, 1,
                   free=(lambda _: True) if owned else None,
                   external_incumbent=dict(cost=10**6, M=8) if adaptive else None)
    rows = result['by_configuration'][0]['allocations']
    assert rows[0]['status'] == (O.FAIL if owned else S.TERMINAL_MSE_PRUNED)
    if adaptive:
        k = S.first_k_with_terminal_shots(floor, 1, 4)
        assert calls == [S.dyadic_count(11, k, 4)]
        assert S.dyadic_count(11, k - 1, 4) < floor <= calls[0]
    else:
        assert calls == ([11] if owned else [])


@pytest.mark.parametrize('external', [None, dict(cost=400, M=7, retain_adaptive_frontier=True)])
def test_native_adaptive_shots_uses_same_horizon_incumbent(external):
    method = 'FULL_PF'
    policy = dict(M=[7, 8], grid=dict(min_k=0, max_k=0, divisor=1),
                  compare_paper=False, adaptive_bounds=True)
    candidates = [dict(configuration_id=cid, method=method, name=cid, M=M, key={},
                       ready=True, needs=[], prices=[F(price)] * (2 * (M + 1)),
                       price_status='SOURCE_BOUND_HCHAIN_PRICES')
                  for cid, M, price in [('short', 7, 1), ('long-incumbent', 8, 5), ('long', 8, 2)]]
    calls = []

    def answer(row):
        cid, terminal = row['configuration_id'], row['vector'][-1]
        calls.append((cid, terminal))
        passed = terminal >= {'short': 11, 'long-incumbent': 11, 'long': 22}[cid]
        mse = TAU / 2 if passed else 2 * TAU
        return dict(status=O.PASS if passed else O.FAIL, MSE_lower=mse, MSE_upper=mse,
                    source='ARTIFICIAL', calls=1)

    result = S.run(method, candidates, {}, SimpleNamespace(answer=answer),
                   dict(scaled_shots=policy, native_hchain_horizons=True), TAU, None,
                   external_incumbent=external)

    assert ('long', 22) in calls
    rows = {row['configuration_id']: row for row in result['by_configuration']}
    assert rows['long']['best']['cost'] < rows['long-incumbent']['best']['cost']


@pytest.mark.parametrize('edge_k', [0, 2])
def test_terminal_shot_floor_replays_saved_adaptive_allocations(edge_k):
    method = 'FULL_PF'
    M = 8
    policy = dict(M=[M], grid=dict(min_k=edge_k, max_k=edge_k, divisor=1),
                  compare_paper=False, adaptive_bounds=True)
    candidate = dict(configuration_id='saved', method=method, name='saved', M=M, key={},
                     ready=True, needs=[], prices=[F(1)] * (2 * (M + 1)),
                     price_status='SOURCE_BOUND_HCHAIN_PRICES', terminal_shot_minimum=44)

    def saved_vector(k):
        counts = [S.dyadic_count(base, k, 1) for base in S.base_shots(M)]
        return O.interleave(counts, counts)

    def evidence(mse):
        return dict(status=O.PASS if mse <= TAU else O.FAIL, MSE_lower=mse, MSE_upper=mse,
                    source='SAVED_FIXTURE', calls=0, allocation_rule=S.RULE)

    owned_k = 1
    knowledge = {('saved', saved_vector(edge_k)): evidence(2 * TAU if edge_k == 0 else TAU / 2),
                 ('saved', saved_vector(owned_k)): evidence(2 * TAU)}
    result = S.run(method, [candidate], knowledge, SimpleNamespace(), dict(scaled_shots=policy),
                   TAU, 0, external_incumbent=dict(cost=10000, M=M))

    assert result['new_calls'] == 0
    allocations = result['by_configuration'][0]['allocations']
    assert any(row['smallest_grid_k'] == owned_k and row['status'] == O.FAIL for row in allocations)
    assert knowledge['saved', saved_vector(owned_k)]['source'] == 'SAVED_FIXTURE'


def test_terminal_shot_floor_collects_late_owned_result():
    method = 'FULL_PF'
    M = 8
    policy = dict(M=[M], grid=dict(min_k=0, max_k=0, divisor=1), compare_paper=False)
    candidate = dict(configuration_id='late', method=method, name='late', M=M, key={},
                     ready=True, needs=[], prices=[F(1)] * (2 * (M + 1)), terminal_shot_minimum=44)
    counts = S.base_shots(M)
    key = 'late', O.interleave(counts, counts)
    delivered = False

    def read_completed(lookup):
        nonlocal delivered
        if not delivered and lookup(key) is not None:
            delivered = True
            yield key, dict(status=O.FAIL, MSE_lower=2 * TAU, MSE_upper=2 * TAU,
                            source='LATE_OWNED_FIXTURE', calls=0)

    knowledge = {}
    result = S.run(method, [candidate], knowledge, SimpleNamespace(), dict(scaled_shots=policy),
                   TAU, 0, read_completed=read_completed)
    assert result['new_calls'] == 0
    assert knowledge[key]['source'] == 'LATE_OWNED_FIXTURE'
    row = result['by_configuration'][0]['allocations'][0]
    assert row['status'] == O.FAIL and 'minimum_terminal_shots' not in row


def test_reprice_exact_saved_q3_during_exploratory_search():
    method = 'PR_DF'
    scope = small_policy((13,))
    unpriced = dict(configuration_id='df', method=method, name='df', M=13, key={},
                    ready=True, needs=['PRICE_AXES:2'], prices=None)
    priced = dict(unpriced, needs=[], prices=[F(5)]*28)
    calls = []

    def answer(row):
        calls.append(row['vector'])
        return dict(status=O.PASS, MSE_lower=F(0), MSE_upper=TAU, source='ARTIFICIAL', calls=1)

    search = dict(scaled_shots=scope, exploratory_cost=True)
    knowledge = {}
    def refresh():
        return ([priced] if knowledge else []), {}
    result = S.run(method, [unpriced], knowledge, SimpleNamespace(answer=answer), search, TAU, 2,
                   refresh_ready=refresh)
    assert len(calls) == len(set(calls)) == 2
    assert result['stop_reason'] == 'EXPLORATORY_GRID_COMPLETE'
    assert result['scaled_shots']['estimated_order'][0]['cost'] == 5*sum(calls[0])
    assert result['scaled_shots']['unpriced_feasible'] == []


def test_price_service_runs_during_the_same_selector_invocation():
    from threading import Event
    received=Event(); starts=[]
    def selector():
        starts.append('selector')
        assert received.wait(2)
        return {'FULL_PF':'unchanged','PR_DF':'price-ready'}
    def service():
        received.set()
    result=entry.run_selector_with_service(selector,service,lambda error:received.set())
    assert starts==['selector']
    assert result=={'FULL_PF':'unchanged','PR_DF':'price-ready'}


def test_dominated_inconclusive_and_technical_holds_do_not_hide_a_confirmed_minimum():
    candidate = dict(configuration_id='fixture', name='fixture', method='FULL_PF', key={},
                     M=0, ready=True, needs=[], prices=[F(1), F(1)])
    search = {'scaled_shots': dict(M=[0], grid=dict(min_k=-1, max_k=0, divisor=1), compare_paper=False)}
    passed = dict(status=O.PASS, MSE_lower=0, MSE_upper=TAU, source='fixture')
    inconclusive = dict(status='INCONCLUSIVE', MSE_lower=0, MSE_upper=2*TAU, source='fixture')
    pass_key = ('fixture', (6, 6))
    hold = dict(configuration_id='fixture', N_X=[11], N_Y=[11])

    report = S.run('FULL_PF', [candidate], {pass_key: passed, ('fixture', (11, 11)): inconclusive},
                   None, search, TAU, 0, science_approved=False)
    assert report['stop_reason'] == 'SCALED_SHOT_GRID_COMPLETE_WITH_INCONCLUSIVE'
    assert report['scaled_shots']['dominated_inconclusive'] == 1
    assert report['by_configuration'][0]['minimum_status'] == 'GRID_MINIMUM_CONFIRMED'

    report = S.run('FULL_PF', [candidate], {pass_key: passed}, None, search, TAU, 0,
                   science_approved=False, held=[hold])
    assert report['stop_reason'] == 'SCALED_SHOT_GRID_COMPLETE'
    assert report['by_configuration'][0]['unresolved_competitors'] == 0
    report = S.run('FULL_PF', [candidate], {('fixture', (11, 11)): passed}, None, search, TAU, 0,
                   science_approved=False, held=[dict(hold, N_X=[6], N_Y=[6])])
    assert report['stop_reason'] == 'UNRESOLVED_SCALED_SCOPE'
    assert report['by_configuration'][0]['unresolved_competitors'] == 1


@pytest.mark.parametrize('method', ['FULL_PF', 'TRUNCATED_PF', 'PR_DF'])
def test_staged_ready_backlog_preserves_fixed_grid_answers(method):
    search = dict(exploratory_cost=True, finish_small_scaled_points=True,
                  q3_execute_during_input_wait=True,
                  scaled_shots=dict(M=[0,1], grid=dict(min_k=-1,max_k=1,divisor=1),compare_paper=False))
    early = [dict(method=method, M=0, configuration_id=f'early-{i}', name=f'early-{i}',
                  ready=True, key={}, needs=[], prices=[F(1), F(1)], terminal_shot_minimum=11)
             for i in range(4)]
    early[-1]['terminal_shot_minimum'] = 6
    late = [dict(early[0], M=1, configuration_id=f'late-{i}', name=f'late-{i}', prices=[F(2)]*4)
            for i in range(130)]
    saved_cid = early[0]['configuration_id']
    saved_point = next(iter(S.allocation_menu(0,S.settings(search['scaled_shots']))))
    saved = (saved_cid, saved_point)

    def run(staged):
        seen, evaluated, offered, read, receipt_candidates, demand = [], [], [], [], set(), []
        late_delivery = [late] if staged else []
        def lookup(cid, vectors):
            seen.append(cid)
            return {v for v in vectors if (cid,v) == saved}
        def lookup_batch(needs):
            return {cid: lookup(cid, vectors) for cid,vectors in needs}
        def refresh():
            return (late_delivery.pop() if late_delivery else []), {}
        def read_completed(proposal_for):
            if saved_cid in receipt_candidates and not read and proposal_for(saved) is not None:
                read.append(saved)
                yield saved, dict(status=O.PASS,MSE_lower=TAU/2,MSE_upper=TAU/2,
                                  calls=0,source='SAVED',same_run_adopted_history=True)
        def answer(row):
            point = row['configuration_id'], row['vector']
            assert point != saved
            assert read == [saved]
            evaluated.append(point)
            demand.append(len(seen))
            status = O.FAIL if row['smallest_grid_k'] < 0 else O.PASS
            bound = TAU/2 if status == O.PASS else TAU*2
            return dict(status=status,MSE_lower=bound,MSE_upper=bound,calls=1,source='ARTIFICIAL')
        def standby(choice, rows):
            offered.extend((row['configuration_id'], len(seen), row['origin'].get('defer_until_selected'))
                           for row in rows)
        result = S.run(method, early if staged else early+late, {}, SimpleNamespace(answer=answer),
                       search, TAU, None, allocation_owners=lookup,
                       allocation_owner_batch=lookup_batch if staged else None,
                       small_point_admission=(lambda point, *, wait: True) if staged else None,
                       read_completed=read_completed, refresh_completions=lambda ids, **_:receipt_candidates.update(ids),
                       refresh_ready=refresh, submit_standby=standby)
        methods = {r['M']: min(g['best']['cost'] for g in result['by_configuration']
                              if g['M'] == r['M'] and g['best']) for r in result['by_configuration']}
        return result, evaluated, offered, seen, methods, demand

    reference, first, _, _, old_minima, _ = run(False)
    current, second, offered, seen, new_minima, demand = run(True)
    assert set(second) == set(first)
    assert len(second) == len(first)
    assert current['stop_reason'] == reference['stop_reason']
    assert current['incumbent']['vector'] == reference['incumbent']['vector']
    assert new_minima == old_minima
    assert sorted(r['configuration_id'] for r in current['by_configuration']) == sorted(
        r['configuration_id'] for r in reference['by_configuration'])
    assert seen[:len(early)-1] == [row['configuration_id'] for row in early[:-1]]
    assert offered and offered[0][1] < len(early)+len(late)
    assert demand[0] < len(early)+len(late)-1


def test_staged_registration_rollover_does_not_register_remaining_tiers(monkeypatch):
    method = 'PR_DF'
    policy = dict(M=[0,1], grid=dict(min_k=-1,max_k=0,divisor=1),compare_paper=False)
    mode = dict(exploratory_cost=True,finish_small_scaled_points=True,
                q3_execute_during_input_wait=True,scaled_shots=policy)
    candidates = [dict(method=method, M=i//130, configuration_id=str(i),name=str(i),ready=True,
                       key={},needs=[],prices=[F(1)]*(2*(1+i//130)),terminal_shot_minimum=11) for i in range(260)]
    cohorts = []
    clock = iter(range(100000))
    monkeypatch.setattr(S,'monotonic',lambda: next(clock))

    def owners(needs):
        cohorts.append(len(needs))
        return {cid: set() for cid,_ in needs}

    common = dict(allocation_owners=lambda *_: pytest.fail('expected a batched owner read'),
                  allocation_owner_batch=owners,small_point_admission=lambda point, *, wait: True,
                  submit_standby=lambda *_: None)
    stopped = S.run(method,candidates,{},None,mode,TAU,None,rollover_requested=lambda: bool(cohorts),
                    defer_rollover_report=lambda:True,**common)
    assert stopped['rollover_report_deferred']
    assert cohorts == [64]
    cohorts.clear()
    passed = dict(status=O.PASS,MSE_lower=TAU/2,MSE_upper=TAU/2,calls=1,source='ARTIFICIAL')
    successor = S.run(method,candidates,{},SimpleNamespace(answer=lambda row: passed),mode,TAU,None,**common)
    assert len(successor['by_configuration']) == len(candidates)
    assert len(cohorts) == 6


def test_no_ready_heads_diagnostic_names_why_unresolved_groups_wait():
    search = dict(exploratory_cost=False,
                  scaled_shots=dict(M=[0], grid=dict(min_k=-1, max_k=0, divisor=1), compare_paper=False))
    method = 'FULL_PF'
    candidates = [dict(method=method, configuration_id=f'priced-later-{i}', name=f'p{i}', M=0,
                       ready=True, needs=[], key={}, prices=None) for i in range(3)]
    candidates.append(dict(method=method, configuration_id='needs-signal', name='s', M=0,
                           ready=False, needs=['SIGNAL'], key={}, prices=None))
    events = []

    def unexpected_answer(*_):
        pytest.fail('An unpriced fixed-price candidate must not be dispatched')

    def run(observe=None):
        return S.run(method, deepcopy(candidates), {}, SimpleNamespace(answer=unexpected_answer),
                     search, TAU, None, await_ready=lambda: False, on_frontier_diagnostic=observe)

    expected = run()
    assert run(events.append) == expected  # display only
    idle = next(row for row in events if row['reason'] == 'NO_READY_HEADS')
    assert idle['unresolved_why'] == {'prices_unknown': 3, 'candidate_not_ready': 1}
    assert idle['input_waiting_groups'] == {'register:known_prices_or_exploratory': 3,
                                             'register:candidate_not_ready': 1}
    assert idle['in_progress_blocker_groups'] == {}
    assert len(idle['input_wait_examples']) == 4
    sample = next(item for item in idle['unresolved'] if item['configuration'] == 'needs-signal')
    assert sample['needs'] == ('SIGNAL',) and sample['open_points']
