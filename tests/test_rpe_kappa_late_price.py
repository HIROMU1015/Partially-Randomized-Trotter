"""Artificial controller/selector replay. No scientific worker or provider calls."""
from copy import deepcopy
from fractions import Fraction
from itertools import product
import json
from pathlib import Path
from threading import Event
from types import SimpleNamespace

import pytest

from test_rpe_adaptive_common_driver import fixture, driver
from test_rpe_optimizer_concurrent import fixture as optimizer_fixture
from trottertracks import rpe_hchain_decision_replay as replay
from trottertracks import rpe_method_optimizer as opt
from trottertracks import rpe_optimizer_concurrent as concurrent
from trottertracks import rpe_scaled_shots as scaled
from trottertracks.rpe_hchain_adaptive_scope import AdaptiveCases, kappa_frontier

ROOT = Path(__file__).resolve().parents[1]
PR = 'PR_DF'
TAU = Fraction(scaled.EPSILON)**2
# The two earlier controller pins predate the optional relative rule.
RULES = [None, 5] if hasattr(replay, 'replay_kappa_settings') else [None]


@pytest.fixture
def scenario(tmp_path, monkeypatch):
    plan, worker = fixture('H4')
    cases = plan['cases']
    ids = [c['id'] for c in cases]
    problem, context, routes = optimizer_fixture([PR], configurations=3, lookahead=1)
    problem['rpe'] = dict(M=0)
    problem['search'].update(rule=scaled.RULE, max_steps_per_method=None,
        exploratory_cost=True, finish_small_scaled_points=True, work_conserving_search=True,
        scaled_shots=dict(M=[0], grid=dict(min_k=0, max_k=1, divisor=1), compare_paper=False))
    context.update(tau=TAU)
    context['saved'].table.clear()
    executor = concurrent.ConcurrentExecutor(ROOT, tmp_path/'run', routes, {}, problem,
                                              budgets={PR: None}, science_approved=True)
    spec = dict(methods=[PR], hchain=dict(common_price_registration=True),
                max_new_q3_per_method={PR: 'UNLIMITED'})
    provider = SimpleNamespace(select_cases=lambda p, cs: dict(p, cases=cs),
        ready_batch=lambda p, *a, **kw: p, price_models=lambda *a, **kw: ({}, {}))
    monkeypatch.setattr(concurrent.ConcurrentExecutor, "prefetch_standby", lambda *a, **kw: None)
    monkeypatch.setattr(driver, 'install_signal_ready', lambda *a, **kw: set())
    monkeypatch.setattr(driver, 'same_priced_circuits', lambda *a: True)
    monkeypatch.setattr(driver, 'request_inputs', lambda request: None)
    signal_routes = {PR: [dict(configuration_ids=ids)]}
    expected = {i: dict(M=0, signal_source=i) for i in ids}

    def run(status, prices, when, saved=None):
        configs = {c['id']: dict(driver.candidate(plan, c), ready=True, needs=[], signal_source=c['id'])
                   for c in cases}
        updates = driver.KappaPriceUpdates()
        calls, events, logs = [], [], []
        stop = Event()
        monkeypatch.setattr(concurrent.ConcurrentExecutor, '_controller_rollover_part', tmp_path, raising=False)
        monkeypatch.setattr(concurrent.ConcurrentExecutor, '_report_handoff_requested', lambda _: stop.is_set(),
                            raising=False)
        streamed = when == 'streamed'
        source = driver.HChainReadySource(executor, {} if streamed else configs)
        source.kappa_updates = updates
        source.finish_registration()
        def prepare(p, root, sub, case, models, **kw):
            price = prices[ids.index(case['id'])]
            return [dict(unit_price_RZ=price)] * 2, {}, {}
        monkeypatch.setattr(driver, 'prepared_case', prepare)

        def install():
            driver.install_ready(provider, dict(plan, exploratory_price_cases=ids), tmp_path,
                configs, signal_routes, expected, spec, final=False, log=lambda **e: logs.append(e),
                kappa_updates=None if when == 'early' else updates)
            source.publish(configs, signal_routes, expected, set())
            assert not source.has_new(PR)  # price deltas never re-ingest READY history

        if when == 'held':
            def unavailable(*args, **kwargs):
                raise FileNotFoundError('missing price')
            monkeypatch.setattr(driver, 'prepared_case', unavailable)
            driver.install_ready(provider, dict(plan, exploratory_price_cases=ids[:1]), tmp_path,
                                 configs, signal_routes, expected, spec, final=False, kappa_updates=updates)
            assert configs[ids[0]]['preparation_hold']
            monkeypatch.setattr(driver, 'prepared_case', prepare)
        if when == 'early':
            install()
        context['candidates'] = deepcopy(list(configs.values()))
        context['saved'].table = deepcopy(saved or {})
        if streamed:
            context['candidates'] = [driver.candidate(plan, c) for c in cases]
            source.publish(configs, routes, expected, set())
        if when == 'before_pass':
            install()

        def answer(view, row):
            cid = row['configuration_id']
            calls.append((cid, row['vector']))
            is_pass = status[ids.index(cid)] == 'P'
            return dict(status=opt.PASS if is_pass else 'INCONCLUSIVE', MSE_lower=Fraction(0),
                        MSE_upper=TAU if is_pass else 2*TAU, source='ARTIFICIAL', calls=1)

        def observe(method, event):
            events.append(event)
            if when in ('stop_before', 'stop_after') and event.get('price_needed') and len(calls) == len(ids):
                if when == 'stop_after':
                    install()
                stop.set()
            if when in ('late', 'streamed', 'held') and event.get('price_needed') and all(
                    any(i == c for c, _ in calls) for i in ids) and configs[ids[0]]['prices'] is None:
                install()
            if when == 'restored' and event.get('settled_pass') and configs[ids[0]]['prices'] is None:
                install()

        monkeypatch.setattr(concurrent.ConcurrentExecutor, 'answer', answer)
        result = opt.optimize(ROOT, problem, context=context, methods=[PR], executor=executor,
                              ready_source=source, close_executor=False, max_new={PR:'UNLIMITED'},
                              on_preparation_progress=observe)[PR]
        driver.drain_kappa_prices(source, lambda **e: logs.append(e))
        if when in ('before_pass', 'late', 'streamed', 'restored', 'held') and 'U' not in status:
            assert not updates.unapplied
        if when != 'early':
            assert all(c['prices'] is None for c in context['candidates'])
        assert len(set(calls)) == len(calls)
        settled = {e['configuration_id']: e for e in events if 'minimum_status' in e}
        return SimpleNamespace(rows=result['by_configuration'], calls=sorted(calls), settled=settled,
                               configs=configs, logs=logs, result=result)
    try:
        yield plan, worker, run
    finally:
        executor.finish()


def test_controller_late_price_replay_matrix(scenario, tmp_path):
    plan, worker, run = scenario
    adaptive = AdaptiveCases(plan, plan['cases'], worker, tmp_path/'ADAPTIVE_CASES.json', 'fixed')
    for status in product('PU', repeat=3):
        for prices in product((1, 2, 3), repeat=3):
            early = run(status, prices, 'early')
            late = run(status, prices, 'late')
            assert late.calls == early.calls, (status, prices, late.calls, early.calls)
            assert late.settled == early.settled
            for row in late.rows:
                units = list(enumerate(row['prices'])) if row['prices'] else None
                replay.replay_grid(row, units, baseline=True)
            assert [r['minimum_status'] for r in late.rows] == [r['minimum_status'] for r in early.rows]
            assert sum(e.get('checked', 0) for e in late.logs) == 3
            assert sum(e.get('selector_applied', 0) for e in late.logs) == status.count('P')
            live = adaptive.live_outcomes({}, late.settled, late.configs, late.configs, set())
            for percent in RULES:
                rule = dict(relative_percent=percent) if percent else {}
                def decide(rows):
                    return replay.replay_decisions(plan['cases'], {}, rows, **rule)[1][0]
                before, after = decide(early.rows), decide(late.rows)
                assert before == after
                observed, = kappa_frontier(plan['cases'], live, **rule)
                assert observed['next'] == before['next']
                assert bool(observed['next']) == ('U' not in status)


@pytest.mark.parametrize('percent', RULES)
def test_restore_before_and_after_registration(scenario, tmp_path, percent):
    plan, worker, run = scenario
    prices = (3, 1, 2)
    early = run('PPP', prices, 'early')
    first = run('PPP', prices, 'before_pass')
    assert first.calls == early.calls and first.settled == early.settled
    unpriced = run('PPP', prices, 'stop_before')
    interrupted = run('PPP', prices, 'stop_after')
    assert unpriced.result['stop_reason'] == interrupted.result['stop_reason'] == 'USER_REQUESTED_STOP'
    assert all(c['prices'] for c in interrupted.configs.values())
    assert interrupted.calls == unpriced.calls
    assert unpriced.calls == early.calls and not unpriced.settled
    saved = {(cid, tuple(vector)): dict(status=opt.PASS, MSE_lower=Fraction(0), MSE_upper=TAU,
                                       source='SAVED', label=cid, cost=None)
             for cid, vector in unpriced.calls}
    restored = run('PPP', prices, 'restored', saved)
    restarted = run('PPP', prices, 'early', saved)
    assert restored.calls == restarted.calls == []
    assert restored.settled == restarted.settled == early.settled
    path = tmp_path/'ADAPTIVE_CASES.json'
    state = AdaptiveCases(plan, plan['cases'], worker, path, 'fixed')
    if percent:
        state.activate(dict(version=1, relative_percent=percent), 'fixture', [])
    ids = set(restored.settled)
    live = state.live_outcomes({}, restored.settled, restored.configs, ids, set())
    assert state.advance(live, updated_ids=ids)
    resumed = AdaptiveCases(plan, plan['cases'], worker, path, 'fixed')
    assert not resumed.advance(live, updated_ids=ids)
    settings = replay.replay_kappa_settings(json.loads(path.read_text())) if percent else {}
    assert settings.get('relative_percent') == percent
    waves = [[case['id'] for case in wave] for wave in resumed.waves]
    def choices(result):
        return replay.wave_choices(resumed.cases, waves, resumed.aliases, result.rows, **settings)
    assert choices(early) == choices(restored) == choices(restarted)
    for wave in choices(restored):
        assert wave['recorded'] == [str(point['kappa']) for point in wave['proposed']]


def test_unmatched_price_only_holds_its_candidate(scenario, monkeypatch):
    plan, _, run = scenario
    cid = plan['cases'][0]['id']
    monkeypatch.setattr(driver, 'same_priced_circuits', lambda root, key, *args: key != cid)
    late = run('PPP', (1, 2, 3), 'late')
    assert cid not in late.settled and len(late.settled) == 2
    assert late.configs[cid]['prices'] is None and late.configs[cid]['preparation_hold']
    assert sum(e.get('checked', 0) for e in late.logs) == 2
    assert not replay.replay_decisions(plan['cases'], {}, late.rows)[1][0]['next']


def test_first_signal_cohort_and_price_have_separate_deliveries(scenario):
    _, _, run = scenario
    early = run('PPP', (3, 2, 1), 'early')
    streamed = run('PPP', (3, 2, 1), 'streamed')
    assert streamed.settled == early.settled
    assert streamed.calls == early.calls


def test_delta_priorities_keep_other_families_and_drop_new_holds():
    state = object.__new__(AdaptiveCases)
    state.cases_by_family = {'a': [dict(id=i) for i in '123'], 'b': [dict(id=i) for i in '45']}
    state.family_by_id = {c['id']: k for k, cs in state.cases_by_family.items() for c in cs}
    state.aliases = {'3': '2'}
    completed = {i: dict(minimum_status='PROVISIONAL_GRID_MINIMUM', best=dict(cost=1)) for i in '14'}
    before = state.work_priorities(completed, set())
    assert set(before) == {'2', '5'}
    for settled, held in [({'2': completed['1']}, set()), ({}, {'2'})]:
        ranks = driver.kappa_candidate_priorities(state, completed, settled, held, {}, before, {'2'})
        assert ranks == state.work_priorities(dict(completed, **settled), held) == {'5': before['5']}
        assert set(before) == {'2', '5'}


def test_resolved_price_hold_reaches_current_wave(scenario):
    _, _, run = scenario
    prices = (Fraction(1,3), Fraction(2,3), Fraction(7,5))
    early = run('PPP', prices, 'early')
    late = run('PPP', prices, 'held')
    assert late.calls == early.calls and late.settled == early.settled
    assert sum(e.get('selector_applied', 0) for e in late.logs) == 3
