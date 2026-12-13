"""Synthetic H-chain publication, independent of any production inputs."""
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
import json
from threading import Event, get_ident
from types import SimpleNamespace

import pytest

import run_rpe_hchain_round as driver
from trottertracks import rpe_hchain_prices as prices


def test_price_observations_survive_retry_external_writer_and_restart(tmp_path, monkeypatch):
    directory = tmp_path/'prices'
    directory.mkdir()
    a, b = [dict(id=cid, m=0) for cid in ('a', 'b')]
    plan = dict(scope=dict(M=0), designs=[dict(mode='DIRECT', anchors=[a, b], holdout=None)],
                cases=[dict(id=c['id'], rounds=[c]) for c in (a, b)])
    calls = []
    def counts(plan, cell, path, index):
        calls.append(path.name)
        if len(calls) == 1:
            raise OSError('temporary')
        return json.loads(path.read_text())
    provider = SimpleNamespace(path_count=lambda *_: 3, receipt_counts=counts)
    def start():
        return driver.SavedPriceOrdering(provider, plan, tmp_path)
    ranking = start()
    estimates = ranking.approximation.estimates
    (directory/'a-0.json').write_text('{"X":1,"Y":3}')
    ranking.notify(['prices/a-0.json', 'prices/a-0.events.json.xz'])
    assert ranking.refresh() and not estimates
    assert not ranking.refresh() and ranking.partial_prices['a'] == Fraction(4, 3)
    held = estimates['a']
    (directory/'b-0.json').write_text('{"X":4,"Y":6}')
    (directory/'a-1.json').write_text('{"X":-1,"Y":2}')
    assert not ranking.refresh() and estimates['a'] is held
    assert estimates['b']['estimated_total_RZ'] == 10
    assert calls.count('a-0.json') == 2
    (directory/'a-0.json').unlink()
    assert not ranking.refresh() and 'a' not in estimates and 'a' not in ranking.partial_prices
    resumed = start()
    assert not resumed.refresh() and resumed.approximation.estimates == estimates
    assert resumed.partial_prices == ranking.partial_prices
    monkeypatch.setattr(driver.time, 'time_ns', lambda: 2**63)
    ranking.refresh()
    monkeypatch.setattr(driver.os, 'scandir', lambda *_: pytest.fail('unchanged directory'))
    assert not ranking.refresh()


def test_reading_designs_keeps_collecting_and_discards_superseded_work(tmp_path):
    owner = get_ident()
    reading, received = Event(), Event()
    adopted = []
    def fit(subset, run, **kw):
        assert get_ident() != owner
        reading.set()
        assert received.wait(3)
        return {'stale': {}}, {}
    def collect():
        assert get_ident() == owner
        if not reading.is_set() or received.is_set():
            return False
        adopted.append('accepted')
        received.set()
        return {'accepted'}
    with ThreadPoolExecutor(1) as pool:
        intake = driver.PriceIntake(tmp_path, pool, collect, lambda: False, interval=.01)
        with pytest.raises(driver.PriceInputsChanged):
            intake.fit(SimpleNamespace(price_models=fit), dict(designs=list(range(35))),
                       tmp_path, require_holdout=True)
        assert intake.retry and adopted == ['accepted']
        groups = []
        def current(subset, run, **kw):
            groups.append(subset['designs'])
            return dict.fromkeys(groups[-1], 'current'), {}
        intake = driver.PriceIntake(tmp_path, pool, collect, lambda: False)
        results, _ = intake.fit(SimpleNamespace(price_models=current), dict(designs=list(range(35))),
                                tmp_path, require_holdout=True)
        assert [len(g) for g in groups] == [16, 16, 3] and list(results) == list(range(35))
        (tmp_path/'prices').mkdir()
        with pytest.raises(driver.PriceInputsChanged):
            intake.check(publish=True)


def test_partial_publication_preserves_order_and_late_kappa_delivery(tmp_path, monkeypatch):
    method = 'PR_DF'
    ids = ['a', 'b', 'c']
    plan = dict(exploratory_price_cases=ids, designs=[], cases=[dict(id=i, method=method, rounds=[]) for i in ids])
    provider = SimpleNamespace(select_cases=lambda p, cases: dict(p, cases=cases),
        ready_batch=lambda p, r, m, done, **kw: dict(p, cases=[c for c in p['cases'] if c['id'] not in done]),
        price_models=lambda *a, **kw: ({}, {}))
    spec = dict(methods=[method], max_new_q3_per_method={method:'UNLIMITED'},
                hchain=dict(common_price_registration=True))
    expected = {i:dict(M=0, signal_source=i) for i in ids}
    rows = {i:dict(expected[i], ready=True, configuration_id=i, prices=None) for i in ids}
    routes = {method:[dict(configuration_ids=ids)]}
    updates = driver.KappaPriceUpdates()
    updates.preferred.add('b')
    published = []
    def prepare(p, run, plan, case, models, **kw):
        if published == ['b'] and not (run/'prices').exists():
            (run/'prices').mkdir()
        models.check_inputs(publish=True)
        published.append(case['id'])
        return [dict(unit_price_RZ=1)]*2, {}, {}
    monkeypatch.setattr(driver, 'install_signal_ready', lambda *a, **kw:set())
    monkeypatch.setattr(driver, 'prepared_case', prepare)
    monkeypatch.setattr(driver, 'same_priced_circuits', lambda *a:True)
    monkeypatch.setattr(driver, 'request_inputs', lambda *a:None)
    with ThreadPoolExecutor(1) as pool:
        for stale in (True, False):
            intake = driver.PriceIntake(tmp_path, pool, lambda:False, lambda:False)
            assert driver.install_ready(provider, plan, tmp_path, rows, routes, expected, spec, final=False,
                                        intake=intake, kappa_updates=updates) == {method}
            assert intake.retry is stale
            assert published == (['b'] if stale else ['b','a','c'])
    assert [updates.incoming.get_nowait()[0] for _ in ids] == published
    assert updates.incoming.empty() and all(row['prices'] == [1,1] for row in rows.values())


def test_negative_evidence_is_specific_to_design_proof_candidate_and_policy(tmp_path, monkeypatch):
    cell = dict(id='r', m=0, q=3, R_outer=2, actual_step='1')
    case = dict(id='a', rounds=[cell], kappa='k')
    plan = dict(adaptive_kappa={'relative': 5})
    provider = SimpleNamespace(group_key=lambda _: 'g')
    estimate = dict(features=['one'], coefficients={'one': -1}, domain=dict(route=dict(actual_step='1')))
    models = prices.PriceModels({('g','X'):dict(estimate=estimate, direct={})}, {})
    models.designs = {'g': {'mode':'AFFINE_QR'}}
    calls, held = [], {}
    monkeypatch.setattr(prices.linear, 'predict', lambda *a: calls.append(1) or -1)
    def check():
        with pytest.raises(ValueError, match='Nonpositive'):
            prices.price_axes(provider, tmp_path, case, models, plan=plan, nonpositive=held)
    check()
    check()
    assert len(calls) == 1
    models.designs['g']['revision'] = 2
    check()
    estimate['calibration'] = [{'source':'new'}]
    check()
    case['id'] = 'b'
    check()
    plan['adaptive_kappa']['relative'] = None
    check()
    models.r_bounds['g'] = (1, 3)
    check()
    assert len(calls) == 6
    held.clear()
    def unavailable(*a):
        raise OSError('temporary')
    monkeypatch.setattr(prices, '_saved_direct_price', unavailable)
    with pytest.raises(OSError):
        prices.price_axes(provider, tmp_path, case, models, plan=plan, nonpositive=held)
    assert not held


def test_unrelated_prices_preserve_active_calibration_and_overlap_invalidates_it(tmp_path):
    names = iter(['other', 'calibration'])
    directory = tmp_path/'prices'
    directory.mkdir()
    def collect():
        name = next(names)
        (directory/f'{name}-0.json').touch()
        return driver.published_cells([f'prices/{name}-0.json'])
    plan = dict(cases=[dict(rounds=[dict(id='target')])],
                designs=[dict(anchors=[dict(id='calibration')], adaptive_holdouts=[dict(id='check')])])
    def progress(provider, plan, run, cache, wait_for_calibration):
        cache['calibration'] = 'verified'
        return plan
    with ThreadPoolExecutor(1) as pool:
        intake = driver.PriceIntake(tmp_path, pool, collect, lambda:False)
        cache = {}
        intake.next_check = 0.
        assert intake.active_designs(progress, None, plan, cache) == plan['designs']
        assert intake.arrivals and not intake.retry and cache == {'calibration':'verified'}
        intake.next_check = 0.
        with pytest.raises(driver.PriceInputsChanged):
            intake.check()


def test_unrelated_arrivals_do_not_postpone_hold_recovery():
    recovered = []
    def recover():
        recovered.append('current')
        return False
    intake = SimpleNamespace(arrivals=True, retry=False)
    for _ in range(3):
        assert driver.refresh_after_prices(intake, recover)
    intake.retry = True
    assert driver.refresh_after_prices(intake, recover)
    assert recovered == ['current']*3


def test_busy_price_directory_allows_verified_progress(tmp_path, monkeypatch):
    directory = tmp_path/'prices'
    directory.mkdir()
    cell = dict(id='a', m=0)
    plan = dict(scope=dict(M=0), designs=[dict(mode='DIRECT', anchors=[cell], holdout=None)],
                cases=[dict(id='a', rounds=[cell])])
    provider = SimpleNamespace(path_count=lambda *_:1, receipt_counts=lambda *_:dict(X=1,Y=2))
    ranking = driver.SavedPriceOrdering(provider, plan, tmp_path)
    path = directory/'a-0.json'
    path.touch()
    ranking.notify(['prices/a-0.json'])
    stamps = iter([(1,), (2,), (3,), (4,), (5,), (5,)])
    monkeypatch.setattr(driver, 'directory_stamp', lambda _:next(stamps))
    assert ranking.refresh() and ranking.partial_prices == {'a':Fraction(3)}
    path.unlink()
    assert ranking.refresh() and ranking.partial_prices == {'a':Fraction(3)}
    assert not ranking.refresh() and not ranking.partial_prices


def test_external_signal_wakes_watch_after_shared_filesystem_tick(tmp_path, monkeypatch):
    directory = tmp_path/'signals'
    directory.mkdir()
    now = [100]
    monkeypatch.setattr(driver.time, 'time_ns', lambda:now[0])
    monkeypatch.setattr(driver, 'directory_stamp', lambda path: (1,2,100,100) if path == directory else ())
    method = 'PR_DF'
    cases = [dict(id='one', method=method, rounds=[dict(id='x')])]
    rows = {'one':dict(ready=False, M=0)}
    spec = dict(methods=[method], max_new_q3_per_method={method:'UNLIMITED'})
    readiness = driver.ScopedSignalReadiness(None)
    monkeypatch.setattr(driver, 'prepared_signals', lambda *a, **kw:
                        (dict(configuration_id='one', signal_packet='fixture'), {}))
    def install():
        return driver.install_signal_ready(None, dict(cases=cases), tmp_path, rows, {method:[]}, {}, spec,
                                           (), final=False, readiness=readiness, signal_published={})
    known = driver.published_inputs(tmp_path)
    assert not install()
    (directory/'x.json').touch()
    now[0] += 30_000_000_000
    assert known != driver.published_inputs(tmp_path)
    assert install() == {method} and rows['one']['ready']
    assert not install()


def test_unreported_dependency_during_unrelated_collection(tmp_path, monkeypatch):
    method = 'PR_DF'
    case = dict(id='one', method=method, rounds=[dict(id='a')])
    plan = dict(exploratory_price_cases=['one'], designs=[], cases=[case])
    expected = {'one':dict(M=0, signal_source='fixed')}
    rows = {'one':dict(expected['one'], ready=True, configuration_id='one', prices=None)}
    spec = dict(methods=[method], max_new_q3_per_method={method:'UNLIMITED'})
    routes = {method:[dict(configuration_ids=['one'])]}
    directory = tmp_path/'prices'
    directory.mkdir()
    reading, collected = Event(), Event()
    def fit(*args, **kw):
        price = 2 if (directory/'a-0.json').exists() else 1
        reading.set()
        assert collected.wait(3)
        return {'model':dict(estimate=None, price=price)}, {}
    def collect():
        if reading.is_set() and not collected.is_set():
            (directory/'b-0.json').touch()
            (directory/'a-0.json').touch()  # Second writer, no notification.
            collected.set()
            return {'b'}
    def prepare(p, run, sub, candidate, models, **kw):
        return [dict(unit_price_RZ=models['model']['price'])]*2, {}, {}
    provider = SimpleNamespace(select_cases=lambda p, cases:dict(p, cases=cases),
                               ready_batch=lambda p, *args, **kw:p, price_models=fit)
    monkeypatch.setattr(driver, 'prepared_case', prepare)
    monkeypatch.setattr(driver, 'same_priced_circuits', lambda *a:True)
    monkeypatch.setattr(driver, 'request_inputs', lambda *a:None)
    updates = driver.KappaPriceUpdates()
    with ThreadPoolExecutor(1) as pool:
        for first in (True, False):
            intake = driver.PriceIntake(tmp_path, pool, collect, lambda:False, interval=.01)
            driver.install_ready(provider, plan, tmp_path, rows, routes, expected, spec, final=False,
                                 intake=intake, kappa_updates=updates)
            if first:
                assert rows['one']['prices'] is None and updates.incoming.empty() and intake.retry
    assert rows['one']['prices'] == [2,2]
    assert updates.incoming.get_nowait()[0] == 'one' and updates.incoming.empty()


def test_stale_listing_retries_notification_and_reconciles_external_signal(tmp_path, monkeypatch):
    method = 'PR_DF'
    directory = tmp_path/'signals'
    directory.mkdir()
    cases = [dict(id=i, method=method, rounds=[dict(id=i)]) for i in 'ab']
    rows = {i:dict(ready=False, M=0) for i in 'ab'}
    spec = dict(methods=[method], max_new_q3_per_method={method:'UNLIMITED'})
    readiness = driver.ScopedSignalReadiness(None)
    published = {}
    now = [1000.]
    monkeypatch.setattr(driver.time, 'monotonic', lambda:now[0])
    monkeypatch.setattr(driver, 'publication_stamp', lambda path: (1, False))
    monkeypatch.setattr(driver, 'prepared_signals', lambda p, r, plan, c, **kw:
                        (dict(configuration_id=c['id'], signal_packet='fixture'), {}))
    def install():
        return driver.install_signal_ready(None, dict(cases=cases), tmp_path, rows, {method:[]}, {}, spec,
                                           (), final=False, readiness=readiness, signal_published=published)
    assert not install()
    published['a'] = now[0]
    readiness.notify('a')
    (directory/'a.json').touch()
    with monkeypatch.context() as patch:
        from contextlib import nullcontext
        patch.setattr(driver.os, 'scandir', lambda _:nullcontext([]))
        assert not install() and not rows['a']['ready']
    assert install() == {method} and rows['a']['ready']
    (directory/'b.json').touch()
    assert not install()
    now[0] += 301
    assert install() == {method} and rows['b']['ready']
