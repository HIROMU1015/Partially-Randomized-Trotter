"""Synthetic policy and shadow plumbing. No external data or circuit builds."""
from collections import Counter
from fractions import Fraction
import hashlib
from types import SimpleNamespace

from trottertracks import rpe_h4_q_extrapolation as price
from trottertracks.rpe_kappa_price_screen import _interval
from trottertracks.rpe_minimal_planner import Planner
from trottertracks.rpe_minimal_store import read, replace


def fixture(tmp_path):
    c = dict(id='target', system='H4', method='PR', K=2, formula='2nd', prefix=4,
             actual_step=dict(numerator=1, denominator=8), R_outer=17, q=8, T=1., m=0)
    layer = dict(id='mock', status='VALIDATED', formula='2nd', LD=[4], steps=['1/8'],
                 R=[17,20], q=[8,16], delta='1/10')
    data = dict(validation_version='mock-v1', model=price.MODEL, fixed_plan_sha256='mock-plan', layers=[layer])
    artifact = tmp_path/'synthetic.json'
    replace(artifact, data)
    run = dict(molecule='H4', fixed_plan_sha256='mock-plan', max_assignments=1,
               price_rule=dict(name=price.RULE, artifact=str(artifact), validation_version='mock-v1',
                               sha256=hashlib.sha256(artifact.read_bytes()).hexdigest()))
    return c, data, run


def test_domain_and_schedule(tmp_path):
    c, data, run = fixture(tmp_path)
    assert price.load_rule({}) is None
    assert price.load_rule(run) == data
    for cell in [c, dict(c, q=16, R_outer=20)]:
        records, jobs = price.quote(data, 'mock', cell, lambda *_:None, 8)
        assert not records
        assert Counter(x['q'] for _,x,_ in jobs) == {1:8, 2:8, 4:24}
        assert all(stage=='compile' and x['R_outer']==cell['R_outer'] and
                   x['actual_step']==cell['actual_step'] and x['id']!=cell['id'] for stage,x,_ in jobs)
    outside = [dict(c, **v) for v in (dict(q=7), dict(q=17), dict(R_outer=16), dict(R_outer=21),
               dict(prefix=3), dict(formula='4th'), dict(actual_step='9007199254740993/72057594037927936'),
               dict(K=3), dict(system='H6'))]
    for cell in outside:
        _, jobs = price.quote(data, 'mock', cell, lambda *_:None, 8)
        assert jobs == [('compile', cell, i) for i in range(8)]
    data['layers'][0]['q_values'] = [8, 16]
    assert price.applicable(data, dict(c, q=12)) is None
    data['layers'][0]['delta'] = None
    assert price.applicable(data, c) is None


def test_interval_and_status_do_not_change_selection(tmp_path):
    c, data, run = fixture(tmp_path)
    samples = {(p['id'],i):dict(X=100+10*p['q'],Y=200+10*p['q'])
               for p,n in price.probes(c) for i in range(n)}
    incoming = lambda pid,i:samples.get((pid,i))
    records, jobs = price.quote(data, run['price_rule']['sha256'], c, incoming, 8)
    assert not jobs
    assert _interval(records['target','X']) == (Fraction(162), Fraction(198))
    assert _interval(records['target','Y']) == (Fraction(252), Fraction(308))
    assert records['target','Y']['basis']['validated_q'] == 16
    key = next(reversed(samples))
    value = samples.pop(key)
    records, jobs = price.quote(data, 'mock', c, incoming, 8)
    assert not records and len(jobs)==1 and (jobs[0][1]['id'], jobs[0][2])==key
    samples[key] = value
    outputs = {}
    for (pid,i), values in samples.items():
        name = f'prices/{pid}-{i}.json'
        outputs[name] = dict(price={'artifacts/'+name:{a:dict(rz=v) for a,v in values.items()}})
    replace(tmp_path/'RUN.json',run)
    replace(tmp_path/'OPS.json',dict(nodes={}, default=dict(cpu=1,memory=1,seconds=1)))
    p = Planner(tmp_path)
    p.answers.pending['job'] = dict(key='job',kind='PREPARATION:compile',seconds=90,cpu=2,dependencies=[],
        priority=[1], request=dict(preparation=dict(outputs=['prices/target-0.json'])))
    def select(planner):
        pass
    row = dict(allocations=[dict(status=price.PASS,N_X=[1],N_Y=[1])])
    select.loop = SimpleNamespace(planner=p,answers=p.answers, plan=dict(scope=dict(price_paths=8)),
        state=dict(prices={},direct=[]),cases={'a':dict(method='PR_DF',rounds=[c])},
        search=SimpleNamespace(allocations={'a':row}),outputs=outputs,paid=set(samples),rows={})
    p.selector = select
    shadow = p.tick()['price_rule_shadow']
    assert (shadow['avoided_compile'],shadow['estimated_cpu_hours']) == (1, .05)
    assert (shadow['complete_current'],shadow['complete_shadow']) == (0,1)
    assert shadow['PR_DF']['0']['shadow']=='a'
    assert read(tmp_path/'status.json')['price_rule_shadow']==shadow
    assert list(p.answers.pending)==['job'] and not p.assigned and not p.events.exists()
    select.loop.state['direct'] = [dict(physical_id='target',axis='X',stage='P4')]
    p.answers.dirty.add(('PR_DF','a'))
    assert p.tick()['price_rule_shadow']['avoided_compile']==0
    for field in ('sha256','validation_version'):
        broken = dict(run,price_rule=dict(run['price_rule'],**{field:'other'}))
        replace(tmp_path/'RUN.json',broken)
        assert Planner(tmp_path).tick()['price_rule_shadow']['disabled']
    replace(tmp_path/'RUN.json',dict(run,price_rule=None))
    assert 'price_rule_shadow' not in Planner(tmp_path).tick()


def test_nonbinary_step_and_isolated_shadow_failure(tmp_path):
    c, data, run = fixture(tmp_path)
    c = dict(c, actual_step='1/10')
    data['layers'][0]['steps'] = ['1/10']
    assert price.applicable(data, c)
    assert [p['T'] for p, _ in price.probes(c)] == [0.1, 0.2, 0.4]
    assert price.applicable(data, dict(c, actual_step=Fraction(0.1))) is None
    row = dict(allocations=[])
    loop = SimpleNamespace(
        state=dict(prices={'broken': {}}, direct=[]), answers=SimpleNamespace(pending={}),
        plan=dict(scope=dict(price_paths=8)), paid=set(), rows={},
        search=SimpleNamespace(allocations={'bad':row, 'broken':row, 'good':row}),
        cases={'bad':dict(method='PR_DF', rounds=[dict(c, id='bad', actual_step=0.1)]),
               'good':dict(method='PR_DF', rounds=[c])})
    shadow = price.compare(loop, data, run['price_rule'], lambda job: job)
    assert shadow['skipped_cases'] == 2
    assert shadow['skipped_reasons'] == {'ValueError': 1, 'KeyError': 1}
    assert shadow['additional_calibration_paths'] == 40


def test_production_direct_wait_point_and_table(tmp_path):
    import pytest
    c, data, run = fixture(tmp_path)
    samples = {(p['id'],i):dict(X=100+10*p['q'], Y=200+10*p['q'])
               for p,n in price.probes(c) for i in range(n)}

    def lookup(cell):
        return price.quote(data, 'mock', cell, lambda p,i:samples.get((p,i)), 8, production=True)

    last = next(reversed(samples))
    v = samples.pop(last)
    records, jobs = lookup(c)
    assert not records and len(jobs) == 1 and jobs[0][1]['q'] == 4 and jobs[0][2] == 23
    samples[last] = v
    for q in (3, 65, 1366):
        rows, jobs = lookup(dict(c, q=q))
        point = 100 + 10*q
        assert not jobs and Fraction(rows['target','X']['point']) == point
        assert _interval(rows['target','X']) == (point*Fraction(9,10), point*Fraction(11,10))
        assert rows['target','X']['basis']['outside_validation']
    assert 'outside_validation' not in lookup(c)[0]['target','X']['basis']
    assert _interval(lookup(c)[0]['target','X']) == (162,198)
    data['layers'][0]['delta'] = '1/20'
    data['validation_version'] = 'mock-v2'
    spec = run['price_rule']
    from pathlib import Path
    artifact = Path(spec['artifact'])
    replace(artifact, data)
    spec.update(validation_version='mock-v2', sha256=hashlib.sha256(artifact.read_bytes()).hexdigest())
    data = price.load_rule(run)
    assert _interval(lookup(c)[0]['target','X']) == (171,189)
    for p,n in price.probes(c):
        for i in range(n):
            samples[p['id'],i]['X'] = 8-p['q']
    with pytest.raises(price.NonpositivePrice):
        lookup(c)
    samples.update({('target',i):dict(X=321,Y=654) for i in range(8)})
    direct, jobs = lookup(c)
    assert not jobs and direct['target','X']['point'] == 321 and direct['target','Y']['stage'] == 'P4'


def test_calibration_scope_and_restoration(tmp_path):
    import pytest
    from trottertracks import rpe_hchain_adaptive_price as adaptive, rpe_hchain_schedule as schedule
    from run_rpe_hchain_preparation import leaves
    from run_rpe_hchain_round import preparation_packet
    c, _, _ = fixture(tmp_path)
    c['R_outer'] = 1
    case = dict(method='PR_DF', rounds=[c])
    worker = SimpleNamespace(calibration_design=schedule.physical_id)
    restored, = adaptive.samer_designs([case], c['id'], worker)
    assert adaptive.samer_designs([case], 'foreign', worker) == []
    plan = dict(scope=dict(price_paths=8), samer_calibration=c['id'])
    for probe, n in price.probes(c):
        assert probe in restored['anchors']
        packet, stage, targets, *_ = preparation_packet(plan, [('compile', probe, n-1)])
        assert list(leaves(packet, stage, targets))[0][1] == n-1
        with pytest.raises(ValueError):
            list(leaves(packet, stage, [[probe['id'], n]]))
        if n == 24:
            packet.pop('samer_calibration')
            with pytest.raises(ValueError):
                list(leaves(packet, stage, targets))


def test_samer_wave_uses_admitted_paths_and_does_not_publish(tmp_path):
    from trottertracks.rpe_minimal_samer import SameR
    from trottertracks.rpe_minimal_planner import Answers
    c, data, run = fixture(tmp_path)
    run.update(samer_price=run.pop('price_rule'), kappa_price_screen=dict(layers=[['H4','2nd',4,2]]))
    planner = SimpleNamespace(run=run, assigned={})
    case = dict(method='PR_DF', id='case', rounds=[c])
    state = dict(prices={'case':'old', 'pf':'preserved'}, direct=[])
    loop = SimpleNamespace(planner=planner, answers=Answers(), search=SimpleNamespace(series={}),
        fixed=dict(cases=[case]), state=state,
        rows={}, cases={'case':case,'pf':dict(method='FULL_PF')}, plan=dict(scope=dict(price_paths=8)),
        paid=set(), seen=set(), outputs={}, rebuild=False)
    market = SameR(loop)
    market.update([])
    assert market.status['waiting'] == 1 and state['prices'] == {'pf':'preserved'}
    assert run['kappa_price_screen']['model_layers'] == run['kappa_price_screen']['layers']
    for probe, n in price.probes(c):
        for i in range(n):
            pair = probe['id'], i
            loop.paid.add(pair)
            market.samples[pair] = dict(X=8-probe['q'], Y=33)
    market.update([])
    assert market.status['nonpositive_cells'] == 1
    assert loop.rows['case']['preparation_hold'] == 'nonpositive' and not market.needed
    for pair in loop.paid:
        market.samples[pair]['X'] = 42
    market.update([])
    assert _interval(market.current['target','X']) == (Fraction(189,5), Fraction(231,5))
    assert loop.answers.dirty == {('PR_DF','case')}
    state['direct'] = [dict(physical_id='target', axis=a, stage='P4', point='45', basis=dict(paths=8))
                       for a in 'XY']
    market.update([])
    assert all(x['unit_price_RZ']==45 for x in state['prices']['case']['methods']['PR-DF']['axes'])
    assert state['prices']['pf'] == 'preserved' and not loop.answers.pending


def test_samer_family_order_across_windows(tmp_path, monkeypatch):
    from trottertracks import rpe_minimal_samer as sm
    from trottertracks.rpe_minimal_planner import Answers
    from trottertracks.rpe_minimal_worker import ordering
    c, _, run = fixture(tmp_path)
    run.update(samer_price=dict(run.pop('price_rule'), adapter={'test': True}),
               kappa_price_screen=dict(layers=[]))
    planner = SimpleNamespace(run=run, assigned={}, ops={})
    answers = Answers()
    cases, series, prices = {}, {}, {}
    # z wins the family but already has a direct price. The representative
    # of shared is a, whose own historical price is unavailable.
    for cid, family, cells, unit in [
            ('a', 3, [('shared', 1000)], None),
            ('tail', 3, [('tail', 6)], None),
            ('b', 2, [('b', 7)], 2),
            ('c', 1, [('c', 8), ('d', 9)], 3),
            ('y', 1, [('shared', 1000)], 6),
            ('z', 1, [('ready', 10)], '1/3'),
            ('late', 4, [('late', 5)], '1/4')]:
        cases[cid] = dict(id=cid, method='PR_DF', formula='2nd', prefix=4, K=2, width_over_h=family,
                          rounds=[dict(c, id=pid, R_outer=r) for pid, r in cells])
        prices[cid] = {'methods': {'PR-DF': {'axes': [
            dict(m=m, axis=a, unit_price_RZ=unit, kind='CONDITIONAL_COMPILED_PRICE_MODEL')
            for m in range(len(cells)) for a in 'XY']}}}
        row = dict(outcome_status=sm.PASS, N_X=[1]*len(cells), N_Y=[1]*len(cells))
        if cid == 'late':
            row['ended'] = 1
        series['PR_DF', cid] = {cid: row}
    state = dict(prices=prices, direct=[dict(physical_id='ready', axis=a, stage='P4',
                 basis=dict(paths=1), point=45) for a in 'XY'])
    def submit(req):
        key = req['key']
        answers.pending[key] = dict(key=key, seconds=7)
        return key
    def batch(executor, packet, jobs, settings, budgets):
        ((_, probe, i),) = jobs
        return dict(request=dict(key=(probe['id'], i)))
    monkeypatch.setattr(sm.rnd, 'batch_definition', batch)
    loop = SimpleNamespace(planner=planner, answers=answers, search=SimpleNamespace(series=series),
        fixed=dict(cases=list(cases.values())), cases=cases, state=state, rows={}, paid=set(), seen=set(),
        outputs={}, rebuild=False, plan=dict(scope=dict(price_paths=8)), settings={}, budgets={},
        artifact_cache=None, submit_preparation=submit)
    market = sm.SameR(loop)
    market.update([])
    assert market.costs == {'z': Fraction(2,3), 'y': 12, 'c': 12, 'b': 4}
    assert list(prices) == ['z'] and market.status['preparation_hold'] == {}
    assert all(r['point']==45 for r in market.current.values())
    expected = [pair for _, pair in sorted(x for group in market.backlog.values() for x in group)]
    assert len(set(expected)) == len(expected) == 240
    assert [market.needed[p][1] for p in expected] == (
        ['shared']*40 + ['b']*40 + ['late']*8 + ['tail']*8 +
        ['late']*8 + ['tail']*8 + ['late']*24 + ['tail']*24 +
        ['c']*8 + ['d']*8 + ['c']*8 + ['d']*8 + ['c']*24 + ['d']*24)
    assert all(market.needed[p][0]['id']=='a' for p in expected[:40])
    for start in (0, 60, 120, 180):
        market.fill(lambda _: dict(cpu=1, seconds=1, memory=1), 59, {'node':dict(cpu=1, memory=4)}, {})
        batch = sorted((t for k,t in answers.pending.items() if k not in planner.assigned), key=ordering)
        assert [t['key'] for t in batch] == expected[start:start+60]
        for t in batch:
            planner.assigned[t['key']] = 'node', t
        if not start:
            assert batch[0]['seconds'] == 15 + 1005*.05
    assert not any(market.backlog.values())


def test_production_width_uses_formula_r_and_ld_only():
    from pathlib import Path
    data = read(Path(__file__).parents[1]/'scripts/rpe_minimal_h4_samer_layers_20261216_1.json')
    for layer in data['layers']:
        cell = dict(system='H4', method='PR', K=2, formula=layer['formula'],
                    prefix=max(layer['LD']), R_outer=layer['R'][0], q=2048, actual_step=Fraction(3))
        for c in (cell, dict(cell,q=8), dict(cell,actual_step=1)):
            assert price.applicable(data,c,production=True) == layer
            assert not price.in_validation_range(layer,c)
        assert price.applicable(data,dict(cell,prefix=0),production=True) is None


def test_large_m5_table_boundaries():
    from pathlib import Path
    data = read(Path(__file__).parents[1]/'scripts/rpe_minimal_h4_samer_layers_20261216_1.json')
    assert data['validation_version'] == 'H4-same-R-20261216-1'
    cell = dict(system='H4', method='PR', K=2, formula='4th(m5_best)', prefix=1,
                R_outer=614, q=5, actual_step=Fraction(0.2))
    high = Fraction(3602879701896397, 1811995162574848)
    for c in (cell, dict(cell, prefix=3, R_outer=1387, q=16, actual_step=high)):
        assert price.applicable(data, c, production=True)['delta'] == '1/25'
    for field, values in dict(R_outer=[613,1388],
                              formula=['2nd','4th']).items():
        for x in values:
            assert price.applicable(data, dict(cell, **{field:x}), production=True) is None


def test_samer_retries_offer_and_preserves_input_hold(tmp_path, monkeypatch):
    from trottertracks import rpe_minimal_samer as sm
    from trottertracks.rpe_minimal_planner import Answers
    c, _, run = fixture(tmp_path)
    run.update(samer_price=run.pop('price_rule'), kappa_price_screen=dict(layers=[['H4','2nd',4,2]]))
    issues = {}
    planner = SimpleNamespace(run=run, assigned={}, issues=issues,
        issue=lambda stage,key,exc: issues.update({(stage,key):str(exc)}))
    case = dict(method='PR_DF', id='case', rounds=[c])
    loop = SimpleNamespace(planner=planner, answers=Answers(), search=SimpleNamespace(series={}),
        fixed=dict(cases=[case]), state=dict(prices={'case':'old'}, direct=[]),
        rows={}, cases={'case':case}, plan=dict(scope=dict(price_paths=8)),
        paid=set(), seen=set(), outputs={}, rebuild=False)
    market = sm.SameR(loop)
    market.update([])
    pair = min(x for group in market.backlog.values() for x in group)[1]
    market.backlog.clear()
    market.enqueue(pair)
    calls = []
    def offer(*args):
        calls.append(args)
        if len(calls) == 1:
            raise OSError('try later')
        loop.answers.pending['job'] = {}
        return 'job'
    market.offer = offer
    def fill():
        market.fill(lambda _: dict(cpu=1, seconds=1, memory=1), 1, {'n':dict(cpu=1, memory=4)}, {})
        list(market.fill_gaps(None, {}))
    fill()
    assert len(calls)==1 and [p for group in market.backlog.values() for _,p in group]==[pair] and ('price_offer',pair) in issues
    fill()
    assert len(calls)==2 and market.jobs[pair]=='job' and not issues
    with monkeypatch.context() as mp:
        def fail(*args, **kw):
            raise OSError('busy')
        mp.setattr(sm, 'quote', fail)
        market.update([])
        assert pair in market.needed and 'job' in loop.answers.pending and issues
        assert loop.rows['case']['preparation_hold']=='input' and not market.current
    market.update([])
    assert not issues and market.jobs[pair]=='job'


def test_order_only_exchanges_slots_within_family():
    from trottertracks.rpe_minimal_samer import SameR
    from trottertracks.rpe_hchain_mapper import family_key
    market = SameR.__new__(SameR)
    cases, missing = {}, {}
    market.needed, market.promoted, market.rank_family = {}, {}, {}
    market.first_m = 8
    for rank, (cid, family, kappa) in enumerate([('big',1,4), ('middle',2,2), ('small',1,1)]):
        cell = dict(id=cid, R_outer=1, q=2, prefix=0)
        case = dict(id=cid, formula='4th', prefix=0, width_over_h=family,
                    kappa=kappa, rounds=[cell])
        cases[cid] = case
        pair = cid, 0
        missing[cid] = [pair]
        market.needed[pair] = case, cid, cell, 0
        market.promoted[pair] = rank
        market.rank_family[rank] = family_key(case)
    market.loop = SimpleNamespace(cases=cases)
    market.active = set(cases)
    original = market.needed.copy()
    market.order_family_slots(missing)
    order = sorted((market.priority(c, x, i), cid) for c, cid, x, i in market.needed.values())
    assert [k for _,k in order] == ['small','middle','big']
    assert [p[2] for p,k in order] == [0,1,2] and original == market.needed


def test_passed_grid_promotes_shared_path_on_late_pass_only(tmp_path):
    from trottertracks.rpe_minimal_samer import SameR, PASS
    from trottertracks.rpe_minimal_planner import Answers
    cell, _, run = fixture(tmp_path)
    run.update(samer_price=run.pop('price_rule'), kappa_price_screen=dict(layers=[]))
    cases = {cid:dict(id=cid, method='PR_DF', rounds=[dict(cell, id=name, R_outer=100 if name=='shared' else 101)]*(m+1))
             for cid, name, m in [('owner','shared',8), ('later','shared',12),
                                  ('early','shared',11), ('other','single',10)]}
    rows = {}
    loop = SimpleNamespace(planner=SimpleNamespace(run=run, assigned={}), answers=Answers(),
        search=SimpleNamespace(series={}, allocations=rows), cases=cases,
        fixed=dict(cases=list(cases.values())), state=dict(prices=dict.fromkeys(cases,'old'), direct=[]),
        rows={}, plan=dict(scope=dict(price_paths=8)), paid=set(), seen=set(), outputs={}, rebuild=False)
    market = SameR(loop)
    def ranks():
        market.update([])
        return {p:market.priority(c,x,i) for p,(c,_,x,i) in market.needed.items()}
    rows['owner'] = dict(allocations=[dict(status=PASS, smallest_grid_k=None),
                                      dict(status='INCONCLUSIVE', smallest_grid_k=0)])
    old = ranks()
    assert not market.passed_m
    for cid in ('later', 'other'):
        rows[cid] = dict(allocations=[dict(status=PASS, smallest_grid_k=0)])
    ranked = ranks()
    assert {r[1] for r in ranked.values()} == {10, 12}
    rows['early'] = rows['later']
    now = ranks()
    assert set(now) == set(old)
    for p, (owner, target, _, _) in market.needed.items():
        assert now[p] == [1, 11 if target=='shared' else 10, *old[p]]
        if target == 'shared':
            assert owner['id'] == 'owner'
    assert sorted((pr,p) for group in market.backlog.values() for pr,p in group) == sorted(
        (pr,p) for p,pr in now.items())
    rows.clear()
    assert ranks() == old


def m5_table():
    from pathlib import Path
    return read(Path(__file__).parents[1]/'scripts/rpe_minimal_h4_samer_layers_20261216_2.json')


def test_m5_gap_price_and_transferred_lower(tmp_path):
    from trottertracks.rpe_kappa_price_screen import KappaPriceScreen, _key
    data = m5_table()
    cell = dict(fixture(tmp_path)[0], formula='4th(m5_best)', prefix=1, R_outer=365, m=0)
    for r in (12, 59, 181, 613, 1388, 10**9):
        for ld in (1,5,9):
            assert price.applicable(data, dict(cell, R_outer=r, prefix=ld),
                                    production=True)['delta'] == '3/50'
    rows, jobs = price.quote(data, 'mock', cell,
        lambda p,i: None if p=='target' else dict(X=100, Y=200), 8, production=True)
    key = ('target','X')
    assert not jobs and _interval(rows[key]) == (94,106) and rows[key]['basis']['outside_r']
    case = dict(formula=cell['formula'], prefix=1, K=2, M=0, width_over_h=1)
    screen = KappaPriceScreen.__new__(KappaPriceScreen)
    screen.system, screen.blocked = 'H4', set()
    screen.model_layers = {screen._layer(case)}
    ref = ('smaller','X')
    screen.models = {ref,key}
    screen.outside_r = {key}
    screen._index = {_key(case,cell,'X'): ([92,365], {92:ref,365:key})}
    for small,low in [(100,99),(90,94)]:
        screen.intervals = {ref:(small,110), key:_interval(rows[key])}
        assert screen._lower(case,cell,'X',cell) == low
        assert screen.intervals[key] == (94,106)


def test_m5_in_layer_keeps_width():
    data = m5_table()
    for r, ld, delta in [(11,1,'1/100'),(60,3,'3/50'),(614,3,'1/25')]:
        cell = dict(system='H4', method='PR', K=2, formula='4th(m5_best)',
                    prefix=ld, R_outer=r, q=128, actual_step=Fraction(3))
        assert (price.applicable(data, cell, production=True) or {}).get('delta') == delta


def test_no_gap_width_for_other_formulas():
    for formula in ('2nd','4th'):
        cell = dict(system='H4', method='PR', K=2, formula=formula,
                    prefix=1, R_outer=365, q=128, actual_step=Fraction(3))
        assert price.applicable(m5_table(), cell, production=True) is None


def test_production_ld_is_validation_metadata():
    for formula,r,ld,delta in [('4th(m5_best)',100,5,'3/50'),('4th(m5_best)',900,6,'1/25'),
                               ('2nd',1,1,'1/50')]:
        c = dict(system='H4', method='PR', K=2, formula=formula,
                 prefix=ld, R_outer=r, q=8, actual_step=Fraction(1,2))
        layer = price.applicable(m5_table(), c, production=True)
        assert ld not in layer['LD'] and layer['delta']==delta


def test_pure_rte_keeps_recorded_scope():
    for formula,r,expected in [('4th(m5_best)',100,'3/50'), ('4th(m5_best)',365,None),
                               ('4th(m5_best)',900,None), ('4th',3,None), ('2nd',1,None)]:
        c = dict(system='H4', method='PR', K=2, formula=formula,
                 prefix=0, R_outer=r, q=8, actual_step=Fraction(1,2))
        assert (price.applicable(m5_table(), c, production=True) or {}).get('delta')==expected


def test_h4_formula_width_fills_only_uncovered_pr_cells(tmp_path):
    from pathlib import Path
    from types import SimpleNamespace
    from trottertracks.rpe_minimal_leaders import plan_prices
    data = read(Path(__file__).parents[1]/'scripts/rpe_minimal_h4_samer_layers_20261217_1.json')
    old = m5_table()
    assert old['layers'] == data['layers']
    assert old['fallback']['4th(m5_best)'] == data['fallback']['4th(m5_best)']
    for formula,minimum,validated,pp in [('2nd',1,'1/50',17),('4th',3,'3/100',10)]:
        cell = dict(fixture(tmp_path)[0], formula=formula, prefix=1, R_outer=365, m=0)
        for ld in (1, 5, 9):
            for q in (1, 3, 64, 513, 4096):
                c = dict(cell, q=q, prefix=ld)
                assert price.applicable(data,c) is None
                assert price.applicable(data,dict(c,prefix=0),production=True) is None
                assert price.applicable(data,dict(c,system='H6'),production=True) is None
                assert price.applicable(data,dict(c,R_outer=minimum),production=True)['delta']==validated
                assert Fraction(price.applicable(data,c,production=True)['delta'])==Fraction(pp,100)
        rows,jobs = price.quote(data,'mock',cell,
            lambda p,i: None if p=='target' else dict(X=100,Y=200),8,production=True)
        assert not jobs and _interval(rows['target','X'])==(100-pp,100+pp)
        assert rows['target','X']['basis']['outside_r']
        direct,jobs = price.quote(data,'mock',dict(cell,id='direct'),
            lambda p,i: dict(X=101,Y=42),8,production=True)
        assert not jobs and direct['direct','X']['stage']=='P4'
        market=SimpleNamespace(current={**rows,**direct},
                               spec=dict(validation_version=data['validation_version'],sha256='mock'))
        case=dict(method='PR_DF',rounds=[cell,dict(cell,id='direct')])
        assert plan_prices(case,dict(N_X=[2,1],N_Y=[3,0]),{},market)==({},8*(100+pp)+101)
