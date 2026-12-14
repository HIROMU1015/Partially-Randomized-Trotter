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
        assert not jobs and rows['target','X']['point'] == 100+10*q
        assert _interval(rows['target','X']) is None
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
    loop = SimpleNamespace(planner=planner, answers=Answers(), fixed=dict(cases=[case]), state=state,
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
