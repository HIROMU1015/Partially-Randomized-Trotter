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
