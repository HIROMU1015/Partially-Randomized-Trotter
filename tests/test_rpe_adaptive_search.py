"""Artificial optimizer decisions, independent of physical providers."""
from fractions import Fraction as F
from types import SimpleNamespace
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'src'), str(ROOT/'scripts')]

from trottertracks import rpe_method_optimizer as O
from trottertracks import rpe_scaled_shots as S
from trottertracks import rpe_schedule_search as W

TAU = F(S.EPSILON) ** 2


def shot_search(configs, *, known=None):
    calls = []
    policy = dict(M=[0], grid=dict(min_k=0, max_k=1, divisor=4), compare_paper=False,
                  adaptive_bounds=True)
    candidates = [dict(configuration_id=cid, name=cid, method='FULL_PF', M=0, key={},
                       ready=True, needs=[], prices=[F(price)] * 2)
                  for cid, (price, _) in configs.items()]

    def answer(row):
        cid, n = row['configuration_id'], row['N_X'][0]
        calls.append((cid, n))
        feasible = configs[cid][1](n)
        return dict(status=O.PASS if feasible else O.FAIL, MSE_lower=F(0) if feasible else 2 * TAU,
                    MSE_upper=TAU if feasible else 2 * TAU, source='ARTIFICIAL', calls=1)

    result = S.run('FULL_PF', candidates, dict(known or {}), SimpleNamespace(answer=answer),
                   dict(scaled_shots=policy), TAU, None)
    return calls, result


def test_shots_extend_below_feasible_lower_endpoint():
    calls, result = shot_search({'a': (1, lambda n: n >= 7)})
    assert calls == [('a', 11), ('a', 10), ('a', 8), ('a', 7), ('a', 6)]
    assert result['scaled_shots']['all_M_best']['N_X'] == [7]


def test_shots_extend_failed_upper_only_below_other_feasible_cost():
    calls, result = shot_search({'a': (1, lambda n: n >= 16), 'b': (3, lambda n: n >= 11)})
    assert ('a', 16) in calls
    assert result['scaled_shots']['all_M_best']['configuration_id'] == 'a'
    assert result['scaled_shots']['all_M_best']['N_X'] == [16]


def test_shots_stop_expensive_failed_tail_and_hold_without_incumbent():
    calls, result = shot_search({'a': (1, lambda n: False), 'b': (2, lambda n: n >= 11)})
    assert all(n < 22 for cid, n in calls if cid == 'a')
    row = next(g for g in result['by_configuration'] if g['configuration_id'] == 'a')
    assert row['adaptive_shots']['stop']['reason'] == 'METHOD_INCUMBENT_COST'
    calls, result = shot_search({'a': (1, lambda n: False)})
    assert calls == [('a', 11), ('a', 14)]
    assert result['stop_reason'] == 'UNRESOLVED_SCALED_SCOPE'


def test_kappa_expands_only_best_endpoint_then_refines_decimal_grid():
    def point(k, cost):
        return dict(kappa=F(k), status='FEASIBLE', best=F(cost))
    choices, reason = W.adaptive_kappa_points([])
    assert [k for k, _ in choices] == [1, 2, 4]
    points = [point(1, 7), point(2, 6), point(4, 4)]
    assert W.adaptive_kappa_points(points)[0] == [(F(8), 'ADAPTIVE_EXTEND_UP')]
    points.append(point(8, 9))
    assert {k for k, _ in W.adaptive_kappa_points(points)[0]} == {F(3), F(6)}
    for _ in range(20):
        choices, reason = W.adaptive_kappa_points(points)
        if not choices:
            break
        points.extend(point(k, 4 + abs(k - 4)) for k, _ in choices)
    assert reason == 'REFINED_TO_TENTHS'
    assert all(10 * p['kappa'] == int(10 * p['kappa']) for p in points)


def test_adaptive_kappa_reuses_exact_physical_schedule():
    family = W.Family('f', [dict(m=0, c=F(1, 100), q=1, J=1)])
    proposed, _, _ = W.plan_adaptive({'f': family}, [], {})
    assert [p['kappa'] for p in proposed] == [1]
    known = [dict(family='f', kappa=F(1), best=F(10), status='FEASIBLE')]
    proposed, _, _ = W.plan_adaptive({'f': family}, known, {})
    assert [p['kappa'] for p in proposed] == [2, 4]
    assert all(p['alias_kappa'] == 1 for p in proposed)


def test_common_width_grid_and_fixed_provider_seed_and_frontier():
    from trottertracks.rpe_hchain_adaptive_scope import seed_scope, kappa_frontier
    assert W.width_ratios_to_two('0.1') == list(range(1, 21))
    assert W.width_ratios_to_two('0.3')[-1] == F(20, 3)
    for system in ('H4', 'H6', 'H8'):
        original = dict(system=system, h='0.1', M=12, methods=dict(FULL_PF=dict(formulas=['2nd'], width_over_h=[1]),
            PR_DF=dict(prefixes=[0, 1], formulas=['2nd'], width_over_h=[1], kappas=[8], K=4)))
        seed = seed_scope(original)
        assert seed['M'] == original['M'] and seed['methods']['PR_DF']['K'] == 4
        assert seed['methods']['PR_DF']['kappas'] == ['1', '2', '4']
        assert seed['methods']['FULL_PF']['width_over_h'][-1] == '20'
        assert original['methods']['PR_DF']['kappas'] == [8]
    points = [dict(method='PR_DF', id=str(k), formula='2nd', prefix=1, width_over_h='20', K=4, kappa=k)
              for k in (1, 2, 4)]
    results = dict(PR_DF=dict(by_configuration=[dict(configuration_id=str(k), best=dict(cost=10-k),
        minimum_status='GRID_MINIMUM_CONFIRMED', unresolved_competitors=0) for k in (1, 2, 4)]))
    assert kappa_frontier(points, results)[0]['next'] == [dict(kappa='8', reason='ADAPTIVE_EXTEND_UP')]
    results['PR_DF']['by_configuration'][-1]['unresolved_competitors'] = 1
    row = results['PR_DF']['by_configuration'][-1]
    row['best']['smallest_grid_k'] = 3
    row['allocations'] = [dict(status='INCONCLUSIVE',cost=1,smallest_grid_k=2)]
    family = kappa_frontier(points, results)[0]
    assert family['next'] == [] and family['status'] == 'WAITING_FOR_POINT'
    assert family['unresolved_points'] == [dict(configuration_id='4',kappa='4',
                                                reason='INCONCLUSIVE_COMPETITOR',count=1)]


def test_normal_h4_entry_selects_adaptive_kappa_physical_schedule(tmp_path):
    import json
    from trottertracks.rpe_local0_search import resolve, request_service
    p, r = tmp_path/'P.json', tmp_path/'R.json'
    p.write_text(json.dumps(dict(problem=dict(hamiltonian_data=dict(expected=dict(fragment_count=10))), rpe=dict(M=0),
        methods=dict(PR_DF=dict(family='PR', L_D_range=dict(min=1, max_offset_from_fragment_count=-1))),
        search=dict(max_steps_per_method=10))))
    r.write_text(json.dumps(dict(methods=['PR_DF'], max_new_q3_per_method=dict(PR_DF=0))))
    config = dict(problem=str(p), round=str(r), entry='method', absolute_kappa_route=dict(entry='schedule'),
                  absolute_kappa_defaults=dict(h=dict(numerator=1, denominator=10)))
    request = dict(action='planonly', scope=dict(methods=['PR_DF'], widths_to_two=1,
        per_method=dict(PR_DF=dict(L_D=dict(min=4, max=7), kappa=dict(mode='adaptive_absolute')))))
    selected = request_service(config, request)
    _, spec, canonical = resolve(selected, request)
    assert selected['entry'] == 'schedule'
    assert spec['search_overrides']['schedule_wide_by_method']['PR_DF']['adaptive_kappa']
    assert spec['search_overrides']['requested_widths']['PR_DF'][-1] == dict(numerator=2, denominator=1)
    assert canonical['per_method']['PR_DF']['kappa'] == dict(mode='adaptive_absolute')


def test_bounded_same_step_price_probes_and_independent_refinement(monkeypatch, tmp_path):
    import sys
    from trottertracks import rpe_hchain_adaptive_price as A
    import hashlib
    import json

    def enc(value):
        return dict(numerator=value.numerator, denominator=value.denominator)

    def physical(cell):
        return hashlib.sha256(json.dumps([cell[k] for k in ('method', 'formula', 'prefix', 'q',
            'R_outer', 'T', 'K')]).encode()).hexdigest()[:20]

    def calibration_design():
        pass

    mapper = SimpleNamespace(FORMULAS={'2nd': 1}, enc=enc, physical_id=physical,
                             grouped_rows=lambda cases: {
                                 ('PR', '2nd', 2, F(9, 5), 2): {c['id']: c for x in cases for c in x['rounds']}})
    monkeypatch.setitem(sys.modules, 'artificial_price_mapper', mapper)
    calibration_design.__module__ = 'artificial_price_mapper'
    worker = SimpleNamespace(calibration_design=calibration_design)
    cell = dict(id='physical-large', method='PR', formula='2nd', prefix=2, q=200, R_outer=500,
                T=360., K=2, actual_step=enc(F(9, 5)), delta=1.8, m=12)
    planned = A.designs([dict(rounds=[cell])], worker)
    assert [(p['q'], p['R_outer']) for p in planned[0]['anchors']] == [(1, 1), (2, 1), (1, 2)]
    assert [p['q'] for p in planned[0]['adaptive_holdouts']] == [4, 6, 9, 14, 21, 32]
    assert all(p['actual_step'] == cell['actual_step'] for p in planned[0]['adaptive_holdouts'])

    checks = {4: F(6, 100), 6: F(2, 100)}

    def price_models(plan, run, require_holdout):
        design = plan['designs'][0]
        q = design['holdout']['q']
        if q not in checks:
            return {}, {}
        assert design['holdout'] not in design['anchors']
        return {axis: dict(holdout=dict(relative_error=checks[q])) for axis in ('X', 'Y')}, {}

    provider = SimpleNamespace(price_models=price_models, exact=F)
    plan = dict(cases=[dict(rounds=[cell])], designs=planned, binding={'fixed': True})
    active = A.progress(provider, plan, None)['designs'][0]
    assert active['adaptive_status'] == 'VALIDATED'
    assert active['holdout']['q'] == 6
    assert active['anchors'][-1]['q'] == 4
    assert plan['designs'][0]['holdout']['q'] == 4

    # A failed q=4 check schedules only the next q=6 independent check via
    # the same queue request/packet path, not the rest of the probe ladder.
    import run_rpe_hchain_round as R
    (tmp_path/'prices').mkdir()
    provider.path_count = lambda *_: 2
    for saved in (*planned[0]['anchors'], planned[0]['holdout']):
        for i in range(2):
            (tmp_path/'prices'/f"{saved['id']}-{i}.json").write_text('{}')
    waiting = A.progress(provider, plan, tmp_path)
    assert waiting['designs'][0]['adaptive_status'] == 'WAITING_FOR_VALIDATION'
    assert waiting['designs'][0]['holdout']['q'] == 6
    queued, packets, seen, pending, requests = [], {}, set(), set(), {}

    def submit(request, **kwargs):
        queued.append((request, kwargs))
        return str(len(queued))

    executor = SimpleNamespace(_user_stop_requested=lambda: False,
        artifact_cache=SimpleNamespace(put=packets.update), submit_preparation=submit)
    settings = dict(provider_source={'commit': 'fixture'}, assets={}, plan={'sha256':'fixture-plan'})
    waiting.update(owner='fixture', scope=dict(system='H6', price_paths=2), target=-1., compiler='fixture',
                   adaptive_price_calibration=True)
    for _ in range(2):
        R.adaptive_price_audits(executor, waiting, tmp_path, provider, settings, {'audit': 2}, seen, pending, requests)
    assert len(queued) == 2 and len(pending) == 2
    assert all(row[1]['contract']['fixed_plan_sha256'] == 'fixture-plan' for row in queued)
    import base64
    for request, _ in queued:
        packet = json.loads(base64.b64decode(packets[request['preparation']['inputs']['PLAN.json']]))
        assert packet['designs'][0]['holdout']['q'] == 6
        assert packet['adaptive_price_calibration'] is True

    # The ordinary worker must rederive the dynamically selected audit leaf,
    # rather than accepting a cell solely because the central controller sent it.
    from run_rpe_hchain_preparation import run, StartupMismatch
    import pytest
    state = SimpleNamespace(cases=plan['cases'], binding=plan['binding'], target=-1., compiler='fixture')
    worker.startup = lambda *_: state
    packet = dict(plan, scope=dict(price_paths=2), target=-1., compiler='fixture',
                  adaptive_price_calibration=True, cases=[], designs=[dict(anchors=[], holdout=active['holdout'])])
    target = [[active['holdout']['id'], 0]]
    assert run(packet, 'audit', target, None, None, worker, check_startup=True)['leaf_calls'] == 0
    packet['designs'][0]['holdout'] = dict(active['holdout'], R_outer=999)
    with pytest.raises(StartupMismatch):
        run(packet, 'audit', target, None, None, worker, check_startup=True)
    exact_cell = dict(cell, T=25.0, delta=.125, actual_step=enc(F(1, 8)))
    mapper.grouped_rows = lambda cases: {
        ('PR', '2nd', 2, F(1, 8), 2): {c['id']: c for case in cases for c in case['rounds']}}
    state.cases = [dict(rounds=[exact_cell])]
    matched, = A.matched_designs(state.cases, worker).values()
    same_R = matched['holdout']
    matched_packet = dict(packet, matched_pr_price=True, designs=[dict(anchors=[], holdout=same_R)])
    assert same_R['q'] == 9 and same_R['R_outer'] == cell['R_outer']
    assert run(matched_packet, 'audit', [[same_R['id'], 1]], None, None, worker,
               check_startup=True)['leaf_calls'] == 0
    matched_packet['designs'][0]['holdout'] = dict(same_R, R_outer=999)
    with pytest.raises(StartupMismatch):
        run(matched_packet, 'audit', [[same_R['id'], 1]], None, None, worker, check_startup=True)

    for formula, minimum in [('4th', 3), ('4th(m5_best)', 11)]:
        mapper.FORMULAS[formula] = minimum
        mapper.grouped_rows = lambda cases: {
            (c['method'], c['formula'], c['prefix'], F(1, 8), c['K']): {c['id']: c}
            for case in cases for c in case['rounds']}
        state.cases = [dict(rounds=[dict(exact_cell, formula=formula)])]
        assert not A.matched_designs(state.cases, worker)
        campaign, = A.matched_designs(state.cases, worker, all_formulas=True).values()
        assert [(p['q'], p['R_outer']) for p in campaign['anchors']] == [
            (1, minimum), (2, minimum), (1, minimum + 1), (4, minimum + 1), (4, cell['R_outer'])]
        audit = campaign['holdout']
        assert (audit['q'], audit['R_outer'], audit['formula']) == (9, cell['R_outer'], formula)
        packet = dict(matched_packet, designs=[dict(anchors=[], holdout=audit)])
        with pytest.raises(StartupMismatch):
            run(packet, 'audit', [[audit['id'], 1]], None, None, worker, check_startup=True)
        packet['matched_pr_all_formulas'] = True
        assert run(packet, 'audit', [[audit['id'], 1]], None, None, worker, check_startup=True)['leaf_calls'] == 0
        domain, = A.matched_designs(state.cases, worker, all_formulas=True, domain_validation=True).values()
        for alternatives in domain['domain_checks']:
            for probe in alternatives:
                packet.update(pr_price_domain_validation=True, designs=[dict(anchors=[], holdout=probe)])
                assert run(packet, 'audit', [[probe['id'], 0]], None, None, worker,
                           check_startup=True)['leaf_calls'] == 0



def test_common_hchain_price_order_uses_observed_duration_not_only_size():
    from types import SimpleNamespace
    import run_rpe_hchain_round as R
    from trottertracks.rpe_q3_resources import hchain_price_workload_from_cells
    for system in ('H2','H4','H6','H8'):
        plan=dict(scope=dict(system=system),binding={'rank':3},compiler='fixture')
        slow=dict(q=1,prefix=0,R_outer=9,method='PR',formula='slow')
        fast=dict(slow,R_outer=19,formula='fast')
        rows=[dict(workload=hchain_price_workload_from_cells(plan,'audit','fixed',[cell]),
                   completed=True,cpu_count=2,host='local',peak_rss_bytes=100,
                   elapsed_seconds=elapsed) for cell,elapsed in [(slow,40),(fast,2)]]
        executor=SimpleNamespace(distributed={'local_worker':{'host_id':'local'},
                                             'preparation_resource_observations':rows})
        settings={'provider_source':{'commit':'fixed'}}
        assert R.ordered_hchain_price_cells(executor,plan,[slow,fast],'audit',settings)==[fast,slow]
        executor.distributed['preparation_resource_observations']=[]
        assert R.ordered_hchain_price_cells(executor,plan,[fast,slow],'audit',settings)==[slow,fast]


def test_missing_direct_price_anchor_is_recovered_without_duplicate_or_pruned_work(tmp_path):
    """A continuation's adaptive graph may not contain an older missing direct leaf."""
    from types import SimpleNamespace
    import run_rpe_hchain_round as R
    def cell(cid):
        return dict(id=cid, method='PF', q=31, R_outer=None, prefix=1)
    cells=[cell(cid) for cid in ('missing','owned','saved','pruned')]
    plan=dict(owner='fixture', scope=dict(system='H8',price_paths=1), target=-1., compiler='fixture', binding={'fixed':True},
              cases=[], designs=[dict(anchors=[c],holdout=None,adaptive_status='DIRECT') for c in cells],
              adaptive_price_calibration=True)
    (tmp_path/'prices').mkdir()
    (tmp_path/'prices/saved-0.json').write_text('{}')
    queued=[];packets={};seen={('audit','owned',0)};pending=set();requests={}
    def submit(request, **kwargs):
        queued.append(request)
        return 'new'
    executor=SimpleNamespace(_user_stop_requested=lambda:False,artifact_cache=SimpleNamespace(put=packets.update),
                             submit_preparation=submit)
    settings=dict(provider_source={'commit':'fixture'},assets={},plan={'sha256':'fixture-plan'})
    provider=SimpleNamespace(path_count=lambda *_:1)
    for _ in range(2):
        R.adaptive_price_audits(executor,plan,tmp_path,provider,settings,{'compile':3},seen,pending,requests,
                                skip_cells={'pruned'})
    assert len(queued)==1 and pending=={'new'}
    assert queued[0]['preparation']['outputs']==['prices/missing-0.json']
    assert ('compile','missing',0) in seen and ('compile','saved',0) in seen
    executor._user_stop_requested=lambda:True
    R.adaptive_price_audits(executor,plan,tmp_path,provider,settings,{'compile':3},set(),pending,requests)
    assert len(queued)==1


def test_exploratory_audit_waits_for_calibration_receipts(tmp_path):
    import run_rpe_hchain_round as R
    from trottertracks import rpe_hchain_adaptive_price as A

    q1, q2, q4 = [dict(id=f'q{q}', method='FULL', formula='2nd', prefix=1, q=q, R_outer=None)
                  for q in (1, 2, 4)]
    plan = dict(owner='fixture', scope=dict(system='H6', price_paths=1), target=-1., compiler='fixture',
                binding={'fixed': True}, cases=[], adaptive_price_calibration=True,
                designs=[dict(mode='AFFINE_Q', anchors=[q1, q2], holdout=q4, adaptive_holdouts=[q4])])
    provider = SimpleNamespace(path_count=lambda *_: 1)
    settings = dict(exploratory_cost=True, provider_source={'commit': 'fixture'}, assets={},
                    plan={'sha256': 'fixture-plan'})
    queued, seen, pending, requests = [], set(), set(), {}

    def submit(request, **_):
        prep = request['preparation']
        queued.append((prep['stage'], *prep['outputs']))
        return str(len(queued))

    executor = SimpleNamespace(_user_stop_requested=lambda: False, artifact_cache=SimpleNamespace(put=lambda _: None),
                               submit_preparation=submit)

    def refresh(compile_budget):
        active = A.progress(provider, plan, tmp_path, wait_for_calibration=True)
        R.adaptive_price_audits(executor, active, tmp_path, provider, settings,
                                dict(compile=compile_budget, audit=1), seen, pending, requests)
        return active['designs'][0]['adaptive_status']

    assert refresh(0) == 'WAITING_FOR_CALIBRATION'
    assert queued == []
    assert refresh(2) == 'WAITING_FOR_CALIBRATION'
    assert queued == [('compile', 'prices/q1-0.json'), ('compile', 'prices/q2-0.json')]
    prices = tmp_path/'prices'
    prices.mkdir()
    (prices/'q1-0.json').write_text('{}')
    assert refresh(0) == 'WAITING_FOR_CALIBRATION'
    assert len(queued) == 2
    (prices/'q2-0.json').write_text('{}')
    assert refresh(0) == 'WAITING_FOR_VALIDATION'
    assert refresh(0) == 'WAITING_FOR_VALIDATION'
    assert queued[-1] == ('audit', 'prices/q4-0.json') and len(queued) == 3


@pytest.mark.parametrize('outcome', ('calibration_uncertain', 'other_calibration_uncertain',
                                    'validation_uncertain', 'validation_failed'))
def test_matched_r_price_chooses_the_next_independent_look(tmp_path, outcome):
    import hashlib
    import json
    from trottertracks import rpe_hchain_matched_price as matched
    from trottertracks.rpe_method_optimizer import enc

    def point(q, r):
        return dict(id=f'{q}-{r}', q=q, R_outer=r, K=2, actual_step='fixed')

    anchors = [point(q, r) for q, r in ((1, 1), (2, 1), (1, 2), (4, 2), (4, 30))]
    q9, q14 = point(9, 30), point(14, 30)
    design = dict(anchors=anchors, adaptive_holdouts=[q9, q14], matched_R=30)
    plan = dict(binding={'fixture': True}, compiler='fixture')
    prices = tmp_path/'prices'
    prices.mkdir()

    def retain(path, record):
        if path.exists():
            assert json.loads(path.read_bytes()) == record
        else:
            path.write_text(json.dumps(record))

    def save(cell, indices, offsets=()):
        for j, i in enumerate(indices):
            price = 50 + cell['q'] * (5 + cell['R_outer']) + (offsets[j] if offsets else 0)
            retain(prices/f"{cell['id']}-{i}.json", {'X': price, 'Y': price})

    provider = SimpleNamespace(path_count=lambda *_: 8, enc=enc, retain=retain,
        sha=lambda path: hashlib.sha256(path.read_bytes()).hexdigest(),
        features=lambda cell: dict(one=1, q=cell['q'], qR=cell['q']*cell['R_outer']),
        receipt_counts=lambda plan, cell, path, index: json.loads(path.read_bytes()))

    for cell in anchors[:-1]:
        noise = [38, -38, 38, -38] if outcome == 'other_calibration_uncertain' and cell == anchors[-2] else ()
        save(cell, range(4), noise)
    if outcome == 'other_calibration_uncertain':
        plan['refine_price_uncertainty'] = True
    save(anchors[-1], range(4), [30, -30, 30, -30] if outcome == 'calibration_uncertain' else ())
    result, work = matched.progress(provider, plan, tmp_path, design)
    assert result['status'] == 'WAITING_FOR_VALIDATION'
    assert work == [('audit', q9, i) for i in range(4)]
    offsets = {'calibration_uncertain': (), 'other_calibration_uncertain': (),
               'validation_uncertain': [30, -30, 30, -30],
               'validation_failed': [60] * 4}
    save(q9, range(4), offsets[outcome])
    if outcome == 'other_calibration_uncertain':
        result, work = matched.progress(provider, plan, tmp_path, design, allow_extra=False)
        assert result['status'] == 'HOLD' and result['refinement_deferred'] and work == []
    result, work = matched.progress(provider, plan, tmp_path, design)
    if outcome == 'validation_failed':
        assert result['status'] == 'WAITING_FOR_VALIDATION'
        assert work == [('audit', q14, i) for i in range(4)]
        return
    if outcome == 'validation_uncertain':
        assert result['status'] == 'WAITING_FOR_VALIDATION'
        assert work == [('audit', q9, i) for i in range(4, 8)]
        save(q9, range(4, 8))
        result, work = matched.progress(provider, plan, tmp_path, design)
        assert result['status'] in ('VALIDATED', 'HOLD') and work == []
        assert len(list((tmp_path/'matched_price_models'/q9['id']).glob('*.forecast.json'))) == 1
        return
    assert result['status'] == 'WAITING_FOR_CALIBRATION'
    chosen = anchors[-2] if outcome == 'other_calibration_uncertain' else anchors[-1]
    assert work == [('compile', chosen, i) for i in range(4, 8)]
    save(chosen, range(4, 8))
    result, work = matched.progress(provider, plan, tmp_path, design)
    assert result['status'] == 'WAITING_FOR_VALIDATION'
    assert work == [('audit', q9, i) for i in range(4, 8)]
    save(q9, range(4, 8))
    result, work = matched.progress(provider, plan, tmp_path, design)
    assert result['status'] in ('VALIDATED', 'HOLD') and work == []
    assert matched.progress(provider, plan, tmp_path, design) == (result, work)


def test_endpoint_price_checks_require_both_independent_points_and_replay(tmp_path):
    from trottertracks import rpe_hchain_matched_price as matched
    from trottertracks import rpe_hchain_schedule as schedule, rpe_hchain_prices as prices
    import hashlib
    import json
    from types import SimpleNamespace

    def cell(q, r):
        return dict(id=f'{q}-{r}', q=q, R_outer=r, K=2, actual_step='same')

    anchors = [cell(q, r) for q, r in [(1, 1), (2, 1), (1, 2), (4, 2), (4, 32)]]
    checks = [[cell(8, 16), cell(16, 16)], [cell(16, 32), cell(32, 32)]]
    design = dict(anchors=anchors, matched_R=32, domain_checks=checks)
    plan = dict(binding={'system': 'test'}, compiler='test')
    def retain(path, data):
        if path.exists():
            assert json.loads(path.read_text()) == data
        else:
            path.write_text(json.dumps(data))

    provider = SimpleNamespace(group_key=lambda c: 'group', read=schedule.read, enc=schedule.enc, exact=schedule.exact, retain=retain,
        sha=lambda p: hashlib.sha256(p.read_bytes()).hexdigest(), path_count=lambda *_: 4,
        features=lambda c: dict(one=1, q=c['q'], qR=c['q']*c['R_outer']),
        receipt_counts=lambda plan, c, path, i: json.loads(path.read_text()))
    (tmp_path/'prices').mkdir()

    def save(c, i, y_offset=0):
        rz = 10 + c['q']*(5+c['R_outer'])
        retain(tmp_path/'prices'/f"{c['id']}-{i}.json", dict(X=rz, Y=rz+y_offset))

    for i in range(4):
        save(checks[0][0], i)  # observed before any forecast; choose the independent alternative
    state, work = matched.progress(provider, plan, tmp_path, design)
    assert state['status'] == 'WAITING_FOR_CALIBRATION'
    for stage, c, i in work:
        assert stage == 'compile'
        save(c, i)
    state, work = matched.progress(provider, plan, tmp_path, design)
    assert state['status'] == 'WAITING_FOR_VALIDATION'
    assert {c['id'] for _, c, _ in work} == {'16-16', '16-32'}
    for stage, c, i in work:
        if c['R_outer'] == 32:
            save(c, i)
    state, work = matched.progress(provider, plan, tmp_path, design)
    assert {c['id'] for _, c, _ in work} == {'16-16'}
    for _, c, i in work:
        save(c, i)
    result, work = matched.progress(provider, plan, tmp_path, design)
    assert result['status'] == 'VALIDATED' and not work
    assert matched.progress(provider, plan, tmp_path, design) == (result, work)
    target = dict(cell(64, 21), m=0)
    case = dict(rounds=[target])
    base = dict(features=['one'], coefficients={'one': schedule.enc(100)}, domain=dict(route=dict(actual_step='same')))
    models = prices.PriceModels({('group', ax): dict(direct={}, estimate=base) for ax in ('X','Y')}, {})
    models.r_bounds['group'] = (1, 2)
    holds = {}
    for _ in range(2):
        with pytest.raises(prices.PriceModelHold, match='outside calibrated R'):
            prices.price_axes(provider, tmp_path, case, models, plan=plan, nonpositive=holds)
    recovered = prices.price_axes(provider, tmp_path, case, models, plan=plan, nonpositive=holds,
                                  matched_recovery={target['id']: result})
    assert all(schedule.exact(row['unit_price_RZ']) == 10+64*(5+21) for row in recovered)
    assert prices.price_axes(provider, tmp_path, case, models, plan=plan, nonpositive=holds,
                             registered_axes=recovered) == recovered
    assert matched.precision_check(100, 0, [80, 80])['grade'] == 'FAIL'
    assert matched.precision_check(100, 9, [100, 100])['grade'] == 'HOLD'


@pytest.mark.parametrize('activation,enabled', [
    ('missing', False), ('explicit-off', False), ('explicit-on', True), ('legacy-shadow', True),
])
def test_run_bound_price_domain_campaign_requests_and_registration(tmp_path, monkeypatch, activation, enabled):
    """Use the actual campaign mapper and ordinary request/adoption path, with fake receipts."""
    import base64
    import hashlib
    import json
    import sys
    from trottertracks import rpe_hchain_scope as scope, rpe_hchain_matched_price as matched
    from trottertracks import rpe_hchain_prices as prices
    import run_rpe_hchain_round as runner
    from trottertracks import rpe_hchain_schedule as schedule

    def physical(cell):
        return hashlib.sha256(json.dumps([cell[k] for k in ('method', 'formula', 'prefix', 'q',
            'R_outer', 'T', 'K')]).encode()).hexdigest()[:20]

    def calibration_design():
        pass

    def grouped(cases):
        return {('PR', '2nd', 2, F(1, 8), 2): {c['id']: c for case in cases for c in case['rounds']}}

    mapper = SimpleNamespace(FORMULAS={'2nd': 1}, enc=schedule.enc, physical_id=physical, grouped_rows=grouped)
    monkeypatch.setitem(sys.modules, 'artificial_domain_mapper', mapper)
    calibration_design.__module__ = 'artificial_domain_mapper'
    worker = SimpleNamespace(calibration_design=calibration_design, group_key=lambda _: ('PR','2nd',2,F(1,8),2))
    cell = dict(id='physical', method='PR', formula='2nd', prefix=2, q=200, R_outer=32,
                T=25., K=2, actual_step=schedule.enc(F(1, 8)), delta=.125, m=0)
    case = dict(id='candidate', rounds=[cell])
    settings = dict(adaptive_price_calibration=True, exploratory_cost=True, matched_pr_price=True,
                    common_price_registration=True, plan={'sha256': 'a'*64},
                    provider_source={'commit': 'fixture'}, assets={})
    if activation.startswith('explicit'):
        settings['pr_price_domain_validation'] = enabled
    if activation == 'legacy-shadow':
        # The already selected H2 configuration uses a PLAN-bound explicit
        # SHADOW attachment, with no new domain boolean in its fixed PLAN.
        settings['shadow_determination'] = dict(plan_sha256='a'*64,
            reference=dict(path='/fixture/reference.json', sha256='b'*64), supplement='/fixture/supplement')
    fixed = dict(cases=[case], matched_pr_all_formulas=True, owner='fixture',
                 binding={'system':'fixture'}, target=-1, compiler='fixture', scope={'price_paths': 4})
    plan = scope.effective_price_domain_plan(settings, fixed)
    assert ('pr_price_domain_validation' in plan) is enabled
    assert 'pr_price_domain_validation' not in fixed

    calls = []
    model = dict(features=['one'], coefficients={'one': schedule.enc(F(15))})
    result = dict(status='VALIDATED', models={axis: model for axis in ('X','Y')}, path='saved.json', sha256='fixture')

    def progress(_provider, _plan, _run, design, **_):
        calls.append(design)
        assert ('domain_checks' in design) is enabled
        if enabled:
            assert [c['q'] for c in design['domain_checks'][0]] == [8,16,32]
            assert [c['q'] for c in design['domain_checks'][-1]] == [16,32,64]
        else:
            # Exactly the 3e6 legacy matched R campaign.
            assert [(c['q'],c['R_outer']) for c in design['adaptive_holdouts']] == [(9,32),(14,32)]
        return ((dict(status='WAITING_FOR_VALIDATION'), [('audit',design['holdout'],0)])
                if len(calls)==1 else (result,[]))

    monkeypatch.setattr(matched, 'progress', progress)
    packets, queued = {}, []
    def submit(request, **kwargs):
        queued.append(request)
        return 'artificial-job'

    ex = SimpleNamespace(_user_stop_requested=lambda:False, artifact_cache=SimpleNamespace(put=packets.update),
                         submit_preparation=submit)
    provider = SimpleNamespace(features=lambda _: {'one': 1}, group_key=worker.group_key)
    axes = [dict(m=0, axis=axis, kind='CONDITIONAL_COMPILED_PRICE_MODEL', unit_price_RZ=schedule.enc(F(7)))
            for axis in ('X','Y')]
    rows = {'candidate': dict(M=0, prices=[F(7)]*2, price_axes=axes)}
    results = {'PR_DF': dict(scaled_shots=dict(estimated_order=[dict(M=0, configuration_id='candidate', leads_horizon=True)]))}
    seen,pending,requests,cache=set(),set(),{},{}
    kwargs = dict(dynamic_ranks={})
    for changed in (False, True, False):
        assert runner.matched_price_wave(ex,plan,fixed,tmp_path,provider,worker,settings,
            {'audit':'UNLIMITED'},results,rows,seen,pending,requests,cache,**kwargs) is changed, rows
    assert len(queued)==1 and len(calls)==2
    key = queued[0]['preparation']['inputs']['PLAN.json']
    packet = json.loads(base64.b64decode(packets[key]))
    assert ('pr_price_domain_validation' in packet) is enabled
    assert packet['designs'][0]['holdout']['q'] == (16 if enabled else 9)
    assert [schedule.exact(a['unit_price_RZ']) for a in rows['candidate']['price_axes']] == [F(15)]*2
    assert all(a['price_evidence']['sha256']=='fixture' for a in rows['candidate']['price_axes'])


def test_price_domain_setting_conflict_and_legacy_shadow_binding():
    from trottertracks import rpe_hchain_scope as scope
    with pytest.raises(ValueError,match='must be a boolean'):
        scope.price_domain_validation({'pr_price_domain_validation':'true'}, {})
    with pytest.raises(ValueError,match='differs from the fixed PLAN'):
        scope.price_domain_validation({'pr_price_domain_validation':False}, {'pr_price_domain_validation':True})
    assert scope.price_domain_validation({}, {'pr_price_domain_validation':True})
    shadow = dict(plan_sha256='a'*64,reference=dict(path='/fixture/ref',sha256='b'*64),supplement='/fixture/s')
    settings = dict(plan={'sha256':'a'*64},shadow_determination=shadow)
    assert scope.price_domain_validation(settings,{})
    assert not scope.price_domain_validation(dict(settings,pr_price_domain_validation=False),{})
    assert not scope.price_domain_validation(dict(settings,plan={'sha256':'c'*64}),{})


@pytest.mark.parametrize('percent', [5, 10, 20])
def test_relative_kappa_uses_lower_endpoint_and_keeps_exact_grid(percent):
    from trottertracks.rpe_hchain_adaptive_scope import kappa_frontier
    hi = 10 + F(percent, 10)
    points = [dict(kappa=k, status='FEASIBLE', best=abs(k-10)+1)
              for k in (1, 2, 4, F(99, 10), 10, hi)]
    assert W.adaptive_kappa_points(points)[0]
    assert W.adaptive_kappa_points(points, relative_percent=percent) == ([], 'REFINED_TO_RELATIVE_TOLERANCE')
    cases = [dict(method='PR_DF', id=str(p['kappa']), formula='2nd', prefix=1,
                  width_over_h='1', K=2, kappa=p['kappa']) for p in points]
    rows = [dict(configuration_id=c['id'], best=dict(cost=p['best']), minimum_status='GRID_MINIMUM_CONFIRMED')
            for c, p in zip(cases, points)]
    family, = kappa_frontier(cases, {'PR_DF': {'by_configuration':rows}}, relative_percent=percent)
    assert family['relative_percent'] == percent and family['status'] in W.KAPPA_FAMILY_CLOSED
    assert W.kappa_remaining_estimate(points, family['status']) == 0
    points[-1]['kappa'] += F(1, 10)
    assert W.adaptive_kappa_points(points, relative_percent=percent)[0] == W.adaptive_kappa_points(points)[0]
    assert W.adaptive_kappa_points(points[:-1], relative_percent=percent)[0] == [(20, 'ADAPTIVE_EXTEND_UP')]


def test_relative_kappa_is_local_to_each_competing_interval():
    points = [dict(kappa=k, status='COST_LIMITED', best=None, cost_lower=1)
              for k in (1, 2, 4, 10, F(21, 2), 12)]
    choices, _ = W.adaptive_kappa_points(points, relative_percent=5)
    assert {k for k, _ in choices} == {F('1.5'), 3, 7, F('11.2'), 24}
    with pytest.raises(ValueError):
        W.adaptive_kappa_points(points, historical=True, relative_percent=5)
