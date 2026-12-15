"""Artificial prices and shots. No saved results or scientific backend."""
from copy import deepcopy
from fractions import Fraction as F
from types import SimpleNamespace

import pytest

from trottertracks import rpe_hchain_schedule as mapper
from trottertracks import rpe_scaled_shots as scaled
from trottertracks.rpe_hchain_adaptive_scope import AdaptiveCases
from trottertracks.rpe_hchain_mapper import mapped_case, family_key
from trottertracks.rpe_hchain_price_wave import PASS
from trottertracks.rpe_kappa_price_screen import KappaPriceScreen
from trottertracks.rpe_price_ledger import price_record
from trottertracks.rpe_price_policy import PricePolicy, fraction

FORM = '4th(m5_best)'
PR = 'PR_DF'


def scenario(system='H2', leader_price=80, *, norm=4):
    shots = dict(M=[0], grid=dict(min_k=0, max_k=1, divisor=1), compare_paper=False)
    scope = dict(system=system, M=0, h=1, scaled_shots=shots)
    plan = dict(scope=scope, binding=dict(system=system), adaptive_kappa_mapper={'1': norm})
    base = dict(method=PR, formula=FORM, prefix=1, width_over_h=1, K=2, M=0)
    def point(k, **params):
        return mapped_case(plan, dict(base, **params), k, mapper, plan['adaptive_kappa_mapper'])
    seed = [point(k) for k in (1, 2, 4)]
    leader = point(1, formula='2nd')
    cases = [*seed, leader]
    current = {}
    layer = (system, FORM, 1, 2)

    def direct(case, value, axes='XY'):
        pid = case['rounds'][0]['id']
        for axis in axes:
            current[pid, axis] = dict(stage='P4', state='ADMITTED', basis=dict(paths=8),
                                      lo=str(value), hi=str(value))

    direct(leader, leader_price)
    for case in seed:
        direct(case, 100)
    allocation = dict(status=PASS, N_X=[11], N_Y=[11], smallest_grid_k=0)
    winner = dict(configuration_id=leader['id'], allocations=[allocation],
                  signal_closure={'0': dict(status='WITHIN_STRICT_TOLERANCE')})
    def screen(*, layers=(layer,), model=False):
        return KappaPriceScreen(plan, cases, [winner], current, layers=layers,
                                model_layers=layers if model else ())

    def outcomes(best):
        return {PR: dict(by_configuration=[dict(configuration_id=c['id'], best=dict(cost=10 + abs(i-best)),
                    minimum_status='PROVISIONAL_GRID_MINIMUM') for i,c in enumerate(seed)])}
    return SimpleNamespace(**locals())


@pytest.mark.parametrize('delta,lower', [('7/100','92.07'), ('15/100','84.15')])
def test_model_width_then_one_r_allowance(delta, lower):
    s = scenario(leader_price=1)
    policy = PricePolicy(delta_P2=delta, revision_mode='SHADOW')
    ref = s.seed[0]['rounds'][0]
    p = price_record(ref, 'X', 'P2', policy, [dict(path='synthetic', sha256='0'*64)],
                     point=100, validated_q=1)
    s.current[ref['id'], 'X'] = p
    target = s.point('1.5')
    s.cases.append(target)
    assert s.screen().allocation(target['id'], (1, 0)) is None
    screen = s.screen(model=True)
    assert fraction(screen.allocation(s.seed[0]['id'], (1, 0))['lower']) == 100*(1-F(delta))
    assert fraction(screen.allocation(target['id'], (1, 0))['lower']) == F(lower)
    assert fraction(screen.allocation(target['id'], (0, 1))['lower']) == 99
    s.direct(target, 2, 'X')
    assert s.screen(model=True).allocation(target['id'], (1, 0)) is None


def test_leader_uses_model_upper_and_strict_pass_only():
    s = scenario()
    ref = s.leader['rounds'][0]
    for axis in 'XY':
        s.current[ref['id'], axis] = price_record(ref, axis, 'P3',
            PricePolicy(delta_P3='15/100', revision_mode='SHADOW'), [dict(path='test', sha256='f'*64)],
            point=100, validated_q=1)
    screen = s.screen()
    assert screen.allocation(s.seed[0]['id'], (12, 12)) is None
    d = screen.allocation(s.seed[0]['id'], (13, 13))
    assert d['model_upper'] and fraction(d['upper']) == 115 * 22
    s.allocation['status'] = 'INCONCLUSIVE'
    assert not s.screen().leaders
    s.allocation['status'] = PASS
    s.winner['signal_closure'] = {}
    assert not s.screen().leaders


@pytest.mark.parametrize('change', [dict(stage='P1'), dict(state='UNRESOLVED'), dict(hi=None),
                                    dict(basis=dict(paths=4)), dict(stage='P2'), dict(state='SUPERSEDED')])
def test_unverified_cannot_supply_upper_or_reference(change):
    s = scenario()
    for case in (s.leader, s.seed[0]):
        s.current[case['rounds'][0]['id'], 'X'].update(change)
    assert not s.screen().leaders
    s.direct(s.leader, 80)
    assert s.screen(model=True).allocation(s.seed[0]['id'], (11, 11)) is None


@pytest.mark.parametrize('system', ['H2','H4','H6','H8'])
@pytest.mark.parametrize('best,kind,count', [(1,'INTERVAL',2), (2,'UPPER_EXTENSION',1)])
def test_advance_defers_only_when_enabled_and_reopens(tmp_path, system, best, kind, count):
    s = scenario(system)
    state = AdaptiveCases(s.plan, s.seed, mapper, tmp_path/'state.json', 'synthetic')
    state.activate(dict(version=1, relative_percent=5), 'synthetic', [])
    screen = s.screen()
    before = state.path.read_bytes()
    assert state.advance(s.outcomes(best), price_screen=screen) == []
    assert len(screen.deferred) == count and all(d['kind'] == kind for d in screen.deferred.values())
    assert state.progress()['closed'] == 1
    assert state.frontier(s.outcomes(best), price_screen=screen)[0]['status'] == 'CLOSED_BY_PRICE_RULE'
    assert not state.waves and state.path.read_bytes() == before
    assert state.frontier(s.outcomes(best))[0]['status'] == 'OPEN'
    s.direct(s.leader, 99)
    assert len(state.advance(s.outcomes(best), price_screen=s.screen())) == count


def test_nearest_smaller_and_cheaper_evidence_inside_bracket():
    s = scenario()
    s.direct(s.seed[1], 70)
    mid = s.point(3)
    s.cases.append(mid)
    assert s.screen().allocation(mid['id'], (11, 11)) is None
    s.direct(mid, 200)
    assert not s.screen().defer_span(mid, s.seed)
    s.direct(s.seed[1], 100)
    s.direct(mid, 60)
    assert not s.screen().defer_span(mid, s.seed)
    s.direct(mid, 100)
    s.direct(s.point(4), 60)
    assert not s.screen().defer_span(mid, s.seed)


def test_unsupported_and_adaptive_shots_do_not_close_or_cross_families():
    s = scenario()
    assert not s.screen(layers=()).defer_span(s.point(3), s.seed)
    s.plan['scope']['scaled_shots']['adaptive_bounds'] = True
    assert not s.screen().defer_span(s.point(3), s.seed)
    other = s.point(3, width_over_h=0.5)
    s.cases.append(other)
    assert s.screen().allocation(other['id'], (100,100)) is None
    bad = deepcopy(s.plan)
    bad['binding']['compiler'] = 'other'
    with pytest.raises(ValueError):
        s.screen().check_plan(bad)


def test_floor_and_returned_points_are_protected(tmp_path):
    s = scenario(norm=2)
    assert not s.screen().defer_span(s.point(3), s.seed)
    s = scenario()
    state = AdaptiveCases(s.plan, s.seed, mapper, tmp_path/'state.json', 'synthetic')
    added = state.advance(s.outcomes(2), price_screen=s.screen(), returned={family_key(s.seed[0]): [8]})
    assert added == [s.point(8)]


def test_q3_defers_only_fresh_expensive_grid_work():
    s = scenario(leader_price=100)
    cid = s.seed[0]['id']
    candidate = dict(configuration_id=cid, method=PR, name=cid, M=0, needs=[], key={}, ready=True,
                     prices=[F(100)]*2, kappa_value=1)
    calls = []
    def answer(row):
        calls.append(row['vector'])
        return dict(status=scaled.TERMINAL_MSE_PRUNED, MSE_lower=F(1), MSE_upper=F(1),
                    calls=1, source='ARTIFICIAL')
    def run(screen, **kw):
        return scaled.run(PR, [candidate], {}, SimpleNamespace(answer=answer),
            dict(exploratory_cost=True, scaled_shots=s.shots), F(scaled.EPSILON)**2, None,
            price_screen=screen, **kw)
    result = run(s.screen())
    assert calls == [(11,11)]
    row = result['by_configuration'][0]
    assert row['estimated_deferred'] == 1
    assert row['minimum_status'] == 'ESTIMATED_PRICE_DEFERRED'
    assert not scaled.independent_kappa_grid(row['allocations'])
    assert result['stop_reason'] == 'EXPLORATORY_GRID_COMPLETE_WITH_PRICE_DEFERRALS'
    projected = s.screen().exploratory_results({PR: result})[PR]['by_configuration'][0]
    assert projected['determination_kappa']['status'] == 'PRICE_RULE_DEFERRED'
    assert 'determination_kappa' not in row
    s.direct(s.leader, 200)
    assert s.screen().exploratory_results({PR: result})[PR]['by_configuration'][0] is row
    s.direct(s.leader, 100)
    calls.clear()
    run(s.screen(), allocation_owners=lambda cid, vectors: set(vectors))
    assert calls == [(11,11), (22,22)]
    calls.clear()
    run(s.screen(), free=lambda row: True)
    assert calls == [(11,11), (22,22)]
    calls.clear()
    run(None)
    assert calls == [(11,11), (22,22)]


def test_implicit_horizon_and_physical_alias(tmp_path):
    s = scenario()
    for case in s.cases:
        del case['M']
    s.seed[:] = [mapped_case(s.plan, c, c['kappa'], mapper, s.plan['adaptive_kappa_mapper']) for c in s.seed]
    state = AdaptiveCases(s.plan, s.seed, mapper, tmp_path/'state.json', 'synthetic')
    assert state.advance(s.outcomes(2), price_screen=s.screen()) == []
    # All points map to the same R=J. No signal/Q3 work is saved by
    # discarding an alias and no permanent deferral should be recorded.
    s = scenario(norm=1)
    state = AdaptiveCases(s.plan, s.seed, mapper, tmp_path/'aliases.json', 'synthetic')
    screen = s.screen()
    added = state.advance(s.outcomes(0), price_screen=screen)
    assert added and all(c['id'] in state.aliases for c in added)
    assert not screen.deferred


def test_horizon_isolation_and_nonuniform_shots():
    s = scenario()
    s.plan['scope']['M'] = 1
    s.plan['scope']['horizons'] = [0, 1]
    other = s.point(2, M=1)
    s.cases.append(other)
    assert s.screen().allocation(other['id'], (100, 100, 100, 100)) is None
    for cell, p in zip(other['rounds'], (10, 50)):
        for axis in 'XY':
            s.current[cell['id'], axis] = dict(stage='P4', state='ADMITTED', basis=dict(paths=8),
                                               lo=str(p), hi=str(p))
    winner = dict(configuration_id=other['id'], signal_closure={
        str(i): dict(status='WITHIN_STRICT_TOLERANCE') for i in range(2)},
        allocations=[dict(status=PASS, N_X=[1, 3], N_Y=[2, 4], smallest_grid_k=0)])
    screen = KappaPriceScreen(s.plan, s.cases, [winner], s.current, layers=[s.layer])
    assert screen.leaders[1][0] == 380
    assert screen.allocation(other['id'], (1,2,3,4)) is None
    assert screen.allocation(other['id'], (1,2,3,5))['lower'] == '430'


def test_fixed_r_width_and_unknown_group():
    s = scenario('H4', leader_price=1, norm=8)
    # Synthetic fixed-R anchors from the existing H4 model interface.
    ref = s.seed[0]['rounds'][0]
    for axis in 'XY':
        del s.current[ref['id'], axis]
    ref.update(q=8, actual_step=mapper.enc('1/8'))
    anchors = {str(q): (dict(ref, q=q), dict(X=F(10*q), Y=F(10*q))) for q in (1,2,4)}
    model = dict(anchors=anchors, widths={FORM+'/mid': F(1,10)})
    def estimate():
        screen = KappaPriceScreen(s.plan, s.cases, [s.winner], s.current,
                                  fixed_model=model, layers=[s.layer])
        return screen.allocation(s.seed[0]['id'], (1,1))
    assert estimate()['lower'] == '144'
    model['widths'].clear()
    assert estimate() is None


def test_emitted_midpoint_can_defer_only_expensive_shots(tmp_path):
    s = scenario(leader_price=100)
    state = AdaptiveCases(s.plan, s.seed, mapper, tmp_path/'state.json', 'synthetic')
    screen = s.screen()
    a, b = state.advance(s.outcomes(1), price_screen=screen)
    assert not screen.deferred
    for c in (a, b):
        assert screen.allocation(c['id'], (11,11)) is None
        assert fraction(screen.allocation(c['id'], (22,22))['lower']) == 44*99


def test_mixed_policy_or_shadow_stream_does_not_supply_ceilings():
    s = scenario()
    s.plan['price_policy'] = dict(revision_mode='APPLY')
    policy = PricePolicy(**s.plan['price_policy'])
    for r in s.current.values():
        r.update(root_policy=policy.sha256, mode='SHADOW')
    assert not s.screen().leaders
    for r in s.current.values():
        r.update(mode='APPLY')
    assert s.screen().leaders
    for r in s.current.values():
        r.update(root_policy='other')
    assert not s.screen().leaders


def historical_point(case, status):
    points = [dict(vector=(n,n), smallest_grid_k=k, status=status)
              for k,n in enumerate((11,22))]
    row = dict(configuration_id=case['id'], allocations=points)
    if status == 'COST_PRUNED':
        row.update(minimum_status='METHOD_COST_DOMINATED_CONFIGURATION_UNRESOLVED',
                   adaptive_cost_lower_bound=2200)
    elif status == 'INCONCLUSIVE':
        row.update(determination_kappa=dict(status='PROVISIONAL_INCONCLUSIVE',
                                           closure_screening_cost='9800'))
    else:
        row.update(minimum_status='ESTIMATED_PRICE_DEFERRED')
    return row


@pytest.mark.parametrize('status', ['COST_PRUNED', 'INCONCLUSIVE', 'ESTIMATED_PRICE_DEFERRED'])
def test_same_leader_gate_for_old_and_new_points_and_price_revisions(tmp_path, status):
    s = scenario()
    state = AdaptiveCases(s.plan, s.seed, mapper, tmp_path/'state.json', 'test')
    rows = [historical_point(c, status) for c in s.seed]
    raw = deepcopy(rows)
    result = {PR: dict(by_configuration=rows)}
    front, = state.frontier(result, price_screen=s.screen())
    assert front['price_deferred_points'] == 3
    assert front['status'] == 'CLOSED_BY_PRICE_RULE' and not front['next']
    assert state.progress()['closed'] == 1 and state.progress()['kappa_points_remaining_estimate'] == 0
    assert not state.advance(result, price_screen=s.screen())
    # Equality at just one endpoint must undo the conditional closure.
    s.direct(s.seed[1], 80)
    reopened, = state.frontier(result, price_screen=s.screen())
    assert reopened['price_deferred_points'] == 2
    assert reopened['status'] == ('WAITING_FOR_POINT' if status == 'ESTIMATED_PRICE_DEFERRED' else 'OPEN')
    assert state.progress()['closed'] == 0
    assert rows == raw


def test_expensive_point_can_bound_an_interval_but_not_start_a_split(tmp_path):
    s = scenario()
    state = AdaptiveCases(s.plan, s.seed, mapper, tmp_path/'state.json', 'test')
    rows = [historical_point(c, 'COST_PRUNED') for c in s.seed]
    s.direct(s.seed[0], 50)
    result = {PR: dict(by_configuration=rows)}
    family, = state.frontier(result, price_screen=s.screen())
    assert family['next'] == [dict(kappa='3/2', reason='ADAPTIVE_REFINE')]
    assert family['price_deferred_points'] == 2
    # A real hold overrides the price projection. A disabled layer keeps the original frontier.
    assert state.frontier(result, price_screen=s.screen(layers=())) == state.frontier(result)
    rows[2]['execution_hold'] = 'RUNNING'
    rows[2]['minimum_status'] = 'NO_CONFIRMED_GRID_POINT'
    assert state.frontier(result, price_screen=s.screen())[0]['status'] == 'WAITING_FOR_POINT'


def test_price_projection_cannot_hide_an_unpriced_competitor():
    s = scenario(leader_price=150)
    c = s.seed[0]
    row = historical_point(c, 'COST_PRUNED')
    screen = s.screen()
    assert screen._exploratory_row(row) is row
    row['allocations'][0]['status'] = scaled.TERMINAL_MSE_PRUNED
    assert screen._exploratory_row(row)['determination_kappa']['status'] == 'PRICE_RULE_DEFERRED'
    row['allocations'][0]['status'] = 'TECHNICAL_HOLD'
    assert screen._exploratory_row(row) is row
    row['allocations'][0]['status'] = scaled.TERMINAL_MSE_PRUNED
    s.direct(c, 0, 'Y')
    assert s.screen()._exploratory_row(row) is row


def test_only_strict_leader_is_targeted_for_final_p4_and_reselection():
    s = scenario()
    cell = s.leader['rounds'][0]
    key = cell['id'], 'X'
    s.current[key] = price_record(cell, 'X', 'P2', PricePolicy(delta_P2='1/10',
        revision_mode='SHADOW'), [dict(path='synthetic', sha256='a'*64)], point=80, validated_q=1)
    other = dict(s.winner, configuration_id=s.seed[0]['id'])
    def target():
        return KappaPriceScreen(s.plan, s.cases, [s.winner, other], s.current,
                                layers=[s.layer]).finalists()
    assert target()[0]['required_p4'] == [key]
    assert target()[0]['status'] == 'NEEDS_P4'
    s.direct(s.leader, 150)
    assert target() == {0: dict(configuration_id=s.seed[0]['id'], N_X=(11,), N_Y=(11,),
                               upper='2200', status='DIRECT_PASS', required_p4=[])}
    other['signal_closure'] = {}
    assert target()[0]['configuration_id'] == s.leader['id']
    s.winner['execution_hold'] = 'STARTING'
    assert not target()


def test_inconclusive_at_price_boundary_keeps_missing_price_wait(tmp_path):
    s = scenario()
    state = AdaptiveCases(s.plan, s.seed, mapper, tmp_path/'state.json', 'test')
    rows = [historical_point(c, 'INCONCLUSIVE') for c in s.seed]
    rows[0]['determination_kappa']['closure_screening_cost'] = None
    s.direct(s.seed[0], 80)
    result = {PR: dict(by_configuration=rows)}
    assert state.frontier(result, price_screen=s.screen())[0]['status'] == 'AWAITING_PROVISIONAL_PRICE'
    s.direct(s.seed[0], 81)
    assert state.frontier(result, price_screen=s.screen())[0]['status'] == 'CLOSED_BY_PRICE_RULE'


def test_nonmonotone_mse_does_not_hide_a_lower_shot_competitor():
    s = scenario(leader_price=150)
    row = historical_point(s.seed[0], 'INCONCLUSIVE')
    row['allocations'][-1]['status'] = scaled.TERMINAL_MSE_PRUNED
    assert s.screen()._exploratory_row(row) is row
    row['allocations'].reverse()
    assert s.screen()._exploratory_row(row) is row


def test_calibration_uses_all_live_owners_and_reopens():
    from trottertracks.rpe_minimal_samer import SameR, above_leader
    from collections import defaultdict
    s = scenario('H4', leader_price=80)
    screen = s.screen()
    first, second = s.seed[:2]
    ids = [c['id'] for c in (first, second)]
    allocations = {k: dict(configuration_id=k, allocations=[]) for k in ids}
    assert all(above_leader(screen, row) for row in allocations.values())
    a, b = 'X', 'Y'
    market = SameR.__new__(SameR)
    market.active = set(ids)
    market.needed = {pair: (first, a, {}, 0) for pair in [('shared', 0), ('own', 0)]}
    market.missing = {a: [('shared', 0), ('own', 0)], b:[('shared', 0)]}
    market.loop = SimpleNamespace(search=SimpleNamespace(allocations=allocations),
        cases={k:dict(rounds=[dict(id=pid)]) for k,pid in zip(ids, (a,b))}, seen=set())
    market.reprice = True
    market.jobs = dict(market.needed)
    market.deferred, market.unreadable, market.backlog = set(), set(), defaultdict(list)
    other = allocations.pop(ids[1])
    market.reconsider(screen)
    assert market.deferred == {('own', 0)}
    allocations[ids[1]] = other
    market.reprice = True
    market.reconsider(screen)
    assert market.deferred == set(market.needed)
    seconds = market.decision_seconds
    market.reconsider(screen)
    assert market.decision_seconds == seconds
    screen.leaders.clear()
    market.reconsider(screen)
    assert not market.deferred


def test_calibration_revisits_undecided_and_equal_cost():
    from trottertracks.rpe_minimal_samer import above_leader
    s = scenario('H4', leader_price=100)
    screen = s.screen()
    cid = s.seed[0]['id']
    v = screen._grid(0)[0]
    row = dict(configuration_id=cid, allocations=[dict(vector=v, status=PASS)])
    assert not above_leader(screen, row)
    for status in ['INCONCLUSIVE', 'COST_PRUNED']:
        row['allocations'][0]['status'] = status
        assert not above_leader(screen, row)
    row['allocations'][0]['status'] = scaled.TERMINAL_MSE_PRUNED
    assert above_leader(screen, row)
    row['allocations'][0]['conflicting_results'] = True
    assert not above_leader(screen, row)
