from fractions import Fraction
from threading import Condition, Event
from types import MethodType, SimpleNamespace

import pytest
from trottertracks import rpe_method_optimizer as optimizer
from trottertracks import rpe_scaled_shots as shots
from trottertracks.rpe_optimizer_concurrent import DistributedExecutor, optimize as optimize_concurrent


@pytest.mark.parametrize("with_pbs", [False, True], ids=["romutail", "pbs-node"])
@pytest.mark.parametrize("balance", [False, True])
@pytest.mark.parametrize("finish_small", [False, True])
def test_independent_queue_horizon_order_preserves_preparation_and_backfill(with_pbs, balance, finish_small):
    def task(name, M, k, n, serial):
        kind = "preparation" if M is None else "q3"
        proposal = {} if M is None else dict(cost=1, vector=(n, n) * (M + 1), origin=dict(
            kind=shots.RULE, M=M, balance_horizon_q3=balance, aliases=[dict(kind="GRID", k=k, divisor=4)]))
        return SimpleNamespace(job=SimpleNamespace(name=name), proposal=proposal, rule=dict(kind=kind),
                               demand=True, status="QUEUED", owner=name, view=SimpleNamespace(method=kind),
                               enqueue=serial)
    specs = [("long", 12, -8, 8), ("signal", None, None, None), ("short", 11, -4, 2), ("far", 11, -1, 3)]
    tasks = [task(*spec, i) for i, spec in enumerate(specs)]
    dst = SimpleNamespace(distributed={} if with_pbs else dict(independent_local_search=True, execution_hosts=["local"]),
                          local_pbs_horizon=with_pbs, state=SimpleNamespace(owner_clock={}), pbs_held_methods=set(),
                          _fits_host_walltime=lambda *_: True, _task_ready=lambda *_, **__: True)
    dst.distributed['finish_small_scaled_points'] = finish_small
    dst._independent_local_host = MethodType(DistributedExecutor._independent_local_host, dst)
    queue = DistributedExecutor._ready_queue(dst, tasks=tasks)
    assert [t.job.name for t in queue] == (
        ["short", "signal", "far", "long"] if balance and not finish_small else ["long", "signal", "short", "far"])
    ledger = {t.job.name: dict(state="QUEUED", method="FULL_PF", eligibility=None, request=t.proposal) for t in tasks}
    # The fixed-grid search (finish_small) ranks all methods in one strict
    # order and no longer holds a later point behind a per-method front.
    waiting = set() if finish_small else {"far"} if balance else {"short", "far"}
    assert DistributedExecutor._upper_grid_backfill(dst, "local", queue, ledger) == (waiting, waiting)


@pytest.mark.parametrize("flag_location", [None, "scaled_shots", "search"])
def test_selector_orders_next_horizon_by_q3_work(flag_location):
    tau = Fraction(shots.EPSILON)**2
    method = "FULL_PF"
    def candidate(name, M):
        return dict(configuration_id=name, method=method, name=name, key={}, M=M,
                    prices=[1] * (2 * (M + 1)), ready=True, needs=[])
    grid = dict(min_k=-8, max_k=-6, divisor=4)
    search = dict(progressive_scaled_q3=True, scaled_shots=dict(M=[0, 4], grid=grid, compare_paper=False))
    if flag_location:
        options = search["scaled_shots"] if flag_location == "scaled_shots" else search
        options["balance_horizon_q3"] = True
    selected = []
    def answer(row):
        selected.append((row["M"], row["smallest_grid_k"]))
        return dict(status=optimizer.FAIL, MSE_lower=2*tau, MSE_upper=3*tau, calls=1)
    known = {("short", (3, 3)): dict(status=optimizer.FAIL, MSE_lower=2*tau, MSE_upper=3*tau)}
    shots.run(method, [candidate("long", 4), candidate("short", 0)], known, None, search, tau, 1,
              answer_now=answer)
    assert selected == ([(0, -7)] if flag_location else [(4, -8)])


def test_single_horizon_does_not_tag_q3_proposals():
    tau = Fraction(shots.EPSILON)**2
    method = "FULL_PF"
    candidate = dict(configuration_id="example", method=method, name="example", key={}, M=1,
                     prices=[1] * 4, ready=True, needs=[])
    policy = dict(M=[1], balance_horizon_q3=True, compare_paper=False,
                  grid=dict(min_k=0, max_k=0, divisor=4))
    requested = []

    def answer(row):
        requested.append(row["origin"])
        return dict(status=optimizer.FAIL, MSE_lower=2*tau, MSE_upper=3*tau, calls=1)

    shots.run(method, [candidate], {}, None, dict(scaled_shots=policy), tau, 1, answer_now=answer)
    assert len(requested) == 1
    assert "balance_horizon_q3" not in requested[0]


@pytest.mark.parametrize('system', ['H4', 'H6', 'H8'])
def test_scoped_horizon_eligibility_uses_the_fixed_evaluator_declaration(system):
    from trottertracks.rpe_q3_evaluation import M13_RISK

    candidate = dict(configuration_id='input', name='input', method='FULL_PF', M=13, ready=True, key={}, needs=[])
    problem = dict(problem=dict(system=system), rpe=dict(M=13), search=dict(scoped_q3_evaluation={}))
    absent, = shots.horizon_candidates([candidate], problem, {'M': [13]})
    assert absent['unsupported_horizon'] and not absent['ready']

    contract = dict(horizon_risk_source=M13_RISK)
    problem['search'].update(scoped_q3_evaluation=contract, exploratory_cost=True)
    route = dict(kind='hchain_scoped_q3', provider_contract=contract, horizon_risk_source=M13_RISK)
    supported, = shots.horizon_candidates([candidate], problem, {'M': [13]}, SimpleNamespace(route=lambda _: route))
    assert supported['ready'] and not supported.get('execution_needs')


@pytest.mark.parametrize('preparation_arrives', [True, False])
def test_small_points_gate_selection_and_readiness_lookahead(preparation_arrives):
    tau = Fraction(shots.EPSILON)**2
    method = 'FULL_PF'

    def candidate(cid, M, ready=True):
        return dict(configuration_id=cid, method=method, name=cid, M=M, key={}, ready=ready,
                    needs=[], prices=[1] * (2 * (M + 1)))

    def point(row):
        return row['M'], row['smallest_grid_k']

    policy = dict(M=[0, 1], compare_paper=False, grid=dict(min_k=0, max_k=8, divisor=1))
    search = dict(scaled_shots=policy, progressive_scaled_q3=True, balance_horizon_q3=True,
                  work_conserving_search=True, finish_small_scaled_points=True, lookahead=4)
    queried, offered, waits = [], [], []
    late = []

    def answer(row):
        queried.append((row['configuration_id'], point(row)))
        passed = row['smallest_grid_k'] in (1, 8)
        return dict(status=optimizer.PASS if passed else optimizer.FAIL,
                    MSE_lower=0 if passed else 2*tau, MSE_upper=tau if passed else 3*tau, calls=1, source='synthetic')

    def standby(head, rows):
        if head is not None:
            assert all(point(row) == point(head) for row in rows)
            offered.extend((row['configuration_id'], point(row)) for row in rows)

    def await_ready():
        if len(waits) == 0:
            assert queried and all(p == (0, 0) for _, p in queried)
            if preparation_arrives:
                late.append(candidate('late-small', 0))
            waits.append(True)
            return preparation_arrives
        return False

    def refresh():
        added = late[:]
        late.clear()
        return added, {}

    shots.run(method, [candidate('large', 1), candidate('small-b', 0), candidate('small-a', 0),
                       candidate('late-small', 0, False)], {}, None, search, tau, None,
              answer_now=answer, submit_standby=standby, await_ready=await_ready, refresh_ready=refresh)
    points = [p for _, p in queried]
    assert points == sorted(points, key=lambda p: (p[1], p[0]))
    assert any(cid in ('small-a', 'small-b') and p == (0, 0) for cid, p in offered)
    assert (('late-small', (0, 0)) in queried) is preparation_arrives
    assert set(points) == {(0, 0), (0, 1), (1, 0), (1, 1)}


def test_independent_methods_share_the_small_point_admission_order(tmp_path, monkeypatch):
    high_seen = Event()
    started = []
    options = dict(rule=shots.RULE, scaled_shots=dict(M=[8, 12]))

    def select(root, problem, *, methods, small_point_admission, **kwargs):
        method, = methods
        if method == 'PR_DF':
            # Let the high-k method try first, before this method has read its
            # candidate history. Its early check must not register anything.
            assert high_seen.wait(2)
            assert small_point_admission((0, 12), wait=True)
            started.append((0, 12))
        else:
            small_point_admission((8, 8), wait=False)
            blocked = not small_point_admission((8, 8), wait=True)
            high_seen.set()
            assert blocked
            while not small_point_admission((8, 8), wait=True):
                pass
            started.append((8, 8))
        return {method: dict(new_calls=0, budget={})}

    monkeypatch.setattr(optimizer, 'optimize', select)
    executor = SimpleNamespace(local_pbs_horizon=True, distributed={'finish_small_scaled_points': True},
                               state=SimpleNamespace(cv=Condition()), finish=lambda: None,
                               for_method=lambda _: SimpleNamespace(detach_standby_view=lambda: None),
                               metrics=lambda: {'by_method': {}})
    optimize_concurrent(tmp_path, dict(search=options), executor=executor,
                        methods=['FULL_PF', 'PR_DF'], context={})
    assert started == [(0, 12), (8, 8)]


def test_arrival_adoption_waits_for_every_other_selector_input_registration(tmp_path, monkeypatch):
    checked, registered = Event(), Event()
    seen = {}
    options = dict(rule=shots.RULE, scaled_shots=dict(M=[8, 12]))

    def select(root, problem, *, methods, selector_registration, inputs_registering_elsewhere, **kwargs):
        method, = methods
        if method == 'PR_DF':
            # A submitted selector counts as registering before it starts.
            assert checked.wait(2)
            selector_registration(True)
            # Its own registration never blocks itself.
            seen['own'] = inputs_registering_elsewhere()
            selector_registration(False)
            registered.set()
        else:
            selector_registration(False)
            seen['before'] = inputs_registering_elsewhere()
            checked.set()
            assert registered.wait(2)
            seen['after'] = inputs_registering_elsewhere()
        return {method: dict(new_calls=0, budget={})}

    monkeypatch.setattr(optimizer, 'optimize', select)
    executor = SimpleNamespace(local_pbs_horizon=True, distributed={'finish_small_scaled_points': True},
                               state=SimpleNamespace(cv=Condition()), finish=lambda: None,
                               for_method=lambda _: SimpleNamespace(detach_standby_view=lambda: None),
                               metrics=lambda: {'by_method': {}})
    optimize_concurrent(tmp_path, dict(search=options), executor=executor,
                        methods=['FULL_PF', 'PR_DF'], context={})
    assert seen == {'own': False, 'before': True, 'after': False}


def test_independent_methods_allow_only_next_same_horizon_point(tmp_path, monkeypatch):
    higher_reported, lower_active, checked = Event(), Event(), Event()
    options = dict(rule=shots.RULE, scaled_shots=dict(M=[12, 13]))

    def select(root, problem, *, methods, small_point_admission, **kwargs):
        method, = methods
        if method == 'TRUNCATED_PF':
            assert higher_reported.wait(3)
            assert small_point_admission((-5, 12), wait=True)
            lower_active.set()
            assert checked.wait(3)
        else:
            small_point_admission((-4, 12), wait=False)
            higher_reported.set()
            assert lower_active.wait(3)
            assert small_point_admission((-4, 12), wait=True)
            assert not small_point_admission((-3, 12), wait=True)
            assert not small_point_admission((-4, 13), wait=True)
            assert not small_point_admission((-5, 13), wait=True)
            checked.set()
        return {method: dict(new_calls=0, budget={})}

    monkeypatch.setattr(optimizer, 'optimize', select)
    executor = SimpleNamespace(local_pbs_horizon=True, distributed={'finish_small_scaled_points': True},
                               state=SimpleNamespace(cv=Condition()), finish=lambda: None,
                               for_method=lambda _: SimpleNamespace(detach_standby_view=lambda: None),
                               metrics=lambda: {'by_method': {}})
    optimize_concurrent(tmp_path, dict(search=options), executor=executor,
                        methods=['FULL_PF', 'TRUNCATED_PF'], context={})


@pytest.mark.parametrize('finish_small, preferred', [(True, 'next'), (False, 'later')])
def test_independent_backfill_prefers_next_allowed_grid_point(finish_small, preferred):
    def candidate(job, k):
        return SimpleNamespace(job=SimpleNamespace(name=job),
                               proposal=dict(origin=dict(kind=shots.RULE, M=12,
                                             aliases=[dict(kind='GRID', k=k, divisor=4)])))

    pending = [candidate('next', -4), candidate('later', -3)]
    rows = {task.job.name: dict(state='QUEUED', method='FULL_PF', eligibility=None, request=task.proposal)
            for task in pending}
    executor = SimpleNamespace(distributed={'finish_small_scaled_points': finish_small},
                               pbs_held_methods=set(), _independent_local_host=lambda _: True,
                               _fits_host_walltime=lambda *_: True)
    upper, deferred = DistributedExecutor._upper_grid_backfill(
        executor, 'local', pending, rows, [candidate('running', -5).proposal])
    if finish_small:
        # The strict cross-method order replaces the per-method bands.
        assert (upper, deferred) == (set(), set())
        return
    assert upper == {'next', 'later'}
    assert upper - deferred == {preferred}
