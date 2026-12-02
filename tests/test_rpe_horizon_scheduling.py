from fractions import Fraction
from types import MethodType, SimpleNamespace

import pytest
from trottertracks import rpe_method_optimizer as optimizer
from trottertracks import rpe_scaled_shots as shots
from trottertracks.rpe_optimizer_concurrent import DistributedExecutor


@pytest.mark.parametrize("with_pbs", [False, True], ids=["romutail", "pbs-node"])
@pytest.mark.parametrize("balance", [False, True])
def test_independent_queue_horizon_order_preserves_preparation_and_backfill(with_pbs, balance):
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
    dst._independent_local_host = MethodType(DistributedExecutor._independent_local_host, dst)
    queue = DistributedExecutor._ready_queue(dst, tasks=tasks)
    assert [t.job.name for t in queue] == (
        ["short", "signal", "far", "long"] if balance else ["long", "signal", "short", "far"])
    ledger = {t.job.name: dict(state="QUEUED", method="FULL_PF", eligibility=None, request=t.proposal) for t in tasks}
    waiting = {"far"} if balance else {"short", "far"}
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
