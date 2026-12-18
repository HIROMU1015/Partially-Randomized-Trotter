"""Optional round-end decisions for the fixed V2 evaluator."""
from fractions import Fraction
from time import process_time
from types import FunctionType

from . import rpe_phase2_risk_v2 as v2


class _Decided(Exception):
    pass


def _sum_bounds(records, bounds):
    # Combine integer numerators first. Mass denominators are shared within a
    # round and many states have the same loss denominator (including zero).
    low, high = {}, {}
    for m, state, weight, den in records:
        lo, hi = bounds(state, m)
        for value, sums in ((lo, low), (hi, high)):
            if value:
                key = den, value.denominator
                sums[key] = sums.get(key, 0) + weight * value.numerator
    return tuple(sum((Fraction(n, d*q) for (d, q), n in sums.items()), Fraction())
                 for sums in (low, high))


class _Rounds:
    def __init__(self, horizon, threshold):
        self.horizon, self.threshold = horizon, threshold
        self.lower = self.upper = Fraction()
        self.count = 0
        self.seconds = 0.
        self.error = None
        self.cache = {}

    def factory(self, *args):
        self.raw = v2._loss_factory(*args)
        return self.bounds

    def bounds(self, state, m):
        key = state, m
        if key not in self.cache:
            self.cache[key] = self.raw(state, m)
        return self.cache[key]

    def on_round(self, checkpoint, info):
        start, states, den, spent, dropped = checkpoint
        m = start - 1
        if self.error or m == self.horizon or not states:
            self.cache.clear()
            return
        begin = process_time()
        try:
            lo, hi = _sum_bounds((dropped[i] for i in range(self.count, len(dropped))), self.bounds)
            self.count = len(dropped)
            self.lower += lo
            self.upper += hi
            lo, hi = _sum_bounds(((m, s, w, den) for s, w in states.items()), self.bounds)
            if self.lower + lo > self.threshold or self.upper + hi <= self.threshold:
                raise _Decided(checkpoint)
            # Only the live frontier can be referenced again as parents.
            self.cache = {(s, m): self.cache[s, m] for s in states}
        except _Decided:
            raise
        except Exception as exc:
            self.error = type(exc).__name__
            self.cache.clear()
        finally:
            self.seconds += process_time() - begin


def compute(job, **options):
    """Return the unmodified V2 result and separate decision metadata."""
    rounds = _Rounds(len(job[1])-1, v2.fraction(options['threshold']))
    stopped = None
    finish = 0.
    # V2's priority cache is private and cleared before on_round. Give only
    # this invocation a memoized loss factory, never mutate module globals.
    fn = v2.compute
    try:
        run = FunctionType(fn.__code__, dict(fn.__globals__, _loss_factory=rounds.factory))
        run.__kwdefaults__ = fn.__kwdefaults__
        result = run(job, on_round=rounds.on_round, **options)
    except _Decided as decision:
        checkpoint, = decision.args
        begin = process_time()
        try:
            result = fn(job, **dict(options, pairs=checkpoint[3], restart=checkpoint))
            stopped = checkpoint[0]-1
        except Exception as exc:
            rounds.error = type(exc).__name__
            result = fn(job, restart=checkpoint, **options)
        finish = process_time()-begin
    return result, dict(early_stop=stopped is not None, stop_round=stopped,
                        check_cpu=rounds.seconds, finish_cpu=finish, fallback=rounds.error)
