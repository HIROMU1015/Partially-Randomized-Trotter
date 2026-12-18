"""Use the current closing pass for reversible V2 head selection."""
from .rpe_price_policy import fraction


def ceilings(closing):
    """Use both leaders when cancellation makes the ordinary race relevant."""
    limits = {}
    if not closing or closing.market.retry or closing.dirty:
        return limits
    for group in closing.active:
        try:
            info = closing.prices.status[group]
            if info.get('error') or not info.get('group_close_ready') or not info.get('upper'):
                continue
            upper = fraction(info['upper'])
            if info['classification'] == 'cancellation':
                upper = max(upper, fraction(info['ordinary']['upper']))
            elif info['classification'] != 'ordinary':
                continue
            value, _, leader = closing.market.upper[group]
            if upper == value and info['cid'] == leader and upper > 0:
                limits[group] = upper
        except (KeyError, TypeError, ArithmeticError, ValueError):
            continue
    return limits


def above(rows, head, upper):
    """Match the original allocation, even when a different one is first in closing."""
    if upper is None or not rows:
        return False
    for allocation, (_, lower, _, _) in rows:
        if allocation is head or (allocation.get('job') == head['job']
                                  and allocation['vector'] == head['vector']):
            return lower > upper
    return False
