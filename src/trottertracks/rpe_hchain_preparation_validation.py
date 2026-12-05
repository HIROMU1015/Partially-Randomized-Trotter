"""Common receipt validation for newly prepared H-chain scopes."""
from functools import wraps
import re


COMMON = 'HCHAIN_PREPARATION_VALIDATION_V1'
SIGNAL_RANGE_HOLD = 'HCHAIN_SIGNAL_RANGE_HOLD.json'


def enabled(plan):
    value = plan.get('preparation_validation')
    if value not in (None, COMMON):
        raise ValueError('Unknown H-chain preparation validation')
    return value == COMMON


def bind_plan(plan):
    if enabled(plan):
        return plan
    # Scientific inputs, sampling and result ownership are unchanged.
    return dict(plan, preparation_validation=COMMON)


def fixed_validation_upgrade(previous, current, current_plan):
    """Allow an ended predecessor only when the verified PLAN adds this check."""
    from .rpe_hchain_scope import fixed_plan

    if not enabled(current_plan) or previous['plan']['sha256'] == current['plan']['sha256']:
        return False
    _, original = fixed_plan(previous)
    return 'preparation_validation' not in original and bind_plan(original) == current_plan


def compatible_fixed_plan(previous, current, *, current_plan=None):
    """Use the same compatibility rule for PBS continuation and history."""
    from .rpe_hchain_scope import fixed_plan

    old = previous.get('plan')
    new = current.get('plan')
    if not old or not new:
        return False
    if old['sha256'] == new['sha256']:
        return True
    if not old.get('path') or not new.get('path'):
        return False
    try:
        if current_plan is None:
            _, current_plan = fixed_plan(current)
        return fixed_validation_upgrade(previous, current, current_plan)
    except FileNotFoundError:
        return False


def price_counts(plan, cell, receipt, index):
    """Check the physical inputs and acquisition identity before using X/Y prices."""
    prefix = str(cell['prefix'])
    owner = plan['owner']
    expected = dict(owner=owner, candidate=cell, index=index, compiler=plan['compiler'],
                    cohort=plan.get('price_cohort', 'H6_SCOPE_'+owner),
                    pr_df_price_lowering=plan.get('pr_df_price_lowering') if cell['method']=='PR' else None)
    if 'price_input_sources' in plan:
        expected['price_input_source'] = plan['price_input_sources'][prefix]
    prepared = plan.get('verified_saved_preparations', {}).get(prefix)
    if prepared is not None:
        expected['preparation_hash'] = prepared['scoped'] if isinstance(prepared, dict) else prepared
    for key, value in expected.items():
        if receipt.get(key) != value:
            raise ValueError(f'Scoped price receipt differs for {key}')
    if not isinstance(receipt.get('preparation_hash'), str) or not re.fullmatch(
            r'[0-9a-f]{64}', receipt['preparation_hash']):
        raise ValueError('Scoped price receipt lacks the prepared circuit identity')
    axes = {axis: receipt['axes'][axis]['rz'] for axis in ('X', 'Y')}
    if any(type(value) is not int or value <= 0 for value in axes.values()):
        raise ValueError('Scoped price receipt contains an invalid RZ count')
    return axes


def bind_archived_prices(provider):
    """Apply the common reader to new scopes on the fixed H6/H8 provider."""
    original = provider.receipt_counts
    if getattr(original, '_uses_common_validation', False):
        return

    @wraps(original)
    def counts(plan, cell, path, index):
        if enabled(plan):
            return price_counts(plan, cell, provider.read_price(path), index)
        return original(plan, cell, path, index)

    counts._uses_common_validation = True
    provider.receipt_counts = counts
