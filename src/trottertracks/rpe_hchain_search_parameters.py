"""Apply shared search choices while preparing a new fixed H-chain PLAN."""
from copy import deepcopy
from fractions import Fraction
from math import ceil

from . import rpe_scaled_shots as scaled
from .rpe_kappa_schedule import _frac
from .rpe_q3_evaluation import provider_taylor_orders, scoped_horizon


FORMULAS = ('2nd', '4th', '4th(m5_best)')
MAX_STEP = 2


def _apply_step_cap(scope):
    """Express the physical cap in the widths read by each fixed provider."""
    scope['requested_step_cap'] = str(MAX_STEP)
    nominal_h = _frac(scope['h'])
    h = Fraction(float(nominal_h))
    if h <= 0:
        raise ValueError('The base evolution time h must be positive')
    maximum_width = MAX_STEP / h
    times = (h * (1 << m) for m in range(scope['M'] + 1))
    rounds = [(T, ceil(T / MAX_STEP)) for T in times]
    capped_width = MAX_STEP / nominal_h
    if any(ceil(T / (h * capped_width)) != q for T, q in rounds):
        capped_width = maximum_width
    for rule in scope['methods'].values():
        widths = {}
        for raw in rule['width_over_h']:
            width = _frac(raw)
            # Keep the original coordinate if integer rounding already
            # produces the same partition as the capped request.
            if width > maximum_width and any(ceil(T / (h * width)) < q for T, q in rounds):
                width, raw = capped_width, str(capped_width)
            widths.setdefault(width, raw)
        rule['width_over_h'] = list(widths.values())


def configure(scope, choices, *, contract=None):
    if not isinstance(choices, dict) or set(choices) - {'M', 'methods', 'scaled_shots'}:
        raise ValueError('Search parameters accept M, methods and scaled_shots')
    result = deepcopy(scope)
    result.pop('maximum_kappa', None)
    result.pop('exploration_order', None)
    if 'M' in choices:
        requested = choices['M']
        horizons = requested if isinstance(requested, list) else [requested]
        if not horizons or any(not scoped_horizon(M, contract or {}) for M in horizons):
            raise ValueError(f'Unsupported M={requested!r} for this fixed {scope["system"]} evaluator')
        if len(set(horizons)) != len(horizons):
            raise ValueError('M must list distinct horizons')
        result['M'] = max(horizons)
        result['calibration_max_m'] = min(result['M'], result['calibration_max_m'])
        result.pop('horizons', None)
        if len(horizons) > 1:
            result['horizons'] = sorted(horizons)
        if 'M' in result['scaled_shots']:
            result['scaled_shots']['M'] = sorted(horizons)

    methods = choices.get('methods', {})
    if not isinstance(methods, dict) or set(methods) - result['methods'].keys():
        raise ValueError('Search parameters must select methods in the base scope')
    for method, values in methods.items():
        allowed = {'formulas', 'K'} if method == 'PR_DF' else {'formulas'}
        if not isinstance(values, dict) or set(values) - allowed:
            raise ValueError(f'Unsupported search parameters for {method}')
        if 'formulas' in values:
            formulas = values['formulas']
            if (not isinstance(formulas, list) or not formulas
                    or any(formula not in FORMULAS for formula in formulas)
                    or len(set(formulas)) != len(formulas)):
                raise ValueError(f'Choose distinct product formulas for {method} from {FORMULAS}')
        if 'K' in values:
            order = values['K']
            if isinstance(order, list) and len(order) == 1:
                order = order[0]
            if type(order) is not int or order != 2:
                raise ValueError('New PR-DF searches use K=2')
        result['methods'][method].update(deepcopy(values))

    if pr := result['methods'].get('PR_DF'):
        available = provider_taylor_orders(contract or {})
        if available is not None and 2 not in available:
            raise ValueError('The fixed PR-DF provider does not support K=2')
        pr['K'] = 2

    shots = result['scaled_shots']
    if 'adaptive_boundaries' in shots:
        shots.setdefault('adaptive_bounds', shots.pop('adaptive_boundaries'))
    shots.setdefault('adaptive_bounds', True)
    if 'scaled_shots' in choices:
        shot_choices = choices['scaled_shots']
        if not isinstance(shot_choices, dict) or set(shot_choices) - {'grid', 'adaptive_bounds', 'compare_paper'}:
            raise ValueError('scaled_shots accepts grid, adaptive_bounds and compare_paper')
        if 'grid' in shot_choices:
            grid = shot_choices['grid']
            if not isinstance(grid, dict) or set(grid) - scaled.DEFAULT['grid'].keys():
                raise ValueError('Use min_k, max_k and divisor to select the shot grid')
            shots['grid'] = dict(shots.get('grid', scaled.DEFAULT['grid']), **grid)
        shots.update({name: value for name, value in shot_choices.items() if name != 'grid'})
    scaled.settings(dict(result['scaled_shots'], M=result.get('horizons', [result['M']])))
    _apply_step_cap(result)
    return result
