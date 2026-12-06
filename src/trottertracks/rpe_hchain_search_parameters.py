"""Apply shared search choices while preparing a new fixed H-chain PLAN."""
from copy import deepcopy

from . import rpe_scaled_shots as scaled
from .rpe_q3_evaluation import scoped_horizon


FORMULAS = ('2nd', '4th', '4th(m5_best)')


def plan_choices(choices):
    """Split a requested range into fixed single-horizon PLAN inputs."""
    if not isinstance(choices, dict):
        raise ValueError('Search parameters must be a JSON object')
    horizons = choices.get('M')
    if not isinstance(horizons, list):
        return [(None, choices)]
    if (not horizons or any(type(m) is not int or m < 0 for m in horizons)
            or len(set(horizons)) != len(horizons)):
        raise ValueError('M must list distinct nonnegative integer horizons')
    return [(f'M{m}', dict(choices, M=m)) for m in sorted(horizons)]


def configure(scope, choices, *, contract=None):
    if not isinstance(choices, dict) or set(choices) - {'M', 'methods', 'scaled_shots'}:
        raise ValueError('Search parameters accept M, methods and scaled_shots')
    result = deepcopy(scope)
    if 'M' in choices:
        horizon = choices['M']
        if not scoped_horizon(horizon, contract or {}) or (scope['system'] == 'H2' and horizon == 0):
            raise ValueError(f'Unsupported M={horizon!r} for this fixed {scope["system"]} evaluator')
        result['M'] = horizon
        result['calibration_max_m'] = min(horizon, result['calibration_max_m'])
        if 'M' in result['scaled_shots']:
            result['scaled_shots']['M'] = [horizon]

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
            orders = order if isinstance(order, list) else [order]
            if (not orders or any(type(k) is not int or k < 0 or k % 2 for k in orders)
                    or len(set(orders)) != len(orders)):
                raise ValueError('PR-DF K must be a nonnegative even integer or a list of distinct such integers')
            if scope['system'] == 'H4' and any(k not in (2, 4, 6) for k in orders):
                raise ValueError('The H4 scoped PR-DF provider supports K=2, 4, 6')
        result['methods'][method].update(deepcopy(values))

    if 'scaled_shots' in choices:
        shot_choices = choices['scaled_shots']
        if not isinstance(shot_choices, dict) or set(shot_choices) - {'grid', 'adaptive_bounds', 'compare_paper'}:
            raise ValueError('scaled_shots accepts grid, adaptive_bounds and compare_paper')
        shots = result['scaled_shots']
        if 'grid' in shot_choices:
            grid = shot_choices['grid']
            if not isinstance(grid, dict) or set(grid) - scaled.DEFAULT['grid'].keys():
                raise ValueError('Use min_k, max_k and divisor to select the shot grid')
            shots['grid'] = dict(shots.get('grid', scaled.DEFAULT['grid']), **grid)
            # A supplied range is a fixed grid unless extension is selected.
            shots.pop('adaptive_boundaries', None)
            shots['adaptive_bounds'] = False
        if 'adaptive_bounds' in shot_choices:
            shots.pop('adaptive_boundaries', None)
        shots.update({name: value for name, value in shot_choices.items() if name != 'grid'})
    scaled.settings(dict(result['scaled_shots'], M=[result['M']]))
    return result
