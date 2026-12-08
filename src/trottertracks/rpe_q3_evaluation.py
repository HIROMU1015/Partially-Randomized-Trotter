"""Select a Q3 evaluator by allocation workload, independently of molecule."""
from fractions import Fraction
import math

ADAPTIVE = 'ADAPTIVE_COUNT_SUPPORT_V1'
BOUNDED = 'ADAPTIVE_BOUNDED_COUNT_SUPPORT_V2'
EXPLORATORY_RAW_RECIPE = 'H4_PR_DF_EXPLORATORY_RAW_V1'
EXPLORATORY_PF_RECIPE = 'H4_PF_EXPLORATORY_RAW_V1'
EXPLORATORY_SIGNAL_RECIPES = {'pr_df_signal_recipe': EXPLORATORY_RAW_RECIPE,
                              'pf_signal_recipe': EXPLORATORY_PF_RECIPE}
FIXED_RAW_TAYLOR_ORDERS = (2, 4, 6)
M13_RISK = dict(commit='89fcde14f6ac5f4b97be234f9b0822091e7d9ac7',
                path='src/trottertracks/rpe_deterministic_risk.py',
                sha256='153f131b76aed35a0043eb60825b89fb62b6fcc616254d56b7a817712a376df3')
M12_RISK_SHA256 = 'af472d0fdcc0bf797a2815e7d9a6b789b15be9c0e9285a89105109565e160091'
# Use the existing finite-support cell budget and adopted count evaluator's
# pair budgets as switching points, not as scientific shot limits.
ROUND_WORK = 16384
VERIFICATION_WORK = 55043173
TRANSITION_WORK = 141559036

# Absolute allowance for numerical agreement in the optimizer. Compare exact
# rational endpoints without a float conversion, including saved Q3 bounds.
ABSOLUTE_ROUNDOFF = Fraction('1e-16')
RAW_MEAN_LIMIT = math.nextafter(1., math.inf)


def within_roundoff(left, right):
    def exact(value):
        if isinstance(value, dict):
            numerator, denominator = value['numerator'], value['denominator']
            return Fraction(int(numerator) if isinstance(numerator, str) else numerator,
                            int(denominator) if isinstance(denominator, str) else denominator)
        return Fraction(value)

    try:
        return abs(exact(left) - exact(right)) <= ABSOLUTE_ROUNDOFF
    except (KeyError, TypeError, ValueError, ArithmeticError):
        return False


def same_q3_bounds(left, right):
    """Compare separate, validated results for the same Q3 input."""
    return left['status'] == right['status'] and all(
        within_roundoff(left[key], right[key]) for key in ('MSE_lower', 'MSE_upper'))


def valid_raw_mean(mean):
    """Allow the first binary64 value outside either physical endpoint."""
    return (isinstance(mean, dict) and set(mean) == {'real', 'imag'}
            and all(type(value) in (int, float) and -RAW_MEAN_LIMIT <= value <= RAW_MEAN_LIMIT
                    for value in mean.values()))


def bounded_raw_mean(mean):
    """Use physical probabilities while retaining the original signal evidence."""
    if not valid_raw_mean(mean):
        raise ValueError('Invalid binary64 raw measurement mean')
    if all(-1 <= value <= 1 for value in mean.values()):
        return mean
    return {axis: min(1., max(-1., value)) for axis, value in mean.items()}


def bounded_signal_row(row):
    signal = row['signal']
    raw = bounded_raw_mean(signal['raw'])
    return row if raw is signal['raw'] else dict(row, signal=dict(signal, raw=raw))


def bind_scoped_roundoff(adapter):
    """Use the shared endpoint policy in an older scoped adapter process."""
    read_inputs = adapter.get('request_inputs')
    if not callable(read_inputs) or hasattr(adapter.get('EVALUATION'), 'bounded_raw_mean'):
        return False
    if callable(adapter.get('validate_raw_mean')):
        def request_inputs(*args, **kwargs):
            name, rows, *facts = read_inputs(*args, **kwargs)
            return name, [bounded_signal_row(row) for row in rows], *facts

        # Only the rows returned for evaluation use physical endpoints.
        adapter['validate_raw_mean'] = bounded_raw_mean
    elif 'METHOD_LABELS' in adapter and 'json' in adapter:
        original_json = adapter['json']

        def request_inputs(request):
            from hashlib import sha256
            from types import SimpleNamespace

            packet = request['route']['configurations'][request['configuration_id']]['signal_packet']
            inline = packet.get('json')
            encoded = inline.encode('utf-8') if inline is not None else None
            method = adapter['METHOD_LABELS'][request['method']]

            def loads(raw, *args, **kwargs):
                document = original_json.loads(raw, *args, **kwargs)
                if (raw is inline or raw == encoded or (inline is None and isinstance(raw, bytes)
                                                       and sha256(raw).hexdigest() == packet['sha256'])):
                    rows = document['methods'][method]
                    document['methods'][method] = [bounded_signal_row(row) for row in rows]
                return document

            # This older reader verifies the original bytes, then decodes the
            # packet and checks the interval in the same function.
            adapter['json'] = SimpleNamespace(**{**vars(original_json), 'loads': loads})
            try:
                return read_inputs(request)
            finally:
                adapter['json'] = original_json
    else:
        return False
    adapter['request_inputs'] = request_inputs
    return True


def validate_prepared_signal(value, cell):
    if value.get('candidate') != cell:
        raise ValueError('Scoped signal receipt differs from the selected round')
    signal = value.get('signal')
    if not isinstance(signal, dict) or not valid_raw_mean(signal.get('raw')):
        raise ValueError('RAW_OUTCOME_RANGE')


def signal_recipe(contract, method):
    if method == 'PR_DF':
        return contract.get('pr_df_signal_recipe')
    if method in ('FULL_PF', 'TRUNCATED_PF'):
        return contract.get('pf_signal_recipe')


def archived_provider_contract(binding):
    """Adapt the two published bindings that predate provider declarations."""
    identity = binding.get('system'), binding.get('rank')
    if identity not in (('H6', 19), ('H8', 28)):
        return None
    return dict(system=identity[0], rank=identity[1], packages={'qiskit': '1.3.0', 'numpy': '1.26.4'},
                startup_imports=['matplotlib.pyplot', 'openfermionpyscf'])


def provider_taylor_orders(contract):
    orders = contract.get('pr_df_taylor_orders')
    if 'pr_df_taylor_orders' in contract:
        if (not isinstance(orders, list) or not orders or any(type(k) is not int or k < 0 or k % 2 for k in orders)
                or len(set(orders)) != len(orders)):
            raise ValueError('Invalid fixed provider Taylor orders')
        return orders
    if contract.get('pr_df_signal_recipe') == EXPLORATORY_RAW_RECIPE:
        return FIXED_RAW_TAYLOR_ORDERS
    return None


def compatible_provider_contract(binding, previous, current):
    """Compare a fixed declaration with its exact pre-declaration form."""
    if previous == current:
        return True
    if current is None:
        return False
    if previous is None:
        return current == archived_provider_contract(binding)
    orders = provider_taylor_orders(previous)
    return ('pr_df_taylor_orders' not in previous and orders is not None
            and current == dict(previous, pr_df_taylor_orders=list(orders)))


def scoped_horizon(M, contract):
    return type(M) is int and (0 <= M <= 12 or M == 13 and contract.get('horizon_risk_source') == M13_RISK)


def terminal_shot_minimum(M, h, epsilon, mean):
    """Necessary symmetric count for the fixed scoped total decoder.

    The perpendicular component of the terminal pair has second moment
    at least (1-|xy|)/N. Its squared norm is at most two, and a zero pair
    has zero perpendicular component even if the decoder holds its phase.
    Allow the scoped decoder's 1e-12 rad per-step envelope, plus count-to-phase
    and final energy rounding, before comparing the resulting RMS bound.
    """
    if not 0 <= M <= 12 or not valid_raw_mean(mean):
        return 1
    mean = bounded_raw_mean(mean)
    h, epsilon = Fraction(h), Fraction(epsilon)
    scale = 1 << M
    # Work in the terminal phase units. Wrapping to any branch does not
    # change the sine of the true terminal phase error in exact arithmetic.
    margin = scale * (h * epsilon + Fraction(M + 2, 10**12))
    if margin >= Fraction(1, 2):
        return 1
    energy_noise = min(Fraction(1, 2), 1 - abs(Fraction(mean['real']) * Fraction(mean['imag'])))
    return max(1, math.ceil(energy_noise / (2 * margin**2)))


def fixed_m13_bound(risk, view):
    """Reuse the published 14-round bound with the baseline risk's globals."""
    import ast
    import hashlib
    from pathlib import Path
    import subprocess

    if hashlib.sha256(Path(risk.__file__).read_bytes()).hexdigest() != M12_RISK_SHA256:
        raise ValueError('M=13 requires the validated fixed baseline risk module')
    view = Path(view).resolve()
    if subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=view, text=True).strip() != M13_RISK['commit']:
        raise ValueError('M=13 fixed risk SOURCE HEAD differs')
    path = view / M13_RISK['path']
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != M13_RISK['sha256']:
        raise ValueError('M=13 fixed risk SOURCE bytes differ')
    function, = [node for node in ast.parse(raw).body
                 if isinstance(node, ast.FunctionDef) and node.name == '_bound']
    scope = dict(risk._bound.__globals__)
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(path), 'exec'), scope)
    return scope['_bound']


def policy(value):
    if value not in (None, ADAPTIVE, BOUNDED):
        raise ValueError('Unknown Q3 evaluation policy')
    return value


def request_policy(request):
    return policy((request.get('execution_profile') or {}).get('q3_evaluation_policy'))


def count_bounds(shots, frontier=8192):
    cells = [(row['N_X'] + 1) * (row['N_Y'] + 1) for row in shots]
    states = min(cells[0], frontier)
    transitions = cells[0]
    for cells_in_round in cells[1:]:
        transitions += states * cells_in_round
        states = min(frontier, states * cells_in_round)
    return dict(maximum_round_outcomes=max(cells),
                verification_pairs_upper=sum(left * right for left, right in zip(cells, cells[1:])),
                transition_pairs_upper=transitions)


def large_workload(bounds):
    return (bounds['maximum_round_outcomes'] > ROUND_WORK
            or bounds['verification_pairs_upper'] > VERIFICATION_WORK
            or bounds['transition_pairs_upper'] > TRANSITION_WORK)


def use_finite_support(shots, kernel, *, frontier=8192):
    return large_workload(count_bounds(shots, frontier)) and kernel.supports(shots)


def count_options(options, bounds):
    """Size the count limits without altering the fixed loss or decoder."""
    return dict(options, maximum_round_outcomes=bounds['maximum_round_outcomes'],
                maximum_verification_pairs=max(1, bounds['verification_pairs_upper']),
                total_state_refinement=dict(options['total_state_refinement'],
                                            maximum_transition_pairs=bounds['transition_pairs_upper']))
