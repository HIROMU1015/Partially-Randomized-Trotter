"""Select a Q3 evaluator by allocation workload, independently of molecule."""

ADAPTIVE = 'ADAPTIVE_COUNT_SUPPORT_V1'
BOUNDED = 'ADAPTIVE_BOUNDED_COUNT_SUPPORT_V2'
EXPLORATORY_RAW_RECIPE = 'H4_PR_DF_EXPLORATORY_RAW_V1'
EXPLORATORY_PF_RECIPE = 'H4_PF_EXPLORATORY_RAW_V1'
EXPLORATORY_SIGNAL_RECIPES = {'pr_df_signal_recipe': EXPLORATORY_RAW_RECIPE,
                              'pf_signal_recipe': EXPLORATORY_PF_RECIPE}
# Use the existing finite-support cell budget and adopted count evaluator's
# pair budgets as switching points, not as scientific shot limits.
ROUND_WORK = 16384
VERIFICATION_WORK = 55043173
TRANSITION_WORK = 141559036


def valid_raw_mean(mean):
    """Check the two binary64 measurement means before building count laws."""
    return (isinstance(mean, dict) and set(mean) == {'real', 'imag'}
            and all(type(value) in (int, float) and -1 <= value <= 1 for value in mean.values()))


def signal_recipe(contract, method):
    if method == 'PR_DF':
        return contract.get('pr_df_signal_recipe')
    if method in ('FULL_PF', 'TRUNCATED_PF'):
        return contract.get('pf_signal_recipe')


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
