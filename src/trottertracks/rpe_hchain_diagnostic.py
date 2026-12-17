"""Resource choice for the neighbor bias diagnostic, shared by planner and Q3."""


def diagnostic_resources(case):
    if (case['method'] == 'TRUNCATED_PF' and case['formula'] == '2nd'
            and case['rounds'][0]['system'] in ('H4', 'H6')):
        # H4 #73594 peak rounded to 16.5 GiB, scaled by #50735's PSS ratio.
        return 8, (33 * 2**29 * 273 + 189) // 190
    return 1, 10 * 2**30
