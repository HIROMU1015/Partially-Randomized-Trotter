from trottertracks.rpe_hchain_diagnostic import diagnostic_resources


def test_neighbor_resources():
    case = dict(method='TRUNCATED_PF', formula='2nd', rounds=[dict(system='H4')])
    cpu, memory = diagnostic_resources(case)
    assert type(cpu) is int and cpu == 8
    assert 23.70 < memory / 2**30 < 23.71 and 2 * memory <= 48 * 2**30
    assert diagnostic_resources(dict(case, rounds=[dict(system='H6')])) == (cpu, memory)
    for other in (dict(method='PR_DF'), dict(method='FULL_PF'), dict(formula='4th'),
                  dict(formula='4th(m5_best)'), dict(rounds=[dict(system='H8')])):
        assert diagnostic_resources(dict(case, **other)) == (1, 10 * 2**30)
