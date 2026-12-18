from trottertracks.rpe_phase2_b0i import EXCLUDED, excluded_prefixes


def test_b0i_only_on_fixed_chemical_plans():
    for (mol, plan), ids in EXCLUDED.items():
        run = dict(molecule=mol, fixed_plan_sha256=plan)
        assert list(excluded_prefixes(run, '0.0015936001019904')) == list(range(11 if mol=='H6' else 15))
        assert not excluded_prefixes(run, '0.00015936001019904')
        assert not excluded_prefixes(dict(run, fixed_plan_sha256='another'), '0.0015936001019904')
