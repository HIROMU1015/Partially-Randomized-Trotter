"""Fixed 10 epsilon truncation exclusions for chemical-accuracy B0I searches."""
from decimal import Decimal
from .rpe_phase2_b0i import EXCLUDED

# 2026-12-18 replay, H4 snapshot 12219b7d14dc. Opt in per planner.
CHEMICAL_B0I_EXCLUDED = {'H4': frozenset(range(7))}
CHEMICAL_B0I_EXCLUDED.update((mol, frozenset(prefixes))
                             for (mol, _), prefixes in EXCLUDED.items())


def excluded_b0i_ids(cases, molecule, epsilon):
    from .rpe_scaled_shots import EPSILON
    prefixes = CHEMICAL_B0I_EXCLUDED.get(molecule)
    if not prefixes or Decimal(str(epsilon)) != Decimal(EPSILON):
        return set()
    return {cid for cid, case in cases.items()
            if case['method'] == 'TRUNCATED_PF' and case['prefix'] in prefixes}
