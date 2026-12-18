"""Chemical-accuracy B0I prefixes with |offset| > 10 epsilon on the fixed plans."""

# Input snapshots (SHA-256), from the saved zero-step offsets.
# H6 99440a59d903dfd6330e786d84a956f1dd8a687a592295a1cd771c839769b005
# H8 d4c4346127e97c241439ae1c4ae010962b0456b19f461cfd3d9b06e7d4a50955
EXCLUDED = {
    ('H6', '831d46c41932a9d5d4de9d8f28456cddb6f769b14aa8ace3186082bce3a4e549'): range(11),
    ('H8', '6226651f610993a40e00df95c4c0478d3f38f2775da986c531e7c8810fdef4f1'): range(15),
}


def excluded_prefixes(run, epsilon):
    from fractions import Fraction
    if epsilon is None or Fraction(epsilon) != Fraction('0.00159360010199040'):
        return ()
    return EXCLUDED.get((run.get('molecule'), run.get('fixed_plan_sha256')), ())
