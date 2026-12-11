"""Fixed controlled-ZZ lowering for new scoped PR-DF price observations."""
from contextlib import contextmanager
from fractions import Fraction
import hashlib
import math
import struct
import sys
from unittest.mock import patch


CONTROLLED_ZZ = 'CONTROLLED_ZZ_CX_CRZ_CX_V1'
ARCHIVED_H4_PRICE_PROVIDER_SHA256 = '92d0158ccfd3103550df9b8562038ec7ddbc789ace09403eb14c795d80e5754d'


# The H4 DF10 tail reconstruction has 8 eigenvalues and up to 360 Z/ZZ
# coefficients. Two binary64 reconstructions have an estimated relative
# error below 7.2e-13 here. The closest different saved total phases differ
# by 5.3e-6 relatively. Keep the previous absolute allowance near zero.
PRICE_RELATIVE_ROUNDOFF = Fraction('1e-12')
PRICE_ABSOLUTE_FLOOR = Fraction('1e-16')
PRICE_ROUNDOFF_POLICY = 'RELATIVE_ROUNDOFF_1E-12_ABS_FLOOR_1E-16'


def _price_fraction(value):
    if isinstance(value, dict):
        n, d = value['numerator'], value['denominator']
        return Fraction(int(n) if isinstance(n, str) else n, int(d) if isinstance(d, str) else d)
    return Fraction(value)


def within_price_roundoff(left, right):
    """Compare independently reconstructed price inputs, including rational receipts."""
    try:
        a, b = _price_fraction(left), _price_fraction(right)
    except (ArithmeticError, KeyError, TypeError, ValueError):
        return False
    return abs(a - b) <= max(PRICE_ABSOLUTE_FLOOR, PRICE_RELATIVE_ROUNDOFF * max(abs(a), abs(b)))


def require_tail_lambda(saved, observed, *, reason, allow_roundoff=False):
    """Saved metadata uses binary64 identity. Rebuilt tails use the price tolerance."""
    if allow_roundoff and within_price_roundoff(saved, observed):
        return
    def binary64(value):
        return float(_price_fraction(value)) if isinstance(value, dict) else float(value)
    a, b = binary64(saved), binary64(observed)
    if not allow_roundoff and math.isfinite(a) and a.hex() == b.hex():
        return
    def bits(value):
        return struct.unpack('>Q', struct.pack('>d', value))[0]
    distance = abs(bits(a) - bits(b)) if a >= 0 and b >= 0 else None
    policy = PRICE_ROUNDOFF_POLICY if allow_roundoff else 'EXACT_BINARY64'
    raise ValueError(f'{reason}: saved={a.hex()}, observed={b.hex()}, positive_ulp_distance={distance}, policy={policy}')


def price_fixed_pr(state, cell, index, cohort, *, native_price, lowering):
    """Validate the rebuilt tail and pass the fixed scalar to the compiler."""
    prefix = cell['prefix']
    prep = state.preparations[prefix]
    saved = state.tails[str(prefix)]
    require_tail_lambda(saved['lambda_R'], prep.rte_preparation.symbolic_tail.lambda_r,
                        reason='Native H4 tail differs from the fixed signal/price input', allow_roundoff=True)
    tail = saved['scalar']
    if not within_price_roundoff(tail, prep.extracted_identity_coefficient):
        raise ValueError(f'Native H4 tail scalar differs from the fixed phase input: saved={float(tail).hex()}, '
                         f'observed={float(prep.extracted_identity_coefficient).hex()}, policy={PRICE_ROUNDOFF_POLICY}')
    with lowering:
        receipt = native_price(state, cell, index, cohort, state.ham.constant + tail)
    return dict(receipt, price_input_source=state.prices[str(prefix)])


def selected(plan):
    value = plan.get('pr_df_price_lowering')
    if value not in (None, CONTROLLED_ZZ):
        raise ValueError('Unknown scoped PR-DF price lowering')
    return value


def exploratory_plan(plan):
    if selected(plan):
        return plan
    owner = plan['owner']
    revised = hashlib.sha256(f'{owner}:{CONTROLLED_ZZ}'.encode()).hexdigest()
    # Keep the original path seeds and separate receipt ownership so that old
    # circuit prices cannot enter a fit with the new observations.
    return dict(plan, owner='HCHAIN_ZZ_'+revised[:24], pr_df_price_lowering=CONTROLLED_ZZ,
                price_cohort=plan.get('price_cohort', 'H6_SCOPE_'+owner),
                terminal_shot_floor=True, refine_price_uncertainty=True, matched_pr_all_formulas=True)


@contextmanager
def controlled_zz(circuits):
    from qiskit.circuit.library import CRZGate

    original = circuits.QiskitDFRTEEventCircuitBuilder

    class ControlledZZBuilder(original):
        @staticmethod
        def _append_central_application(circuit, event, application, *, controlled, ancilla_qubit):
            support = application.diagonal_pauli_support
            if controlled and application.role == 'rotation' and support is not None and len(support) == 2:
                s0, s1 = support
                circuit.cx(s0, s1)
                circuit.append(CRZGate(2.0 * event.unsigned_rotation_angle), [ancilla_qubit, s1])
                circuit.cx(s0, s1)
                return 0.0
            return original._append_central_application(circuit, event, application,
                                                        controlled=controlled, ancilla_qubit=ancilla_qubit)

    with patch.object(circuits, 'QiskitDFRTEEventCircuitBuilder', ControlledZZBuilder):
        yield


@contextmanager
def price_context(plan, provider, state, cell):
    if cell['method'] != 'PR' or not (lowering := selected(plan)):
        yield None
        return
    # The new H4 provider applies this helper when it builds its lazy circuit
    # pieces. H2 and the fixed H6/H8 providers have prepared pieces at startup.
    if getattr(provider, 'PR_DF_PRICE_LOWERING', None) == lowering:
        yield lowering
        return
    pieces = state.pieces[cell['prefix']]
    circuits = sys.modules[type(pieces).__module__]
    with controlled_zz(circuits):
        yield lowering
