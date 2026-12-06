"""Fixed controlled-ZZ lowering for new scoped PR-DF price observations."""
from contextlib import contextmanager
import hashlib
import sys
from unittest.mock import patch


CONTROLLED_ZZ = 'CONTROLLED_ZZ_CX_CRZ_CX_V1'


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
