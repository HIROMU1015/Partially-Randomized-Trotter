"""Synthetic output circuits only. No molecular inputs or transpilation."""
import random

import pytest
from qiskit import QuantumCircuit
from qiskit.circuit import Gate

from trotterlib import rte_compiled_cost as costs


def reference(qc):
    return (costs._filtered_depth(qc, "rz"), costs._filtered_depth(qc, "cx"),
            qc.depth(), qc.size())


@pytest.mark.parametrize("width", [0, 1, 3, 12])
def test_output_counts(width):
    qc = QuantumCircuit(width, min(width, 2))
    assert costs._merged_depths_and_size(qc) == (0, 0, 0, 0)
    if not width:
        return
    rng = random.Random(17)
    for _ in range(250):
        a = rng.randrange(width)
        gate = rng.choice(["x", "sx", "rz", "measure"] + (["cx"] if width > 1 else []))
        if gate == "cx":
            qc.cx(a, (a + 1) % width)
        elif gate == "measure":
            qc.measure(a, rng.randrange(qc.num_clbits))
        elif gate == "rz":
            qc.rz(0.5, a)
        else:
            getattr(qc, gate)(a)
    assert costs._merged_depths_and_size(qc) == reference(qc)


@pytest.mark.parametrize("op", ["barrier", "h", "reset", "conditional", "custom"])
def test_whole_circuit_fallback(op, caplog):
    qc = QuantumCircuit(3, 1)
    qc.rz(0.25, 0)
    qc.cx(0, 1)
    if op == "custom":
        qc.append(Gate("cx", 1, []), [0])
    elif op == "conditional":
        qc.x(1).c_if(qc.cregs[0], 1)
    else:
        getattr(qc, op)(0)
    qc.measure(1, 0)
    assert costs._depths_and_size(qc) == reference(qc)
    assert caplog.messages.count("Qiskit depth/size fallback count=1") == 1
