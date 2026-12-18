from trottertracks.rpe_hchain_b0i import CHEMICAL_B0I_EXCLUDED, excluded_b0i_ids
from trottertracks.rpe_scaled_shots import EPSILON


def test_h4_b0i_chemical_scope_and_rollback(monkeypatch):
    cases = {(m, f, p): dict(method=m, formula=f, prefix=p)
             for m in ('TRUNCATED_PF', 'PR_DF', 'FULL_PF')
             for f in ('2nd', '4th', '4th(m5_best)') for p in range(10)}
    assert excluded_b0i_ids(cases, 'H4', EPSILON) == {
        key for key in cases if key[0] == 'TRUNCATED_PF' and key[2] <= 6}
    assert not excluded_b0i_ids(cases, 'H2', EPSILON)
    assert not excluded_b0i_ids(cases, 'H4', '0.00015936001019904')
    monkeypatch.setitem(CHEMICAL_B0I_EXCLUDED, 'H4', frozenset())
    assert not excluded_b0i_ids(cases, 'H4', EPSILON)
