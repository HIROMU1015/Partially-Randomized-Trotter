import gzip
from types import SimpleNamespace

import pytest

import rpe_hchain_q3 as q3


def test_fixed_h6_gzip_proof_preserves_original_bytes_and_collect(tmp_path, monkeypatch):
    request = {"request_id": "fixture", "route": {"view": str(tmp_path)}}
    source = {"fixture": True}
    identity = {"rounds": 1, "label": "H6 artificial π"}
    method = "PR-DF"
    result = {
        "method": method,
        "status": "MODEL_BOUND_MEETS_ADOPTED_THRESHOLD",
        "MSE_lower": {"numerator": 0, "denominator": 1},
        "MSE_upper": {"numerator": 0, "denominator": 1},
        "proof_fixture": [-0.0, 10 ** 200, "π"],
    }
    monkeypatch.setattr(q3, "request_inputs", lambda _: (method, (), (), 0, 0, source, identity))
    monkeypatch.setattr(q3, "compute", lambda _: result)
    monkeypatch.setattr(q3, "subprocess", SimpleNamespace(
        check_output=lambda *args, **kwargs: q3.RISK_COMMIT + "\n",
        run=lambda *args, **kwargs: SimpleNamespace(returncode=0),
    ))
    monkeypatch.setattr(q3.sys, "path", q3.sys.path.copy())
    requested_gzip = dict(request, hchain_proof_storage="GZIP_JSON_V1")
    raw, compressed = tmp_path / "raw", tmp_path / "compressed"
    raw.mkdir()
    compressed.mkdir()

    assert q3.run(request, raw, "execute") == 0
    assert q3.run(requested_gzip, compressed, "execute") == 0
    raw_proof = raw / "HCHAIN_RESULT.json"
    compressed_proof = compressed / "HCHAIN_RESULT.json.gz"
    assert gzip.decompress(compressed_proof.read_bytes()) == raw_proof.read_bytes()
    assert not (compressed / raw_proof.name).exists()
    outcome = (raw / "OUTCOME.json").read_bytes()
    assert (compressed / "OUTCOME.json").read_bytes() == outcome

    # Collection may recover a published proof whose receipt was interrupted.
    # A legacy attempt can have the gzip request without a gzip file.
    monkeypatch.setattr(q3, "compute", lambda _: pytest.fail("Collect ran the evaluator"))
    for output in (raw, compressed):
        receipt = output / "OUTCOME.json"
        receipt.unlink()
        assert q3.run(requested_gzip, output, "collect") == 0
        assert receipt.read_bytes() == outcome
        assert q3.run(requested_gzip, output, "collect") == 0
        assert receipt.read_bytes() == outcome

    # Prefer the requested proof when both paths exist. Damage is not masked by
    # a legacy duplicate.
    (compressed / raw_proof.name).write_bytes(raw_proof.read_bytes())
    compressed_proof.write_bytes(b"bad gzip")
    with pytest.raises(gzip.BadGzipFile):
        q3.run(requested_gzip, compressed, "collect")
    assert (compressed / "OUTCOME.json").read_bytes() == outcome
