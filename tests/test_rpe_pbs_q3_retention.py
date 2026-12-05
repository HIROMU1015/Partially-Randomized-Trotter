from pathlib import Path

import pytest

from trottertracks.rpe_q3_coordinator import staged_result_digest, verified_staged_result
from trottertracks.rpe_q3_retention import archive_accepted_proof, retained_proof, restore_proof


@pytest.mark.parametrize('name', ['RESULT.json', 'HCHAIN_RESULT.json'])
def test_retained_q3_proof_preserves_transfer_and_restores_legacy_names(tmp_path, name):
    part = tmp_path/'part'
    jid = 'a'*20
    attempt = 'b'*32
    stage = part/'distributed/transfers'/jid/attempt
    job = part/'jobs/FULL_PF'/jid
    worker = part/'worker'/jid/attempt
    relative = Path(jid)/name if name == 'RESULT.json' else Path(name)
    source = stage/relative
    source.parent.mkdir(parents=True)
    original = b'{"proof":'+b'[123456,123456],' * 10000+b'[]}'
    source.write_bytes(original)
    source.chmod(0o440)
    for alias in (job/relative, worker/relative):
        alias.parent.mkdir(parents=True)
        alias.hardlink_to(source)
    outcome = stage/'OUTCOME.json'
    outcome.write_bytes(b'{"status":"PASS"}\n')
    completion = staged_result_digest({relative.as_posix(): source, 'OUTCOME.json': outcome})
    assert verified_staged_result(stage, job, completion)

    external = tmp_path/'external.json'
    external.hardlink_to(source)
    with pytest.raises(ValueError, match='outside the verified archive scope'):
        archive_accepted_proof(stage, job, completion)
    assert source.exists()
    external.unlink()

    assert archive_accepted_proof(stage, job, completion) > 0
    proof = retained_proof(stage, job)
    assert all(not p.exists() for p in proof.paths)
    assert verified_staged_result(stage, job, completion)
    assert archive_accepted_proof(stage, job, completion) == 0

    assert restore_proof(proof) == 3
    assert all(p.samefile(source) and p.read_bytes()==original and p.stat().st_mode & 0o777 == 0o440
               for p in proof.paths)
    assert verified_staged_result(stage, job, completion)
    assert archive_accepted_proof(stage, job, completion) > 0
    proof.blob.write_bytes(b'corrupt')
    with pytest.raises(OSError):
        verified_staged_result(stage, job, completion)
