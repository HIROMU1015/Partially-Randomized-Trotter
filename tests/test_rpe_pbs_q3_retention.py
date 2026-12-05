import json
from pathlib import Path
import sqlite3

import pytest

from trottertracks.rpe_pbs_offline import OfflineSearch
from trottertracks.rpe_q3_coordinator import digest, staged_result_digest, verified_staged_result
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


@pytest.mark.parametrize('damage', ['truncated_footer', 'invalid_deflate'])
def test_pbs_export_defers_damaged_archive_and_publishes_intact_result(tmp_path, damage):
    part = tmp_path/'part'
    attempt = 'b'*32
    rows = []
    archives = []
    for jid in ('1'*20, '2'*20):
        stage = part/'distributed/transfers'/jid/attempt
        job = part/'jobs/FULL_PF'/jid
        worker = part/'worker'/jid/attempt
        for directory in (stage, job, worker):
            directory.mkdir(parents=True)
        request = {'request_id': jid}
        (job/'REQUEST.json').write_text(json.dumps(request))
        for name, value in (('OUTCOME.json', {'status': 'ARTIFICIAL'}),
                            ('PROCESS_RETURN.json', {'returncode': 0, 'signal': None})):
            (stage/name).write_text(json.dumps(value))
            (job/name).hardlink_to(stage/name)
        raw = stage/'HCHAIN_RESULT.json'
        raw.write_bytes(b'{"proof":[' + b'0,'*64000 + b'0]}')
        for directory in (job, worker):
            (directory/raw.name).hardlink_to(raw)
        completion = staged_result_digest({path.name: path for path in stage.iterdir()})
        rows.append(('FULL_PF', jid, 'ACCEPTED', attempt, completion, digest(request), '{}'))
        assert archive_accepted_proof(stage, job, completion) > 0
        archives.append(retained_proof(stage, job).blob)

    with sqlite3.connect(part/'distributed/QUEUE.sqlite3') as db:
        db.execute('CREATE TABLE jobs(method,job_id,state,attempt_id,completion_sha256,request_sha256,detail)')
        db.execute('CREATE TABLE events(sequence,job_id,event,detail)')
        db.executemany('INSERT INTO jobs VALUES(?,?,?,?,?,?,?)', rows)

    damaged = archives[0]
    original = damaged.read_bytes()
    if damage == 'truncated_footer':
        damaged.write_bytes(original[:-8])
    else:
        # Block type 3 is invalid in DEFLATE. Preserve the gzip header.
        damaged.write_bytes(original[:10] + b'\x07' + original[11:])

    search = object.__new__(OfflineSearch)
    search.plan = {'schema': 'RPE_PBS_OFFLINE_PLAN_V2'}
    search.directory = tmp_path/'export'
    search.independent = True
    search.revision = 0
    manifest = search.directory/'RESULTS.json'
    assert search.export(part) == 1
    assert set(json.loads(manifest.read_text())) == {'FULL_PF/' + rows[1][1]}
    assert search._delta_export_pending[part.name] == 1

    damaged.write_bytes(original)
    assert search.export(part) == 1
    assert set(json.loads(manifest.read_text())) == {'FULL_PF/' + row[1] for row in rows}
    assert search._delta_export_pending[part.name] == 0
