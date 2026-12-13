import gzip
import fcntl
import json
import os
from pathlib import Path
import shutil
import sqlite3
from types import SimpleNamespace

import pytest

from compact_rpe_pbs_q3_results import run as compact
from rpe_hchain_pbs_history import TransferValidationCache
from rpe_hchain_q3 import write_compressed_proof
from trottertracks import rpe_q3_coordinator, rpe_q3_retention
from trottertracks.rpe_pbs_offline import OfflineSearch
from trottertracks.rpe_q3_coordinator import digest, staged_result_digest, verified_staged_result
from trottertracks.rpe_q3_retention import archive_accepted_proof, retained_proofs, restore_proof


@pytest.mark.parametrize('name', ['RESULT.json', 'FINITE_SUPPORT.json'])
def test_pack_collected_proof_before_transfer(tmp_path, name):
    from trottertracks.rpe_q3_evidence import ValidatorDirectory

    proof = tmp_path/name
    raw = b'{"samples":[' + b'0,'*100_000 + b'0]}\n'
    proof.write_bytes(raw)
    outside = tmp_path/'another-result'
    os.link(proof, outside)
    assert not rpe_q3_retention.compress_collected_proof(tmp_path)
    assert proof.read_bytes() == raw
    outside.unlink()

    assert rpe_q3_retention.compress_collected_proof(tmp_path)
    assert not proof.exists()
    assert (ValidatorDirectory(tmp_path)/name).read_text().encode() == raw
    assert not rpe_q3_retention.compress_collected_proof(tmp_path)


def test_gzip_allocation_is_measured_after_releasing_reserved_blocks(tmp_path, monkeypatch):
    original = tmp_path/'HCHAIN_RESULT.json'
    original.write_bytes(b'{"proof":[' + b'0,'*100000 + b'0]}')
    archive = tmp_path/'proof.gz'
    reserved = original.stat().st_blocks + 8
    stat = Path.stat
    truncate = os.ftruncate
    sizes = []

    def measured_blocks(path, *args, **kwargs):
        if path.name.startswith('.q3-') and len(sizes) < 2:
            return SimpleNamespace(st_blocks=reserved)
        return stat(path, *args, **kwargs)

    def record_size(fd, size):
        truncate(fd, size)
        sizes.append(size)

    monkeypatch.setattr(Path, 'stat', measured_blocks)
    monkeypatch.setattr(os, 'ftruncate', record_size)
    assert rpe_q3_retention._publish_compressed(original, archive) is not None
    assert sizes == [archive.stat().st_size + 1, archive.stat().st_size]
    assert archive.stat().st_blocks < original.stat().st_blocks
    assert gzip.decompress(archive.read_bytes()) == original.read_bytes()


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
    proof = retained_proofs(stage, job)[relative.as_posix()]
    assert json.loads(proof.marker.read_bytes())['schema'] == 'RPE_Q3_PROOF_GZIP_V1'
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


def test_accepted_pf_proof_upgrades_legacy_archive_and_preserves_all_original_bytes(tmp_path, monkeypatch):
    part = tmp_path/'part'
    jid, attempt = 'a'*20, 'b'*32
    stage = part/'distributed/transfers'/jid/attempt
    job = part/'jobs/FULL_PF'/jid
    worker = part/'worker'/jid/attempt
    originals = {
        name: json.dumps({'name': name, 'proof': value*10000}).encode()
        for name, value in [('RESULT.json', 'result'), ('API_RETURN.json', 'api'), ('PARTIAL_COARSE.json', 'coarse')]
    }
    for directory in (stage, job, worker):
        (directory/jid).mkdir(parents=True)
    for name, payload in originals.items():
        raw = stage/jid/name
        raw.write_bytes(payload)
        raw.chmod(0o440)
        for directory in (job, worker):
            (directory/jid/name).hardlink_to(raw)
    unrelated = stage/jid/'PERSISTED.json'
    unrelated.write_text('{}')
    completion = staged_result_digest({
        file.relative_to(stage).as_posix(): file for file in (stage/jid).iterdir()
    })

    # Simulate a previous version compressing only the primary result.
    with monkeypatch.context() as old_release:
        old_release.setattr(rpe_q3_retention, 'SIDECARS', frozenset())
        assert archive_accepted_proof(stage, job, completion) > 0
    initial = retained_proofs(stage, job)
    primary = initial[f'{jid}/RESULT.json']
    assert json.loads(primary.marker.read_bytes())['schema'] == 'RPE_Q3_PROOF_GZIP_V1'
    assert verified_staged_result(stage, job, completion)
    assert (stage/jid/'API_RETURN.json').is_file()

    assert archive_accepted_proof(stage, job, completion) > 0
    archive = retained_proofs(stage, job)
    assert json.loads(primary.marker.read_bytes())['schema'] == 'RPE_Q3_PROOF_GZIP_V2'
    assert archive[f'{jid}/RESULT.json'].blob == primary.blob
    assert set(archive) == {f'{jid}/{name}' for name in originals}
    assert verified_staged_result(stage, job, completion)
    assert archive_accepted_proof(stage, job, completion) == 0
    assert unrelated.read_text() == '{}'

    # Restore the original logical paths even if an empty worker directory was cleaned.
    (worker/jid).rmdir()
    assert sum(restore_proof(proof) for proof in archive.values()) == 9
    for original, payload in originals.items():
        for directory in (stage, job, worker):
            path = directory/jid/original
            assert path.samefile(stage/jid/original)
            assert path.stat().st_mode & 0o777 == 0o440
            assert path.read_bytes() == payload

    seen = []
    def race(paths, **kwargs):
        if not seen:
            disappearing = paths[f'{jid}/API_RETURN.json']
            assert disappearing == stage/jid/'API_RETURN.json'
            disappearing.unlink()
        seen.append(paths[f'{jid}/API_RETURN.json'])
        return staged_result_digest(paths, **kwargs)

    monkeypatch.setattr(rpe_q3_coordinator, 'staged_result_digest', race)
    assert verified_staged_result(stage, job, completion)
    assert seen == [stage/jid/'API_RETURN.json', archive[f'{jid}/API_RETURN.json'].blob]


def test_finite_support_compaction_waits_for_positive_pbs_handoff(tmp_path):
    jid, attempt = 'a'*20, 'b'*32
    part = tmp_path/'independent-search/parts/example'
    session = tmp_path/'allocations/worker'
    session.mkdir(parents=True)
    (session/'SESSION_START.json').write_text('{"job_id":"synthetic","epoch":1}')
    (session/'SESSION_END.json').write_text('{"reason":"ACTIVE"}')
    stage = part/'distributed/transfers'/jid/attempt
    job = part/'jobs/FULL_PF'/jid
    worker = part/'worker'/jid/attempt
    for base in (stage, job, worker):
        (base/jid).mkdir(parents=True)
    raw = stage/jid/'FINITE_SUPPORT.json'
    raw.write_bytes(b'{"proof":"' + b'finite'*10000 + b'"}')
    for base in (job, worker):
        (base/jid/raw.name).hardlink_to(raw)
    name = raw.relative_to(stage).as_posix()
    completion = staged_result_digest({name: raw})
    request = {'request_id': jid}
    (job/'REQUEST.json').write_text(json.dumps(request))
    with sqlite3.connect(part/'distributed/QUEUE.sqlite3') as db:
        db.execute('CREATE TABLE jobs(method,job_id,state,attempt_id,completion_sha256,request_sha256)')
        db.execute('INSERT INTO jobs VALUES(?,?,?,?,?,?)',
                   ('FULL_PF', jid, 'ACCEPTED', attempt, completion, digest(request)))
    (part/'STOP_REQUESTED.json').write_text('{"reason":"PBS_BLOCK_HANDOFF"}')
    (part/'OWNER.lock').touch()
    storage_lock = tmp_path/'STORAGE_COPY_RECLAIM.lock'
    storage_lock.touch()

    with pytest.raises(ValueError, match='Allocation not confirmed ended'):
        compact(part, storage_lock)
    assert raw.exists() and not retained_proofs(stage, job)

    (session/'SESSION_END.json').write_text('{"reason":"WORKER_EXIT","returncode":0,"epoch":2}')
    stats = compact(part, storage_lock)
    assert stats['archived'] == 1 and stats['reclaimed_bytes'] > stats['retained_bytes'] > 0
    assert not raw.exists() and verified_staged_result(stage, job, completion)
    archive = retained_proofs(stage, job)
    assert json.loads(archive[name].marker.read_bytes())['schema'] == 'RPE_Q3_PROOF_GZIP_V2'
    assert compact(part, storage_lock, restore=True)['restored_paths'] == 3
    assert verified_staged_result(stage, job, completion)
    assert compact(part, storage_lock)['retained_bytes'] == 0


@pytest.fixture
def ended_gzip_proof(tmp_path):
    if shutil.which('zstd') is None:
        pytest.skip('Zstandard CLI is unavailable')
    jid, attempt = 'a'*20, 'b'*32
    part = tmp_path/'independent-search/parts/example'
    session = tmp_path/'allocations/worker'
    session.mkdir(parents=True)
    (session/'SESSION_START.json').write_text('{"job_id":"synthetic","epoch":1}')
    (session/'SESSION_END.json').write_text('{"reason":"WORKER_EXIT","returncode":0,"epoch":2}')
    stage = part/'distributed/transfers'/jid/attempt
    job = part/'jobs/PR_DF'/jid
    worker = part/'worker'/jid/attempt
    for base in (stage, job, worker):
        base.mkdir(parents=True)
    source = stage/'HCHAIN_RESULT.json.gz'
    write_compressed_proof(source, {'proof': list(range(3000))*60})
    source.chmod(0o440)
    for base in (job, worker):
        (base/source.name).hardlink_to(source)
    for name in ('OUTCOME.json', 'PROCESS_RETURN.json'):
        (stage/name).write_text('{}')
        (job/name).hardlink_to(stage/name)
    completion = staged_result_digest({path.name: path for path in stage.iterdir()})
    request = {'request_id': jid}
    (job/'REQUEST.json').write_text(json.dumps(request))
    with sqlite3.connect(part/'distributed/QUEUE.sqlite3') as db:
        db.execute('CREATE TABLE jobs(method,job_id,state,attempt_id,completion_sha256,request_sha256)')
        db.execute('INSERT INTO jobs VALUES(?,?,?,?,?,?)',
                   ('PR_DF', jid, 'ACCEPTED', attempt, completion, digest(request)))
    (part/'STOP_REQUESTED.json').write_text('{"reason":"PBS_BLOCK_HANDOFF"}')
    (part/'OWNER.lock').touch()
    storage_lock = tmp_path/'STORAGE_COPY_RECLAIM.lock'
    storage_lock.touch()
    return part, storage_lock, stage, job, source, completion


def test_zstd_archive_keeps_prior_cache_and_restores_exact_gzip(ended_gzip_proof, monkeypatch):
    part, storage_lock, stage, job, source, completion = ended_gzip_proof
    original = source.read_bytes()
    cache_path = part/'PBS_RELEASE_TRANSFER_CACHE.json'
    signature, newest, _ = TransferValidationCache._signature(stage, job)
    cache_path.write_text(json.dumps({
        'validator': '100ea34b3069927f320ff6bf831c694b7c246d720be6a31b4b033572ae58d788',
        'entries': {str(stage): {'completion': completion, 'signature': signature}},
    }))
    cache = TransferValidationCache(cache_path)
    cache.cache_mtime = newest + 1_000_000_000
    assert cache.verify(stage, job, completion) and cache.hits == 1

    prepare = rpe_q3_retention.prepare_zstd_proof
    def outside_lock(*args, **kwargs):
        with storage_lock.open('rb') as lease:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return prepare(*args, **kwargs)

    monkeypatch.setattr(rpe_q3_retention, 'prepare_zstd_proof', outside_lock)
    assert compact(part, storage_lock)['archived'] == 0
    assert compact(part, storage_lock, zstd=True, after_job_id=job.name)['archived'] == 0
    stats = compact(part, storage_lock, zstd=True, job_id=job.name)
    assert stats['failures'] == 0 and stats['archived'] == 1
    assert stats['reclaimed_bytes'] > stats['retained_bytes'] > 0
    proof = retained_proofs(stage, job)[source.name]
    assert proof.encoding == rpe_q3_retention.ZSTD and proof.blob.suffix == '.zst'
    assert all(not path.exists() for path in proof.paths)
    assert cache.verify(stage, job, completion) and (cache.hits, cache.misses) == (1, 1)
    assert compact(part, storage_lock, zstd=True)['archived'] == 0

    frame = proof.blob.read_bytes()
    proof.blob.write_bytes(frame[:-10])
    with pytest.raises(OSError, match='Cannot decode'):
        verified_staged_result(stage, job, completion)
    proof.blob.write_bytes(frame)
    assert compact(part, storage_lock, restore=True, job_id=job.name)['restored_paths'] == 3
    assert not proof.marker.exists() and not proof.blob.exists()
    assert all(path.samefile(source) and path.read_bytes() == original
               and path.stat().st_mode & 0o777 == 0o440 for path in proof.paths)
    assert verified_staged_result(stage, job, completion)


def test_zstd_batches_are_prepared_before_the_live_gate_is_consulted(ended_gzip_proof, monkeypatch):
    part, storage_lock, stage, job, source, completion = ended_gzip_proof
    calls = []
    prepare = rpe_q3_retention.prepare_zstd_proof

    def recording(*args, **kwargs):
        calls.append('prepare')
        return prepare(*args, **kwargs)

    def closed():
        calls.append('gate')
        raise TimeoutError('live storage scan')

    monkeypatch.setattr(rpe_q3_retention, 'prepare_zstd_proof', recording)
    with pytest.raises(TimeoutError):
        compact(part, storage_lock, zstd=True, before_batch=closed, batch_size=64)
    # A closed gate only discards node-local preparation; the ended part is untouched.
    assert calls == ['prepare', 'gate'] and source.exists() and not retained_proofs(stage, job)
    calls.clear()
    stats = compact(part, storage_lock, zstd=True, before_batch=lambda: calls.append('gate'), batch_size=64)
    assert stats['archived'] == 1 and calls == ['prepare', 'gate']
    assert verified_staged_result(stage, job, completion, use_archive=True)
    calls.clear()
    # Nothing left to publish: the sweep does not wait for the live gate.
    assert compact(part, storage_lock, zstd=True, before_batch=lambda: calls.append('gate'))['archived'] == 0
    assert 'gate' not in calls
    with pytest.raises(ValueError, match='Batch size'):
        compact(part, storage_lock, zstd=True, batch_size=0)


def test_zstd_publishes_a_batch_of_attempts_concurrently(ended_gzip_proof):
    part, storage_lock, *_ = ended_gzip_proof
    jobs = []
    for index in range(1, 7):
        jid, attempt = f'{index:020x}', f'{index:032x}'
        stage, job, worker = (part/'distributed/transfers'/jid/attempt, part/'jobs/PR_DF'/jid,
                              part/'worker'/jid/attempt)
        for base in (stage, job, worker):
            base.mkdir(parents=True)
        source = stage/'HCHAIN_RESULT.json.gz'
        write_compressed_proof(source, {'proof': list(range(index, index+3000))*60})
        for base in (job, worker):
            (base/source.name).hardlink_to(source)
        for name in ('OUTCOME.json', 'PROCESS_RETURN.json'):
            (stage/name).write_text('{}')
            (job/name).hardlink_to(stage/name)
        completion = staged_result_digest({path.name: path for path in stage.iterdir()})
        request = {'request_id': jid}
        (job/'REQUEST.json').write_text(json.dumps(request))
        with sqlite3.connect(part/'distributed/QUEUE.sqlite3') as db:
            db.execute('INSERT INTO jobs VALUES(?,?,?,?,?,?)',
                       ('PR_DF', jid, 'ACCEPTED', attempt, completion, digest(request)))
        jobs.append((stage, job, completion, source.read_bytes()))
    stats = compact(part, storage_lock, zstd=True, workers=4, batch_size=4)
    assert stats['failures'] == 0 and stats['archived'] == 7
    for stage, job, completion, original in jobs:
        proof = retained_proofs(stage, job)['HCHAIN_RESULT.json.gz']
        assert proof.encoding == rpe_q3_retention.ZSTD and all(not path.exists() for path in proof.paths)
        with proof.open() as stream:
            assert stream.read() == original  # The exact gzip bytes are reproduced.
        assert verified_staged_result(stage, job, completion, use_archive=True)


def test_zstd_archive_keeps_original_on_encoder_or_input_change(ended_gzip_proof, monkeypatch):
    part, storage_lock, stage, job, source, completion = ended_gzip_proof
    original = source.read_bytes()
    source.chmod(0o640)
    source.write_bytes(gzip.compress(gzip.decompress(original), compresslevel=1, mtime=0))
    assert source.read_bytes() != original
    with sqlite3.connect(part/'distributed/QUEUE.sqlite3') as db:
        different = staged_result_digest({path.name: path for path in stage.iterdir()})
        db.execute('UPDATE jobs SET completion_sha256=?', (different,))
    assert compact(part, storage_lock, zstd=True)['archived'] == 0
    assert source.exists() and not retained_proofs(stage, job)
    source.write_bytes(original)
    with sqlite3.connect(part/'distributed/QUEUE.sqlite3') as db:
        db.execute('UPDATE jobs SET completion_sha256=?', (completion,))

    prepare = rpe_q3_retention.prepare_zstd_proof
    def change_after_verification(*args, **kwargs):
        prepared = prepare(*args, **kwargs)
        assert prepared is not None
        (stage/'OUTCOME.json').write_text('{"changed":true}')
        return prepared
    monkeypatch.setattr(rpe_q3_retention, 'prepare_zstd_proof', change_after_verification)
    assert compact(part, storage_lock, zstd=True)['failures'] == 1
    assert source.read_bytes() == original and not retained_proofs(stage, job)


def test_zstd_archive_restores_legacy_pf_gzip_from_uncheckpointed_queue(ended_gzip_proof):
    part, storage_lock, stage, job, source, _ = ended_gzip_proof
    paths = (source, job/source.name, part/'worker'/job.name/stage.name/source.name)
    relative = Path(job.name)/'RESULT.json.gz'
    legacy = gzip.compress(gzip.decompress(source.read_bytes()), compresslevel=3, mtime=0)
    source.chmod(0o640)
    source.write_bytes(legacy)
    for base, path in zip((stage, job, paths[2].parent), paths):
        (base/relative).parent.mkdir()
        path.rename(base/relative)
    completion = staged_result_digest({path.relative_to(stage).as_posix(): path
                                       for path in stage.rglob('*') if path.is_file()})
    queue = part/'distributed/QUEUE.sqlite3'
    from contextlib import closing
    with closing(sqlite3.connect(queue)) as db:
        db.execute('PRAGMA journal_mode=WAL')
        db.execute('UPDATE jobs SET completion_sha256=?', (completion,))
        db.commit()
        journal = queue.with_name(queue.name+'-wal')
        original = queue.read_bytes(), journal.read_bytes()
        assert original[1]
        assert compact(part, storage_lock, zstd=True)['archived'] == 1
        proof = retained_proofs(stage, job)[relative.as_posix()]
        assert proof.encoding == rpe_q3_retention.ZSTD_LEGACY_GZIP
        assert proof.gzip_header == legacy[:10]
        assert verified_staged_result(stage, job, completion)
        assert compact(part, storage_lock, restore=True)['restored_paths'] == 3
        assert all(path.read_bytes() == legacy for path in proof.paths)
        assert (queue.read_bytes(), journal.read_bytes()) == original


def test_zstd_archive_finishes_partial_retirement(ended_gzip_proof, monkeypatch):
    part, storage_lock, stage, job, source, completion = ended_gzip_proof

    def interrupted(proof, _):
        proof.paths[1].unlink()
        raise OSError('interrupted before all paths were retired')

    with monkeypatch.context() as publishing:
        publishing.setattr(rpe_q3_retention, '_retire_raw', interrupted)
        assert compact(part, storage_lock, zstd=True)['failures'] == 1
    assert source.exists() and verified_staged_result(stage, job, completion, use_archive=True)
    assert compact(part, storage_lock, zstd=True)['archived'] == 1
    assert not source.exists() and verified_staged_result(stage, job, completion)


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
        names = ('RESULT.json', 'API_RETURN.json') if jid.startswith('1') else ('HCHAIN_RESULT.json',)
        for name in names:
            raw = stage/name
            raw.write_bytes(b'{"proof":[' + b'0,'*64000 + b'0]}')
            for directory in (job, worker):
                (directory/name).hardlink_to(raw)
        completion = staged_result_digest({path.name: path for path in stage.iterdir()})
        rows.append(('FULL_PF', jid, 'ACCEPTED', attempt, completion, digest(request), '{}'))
        assert archive_accepted_proof(stage, job, completion) > 0
        archives.append(retained_proofs(stage, job)[names[-1]].blob)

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


@pytest.fixture
def ended_gzip_archive(tmp_path):
    """An ended part whose accepted PF proof already uses the gzip archive."""
    if shutil.which('zstd') is None:
        pytest.skip('Zstandard CLI is unavailable')
    jid, attempt = 'a'*20, 'b'*32
    part = tmp_path/'independent-search/parts/example'
    session = tmp_path/'allocations/worker'
    session.mkdir(parents=True)
    (session/'SESSION_START.json').write_text('{"job_id":"synthetic","epoch":1}')
    (session/'SESSION_END.json').write_text('{"reason":"WORKER_EXIT","returncode":0,"epoch":2}')
    stage = part/'distributed/transfers'/jid/attempt
    job = part/'jobs/FULL_PF'/jid
    worker = part/'worker'/jid/attempt
    originals = {
        name: json.dumps({'name': name, 'proof': [[index, index*0.5] for index in range(4000)]*value}).encode()
        for name, value in [('RESULT.json', 8), ('API_RETURN.json', 8), ('PARTIAL_COARSE.json', 2)]
    }
    for directory in (stage, job, worker):
        (directory/jid).mkdir(parents=True)
    for name, payload in originals.items():
        raw = stage/jid/name
        raw.write_bytes(payload)
        raw.chmod(0o440)
        for directory in (job, worker):
            (directory/jid/name).hardlink_to(raw)
    for name in ('OUTCOME.json', 'PROCESS_RETURN.json'):
        (stage/name).write_text('{}')
        (job/name).hardlink_to(stage/name)
    completion = staged_result_digest({path.relative_to(stage).as_posix(): path
                                       for path in stage.rglob('*') if path.is_file()})
    request = {'request_id': jid}
    (job/'REQUEST.json').write_text(json.dumps(request))
    with sqlite3.connect(part/'distributed/QUEUE.sqlite3') as db:
        db.execute('CREATE TABLE jobs(method,job_id,state,attempt_id,completion_sha256,request_sha256)')
        db.execute('INSERT INTO jobs VALUES(?,?,?,?,?,?)',
                   ('FULL_PF', jid, 'ACCEPTED', attempt, completion, digest(request)))
    (part/'STOP_REQUESTED.json').write_text('{"reason":"PBS_BLOCK_HANDOFF"}')
    (part/'OWNER.lock').touch()
    storage_lock = tmp_path/'STORAGE_COPY_RECLAIM.lock'
    storage_lock.touch()
    assert compact(part, storage_lock)['archived'] == 1
    archive = retained_proofs(stage, job)
    assert json.loads(next(iter(archive.values())).marker.read_bytes())['schema'] == 'RPE_Q3_PROOF_GZIP_V2'
    return SimpleNamespace(part=part, storage_lock=storage_lock, stage=stage, job=job, jid=jid,
                           completion=completion, originals=originals)


def test_zstd_files_repacks_gzip_archive_and_restores_exact_members(ended_gzip_archive):
    case = ended_gzip_archive
    stage, job, jid, completion = case.stage, case.job, case.jid, case.completion
    gzip_archive = retained_proofs(stage, job)
    cache_path = case.part/'PBS_RELEASE_TRANSFER_CACHE.json'
    signature, newest, _ = TransferValidationCache._signature(stage, job)
    # A cache written by the previous validator still applies to an unchanged archive.
    cache_path.write_text(json.dumps({
        'validator': '088ee355aca32a7122848639308b86ab09d00db7aeefb35795f671aeb856b294',
        'entries': {str(stage): {'completion': completion, 'signature': signature}},
    }))
    cache = TransferValidationCache(cache_path)
    cache.cache_mtime = newest + 1_000_000_000
    assert cache.verify(stage, job, completion) and cache.hits == 1

    # Unrelated leftovers of an interrupted earlier publication are replaced.
    stray = next(iter(gzip_archive.values())).marker.with_suffix('.zst')
    stray.write_bytes(b'unpublished')
    assert compact(case.part, case.storage_lock, zstd=True)['archived'] == 0
    stats = compact(case.part, case.storage_lock, zstd=True, zstd_scope='archives')
    assert stats['failures'] == 0 and stats['archived'] == 1
    assert stats['reclaimed_bytes'] > stats['retained_bytes'] > 0
    archive = retained_proofs(stage, job)
    assert set(archive) == set(gzip_archive) == {f'{jid}/{name}' for name in case.originals}
    marker = json.loads(next(iter(archive.values())).marker.read_bytes())
    assert marker['schema'] == rpe_q3_retention.ZSTD_FILES
    for name, proof in archive.items():
        assert proof.encoding == rpe_q3_retention.ZSTD_FILES and proof.blob.suffix == '.zst'
        assert not gzip_archive[name].blob.exists()
        assert (proof.raw_size, proof.sha256, proof.mode) == (
            gzip_archive[name].raw_size, gzip_archive[name].sha256, gzip_archive[name].mode)
        with proof.open() as stream:
            assert stream.read() == case.originals[Path(name).name]
    assert verified_staged_result(stage, job, completion)
    assert cache.verify(stage, job, completion) and (cache.hits, cache.misses) == (1, 1)
    assert compact(case.part, case.storage_lock, zstd=True, zstd_scope='all')['archived'] == 0
    assert compact(case.part, case.storage_lock)['archived'] == 0

    damaged = archive[f'{jid}/API_RETURN.json'].blob
    frame = damaged.read_bytes()
    damaged.write_bytes(frame[:-10])
    with pytest.raises(OSError, match='Cannot decode'):
        verified_staged_result(stage, job, completion)
    damaged.write_bytes(frame)

    assert compact(case.part, case.storage_lock, restore=True)['restored_paths'] == 9
    assert not any(path.exists() for proof in archive.values() for path in (proof.marker, proof.blob))
    for name in case.originals:
        paths = archive[f'{jid}/{name}'].paths
        assert all(path.samefile(paths[0]) and path.read_bytes() == case.originals[name]
                   and path.stat().st_mode & 0o777 == 0o440 for path in paths)
    assert verified_staged_result(stage, job, completion)
    assert compact(case.part, case.storage_lock)['archived'] == 1


def test_zstd_files_keeps_gzip_archive_when_shared_or_inconsistent(ended_gzip_archive, tmp_path):
    case = ended_gzip_archive
    stage, job, jid = case.stage, case.job, case.jid
    archive = retained_proofs(stage, job)
    shared = archive[f'{jid}/PARTIAL_COARSE.json'].blob
    outside = tmp_path/'outside.gz'
    outside.hardlink_to(shared)
    assert compact(case.part, case.storage_lock, zstd=True, zstd_scope='archives')['archived'] == 0
    assert retained_proofs(stage, job) == archive
    outside.unlink()

    # A valid gzip frame with different content must never be re-encoded.
    damaged = archive[f'{jid}/RESULT.json'].blob
    original = damaged.read_bytes()
    damaged.chmod(0o640)
    damaged.write_bytes(gzip.compress(b'{"different":true}', mtime=0))
    stats = compact(case.part, case.storage_lock, zstd=True, zstd_scope='archives')
    assert stats['failures'] == 1 and stats['archived'] == 0
    assert retained_proofs(stage, job) == archive
    damaged.write_bytes(original)

    # Ordinary names restored for a legacy reader keep the gzip archive.
    restore = archive[f'{jid}/RESULT.json']
    assert rpe_q3_retention.restore_proof(restore) == 3
    assert compact(case.part, case.storage_lock, zstd=True, zstd_scope='archives')['archived'] == 0
    assert all(path.exists() for path in restore.paths)


def test_zstd_files_finishes_interrupted_retirement(ended_gzip_archive, monkeypatch):
    case = ended_gzip_archive
    stage, job = case.stage, case.job
    gzip_archive = retained_proofs(stage, job)
    unlink = Path.unlink

    def interrupted(path, *args, **kwargs):
        if path.suffix == '.gz' and path.parent.parent.name == rpe_q3_retention.ARCHIVE:
            raise OSError('interrupted before the gzip frames were retired')
        return unlink(path, *args, **kwargs)

    with monkeypatch.context() as publishing:
        publishing.setattr(Path, 'unlink', interrupted)
        assert compact(case.part, case.storage_lock, zstd=True, zstd_scope='archives')['failures'] == 1
    archive = retained_proofs(stage, job)
    assert {proof.encoding for proof in archive.values()} == {rpe_q3_retention.ZSTD_FILES}
    assert all(proof.blob.exists() for proof in gzip_archive.values())
    assert verified_staged_result(stage, job, case.completion)
    stats = compact(case.part, case.storage_lock, zstd=True, zstd_scope='archives')
    assert stats['archived'] == 1 and stats['reclaimed_bytes'] > 0
    assert not any(proof.blob.exists() for proof in gzip_archive.values())
    assert verified_staged_result(stage, job, case.completion)


def test_hex_digits_restores_every_byte(monkeypatch):
    import random
    import sys

    from trottertracks import rpe_hexz

    monkeypatch.setattr(rpe_hexz, '_SMALL_DIGITS', 40)  # exercise the split conversions
    generator = random.Random(7)
    huge = 3**60000 * 2**5000 + 1  # beyond Python 3.11's default 4300-digit str/int limit
    with monkeypatch.context() as unlimited:
        if hasattr(sys, 'set_int_max_str_digits'):
            unlimited.setattr(sys, 'get_int_max_str_digits', sys.get_int_max_str_digits)
            sys.set_int_max_str_digits(0)
            text = str(huge).encode()
            sys.set_int_max_str_digits(4300)
        else:
            text = str(huge).encode()
    samples = [
        b'{"numerator":' + text + b',"denominator":' + str(2**9000).encode() + b'}\n',
        b'[-12345678901234567890123,0012345678901234567890123,1234567890123456789,'
        b'"ab12345678901234567890cd",1.12345678901234567890123e+45]',
        b'',
    ]
    for _ in range(200):
        samples.append(bytes(generator.choice(b'0123456789-.,e[]"ax') for _ in range(generator.randrange(200))))
    for data in samples:
        encoded = rpe_q3_retention.hex_digits(data)
        assert rpe_q3_retention.decimal_digits(encoded) == data
    encoded = rpe_q3_retention.hex_digits(samples[0])
    assert len(encoded) < len(samples[0]) and b'\x01' in encoded
    # Leading zeros and runs shorter than HEX_DIGITS stay as written.
    assert b'0012345678901234567890123' in rpe_q3_retention.hex_digits(samples[1])
    assert b',1234567890123456789,' in rpe_q3_retention.hex_digits(samples[1])
    # Control bytes that would delimit a run leave the data unencodable.
    assert rpe_q3_retention.hex_digits(b'{"x":"\x01"}') is None


def _big_fraction_proof():
    # Exact fractions with power-of-two denominators, like the H-chain MSE bounds,
    # repeated beyond the gzip window as bounds recur across a proof.
    bounds = [[(3**(400+index) * 7) | 1, 2**(1500+index)] for index in range(120)]
    return {'bounds': bounds*4, 'proof': list(range(2000))}


@pytest.fixture
def ended_big_proof(ended_gzip_proof):
    part, storage_lock, stage, job, source, _ = ended_gzip_proof
    for path in [source, job/source.name, part/'worker'/job.name/stage.name/source.name]:
        path.unlink()
    write_compressed_proof(source, _big_fraction_proof())
    source.chmod(0o440)
    for base in (job, part/'worker'/job.name/stage.name):
        (base/source.name).hardlink_to(source)
    completion = staged_result_digest({path.name: path for path in stage.iterdir()})
    with sqlite3.connect(part/'distributed/QUEUE.sqlite3') as db:
        db.execute('UPDATE jobs SET completion_sha256=?', (completion,))
    return part, storage_lock, stage, job, source, completion


def test_hex_archive_writes_new_proofs_and_restores_exact_gzip(ended_big_proof):
    part, storage_lock, stage, job, source, completion = ended_big_proof
    original = source.read_bytes()
    stats = compact(part, storage_lock, zstd=True, hex=True)
    assert stats['failures'] == 0 and stats['archived'] == 1
    proof = retained_proofs(stage, job)[source.name]
    assert proof.encoding == rpe_q3_retention.HEXZ and proof.blob.name.endswith('.hex.zst')
    assert json.loads(proof.marker.read_bytes())['schema'] == 'RPE_Q3_PROOF_HEXZ_V1'
    assert all(not path.exists() for path in proof.paths)
    with proof.open() as stream:
        assert stream.read() == original
    assert verified_staged_result(stage, job, completion)
    assert compact(part, storage_lock, zstd=True, zstd_scope='all', hex=True)['archived'] == 0
    assert compact(part, storage_lock, restore=True)['restored_paths'] == 3
    assert not proof.marker.exists() and not proof.blob.exists()
    assert all(path.read_bytes() == original and path.stat().st_mode & 0o777 == 0o440 for path in proof.paths)
    assert verified_staged_result(stage, job, completion)


def test_hex_upgrade_reencodes_a_zstd_archive_and_finishes_an_interrupted_retirement(ended_big_proof, monkeypatch):
    part, storage_lock, stage, job, source, completion = ended_big_proof
    original = source.read_bytes()
    assert compact(part, storage_lock, zstd=True)['archived'] == 1
    zstd = retained_proofs(stage, job)[source.name]
    assert zstd.encoding == rpe_q3_retention.ZSTD
    # Without hex (or outside scope 'all') a Zstandard archive is left as it is.
    assert compact(part, storage_lock, zstd=True, zstd_scope='all')['archived'] == 0
    assert compact(part, storage_lock, zstd=True, hex=True)['archived'] == 0

    unlink = Path.unlink

    def interrupted(path, *args, **kwargs):
        if path == zstd.blob:
            raise OSError('interrupted before the Zstandard blob was retired')
        return unlink(path, *args, **kwargs)

    with monkeypatch.context() as publishing:
        publishing.setattr(Path, 'unlink', interrupted)
        assert compact(part, storage_lock, zstd=True, zstd_scope='all', hex=True)['failures'] == 1
    upgraded = retained_proofs(stage, job)[source.name]
    assert upgraded.encoding == rpe_q3_retention.HEXZ and zstd.blob.exists()
    assert verified_staged_result(stage, job, completion)
    stats = compact(part, storage_lock, zstd=True, zstd_scope='all', hex=True)
    assert stats['archived'] == 1 and stats['reclaimed_bytes'] > 0 and not zstd.blob.exists()
    with upgraded.open() as stream:
        assert stream.read() == original
    assert compact(part, storage_lock, zstd=True, zstd_scope='all', hex=True)['archived'] == 0
    assert compact(part, storage_lock, restore=True)['restored_paths'] == 3
    assert all(path.read_bytes() == original for path in upgraded.paths)


def test_hex_upgrade_saves_more_than_zstd_on_exact_fractions(ended_big_proof, tmp_path):
    part, storage_lock, stage, job, source, completion = ended_big_proof
    assert compact(part, storage_lock, zstd=True)['archived'] == 1
    zstd_size = retained_proofs(stage, job)[source.name].blob.stat().st_size
    assert compact(part, storage_lock, zstd=True, zstd_scope='all', hex=True)['archived'] == 1
    hex_size = retained_proofs(stage, job)[source.name].blob.stat().st_size
    assert hex_size < 0.8 * zstd_size


def test_hex_files_archive_from_gzip_and_from_zstd_files(ended_gzip_archive):
    case = ended_gzip_archive
    stage, job, jid, completion = case.stage, case.job, case.jid, case.completion
    stats = compact(case.part, case.storage_lock, zstd=True, zstd_scope='archives', hex=True)
    assert stats['failures'] == 0 and stats['archived'] == 1
    archive = retained_proofs(stage, job)
    assert {proof.encoding for proof in archive.values()} == {rpe_q3_retention.HEXZ_FILES}
    assert json.loads(next(iter(archive.values())).marker.read_bytes())['schema'] == 'RPE_Q3_PROOF_HEXZ_FILES_V1'
    for name, proof in archive.items():
        assert proof.blob.name.endswith('.hex.zst')
        with proof.open() as stream:
            assert stream.read() == case.originals[Path(name).name]
    assert verified_staged_result(stage, job, completion)
    assert compact(case.part, case.storage_lock, restore=True)['restored_paths'] == 9
    assert not any(path.exists() for proof in archive.values() for path in (proof.marker, proof.blob))
    assert verified_staged_result(stage, job, completion)

    # Archive again, as Zstandard files first, then upgrade them.
    assert compact(case.part, case.storage_lock)['archived'] == 1
    assert compact(case.part, case.storage_lock, zstd=True, zstd_scope='archives')['archived'] == 1
    files = retained_proofs(stage, job)
    assert {proof.encoding for proof in files.values()} == {rpe_q3_retention.ZSTD_FILES}
    stats = compact(case.part, case.storage_lock, zstd=True, zstd_scope='all', hex=True)
    assert stats['failures'] == 0
    upgraded = retained_proofs(stage, job)
    if stats['archived']:
        assert {proof.encoding for proof in upgraded.values()} == {rpe_q3_retention.HEXZ_FILES}
        assert not any(proof.blob.exists() for proof in files.values())
    else:  # Too small to save a block: the Zstandard archive stays.
        assert upgraded == files
    for name, proof in upgraded.items():
        with proof.open() as stream:
            assert stream.read() == case.originals[Path(name).name]
    assert verified_staged_result(stage, job, completion)


def test_hex_keeps_plain_zstd_for_a_proof_with_control_bytes(ended_gzip_proof):
    part, storage_lock, stage, job, source, _ = ended_gzip_proof
    for path in [source, job/source.name, part/'worker'/job.name/stage.name/source.name]:
        path.unlink()
    write_compressed_proof(source, {'note': '\x01', 'proof': list(range(3000))*60})
    for base in (job, part/'worker'/job.name/stage.name):
        (base/source.name).hardlink_to(source)
    completion = staged_result_digest({path.name: path for path in stage.iterdir()})
    with sqlite3.connect(part/'distributed/QUEUE.sqlite3') as db:
        db.execute('UPDATE jobs SET completion_sha256=?', (completion,))
    # json.dump escapes the control character, so the stored text has none.
    assert b'\x01' not in gzip.decompress(source.read_bytes())
    assert compact(part, storage_lock, zstd=True, hex=True)['archived'] == 1
    assert retained_proofs(stage, job)[source.name].encoding == rpe_q3_retention.HEXZ
    assert verified_staged_result(stage, job, completion)


def test_transfer_cache_of_the_previous_validator_still_applies(ended_gzip_proof):
    part, storage_lock, stage, job, source, completion = ended_gzip_proof
    cache_path = part/'PBS_RELEASE_TRANSFER_CACHE.json'
    signature, newest, _ = TransferValidationCache._signature(stage, job)
    cache_path.write_text(json.dumps({
        'validator': 'dd80a1a81bb86ca1155db383140a98b2dbb5187b9c0664874d51b2552307f42d',
        'entries': {str(stage): {'completion': completion, 'signature': signature}},
    }))
    cache = TransferValidationCache(cache_path)
    cache.cache_mtime = newest + 1_000_000_000
    assert cache.verify(stage, job, completion) and cache.hits == 1


def test_hexz_files_store_exact_bytes_and_refuse_delimiters(tmp_path):
    from trottertracks import rpe_hexz

    if shutil.which('zstd') is None:
        pytest.skip('Zstandard CLI is unavailable')
    data = json.dumps(_big_fraction_proof(), separators=(',', ':')).encode() + b'\n'
    path = tmp_path/('HCHAIN_RESULT.json'+rpe_hexz.SUFFIX)
    size = rpe_hexz.write_file(path, data, mode=0o440)
    assert path.stat().st_size == size < len(gzip.compress(data)) and path.stat().st_mode & 0o777 == 0o440
    assert rpe_hexz.read_file(path) == data and rpe_hexz.decode(path.read_bytes()) == data
    with pytest.raises(FileExistsError):
        rpe_hexz.write_file(path, data)
    with pytest.raises(ValueError, match='delimiter'):
        rpe_hexz.encode(b'{"x":"\x01"}')
    assert rpe_hexz.read_file(path) == data and not list(tmp_path.glob('.hexz-*'))


@pytest.fixture
def running_big_proof(ended_big_proof):
    """The same accepted proof in a part whose controller still runs on this host."""
    import subprocess
    import sys
    import time
    part, storage_lock, stage, job, source, completion = ended_big_proof
    (part/'STOP_REQUESTED.json').unlink()
    worker = part/'worker'/job.name/stage.name
    (worker/'ASSIGNMENT.json').write_text(json.dumps({'job_id': job.name, 'attempt_id': stage.name}))
    (worker/'WORKER_STATE.json').write_text('{"state": "TRANSFERRED"}')
    old = time.time()-7200
    os.utime(worker/'WORKER_STATE.json', (old, old))
    with sqlite3.connect(part/'distributed/QUEUE.sqlite3') as db:
        db.execute('ALTER TABLE jobs ADD COLUMN adopted_epoch')
        db.execute('UPDATE jobs SET adopted_epoch=1')
    controller = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(600)', '--run-dir', str(part)])
    (part/'distributed/ENDPOINT.json').write_text(json.dumps({'pid': controller.pid}))
    try:
        yield part, storage_lock, stage, job, source, completion
    finally:
        controller.kill()
        controller.wait()


def test_running_part_converts_settled_adopted_proofs_to_hexz(running_big_proof, monkeypatch):
    part, storage_lock, stage, job, source, completion = running_big_proof
    original = source.read_bytes()
    with pytest.raises(ValueError):
        compact(part, storage_lock, zstd=True, live=True)  # Only HEXZ for a running part.
    stopped = compact(part, storage_lock, zstd=True, hex=True, live=True, stop=lambda: True)
    assert stopped['archived'] == 0 and stopped['next_job_id'] is None and retained_proofs(stage, job) == {}
    assert compact(part, storage_lock, zstd=True, hex=True, live=True, after_job_id='0'*20, stop=lambda: True,
                   )['next_job_id'] == '0'*20   # Resume where the stopped pass left off.
    stats = compact(part, storage_lock, zstd=True, hex=True, live=True)
    assert stats['failures'] == 0 and stats['archived'] == 1 and stats['unsettled'] == 0
    assert stats['next_job_id'] is None   # The last row was examined: the next pass starts over.
    proof = retained_proofs(stage, job)[source.name]
    assert proof.encoding == rpe_q3_retention.HEXZ and all(not path.exists() for path in proof.paths)
    with proof.open() as stream:
        assert stream.read() == original
    assert verified_staged_result(stage, job, completion)
    assert (job/'OUTCOME.json').is_file() and (stage/'OUTCOME.json').samefile(job/'OUTCOME.json')
    with monkeypatch.context() as patch:
        def unexpected_decode(_):
            raise AssertionError('the unchanged converted proof was decoded again')
        patch.setattr(rpe_q3_retention.RetainedProof, 'open', unexpected_decode)
        assert verified_staged_result(stage, job, completion)
        from rpe_hchain_pbs_history import PredecessorTransferValidationCache
        for cache in (TransferValidationCache(part/'release-cache.json'),
                      PredecessorTransferValidationCache(part/'predecessor-cache.json')):
            assert cache.verify(stage, job, completion) and cache.hits == 1 and cache.misses == 0
    assert compact(part, storage_lock, zstd=True, hex=True, live=True)['archived'] == 0


@pytest.mark.parametrize('change', ['frame', 'receipt', 'new_file', 'marker', 'owner'])
def test_running_proof_check_falls_back_on_changed_evidence(running_big_proof, change, monkeypatch):
    part, storage_lock, stage, job, source, completion = running_big_proof
    assert compact(part, storage_lock, zstd=True, hex=True, live=True)['archived'] == 1
    proof = retained_proofs(stage, job)[source.name]
    if change == 'frame':
        proof.blob.write_bytes(proof.blob.read_bytes() + b'changed frame')
    elif change == 'receipt':
        (stage/'PROCESS_RETURN.json').write_text('{}')
    elif change == 'new_file':
        (stage/'UNEXPECTED.json').write_text('{}')
    elif change == 'marker':
        data = json.loads(proof.marker.read_bytes())
        data['transfer_check']['version'] += 1
        proof.marker.write_text(json.dumps(data))
    elif change == 'owner':
        completion = '0'*64

    def observed_decode(_):
        raise RuntimeError('exact archive fallback')

    monkeypatch.setattr(rpe_q3_retention.RetainedProof, 'open', observed_decode)
    with pytest.raises(RuntimeError, match='exact archive fallback'):
        verified_staged_result(stage, job, completion)


@pytest.mark.parametrize('change', ['other_host', 'fresh', 'not_transferred', 'workspace', 'not_adopted',
                                    'other_attempt', 'unpublished'])
def test_running_part_keeps_proofs_of_unsettled_attempts(running_big_proof, change):
    part, storage_lock, stage, job, source, completion = running_big_proof
    worker = part/'worker'/job.name/stage.name
    if change == 'other_host':
        (part/'distributed/ENDPOINT.json').write_text(json.dumps({'pid': os.getpid()}))
    elif change == 'fresh':
        os.utime(worker/'WORKER_STATE.json')
    elif change == 'not_transferred':
        (worker/'WORKER_STATE.json').write_text('{"state": "COMPLETED_PENDING_TRANSFER"}')
        os.utime(worker/'WORKER_STATE.json', (1, 1))
    elif change == 'workspace':
        (worker/'workspace').mkdir()
    elif change == 'other_attempt':
        (worker/'ASSIGNMENT.json').write_text(json.dumps({'job_id': job.name, 'attempt_id': 'c'*32}))
    elif change == 'unpublished':
        (job/'PROCESS_RETURN.json').unlink()
    else:
        with sqlite3.connect(part/'distributed/QUEUE.sqlite3') as db:
            db.execute('UPDATE jobs SET adopted_epoch=NULL')
    original = source.read_bytes()
    stats = compact(part, storage_lock, zstd=True, hex=True, live=True)
    assert stats['archived'] == 0 and stats['failures'] == 0
    assert stats.get('not_local') == (1 if change == 'other_host' else None)
    assert stats['unsettled'] == (1 if change in ('fresh', 'not_transferred', 'workspace', 'other_attempt',
                                                  'unpublished') else 0)
    assert retained_proofs(stage, job) == {} and source.read_bytes() == original
    assert source.stat().st_nlink == 3


def test_running_part_rechecks_the_queue_before_publication(running_big_proof, monkeypatch):
    import compact_rpe_pbs_q3_results as tool
    part, storage_lock, stage, job, source, completion = running_big_proof
    reads = []
    original_rows = tool.live_rows

    def rows(target, job_ids=None, **kwargs):
        reads.append(job_ids)
        return original_rows(target, job_ids, **kwargs) if job_ids is None else []  # Requeued meanwhile.
    monkeypatch.setattr(tool, 'live_rows', rows)
    stats = compact(part, storage_lock, zstd=True, hex=True, live=True)
    assert stats['archived'] == 0 and stats['failures'] == 1 and reads == [None, [job.name]]
    assert retained_proofs(stage, job) == {} and source.stat().st_nlink == 3


def test_running_part_yields_before_publishing_prepared_batch(running_big_proof):
    part, storage_lock, stage, job, source, _ = running_big_proof
    stop = iter([False, True])
    cursor = '0'*20
    counts = compact(part, storage_lock, zstd=True, hex=True, live=True, after_job_id=cursor,
                     limit=1, stop=lambda: next(stop))
    assert counts['archived'] == 0 and counts['next_job_id'] == cursor
    assert source.is_file() and retained_proofs(stage, job) == {}


def test_running_part_reports_progress_over_several_batches(running_big_proof, monkeypatch):
    # The cursor once lived in totals, so the second batch passed last_job_id twice to progress().
    import compact_rpe_pbs_q3_results as tool
    part, storage_lock, stage, job, source, completion = running_big_proof
    original_rows = tool.live_rows
    unsettled = ('PR_DF', 'f'*20, 'e'*32, 'd'*64, 'c'*64)

    def rows(target, job_ids=None, **kwargs):
        found = list(original_rows(target, job_ids, **kwargs))
        return found + [unsettled] if job_ids is None else found
    monkeypatch.setattr(tool, 'live_rows', rows)
    events = []
    stats = compact(part, storage_lock, zstd=True, hex=True, live=True, batch_size=1, progress=events.append)
    assert stats['failures'] == 0 and stats['archived'] == 1 and stats['unsettled'] == 1
    assert stats['next_job_id'] is None and 'last_job_id' not in stats
    assert [event['last_job_id'] for event in events if event.get('event') == 'PROGRESS'] == [job.name, 'f'*20]
    resumed = compact(part, storage_lock, zstd=True, hex=True, live=True, batch_size=1, limit=1)
    assert resumed['next_job_id'] == job.name
