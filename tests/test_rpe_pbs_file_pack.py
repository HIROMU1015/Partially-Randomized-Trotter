import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import pytest

import sweep_rpe_pbs_ended_storage as sweep
from trottertracks import rpe_pbs_file_pack as packs

CID = 'c'*64


@pytest.fixture
def ended_pf_part(tmp_path):
    if shutil.which('zstd') is None:
        pytest.skip('Zstandard CLI is unavailable')
    part = tmp_path/'independent-search/parts/example'
    session = tmp_path/'allocations/worker'
    session.mkdir(parents=True)
    (session/'SESSION_START.json').write_text('{"job_id":"synthetic","epoch":1}')
    (session/'SESSION_END.json').write_text('{"reason":"WORKER_EXIT","returncode":0,"epoch":2}')
    (part/'pf_auto/candidates').mkdir(parents=True)
    (part/'STOP_REQUESTED.json').write_text('{"reason":"PBS_BLOCK_HANDOFF"}')
    (part/'OWNER.lock').touch()
    lock = tmp_path/'STORAGE_COPY_RECLAIM.lock'
    lock.touch()
    base = part/'pf_auto/candidates'/CID
    workspace = base/'pf_auto/pf_completion/provider_workspace'
    plan = workspace/'docs/research/distributed_selected_pf'/CID
    plan.mkdir(parents=True)
    (workspace/'.git').mkdir()
    payload = lambda tag: json.dumps({'tag': tag, 'values': list(range(20000))}).encode()
    files = {
        plan/'PLAN.json': payload('plan'), plan/'PF_SIGNALS.INPUT.json': payload('signals'),
        workspace/'.git/index': os.urandom(1024) + payload('index'),
        base/'pf_auto/pf_completion/REQUEST.json': payload('request'),
        plan/'PF_SIGNALS.STARTED.json': payload('marker'),   # owner marker: never packed
        plan/'NOTES.json': payload('other'),                  # not a selected name
        base/'pf_auto/STATUS.json': b'{"status":"DONE"}',
    }
    for path, data in files.items():
        path.write_bytes(data)
    (plan/'PLAN.json').chmod(0o440)
    os.utime(plan/'PLAN.json', ns=(1_700_000_000_123_456_789, 1_700_000_000_123_456_789))
    shared = plan/'D_PLAN.json'
    shared.write_bytes(payload('shared'))
    (tmp_path/'elsewhere.json').hardlink_to(shared)
    small = part/'pf_auto/candidates'/('d'*64)
    small.mkdir()
    (small/'STATUS.json').write_text('{}')
    return part, lock, base, files


def _snapshot(paths):
    return {path: (path.read_bytes(), path.stat().st_mode & 0o7777, path.stat().st_mtime_ns) for path in paths}


def test_pf_workspace_pack_keeps_markers_and_restores_exact_files(ended_pf_part):
    part, lock, base, files = ended_pf_part
    selected = packs.pf_workspace_files(base)
    assert {path.name for path in selected} == {'PLAN.json', 'PF_SIGNALS.INPUT.json', 'index', 'REQUEST.json'}
    original = _snapshot(selected)
    totals = sweep.file_pack_sweep(part, lock, operation='pf-workspace-pack', before_batch=lambda: None,
                                   workers=2)
    assert totals['packed'] == 1 and totals['failures'] == 0
    assert totals['reclaimed_bytes'] > totals['retained_bytes'] > 0
    assert not any(path.exists() for path in selected)
    kept = [path for path in files if path not in selected] + [base/'pf_auto/pf_completion/provider_workspace'
                                                                / 'docs/research/distributed_selected_pf'/CID/'D_PLAN.json']
    assert all(path.exists() for path in kept)
    manifest, = packs.manifests(part)
    data = json.loads(manifest.read_text())
    assert data['schema'] == packs.SCHEMA and data['base'] == base.relative_to(part).as_posix()
    assert sweep.file_pack_sweep(part, lock, operation='pf-workspace-pack', before_batch=lambda: None,
                                 workers=2)['packed'] == 0

    totals = sweep.file_pack_sweep(part, lock, operation='file-pack-restore', before_batch=lambda: None,
                                   workers=2)
    assert totals['restored_files'] == 4 and totals['failures'] == 0
    assert _snapshot(selected) == original
    assert not packs.manifests(part) and not list((part/packs.STORE).iterdir())


def test_pf_workspace_pack_finishes_interrupted_retirement_and_rejects_changes(ended_pf_part, monkeypatch):
    part, lock, base, _ = ended_pf_part
    selected = packs.pf_workspace_files(base)
    original = _snapshot(selected)
    unlink = Path.unlink

    def interrupted(path, *args, **kwargs):
        if path.name == 'REQUEST.json':
            raise OSError('interrupted retirement')
        return unlink(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Path, 'unlink', interrupted)
        assert sweep.file_pack_sweep(part, lock, operation='pf-workspace-pack', before_batch=lambda: None,
                                     workers=1)['failures'] == 1
    request = base/'pf_auto/pf_completion/REQUEST.json'
    assert request.exists() and len(packs.manifests(part)) == 1
    totals = sweep.file_pack_sweep(part, lock, operation='pf-workspace-pack', before_batch=lambda: None,
                                   workers=1)
    assert totals['finished'] == 1 and totals['reclaimed_bytes'] > 0 and not request.exists()

    # A changed file at an original path blocks restoration instead of being overwritten.
    request.write_bytes(b'changed')
    totals = sweep.file_pack_sweep(part, lock, operation='file-pack-restore', before_batch=lambda: None,
                                   workers=1)
    assert totals['failures'] == 1 and request.read_bytes() == b'changed'
    request.unlink()
    assert sweep.file_pack_sweep(part, lock, operation='file-pack-restore', before_batch=lambda: None,
                                 workers=1)['restored_files'] == 4
    assert _snapshot(selected) == original


def test_file_pack_refuses_a_damaged_archive(ended_pf_part):
    part, lock, base, _ = ended_pf_part
    selected = packs.pf_workspace_files(base)
    sweep.file_pack_sweep(part, lock, operation='pf-workspace-pack', before_batch=lambda: None, workers=1)
    archive, = (part/packs.STORE).glob('*.tar.zst')
    data = archive.read_bytes()
    archive.write_bytes(data[:-20])
    totals = sweep.file_pack_sweep(part, lock, operation='file-pack-restore', before_batch=lambda: None,
                                   workers=1)
    assert totals['failures'] == 1 and not any(path.exists() for path in selected)
    archive.write_bytes(data)
    assert sweep.file_pack_sweep(part, lock, operation='file-pack-restore', before_batch=lambda: None,
                                 workers=1)['restored_files'] == 4


def _jid(n):
    return f'{n:020x}'


def _att(n):
    return f'{n:032x}'


@pytest.fixture
def ended_worker_part(ended_pf_part, tmp_path):
    import sqlite3
    part, lock, _, _ = ended_pf_part
    (part/'distributed').mkdir()
    rows = [(_jid(1), 'ACCEPTED', _att(11)), (_jid(2), 'ACCEPTED', _att(21)), (_jid(3), 'RUNNING', _att(31)),
            (_jid(4), 'ACCEPTED', _att(41))]
    with sqlite3.connect(part/'distributed/QUEUE.sqlite3') as db:
        db.execute('CREATE TABLE jobs (job_id TEXT PRIMARY KEY, state TEXT, attempt_id TEXT)')
        db.executemany('INSERT INTO jobs VALUES (?, ?, ?)', rows)
    db.close()

    def attempt(job, attempt, state, extra=None):
        path = part/'worker'/job/attempt
        (path/job).mkdir(parents=True)
        files = {path/'ASSIGNMENT.json': json.dumps({'job_id': job, 'attempt_id': attempt, 'pad': 'a'*5000}),
                 path/'WORKER_STATE.json': json.dumps({'state': state}),
                 path/'ORIGINAL_REQUEST.json': json.dumps({'request_id': job, 'pad': 'r'*3000}),
                 path/job/'RESOURCE_MONITOR.jsonl': '{"rss": 1}\n'*200}
        files.update(extra or {})
        for file, text in files.items():
            file.write_text(text)
        os.utime(path/'ASSIGNMENT.json', ns=(1_700_000_000_000_000_001, 1_700_000_000_000_000_001))
        (path/'WORKER_STATE.json').chmod(0o400)
        (path/'WORKER_PROCESS.lock').touch()  # Empty: nothing to reclaim, left in place.
        return path, files

    selected, kept = {}, []
    path, files = attempt(_jid(1), _att(10), 'SUPERSEDED')
    selected.update(files)
    path, files = attempt(_jid(1), _att(11), 'TRANSFERRED', {})
    selected.update(files)
    transfer = part/'distributed/transfers'/_jid(1)/_att(11)
    transfer.mkdir(parents=True)
    (transfer/'JOB_STAGES.jsonl').write_text('{"stage": "done"}\n')
    (path/'JOB_STAGES.jsonl').hardlink_to(transfer/'JOB_STAGES.jsonl')    # Shared with the transfer.
    (path/'RESULT.json').write_text('{"proof": true}')                     # Q3 proof name: never packed.
    (path/'artifacts').mkdir()                                              # Job artifacts: not records.
    (path/'artifacts/notes.json').write_text('{"pad": "%s"}' % ('w'*9000))
    kept += [path/'JOB_STAGES.jsonl', path/'RESULT.json', path/'WORKER_PROCESS.lock', path/'artifacts/notes.json']
    path, files = attempt(_jid(2), _att(21), 'UNKNOWN')                     # Unsettled worker state.
    kept += list(files)
    path, files = attempt(_jid(3), _att(31), 'TRANSFERRED')                 # Job not ACCEPTED.
    kept += list(files)
    path, files = attempt(_jid(4), _att(41), 'TRANSFERRED')
    (tmp_path/'assignment-link').hardlink_to(path/'ASSIGNMENT.json')     # Assignment must move with its state.
    kept += list(files)
    path, files = attempt(_jid(4), _att(42), 'SUPERSEDED')
    (path/'workspace/.git').mkdir(parents=True)                             # Source sharing still reads it.
    kept += list(files)
    return part, lock, selected, kept


def test_attempt_records_pack_keeps_shared_and_unsettled_records_and_extracts_by_attempt(ended_worker_part,
                                                                                     tmp_path):
    part, lock, selected, kept = ended_worker_part
    original, before_kept = _snapshot(selected), _snapshot(kept)
    attempts = packs.worker_record_attempts(part)
    assert [(job, attempt) for job, attempt, _ in attempts] == [(_jid(1), _att(10)), (_jid(1), _att(11))]
    totals = sweep.file_pack_sweep(part, lock, operation='attempt-records-pack', before_batch=lambda: None,
                                   workers=2)
    assert totals['packed'] == 1 and totals['failures'] == 0 and totals['reclaimed_bytes'] > totals['retained_bytes']
    assert not any(path.exists() for path in selected) and _snapshot(kept) == before_kept
    manifest, = packs.manifests(part)
    data = json.loads(manifest.read_text())
    assert data['label'] == packs.RECORDS+_jid(1)+'/'+_att(10) and data['base'] == 'worker'
    assert packs.packed_attempts(data) == {(_jid(1), _att(10)), (_jid(1), _att(11))}
    # Nothing is selected twice.
    assert sweep.file_pack_sweep(part, lock, operation='attempt-records-pack', before_batch=lambda: None,
                                 workers=2)['packed'] == 0

    destination = tmp_path/'show'
    found, written = packs.extract_attempt_records(part, _att(11), destination)
    assert found == [manifest] and len(written) == 4
    for path in written:
        source = part/'worker'/path.relative_to(destination)
        data_bytes, mode, mtime = original[source]
        assert (path.read_bytes(), path.stat().st_mode & 0o7777, path.stat().st_mtime_ns) == (data_bytes, mode, mtime)
    with pytest.raises(FileNotFoundError):
        packs.extract_attempt_records(part, _att(21), tmp_path/'none')

    # Restoring by attempt ID returns the whole pack to the original paths.
    totals = sweep.file_pack_sweep(part, lock, operation='file-pack-restore', before_batch=lambda: None,
                                   workers=1, attempt=_att(41))
    assert totals['restored_files'] == 0 and packs.manifests(part)
    totals = sweep.file_pack_sweep(part, lock, operation='file-pack-restore', before_batch=lambda: None,
                                   workers=1, attempt=_att(11))
    assert totals['restored_files'] == 8 and not packs.manifests(part)
    assert _snapshot(selected) == original and _snapshot(kept) == before_kept


def test_attempt_records_pack_finishes_an_interrupted_retirement_without_repacking(ended_worker_part,
                                                                                   monkeypatch):
    part, lock, selected, _ = ended_worker_part
    original = _snapshot(selected)
    unlink = Path.unlink
    victim = part/'worker'/_jid(1)/_att(11)/'ORIGINAL_REQUEST.json'

    def interrupted(path, *args, **kwargs):
        if path == victim:
            raise OSError('interrupted retirement')
        return unlink(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Path, 'unlink', interrupted)
        assert sweep.file_pack_sweep(part, lock, operation='attempt-records-pack', before_batch=lambda: None,
                                     workers=1)['failures'] == 1
    assert victim.exists() and len(packs.manifests(part)) == 1
    totals = sweep.file_pack_sweep(part, lock, operation='attempt-records-pack', before_batch=lambda: None,
                                   workers=1)
    assert totals['finished'] == 1 and totals['packed'] == 0 and not victim.exists()
    assert len(packs.manifests(part)) == 1
    assert sweep.file_pack_sweep(part, lock, operation='file-pack-restore', before_batch=lambda: None,
                                 workers=1)['restored_files'] == 8
    assert _snapshot(selected) == original


LIVE_REQUEST = {'request_id': 'live', 'completion_transport_version': 'REFERENCE_ORIGINAL_REQUEST_V1'}


@pytest.fixture
def running_worker_part(ended_pf_part, tmp_path):
    """Settled and unsettled attempts of a part whose owner is still running."""
    import sqlite3
    part, lock, _, _ = ended_pf_part
    (part/'distributed').mkdir()
    old = 1_700_000_000
    rows, attempts, packed, kept = [], {}, {}, []

    def attempt(n, *, state='TRANSFERRED', queue='ACCEPTED', accepted=None, request=LIVE_REQUEST, age=old,
                original=None):
        job, attempt_id = _jid(n), _att(n)
        rows.append((job, queue, accepted or attempt_id))
        path = part/'worker'/job/attempt_id
        path.mkdir(parents=True)
        files = {name: json.dumps({'name': name, 'pad': 'p'*700}) for name in packs.LIVE_RECORD_NAMES}
        files['ORIGINAL_REQUEST.json'] = (original if original is not None else
                                          json.dumps(request, default=str, allow_nan=False)+'\n')
        files.update({'ASSIGNMENT.json': json.dumps({'job_id': job, 'attempt_id': attempt_id, 'request': request}),
                      'WORKER_PROFILE.json': '{"profile": true}', 'OUTCOME.json': '{"status": "OK"}'})
        for name, text in files.items():
            (path/name).write_text(text)
            os.utime(path/name, ns=(old*10**9+n, old*10**9+n))
        (path/'WORKER_STATE.json').write_text(json.dumps({'state': state}))
        os.utime(path/'WORKER_STATE.json', (age, age))
        attempts[n] = path
        return path

    for n in (1, 2, 3):                                        # Settled: every launch receipt is packed.
        path = attempt(n)
        packed.update({path/name: None for name in packs.LIVE_RECORD_NAMES})
    path = attempt(4, request={'request_id': 'old-format'})     # The bundle held this request.
    packed.update({path/name: None for name in packs.LIVE_RECORD_NAMES if name != 'ORIGINAL_REQUEST.json'})
    kept.append(path/'ORIGINAL_REQUEST.json')
    path = attempt(5, original='{"different": true}\n')         # Not the exact new-format request.
    packed.update({path/name: None for name in packs.LIVE_RECORD_NAMES if name != 'ORIGINAL_REQUEST.json'})
    kept.append(path/'ORIGINAL_REQUEST.json')
    path = attempt(6)
    (tmp_path/'started-link').hardlink_to(path/'SUPERVISOR_STARTED.json')    # Another name: kept.
    packed.update({path/name: None for name in packs.LIVE_RECORD_NAMES if name != 'SUPERVISOR_STARTED.json'})
    kept.append(path/'SUPERVISOR_STARTED.json')
    unsettled = [attempt(7, state='COMPLETED_PENDING_TRANSFER'),     # Not transferred yet.
                 attempt(8, queue='RUNNING'),                        # Not accepted.
                 attempt(9, accepted=_att(99)),                      # Another attempt was accepted.
                 attempt(10, age=time.time())]                       # Transferred just now.
    (attempt(11)/'workspace').mkdir()                                # Source sharing still reads it.
    unsettled.append(attempts[11])
    for path in unsettled:
        kept += [path/name for name in packs.LIVE_RECORD_NAMES]
    for path in attempts.values():
        kept += [path/name for name in ('ASSIGNMENT.json', 'WORKER_STATE.json', 'WORKER_PROFILE.json', 'OUTCOME.json')]
    with sqlite3.connect(part/'distributed/QUEUE.sqlite3') as db:
        db.execute('PRAGMA journal_mode=WAL')
        db.execute('CREATE TABLE jobs (job_id TEXT PRIMARY KEY, state TEXT, attempt_id TEXT)')
        db.executemany('INSERT INTO jobs VALUES (?, ?, ?)', rows)
    db.close()
    # The part's controller runs on this host and names its part, like run_rpe_pbs_controller.py.
    controller = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(600)', '--run-dir', str(part)])
    (part/'distributed/ENDPOINT.json').write_text(json.dumps({'pid': controller.pid, 'local_poll_ready': True}))
    try:
        yield part, lock, list(packed), kept
    finally:
        controller.kill()
        controller.wait()


def test_running_part_packs_only_launch_receipts_of_settled_attempts(running_worker_part, tmp_path):
    part, lock, packed, kept = running_worker_part
    original, before_kept = _snapshot(packed), _snapshot(kept)
    selected = packs.live_record_attempts(part)
    assert [job for job, _, _ in selected] == [_jid(n) for n in range(1, 7)]
    state = {}
    counts = packs.pack_live_attempt_records(part, tmp_path, state=state, attempts=4)
    # One whole group of four; the remaining two wait for more settled attempts.
    assert counts['packed'] == 1 and counts['attempts'] == 4 and counts['failures'] == 0
    manifest, = packs.manifests(part)
    data = json.loads(manifest.read_text())
    assert data['label'] == packs.LIVE_RECORDS+_jid(1)+'/'+_att(1) and data['base'] == 'worker'
    held = packs.held_attempts(data)
    assert held == {(_jid(n), _att(n)) for n in range(1, 5)} and packs.packed_attempts(data) == set()
    gone = [path for path in packed if path.parent.name in {_att(n) for n in range(1, 5)}]
    assert not any(path.exists() for path in gone) and _snapshot(kept) == before_kept
    assert all(path.exists() for path in set(packed)-set(gone))
    # The same process skips attempts without receipts; nothing is packed twice.
    assert packs.pack_live_attempt_records(part, tmp_path, state=state, attempts=2)['packed'] == 1
    assert packs.pack_live_attempt_records(part, tmp_path, state={}, attempts=1)['packed'] == 0
    assert not any(path.exists() for path in packed) and _snapshot(kept) == before_kept
    assert len(packs.manifests(part)) == 2

    # At the RUN end the ended-part pack takes the remaining records of the same attempts.
    totals = sweep.file_pack_sweep(part, lock, operation='attempt-records-pack', before_batch=lambda: None,
                                   workers=1)
    assert totals['packed'] == 1 and totals['failures'] == 0
    assert not (part/'worker'/_jid(1)/_att(1)/'ASSIGNMENT.json').exists()
    found, written = packs.extract_attempt_records(part, _att(1), tmp_path/'show')
    assert len(found) == 2 and {path.name for path in written} == {
        *packs.LIVE_RECORD_NAMES, 'ASSIGNMENT.json', 'WORKER_STATE.json', 'WORKER_PROFILE.json', 'OUTCOME.json'}
    for path in written:
        source = part/'worker'/path.relative_to(tmp_path/'show')
        if source in original:
            assert (path.read_bytes(), path.stat().st_mtime_ns) == original[source][::2]
    # Restoring by attempt brings back both packs; restoring everything brings back the rest.
    totals = sweep.file_pack_sweep(part, lock, operation='file-pack-restore', before_batch=lambda: None,
                                   workers=1, attempt=_att(1))
    assert totals['restored_files'] > 0 and all(path.exists() for path in gone[:6])
    sweep.file_pack_sweep(part, lock, operation='file-pack-restore', before_batch=lambda: None, workers=1)
    assert not packs.manifests(part)
    assert _snapshot(packed) == original and _snapshot(kept) == before_kept


def test_running_part_pack_reads_the_queue_once_and_packs_every_whole_group(running_worker_part, tmp_path,
                                                                            monkeypatch):
    part, _, packed, _ = running_worker_part
    reads, queue = [], packs._live_queue

    def counted(target):
        reads.append(target)
        return queue(target)

    monkeypatch.setattr(packs, '_live_queue', counted)
    checks = []
    # The stop request is seen between attempts: the group being filled is left alone.
    counts = packs.pack_live_attempt_records(part, tmp_path, state={}, attempts=2,
                                             stop=lambda: checks.append(1) or len(checks) > 3)
    assert counts['packed'] == 1 and counts['attempts'] == 2 and len(reads) == 1
    counts = packs.pack_live_attempt_records(part, tmp_path, state={}, attempts=2)
    assert counts['packed'] == 2 and counts['attempts'] == 4 and len(reads) == 2
    assert {held for manifest in packs.manifests(part)
            for held in packs.held_attempts(json.loads(manifest.read_text()))} == {
        (_jid(n), _att(n)) for n in range(1, 7)}
    assert not any(path.exists() for path in packed)


def test_running_part_of_another_host_is_left_to_that_host(running_worker_part, tmp_path, monkeypatch):
    part, _, packed, _ = running_worker_part
    original = _snapshot(packed)
    endpoint = part/'distributed/ENDPOINT.json'
    opened = []
    monkeypatch.setattr(packs, '_live_queue', lambda target: opened.append(target) or {})
    # The pid of a local process that runs something else, a pid absent here, and no endpoint.
    for pid in (os.getpid(), 2**22+12345, None):
        if pid is None:
            endpoint.unlink()
        else:
            endpoint.write_text(json.dumps({'pid': pid}))
        assert not packs.local_live_owner(part)
        assert packs.live_record_attempts(part) == []
        counts = packs.pack_live_attempt_records(part, tmp_path, state={}, attempts=1)
        assert counts['not_local'] == 1 and counts['packed'] == 0
    assert opened == [] and _snapshot(packed) == original


def test_running_part_pack_finishes_an_interrupted_publication(running_worker_part, tmp_path, monkeypatch):
    part, _, packed, kept = running_worker_part
    original, before_kept = _snapshot(packed), _snapshot(kept)
    victim = part/'worker'/_jid(2)/_att(2)/'WORKER_LAUNCH.json'
    unlink = Path.unlink

    def interrupted(path, *args, **kwargs):
        if path == victim:
            raise OSError('interrupted retirement')
        return unlink(path, *args, **kwargs)

    state = {}
    with monkeypatch.context() as patch:
        patch.setattr(Path, 'unlink', interrupted)
        counts = packs.pack_live_attempt_records(part, tmp_path, state=state, attempts=6)
    assert counts['failures'] == 1 and counts['packed'] == 0 and 'interrupted retirement' in counts['error']
    assert victim.exists() and len(packs.manifests(part)) == 1
    # The same process does not retry that group; a new process completes it first.
    assert packs.pack_live_attempt_records(part, tmp_path, state=state, attempts=6)['packed'] == 0
    assert victim.exists()
    counts = packs.pack_live_attempt_records(part, tmp_path, state={}, attempts=6)
    assert counts['finished'] == 1 and counts['packed'] == 0 and not victim.exists()
    assert not any(path.exists() for path in packed) and _snapshot(kept) == before_kept
    for manifest in packs.manifests(part):
        packs.restore_pack(part, manifest)
    assert _snapshot(packed) == original


def test_running_part_pack_refuses_a_receipt_changed_while_packing(running_worker_part, tmp_path, monkeypatch):
    part, _, packed, _ = running_worker_part
    original = _snapshot(packed)
    target = part/'worker'/_jid(1)/_att(1)/'PBS_ATTEMPT_OWNER.json'
    prepare = packs.prepare_pack

    def changed(*args, **kwargs):
        prepared = prepare(*args, **kwargs)
        target.write_text('{"changed": true}')
        return prepared

    monkeypatch.setattr(packs, 'prepare_pack', changed)
    counts = packs.pack_live_attempt_records(part, tmp_path, state={}, attempts=6)
    assert counts['failures'] == 1 and not packs.manifests(part)
    assert {path: value for path, value in _snapshot(packed).items() if path != target} == {
        path: value for path, value in original.items() if path != target}
