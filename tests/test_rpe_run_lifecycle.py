import fcntl
import gzip
import json
import os
from pathlib import Path
import shutil
import sqlite3
import sys
import time
import types

import pytest

import maintain_rpe_run_lifecycle as M
import run_rpe_pbs_storage_worker as W
import sweep_rpe_pbs_ended_storage as sweep
from rpe_hchain_q3 import write_compressed_proof
from trottertracks import rpe_pbs_file_pack as packs
from trottertracks import rpe_q3_retention
from trottertracks import rpe_run_lifecycle as L
from trottertracks import rpe_worker_storage as S
from trottertracks.rpe_pbs_delivery_retention import require_ended
from trottertracks.rpe_q3_coordinator import digest, staged_result_digest, verified_staged_result
from trottertracks.rpe_q3_retention import retained_proofs
from trottertracks.rpe_saved_report import PREVIOUS_LOG, archive_path, read_saved_report

PHYSICAL = 'a'*32
NAME = '1'*20
OTHER = '2'*20


def session(run, token, *, end=None, start=True, epoch=1.0, job='pbs.1', scheduler=None, pilot=True):
    directory = run/'allocations'/token
    directory.mkdir(parents=True)
    if start:
        (directory/'SESSION_START.json').write_text(json.dumps(dict(job_id=job, epoch=epoch)))
    if end is not None:
        (directory/'SESSION_END.json').write_text(json.dumps(end))
    if pilot:
        (directory/'PILOT.json').write_text(json.dumps(dict(token=PHYSICAL)))
    if scheduler is not None:
        (directory/'ALLOCATION_END.json').write_text(json.dumps(dict(
            token=token, physical_token=PHYSICAL, job_id=job, job_state=scheduler,
            job_name='RPE'+PHYSICAL[:12], epoch=epoch+1)))
    return directory


def normal_end(epoch=2.0):
    return dict(reason='WORKER_EXIT', returncode=0, epoch=epoch)


def make_part(run, name='example', *, handoff=True):
    part = run/'independent-search/parts'/name
    part.mkdir(parents=True)
    (part/'OWNER.lock').touch()
    if handoff:
        (part/'STOP_REQUESTED.json').write_text('{"reason":"PBS_BLOCK_HANDOFF"}')
    return part


def ended_run(root, name=NAME, *, epoch=1.0):
    run = root/'H4'/name
    session(run, 'w'*8, end=normal_end(epoch+1), epoch=epoch)
    return run, make_part(run)


def interrupted_run(root, name=NAME, *, epoch=1.0):
    run = root/'H4'/name
    session(run, 'w'*8, end=dict(reason='WORKER_ERROR', returncode=1, epoch=epoch+1), epoch=epoch,
            scheduler='F')
    return run, make_part(run, handoff=False)


def accepted_proof(part, jid='a'*20, attempt='b'*32):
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
    row = ('PR_DF', jid, 'ACCEPTED', attempt, completion, digest(request))
    return row, stage, job, source, completion


def write_ledger(part, rows):
    (part/'distributed').mkdir(exist_ok=True)
    with sqlite3.connect(part/'distributed/QUEUE.sqlite3') as db:
        db.execute('CREATE TABLE jobs(method,job_id,state,attempt_id,completion_sha256,request_sha256)')
        db.executemany('INSERT INTO jobs VALUES(?,?,?,?,?,?)', rows)


def controller_records(part, jobs):
    written = {}
    for index, jid in enumerate(jobs):
        readiness = part/'distributed/q3-readiness'/jid
        checks = part/'distributed/publication_checks'/jid
        readiness.mkdir(parents=True)
        checks.mkdir(parents=True)
        for path, value in ((readiness/'READINESS.json', dict(observations={'h': dict(readiness_seconds=index)})),
                            (readiness/'CONTROLLER_SCOPE.json', dict(scope=jid)),
                            (checks/('c'*32+'.json'), dict(completion_sha256=jid))):
            path.write_text(json.dumps(value))
            written[path] = path.read_bytes()
    return written


@pytest.fixture
def storage_lock(tmp_path):
    lock = tmp_path/'storage/STORAGE_COPY_RECLAIM.lock'
    lock.parent.mkdir()
    lock.touch()
    return lock


def test_run_states_follow_session_evidence(tmp_path):
    run = tmp_path/'H4'/NAME
    assert L.run_state(run) is None
    session(run, 'w'*8, end=normal_end())
    part = make_part(run)
    assert L.run_state(run)['state'] == 'ENDED'
    (part/'STOP_REQUESTED.json').unlink()
    assert L.run_state(run)['state'] == 'INTERRUPTED'
    (part/'STOP_REQUESTED.json').write_text('{"reason":"PBS_BLOCK_HANDOFF"}')

    late = session(run, 'x'*8)
    assert L.run_state(run) == dict(state='OPEN', open_session='x'*8)
    # A scheduler receipt of another job does not close the session.
    (late/'ALLOCATION_END.json').write_text(json.dumps(dict(
        token='x'*8, physical_token=PHYSICAL, job_id='pbs.2', job_state='F', job_name='RPE'+PHYSICAL[:12])))
    assert L.run_state(run)['state'] == 'OPEN'
    (late/'ALLOCATION_END.json').write_text(json.dumps(dict(
        token='x'*8, physical_token=PHYSICAL, job_id='pbs.1', job_state='X', job_name='RPE'+PHYSICAL[:12],
        epoch=7.0)))
    state = L.run_state(run)
    assert state['state'] == 'INTERRUPTED' and state['ended_epoch'] == 7.0
    assert [row['kind'] for row in state['sessions']] == ['WORKER_EXIT', 'SCHEDULER_END']

    detached = session(run, 'y'*8, start=False, end=dict(reason='DETACHED_BEFORE_START', epoch=3.0))
    assert L.session_closure(detached)['kind'] == 'DETACHED_BEFORE_START'


def test_end_record_is_invalidated_by_a_reopened_run(tmp_path):
    run, _ = ended_run(tmp_path)
    record = L.record_end(run)
    assert record['state'] == 'ENDED' and L.current_end_record(run) == record
    assert L.record_end(run) == record  # Unchanged evidence keeps the record.
    session(run, 'x'*8)
    assert L.record_end(run) is None and L.current_end_record(run) is None
    assert L.maintainable_generation(run) is None
    (run/'allocations'/('x'*8)/'SESSION_END.json').write_text(json.dumps(normal_end(5.0)))
    assert L.current_end_record(run) is None
    assert L.record_end(run)['ended_epoch'] == 5.0
    assert L.maintainable_generation(run)[0] == ['ENDED']
    with pytest.raises(ValueError, match='interrupted'):
        L.record_end(run, waive_hold='operator')


def test_interrupted_run_needs_record_hold_and_no_operator_hold(tmp_path):
    started = time.time()
    run, part = interrupted_run(tmp_path, epoch=started)
    ended = started+1
    assert L.run_state(run)['state'] == 'INTERRUPTED'
    assert L.maintainable_generation(run, now=ended+10**6) is None  # No record yet.
    with pytest.raises((OSError, ValueError)):
        require_ended(part)
    assert S._ended_namespace_generation(run) is None

    L.record_end(run)
    assert L.maintainable_generation(run, now=ended+10) is None
    assert L.maintainable_generation(run, now=ended+L.INTERRUPTED_HOLD_SECONDS)[0] == ['INTERRUPTED']
    assert not L.closed_interrupted_part(part)
    with pytest.raises((OSError, ValueError)):
        require_ended(part)

    waived = L.record_end(run, waive_hold='checked by operator')
    assert waived['hold_waived']['reason'] == 'checked by operator'
    assert L.record_end(run)['hold_waived'] == waived['hold_waived']  # Kept on unchanged evidence.
    require_ended(part)
    assert S._ended_namespace_generation(run) == L.interrupted_generation(run)
    # The measurement path keeps its own scheduler-end acceptance.
    assert S._ended_namespace_generation(run, measurement=True)[0][1] == 'ALLOCATION_END'

    (run/L.HOLD_RECORD).write_text('{"reason":"inspect"}')
    assert not L.closed_interrupted_part(part) and S._ended_namespace_generation(run) is None
    with pytest.raises((OSError, ValueError)):
        require_ended(part)
    (run/L.HOLD_RECORD).unlink()
    require_ended(part)
    other = make_part(run, 'later')
    assert L.current_end_record(run) is None  # A new part changes the evidence.
    assert not L.closed_interrupted_part(other)


def test_settled_record_groups_keep_unsettled_and_linked_records(tmp_path):
    part = make_part(tmp_path/'H4'/NAME)
    controller_records(part, ['a'*20, 'b'*20, 'c'*20])
    os.link(part/'distributed/q3-readiness'/('c'*20)/'READINESS.json', tmp_path/'linked')
    groups = L.settled_record_groups(part, 'distributed/q3-readiness', {'a'*20, 'c'*20})
    assert [(label, [path.relative_to(part).as_posix() for path in files]) for label, files in groups] == [
        (L.SETTLED_RECORD_LABEL+'a'*20, ['distributed/q3-readiness/'+'a'*20+'/CONTROLLER_SCOPE.json',
                                          'distributed/q3-readiness/'+'a'*20+'/READINESS.json'])]
    assert len(L.settled_record_groups(part, 'distributed/publication_checks', {'a'*20, 'b'*20},
                                       jobs_per_pack=1)) == 2
    assert L.settled_record_groups(part, 'distributed/other', {'a'*20}) == []


@pytest.fixture
def ended_molecule(tmp_path, storage_lock):
    if shutil.which('zstd') is None:
        pytest.skip('Zstandard CLI is unavailable')
    root = tmp_path/'runs'
    run, part = ended_run(root)
    row, stage, job, source, completion = accepted_proof(part)
    settled = ['d'*20, 'e'*20, 'f'*20, 'g'*20]
    pending = '9'*20
    write_ledger(part, [row, *[('PREPARATION:X', jid, 'ACCEPTED', 'c'*32, 'x', 'y') for jid in settled],
                        ('PR_DF', pending, 'RUNNING', 'c'*32, None, 'y')])
    records = controller_records(part, [row[1], *settled, pending])
    (part/'ROUND_RESULT.json').write_text(json.dumps(dict(rows=[dict(value=n % 7) for n in range(20000)])))
    report = json.loads((part/'ROUND_RESULT.json').read_bytes())
    superseded = superseded_attempt(part, row[1])
    return types.SimpleNamespace(root=root, molecule=root/'H4', run=run, part=part, lock=storage_lock,
                                 stage=stage, job=job, source=source, completion=completion,
                                 records=records, pending=pending, report=report, superseded=superseded)


def superseded_attempt(part, jid, attempt='f'*32, *, state='SUPERSEDED'):
    """A worker attempt that completed, was requeued, and lost to the accepted attempt."""
    directory = part/'worker'/jid/attempt
    directory.mkdir(parents=True)
    (directory/'ASSIGNMENT.json').write_text(json.dumps(dict(job_id=jid, attempt_id=attempt)))
    retired = dict(event='Q3_TECHNICAL_REQUEUED', host_id='pbs0', job_id=jid, attempt_id=attempt)
    (directory/'WORKER_STATE.json').write_text(json.dumps(dict(state=state, detail=dict(retired_attempt=retired))))
    proof = directory/'HCHAIN_RESULT.json.gz'
    write_compressed_proof(proof, {'superseded': list(range(2000))})
    return proof


def test_lifecycle_pass_compacts_settled_storage_and_restores_exactly(ended_molecule):
    case = ended_molecule
    active = case.molecule/OTHER
    session(active, 'z'*8)  # The caller's own live RUN is never touched.
    result = M.lifecycle_pass(case.molecule, case.lock, active_namespace=active)
    assert result['status'] == 'COMPLETE' and result['run'] == NAME and result['state'] == 'ENDED'
    assert result['recorded'] == [dict(run=NAME, state='ENDED')]
    assert json.loads((case.run/L.END_RECORD).read_bytes())['state'] == 'ENDED'

    proof = retained_proofs(case.stage, case.job)[case.source.name]
    assert proof.encoding == rpe_q3_retention.ZSTD
    assert verified_staged_result(case.stage, case.job, case.completion)
    assert not (case.part/'ROUND_RESULT.json').exists()
    assert read_saved_report(case.part/'ROUND_RESULT.json') == case.report

    kept = {path for path in case.records if case.pending in path.parts}
    assert all(path.exists() for path in kept)
    assert not any(path.exists() for path in set(case.records)-kept)
    assert not (case.part/'distributed/q3-readiness'/('d'*20)).exists()
    labels = {json.loads(manifest.read_bytes())['label'] for manifest in packs.manifests(case.part)}
    assert labels == {L.SETTLED_RECORD_LABEL+'a'*20}  # One pack per record directory.
    assert len(packs.manifests(case.part)) == 2

    progress = json.loads((case.run/L.LIFECYCLE_RECORD).read_bytes())
    steps = progress['parts']['example']
    assert progress['complete'] and set(steps) == set(M.STEPS)
    assert all(entry['done'] and 'error' not in entry for entry in steps.values())
    assert steps['q3-zstd']['totals']['archived'] == 1
    assert steps['readiness-pack']['totals']['files'] == 10
    assert steps['superseded-proofs']['totals']['proofs'] == 1
    assert not case.superseded.exists()
    logged, = [json.loads(line) for line in (case.part/L.SUPERSEDED_LOG).read_bytes().splitlines()]
    assert logged['path'] == case.superseded.relative_to(case.part).as_posix()
    assert logged['retired_attempt']['event'] == 'Q3_TECHNICAL_REQUEUED' and len(logged['sha256']) == 64
    assert M.lifecycle_pass(case.molecule, case.lock, active_namespace=active)['status'] == 'IDLE'
    assert not (active/L.END_RECORD).exists()

    for base in ('distributed/q3-readiness', 'distributed/publication_checks'):
        totals = sweep.file_pack_sweep(case.part, case.lock, operation='file-pack-restore', base=base,
                                       before_batch=lambda: None, workers=1)
        assert totals['failures'] == 0
    assert {path: path.read_bytes() for path in case.records} == case.records
    row, = M.status(case.molecule)[:1]
    assert row['run'] == NAME and row['complete'] and row['recorded']


def test_lifecycle_reports_step_keeps_an_earlier_archive_as_a_previous_version(ended_molecule):
    case = ended_molecule
    report = case.part/'ROUND_RESULT.json'
    current = report.read_bytes()
    earlier = json.dumps(dict(rows=[dict(value=n % 5) for n in range(30000)])).encode()
    archive_path(report).write_bytes(gzip.compress(earlier))  # compacted, then the part rewrote its report
    assert read_saved_report(report) == case.report
    result = M.lifecycle_pass(case.molecule, case.lock)
    assert result['status'] == 'COMPLETE'
    entry = json.loads((case.run/L.LIFECYCLE_RECORD).read_bytes())['parts']['example']['reports']
    assert 'error' not in entry and entry['totals']['previous_archives'] == 1 and entry['totals']['reports'] == 1
    kept, = case.part.glob('ROUND_RESULT.previous-*.json.gz')
    assert gzip.decompress(kept.read_bytes()) == earlier
    assert not report.exists() and gzip.decompress(archive_path(report).read_bytes()) == current
    assert read_saved_report(report) == case.report
    logged, = [json.loads(line) for line in (case.part/PREVIOUS_LOG).read_bytes().splitlines()]
    assert logged['previous'] == kept.name


def test_retiring_a_previous_report_archive_does_not_need_an_ended_part(tmp_path, storage_lock):
    import compact_rpe_pbs_reports as reports

    run = tmp_path/'runs'/'H4'/NAME
    session(run, 'w'*8)  # still open
    part = make_part(run)
    report = part/'ROUND_RESULT.json'
    report.write_text(json.dumps(dict(value='current')))
    archive_path(report).write_bytes(gzip.compress(json.dumps(dict(value='earlier')).encode()))
    with pytest.raises((OSError, ValueError)):
        require_ended(part)
    with pytest.raises((OSError, ValueError)):
        reports.run(part, storage_lock, report=lambda row: None)  # compaction needs an ended part
    row, = reports.run(part, storage_lock, retire=True, report=lambda row: None)
    assert row['previous']['previous'].startswith('ROUND_RESULT.previous-')
    assert report.read_text() == json.dumps(dict(value='current'))  # the ordinary report is not changed
    assert not archive_path(report).exists()
    assert reports.run(part, storage_lock, retire=True, report=lambda row: None) == []


def test_lifecycle_pass_resumes_after_its_budget_and_finishes_partial_packs(ended_molecule, monkeypatch):
    case = ended_molecule
    calls = []
    original = dict(M.STEP_ACTIONS)

    def counted(name):
        def step(part, entry, context):
            calls.append(name)
            return original[name](part, entry, context)
        return step

    monkeypatch.setattr(M, 'STEP_ACTIONS', {name: counted(name) for name in M.STEPS})
    first = M.lifecycle_pass(case.molecule, case.lock, stop=lambda: 'attempt-records-pack' in calls)
    assert first['status'] == 'STOPPED' and first['reason'] == 'PASS_BUDGET'
    assert calls == ['q3-zstd', 'superseded-proofs', 'attempt-records-pack']
    progress = json.loads((case.run/L.LIFECYCLE_RECORD).read_bytes())
    assert progress['parts']['example']['q3-zstd']['after_job_id'] == 'a'*20 and not progress['complete']

    # An interrupted readiness publication: the manifest is durable, some originals remain.
    unlink = Path.unlink

    def interrupted(path, *args, **kwargs):
        if path.name == 'CONTROLLER_SCOPE.json' and 'e'*20 in path.parts:
            raise OSError('interrupted retirement')
        return unlink(path, *args, **kwargs)

    calls.clear()
    with monkeypatch.context() as patch:
        patch.setattr(Path, 'unlink', interrupted)
        second = M.lifecycle_pass(case.molecule, case.lock)
    # The budget stopped the records pack before its batch (the superseded attempt's records).
    assert second['status'] == 'COMPLETE' and calls[0] == 'attempt-records-pack'
    progress = json.loads((case.run/L.LIFECYCLE_RECORD).read_bytes())
    assert 'interrupted retirement' in progress['parts']['example']['readiness-pack']['error']

    # A reopened and re-ended RUN starts over; finished items are not redone.
    late = session(case.run, 'x'*8, epoch=10.0)
    assert M.lifecycle_pass(case.molecule, case.lock)['status'] == 'IDLE'
    (late/'SESSION_END.json').write_text(json.dumps(normal_end(11.0)))
    calls.clear()
    third = M.lifecycle_pass(case.molecule, case.lock)
    assert third['status'] == 'COMPLETE' and third['recorded'] == [dict(run=NAME, state='ENDED')]
    assert calls == list(M.STEPS)
    progress = json.loads((case.run/L.LIFECYCLE_RECORD).read_bytes())
    steps = progress['parts']['example']
    assert steps['q3-zstd']['totals']['archived'] == 0
    assert steps['readiness-pack']['totals']['reclaimed_bytes'] > 0  # Finished the durable pack.
    assert not (case.part/'distributed/q3-readiness'/('e'*20)).exists()


def test_lifecycle_pass_skips_read_runs_and_yields_to_other_passes(ended_molecule):
    case = ended_molecule
    reader = case.root/'H6'/OTHER
    directory = session(reader, 'r'*8)
    (directory/'SPEC.json').write_text(json.dumps(dict(predecessor=str(case.run))))
    result = M.lifecycle_pass(case.molecule, case.lock)
    assert result['status'] == 'IDLE' and result['deferred'] == {NAME: 'LIVE_READER'}
    assert case.source.exists() and (case.part/'ROUND_RESULT.json').exists()
    assert not (case.run/L.LIFECYCLE_RECORD).exists() and not (case.run/L.END_RECORD).exists()

    # A reader whose controller code reads the Zstandard archives still allows the Q3 step only.
    worker_root = Path(rpe_q3_retention.__file__).resolve().parents[2]
    (directory/'CONTROLLER_ROLLOVER.json').write_text(json.dumps(dict(worker_root=str(worker_root))))
    partial = M.lifecycle_pass(case.molecule, case.lock)
    assert partial['status'] == 'PARTIAL' and partial['steps'] == ['q3-zstd']
    assert retained_proofs(case.stage, case.job)[case.source.name].encoding == rpe_q3_retention.ZSTD
    assert (case.part/'ROUND_RESULT.json').exists() and all(path.exists() for path in case.records)
    again = M.lifecycle_pass(case.molecule, case.lock)
    assert again['status'] == 'IDLE' and again['deferred'] == {NAME: 'LIVE_READER'}
    (directory/'SESSION_END.json').write_text(json.dumps(normal_end()))

    with (case.lock.with_name(M.GUARD)).open('a+b') as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert M.lifecycle_pass(case.molecule, case.lock) == dict(status='BUSY')
    assert M.lifecycle_pass(case.molecule, case.lock)['status'] == 'COMPLETE'


def test_interrupted_run_waits_for_its_hold_and_keeps_unsettled_items(tmp_path, storage_lock):
    if shutil.which('zstd') is None:
        pytest.skip('Zstandard CLI is unavailable')
    started = time.time()-L.INTERRUPTED_HOLD_SECONDS-100
    run, part = interrupted_run(tmp_path/'runs', epoch=started)
    row, stage, job, source, completion = accepted_proof(part)
    write_ledger(part, [row, ('PR_DF', '9'*20, 'UNKNOWN', 'c'*32, None, 'y')])
    records = controller_records(part, [row[1], '9'*20])
    molecule = tmp_path/'runs/H4'
    result = M.lifecycle_pass(molecule, storage_lock, now=started+10)
    assert result['recorded'] == [dict(run=NAME, state='INTERRUPTED')]
    assert result['status'] == 'RECORDED' and result['deferred'] == {NAME: 'HELD'}
    assert source.exists()
    held = M.lifecycle_pass(molecule, storage_lock)
    assert held['status'] == 'COMPLETE' and held['state'] == 'INTERRUPTED'
    assert retained_proofs(stage, job)[source.name].encoding == rpe_q3_retention.ZSTD
    assert verified_staged_result(stage, job, completion)
    assert all(path.exists() for path in records if '9'*20 in path.parts)


def test_storage_worker_runs_the_lifecycle_after_maintenance(tmp_path, monkeypatch):
    policy = dict(sample_path=str(tmp_path/'SAMPLE.json'), exclusion_file=str(tmp_path/'storage/EXCLUDED.json'))
    seen, results = [], [dict(status='STOPPED'), dict(status='IDLE')]

    def lifecycle_pass(molecule, lock, *, active_namespace, stop):
        seen.append((molecule, lock, active_namespace, stop()))
        result = results.pop(0)
        if isinstance(result, Exception):
            raise result
        return result

    monkeypatch.setitem(sys.modules, 'maintain_rpe_run_lifecycle',
                        types.SimpleNamespace(lifecycle_pass=lifecycle_pass))
    clock = iter([0, 0, 1, 1, 1900, 1900]).__next__
    schedule = {}
    assert W.run_lifecycle_maintenance(dict(policy, run_lifecycle=False), 'm', 'a', lambda: False,
                                       schedule) is None
    assert W.run_lifecycle_maintenance(policy, 'm', 'a', lambda: False, schedule,
                                       clock=clock) == dict(status='STOPPED')
    assert seen == [('m', tmp_path/'storage/STORAGE_COPY_RECLAIM.lock', 'a', False)]
    assert schedule == dict(next=0)
    assert W.run_lifecycle_maintenance(policy, 'm', 'a', lambda: False, schedule,
                                       clock=clock) == dict(status='IDLE')
    assert schedule == dict(next=1+W.RUN_LIFECYCLE_IDLE_SECONDS)
    assert W.run_lifecycle_maintenance(policy, 'm', 'a', lambda: False, schedule, clock=clock) is None
    results.append(RuntimeError('broken'))
    error = W.run_lifecycle_maintenance(policy, 'm', 'a', lambda: False, schedule, clock=clock)
    assert error == dict(status='ERROR', error='RuntimeError: broken')
    assert schedule['next'] == 1900+W.RUN_LIFECYCLE_IDLE_SECONDS


def test_storage_worker_packs_settled_launch_receipts_of_the_running_run(tmp_path, monkeypatch):
    from trottertracks import rpe_pbs_file_pack as packs

    storage = tmp_path/'storage'
    storage.mkdir()
    policy = dict(sample_path=str(tmp_path/'SAMPLE.json'), exclusion_file=str(storage/'EXCLUDED.json'))
    namespace = tmp_path/'run'
    for name in ('b', 'a', 'c'):
        (namespace/'independent-search/parts'/name/'worker').mkdir(parents=True)
    (namespace/'independent-search/parts/c/worker').rmdir()   # Not a worker part.
    seen, results = [], {'a': dict(packed=1, attempts=256), 'b': dict(packed=0)}

    def pack(part, scratch, *, state, stop):
        seen.append((part.name, Path(scratch).is_dir(), stop()))
        state['seen'] = state.get('seen', 0)+1
        result = results[part.name]
        if isinstance(result, Exception):
            raise result
        return result

    monkeypatch.setattr(packs, 'pack_live_attempt_records', pack)
    clock = iter([0, 0, 5, 5, 1900, 3800, 3800]).__next__
    schedule, state = {}, {}
    assert W.run_live_record_maintenance(dict(policy, live_attempt_records=False), namespace, lambda: False,
                                         schedule, state) is None
    result = W.run_live_record_maintenance(policy, namespace, lambda: False, schedule, state, clock=clock)
    assert result['status'] == 'CHECKED' and result['parts'] == {'a': dict(packed=1, attempts=256)}
    assert result['packed'] == 1 and result['attempts'] == 256 and result['reclaimed_bytes'] == 0
    assert [name for name, *_ in seen] == ['a', 'b'] and all(scratch for _, scratch, _ in seen)
    assert state == {'a': {'seen': 1}, 'b': {'seen': 1}}
    assert schedule == dict(next=W.LIVE_RECORDS_IDLE_SECONDS)
    assert W.run_live_record_maintenance(policy, namespace, lambda: False, schedule, state, clock=clock) is None
    schedule.clear()
    # Another maintenance owner holds the molecule lock: change nothing, try at the next maintenance pass.
    with (storage/'STORAGE_COPY_RECLAIM.lock').open('a+b') as owner:
        fcntl.flock(owner, fcntl.LOCK_EX)
        busy = W.run_live_record_maintenance(policy, namespace, lambda: False, schedule, state, clock=clock)
    assert busy['status'] == 'BUSY' and len(seen) == 2 and schedule == dict(next=0)
    # A pass that used its budget also continues at the next maintenance pass.
    stopped = W.run_live_record_maintenance(policy, namespace, lambda: True, schedule, state, clock=clock)
    assert stopped['status'] == 'STOPPED' and schedule == dict(next=0) and len(seen) == 2
    results['a'] = RuntimeError('broken')
    error = W.run_live_record_maintenance(policy, namespace, lambda: False, schedule, state, clock=clock)
    assert error['status'] == 'ERROR' and error['error'] == 'RuntimeError: broken'
    assert schedule['next'] == 3800+W.LIVE_RECORDS_IDLE_SECONDS


def test_lifecycle_pass_writes_few_ended_runs_per_pass(tmp_path, storage_lock):
    started = time.time()
    names = ['3'*20, '4'*20, '5'*20]
    for name in names:
        interrupted_run(tmp_path/'runs', name, epoch=started)
    molecule = tmp_path/'runs/H4'
    first = M.lifecycle_pass(molecule, storage_lock)
    assert first['status'] == 'RECORDED' and len(first['recorded']) == M.RECORDS_PER_PASS == 2
    second = M.lifecycle_pass(molecule, storage_lock)
    assert second['status'] == 'RECORDED' and second['recorded'] == [dict(run=names[2], state='INTERRUPTED')]
    third = M.lifecycle_pass(molecule, storage_lock)
    assert third['status'] == 'IDLE' and third['deferred'] == {name: 'HELD' for name in names}
    assert [row['recorded'] for row in M.status(molecule)] == [True]*3


def test_superseded_proofs_select_only_untransferred_replaced_attempts(tmp_path):
    run, part = ended_run(tmp_path/'runs')
    row, stage, job, source, _ = accepted_proof(part)
    jid = row[1]
    lost = superseded_attempt(part, jid, 'f'*32)
    running = superseded_attempt(part, jid, 'e'*32, state='COMPLETED_PENDING_TRANSFER')
    staged = superseded_attempt(part, jid, 'd'*32)
    (part/'distributed/transfers'/jid/('d'*32)).mkdir()  # the controller started receiving it
    linked = superseded_attempt(part, jid, 'c'*32)
    os.link(linked, tmp_path/'kept-elsewhere')
    other = superseded_attempt(part, '9'*20, 'f'*32)  # its job is not accepted
    shared = superseded_attempt(part, jid, '7'*32)
    (part/'worker'/jid/('7'*32)/'workspace').mkdir()  # ended-RUN source sharing may read it
    write_ledger(part, [row, ('PR_DF', '9'*20, 'QUEUED', None, None, 'y')])
    selected = L.superseded_proofs(part)
    assert selected == [(jid, 'f'*32, [lost])]
    freed = L.remove_superseded_proofs(part, selected)
    assert freed > 0 and not lost.exists()
    assert all(path.exists() for path in (running, staged, linked, other, shared, source))
    assert L.superseded_proofs(part) == []
    (part/'worker'/jid/('f'*32)/'WORKER_STATE.json').write_text(json.dumps(dict(state='TRANSFERRED')))
    with pytest.raises(ValueError, match='no longer SUPERSEDED'):
        L.remove_superseded_proofs(part, selected)
