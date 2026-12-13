from contextlib import closing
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
    # Exact fractions with power-of-two denominators, as in H-chain MSE bounds.
    bounds = [[(3**(400+index) * 7) | 1, 2**(1500+index)] for index in range(120)]
    write_compressed_proof(source, {'bounds': bounds*4, 'proof': list(range(3000))*60})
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
    root = tmp_path/'molecules'  # the PBS layout: historical mutation markers and measurement apply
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
    assert proof.encoding == rpe_q3_retention.HEXZ  # no live reader: hexadecimal digit runs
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
    assert calls == ['q3-zstd', 'q3-hex', 'superseded-proofs', 'attempt-records-pack']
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

    # A reader whose controller code reads the Zstandard archives, but not the
    # hexadecimal ones, still allows the Q3 step only, without hexadecimal runs.
    older = case.root/'older-worker'
    (older/'src/trottertracks').mkdir(parents=True)
    (older/'src/trottertracks/rpe_q3_retention.py').write_text(repr([
        rpe_q3_retention.ZSTD, rpe_q3_retention.ZSTD_LEGACY_GZIP, rpe_q3_retention.ZSTD_FILES]))
    (directory/'CONTROLLER_ROLLOVER.json').write_text(json.dumps(dict(worker_root=str(older))))
    partial = M.lifecycle_pass(case.molecule, case.lock)
    assert partial['status'] == 'PARTIAL' and partial['steps'] == ['q3-zstd']
    assert retained_proofs(case.stage, case.job)[case.source.name].encoding == rpe_q3_retention.ZSTD
    assert (case.part/'ROUND_RESULT.json').exists() and all(path.exists() for path in case.records)
    assert M.lifecycle_pass(case.molecule, case.lock)['deferred'] == {NAME: 'LIVE_READER'}

    # A reader of the current code also allows the hexadecimal re-encoding.
    worker_root = Path(rpe_q3_retention.__file__).resolve().parents[2]
    (directory/'CONTROLLER_ROLLOVER.json').write_text(json.dumps(dict(worker_root=str(worker_root))))
    partial = M.lifecycle_pass(case.molecule, case.lock)
    assert partial['status'] == 'PARTIAL' and partial['steps'] == ['q3-zstd', 'q3-hex']
    assert retained_proofs(case.stage, case.job)[case.source.name].encoding == rpe_q3_retention.HEXZ
    assert verified_staged_result(case.stage, case.job, case.completion)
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
    assert retained_proofs(stage, job)[source.name].encoding == rpe_q3_retention.HEXZ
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


def test_storage_worker_converts_settled_proofs_of_the_running_run_when_enabled(tmp_path, monkeypatch):
    import compact_rpe_pbs_q3_results as compact

    storage = tmp_path/'storage'
    storage.mkdir()
    policy = dict(sample_path=str(tmp_path/'SAMPLE.json'), exclusion_file=str(storage/'EXCLUDED.json'),
                  live_q3_hexz=True)
    namespace = tmp_path/'run'
    for name in ('b', 'a', 'c', 'd'):
        (namespace/'independent-search/parts'/name/'worker').mkdir(parents=True)
    (namespace/'independent-search/parts/c/worker').rmdir()   # Not a worker part.
    calls = []
    results = {'a': [dict(archived=2, reclaimed_bytes=9, retained_bytes=3, failures=0, unsettled=1,
                          next_job_id='1'*20),
                     dict(archived=0, reclaimed_bytes=0, retained_bytes=0, failures=0, unsettled=0,
                          next_job_id=None)],
               'b': [dict(archived=0, reclaimed_bytes=0, retained_bytes=0, failures=0, unsettled=0,
                          next_job_id=None)],
               'd': [dict(archived=0, reclaimed_bytes=0, retained_bytes=0, failures=0, not_local=1)]}

    def run(part, lock, **options):
        calls.append((part.name, lock.name, options['after_job_id'], options['live'], options['hex'],
                      options['samplers'], options['limit']))
        result = results[part.name]
        if isinstance(result, Exception):
            raise result
        return result.pop(0) if len(result) > 1 else result[0]

    monkeypatch.setattr(compact, 'run', run)
    clock = iter([0, 0, 5, 1900, 1900, 3800, 3800, 3801, 3801, 3802, 3802]).__next__
    schedule, state = {}, {}
    # Opt-in only.
    assert W.run_live_proof_maintenance(dict(policy, live_q3_hexz=None), namespace, lambda: False,
                                        schedule, state) is None
    result = W.run_live_proof_maintenance(policy, namespace, lambda: False, schedule, state, clock=clock)
    assert result['status'] == 'CHECKED' and result['archived'] == 2 and result['reclaimed_bytes'] == 9
    assert result['parts'] == {'a': dict(archived=2, reclaimed_bytes=9, retained_bytes=3, failures=0, unsettled=1),
                               'd': dict(not_local=1)}
    assert [call[:3] for call in calls] == [('a', 'STORAGE_COPY_RECLAIM.lock', None), ('b', 'STORAGE_COPY_RECLAIM.lock', None),
                                            ('d', 'STORAGE_COPY_RECLAIM.lock', None)]
    assert all(call[3:6] == (True, True, False) and call[6] == W.LIVE_PROOF_ROWS for call in calls)
    assert state == {'a': '1'*20, 'b': None} and schedule == dict(next=W.LIVE_PROOF_IDLE_SECONDS)
    assert W.run_live_proof_maintenance(policy, namespace, lambda: False, schedule, state, clock=clock) is None
    result = W.run_live_proof_maintenance(policy, namespace, lambda: False, schedule, state, clock=clock)
    assert calls[3][:3] == ('a', 'STORAGE_COPY_RECLAIM.lock', '1'*20) and state['a'] is None
    # The maintenance lock stayed busy: try again at the next maintenance pass.
    results['a'] = BlockingIOError()
    busy = W.run_live_proof_maintenance(policy, namespace, lambda: False, schedule, state, clock=clock)
    assert busy['status'] == 'BUSY' and schedule['next'] == 0
    stopped = W.run_live_proof_maintenance(policy, namespace, lambda: True, schedule, state, clock=clock)
    assert stopped['status'] == 'STOPPED' and schedule['next'] == 0
    results['a'] = RuntimeError('broken')
    error = W.run_live_proof_maintenance(policy, namespace, lambda: False, schedule, state, clock=clock)
    assert error['status'] == 'ERROR' and error['error'] == 'RuntimeError: broken'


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


# --------------------------------------------------------------------------
# Stage 3: seal of a compacted RUN, and its reuse by the storage measurement.
# --------------------------------------------------------------------------

from trottertracks import rpe_run_seal as seal_module

GIB = 1024**3


def manifest_rows(run):
    return list(seal_module.read_manifest(run/seal_module.RUN_SEAL_DIRECTORY/seal_module.MANIFEST))


def sealed_record(run):
    return json.loads((run/'RUN_SEAL/SEAL.json').read_bytes())


def measurement_key(molecule, run):
    return S._ended_storage_generation(molecule)[str(run)]


def test_lifecycle_pass_seals_the_compacted_run_with_every_file_digest(ended_molecule):
    case = ended_molecule
    result = M.lifecycle_pass(case.molecule, case.lock)
    assert result['status'] == 'COMPLETE' and result['sealed'] is True
    record = sealed_record(case.run)
    assert record['schema'] == S.RUN_SEAL_SCHEMA and record['run'] == NAME
    assert type(record['bytes_before']) is int and record['reduction_bytes'] == record['bytes_before']-record['bytes']
    assert record['bytes'] == S._parallel_used_bytes([str(case.run)], timeout=30, excluded_paths=(),
                                                     observations={})-(case.run/'RUN_SEAL/SEAL.json').stat().st_blocks*512
    rows = manifest_rows(case.run)
    files = {row['p']: row for row in rows if row['t'] == 'f'}
    # Every file below the RUN except the lifecycle's own records, each with its digest.
    expected = {path.relative_to(case.run).as_posix() for path in case.run.rglob('*')
                if path.is_file() and not path.is_symlink()
                and path.relative_to(case.run).parts[0] not in ('RUN_SEAL', 'RUN_LIFECYCLE.json',
                                                                 'STORAGE_HISTORY_MUTATION.lock')}
    assert set(files) == expected and record['counts']['files'] == len(expected)
    for relative, row in files.items():
        assert row['h'] == seal_module.file_sha256(case.run/relative) and row['s'] == (case.run/relative).stat().st_size
    assert [row['p'] for row in rows] == sorted((row['p'] for row in rows), key=lambda p: tuple(p.split('/')))
    assert record['manifest']['sha256'] == seal_module.file_sha256(case.run/'RUN_SEAL'/seal_module.MANIFEST)
    assert not (case.run/'RUN_SEAL'/seal_module.PARTIAL).exists()

    row, = M.status(case.molecule)
    assert row['sealed'] and row['bytes'] == record['bytes'] and row['bytes_before'] == record['bytes_before']
    # Sealed and verified: nothing left to do.
    assert M.lifecycle_pass(case.molecule, case.lock)['status'] == 'IDLE'


def test_seal_list_reads_a_hard_linked_file_once_for_all_its_names(ended_molecule, tmp_path):
    case = ended_molecule
    payload = case.run/'extra/a.bin'
    payload.parent.mkdir()
    payload.write_bytes(os.urandom(300_000))
    (case.run/'extra/deeper').mkdir()
    os.link(payload, case.run/'extra/b.bin')
    os.link(payload, case.run/'extra/deeper/c.bin')
    outside = tmp_path/'outside.bin'  # A name outside the RUN: its entry stays but changes nothing.
    outside.write_bytes(b'kept')
    os.link(outside, case.run/'extra/kept.bin')
    reads = []
    original = seal_module.file_sha256
    monkey = pytest.MonkeyPatch()
    monkey.setattr(seal_module, 'file_sha256', lambda path, *a, **k: reads.append(Path(path)) or original(path, *a, **k))
    try:
        assert M.lifecycle_pass(case.molecule, case.lock)['sealed'] is True
    finally:
        monkey.undo()
    record = sealed_record(case.run)
    files = {row['p']: row for row in manifest_rows(case.run) if row['t'] == 'f'}
    for relative, row in files.items():
        assert row['h'] == original(case.run/relative)
    inodes = {}
    for relative in files:
        info = (case.run/relative).stat()
        inodes[info.st_ino] = info.st_size
    hashed = [path for path in reads if case.run in path.parents]
    # Each non-empty file is read once; empty files need no read.
    assert len({path.stat().st_ino for path in hashed}) == len(hashed) == sum(1 for size in inodes.values() if size)
    assert record['hashed_bytes'] == sum(inodes.values())
    assert record['linked_files'] == len(files)-len(inodes) >= 2
    assert files['extra/b.bin']['h'] == files['extra/deeper/c.bin']['h'] == files['extra/a.bin']['h']


def test_seal_lists_an_unreadable_file_without_its_digest_and_an_empty_one_without_reading(ended_molecule):
    case = ended_molecule
    if os.geteuid() == 0:
        pytest.skip('root reads mode-000 files')
    locked = case.run/'extra/locked.bin'
    locked.parent.mkdir()
    locked.write_bytes(b'not readable')
    empty = case.run/'extra/empty.tmp'
    empty.touch()
    os.chmod(locked, 0)
    os.chmod(empty, 0)
    try:
        assert M.lifecycle_pass(case.molecule, case.lock)['sealed'] is True
        record = sealed_record(case.run)
        files = {row['p']: row for row in manifest_rows(case.run) if row['t'] == 'f'}
        assert files['extra/locked.bin']['h'] is None and files['extra/locked.bin']['e'] == 'EACCES'
        assert files['extra/empty.tmp']['h'] == seal_module.EMPTY_SHA256 and 'e' not in files['extra/empty.tmp']
        assert record['unreadable_files'] == 1
        # The metadata check accepts the listed entry; the sealed RUN stays sealed.
        assert seal_module.compare(case.run, case.run/'RUN_SEAL'/seal_module.MANIFEST)[0] == []
        assert M.lifecycle_pass(case.molecule, case.lock)['status'] == 'IDLE'
    finally:
        os.chmod(locked, 0o600)
        os.chmod(empty, 0o600)


def test_storage_measurement_reuses_a_current_seal_until_a_write_or_its_verification_lapses(ended_molecule,
                                                                                         monkeypatch):
    case = ended_molecule
    shm = case.part/'distributed/QUEUE.sqlite3-shm'
    shm.write_bytes(b'shm')
    assert M.lifecycle_pass(case.molecule, case.lock)['sealed']
    record = sealed_record(case.run)
    own = (case.run/'RUN_SEAL/SEAL.json').stat().st_blocks*512
    key = measurement_key(case.molecule, case.run)
    assert S.sealed_run_bytes(case.run, key) == record['bytes']+own
    # Not trusted with other end evidence, an old verification, or a stamp of another seal.
    assert S.sealed_run_bytes(case.run, [*key[:2], [['other']], key[3]]) is None
    assert S.sealed_run_bytes(case.run, key, now=record['sealed_epoch']+S.RUN_SEAL_TRUST_SECONDS+1) is None
    (case.run/'RUN_SEAL/VERIFIED.json').write_text(json.dumps(dict(sealed_epoch=1.0, verified_epoch=time.time())))
    assert S.sealed_run_bytes(case.run, key) is None
    (case.run/'RUN_SEAL/VERIFIED.json').unlink()

    # S7: an shm-only change leaves the sealed RUN excluded from the measurement walk.
    shm.write_bytes(b'updated shm')
    assert M.verify_seal(case.run, record, stop=lambda: False)['status'] == 'VERIFIED'
    own += (case.run/'RUN_SEAL/VERIFIED.json').stat().st_blocks*512
    assert S.sealed_run_bytes(case.run, measurement_key(case.molecule, case.run)) == record['bytes']+own
    sample = case.root/'usage.json'
    policy = dict(limit_bytes=100*GIB, roots=[str(case.molecule)], sample_path=str(sample),
                  cleanup_on_completion=True)
    identity = S.policy_identity(policy)
    report = dict(used_bytes=8192, accepting_new_jobs=True, measurement_seconds=1, historical_renewal_seconds=1)
    sample.write_text(json.dumps(dict(policy=identity, sampled_epoch=time.time(), report=report)))
    scans = []
    actual = S._parallel_used_bytes

    def scan(roots, **kw):
        scans.append(tuple(roots))
        return actual(roots, **kw)
    monkeypatch.setattr(S, '_parallel_used_bytes', scan)
    seen = {}
    used, _ = S._historical_storage_measure(policy, identity, sample, timeout=10, observations=seen)
    assert seen[str(case.run)] == dict(bytes=record['bytes']+own, reused=True, sealed=True)
    assert scans == [(str(case.molecule),)]  # the molecule walk excluding the sealed RUN
    assert used >= record['bytes']
    sample.with_suffix('.ended-runs').mkdir(exist_ok=True)
    assert S.renew_ended_storage_subtotals(policy, sample, timeout=10) is not None
    assert scans == [(str(case.molecule),)]

    # A managed write ends the reuse: the RUN is measured again and sealed again.
    with S.historical_storage_mutation(case.run):
        (case.run/'NOTE.txt').write_text('operator note')
    assert S.sealed_run_bytes(case.run, measurement_key(case.molecule, case.run)) is None
    seen = {}
    S._historical_storage_measure(policy, identity, sample, timeout=10, observations=seen)
    assert 'sealed' not in seen[str(case.run)] and (str(case.run),) in scans
    again = M.lifecycle_pass(case.molecule, case.lock)
    assert again['status'] == 'COMPLETE' and again['sealed']
    resealed = sealed_record(case.run)
    assert resealed['counts']['files'] == record['counts']['files']+1
    assert resealed['reused_files'] == record['counts']['files'] and resealed['hashed_bytes'] == len('operator note')
    assert S.sealed_run_bytes(case.run, measurement_key(case.molecule, case.run)) is not None


def test_seal_ignores_shm_touched_by_a_read_only_wal_connection(ended_molecule):
    case = ended_molecule
    queue = case.part/'distributed/QUEUE.sqlite3'
    shm = queue.with_name(queue.name+'-shm')
    wal = queue.with_name(queue.name+'-wal')
    with closing(sqlite3.connect(queue)) as writer:
        assert writer.execute('PRAGMA journal_mode=WAL').fetchone() == ('wal',)
        writer.execute('PRAGMA user_version=1')
        assert writer.execute('PRAGMA wal_checkpoint(TRUNCATE)').fetchone() == (0, 0, 0)
        saved_shm = shm.read_bytes()
    # Recreate the sidecars an ended WAL database can leave behind.
    shm.write_bytes(saved_shm)
    wal.touch()
    os.utime(shm, ns=(1_000_000_000, 1_000_000_000))
    assert M.lifecycle_pass(case.molecule, case.lock)['sealed']
    record = sealed_record(case.run)
    paths = {row['p'] for row in manifest_rows(case.run)}
    assert shm.relative_to(case.run).as_posix() not in paths
    assert {path.relative_to(case.run).as_posix() for path in (queue, wal)} <= paths
    before = shm.stat().st_mtime_ns
    with closing(sqlite3.connect(queue.as_uri()+'?mode=ro', uri=True)) as reader:
        assert reader.execute('SELECT count(*) FROM jobs').fetchone() == (6,)
    assert shm.stat().st_mtime_ns != before
    assert M.verify_seal(case.run, record, stop=lambda: False)['status'] == 'VERIFIED'


@pytest.mark.parametrize('name', ['QUEUE.sqlite3-wal', 'QUEUE.sqlite3-journal', 'QUEUE.sqlite3', 'saved-data',
                                  'unpaired-shm', 'directory-base-shm', 'symlink-base-shm'])
def test_seal_still_checks_data_and_shm_without_a_regular_base(ended_molecule, name):
    case = ended_molecule
    directory = case.part/'distributed'
    (directory/'directory-base').mkdir()
    (directory/'symlink-base').symlink_to('QUEUE.sqlite3')
    target = directory/name
    target.touch()
    assert M.lifecycle_pass(case.molecule, case.lock)['sealed']
    with target.open('ab') as stream:
        stream.write(b'changed')
    result = M.verify_seal(case.run, sealed_record(case.run), stop=lambda: False)
    assert result['status'] == 'SEAL_BROKEN'
    assert result['differences'] == [dict(path=target.relative_to(case.run).as_posix(), change='changed')]


@pytest.mark.parametrize('remove', [False, True], ids=['changed', 'removed'])
def test_verify_legacy_seal_with_shm_keeps_the_original_manifest(ended_molecule, monkeypatch, remove):
    case = ended_molecule
    shm = case.part/'distributed/QUEUE.sqlite3-shm'
    shm.write_bytes(b'old shm')
    with monkeypatch.context() as legacy:
        legacy.setattr(seal_module, '_has_regular_shm_base', lambda path: False)
        assert M.lifecycle_pass(case.molecule, case.lock)['sealed']
    assert shm.relative_to(case.run).as_posix() in {row['p'] for row in manifest_rows(case.run)}
    record = sealed_record(case.run)
    if remove:
        shm.unlink()
    else:
        shm.write_bytes(b'updated shm')
    assert M.verify_seal(case.run, record, stop=lambda: False)['status'] == 'VERIFIED'
    assert seal_module.manifest_matches(case.run, record)
    assert sealed_record(case.run) == record
    assert not (case.run/'RUN_SEAL'/seal_module.BROKEN).exists()


def test_seal_can_finish_listing_when_shm_changes(ended_molecule, monkeypatch):
    case = ended_molecule
    shm = case.part/'distributed/QUEUE.sqlite3-shm'
    shm.write_bytes(b'old shm')
    write_partial = seal_module.write_partial

    def change_shm_before_install(*args, **kwargs):
        complete = write_partial(*args, **kwargs)
        shm.write_bytes(b'changed during the listing')
        return complete

    monkeypatch.setattr(seal_module, 'write_partial', change_shm_before_install)
    result = M.lifecycle_pass(case.molecule, case.lock)
    assert result['status'] == 'COMPLETE' and result['sealed']
    assert sealed_record(case.run)['list_restarts'] == 0


def test_seal_resumes_a_legacy_partial_list_with_shm(ended_molecule, monkeypatch):
    case = ended_molecule
    shm = case.part/'distributed/QUEUE.sqlite3-shm'
    shm.write_bytes(b'old shm')
    partial = case.run/'RUN_SEAL'/seal_module.PARTIAL
    lifecycle_record = case.run/L.LIFECYCLE_RECORD

    def stop_after_shm():
        return partial.exists() and any(row['p'].endswith('-shm') for row in seal_module.read_manifest(partial))

    with monkeypatch.context() as legacy:
        legacy.setattr(seal_module, 'LIST_VERSION', seal_module.LEGACY_LIST_VERSION)
        legacy.setattr(seal_module, 'write_partial', lambda *a, write=seal_module.write_partial, **k:
                       write(*a, **dict(k, batch=1)))
        legacy.setattr(M, 'FLUSH_SECONDS', 0)
        stopped = M.lifecycle_pass(case.molecule, case.lock, stop=stop_after_shm)
    assert stopped['reason'] == 'PASS_BUDGET'
    progress = json.loads(lifecycle_record.read_bytes())
    del progress['seal']['list_version']  # Legacy progress had no explicit list version.
    lifecycle_record.write_text(json.dumps(progress))
    shm.write_bytes(b'changed after the cursor')
    assert M.lifecycle_pass(case.molecule, case.lock)['sealed']
    assert sealed_record(case.run)['list_restarts'] == 0
    paths = [row['p'] for row in manifest_rows(case.run)]
    assert len(paths) == len(set(paths))
    assert shm.relative_to(case.run).as_posix() in paths


def test_daily_verification_records_the_time_or_breaks_the_seal_on_an_unmanaged_change(ended_molecule):
    case = ended_molecule
    assert M.lifecycle_pass(case.molecule, case.lock)['sealed']
    record = sealed_record(case.run)
    later = time.time()+seal_module.VERIFY_SECONDS+1
    verified = M.lifecycle_pass(case.molecule, case.lock, now=later)
    assert verified['verification'] == dict(status='VERIFIED', run=NAME)
    stamp = json.loads((case.run/'RUN_SEAL/VERIFIED.json').read_bytes())
    assert stamp['sealed_epoch'] == record['sealed_epoch'] and stamp['counts'] == record['counts']
    key = measurement_key(case.molecule, case.run)
    blocks = sum((case.run/'RUN_SEAL'/name).stat().st_blocks*512 for name in ('SEAL.json', 'VERIFIED.json'))
    assert S.sealed_run_bytes(case.run, key) == record['bytes']+blocks
    assert M.lifecycle_pass(case.molecule, case.lock, now=later)['status'] == 'IDLE'  # verified just now

    # A write outside the managed paths is found by the next verification.
    target = case.part/'distributed/SUPERSEDED_PROOFS_REMOVED.jsonl'
    with target.open('ab') as stream:
        stream.write(b'{"unmanaged": true}\n')
    assert S.sealed_run_bytes(case.run, measurement_key(case.molecule, case.run)) is not None
    broken = M.lifecycle_pass(case.molecule, case.lock, now=later+seal_module.VERIFY_SECONDS+1)
    assert broken['verification']['status'] == 'SEAL_BROKEN'
    assert broken['verification']['differences'] == [dict(path=target.relative_to(case.run).as_posix(),
                                                          change='changed')]
    assert S.sealed_run_bytes(case.run, measurement_key(case.molecule, case.run)) is None
    assert M.status(case.molecule)[0]['sealed'] is False
    resealed = M.lifecycle_pass(case.molecule, case.lock)
    assert resealed['status'] == 'COMPLETE' and resealed['sealed']
    assert sealed_record(case.run)['breaks'] == 1 and not (case.run/'RUN_SEAL'/seal_module.BROKEN).exists()
    progress = json.loads((case.run/L.LIFECYCLE_RECORD).read_bytes())
    assert progress['seal']['breaks'][0]['differences'][0]['change'] == 'changed'


def test_seal_list_resumes_after_its_budget_and_restarts_when_the_run_changes(ended_molecule, monkeypatch):
    case = ended_molecule
    flushes = []
    monkeypatch.setattr(seal_module, 'write_partial', lambda *a, write=seal_module.write_partial, **k:
                        write(*a, **dict(k, batch=3)))
    original_flush = M.Context.flush

    def counted(self):
        flushes.append(1)
        return original_flush(self)
    monkeypatch.setattr(M.Context, 'flush', counted)
    monkeypatch.setattr(M, 'FLUSH_SECONDS', 0)
    calls = []

    def stop():
        progress = json.loads((case.run/L.LIFECYCLE_RECORD).read_bytes()) if (case.run/L.LIFECYCLE_RECORD).exists() else {}
        calls.append(1)
        return (progress.get('seal') or {}).get('entries', 0) >= 3
    first = M.lifecycle_pass(case.molecule, case.lock, stop=stop)
    assert first['status'] == 'STOPPED' and first['reason'] == 'PASS_BUDGET'
    progress = json.loads((case.run/L.LIFECYCLE_RECORD).read_bytes())
    assert progress['complete'] and progress['seal']['phase'] == 'list' and progress['seal']['entries'] >= 3
    partial = case.run/'RUN_SEAL'/seal_module.PARTIAL
    assert partial.stat().st_size == progress['seal']['offset']
    with partial.open('ab') as stream:  # an append after the last recorded state is cut back
        stream.write(b'{"p":"torn"')
    second = M.lifecycle_pass(case.molecule, case.lock)
    assert second['status'] == 'COMPLETE' and second['sealed']
    rows = manifest_rows(case.run)
    assert len({row['p'] for row in rows}) == len(rows) == sum(sealed_record(case.run)['counts'].values())-sealed_record(case.run)['counts']['file_bytes']

    # A RUN changed between its listing and the check is listed again.
    monkeypatch.undo()
    with S.historical_storage_mutation(case.run):
        (case.run/'NOTE.txt').write_text('changed')
    original_compare = seal_module.compare
    changed = []

    def compare_after_change(run, manifest, **kw):
        if not changed:
            changed.append(1)
            (case.run/'LATE.txt').write_text('late')  # unmanaged, after the listing
        return original_compare(run, manifest, **kw)
    monkeypatch.setattr(seal_module, 'compare', compare_after_change)
    restarted = M.lifecycle_pass(case.molecule, case.lock)
    assert restarted == dict(restarted, status='STOPPED', reason='SEAL_LIST_CHANGED')
    final = M.lifecycle_pass(case.molecule, case.lock)
    assert final['status'] == 'COMPLETE' and final['sealed']
    assert sealed_record(case.run)['list_restarts'] == 1
    assert {'NOTE.txt', 'LATE.txt'} <= {row['p'] for row in manifest_rows(case.run)}


def test_lifecycle_pass_can_be_limited_to_one_run(tmp_path, storage_lock):
    root = tmp_path/'molecules'
    first, _ = ended_run(root, NAME)
    second, _ = ended_run(root, OTHER, epoch=5.0)
    molecule = root/'H4'
    result = M.lifecycle_pass(molecule, storage_lock, only=OTHER)
    assert result['run'] == OTHER and result['status'] == 'COMPLETE' and result['recorded'] == [
        dict(run=OTHER, state='ENDED')]
    assert not (first/L.LIFECYCLE_RECORD).exists() and not (first/'RUN_SEAL').exists()
    assert (second/'RUN_SEAL/SEAL.json').exists()
    assert M.lifecycle_pass(molecule, storage_lock, only=OTHER)['status'] == 'IDLE'


def test_sealed_runs_are_verified_while_another_run_waits_for_its_reader(ended_molecule):
    case = ended_molecule
    assert M.lifecycle_pass(case.molecule, case.lock)['sealed']
    waiting, _ = ended_run(case.root, OTHER, epoch=5.0)
    directory = session(case.root/'H6'/('3'*20), 'r'*8)
    (directory/'SPEC.json').write_text(json.dumps(dict(predecessor=str(waiting))))
    later = time.time()+seal_module.VERIFY_SECONDS+1
    result = M.lifecycle_pass(case.molecule, case.lock, now=later)
    assert result['deferred'] == {OTHER: 'LIVE_READER'}
    assert result['verification'] == dict(status='VERIFIED', run=NAME)


def test_worker_ended_cleanup_does_not_revisit_a_run_sealed_after_an_idle_visit(ended_molecule):
    case = ended_molecule
    active = case.molecule/OTHER
    (active/'independent-search/parts').mkdir(parents=True)
    policy = dict(limit_bytes=100*GIB, roots=[str(case.molecule)], sample_path=str(case.lock.with_name('usage.json')),
                  cleanup_on_completion=True)
    history_path = case.lock.with_name('STORAGE_ENDED_CLEANUP.json')

    def cleanup():
        return S.reclaim_from_measurement(policy, {}, periodic=True, pbs_runs=case.molecule, active_namespace=active)

    def make_due(**fields):
        history = json.loads(history_path.read_bytes())
        history[str(case.run)].update(maintenance_clock={}, **fields)
        history_path.write_text(json.dumps(history))

    # The worker's first visit finds nothing; the lifecycle pass then seals the RUN.
    assert cleanup()['ended_namespace_checked'] == str(case.run)
    assert json.loads(history_path.read_bytes())[str(case.run)]['made_progress'] is False
    assert M.lifecycle_pass(case.molecule, case.lock)['sealed']
    assert S.sealed_run_bytes(case.run, measurement_key(case.molecule, case.run)) is not None

    # A due revisit is skipped: no mutation marker write, so the seal stays current.
    make_due()
    result = cleanup()
    assert 'ended_namespace_checked' not in result and result['ended_namespaces_sealed_idle'] == 1
    assert S.sealed_run_bytes(case.run, measurement_key(case.molecule, case.run)) is not None

    # A RUN whose last visit made progress is visited again (and is sealed again afterwards).
    make_due(made_progress=True)
    result = cleanup()
    assert result['ended_namespace_checked'] == str(case.run) and 'ended_namespaces_sealed_idle' not in result
    assert S.sealed_run_bytes(case.run, measurement_key(case.molecule, case.run)) is None


def test_a_run_sealed_before_the_hex_step_reopens_for_it_and_is_sealed_again(ended_molecule, monkeypatch):
    case = ended_molecule
    with monkeypatch.context() as before:  # the release before the q3-hex step
        before.setattr(M, 'STEPS', tuple(name for name in M.STEPS if name != 'q3-hex'))
        first = M.lifecycle_pass(case.molecule, case.lock)
        assert first['status'] == 'COMPLETE' and first['sealed']
        assert M.lifecycle_pass(case.molecule, case.lock)['status'] == 'IDLE'
    assert retained_proofs(case.stage, case.job)[case.source.name].encoding == rpe_q3_retention.ZSTD
    record = sealed_record(case.run)

    # A live reader without the HEXZ schemas keeps the RUN sealed and unchanged.
    reader = case.root/'H6'/OTHER
    directory = session(reader, 'r'*8)
    (directory/'SPEC.json').write_text(json.dumps(dict(predecessor=str(case.run))))
    older = case.root/'older-worker'
    (older/'src/trottertracks').mkdir(parents=True)
    (older/'src/trottertracks/rpe_q3_retention.py').write_text(repr([
        rpe_q3_retention.ZSTD, rpe_q3_retention.ZSTD_LEGACY_GZIP, rpe_q3_retention.ZSTD_FILES]))
    (directory/'CONTROLLER_ROLLOVER.json').write_text(json.dumps(dict(worker_root=str(older))))
    assert M.lifecycle_pass(case.molecule, case.lock)['status'] == 'IDLE'
    assert M.current_seal(case.run, L.maintainable_generation(case.run)) is not None
    assert M.status(case.molecule)[0]['sealed'] is True

    # Once its readers know HEXZ, the RUN reopens for the step and is sealed again.
    (directory/'CONTROLLER_ROLLOVER.json').write_text(json.dumps(dict(
        worker_root=str(Path(rpe_q3_retention.__file__).resolve().parents[2]))))
    again = M.lifecycle_pass(case.molecule, case.lock)
    assert again['status'] == 'COMPLETE' and again['sealed'], again
    proof = retained_proofs(case.stage, case.job)[case.source.name]
    assert proof.encoding == rpe_q3_retention.HEXZ
    assert verified_staged_result(case.stage, case.job, case.completion)
    progress = json.loads((case.run/L.LIFECYCLE_RECORD).read_bytes())
    assert progress['parts']['example']['q3-hex']['done'] and progress['complete']
    assert sealed_record(case.run)['sealed_epoch'] >= record['sealed_epoch']
    assert S.sealed_run_bytes(case.run, measurement_key(case.molecule, case.run)) is not None
    assert M.lifecycle_pass(case.molecule, case.lock)['status'] == 'IDLE'
