import json
import time

import pytest

import sweep_rpe_pbs_ended_storage as sweep


def _session(root, molecule, namespace, token, *, ended=False, settings=None):
    allocation = root/molecule/namespace/'allocations'/token
    allocation.mkdir(parents=True)
    (allocation/'SESSION_START.json').write_text('{}')
    if ended:
        (allocation/'SESSION_END.json').write_text('{}')
    (allocation/'SPEC.json').write_text(json.dumps(settings or {'profile': {}}))
    return allocation


def test_live_references_ignore_ended_sessions_and_handoff_metadata(tmp_path):
    old = 'a'*20
    _session(tmp_path, 'H4', 'b'*20, 'x'*32, settings={'profile': {}, 'managed_handoff': {'previous': old}})
    _session(tmp_path, 'H6', 'c'*20, 'y'*32, ended=True, settings={'profile': {'prior': old}})
    checked, found = sweep.live_references(tmp_path, old)
    assert checked == ['H4/'+'b'*20+'/'+'x'*32] and found == []

    part = tmp_path/'H4'/('b'*20)/'independent-search/parts/p'
    part.mkdir(parents=True)
    (part/'ROUND.json').write_text(json.dumps({'prior_run_dirs': [f'/runs/H4/{old}/independent-search']}))
    assert sweep.live_references(tmp_path, old)[1] == ['H4/'+'b'*20+'/'+'x'*32]


def test_batches_wait_for_pause_and_live_admission(tmp_path, monkeypatch):
    session = tmp_path/'session'
    session.mkdir()
    pause = tmp_path/'PAUSE'
    gateway = session/'STORAGE_USAGE_GATEWAY.json'
    gateway.write_text(json.dumps({'report': {'accepting_new_jobs': True}}))
    assert sweep.blocked([session], pause) is None
    pause.touch()
    assert sweep.blocked([session], pause) == 'PAUSED'
    pause.unlink()
    gateway.write_text(json.dumps({'report': {'accepting_new_jobs': False}}))
    assert sweep.blocked([session], pause).startswith('NOT_ACCEPTING')
    gateway.write_text(json.dumps({'report': {'accepting_new_jobs': True}}))
    (session/'STORAGE_SAMPLE_IN_PROGRESS.json').write_text(json.dumps({'started_epoch': time.time()-10}))
    assert sweep.blocked([session], pause) is None
    assert sweep.blocked([session], pause, patience=0).startswith('SLOW_STORAGE_SAMPLE')
    (session/'STORAGE_SAMPLE_IN_PROGRESS.json').write_text(json.dumps({'started_epoch': time.time()-1000}))
    assert sweep.blocked([session], pause).startswith('SLOW_STORAGE_SAMPLE')
    (session/'SESSION_END.json').write_text('{}')
    assert sweep.blocked([session], pause) is None

    (session/'SESSION_END.json').unlink()
    monkeypatch.setattr(sweep.time, 'sleep', lambda seconds: None)
    before_batch = sweep.gate([session], None, tmp_path, 'a'*20, timeout=0)
    with pytest.raises(TimeoutError, match='SLOW_STORAGE_SAMPLE'):
        before_batch()


def test_batches_wait_while_live_maintenance_holds_the_lock(tmp_path):
    import fcntl
    lock = tmp_path/'STORAGE_COPY_RECLAIM.lock'
    lock.touch()
    assert sweep.blocked([], None, lock) is None
    with lock.open('rb') as holder:
        fcntl.flock(holder, fcntl.LOCK_EX)
        assert sweep.blocked([], None, lock) == 'MAINTENANCE_LOCK_BUSY'
    assert sweep.blocked([], None, lock) is None


def test_a_referencing_session_is_acceptable_only_if_its_code_reads_the_schema(tmp_path):
    old = 'a'*20
    allocation = _session(tmp_path/'molecules', 'H4', 'b'*20, 'x'*32,
                          settings={'profile': {'predecessors': [old]}})
    code = tmp_path/'code/src/trottertracks'
    code.mkdir(parents=True)
    (allocation/'CONTROLLER_ROLLOVER.json').write_text(json.dumps({'worker_root': str(tmp_path/'code')}))
    (code/'rpe_q3_retention.py').write_text("ZSTD = 'RPE_Q3_PROOF_ZSTD_V1'\n")
    transfers = sweep.operation_schemas('q3-zstd', 'transfers')
    assert sweep.live_references(tmp_path/'molecules', old, transfers)[1] == ['H4/'+'b'*20+'/'+'x'*32]
    (code/'rpe_q3_retention.py').write_text(
        "ZSTD = 'RPE_Q3_PROOF_ZSTD_V1'\nZSTD_LEGACY_GZIP = 'RPE_Q3_PROOF_ZSTD_LEGACY_GZIP_V1'\n")
    assert sweep.live_references(tmp_path/'molecules', old, transfers)[1] == []
    archives = sweep.operation_schemas('q3-zstd', 'archives')
    assert sweep.live_references(tmp_path/'molecules', old, archives)[1] != []
    assert sweep.live_references(tmp_path/'molecules', old, sweep.operation_schemas('pf-workspace-pack', None))[1]


def test_maintenance_lock_is_retried_after_waiting_for_live_sampling(tmp_path, monkeypatch):
    import fcntl
    from contextlib import ExitStack
    import compact_rpe_pbs_q3_results as compact
    lock = tmp_path/'STORAGE_COPY_RECLAIM.lock'
    lock.touch()
    monkeypatch.setattr(compact.time, 'sleep', lambda seconds: None)
    clock = iter(range(0, 10**6, 100))
    monkeypatch.setattr(compact.time, 'monotonic', lambda: next(clock))
    holder = lock.open('rb')
    fcntl.flock(holder, fcntl.LOCK_EX)
    waits = []

    def before_batch():
        waits.append(1)
        if len(waits) == 2:
            holder.close()  # Live sampling finished.

    with ExitStack() as locks:
        compact.hold_maintenance(locks, lock, before_batch)
    assert len(waits) == 2
    with lock.open('rb') as other:
        fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with ExitStack() as locks, pytest.raises(BlockingIOError):
            compact.hold_maintenance(locks, lock)


def test_batches_wait_for_strained_measurements_and_stop_after_a_failed_one(tmp_path, monkeypatch):
    session = tmp_path/'session'
    session.mkdir()
    gateway = session/'STORAGE_USAGE_GATEWAY.json'
    pause = tmp_path/'PAUSE'
    gateway.write_text(json.dumps({'sampled_epoch': time.time()-100,
                                   'report': {'accepting_new_jobs': True, 'measurement_seconds': 400.0}}))
    assert sweep.blocked([session], pause) is None
    assert sweep.blocked([session], pause, max_measurement=300).startswith('MEASUREMENT_STRAINED')
    monkeypatch.setattr(sweep.time, 'sleep', lambda seconds: None)
    before_batch = sweep.gate([session], pause, tmp_path, 'a'*20, timeout=3600, max_measurement=500)
    before_batch()  # A failure before the sweep started does not stop it.
    gateway.write_text(json.dumps({'sampled_epoch': time.time()+1,
                                   'report': {'accepting_new_jobs': False, 'reason': 'STORAGE_USAGE_UNAVAILABLE'}}))
    with pytest.raises(RuntimeError, match='measurement failed'):
        before_batch()
    assert pause.exists()


def _scheduler_end(allocation, *, job_id='269455.CPUcluster-PRISM', physical='9'*32, state='F'):
    (allocation/'SESSION_START.json').write_text(json.dumps({'epoch': 1.0, 'job_id': job_id}))
    (allocation/'PILOT.json').write_text(json.dumps({'token': physical}))
    (allocation/'ALLOCATION_END.json').write_text(json.dumps({
        'token': allocation.name, 'physical_token': physical, 'job_id': job_id, 'job_state': state,
        'job_name': 'RPE'+physical[:12]}))


def test_sessions_whose_pbs_allocation_provably_ended_are_not_readers(tmp_path):
    old = 'a'*20
    stale = _session(tmp_path, 'H6', 'b'*20, 'x'*32, settings={'profile': {'predecessors': [old]}})
    assert sweep.live_references(tmp_path, old)[1] == ['H6/'+'b'*20+'/'+'x'*32]
    _scheduler_end(stale)
    skipped = []
    assert sweep.live_references(tmp_path, old, None, skipped) == ([], [])
    assert skipped == ['H6/'+'b'*20+'/'+'x'*32]
    # Evidence for another PBS job, or a job PBS still runs, keeps the session a reader.
    _scheduler_end(stale, state='R')
    assert sweep.live_references(tmp_path, old)[1] == ['H6/'+'b'*20+'/'+'x'*32]
    _scheduler_end(stale)
    (stale/'SESSION_START.json').write_text(json.dumps({'epoch': 1.0, 'job_id': '269664.CPUcluster-PRISM'}))
    assert sweep.live_references(tmp_path, old)[1] == ['H6/'+'b'*20+'/'+'x'*32]


def test_samples_stamped_by_a_node_clock_ahead_of_the_sweep_still_block(tmp_path):
    session = tmp_path/'session'
    session.mkdir()
    (session/'STORAGE_USAGE_GATEWAY.json').write_text(json.dumps({'report': {'accepting_new_jobs': True}}))
    (session/'STORAGE_SAMPLE_IN_PROGRESS.json').write_text(json.dumps({'started_epoch': time.time()+600}))
    assert sweep.blocked([session], None, patience=0).startswith('SLOW_STORAGE_SAMPLE')
    assert sweep.blocked([session], None, patience=205) is None


def test_failed_measurements_are_judged_on_the_sampling_node_clock(tmp_path, monkeypatch):
    session = tmp_path/'session'
    session.mkdir()
    gateway = session/'STORAGE_USAGE_GATEWAY.json'
    pause = tmp_path/'PAUSE'
    # The sampling node's clock runs 20 minutes behind the sweep's.
    behind = time.time()-1200
    gateway.write_text(json.dumps({'sampled_epoch': behind-300, 'report': {'accepting_new_jobs': True}}))
    monkeypatch.setattr(sweep.time, 'sleep', lambda seconds: None)
    before_batch = sweep.gate([session], pause, tmp_path, 'a'*20, timeout=3600)
    before_batch()
    gateway.write_text(json.dumps({'sampled_epoch': behind,
                                   'report': {'accepting_new_jobs': False, 'reason': 'STORAGE_USAGE_UNAVAILABLE'}}))
    with pytest.raises(RuntimeError, match='measurement failed'):
        before_batch()
    assert pause.exists()


def test_a_failed_measurement_present_at_start_only_waits(tmp_path, monkeypatch):
    session = tmp_path/'session'
    session.mkdir()
    gateway = session/'STORAGE_USAGE_GATEWAY.json'
    failed = {'sampled_epoch': 100.0, 'report': {'accepting_new_jobs': False, 'reason': 'STORAGE_USAGE_UNAVAILABLE'}}
    gateway.write_text(json.dumps(failed))
    monkeypatch.setattr(sweep.time, 'sleep', lambda seconds: gateway.write_text(json.dumps(
        {'sampled_epoch': 200.0, 'report': {'accepting_new_jobs': True}})))
    before_batch = sweep.gate([session], tmp_path/'PAUSE', tmp_path, 'a'*20, timeout=3600)
    before_batch()  # Waited for the recovered receipt instead of stopping.
    assert not (tmp_path/'PAUSE').exists()


def test_publications_wait_for_the_live_sampler_lock(tmp_path, monkeypatch):
    import fcntl
    from contextlib import ExitStack
    import compact_rpe_pbs_q3_results as compact
    monkeypatch.setattr(compact.time, 'sleep', lambda seconds: None)
    lock = tmp_path/'STORAGE_COPY_RECLAIM.lock'
    lock.touch()
    sampler = tmp_path/'STORAGE_COMPUTE_CLOCKED_0123456789abcdef.sampler.lock'
    sampler.touch()
    (tmp_path/'STORAGE_COMPUTE_CLOCKED_0123456789abcdef.lock').touch()  # The measurement lock is not taken.
    assert compact.sampler_locks(lock) == [sampler]
    assert sweep.blocked([], None, lock) is None
    scan = sampler.open('r+b')
    fcntl.flock(scan, fcntl.LOCK_EX)  # A live storage scan runs.
    assert sweep.blocked([], None, lock) == 'LIVE_SAMPLER_BUSY'
    with ExitStack() as locks, pytest.raises(BlockingIOError):
        compact.hold_maintenance(locks, lock)
    with lock.open('r+b') as other:  # A refused try keeps no maintenance lock.
        fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
    waits = []

    def before_batch():
        waits.append(1)
        scan.close()  # The scan finished.

    with ExitStack() as locks:
        compact.hold_maintenance(locks, lock, before_batch)
        assert waits == [1]
        with sampler.open('r+b') as other, pytest.raises(BlockingIOError):
            fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)  # No scan can start during the publication.
    assert sweep.blocked([], None, lock) is None


def test_publications_may_skip_the_live_sampler_lock_but_never_the_maintenance_lock(tmp_path, monkeypatch):
    import fcntl
    from contextlib import ExitStack
    import compact_rpe_pbs_q3_results as compact
    monkeypatch.setattr(compact.time, 'sleep', lambda seconds: None)
    lock = tmp_path/'STORAGE_COPY_RECLAIM.lock'
    lock.touch()
    sampler = tmp_path/'STORAGE_COMPUTE_CLOCKED_0123456789abcdef.sampler.lock'
    sampler.touch()
    with sampler.open('r+b') as scan:
        fcntl.flock(scan, fcntl.LOCK_EX)  # A live storage scan runs throughout.
        assert sweep.blocked([], None, lock) == 'LIVE_SAMPLER_BUSY'
        assert sweep.blocked([], None, lock, samplers=False) is None
        with ExitStack() as locks:
            compact.hold_maintenance(locks, lock, samplers=False)
            with lock.open('r+b') as other, pytest.raises(BlockingIOError):
                fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)  # Live cleanup still waits for the publication.
        with lock.open('r+b') as cleanup:
            fcntl.flock(cleanup, fcntl.LOCK_EX)  # Live cleanup runs.
            assert sweep.blocked([], None, lock, samplers=False) == 'MAINTENANCE_LOCK_BUSY'
            monkeypatch.setattr(compact.time, 'monotonic', iter(range(0, 10**6, 61)).__next__)
            with ExitStack() as locks, pytest.raises(BlockingIOError):
                compact.hold_maintenance(locks, lock, samplers=False)
