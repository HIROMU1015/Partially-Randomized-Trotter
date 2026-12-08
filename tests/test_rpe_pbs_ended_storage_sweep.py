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
