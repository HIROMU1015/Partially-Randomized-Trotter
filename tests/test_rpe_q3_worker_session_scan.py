"""Shared /proc session walk for ended-attempt checks (H8 2026-12-12)."""
from pathlib import Path

import pytest

from trottertracks import _pipeline_pbs_q3_worker as pipeline_worker
from trottertracks import rpe_q3_worker as worker


def put_proc(root, pid, session, state='S'):
    (root/str(pid)).mkdir(parents=True, exist_ok=True)
    # Field order after the command: state, ppid, pgrp, session, ...
    (root/str(pid)/'stat').write_text(f'{pid} (python worker) {state} 1 {session} {session} 0 0')


@pytest.fixture(params=[worker, pipeline_worker])
def module(request, tmp_path, monkeypatch):
    module = request.param
    monkeypatch.setattr(module, '_PROC', tmp_path)
    monkeypatch.setattr(module, '_session_scan', (None, None))
    clock = [100.0]
    monkeypatch.setattr(module.time, 'monotonic', lambda: clock[0])
    module.clock = clock
    return module


def test_same_answers_as_a_full_walk(module, tmp_path):
    put_proc(tmp_path, 10, 10)          # live leader
    put_proc(tmp_path, 11, 10)          # live member
    put_proc(tmp_path, 20, 20, 'Z')     # zombie leader only
    put_proc(tmp_path, 31, 30)          # leader gone, child alive
    assert module.session_has_live_members(10)
    assert not module.session_has_live_members(20)
    assert module.session_has_live_members(30)
    assert not module.session_has_live_members(40)
    assert module.session_has_live_members(10, exclude=(10,))
    assert not module.session_has_live_members(10, exclude=(10, 11))
    assert not module.session_has_live_members(30, exclude=(31,))


def test_one_walk_serves_many_callers_within_the_window(module, tmp_path, monkeypatch):
    for session in range(100, 400, 3):
        put_proc(tmp_path, session, session)
    walks = []
    real_glob = Path.glob
    monkeypatch.setattr(Path, 'glob', lambda self, pattern: (walks.append(pattern), real_glob(self, pattern))[1])
    for _ in range(50):
        for session in range(100, 400, 3):
            assert module.session_has_live_members(session)
        assert not module.session_has_live_members(999)
    assert len(walks) == 1
    module.clock[0] += module._SESSION_SCAN_SECONDS
    assert module.session_has_live_members(100)
    assert len(walks) == 2


def test_session_started_after_the_shared_walk_is_seen(module, tmp_path):
    put_proc(tmp_path, 10, 10)
    assert not module.session_has_live_members(50)   # walk taken; session 50 does not exist yet
    put_proc(tmp_path, 50, 50)                        # new supervisor leader within the window
    assert module.session_has_live_members(50)


def test_ended_session_stays_ended_and_dead_members_age_out(module, tmp_path):
    put_proc(tmp_path, 60, 60)
    put_proc(tmp_path, 61, 60)
    assert module.session_has_live_members(60)
    for pid in (60, 61):
        (tmp_path/str(pid)/'stat').unlink()
        (tmp_path/str(pid)).rmdir()
    module.clock[0] += module._SESSION_SCAN_SECONDS
    assert not module.session_has_live_members(60)
