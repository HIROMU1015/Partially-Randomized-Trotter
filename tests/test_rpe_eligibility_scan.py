"""Synthetic poll scans, no scientific inputs or workers."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
import socket
import sys
import time

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from trottertracks import rpe_optimizer_concurrent as controller
from trottertracks import rpe_q3_coordinator as rpc, rpe_q3_store as store
from trottertracks.rpe_preparation_artifacts import ArtifactCache


def test_verified_offer_rechecks_original_on_claim_and_forgets_changes(tmp_path, monkeypatch):
    ex = object.__new__(controller.DistributedExecutor)
    cache = ex.artifact_cache = ArtifactCache(tmp_path)
    sha = hashlib.sha256(b'plan').hexdigest()
    path = cache.path(sha)
    path.parent.mkdir()
    row = dict(request=dict(route=dict(kind='preparation'), preparation=dict(inputs={'PLAN.json':sha})))
    seen = []
    original = cache._identity
    monkeypatch.setattr(cache, '_identity', lambda p: seen.append(p) or original(p))
    monkeypatch.setattr(time, 'time_ns', lambda: 10**20)
    hints = set()
    assert not ex._task_ready(None, row, verify=False, present=hints)
    path.write_bytes(b'plan')
    assert ex._task_ready(None, row, verify=False, present=hints)
    seen.clear()
    assert ex._task_ready(None, row, verify=False, present=hints) and not seen
    scan = controller._EligibilityScan(None, {})
    assert ex._task_ready(None, row, scan=scan) and seen
    seen.clear()
    assert ex._task_ready(None, row, scan=scan) and not seen
    assert scan.summary()['stable_inputs'] == 1
    assert ex._task_ready(None, row, verify=False, scan=scan) and seen == [path]
    replacement = tmp_path/'new'
    replacement.write_bytes(b'bad!')
    replacement.replace(path)
    assert not ex._task_ready(None, row, verify=False, scan=scan)
    fresh = controller._EligibilityScan(None, {})
    assert not ex._task_ready(None, row, scan=fresh)
    path.write_bytes(b'plan')
    assert ex._task_ready(None, row, scan=fresh)
    path.unlink()
    assert not ex._task_ready(None, row, verify=False, scan=fresh)
    assert not ex._task_ready(None, row, verify=False, present=set())


def test_recent_artifact_never_supplies_an_offer_hint(tmp_path, monkeypatch):
    cache = ArtifactCache(tmp_path)
    sha = hashlib.sha256(b'plan').hexdigest()
    path = cache.path(sha)
    path.parent.mkdir()
    path.write_bytes(b'plan')
    monkeypatch.setattr(time, 'time_ns', lambda: path.stat().st_ctime_ns)
    scan = controller._EligibilityScan(None, {})
    assert scan.check_inputs(cache, [sha]) and not scan.verified
    path.write_bytes(b'bad!')
    with pytest.raises(ValueError, match='Corrupt'):
        scan.check_inputs(cache, [sha])


def test_unproved_grid_keeps_deadline_and_checks_peer_before_candidate(monkeypatch):
    now = [100.]
    monkeypatch.setattr(time, 'monotonic', lambda: now[0])
    reader, writer = socket.socketpair()
    with reader, writer:
        deadline = rpc.RequestDeadline(reader, now[0], 10.)
        scan = controller._EligibilityScan(deadline, {'ready':{}})
        for i in range(65):
            scan.check_rpc(i, 'unproved')
        assert scan.summary()['peer_checks'] == 3
        now[0] += .011
        scan.check_rpc(65, 'unproved')
        assert scan.summary()['peer_checks'] == 4
        writer.close()
        with pytest.raises(rpc.RPCDeferred, match='disconnected'):
            scan.check_rpc(66, 'ready')
        with pytest.raises(rpc.RPCDeferred, match='disconnected'):
            controller._EligibilityScan(deadline, None).check_rpc(1, 'any')
        deadline.until = now[0]
        with pytest.raises(rpc.RPCDeferred, match='expired'):
            scan.check_rpc(67, 'unproved')


def test_store_observation_excludes_other_threads_and_survives_drain(tmp_path, monkeypatch):
    profile = store.QueueStoreProfile()
    monkeypatch.setattr(store, 'QUEUE_STORE_PROFILE', profile)
    ledger = store.JobStore(tmp_path/'QUEUE.sqlite3')
    scan = controller._EligibilityScan(None, {})
    with ThreadPoolExecutor(1) as pool:
        assert pool.submit(ledger.attempt_owner, 'missing').result() is None
    assert scan.summary()['store_calls'] == 0
    assert ledger.attempt_owner('missing') is None
    profile.drain()
    assert scan.summary()['store_calls'] == 1 and scan.summary()['store_seconds'] > 0
