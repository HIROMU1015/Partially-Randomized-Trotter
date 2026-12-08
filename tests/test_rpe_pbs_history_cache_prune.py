import os
from pathlib import Path
import time

import prune_rpe_pbs_history_cache as prune

ROOT = Path(__file__).resolve().parents[1]


def _digest(base, name, age, now):
    directory = base/name
    directory.mkdir(parents=True)
    for file in ('PR_DF.sqlite3', 'PR_DF.sqlite3-wal'):
        (directory/file).write_bytes(b'x'*5000)
        os.utime(directory/file, (now-age, now-age))
    os.utime(directory, (now-age, now-age))
    return directory


def test_prune_keeps_live_recent_and_foreign_active_digests(tmp_path):
    now = time.time()
    local = tmp_path/'cache/prior-q3-v1/node-a'
    foreign = tmp_path/'cache/prior-q3-v1/node-b'
    live = _digest(local, '1'*64, 30*3600, now)
    recent = _digest(local, '2'*64, 3600, now)
    old = _digest(local, '3'*64, 30*3600, now)
    foreign_recent = _digest(foreign, '4'*64, 12*3600, now)
    foreign_old = _digest(foreign, '5'*64, 48*3600, now)
    (local/'notes.txt').write_text('keep')
    removable, kept = prune.plan(tmp_path, {'1'*64}, idle_seconds=6*3600, local_host='node-a', now=now)
    assert [directory for directory, _ in removable] == [old, foreign_old]
    assert all(size >= 10000 for _, size in removable)
    assert kept == {str(live): 'LIVE_OR_SELECTED_CODE', str(recent): 'RECENTLY_CHANGED',
                    str(local/'notes.txt'): 'UNEXPECTED_ENTRY', str(foreign_recent): 'RECENTLY_CHANGED'}


def test_prune_derives_the_digest_the_code_opens():
    import sys
    sys.path[:0] = [str(ROOT/'src')]
    from trottertracks import rpe_plan_history_cache as history, rpe_optimizer_concurrent as concurrent
    import hashlib
    names = prune.code_digests(ROOT, sys.executable)
    identity = dict(schema=history.SCHEMA, python=list(sys.version_info[:2]),
                    validator=history._validator_sources(
                        history._validator(object.__new__(concurrent.DistributedExecutor))))
    assert hashlib.sha256(history._json(identity).encode()).hexdigest() in names
