"""Synthetic ended-transfer bytes only; no scientific result evaluation."""
import os
import time
from unittest.mock import patch
import rpe_hchain_pbs_history as H
from trottertracks.rpe_q3_coordinator import staged_result_digest


def test_transfer_validation_cache_reuses_only_unchanged_exact_files(tmp_path):
    stage=tmp_path/'transfer';stage.mkdir()
    job=tmp_path/'job';job.mkdir()
    for name,raw in [('OUTCOME.json',b'fixture-outcome'),('PROCESS_RETURN.json',b'fixture-receipt')]:
        (stage/name).write_bytes(raw)
        (job/name).write_bytes(raw)
    (stage/'diagnostic.bin').write_bytes(b'fixture')
    completion=staged_result_digest({p.name:p for p in stage.iterdir()})
    path=tmp_path/'cache.json'
    time.sleep(1.05)
    (tmp_path/'ROUND.json').write_text('{}')
    cache=H.TransferValidationCache(path)
    assert cache.verify(stage,job,completion)
    assert (cache.hits,cache.misses)==(0,1)
    cache.save()
    cache=H.TransferValidationCache(path)
    with patch.object(H,'verified_staged_result',side_effect=AssertionError('unexpected rehash')):
        assert cache.verify(stage,job,completion)
    assert (cache.hits,cache.misses)==(1,0)
    # In-place modification with the same size and restored mtime must
    # invalidate the previous receipt (the inode ctime changed).
    old=(stage/'diagnostic.bin').stat()
    (stage/'diagnostic.bin').write_bytes(b'changed')
    os.utime(stage/'diagnostic.bin',ns=(old.st_atime_ns,old.st_mtime_ns))
    assert not cache.verify(stage,job,completion)
    assert cache.misses==1
    cache.save()
    (stage/'diagnostic.bin').write_bytes(b'fixture')
    assert cache.verify(stage,job,completion)
    cache.save()
    cache=H.TransferValidationCache(path)
    # The repaired fixture is newer than the previously fixed ROUND.
    # Do not persist or reuse a possibly coarse recent signature.
    assert not cache.entries
    (stage/'extra').write_bytes(b'new')
    assert not cache.verify(stage,job,completion)
    (stage/'extra').unlink()
    assert cache.verify(stage,job,completion)
    (job/'OUTCOME.json').unlink()
    assert not cache.verify(stage,job,completion)


def test_stale_validator_or_corrupted_cache_never_skips_validation(tmp_path):
    stage=tmp_path/'transfer';stage.mkdir();job=tmp_path/'job';job.mkdir()
    for name in ('OUTCOME.json','PROCESS_RETURN.json'):
        (stage/name).write_bytes(b'fixture');(job/name).write_bytes(b'fixture')
    sha=staged_result_digest({p.name:p for p in stage.iterdir()})
    path=tmp_path/'cache.json'
    time.sleep(1.05)
    (tmp_path/'ROUND.json').write_text('{}')
    cache=H.TransferValidationCache(path)
    assert cache.verify(stage,job,sha)
    cache.save()
    data=H.read(path);data['validator']='obsolete'
    path.write_text(H.json.dumps(data))
    cache=H.TransferValidationCache(path)
    assert cache.verify(stage,job,sha)
    assert (cache.hits,cache.misses)==(0,1)
    path.write_text('{!')
    cache=H.TransferValidationCache(path)
    assert cache.verify(stage,job,sha)
    assert cache.misses==1


def test_ended_plan_reuses_checked_bytes_but_rejects_inplace_change(tmp_path):
    import hashlib
    from pathlib import Path
    import pytest
    from rpe_hchain_preparation_reuse import read_ended_pbs_plan
    path=tmp_path/'PLAN.json'
    path.write_bytes(b'{"fixture":1}')
    fixed=dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    time.sleep(1.05)
    (tmp_path/'SESSION_END.json').write_text('{}')
    recovered=read_ended_pbs_plan(fixed,session=tmp_path)
    assert recovered=={'fixture':1}
    recovered['fixture']=9
    with patch.object(Path,'read_bytes',side_effect=AssertionError('unexpected rehash')):
        assert read_ended_pbs_plan(fixed,session=tmp_path)=={'fixture':1}
    old=path.stat()
    path.write_bytes(b'{"fixture":2}')
    os.utime(path,ns=(old.st_atime_ns,old.st_mtime_ns))
    with pytest.raises(ValueError,match='PLAN differs'):
        read_ended_pbs_plan(fixed,session=tmp_path)

def test_future_mtime_of_round_cannot_certify_a_recent_transfer(tmp_path):
    stage=tmp_path/'transfer';stage.mkdir();job=tmp_path/'job';job.mkdir()
    for name in ('OUTCOME.json','PROCESS_RETURN.json'):
        (stage/name).write_bytes(b'fixture');(job/name).write_bytes(b'fixture')
    completion=staged_result_digest({p.name:p for p in stage.iterdir()})
    round_path=tmp_path/'ROUND.json';round_path.write_text('{}')
    now=time.time()+10000
    os.utime(round_path,(now,now))
    cache=H.TransferValidationCache(tmp_path/'cache.json')
    assert cache.verify(stage,job,completion)
    assert not cache.entries
    cache.save()
    assert not cache.path.exists()


def test_same_run_release_reuses_prior_accepted_transfer_checks(tmp_path):
    part=tmp_path/'part';part.mkdir()
    # The fixed ROUND is older than the same-RUN completed transfer.
    (part/'ROUND.json').write_text('{}')
    stage=part/'transfer';stage.mkdir();job=part/'job';job.mkdir()
    for name in ('OUTCOME.json','PROCESS_RETURN.json'):
        (stage/name).write_bytes(b'fixture');(job/name).write_bytes(b'fixture')
    completion=staged_result_digest({p.name:p for p in stage.iterdir()})
    end=tmp_path/'SESSION_END.json'
    time.sleep(1.05)
    end.write_text('{}')
    cache=H.release_transfer_cache(part,[end])
    assert cache.verify(stage,job,completion)
    cache.save()
    assert cache.entries
    cache=H.release_transfer_cache(part,[end])
    with patch.object(H,'verified_staged_result',side_effect=AssertionError('unexpected rehash')):
        assert cache.verify(stage,job,completion)
    assert cache.hits==1
    (stage/'OUTCOME.json').write_bytes(b'changed')
    assert not cache.verify(stage,job,completion)
    assert cache.misses==1


def test_successor_reuses_ancestor_transfer_cache_without_mutating_ancestor(tmp_path):
    stage=tmp_path/'transfer';stage.mkdir();job=tmp_path/'job';job.mkdir()
    for name in ('OUTCOME.json','PROCESS_RETURN.json'):
        (stage/name).write_bytes(b'fixture');(job/name).write_bytes(b'fixture')
    completion=staged_result_digest({p.name:p for p in stage.iterdir()})
    ancestor=tmp_path/'ancestor';ancestor.mkdir()
    successor=tmp_path/'successor';successor.mkdir()
    time.sleep(1.05)
    for part in (ancestor,successor):
        (part/'ROUND.json').write_text('{}')
    first=H.TransferValidationCache(ancestor/'cache.json')
    assert first.verify(stage,job,completion)
    first.save()
    original=first.path.read_bytes()
    second=H.PredecessorTransferValidationCache(successor/'cache.json',[first.path])
    with patch.object(H,'verified_staged_result',side_effect=AssertionError('unexpected rehash')):
        assert second.verify(stage,job,completion)
    assert (second.hits,second.misses)==(1,0)
    second.save()
    assert first.path.read_bytes()==original
    assert H.TransferValidationCache(second.primary.path).entries
    # A warm same-RUN restart should not reopen any older cache.
    from pathlib import Path
    opening=Path.open
    def no_ancestor(path,*args,**kwargs):
        if path==first.path:
            raise AssertionError('warm restart read ancestor cache')
        return opening(path,*args,**kwargs)
    with patch.object(Path,'open',no_ancestor):
        warm=H.PredecessorTransferValidationCache(second.primary.path,[first.path])
        assert warm.verify(stage,job,completion) and warm.hits==1
        assert warm._previous is None
    # A changed transfer must not be trusted by either cache.
    (stage/'OUTCOME.json').write_bytes(b'altered')
    assert not second.verify(stage,job,completion)
    assert second.misses==1
    # A stale verifier must never contribute entries to the successor.
    data=H.read(first.path);data['validator']='obsolete'
    first.path.write_text(H.json.dumps(data))
    third=H.PredecessorTransferValidationCache(tmp_path/'fresh.json',[first.path])
    assert not third.previous


def test_large_bulk_ended_queue_uses_temporary_local_snapshot(tmp_path,monkeypatch):
    import sqlite3
    import shutil
    from pathlib import Path
    from types import SimpleNamespace
    from rpe_hchain_preparation_reuse import read_ended_pbs_queue
    from trottertracks import rpe_worker_storage as storage
    queue=tmp_path/'QUEUE.sqlite3';scratch=tmp_path/'scratch';scratch.mkdir()
    with sqlite3.connect(queue) as db:
        db.execute('CREATE TABLE fixture(value)')
        db.execute('INSERT INTO fixture VALUES (42)')
    original=queue.read_bytes()
    stat=Path.stat
    # Model a large remote ledger with a tiny fixture; only the reported
    # device and size change. Copy and SQLite reads use real local bytes.
    def remote_stat(path,*args,**kwargs):
        info=stat(path,*args,**kwargs)
        if path != queue:
            return info
        return SimpleNamespace(st_dev=info.st_dev+1,st_ino=info.st_ino,
            st_ctime_ns=info.st_ctime_ns,st_mtime_ns=info.st_mtime_ns,
            st_size=65*1024**2,st_mode=info.st_mode)
    monkeypatch.setattr(Path,'stat',remote_stat)
    monkeypatch.setenv('PBS_JOBFS',str(scratch))
    monkeypatch.setattr(storage,'_local_storage_roots',lambda roots:True)
    with read_ended_pbs_queue(queue) as db:
        assert db.execute('SELECT value FROM fixture').fetchone()==(42,)
        assert not list(scratch.iterdir())  # point queries stay direct
    with read_ended_pbs_queue(queue,bulk=True) as db:
        assert db.execute('SELECT value FROM fixture').fetchone()==(42,)
        copies=list(scratch.glob('rpe-queue-*/QUEUE.sqlite3'))
        assert len(copies)==1
    assert not list(scratch.iterdir())
    assert queue.read_bytes()==original
    def partial_copy(source,destination):
        destination.write_bytes(b'partial')
        raise OSError('fixture scratch full')
    monkeypatch.setattr(shutil,'copyfile',partial_copy)
    with read_ended_pbs_queue(queue,bulk=True) as db:
        assert db.execute('SELECT value FROM fixture').fetchone()==(42,)
        assert not list(scratch.iterdir())  # partial copy removed before fallback
    assert queue.read_bytes()==original


def test_borrowed_transfer_rejects_change_observed_during_recheck(tmp_path,monkeypatch):
    stage=tmp_path/'transfer';stage.mkdir();job=tmp_path/'job';job.mkdir()
    for name in ('OUTCOME.json','PROCESS_RETURN.json'):
        (stage/name).write_bytes(b'fixture');(job/name).write_bytes(b'fixture')
    completion=staged_result_digest({p.name:p for p in stage.iterdir()})
    ancestor=tmp_path/'ancestor';ancestor.mkdir()
    successor=tmp_path/'successor';successor.mkdir()
    time.sleep(1.05)
    for part in (ancestor,successor):
        (part/'ROUND.json').write_text('{}')
    first=H.TransferValidationCache(ancestor/'cache.json')
    assert first.verify(stage,job,completion)
    first.save()
    second=H.PredecessorTransferValidationCache(successor/'cache.json',[first.path])
    signature=second.primary._signature
    reads=[]
    def changed_stage(stage,job):
        current=signature(stage,job)
        if not reads:
            (stage/'OUTCOME.json').write_bytes(b'changed')
        reads.append(current)
        return current
    monkeypatch.setattr(second.primary,'_signature',changed_stage)
    assert not second.verify(stage,job,completion)
    assert second.hits==0 and second.misses==1
