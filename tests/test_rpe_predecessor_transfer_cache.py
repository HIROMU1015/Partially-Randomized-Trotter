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
