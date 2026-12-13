"""Synthetic ended-transfer bytes only; no scientific result evaluation."""
import os
import time
from unittest.mock import patch
import pytest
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
    def changed_stage(stage,job,**options):
        current=signature(stage,job,**options)
        if not reads:
            (stage/'OUTCOME.json').write_bytes(b'changed')
        reads.append(current)
        return current
    monkeypatch.setattr(second.primary,'_signature',changed_stage)
    assert not second.verify(stage,job,completion)
    assert second.hits==0 and second.misses==1


def test_ordered_history_receipts_reuse_warm_cache_and_reject_changed_original(tmp_path):
    """No changed validator, no skipped receipt, no new scientific scope."""
    import json
    import threading
    import pytest
    rows = []
    part = tmp_path/'part'
    for i in range(12):
        jid = f'job-{i}'
        folder = part/'jobs/PR_DF'/jid
        stage = part/'distributed/transfers'/jid/'attempt'
        stage.mkdir(parents=True); folder.mkdir(parents=True)
        request = {'request_id': jid}
        (folder/'REQUEST.json').write_text(json.dumps(request))
        (stage/'PROCESS_RETURN.json').write_text(json.dumps({'returncode': 0, 'signal': None}))
        (stage/'OUTCOME.json').write_text(json.dumps({'request_id': jid, 'status': H.optimizer.PASS,
                                                      'MSE_lower': 0, 'MSE_upper': 0}))
        for name in ('PROCESS_RETURN.json','OUTCOME.json'):
            (folder/name).hardlink_to(stage/name)
        completion = staged_result_digest({path.name: path for path in stage.iterdir()})
        rows.append(('seed', request, folder, 'ACCEPTED', 'attempt', completion, 0, jid))
    time.sleep(1.05)
    (part/'ROUND.json').write_text('{}')
    path = part/'cache.json'
    cache = H.TransferValidationCache(path)
    serial = list(H._ordered_receipts(rows,part,{},None))
    parallel = list(H._ordered_receipts(rows,part,{},cache))
    assert parallel == serial
    assert (cache.hits,cache.misses)==(0,len(rows))
    cache.save()
    saved = path.read_bytes()
    cache = H.TransferValidationCache(path)
    active = peak = 0
    lock = threading.Lock()
    original = H._accepted_receipt

    def read_with_latency(*args):
        nonlocal active,peak
        with lock:
            active += 1
            peak=max(peak,active)
        try:
            time.sleep(.015) # artificial shared filesystem wait
            return original(*args)
        finally:
            with lock:
                active -= 1

    with patch.object(H,'_accepted_receipt',side_effect=read_with_latency),          patch.object(H,'verified_staged_result',side_effect=AssertionError('warm cache should not rehash')):
        assert list(H._ordered_receipts(rows,part,{},cache)) == serial
    assert peak > 1
    assert (cache.hits,cache.misses)==(len(rows),0) and not cache.dirty
    assert path.read_bytes()==saved
    # Resource sizing is advisory. A large PBS allocation can overlap
    # additional exact reads; a failed resource probe retains the old bound.
    from trottertracks import rpe_q3_resources as resources
    with patch.dict(H.os.environ,{'RPE_PBS_INDEPENDENT_PREPARATION':'1'}):
        for sizing,expected_lanes in ((12,12),(OSError('fixture probe failure'),4)):
            with patch.object(resources,'controller_metadata_workers',
                              side_effect=sizing if isinstance(sizing,Exception) else None,
                              return_value=sizing):
                sized=H.TransferValidationCache(path)
                assert list(H._ordered_receipts(rows,part,{},sized))==serial
                assert sized.reader_lanes==expected_lanes
    # Even a later result's changed original must fail; no later evidence
    # can be used merely because another thread completed first.
    (rows[7][2]/'OUTCOME.json').write_text('corrupted')
    observed = []
    with pytest.raises(ValueError,match='accepted transfer digest differs'):
        for row, outcome in H._ordered_receipts(rows,part,{},cache):
            observed.append(row[-1])
    assert observed==[r[-1] for r in rows[:7]]
    assert path.read_bytes()==saved


@pytest.mark.parametrize('stale', [False, True])
def test_parallel_receipts_borrow_cache_once_and_keep_ancestor_readonly(tmp_path, stale, monkeypatch):
    from pathlib import Path
    import json
    part = tmp_path/'part';ancestor=tmp_path/'ancestor';ancestor.mkdir()
    rows = []
    for i in range(5):
        jid=f'job-{i}'; folder=part/'jobs/PR_DF'/jid
        stage=part/'distributed/transfers'/jid/'attempt'
        stage.mkdir(parents=True);folder.mkdir(parents=True)
        request={'request_id':jid}
        (folder/'REQUEST.json').write_text(json.dumps(request))
        (stage/'PROCESS_RETURN.json').write_text('{"returncode":0}')
        (stage/'OUTCOME.json').write_text(json.dumps(dict(request_id=jid,status=H.optimizer.PASS,
                                                          MSE_lower=0,MSE_upper=0)))
        for name in ('PROCESS_RETURN.json','OUTCOME.json'):
            (folder/name).hardlink_to(stage/name)
        rows.append(('seed',request,folder,'ACCEPTED','attempt',
                     staged_result_digest({p.name:p for p in stage.iterdir()}),0,jid))
    time.sleep(1.05)
    (ancestor/'ROUND.json').write_text('{}');(part/'ROUND.json').write_text('{}')
    a=H.TransferValidationCache(ancestor/'cache.json')
    expected=list(H._ordered_receipts(rows,part,{},a));a.save();saved=a.path.read_bytes()
    b=H.PredecessorTransferValidationCache(part/'cache.json',[a.path])
    # Repacking left all keys present in primary but with stale signatures.
    if stale:
        b.primary.entries = {k: dict(v, signature='0'*64) for k, v in a.entries.items()}
    opened = []
    original = Path.open

    def observe(path, *args, **kwargs):
        if path == a.path:
            opened.append(path)
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, 'open', observe)
    with patch.object(H,'verified_staged_result',side_effect=AssertionError('ancestor cache not reused')):
        assert list(H._ordered_receipts(rows,part,{},b))==expected
    assert opened == [a.path]
    assert (b.hits,b.misses)==(len(rows),0)
    b.save()
    assert len(H.TransferValidationCache(b.primary.path).entries)==len(rows)
    assert a.path.read_bytes()==saved


def test_adopted_receipt_memo_does_not_replace_changed_source(tmp_path):
    import json
    import pytest
    part=tmp_path/'part';jid='job';folder=part/'jobs/PR_DF'/jid
    stage=part/'distributed/transfers'/jid/'attempt'
    folder.mkdir(parents=True);stage.mkdir(parents=True)
    request={'request_id':jid};sha=H.digest(request)
    (folder/'REQUEST.json').write_text(json.dumps(request))
    (stage/'PROCESS_RETURN.json').write_text('{"returncode":0}')
    (stage/'OUTCOME.json').write_text(json.dumps(dict(request_id=jid,status=H.optimizer.PASS,
        route='fixture',identity={'case':'fixed'},MSE_lower={'numerator':1,'denominator':7},
        MSE_upper={'numerator':2,'denominator':7})))
    for name in ('PROCESS_RETURN.json','OUTCOME.json'):
        (folder/name).hardlink_to(stage/name)
    completion=staged_result_digest({p.name:p for p in stage.iterdir()})
    adoption=json.dumps({'accepted_summary':{'status':H.optimizer.PASS,
        'MSE_lower':{'numerator':'1','denominator':'7'},'MSE_upper':{'numerator':'2','denominator':'7'}}})
    rows=[('seed',request,folder,'ACCEPTED','attempt',completion,0,jid,adoption,sha)]
    time.sleep(1.05)
    (part/'ROUND.json').write_text('{}')
    cache=H.predecessor_transfer_cache(part,[])
    result=list(H._ordered_receipts(rows,part,{},cache))[0][1];cache.save()
    proof=H.read(cache.adopted.path)
    assert len(proof['entries'])==1 and 'MSE_lower' not in str(proof)
    cached=H.predecessor_transfer_cache(part,[])
    actual_read=H.read
    def no_duplicate_original(path):
        assert path not in (folder/'REQUEST.json', folder/'PROCESS_RETURN.json')
        return actual_read(path)
    with patch.object(H.optimizer,'job_outcome',side_effect=AssertionError('raw unchanged outcome reread')), \
         patch.object(H,'read',side_effect=no_duplicate_original):
        warm=list(H._ordered_receipts(rows,part,{},cached))[0][1]
    assert warm['_identity_sha']==H.digest(result['identity'])
    assert warm['MSE_lower']==result['MSE_lower'] and cached.adopted.hits==1
    # An altered ADOPT summary cannot replace the verified original.
    changed=list(rows[0]); changed[8]=adoption.replace('"2"', '"3"')
    assert changed[8]!=adoption
    reread=list(H._ordered_receipts([tuple(changed)],part,{},cached))[0][1]
    assert reread['MSE_upper']=={'numerator':2,'denominator':7}
    assert '_identity_sha' not in reread and not cached.adopted.entries
    # Same bytes size, changed original published request: current signature
    # invalidates the warm proof and the old exact request check still fails.
    (folder/'REQUEST.json').write_text('{"request_id":"bad"}')
    fresh=H.predecessor_transfer_cache(part,[])
    with pytest.raises(ValueError,match='published request differs'):
        list(H._ordered_receipts(rows,part,{},fresh))


def test_fixed_h6_h8_archive_cache_compatibility(tmp_path, monkeypatch):
    """Frozen outputs of 3e67f4471d and 5aae39bb921 with the stats below."""
    from pathlib import Path
    from types import SimpleNamespace
    from trottertracks import rpe_q3_retention as retention

    stage, job = Path('/fixture/stage'), Path('/fixture/job')
    marker, blob = Path('/fixture/archive.json'), Path('/fixture/archive.hex.zst')
    names = ['OUTCOME.json', 'PROCESS_RETURN.json']
    paths = [stage, job, marker, blob, *(stage/n for n in names), *(job/n for n in names), job/'REQUEST.json']
    changed = {}

    def identity(path):
        if path not in paths:
            raise FileNotFoundError(path)
        return SimpleNamespace(st_dev=46, st_ino=paths.index(path)+1,
                               st_mode=0o40755 if path in (stage, job) else 0o100644,
                               st_size=128, st_mtime_ns=100, st_ctime_ns=changed.get(path, 200))

    proof = SimpleNamespace(marker=marker, blob=blob, transfer_check=None)
    path = tmp_path/'cache.json'
    entry = dict(completion='f'*64, signature='a31be0f690bce1d0d94d8a41ae86f6ffd907a14f01074b737c27d1d7a97e79c4')
    monkeypatch.setattr(Path, 'lstat', identity)
    monkeypatch.setattr(Path, 'resolve', lambda p: p)
    monkeypatch.setattr(Path, 'rglob', lambda p, pattern: [stage/n for n in names])
    monkeypatch.setattr(retention, 'retained_proofs', lambda *args: {'RESULT.json': proof})
    for validator in ('9ac962589211c68062b5fd4da8672b302c546ffca1d346457365a77ce4902c53',
                      'd6fe57609da0eb4208ec211c39a7b8ba542cdb8d768dba37fe3480e5e8c76ce9'):
        path.write_text(H.json.dumps(dict(validator=validator, entries={str(stage): entry})))
        cache = H.PredecessorTransferValidationCache(path)
        cache.primary.cache_device = 46
        cache.primary.cache_mtime = 1_000_000_200
        with patch.object(cache.primary, '_verify', side_effect=AssertionError('legacy hit rehashed')):
            assert cache.verify(stage, job, entry['completion'])
        assert (cache.hits, cache.misses) == (1, 0) and cache._previous is None
    for target in (marker, blob):
        changed[target] = 201
        assert cache.primary._signature(stage, job)[0] != entry['signature']
        changed.clear()


def test_stale_primary_borrows_only_stable_exact_check(tmp_path):
    stage, job = tmp_path/'stage', tmp_path/'job'
    stage.mkdir()
    job.mkdir()
    for name in ('OUTCOME.json', 'PROCESS_RETURN.json'):
        (stage/name).write_bytes(b'fixture')
        (job/name).hardlink_to(stage/name)
    extra = stage/'diagnostic'
    extra.write_bytes(b'old')
    completion = staged_result_digest({p.name: p for p in stage.iterdir()})
    primary, sibling = tmp_path/'primary.json', tmp_path/'sibling.json'
    key = str(stage)
    signature, newest, _ = H.TransferValidationCache._signature(stage, job)
    entry = dict(completion=completion, signature=signature)
    for path, value in [(primary, dict(entry, signature='0'*64)), (sibling, entry)]:
        path.write_text(H.json.dumps(dict(validator=H.TRANSFER_CACHE_VALIDATOR, entries={key: value})))
    # Even a borrowed hit cannot rebind a stale memo when ROUND is too old.
    cache = H.PredecessorTransferValidationCache(primary, [sibling])
    donor, = cache.previous
    donor.cache_mtime = newest + 1_000_000_000
    assert cache.verify(stage, job, completion) and cache.hits == 1
    assert key not in cache.primary.entries and cache.primary.dirty
    assert H._adopted_binding(cache, key, 'request', 'raw') is None
    donor.cache_mtime -= 1
    assert cache.verify(stage, job, completion) and cache.misses == 1
    donor.cache_mtime += 1
    donor.cache_device += 1
    assert cache.verify(stage, job, completion) and cache.misses == 2
    donor.cache_device -= 1
    assert not cache.verify(stage, job, '0'*64)
    extra.rename(stage/'renamed')
    assert not cache.verify(stage, job, completion)
    assert (cache.hits, cache.misses) == (1, 4)
