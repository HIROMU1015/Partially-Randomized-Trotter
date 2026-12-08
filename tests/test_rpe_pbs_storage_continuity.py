"""Storage-only regressions; no scientific adapter or PBS submission."""
import hashlib
import json
import sqlite3
import subprocess
import threading
from pathlib import Path
from unittest.mock import patch

import pytest

from trottertracks import rpe_worker_storage as storage
from trottertracks.rpe_optimizer_concurrent import DistributedExecutor

GIB = 1024**3


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def test_restart_recovers_original_capacity_clock_from_timeout(tmp_path):
    from run_rpe_pbs_storage_worker import saved_storage_capacity

    sample = tmp_path/'STORAGE_SAMPLE.json'
    clock = dict(clock_id='same-node', epoch=100, monotonic=10)
    previous = dict(policy='quota', sampled_epoch=100, sample_clock=clock,
                    report=dict(accepting_new_jobs=True, reason=None, admission_sample=True))
    timeout = dict(policy='quota', report=dict(reason='STORAGE_USAGE_UNAVAILABLE'), last_good=previous)
    write(sample, timeout)
    assert saved_storage_capacity(sample, 'quota', dict(clock, epoch=600, monotonic=510)) == previous
    assert saved_storage_capacity(sample, 'quota', dict(clock, clock_id='other-boot')) is None
    write(sample, dict(timeout, report=dict(reason='FILESYSTEM_SPACE_LOW')))
    assert saved_storage_capacity(sample, 'quota', clock) is None


def independent_attempt(part, *, state='ACCEPTED', adopted=1, different=False, worker_state='TRANSFERRED'):
    spool = part/'worker'; job, attempt = 'job123','attempt123'; directory=spool/job/attempt
    write(directory/'WORKER_STATE.json',{'state':worker_state})
    write(directory/'ASSIGNMENT.json',dict(job_id=job, attempt_id=attempt, request_sha256='x'*64,
                                          request={'route':{'kind':'PR_DF'}}))
    write(directory/'OUTCOME.json',{});write(directory/'PROCESS_RETURN.json',{'returncode':0})
    (directory/'WORKER_PROCESS.lock').touch()
    raw = directory/job/'RESULT.json';raw.parent.mkdir();raw.write_bytes(b'abc'*6144)
    canonical=part/'jobs'/'PR_DF'/job/job/'RESULT.json';canonical.parent.mkdir(parents=True);canonical.write_bytes(b'xyz'*6144 if different else raw.read_bytes())
    db=part/'distributed/QUEUE.sqlite3';db.parent.mkdir()
    with sqlite3.connect(db) as conn:
        conn.execute('CREATE TABLE jobs (job_id, attempt_id, request_sha256, method, state, adopted_epoch, completion_sha256)')
        conn.execute('INSERT INTO jobs VALUES (?,?,?,?,?,?,?)',(job,attempt,'x'*64,'PR_DF',state,adopted,'y'*64))
    return spool,raw,canonical


def test_independent_copies_only_share_adopted_byte_identical_results(tmp_path):
    good, raw, original=independent_attempt(tmp_path/'good')
    unadopted, raw2, original2=independent_attempt(tmp_path/'unadopted',adopted=None)
    different, raw3, original3=independent_attempt(tmp_path/'different',different=True)
    unknown, raw4, original4=independent_attempt(tmp_path/'unknown',state='UNKNOWN')
    running, raw5, original5=independent_attempt(tmp_path/'running',worker_state='RUNNING')
    out=storage.share_independent_q3_copies([good,unadopted,different,unknown,running],[tmp_path],GIB)
    assert out['files']==1 and out['bytes']>0 and raw.samefile(original)
    assert not raw2.samefile(original2) and not raw3.samefile(original3)
    assert not raw4.samefile(original4) and not raw5.samefile(original5)
    assert raw.read_bytes()==b'abc'*6144
    assert storage.share_independent_q3_copies([good],[tmp_path],GIB)['files']==0


def test_independent_q3_cleanup_runs_at_receipt_and_after_interrupted_adoption(tmp_path):
    parts = tmp_path/'independent-search/parts'
    immediate, first, source1 = independent_attempt(parts/'one')
    delayed, second, source2 = independent_attempt(parts/'two', adopted=None)
    policy = dict(roots=[str(tmp_path)], limit_bytes=GIB,
                  sample_path=str(tmp_path/'usage.json'), cleanup_on_completion=True)
    storage.reclaim_transferred_attempt(policy, first.parent.parent)
    storage.reclaim_transferred_attempt(policy, second.parent.parent)
    assert first.samefile(source1)
    assert not second.samefile(source2)
    database = delayed.parent/'distributed/QUEUE.sqlite3'
    with sqlite3.connect(database) as connection:
        connection.execute('UPDATE jobs SET adopted_epoch=1')
    result = storage.reconcile_transferred_workspaces(policy, [immediate, delayed])
    assert result['shared_files'] == 1
    assert second.samefile(source2)


def local_storage_policy(tmp_path, run, spool):
    return dict(roots=[str(tmp_path)], sample_path=str(tmp_path/'usage.json'),
                limit_bytes=50*GIB, cleanup_on_completion=True,
                local_controller_storage=dict(run=str(run), worker=str(spool),
                                              artifact_cache=str(spool/'artifact-cache')))


def test_romutail_cleanup_shares_q3_after_adoption(tmp_path):
    run = tmp_path/'run'
    spool, raw, original = independent_attempt(run, adopted=None)
    # RomuTail's worker is a sibling of the controller RUN.
    local = tmp_path/'worker'
    spool.rename(local)
    raw = local/raw.relative_to(spool)
    attempt = raw.parent.parent
    db_path = run/'distributed/QUEUE.sqlite3'
    with sqlite3.connect(db_path) as db:
        db.execute("ALTER TABLE jobs ADD COLUMN host_id")
        db.execute("UPDATE jobs SET host_id='local'")
    policy = local_storage_policy(tmp_path, run, local)
    storage.reclaim_transferred_attempt(policy, attempt)
    assert not raw.samefile(original)
    with sqlite3.connect(db_path) as db:
        db.execute("UPDATE jobs SET adopted_epoch=1, host_id='other'")
    storage.reconcile_transferred_workspaces(policy, [local])
    assert not raw.samefile(original)
    with sqlite3.connect(db_path) as db:
        db.execute("UPDATE jobs SET host_id='local'")
    result = storage.reconcile_transferred_workspaces(policy, [local])
    assert result['shared_files'] == 1 and raw.samefile(original)
    assert storage.reconcile_transferred_workspaces(policy, [local])['shared_files'] == 0


def test_romutail_preparation_cas_sharing_requires_matching_receipt(tmp_path):
    import hashlib

    run = tmp_path/'run'
    spool = tmp_path/'worker'
    attempt = spool/'job'/'attempt'
    attempt.mkdir(parents=True)
    local, central = spool/'artifact-cache', run/'distributed/artifacts'
    raw = b'fixed input'
    sha = hashlib.sha256(raw).hexdigest()
    copies = [cache/sha[:2]/sha for cache in (local, central)]
    for path in copies:
        path.parent.mkdir(parents=True)
        path.write_bytes(raw)
    write(attempt/'ASSIGNMENT.json', dict(host_id='local', job_id='job', attempt_id='attempt',
        request_sha256='fixed', request=dict(route=dict(kind='preparation'),
            preparation=dict(input_git_bundles=[dict(sha256=sha)]))))
    write(attempt/'WORKER_PROFILE.json', dict(artifact_cache_directory=str(local)))
    write(attempt/'OUTCOME.json', dict(status='PREPARATION_FAILED', request_id='job',
                                      request_sha256='fixed', artifacts={}))
    write(attempt/'WORKER_STATE.json', dict(state='TRANSFERRED'))
    (attempt/'WORKER_PROCESS.lock').touch()
    db_path = run/'distributed/QUEUE.sqlite3'
    with sqlite3.connect(db_path) as db:
        db.execute("CREATE TABLE jobs(job_id,attempt_id,request_sha256,host_id,state,completion_sha256)")
        db.execute("INSERT INTO jobs VALUES ('job','attempt','different','local','ACCEPTED','receipt')")
    policy = local_storage_policy(tmp_path, run, spool)
    storage.reclaim_transferred_attempt(policy, attempt)
    assert not copies[0].samefile(copies[1])
    with sqlite3.connect(db_path) as db:
        db.execute("UPDATE jobs SET request_sha256='fixed'")
    write(attempt/'WORKER_STATE.json', dict(state='UNKNOWN'))
    storage.reconcile_transferred_workspaces(policy, [spool])
    assert not copies[0].samefile(copies[1])
    write(attempt/'WORKER_STATE.json', dict(state='TRANSFERRED'))
    result = storage.reconcile_transferred_workspaces(policy, [spool])
    assert result['shared_files'] == 1 and copies[0].samefile(copies[1])
    assert copies[0].read_bytes() == raw


@pytest.mark.parametrize('output', ['workspace/result.json', 'private/result.json', 'pf-runtime-cache/result.json'])
def test_pf_signal_cleanup_preserves_originals_and_declared_outputs(tmp_path, output):
    spool = tmp_path/'worker'
    attempt = spool/'job'/'attempt'
    original = b'fixed snapshot'
    sha = hashlib.sha256(original).hexdigest()
    result = b'saved result'
    result_sha = hashlib.sha256(result).hexdigest()
    cache = tmp_path/'artifacts'
    for key, payload in ((sha, original), (result_sha, result)):
        (cache/key[:2]).mkdir(parents=True, exist_ok=True)
        (cache/key[:2]/key).write_bytes(payload)
    relative = 'private/df-snapshot/context.json'
    private = attempt/relative
    private.parent.mkdir(parents=True)
    private.write_bytes(original)
    scratch = attempt/'pf-runtime-cache'
    scratch.mkdir()
    (scratch/'fontlist.json').write_bytes(b'rebuildable')
    write(attempt/'ASSIGNMENT.json', dict(job_id='job', attempt_id='attempt', request_sha256='fixed',
          request=dict(route=dict(kind='preparation'),
                       preparation=dict(provider='PF_SIGNALS', inputs={relative:sha}))))
    write(attempt/'WORKER_PROFILE.json', dict(artifact_cache_directory=str(cache)))
    write(attempt/'PROCESS_RETURN.json', dict(returncode=0))
    write(attempt/'OUTCOME.json', dict(status='PREPARATION_COMPLETE', request_id='job',
                                     request_sha256='fixed', artifacts={output:result_sha}))
    (attempt/'WORKER_PROCESS.lock').touch()
    policy = dict(roots=[str(tmp_path)], sample_path=str(tmp_path/'usage.json'),
                  limit_bytes=50*GIB, cleanup_on_completion=True)
    write(attempt/'WORKER_STATE.json', dict(state='UNKNOWN'))
    assert storage.reclaim_transferred_attempt(policy, attempt) == 0
    assert private.is_file() and scratch.is_dir()

    write(attempt/'WORKER_STATE.json', dict(state='TRANSFERRED'))
    private.write_bytes(b'modified input')
    storage.reclaim_transferred_attempt(policy, attempt)
    assert private.read_bytes() == b'modified input'
    assert scratch.is_dir() == output.startswith('pf-runtime-cache/')
    private.write_bytes(original)
    saved = cache/sha[:2]/sha
    saved.unlink()
    assert storage.reconcile_transferred_workspaces(policy, [spool])['copied_files'] == 0
    assert private.read_bytes() == original

    saved.write_bytes(original)
    if output.startswith('workspace/'):
        assert storage.reclaim_transferred_attempt(policy, attempt) == 1
    else:
        storage.reconcile_transferred_workspaces(policy, [spool])
    assert private.is_file() == output.startswith('private/')
    assert saved.read_bytes() == original
    assert (cache/result_sha[:2]/result_sha).read_bytes() == result
    assert (attempt/'OUTCOME.json').is_file()


@pytest.mark.parametrize('periodic', [False, True])
def test_df_signal_cleanup_retires_only_verified_private_inputs(tmp_path, periodic):
    spool = tmp_path/'worker'
    attempt = spool/'job'/'attempt'
    cache = tmp_path/'artifacts'
    snapshot = 'private/df-snapshot/state.json'
    script = 'private/df-terminal-transport/scripts/adapter.py'
    payloads = {snapshot: b'fixed snapshot', script: b'fixed adapter', 'workspace/result.json': b'result'}
    hashes = {name: hashlib.sha256(data).hexdigest() for name, data in payloads.items()}
    for name, data in payloads.items():
        sha = hashes[name]
        stored = cache/sha[:2]/sha
        stored.parent.mkdir(parents=True, exist_ok=True)
        stored.write_bytes(data)
        path = attempt/name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    write(attempt/'ASSIGNMENT.json', dict(job_id='job', attempt_id='attempt', request_sha256='fixed',
          request=dict(route=dict(kind='preparation'), preparation=dict(provider='DF_SIGNALS',
          inputs={snapshot: hashes[snapshot], 'adapter.py': hashes[script]},
          materialize_inputs={snapshot: snapshot, 'adapter.py': script}))))
    write(attempt/'WORKER_STATE.json', dict(state='TRANSFERRED'))
    write(attempt/'WORKER_PROFILE.json', dict(artifact_cache_directory=str(cache)))
    write(attempt/'PROCESS_RETURN.json', dict(returncode=0))
    write(attempt/'OUTCOME.json', dict(status='PREPARATION_COMPLETE', request_id='job',
          request_sha256='fixed', artifacts={'workspace/result.json': hashes['workspace/result.json']}))
    (attempt/'WORKER_PROCESS.lock').touch()
    policy = dict(roots=[str(tmp_path)], sample_path=str(tmp_path/'usage.json'),
                  limit_bytes=50*GIB, cleanup_on_completion=True)

    def cleanup():
        if periodic:
            return storage.reconcile_transferred_workspaces(policy, [spool])['copied_files']
        return storage.reclaim_transferred_attempt(policy, attempt)

    unexpected = attempt/'private/df-terminal-transport/output.log'
    unexpected.write_bytes(b'undeclared output')
    cleanup()
    assert unexpected.read_bytes() == b'undeclared output'
    unexpected.unlink()

    selected = attempt/script
    latest = cache/hashes[script][:2]/hashes[script]
    latest.write_bytes(b'modified original')
    assert cleanup() == 0
    assert selected.read_bytes() == payloads[script]
    latest.write_bytes(payloads[script])

    assert cleanup() == 1
    assert not (attempt/'private').exists()
    assert (attempt/'OUTCOME.json').is_file()
    assert latest.read_bytes() == payloads[script]
    assert cleanup() == 0


def test_independent_pressure_cleanup_includes_old_runs(tmp_path):
    older = tmp_path/('a'*20)
    active = tmp_path/('b'*20)
    old_spool, old_raw, old_receipt = independent_attempt(older/'independent-search/parts/package')
    live_spool, live_raw, live_receipt = independent_attempt(active/'independent-search/parts/package')
    protected, protected_raw, protected_receipt = independent_attempt(older/'independent-search/parts/protected')
    write(tmp_path/'STORAGE_EXCLUSIONS.json', {'excluded_paths': [str(protected)]})
    policy = dict(roots=[str(tmp_path)], limit_bytes=100*GIB, reclaim_start_bytes=40*GIB,
                  reclaim_target_bytes=35*GIB, sample_path=str(tmp_path/'usage.json'), cleanup_on_completion=True)
    with (patch.object(storage, '_used_bytes', return_value=86*GIB) as measure,
          patch.object(storage.shutil, 'disk_usage', return_value=type('Usage', (), {'free': 500*GIB})())):
        measured = storage.report(policy, refresh=True, proactive=True, measurement_only=True)
    assert measure.call_count == 1
    assert measured['accepting_new_jobs'] and measured['reclaim_pending'] and not measured['reclaim_checked']
    result = storage.reclaim_from_measurement(policy, measured, spools=[live_spool], pbs_runs=tmp_path)
    assert result['shared_files'] == 2
    assert old_raw.samefile(old_receipt) and live_raw.samefile(live_receipt)
    assert not protected_raw.samefile(protected_receipt)
    assert len(list(old_spool.glob('*/*/WORKER_STATE.json'))) == 1


def test_independent_admission_sampling_never_reclaims_or_repeats_scan(tmp_path):
    policy=dict(limit_bytes=50*GIB, roots=[str(tmp_path)], sample_path=str(tmp_path/'STORAGE_USAGE_GATEWAY.json'))
    (tmp_path/'OFFLINE_ACTIVE').touch()
    with (patch.object(storage,'_used_bytes',return_value=48*GIB) as measure,
          patch.object(storage,'_reclaim') as cleanup,
          patch.object(storage.shutil,'disk_usage',return_value=type('Usage',(),{'free':40*GIB})())):
        first=storage.report(policy,spools=(str(tmp_path),),proactive=True,measurement_only=True)
        second=storage.report(policy,spools=(str(tmp_path),),proactive=True,measurement_only=True)
    assert measure.call_count==1 and cleanup.call_count==0 and first==second
    assert first['used_bytes']==48*GIB and first['admission_sample'] and first['reclaim_pending']
    assert storage.compute_storage_observation(policy,[policy['sample_path']])['report']==first
    child=dict(policy,parent_compute_sample=policy['sample_path'])
    assert storage.parent_compute_storage_report(child)==first


def test_explicit_cleanup_thresholds_are_independent_of_admission_limit(tmp_path):
    from types import SimpleNamespace

    sample = tmp_path/'sample.json'
    policy = dict(limit_bytes=100*GIB, roots=[str(tmp_path)], sample_path=str(sample),
                  reclaim_start_bytes=40*GIB, reclaim_target_bytes=35*GIB)
    with (patch.object(storage, '_used_bytes', side_effect=[67*GIB, 100*GIB, 39*GIB]),
          patch.object(storage.shutil, 'disk_usage', return_value=SimpleNamespace(free=500*GIB))):
        current = storage.report(policy, refresh=True, proactive=True, measurement_only=True)
        assert current['accepting_new_jobs'] and current['reclaim_pending']
        assert current['reclaim_start_bytes'] == 40*GIB and current['reclaim_target_bytes'] == 35*GIB
        assert storage.duplicate_reclaim_target(current) == 32*GIB
        child = dict(policy, parent_compute_sample=str(sample))
        assert storage.parent_compute_storage_report(child) == current
        old_policy = {k:v for k,v in child.items() if k not in storage.RECLAIM_WATERMARK_FIELDS}
        assert not storage.parent_compute_storage_report(old_policy)['accepting_new_jobs']
        full = storage.report(policy, refresh=True, proactive=True, measurement_only=True)
        assert not full['accepting_new_jobs'] and full['reason'] == 'STORAGE_LIMIT_REACHED'
        assert storage.duplicate_reclaim_target(full) == 65*GIB
        low = storage.report(policy, refresh=True, proactive=True, measurement_only=True)
        assert low['accepting_new_jobs'] and not low['reclaim_pending']
        assert storage.duplicate_reclaim_target(low) == 0
    with pytest.raises(ValueError, match='Cleanup requires integer byte thresholds'):
        storage.policy_identity(dict(policy, reclaim_target_bytes=41*GIB))


def test_timed_subtotals_preserve_joint_hardlink_accounting(tmp_path):
    first, second = tmp_path/'first', tmp_path/'second'
    first.mkdir()
    second.mkdir()
    shared = first/'shared'
    shared.write_bytes(b'x'*16384)
    (second/'shared').hardlink_to(shared)
    (second/'other\nfile').write_bytes(b'y'*4096)
    roots = [str(second), str(first)]
    observations = {}
    measured = storage._used_bytes(roots, observations=observations)
    assert measured == storage._used_bytes(roots) == sum(row['bytes'] for row in observations.values())
    assert list(observations) == [str(first), str(second)]
    assert observations[str(second)]['bytes'] < storage._used_bytes([str(second)])


def test_filesystem_only_admission_checks_headroom_without_a_tree_scan(tmp_path):
    from types import SimpleNamespace
    from run_rpe_pbs_storage_worker import GatewayStorage

    sample = tmp_path/'STORAGE_USAGE_GATEWAY.json'
    policy = dict(limit_bytes=50*GIB, roots=[str(tmp_path)], sample_path=str(sample),
                  filesystem_only=True, parallel_usage_scan=True)
    gateway = GatewayStorage(sample, max_age=30, local_clock=True, policy_fingerprint=storage.policy_identity)
    with (patch.object(storage, '_used_bytes') as du,
          patch.object(storage, '_parallel_used_bytes') as parallel,
          patch.object(storage.shutil, 'disk_usage', return_value=SimpleNamespace(free=7*GIB)) as disk):
        measured = storage.report(policy, refresh=True, measurement_only=True)
        assert measured['limit_bytes'] is None and measured['used_bytes'] is None
        assert measured['filesystem_min_free_bytes'] == 5*GIB and measured['accepting_new_jobs']
        assert not measured['reclaim_pending']
        assert gateway.report(policy) == measured
        assert not gateway.report(dict(policy, filesystem_only=False))['accepting_new_jobs']
        assert storage.report(dict(policy, parent_compute_sample=str(sample))) == measured
        assert DistributedExecutor._fits_preparation_storage({'storage': measured}, {'storage_bytes':GIB}, GIB)
        assert not DistributedExecutor._fits_preparation_storage({'storage': measured}, {'storage_bytes':GIB}, 2*GIB)
        disk.return_value = SimpleNamespace(free=4*GIB)
        assert storage.report(policy, refresh=True, measurement_only=True)['reason'] == 'FILESYSTEM_SPACE_LOW'
        disk.side_effect = OSError('temporary statvfs failure')
        failed = storage.report(policy, refresh=True, measurement_only=True)
        assert not failed['accepting_new_jobs'] and failed['reason'] == 'STORAGE_USAGE_UNAVAILABLE'
        du.assert_not_called()
        parallel.assert_not_called()


def test_independent_admission_performs_no_storage_checks(tmp_path):
    from types import SimpleNamespace
    from run_rpe_pbs_storage_worker import GatewayStorage

    sample = tmp_path/'STORAGE_USAGE_GATEWAY.json'
    scan = tmp_path/'STORAGE_SAMPLE_IN_PROGRESS.json'
    policy = dict(limit_bytes=100*GIB, roots=[str(tmp_path)], sample_path=str(sample),
                  reclaim_start_bytes=40*GIB, reclaim_target_bytes=35*GIB)
    child_policy = dict(policy, parent_compute_sample=str(sample), admission_without_storage=True)
    gateway = GatewayStorage(sample, max_age=30, local_clock=True, policy_fingerprint=storage.policy_identity,
                             admission_without_storage=True)
    with (patch.object(storage, '_used_bytes', side_effect=AssertionError('unexpected scan')),
          patch.object(storage.shutil, 'disk_usage', side_effect=AssertionError('unexpected filesystem probe')),
          patch.object(storage, 'allocation_storage_report', side_effect=AssertionError('unexpected receipt read'))):
        assert gateway.admission_report(policy) is None
        assert storage.report(child_policy) is None
        assert storage.parent_compute_storage_report(child_policy) is None
        assert not sample.exists()

    scan.write_text('{"in_progress":true}')
    with (patch.object(storage, '_used_bytes', return_value=110*GIB) as du,
          patch.object(storage.shutil, 'disk_usage', return_value=SimpleNamespace(free=200*GIB)) as disk):
        measured = storage.report(policy, refresh=True, proactive=True, measurement_only=True)
        assert measured['reason'] == 'STORAGE_LIMIT_REACHED'
        assert storage.duplicate_reclaim_target(measured) == 75*GIB
        saved = sample.read_bytes()
        disk.side_effect = AssertionError('unexpected filesystem probe')
        assert gateway.report(policy) == measured
        assert storage.report(child_policy, measurement_only=True) == measured
        assert gateway.admission_report(policy) is None
        assert storage.report(child_policy) is None
        assert sample.read_bytes() == saved
        assert du.call_count == 1


def test_parallel_storage_matches_joint_du_across_batches(tmp_path):
    active, history = tmp_path/'active', tmp_path/'history'
    work = active/'independent-search/parts/package/worker'
    work.mkdir(parents=True)
    history.mkdir()
    for i in range(27):
        (work/str(i)).mkdir()
    result = work/'0'/'data'
    result.write_bytes(b'x'*16384)
    (work/'26'/'same').hardlink_to(result)
    (history/'same').hardlink_to(result)
    (work/'25'/'pointer').symlink_to(history, target_is_directory=True)
    skip = work/'10'
    (skip/'excluded').write_bytes(b'y'*65536)
    recovery = work.parent/'pf_auto/price-recovery/recheck-2/candidates'
    recovery.mkdir(parents=True)
    for i in range(49):
        (recovery/str(i)).mkdir()
        (recovery/str(i)/'shared').hardlink_to(result)
    roots = [str(history), str(active), str(work), str(tmp_path/'not-created')]
    exclusions = (str(skip),)
    observations = {}
    expected = storage._used_bytes(roots, excluded_paths=exclusions)
    with patch.object(storage, '_du_output', wraps=storage._du_output) as scan:
        assert storage._parallel_used_bytes(roots, timeout=10, excluded_paths=exclusions,
                                            observations=observations) == expected
    recovery_prefix = str(recovery) + '/'
    visited = [{arg for arg in call.args[0] if arg.startswith(recovery_prefix)} for call in scan.call_args_list]
    assert sum(bool(batch) for batch in visited) >= 3
    assert set().union(*visited) == {str(item) for item in recovery.iterdir()}
    assert set(observations) == {str(active), str(history)}
    assert sum(row['bytes'] for row in observations.values()) == expected
    policy = dict(roots=roots, limit_bytes=50*GIB, parallel_usage_scan=True,
                  sample_path=str(tmp_path/'sample.json'))
    write(tmp_path/'STORAGE_EXCLUSIONS.json', dict(excluded_paths=list(exclusions)))
    measured = storage.report(policy, refresh=True, proactive=True, measurement_only=True)
    assert measured['used_bytes'] == expected
    assert measured['accepting_new_jobs']


def test_molecule_storage_splits_sibling_runs_by_default(tmp_path):
    molecule = tmp_path/'runs/molecules/H4'
    first, second = [
        molecule/(digit*20)/'independent-search/parts/package/worker'
        for digit in 'ab'
    ]
    for worker in (first, second):
        (worker/'job').mkdir(parents=True)
    shared = first/'job/result'
    shared.write_bytes(b'x'*16384)
    (second/'job/copy').hardlink_to(shared)
    (molecule/'CONTROL.json').write_bytes(b'a'*4096)
    (molecule/'other-data').mkdir()
    (molecule/'other-data/file').write_bytes(b'b'*8192)
    outside = molecule.with_name('H6')
    outside.mkdir()
    (outside/'file').write_bytes(b'c'*65536)
    (molecule/('c'*20)).symlink_to(outside, target_is_directory=True)
    skipped = first/'ignored'
    skipped.mkdir()
    (skipped/'file').write_bytes(b'd'*32768)
    roots = [str(molecule)]
    write(tmp_path/'STORAGE_EXCLUSIONS.json', dict(excluded_paths=[str(skipped)]))
    policy = dict(roots=roots, limit_bytes=50*GIB, sample_path=str(tmp_path/'sample.json'))
    expected = storage._used_bytes(roots, excluded_paths=[str(skipped)])

    with patch.object(storage, '_du_output', wraps=storage._du_output) as scan:
        report = storage.report(policy, refresh=True, proactive=True, measurement_only=True)
    assert report['used_bytes'] == expected and report['accepting_new_jobs']
    assert report['root_subtotals'] == {str(molecule): {'bytes': expected}}
    commands = [call.args[0] for call in scan.call_args_list if call.args[0][0] == 'find']
    assert any(str(first/'job') in cmd and str(second/'job') not in cmd for cmd in commands)
    assert any(str(second/'job') in cmd and str(first/'job') not in cmd for cmd in commands)
    assert all(str(molecule) not in cmd for cmd in commands)

    with patch.object(storage, '_parallel_used_bytes') as parallel:
        report = storage.report(dict(policy, parallel_usage_scan=False), refresh=True,
                                proactive=True, measurement_only=True)
    parallel.assert_not_called()
    assert report['used_bytes'] == expected and report['accepting_new_jobs']


def test_molecule_storage_spreads_a_small_run_across_existing_walk_lanes(tmp_path):
    molecule = tmp_path/'runs/molecules/H4'
    small = molecule/('a'*20)/'independent-search/parts/package/worker'
    other = molecule/('b'*20)/'independent-search/parts/package/worker'
    for worker, jobs in ((small, 8), (other, 72)):
        for number in range(jobs):
            leaf = worker/str(number)
            leaf.mkdir(parents=True)
            (leaf/'result').write_bytes(b'test fixture'*512)
    (small/'shared').hardlink_to(other/'0/result')
    roots = [str(molecule)]
    expected = storage._used_bytes(roots)
    with patch.object(storage, '_du_output', wraps=storage._du_output) as walk:
        assert storage._parallel_used_bytes(roots, timeout=10, excluded_paths=[], observations={}) == expected
    small_batches = [call.args[0] for call in walk.call_args_list
                     if any(str(path).startswith(str(small)+'/') for path in call.args[0])]
    assert len(small_batches) >= 3


def test_molecule_storage_counts_remaining_files_after_concurrent_removals(tmp_path):
    molecule = tmp_path/'runs/molecules/H4'
    worker = molecule/('a'*20)/'independent-search/parts/package/worker'
    worker.mkdir(parents=True)
    shared = worker/'result'
    shared.write_bytes(b'x'*16384)
    (molecule/'result-link').hardlink_to(shared)
    transient_dir = worker/'artifacts'
    transient_dir.mkdir()
    transient = molecule/'tmp_obj_\nname'
    transient.write_bytes(b'discarded')
    policy = dict(roots=[str(molecule)], limit_bytes=50*GIB, sample_path=str(tmp_path/'sample.json'))
    lstat, find = Path.lstat, storage._du_output

    def remove_before_stat(path, *args, **kwargs):
        if path == transient_dir:
            transient_dir.rmdir()
        return lstat(path, *args, **kwargs)

    def remove_before_find(command, **kwargs):
        if str(transient) in command:
            transient.unlink()
        return find(command, **kwargs)

    with (patch.object(storage._storage_thread, 'stop', threading.Event(), create=True),
          patch.object(Path, 'lstat', remove_before_stat),
          patch.object(storage, '_du_output', side_effect=remove_before_find)):
        result = storage.report(policy, refresh=True, proactive=True, measurement_only=True)
    expected = storage._used_bytes([str(molecule)])
    assert not transient_dir.exists() and not transient.exists()
    assert result['accepting_new_jobs'] and result['used_bytes'] == expected
    assert result['root_subtotals'] == {str(molecule): {'bytes': expected}}


def test_parallel_storage_errors_other_than_disappearance_block_admission(tmp_path):
    molecule = tmp_path/'runs/molecules/H4'
    molecule.mkdir(parents=True)
    (molecule/'existing').write_bytes(b'bytes')
    policy = dict(roots=[str(molecule)], limit_bytes=50*GIB, sample_path=str(tmp_path/'sample.json'))
    failure = subprocess.CalledProcessError(
        1, ['find'], output=b'1:2 8 1\n',
        stderr=b"find: 'missing': No such file or directory\nfind: 'existing': Permission denied\n",
    )

    with patch.object(storage, '_du_output', side_effect=failure):
        result = storage.report(policy, refresh=True, proactive=True, measurement_only=True)
    assert not result['accepting_new_jobs']
    assert result['reason'] == 'STORAGE_USAGE_UNAVAILABLE' and result['used_bytes'] is None


def test_parallel_storage_rejects_root_removed_during_scan(tmp_path):
    molecule = tmp_path/'runs/molecules/H4'
    molecule.mkdir(parents=True)
    (molecule/'existing').write_bytes(b'bytes')
    policy = dict(roots=[str(molecule)], limit_bytes=50*GIB, sample_path=str(tmp_path/'sample.json'))
    find = storage._du_output

    def remove_root_before_find(command, **kwargs):
        molecule.rename(tmp_path/'moved')
        return find(command, **kwargs)

    with patch.object(storage, '_du_output', side_effect=remove_root_before_find):
        result = storage.report(policy, refresh=True, proactive=True, measurement_only=True)
    assert not result['accepting_new_jobs']
    assert result['reason'] == 'STORAGE_USAGE_UNAVAILABLE' and result['used_bytes'] is None


@pytest.mark.parametrize(('nested', 'parallel', 'alias'), [
    (False, False, False), (True, False, False), (True, True, False), (True, True, True),
])
def test_read_only_storage_is_reused_and_ambiguous_cleanup_gets_a_joint_total(tmp_path, nested, parallel, alias):
    from types import SimpleNamespace
    active = tmp_path/'active'
    active.mkdir()
    history = (active if nested else tmp_path)/'history'
    history.mkdir()
    shared = history/'shared'
    shared.write_bytes(b'x'*16384)
    (active/'shared').hardlink_to(shared)
    active_root = active
    if alias:
        active_root = tmp_path/'alias'
        active_root.symlink_to(active)
    roots = [str(active_root)] if nested and not alias else [str(history), str(active_root)]
    active_exclusions = (str(history),)
    actual = storage._used_bytes(roots)
    conservative = (storage._used_bytes([str(history)]) +
                    storage._used_bytes([str(active)], excluded_paths=active_exclusions))
    assert actual < conservative
    policy = dict(limit_bytes=conservative*2, roots=roots, sealed_roots=[str(history)],
                  sample_path=str(tmp_path/'sample.json'), parallel_usage_scan=parallel)
    original_statvfs = storage.os.statvfs
    def statvfs(path):
        if Path(path) == history:
            original = original_statvfs(path)
            return SimpleNamespace(f_flag=original.f_flag|storage.os.ST_RDONLY,
                                   f_bavail=original.f_bavail, f_frsize=original.f_frsize,
                                   f_blocks=original.f_blocks, f_bfree=original.f_bfree)
        return original_statvfs(path)
    with patch.object(storage.os,'statvfs',side_effect=statvfs), \
         patch.object(storage,'_used_bytes',wraps=storage._used_bytes) as measure, \
         patch.object(storage,'_parallel_used_bytes',wraps=storage._parallel_used_bytes) as parallel_measure:
        active_measure = parallel_measure if parallel else measure
        first = storage.report(policy,refresh=True,proactive=True,measurement_only=True)
        second = storage.report(policy,refresh=True,proactive=True,measurement_only=True)
        assert first['used_bytes'] == second['used_bytes'] == conservative
        assert second['used_bytes_upper_bound'] is True
        assert second['root_subtotals'][str(history)]['reused'] is True
        assert list(measure.call_args_list[0].args[0]) == [str(history)]
        assert [list(call.args[0]) for call in active_measure.call_args_list[-2:]] == [[str(active_root)], [str(active_root)]]
        assert (measure.call_count, parallel_measure.call_count) == ((1, 2) if parallel else (3, 0))
        assert active_measure.call_args.kwargs['excluded_paths'] == active_exclusions
        # The cached history alone reaches the boundary. Read the whole tree
        # exactly once without separately walking active files first.
        previous_calls = measure.call_count + parallel_measure.call_count
        usage, estimate = storage.measure_compute_storage(
            policy, storage.policy_identity(policy), Path(policy['sample_path']), timeout=10,
            observations={}, reclaim_start=second['root_subtotals'][str(history)]['bytes'])
        assert usage == actual and not estimate
        assert measure.call_count + parallel_measure.call_count == previous_calls + 1
        assert list(active_measure.call_args.args[0]) == roots
        assert not active_measure.call_args.kwargs['excluded_paths']
        # The separate-usage estimate is above the cleanup threshold.
        boundary = dict(policy, limit_bytes=conservative*100//80)
        result = storage.report(boundary,refresh=True,proactive=True,measurement_only=True)
        assert result['used_bytes'] == actual and not result['reclaim_pending']
        assert 'used_bytes_upper_bound' not in result
        assert list(active_measure.call_args.args[0]) == roots
        assert not active_measure.call_args.kwargs['excluded_paths']
        (history/'new-entry').touch()
        storage.report(policy,refresh=True,proactive=True,measurement_only=True)
        assert list(measure.call_args_list[-1 if parallel else -2].args[0]) == [str(history)]
    result = storage.report(policy,refresh=True,proactive=True,measurement_only=True)
    assert result['used_bytes'] == storage._used_bytes(roots) and 'used_bytes_upper_bound' not in result


def test_maintenance_reclaims_without_using_estimate_for_admission(tmp_path):
    part=tmp_path/'run'/'independent-search'/'parts'/'part';spool,raw,original=independent_attempt(part)
    policy=dict(limit_bytes=50*GIB,roots=[str(tmp_path)],sample_path=str(tmp_path/'maintenance.json'))
    measured=dict(limit_bytes=50*GIB,used_bytes=48*GIB,reason=None,accepting_new_jobs=True,
                  reclaim_start_bytes=40*GIB,reclaim_pending=True)
    with patch.object(storage,'_used_bytes',side_effect=AssertionError('no full admission scan in maintenance')), \
         patch.object(storage,'_reclaim',side_effect=lambda a,b,used,target,**kwargs:(used,0)), \
         patch.object(storage,'_share_transferred_git_packs',return_value=0):
        result=storage.reclaim_from_measurement(policy,measured,pbs_runs=str(tmp_path))
    assert result['status']=='CHECKED' and result['shared_files']==1 and raw.samefile(original)
    assert measured['used_bytes']==48*GIB and not Path(policy['sample_path']).exists()


@pytest.mark.parametrize('measurement', ['missing', 'timeout', 'below_threshold'])
def test_periodic_cleanup_shares_only_verified_terminal_copies_without_a_scan(tmp_path, measurement, monkeypatch):
    molecule = tmp_path/'molecules/H2'
    active, ended, running = (molecule/(letter*20) for letter in 'abc')
    parts = {run: run/'independent-search/parts' for run in (active, ended, running)}
    live_spool, live_copy, live_original = independent_attempt(parts[active]/'accepted')
    _, ended_copy, ended_original = independent_attempt(parts[ended]/'accepted')
    _, unknown_copy, unknown_original = independent_attempt(parts[ended]/'unknown', state='UNKNOWN')
    _, running_copy, running_original = independent_attempt(parts[running]/'accepted')
    for run in (ended, running):
        write(run/'allocations/session/SESSION_START.json', {'job_id':'fixture', 'epoch':1})
    write(ended/'allocations/session/SESSION_END.json', {'reason':'WORKER_EXIT', 'returncode':0, 'epoch':2})
    samples = dict(missing={},
                   timeout=dict(used_bytes=None, limit_bytes=100*GIB, reason='STORAGE_USAGE_UNAVAILABLE',
                                measurement_error='TimeoutExpired'),
                   below_threshold=dict(used_bytes=GIB, limit_bytes=100*GIB, reason=None))
    policy = dict(limit_bytes=100*GIB, roots=[str(molecule)], sample_path=str(tmp_path/'admission.json'),
                  cleanup_on_completion=True)
    def forbidden(*args, **kwargs):
        pytest.fail('Periodic cleanup must not scan usage or evict caches to meet a quota')
    monkeypatch.setattr(storage, '_used_bytes', forbidden)
    monkeypatch.setattr(storage, '_parallel_used_bytes', forbidden)
    monkeypatch.setattr(storage, '_reclaim', forbidden)
    monkeypatch.setattr(storage, 'PrefixStore', forbidden)

    result = storage.reclaim_from_measurement(policy, samples[measurement], periodic=True,
        spools=[live_spool], pbs_runs=molecule, active_namespace=active)
    assert result['status'] == 'CHECKED'
    assert result['ended_namespace_checked'] == str(ended)
    assert live_copy.samefile(live_original) and ended_copy.samefile(ended_original)
    assert not unknown_copy.samefile(unknown_original) and not running_copy.samefile(running_original)
    assert not Path(policy['sample_path']).exists()
    assert storage.allocation_storage_report(policy, policy['sample_path'])['accepting_new_jobs'] is False


def test_maintenance_compacts_only_unprotected_provider_source_in_ended_packages(tmp_path):
    from trottertracks.rpe_q3_coordinator import digest

    root = tmp_path/'runs'
    run = root/'retired'
    part = run/'independent-search/parts/package'
    session = run/'allocations/session'
    write(session/'SESSION_START.json', {'job_id': '12345', 'epoch': 1})
    write(part/'STOP_REQUESTED.json', {'reason': 'PBS_BLOCK_HANDOFF'})
    write(part/'ROUND.json', {'executor': {'distributed': {'preparation': {'compact_held_pf_source': True}}}})
    (part/'OWNER.lock').touch()

    def workspace(candidate):
        return part/f'pf_auto/candidates/{candidate}/pf_auto/pf_completion/provider_workspace'

    clean, owned, referenced = map(workspace, ('clean', 'owned', 'also-referenced'))
    clean.mkdir(parents=True)
    def git(*args, cwd=clean):
        return subprocess.check_output(['git', *args], cwd=cwd, stderr=subprocess.PIPE, text=True).strip()

    git('init')
    (clean/'src').mkdir()
    (clean/'src/base.py').write_bytes(b'fixed source')
    git('add', 'src')
    git('-c', 'user.name=test', '-c', 'user.email=test@example.invalid', 'commit', '-m', 'artificial')
    source = git('rev-parse', 'HEAD')
    for target in (owned, referenced):
        target.parent.mkdir(parents=True)
        git('clone', str(clean), str(target))
    for target in (clean, owned, referenced):
        write(target.parent/'PROVIDER_SOURCE.json', {'source': source})
        (target/'raw-evidence.json').write_bytes(b'original evidence')

    request = {'route': {'kind': 'preparation'}, 'preparation': {'controller_root': str(owned),
               'command': ['adapter', str(referenced/'src/base.py')]}}
    queue = part/'distributed/QUEUE.sqlite3'
    queue.parent.mkdir()
    with sqlite3.connect(queue) as db:
        db.execute('CREATE TABLE jobs(state,request,request_sha256)')
        db.execute('INSERT INTO jobs VALUES(?,?,?)', ('UNKNOWN', json.dumps(request), digest(request)))
    policy = dict(limit_bytes=50*GIB, roots=[str(root)], sample_path=str(tmp_path/'sample.json'))
    measured = dict(limit_bytes=50*GIB, used_bytes=79*GIB, reason='STORAGE_LIMIT_REACHED')

    def reclaim():
        return storage.reclaim_from_measurement(policy, measured, pbs_runs=root)

    policy['reclaim_ended_provider_sources'] = True
    assert reclaim()['compacted_provider_workspaces'] == 0  # session still owns the root
    del policy['reclaim_ended_provider_sources']
    write(session/'SESSION_END.json', {'reason': 'WORKER_EXIT', 'returncode': 0, 'epoch': 2})
    assert 'compacted_provider_workspaces' not in reclaim()
    assert (clean/'src/base.py').is_file()  # The saved-copy cleanup is opt-in.
    policy['reclaim_ended_provider_sources'] = True
    journal = queue.with_name(queue.name+'-wal')
    journal.write_bytes(b'uncheckpointed ledger')
    assert reclaim()['compacted_provider_workspaces'] == 0
    journal.unlink()
    exclusions = tmp_path/'STORAGE_EXCLUSIONS.json'
    write(exclusions, {'excluded_paths': [str(clean.parent)]})
    assert reclaim()['compacted_provider_workspaces'] == 0
    assert (clean/'src/base.py').is_file()
    exclusions.unlink()
    policy['sealed_roots'] = [str(clean.parent)]
    assert reclaim()['compacted_provider_workspaces'] == 0
    assert (clean/'src/base.py').is_file()
    del policy['sealed_roots']
    result = reclaim()
    assert result['compacted_provider_workspaces'] == 1 and result['reclaimed_provider_bytes'] > 0
    assert (owned/'src/base.py').is_file() and (referenced/'src/base.py').is_file()
    assert not (clean/'src/base.py').exists()
    assert reclaim()['compacted_provider_workspaces'] == 0
    assert all((target/'raw-evidence.json').read_bytes() == b'original evidence'
               for target in (clean, owned, referenced))
    storage.restore_provider_source(clean)
    assert (clean/'src/base.py').read_bytes() == b'fixed source'


def test_storage_admission_accounts_for_existing_and_new_reservations():
    report={'storage':dict(used_bytes=48*GIB,limit_bytes=50*GIB,accepting_new_jobs=True,
                          filesystem_free_bytes=100*GIB,filesystem_min_free_bytes=5*GIB)}
    assert DistributedExecutor._fits_preparation_storage(report,{'storage_bytes':GIB},GIB)
    assert not DistributedExecutor._fits_preparation_storage(report,{'storage_bytes':GIB},2*GIB)
    assert not DistributedExecutor._fits_preparation_storage(report,{},3*GIB)
    assert not DistributedExecutor._fits_preparation_storage({'storage':{'used_bytes':None,'limit_bytes':50*GIB,'accepting_new_jobs':False}}, {})


def test_compact_evidence_keeps_all_original_locators(tmp_path):
    spool, raw, original = independent_attempt(tmp_path)
    raw.unlink(); original.unlink()
    for relative in ('OUTCOME.json','COLLECTED_OUTCOME.json','job123/FINITE_SUPPORT.json'):
        left=spool/'job123'/'attempt123'/relative; right=tmp_path/'jobs'/'PR_DF'/'job123'/relative
        data=b'compact saved evidence'*512
        left.write_bytes(data);right.write_bytes(data)
    result=storage.share_independent_q3_copies([spool],[tmp_path],GIB)
    assert result['files']==3
    for relative in ('OUTCOME.json','COLLECTED_OUTCOME.json','job123/FINITE_SUPPORT.json'):
        left=spool/'job123'/'attempt123'/relative;right=tmp_path/'jobs'/'PR_DF'/'job123'/relative
        assert left.samefile(right) and left.read_bytes()==right.read_bytes()


def test_storage_reservation_is_kept_until_owner_ends(tmp_path):
    from trottertracks.rpe_q3_store import JobStore
    store=JobStore(tmp_path/'queue.sqlite3')
    store.reserve('PR_DF','job',{'route':{'kind':'artificial'}},1,True)
    [row]=store.claim('local',1,assignment_detail={'storage_reservation_bytes':GIB})
    store.update('local','job',row['attempt_id'],'RUNNING',{'progress':'active'})
    assert store.row('job')['detail']['storage_reservation_bytes']==GIB


def test_cleanup_batches_measure_whole_policy_only_once(tmp_path):
    paths=[tmp_path/f'copy-{i:03}' for i in range(65)]
    for path in paths:
        path.touch()
    def small_du(command, **kwargs):
        return ''.join(f'4096\t{name}\n' for name in command[command.index('--')+1:])
    with patch.object(storage,'_acknowledged_copies',return_value=[(1,i,path) for i,path in enumerate(paths)]), \
         patch.object(storage,'_remove_copy',return_value=True), \
         patch.object(storage,'_du_output',side_effect=small_du) as du, \
         patch.object(storage,'_used_bytes',return_value=0) as measure:
        used,removed=storage._reclaim([], [str(tmp_path)], 65*4096, 0)
    assert removed==65 and used==0 and du.call_count==3 and measure.call_count==1


def test_bundled_streaming_cache_installs_initialization_and_helpers(tmp_path, monkeypatch):
    import base64, hashlib, zipfile
    import trottertracks
    from trottertracks import rpe_preparation_artifacts as pinned
    from types import SimpleNamespace
    import run_rpe_pbs_storage_worker as launcher
    implementation = pinned.ArtifactCache
    class LegacyCache:
        def __init__(self, root): self.root = root
    monkeypatch.setattr(pinned, 'ArtifactCache', LegacyCache)
    monkeypatch.setattr(trottertracks, '_pipeline_preparation_artifacts', SimpleNamespace(ArtifactCache=implementation), raising=False)
    monkeypatch.setattr(trottertracks, '__path__', list(trottertracks.__path__))
    package=tmp_path/'worker.pyz'
    with zipfile.ZipFile(package,'w') as z:z.writestr('trottertracks/_pipeline_preparation_artifacts.py','')
    launcher.configure_artifact_transport(package)
    cache=LegacyCache(tmp_path/'cache')
    data=b'operational fixture';sha=hashlib.sha256(data).hexdigest()
    assert cache.missing([sha])==[sha]
    cache.put({sha:base64.b64encode(data).decode()})
    assert cache.missing([sha])==[] and cache.get([sha])[sha]==base64.b64encode(data).decode()


def test_cleanup_failure_does_not_invalidate_fresh_capacity_measurement(tmp_path):
    policy = dict(roots=[str(tmp_path)], limit_bytes=100, sample_path=str(tmp_path/'sample.json'))
    with patch.object(storage, '_used_bytes', return_value=81) as measure, \
         patch.object(storage, '_reclaim', side_effect=OSError('artificial cleanup failure')):
        result = storage.report(policy, spools=[str(tmp_path)], proactive=True)
    assert result['used_bytes'] == 81
    assert result['accepting_new_jobs'] is True
    assert 'cleanup_error' in result
    assert measure.call_count == 2


def test_background_storage_never_blocks_poll_or_offers_unmeasured_capacity(tmp_path):
    from threading import Event
    policy=dict(limit_bytes=100, roots=[str(tmp_path)], sample_path=str(tmp_path/'sample.json'))
    ready=Event(); started=Event()
    def measure(*args, **kwargs):
        started.set(); assert ready.wait(2)
        return dict(limit_bytes=100,used_bytes=10,accepting_new_jobs=True,reason=None,
                    filesystem_free_bytes=1000,filesystem_min_free_bytes=10)
    with patch.object(storage,'report',side_effect=measure):
        lane=storage.BackgroundStorage(policy)
        try:
            assert not lane.poll()['accepting_new_jobs']
            assert started.wait(1)
            assert not lane.poll()['accepting_new_jobs']
            ready.set(); lane.sample.result(timeout=2)
            assert lane.poll()['accepting_new_jobs']
        finally:
            ready.set(); lane.close()


def test_cancelled_measurement_leaves_the_last_shared_sample(tmp_path):
    sample = tmp_path/'sample.json'
    policy = dict(limit_bytes=50*GIB, roots=[str(tmp_path)], sample_path=str(sample))
    assert storage.report(policy, refresh=True, proactive=True, measurement_only=True)['accepting_new_jobs']
    original = sample.read_bytes()
    stop = threading.Event()

    def cancel(*args, **kwargs):
        stop.set()
        raise subprocess.TimeoutExpired('capacity scan', 0)

    with patch.object(storage._storage_thread, 'stop', stop, create=True), \
         patch.object(storage, 'measure_compute_storage', side_effect=cancel):
        result = storage.report(policy, refresh=True, proactive=True, measurement_only=True)
    assert result['reason'] == 'STORAGE_USAGE_UNAVAILABLE' and not result['accepting_new_jobs']
    assert sample.read_bytes() == original


def test_owned_sampler_child_is_reaped_when_stopping(tmp_path):
    import subprocess, sys, threading, time
    from trottertracks import rpe_worker_storage as storage
    stop = threading.Event()
    errors = []
    marker = tmp_path/'pid'
    def sample():
        storage.set_storage_stop_event(stop)
        try:
            storage._du_output([sys.executable,'-c',
                'import os,time,pathlib,sys; pathlib.Path(sys.argv[1]).write_text(str(os.getpid())); time.sleep(60)',str(marker)],
                timeout=60,text=True,stderr=subprocess.PIPE)
        except subprocess.TimeoutExpired:
            errors.append('cancelled')
    thread = threading.Thread(target=sample)
    thread.start()
    try:
        deadline = time.monotonic()+5
        while not marker.exists() and time.monotonic()<deadline:
            time.sleep(.01)
        assert marker.exists()
        pid = int(marker.read_text())
    finally:
        stop.set()
        thread.join(timeout=5)
    assert not thread.is_alive() and errors == ['cancelled']
    assert not Path('/proc',str(pid)).exists()


@pytest.mark.parametrize('streamed', [False, True])
def test_storage_timeout_keeps_lane_locked_until_child_exit(tmp_path, monkeypatch, streamed):
    import fcntl
    import time
    from io import BytesIO

    exited = threading.Event()
    signals = []

    class Child:
        pid = 43210
        stdin = stderr = None
        stdout = BytesIO()

        def communicate(self, *, timeout):
            assert timeout is not None
            raise subprocess.TimeoutExpired('storage scan', timeout)

        def poll(self):
            return -9 if exited.is_set() else None

    child = Child()

    def signal_group(pid, sig):
        assert pid == child.pid
        if sig == 0:
            assert exited.is_set()
            raise ProcessLookupError
        signals.append(sig)

    class FakeSelector:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def register(self, *args):
            pass

        def select(self, timeout):
            return []

    with (patch.object(storage, '_start_storage_child', return_value=child),
          patch.object(storage.os, 'killpg', side_effect=signal_group)):
        monkeypatch.setattr(storage, 'STORAGE_CHILD_EXIT_SECONDS', .01)
        if streamed:
            monkeypatch.setattr(storage.selectors, 'DefaultSelector', FakeSelector)

        lock_path = tmp_path/'sampler.lock'
        try:
            with lock_path.open('a+b') as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                with storage.storage_child_locks(lock):
                    with pytest.raises(storage.StorageChildExitPending, match='termination unconfirmed'):
                        if streamed:
                            storage._timed_du(['du'], [tmp_path], {}, timeout=.01)
                        else:
                            storage._maintenance_output(['find'], timeout=.01)
                    assert storage.storage_stopping()
            assert child.stdout.closed
            assert signals == [storage.signal.SIGKILL]
            assert storage.pending_storage_child_groups() == {child.pid}
            with lock_path.open('a+b') as next_owner:
                with pytest.raises(BlockingIOError):
                    fcntl.flock(next_owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
        finally:
            exited.set()
            deadline = time.monotonic()+3
            while storage.pending_storage_child_groups() and time.monotonic() < deadline:
                time.sleep(.01)
    assert not storage.pending_storage_child_groups()
    with lock_path.open('a+b') as next_owner:
        fcntl.flock(next_owner, fcntl.LOCK_EX | fcntl.LOCK_NB)


def test_contended_storage_sampler_uses_only_recent_actual_sample(tmp_path):
    import fcntl,time,json
    policy=dict(limit_bytes=10*2**30,roots=[str(tmp_path)],sample_path=str(tmp_path/'sample.json'))
    sample=storage.report(policy,refresh=True,proactive=True,measurement_only=True)
    assert sample['used_bytes'] is not None
    with (tmp_path/'sample.lock').open('a+b') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        result=storage.report(policy,refresh=True,proactive=True,measurement_only=True,nonblocking=True)
        assert result['measurement_in_progress'] is True
        assert result['measurement_age_seconds']<storage.SAMPLE_SECONDS
        assert result['used_bytes']==sample['used_bytes']
        saved=json.loads((tmp_path/'sample.json').read_text())
        saved['sampled_epoch']=time.time()-storage.SAMPLE_SECONDS-1
        (tmp_path/'sample.json').write_text(json.dumps(saved))
        result=storage.report(policy,refresh=True,proactive=True,measurement_only=True,nonblocking=True)
        assert result['accepting_new_jobs'] and result['measurement_in_progress']
        saved['sampled_epoch']=time.time()-storage.STALE_LOW_WATER_SECONDS-1
        (tmp_path/'sample.json').write_text(json.dumps(saved))
        result=storage.report(policy,refresh=True,proactive=True,measurement_only=True,nonblocking=True)
        assert result['reason']=='STORAGE_MEASUREMENT_PENDING' and not result['accepting_new_jobs']


def test_terminal_copy_ledger_reuses_estimates_and_invalidates_changed_paths(tmp_path):
    ledger=storage.TerminalCopyLedger()
    path=tmp_path/'terminal-copy';path.write_bytes(b'old')
    names=[str(path)]
    with patch.object(storage,'_du_output',return_value=f'4096\t{path}\n') as measure:
        assert ledger.sizes(names,10)=={str(path):4096}
        assert ledger.sizes(names,10)=={str(path):4096} and measure.call_count==1
        path.write_bytes(b'changed')
        ledger.sizes(names,10)
        assert measure.call_count==2
        ledger.retire(path);ledger.sizes(names,10)
        assert measure.call_count==3
        ledger.retain([])
        assert not ledger.entries


def test_terminal_copy_estimates_survive_concurrent_completion_cleanup(tmp_path):
    first, second = tmp_path/'first', tmp_path/'second'
    first.write_bytes(b'first')
    second.write_bytes(b'second')
    ledger = storage.TerminalCopyLedger()

    def measure(*args, **kwargs):
        first.unlink()
        raise subprocess.CalledProcessError(1, args[0], output=f'4096\t{second}\n',
                                            stderr=f'du: {first}: No such file or directory')

    with patch.object(storage, '_du_output', side_effect=measure):
        assert ledger.sizes([str(first), str(second)], 10) == {str(second): 4096}
    assert ledger.sizes([str(first), str(second)], 10) == {str(second): 4096}
    second.write_bytes(b'changed')
    with patch.object(storage, '_du_output', side_effect=subprocess.CalledProcessError(
            1, ['du'], stderr='du: Permission denied')):
        with pytest.raises(subprocess.CalledProcessError):
            ledger.sizes([str(second)], 10)


def test_incremental_storage_ledger_matches_du_with_hardlinks_sparse_mutation_and_delete(tmp_path):
    import os
    ledger=storage.IncrementalStorageLedger()
    left=tmp_path/'left';right=tmp_path/'right';left.mkdir();right.mkdir()
    file=left/'raw';file.write_bytes(b'a'*8192);os.link(file,right/'link')
    sparse=right/'sparse'
    with sparse.open('wb') as stream:stream.seek(1024*1024);stream.write(b'x')
    (left/'sym').symlink_to(sparse)
    roots=[str(left),str(right)]
    expected=lambda:storage._used_bytes(roots)
    assert ledger.scan(roots)==expected()
    file.write_bytes(b'b'*32768)
    assert ledger.scan(roots)==expected()
    (right/'link').unlink();(left/'new').mkdir();(left/'new'/'leaf').write_bytes(b'z'*4096)
    assert ledger.scan(roots)==expected()
    file.unlink();sparse.unlink()
    assert ledger.scan(roots)==expected()
    assert not ledger.disabled


def test_incremental_storage_ledger_disables_on_reconciliation_mismatch(tmp_path):
    ledger=storage.IncrementalStorageLedger()
    assert ledger.measure([str(tmp_path)],timeout=5,du=lambda:123)==123
    assert ledger.disabled
    assert ledger.measure([str(tmp_path)],timeout=5,du=lambda:456)==456


def test_enospc_persistence_keeps_actual_pressure_measurement(tmp_path):
    import errno
    from types import SimpleNamespace
    policy=dict(limit_bytes=10**9,roots=[str(tmp_path)],sample_path=str(tmp_path/'sample.json'))
    with patch.object(storage,'policy_used_bytes',return_value=500000000), \
            patch.object(storage.shutil,'disk_usage',return_value=SimpleNamespace(free=0)), \
            patch.object(storage,'atomic_json',side_effect=OSError(errno.ENOSPC,'fixture full')):
        value=storage.report(policy,refresh=True,proactive=True,measurement_only=True)
    assert value['used_bytes']==500000000 and value['reason']=='FILESYSTEM_SPACE_LOW'
    assert value['persist_error'] and not value['accepting_new_jobs']
    assert storage.duplicate_reclaim_target(value)>0


def test_delayed_sample_reuse_requires_headroom_and_current_free_space(tmp_path):
    from types import SimpleNamespace
    policy=dict(limit_bytes=1000,roots=[str(tmp_path)])
    value=dict(limit_bytes=1000,used_bytes=300,reason=None,accepting_new_jobs=True,
               filesystem_free_bytes=1000,filesystem_min_free_bytes=100)
    with patch.object(storage.shutil,'disk_usage',return_value=SimpleNamespace(free=900)):
        assert storage.reusable_low_water_sample(policy,value,10)['accepting_new_jobs']
    with patch.object(storage.shutil,'disk_usage',return_value=SimpleNamespace(free=90)):
        assert storage.reusable_low_water_sample(policy,value,10) is None
    with patch.object(storage.shutil,'disk_usage',return_value=SimpleNamespace(free=300)):
        assert storage.reusable_low_water_sample(policy,value,10) is None


def test_background_cleanup_is_not_repeated_for_same_measurement(tmp_path):
    from unittest.mock import patch
    from trottertracks import rpe_worker_storage as storage
    policy=dict(limit_bytes=100, roots=[str(tmp_path)], sample_path=str(tmp_path/'sample.json'))
    observation=dict(limit_bytes=100,used_bytes=90,accepting_new_jobs=True,reason=None,
                     filesystem_free_bytes=1000,filesystem_min_free_bytes=10)
    with patch.object(storage,'report',return_value=observation), \
         patch.object(storage,'duplicate_reclaim_target',return_value=True), \
         patch.object(storage,'reclaim_from_measurement') as reclaim:
        lane=storage.BackgroundStorage(policy)
        try:
            lane.poll();lane.sample.result(timeout=2)
            lane.poll();lane.cleanup.result(timeout=2)
            for _ in range(10):lane.poll()
            assert reclaim.call_count==1
        finally:lane.close()


def test_background_cleanup_waits_after_no_savings_but_reacts_to_new_pressure(tmp_path, monkeypatch):
    from concurrent.futures import Future
    from trottertracks import rpe_worker_storage as storage

    class InlinePool:
        def submit(self, fn, *args, **kwargs):
            future = Future()
            future.set_result(fn(*args, **kwargs))
            return future

    clock = [100.0]
    monkeypatch.setattr(storage.time, 'monotonic', lambda: clock[0])
    policy = dict(limit_bytes=100, roots=[str(tmp_path)], sample_path=str(tmp_path/'sample.json'))
    observation = dict(limit_bytes=100, used_bytes=90, accepting_new_jobs=True, reason=None,
                       filesystem_free_bytes=1000, filesystem_min_free_bytes=10)
    monkeypatch.setattr(storage, 'report', lambda *a, **k: dict(observation))
    calls = []
    monkeypatch.setattr(storage, 'reclaim_from_measurement', lambda *a, **k: calls.append(clock[0]) or
                        dict(status='CHECKED', copied_files=0, shared_bytes=0, evicted_prefix_checkpoints=0))
    lane = storage.BackgroundStorage(policy)
    lane.pool.shutdown()
    lane.pool = InlinePool()
    lane.poll(); lane.poll(); lane.poll()
    assert calls == [100]
    for tick in (105, 110, 115, 120):
        clock[0] = tick
        lane.poll(); lane.poll()
    assert calls == [100]
    observation.update(filesystem_free_bytes=1, reason='FILESYSTEM_SPACE_LOW')
    clock[0] = 125
    lane.poll(); lane.poll(); lane.poll()
    assert calls == [100, 125]
    observation.update(reason=None, measurement_in_progress=True, measurement_age_seconds=5)
    clock[0] = 200
    lane.poll(); lane.poll()
    assert calls == [100, 125]  # a reused low-water sample is not a fresh measurement
    observation.update(reason='STORAGE_MEASUREMENT_PENDING')
    clock[0] = 210
    lane.poll(); lane.poll()
    assert calls == [100, 125]  # a stale measurement cannot trigger cleanup


def test_failed_workspace_reclamation_only_opens_attempts_with_git_workspaces(tmp_path, monkeypatch):
    from trottertracks import rpe_worker_storage as storage
    for index in range(120):
        attempt = tmp_path/'spool'/f'job-{index}'/'attempt'
        attempt.mkdir(parents=True)
        (attempt/'WORKER_STATE.json').write_text('{}')
    spool = tmp_path/'spool'
    first, second = spool/'job-4'/'attempt', spool/'job-5'/'attempt'
    (first/'workspace/.git').mkdir(parents=True)
    (second/'workspaces/provider/.git').mkdir(parents=True)
    monkeypatch.setattr(storage, '_acknowledged_copies', lambda *_: [])
    examined = []
    monkeypatch.setattr(storage, 'compact_failed_preparation_workspaces', lambda path: examined.append(path) or 0)
    assert storage._reclaim([str(spool)], [str(spool)], 100, 0, remeasure=False) == (100, 0)
    assert examined == [first, second]


def test_du_disappearing_file_retry_keeps_total_deadline_and_owned_subprocess(tmp_path):
    errors=subprocess.CalledProcessError(1,['du'],stderr='du: No such file or directory')
    with patch.object(storage,'_du_output',side_effect=[errors,'4096\ttotal\n']) as du, \
         patch.object(storage.time,'monotonic',side_effect=[10.,17.]):
        assert storage._used_bytes([str(tmp_path)],timeout=20)==4096
    assert [call.kwargs['timeout'] for call in du.call_args_list]==[20,13.]
    with patch.object(storage,'_du_output',side_effect=errors) as du, \
         patch.object(storage.time,'monotonic',side_effect=[10.,31.]):
        import pytest
        with pytest.raises(subprocess.TimeoutExpired):
            storage._used_bytes([str(tmp_path)],timeout=20)
    assert du.call_count==1


def test_independent_low_water_lease_is_bounded_and_fails_closed(tmp_path):
    from run_rpe_pbs_storage_worker import GatewayStorage
    sample=tmp_path/'STORAGE_SAMPLE.json'
    policy=dict(roots=[str(tmp_path)],limit_bytes=50*GIB,
                sample_path=str(sample),parent_compute_sample=str(sample))
    identity=storage.policy_identity(policy)
    measured=dict(limit_bytes=50*GIB,used_bytes=20*GIB,accepting_new_jobs=True,
                  reason=None,filesystem_free_bytes=100*GIB,filesystem_min_free_bytes=5*GIB,
                  reclaim_start_bytes=40*GIB,reclaim_target_bytes=35*GIB,
                  measurement_seconds=200)
    good=dict(policy=identity,sampled_epoch=100,report=measured,independent_low_water_seconds=600)
    write(sample,good)
    gateway=GatewayStorage(sample,max_age=30,local_clock=True,policy_fingerprint=storage.policy_identity)
    for reader in (gateway.report,storage.parent_compute_storage_report):
        with patch.object(storage.time,'time',return_value=200), patch.object(storage,'_independent_free_sample',return_value=99*GIB):
            report=reader(policy)
            assert report['accepting_new_jobs'] and report['used_bytes']==21*GIB
            assert report['last_measured_used_bytes']==20*GIB and report['used_bytes_estimate']
        for now,free in ((700,99*GIB),(201,79*GIB),(201,4*GIB)):
            with patch.object(storage.time,'time',return_value=now), patch.object(storage,'_independent_free_sample',return_value=free):
                assert not reader(policy)['accepting_new_jobs']
    failure=dict(good,sampled_epoch=190,last_good=good,report=dict(
        reason='STORAGE_USAGE_UNAVAILABLE',accepting_new_jobs=False,used_bytes=None,measurement_error='TimeoutExpired'))
    write(sample,failure)
    with patch.object(storage.time,'time',return_value=220), patch.object(storage,'_independent_free_sample',return_value=98*GIB):
        assert gateway.report(policy)['used_bytes']==22*GIB
        assert storage.parent_compute_storage_report(policy)['measurement_age_seconds']==120
    with patch.object(storage.time,'time',return_value=701), patch.object(storage,'_independent_free_sample',return_value=98*GIB):
        assert not gateway.report(policy)['accepting_new_jobs']
    failure['report']['measurement_error']='PermissionError'
    write(sample,failure)
    with patch.object(storage.time,'time',return_value=200):
        assert not gateway.report(policy)['accepting_new_jobs']
    write(sample,dict(good,policy=dict(identity,limit_bytes=60*GIB)))
    with patch.object(storage.time,'time',return_value=200):
        assert not gateway.report(policy)['accepting_new_jobs']


@pytest.mark.parametrize('kind', ['TimeoutExpired', 'StorageChildExitPending', 'raised'])
def test_independent_timeout_preserves_positive_bounded_storage_estimate(tmp_path, kind):
    from run_rpe_pbs_storage_worker import storage_retry_delay, unavailable_storage_report

    sample = tmp_path/'STORAGE_USAGE_GATEWAY.json'
    policy = dict(roots=[str(tmp_path)], limit_bytes=100*GIB, sample_path=str(sample))
    identity = storage.policy_identity(policy)
    measured = dict(reason=None, accepting_new_jobs=True, used_bytes=56*GIB, filesystem_free_bytes=100*GIB,
                    filesystem_min_free_bytes=10*GIB, admission_sample=True, recent_growth_bytes=2*GIB)
    prior = dict(policy=identity, sampled_epoch=100, independent_low_water_seconds=600, report=measured)
    failure = (subprocess.TimeoutExpired(['du'], 600) if kind == 'raised' else
               dict(reason='STORAGE_USAGE_UNAVAILABLE', accepting_new_jobs=False, used_bytes=None,
                    measurement_error=kind, measurement_seconds=601.2, measurement_timeout_seconds=600))
    timed_out = unavailable_storage_report(policy, failure)
    write(sample, dict(prior, sampled_epoch=701.2, last_good=prior, report=timed_out))
    assert storage_retry_delay(timed_out) == 60
    assert storage_retry_delay({k:v for k,v in timed_out.items() if k != 'measurement_timeout_seconds'}) == 60
    with patch.object(storage.time, 'time', return_value=1000), \
         patch.object(storage, '_independent_free_sample', return_value=99*GIB):
        report = storage.allocation_storage_report(policy, sample)
        assert report['accepting_new_jobs'] and report['used_bytes'] == 59*GIB
        assert report['last_measured_used_bytes'] == 56*GIB and report['measurement_recovery_reuse']
    for now, free in ((1000, 60*GIB), (1000, 9*GIB), (1900, 99*GIB)):
        with patch.object(storage.time, 'time', return_value=now), \
             patch.object(storage, '_independent_free_sample', return_value=free):
            assert not storage.allocation_storage_report(policy, sample)['accepting_new_jobs']
    write(sample, prior)
    write(sample.with_name('STORAGE_SAMPLE_IN_PROGRESS.json'),
          dict(policy=identity, started_epoch=660, timeout_seconds=600, sweep_timeout_seconds=1200))
    with patch.object(storage.time, 'time', return_value=1000), \
         patch.object(storage, '_independent_free_sample', return_value=99*GIB):
        assert storage.allocation_storage_report(policy, sample)['measurement_recovery_reuse']


@pytest.mark.parametrize('reason', ['STORAGE_LIMIT_REACHED', 'FILESYSTEM_SPACE_LOW', 'STORAGE_USAGE_UNAVAILABLE'])
def test_storage_failure_without_verified_timeout_cannot_reuse_old_capacity(tmp_path, reason):
    from run_rpe_pbs_storage_worker import unavailable_storage_report

    sample = tmp_path/'STORAGE_USAGE_GATEWAY.json'
    policy = dict(roots=[str(tmp_path)], limit_bytes=100*GIB, sample_path=str(sample))
    identity = storage.policy_identity(policy)
    prior = dict(policy=identity, sampled_epoch=100, report=dict(
        reason=None, accepting_new_jobs=True, used_bytes=56*GIB, filesystem_free_bytes=100*GIB,
        filesystem_min_free_bytes=10*GIB, admission_sample=True))
    failure = dict(reason=reason, accepting_new_jobs=False, used_bytes=None)
    if reason == 'STORAGE_USAGE_UNAVAILABLE':
        failure.update(measurement_error='TimeoutExpired', measurement_timeout_seconds=600, persist_error='OSError')
    report = unavailable_storage_report(policy, failure)
    write(sample, dict(policy=identity, sampled_epoch=700, report=report,
                       independent_low_water_seconds=600, last_good=prior))
    with patch.object(storage.time, 'time', return_value=710), \
         patch.object(storage, '_independent_free_sample', return_value=99*GIB):
        assert not storage.allocation_storage_report(policy, sample)['accepting_new_jobs']
    assert report['reason'] == reason and 'measurement_error' not in report


def test_ended_fixed_tree_duplicate_is_reclaimed_once_and_remains_readable(tmp_path):
    import shutil
    part=tmp_path/'part'
    workspace=part/'candidate/provider_workspace'
    fixed=tmp_path/'fixed'
    fixed.mkdir()
    def git(where,*args):
        return subprocess.check_output(['git','-C',str(where),*args],stderr=subprocess.PIPE,text=True).strip()
    git(fixed,'init')
    (fixed/'source.py').write_text('immutable SOURCE')
    git(fixed,'add','source.py')
    git(fixed,'-c','user.name=test','-c','user.email=test@example.invalid','commit','-m','fixed')
    source=git(fixed,'rev-parse','HEAD')
    tree=git(fixed,'rev-parse','HEAD^{tree}')
    workspace.parent.mkdir(parents=True)
    git(fixed,'clone','--shared',str(fixed),str(workspace))
    duplicate=workspace/'.git/objects'/tree[:2]/tree[2:]
    duplicate.parent.mkdir(exist_ok=True)
    def repeat():
        shutil.copy2(fixed/'.git/objects'/tree[:2]/tree[2:],duplicate)
        duplicate.chmod(0o444)
    repeat()
    write(workspace.parent/'PROVIDER_SOURCE.json',dict(source=source,root=str(fixed)))
    assert storage._compact_ended_fixed_trees(part,[workspace],('ended',),(),GIB,None)[0]==1
    assert not duplicate.exists()
    assert git(workspace,'cat-file','-t',tree)=='tree'
    assert (workspace/'source.py').read_text()=='immutable SOURCE'
    repeat()
    assert storage._compact_ended_fixed_trees(part,[workspace],('ended',),(),GIB,None)==(0,0)
    assert duplicate.exists()
    assert storage._compact_ended_fixed_trees(part,[workspace],('ended','new-ended'),(),GIB,None)[0]==1
    assert not duplicate.exists()


def test_old_ended_part_reclaims_only_disposable_history_cache(tmp_path):
    from trottertracks.rpe_plan_history_cache import HistoryCache
    root=tmp_path/'runs'
    run=root/'retired'
    part=run/'independent-search/parts/package'
    session=run/'allocations/session'
    write(session/'SESSION_START.json',{'job_id':'12345','epoch':1})
    write(part/'STOP_REQUESTED.json',{'reason':'PBS_BLOCK_HANDOFF'})
    write(part/'ROUND.json',{'methods':['PR_DF','FULL_PF']})
    (part/'OWNER.lock').touch()
    queue=part/'distributed/QUEUE.sqlite3';queue.parent.mkdir()
    with sqlite3.connect(queue) as db:
        db.execute('CREATE TABLE jobs(state,request,request_sha256)')
    cache=part/'cache/prior-q3/PR_DF.sqlite3'
    with HistoryCache(cache):
        pass
    protected=cache.with_name('FULL_PF.sqlite3')
    with sqlite3.connect(protected) as db:
        db.execute('CREATE TABLE scientific_original(value)')
    assert storage._compact_ended_provider_copies(root,[root],GIB)==(0,0)
    assert cache.is_file()
    write(session/'SESSION_END.json',{'reason':'WORKER_EXIT','returncode':0,'epoch':2})
    assert storage._compact_ended_provider_copies(root,[root],GIB,excluded_paths=[cache])==(0,0)
    stats={}
    count,freed=storage._compact_ended_provider_copies(root,[root],GIB,diagnostics=stats)
    assert count==0 and freed>0 and stats['reclaimed_ended_history_bytes']==freed
    assert not cache.exists() and protected.exists() and queue.exists()


def test_ended_provider_cleanup_respects_waiting_q3_and_preparation_references(tmp_path):
    from trottertracks.rpe_q3_coordinator import digest

    run = tmp_path/'runs'/'ended'
    search = run/'independent-search'
    part = search/'parts'/'package'
    session = run/'allocations'/'session'
    write(session/'SESSION_START.json', dict(job_id='job', epoch=1))
    write(session/'SESSION_END.json', dict(reason='WORKER_EXIT', returncode=0, epoch=2))
    write(part/'STOP_REQUESTED.json', dict(reason='PBS_BLOCK_HANDOFF'))
    write(part/'ROUND.json', dict(executor=dict(distributed=dict(preparation=dict(compact_held_pf_source=True)))))
    (part/'OWNER.lock').touch()

    fixed = tmp_path/'fixed'
    fixed.mkdir()
    def git(*args):
        return subprocess.check_output(['git', '-C', str(fixed), *map(str, args)], stderr=subprocess.PIPE, text=True).strip()
    git('init', '-q')
    (fixed/'scripts').mkdir()
    copied_source = 'scripts/provider.py'
    (fixed/copied_source).write_text('fixed SOURCE\n')
    git('add', '.')
    git('-c', 'user.name=test', '-c', 'user.email=test@example.invalid', 'commit', '-qm', 'fixed')
    source = git('rev-parse', 'HEAD')
    workspaces = {}
    for name in ('unused', 'waiting-preparation', 'absolute-q3', 'relative-q3'):
        workspace = part/'pf_auto/candidates'/name/'pf_auto/pf_completion/provider_workspace'
        workspace.parent.mkdir(parents=True)
        git('clone', '-q', '--shared', fixed, workspace)
        write(workspace.parent/'PROVIDER_SOURCE.json', dict(root=str(fixed), source=source))
        write(workspace/'result.json', dict(candidate=name))
        workspaces[name] = workspace
    alias = tmp_path/'view-of-provider'
    alias.symlink_to(workspaces['absolute-q3'], target_is_directory=True)

    queue = part/'distributed/QUEUE.sqlite3'
    queue.parent.mkdir()
    preparation = dict(route=dict(kind='preparation'),
                       preparation=dict(controller_root=str(workspaces['waiting-preparation'])))
    q3 = dict(route=dict(kind='pf_b_pf6', view=str(fixed)),
              expected=dict(signal_source=dict(path=str(alias/copied_source))))
    relative_q3 = dict(route=dict(kind='prdf_d2_common_entry', view=str(fixed),
                                  contract_template=dict(path=(workspaces['relative-q3']/copied_source).relative_to(search).as_posix())))
    with sqlite3.connect(queue) as db:
        db.execute('CREATE TABLE jobs (state, request, request_sha256)')
        db.executemany('INSERT INTO jobs VALUES (?, ?, ?)',
                       [('QUEUED', json.dumps(row), digest(row)) for row in (preparation, q3, relative_q3)])
    before = queue.read_bytes()
    stats = {}
    count, freed = storage._compact_ended_provider_copies(run.parent, [run.parent], GIB, diagnostics=stats)
    assert count == 1 and freed > 0
    assert not (workspaces['unused']/copied_source).exists()
    assert (workspaces['unused']/'result.json').is_file()
    for name in ('waiting-preparation', 'absolute-q3', 'relative-q3'):
        assert (workspaces[name]/copied_source).read_text() == 'fixed SOURCE\n'
    assert queue.read_bytes() == before
    storage.restore_provider_source(workspaces['unused'])
    assert (workspaces['unused']/copied_source).read_text() == 'fixed SOURCE\n'

    for state, request, sha in (
            ('UNKNOWN', q3, digest(q3)),
            ('QUEUED', q3, 'wrong-digest'),
            ('QUEUED', dict(route=dict(kind='unknown', view=str(fixed))), None),
            ('QUEUED', dict(route=dict(kind='pf_b_pf6', view='relative')), None)):
        with sqlite3.connect(queue) as db:
            db.execute('DELETE FROM jobs')
            db.execute('INSERT INTO jobs VALUES (?, ?, ?)', (state, json.dumps(request), sha or digest(request)))
        stats = {}
        assert storage._compact_ended_provider_copies(run.parent, [run.parent], GIB, diagnostics=stats) == (0, 0)
        assert stats['ended_history_deferred']
        assert (workspaces['unused']/copied_source).is_file()


@pytest.mark.parametrize('provider', ['PF_SIGNALS', 'DF_SIGNALS'])
def test_terminal_signal_copies_share_fixed_input_docs_without_changing_unique_results(tmp_path, provider):
    import shutil
    root=tmp_path/'source';root.mkdir()
    def git(where,*args):
        return subprocess.check_output(['git','-C',str(where),'-c','user.name=fixture',
                    '-c','user.email=fixture@example.invalid',*args],text=True,stderr=subprocess.PIPE).strip()
    git(root,'init');(root/'docs/research').mkdir(parents=True)
    (root/'docs/research/fixed.json').write_bytes(b'fixed original'*2048)
    (root/'docs/research/modified.json').write_text('fixed')
    git(root,'add','.');git(root,'commit','-qm','fixed');source=git(root,'rev-parse','HEAD')
    cache=tmp_path/'cache'
    attempts=[]
    for job in ('job1','job2'):
        attempt=tmp_path/'worker'/job/'attempt';attempt.mkdir(parents=True);attempts.append(attempt)
        workspace=attempt/'workspace';git(root,'clone','--shared',str(root),str(workspace))
        (workspace/'docs/research/modified.json').write_text('unique scientific diagnostic '+job)
        write(attempt/'WORKER_STATE.json',{'state':'UNKNOWN'})
        write(attempt/'ASSIGNMENT.json',dict(job_id=job,attempt_id='attempt',request_sha256='x'*64,
              request={'preparation':{'provider':provider,'source_workspace':True,'source':{'commit':source}}}))
        write(attempt/'OUTCOME.json',dict(status='PREPARATION_FAILED',request_id=job,request_sha256='x'*64))
        write(attempt/'PROCESS_RETURN.json',dict(returncode=2))
        write(attempt/'WORKER_PROFILE.json',{'root':str(root)})
        (attempt/'WORKER_PROCESS.lock').touch()
        assert storage.share_terminal_pf_fixed_source(attempt,cache)==0
        assert not (attempt/'SHARED_FIXED_SOURCE.json').exists()
        write(attempt/'WORKER_STATE.json',{'state':'TRANSFERRED'})
    a,b=attempts
    storage.share_terminal_pf_fixed_source(a,cache)
    amount=storage.share_terminal_pf_fixed_source(b,cache)
    assert amount>0
    x,y=(p/'workspace/docs/research/fixed.json' for p in (a,b))
    assert x.samefile(y) and x.read_bytes()==(root/'docs/research/fixed.json').read_bytes()
    assert not x.samefile(root/'docs/research/fixed.json')
    assert not x.stat().st_mode&0o222
    for p,job in zip((a,b),('job1','job2')):
        assert (p/'workspace/docs/research/modified.json').read_text()=='unique scientific diagnostic '+job
        assert storage.share_terminal_pf_fixed_source(p,cache)==0


def test_initial_same_clock_scan_bridges_soft_pressure_without_renewing_sample(tmp_path):
    from run_rpe_pbs_storage_worker import GatewayStorage
    sample=tmp_path/'STORAGE_SAMPLE.json'
    policy=dict(roots=[str(tmp_path)],limit_bytes=100*GIB,
                reclaim_start_bytes=40*GIB,reclaim_target_bytes=35*GIB,
                sample_path=str(sample),parent_compute_sample=str(sample))
    identity=storage.policy_identity(policy)
    measured=dict(limit_bytes=100*GIB,used_bytes=51*GIB,accepting_new_jobs=True,
                  reason=None,filesystem_free_bytes=100*GIB,filesystem_min_free_bytes=10*GIB,
                  reclaim_start_bytes=40*GIB,reclaim_target_bytes=35*GIB,
                  reclaim_pending=True,measurement_seconds=200)
    good=dict(policy=identity,sampled_epoch=100,report=measured,independent_low_water_seconds=600)
    marker=sample.with_name('STORAGE_SAMPLE_IN_PROGRESS.json')
    active=dict(policy=identity,started_epoch=250,timeout_seconds=400,initial_sampled_epoch=100)
    write(sample,good)
    gateway=GatewayStorage(sample,max_age=30,local_clock=True,policy_fingerprint=storage.policy_identity)
    with patch.object(storage.time,'time',return_value=300), patch.object(storage,'_independent_free_sample',return_value=98*GIB):
        assert not gateway.report(policy)['accepting_new_jobs']
        write(marker,active)
        report=gateway.report(policy)
        assert report['initial_scan_reuse'] and report['used_bytes']==53*GIB
        assert report['reclaim_pending'] and report['measurement_age_seconds']==200
        assert storage.parent_compute_storage_report(policy)==report
        assert storage.json.loads(sample.read_bytes())==good
    for now,free in ((700,98*GIB),(651,98*GIB),(300,70*GIB),(300,9*GIB)):
        with patch.object(storage.time,'time',return_value=now), patch.object(storage,'_independent_free_sample',return_value=free):
            assert not gateway.report(policy)['accepting_new_jobs']
    write(marker,dict(active,initial_sampled_epoch=99))
    with patch.object(storage.time,'time',return_value=300), patch.object(storage,'_independent_free_sample',return_value=98*GIB):
        assert not gateway.report(policy)['accepting_new_jobs']
    write(marker,active)
    write(sample,dict(good,report=dict(measured,reason='STORAGE_LIMIT_REACHED',accepting_new_jobs=False)))
    with patch.object(storage.time,'time',return_value=300):
        assert not gateway.report(policy)['accepting_new_jobs']


def test_maintenance_input_command_can_be_cancelled(tmp_path):
    import subprocess, sys, threading, time
    stop=threading.Event()
    errors=[]
    marker=tmp_path/'pid'
    def maintenance():
        storage.set_storage_stop_event(stop)
        try:
            storage._maintenance_output([sys.executable,'-c',
                'import os,time,pathlib,sys; pathlib.Path(sys.argv[1]).write_text(str(os.getpid())); time.sleep(60)',str(marker)],
                input=b'object\n',stderr=subprocess.PIPE)
        except subprocess.TimeoutExpired:
            errors.append('cancelled')
    thread=threading.Thread(target=maintenance)
    thread.start()
    try:
        deadline=time.monotonic()+5
        while not marker.exists() and time.monotonic()<deadline:
            time.sleep(.01)
        assert marker.exists()
        pid=int(marker.read_text())
    finally:
        stop.set()
        thread.join(timeout=3)
    assert not thread.is_alive() and errors==['cancelled']
    assert not Path('/proc',str(pid)).exists()
