"""Storage-only fixtures: no scientific work or scheduler activity."""
import hashlib
import json
import os
from pathlib import Path
import random
import sqlite3
import subprocess

import pytest

from compact_rpe_git_objects import compact
import rpe_romutail_cold_storage as cold


def call_git(root, *args, **kwargs):
    return subprocess.check_output(['git','-C',str(root),*args], **kwargs)


def test_compact_shared_transport_stores_keep_exact_objects(tmp_path):
    repo = tmp_path/'repo'
    repo.mkdir()
    call_git(repo,'init','-q')
    call_git(repo,'remote','add','origin','git@github.com:HIROMU1015/synthetic.git')
    common = random.Random(17).randbytes(256*1024)
    original = {}
    for i in range(5):
        raw = common+bytes([i]); oid = call_git(repo,'hash-object','-w','--stdin',input=raw).decode().strip()
        original[oid] = raw
    objects = repo/'.git/objects'
    stores=[]
    for name in ('first','second'):
        base=repo/'.rpe-central/transport-flat'/name
        base.mkdir(parents=True)
        call_git(base,'init','--bare','-q','objects.git')
        (base/'TRANSPORT.json').write_text(json.dumps({'alternate_depth':1,'paths':{'old':str(base/'checkouts/sample')}}))
        store=base/'objects.git/objects'
        stores.append(store)
        for oid in original:
            link=store/oid[:2]/oid[2:]; link.parent.mkdir(exist_ok=True)
            os.link(objects/oid[:2]/oid[2:],link)
    unshared=next(iter(original))
    os.link(objects/unshared[:2]/unshared[2:],tmp_path/'external')
    report=compact(repo,tmp_path/'maintenance',min_age=0,minimum_object_bytes=1,force=True,min_free=0,workers=2)
    assert report['status']=='COMPLETE'
    assert report['reclaimed_bytes'] > 0
    assert report['batches'][0]['stores']==3
    for oid,raw in original.items():
        assert call_git(repo,'cat-file','blob',oid)==raw
        for store in stores:
            assert call_git(store.parent,'cat-file','blob',oid)==raw
            assert (store/oid[:2]/oid[2:]).exists()==(oid==unshared)
    pack=next((objects/'pack').glob('*.pack'))
    assert all((store/'pack'/pack.name).stat().st_ino==pack.stat().st_ino for store in stores)


@pytest.mark.parametrize("manifest_kind", ["current", "legacy_list", "legacy_dict"])
def test_archive_ended_cache_and_restore_on_resume(tmp_path, monkeypatch, manifest_kind):
    state=tmp_path/'central/state'; state.mkdir(parents=True)
    (state/'REGISTRY.lock').touch()
    (state/'CURRENT_TARGET.json').write_text('{"run_id":"different"}')
    run=state/'runs/test-run'; source=run/'distributed/artifacts'; source.mkdir(parents=True)
    launch={'invocation_id':'finished'}
    for name in ('LAUNCH.json','EXIT.json'):(run/name).write_text(json.dumps(launch))
    with sqlite3.connect(run/'distributed/QUEUE.sqlite3') as db:
        db.execute('create table jobs (state text)')
        db.execute("insert into jobs values ('RUNNING')")
    raw=b'fixed artifact'; sha=hashlib.sha256(raw).hexdigest(); path=source/sha[:2]/sha
    path.parent.mkdir();path.write_bytes(raw)
    target=tmp_path/'archive';target.mkdir()
    assert cold.archive_one(state,run,target,min_age=0,minimum_bytes=1) is None
    with sqlite3.connect(run/'distributed/QUEUE.sqlite3') as db:db.execute("update jobs set state='ACCEPTED'")
    result=cold.archive_one(state,run,target,min_age=0,minimum_bytes=1)
    assert result['state']=='MOVED_VERIFIED' and source.is_symlink() and path.read_bytes()==raw
    if manifest_kind != 'current':
        marker=source.resolve().parent/'MANIFEST.json'
        record=json.loads(marker.read_text()); entries=record.pop('entries')
        if manifest_kind == 'legacy_list':
            record['files_manifest']=entries
        else:
            record['files']={entry['path']:entry for entry in entries}
            record['target']=record.pop('archive'); record.pop('state');record['verified']=True
        marker.write_text(json.dumps(record))
    monkeypatch.setattr(cold,'mounted_separately',lambda *_:True)
    result=cold.restore_for_resume(run,target)
    assert result['status']=='RESTORED_FROM_COLD_STORAGE' and not source.is_symlink() and path.read_bytes()==raw
    assert cold.restore_for_resume(run,target)['status']=='LOCAL_CACHE'


def test_compaction_does_not_prune_unselected_loose_objects_in_alternate(tmp_path):
    repo=tmp_path/'repo';repo.mkdir();alt=tmp_path/'alt';alt.mkdir()
    for path in (repo,alt):call_git(path,'init','-q')
    call_git(repo,'remote','add','origin','git@github.com:HIROMU1015/synthetic.git')
    raw=b'alternate only fixture';oid=call_git(repo,'hash-object','-w','--stdin',input=raw).decode().strip()
    assert call_git(alt,'hash-object','-w','--stdin',input=raw).decode().strip()==oid
    call_git(alt,'pack-objects',str(alt/'.git/objects/pack/pack'),input=(oid+'\n').encode())
    (repo/'.git/objects/info/alternates').write_text(str(alt/'.git/objects')+'\n')
    common=random.Random(23).randbytes(256*1024)
    for i in range(5):call_git(repo,'hash-object','-w','--stdin',input=common+bytes([i]))
    result=compact(repo,tmp_path/'maintenance',min_age=0,minimum_object_bytes=1000,force=True,min_free=0,workers=2)
    assert result['reclaimed_bytes']>0
    assert (repo/'.git/objects'/oid[:2]/oid[2:]).is_file()


def test_negative_compaction_scan_is_reused_until_loose_inventory_changes(tmp_path, monkeypatch):
    import compact_rpe_git_objects as git_compact
    from unittest.mock import Mock
    repo = tmp_path/'repo'; repo.mkdir()
    call_git(repo, 'init', '-q')
    call_git(repo, 'remote', 'add', 'origin', 'git@github.com:HIROMU1015/synthetic.git')
    call_git(repo, 'hash-object', '-w', '--stdin', input=b'first')
    storage = tmp_path/'maintenance'
    inventory = Mock(wraps=git_compact.inventory)
    monkeypatch.setattr(git_compact, 'inventory', inventory)
    options = dict(min_age=0, minimum_object_bytes=10**9)
    assert compact(repo, storage, **options)['status'] == 'NO_COMPACTION_NEEDED'
    assert compact(repo, storage, **options)['inventory_reused'] is True
    assert inventory.call_count == 1
    call_git(repo, 'hash-object', '-w', '--stdin', input=b'new object')
    assert compact(repo, storage, **options)['status'] == 'NO_COMPACTION_NEEDED'
    assert inventory.call_count == 2
    report_path = storage/'GIT_COMPACTION.json'
    report = json.loads(report_path.read_text())
    report['inventory_scanned_epoch'] -= 1000
    report_path.write_text(json.dumps(report))
    compact(repo, storage, **options)
    assert inventory.call_count == 3


def test_central_maintenance_enumerates_stopped_runs_once(tmp_path, monkeypatch):
    from unittest.mock import Mock
    import run_romutail_disk_maintenance as maintenance
    state = tmp_path/'state'; state.mkdir()
    candidates = [(state/'runs/old', {'invocation_id':'fixture'})]
    stopped = Mock(return_value=iter(candidates))
    duplicates, replies = Mock(return_value={}), Mock(return_value={})
    monkeypatch.setattr(maintenance, 'stopped_runs', stopped)
    monkeypatch.setattr(maintenance, 'deduplicate_old_artifacts', duplicates)
    monkeypatch.setattr(maintenance, 'compact_readonly_pbs_replies', replies)
    monkeypatch.setattr(maintenance, 'free_bytes', lambda _:0)
    monkeypatch.setattr(maintenance, 'compact', lambda *a:None)
    monkeypatch.setattr(maintenance, 'archive_old', lambda *a:{'status':'ARTIFICIAL'})
    monkeypatch.setattr('sys.argv', ['maintenance','--repository',str(tmp_path),'--state-directory',str(state)])
    maintenance.main()
    stopped.assert_called_once_with(state)
    assert duplicates.call_args.kwargs['runs'] is replies.call_args.kwargs['runs']
    assert duplicates.call_args.kwargs['runs'] == candidates


@pytest.fixture
def loose_blobs(tmp_path):
    repo = tmp_path/'repo'
    repo.mkdir()
    call_git(repo, 'init', '-q')
    call_git(repo, 'remote', 'add', 'origin', 'git@github.com:HIROMU1015/synthetic.git')
    prefix = random.Random(41).randbytes(128 * 1024)
    values = [prefix + bytes([i]) for i in range(3)]
    return repo, {call_git(repo, 'hash-object', '-w', '--stdin', input=v).decode().strip(): v
                  for v in values}


def run_fixture_compaction(repo, tmp_path):
    return compact(repo, tmp_path/'maintenance', min_age=0, minimum_object_bytes=1,
                   force=True, min_free=0)['batches'][0]


@pytest.mark.parametrize('covered_flat_store', [True, False])
def test_recheck_existing_packs_before_install(tmp_path, loose_blobs, monkeypatch, covered_flat_store):
    import compact_rpe_git_objects as maintenance
    repo, originals = loose_blobs
    objects = repo/'.git/objects'
    flat = repo/'.rpe-central/transport-flat/test'
    flat.mkdir(parents=True)
    call_git(flat, 'init', '--bare', '-q', 'objects.git')
    (flat/'TRANSPORT.json').write_text(json.dumps({
        'alternate_depth': 1, 'paths': {'sample': str(flat/'checkouts/sample')}}))
    other = flat/'objects.git/objects'
    for oid in originals:
        (other/oid[:2]).mkdir(exist_ok=True)
        os.link(objects/oid[:2]/oid[2:], other/oid[:2]/oid[2:])

    real_check = maintenance.packed_blobs_readable

    def publish_after_inventory(repository, store, ids, work):
        if store == objects and not any((objects/'pack').glob('*.pack')):
            for oid in ids:
                key = call_git(repo, 'pack-objects', str(objects/'pack/pack'),
                               input=(oid+'\n').encode()).decode().strip()
                if covered_flat_store:
                    for ext in ('idx', 'pack'):
                        name = f'pack-{key}.{ext}'
                        os.link(objects/'pack'/name, other/'pack'/name)
        return real_check(repository, store, ids, work)

    monkeypatch.setattr(maintenance, 'packed_blobs_readable', publish_after_inventory)
    batch = run_fixture_compaction(repo, tmp_path)
    assert batch['status'] == ('ALREADY_PACKED' if covered_flat_store else 'PACKED_VERIFIED')
    assert (batch['pack'] is None) == covered_flat_store
    assert len(list((objects/'pack').glob('*.pack'))) == len(originals) + (not covered_flat_store)
    for store in (objects, other):
        for oid, value in originals.items():
            assert not (store/oid[:2]/oid[2:]).exists()
            assert call_git(store.parent, 'cat-file', 'blob', oid) == value


@pytest.mark.parametrize('failure', ['verified-originals', 'inherited-pair', 'corrupt-original', 'after-prune'])
def test_rollback_only_owned_pack_with_independent_originals(tmp_path, loose_blobs, monkeypatch, failure):
    import compact_rpe_git_objects as maintenance
    repo, originals = loose_blobs
    objects = repo/'.git/objects'
    original_run = subprocess.run
    first = next(iter(originals))
    loose = objects/first[:2]/first[2:]
    if failure == 'inherited-pair':
        original_link = maintenance.link_pack_file

        def simultaneous_install(source, destination, created):
            if source.suffix == '.pack':
                for ext in ('.idx', '.pack'):
                    os.link(source.with_suffix(ext), destination.with_suffix(ext))
            original_link(source, destination, created)

        monkeypatch.setattr(maintenance, 'link_pack_file', simultaneous_install)

    def fail_check(command, **kwargs):
        if ('--batch-check' in command and 'GIT_OBJECT_DIRECTORY' not in kwargs.get('env', {})
                and (failure != 'after-prune' or not loose.exists())):
            if failure == 'corrupt-original':
                # Keep the inode and a valid header, but write another blob body.
                import zlib
                body = b'Z' * len(originals[first])
                loose.chmod(0o600)
                loose.write_bytes(zlib.compress(b'blob ' + str(len(body)).encode() + b'\0' + body))
            raise subprocess.CalledProcessError(1, command)
        return original_run(command, **kwargs)

    monkeypatch.setattr(subprocess, 'run', fail_check)
    batch = run_fixture_compaction(repo, tmp_path)
    assert batch['status'] == 'BATCH_DEFERRED'
    for ext in ('idx', 'pack'):
        assert len(list((objects/'pack').glob('*.'+ext))) == (failure != 'verified-originals')
    if failure == 'corrupt-original':
        loose.unlink()  # Only in this fixture, read the retained pack independently.
    for oid, value in originals.items():
        assert call_git(repo, 'cat-file', 'blob', oid) == value


def test_failed_flat_store_check_removes_only_new_links_in_both_stores(tmp_path, loose_blobs, monkeypatch):
    repo, originals = loose_blobs
    primary = repo/'.git/objects'
    flat = repo/'.rpe-central/transport-flat/test'
    flat.mkdir(parents=True)
    call_git(flat, 'init', '--bare', '-q', 'objects.git')
    (flat/'TRANSPORT.json').write_text(json.dumps({
        'alternate_depth': 1, 'paths': {'test': str(flat/'checkouts/test')}}))
    other = flat/'objects.git/objects'
    for oid in originals:
        (other/oid[:2]).mkdir(exist_ok=True)
        os.link(primary/oid[:2]/oid[2:], other/oid[:2]/oid[2:])
    original_run = subprocess.run

    def fail_flat_check(command, **kwargs):
        if '--git-dir='+str(other.parent) in command and '--batch-check' in command:
            raise subprocess.CalledProcessError(1, command)
        return original_run(command, **kwargs)

    monkeypatch.setattr(subprocess, 'run', fail_flat_check)
    assert run_fixture_compaction(repo, tmp_path)['status'] == 'BATCH_DEFERRED'
    for store in (primary, other):
        assert not list((store/'pack').glob('pack-*'))
        for oid, raw in originals.items():
            assert (store/oid[:2]/oid[2:]).is_file()
            assert call_git(store.parent, 'cat-file', 'blob', oid) == raw


def test_existing_pack_removed_during_prune_restores_loose_originals(tmp_path, loose_blobs, monkeypatch):
    repo, originals = loose_blobs
    objects = repo/'.git/objects'
    for oid in originals:
        call_git(repo, 'pack-objects', str(objects/'pack/pack'), input=(oid+'\n').encode())
    unlink = Path.unlink

    def remove_first_pack_alongside_loose(path, *args, **kwargs):
        if path.parent.parent == objects and path.parent != objects/'pack':
            for pack in (objects/'pack').glob('*.pack'):
                unlink(pack.with_suffix('.idx'))
                unlink(pack)
                break
        return unlink(path, *args, **kwargs)

    monkeypatch.setattr(Path, 'unlink', remove_first_pack_alongside_loose)
    assert run_fixture_compaction(repo, tmp_path)['status'] == 'BATCH_DEFERRED'
    for oid, raw in originals.items():
        assert (objects/oid[:2]/oid[2:]).is_file()
        assert call_git(repo, 'cat-file', 'blob', oid) == raw
