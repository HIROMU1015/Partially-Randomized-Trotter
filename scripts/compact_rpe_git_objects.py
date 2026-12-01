#!/usr/bin/env python3
"""Keep the local research Git object store compact without dropping objects."""
import argparse
from collections import defaultdict
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import fcntl
import hashlib
import json
import mmap
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import tempfile
import time
import zlib

from trottertracks.rpe_q3_coordinator import atomic_json

GIB = 1024**3
MIN_FREE = 6 * GIB
BATCH_BYTES = 2 * GIB


def free_bytes(path):
    info = os.statvfs(path)
    return info.f_bavail * info.f_frsize


def git_environment():
    env = dict(os.environ, GIT_OPTIONAL_LOCKS='0', GIT_NO_LAZY_FETCH='1',
               GIT_ALLOW_PROTOCOL='', GIT_TERMINAL_PROMPT='0')
    for key in ('GIT_OBJECT_DIRECTORY', 'GIT_ALTERNATE_OBJECT_DIRECTORIES', 'GIT_DIR', 'GIT_COMMON_DIR', 'GIT_WORK_TREE'):
        env.pop(key, None)
    return env


def flat_object_stores(repository, objects):
    """Recognize only the project's declared private transport stores."""
    directory = repository/'.rpe-central/transport-flat'
    stores = []
    for manifest in directory.glob('*/TRANSPORT.json'):
        try:
            value = json.loads(manifest.read_text())
            store = manifest.parent/'objects.git/objects'
            if (value.get('alternate_depth') == 1 and value.get('paths')
                    and all(Path(path).is_relative_to(manifest.parent/'checkouts') for path in value['paths'].values())
                    and store.resolve() == store
                    and store.is_dir() and store.stat().st_dev == objects.stat().st_dev
                    and (store.parent/'config').is_file() and (store.parent/'HEAD').is_file()):
                stores.append(store)
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return sorted(stores)


def loose_shard_signature(objects):
    """Observe additions/removals without statting every immutable loose object."""
    rows = []
    for shard in sorted(objects.iterdir()):
        if not re.fullmatch('[0-9a-f]{2}', shard.name):
            continue
        try:
            info = shard.lstat()
        except FileNotFoundError:
            continue
        if stat.S_ISDIR(info.st_mode):
            rows.append([shard.name, info.st_dev, info.st_ino, info.st_mtime_ns, info.st_ctime_ns])
    return rows


def inventory(objects, *, min_age, minimum_object_bytes, rejected, flat_stores=()):
    groups = defaultdict(list)
    cutoff = time.time() - min_age
    for shard in objects.iterdir():
        if not re.fullmatch('[0-9a-f]{2}', shard.name) or not shard.is_dir() or shard.is_symlink():
            continue
        for path in shard.iterdir():
            oid = shard.name + path.name
            if not re.fullmatch('[0-9a-f]{40}', oid) or oid in rejected:
                continue
            try:
                info = path.lstat()
                if (not stat.S_ISREG(info.st_mode)
                        or info.st_size < minimum_object_bytes or info.st_mtime > cutoff):
                    continue
                stores = [objects]
                if info.st_nlink != 1:
                    for store in flat_stores:
                        try:
                            other = (store/shard.name/path.name).lstat()
                        except FileNotFoundError:
                            continue
                        if (other.st_dev, other.st_ino) == (info.st_dev, info.st_ino):
                            stores.append(store)
                    if len(stores) != info.st_nlink:
                        continue  # Unknown external links would still retain disk space.
                with path.open('rb') as stream:
                    raw = zlib.decompressobj().decompress(stream.read(65536), 100)
                header, _, body = raw.partition(b'\0')
                if not header.startswith(b'blob '):
                    continue
                kind = 'bundle' if body.startswith(b'# v') else 'pack' if body.startswith(b'PACK') else 'json' if body.startswith((b'{', b'[')) else 'other'
                groups[(kind, tuple(stores))].append((info.st_size, info.st_blocks * 512, oid, path))
            except (OSError, zlib.error):
                continue
    return groups


def batches(groups, batch_bytes):
    result = []
    for (kind, stores), rows in groups.items():
        group, total = [], 0
        for row in sorted(rows, reverse=True):
            if group and (total + row[0] > batch_bytes or len(group) >= 24):
                if len(group) >= 2:
                    result.append((kind, stores, group))
                group, total = [], 0
            group.append(row)
            total += row[0]
        if len(group) >= 2:
            result.append((kind, stores, group))
    return sorted(result, key=lambda batch: sum(row[1] for row in batch[2]), reverse=True)


def pack_inventory(objects):
    directory=Path(objects)/'pack';count=size=0
    for path in directory.glob('pack-*.pack'):
        try:
            info=path.stat();count+=1;size+=info.st_size
        except FileNotFoundError:continue # another ordinary Git reader/maintenance may move it
    return dict(pack_count=count,pack_bytes=size,multi_pack_index=(directory/'multi-pack-index').is_file())


def refresh_multi_pack_index(objects):
    """Index existing packs without repacking, pruning or changing alternates."""
    objects = Path(objects).resolve(strict=True)
    before = pack_inventory(objects)
    if before['pack_count'] < 2:
        return dict(status='NOT_NEEDED', before=before, after=before)
    command = ['git', '--git-dir='+str(objects.parent), 'multi-pack-index', '--object-dir='+str(objects)]
    subprocess.run([*command,'write'],env=git_environment(),check=True,capture_output=True)
    try:subprocess.run([*command,'verify'],env=git_environment(),check=True,capture_output=True)
    except subprocess.CalledProcessError:
        # A failed advisory index must not survive as a reader accelerator.
        (objects/'pack/multi-pack-index').unlink(missing_ok=True)
        raise
    return dict(status='VERIFIED', before=before, after=pack_inventory(objects))


def readable_blobs(repository, object_dir, ids):
    """Read and hash blobs from an isolated object directory, without alternates."""
    env = dict(git_environment(), GIT_OBJECT_DIRECTORY=str(object_dir), GIT_NO_REPLACE_OBJECTS='1')
    command = ['git', '-C', str(repository), 'cat-file']
    request = ('\n'.join(ids) + '\n').encode()
    headers = subprocess.run(command + ['--batch-check'], env=env, input=request,
                             capture_output=True, check=True).stdout.splitlines()
    if len(headers) != len(ids) or any(not line.startswith(oid.encode() + b' blob ')
                                       for oid, line in zip(ids, headers)):
        return False
    # A batch can contain GiBs of inflated blobs. Verify in bounded chunks.
    with tempfile.TemporaryFile() as queries:
        queries.write(request)
        queries.seek(0)
        with subprocess.Popen(command + ['--batch'], env=env, stdin=queries,
                              stdout=subprocess.PIPE) as reader, reader.stdout as stream:
            for oid, expected in zip(ids, headers):
                if stream.readline().rstrip(b'\n') != expected:
                    return False
                size = expected.split()[2]
                digest = hashlib.sha1(b'blob ' + size + b'\0')
                remaining = int(size)
                while remaining:
                    chunk = stream.read(min(remaining, 1024 * 1024))
                    if not chunk:
                        return False
                    digest.update(chunk)
                    remaining -= len(chunk)
                if stream.read(1) != b'\n' or digest.hexdigest() != oid:
                    return False
            return reader.wait() == 0


def packed_blobs_readable(repository, store, ids, work):
    # Exclude loose blobs, alternates and cold-storage links. Only these local
    # pack/index pairs will remain available if this store's loose copies go.
    with tempfile.TemporaryDirectory(dir=work) as name:
        view = Path(name)
        directory = view/'pack'
        directory.mkdir()
        for index in (store/'pack').glob('pack-*.idx'):
            pack = index.with_suffix('.pack')
            if index.is_symlink() or pack.is_symlink() or not pack.is_file():
                continue
            (directory/index.name).symlink_to(index)
            (directory/pack.name).symlink_to(pack)
        return readable_blobs(repository, view, ids)


def link_pack_file(source, destination, created):
    """Publish without replacing a concurrent or pre-existing pack component."""
    identity = source.stat()
    try:
        os.link(source, destination)
    except FileExistsError:
        if not stat.S_ISREG(destination.lstat().st_mode):
            raise ValueError('Expected a local regular Git pack component: ' + str(destination))
        if destination.samefile(source):
            return
        with source.open('rb') as left, destination.open('rb') as right:
            if hashlib.file_digest(left, 'sha256').digest() != hashlib.file_digest(right, 'sha256').digest():
                raise ValueError('Conflicting existing Git pack component: ' + str(destination))
    else:
        created.append((destination, identity))


def indexed_by_midx(path):
    # Git stores pack index basenames as NUL-terminated strings in PNAM.
    needle = path.with_suffix('.idx').name.encode() + b'\0'
    directory = path.parent
    indexes = [directory/'multi-pack-index', *(directory/'multi-pack-index.d').glob('*.midx')]
    for index in indexes:
        try:
            stream = index.open('rb')
        except FileNotFoundError:
            continue
        with stream, mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as data:
            if data.find(needle) >= 0:
                return True
    return False


def restore_loose_names(copies):
    for pinned, original in copies:
        if not original.exists():
            original.parent.mkdir(exist_ok=True)
            try:
                os.link(pinned, original)
            except FileExistsError:
                pass


def rollback_pack(repository, stores, inodes, created, work):
    if not created:
        return
    # A later index or keep marker can give a published pack another owner.
    for path, identity in created:
        if (not os.path.samestat(path.lstat(), identity)
                or any(path.with_suffix(ext).exists() for ext in ('.keep', '.promisor', '.mtimes', '.bitmap', '.rev'))
                or indexed_by_midx(path)):
            return
    with tempfile.TemporaryDirectory(dir=work) as name:
        originals = Path(name)
        copies = []
        for oid, inode in inodes.items():
            relative = Path(oid[:2])/oid[2:]
            pinned = originals/relative
            pinned.parent.mkdir(exist_ok=True)
            os.link(stores[0]/relative, pinned)
            info = pinned.lstat()
            if (info.st_dev, info.st_ino) != inode:
                return
            for store in stores:
                original = store/relative
                if not os.path.samestat(original.lstat(), info):
                    return
                copies.append((pinned, original))
        if not readable_blobs(repository, originals, list(inodes)):
            return
        # Remove indexes before their packs. Hold verified originals until all
        # names are restored if a concurrent Git prune saw the short-lived pack.
        try:
            for path, identity in reversed(created):
                if not os.path.samestat(path.lstat(), identity):
                    return
                path.unlink()
        finally:
            restore_loose_names(copies)


def compact(repository, state, *, min_age=600, minimum_object_bytes=10*1024**2,
            batch_bytes=BATCH_BYTES, pressure_fraction=0.20, force=False, workers=3,
            proactive_bytes=5*GIB, min_free=MIN_FREE, multi_pack_index=False):
    repository, state = Path(repository).resolve(), Path(state).resolve()
    env = git_environment()

    def git(*args, **kwargs):
        return subprocess.run(['git', '-C', str(repository), *args], env=env, check=True, **kwargs)

    remote = git('remote', 'get-url', 'origin', text=True, capture_output=True).stdout.strip()
    if not remote.startswith(('git@github.com:HIROMU1015/', 'https://github.com/HIROMU1015/')):
        return {'status': 'NOT_OWNED_RESEARCH_REPOSITORY'}
    directory = Path(git('rev-parse', '--git-common-dir', text=True, capture_output=True).stdout.strip())
    if not directory.is_absolute():
        directory = repository/directory
    objects = directory.resolve()/'objects'
    if not objects.is_dir() or objects.is_symlink():
        return {'status': 'NO_LOCAL_OBJECT_STORE'}
    state.mkdir(parents=True, exist_ok=True)
    report_path = state/'GIT_COMPACTION.json'
    rejected_path = state/'GIT_COMPACTION_NO_SAVINGS.json'
    with (state/'GIT_COMPACTION.lock').open('a+b') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return {'status': 'ALREADY_COMPACTING'}
        try:
            old = json.loads(rejected_path.read_text())
            rejected = {oid: at for oid, at in old.items() if time.time()-at < 6*3600}
        except (OSError, ValueError, AttributeError, TypeError):
            rejected = {}
        starting = free_bytes(objects)
        pressure = starting < shutil.disk_usage(objects).total * pressure_fraction
        signature = loose_shard_signature(objects)
        policy = [str(objects), min_age, minimum_object_bytes, batch_bytes, proactive_bytes, pressure]
        try:
            previous = json.loads(report_path.read_text())
        except (OSError, ValueError):
            previous = {}
        if not isinstance(previous, dict):
            previous = {}
        scanned = previous.get('inventory_scanned_epoch', 0)
        # Only reuse a negative scan. A positive inventory and all object
        # deletion checks always use current data. Periodically revisit old
        # shards as new objects age into eligibility or links change.
        if (not force and not multi_pack_index and previous.get('status') == 'NO_COMPACTION_NEEDED'
                and previous.get('inventory_policy') == policy
                and previous.get('inventory_signature') == signature
                and isinstance(scanned, (int, float)) and 0 <= time.time() - scanned < max(60, min_age)):
            return dict(previous, inventory_reused=True, available_after_bytes=starting)
        worklist = batches(inventory(objects, min_age=min_age, minimum_object_bytes=minimum_object_bytes,
                                    rejected=rejected, flat_stores=flat_object_stores(repository, objects)), batch_bytes)
        allocated = sum(row[1] for _, _, rows in worklist for row in rows)
        report = dict(status='RUNNING', available_before_bytes=starting, planned_loose_bytes=allocated,
                      planned_objects=sum(len(rows) for _, _, rows in worklist), reclaimed_bytes=0, batches=[],
                      pack_before=pack_inventory(objects))

        def save(status):
            report.update(status=status, epoch=time.time(), available_after_bytes=free_bytes(objects))
            if status!='RUNNING':report['pack_after']=pack_inventory(objects)
            atomic_json(report_path, report)

        if not worklist or (not force and not pressure and allocated < proactive_bytes):
            if signature == loose_shard_signature(objects):
                report.update(inventory_signature=signature, inventory_policy=policy,
                              inventory_scanned_epoch=time.time())
            if multi_pack_index and not report['pack_before']['multi_pack_index']:
                report['multi_pack_index'] = refresh_multi_pack_index(objects)
            save('NO_COMPACTION_NEEDED')
            return report
        save('RUNNING')

        def store_git(store, *args, **kwargs):
            if store == objects:
                return git(*args, **kwargs)
            return subprocess.run(['git', '--git-dir='+str(store.parent), *args], env=env, check=True, **kwargs)

        def check(ids, store=objects):
            lines = store_git(store,'cat-file', '--batch-check', input='\n'.join(ids)+'\n', text=True,
                        capture_output=True, timeout=120).stdout.splitlines()
            if len(lines) != len(ids) or any(len(line.split()) != 3 or line.split()[0] != oid
                    or line.split()[1] != 'blob' or not line.split()[2].isdigit() for oid, line in zip(ids, lines)):
                raise ValueError('Git object identity or availability changed')

        def index_ids(index):
            with index.open('rb') as stream:
                return {line.split()[1] for line in git('show-index', stdin=stream, capture_output=True).stdout.decode().splitlines()}

        def generate(rows, work):
            ids = [row[2] for row in rows]
            pack = work/'new.pack'
            with pack.open('wb') as output:
                subprocess.run(['nice','-n','10','git','-C',str(repository),'pack-objects','--stdout',
                                '--window=5','--depth=10','--threads=1','--window-memory=1g','--compression=1'],
                               env=env, input=('\n'.join(ids)+'\n').encode(), stdout=output,
                               stderr=subprocess.PIPE, check=True, timeout=900)
                output.flush()
                os.fsync(output.fileno())
            packed = pack.stat().st_size
            if packed >= sum(row[1] for row in rows)*.95:
                return packed, None
            index = pack.with_suffix('.idx')
            key = git('index-pack','--strict','-o',str(index),str(pack),text=True,capture_output=True,timeout=900).stdout.strip()
            git('verify-pack',str(index),capture_output=True,timeout=900)
            if index_ids(index) != set(ids):
                raise ValueError('New pack does not contain exactly the selected objects')
            return packed, key

        def install(rows, stores, work, packed, key):
            ids = [row[2] for row in rows]
            if key is None:
                rejected.update({oid: time.time() for oid in ids})
                return 0, 'NO_MATERIAL_SAVINGS'
            # Inventory can be minutes old. Do not retain a new pack if any
            # loose object was pruned or gained an external hardlink meanwhile.
            before = {};inodes={}
            for size, blocks, oid, path in rows:
                try:
                    info = path.lstat()
                    if (not stat.S_ISREG(info.st_mode) or info.st_size != size
                            or info.st_blocks*512 != blocks or info.st_nlink != len(stores)
                            or any(not path.samefile(store/path.relative_to(objects)) for store in stores)):
                        return 0, 'LOOSE_INVENTORY_CHANGED'
                    before[oid] = blocks
                    inodes[oid]=(info.st_dev,info.st_ino)
                except OSError:
                    return 0, 'LOOSE_INVENTORY_CHANGED'
            if packed >= sum(before.values())*.95:
                return 0, 'NO_MATERIAL_SAVINGS'
            for store in stores:
                (store/'pack').mkdir(exist_ok=True)
            pack_times = {store: (store/'pack').stat().st_mtime_ns for store in stores}
            existing = all(packed_blobs_readable(repository, store, ids, work) for store in stores)
            created = []
            pinned_copies = []
            new_bytes = 0
            try:
                if not existing:
                    packed_file = work/'new.pack'
                    staged_index = work/'new.idx'
                    for source in (packed_file, staged_index):
                        source.chmod(0o444)
                        with source.open('rb') as stream:
                            os.fsync(stream.fileno())
                    for store in stores:
                        directory = store/'pack'
                        index = directory/f'pack-{key}.idx'
                        for source in (packed_file, staged_index):
                            target = index.with_suffix(source.suffix)
                            # Share the main store's pair even if it existed before this call.
                            canonical = objects/'pack'/target.name if store != objects else source
                            link_pack_file(canonical, target, created)
                        if index_ids(index) != set(ids):
                            raise ValueError('Installed pack index differs from the verified pack')
                        check(ids, store)
                        fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
                        try:
                            os.fsync(fd)
                        finally:
                            os.close(fd)
                    if any(path.suffix == '.pack' and os.path.samestat(identity, packed_file.stat())
                           for path, identity in created):
                        new_bytes = packed_file.stat().st_blocks * 512

                # Only unlink the inventoried loose inodes in their original stores.
                for _, _, oid, path in rows:
                    copies = [store/path.relative_to(objects) for store in stores]
                    try:
                        if any((info := p.lstat()).st_nlink != len(stores) or
                               (info.st_dev, info.st_ino) != inodes[oid] for p in copies):
                            continue
                    except FileNotFoundError:
                        continue
                    if existing:
                        # Hold the loose bytes until the pack-only read is still
                        # valid after pruning, even if another writer repacks.
                        pinned = work/oid
                        os.link(path, pinned)
                        info = pinned.lstat()
                        if (info.st_dev, info.st_ino) != inodes[oid]:
                            continue
                        pinned_copies.extend((pinned, copy) for copy in copies)
                    for copy in copies:
                        copy.unlink(missing_ok=True)
                for store in stores:
                    if (existing and (store/'pack').stat().st_mtime_ns != pack_times[store]
                            and not packed_blobs_readable(repository, store, ids, work)):
                        raise ValueError('Previously verified local packs changed while pruning')
                    check(ids, store)
            except (OSError, ValueError, subprocess.SubprocessError):
                restore_loose_names(pinned_copies)
                try:
                    rollback_pack(repository, stores, inodes, created, work)
                except (OSError, ValueError, subprocess.SubprocessError) as error:
                    print('Pack rollback deferred:', error, flush=True)
                raise
            recovered = sum(before[oid] for _, _, oid, path in rows
                            if not any((store/path.relative_to(objects)).exists() for store in stores))
            return recovered - new_bytes, 'ALREADY_PACKED' if existing else 'PACKED_VERIFIED'

        position = 0
        (objects/'pack').mkdir(exist_ok=True)
        try:
            with tempfile.TemporaryDirectory(prefix='git-pack-', dir=objects/'pack') as tmp, ThreadPoolExecutor(max_workers=workers) as pool:
                pending = {}
                while position < len(worklist) or pending:
                    while position < len(worklist) and len(pending) < workers:
                        kind, stores, rows = worklist[position]
                        size = sum(row[0] for row in rows)
                        reserved = sum(entry[4] for entry in pending.values())
                        if free_bytes(objects) < min_free + reserved + 2*size:
                            break
                        position += 1
                        work = Path(tmp)/str(position)
                        work.mkdir()
                        pending[pool.submit(generate, rows, work)] = (kind, stores, rows, work, 2*size)
                    if not pending:
                        break
                    finished, _ = wait(pending, return_when=FIRST_COMPLETED)
                    for future in finished:
                        kind, stores, rows, work, _ = pending.pop(future)
                        try:
                            packed, key = future.result()
                            saved, status = install(rows, stores, work, packed, key)
                            if status in ('NO_MATERIAL_SAVINGS','LOOSE_INVENTORY_CHANGED'):
                                rejected.update({row[2]:time.time() for row in rows})
                            entry = dict(kind=kind, objects=len(rows), old_bytes=sum(row[1] for row in rows),
                                         packed_bytes=packed, pack=None if status == 'ALREADY_PACKED' else key,
                                         reclaimed_bytes=saved, status=status, stores=len(stores))
                            report['reclaimed_bytes'] += saved
                        except (OSError, ValueError, subprocess.SubprocessError) as error:
                            entry = dict(kind=kind, objects=len(rows), status='BATCH_DEFERRED', reason=str(error)[:350])
                        report['batches'].append(entry)
                        save('RUNNING')
                        atomic_json(rejected_path, rejected)
                        shutil.rmtree(work)
                        print(json.dumps(dict(entry, available_bytes=free_bytes(objects))), flush=True)
            if multi_pack_index and (not report['pack_before']['multi_pack_index']
                    or pack_inventory(objects)!=report['pack_before']):
                report['multi_pack_index']=refresh_multi_pack_index(objects)
            save('COMPLETE' if position == len(worklist) else 'PACK_WORKSPACE_LOW')
        except BaseException:
            save('INTERRUPTED')
            raise
        history = state/'git-compaction-history'
        history.mkdir(exist_ok=True)
        atomic_json(history/f'{int(report["epoch"])}.json', report)
        return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repository', type=Path, required=True)
    parser.add_argument('--state-directory', type=Path, required=True)
    parser.add_argument('--multi-pack-index', action='store_true', help='Opt in to indexing existing packs under the maintenance lock')
    args = parser.parse_args()
    result = compact(args.repository, args.state_directory, multi_pack_index=args.multi_pack_index)
    print(json.dumps({key: value for key, value in result.items() if key != 'batches'}), flush=True)

if __name__ == '__main__':
    main()
