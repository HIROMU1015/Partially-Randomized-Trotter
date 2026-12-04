"""Additive recovery of the derived preparation Git object cache."""
from functools import lru_cache
from contextlib import nullcontext
import fcntl
import hashlib
import os
from pathlib import Path
import re
import stat
import subprocess
import tempfile
import threading


def git(repo, *args, env=None):
    return subprocess.check_output(['git', '-C', str(repo), *map(str, args)],
                                   env=env, stderr=subprocess.PIPE, text=True)


def flattened_object_directories(directories):
    """Return direct object-store references, deepest first, without copying Git objects."""
    seen, visiting, ordered = set(), set(), []
    def visit(directory):
        directory = Path(directory).resolve()
        # An old alternate may have been detached. Keep Git's normal
        # tolerance for missing optional stores; exact input checks still hold.
        if not directory.is_dir():
            return
        if directory in seen:
            return
        if directory in visiting:
            return
        visiting.add(directory)
        alternate = directory/'info/alternates'
        if alternate.is_file():
            for line in alternate.read_text().splitlines():
                if line:
                    path = Path(line)
                    visit(path if path.is_absolute() else directory/path)
        visiting.remove(directory)
        seen.add(directory)
        ordered.append(str(directory))
    for directory in directories:
        visit(directory)
    return ordered


def flatten_new_clone_alternates(repo):
    """Only called immediately after creating a private clone."""
    objects = Path(git(repo,'rev-parse','--path-format=absolute','--git-path','objects').strip())
    alternate = objects/'info/alternates'
    if not alternate.is_file():
        return
    source = [objects/line for line in alternate.read_text().splitlines() if line]
    entries = flattened_object_directories(source)
    # Do not rewrite an inherited object database, only this new clone.
    alternate.write_text(''.join(path+'\n' for path in entries))


@lru_cache(maxsize=16)
def _fixed_tree_objects(source, commit):
    env = {name: value for name, value in os.environ.items()
           if name not in ('GIT_DIR', 'GIT_COMMON_DIR', 'GIT_OBJECT_DIRECTORY',
                           'GIT_ALTERNATE_OBJECT_DIRECTORIES', 'GIT_WORK_TREE', 'GIT_INDEX_FILE')}
    env.update(GIT_NO_LAZY_FETCH='1', GIT_NO_REPLACE_OBJECTS='1')
    root = git(source, 'rev-parse', '--verify', commit+'^{tree}', env=env).strip()
    listing = git(source, 'ls-tree', '-rtdz', commit, env=env)
    trees = {row.split('\t', 1)[0].split()[-1] for row in listing.split('\0') if row}
    trees.add(root)
    objects = Path(git(source, 'rev-parse', '--path-format=absolute', '--git-path', 'objects',
                       env=env).strip()).resolve()
    return objects, frozenset(trees)


def remove_repeated_provider_trees(workspace, source, commit, *, stop_requested=lambda: False):
    """Remove loose fixed-SOURCE trees already reachable through the private clone's alternate."""
    workspace, source = Path(workspace), Path(source)
    objects = workspace/'.git/objects'
    alternate = objects/'info/alternates'
    if (not re.fullmatch(r'[0-9a-f]{40}', commit) or not objects.is_dir()
            or objects.resolve() != objects or not alternate.is_file() or alternate.is_symlink()):
        return 0, 0
    source_objects, trees = _fixed_tree_objects(str(source.resolve()), commit)
    entries = {str((objects/line).resolve()) for line in alternate.read_text().splitlines() if line}
    if str(source_objects) not in entries or not source_objects.is_dir() or source_objects == objects:
        return 0, 0
    if str(objects) in flattened_object_directories([source_objects]):
        return 0, 0  # The fixed SOURCE must not depend on this private checkout.
    removed = reclaimed = 0
    with os.scandir(objects) as shards:
        for shard in shards:
            if stop_requested():
                break
            if not re.fullmatch(r'[0-9a-f]{2}', shard.name) or not shard.is_dir(follow_symlinks=False):
                continue
            with os.scandir(shard) as entries:
                for entry in entries:
                    if shard.name+entry.name not in trees:
                        continue
                    try:
                        info = entry.stat(follow_symlinks=False)
                        if not stat.S_ISREG(info.st_mode) or info.st_mode & 0o222:
                            continue
                        os.unlink(entry.path)
                    except FileNotFoundError:
                        continue
                    removed += 1
                    if info.st_nlink == 1:
                        reclaimed += info.st_blocks*512
    return removed, reclaimed


def bundle_heads(path, repo):
    heads = [line.split(maxsplit=1) for line in
             git(repo, 'bundle', 'list-heads', path).splitlines()]
    if not heads or any(len(item) != 2 for item in heads):
        raise ValueError('Invalid metadata bundle heads')
    return heads


def unbundle_objects(repo, path, *, source=None):
    """Import into the receiver's object store without traversing its other refs."""
    repo=Path(repo)
    objects = git(repo, 'rev-parse', '--path-format=absolute', '--git-path', 'objects').strip()
    env = dict(os.environ, GIT_OBJECT_DIRECTORY=objects)
    if source is not None:
        source_objects = git(source, 'rev-parse', '--path-format=absolute', '--git-path', 'objects').strip()
        inherited = env.get('GIT_ALTERNATE_OBJECT_DIRECTORIES')
        env['GIT_ALTERNATE_OBJECT_DIRECTORIES'] = source_objects + (os.pathsep + inherited if inherited else '')
    import_lock=(repo/'.git/rpe-controller-import.lock'
                 if repo.name=='independent-search' and (repo/'.git/objects').is_dir() else None)
    if import_lock is not None and import_lock.is_symlink():raise ValueError('Unexpected controller import lock alias')
    with (import_lock.open('a+b') if import_lock is not None else nullcontext()) as owner:
        if owner is not None:fcntl.flock(owner,fcntl.LOCK_SH)
        with tempfile.TemporaryDirectory(prefix='rpe-bundle-verify-') as scratch:
            subprocess.run(['git', 'init', '--bare', '-q', scratch], check=True)
            git(scratch, 'bundle', 'verify', Path(path).resolve(), env=env)
            git(scratch, 'bundle', 'unbundle', Path(path).resolve(), env=env)


def compact_controller_import_packs(repo, *, minimum=32):
    """Incremental exact pack consolidation of a private controller store.

    Reuse the ended-controller pack union implementation in a bounded batch.
    A live repack with --local can silently drop objects also present in an
    alternate; without --local it can copy the entire inherited SOURCE.
    Neither is acceptable. The shadow contains only selected private packs.
    """
    repo = Path(repo)
    directory = repo/'.git/objects/pack'
    if (repo.name != 'independent-search' or repo.resolve() != repo
            or directory.resolve() != directory or not directory.is_dir()):
        return False
    try:
        packs = [p for p in directory.glob('*.pack') if not p.with_suffix('.keep').exists()]
        if len(packs) < minimum:
            return False
        if any(p.is_symlink() or not p.with_suffix('.idx').is_file() for p in packs):
            return False
        from . import rpe_worker_storage as storage
        candidates=(os.environ.get('PBS_JOBFS'),os.environ.get('TMPDIR'),tempfile.gettempdir())
        local_root=next((Path(p).resolve() for p in candidates if p and Path(p).is_dir()
                         and storage._local_storage_roots([p]) and not Path(p).resolve().is_relative_to(repo)),None)
        if local_root is None:return False
        # H8 can have two controllers using the same private object store.
        # Their native additive imports may continue, but two repacks must
        # not retire each other's pack generation.
        lock=repo/'.git/rpe-controller-repack.lock'
        if lock.is_symlink():return False
        with lock.open('a+b') as owner:
            fcntl.flock(owner,fcntl.LOCK_EX|fcntl.LOCK_NB)
            before=len(list(directory.glob('*.pack')))
            # The existing maintenance runner kills the whole owned process
            # group on timeout; enable it even on the controller import lane.
            old_stop=getattr(storage._storage_thread,'stop',None)
            if old_stop is None:storage._storage_thread.stop=threading.Event()
            try:
                saved=storage._compact_unkept_controller_packs(directory,repo/'.git',local_root,
                    before_publish=lambda:not storage.storage_stopping(),minimum=minimum,
                    max_packs=64,max_bytes=256*1024**2,publish_lock=repo/'.git/rpe-controller-import.lock')
                return saved>0 or len(list(directory.glob('*.pack')))<before
            finally:
                if old_stop is None:del storage._storage_thread.stop
    except (OSError, ValueError, subprocess.SubprocessError):
        return False


def metadata_ref_rows(repo):
    rows = git(repo, 'for-each-ref', '--format=%(refname) %(objectname)',
               'refs/rpe-metadata/').splitlines()
    return [row.split() for row in rows]


def missing_refs(repo):
    rows = metadata_ref_rows(repo)
    if not rows:
        return []
    result = subprocess.check_output(['git', '-C', str(repo), 'cat-file', '--batch-check'],
        input=''.join(oid+'\n' for _, oid in rows), text=True).splitlines()
    if len(result) != len(rows):
        raise ValueError('Incomplete Git object inventory')
    return [(ref, oid) for (ref, oid), line in zip(rows, result)
            if line.endswith(' missing')]


def restore_bundle(repo, path, sha, *, required_ref=None, expected=None):
    """Caller holds IMPORT.lock. Never remove refs or change scientific SOURCE."""
    repo, path = Path(repo).resolve(), Path(path).resolve()
    with path.open('rb') as stream:
        checksum = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            checksum.update(chunk)
    if checksum.hexdigest() != sha:
        raise ValueError('Metadata bundle content hash mismatch')
    heads = bundle_heads(path, repo)
    if required_ref is not None and required_ref not in [ref for _, ref in heads]:
        raise ValueError('Metadata bundle lacks its declared ref')
    desired = {'refs/rpe-metadata/'+sha+'/'+str(i): oid
               for i, (oid, _) in enumerate(heads)}
    existing = dict(metadata_ref_rows(repo))
    if expected is not None and any(desired.get(ref) != oid for ref, oid in expected):
        raise ValueError('Metadata recovery does not match the recorded refs')
    if any(ref in existing and existing[ref] != oid for ref, oid in desired.items()):
        raise ValueError('Existing metadata ref conflicts with its bundle')
    unbundle_objects(repo, path)
    for ref, oid in desired.items():
        git(repo, 'cat-file', '-t', oid)
        if ref not in existing:
            git(repo, 'update-ref', ref, oid)
    return len(desired)


def missing_bundles(repo):
    """Only return refs with an exact content-addressed bundle owner."""
    out = {}
    for ref, oid in missing_refs(repo):
        match = re.fullmatch(r'refs/rpe-metadata/([0-9a-f]{64})/[0-9]+', ref)
        if match:
            out.setdefault(match.group(1), []).append((ref, oid))
    return out
