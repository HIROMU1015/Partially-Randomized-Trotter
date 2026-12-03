#!/usr/bin/env python3
"""Compact unreferenced delivery-cache bundles of an ended independent PBS part.

Run on the allocated compute node. Preserve the original REQUEST/receipts,
every pending or queued hash, and the exact original bundle bytes.
"""
import argparse
from contextlib import closing
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sqlite3
import stat
import subprocess
import tempfile

from archive_rpe_preparation_inputs import archive_cache_bundles, sync_path
from trottertracks.rpe_preparation_retention import archive_bundle_ref, file_sha256

HASH = re.compile(r'(?<![0-9a-f])[0-9a-f]{64}(?![0-9a-f])')


def read(path):
    if path.is_symlink():
        raise ValueError('Unexpected symlink: '+str(path))
    return json.loads(path.read_bytes())


def require_ended(part):
    if (part.resolve() != part or part.parent.name != 'parts'
            or part.parent.parent.name != 'independent-search'
            or read(part/'STOP_REQUESTED.json').get('reason') != 'PBS_BLOCK_HANDOFF'):
        raise ValueError('Expected a normally handed-off independent PBS part')
    sessions = list((part.parents[2]/'allocations').iterdir())
    if not sessions:
        raise ValueError('No allocation inventory')
    for session in sessions:
        if not session.is_dir() or session.resolve() != session:
            raise ValueError('Unexpected allocation directory')
        end = read(session/'SESSION_END.json')
        if end.get('reason') == 'DETACHED_BEFORE_START' and not (session/'SESSION_START.json').exists():
            continue
        start = read(session/'SESSION_START.json')
        if (end.get('reason') != 'WORKER_EXIT' or end.get('returncode') != 0
                or not start.get('job_id') or start['epoch'] > end['epoch']):
            raise ValueError('Allocation not confirmed ended: '+str(session))


def referenced_hashes(part, *, immutable=False):
    db = part/'distributed/QUEUE.sqlite3'
    if db.resolve() != db or not db.is_file():
        raise ValueError('Missing original queue: '+str(db))
    if immutable:
        for suffix in ('-wal', '-journal'):
            journal = db.with_name(db.name+suffix)
            if journal.is_symlink() or journal.exists() and journal.stat().st_size:
                raise ValueError('Uncheckpointed queue: '+str(db))
    refs = set()
    with closing(sqlite3.connect(db.as_uri()+'?mode=ro'+('&immutable=1' if immutable else ''),
                                 uri=True, timeout=5)) as connection:
        for table in ('jobs','preparation_readiness'):
            if table == 'preparation_readiness' and not connection.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)).fetchone():
                continue
            # Include outcomes, requests, details and readiness, even for
            # terminal rows. Only unreferenced disposable cache index entries qualify.
            for row in connection.execute('SELECT * FROM '+table):
                for value in row:
                    if isinstance(value, str):
                        refs.update(HASH.findall(value))
    pending = part/'distributed/PREPARATION_PENDING.json'
    if pending.is_file():
        refs.update(HASH.findall(json.dumps(read(pending))))
    return refs


def protected_delivery_hashes(part):
    """Retain unresolved ownership and output artifacts, not disposable delivery encoding."""
    db = part/'distributed/QUEUE.sqlite3'
    refs = set()
    with closing(sqlite3.connect(db.as_uri()+'?mode=ro&immutable=1',uri=True,timeout=5)) as connection:
        for job_id, method, state, request in connection.execute('SELECT job_id,method,state,request FROM jobs'):
            if state not in ('ACCEPTED','CANCELLED','QUEUED'):
                refs.update(HASH.findall(request))
            if state == 'ACCEPTED' and method.startswith('PREPARATION:'):
                outcome = part/'jobs'/method/job_id/'OUTCOME.json'
                try:
                    data = read(outcome)
                    refs.update(data.get('artifacts', {}).values())
                except (OSError, ValueError, KeyError, TypeError):
                    refs.update(HASH.findall(request))  # Uncertain receipt; leave its inputs.
    return refs


def worker_duplicate(part, path, info):
    if info.st_nlink != 2:
        return None
    duplicate = part.parent/'artifacts'/path.parent.name/path.name
    if duplicate.resolve() == duplicate and duplicate.is_file() and path.samefile(duplicate):
        return duplicate
    return None


def candidates(part, preserve_referenced=False):
    cache = part/'distributed/artifacts'
    index = part/'preparation/BUNDLE_CACHE.jsonl'
    if index.resolve() != index or cache.resolve() != cache:
        raise ValueError('Unexpected delivery cache path')
    hashes = set()
    with index.open() as stream:
        for line in stream:
            if not line.strip():
                continue
            try:
                sha = json.loads(line)['sha256']
                if HASH.fullmatch(sha):
                    hashes.add(sha)
            except (ValueError, KeyError, TypeError):
                continue  # The existing cache index tolerates truncated records.
    refs = referenced_hashes(part, immutable=True)  # Checkpoint and ownership validation.
    if preserve_referenced:
        refs = protected_delivery_hashes(part)
    for database in sorted(part.parents[3].glob('*/independent-search/parts/*/distributed/QUEUE.sqlite3')):
        other = database.parent.parent
        if other != part:
            refs.update(referenced_hashes(other))
    results = []
    for sha in sorted(hashes-refs):
        path = cache/sha[:2]/sha
        try:
            info = path.lstat()
        except FileNotFoundError:
            continue
        removable_links = info.st_nlink == 1 or (preserve_referenced and worker_duplicate(part,path,info))
        if (stat.S_ISREG(info.st_mode) and removable_links and path.resolve() == path
                and info.st_size >= 1024**2):
            try:
                heads = subprocess.check_output(['git','bundle','list-heads',str(path)],
                                                text=True, stderr=subprocess.PIPE).splitlines()
                if len(heads) != 1 or not archive_bundle_ref(heads[0].split()[1]):
                    continue
            except (subprocess.CalledProcessError, IndexError):
                continue
            results.append((sha, info))
    return results


def compact(part, *, max_bundles=24, apply=False, preserve_referenced=False):
    part = Path(part).absolute()
    require_ended(part)
    owner = part/'OWNER.lock'
    if owner.is_symlink() or not owner.is_file():
        raise ValueError('Missing original ownership lock')
    with owner.open('r+b') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        require_ended(part)
        selected = candidates(part,preserve_referenced)[:max_bundles]
        if not selected:
            return dict(status='NO_UNREFERENCED_BUNDLES')
        expected = sum(info.st_blocks*512 for _,info in selected)
        shas = [sha for sha,_ in selected]
        if not apply:
            return dict(status='CANDIDATES_ONLY', bundles=len(shas), allocated_bytes=expected, hashes=shas)
        if len(shas) < 2:
            return dict(status='NO_COMPACTION_BATCH', bundles=len(shas))
        # Only the compact archive enters the shared quota. Build and verify
        # on the node's temporary disk, not inside an already full RUN.
        cache = part/'distributed/artifacts'
        with tempfile.TemporaryDirectory(prefix='rpe-ended-delivery-') as tmp:
            stage = Path(tmp)/'archive'
            if shutil.disk_usage(tmp).free < 2*expected:
                return dict(status='INSUFFICIENT_TEMPORARY_SPACE', allocated_bytes=expected)
            archive_cache_bundles(cache, shas, stage)
            amount = stage.stat().st_blocks*512 + sum(p.stat().st_blocks*512 for p in stage.iterdir())
            if amount >= expected:
                return dict(status='NO_SAVINGS', bundles=len(shas), input_bytes=expected, archive_bytes=amount)
            # Preserve the original cache identity in the archive's own
            # receipt. An old frozen release can rebuild its cache normally;
            # exact byte restoration also works without any Git checkout.
            catalog = part.parents[3]/'archives/delivery-cache'
            catalog.mkdir(parents=True, exist_ok=True)
            name = part.parents[2].name+'-'+hashlib.sha256(''.join(shas).encode()).hexdigest()[:16]
            final = catalog/name
            if final.exists():
                raise ValueError('Existing archive must be reconciled before deletion: '+str(final))
            with tempfile.TemporaryDirectory(prefix='.publish-',dir=catalog) as staging:
                built = Path(staging)/name
                shutil.copytree(stage,built)
                for path in built.iterdir():
                    sync_path(path)
                sync_path(built)
                # archive_cache_bundles already reconstructed every exact
                # SHA on the local disk. An exact copy of each shared pack
                # component and recipe proves the same result without
                # repeatedly reading the shared pack through NFS.
                for path in stage.iterdir():
                    if file_sha256(path) != file_sha256(built/path.name):
                        raise ValueError('Published delivery archive differs: '+path.name)
                require_ended(part)
                now = dict(candidates(part,preserve_referenced))
                for sha, original in selected:
                    path = cache/sha[:2]/sha
                    info = now.get(sha)
                    if (info is None or (info.st_dev,info.st_ino,info.st_size,info.st_mtime_ns,info.st_ctime_ns)
                            != (original.st_dev,original.st_ino,original.st_size,original.st_mtime_ns,original.st_ctime_ns)
                            or file_sha256(path) != sha):
                        raise ValueError('Delivery cache changed: '+sha)
                built.rename(final)
                sync_path(catalog)
                removed = 0
                for sha, original in selected:
                    path = cache/sha[:2]/sha
                    info=path.lstat()
                    if info.st_ino != original.st_ino or info.st_dev != original.st_dev:
                        continue
                    if preserve_referenced and (duplicate := worker_duplicate(part,path,info)):
                        duplicate.unlink()
                        sync_path(duplicate.parent)
                        info = path.lstat()
                    if info.st_nlink != 1:
                        continue
                    path.unlink()
                    sync_path(path.parent)
                    removed += info.st_blocks*512
            actual = final.stat().st_blocks*512 + sum(p.stat().st_blocks*512 for p in final.iterdir())
            return dict(status='ARCHIVED', bundles=len(shas), removed_bytes=removed, archive_bytes=actual,
                        net_bytes=removed-actual, archive=str(final))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--part', type=Path, required=True)
    parser.add_argument('--max-bundles', type=int, default=24)
    parser.add_argument('--apply', action='store_true')
    parser.add_argument('--preserve-referenced', action='store_true',
                        help='Cold-archive ended request delivery bytes (requires the new lazy cache reader). Never removes UNKNOWN or raw output data.')
    args = parser.parse_args()
    if args.max_bundles < 2:
        parser.error('Use a batch of at least two bundles')
    print(json.dumps(compact(args.part,max_bundles=args.max_bundles,apply=args.apply,
                             preserve_referenced=args.preserve_referenced)))


if __name__ == '__main__':
    main()
