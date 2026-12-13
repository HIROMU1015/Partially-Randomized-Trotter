"""Lossless PBS delivery-cache reclamation; never removes unresolved inputs."""
from bisect import bisect_right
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
import time
from contextlib import ExitStack, nullcontext
from functools import lru_cache

from .rpe_pbs_ledger import LedgerUnavailable, ledger_path

from .rpe_delivery_archive import archive_cache_bundles, sync_path
from .rpe_preparation_retention import archive_bundle_ref, file_sha256

HASH = re.compile(r'(?<![0-9a-f])[0-9a-f]{64}(?![0-9a-f])')
# Avoid rebuilding the same incompressible active batch every maintenance pass.
_NO_SAVINGS_UNTIL = {}
_SHARED_REPAIR_AFTER = {}
_SHARED_REPAIR_CURSOR = {}


def read(path):
    if path.is_symlink():
        raise ValueError('Unexpected symlink: '+str(path))
    return json.loads(path.read_bytes())


def require_ended(part):
    """Refuse a part unless its RUN has ended, normally or as a held-over interrupted RUN.

    A normal end needs the part's PBS_BLOCK_HANDOFF STOP and a successful exit
    of every allocation session. Otherwise the part qualifies only through a
    current RUN_END record of an INTERRUPTED RUN whose hold has passed (see
    rpe_run_lifecycle); such parts still keep every unsettled item.
    """
    try:
        _require_normally_ended(part)
    except (OSError, ValueError, KeyError, TypeError):
        from .rpe_run_lifecycle import closed_interrupted_part
        if not closed_interrupted_part(part):
            raise


def _require_normally_ended(part):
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


def _reference_generation(part):
    queue = ledger_path(part, write=False)
    paths = [queue, *(queue.with_name(queue.name + suffix) for suffix in ('-wal', '-journal')),
             part/'distributed/PREPARATION_PENDING.json']
    rows = []
    for path in paths:
        try:
            info = path.lstat()
        except FileNotFoundError:
            rows.append(None)
            continue
        if not stat.S_ISREG(info.st_mode):
            raise ValueError('Unexpected reference inventory path: '+str(path))
        rows.append((info.st_dev,info.st_ino,info.st_size,info.st_mtime_ns,info.st_ctime_ns))
    return tuple(rows)


def _check_inventory_stop():
    from .rpe_worker_storage import storage_stopping
    if storage_stopping():
        # Never return or memoize a partial set of protected hashes.
        raise InterruptedError('Delivery inventory interrupted')


@lru_cache(maxsize=64)
def _cached_references(part, generation):
    refs = referenced_hashes(part)
    if _reference_generation(part) != generation:
        raise ValueError('Reference inventory changed during read')
    return frozenset(refs)


def referenced_hashes(part, *, immutable=False):
    db = ledger_path(part, write=False, require_ended=immutable)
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
            for i, row in enumerate(connection.execute('SELECT * FROM '+table)):
                if i % 128 == 0:
                    _check_inventory_stop()
                for value in row:
                    if isinstance(value, str):
                        refs.update(HASH.findall(value))
    pending = part/'distributed/PREPARATION_PENDING.json'
    if pending.is_file():
        refs.update(HASH.findall(json.dumps(read(pending))))
    return refs


def protected_delivery_hashes(part, *, immutable=False, terminal=None):
    """Retain unresolved ownership and output artifacts, not disposable delivery encoding."""
    db = ledger_path(part, write=False, require_ended=immutable)
    refs = set()
    with closing(sqlite3.connect(db.as_uri()+'?mode=ro'+('&immutable=1' if immutable else ''),uri=True,timeout=5)) as connection:
        connection.row_factory=sqlite3.Row
        has_adopted=any(row[1]=='adopted_epoch' for row in connection.execute('PRAGMA table_info(jobs)'))
        for i, row in enumerate(connection.execute('SELECT * FROM jobs')):
            if i % 128 == 0:
                _check_inventory_stop()
            job_id,method,state,request=(row[k] for k in ('job_id','method','state','request'))
            adopted_epoch=row['adopted_epoch'] if has_adopted else None
            if state not in ('ACCEPTED','CANCELLED') or state=='ACCEPTED' and adopted_epoch is None:
                refs.update(HASH.findall(request))
            elif terminal is not None:
                terminal.update(HASH.findall(request))
            # A terminal request is disposable input encoding, not a license
            # to drop a hash also referenced by owner detail, receipt or
            # other durable job fields. Preserve every non-request locator.
            for field in row.keys():
                if field!='request' and isinstance(row[field],str):refs.update(HASH.findall(row[field]))
            if state == 'ACCEPTED' and method.startswith('PREPARATION:'):
                outcome = part/'jobs'/method/job_id/'OUTCOME.json'
                try:
                    data = read(outcome)
                    refs.update(data.get('artifacts', {}).values())
                except (OSError, ValueError, KeyError, TypeError):
                    refs.update(HASH.findall(request))  # Uncertain receipt; leave its inputs.
        if connection.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='preparation_readiness'").fetchone():
            unadopted='j.adopted_epoch IS NULL' if has_adopted else '1'
            rows = connection.execute(
                    "SELECT r.record FROM preparation_readiness r JOIN jobs j ON j.job_id=r.job_id "
                    "WHERE j.state NOT IN ('ACCEPTED','CANCELLED') OR (j.state='ACCEPTED' AND "+unadopted+")")
            for i, (raw,) in enumerate(rows):
                if i % 128 == 0:
                    _check_inventory_stop()
                if isinstance(raw,str):
                    refs.update(HASH.findall(raw))
    pending = part/'distributed/PREPARATION_PENDING.json'
    if pending.is_file():
        refs.update(HASH.findall(json.dumps(read(pending))))
    return refs


def worker_duplicate(part, path, info):
    if info.st_nlink != 2:
        return None
    for root in (part.parent/'artifacts', part.parents[3]/'cache/artifacts'):
        duplicate = root/path.parent.name/path.name
        if duplicate.resolve() == duplicate and duplicate.is_file() and path.samefile(duplicate):
            return duplicate
    return None


def _index_version(index):
    info=index.lstat()
    if not stat.S_ISREG(info.st_mode):raise ValueError('Unexpected delivery index')
    return info.st_dev,info.st_ino,info.st_size,info.st_mtime_ns,info.st_ctime_ns


@lru_cache(maxsize=64)
def _delivery_index_hashes(index, version):
    hashes = set()
    with index.open() as stream:
        for i, line in enumerate(stream):
            if i % 128 == 0:
                _check_inventory_stop()
            if not line.strip():
                continue
            try:
                sha = json.loads(line)['sha256']
                if HASH.fullmatch(sha):
                    hashes.add(sha)
            except (ValueError, KeyError, TypeError):
                continue  # The existing cache index tolerates truncated records.
    if _index_version(index)!=version:raise ValueError('Delivery index changed during read')
    return frozenset(hashes)


def delivery_hashes(part):
    cache = part/'distributed/artifacts'
    index = part/'preparation/BUNDLE_CACHE.jsonl'
    if index.resolve() != index or cache.resolve() != cache:
        raise ValueError('Unexpected delivery cache path')
    return set(_delivery_index_hashes(index,_index_version(index)))


def _large_delivery_file(path):
    try:
        info = path.lstat()
    except FileNotFoundError:
        return None
    return info if stat.S_ISREG(info.st_mode) and info.st_size >= 1024**2 else None


def candidates(part, preserve_referenced=False, *, active=False, max_bundles=None, selected_hashes=None, shared_cache=False,
               completion_only=False):
    from .rpe_worker_storage import storage_stopping, _maintenance_output, filesystem_clock

    cache = part.parents[3]/'cache/artifacts' if shared_cache else part/'distributed/artifacts'
    if cache.resolve() != cache:
        raise ValueError('Unexpected delivery cache path')
    hashes = delivery_hashes(part)
    if selected_hashes is not None:
        hashes.intersection_update(selected_hashes)
    # An index of small bundles or archived paths has nothing to retire.
    # Only open the queues after finding a file that meets the size floor.
    for sha in hashes:
        if storage_stopping():
            return []
        try:
            if _large_delivery_file(cache/sha[:2]/sha) is not None:
                break
        except OSError:
            # A transient inspection failure still needs the usual checks.
            break
    else:
        return []
    terminal = set()
    if active:
        refs = protected_delivery_hashes(part,terminal=terminal)
    else:
        refs = referenced_hashes(part, immutable=True)  # Checkpoint and ownership validation.
        if preserve_referenced:
            refs = protected_delivery_hashes(part, immutable=True)
    if completion_only:hashes.intersection_update(terminal)
    if not hashes-refs:return []
    other_terminal=set()
    for other in sorted(part.parents[3].glob('*/independent-search/parts/*')):
        _check_inventory_stop()
        if other != part:
            try:
                if not ledger_path(other, write=False).is_file():
                    continue
                all_refs=_cached_references(other,_reference_generation(other))
            except LedgerUnavailable:
                return []  # A peer's stale checkpoint cannot authorize removal.
            if not ((hashes-refs)&all_refs):continue
            # Other active or unproved RUNs retain every reference. Normal
            # completed RUNs need not pin a separate private delivery file
            # forever: its original locator remains losslessly archived.
            # Shared worker roots, and duplicates that would delete a shared
            # link, still retain those terminal references.
            if preserve_referenced and not shared_cache:
                try:
                    require_ended(other)
                    terminal_inputs=set()
                    protected=protected_delivery_hashes(other,immutable=True,terminal=terminal_inputs)
                    releasable=(all_refs&terminal_inputs)-protected
                    refs.update(all_refs-releasable);refs.update(protected)
                    other_terminal.update(releasable)
                except (OSError,ValueError,KeyError,TypeError,sqlite3.Error):refs.update(all_refs)
            else:refs.update(all_refs)
            if not hashes-refs:return []
    results = []
    now = time.monotonic()
    if active:
        for key, expires in list(_NO_SAVINGS_UNTIL.items()):
            if expires <= now:
                _NO_SAVINGS_UNTIL.pop(key,None)
    # One witness per candidate pass, rather than one write per bundle.
    # A node's wall clock may be many minutes ahead of this shared FS.
    clock = filesystem_clock(cache) if (active or shared_cache) and hashes-refs else None
    for sha in sorted(hashes-refs,key=lambda sha:(sha not in terminal,sha)):
        if storage_stopping():
            break
        if active and (str(cache),sha) in _NO_SAVINGS_UNTIL:
            continue
        path = cache/sha[:2]/sha
        info = _large_delivery_file(path)
        if info is None:
            continue
        if (active or shared_cache) and (clock is None or clock[0]!=info.st_dev
                or clock[1]-max(info.st_mtime_ns,info.st_ctime_ns) < (300 if sha in terminal else 3600)*10**9):
            continue  # Unreferenced generation can precede a durable queue row.
        removable_links = info.st_nlink == 1 or (not shared_cache and preserve_referenced and sha not in other_terminal
                                                and worker_duplicate(part,path,info))
        if removable_links and path.resolve() == path:
            try:
                heads = _maintenance_output(['git','bundle','list-heads',str(path)],
                                                timeout=30, text=True, stderr=subprocess.PIPE).splitlines()
                if len(heads) != 1 or not archive_bundle_ref(heads[0].split()[1]):
                    continue
                if active and '/base-' in heads[0].split()[1]:
                    continue  # Shared base generations are likely to be used again.
            except (subprocess.CalledProcessError, IndexError):
                continue
            results.append((sha, info))
            if max_bundles is not None and len(results) >= max_bundles:
                break
    return results


def _reconcile_shared_delivery(part, *, active, max_bundles):
    """Retire legacy duplicate encodings, never a worker-only unique artifact.

    Cheap historical repair: match the original delivery index first. For a
    live source preserve both locators by sharing a verified inode. For an
    already archived source, apply the ordinary reference and age checks and
    verify exact reconstruction before retiring the remaining private copy.
    """
    from .rpe_preparation_artifacts import ArtifactCache
    from .rpe_preparation_retention import restore_cache_bundle
    from .rpe_worker_storage import share_cached_copy, storage_stopping
    central = part/'distributed/artifacts'
    shared = part.parents[3]/'cache/artifacts'
    if not shared.is_dir() or shared.resolve() != shared or central.resolve() != central:
        return 0
    reader = ArtifactCache(central)
    catalogs = {}
    archived = {}
    saved = 0
    examined = 0
    try:
        indexed = delivery_hashes(part)
    except FileNotFoundError:
        if active:
            raise
        indexed = set()  # no archive/deletion authorisation, only exact CAS sharing
    # Ended packages may contain CAS objects copied before delivery-index
    # creation (or retained for other preparation/Q3 inputs). Share their
    # exact live duplicates too, but never archive/delete unindexed objects.
    hashes = sorted(indexed if active else indexed | set(reader.hashes(check_stop=_check_inventory_stop)))
    offset = bisect_right(hashes,_SHARED_REPAIR_CURSOR.get(part,''))
    last = None
    complete = True
    for sha in hashes[offset:]:
        if storage_stopping() or examined >= max_bundles:
            complete = False
            break
        duplicate = shared/sha[:2]/sha
        original = central/sha[:2]/sha
        try:
            info = duplicate.lstat()
            if (not stat.S_ISREG(info.st_mode) or (active and info.st_nlink != 1)
                    or info.st_size < 1024**2 or duplicate.resolve() != duplicate):
                continue
            if original.is_file():
                if not active:
                    other = original.lstat()
                    if ((other.st_dev,other.st_ino)==(info.st_dev,info.st_ino)
                            or info.st_nlink>1 and other.st_nlink>1):
                        continue  # already shared, or no private inode to free
                examined += 1
                last = sha
                amount = share_cached_copy(duplicate,original,sha)
                if not active and not amount and info.st_nlink > 1:
                    amount = share_cached_copy(original,duplicate,sha)
                saved += amount
                continue
            if sha not in indexed or info.st_nlink != 1:
                continue
            item = reader._archived(sha,catalogs=catalogs)
            if item is not None and item[0] == central and item[1][2].get('kind') == 'DELIVERY_CACHE':
                examined += 1
                last = sha
                archived[sha] = item[1][0]
        except (FileNotFoundError, NotADirectoryError):
            continue
    # A bounded batch with no savings (e.g. incompatible file metadata) must
    # not starve later hashes on every scheduled maintenance pass.
    if complete:
        _SHARED_REPAIR_CURSOR.pop(part,None)
    elif last is not None:
        _SHARED_REPAIR_CURSOR[part] = last
    if not archived or storage_stopping():
        return saved
    selected = candidates(part,True,active=active,selected_hashes=archived,
                          max_bundles=len(archived),shared_cache=True)
    verified = []
    for sha, info in selected:
        if storage_stopping():
            break
        path = shared/sha[:2]/sha
        try:
            restore_cache_bundle(archived[sha],sha)
            if file_sha256(path) == sha:
                verified.append((sha,info))
        except (FileNotFoundError, NotADirectoryError):
            continue
    if not verified or storage_stopping():
        return saved
    # Recheck references once per verified batch, after reconstruction, just
    # as for ordinary central retirement. Reopening every queue per SHA would
    # otherwise add a large amount of SQLite/NFS work.
    current = dict(candidates(part,True,active=active,
                             selected_hashes=[sha for sha,_ in verified],shared_cache=True))
    identity = lambda st: (st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns,st.st_ctime_ns,st.st_nlink)
    for sha,info in verified:
        if storage_stopping():
            break
        path = shared/sha[:2]/sha
        try:
            if sha not in current or identity(current[sha]) != identity(info) or identity(path.lstat()) != identity(info):
                continue
            path.unlink()
            sync_path(path.parent)
            saved += info.st_blocks*512
        except (FileNotFoundError, NotADirectoryError):
            continue
    return saved


def shared_repair_pending(part):
    """A pressure-driven pass reached its batch boundary, not a cold scope."""
    return Path(part).absolute() in _SHARED_REPAIR_CURSOR


def compact(part, *, max_bundles=24, apply=False, preserve_referenced=False, active=False,
            reconcile_shared=True, throttle_shared=False, completion_only=False):
    part = Path(part).absolute()
    from .rpe_worker_storage import historical_storage_mutation, storage_stopping
    if active:
        if part.resolve() != part or part.parent.name != 'parts' or part.parent.parent.name != 'independent-search':
            raise ValueError('Expected a PBS independent part')
        preserve_referenced = True
    else:
        require_ended(part)
    owner = part/'OWNER.lock'
    if owner.is_symlink() or not owner.is_file():
        raise ValueError('Missing original ownership lock')
    if not active:
        try:
            from .rpe_pbs_offline import lane_claimed
        except ImportError:
            lane_claimed = lambda path: False
        if lane_claimed(part):
            # NFS flock is per process: never reopen a package this
            # worker process owns, since closing it would release it.
            raise ValueError('Package is owned by this worker process')
    with (nullcontext() if active else owner.open('r+b')) as lock, ExitStack() as mutations:
        if not active:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            require_ended(part)
            if apply:
                mutations.enter_context(historical_storage_mutation(part))
        if apply and preserve_referenced and reconcile_shared:
            # The usual completion path already shares new copies. Check
            # legacy leftovers on pressure, but do not repeat a no-op scan
            # of the shared cache on each active maintenance iteration.
            now = time.monotonic()
            if not throttle_shared or _SHARED_REPAIR_AFTER.get(part,0) <= now:
                saved = _reconcile_shared_delivery(part,active=active,max_bundles=max_bundles)
                if saved:
                    _SHARED_REPAIR_AFTER.pop(part,None)
                    return dict(status='SHARED_CACHE_RECONCILED',net_bytes=saved,removed_bytes=saved)
                if throttle_shared and not storage_stopping():
                    _SHARED_REPAIR_AFTER[part] = now+1800
                    for key,expiry in list(_SHARED_REPAIR_AFTER.items()):
                        if expiry <= now:
                            _SHARED_REPAIR_AFTER.pop(key,None)
        index=part/'preparation/BUNDLE_CACHE.jsonl'
        if not active and not index.exists() and not index.is_symlink():
            return dict(status='NO_UNREFERENCED_BUNDLES')
        selected = candidates(part,preserve_referenced,active=active,max_bundles=max_bundles,completion_only=completion_only)
        if not selected:
            return dict(status='NO_UNREFERENCED_BUNDLES')
        expected = sum(info.st_blocks*512 for _,info in selected)
        shas = [sha for sha,_ in selected]
        if not apply:
            return dict(status='CANDIDATES_ONLY', bundles=len(shas), allocated_bytes=expected, hashes=shas)
        if active or preserve_referenced:
            from .rpe_preparation_artifacts import ArtifactCache
            from .rpe_preparation_retention import restore_cache_bundle
            reader = ArtifactCache(part/'distributed/artifacts')
            catalogs = {}
            previous = {}
            for sha,info in selected:
                if storage_stopping():
                    break
                item = reader._archived(sha,catalogs=catalogs)
                if item is not None and item[0] == reader.root and item[1][2].get('kind') == 'DELIVERY_CACHE':
                    previous.setdefault(item[1][0],[]).append((sha,info))
            if previous:
                removed = 0
                for archive,rows in previous.items():
                    for sha,_ in rows:
                        if storage_stopping():
                            return dict(status='INTERRUPTED', removed_bytes=removed, net_bytes=removed)
                        restore_cache_bundle(archive,sha)  # Exact previously archived bytes.
                    result = _retire_archived(part,rows,archive,preserve_referenced,active)
                    removed += result['removed_bytes']
                return dict(status='ARCHIVED_REUSE',removed_bytes=removed,net_bytes=removed)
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
                if active:
                    _NO_SAVINGS_UNTIL.update({(str(cache),sha):time.monotonic()+1800 for sha in shas})
                return dict(status='NO_SAVINGS', bundles=len(shas), input_bytes=expected, archive_bytes=amount)
            # Preserve the original cache identity in the archive's own
            # receipt. An old frozen release can rebuild its cache normally;
            # exact byte restoration also works without any Git checkout.
            catalog = part.parents[3]/'archives/delivery-cache'
            if catalog.resolve() != catalog:
                raise ValueError('Unexpected archive catalog alias: '+str(catalog))
            catalog.mkdir(parents=True, exist_ok=True)
            name = part.parents[2].name+'-'+hashlib.sha256(''.join(shas).encode()).hexdigest()[:16]
            final = catalog/name
            if final.exists():
                # An earlier pass may already have archived this batch, then
                # stopped before retiring its live files. Do not overwrite it.
                from .rpe_preparation_retention import restore_cache_bundle
                receipt = read(final/'ARCHIVE.json')
                if receipt.get('cache_directory') != str(cache) or set(receipt.get('bundles', {})) != set(shas):
                    raise ValueError('Existing archive has a different identity')
                for sha in shas:
                    if storage_stopping():
                        return dict(status='INTERRUPTED')
                    restore_cache_bundle(final,sha)
                return _retire_archived(part,selected,final,preserve_referenced,active)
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
                if storage_stopping():
                    return dict(status='INTERRUPTED')
                if not active:
                    require_ended(part)
                # A new consumer may have appeared during archive preparation.
                # Publish the exact archive first, but never retire a newly
                # protected or changed object.
                now = dict(candidates(part,preserve_referenced,active=active,selected_hashes=shas))
                for sha, original in selected:
                    path = cache/sha[:2]/sha
                    info = now.get(sha)
                    if (info is None or (info.st_dev,info.st_ino,info.st_size,info.st_mtime_ns,info.st_ctime_ns)
                            != (original.st_dev,original.st_ino,original.st_size,original.st_mtime_ns,original.st_ctime_ns)
                            or not active and file_sha256(path) != sha):
                        raise ValueError('Delivery cache changed: '+sha)
                built.rename(final)
                sync_path(catalog)
                return _retire_archived(part,selected,final,preserve_referenced,active)



def _retire_archived(part, selected, final, preserve_referenced, active):
    from .rpe_worker_storage import storage_stopping
    cache = part/'distributed/artifacts'
    # The archive is durable before ANY live CAS link is removed. Re-check
    # all references and the exact selected inode at the retirement boundary.
    now = dict(candidates(part,preserve_referenced,active=active,
                          selected_hashes=[sha for sha,_ in selected]))
    removed = 0
    for sha, original in selected:
        if storage_stopping():
            break
        info = now.get(sha)
        if info is None:
            continue
        path = cache/sha[:2]/sha
        try:
            current = path.lstat()
            identity = lambda st: (st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns,st.st_ctime_ns,st.st_nlink)
            if identity(current) != identity(info) or identity(current) != identity(original):
                continue
            if preserve_referenced and (duplicate := worker_duplicate(part,path,current)):
                duplicate.unlink()
                sync_path(duplicate.parent)
                current = path.lstat()
            if current.st_nlink != 1:
                continue
            path.unlink()
            sync_path(path.parent)
            removed += current.st_blocks*512
        except FileNotFoundError:
            continue
    actual = final.stat().st_blocks*512 + sum(p.stat().st_blocks*512 for p in final.iterdir())
    return dict(status='ARCHIVED', bundles=len(selected), removed_bytes=removed, archive_bytes=actual,
                net_bytes=removed-actual, archive=str(final))
