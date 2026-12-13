"""Immutable, content-addressed preparation artifacts shared through the relay.

The controller and each worker have their own cache. Only missing hashes cross
SSH/HTTP; no filesystem or direct host-to-host connection is assumed.
"""
from contextlib import closing, suppress
from functools import lru_cache
import base64
import errno
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import sqlite3
import stat
import threading
import time
import uuid


def artifact_hash(value):
    if not isinstance(value, str) or len(value) != 64 or any(c not in '0123456789abcdef' for c in value):
        raise ValueError('Invalid artifact SHA256')
    return value


def artifact_path(value):
    path = PurePosixPath(value)
    if not isinstance(value, str) or path.is_absolute() or not path.parts or any(p in ('', '.', '..') for p in path.parts):
        raise ValueError('Unsafe artifact path')
    if path.parts[0] == '.git' or '.git' in path.parts:
        raise ValueError('Git metadata is transferred as a bundle, not paths')
    return path


def df_calibration_receipt(name, output):
    """Identify a path receipt or axis receipt inside one declared calibration."""
    base = artifact_path(output)/'df_prices/calibration/acquisition'
    path = artifact_path(name)
    if path.is_relative_to(base):
        return re.fullmatch(r'm(\d+)/p(\d+)/(?:axes_(?:XY|X|Y)/)?(PATH_RECEIPT|cosine|sine)\.json',
                            path.relative_to(base).as_posix())
    return None


def file_digest(path):
    with Path(path).open('rb') as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b''):digest.update(block)
        return digest.hexdigest()


def copy_file(source, target):
    with Path(source).open('rb') as reader, Path(target).open('xb') as writer:
        shutil.copyfileobj(reader, writer, length=1024 * 1024)
        writer.flush()
        os.fsync(writer.fileno())


def predecessor_artifact_roots(prior_run_dirs):
    """Find CAS stores in both ordinary and independent PBS predecessor runs."""
    for directory in prior_run_dirs:
        root = Path(directory)
        yield root/'distributed/artifacts'
        if root.name == 'independent-search':
            for part in sorted((root/'parts').glob('*')):
                if part.is_dir() and (part/'distributed/artifacts').is_dir():
                    yield part/'distributed/artifacts'


# Verified (dev, inode, size, mtime, ctime) per CAS root, shared by the
# caches of one process. A cache recreated for each export pass does not
# hash unchanged immutable inputs again; any metadata change still does.
_VERIFIED_BY_ROOT = {}
_VERIFIED_BY_ROOT_LOCK = threading.Lock()


class ArtifactCache:
    def __init__(self, root, *, prior_roots=()):
        prior_roots = tuple(prior_roots)
        self.root = Path(root).resolve()
        self.prior_roots = tuple(dict.fromkeys(Path(path).resolve() for path in prior_roots
                                               if Path(path).resolve() != self.root))
        with _VERIFIED_BY_ROOT_LOCK:
            self._verified = _VERIFIED_BY_ROOT.setdefault(self.root, {})
        self._verification_locks = {}
        self._verification_lock = threading.Lock()
        self._inventory_lock = threading.Lock()
        self._inventory = {}
        self._archive_directories = None
        self._known_archive_directories = set()
        # Cold storage may replace distributed/artifacts with a symlink.
        # Preserve the original RUN-relative path for reclamation receipts,
        # while ordinary CAS access continues to use the physical location.
        logical = (Path(root), *(Path(path) for path in prior_roots))
        self._archive_roots = tuple(dict.fromkeys(
            candidate for path in logical for candidate in
            (Path(os.path.abspath(path)), path.parent.resolve()/path.name, path.resolve())))

    @staticmethod
    def _identity(path):
        st=path.lstat()
        if not stat.S_ISREG(st.st_mode):
            raise ValueError('Cached artifact is not an ordinary file: '+str(path))
        return (st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns,st.st_ctime_ns)

    def path(self, sha):
        sha = artifact_hash(sha)
        return self.root / sha[:2] / sha

    def _archived(self, sha, *, catalogs=None):
        # The allocation launcher overlays this CAS class on older fixed
        # workers; those workers have no central archive catalog.
        if __name__.endswith('._pipeline_preparation_artifacts'):
            return None
        roots = self._archive_roots
        if not any(root.name == 'artifacts' and root.parent.name == 'distributed' for root in roots):
            return None
        from .rpe_preparation_retention import archive_directories, archived_bundle
        if self._archive_directories is None:
            self._archive_directories = {
                root: archive_directories(root) for root in roots
            }
        return archived_bundle(self._archive_directories, sha, catalogs=catalogs,
                               known=self._known_archive_directories)

    def _restore_archived(self, sha, *, catalogs=None):
        archived = self._archived(sha, catalogs=catalogs)
        if archived is None:
            return False
        from .rpe_preparation_retention import restore_archived_bundle
        root, item = archived
        restore_archived_bundle(item, root, sha, self.root)
        return True

    def available(self, hashes, *, verified=None):
        """Cheap advisory presence check; never authorizes content adoption.

        The dispatch/transfer/materialization paths still hash exact bytes.
        A scheduler predicate must not read a multi-GiB bundle under its lock.
        """
        catalogs = {}
        for sha in dict.fromkeys(hashes):
            path = self.path(sha)
            if verified is not None and sha in verified:
                # An offer may have checked this immutable input just once.
                # On change, wait for a fresh check outside the claim lock.
                if self._identity(path) != verified[sha]:
                    return False
                continue
            candidates = (path, *(root/sha[:2]/sha for root in self.prior_roots))
            for candidate in candidates:
                try:
                    self._identity(candidate)
                except (OSError, ValueError):
                    continue
                break
            else:
                if self._archived(sha, catalogs=catalogs) is None:
                    return False
        return True

    def missing(self, hashes, *, verified=None):
        result = []
        catalogs = {}
        for sha in dict.fromkeys(hashes):
            if verified is not None and sha in verified:
                continue
            path = self.path(sha)
            # Immutable CAS files may be shared by dozens of queued requests.
            # Rehash at first use or after any inode/content metadata change,
            # rather than reading multi-GiB inputs on every scheduler poll.
            with self._verification_lock:
                lock=self._verification_locks.setdefault(sha,threading.Lock())
            with lock:
                try:
                    identity=self._identity(path)
                except FileNotFoundError:
                    self._verified.pop(sha,None)
                    if not self._link_prior(sha, path) and not self._restore_archived(sha, catalogs=catalogs):
                        result.append(sha);continue
                    identity=self._identity(path)
                # Another consumer may materialize a hard link while we read
                # the cache: this changes ctime, not the verified bytes. Use
                # the new identity on a second read rather than fail adoption.
                for attempt in range(4):
                    stable=time.time_ns()-max(identity[-2:])>=1_000_000_000
                    if stable and self._verified.get(sha)==identity:
                        if verified is not None:verified[sha]=identity
                        break
                    if file_digest(path)!=sha:
                        self._verified.pop(sha,None)
                        raise ValueError('Corrupt cached artifact: '+sha)
                    current=self._identity(path)
                    if current==identity:
                        if stable:
                            self._verified[sha]=identity
                            if verified is not None:verified[sha]=identity
                        break
                    self._verified.pop(sha,None)
                    if attempt==3:
                        # Identical inode, size and mtime + a valid SHA is
                        # sufficient for this read, but never cache it.
                        if current[:4]!=identity[:4]:
                            raise ValueError('Cached artifact changed during verification: '+sha)
                        break
                    identity=current
        return result

    def _link_prior(self, sha, path):
        # The CAS is immutable; sharing a verified inode avoids both upload and
        # a second physical copy. Cross-device archives use a verified local copy.
        for root in self.prior_roots:
            source = root/sha[:2]/sha
            try:
                identity = self._identity(source)
                if file_digest(source) != sha or self._identity(source)[:4] != identity[:4]:
                    continue
                path.parent.mkdir(parents=True, exist_ok=True)
                try:
                    os.link(source, path)
                except FileExistsError:
                    pass
                except OSError as error:
                    if error.errno not in (errno.EXDEV, errno.EOPNOTSUPP, errno.ENOSYS, errno.EMLINK):
                        raise
                    temporary = path.with_name(path.name + '.prior-' + uuid.uuid4().hex)
                    try:
                        copy_file(source, temporary)
                        if file_digest(temporary) != sha or self._identity(source)[:4] != identity[:4]:
                            raise ValueError('Cold prior artifact changed: '+sha)
                        try:
                            os.link(temporary, path)
                        except FileExistsError:
                            pass
                    finally:
                        temporary.unlink(missing_ok=True)
                return True
            except (OSError, ValueError):
                continue
        return False

    def hashes(self, *, check_stop=None):
        """Advisory inventory: only rescan shards whose directory entries changed."""
        with self._inventory_lock:
            updated = {}
            for shard in self.root.glob('*'):
                if check_stop is not None:
                    check_stop()
                try:
                    info = shard.stat()
                    if not stat.S_ISDIR(info.st_mode):continue
                    revision = (info.st_dev,info.st_ino,info.st_mtime_ns,info.st_ctime_ns)
                    cached = self._inventory.get(shard)
                    # Coarse/shared filesystem timestamp ticks can hide
                    # rapid add/remove operations. Reuse only a stable shard.
                    stable = time.time_ns()-max(revision[-2:])>=1_000_000_000
                    if cached is None or cached[0] != revision or not stable:
                        names = []
                        with os.scandir(shard) as entries:
                            for i, entry in enumerate(entries):
                                if check_stop is not None and i % 128 == 0:
                                    check_stop()
                                if len(entry.name) != 64:
                                    continue
                                # d_type suffices for ordinary entries. Follow only
                                # links, preserving the former Path.is_file semantics.
                                try:
                                    if (entry.is_file(follow_symlinks=False)
                                            or (entry.is_symlink() and Path(entry.path).is_file())):
                                        names.append(entry.name)
                                except FileNotFoundError:
                                    continue  # a single entry disappeared
                        cached = revision,tuple(names)
                    updated[shard]=cached
                except FileNotFoundError:
                    continue  # concurrent safe reclamation; inventory is advisory
            self._inventory=updated
            return sorted(name for _,names in updated.values() for name in names)

    def put(self, blobs):
        count = size = 0
        for sha, encoded in blobs.items():
            path = self.path(sha)
            raw = base64.b64decode(encoded, validate=True)
            if hashlib.sha256(raw).hexdigest() != sha:
                raise ValueError('Transferred artifact hash differs: ' + sha)
            if not self.missing([sha]):continue
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_name(path.name + '.transfer-' + uuid.uuid4().hex)
            with temporary.open('xb') as stream:
                stream.write(raw);stream.flush();os.fsync(stream.fileno())
            try:
                # Concurrent uploads of the same hash may finish in either order.
                os.link(temporary, path)
                count += 1;size += len(raw)
            except FileExistsError:
                if self.missing([sha]):raise ValueError('Concurrent artifact install failed')
            finally:temporary.unlink()
        return dict(files=count, bytes=size)

    def get(self, hashes):
        blobs, missing = {}, []
        for sha in dict.fromkeys(hashes):
            try:
                raw = self.read_verified_bytes(sha)
            except FileNotFoundError:
                missing.append(sha)
                continue
            blobs[sha] = base64.b64encode(raw).decode('ascii')
        if missing:raise ValueError('Missing cached artifacts: ' + ','.join(missing))
        return blobs

    def read_verified_bytes(self, sha):
        """Read a blob and verify the same bytes the caller will consume."""
        path = self.path(sha)
        try:
            before = self._identity(path)
        except FileNotFoundError:
            if self.missing([sha]):
                raise
            before = self._identity(path)
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != sha:
            self._verified.pop(sha, None)
            raise ValueError('Corrupt cached artifact: '+sha)
        after = self._identity(path)
        if before[:4] != after[:4]:
            raise ValueError('Cached artifact changed during verification: '+sha)
        if before == after:
            self._verified[sha] = after
        return raw

    def materialize(self, manifest, destination, *, immutable=False):
        """Publish verified blobs at their named paths. Workspaces get private copies."""
        destination = Path(destination).resolve()
        if self.missing(manifest.values()):raise ValueError('Required input artifacts are not cached')
        for name, sha in manifest.items():
            relative = artifact_path(name)
            target = destination.joinpath(*relative.parts)
            if not target.resolve().is_relative_to(destination):raise ValueError('Artifact escapes owned workspace')
            if target.is_symlink():raise ValueError('Symlink artifact target')
            target.parent.mkdir(parents=True, exist_ok=True)
            source = self.path(sha)
            if immutable and not target.exists():
                with self._verification_lock:
                    lock=self._verification_locks.setdefault(sha,threading.Lock())
                with lock:
                    before=self._identity(source)
                    links=source.stat().st_nlink
                    verified=self._verified.get(sha)==before
                    try:
                        os.link(source,target)
                    except FileExistsError:
                        pass  # Another reader materialized the result first.
                    except OSError as error:
                        # An immutable archive can be readable while its
                        # filesystem forbids creating another hardlink.
                        if error.errno not in (errno.EXDEV, errno.EOPNOTSUPP, errno.ENOSYS, errno.EMLINK,
                                               errno.EROFS, errno.EPERM, errno.EACCES):
                            raise
                    else:
                        after=self._identity(source)
                        # Only our own successful link can carry a previously
                        # verified identity over the ctime change. The ordinary
                        # one-second stability rule in missing() still applies.
                        if (verified and before[:4]==after[:4]
                                and source.stat().st_nlink==links+1
                                and self._identity(target)==after):
                            self._verified[sha]=after
                        else:
                            self._verified.pop(sha,None)
                        continue
            if immutable and target.is_file() and not target.is_symlink() and source.samefile(target):
                continue
            if target.exists():
                if not target.is_file() or file_digest(target) != sha:raise ValueError('Changed immutable input artifact: ' + name)
                continue
            temporary=target.with_name(target.name+'.materialize-'+uuid.uuid4().hex)
            try:
                copy_file(source, temporary)
                if file_digest(temporary) != sha:raise ValueError('Cached artifact changed during materialization: '+name)
                # Publish only complete bytes. Two candidates may adopt the
                # same accepted calibration concurrently; neither sees a
                # partial write or needs to run that scientific task again.
                os.link(temporary,target)
            except FileExistsError:
                if target.is_symlink()or not target.is_file()or file_digest(target)!=sha:
                    raise ValueError('Changed immutable input artifact: '+name)
            finally:temporary.unlink(missing_ok=True)

    def put_file(self, source, sha=None):
        """Hash while copying into private CAS staging, then publish once.

        Workspaces may be changed by subsequent Git/provider operations, so
        do not share their writable inodes with accepted CAS evidence.
        """
        if sha is not None and not self.missing([sha]):return sha
        source=Path(source)
        before=self._identity(source)
        self.root.mkdir(parents=True,exist_ok=True)
        temporary=self.root/('.capture-'+uuid.uuid4().hex)
        checksum=hashlib.sha256()
        try:
            with source.open('rb') as reader, temporary.open('xb') as output:
                for block in iter(lambda:reader.read(1<<20),b''):
                    output.write(block);checksum.update(block)
                actual=checksum.hexdigest()
                if (sha is not None and actual!=sha) or self._identity(source)!=before:
                    raise ValueError('Captured artifact changed: '+str(source))
                sha=actual
                if not self.missing([sha]):return sha
                output.flush();os.fsync(output.fileno())
            path=self.path(sha);path.parent.mkdir(parents=True,exist_ok=True)
            try:os.link(temporary,path)
            except FileExistsError:
                if self.missing([sha]):raise ValueError('Concurrent artifact install failed')
            return sha
        finally:temporary.unlink(missing_ok=True)

    def put_stream(self, sha, receive):
        """Hash an owned incoming stream and publish without copying it twice."""
        path=self.path(sha)
        if not self.missing([sha]):return
        path.parent.mkdir(parents=True,exist_ok=True)
        temporary=path.with_name(path.name+'.transfer-'+uuid.uuid4().hex)
        h=hashlib.sha256()
        try:
            with temporary.open('xb') as output:
                class Sink:
                    def write(self,raw):
                        written=output.write(raw)
                        if written!=len(raw):raise OSError('Incomplete CAS stream write')
                        h.update(raw)
                        return written
                receive(Sink())
                output.flush();os.fsync(output.fileno())
            if h.hexdigest()!=sha:raise ValueError('Captured artifact changed: '+sha)
            try:os.link(temporary,path)
            except FileExistsError:
                if self.missing([sha]):raise ValueError('Concurrent artifact install failed')
        finally:temporary.unlink(missing_ok=True)

    def share_verified_file(self, source, sha):
        """Link an immutable CAS object from a trusted local worker, or defer to upload."""
        source = Path(source)
        path = self.path(sha)
        if not self.missing([sha]):
            return True
        temporary = path.with_name(path.name + '.local-' + uuid.uuid4().hex)
        try:
            identity = self._identity(source)
            path.parent.mkdir(parents=True, exist_ok=True)
            os.link(source, temporary)
            # Verify before making the CAS name visible to any other reader.
            if file_digest(temporary) != sha or self._identity(temporary)[:4] != identity[:4]:
                raise ValueError('Local CAS source changed: '+sha)
            try:
                os.link(temporary, path)
            except FileExistsError:
                return not self.missing([sha])
            return True
        except OSError:
            return False
        finally:
            temporary.unlink(missing_ok=True)

    def capture(self, directory, outputs, *, manifest_only=False):
        directory = Path(directory).resolve();manifest = {}; files = {}
        for name in outputs:
            relative = artifact_path(name);path = directory.joinpath(*relative.parts)
            if not path.resolve().is_relative_to(directory):raise ValueError('Output escapes owned workspace')
            if not path.exists():raise ValueError('Missing declared preparation output: ' + name)
            paths = sorted(path.rglob('*')) if path.is_dir() else [path]
            for item in paths:
                if item.is_symlink():raise ValueError('Symlink preparation artifact')
                if not item.is_file():continue
                rel = item.relative_to(directory).as_posix();artifact_path(rel)
                stat = item.stat()
                inode = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
                sha = files.get(inode)
                if sha is None:
                    sha = file_digest(item) if manifest_only else self.put_file(item)
                    files[inode] = sha
                manifest[rel] = sha
        return manifest

    def share_completed_inputs(self, directory, outputs, inputs):
        """Keep unchanged archived workspace copies backed by the same cached bytes."""
        for name, sha in outputs.items():
            if inputs.get(name) != sha or not name.startswith(('workspace/', 'workspaces/')):
                continue
            target = directory.joinpath(*artifact_path(name).parts)
            source = self.path(sha)
            temporary = target.with_name('.share-input-' + uuid.uuid4().hex)
            try:
                local = target.stat()
                cached = source.stat()
                if (target.is_symlink() or source.is_symlink() or not target.resolve().is_relative_to(directory)
                        or local.st_dev != cached.st_dev or local.st_ino == cached.st_ino
                        or local.st_size != cached.st_size or local.st_mode != cached.st_mode):
                    continue
                os.link(source, temporary)
                os.replace(temporary, target)
            except OSError:
                # The receipt and complete private copy are already durable.
                continue
            finally:
                with suppress(OSError):
                    temporary.unlink(missing_ok=True)


HCHAIN_CAS_INPUTS = 'HCHAIN_Q3_CAS_V1'
Q3_ROUTE_REFERENCE = 'q3_route_sha256'
H6_INLINE_STORAGE_ADAPTER = '7b06585b200edcc064917385d693ea992796d73c'
HCHAIN_Q3_NAMES = ('configuration', 'signal_packet', 'registered_prices')


def hchain_q3_input_names(route):
    if 'price_independent' not in route:
        return HCHAIN_Q3_NAMES
    if route['price_independent'] is not True:
        raise ValueError('Invalid H-chain price-independent route')
    return HCHAIN_Q3_NAMES[:2]


def hchain_q3_hashes(request):
    route = request.get('route', {})
    if route.get('input_storage') != HCHAIN_CAS_INPUTS:
        return {}
    if route.get('kind') != 'hchain_scoped_q3':
        raise ValueError('CAS input storage on non H-chain route')
    bundle = route['configurations'][request['configuration_id']]
    if set(bundle) != set(hchain_q3_input_names(route)) or any(set(item) != {'sha256'} for item in bundle.values()):
        raise ValueError('Invalid H-chain CAS references')
    return {name: artifact_hash(item['sha256']) for name, item in bundle.items()}


def reference_hchain_q3(request, cache):
    """Keep exact prepared JSON bytes once, not in every allocation request."""
    route = request['route']
    cid = request['configuration_id']
    bundle = route['configurations'][cid]
    if set(bundle) != set(hchain_q3_input_names(route)):
        raise ValueError('Incomplete H-chain preparation')
    hashes = {}
    for name, item in bundle.items():
        sha = artifact_hash(item['sha256'])
        raw = item['json'].encode('utf-8')
        if hashlib.sha256(raw).hexdigest() != sha:
            raise ValueError('Prepared H-chain input hash differs')
        if cache.missing([sha]):
            cache.put({sha: base64.b64encode(raw).decode('ascii')})
        hashes[name] = {'sha256': sha}
    return dict(request, route=dict(route, input_storage=HCHAIN_CAS_INPUTS,
                                   configurations={cid: hashes}))


def resolve_hchain_q3(request, profile):
    hashes = hchain_q3_hashes(request)
    if hashes:
        cache = worker_cache(profile)
        if cache.missing(hashes.values()):
            raise ValueError('H-chain Q3 input artifacts not available')
        request['hchain_input_cache'] = str(cache.root)
    return request


def inline_hchain_q3(request):
    """Give a fixed inline reader the verified CAS bytes without writing a copy."""
    hashes = hchain_q3_hashes(request)
    if not hashes:
        return request
    cache = Path(request['hchain_input_cache'])
    bundle = {}
    for name, sha in hashes.items():
        raw = (cache/sha[:2]/sha).read_bytes()
        if hashlib.sha256(raw).hexdigest() != sha:
            raise ValueError('Cached H-chain Q3 input SHA differs: '+name)
        bundle[name] = dict(sha256=sha, json=raw.decode('utf-8'))
    route = dict(request['route'], configurations={request['configuration_id']: bundle})
    route.pop('input_storage')
    return dict(request, route=route)


def reference_q3_assignment_route(assignment, cache):
    """Send the route by hash on a shared cache; keep the original request SHA."""
    request = assignment['request']
    route = request['route']
    if route['kind'] in ('artificial', 'preparation'):
        return assignment
    raw = json.dumps(route, separators=(',', ':'), allow_nan=False).encode()
    sha = hashlib.sha256(raw).hexdigest()
    if cache.missing([sha]):
        cache.put({sha: base64.b64encode(raw).decode('ascii')})
    return dict(assignment, request={key: value for key, value in request.items() if key != 'route'},
                **{Q3_ROUTE_REFERENCE: sha})


def input_manifest(request):
    inputs = request.get('preparation', {}).get('inputs', {})
    if isinstance(inputs, list):inputs = {row['path']:row['sha256'] for row in inputs}
    if not isinstance(inputs, dict):raise ValueError('Preparation inputs must be an artifact manifest')
    return {str(artifact_path(name)):artifact_hash(sha) for name, sha in inputs.items()}


def preparation_dependency_manifest(request, outcome_for):
    """Resolve named inputs from accepted predecessor outcomes."""
    preparation=request.get('preparation') or {}
    manifest=input_manifest(request)
    for predecessor,paths in preparation.get('dependency_inputs',{}).items():
        outcome=outcome_for(predecessor)
        for source,target in paths.items():
            target=str(artifact_path(target))
            sha=artifact_hash(outcome['artifacts'][source])
            if target in manifest and manifest[target]!=sha:
                raise ValueError('Dependency artifact binding conflicts: '+target)
            manifest[target]=sha
    return manifest


def assigned_artifacts(assignment):
    manifest=input_manifest(assignment['request'])
    for name,sha in assignment.get('artifact_manifest',{}).items():
        name=str(artifact_path(name));artifact_hash(sha)
        if name in manifest and manifest[name]!=sha:raise ValueError('Assignment changed an explicit input artifact')
        manifest[name]=sha
    return manifest


def preparation_bundle_hashes(assignment):
    spec = assignment.get('request', assignment).get('preparation', {})
    bundles = list(spec.get('input_git_bundles', []))
    for workspace in spec.get('workspaces', {}).values():
        bundles.extend(workspace.get('input_git_bundles', []))
    return list(dict.fromkeys(bundle['sha256'] for bundle in bundles))


def readiness_artifact_hashes(assignment):
    hashes = preparation_bundle_hashes(assignment)
    spec = assignment.get('request', assignment).get('preparation', {})
    if spec.get('pf_compile_context') is True:
        hashes.extend(assigned_artifacts(assignment).values())
    return list(dict.fromkeys(hashes))


def read_preparation_readiness(directory, database=None):
    """Read the old checkpoint plus per-request updates in the queue database."""
    directory = Path(directory)
    if database is None:
        path = (directory/'QUEUE.sqlite3').resolve()
        part = directory.parent
        if (directory.name == 'distributed' and part.parent.name == 'parts'
                and part.parents[1].name == 'independent-search'):
            from .rpe_pbs_ledger import ledger_path
            path = ledger_path(part, write=False).resolve()
        if path.is_file():
            with closing(sqlite3.connect(path.as_uri()+'?mode=ro', uri=True)) as db:
                return read_preparation_readiness(directory, db)
    checkpoint = directory/'PREPARATION_PENDING.json'
    saved = json.loads(checkpoint.read_text()) if checkpoint.is_file() else {}
    if saved and saved.get('schema') != 'RPE_PENDING_PREPARATION_READINESS_V1':
        raise ValueError('Unknown saved preparation readiness schema')
    tasks = dict(saved.get('tasks', {}))
    if database is not None and database.execute(
            "SELECT 1 FROM sqlite_master WHERE name='preparation_readiness'").fetchone():
        for job, record in database.execute('SELECT job_id, record FROM preparation_readiness'):
            if record is None:
                tasks.pop(job, None)
            else:
                tasks[job] = json.loads(record)
    return tasks


@lru_cache(maxsize=32)
def _worker_cache(root, prior=()):
    return ArtifactCache(root, prior_roots=prior)


def worker_cache(profile):
    root = Path(profile.get('artifact_cache_directory') or Path(profile['work_dir']) / 'artifacts').resolve()
    shared = profile.get('central_artifact_cache_directory')
    prior = tuple(dict.fromkeys(Path(path).resolve() for path in (
        *((shared,) if shared else ()), *profile.get('prior_artifact_cache_directories', ()))))
    return _worker_cache(root, prior)


class PollArtifactInventory:
    """Optional PBS spool hints. Only the poll thread schedules refreshes."""

    REFRESH_SECONDS = 10.

    def __init__(self, profile, digest, event):
        self.profile = profile
        self.digest = digest
        self.event = event
        self.thread = None
        self.next_refresh = 0.
        self.snapshot = None
        self.sent_revision = None
        self.ack = None

    def feedback(self, response):
        # A poll without a revision cannot solicit an ACK. Keep the last
        # confirmed revision until a poll actually advertises one again.
        if self.sent_revision is not None:
            ack = response.get('artifact_inventory_ack')
            self.ack = ack if ack == self.sent_revision else None

    def _refresh(self):
        try:
            # Resolving the cache paths and computing the ACK revision can
            # also be expensive. Publish only a complete, matching pair.
            hashes = worker_cache(self.profile).hashes()
            self.snapshot = self.digest(hashes), hashes
        except Exception as error:
            with suppress(OSError):
                self.event(self.profile, 'ARTIFACT_INVENTORY_UNAVAILABLE', reason=str(error))
        finally:
            self.next_refresh = time.monotonic() + self.REFRESH_SECONDS

    def payload(self):
        self.sent_revision = None
        if self.thread is not None and self.thread.is_alive():
            return {}
        if time.monotonic() >= self.next_refresh:
            # Never join a thread blocked in NFS, even on worker shutdown.
            self.snapshot = None
            self.thread = threading.Thread(target=self._refresh, name='artifact-inventory', daemon=True)
            try:
                self.thread.start()
            except RuntimeError:
                self.next_refresh = time.monotonic() + self.REFRESH_SECONDS
            return {}
        if self.snapshot is None:
            return {}
        revision, hashes = self.snapshot
        self.sent_revision = revision
        payload = {'artifact_inventory_revision': revision}
        if self.ack != revision:
            payload['cached_artifact_sha256'] = hashes
        return payload
