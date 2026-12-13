"""Loopback RPC and immutable artifact transfer for the single Q3 controller.

SSH supplies the connection boundary. This module never chooses scientific
candidates, creates approvals, expires leases, or starts a numerical worker.
"""
import base64
from collections import OrderedDict
from contextlib import contextmanager
from contextvars import ContextVar
from concurrent.futures import Future
import errno
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import os
from pathlib import Path, PurePosixPath
import select
import selectors
import socket
import sqlite3
import subprocess
import stat
import threading
import time


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), default=str).encode()).hexdigest()


def atomic_json(path, value, *, compact=False):
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp')
    with temporary.open('w') as output:
        if compact:
            output.write(json.dumps(value, separators=(',', ':'), default=str))
        else:
            json.dump(value, output, indent=2, default=str)
        output.write('\n')
        output.flush()
        os.fsync(output.fileno())
    temporary.replace(path)
    if os.name != 'nt':  # Windows cannot open directory handles with os.open.
        _sync_directory(path.parent)


def loopback_endpoint_port(url):
    prefix = 'http://127.0.0.1:'
    raw = url.removeprefix(prefix) if isinstance(url, str) and url.startswith(prefix) else ''
    if not raw.isascii() or not raw.isdecimal() or not 0 < int(raw) <= 65535:
        raise ValueError('Invalid saved controller loopback endpoint')
    return int(raw)


def controller_relay_configuration(run, settings, port):
    return dict(settings, state_directory=str(run/'distributed/relay'),
                external_tunnel=True, controller=dict(local_port=port))


def bound_controller_relay(directory, config):
    """Check a local daemon while the relay's existing lock is held."""
    path = directory/'CONFIG.json'
    if not path.is_file() or json.loads(path.read_bytes()) != config:
        raise ValueError('Existing run relay configuration differs; reconcile its owner before resume')
    if (directory/'STOP').exists():
        raise ValueError('Existing run relay is still draining; resume after its mailbox transfer finishes')
    marker = json.loads((directory/'LAUNCH.json').read_bytes())
    pid = marker['pid']
    if type(pid) is not int or pid <= 0:
        raise ValueError('Invalid recorded relay PID')
    args = Path('/proc', str(pid), 'cmdline').read_bytes().rstrip(b'\0').split(b'\0')
    if (len(args) < 6 or args[1:2] != [b'-B']
            or args[3:6] != [b'--config', os.fsencode(path), b'--run']
            or Path(os.fsdecode(args[2])).name != 'run_rpe_q3_relay.py'
            or marker.get('command', [])[2:6] != [os.fsdecode(x) for x in args[2:6]]):
        raise ValueError('Existing run relay identity differs; preserve owner')
    return pid, Path(os.fsdecode(args[2])).resolve()


def source_manifest(root, commit):
    paths = ('scripts/run_rpe_optimizer_q3_job.py', 'scripts/run_rpe_q3_worker.py',
             'scripts/run_rpe_method_optimizer.py', 'src/trottertracks/rpe_optimizer_concurrent.py',
             'src/trottertracks/rpe_q3_coordinator.py', 'src/trottertracks/rpe_q3_store.py',
             'src/trottertracks/rpe_q3_worker.py', 'src/trottertracks/rpe_dp_prefix_reuse.py')
    # A separately pinned old computation root keeps its old byte manifest.
    # New roots which import timing must bind that additional dependency.
    for name in ('rpe_q3_evidence', 'rpe_q3_timing', 'rpe_large_shot_bounds', 'rpe_q3_round_tables',
                 'rpe_dry_check_recovery', 'rpe_pbs_attempt_control', 'rpe_q3_evaluation', 'rpe_hexz'):
        path = f'src/trottertracks/{name}.py'
        if (Path(root)/path).exists():
            paths += (path,)
    if (Path(root)/'src/trottertracks/rpe_q3_resources.py').exists():
        paths += ('src/trottertracks/rpe_q3_resources.py',)
    if (Path(root)/'src/trottertracks/rpe_worker_storage.py').exists():
        paths += ('src/trottertracks/rpe_worker_storage.py',)
    for path in ('scripts/rpe_hchain_q3.py', 'scripts/run_rpe_hchain_preparation.py',
                 'scripts/run_rpe_preparation_job.py', 'src/trottertracks/rpe_preparation_worker.py',
                 'src/trottertracks/rpe_preparation_artifacts.py',
                 'src/trottertracks/rpe_metadata_bundle.py'):
        if (Path(root)/path).exists():paths += (path,)
    for path in ('src/trottertracks/rpe_pbs.py', 'src/trottertracks/rpe_pbs_state.py', 'src/trottertracks/rpe_pbs_worker.py',
                 'scripts/run_rpe_pbs_worker.py', 'scripts/rpe_pbs_gateway.py'):
        if (Path(root)/path).exists():paths += (path,)
    from .rpe_preparation_worker import fixed_file_sha
    return dict(commit=commit, files={p: fixed_file_sha(Path(root)/p) for p in paths})


def _read_git_blob_hashes(root, object_ids):
    """Hash full blobs with one pack reader, keeping memory bounded per blob."""
    hashes = {}
    command = ['git', '--no-replace-objects', 'cat-file', '--batch']
    with subprocess.Popen(command, cwd=root, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as git:
        for object_id in object_ids:
            name = object_id.encode('ascii')
            git.stdin.write(name + b'\n')
            git.stdin.flush()
            header = git.stdout.readline().split()
            if len(header) != 3 or header[:2] != [name, b'blob'] or not header[2].isdigit():
                raise FixedGitBlobMissing('Fixed Git blob is unavailable: ' + object_id)
            remaining = int(header[2])
            sha = hashlib.sha256()
            while remaining:
                chunk = git.stdout.read(min(remaining, 1024 * 1024))
                if not chunk:
                    raise ValueError('Truncated fixed Git blob: ' + object_id)
                remaining -= len(chunk)
                sha.update(chunk)
            if git.stdout.read(1) != b'\n':
                raise ValueError('Missing fixed Git blob boundary: ' + object_id)
            hashes[object_id] = sha.hexdigest()
        git.stdin.close()
        if git.wait():
            raise subprocess.CalledProcessError(git.returncode, command)
    return hashes


_blob_reads = {}
_blob_reads_lock = threading.Lock()
_blob_hashes = OrderedDict()
_BLOB_HASH_CACHE_SIZE = 16384


def _shared_git_blob_hashes(root, object_ids):
    """Claim the cold reads together and share their results with other requests."""
    hashes, waiting, owned = {}, {}, {}
    with _blob_reads_lock:
        for object_id in dict.fromkeys(object_ids):
            key = root, object_id
            if key in _blob_hashes:
                hashes[object_id] = _blob_hashes[key]
                _blob_hashes.move_to_end(key)
            elif key in _blob_reads:
                waiting[object_id] = _blob_reads[key]
            else:
                owned[object_id] = _blob_reads[key] = Future()
    if owned:
        try:
            hashes.update(_read_git_blob_hashes(root, owned))
        except BaseException as error:
            with _blob_reads_lock:
                for object_id, reading in owned.items():
                    reading.set_exception(error)
                    del _blob_reads[root, object_id]
            raise
        else:
            with _blob_reads_lock:
                for object_id, reading in owned.items():
                    key = root, object_id
                    _blob_hashes[key] = hashes[object_id]
                    reading.set_result(hashes[object_id])
                    del _blob_reads[key]
                while len(_blob_hashes) > _BLOB_HASH_CACHE_SIZE:
                    _blob_hashes.popitem(last=False)
    hashes.update((object_id, reading.result()) for object_id, reading in waiting.items())
    return hashes


def _shared_immutable_git_blob_sha(root, object_id):
    return _shared_git_blob_hashes(root, [object_id])[object_id]


class FixedGitBlobMissing(ValueError):
    """The local fixed checkout lacks a requested Git input."""


def _fixed_blob_locations(root, locators):
    """Resolve and verify fixed blob availability with one Git process."""
    names = ''.join(commit + ':' + path + '\n' for commit, path in locators)
    result = subprocess.check_output(
        ['git', '--no-replace-objects', 'cat-file', '--batch-check=%(objectname) %(objecttype)'],
        cwd=root, text=True, input=names,
    )
    lines = result.splitlines()
    if len(lines) != len(locators):
        raise FixedGitBlobMissing('Fixed Git input blob lookup incomplete')
    objects = {}
    for locator, line in zip(locators, lines, strict=True):
        item = line.split()
        if len(item) != 2 or item[1] != 'blob':
            raise FixedGitBlobMissing('Fixed Git input blob is missing: '+locator[1])
        objects[locator] = item[0]
    return objects


def _can_batch_fixed_locator(commit, path):
    return (len(commit) in (40,64) and all(c in '0123456789abcdef' for c in commit)
            and not any(c in path for c in '\n\r\x00'))


def fixed_git_blob_sha(root, commit, path):
    root = str(Path(root).resolve())
    locator = commit+':'+path
    if _can_batch_fixed_locator(commit, path):
        # One batch-check resolves the locator and verifies that the blob
        # exists even on a cache hit (sparse/promisor roots).
        key = (commit, path)
        return _shared_immutable_git_blob_sha(root, _fixed_blob_locations(root, [key])[key])
    return hashlib.sha256(subprocess.check_output(['git','show',locator],cwd=root)).hexdigest()


def fixed_git_blob_hashes(root, locators):
    """Verify current locator availability together and hash the exact blobs."""
    keys = tuple(dict.fromkeys(locators))
    batch = [key for key in keys if _can_batch_fixed_locator(*key)]
    hashes = {}
    if len(batch) > 1:
        fixed_root = str(Path(root).resolve())
        objects = _fixed_blob_locations(fixed_root, batch)
        bodies = _shared_git_blob_hashes(fixed_root, objects.values())
        hashes.update((key, bodies[object_id]) for key, object_id in objects.items())
    for key in keys:
        if key not in hashes:
            hashes[key] = fixed_git_blob_sha(root, *key)
    return hashes


def input_hashes(root, request, cache=None):
    """Hash fixed locator blobs; selectors retain the original full input blob."""
    found = {}
    cache = {} if cache is None else cache
    def visit(value):
        if isinstance(value, list):
            for item in value: visit(item)
        elif isinstance(value, dict):
            if isinstance(value.get('commit'), str) and isinstance(value.get('path'), str):
                key = (value['commit'], value['path'])
                found[key] = None
            for item in value.values(): visit(item)
    if request['route']['kind'] != 'artificial':
        effective = dict(request['route'])
        if 'configurations' in effective:
            effective['configurations'] = {request['configuration_id']:effective['configurations'][request['configuration_id']]}
        visit(effective)
        if effective['kind'] == 'pauli_b_common_entry':
            entry = (effective.get('configurations') or {}).get(request['configuration_id'], {})
            locator = entry.get('configuration') or {}
            if locator.get('path', '').endswith('.json') and locator.get('commit'):
                dependency_key = ('pauli_dictionary', digest(locator))
                if dependency_key not in cache:
                    selected = json.loads(subprocess.check_output(
                        ['git', 'show', locator['commit']+':'+locator['path']], cwd=root))
                    for part in locator.get('selector', []):
                        selected = selected[part]
                    # Sparse worker views also need the fixed residual receipt
                    # referenced inside the canonical Pauli dictionary identity.
                    cache[dependency_key] = selected['spec']['split'].get('tail_dictionary')
                visit(cache[dependency_key])
    missing = [key for key in found if key not in cache]
    for (commit, path), sha in fixed_git_blob_hashes(root, missing).items():
        cache[commit, path] = dict(commit=commit, path=path, sha256=sha)
    return [cache[key] for key in found]


def prefix_key(request):
    # Allocation is deliberately omitted: the actual prefix helper separately
    # checks prefix shots and numerical contracts on the host. This is affinity,
    # never permission to accept a cache hit or reuse a scientific evaluation.
    rule = request['route']
    effective = {k: v for k, v in rule.items() if k not in ('view', 'interpreter', 'configurations', 'configuration_ids')}
    effective['configuration'] = (rule.get('configurations') or {}).get(request['configuration_id'])
    return digest(dict(method=request['method'], configuration=request['configuration_id'],
                       expected=request['expected'], route=effective))


def _artifact_destination(job, name, *, include_request=False):
    forbidden = {'LAUNCH.json', 'STARTING.json'}
    if not include_request:
        forbidden.add('REQUEST.json')
    part = PurePosixPath(name)
    if part.is_absolute() or '..' in part.parts or not part.parts or part.as_posix() in forbidden:
        raise ValueError('Unsafe or controller-owned artifact path: '+name)
    destination = job.joinpath(*part.parts)
    if not destination.resolve().is_relative_to(job.resolve()):
        raise ValueError('Artifact leaves job directory')
    return destination


def _sync_directory(path):
    directory = os.open(path, os.O_RDONLY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def install_files(job, files, *, include_request=False):
    """Idempotent import; controller-owned request/launch records stay original."""
    job = Path(job)
    shared_events = {}
    dirty=set()
    for name, encoded in files.items():
        rpc_remaining()
        destination = _artifact_destination(job, name, include_request=include_request)
        value = base64.b64decode(encoded, validate=True)
        destination.parent.mkdir(parents=True, exist_ok=True)
        # Preserve common/X/Y event originals through transport. They are
        # immutable and already shared by the native producer.
        key = hashlib.sha256(value).hexdigest() if destination.name == 'events_PRIVATE.json' else None
        if destination.exists():
            if destination.read_bytes() != value: raise ValueError('Changed immutable artifact: '+name)
        else:
            source = shared_events.get(key) if key else None
            if source is not None and not source.is_symlink() and source.is_file():
                try:
                    os.link(source, destination)
                except OSError:
                    pass
                else:
                    dirty.add(destination.parent)
                    continue
            temporary = destination.with_name(destination.name+'.transfer')
            with temporary.open('wb') as output:
                output.write(value); output.flush(); os.fsync(output.fileno())
            temporary.replace(destination)
            dirty.add(destination.parent)
        if key is not None and not destination.is_symlink():
            shared_events.setdefault(key, destination)
        # A replay may have followed an interrupted directory sync.
        dirty.add(destination.parent)
    for directory in sorted(dirty):
        _sync_directory(directory)


def duplicate_original_request(attempt, request):
    """A new-format completion need not publish the controller's request again."""
    if request.get('completion_transport_version') != 'REFERENCE_ORIGINAL_REQUEST_V1':
        return False
    path=Path(attempt)/'ORIGINAL_REQUEST.json'
    if path.is_symlink() or not path.is_file():
        return False
    return path.read_bytes()==(json.dumps(request,default=str,allow_nan=False)+'\n').encode()

def _local_result_identity(info):
    return info.st_dev,info.st_ino,info.st_size,info.st_mtime_ns,info.st_mode


def local_result_digest(files, manifest, *, identities=None):
    """Verify local source bytes and reproduce the *legacy* base64 completion digest.

    Stream groups divisible by three, never build a base64 document in memory.
    Keeping the legacy digest preserves stopped-run recovery/publication.
    """
    if set(files) != set(manifest):
        raise ValueError('Local result manifest does not match completed files')
    return staged_result_digest(files, manifest=manifest, identities=identities)


def staged_result_digest(files, *, manifest=None, identities=None, retained=None):
    """Hash relative paths and bytes in the canonical transfer format, including nested files."""
    digest_state=hashlib.sha256();digest_state.update(b'{')
    for index,name in enumerate(sorted(files)):
        path=Path(files[name])
        proof = retained.get(name) if retained else None
        archived = proof is not None and path == proof.blob
        if archived and manifest is not None:
            raise ValueError('Retained Q3 proof is only supported for accepted transfers')
        before=path.lstat()
        if not stat.S_ISREG(before.st_mode):
            raise ValueError('Expected an ordinary result file: '+name)
        if manifest is not None and (before.st_mode & 0o222 or type(manifest[name].get('size')) is not int
                                     or manifest[name]['size'] != before.st_size):
            raise ValueError('Local result is not finalized: '+name)
        if index:digest_state.update(b',')
        digest_state.update((json.dumps(name)+':"').encode())
        checksum = hashlib.sha256() if manifest is not None or archived else None
        size = 0
        with (proof.open() if archived else path.open('rb')) as stream:
            for block in iter(lambda:stream.read(3*256*1024), b''):
                rpc_remaining()
                if checksum is not None:
                    checksum.update(block)
                size += len(block)
                digest_state.update(base64.b64encode(block))
        digest_state.update(b'"')
        after=path.lstat()
        if (_local_result_identity(before)!=_local_result_identity(after) or before.st_ctime_ns!=after.st_ctime_ns
                or (manifest is not None and checksum.hexdigest()!=manifest[name].get('sha256'))
                or (archived and (size != proof.raw_size or checksum.hexdigest() != proof.sha256))):
            raise ValueError('Local result content differs: '+name)
        if identities is not None:identities[name]=(*_local_result_identity(after),after.st_ctime_ns)
    digest_state.update(b'}')
    return digest_state.hexdigest()


def verified_staged_result(stage, job, completion, *, use_archive=False, provisional=None):
    """Verify the accepted transfer bytes, including legacy diagnostics moved to the job."""
    from .rpe_q3_retention import checked_hexz_transfer, retained_proofs

    retained = retained_proofs(stage, job) if provisional is None else provisional
    if provisional is None and not use_archive and checked_hexz_transfer(stage, job, completion, retained):
        return True
    if stage.resolve() != stage:
        raise ValueError('Previous PBS Q3 transfer path differs')
    files = {}
    for path in stage.rglob('*'):
        if path.is_symlink():
            raise ValueError('Unexpected symlink in accepted Q3 transfer: '+str(path))
        if path.is_file() and path != stage/'REQUEST.json':
            files[path.relative_to(stage).as_posix()] = path
    def checked(retained, *, force=False):
        paths = dict(files)
        for name, proof in retained.items():
            if force or name not in paths:
                paths[name] = proof.blob
        return staged_result_digest(paths, retained=retained)

    try:
        actual = checked(retained, force=use_archive)
    except (FileNotFoundError, ValueError):
        # An ended transfer may have lost raw names while we listed it.
        # The archive must already be published and reproduce the same digest.
        if provisional is not None:
            raise
        updated = retained_proofs(stage, job)
        if updated == retained and (use_archive or not files.keys() & updated.keys()):
            raise
        retained = updated
        use_archive = True
        actual = checked(retained, force=use_archive)
    if actual != completion and provisional is None and not retained:
        # Publication can have retired a raw name before the walk above.
        retained = retained_proofs(stage, job)
        if retained:
            use_archive = True
            actual = checked(retained, force=True)
    if actual != completion:
        from .rpe_saved_layout import DIAGNOSTICS
        previous_count = len(files)
        for name in DIAGNOSTICS-files.keys():
            path = job/name
            if path.is_file() and not path.is_symlink():
                files[name] = path
        if len(files) == previous_count or checked(retained, force=use_archive) != completion:
            return False
    return True


def install_local_result(job, files, manifest, *, identities=None):
    """Install finalized files at trusted owned paths, retaining exact content."""
    job=Path(job);linked_identities={}
    for name,source in files.items():
        rpc_remaining()
        source=Path(source)
        original_identity=identities.get(name) if identities is not None else None
        verified=linked_identities.get(original_identity,original_identity)
        if verified is not None:
            info=source.lstat()
            if (*_local_result_identity(info),info.st_ctime_ns)!=verified:
                raise ValueError('Changed local result during transfer: '+name)
        target=_artifact_destination(job,name)
        target.parent.mkdir(parents=True,exist_ok=True)
        temporary=target.with_name(target.name+'.local-transfer')
        if temporary.relative_to(job).as_posix() in files:
            raise ValueError('Local transfer temporary name collides with a result')
        # The controller's attempt lock excludes another installer. A prior
        # interrupted install can leave exactly this unpublished link/copy.
        if temporary.is_symlink():
            raise ValueError('Symlink in local transfer staging')
        temporary.unlink(missing_ok=True)
        if target.exists() or target.is_symlink():
            if not _same_artifact(source,target):raise ValueError('Changed immutable artifact: '+name)
            continue
        try:
            try:
                os.link(source,temporary)
            except OSError as error:
                if error.errno != errno.EXDEV:raise
                checksum=hashlib.sha256()
                with source.open('rb') as original, temporary.open('xb') as copy:
                    for block in iter(lambda:original.read(1<<20),b''):
                        copy.write(block);checksum.update(block)
                    copy.flush();os.fsync(copy.fileno())
                temporary.chmod(temporary.stat().st_mode & ~0o222)
                if checksum.hexdigest()!=manifest[name]['sha256']:
                    raise ValueError('Changed local result during transfer: '+name)
            else:
                with temporary.open('rb') as stream:
                    if verified is not None:
                        if _local_result_identity(os.fstat(stream.fileno()))!=verified[:-1]:
                            raise ValueError('Changed local result during transfer: '+name)
                    elif hashlib.file_digest(stream,'sha256').hexdigest()!=manifest[name]['sha256']:
                        raise ValueError('Changed local result during transfer: '+name)
                    os.fsync(stream.fileno())
            temporary.replace(target)
            if original_identity is not None and source.samefile(target):
                info=target.lstat()
                linked_identities[original_identity]=(*_local_result_identity(info),info.st_ctime_ns)
            _sync_directory(target.parent)
        finally:
            temporary.unlink(missing_ok=True)


def _same_artifact(source, destination):
    if destination.is_symlink() or not destination.is_file():
        return False
    if source.samefile(destination):
        return True
    if source.stat().st_size != destination.stat().st_size:
        return False
    with source.open('rb') as original, destination.open('rb') as saved:
        return all(block == saved.read(len(block)) for block in iter(lambda: original.read(1 << 20), b''))


def publication_directory_stamp(path):
    info = Path(path).lstat()
    if not stat.S_ISDIR(info.st_mode):
        raise ValueError('Publication directory is not an ordinary directory')
    return [info.st_dev,info.st_ino,info.st_mtime_ns,info.st_ctime_ns]


def publication_directory_unchanged(path, stamp):
    """Compare a saved directory stamp without its client-local device number.

    st_dev of the shared mount differs between PBS nodes (mount order), so a
    receipt saved on one node would never match on another and every accepted
    transfer would be walked again on a new reservation. Inode, mtime and
    ctime come from the server and still change with any entry change.
    """
    return publication_directory_stamp(path)[1:] == list(stamp[1:])


def publish_staged_files(stage, job, *, capture_signature=False, include_request=False):
    """Expose accepted immutable bytes at the job path, with OUTCOME last.

    Optionally capture the directory identities during the existing traversal,
    so a clean first Resume need not walk every staged file again.
    """
    stage, job = Path(stage), Path(job)
    stage_dirs, job_dirs = {}, {'.'}
    linked = capture_signature
    if linked:
        try:stage_dirs['.']=publication_directory_stamp(stage)
        except (OSError,ValueError):linked=False
    sources=[]
    for path in stage.rglob('*'):
        if linked and path.is_dir() and not path.is_symlink():
            try:stage_dirs[path.relative_to(stage).as_posix()]=publication_directory_stamp(path)
            except (OSError,ValueError):linked=False
        if (include_request or path != stage/'REQUEST.json') and (path.is_file() or path.is_symlink()):
            sources.append(path)
    dirty=set()
    for source in sorted(sources, key=lambda path: (path == stage/'OUTCOME.json', path)):
        if source==stage/'OUTCOME.json':
            for directory in sorted(dirty):_sync_directory(directory)
            dirty.clear()
        name = source.relative_to(stage).as_posix()
        if source.is_symlink() or not source.resolve().is_relative_to(stage.resolve()):
            raise ValueError('Unsafe staged artifact path: '+name)
        destination = _artifact_destination(job, name, include_request=include_request)
        destination.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(source, destination)
        except FileExistsError:
            if not _same_artifact(source, destination):
                raise ValueError('Changed immutable artifact: '+name)
            if linked and not source.samefile(destination):linked=False
        except OSError as error:
            if error.errno not in (errno.EXDEV, errno.EOPNOTSUPP, errno.ENOSYS, errno.EMLINK):
                raise
            # Some deployments place jobs on another filesystem. The original
            # atomic installer remains the fallback for that file only.
            install_files(job, {name: base64.b64encode(source.read_bytes())}, include_request=include_request)
            linked=False
        if linked:job_dirs.update(parent.as_posix() for parent in PurePosixPath(name).parents)
        dirty.add(destination.parent)
    for directory in sorted(dirty):_sync_directory(directory)
    if linked:
        try:
            if all(publication_directory_stamp(stage/name)==stamp for name,stamp in stage_dirs.items()):
                return dict(stage=stage_dirs,job={name:publication_directory_stamp(job/name) for name in job_dirs})
        except (OSError,ValueError):pass
    return None


RPC_TIMEOUT_HEADER = 'X-RPE-RPC-Timeout-Ms'
RPC_LANE_LIMITS = {'completion': 36, 'status': 8, 'state': 12, 'dispatch': 8}
RPC_REQUEST_SECONDS = {'/v1/complete': 55, '/v1/poll': 110}
_RPC_REQUEST = ContextVar('rpe_rpc_request', default=None)
_RPC_RETRY_RESPONSE = (b'HTTP/1.0 503 Service Unavailable\r\nConnection: close\r\n'
                       b'Retry-After: 1\r\nContent-Type: application/json\r\n'
                       b'Content-Length: 28\r\n\r\n{"error":"RPC_RETRY","ok":0}')


class RPCDeferred(Exception):
    """The caller may replay the same request using its ordinary identity."""


def rpc_request():
    return _RPC_REQUEST.get()


def rpc_remaining(request=None):
    request = rpc_request() if request is None else request
    return request.remaining() if request is not None else None


def rpc_acquire(lock, timeout=None):
    request = rpc_request()
    if request is None:
        return lock.acquire() if timeout is None else lock.acquire(timeout=timeout)
    stop = None if timeout is None else time.monotonic()+timeout
    while True:
        remaining = request.remaining()
        if stop is not None:
            remaining = min(remaining, max(0., stop-time.monotonic()))
        if lock.acquire(timeout=min(.05, remaining)):
            try:
                request.remaining()
            except RPCDeferred:
                lock.release()
                raise
            return True
        if stop is not None and time.monotonic() >= stop:
            return False


@contextmanager
def rpc_lock(lock):
    rpc_acquire(lock)
    try:
        yield
    finally:
        lock.release()


class RequestDeadline:
    def __init__(self, connection, started, seconds):
        self.started = started
        self.until = started+seconds
        self.connection = connection
        self.poller = select.poll() if hasattr(select, 'poll') else None
        if self.poller is not None:
            self.poller.register(connection, select.POLLIN | select.POLLHUP | select.POLLERR)

    def remaining(self, *, peer=True):
        remaining = self.until-time.monotonic()
        if remaining <= 0:
            raise RPCDeferred('RPC deadline expired')
        if peer and (self.poller.poll(0) if self.poller is not None
                     else select.select([self.connection], [], [], 0)[0]):
            try:
                if not self.connection.recv(1, socket.MSG_PEEK | getattr(socket, 'MSG_DONTWAIT', 0)):
                    raise RPCDeferred('RPC client disconnected')
            except BlockingIOError:
                pass
            except OSError as error:
                raise RPCDeferred('RPC client disconnected') from error
        return remaining


class DeadlineReader(io.RawIOBase):
    """Apply the absolute deadline to every socket read, including headers."""
    def __init__(self, connection, deadline):
        self.connection = connection
        self.deadline = deadline

    def readable(self):
        return True

    def readinto(self, buffer):
        self.connection.settimeout(self.deadline.remaining(peer=False))
        return self.connection.recv_into(buffer)


def rpc_lane(path):
    if path in ('/v1/attempt', '/v1/attempts'):
        return 'status'
    if path == '/v1/state':
        return 'state'
    if path in ('/v1/complete', '/v1/artifacts/missing', '/v1/artifacts/put'):
        return 'completion'
    return 'dispatch'


class Server(ThreadingHTTPServer):
    request_queue_size = 256
    daemon_threads = True
    allow_reuse_address = True
    ingress_limit = 64
    header_seconds = 2

    def __init__(self, address, handler, *, lane_limits=None, request_seconds=None):
        self.lanes = {name: threading.BoundedSemaphore(limit)
                      for name, limit in (RPC_LANE_LIMITS if lane_limits is None else lane_limits).items()}
        self.request_seconds = RPC_REQUEST_SECONDS if request_seconds is None else request_seconds
        self.ingress = selectors.DefaultSelector()
        self.inflight = {}
        super().__init__(address, handler)

    def _reject(self, request):
        try:
            # Best effort on the accept thread. A congested peer cannot make
            # the accept thread wait or consume another handler.
            request.send(_RPC_RETRY_RESPONSE)
        except OSError:
            pass
        self.shutdown_request(request)

    def process_request(self, request, address):
        request.setblocking(False)
        if len(self.ingress.get_map()) >= self.ingress_limit:
            self._reject(request)
            return
        self.ingress.register(request, selectors.EVENT_READ, (address, time.monotonic()))

    def service_actions(self):
        for key, _ in self.ingress.select(0):
            request = key.fileobj
            address, started = key.data
            try:
                data = request.recv(4096, socket.MSG_PEEK)
            except BlockingIOError:
                continue
            except OSError:
                data = b''
            line, newline, _ = data.partition(b'\n')
            if data and not newline and len(data) < 4096:
                continue
            self.ingress.unregister(request)
            if not newline:
                self._reject(request)
                continue
            fields = line.split()
            path = fields[1].decode('ascii', 'replace') if len(fields) == 3 else ''
            gate = self.lanes[rpc_lane(path)]
            if not gate.acquire(blocking=False):
                self._reject(request)
                continue
            self.inflight[request] = gate, RequestDeadline(request, started, self.request_seconds.get(path, 9))
            try:
                super().process_request(request, address)
            except Exception:
                del self.inflight[request]
                gate.release()
                self.handle_error(request, address)
                self.shutdown_request(request)
        now = time.monotonic()
        for key in list(self.ingress.get_map().values()):
            if now-key.data[1] >= self.header_seconds:
                self.ingress.unregister(key.fileobj)
                self._reject(key.fileobj)

    def process_request_thread(self, request, address):
        gate, deadline = self.inflight[request]
        token = _RPC_REQUEST.set(deadline)
        try:
            super().process_request_thread(request, address)
        finally:
            _RPC_REQUEST.reset(token)
            del self.inflight[request]
            gate.release()

    def server_close(self):
        if pending := self.ingress.get_map():
            for key in list(pending.values()):
                self.shutdown_request(key.fileobj)
        self.ingress.close()
        super().server_close()


def serve(executor, bind, port, **limits):
    if bind not in ('127.0.0.1', 'localhost', '::1'):
        raise ValueError('Distributed Q3 RPC must bind loopback; use SSH transport')

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args): pass

        def setup(self):
            super().setup()
            self.rfile.close()
            self.rfile = io.BufferedReader(DeadlineReader(self.connection, rpc_request()))

        def handle(self):
            try:
                super().handle()
            except (OSError, RPCDeferred):
                pass  # socket or request already expired

        def do_POST(self):
            deadline = rpc_request()
            try:
                advertised = self.headers.get(RPC_TIMEOUT_HEADER)
                if advertised and advertised.isdecimal() and len(advertised) <= 9:
                    deadline.until = min(deadline.until, deadline.started+int(advertised)/1000)
                size = int(self.headers.get('Content-Length', '0'))
                if size <= 0:
                    raise ValueError('JSON body required')
                deadline.remaining(peer=False)
                value = json.loads(self.rfile.read(size))
                deadline.remaining()
                result = executor.rpc(self.path, value)
                code = 200
            except (RPCDeferred, TimeoutError) as exc:
                code, result = 503, dict(error='RPC_RETRY', reason=str(exc))
            except Exception as exc:
                busy = (isinstance(exc, sqlite3.OperationalError) and
                        (getattr(exc, 'sqlite_errorcode', 0) or 0) & 255 in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED))
                code = 503 if busy else 409
                result = (dict(error='RPC_RETRY', reason=str(exc)) if busy else
                          dict(error=type(exc).__name__+': '+str(exc)))
            try:
                payload = json.dumps(result, default=str).encode()
                # A poll can exceed the socket buffers. Allow the peer to
                # catch up within the original budget, including encoding.
                remaining = .25 if code == 503 else deadline.remaining(peer=False)
                self.connection.settimeout(remaining if code == 200 and self.path == '/v1/poll'
                                           else min(.25, remaining))
                self.send_response(code)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Length', str(len(payload)))
                if code == 503:
                    self.send_header('Retry-After', '1')
                self.end_headers()
                self.wfile.write(payload)
            except (OSError, RPCDeferred):
                pass

    server = Server((bind, port), Handler, **limits)
    thread = threading.Thread(target=server.serve_forever, kwargs={'poll_interval': .02},
                              name='rpe-q3-rpc', daemon=True)
    thread.start()
    return server, thread
