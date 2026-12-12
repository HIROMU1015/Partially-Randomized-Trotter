"""Lossless packs of selected unique files under one directory of an ended PBS part.

A pack replaces regular, singly linked files below one base directory by a
Zstandard-compressed tar in `<part>/storage-packs/`, described by a JSON
manifest with every member's relative path, size, SHA-256, mode and mtime.
Packs are written and verified in compute-local scratch, published under the
caller's locks, and the originals are removed only after the manifest is
durable. `restore_pack` recreates every original path with its exact bytes,
mode and mtime, verifies each SHA-256, and then retires the pack.

A base directory may hold several packs told apart by a label; worker
attempt records use one labelled pack per group of settled attempts so that
the records of one attempt ID can be found, extracted or restored.

Older readers do not know packs: use them only for parts no live session
reads, and restore before such a part is read again. The one exception is a
running part's launch receipts of settled attempts (`pack_live_attempt_records`),
which no reader opens once the attempt is accepted and transferred.
"""

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import tarfile
import tempfile
import time

from .rpe_pbs_ledger import ledger_path

SCHEMA = 'RPE_PBS_FILE_PACK_V1'
STORE = 'storage-packs'
LEVEL = 10
# Large PF plan, signal/compile input, request and Git index files. Owner and
# progress markers (STATUS/STOP/STARTED/RESULT/...) are never selected, so
# glob-based owner checks still observe an ended candidate's state.
PF_DATA_NAMES = frozenset(('PLAN.json', 'D_PLAN.json', 'PF_SIGNALS.INPUT.json', 'PF_COMPILE.INPUT.json',
                           'CONFIGURATION.json', 'REQUEST.json', 'ORIGINAL_OWNER_REQUEST.json'))
PF_AREAS = ('pf_auto/candidates/*', 'pf_auto/price-recovery/candidates/*',
            'pf_auto/price-recovery/*/candidates/*')
# Worker-local attempt records (assignment, original request, profile, state
# and supervisor receipts) once the job is ACCEPTED and the worker reported the
# attempt TRANSFERRED or SUPERSEDED. Readers that act on unfinished attempts
# (ended hand-off of UNKNOWN attempts, quiescence checks) never select these.
RECORDS = 'worker-attempts:'
RECORD_STATES = frozenset(('TRANSFERRED', 'SUPERSEDED'))
RECORD_REQUIRED = ('ASSIGNMENT.json', 'WORKER_STATE.json')
# Launch receipts of a running part's settled attempts (plan A1). Once the
# queue ACCEPTED the job from this attempt and the worker reported it
# TRANSFERRED, only readers of unfinished, interrupted or UNKNOWN attempts
# open these names. They are never part of a result bundle (the original
# request only when the bundle omitted it), so completion digests do not
# change. Everything else, including what a worker restart reads, stays.
LIVE_RECORDS = 'worker-attempts-live:'
LIVE_RECORD_NAMES = ('ORIGINAL_REQUEST.json', 'SUPERVISOR_LAUNCH.json', 'SUPERVISOR_STARTED.json',
                     'SCIENTIFIC_STARTING.json', 'WORKER_LAUNCH.json', 'PBS_ATTEMPT_OWNER.json')
LIVE_RECORD_AGE_SECONDS = 1800


def _identity(info):
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _regular(path):
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or path.resolve() != path:
        raise ValueError('File pack requires a regular, unaliased path: '+str(path))
    return info


def _sync(directory):
    descriptor = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _key(part, base, label=None):
    relative = base.relative_to(part).as_posix()
    if base.resolve() != base or relative.startswith('..') or relative in ('', '.'):
        raise ValueError('Unexpected file pack base: '+str(base))
    if label is not None and (not isinstance(label, str) or not label or '\0' in label):
        raise ValueError('Unexpected file pack label')
    name = relative if label is None else relative+'\0'+label
    return hashlib.sha256(name.encode()).hexdigest()[:32], relative


def pf_workspace_bases(part):
    """Candidate work areas of an ended PF part, in a stable order."""
    bases = set()
    for pattern in PF_AREAS:
        bases.update(path for path in part.glob(pattern) if path.is_dir() and not path.is_symlink()
                     and re.fullmatch(r'[0-9a-f]{64}', path.name))
    return sorted(bases)


def pf_workspace_files(base, *, minimum=16384):
    """Singly linked PF data files and Git indexes below one candidate area."""
    selected = []
    for directory, folders, files in os.walk(base):
        folders[:] = sorted(name for name in folders if not (Path(directory)/name).is_symlink())
        for name in sorted(files):
            path = Path(directory)/name
            info = path.lstat()
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size < minimum:
                continue
            relative = path.relative_to(base).as_posix()
            if name in PF_DATA_NAMES or relative == '.git/index' or relative.endswith('/.git/index'):
                selected.append(path)
    return selected


def _proof_like(relative):
    from .rpe_q3_retention import ARCHIVE, NAMES
    parts = relative.split('/')
    return parts[-1] in NAMES or parts[-1].endswith(('.gz', '.zst', '.hexz')) or ARCHIVE in parts


def worker_record_attempts(part, *, exclude=()):
    """[(job_id, attempt_id, files)] of settled attempts whose worker-only records can be packed."""
    from .rpe_pbs_ended_handoff import ledger
    worker = part/'worker'
    if not worker.is_dir() or worker.is_symlink():
        return []
    with ledger(part) as db:
        accepted = {row['job_id'] for row in db.execute("SELECT job_id FROM jobs WHERE state='ACCEPTED'")}
    selected = []
    for job in sorted(worker.iterdir()):
        if not re.fullmatch(r'[a-f0-9]{20}', job.name) or job.name not in accepted or job.is_symlink():
            continue
        for attempt in sorted(job.iterdir()):
            if (not re.fullmatch(r'[a-f0-9]{32}', attempt.name) or attempt.is_symlink() or not attempt.is_dir()
                    or (job.name, attempt.name) in exclude):
                continue
            workspace = attempt/'workspace'
            if workspace.exists() or workspace.is_symlink():
                continue  # Ended-RUN source sharing still reads this attempt's state and assignment.
            try:
                state = json.loads((attempt/'WORKER_STATE.json').read_bytes()).get('state')
            except (OSError, ValueError, AttributeError):
                continue
            if state not in RECORD_STATES:
                continue
            files = []
            # Records sit in the attempt directory and its per-job subdirectory;
            # workspaces, Git trees, artifacts and proof archives are not records.
            for directory in (attempt, attempt/job.name):
                if directory.is_symlink() or not directory.is_dir():
                    continue
                for path in sorted(directory.iterdir()):
                    info = path.lstat()
                    if (stat.S_ISREG(info.st_mode) and info.st_nlink == 1 and info.st_blocks
                            and not _proof_like(path.relative_to(attempt).as_posix())):
                        files.append(path)
            # The assignment and its state stay together for the readers that glob them.
            if all(attempt/name in files for name in RECORD_REQUIRED):
                selected.append((job.name, attempt.name, files))
    return selected


def worker_record_batches(part, *, attempts=256, exclude=()):
    """[(label, files)] grouping settled attempts; the label names the first attempt."""
    selected = worker_record_attempts(part, exclude=exclude)
    batches = []
    for offset in range(0, len(selected), attempts):
        group = selected[offset:offset+attempts]
        batches.append((RECORDS+group[0][0]+'/'+group[0][1], [path for *_, files in group for path in files]))
    return batches


def packed_attempts(data):
    """(job_id, attempt_id) pairs whose records an ended-part pack holds; never selected again."""
    if not str(data.get('label', '')).startswith(RECORDS):
        return set()
    return {tuple(member['path'].split('/')[:2]) for member in data['members']}


def held_attempts(data):
    """(job_id, attempt_id) pairs with records in an ended-part or a running-part pack.

    A running-part pack holds only launch receipts, so the ended-part pack
    still takes the remaining records of the same attempts.
    """
    if not str(data.get('label', '')).startswith((RECORDS, LIVE_RECORDS)):
        return set()
    return {tuple(member['path'].split('/')[:2]) for member in data['members']}


def local_live_owner(part):
    """True when the running part's controller is a process of this host.

    The part queue is SQLite in WAL mode: another host must not open it over
    the shared filesystem, since the WAL index does not work across hosts.
    Parts of one RUN can be run by controllers on different nodes. The
    controller's pid comes from the plain `distributed/ENDPOINT.json`; it is
    this host's only if that local process names the part in its arguments.
    """
    try:
        pid = json.loads((part/'distributed/ENDPOINT.json').read_bytes()).get('pid')
        if type(pid) is not int or pid <= 0:
            return False
        arguments = Path(f'/proc/{pid}/cmdline').read_bytes().split(b'\0')
    except (OSError, ValueError, AttributeError):
        return False
    names = {os.fsencode(str(part)), os.fsencode(str(Path(part).resolve()))}
    return any(argument == name or argument.startswith(name+b'/') for argument in arguments for name in names)


def _live_queue(part):
    """{job_id: attempt_id} of ACCEPTED jobs, read from the running part's queue without blocking it.

    Only for a part whose controller runs on this host (`local_live_owner`).
    """
    import sqlite3
    from contextlib import closing

    queue = ledger_path(part, write=False)
    if not queue.is_file() or queue.is_symlink():
        return {}
    with closing(sqlite3.connect(queue.resolve().as_uri()+'?mode=ro', uri=True, timeout=10)) as db:
        return dict(db.execute("SELECT job_id, attempt_id FROM jobs WHERE state='ACCEPTED'").fetchall())


def _live_record_files(attempt):
    """Present, singly linked launch receipts of one attempt directory."""
    files = []
    for name in LIVE_RECORD_NAMES:
        path = attempt/name
        try:
            info = path.lstat()
        except FileNotFoundError:
            continue
        if stat.S_ISREG(info.st_mode) and info.st_nlink == 1:
            files.append(path)
    return files


def _live_record_attempt(worker, job, attempt_id, done, now, min_age):
    """(job_id, attempt_id, files) of one accepted attempt, or None; see `live_record_attempts`."""
    from .rpe_q3_coordinator import duplicate_original_request

    if (job, attempt_id) in done:
        return None
    if (not isinstance(attempt_id, str) or not re.fullmatch(r'[a-f0-9]{20}', job)
            or not re.fullmatch(r'[a-f0-9]{32}', attempt_id)):
        return None
    attempt = worker/job/attempt_id
    try:
        if not stat.S_ISDIR(attempt.lstat().st_mode) or not stat.S_ISDIR((worker/job).lstat().st_mode):
            return None
    except OSError:
        return None
    workspace = attempt/'workspace'
    if workspace.exists() or workspace.is_symlink():
        return None  # Source sharing still reads this attempt.
    files = _live_record_files(attempt)
    if not files:
        done.add((job, attempt_id))
        return None
    try:
        marker = attempt/'WORKER_STATE.json'
        info = marker.lstat()
        if not stat.S_ISREG(info.st_mode) or now-info.st_mtime < min_age:
            return None
        if json.loads(marker.read_bytes()).get('state') != 'TRANSFERRED':
            return None
        assignment = json.loads((attempt/'ASSIGNMENT.json').read_bytes())
    except (OSError, ValueError, AttributeError):
        return None
    if not isinstance(assignment, dict) or (assignment.get('job_id'), assignment.get('attempt_id')) != (
            job, attempt_id):
        done.add((job, attempt_id))
        return None
    original = attempt/'ORIGINAL_REQUEST.json'
    if original in files and not duplicate_original_request(attempt, assignment.get('request') or {}):
        files.remove(original)  # The completion bundle may hold this request.
    if not files:
        done.add((job, attempt_id))
        return None
    return job, attempt_id, files


def _live_record_candidates(part, done, now, min_age, accepted=None):
    worker = part/'worker'
    if not worker.is_dir() or worker.is_symlink():
        return
    if accepted is None:
        if not local_live_owner(part):
            return  # Another host runs this part: its queue is not read from here.
        accepted = _live_queue(part)
    for job, attempt_id in sorted(accepted.items()):
        selected = _live_record_attempt(worker, job, attempt_id, done, now, min_age)
        if selected is not None:
            yield selected


def live_record_attempts(part, *, done=None, now=None, min_age=LIVE_RECORD_AGE_SECONDS, limit=None):
    """[(job_id, attempt_id, files)] of a running part's settled attempts with launch receipts to pack.

    Selected: the queue ACCEPTED the job from exactly this attempt, the worker
    state is TRANSFERRED and older than `min_age`, and no workspace remains.
    `done` (a set kept by the caller) skips attempts already seen without
    receipts; attempts found so are added to it. At most `limit` attempts.
    Empty unless this host runs the part's controller (`local_live_owner`).
    """
    done = set() if done is None else done
    now = time.time() if now is None else now
    selected = []
    if limit is not None and limit <= 0:
        return selected
    for item in _live_record_candidates(part, done, now, min_age):
        selected.append(item)
        if limit is not None and len(selected) >= limit:
            break
    return selected


def pack_live_attempt_records(part, scratch, *, state, stop=lambda: False, attempts=256, now=None,
                              min_age=LIVE_RECORD_AGE_SECONDS):
    """Pack launch receipts of a running part's settled attempts in whole groups; returns counts.

    Use under the molecule's STORAGE_COPY_RECLAIM.lock, from the storage
    maintenance thread. The part's owner keeps running: every group is
    verified in `scratch` and the originals are removed only while they keep
    their packed identity. `state` is kept by the caller across passes. The
    queue is read once per call, and only when this host runs the part's
    controller (`local_live_owner`); other parts of the RUN are left to the
    storage maintenance of their own host. A group smaller than `attempts`
    waits; the ended-part pack takes the rest.
    """
    counts = dict(packed=0, attempts=0, files=0, finished=0, failures=0, reclaimed_bytes=0, retained_bytes=0)
    if not state.get('finished'):
        # Complete a publication that an earlier process left half done.
        for manifest in manifests(part):
            if stop():
                return counts
            data, _, _ = read_manifest(part, manifest)
            if str(data.get('label', '')).startswith(LIVE_RECORDS):
                reclaimed = finish_pack(part, manifest)
                counts['finished'] += 1 if reclaimed else 0
                counts['reclaimed_bytes'] += reclaimed
        state['finished'] = True
    if not local_live_owner(part):
        counts['not_local'] = 1  # Its own host's storage maintenance packs it.
        return counts
    done = state.setdefault('done', set())
    now = time.time() if now is None else now
    group = []
    for item in _live_record_candidates(part, done, now, min_age, accepted=_live_queue(part)):
        if stop():
            break
        group.append(item)
        if len(group) < attempts:
            continue
        selected, group = group, []
        job, attempt_id, _ = selected[0]
        directory = Path(scratch)/f'{job}-{attempt_id}'
        directory.mkdir()
        try:
            prepared = prepare_pack(part, part/'worker', [path for *_, files in selected for path in files],
                                    directory, label=LIVE_RECORDS+job+'/'+attempt_id)
            if prepared is None:
                break  # Not worth a pack.
            reclaimed, retained = publish_pack(part, prepared)
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            # This process leaves the group alone; the next one tries it again.
            counts['failures'] += 1
            counts['error'] = f'{type(error).__name__}: {str(error)[:200]}'
            done.update((job, attempt_id) for job, attempt_id, _ in selected)
            continue
        finally:
            shutil.rmtree(directory, ignore_errors=True)
        counts['packed'] += 1
        counts['attempts'] += len(selected)
        counts['files'] += len(prepared['members'])
        counts['reclaimed_bytes'] += reclaimed
        counts['retained_bytes'] += retained
    return counts


class _Hashing:
    def __init__(self, stream):
        self.stream = stream
        self.sha = hashlib.sha256()
        self.size = 0

    def read(self, size=-1):
        data = self.stream.read(size)
        self.sha.update(data)
        self.size += len(data)
        return data


def _manifest(store, key):
    return store/(key+'.json'), store/(key+'.tar.zst')


def _check_members(archive, members):
    """Stream the compressed tar and require exactly the recorded member bytes."""
    expected = {member['path']: member for member in members}
    seen = set()
    process = subprocess.Popen(['zstd', '-qdc', '--', str(archive)], stdout=subprocess.PIPE)
    try:
        with tarfile.open(fileobj=process.stdout, mode='r|') as tar:
            for info in tar:
                member = expected.get(info.name)
                if member is None or info.name in seen or not info.isreg() or info.size != member['size']:
                    raise ValueError('Unexpected member in file pack: '+info.name)
                stream = _Hashing(tar.extractfile(info))
                while stream.read(1024**2):
                    pass
                if stream.sha.hexdigest() != member['sha256']:
                    raise ValueError('File pack member differs: '+info.name)
                seen.add(info.name)
    finally:
        process.stdout.close()
        if process.wait(timeout=600) != 0:
            raise ValueError('Cannot decode file pack '+str(archive))
    if seen != expected.keys():
        raise ValueError('File pack is incomplete: '+str(archive))


def prepare_pack(part, base, files, scratch, *, level=LEVEL, label=None):
    """Write and verify one pack in compute-local scratch; nothing shared changes."""
    key, relative = _key(part, base, label)
    if not files:
        return None
    members, identities, allocated = [], {}, 0
    plain = scratch/(key+'.tar')
    with tarfile.open(plain, 'x', format=tarfile.PAX_FORMAT) as tar:
        for path in files:
            name = path.relative_to(base).as_posix()
            before = _regular(path)
            if before.st_nlink != 1:
                raise ValueError('File pack member has other links: '+str(path))
            info = tarfile.TarInfo(name)
            info.size, info.mode, info.mtime = before.st_size, stat.S_IMODE(before.st_mode), before.st_mtime
            with path.open('rb') as original:
                stream = _Hashing(original)
                tar.addfile(info, stream)
            if _identity(_regular(path)) != _identity(before) or stream.size != before.st_size:
                raise ValueError('File changed while packing: '+str(path))
            members.append(dict(path=name, size=before.st_size, sha256=stream.sha.hexdigest(),
                                mode=stat.S_IMODE(before.st_mode), mtime_ns=before.st_mtime_ns))
            identities[name] = _identity(before)
            allocated += before.st_blocks*512
    archive = scratch/(key+'.tar.zst')
    subprocess.run(['zstd', '-q', f'-{level}', '--check', '-o', str(archive), '--', str(plain)],
                   check=True, timeout=1800)
    plain.unlink()
    if archive.stat().st_size + 8192 >= allocated:
        return None  # Not worth a pack plus manifest.
    _check_members(archive, members)
    with archive.open('rb') as stream:
        archive_sha = hashlib.file_digest(stream, 'sha256').hexdigest()
    return dict(key=key, base=relative, label=label, members=members, identities=identities, archive=archive,
                archive_sha256=archive_sha, level=level, allocated=allocated)


def publish_pack(part, prepared):
    """Use under the ended part's locks. Returns (reclaimed bytes, retained bytes)."""
    from .rpe_q3_coordinator import atomic_json

    base = part/prepared['base']
    label = prepared.get('label')
    if _key(part, base, label)[0] != prepared['key']:
        raise ValueError('Unexpected file pack key')
    store = part/STORE
    store.mkdir(mode=0o700, exist_ok=True)
    if store.resolve() != store:
        raise ValueError('Unexpected file pack store')
    manifest, archive = _manifest(store, prepared['key'])
    if manifest.exists() or manifest.is_symlink():
        raise ValueError('Directory already has a file pack: '+prepared['base'])
    for member in prepared['members']:
        info = _regular(base/member['path'])
        if _identity(info) != prepared['identities'][member['path']] or info.st_nlink != 1:
            raise ValueError('File changed before pack publication: '+member['path'])
    with tempfile.NamedTemporaryFile(dir=store, prefix='.pack-') as output:
        with prepared['archive'].open('rb') as local:
            shutil.copyfileobj(local, output, length=1024**2)
        output.flush()
        os.fsync(output.fileno())
        output.seek(0)
        if hashlib.file_digest(output, 'sha256').hexdigest() != prepared['archive_sha256']:
            raise ValueError('Published file pack differs from the verified pack')
        # Without a manifest an existing archive is an unpublished leftover.
        archive.unlink(missing_ok=True)
        os.link(output.name, archive)
    _sync(store)
    _sync(part)
    atomic_json(manifest, dict(schema=SCHEMA, base=prepared['base'], **({} if label is None else dict(label=label)),
                               archive=archive.name, archive_sha256=prepared['archive_sha256'],
                               zstd_level=prepared['level'], members=prepared['members']))
    reclaimed = finish_pack(part, manifest, identities=prepared['identities'])
    return reclaimed, archive.stat().st_blocks*512 + manifest.stat().st_blocks*512


def read_manifest(part, manifest):
    data = json.loads(manifest.read_bytes())
    if (not isinstance(data, dict) or data.get('schema') != SCHEMA or not isinstance(data.get('members'), list)
            or not data['members'] or not isinstance(data.get('base'), str)):
        raise ValueError('Invalid file pack manifest: '+str(manifest))
    base = part/data['base']
    key, _ = _key(part, base, data.get('label'))
    if manifest != _manifest(part/STORE, key)[0] or data.get('archive') != key+'.tar.zst':
        raise ValueError('File pack manifest does not match its directory: '+str(manifest))
    for member in data['members']:
        name = member.get('path') if isinstance(member, dict) else None
        if (not isinstance(name, str) or Path(name).is_absolute() or '..' in Path(name).parts
                or not re.fullmatch(r'[a-f0-9]{64}', str(member.get('sha256')))
                or type(member.get('size')) is not int or type(member.get('mode')) is not int
                or type(member.get('mtime_ns')) is not int):
            raise ValueError('Invalid file pack member in '+str(manifest))
    return data, base, part/STORE/data['archive']


def _digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def finish_pack(part, manifest, *, identities=None):
    """Remove originals that a durable manifest already holds (also after an interruption).

    An original is removed only if it still has the packed identity, or (when
    finishing an interrupted publication) its bytes match the recorded SHA-256.
    """
    data, base, _ = read_manifest(part, manifest)
    identities = identities or {}
    reclaimed, parents = 0, set()
    for member in data['members']:
        path = base/member['path']
        try:
            info = _regular(path)
        except FileNotFoundError:
            continue
        if info.st_nlink != 1 or info.st_size != member['size'] or (
                _identity(info) != identities.get(member['path']) and _digest(path) != member['sha256']):
            raise ValueError('Original differs from its file pack: '+str(path))
        reclaimed += info.st_blocks*512
        path.unlink()
        parents.add(path.parent)
    for parent in sorted(parents):
        _sync(parent)
    return reclaimed


def restore_pack(part, manifest):
    """Recreate every member at its original path, verified, then retire the pack."""
    data, base, archive = read_manifest(part, manifest)
    members = {member['path']: member for member in data['members']}
    present = {}
    for name, member in members.items():
        path = base/name
        if path.exists() or path.is_symlink():
            _regular(path)
            if _digest(path) != member['sha256']:
                raise ValueError('Existing file differs from its file pack: '+str(path))
            present[name] = path
    restored, parents = 0, set()
    if len(present) != len(members):
        if _digest(archive) != data['archive_sha256']:
            raise ValueError('File pack archive differs from its manifest: '+str(archive))
        process = subprocess.Popen(['zstd', '-qdc', '--', str(archive)], stdout=subprocess.PIPE)
        try:
            with tarfile.open(fileobj=process.stdout, mode='r|') as tar:
                for info in tar:
                    member = members.get(info.name)
                    if member is None or not info.isreg():
                        raise ValueError('Unexpected member in file pack: '+info.name)
                    if info.name in present:
                        continue
                    target = base/info.name
                    if target.parent.resolve() != target.parent or not target.parent.is_relative_to(base):
                        raise ValueError('Unexpected file pack restore path: '+str(target))
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with tempfile.NamedTemporaryFile(dir=target.parent, prefix='.pack-restore-') as output:
                        stream = _Hashing(tar.extractfile(info))
                        while chunk := stream.read(1024**2):
                            output.write(chunk)
                        if (stream.size, stream.sha.hexdigest()) != (member['size'], member['sha256']):
                            raise ValueError('Restored file differs from its file pack: '+str(target))
                        os.fchmod(output.fileno(), member['mode'])
                        output.flush()
                        os.fsync(output.fileno())
                        os.utime(output.fileno(), ns=(member['mtime_ns'], member['mtime_ns']))
                        os.link(output.name, target)
                    present[info.name] = target
                    parents.add(target.parent)
                    restored += 1
        finally:
            process.stdout.close()
            if process.wait(timeout=600) != 0:
                raise ValueError('Cannot decode file pack '+str(archive))
    if present.keys() != members.keys():
        raise ValueError('File pack did not restore every member: '+str(manifest))
    for parent in sorted(parents):
        _sync(parent)
    manifest.unlink()
    _sync(manifest.parent)
    archive.unlink(missing_ok=True)
    _sync(manifest.parent)
    return restored


def extract_attempt_records(part, attempt_id, destination):
    """Copy one attempt's packed worker records to destination/<job>/<attempt>/, verified.

    The part is only read, so this needs no locks and works while packs stay in place.
    Records may sit in a running-part pack and an ended-part pack.
    Returns (manifests, written paths).
    """
    found, written = [], []
    for manifest in manifests(part):
        data, _, archive = read_manifest(part, manifest)
        jobs = [job for job, attempt in held_attempts(data) if attempt == attempt_id]
        if not jobs:
            continue
        prefix = jobs[0]+'/'+attempt_id+'/'
        members = {member['path']: member for member in data['members'] if member['path'].startswith(prefix)}
        if _digest(archive) != data['archive_sha256']:
            raise ValueError('File pack archive differs from its manifest: '+str(archive))
        start = len(written)
        process = subprocess.Popen(['zstd', '-qdc', '--', str(archive)], stdout=subprocess.PIPE)
        try:
            with tarfile.open(fileobj=process.stdout, mode='r|') as tar:
                for info in tar:
                    member = members.get(info.name)
                    if member is None:
                        continue
                    target = Path(destination)/info.name
                    target.parent.mkdir(parents=True, exist_ok=True)
                    if target in written:
                        # An interrupted publication can leave one record in two packs.
                        if _digest(target) != member['sha256']:
                            raise ValueError('Packed copies of one record differ: '+info.name)
                        start -= 1
                        continue
                    with target.open('xb') as output:
                        stream = _Hashing(tar.extractfile(info))
                        while chunk := stream.read(1024**2):
                            output.write(chunk)
                    if (stream.size, stream.sha.hexdigest()) != (member['size'], member['sha256']):
                        raise ValueError('Extracted record differs from its file pack: '+info.name)
                    os.chmod(target, member['mode'])
                    os.utime(target, ns=(member['mtime_ns'], member['mtime_ns']))
                    written.append(target)
        finally:
            process.stdout.close()
            if process.wait(timeout=600) != 0:
                raise ValueError('Cannot decode file pack '+str(archive))
        if len(written)-start != len(members):
            raise ValueError('File pack is missing records of attempt '+attempt_id)
        found.append(manifest)
    if not found:
        raise FileNotFoundError('No worker-record pack holds attempt '+attempt_id)
    return found, written


def manifests(part):
    store = part/STORE
    return sorted(store.glob('*.json')) if store.is_dir() else []
