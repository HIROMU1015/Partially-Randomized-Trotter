"""Lossless storage for PBS Q3 proofs."""

from contextlib import contextmanager
from dataclasses import dataclass, replace
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import tempfile
import zlib

from .rpe_q3_evidence import SIDECARS

LEGACY_RESULTS = frozenset(('RESULT.json', 'HCHAIN_RESULT.json'))
RESULTS = LEGACY_RESULTS | {'FINITE_SUPPORT.json'}
NAMES = RESULTS | SIDECARS
ARCHIVE = 'q3-proof-archive'
SINGLE = 'RPE_Q3_PROOF_GZIP_V1'
MULTIPLE = 'RPE_Q3_PROOF_GZIP_V2'
ZSTD = 'RPE_Q3_PROOF_ZSTD_V1'
ZSTD_LEGACY_GZIP = 'RPE_Q3_PROOF_ZSTD_LEGACY_GZIP_V1'
ZSTD_ENCODINGS = (ZSTD, ZSTD_LEGACY_GZIP)
GZIP_RESULTS = frozenset(name + '.gz' for name in RESULTS)


@dataclass(frozen=True)
class RetainedProof:
    marker: Path
    blob: Path
    name: str
    raw_size: int
    sha256: str
    mode: int
    paths: tuple
    encoding: str = SINGLE
    gzip_header: bytes | None = None

    @contextmanager
    def open(self):
        """Report truncated or invalid compressed data as a proof read error."""
        if self.encoding in ZSTD_ENCODINGS:
            with tempfile.SpooledTemporaryFile(max_size=8 * 1024**2) as original:
                with tempfile.TemporaryFile() as decoded:
                    try:
                        subprocess.run(['zstd', '-qdc', '--', str(self.blob)],
                                       stdout=decoded, check=True, timeout=120)
                    except subprocess.SubprocessError as error:
                        raise OSError(f'Cannot decode retained Q3 proof {self.blob}') from error
                    decoded.seek(0)
                    # GZIP_JSON_V1 used this recipe. Publication checks that
                    # this reproduces the original gzip bytes, not just JSON.
                    with gzip.GzipFile(fileobj=original, filename='', mode='wb',
                                       mtime=0, compresslevel=3) as packed:
                        shutil.copyfileobj(decoded, packed, length=1024**2)
                        if self.encoding == ZSTD:
                            packed.flush()
                    if self.gzip_header is not None:
                        original.seek(0)
                        original.write(self.gzip_header)
                original.seek(0)
                yield original
            return
        try:
            with gzip.open(self.blob, 'rb') as stream:
                yield stream
        except (EOFError, zlib.error) as error:
            raise gzip.BadGzipFile(f'Cannot read retained Q3 proof {self.blob}: {error}') from error


def _layout(stage, job):
    if len(stage.parents) < 4 or len(job.parents) < 2:
        return None
    part = stage.parents[3]
    jid, attempt = stage.parent.name, stage.name
    if (stage.parent.parent != part/'distributed/transfers'
            or job.parent.parent != part/'jobs' or job.name != jid
            or not re.fullmatch(r'[a-f0-9]{20}', jid)
            or not re.fullmatch(r'[a-f0-9]{32}', attempt)):
        return None
    return part, jid, attempt, part/ARCHIVE/jid/(attempt+'.json')


def _proof_paths(stage, job, layout, name, *, zstd=False):
    part, jid, attempt, _ = layout
    relative = Path(name)
    if relative.name not in (GZIP_RESULTS if zstd else NAMES) or relative.as_posix() != name or relative not in (
            Path(relative.name), Path(jid)/relative.name):
        raise ValueError('Unexpected retained Q3 proof name')
    return tuple(base/relative for base in (stage, job, part/'worker'/jid/attempt))


def _regular(path):
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or path.resolve() != path:
        raise ValueError('Retained Q3 proof requires a regular, unaliased path')
    return info


def _blob_path(marker, name):
    basename = Path(name).name
    return marker.with_suffix('.gz' if basename in RESULTS else '.' + basename + '.gz')


def _legacy_gzip_header(header):
    # The fixed PF writers used a single member, with no optional header
    # fields. Only the standard ten bytes can be restored this way.
    return len(header) == 10 and header[:4] == b'\x1f\x8b\x08\x00'


def retained_proofs(stage, job):
    """Return retained members by their original transfer-relative names."""
    stage, job = Path(stage), Path(job)
    layout = _layout(stage, job)
    if layout is None:
        return {}
    _, _, _, marker = layout
    if not marker.exists() and not marker.is_symlink():
        return {}
    _regular(marker)
    data = json.loads(marker.read_bytes())
    if not isinstance(data, dict) or data.get('method') != job.parent.name:
        raise ValueError('Invalid retained Q3 proof record')
    schema = data.get('schema')
    zstd = schema in ZSTD_ENCODINGS
    entries = [data] if schema == SINGLE or zstd else data.get('files') if schema == MULTIPLE else None
    if not isinstance(entries, list) or not entries:
        raise ValueError('Invalid retained Q3 proof record')
    proofs = {}
    blobs = set()
    parents = set()
    for entry in entries:
        if (not isinstance(entry, dict) or not isinstance(entry.get('name'), str)
                or not isinstance(entry.get('sha256'), str) or not re.fullmatch(r'[a-f0-9]{64}', entry['sha256'])
                or type(entry.get('size')) is not int or entry['size'] < 1
                or type(entry.get('mode')) is not int or not 0 <= entry['mode'] <= 0o7777):
            raise ValueError('Invalid retained Q3 proof member')
        name = entry['name']
        paths = _proof_paths(stage, job, layout, name, zstd=zstd)
        blob = marker.with_suffix('.zst') if zstd else _blob_path(marker, name)
        header = None
        if schema == ZSTD_LEGACY_GZIP:
            encoded = entry.get('gzip_header')
            if not isinstance(encoded, str) or not re.fullmatch(r'[a-f0-9]{20}', encoded):
                raise ValueError('Invalid retained legacy gzip header')
            header = bytes.fromhex(encoded)
            if not _legacy_gzip_header(header):
                raise ValueError('Invalid retained legacy gzip header')
        parents.add(Path(name).parent)
        if blob in blobs or len(parents) != 1 or (schema == SINGLE and Path(name).name not in LEGACY_RESULTS):
            raise ValueError('Unexpected members in retained Q3 proof record')
        _regular(blob)
        blobs.add(blob)
        proofs[name] = RetainedProof(marker, blob, name, entry['size'], entry['sha256'], entry['mode'], paths,
                                     encoding=schema if zstd else SINGLE, gzip_header=header)
    return proofs


def _identity(info):
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _digest(open_stream):
    with open_stream() as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def _publish_compressed(source, blob, *, verify=False):
    from .rpe_q3_coordinator import _sync_directory

    before = _regular(source)
    sha = hashlib.sha256()
    with tempfile.NamedTemporaryFile(dir=blob.parent, prefix='.q3-', delete=False) as output:
        tmp = Path(output.name)
        try:
            with source.open('rb') as original, gzip.GzipFile(
                    fileobj=output, filename='', mode='wb', mtime=0, compresslevel=3) as packed:
                for chunk in iter(lambda: original.read(1024**2), b''):
                    sha.update(chunk)
                    packed.write(chunk)
            output.flush()
            os.fsync(output.fileno())
            if _identity(_regular(source)) != _identity(before):
                raise ValueError('Q3 proof changed during compression')
            if tmp.stat().st_blocks >= before.st_blocks:
                compressed_size = output.tell()
                if compressed_size >= before.st_blocks * 512:
                    return None
                # Some shared filesystems retain speculative allocation past
                # EOF. Force a size change on the closed gzip before measuring.
                output.close()
                with tmp.open('r+b') as staged:
                    os.ftruncate(staged.fileno(), compressed_size + 1)
                    os.fsync(staged.fileno())
                    os.ftruncate(staged.fileno(), compressed_size)
                    os.fsync(staged.fileno())
                if tmp.stat().st_blocks >= before.st_blocks:
                    return None
            if verify:
                try:
                    packed_sha = _digest(lambda: gzip.open(tmp, 'rb'))
                except (EOFError, zlib.error) as error:
                    raise ValueError('Cannot verify compressed Q3 proof') from error
                if packed_sha != sha.hexdigest():
                    raise ValueError('Compressed Q3 proof differs from the original')
                os.link(tmp, blob)
            else:
                os.replace(tmp, blob)
            _sync_directory(blob.parent)
        finally:
            tmp.unlink(missing_ok=True)
    return sha.hexdigest(), before


def compress_collected_proof(folder):
    """Pack a private proof after collection, before computing its transfer digest."""
    from .rpe_q3_coordinator import _sync_directory

    raw = [folder/name for name in ('RESULT.json', 'FINITE_SUPPORT.json')
           if (folder/name).is_file()]
    if len(raw) != 1:
        return False
    source, = raw
    blob = source.with_suffix(source.suffix + '.gz')
    if _regular(source).st_nlink != 1 or blob.exists() or blob.is_symlink():
        return False
    packed = _publish_compressed(source, blob, verify=True)
    if packed is None:
        return False
    current = _regular(source)
    if current.st_nlink != 1 or _identity(current) != _identity(packed[1]):
        raise ValueError('Collected Q3 proof changed before retirement')
    source.unlink()
    _sync_directory(folder)
    return True


def _retire_raw(proof, compressed_identity):
    from .rpe_q3_coordinator import _sync_directory

    present = [path for path in proof.paths if path.exists() or path.is_symlink()]
    if not present:
        return 0
    facts = [_regular(path) for path in present]
    identity = _identity(facts[0])
    same_raw = (identity == compressed_identity if compressed_identity is not None else
                _digest(lambda: present[0].open('rb')) == proof.sha256)
    if (len({_identity(info) for info in facts}) != 1 or facts[0].st_nlink != len(present)
            or not same_raw or _identity(_regular(present[0])) != identity):
        raise ValueError('Existing links differ from the retained Q3 proof')
    for i, path in enumerate(present):
        info = _regular(path)
        if (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns) != identity[:4] or (
                info.st_nlink != len(present)-i):
            raise ValueError('Q3 proof changed before retirement')
        path.unlink()
        _sync_directory(path.parent)
    return facts[0].st_blocks*512


def archive_accepted_proof(stage, job, completion):
    """Use only under the ended part lock, after matching its accepted owner."""
    from .rpe_q3_coordinator import atomic_json, verified_staged_result

    stage, job = Path(stage), Path(job)
    layout = _layout(stage, job)
    if layout is None:
        raise ValueError('Unexpected accepted Q3 stage')
    _, jid, _, marker = layout
    proofs = retained_proofs(stage, job)
    if any(proof.encoding in ZSTD_ENCODINGS for proof in proofs.values()):
        return 0  # The optional colder tier has its own publication path.
    main = {Path(name) for name in proofs if Path(name).name in RESULTS}
    main.update(path.relative_to(stage) for base in (stage, stage/jid) for name in RESULTS
                if (path := base/name).is_file() and not path.is_symlink())
    if len(main) > 1:
        raise ValueError('Expected one Q3 proof in the accepted transfer')
    new = {}
    if main:
        result = next(iter(main))
        if any(Path(name).parent != result.parent for name in proofs):
            raise ValueError('Retained Q3 proof members have a different result directory')
        names = {result.as_posix()}
        if result.name == 'RESULT.json':
            names.update((result.parent/name).as_posix() for name in SIDECARS)
        for name in sorted(names - proofs.keys()):
            paths = _proof_paths(stage, job, layout, name)
            if not paths[0].exists() and not paths[0].is_symlink():
                continue
            facts = [_regular(path) for path in paths]
            if len({_identity(info) for info in facts}) != 1 or facts[0].st_nlink != len(paths):
                raise ValueError('Q3 proof links extend outside the verified archive scope')
            new[name] = paths
    if not new and not any(p.exists() or p.is_symlink() for proof in proofs.values() for p in proof.paths):
        return 0

    compressed_identities = {}
    if new:
        marker.parent.mkdir(parents=True, exist_ok=True)
        if marker.parent.resolve() != marker.parent:
            raise ValueError('Unexpected Q3 archive destination')
        for name, paths in new.items():
            blob = _blob_path(marker, name)
            compressed = _publish_compressed(paths[0], blob)
            if compressed is None:
                continue
            sha, info = compressed
            compressed_identities[name] = _identity(info)
            proofs[name] = RetainedProof(marker, blob, name, info.st_size, sha, stat.S_IMODE(info.st_mode), paths)
    if not proofs:
        return 0
    if not verified_staged_result(stage, job, completion, use_archive=True, provisional=proofs):
        raise ValueError('Archived Q3 proof does not match the accepted transfer')
    if compressed_identities:
        members = [dict(name=proof.name, size=proof.raw_size, sha256=proof.sha256, mode=proof.mode)
                   for proof in proofs.values()]
        single = len(members) == 1 and Path(members[0]['name']).name in LEGACY_RESULTS
        atomic_json(marker, dict(schema=SINGLE if single else MULTIPLE, method=job.parent.name,
                                 **(members[0] if single else {'files': members})))
    return sum(_retire_raw(proof, compressed_identities.get(name)) for name, proof in proofs.items())


def prepare_zstd_proof(stage, job, completion, temporary):
    """Build and verify one independently readable frame in compute-local scratch."""
    from .rpe_q3_coordinator import verified_staged_result

    layout = _layout(stage, job)
    if layout is None:
        raise ValueError('Unexpected accepted Q3 stage')
    _, jid, _, marker = layout
    old = retained_proofs(stage, job)
    if old:
        proof = next(iter(old.values()))
        if proof.encoding not in ZSTD_ENCODINGS or not any(p.exists() or p.is_symlink() for p in proof.paths):
            return None
        if not verified_staged_result(stage, job, completion, use_archive=True):
            raise ValueError('Archived Q3 proof does not match the accepted transfer')
        return proof, None

    names = [(base/name).relative_to(stage).as_posix()
             for base in (stage, stage/jid) for name in GZIP_RESULTS
             if (base/name).exists() or (base/name).is_symlink()]
    if not names:
        return None
    if len(names) != 1:
        raise ValueError('Expected one gzipped Q3 proof in the accepted transfer')
    name, = names
    paths = _proof_paths(stage, job, layout, name, zstd=True)
    source = paths[0]
    info = _regular(source)
    source_identity = _identity(info)
    if (info.st_nlink != len(paths)
            or any(_identity(_regular(path)) != source_identity for path in paths[1:])):
        raise ValueError('Q3 proof links extend outside the verified archive scope')
    if info.st_blocks <= 8:
        return None  # No room to save even a filesystem block plus a marker.

    with source.open('rb') as original:
        header = original.read(10)
    with tempfile.TemporaryFile(dir=temporary.parent) as decoded:
        try:
            with gzip.open(source, 'rb') as original:
                shutil.copyfileobj(original, decoded, length=1024**2)
        except (EOFError, zlib.error) as error:
            raise ValueError('Cannot decode the original Q3 gzip proof') from error
        decoded.seek(0)
        with temporary.open('xb') as packed:
            subprocess.run(['zstd', '-q6c', '--check'], stdin=decoded, stdout=packed,
                           check=True, timeout=120)
    if temporary.stat().st_size >= info.st_blocks*512:
        return None
    proof = RetainedProof(marker, temporary, name, info.st_size,
                         _digest(lambda: source.open('rb')), stat.S_IMODE(info.st_mode), paths, ZSTD)
    # Try the existing streaming recipe first, then the fixed older PF
    # recipe. Only the exact original transfer bytes authorize retirement.
    candidates = [proof]
    if _legacy_gzip_header(header):
        candidates.append(replace(proof, encoding=ZSTD_LEGACY_GZIP, gzip_header=header))
    for proof in candidates:
        try:
            valid = verified_staged_result(stage, job, completion, use_archive=True, provisional={name: proof})
        except ValueError as error:
            if str(error) != 'Local result content differs: '+name:
                raise
            continue
        if not valid or _identity(_regular(source)) != source_identity:
            raise ValueError('Zstandard Q3 proof does not match the accepted transfer')
        return proof, source_identity
    # An unsupported encoder must retain the original.
    return None


def publish_zstd_proof(prepared, method):
    """Publish after rechecking the ended transfer under its existing locks."""
    from .rpe_q3_coordinator import _sync_directory, atomic_json

    proof, source_identity = prepared
    if source_identity is None:
        return _retire_raw(proof, None)  # Continue an interrupted retirement.
    marker = proof.marker
    marker.parent.mkdir(parents=True, exist_ok=True)
    if marker.parent.resolve() != marker.parent or marker.exists() or marker.is_symlink():
        raise ValueError('Unexpected Q3 archive destination')
    info = _regular(proof.paths[0])
    if _identity(info) != source_identity:
        raise ValueError('Q3 proof changed before archive publication')
    blob = marker.with_suffix('.zst')
    with tempfile.NamedTemporaryFile(dir=marker.parent, prefix='.q3-zstd-') as packed:
        with proof.blob.open('rb') as local:
            shutil.copyfileobj(local, packed, length=1024**2)
        packed.flush()
        os.fsync(packed.fileno())
        # Include one block for the small marker in the savings test.
        if packed.tell()+4096 >= info.st_blocks*512:
            return 0
        if Path(packed.name).stat().st_blocks+8 >= info.st_blocks:
            # Shared filesystems can retain speculative allocation past EOF.
            size = packed.tell()
            os.ftruncate(packed.fileno(), size+1)
            os.fsync(packed.fileno())
            os.ftruncate(packed.fileno(), size)
            os.fsync(packed.fileno())
            if Path(packed.name).stat().st_blocks+8 >= info.st_blocks:
                return 0
        # A blob without a marker is unpublished and can be from an
        # interrupted previous attempt. Never replace a referenced blob.
        blob.unlink(missing_ok=True)
        os.link(packed.name, blob)
        _sync_directory(marker.parent)
    # Make new directory entries durable before any original link can retire.
    _sync_directory(marker.parent.parent)
    _sync_directory(marker.parent.parent.parent)
    metadata = dict(schema=proof.encoding, method=method, name=proof.name, size=proof.raw_size,
                    sha256=proof.sha256, mode=proof.mode, zlib_version=zlib.ZLIB_RUNTIME_VERSION)
    if proof.gzip_header is not None:
        metadata['gzip_header'] = proof.gzip_header.hex()
    atomic_json(marker, metadata)
    return _retire_raw(proof, source_identity)


def restore_proof(proof):
    """Recover the exact ordinary paths for older readers using one inode."""
    from .rpe_q3_coordinator import _sync_directory

    present = []
    for path in proof.paths:
        if path.resolve() != path:
            raise ValueError('Unexpected Q3 proof restore path')
        if path.exists():
            _regular(path)
            if _digest(lambda: path.open('rb')) != proof.sha256:
                raise ValueError('Existing Q3 proof differs from its archive')
            present.append(path)
    if present and _digest(proof.open) != proof.sha256:
        raise ValueError('Retained Q3 proof digest differs')
    temporary = None
    try:
        if not present:
            proof.paths[0].parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=proof.paths[0].parent, prefix='.q3-restore-', delete=False) as output:
                temporary = Path(output.name)
                with proof.open() as stream:
                    for chunk in iter(lambda: stream.read(1024**2), b''):
                        output.write(chunk)
                os.fchmod(output.fileno(), proof.mode)
                output.flush()
                os.fsync(output.fileno())
            if _digest(lambda: temporary.open('rb')) != proof.sha256:
                raise ValueError('Restored Q3 proof digest differs')
        source = present[0] if present else temporary
        for path in proof.paths:
            if path not in present:
                path.parent.mkdir(parents=True, exist_ok=True)
                os.link(source, path)
                _sync_directory(path.parent)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    if proof.encoding in ZSTD_ENCODINGS:
        # Older transfer readers reject an unknown marker even when the
        # ordinary paths are present. Remove it only after durable restoration.
        layout = proof.marker.parents[2]
        for path in proof.paths:
            for directory in path.parents:
                _sync_directory(directory)
                if directory == layout:
                    break
        proof.marker.unlink()
        _sync_directory(proof.marker.parent)
        proof.blob.unlink()
        _sync_directory(proof.marker.parent)
    return len(proof.paths)-len(present)
