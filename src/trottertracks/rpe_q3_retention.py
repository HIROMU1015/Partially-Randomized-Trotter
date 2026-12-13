"""Lossless storage for PBS Q3 proofs."""

from contextlib import contextmanager
from dataclasses import dataclass, replace
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import tempfile
import zlib

from .rpe_hexz import LEVEL as HEXZ_LEVEL, decimal_digits, hex_digits
from .rpe_q3_evidence import SIDECARS

LEGACY_RESULTS = frozenset(('RESULT.json', 'HCHAIN_RESULT.json'))
RESULTS = LEGACY_RESULTS | {'FINITE_SUPPORT.json'}
NAMES = RESULTS | SIDECARS
ARCHIVE = 'q3-proof-archive'
SINGLE = 'RPE_Q3_PROOF_GZIP_V1'
MULTIPLE = 'RPE_Q3_PROOF_GZIP_V2'
ZSTD = 'RPE_Q3_PROOF_ZSTD_V1'
ZSTD_LEGACY_GZIP = 'RPE_Q3_PROOF_ZSTD_LEGACY_GZIP_V1'
# Raw-JSON members of an older gzip envelope, each as one Zstandard frame.
ZSTD_FILES = 'RPE_Q3_PROOF_ZSTD_FILES_V1'
ZSTD_FILES_LEVEL = 19
# The same three layouts with every long decimal digit run written in
# hexadecimal before Zstandard (hex_digits). Exact fractions in H-chain proofs
# mostly have power-of-two denominators, which hexadecimal exposes: measured
# on 40 H6 proofs (2026-12-10), 21.7 MB gzip -> 9.4 MB Zstandard -> 5.4 MB here.
HEXZ = 'RPE_Q3_PROOF_HEXZ_V1'
HEXZ_LEGACY_GZIP = 'RPE_Q3_PROOF_HEXZ_LEGACY_GZIP_V1'
HEXZ_FILES = 'RPE_Q3_PROOF_HEXZ_FILES_V1'
HEX_ENCODINGS = frozenset((HEXZ, HEXZ_LEGACY_GZIP, HEXZ_FILES))
HEX_OF = {ZSTD: HEXZ, ZSTD_LEGACY_GZIP: HEXZ_LEGACY_GZIP, ZSTD_FILES: HEXZ_FILES}
HEX_LEVEL = HEXZ_LEVEL
ZSTD_ENCODINGS = (ZSTD, ZSTD_LEGACY_GZIP, HEXZ, HEXZ_LEGACY_GZIP)
FILES_ENCODINGS = (ZSTD_FILES, HEXZ_FILES)
GZIP_RESULTS = frozenset(name + '.gz' for name in RESULTS)
# Advance when the meaning of a match changes. Older readers ignore the
# optional field in the archive marker and still restore the original bytes.
TRANSFER_CHECK_VERSION = 1


def _decoded_frame(blob, encoding):
    """The payload of one Zstandard frame, with hexadecimal runs restored for a hex encoding."""
    try:
        data = subprocess.run(['zstd', '-qdc', '--', str(blob)], stdout=subprocess.PIPE,
                              check=True, timeout=120).stdout
    except subprocess.SubprocessError as error:
        raise OSError(f'Cannot decode retained Q3 proof {blob}') from error
    return decimal_digits(data) if encoding in HEX_ENCODINGS else data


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
    transfer_check: dict | None = None

    @contextmanager
    def open(self):
        """Report truncated or invalid compressed data as a proof read error."""
        if self.encoding in HEX_ENCODINGS:
            with tempfile.TemporaryFile() as decoded:
                decoded.write(_decoded_frame(self.blob, self.encoding))
                decoded.seek(0)
                if self.encoding == HEXZ_FILES:
                    yield decoded
                    return
                with tempfile.SpooledTemporaryFile(max_size=8 * 1024**2) as original:
                    # The same gzip recipes as ZSTD and ZSTD_LEGACY_GZIP below.
                    with gzip.GzipFile(fileobj=original, filename='', mode='wb',
                                       mtime=0, compresslevel=3) as packed:
                        shutil.copyfileobj(decoded, packed, length=1024**2)
                        if self.encoding == HEXZ:
                            packed.flush()
                    if self.gzip_header is not None:
                        original.seek(0)
                        original.write(self.gzip_header)
                    original.seek(0)
                    yield original
            return
        if self.encoding == ZSTD_FILES:
            with tempfile.TemporaryFile() as decoded:
                try:
                    subprocess.run(['zstd', '-qdc', '--', str(self.blob)],
                                   stdout=decoded, check=True, timeout=120)
                except subprocess.SubprocessError as error:
                    raise OSError(f'Cannot decode retained Q3 proof {self.blob}') from error
                decoded.seek(0)
                yield decoded
            return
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


def _zstd_suffix(encoding):
    return '.hex.zst' if encoding in HEX_ENCODINGS else '.zst'


def _blob_path(marker, name, suffix='.gz'):
    basename = Path(name).name
    return marker.with_suffix(suffix if basename in RESULTS else '.' + basename + suffix)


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
    entries = ([data] if schema == SINGLE or zstd else
               data.get('files') if schema in (MULTIPLE, *FILES_ENCODINGS) else None)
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
        blob = (marker.with_suffix(_zstd_suffix(schema)) if zstd else
                _blob_path(marker, name, _zstd_suffix(schema) if schema in FILES_ENCODINGS else '.gz'))
        header = None
        if schema in (ZSTD_LEGACY_GZIP, HEXZ_LEGACY_GZIP):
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
                                     encoding=schema if zstd or schema in FILES_ENCODINGS else SINGLE,
                                     gzip_header=header, transfer_check=entry.get('transfer_check')
                                     if schema in (HEXZ, HEXZ_LEGACY_GZIP) else None)
    return proofs


def _identity(info):
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _transfer_file_identity(info):
    # st_dev can differ across PBS clients of the same shared mount. Each
    # snapshot still requires every file to be on the transfer's own device.
    return info.st_ino, info.st_mode, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _transfer_snapshot(stage, job, name, *, before_retirement=False):
    """Fingerprint all inputs to the accepted-byte check except the archived member."""
    from .rpe_q3_store import digest
    from .rpe_saved_layout import DIAGNOSTICS

    retired = stage/name
    try:
        stage_info = stage.lstat()
        if stage.resolve() != stage or job.resolve() != job:
            return None
        device = stage_info.st_dev

        def identity(info):
            if info.st_dev != device or not (stat.S_ISREG(info.st_mode) or stat.S_ISDIR(info.st_mode)):
                raise ValueError('Unexpected accepted transfer member')
            return _transfer_file_identity(info)

        def directory(info):
            # Removing the original hard link changes this directory's times.
            # Its exact membership (and all other entries' stats) is checked below.
            return identity(info)[:2]

        entries = []
        for path in stage.rglob('*'):
            if before_retirement and path == retired:
                continue
            info = path.lstat()
            entries.append((path.relative_to(stage).as_posix(),
                            directory(info) if path == retired.parent else identity(info)))
        published = []
        for member in sorted(DIAGNOSTICS | {'REQUEST.json', 'PROCESS_RETURN.json', 'OUTCOME.json'}):
            try:
                info = (job/member).lstat()
            except FileNotFoundError:
                continue
            published.append((member, identity(info)))
        return digest([str(stage), str(job), directory(stage_info), directory(job.lstat()),
                       sorted(entries), published])
    except (OSError, ValueError):
        return None


ACCEPTED_TRANSFER_MARKER = '.accepted-transfer'


def accepted_transfer_snapshot(stage, job):
    """Identity of every accepted transfer member and its published job links.

    Taken right after the controller has written the hash-verified bytes and
    published them. Inode, mode, size, mtime and ctime of every member (no
    st_dev: it differs between PBS clients of one mount) change with any write,
    rename, link or removal, so an equal snapshot later proves the same bytes.
    """
    return _transfer_snapshot(stage, job, ACCEPTED_TRANSFER_MARKER)


def reused_accepted_transfer_check(run_dir, job_id, attempt_id, completion, stage, job):
    """True only for the exact accepted bytes recorded at publication."""
    marker = Path(run_dir)/'distributed'/'publication_checks'/job_id/(attempt_id+'.json')
    try:
        receipt = json.loads(marker.read_bytes())
    except (OSError, ValueError):
        return False
    snapshot = receipt.get('transfer_snapshot') if isinstance(receipt, dict) else None
    if not completion or receipt.get('completion_sha256') != completion or not isinstance(snapshot, str):
        return False
    return accepted_transfer_snapshot(stage, job) == snapshot


def _archive_identity(proof, frame_info):
    from .rpe_q3_store import digest

    return digest([proof.name, proof.sha256, proof.raw_size, proof.mode, proof.encoding,
                   proof.gzip_header.hex() if proof.gzip_header is not None else None,
                   _transfer_file_identity(frame_info)])


def checked_hexz_transfer(stage, job, completion, retained):
    """Reuse the round-trip verification for the exact published archive and transfer."""
    if len(retained) != 1:
        return False
    proof, = retained.values()
    check = proof.transfer_check
    if (not isinstance(check, dict) or check.get('version') != TRANSFER_CHECK_VERSION
            or check.get('completion') != completion or not isinstance(check.get('snapshot'), str)):
        return False
    try:
        frame = proof.blob.lstat()
        if (not stat.S_ISREG(frame.st_mode) or frame.st_dev != stage.lstat().st_dev
                or check.get('archive') != _archive_identity(proof, frame)):
            return False
        snapshot = _transfer_snapshot(stage, job, proof.name)
        return snapshot == check['snapshot'] and _transfer_file_identity(proof.blob.lstat()) == (
            _transfer_file_identity(frame))
    except (OSError, ValueError):
        return False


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
    if any(proof.encoding != SINGLE for proof in proofs.values()):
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


def prepare_zstd_proof(stage, job, completion, temporary, *, hex=False, remember_transfer=False):
    """Build and verify one independently readable frame in compute-local scratch.

    With `hex`, long decimal runs are written in hexadecimal (HEXZ) when the
    proof allows it; readers must then know the HEXZ schemas.
    """
    from .rpe_q3_coordinator import _same_artifact, verified_staged_result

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
        payload = hex_digits(decoded.read()) if hex else None
        decoded.seek(0)
        with temporary.open('xb') as packed:
            if payload is not None:
                subprocess.run(['zstd', '-q', f'-{HEX_LEVEL}', '--check', '-c'], input=payload, stdout=packed,
                               check=True, timeout=600)
            else:
                subprocess.run(['zstd', '-q6c', '--check'], stdin=decoded, stdout=packed,
                               check=True, timeout=120)
    if temporary.stat().st_size >= info.st_blocks*512:
        return None
    streaming, legacy = (HEXZ, HEXZ_LEGACY_GZIP) if payload is not None else (ZSTD, ZSTD_LEGACY_GZIP)
    proof = RetainedProof(marker, temporary, name, info.st_size,
                         _digest(lambda: source.open('rb')), stat.S_IMODE(info.st_mode), paths, streaming)
    # Try the existing streaming recipe first, then the fixed older PF
    # recipe. Only the exact original transfer bytes authorize retirement.
    candidates = [proof]
    if _legacy_gzip_header(header):
        candidates.append(replace(proof, encoding=legacy, gzip_header=header))
    snapshot = frame_identity = None
    if remember_transfer:
        snapshot = _transfer_snapshot(stage, job, name, before_retirement=True)
        if snapshot is None or not all((stage/member).is_file() and _same_artifact(stage/member, job/member)
                                      for member in ('PROCESS_RETURN.json', 'OUTCOME.json')):
            raise ValueError('Cannot record the accepted transfer identity')
        frame_identity = _identity(_regular(temporary))
    for proof in candidates:
        try:
            valid = verified_staged_result(stage, job, completion, use_archive=True, provisional={name: proof})
        except ValueError as error:
            if str(error) != 'Local result content differs: '+name:
                raise
            continue
        if not valid or _identity(_regular(source)) != source_identity:
            raise ValueError('Zstandard Q3 proof does not match the accepted transfer')
        if remember_transfer:
            if _transfer_snapshot(stage, job, name, before_retirement=True) != snapshot:
                raise ValueError('Accepted transfer changed during archive verification')
            proof = replace(proof, transfer_check=dict(version=TRANSFER_CHECK_VERSION, completion=completion,
                                                       snapshot=snapshot, scratch_identity=frame_identity))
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
    blob = marker.with_suffix(_zstd_suffix(proof.encoding))
    check = proof.transfer_check
    if check is not None:
        root_depth = len(Path(proof.name).parts)-1
        stage, job = (path.parents[root_depth] for path in proof.paths[:2])
        published_snapshot = _transfer_snapshot(stage, job, proof.name, before_retirement=True)
        if published_snapshot != check['snapshot'] or _identity(_regular(proof.blob)) != check['scratch_identity']:
            raise ValueError('Prepared Q3 transfer or frame changed before archive publication')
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
    if proof.encoding in HEX_ENCODINGS:
        metadata['zstd_level'] = HEX_LEVEL
    if check is not None:
        if _identity(_regular(proof.blob)) != check['scratch_identity']:
            raise ValueError('Prepared Q3 frame changed during archive publication')
        metadata['transfer_check'] = dict(version=check['version'], completion=check['completion'],
                                          snapshot=check['snapshot'], archive=_archive_identity(proof, _regular(blob)))
    atomic_json(marker, metadata)
    return _retire_raw(proof, source_identity)


def prepare_zstd_files(stage, job, completion, scratch, *, hex=False):
    """Recode an older gzip archive as verified Zstandard frames in compute-local scratch.

    Each raw member becomes one frame, so readers still stream one member
    without the others. The common reader must reproduce the accepted
    transfer digest from the new frames before anything is published.
    """
    from .rpe_q3_coordinator import verified_staged_result

    layout = _layout(stage, job)
    if layout is None:
        raise ValueError('Unexpected accepted Q3 stage')
    _, jid, _, marker = layout
    proofs = retained_proofs(stage, job)
    if not proofs:
        return None
    encodings = {proof.encoding for proof in proofs.values()}
    if len(encodings) == 1 and encodings <= set(FILES_ENCODINGS):
        # Finish an interrupted retirement of superseded gzip frames.
        leftovers = {name: path for name in proofs
                     if (path := _blob_path(marker, name)).exists() or path.is_symlink()}
        if not leftovers:
            return None
        if not verified_staged_result(stage, job, completion, use_archive=True):
            raise ValueError('Archived Q3 proof does not match the accepted transfer')
        return proofs, {name: _identity(_regular(path)) for name, path in leftovers.items()}, None
    if encodings != {SINGLE}:
        return None
    if any((base/name).exists() or (base/name).is_symlink()
           for base in (stage, stage/jid) for name in NAMES) or any(
               path.exists() or path.is_symlink() for proof in proofs.values() for path in proof.paths):
        return None  # Ordinary names are still in service; keep the gzip archive.
    allocated = 0
    old = {}
    for name, proof in proofs.items():
        info = _regular(proof.blob)
        if info.st_nlink != 1:
            return None  # Another name would keep the gzip blocks allocated.
        old[name] = _identity(info)
        allocated += info.st_blocks*512
    marker_identity = _identity(_regular(marker))
    scratch.mkdir()
    members = {}
    for name, proof in proofs.items():
        with proof.open() as stream:
            data = stream.read()
        if (len(data), hashlib.sha256(data).hexdigest()) != (proof.raw_size, proof.sha256):
            raise ValueError('Retained Q3 proof digest differs')
        members[name] = data
    if hex:
        # One schema per marker: every member must allow the hexadecimal runs.
        hexed = {name: hex_digits(data) for name, data in members.items()}
        hex = all(data is not None for data in hexed.values())
        if hex:
            members = hexed
    packed = {}
    for index, (name, proof) in enumerate(sorted(proofs.items())):
        frame = scratch/(f'{index}.hex.zst' if hex else f'{index}.zst')
        with frame.open('xb') as output:
            subprocess.run(['zstd', '-q', f'-{HEX_LEVEL if hex else ZSTD_FILES_LEVEL}', '--check', '-c'],
                           input=members[name], stdout=output, check=True, timeout=600)
        packed[name] = replace(proof, blob=frame, encoding=HEXZ_FILES if hex else ZSTD_FILES)
    # Include one block per frame for allocation rounding.
    if sum(math.ceil(p.blob.stat().st_size/4096)*4096 for p in packed.values()) >= allocated:
        return None
    if not verified_staged_result(stage, job, completion, use_archive=True, provisional=packed):
        raise ValueError('Zstandard Q3 proof does not match the accepted transfer')
    if (_identity(_regular(marker)) != marker_identity
            or any(_identity(_regular(proofs[name].blob)) != identity for name, identity in old.items())):
        raise ValueError('Retained Q3 proof changed during compression')
    return packed, old, marker_identity


def publish_zstd_files(prepared, method):
    """Publish under the ended part locks; retire gzip frames only after the new marker."""
    from .rpe_q3_coordinator import _sync_directory, atomic_json

    packed, old, marker_identity = prepared
    marker = next(iter(packed.values())).marker
    if marker_identity is not None:
        if (_identity(_regular(marker)) != marker_identity
                or {name: _identity(_regular(_blob_path(marker, name))) for name in old} != old):
            raise ValueError('Q3 archive changed before publication')
        published = {}
        for name, proof in sorted(packed.items()):
            target = _blob_path(marker, name, _zstd_suffix(proof.encoding))
            with tempfile.NamedTemporaryFile(dir=marker.parent, prefix='.q3-zstd-') as output:
                with proof.blob.open('rb') as local:
                    shutil.copyfileobj(local, output, length=1024**2)
                output.flush()
                os.fsync(output.fileno())
                # The gzip marker does not name this path. An existing file
                # is an unpublished leftover of an interrupted attempt.
                target.unlink(missing_ok=True)
                os.link(output.name, target)
            published[name] = replace(proof, blob=target)
        _sync_directory(marker.parent)
        for proof in published.values():
            if _digest(proof.open) != proof.sha256:
                raise ValueError('Published Zstandard Q3 proof differs')
        encoding = next(iter(published.values())).encoding
        atomic_json(marker, dict(schema=encoding, method=method, files=[
            dict(name=proof.name, size=proof.raw_size, sha256=proof.sha256, mode=proof.mode)
            for proof in published.values()], zstd_level=HEX_LEVEL if encoding == HEXZ_FILES else ZSTD_FILES_LEVEL))
    reclaimed = 0
    for name, identity in old.items():
        path = _blob_path(marker, name)
        info = _regular(path)
        if _identity(info) != identity:
            raise ValueError('Q3 archive changed before retirement')
        reclaimed += info.st_blocks*512
        path.unlink()
    _sync_directory(marker.parent)
    return reclaimed


def _replaced_blobs(marker, proofs, encoding):
    """The Zstandard blobs that a hexadecimal archive of `proofs` replaced."""
    if encoding == HEXZ_FILES:
        return [_blob_path(marker, name, '.zst') for name in proofs]
    return [marker.with_suffix('.zst')]


def prepare_hex_upgrade(stage, job, completion, scratch):
    """Re-encode a retired Zstandard archive (ZSTD, ZSTD_LEGACY_GZIP, ZSTD_FILES) as its HEXZ form.

    Built and verified in compute-local scratch: every member must reproduce
    its recorded digest and the accepted transfer digest from the new frames.
    An already hexadecimal archive only returns the Zstandard blobs left by an
    interrupted upgrade, after verifying the archive that replaced them.
    """
    from .rpe_q3_coordinator import verified_staged_result

    layout = _layout(stage, job)
    if layout is None:
        raise ValueError('Unexpected accepted Q3 stage')
    marker = layout[3]
    proofs = retained_proofs(stage, job)
    encodings = {proof.encoding for proof in proofs.values()}
    if len(encodings) != 1:
        return None
    encoding, = encodings
    if encoding in HEX_ENCODINGS:
        leftovers = [path for path in _replaced_blobs(marker, proofs, encoding) if path.exists() or path.is_symlink()]
        if not leftovers:
            return None
        if not verified_staged_result(stage, job, completion, use_archive=True):
            raise ValueError('Archived Q3 proof does not match the accepted transfer')
        return proofs, {path: _identity(_regular(path)) for path in leftovers}, None
    if encoding not in HEX_OF or any(path.exists() or path.is_symlink()
                                     for proof in proofs.values() for path in proof.paths):
        return None  # A gzip archive, or ordinary names still in service.
    old, allocated = {}, 0
    for proof in proofs.values():
        info = _regular(proof.blob)
        if info.st_nlink != 1:
            return None  # Another name would keep the old blocks allocated.
        old[proof.blob] = _identity(info)
        allocated += info.st_blocks*512
    marker_identity = _identity(_regular(marker))
    scratch.mkdir()
    packed = {}
    for index, (name, proof) in enumerate(sorted(proofs.items())):
        payload = hex_digits(_decoded_frame(proof.blob, proof.encoding))
        if payload is None:
            return None
        frame = scratch/f'{index}.hex.zst'
        with frame.open('xb') as output:
            subprocess.run(['zstd', '-q', f'-{HEX_LEVEL}', '--check', '-c'], input=payload, stdout=output,
                           check=True, timeout=600)
        packed[name] = replace(proof, blob=frame, encoding=HEX_OF[proof.encoding])
    # Include one block per frame and one for the rewritten marker.
    if sum(math.ceil(p.blob.stat().st_size/4096)*4096 for p in packed.values())+4096 >= allocated:
        return None
    for proof in packed.values():
        if _digest(proof.open) != proof.sha256:
            raise ValueError('Hexadecimal Q3 proof differs from the retained proof')
    if not verified_staged_result(stage, job, completion, use_archive=True, provisional=packed):
        raise ValueError('Hexadecimal Q3 proof does not match the accepted transfer')
    if (_identity(_regular(marker)) != marker_identity
            or any(_identity(_regular(path)) != identity for path, identity in old.items())):
        raise ValueError('Retained Q3 proof changed during compression')
    return packed, old, marker_identity


def publish_hex_upgrade(prepared, method):
    """Publish under the ended part locks; retire the Zstandard blobs only after the new marker."""
    from .rpe_q3_coordinator import _sync_directory, atomic_json

    packed, old, marker_identity = prepared
    marker = next(iter(packed.values())).marker
    if marker_identity is not None:
        if (_identity(_regular(marker)) != marker_identity
                or any(_identity(_regular(path)) != identity for path, identity in old.items())):
            raise ValueError('Q3 archive changed before publication')
        metadata = json.loads(marker.read_bytes())
        if metadata.get('method') != method:
            raise ValueError('Invalid retained Q3 proof record')
        published = {}
        for name, proof in sorted(packed.items()):
            target = (_blob_path(marker, name, '.hex.zst') if proof.encoding == HEXZ_FILES
                      else marker.with_suffix('.hex.zst'))
            with tempfile.NamedTemporaryFile(dir=marker.parent, prefix='.q3-zstd-') as output:
                with proof.blob.open('rb') as local:
                    shutil.copyfileobj(local, output, length=1024**2)
                output.flush()
                os.fsync(output.fileno())
                # The current marker does not name this path. An existing file
                # is an unpublished leftover of an interrupted attempt.
                target.unlink(missing_ok=True)
                os.link(output.name, target)
            published[name] = replace(proof, blob=target)
        _sync_directory(marker.parent)
        for proof in published.values():
            if _digest(proof.open) != proof.sha256:
                raise ValueError('Published hexadecimal Q3 proof differs')
        atomic_json(marker, dict(metadata, schema=next(iter(published.values())).encoding, zstd_level=HEX_LEVEL))
    reclaimed = 0
    for path, identity in old.items():
        info = _regular(path)
        if _identity(info) != identity:
            raise ValueError('Q3 archive changed before retirement')
        reclaimed += info.st_blocks*512
        path.unlink()
    _sync_directory(marker.parent)
    return reclaimed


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
        _sync_restored(proof)
        proof.marker.unlink()
        _sync_directory(proof.marker.parent)
        proof.blob.unlink()
        _sync_directory(proof.marker.parent)
    return len(proof.paths)-len(present)


def _sync_restored(proof):
    from .rpe_q3_coordinator import _sync_directory

    layout = proof.marker.parents[2]
    for path in proof.paths:
        for directory in path.parents:
            _sync_directory(directory)
            if directory == layout:
                break


def restore_proofs(proofs):
    """Restore every member of one archive, then retire a shared Zstandard marker."""
    from .rpe_q3_coordinator import _sync_directory

    restored = sum(restore_proof(proof) for proof in proofs.values())
    shared = [proof for proof in proofs.values() if proof.encoding in FILES_ENCODINGS]
    if shared:
        if len(shared) != len(proofs) or len({proof.marker for proof in shared}) != 1:
            raise ValueError('Unexpected members in retained Q3 proof record')
        for proof in shared:
            _sync_restored(proof)
        # Older readers reject this marker; remove it before its frames.
        marker = shared[0].marker
        marker.unlink()
        _sync_directory(marker.parent)
        for proof in shared:
            proof.blob.unlink()
        _sync_directory(marker.parent)
    return restored
