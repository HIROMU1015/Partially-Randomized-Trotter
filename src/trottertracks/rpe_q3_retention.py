"""Lossless storage for proofs of accepted attempts in handed-off PBS runs."""

from contextlib import contextmanager
from dataclasses import dataclass
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import tempfile
import zlib

NAMES = frozenset(('RESULT.json', 'HCHAIN_RESULT.json'))
ARCHIVE = 'q3-proof-archive'


@dataclass(frozen=True)
class RetainedProof:
    marker: Path
    blob: Path
    name: str
    raw_size: int
    sha256: str
    mode: int
    paths: tuple

    @contextmanager
    def open(self):
        """Report truncated or invalid compressed data as a proof read error."""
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


def _proof_paths(stage, job, name):
    part, jid, attempt, _ = _layout(stage, job)
    relative = Path(name)
    if relative.name not in NAMES or relative.as_posix() != name or relative not in (
            Path(relative.name), Path(jid)/relative.name):
        raise ValueError('Unexpected retained Q3 proof name')
    return tuple(base/relative for base in (stage, job, part/'worker'/jid/attempt))


def _regular(path):
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or path.resolve() != path:
        raise ValueError('Retained Q3 proof requires a regular, unaliased path')
    return info


def retained_proof(stage, job):
    stage, job = Path(stage), Path(job)
    layout = _layout(stage, job)
    if layout is None:
        return None
    _, _, _, marker = layout
    if not marker.exists() and not marker.is_symlink():
        return None
    _regular(marker)
    data = json.loads(marker.read_bytes())
    if (data.get('schema') != 'RPE_Q3_PROOF_GZIP_V1' or data.get('method') != job.parent.name
            or not re.fullmatch(r'[a-f0-9]{64}', data.get('sha256', ''))
            or type(data.get('size')) is not int or data['size'] < 1
            or type(data.get('mode')) is not int or not 0 <= data['mode'] <= 0o7777):
        raise ValueError('Invalid retained Q3 proof record')
    blob = marker.with_suffix('.gz')
    _regular(blob)
    paths = _proof_paths(stage, job, data['name'])
    return RetainedProof(marker, blob, data['name'], data['size'], data['sha256'], data['mode'], paths)


def _identity(info):
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _digest(open_stream):
    with open_stream() as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def _publish_compressed(source, blob):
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
                return None
            os.replace(tmp, blob)
            _sync_directory(blob.parent)
        finally:
            tmp.unlink(missing_ok=True)
    return sha.hexdigest(), before


def archive_accepted_proof(stage, job, completion):
    """Use only under the ended part lock, after matching its accepted owner."""
    from .rpe_q3_coordinator import _sync_directory, atomic_json, verified_staged_result

    stage, job = Path(stage), Path(job)
    layout = _layout(stage, job)
    if layout is None:
        raise ValueError('Unexpected accepted Q3 stage')
    _, jid, _, marker = layout
    proof = retained_proof(stage, job)
    compressed_identity = None
    if proof is None:
        choices = [p for base in (stage, stage/jid) for name in NAMES
                   if (p := base/name).is_file() and not p.is_symlink()]
        if not choices:
            return 0
        if len(choices) != 1:
            raise ValueError('Expected one raw Q3 proof in the accepted transfer')
        source = choices[0]
        name = source.relative_to(stage).as_posix()
        paths = _proof_paths(stage, job, name)
        facts = [_regular(path) for path in paths]
        if len({_identity(info) for info in facts}) != 1 or facts[0].st_nlink != len(paths):
            raise ValueError('Q3 proof links extend outside the verified archive scope')
        marker.parent.mkdir(parents=True, exist_ok=True)
        if marker.parent.resolve() != marker.parent:
            raise ValueError('Unexpected Q3 archive destination')
        compressed = _publish_compressed(source, marker.with_suffix('.gz'))
        if compressed is None:
            return 0
        sha, info = compressed
        compressed_identity = _identity(info)
        atomic_json(marker, dict(schema='RPE_Q3_PROOF_GZIP_V1', method=job.parent.name,
                                 name=name, size=info.st_size, sha256=sha, mode=stat.S_IMODE(info.st_mode)))
        proof = retained_proof(stage, job)

    if not verified_staged_result(stage, job, completion, use_archive=True):
        raise ValueError('Archived Q3 proof does not match the accepted transfer')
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
    if _digest(proof.open) != proof.sha256:
        raise ValueError('Retained Q3 proof digest differs')
    temporary = None
    try:
        if not present:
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
                os.link(source, path)
                _sync_directory(path.parent)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return len(proof.paths)-len(present)
