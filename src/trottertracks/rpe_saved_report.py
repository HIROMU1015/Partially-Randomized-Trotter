"""Lossless storage for closed PBS round reports."""

import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile

from .rpe_q3_retention import _identity, _publish_compressed, _regular


ROUND_REPORTS = frozenset(('ROUND_RESULT.json', 'ROUND_RESULT_CENTRAL.json'))


def archive_path(path):
    return path.with_suffix('.json.gz')


def saved_report_path(path):
    path = Path(path)
    if path.name in ROUND_REPORTS and not path.is_file() and archive_path(path).is_file():
        return archive_path(path)
    return path


def open_saved_report(path):
    path = Path(path)
    if path.name.removesuffix('.gz') in ROUND_REPORTS and path.suffix == '.gz':
        return gzip.open(path, 'rb')
    try:
        return path.open('rb')
    except FileNotFoundError:
        if path.name not in ROUND_REPORTS:
            raise
        return gzip.open(archive_path(path), 'rb')


def read_saved_report(path, **options):
    with open_saved_report(path) as source:
        return json.loads(source.read(), **options)


def report_sha256(path):
    with open_saved_report(path) as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write_report_archive(path, value):
    """Save a final report of a new PBS RUN part directly in its archive form.

    The archive holds the bytes the ordinary compact writer would save
    (`rpe_local0_search.write(compact=True)`), so `restore_report` and every
    saved-report reader see the same report. The ordinary name, which holds
    an earlier intermediate projection, is removed once the archive is
    durable. Returns False when the archive already holds these bytes.
    """
    from .rpe_q3_coordinator import _sync_directory

    path = Path(path)
    if path.name not in ROUND_REPORTS:
        raise ValueError('Unexpected PBS report path')
    packed = archive_path(path)
    text = json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(',', ':')) + '\n'
    checksum = hashlib.sha256()
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix='.round-report-', delete=False) as output:
        temporary = Path(output.name)
        try:
            with gzip.GzipFile(fileobj=output, filename='', mode='wb', mtime=0, compresslevel=3) as stream:
                step = 4 * 1024**2
                for start in range(0, len(text), step):
                    block = text[start:start + step].encode()
                    checksum.update(block)
                    stream.write(block)
            output.flush()
            os.fsync(output.fileno())
            changed = not packed.is_file() or report_sha256(packed) != checksum.hexdigest()
            if changed:
                os.replace(temporary, packed)
        finally:
            temporary.unlink(missing_ok=True)
    if path.is_file() and not path.is_symlink():
        path.unlink()
        changed = True
    if changed:
        _sync_directory(path.parent)
    return changed


def compact_report(path, *, prepare=False, check_compatible=None):
    """Verify the original bytes before retiring the ordinary name."""
    from .rpe_q3_coordinator import _sync_directory

    if path.name not in ROUND_REPORTS or path.resolve() != path:
        raise ValueError('Unexpected PBS report path')
    if not path.exists():
        return None
    original = _regular(path)
    if original.st_nlink != 1:
        return None
    packed = archive_path(path)
    if packed.exists() or packed.is_symlink():
        _regular(packed)
        expected = report_sha256(path)
    else:
        result = _publish_compressed(path, packed)
        if result is None:
            return None
        expected, copied = result
        if _identity(copied) != _identity(original):
            raise ValueError('PBS report changed before compression')
    if report_sha256(packed) != expected or _identity(_regular(path)) != _identity(original):
        raise ValueError('Packed PBS report differs from its original')
    storage = _regular(packed)
    retained = storage.st_blocks * 512
    if retained >= original.st_blocks * 512:
        return None
    if storage.st_mtime_ns != original.st_mtime_ns or storage.st_mode != original.st_mode:
        os.chmod(packed, original.st_mode & 0o7777)
        os.utime(packed, ns=(original.st_atime_ns, original.st_mtime_ns))
        with packed.open('rb') as source:
            os.fsync(source.fileno())
    if not prepare:
        if check_compatible is not None:
            check_compatible()
        path.unlink()
        _sync_directory(path.parent)
    return dict(original_sha256=expected, original_bytes=original.st_blocks * 512,
                archive_bytes=retained, prepared=prepare)


def restore_report(path):
    """Restore an ordinary report for a fixed reader that expects that path."""
    from .rpe_q3_coordinator import _sync_directory

    if path.name not in ROUND_REPORTS or path.resolve() != path:
        raise ValueError('Unexpected PBS report path')
    packed = archive_path(path)
    if path.exists() or not packed.exists():
        return False
    info = _regular(packed)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix='.round-report-', delete=False) as output:
        temporary = Path(output.name)
        try:
            with gzip.open(packed, 'rb') as source:
                shutil.copyfileobj(source, output, length=1024**2)
            output.flush()
            os.fchmod(output.fileno(), info.st_mode & 0o7777)
            os.utime(temporary, ns=(info.st_atime_ns, info.st_mtime_ns))
            os.fsync(output.fileno())
            if _identity(_regular(packed)) != _identity(info):
                raise ValueError('Packed PBS report changed during restoration')
            os.link(temporary, path)
            _sync_directory(path.parent)
        finally:
            temporary.unlink(missing_ok=True)
    return True
