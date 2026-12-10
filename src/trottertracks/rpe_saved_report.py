"""Lossless storage for closed PBS round reports."""

import errno
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import time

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


def report_revision(stat):
    """One saved report version: inode, size and modification time."""
    return f'{stat.st_ino}-{stat.st_size}-{stat.st_mtime_ns}'


def methods_sidecar_path(path):
    """`ROUND_RESULT.methods.json` beside the ordinary report name."""
    path = Path(path)
    return path.with_name(path.name.removesuffix('.gz').removesuffix('.json') + '.methods.json')


def write_methods_sidecar(path, methods, *, stat=None):
    """Record each method's stop reason for this exact saved report version.

    A large H-chain report takes minutes and many GB to parse. Workers need
    only the per-method stop reasons when they claim or restart a package.
    """
    write_method_checkpoint(path, methods, revision=report_revision(stat) if stat is not None else None)


def saved_report_methods(path):
    """Per-method stop reasons of the current saved report, or None if not recorded for it."""
    path = Path(path)
    try:
        stat = saved_report_path(path).stat()
        value = json.loads(methods_sidecar_path(path).read_bytes())
    except (OSError, ValueError):
        return None
    if (not isinstance(value, dict) or value.get('revision') != report_revision(stat)
            or not isinstance(value.get('methods'), dict)):
        return None
    if not all(isinstance(row, dict) and 'stop_reason' in row for row in value['methods'].values()):
        return None
    return {name: {'stop_reason': row['stop_reason']} for name, row in value['methods'].items()}


_STALE_RETRIES = 5


def read_saved_report(path, **options):
    # Another NFS client may atomically replace a shared report between the
    # open and the read. The old handle then fails with ESTALE; reopening the
    # same path reads the complete replacement. Other errors are unchanged.
    for attempt in range(_STALE_RETRIES + 1):
        try:
            with open_saved_report(path) as source:
                return json.loads(source.read(), **options)
        except OSError as error:
            if error.errno != errno.ESTALE or attempt == _STALE_RETRIES:
                raise
            time.sleep(0.05 * (attempt + 1))


def write_method_checkpoint(path, methods, *, revision=None):
    """Cache only the resume fields of the exact report that was published."""
    report = saved_report_path(path)
    revision = report_revision(report.stat()) if revision is None else revision
    state = {name: dict(stop_reason=row.get('stop_reason'),
                       execution_holds=row.get('execution_holds', []))
             for name, row in methods.items()}
    destination = methods_sidecar_path(path)
    checkpoint = dict(revision=revision, methods=state)
    try:
        if json.loads(destination.read_bytes()) == checkpoint:
            return state
    except (OSError, ValueError):
        pass
    with tempfile.NamedTemporaryFile('w', dir=destination.parent, prefix='.report-resume-', delete=False) as output:
        temporary = Path(output.name)
        try:
            json.dump(checkpoint, output, separators=(',', ':'))
            output.flush()
            os.fsync(output.fileno())
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    try:
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
    return state


def read_method_checkpoint(path):
    """Read the small checkpoint, or reconstruct it once for an older report."""
    path = Path(path)
    while True:
        report = saved_report_path(path)
        try:
            revision = report_revision(report.stat())
        except FileNotFoundError:
            if saved_report_path(path) != report:
                continue
            return {}
        try:
            saved = json.loads(methods_sidecar_path(path).read_bytes())
            if saved['revision'] == revision:
                methods = saved['methods']
                if (isinstance(methods, dict) and all(isinstance(row, dict)
                        and 'stop_reason' in row and isinstance(row.get('execution_holds'), list)
                        for row in methods.values())):
                    if report_revision(saved_report_path(path).stat()) == revision:
                        return methods
                    continue
        except (OSError, ValueError, KeyError, TypeError):
            pass
        # Legacy sidecars can contain just the stop reasons. Restore the
        # missing holds once and bind them to the exact report revision.
        try:
            methods = read_saved_report(report).get('methods', {})
            if report_revision(saved_report_path(path).stat()) != revision:
                continue
        except FileNotFoundError:
            continue
        try:
            return write_method_checkpoint(path, methods, revision=revision)
        except OSError:
            return methods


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


PREVIOUS_LOG = 'ROUND_REPORTS_PREVIOUS.jsonl'


def previous_archive_path(path, content_sha256):
    """A name no saved-report reader opens, keyed by the archived report's content."""
    return path.with_name(f'{path.stem}.previous-{content_sha256[:16]}.json.gz')


def retire_previous_archive(path, *, current_sha256=None):
    """Keep an archive that differs from the ordinary report under a previous-version name.

    Readers open the ordinary name whenever it exists, so the ordinary report
    is the current one and the archive is from before the part rewrote it.
    The archive is logged (`ROUND_REPORTS_PREVIOUS.jsonl` beside it: name,
    size, SHA-256 of its bytes and content, mtime) and renamed, never removed;
    the ordinary report is untouched. Returns the log row, or None when there
    is no differing archive.
    """
    from .rpe_q3_coordinator import _sync_directory

    path = Path(path)
    if path.name not in ROUND_REPORTS or path.resolve() != path:
        raise ValueError('Unexpected PBS report path')
    packed = archive_path(path)
    if not path.exists() or not (packed.exists() or packed.is_symlink()):
        return None
    current_info = _regular(path)
    before = _regular(packed)
    content = report_sha256(packed)
    current = current_sha256 or report_sha256(path)
    if content == current:
        return None
    with packed.open('rb') as source:
        stored = hashlib.file_digest(source, 'sha256').hexdigest()
    if _identity(_regular(packed)) != _identity(before) or _identity(_regular(path)) != _identity(current_info):
        raise ValueError('PBS report changed while retiring its previous archive')
    target = previous_archive_path(path, content)
    if (target.exists() or target.is_symlink()) and not (
            _regular(target) and os.path.samefile(target, packed)):
        raise ValueError('Another previous PBS report archive has this name: ' + str(target))
    row = dict(report=path.name, previous=target.name, archive_sha256=stored, content_sha256=content,
               bytes=before.st_size, allocated=before.st_blocks * 512, mtime_ns=before.st_mtime_ns,
               current_sha256=current, current_mtime_ns=current_info.st_mtime_ns, retired_epoch=time.time())
    with (path.parent / PREVIOUS_LOG).open('ab') as log:
        log.write((json.dumps(row, separators=(',', ':')) + '\n').encode())
        log.flush()
        os.fsync(log.fileno())
    if not target.exists():
        os.link(packed, target)
    _sync_directory(path.parent)
    packed.unlink()
    _sync_directory(path.parent)
    return row


def compact_report(path, *, prepare=False, check_compatible=None):
    """Verify the original bytes before retiring the ordinary name.

    An existing archive with other content is from before the part rewrote
    the ordinary report; it is kept under a previous-version name first.
    """
    from .rpe_q3_coordinator import _sync_directory

    if path.name not in ROUND_REPORTS or path.resolve() != path:
        raise ValueError('Unexpected PBS report path')
    if not path.exists():
        return None
    original = _regular(path)
    if original.st_nlink != 1:
        return None
    packed = archive_path(path)
    previous = None
    if packed.exists() or packed.is_symlink():
        _regular(packed)
        expected = report_sha256(path)
        previous = retire_previous_archive(path, current_sha256=expected)
    if packed.exists() or packed.is_symlink():
        _regular(packed)
    else:
        result = _publish_compressed(path, packed)
        if result is None:
            return None if previous is None else dict(previous=previous)
        expected, copied = result
        if _identity(copied) != _identity(original):
            raise ValueError('PBS report changed before compression')
    if report_sha256(packed) != expected or _identity(_regular(path)) != _identity(original):
        raise ValueError('Packed PBS report differs from its original')
    storage = _regular(packed)
    retained = storage.st_blocks * 512
    if retained >= original.st_blocks * 512:
        return None if previous is None else dict(previous=previous)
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
    data = dict(original_sha256=expected, original_bytes=original.st_blocks * 512,
                archive_bytes=retained, prepared=prepare)
    if previous is not None:
        data['previous'] = previous
    return data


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
