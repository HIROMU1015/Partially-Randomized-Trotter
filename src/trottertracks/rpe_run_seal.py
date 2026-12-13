"""Seal of a compacted, ended PBS RUN (stage 3 of docs/research/rpe_storage_lifecycle.md).

After the RUN lifecycle has compacted an ended RUN, the seal lists every
entry of the RUN with the SHA-256 of each regular file and records the RUN's
allocated bytes by the walk the storage measurement uses. Everything lives in
`<run>/RUN_SEAL/`:

* `MANIFEST.jsonl.gz`: one JSON line per entry, in walk order (sorted names,
  depth first): `p` relative path, `t` type (`f` file, `d` directory, `l`
  symlink, `o` other); files add `s` size, `m` mtime_ns, `i` inode and `h`
  SHA-256 (null with `e` "EACCES" for a non-empty file that cannot be read);
  symlinks add `l` target.
* `PARTIAL.jsonl`: the manifest while it is being written (resumable).
* `SEAL.json` (`RPE_RUN_SEAL_V1`): end evidence, historical mutation marker,
  allocated bytes before the lifecycle and after it, counts, manifest digest.
* `VERIFIED.json`: the time of the latest file-list verification.
* `BROKEN.json`: what a verification found changed; the RUN is sealed again.

The listing and comparison ignore SQLite shared-memory sidecars by name: a
regular file ending in `-shm` with a regular sibling at the name without that
suffix. SQLite may update this transient index even on a read-only open.
The database, `-wal`, and `-journal` remain covered by the seal. Comparison
also skips matching rows in earlier manifests without changing their digest.

The storage measurement (rpe_worker_storage.sealed_run_bytes) reuses the
sealed subtotal instead of measuring the RUN again while the end evidence and
mutation marker are the recorded ones and the list was verified recently.
Managed writers change the marker; the daily verification catches others.
Nothing here changes a file outside RUN_SEAL/.
"""

import gzip
import hashlib
import json
import os
from pathlib import Path
import stat

from .rpe_worker_storage import (RUN_SEAL_DIRECTORY, RUN_SEAL_RECORD, RUN_SEAL_SCHEMA, RUN_SEAL_VERIFIED,
                                 _historical_storage_marker)

MANIFEST = 'MANIFEST.jsonl.gz'
PARTIAL = 'PARTIAL.jsonl'
BROKEN = 'BROKEN.json'
VERIFY_SECONDS = 86400
CHUNK = 8 << 20
SQLITE_SHM_SUFFIX = '-shm'
# The partial-list cursor counts entries in this version's walk order.
LEGACY_LIST_VERSION = 1
LIST_VERSION = 2
# Entries below the RUN that change on their own while it stays sealed: the
# lifecycle's progress record and the historical mutation marker. The seal's
# own directory is written after the list.
_EXCLUDED_TOP = frozenset({RUN_SEAL_DIRECTORY, 'RUN_LIFECYCLE.json', 'RUN_LIFECYCLE.json.tmp'})


class Interrupted(Exception):
    """`stop()` asked to end while a file was being hashed."""


def seal_directory(run):
    return Path(run)/RUN_SEAL_DIRECTORY


def excluded_top(run):
    return _EXCLUDED_TOP | {_historical_storage_marker(run).name}


def _has_regular_shm_base(path):
    """For a `-shm` pathname, test for a regular sibling at the name without the suffix."""
    base = path.parent / path.name[:-len(SQLITE_SHM_SUFFIX)]
    try:
        return stat.S_ISREG(base.lstat().st_mode)
    except (FileNotFoundError, NotADirectoryError):
        return False


def walk(run, *, include_sqlite_shm=False):
    """(relative path, lstat) of sealed entries, sorted names, depth first.

    The order equals sorting by the tuple of path components, which lets two
    lists of the same RUN be compared in one pass. A regular `-shm` file with
    a regular sibling at the name without the suffix is skipped, except when
    continuing an earlier partial list whose cursor counted these entries.
    """
    run = Path(run)
    skipped = excluded_top(run)

    def visit(directory, prefix):
        with os.scandir(directory) as entries:
            names = sorted(entry.name for entry in entries)
        for name in names:
            if not prefix and name in skipped:
                continue
            path = directory/name
            try:
                info = path.lstat()
            except FileNotFoundError:
                continue
            if (not include_sqlite_shm and name.endswith(SQLITE_SHM_SUFFIX)
                    and stat.S_ISREG(info.st_mode) and _has_regular_shm_base(path)):
                continue
            relative = prefix+name
            yield relative, info
            if stat.S_ISDIR(info.st_mode):
                yield from visit(path, relative+'/')
    yield from visit(run, '')


def _order(relative):
    return tuple(relative.split('/'))


def describe(run, relative, info):
    """The manifest line of an entry, without the digest of a file."""
    if stat.S_ISDIR(info.st_mode):
        return dict(p=relative, t='d')
    if stat.S_ISREG(info.st_mode):
        return dict(p=relative, t='f', s=info.st_size, m=info.st_mtime_ns, i=info.st_ino)
    if stat.S_ISLNK(info.st_mode):
        return dict(p=relative, t='l', l=os.readlink(Path(run)/relative))
    return dict(p=relative, t='o')


def same_entry(saved, current):
    """True when a manifest line still describes the entry (digest aside)."""
    return {key: value for key, value in saved.items() if key not in ('h', 'e')} == current


EMPTY_SHA256 = hashlib.sha256().hexdigest()


def file_sha256(path, stop=lambda: False):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        while chunk := stream.read(CHUNK):
            digest.update(chunk)
            if stop():
                raise Interrupted(str(path))
    return digest.hexdigest()


def read_manifest(path):
    """Manifest lines of a gzip manifest or a plain partial list, in order."""
    opener = gzip.open if str(path).endswith('.gz') else open
    with opener(path, 'rb') as stream:
        for line in stream:
            yield json.loads(line)


class _Previous:
    """Digests of an earlier manifest, looked up in walk order."""

    def __init__(self, path):
        self.rows = read_manifest(path) if path is not None and Path(path).is_file() else iter(())
        self.row = next(self.rows, None)

    def digest(self, current):
        key = _order(current['p'])
        while self.row is not None and _order(self.row['p']) < key:
            self.row = next(self.rows, None)
        if self.row is not None and self.row['p'] == current['p'] and same_entry(self.row, current):
            return self.row.get('h')
        return None


def write_partial(run, entries, state, *, stop, flush, mutation, batch=1000):
    """Append manifest lines after `state['entries']` lines; returns True when the walk is complete.

    `state` keeps `entries` (lines written) and `offset` (their bytes). A line
    is durable before `state` counts it, and a longer partial list (an append
    after the last recorded state) is cut back. `flush(lines)` is called after
    each durable batch; `mutation()` is the context for writes to the RUN.
    Raises Interrupted when `stop()` ends hashing.
    """
    directory = seal_directory(run)
    partial = directory/PARTIAL
    previous = _Previous(directory/MANIFEST)
    with mutation():
        directory.mkdir(exist_ok=True)
        with open(partial, 'ab') as stream:
            stream.truncate(state.get('offset', 0))
    skip = state.get('entries', 0)
    lines = []
    # Names of one hard-linked file share its digest: [digest, names still to come].
    linked = {}

    def durable():
        if not lines:
            return
        with mutation():
            with open(partial, 'ab') as stream:
                stream.write(b''.join(lines))
                stream.flush()
                os.fsync(stream.fileno())
                state['offset'] = stream.tell()
        state['entries'] = state.get('entries', 0)+len(lines)
        written = len(lines)
        lines.clear()
        flush(written)

    for index, (relative, info) in enumerate(entries):
        if index < skip:
            continue
        line = describe(run, relative, info)
        if line['t'] == 'f':
            key = None
            if info.st_nlink > 1:
                key = (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)
            reused = previous.digest(line)
            if reused is not None:
                state['reused_files'] = state.get('reused_files', 0)+1
            elif key in linked:
                reused = linked[key][0]
                state['linked_files'] = state.get('linked_files', 0)+1
            elif line['s'] == 0:
                reused = EMPTY_SHA256  # Nothing to read, even when the file cannot be opened.
            else:
                try:
                    reused = file_sha256(Path(run)/relative, stop)
                except Interrupted:
                    durable()
                    raise
                except PermissionError:
                    # Listed without a digest; the seal counts it and the metadata check still covers it.
                    line['e'] = 'EACCES'
                    state['unreadable_files'] = state.get('unreadable_files', 0)+1
                else:
                    state['hashed_bytes'] = state.get('hashed_bytes', 0)+line['s']
            line['h'] = reused
            if key is not None and reused is not None:
                entry = linked.setdefault(key, [reused, info.st_nlink])
                entry[1] -= 1
                if entry[1] <= 0:  # Every name seen; a link outside the RUN keeps its entry.
                    del linked[key]
        lines.append((json.dumps(line, separators=(',', ':'))+'\n').encode())
        if len(lines) >= batch:
            durable()
            if stop():
                return False
    durable()
    return True


def install_manifest(run, scratch, *, mutation):
    """Compress the complete partial list into MANIFEST.jsonl.gz; returns (sha256, size)."""
    directory = seal_directory(run)
    staged = Path(scratch)/MANIFEST
    with open(directory/PARTIAL, 'rb') as source, gzip.open(staged, 'wb', compresslevel=6) as target:
        while chunk := source.read(CHUNK):
            target.write(chunk)
    digest, size = file_sha256(staged), staged.stat().st_size
    with mutation():
        temporary = directory/(MANIFEST+'.tmp')
        with open(staged, 'rb') as source, open(temporary, 'wb') as target:
            while chunk := source.read(CHUNK):
                target.write(chunk)
            target.flush()
            os.fsync(target.fileno())
        temporary.replace(directory/MANIFEST)
        (directory/PARTIAL).unlink()
        fd = os.open(directory, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    return digest, size


def compare(run, manifest, *, stop=lambda: False, limit=20):
    """Differences between the RUN and its manifest by metadata (no hashing), at most `limit`.

    Returns (differences, counts). Raises Interrupted when `stop()` ends it.
    """
    differences = []
    counts = dict(files=0, directories=0, links=0, other=0, file_bytes=0)
    names = dict(f='files', d='directories', l='links', o='other')
    run = Path(run)
    saved = (row for row in read_manifest(manifest)
             if not (row['p'].endswith(SQLITE_SHM_SUFFIX) and row['t'] == 'f'
                     and _has_regular_shm_base(run/row['p'])))
    row = next(saved, None)
    for index, (relative, info) in enumerate(walk(run)):
        if index % 4096 == 0 and stop():
            raise Interrupted(str(run))
        current = describe(run, relative, info)
        counts[names[current['t']]] += 1
        counts['file_bytes'] += current.get('s', 0)
        key = _order(relative)
        while row is not None and _order(row['p']) < key:
            differences.append(dict(path=row['p'], change='removed'))
            row = next(saved, None)
        if row is not None and row['p'] == relative:
            if not same_entry(row, current):
                differences.append(dict(path=relative, change='changed'))
            row = next(saved, None)
        else:
            differences.append(dict(path=relative, change='added'))
        if len(differences) >= limit:
            return differences, counts
    while row is not None and len(differences) < limit:
        differences.append(dict(path=row['p'], change='removed'))
        row = next(saved, None)
    return differences, counts


def read_seal(run):
    try:
        seal = json.loads((seal_directory(run)/RUN_SEAL_RECORD).read_bytes())
    except (OSError, ValueError):
        return None
    return seal if isinstance(seal, dict) and seal.get('schema') == RUN_SEAL_SCHEMA else None


def verified_epoch(run, seal):
    try:
        later = json.loads((seal_directory(run)/RUN_SEAL_VERIFIED).read_bytes())
    except (OSError, ValueError):
        return seal.get('sealed_epoch')
    if isinstance(later, dict) and later.get('sealed_epoch') == seal.get('sealed_epoch'):
        return later.get('verified_epoch')
    return seal.get('sealed_epoch')


def manifest_matches(run, seal):
    path = seal_directory(run)/MANIFEST
    try:
        return (path.stat().st_size == seal['manifest']['size']
                and file_sha256(path) == seal['manifest']['sha256'])
    except (OSError, KeyError, TypeError):
        return False
