"""Disposable node-local inputs. Each job pins its own links across cache evictions."""
import hashlib
import os
import shutil
import tempfile
from pathlib import Path

from .rpe_preparation_artifacts import artifact_hash, hchain_q3_hashes


def local_dir(root, node):
    base = Path(os.environ.get('RPE_LITE_LOCAL', tempfile.gettempdir()))
    # Isolate independent owners and successive RUNs in a shared /tmp.
    tag = hashlib.sha256(f'{root}:{node}'.encode()).hexdigest()[:20]
    return base/f'rpe-lite-{os.getuid()}'/tag


def trim(cache, fraction, required):
    usage = shutil.disk_usage(cache)
    limit = int(usage.total*fraction)
    entries = []
    used = 0
    for path in cache.iterdir():
        if len(path.name) != 64:
            continue
        try:
            stat = path.stat()
        except FileNotFoundError:
            continue
        used += stat.st_size
        entries.append((stat.st_mtime_ns, path, stat.st_size))
    free = usage.free
    for _, path, size in sorted(entries):
        if used <= limit and free >= required:
            break
        path.unlink(missing_ok=True)
        used -= size
        if free < required:
            free = shutil.disk_usage(cache).free


def stage_inputs(req, shared, local, work, cache_enabled):
    digests = (req['preparation']['inputs'] if 'preparation' in req else hchain_q3_hashes(req))
    private = work/'input-cas'
    cache = local/'cache'
    for sha in set(digests.values()):
        artifact_hash(sha)
        original = shared/sha[:2]/sha
        destination = private/sha[:2]/sha
        destination.parent.mkdir(exist_ok=True, parents=True)
        if not cache_enabled:
            shutil.copyfile(original, destination)
            continue
        source = cache/sha
        try:
            os.link(source, destination)
        except FileNotFoundError:
            # A complete private copy also pins the bytes if an eviction races this fill.
            shutil.copyfile(original, destination)
            try:
                os.link(destination, source)
            except FileExistsError:
                pass
    return private
