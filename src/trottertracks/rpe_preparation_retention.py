"""Restore archived preparation inputs for a pinned run."""
from contextlib import contextmanager, nullcontext
from functools import lru_cache
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import subprocess
import tempfile


from .rpe_preparation_artifacts import ArtifactCache, artifact_hash


def file_sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


@contextmanager
def verified_bundle(sha, cache_directory):
    """Keep reconstructed bytes private until they match the frozen digest."""
    cache = ArtifactCache(cache_directory) if cache_directory is not None else None
    target = cache.path(sha) if cache is not None else None
    from .rpe_worker_storage import historical_storage_mutation
    with historical_storage_mutation(target) if target is not None else nullcontext():
        if target is not None:
            target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='.rpe-rebuild-', dir=target.parent if target else None) as temporary:
            packed = Path(temporary) / 'input.bundle'
            yield packed, target


def publish_bundle(packed, target, sha):
    if file_sha256(packed) != sha:
        raise ValueError('Rebuilt bundle SHA-256 differs from the frozen REQUEST')
    status = 'VERIFIED'
    if target is not None:
        with packed.open('rb') as stream:
            os.fsync(stream.fileno())
        try:
            os.link(packed, target)
        except FileExistsError:
            if target.is_symlink() or not target.is_file() or file_sha256(target) != sha:
                raise ValueError('Existing cache entry differs from the frozen REQUEST')
            status = 'ALREADY_PRESENT'
        else:
            status = 'RESTORED'
            fd = os.open(target.parent, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
    return status


def assemble_archive_bundle(archive, recipe, destination):
    entries = archive/'pack-entries.bin'
    size = entries.stat().st_size
    with entries.open('rb') as source, destination.open('wb') as target:
        target.write(bytes.fromhex(recipe['header']))
        for offset, length in recipe['entries']:
            if offset < 0 or length <= 0 or offset + length > size:
                raise ValueError('Archive Git pack entry has an invalid range')
            source.seek(offset)
            while length:
                chunk = source.read(min(length, 1024**2))
                if not chunk:
                    raise ValueError('Archive Git pack entry is truncated')
                target.write(chunk)
                length -= len(chunk)
        target.write(bytes.fromhex(recipe['trailer']))


def archive_bundle_ref(ref):
    return re.fullmatch(r'refs/rpe-preparation/input-bundles/(inputs|base)-([0-9a-f]{40})', ref)


def restore(request, sha, repository=None, cache_directory=None, *, archive=None):
    """Rebuild one delivery bundle, optionally publishing it to a cache."""
    sha = artifact_hash(sha)
    spec = request['preparation']
    rows = [row for row in spec['input_git_bundles'] if row['sha256'] == sha]
    if len(rows) != 1 or rows[0].get('workspace_objects'):
        raise ValueError('SHA does not identify a reconstructible input bundle in REQUEST')
    ref = rows[0]['ref']
    match = archive_bundle_ref(ref)
    if match is None or (archive is None and match[1] != 'inputs'):
        raise ValueError('Only declared inputs-* bundles or archived base-* bundles are supported')
    source = spec['source']['commit']
    if re.fullmatch(r'[0-9a-f]{40}', source) is None:
        raise ValueError('REQUEST must declare a fixed preparation SOURCE')
    tip = match[2]
    locators = sorted({(entry['commit'], entry['path']) for entry in spec['input_hashes']})
    with verified_bundle(sha, cache_directory) as (packed, target):
        if archive is not None:
            archive = Path(archive)
            with gzip.open(archive / (sha + '.recipe.json.gz'), 'rt') as stream:
                recipe = json.load(stream)
            if (recipe['sha256'], recipe['source'], recipe['ref']) != (sha, source, ref):
                raise ValueError('Archive recipe differs from the frozen REQUEST')
            assemble_archive_bundle(archive, recipe, packed)
        else:
            repository = Path(repository or spec['controller_root']).resolve(strict=True)
            actual = subprocess.check_output(
                ['git', 'rev-parse', '--verify', ref + '^{commit}'], cwd=repository,
                text=True, stderr=subprocess.PIPE,
            ).strip()
            if actual != tip:
                raise ValueError('Input ref no longer points to the commit recorded in REQUEST')
            from .rpe_preparation_bridge import build_preparation_git_bundle
            shared_directories = rows[0].get('fixed_shared_git_objects')
            options = (dict(direct_header=True, shared_object_directories=shared_directories)
                       if shared_directories else {})
            build_preparation_git_bundle(repository, ref, [source], locators, packed, **options)
        status = publish_bundle(packed, target, sha)
        return dict(status=status, source=source, ref=ref, input_head=tip, sha256=sha,
                    bytes=packed.stat().st_size, input_locators=len(locators))


def restore_cache_bundle(archive, sha, cache_directory=None):
    """Recover one archived cache file at its original content address."""
    sha = artifact_hash(sha)
    receipt = json.loads((archive/'ARCHIVE.json').read_bytes())
    if receipt['schema'] != 'RPE_PREPARATION_CACHE_PACK_ARCHIVE_V1' or sha not in receipt['bundles']:
        raise ValueError('SHA is absent from the delivery-cache archive: '+sha)
    with gzip.open(archive/(sha+'.recipe.json.gz'), 'rt') as stream:
        recipe = json.load(stream)
    if recipe['sha256'] != sha:
        raise ValueError('Delivery-cache archive recipe SHA differs: '+sha)
    with verified_bundle(sha, cache_directory) as (packed, target):
        assemble_archive_bundle(archive, recipe, packed)
        if packed.stat().st_size != receipt['bundles'][sha]['bytes']:
            raise ValueError('Delivery-cache bundle size differs: '+sha)
        return publish_bundle(packed, target, sha)


def archive_directories(cache_root):
    """Return stable candidate catalog paths, including not-yet-created ones.

    Cache only the path mapping, never a snapshot of which catalogs exist.
    Publication may create either the archive parent or the catalog later.
    """
    root = Path(cache_root)
    if root.name != 'artifacts' or root.parent.name != 'distributed':
        return ()
    run = root.parent.parent
    directories = []
    config = run/'CONTROLLER_CONFIG.json'
    if config.is_file():
        state = json.loads(config.read_bytes()).get('state_directory')
        if state:
            directories.append(Path(state).resolve().parent/'archives/preparation-inputs')
    # Legacy central releases may have no state_directory binding.
    for parent in run.parents:
        for name in ('preparation-inputs','delivery-cache'):
            directories.append(parent/'archives'/name)
    return tuple(dict.fromkeys(directories))


@lru_cache(maxsize=16)
def _archive_catalog(directory, revision):
    """One index of existing reclamation receipts, refreshed on atomic publication."""
    catalog = {}
    if directory.name == 'delivery-cache':
        for marker in sorted(directory.glob('*/ARCHIVE.json')):
            archive = marker.parent
            if archive.name.startswith('.') or archive.is_symlink() or marker.is_symlink():
                continue  # The original cache still owns any unpublished stage.
            record = json.loads(marker.read_bytes())
            if record['schema'] != 'RPE_PREPARATION_CACHE_PACK_ARCHIVE_V1':
                raise ValueError('Unknown delivery-cache archive schema')
            root = Path(record['cache_directory'])
            if not root.is_absolute() or root.name != 'artifacts' or root.parent.name != 'distributed':
                raise ValueError('Invalid archived delivery cache path')
            for sha in record['bundles']:
                artifact_hash(sha)
                catalog.setdefault((root, sha), (archive, str(archive),
                    dict(kind='DELIVERY_CACHE', source_path=str(root/sha[:2]/sha))))
        return catalog
    for marker in sorted(directory.glob('*.reclaimed.json')):
        record = json.loads(marker.read_bytes())
        archive = directory/marker.name.removesuffix('.reclaimed.json')
        for sha, row in record['bundles'].items():
            artifact_hash(sha)
            source = Path(row['source_path'])
            if source.name != sha or source.parent.name != sha[:2] or not source.is_absolute():
                raise ValueError('Invalid reclaimed preparation cache path')
            catalog.setdefault((source.parent.parent, sha), (archive, record['archive'], row))
    return catalog


def archived_bundle(sources, sha, *, catalogs=None, known=None):
    # Several prior runs normally share one catalog. Stat and load each
    # directory at most once per batch. A known exact-SHA hit does not probe
    # nonexistent ancestors; a miss discovers new catalogs immediately.
    if catalogs is None:
        catalogs = {}
    if known is None:
        known = set()

    def catalog(directory):
        if directory in catalogs:
            return catalogs[directory]
        if directory not in known:
            # Both catalog types share the archive parent. One failed
            # metadata lookup skips both nonexistent children.
            parent_key = ('archive-parent', directory.parent)
            if parent_key not in catalogs:
                try:
                    catalogs[parent_key] = stat.S_ISDIR(directory.parent.stat().st_mode)
                except (FileNotFoundError, NotADirectoryError):
                    catalogs[parent_key] = False
            if not catalogs[parent_key]:
                catalogs[directory] = {}
                return catalogs[directory]
        try:
            info = directory.stat()
        except (FileNotFoundError, NotADirectoryError):
            info = None
        if info is None or not stat.S_ISDIR(info.st_mode):
            known.discard(directory)
            catalogs[directory] = {}
        else:
            known.add(directory)
            revision = (info.st_dev, info.st_ino, info.st_mtime_ns, info.st_ctime_ns)
            catalogs[directory] = _archive_catalog(directory, revision)
        return catalogs[directory]

    # Known directories retain the ordered run preference. Discovering an
    # alternative copy is unnecessary once these exact SHA bytes are found.
    for known_only in (True, False):
        for root, directories in sources.items():
            for directory in directories:
                if known_only and directory not in known:
                    continue
                item = catalog(directory).get((root, sha))
                if item is not None:
                    return root, item
    return None


def restore_archived_bundle(item, root, sha, destination):
    """Restore a predecessor's declared bundle directly into the requesting CAS."""
    archive, declared, row = item
    if row.get('kind') == 'DELIVERY_CACHE':
        if (archive.is_symlink() or Path(declared).resolve() != archive.resolve()
                or row['source_path'] != str(root/sha[:2]/sha)):
            raise ValueError('Delivery-cache archive locator differs: '+sha)
        receipt = json.loads((archive/'ARCHIVE.json').read_bytes())
        if receipt['cache_directory'] != str(root):
            raise ValueError('Delivery-cache archive owner differs: '+sha)
        return restore_cache_bundle(archive, sha, destination)
    run = root.parent.parent
    request = Path(row['request'])
    if (archive.is_symlink() or Path(declared).resolve() != archive.resolve()
            or row['run_id'] != run.name or row['source_path'] != str(root/sha[:2]/sha)
            or not request.resolve().is_relative_to(run/'jobs')):
        raise ValueError('Reclaim receipt does not match the original preparation cache: '+sha)
    receipt = json.loads((archive/'ARCHIVE.json').read_bytes())
    raw = request.read_bytes()
    request_sha = hashlib.sha256(raw).hexdigest()
    if not any(entry['artifact_sha256'] == sha and entry['request'] == str(request)
               and entry['request_sha256'] == request_sha
               for entry in receipt['requests']):
        raise ValueError('Archived preparation REQUEST differs: '+sha)
    return restore(json.loads(raw), sha, archive=archive, cache_directory=destination)


def restore_run(run, archive, cache_directory=None):
    """Restore a run's original bundle paths before using its fixed Resume."""
    run = run.resolve(strict=True)
    receipt = json.loads((archive/'ARCHIVE.json').read_bytes())
    results = {}
    for row in receipt['requests']:
        original = Path(row['request'])
        owner = original.parents[3]
        if owner.name != run.name:
            continue
        request_path = run/original.relative_to(owner)
        if file_sha256(request_path) != row['request_sha256']:
            raise ValueError('Archived run REQUEST changed: ' + str(request_path))
        sha = row['artifact_sha256']
        if sha not in results:
            results[sha] = restore(json.loads(request_path.read_bytes()), sha, archive=archive,
                                   cache_directory=cache_directory or run/'distributed/artifacts')
    if not results:
        raise ValueError('Archive does not contain the specified run')
    return dict(run_id=run.name, bundles=list(results.values()))


def restore_resume_archives(state, run):
    """Rehydrate only cache entries explicitly reclaimed from the selected run."""
    run = Path(run).resolve(strict=True)
    archives = Path(state).resolve().parent / 'archives/preparation-inputs'
    cache = ArtifactCache(run / 'distributed/artifacts')
    result = {'restored': [], 'already_present': []}
    found = set()
    for marker in sorted(archives.glob('*.reclaimed.json')):
        record = json.loads(marker.read_bytes())
        directory = archives / marker.name.removesuffix('.reclaimed.json')
        selected = {sha: row for sha, row in record['bundles'].items() if row['run_id'] == run.name}
        if not selected:
            continue
        if Path(record['archive']).resolve() != directory.resolve() or directory.is_symlink():
            raise ValueError('Reclaim receipt points outside its archive')
        receipt = json.loads((directory / 'ARCHIVE.json').read_bytes())
        requests = {row['artifact_sha256']: row for row in receipt['requests']
                    if Path(row['request']).parents[3].resolve() == run}
        for sha, row in selected.items():
            path = cache.path(sha)
            request = Path(row['request'])
            if (row['source_path'] != str(path) or not request.resolve().is_relative_to(run / 'jobs')
                    or requests.get(sha, {}).get('request') != str(request)
                    or file_sha256(request) != requests[sha]['request_sha256']):
                raise ValueError('Reclaim receipt does not match the frozen request: ' + sha)
            if sha in found:
                continue
            found.add(sha)
            if path.is_file():
                if path.is_symlink() or file_sha256(path) != sha:
                    raise ValueError('Existing preparation cache entry differs: ' + sha)
                result['already_present'].append(sha)
                continue
            restored = restore(json.loads(request.read_bytes()), sha, archive=directory, cache_directory=cache.root)
            name = 'restored' if restored['status'] == 'RESTORED' else 'already_present'
            result[name].append(sha)
    return result
