"""Persistent delta reader for already saved optimizer job evidence.

Only metadata and saved outcomes are read. The supplied Executor remains the
authority for job identity, route matching and ingestion; no launch, collect,
queue or scientific API is called. A local cache is disposable and is never
substituted for its original evidence locator or hashes.
"""
from collections import OrderedDict, defaultdict
from concurrent.futures import Future, ProcessPoolExecutor, ThreadPoolExecutor
from contextlib import closing
from copy import copy
import ast
import fcntl
import multiprocessing
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
import hashlib
import io
import inspect
import json
import os
import re
from pathlib import Path
import pickle
import socket
import sqlite3
import stat
import subprocess
import sys
import tempfile
import textwrap
import threading
import time
import weakref
import zlib

from . import rpe_method_optimizer as O

SCHEMA = 1
# Keep recently reused exact values in the controller without retaining the
# whole on-disk cache in RAM. The budget counts uncompressed serialization.
DECODED_CACHE_BYTES = 64 * 1024**2
MARKERS = ('REQUEST.json', 'OUTCOME.json', 'COLLECTED_OUTCOME.json',
           'COLLECT_SUPERVISION.json', 'CASE_INPUTS.json', 'SOURCE.json',
           'PROCESS_RETURN.json', 'LAUNCH.json', 'STARTING.json',
           'SUPERVISION.json', 'DRY_CHECK.json', 'RESOLVED_REQUEST.json',
           'WORKER_STATE.json', 'ASSIGNMENT.json')
REUSE_HOOKS = ('job_dir', 'same_route', 'prior_route_fields', 'route', 'expected_for',
               'pf_template_source', 'ingest', 'scope_unknown', 'prior_same_route', 'ingest_prior')
DISTRIBUTED_INGEST_WRAPPER = '''\
def ingest(self, job, proposal, calls):
    answer = super().ingest(job, proposal, calls)
    if calls == 0:
        self.record_prior_result_reuse(job)
    return answer
'''
# This implementation only adds scope to UNKNOWN records, which the cache
# never accepts. A changed implementation falls back to full source hashing.
DISTRIBUTED_UNKNOWN_SCOPE_SHA256 = '92f6f5e832b03e5e323d594c7eab4e8a0ae10d2bcfd3543d91a3b0d66459547c'

# History lanes share one DB per method. Serialize only connection setup and
# short writes, not filesystem reads, decoding or scientific validation.
_CACHE_LOCKS = weakref.WeakValueDictionary()
_CACHE_LOCKS_GUARD = threading.Lock()


def _cache_lock(path):
    with _CACHE_LOCKS_GUARD:
        lock = _CACHE_LOCKS.get(path)
        if lock is None:
            lock = _CACHE_LOCKS[path] = threading.Lock()
        return lock


def _cache_busy(exc):
    code = getattr(exc, 'sqlite_errorcode', None)
    return (code is not None and code & 0xff in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED)
            or code is None and str(exc) in ('database is locked', 'database table is locked'))


def _trusted_local_cache(path, *, directory=False):
    try:
        info = path.lstat()
        return ((stat.S_ISDIR(info.st_mode) if directory else stat.S_ISREG(info.st_mode))
                and info.st_uid == os.getuid() and not info.st_mode & 0o022
                and path.resolve() == path)
    except OSError:
        return False


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False)


def _pack(value):
    # This database is generated locally by this class; never import a cache
    # received from another host. Binary integers avoid reparsing enormous
    # exact numerator/denominator decimal strings on every preparation run.
    return zlib.compress(pickle.dumps(value, protocol=5), 1)


def _cached_fraction(numerator, denominator):
    """Restore this cache's already normalized Fraction on older runtimes."""
    try:
        return Fraction(numerator, denominator, _normalize=False)
    except TypeError:
        # A future interpreter without either internal constructor remains
        # correct; it merely loses this optional decoding speedup.
        return Fraction(numerator, denominator)


class _LocalExactUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) == ('fractions', 'Fraction'):
            # Original payloads were created from validated Fraction objects,
            # whose integer pairs are already coprime with positive divisor.
            # Avoid doing the same enormous GCD on every warm preparation.
            return getattr(Fraction, '_from_coprime_ints', _cached_fraction)
        return super().find_class(module, name)


def _unpack(value):
    # Compatible with existing local payloads; original JSON and validation
    # paths still construct and normalize Fraction in the usual way.
    return read_local_exact_snapshot(io.BytesIO(zlib.decompress(value)))


def read_local_exact_snapshot(stream):
    """Read locally created data whose Fraction values were already normalized."""
    return _LocalExactUnpickler(stream).load()


def _resolve_in_parent(job, parents):
    """``job.resolve()`` with the parent directory resolved once per window.

    realpath(parent/name) is realpath(parent)/name unless ``name`` itself is
    a symbolic link (or missing); those keep the full resolution.
    """
    parent = job.parent
    resolved = parents.get(parent)
    if resolved is None:
        resolved = parents[parent] = parent.resolve()
    try:
        if stat.S_ISLNK(os.lstat(job).st_mode):
            return job.resolve()
    except FileNotFoundError:
        return job.resolve()
    return resolved/job.name


def _signature(job):
    signature = []
    for name in MARKERS:
        try:
            s = (job / name).stat()
            value = [s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns]
        except FileNotFoundError:
            value = None
        signature.append([name, value])
    return signature


def _decode_outcome(job, signature):
    """CPU-heavy, read-only work in a separate process; no adoption here."""
    if hasattr(sys, 'set_int_max_str_digits'):
        sys.set_int_max_str_digits(0)
    if _signature(job) != signature:
        return None
    outcome, path = O.job_outcome(job)
    for key in ('MSE_lower', 'MSE_upper'):
        if outcome.get(key) is not None:
            outcome[key] = O.frac(outcome[key])
    if _signature(job) != signature:
        return None
    return _pack((outcome, path))


def _hashes(job, signature):
    return {name: hashlib.sha256((job / name).read_bytes()).hexdigest()
            for name, value in signature if value is not None}


def _validation_digest(path):
    """Fingerprint validation code, not unrelated scheduling function bodies.

    Follow the referenced module constants, imports, functions and methods.
    The shared catalog's display/aggregation and
    the signal pipeline's unrelated calculation functions are not readers
    of saved Q3 evidence; include the actual reader/parser and its closure.
    """
    return _validation_digest_bytes(path.name, path.read_bytes())


def _assignment_bindings(node, immutable):
    """Return names of a simple binding, or None if evaluation can have effects."""
    if not isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
        return None
    targets = node.targets if isinstance(node, ast.Assign) else [node.target]
    if not all(isinstance(target, ast.Name) for target in targets):
        return None  # mutation, unpacking or a descriptor may affect another name

    def literal(value):
        if isinstance(value, ast.Name):
            return value.id in immutable
        if isinstance(value, ast.Constant):
            return True
        if isinstance(value, ast.Tuple):
            return all(literal(item) for item in value.elts)
        if isinstance(value, ast.UnaryOp):
            return literal(value.operand)
        if isinstance(value, ast.BinOp):
            return literal(value.left) and literal(value.right)
        return False

    names = [target.id for target in targets]
    value = node.value
    augmented = isinstance(node, ast.AugAssign)
    known_immutable = literal(value) and (not augmented or names[0] in immutable)
    plain_container = ((isinstance(value, (ast.List, ast.Set, ast.Tuple))
                        and all(literal(item) for item in value.elts))
                       or (isinstance(value, ast.Dict) and all(literal(item) for item in value.keys + value.values)))
    simple = known_immutable or (not augmented and (plain_container or value is None or isinstance(value, ast.Name)))
    if isinstance(node, ast.AnnAssign):
        simple = simple and isinstance(node.annotation, (ast.Name, ast.Constant))
    # An annotation without a value does not rebind the global.
    if value is not None:
        immutable.difference_update(names)
        if known_immutable:
            immutable.update(names)
    return names if simple else None


@lru_cache(maxsize=16)
def _validation_digest_bytes(filename, raw, *, prune_imports=True):
    classes = {'rpe_method_optimizer.py': {'Executor'},
               'rpe_optimizer_concurrent.py': {'ConcurrentExecutor', 'DistributedExecutor'},
               'saved_rpe_cost_catalog.py': set(),
               'baseline_signal_pipeline.py': set()}
    if filename not in classes:
        return hashlib.sha256(raw).hexdigest()
    tree = ast.parse(raw)
    funcs = (ast.FunctionDef, ast.AsyncFunctionDef)
    if filename=='saved_rpe_cost_catalog.py':
        roots={'Reader','frac'}
    elif filename=='baseline_signal_pipeline.py':
        roots={'blob'}
    else:
        roots = set(REUSE_HOOKS) | {'_same_fixed_data', 'job_outcome', 'for_method',
                                   'route_supports_configuration', 'split', 'interleave', 'load_json'}
    definitions = defaultdict(list)
    global_names = set()
    immutable = set()
    selected = []
    for node in tree.body:
        bindings = _assignment_bindings(node, immutable) if prune_imports else None
        if bindings is not None:
            for name in bindings:
                definitions[name].append(node)
                global_names.add(name)
            continue
        if isinstance(node, funcs):
            definitions[node.name].append(node)
            global_names.add(node.name)
            immutable.discard(node.name)
        elif isinstance(node, ast.ClassDef):
            immutable.discard(node.name)
            if node.name not in classes[filename]:
                definitions[node.name].append(node)
                global_names.add(node.name)
                continue
            # Include inheritance and class-level declarations as well.
            selected.append(ast.copy_location(ast.ClassDef(name=node.name, bases=node.bases, keywords=node.keywords,
                                         decorator_list=node.decorator_list,
                                         body=[n for n in node.body if not isinstance(n, funcs)]), node))
            for member in node.body:
                if isinstance(member, funcs):
                    definitions[member.name].append(member)
        else:
            selected.append(node)
            # A conditional binding or an arbitrary statement can overwrite
            # the values used to recognize a later simple augmented assignment.
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                if isinstance(node, ast.ImportFrom) and any(alias.name == '*' for alias in node.names):
                    immutable.clear()
                else:
                    immutable.difference_update(alias.asname or alias.name.split('.')[0] for alias in node.names)
            elif not (isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant)):
                immutable.clear()

    used = set()
    def visit(node):
        for dep in ast.walk(node):
            if isinstance(dep, ast.Name) and isinstance(dep.ctx, ast.Load):
                used.add(dep.id)
                if dep.id in global_names:
                    roots.add(dep.id)
            elif isinstance(dep, ast.Attribute):
                receiver = dep.value
                if ((isinstance(receiver, ast.Name) and receiver.id in
                     {'self', 'view', 'cls', 'Executor', 'ConcurrentExecutor', 'DistributedExecutor', 'O'})
                        or (isinstance(receiver, ast.Call) and isinstance(receiver.func, ast.Name)
                            and receiver.func.id == 'super')):
                    roots.add(dep.attr)

    if prune_imports:
        for node in selected:
            visit(node)
    seen = set()
    included = set(selected)
    while roots:
        name = roots.pop()
        if name in seen:
            continue
        seen.add(name)
        for node in definitions.get(name, ()):
            if node not in included:
                selected.append(node)
                included.add(node)
                visit(node)
    if prune_imports and (used & {'globals', 'locals', 'eval', 'exec', '__import__', '__annotations__'} or any(
            isinstance(node, ast.ImportFrom) and any(alias.name == '*' for alias in node.names)
            for node in tree.body)):
        selected = tree.body  # names looked up at runtime cannot be traced statically
    elif prune_imports:
        filtered = []
        for node in selected:
            if isinstance(node, ast.Import):
                aliases = [a for a in node.names if a.name.split('.')[0] not in sys.stdlib_module_names
                           or (a.asname or a.name.split('.')[0]) in used]
                node = ast.copy_location(ast.Import(names=aliases), node)
            elif isinstance(node, ast.ImportFrom) and node.module != '__future__' and (
                    node.level or (node.module or '').split('.')[0] in sys.stdlib_module_names):
                # Relative imports here belong to this package. Unused
                # bindings can change with unrelated controller refactors.
                aliases = [alias for alias in node.names if (alias.asname or alias.name) in used]
                node = ast.copy_location(ast.ImportFrom(module=node.module, names=aliases, level=node.level), node)
            if isinstance(node, (ast.Import, ast.ImportFrom)) and not node.names:
                continue
            filtered.append(node)
        selected = filtered
    return hashlib.sha256('\n'.join(ast.dump(n, include_attributes=False) for n in
                                  sorted(selected, key=lambda n: n.lineno)).encode()).hexdigest()


def _validator(executor):
    # The canonical exact parser and fixed Git-blob reader remain part of
    # validator identity, not the unrelated catalog/reporting code.
    paths = {Path(inspect.getfile(value)).resolve() for value in (O, O.Reader, O.frac, O.blob)}
    for cls in type(executor).__mro__:
        try:
            path = Path(inspect.getfile(cls)).resolve()
        except (TypeError, OSError):
            continue  # Builtin base classes have no source file.
        if cls.__module__ == __package__ + '.rpe_optimizer_concurrent':
            hooks = {name for name in REUSE_HOOKS if name in vars(cls)}
            # The known distributed wrapper logs validated reuse. The
            # ordinary Executor still decides which exact result is valid.
            if cls.__name__ == 'ConcurrentExecutor' and not hooks:
                continue
            if cls.__name__ == 'DistributedExecutor' and hooks in ({'ingest'}, {'ingest', 'scope_unknown'}):
                try:
                    wrapper = textwrap.dedent(inspect.getsource(cls.ingest))
                    scope = (textwrap.dedent(inspect.getsource(cls.scope_unknown))
                             if 'scope_unknown' in hooks else None)
                except (TypeError, OSError):
                    wrapper = None
                if wrapper == DISTRIBUTED_INGEST_WRAPPER and (scope is None or
                        hashlib.sha256(scope.encode()).hexdigest() == DISTRIBUTED_UNKNOWN_SCOPE_SHA256):
                    continue
        paths.add(path)
    known = {__package__ + '.rpe_method_optimizer', __package__ + '.rpe_optimizer_concurrent'}
    standard = all(cls is object or (cls.__module__ in known and cls.__name__ in
                   ('Executor', 'ConcurrentExecutor', 'DistributedExecutor')) for cls in type(executor).__mro__)
    return {str(p): _validation_digest(p) if standard else hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(paths)}


def _validator_sources(paths):
    # A fixed overlay may be installed under a new deployment directory.
    return sorted((Path(path).parent.name, Path(path).name, sha) for path, sha in paths.items())


def pbs_local_history_path(cache):
    """The compute-local directory for this PBS job and validator namespace."""
    from .rpe_pbs_ledger import PBS_SCRATCH_ROOT
    from .rpe_worker_storage import _local_storage_roots

    job = os.environ.get('PBS_JOBID', '')
    if not re.fullmatch(r'[0-9][A-Za-z0-9_.-]*', job):
        return None
    scratch = PBS_SCRATCH_ROOT / f'pbs.{job}'
    if not _trusted_local_cache(scratch, directory=True) or not _local_storage_roots([scratch]):
        return None
    return scratch/f'rpe-prior-q3-{os.getuid()}'/job/(cache.parents[3].name+'-'+cache.name)


def _history_cache_version(path):
    try:
        info = path.lstat()
    except FileNotFoundError:
        return None
    if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o022:
        raise ValueError(f'Untrusted history cache file: {path}')
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def _history_cache_files(path):
    return tuple(_history_cache_version(file) for file in
                 (path, path.with_name(path.name+'-wal'), path.with_name(path.name+'-shm'),
                  path.with_name(path.name+'-journal')))


def _backup_history_cache(source, destination, *, local=False):
    busy_since = None

    def progress(status, _remaining, _total):
        nonlocal busy_since
        if status not in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED):
            busy_since = None
        elif busy_since is None:
            busy_since = time.monotonic()
        elif time.monotonic() - busy_since >= 2:
            raise TimeoutError(f'History cache backup is busy: {source}')

    # Keep the SQL connection read-only while letting SQLite close its own
    # WAL/SHM handles. Opening a clean WAL DB with mode=ro can leave newly
    # created sidecars behind and make it unsafe to replace on drain.
    with (closing(sqlite3.connect(source.as_uri()+'?mode=rw', uri=True, timeout=1)) as before,
          closing(sqlite3.connect(destination, timeout=1)) as after):
        before.execute('PRAGMA query_only=ON')
        before.backup(after, pages=512, progress=progress, sleep=.05)
        mode = 'wal' if local else 'delete'
        if after.execute(f'PRAGMA journal_mode={mode}').fetchone()[0] != mode:
            raise ValueError(f'Could not checkpoint history cache: {destination}')
    destination.chmod(0o600)


class _PBSHistoryCache:
    """Own this host's disposable cache until the history readers have closed."""

    def __init__(self, shared, log):
        self.shared = shared
        self.log = log
        self.scratch = None
        self.path = shared
        self.shared_versions = {}
        self.local_versions = {}
        lease = shared/'.local-cache.lock'
        self.lease = os.open(lease, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
        try:
            if not _trusted_local_cache(lease):
                raise ValueError(f'Untrusted history cache lock: {lease}')
            fcntl.flock(self.lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BaseException:
            os.close(self.lease)
            raise

    def note(self, event, **fields):
        try:
            self.log(event=event, **fields)
        except OSError:
            pass  # cache telemetry is optional too

    def stage(self, directory):
        for path in (directory.parent.parent, directory.parent, directory):
            path.mkdir(mode=0o700, exist_ok=True)
            if not _trusted_local_cache(path, directory=True) or path.stat().st_mode & 0o077:
                raise ValueError(f'Untrusted PBS history cache directory: {path}')

        scratch = tempfile.TemporaryDirectory(prefix='session-', dir=directory)
        target = Path(scratch.name)
        files = sorted(self.shared.glob('*.sqlite3'))
        try:
            self.shared_versions = {src.name: _history_cache_files(src) for src in files}
            if files:
                with ThreadPoolExecutor(max_workers=min(3, len(files))) as pool:
                    list(pool.map(lambda src: _backup_history_cache(src, target/src.name, local=True), files))
            self.local_versions = {src.name: _history_cache_files(target/src.name) for src in files}
        except BaseException:
            scratch.cleanup()
            raise
        self.scratch, self.path = scratch, target
        self.note('PRIOR_HISTORY_LOCAL_CACHE', databases=len(files))

    def _publish(self, source):
        from .rpe_q3_coordinator import _sync_directory

        expected = self.shared_versions.get(source.name, (None,)*4)
        destination = self.shared/source.name
        if _history_cache_files(destination) != expected or any(expected[1:]):
            raise ValueError('Shared history cache changed or has its own SQLite journal')
        with tempfile.TemporaryDirectory(prefix='.history-cache-', dir=self.shared) as directory:
            temporary = Path(directory)/source.name
            _backup_history_cache(source, temporary)
            with temporary.open('rb') as stream:
                os.fsync(stream.fileno())
            if _history_cache_files(destination) != expected:
                raise ValueError('Shared history cache changed during backup')
            temporary.replace(destination)
            _sync_directory(self.shared)

    def close(self):
        lease, self.lease = self.lease, None
        if lease is None:
            return
        try:
            if self.scratch is not None:
                for source in sorted(self.path.glob('*.sqlite3')):
                    try:
                        if _history_cache_files(source) != self.local_versions.get(source.name):
                            self._publish(source)
                            self.note('PRIOR_HISTORY_LOCAL_CACHE_SAVED', database=source.name)
                    except (OSError, ValueError, sqlite3.Error) as error:
                        self.note('PRIOR_HISTORY_LOCAL_CACHE_SAVE_FAILED', database=source.name, reason=str(error))
        except OSError as error:
            self.note('PRIOR_HISTORY_LOCAL_CACHE_SAVE_FAILED', reason=str(error))
        finally:
            try:
                if self.scratch is not None:
                    self.scratch.cleanup()
            except OSError as error:
                self.note('PRIOR_HISTORY_LOCAL_CACHE_SAVE_FAILED', reason=str(error))
            finally:
                os.close(lease)


def optimizer_history_directory(run, executor):
    """Share a disposable cache between compatible continuations.

    An independent PBS controller uses its job's local SQLite copy when it
    can own the host's shared snapshot. Evidence checks still decide reuse.
    """
    run=Path(run).resolve()
    fallback=run/'cache'/'prior-q3'
    try:
        from .rpe_pbs_paths import run_molecule
        host = socket.gethostname().split('.')[0].lower()
        independent = (os.environ.get('RPE_PBS_INDEPENDENT_PREPARATION') == '1'
                       and run.parent.name == 'parts' and run.parent.parent.name == 'independent-search'
                       and run_molecule(run.parents[2]) and re.fullmatch(r'[a-zA-Z0-9_-]+',host))
        if independent:
            # SQLite caches stay per physical host to avoid simultaneous
            # foreign-node SQLite readers/writers on the PBS shared FS.
            state = run.parents[3]
            if state.stat().st_uid != os.getuid():
                return fallback
            base = state/'cache'/'prior-q3-v1'/host
        else:
            config=json.loads((run/'CONTROLLER_CONFIG.json').read_text())
            state=Path(config['state_directory']).resolve(strict=True)
            registry=json.loads((state/'RUNS.json').read_text())
            registered=Path(registry[run.name]['run_directory']).resolve(strict=True)
            if registered!=run or state.stat().st_uid!=os.getuid():
                return fallback
            base = state/'cache'/'prior-q3-v1'
        # Share storage between continuations with the same validator.
        # The exact route/context check still decides whether a cached row
        # can be reused; a different checkout path need not create a DB.
        identity=dict(schema=SCHEMA,python=list(sys.version_info[:2]),
                      validator=_validator_sources(_validator(executor)))
        namespace=hashlib.sha256(_json(identity).encode()).hexdigest()
        cache=base/namespace
        cache.mkdir(mode=0o700,parents=True,exist_ok=True)
        # The cache contains locally generated binary exact values; never
        # select a remotely supplied or shared-writable directory.
        if not _trusted_local_cache(cache, directory=True):
            return fallback
        for file in cache.glob('*.sqlite3'):
            if not _trusted_local_cache(file):
                return fallback
        if independent and os.environ.get('PBS_JOBID'):
            inventory = getattr(executor, 'prior_history_inventory', None)
            if inventory is None:
                return fallback  # No paired shutdown to hold the shared namespace's lease.
            if inventory.pbs_cache is None:
                try:
                    inventory.pbs_cache = _PBSHistoryCache(cache, executor.log)
                except (OSError, ValueError):
                    # Another controller on this host can be saving to the
                    # shared namespace. Use the part's existing NFS fallback.
                    return fallback
                try:
                    if (local := pbs_local_history_path(cache)) is not None:
                        inventory.pbs_cache.stage(local)
                except (OSError, ValueError, sqlite3.Error) as error:
                    inventory.pbs_cache.note('PRIOR_HISTORY_LOCAL_CACHE_UNAVAILABLE', reason=str(error))
            return inventory.pbs_cache.path
        return cache
    except (OSError,ValueError,KeyError,TypeError):
        return fallback


# The released validator digest up to b1ccfefc7a (H4 2026-12-12). Saved
# evidence rows carry these values; reproduce them exactly so a release that
# only changes the digest algorithm can recognise its own unchanged sources.
@lru_cache(maxsize=16)
def _validation_digest_bytes_v1(filename, raw, *, prune_imports=True):
    classes = {'rpe_method_optimizer.py': {'Executor'},
               'rpe_optimizer_concurrent.py': {'ConcurrentExecutor', 'DistributedExecutor'},
               'saved_rpe_cost_catalog.py': set(),
               'baseline_signal_pipeline.py': set()}
    if filename not in classes:
        return hashlib.sha256(raw).hexdigest()
    tree = ast.parse(raw)
    funcs = (ast.FunctionDef, ast.AsyncFunctionDef)
    if filename=='saved_rpe_cost_catalog.py':
        roots={'Reader','frac'}
    elif filename=='baseline_signal_pipeline.py':
        roots={'blob'}
    else:
        roots = set(REUSE_HOOKS) | {'_same_fixed_data', 'job_outcome', 'for_method',
                                   'route_supports_configuration', 'split', 'interleave', 'load_json'}
    definitions = defaultdict(list)
    global_names = set()
    selected = []
    for node in tree.body:
        if isinstance(node, funcs):
            definitions[node.name].append(node)
            global_names.add(node.name)
        elif isinstance(node, ast.ClassDef):
            if node.name not in classes[filename]:
                definitions[node.name].append(node)
                global_names.add(node.name)
                continue
            # Include inheritance and class-level declarations as well.
            selected.append(ast.copy_location(ast.ClassDef(name=node.name, bases=node.bases, keywords=node.keywords,
                                         decorator_list=node.decorator_list,
                                         body=[n for n in node.body if not isinstance(n, funcs)]), node))
            for member in node.body:
                if isinstance(member, funcs):
                    definitions[member.name].append(member)
        else:
            selected.append(node)
    seen = set()
    while roots:
        name = roots.pop()
        if name in seen:
            continue
        seen.add(name)
        for node in definitions.get(name, ()):
            selected.append(node)
            for dep in ast.walk(node):
                if isinstance(dep, ast.Name) and isinstance(dep.ctx, ast.Load) and dep.id in global_names:
                    roots.add(dep.id)
                elif isinstance(dep, ast.Attribute):
                    receiver = dep.value
                    if ((isinstance(receiver, ast.Name) and receiver.id in
                         {'self', 'view', 'cls', 'Executor', 'ConcurrentExecutor', 'DistributedExecutor', 'O'})
                            or (isinstance(receiver, ast.Call) and isinstance(receiver.func, ast.Name)
                                and receiver.func.id == 'super')):
                        roots.add(dep.attr)
    # Imports used exclusively by unrelated controller functions are not a
    # change to the saved-result validator. Keep third-party imports (their
    # initialization may affect the process), dynamic global access and all
    # executable module statements conservative.
    used = {n.id for node in selected for n in ast.walk(node) if isinstance(n, ast.Name)}
    dynamic = bool(used & {'globals', 'locals', 'eval', 'exec', '__import__'})
    if prune_imports and not dynamic:
        filtered = []
        for node in selected:
            if isinstance(node, ast.Import):
                aliases = [a for a in node.names if a.name.split('.')[0] not in sys.stdlib_module_names
                           or (a.asname or a.name.split('.')[0]) in used]
                if not aliases:
                    continue
                node = ast.copy_location(ast.Import(names=aliases), node)
            filtered.append(node)
        selected = filtered
    return hashlib.sha256('\n'.join(ast.dump(n, include_attributes=False) for n in
                                  sorted(selected, key=lambda n: n.lineno)).encode()).hexdigest()



# Reviewed equivalences between validator sources whose only difference does
# not change which saved result is accepted. Keyed by the current digest of
# the old source and of the new source. Each entry must name its review.
REVIEWED_VALIDATOR_EQUIVALENCE = {
    # Executor.prior_terminal_unknown reads the prior part's queue through
    # ledger_path() (the location record) instead of the fixed NFS path. With
    # an NFS ledger both read the same file; with a local ledger the record
    # names the live ledger. The selected row, its fields and every check are
    # unchanged (b1ccfefc7a -> cf755e161c, reviewed by chat 12, 2026-12-13).
    ('rpe_method_optimizer.py',
     'bdde88b86dac7b207c4409a1e21acf66e32523b370300a9c022a275eccaab8e7',
     '7361eff495712084f85c50462acd42e44389cd975bf9030506e585fe1642c0df'),
}


def _legacy_validator_digests(path, signature):
    # Stat fields can remain unchanged for two same-sized writes in the same
    # filesystem clock tick. Verify bytes; the AST digest is still content-cached.
    raw = Path(path).read_bytes()
    info = Path(path).stat()
    if (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns) != signature:
        raise ValueError('Validator source changed while reading')
    name=Path(path).name
    legacy={_validation_digest_bytes(name,raw,prune_imports=False),
            _validation_digest_bytes_v1(name,raw),_validation_digest_bytes_v1(name,raw,prune_imports=False)}
    if name in ('saved_rpe_cost_catalog.py','baseline_signal_pipeline.py'):
        legacy.add(hashlib.sha256(raw).hexdigest())
    return legacy,_validation_digest_bytes(name,raw)


def _same_validator(old, new):
    """Read a retained old validator source only to migrate its proven digest.

    An unavailable or modified old source cannot establish equivalence. The
    ordinary exact validation path remains the fallback.
    """
    if _validator_sources(old) == _validator_sources(new):
        return True
    def key(path):
        return Path(path).parent.name, Path(path).name
    current = {key(path):sha for path,sha in new.items()}
    if len(current)!=len(new) or len(old)!=len(new) or {key(path) for path in old}!=set(current):
        return False
    for path,sha in old.items():
        expected = current[key(path)]
        if sha == expected:
            continue
        if Path(path).name not in ('rpe_optimizer_concurrent.py','rpe_method_optimizer.py',
                                   'saved_rpe_cost_catalog.py','baseline_signal_pipeline.py'):
            return False
        try:
            info = Path(path).stat()
            signature = (info.st_dev,info.st_ino,info.st_size,info.st_mtime_ns,info.st_ctime_ns)
            legacy, normalized = _legacy_validator_digests(path,signature)
        except (OSError, ValueError, SyntaxError):
            return False
        if sha not in legacy or (normalized != expected and
                (Path(path).name, normalized, expected) not in REVIEWED_VALIDATOR_EQUIVALENCE):
            return False
    return True


def _context(executor, cid):
    route = executor.route(cid) or {}
    result = dict(executor.prior_route_fields(route, cid),
                  expected=executor.expected_for(cid, route), contract=executor.contract,
                  exploratory_cost=bool(getattr(executor, 'exploratory_cost', False)))
    # Normal exact reuse is bound by content/route, not the checkout's path.
    # Exploratory comparisons can depend on the adapter in the selected root.
    if result['exploratory_cost'] or type(executor).__module__ not in (O.__name__, __package__ + '.rpe_optimizer_concurrent'):
        result['executor_root'] = str(Path(executor.root).resolve())
        if result['exploratory_cost']:
            result['optimizer_source'] = executor.optimizer_source
    if route.get('kind') == 'pf_b_pf6':
        result['pf_template_source'] = executor.pf_template_source(route, cid)
    return result


def _current_unresolved(job, outcome_status=None):
    """Refresh current markers and /proc, never infer completion from a PID."""
    row = dict(job=str(job), outcome_status=outcome_status)
    for name in ('LAUNCH.json', 'PROCESS_RETURN.json', 'WORKER_STATE.json'):
        try:
            row[name] = json.loads((job / name).read_text())
        except (OSError, ValueError) as exc:
            row[name] = None
            if (job / name).exists():
                row[name + '_error'] = str(exc)
    launch = row['LAUNCH.json'] or {}
    pid = launch.get('pid')
    cmdline = None
    if isinstance(pid, int) and pid > 0:
        try:
            cmdline = (Path('/proc') / str(pid) / 'cmdline').read_bytes().decode(errors='replace')
        except OSError:
            pass
    alive = cmdline is not None and str(job) in cmdline
    row.update(pid=pid, matching_process_alive=alive,
               state='RUNNING' if alive else 'UNKNOWN_OUTCOME' if outcome_status else
               'RETURNED_WITHOUT_OUTCOME' if row['PROCESS_RETURN.json'] else
               'LAUNCHED_STATE_UNKNOWN' if launch else 'REQUEST_ONLY_NOT_LAUNCHED')
    return row


def _directory_version(path):
    try:
        info = path.stat()
    except FileNotFoundError:
        return None
    return info.st_dev, info.st_ino, info.st_mtime_ns, info.st_ctime_ns


@lru_cache(maxsize=16)
def _nfs_device(device):
    number = f'{os.major(device)}:{os.minor(device)}'
    try:
        with open('/proc/self/mountinfo') as mounts:
            for row in mounts:
                mount, _, filesystem = row.partition(' - ')
                if mount.split()[2:3] == [number] and filesystem.split(' ', 1)[0] in ('nfs', 'nfs4'):
                    return True
    except OSError:
        pass
    return False


def _request_configuration(job):
    try:
        cid = json.loads((job/'REQUEST.json').read_bytes()).get('configuration_id')
        return cid if isinstance(cid, str) else None
    except (OSError, ValueError, AttributeError):
        return None


@dataclass
class _DirectoryIndex:
    version: tuple | None
    names: dict
    configurations: dict
    pending: tuple

    @classmethod
    def build(cls, version, names):
        configurations = defaultdict(list)
        pending = []
        for name, (_, cid) in names.items():
            if cid is None:
                pending.append(name)
            else:
                configurations[cid].append(name)
        return cls(version, names, dict(configurations), tuple(pending))

    def on_pbs_device(self, version, cache_path):
        if (not self.version or len(self.version) != len(version)
                or self.version[0] == version[0] or self.version[1] != version[1]
                or not _nfs_device(version[0])):
            return self
        # A PBS node can mount the same NFS export under a different device
        # number. Compare it only with an index kept on that same export.
        try:
            if cache_path.stat().st_dev != version[0]:
                return self
        except OSError:
            return self
        old_device = self.version[0]
        if any(dev != old_device for (dev, _), _ in self.names.values()):
            return self  # a nested mount requires normal revalidation
        return self.build((version[0], *self.version[1:]),
                          {name: ((version[0], ino), cid) for name, ((_, ino), cid) in self.names.items()})


def history_decode_bootstrap(modules, owner_pid):
    # Spawn may originate in a selector thread. Linux PDEATHSIG follows the
    # creating *thread*, not the whole controller, so use a child-only parent
    # process watcher instead. These children decode saved records only.
    return ('import os, threading, time\n'
            f'def _watch_history_owner(_os=os, _time=time, _pid={int(owner_pid)}):\n'
            '    while _os.getppid() == _pid: _time.sleep(.5)\n'
            '    _os._exit(1)\n'
            f'if os.getppid() != {int(owner_pid)}: os._exit(1)\n'
            'threading.Thread(target=_watch_history_owner, daemon=True).start()\n'
            'import importlib.util, sys, trottertracks\n'
            'for name, path in '+repr(modules)+':\n'
            '    spec = importlib.util.spec_from_file_location(name, path)\n'
            '    module = importlib.util.module_from_spec(spec)\n'
            '    sys.modules[name] = module\n'
            '    spec.loader.exec_module(module)\n'
            '    setattr(trottertracks, name.rsplit(".", 1)[-1], module)\n')


class HistoryInventory:
    """Share lightweight history lookups and exact cache hits within an invocation."""

    def __init__(self):
        self.pbs_cache = None
        self.lock = threading.Lock()
        self.pending = {}
        self.directories = {}
        self.decoded = OrderedDict()
        self.decoded_bytes = 0
        self.route_equivalence = {}
        self.initial_history_io = {}
        self.prior_finished = OrderedDict()
        self.prior_export_advice = OrderedDict()
        # (job, method, configuration, vector) -> monotonic time of its last
        # PRIOR_Q3_OWNER_FINISHED_DIFFERENT_EVALUATION record (rate limit only).
        self.prior_finished_reported = OrderedDict()
        self.decode_pool = None
        self.metadata_pool = None
        self.seed_paths = {}

    def index_seeds(self, history, executor):
        key = history.path, tuple(executor.prior_run_dirs)
        with self.lock:
            cached = self.seed_paths.get(key)
        if cached is not None:
            return cached
        seeds = history._pbs_index_seeds(executor)
        with self.lock:
            return self.seed_paths.setdefault(key, seeds)

    def decode_async(self, job, signature):
        with self.lock:
            if self.decode_pool is None:
                from .rpe_q3_resources import resource_snapshot
                resources = resource_snapshot({}, environ={})
                cpus = max(1, int(resources['allowed_cpu_count'] or resources['machine_cpu_count'] or 1))
                available = [resources.get(key) for key in ('remaining_group_memory_bytes',
                                                            'machine_mem_available_bytes') if resources.get(key) is not None]
                # Bound process import/decimal conversion memory in addition
                # to the small per-lane lookahead window.
                memory_workers = max(1, min(available) // (512 * 1024**2)) if available else cpus
                # Shared by all methods and history lanes, not one pool per
                # candidate. Leave cores available to service the queue.
                # A normal Resume loads a scheduler overlay over the fixed
                # scientific checkout. Spawn must load these very same two
                # modules before unpickling the task, without changing the
                # scientific checkout on sys.path.
                modules = [(O.__name__, str(Path(O.__file__).resolve())),
                           (__name__, str(Path(__file__).resolve()))]
                bootstrap = history_decode_bootstrap(modules, os.getpid())
                self.decode_pool = ProcessPoolExecutor(max_workers=max(1, min(cpus-2, memory_workers)),
                        mp_context=multiprocessing.get_context('spawn'), initializer=exec, initargs=(bootstrap,))
            return self.decode_pool.submit(_decode_outcome, job, signature)

    def observe_jobs(self, jobs):
        """Read one bounded window of marker signatures and resolved paths.

        The cache/SQLite owner still validates and adopts serially, including
        the independent final fresh signature. Share one I/O pool across
        concurrent history lanes instead of creating a pool per candidate.
        """
        parents = {}

        def observe(job):
            return _resolve_in_parent(job, parents), _signature(job)

        if len(jobs) < 2:
            return list(map(observe, jobs))
        with self.lock:
            if self.metadata_pool is None:
                from .rpe_q3_resources import controller_metadata_workers
                workers = min(16, controller_metadata_workers(concurrent_producers=3, lane_bytes=16*1024**2))
                self.metadata_pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix='rpe-history-metadata')
            pool = self.metadata_pool
        return list(pool.map(observe, jobs))

    def close(self):
        with self.lock:
            pools = self.decode_pool, self.metadata_pool
            self.decode_pool = self.metadata_pool = None
        for pool in pools:
            if pool is not None:
                pool.shutdown(wait=True, cancel_futures=True)
        if self.pbs_cache is not None:
            self.pbs_cache.close()

    def index(self, directory, history, *, stopped=None, seeds=()):
        version = _directory_version(directory)
        if version is None:
            return None
        with self.lock:
            current = self.directories.get(directory)
            if current is not None and current.version == version and not current.pending:
                return current
            future = self.pending.get(directory)
            if future is not None:
                owner = False
            else:
                future = self.pending[directory] = Future()
                owner = True
        if not owner:
            observed = future.result()
            return observed if observed is None or observed.version == version else self.index(
                directory, history, stopped=stopped, seeds=seeds)
        try:
            index = history.refresh_directory(directory, version, current, stopped, seeds=seeds)
        except BaseException as error:
            with self.lock:
                del self.pending[directory]
            future.set_exception(error)
            raise
        with self.lock:
            if index is not None:
                self.directories[directory] = index
            del self.pending[directory]
        future.set_result(index)
        return index

    def prior_paths(self, directories, job_name, *, profile=None, directory_versions=None):
        """Use the same directory index for duplicate checks, with fresh
        lookups on an unindexed or changed directory."""
        for directory in directories:
            if profile is not None:
                profile.counters['prior_directory_visits'] += 1
            with self.lock:
                index = self.directories.get(directory)
            if index is not None and job_name not in index.names:
                if directory_versions is not None and directory in directory_versions:
                    version = directory_versions[directory]
                else:
                    if profile is None:
                        version = _directory_version(directory)
                    else:
                        profile.counters['prior_directory_stats'] += 1
                        started = time.monotonic()
                        try:
                            version = _directory_version(directory)
                        finally:
                            profile.counters['prior_directory_stat_seconds'] += time.monotonic() - started
                    if directory_versions is not None:
                        directory_versions[directory] = version
                if index.version == version:
                    continue
            yield directory/job_name

    def indexed_prior_job(self, directories, job_name):
        """A cheap hint for speculative probes. Claims still check fresh ownership."""
        with self.lock:
            return any(index is not None and job_name in index.names
                       for index in (self.directories.get(path) for path in directories))

    def configurations_without_prior_jobs(self, directories, configuration_ids):
        """Classify a cohort with current indexes. Exact claims still check ownership."""
        unmatched = set(configuration_ids)
        if not unmatched:
            return unmatched
        directories = tuple(directories)
        with self.lock:
            indexes = [self.directories.get(path) for path in directories]
        for directory, index in zip(directories, indexes):
            try:
                version = _directory_version(directory)
                if version is None and directory.parent.parent.is_dir():
                    continue  # The prior RUN exists; it has no jobs for this method.
            except OSError:
                return set()
            if version is None or index is None or index.version != version or index.pending:
                return set()
            unmatched = {cid for cid in unmatched if cid not in index.configurations}
            if not unmatched:
                break
        return unmatched

    def candidate_history_sizes(self, directories, configuration_ids=None):
        """Advisory ordering of history batches from already indexed jobs."""
        with self.lock:
            indexes = [self.directories.get(path) for path in directories]
        if configuration_ids is not None:
            catalogs = [index.configurations for index in indexes if index is not None]
            return {cid: sum(len(catalog.get(cid, ())) for catalog in catalogs)
                    for cid in configuration_ids}
        sizes = {}
        for index in indexes:
            if index is not None:
                for cid, names in index.configurations.items():
                    sizes[cid] = sizes.get(cid, 0) + len(names)
        return sizes

    def load_payload(self, key, read_payload):
        with self.lock:
            previous = self.decoded.get(key)
            if previous is not None:
                self.decoded.move_to_end(key)
                return previous[0], True
        raw = zlib.decompress(read_payload())
        cached = read_local_exact_snapshot(io.BytesIO(raw))
        if cached.get('record') is not None and len(raw) <= DECODED_CACHE_BYTES:
            with self.lock:
                if key not in self.decoded:
                    self.decoded[key] = cached, len(raw)
                    self.decoded_bytes += len(raw)
                    while self.decoded_bytes > DECODED_CACHE_BYTES:
                        _, (_, size) = self.decoded.popitem(last=False)
                        self.decoded_bytes -= size
        return cached, False


class HistoryCache:
    """Local SQLite cache of exact records previously validated by Executor.

    ``prior_records(executor_for_method, candidates)`` returns
    ``(known, refused, stats)`` with the same known/refused meaning as the
    existing Executor method. Repeated calls check the markers of matching jobs,
    refresh unresolved processes, and recalculate costs with current prices.
    """
    def __init__(self, path):
        if hasattr(sys, 'set_int_max_str_digits'):
            sys.set_int_max_str_digits(0)
        self.path = Path(path).resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._write_lock = _cache_lock(self.path)
        self._busy_reads = self._busy_writes = 0
        self._busy_open = False
        def initialize(db):
            db.execute('CREATE TABLE IF NOT EXISTS evidence '
                       '(job TEXT PRIMARY KEY, signature TEXT NOT NULL, context TEXT NOT NULL, payload BLOB NOT NULL)')
            db.execute('CREATE TABLE IF NOT EXISTS history_directory '
                       '(directory TEXT PRIMARY KEY, version TEXT NOT NULL)')
            db.execute('CREATE TABLE IF NOT EXISTS history_job '
                       '(directory TEXT NOT NULL, job TEXT NOT NULL, device INTEGER NOT NULL, inode INTEGER NOT NULL, '
                       'configuration TEXT, PRIMARY KEY (directory, job)) WITHOUT ROWID')
            # A configuration whose complete prior history had no reusable
            # record, with the exact job markers, queue rows and validation
            # context that decided it. A restarted selector may register it
            # directly only while all of them are unchanged.
            db.execute('CREATE TABLE IF NOT EXISTS history_absence '
                       '(configuration TEXT PRIMARY KEY, context TEXT NOT NULL, jobs TEXT NOT NULL) WITHOUT ROWID')
            db.commit()
        with self._write_lock:
            self.db = sqlite3.connect(str(self.path), timeout=5)
            try:
                if self.db.execute('PRAGMA journal_mode').fetchone()[0].lower() != 'wal':
                    self.db.execute('PRAGMA journal_mode=WAL').fetchone()
                initialize(self.db)
            except BaseException as exc:
                self.db.close()
                if not isinstance(exc, sqlite3.OperationalError) or not _cache_busy(exc):
                    raise
                # Rare external/FS lock: retain the indexed validation path
                # for this lane even if its persistent database cannot open.
                # Never delete/replace the locked DB or skip validation.
                self._busy_open = True
                self.db = sqlite3.connect(':memory:')
                initialize(self.db)
        self.stats_by_method = {}

    def close(self):
        with self._write_lock:
            self.db.close()

    def _read_optional(self, read, fallback=None):
        try:
            return read()
        except sqlite3.OperationalError as exc:
            if not _cache_busy(exc):
                raise
            self._busy_reads += 1
            return fallback

    def _write_optional(self, write):
        if self._busy_open:
            # The empty transient DB is only a read interface. Do not
            # accumulate large evidence blobs in RAM on a persistent lock.
            self._busy_writes += 1
            return
        try:
            with self._write_lock, self.db:
                write()
        except sqlite3.OperationalError as exc:
            if not _cache_busy(exc):
                raise
            # This DB is a derived optimization only. Retain validated
            # results and the in-memory index rather than rerunning the full
            # legacy history scan because a cache write was contended.
            self._busy_writes += 1

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def _pbs_index_seeds(self, executor):
        # PBS layouts retain the block ID and explicitly list their prior
        # RUN roots. Only reuse directory metadata from those blocks.
        if not (getattr(executor, 'distributed', None) or {}).get('local_result_manifest'):
            return ()
        run = executor.run_dir
        if run.parent.name != 'parts' or run.parent.parent.name != 'independent-search':
            return ()
        legacy = tuple(
            base/'parts'/run.name/'cache'/'prior-q3'/self.path.name
            for base in reversed(executor.prior_run_dirs)
            if base.name == 'independent-search' and base != run.parent.parent)
        # A change to validator code deliberately creates a new outcome DB.
        # Its job-directory index, however, is just immutable REQUEST identity
        # plus directory revision. Borrow that index from earlier validators
        # on this physical host; never borrow the evidence payloads.
        host = socket.gethostname().split('.')[0].lower()
        host_base = run.parents[3]/'cache'/'prior-q3-v1'/host
        namespace_path = self.path.parent
        cache = getattr(getattr(executor, 'prior_history_inventory', None), 'pbs_cache', None)
        if cache is not None and namespace_path == cache.path:
            namespace_path = cache.shared
        siblings = []
        try:
            if (namespace_path.parent != host_base or host_base.resolve() != host_base
                    or host_base.stat().st_uid != os.getuid()):
                return legacy
            for namespace in host_base.iterdir():
                if (namespace == namespace_path or not re.fullmatch(r'[0-9a-f]{64}', namespace.name)
                        or not _trusted_local_cache(namespace, directory=True)):
                    continue
                seed = namespace/self.path.name
                if _trusted_local_cache(seed):
                    try:
                        siblings.append((seed.stat().st_mtime_ns, seed))
                    except FileNotFoundError:
                        continue
        except OSError:
            pass  # A concurrent cleanup is harmless; original scan remains.
        return tuple(seed for _, seed in sorted(siblings, reverse=True)) + legacy

    @staticmethod
    def _saved_directory(db, key):
        # One statement observes a single snapshot of both index tables,
        # including an empty directory, even across different connections.
        rows = db.execute('SELECT d.version, j.job, j.device, j.inode, j.configuration '
                          'FROM history_directory d LEFT JOIN history_job j ON d.directory=j.directory '
                          'WHERE d.directory=?', (key,)).fetchall()
        if not rows:
            return None
        try:
            version = tuple(json.loads(rows[0][0]))
        except (ValueError, TypeError):
            return None
        return _DirectoryIndex.build(version, {name: ((dev, ino), cid) for _, name, dev, ino, cid in rows
                                              if name is not None})

    def refresh_directory(self, directory, version, current, stopped, *, seeds=()):
        from contextlib import closing

        key = str(directory)
        inherited = False
        rebased = False
        stored_version = current.version if current is not None else None
        if current is None:
            current = self._read_optional(lambda: self._saved_directory(self.db, key))
            if current is not None:
                stored_version = current.version
                if seeds:
                    current = current.on_pbs_device(version, self.path)
                    rebased = stored_version != current.version
            else:
                for seed in seeds:
                    try:
                        with closing(sqlite3.connect(seed.as_uri()+'?mode=ro', uri=True, timeout=1)) as db:
                            db.execute('BEGIN')
                            saved = self._saved_directory(db, key)
                    except (OSError, sqlite3.Error):
                        continue
                    if saved is None:
                        continue
                    saved = saved.on_pbs_device(version, seed)
                    if current is None or saved.version == version:
                        current = saved
                    if saved.version == version:
                        break
                inherited = current is not None
        previous = current.names if current is not None else {}
        names = previous.copy()
        modified = {}
        if current is None or current.version != version:
            names = {}
            # One stat per job directory made each rescan of a large shared
            # directory (H4 PR_DF: ~92k jobs) cost ~300 s on a cold NFS client,
            # and every new Q3 job changes the directory version. readdir
            # already returns the entry type and inode; the job directories
            # share the parent's device. Symlinks keep the followed stat.
            device = os.stat(directory).st_dev
            with os.scandir(directory) as entries:
                for entry in entries:
                    try:
                        if not entry.is_dir():
                            continue
                        if entry.is_symlink():
                            info = entry.stat()
                            identity = info.st_dev, info.st_ino
                        else:
                            identity = device, entry.inode()
                    except FileNotFoundError:
                        continue
                    old_identity, cid = previous.get(entry.name, (None, None))
                    # REQUEST identity is fixed by the job directory's key.
                    # Existing job bytes are still checked before reuse.
                    if identity != old_identity or cid is None:
                        if stopped is not None and stopped():
                            return None
                        cid = _request_configuration(directory/entry.name)
                    names[entry.name] = identity, cid
                    if names[entry.name] != previous.get(entry.name):
                        modified[entry.name] = identity, cid
        elif current.pending:
            for name in current.pending:
                if stopped is not None and stopped():
                    return None
                cid = _request_configuration(directory/name)
                if cid is not None:
                    names[name] = previous[name][0], cid
                    modified[name] = names[name]
        if current is not None and current.version == version and not modified and not (inherited or rebased):
            return current
        def publish_index():
            # Other controllers may share this disposable index. Do not
            # overwrite a different saved revision with deltas against a
            # stale revision. The current local index is still usable.
            self.db.execute('BEGIN IMMEDIATE')
            saved=self.db.execute('SELECT version FROM history_directory WHERE directory=?',(key,)).fetchone()
            if (saved is None or stored_version is not None and saved[0]==_json(stored_version)
                    or saved is not None and saved[0]==_json(version)):
                if _directory_version(directory)==version:
                    removed = () if inherited else previous.keys() - names.keys()
                    self.db.executemany('DELETE FROM history_job WHERE directory=? AND job=?',
                                        ((key, name) for name in removed))
                    self.db.executemany('INSERT OR REPLACE INTO history_job VALUES (?, ?, ?, ?, ?)',
                                        ((key, name, *identity, cid) for name, (identity, cid) in
                                         (names if inherited or rebased else modified).items()))
                    self.db.execute('INSERT OR REPLACE INTO history_directory VALUES (?, ?)', (key, _json(version)))
        self._write_optional(publish_index)
        return _DirectoryIndex.build(version, names)

    # Refusals that follow only from the job files and the validation context
    # (both part of an absence summary). Any other refusal may be transient.
    ABSENCE_STABLE_REFUSALS = ('DIFFERENT_JOB_KEY_OR_ROUTE',)

    @staticmethod
    def _absence_ledger(executor, jobs):
        """Queue rows that decide a deferred standby job; None if unavailable.

        Only the controller's own queue is read here (never another host's)."""
        store = getattr(executor, 'store', None)
        if not jobs:
            return {}
        if store is None:
            return None
        directory = getattr(store, 'distributed_directory', None) or Path(store.path).parent
        own = directory.parent.resolve()
        # Resolve each distinct part path once: every job of one package
        # shares it, and a realpath walks every NFS path component (H4
        # 2026-12-12: the ready-history lane spent half its samples here).
        if any(part.resolve() != own for part in {job.parents[2] for job in jobs}):
            return None
        rows = store.attempt_owners([job.name for job in jobs])
        return {job.name: (None if (row := rows.get(job.name)) is None else
                           [row['state'], row['request_sha256'], row['completion_sha256'], row['adopted_epoch']])
                for job in jobs}

    def _record_absences(self, executor, ready, known, refused, absence_jobs, job_configurations,
                         observed, deferred, blocked, contexts, cache_context):
        found = {cid for cid, _ in known}
        blocked = set(blocked)
        for row in refused:
            if row.get('reason') not in self.ABSENCE_STABLE_REFUSALS:
                cid = job_configurations.get(Path(row['job']))
                blocked.add(cid)
        rows = []
        for cid in ready:
            if cid in found or cid in blocked:
                continue
            jobs = absence_jobs.get(cid, [])
            # A missing outcome may still be resolved by the queue ledger.
            if any(dict(observed.get(job) or ()).get('OUTCOME.json') is None for job in jobs):
                continue
            try:
                if cid not in contexts:
                    cache_context(cid)
            except (OSError, ValueError, KeyError, TypeError, subprocess.CalledProcessError):
                continue
            rows.append((cid, contexts[cid], _json([[str(job), observed[job], job in deferred,
                                                     deferred.get(job)] for job in jobs])))
        stale = [cid for cid in ready if cid not in {row[0] for row in rows}]
        def publish():
            self.db.executemany('DELETE FROM history_absence WHERE configuration=?', ((cid,) for cid in stale))
            self.db.executemany('INSERT OR REPLACE INTO history_absence VALUES (?, ?, ?)', rows)
        self._write_optional(publish)

    def unchanged_absences(self, executor, candidates):
        """Configurations whose recorded absence of reusable history still holds.

        Every recorded job must still be the complete indexed history of the
        configuration, with identical markers and (for deferred standby) queue
        rows, under the identical validation context. Anything else returns
        to the ordinary prior-record validation."""
        from .rpe_q3_recovery import prior_history_holds

        inventory = getattr(executor, 'prior_history_inventory', None)
        if inventory is None or prior_history_holds(getattr(executor, 'prior_q3_holds', ())):
            return set()
        ids = list(dict.fromkeys(c['configuration_id'] for c in candidates
                                 if c.get('ready') and c.get('configuration_id')))
        if not ids:
            return set()
        saved = {}
        for start in range(0, len(ids), 500):
            block = ids[start:start+500]
            saved.update((cid, (context, jobs)) for cid, context, jobs in self._read_optional(
                lambda block=block: self.db.execute(
                    'SELECT configuration, context, jobs FROM history_absence '
                    'WHERE configuration IN (SELECT value FROM json_each(?))', (json.dumps(block),)).fetchall(), ()))
        if not saved:
            return set()
        seeds = inventory.index_seeds(self, executor)
        current = defaultdict(list)
        for base in executor.prior_run_dirs:
            directory = Path(base)/'jobs'/executor.method
            index = inventory.index(directory, self, stopped=getattr(executor, '_user_stop_requested', None),
                                    seeds=seeds)
            if index is None:
                if _directory_version(directory) is None:
                    continue
                return set()
            for cid in saved:
                current[cid].extend(str(directory/name) for name in sorted(index.configurations.get(cid, ())))
        validator = _validator(executor)
        matching = {}
        for cid, (context, jobs) in saved.items():
            jobs = json.loads(jobs)
            if sorted(job for job, *_ in jobs) != sorted(current.get(cid, ())):
                continue
            try:
                if _json(dict(schema=SCHEMA, validator=validator, context=_context(executor, cid))) != context:
                    continue
            except (OSError, ValueError, KeyError, TypeError, subprocess.CalledProcessError):
                continue
            matching[cid] = jobs
        paths = [Path(job) for jobs in matching.values() for job, *_ in jobs]
        observed = {path: signature for path, (_, signature) in zip(paths, inventory.observe_jobs(paths))} if paths else {}
        ledger = self._absence_ledger(executor, [Path(job) for jobs in matching.values()
                                                 for job, _, is_deferred, _ in jobs if is_deferred])
        if ledger is None:
            ledger = {}
            matching = {cid: jobs for cid, jobs in matching.items() if not any(row[2] for row in jobs)}
        return {cid for cid, jobs in matching.items()
                if all(observed.get(Path(job)) == signature
                       and (not is_deferred or ledger.get(Path(job).name) == row)
                       for job, signature, is_deferred, row in jobs)}

    def prior_records(self, executor, candidates, *, details=True):
        from .rpe_accepted_history import can_import_q3_history

        started = time.monotonic()
        ready = {c['configuration_id']: c for c in candidates
                 if c['ready'] and c['configuration_id']}
        declared = {c['configuration_id'] for c in candidates if c.get('configuration_id')}
        def unavailable_reason(cid):
            return 'CONFIGURATION_PREPARATION_PENDING' if cid in declared else 'CONFIGURATION_NOT_IN_THIS_ROUND'
        from .rpe_q3_recovery import prior_history_holds
        held = prior_history_holds(getattr(executor, 'prior_q3_holds', ()))
        record_reuse = None if details else getattr(executor, 'record_prior_result_reuse', None)
        run_stopped = None if details else getattr(executor, '_user_stop_requested', None)
        cancelled = None if details else getattr(executor, 'prior_ready_history_cancelled', None)
        stopped = None
        request_configurations = executor.prior_request_configurations
        inventory = None if details else getattr(executor, 'prior_history_inventory', None)
        cpu_started = time.thread_time() if inventory is not None else None
        seeds = inventory.index_seeds(self, executor) if inventory is not None else ()
        validator = _validator(executor)
        contexts, route_contexts, comparisons = {}, {}, {}
        known, refused = {}, []
        writes = {}
        # Absence summaries are only kept for the live indexed path.
        track_absence = inventory is not None and not details and not held
        absence_jobs = defaultdict(list)
        job_configurations = {}
        absence_observed = {}
        # Deferred standby job -> its queue row, read before the import check
        # so that a later adoption always shows up as a changed row.
        absence_deferred = {}
        absence_blocked = set()
        unavailable_absence_parts = set()

        def flush():
            if writes:
                def publish():
                    self.db.executemany('INSERT OR REPLACE INTO evidence VALUES (?, ?, ?, ?)',
                                        ((job, *row) for job, row in writes.items()))
                began = time.monotonic()
                self._write_optional(publish)
                writes.clear()
                timings['evidence_flush_seconds'] += time.monotonic() - began

        def save(key, signature, context, payload):
            writes[key] = (_json(signature), context, _pack(payload))
            if len(writes) >= 64:
                flush()

        stats = dict(cache_schema=SCHEMA, cache_path=str(self.path), scanned_jobs=0,
                     cache_hits=0, request_cache_hits=0, unrelated_request_hits=0,
                     parsed_jobs=0, validated_jobs=0, invalidated_jobs=0,
                     context_changes={}, current_unresolved=[], evidence=[], scientific_calls=0, collection_calls=0,
                     indexed_out_of_scope=0, memory_hits=0, interrupted=False, process_decodes=0)

        timings = dict(setup_seconds=time.monotonic()-started, index_seconds=0.,
                       header_seconds=0., marker_seconds=0., payload_seconds=0.,
                       candidate_metadata_seconds=0., stop_seconds=0., prefetch_seconds=0.,
                       export_owner_seconds=0., export_owner_batches=0, export_owner_grouped_jobs=0,
                       route_seconds=0., route_early_rejections=0,
                       validation_seconds=0., reuse_seconds=0., cost_seconds=0.,
                       absence_owner_seconds=0., absence_owner_checks=0, absence_owner_skips=0,
                       deferred_import_seconds=0., deferred_import_checks=0,
                       unresolved_seconds=0., unresolved_checks=0,
                       absence_write_seconds=0., evidence_flush_seconds=0.)
        export_reader = getattr(executor, 'prior_export_record', None)
        batch_exports = getattr(executor, 'prior_export_records', None)
        early_route_rejection = None
        if inventory is not None and executor.method == 'PR_DF':
            early_route_rejection = getattr(executor, 'prior_history_route_excluded', None)
        if run_stopped is not None or cancelled is not None:
            next_stop_probe = 0.
            def stopped(*, force=False):
                nonlocal next_stop_probe
                began = time.monotonic()
                try:
                    if cancelled is not None and cancelled():
                        return True
                    if run_stopped is None:
                        return False
                    if inventory is not None and not force and began < next_stop_probe:
                        return False
                    # A shared-FS marker check is enough for a short stretch
                    # of cached metadata. Local cancellation remains per job.
                    result = run_stopped()
                    next_stop_probe = time.monotonic() + .25
                    return result
                finally:
                    timings['stop_seconds'] += time.monotonic() - began

        if record_reuse is not None:
            record_reuse_now = record_reuse
            def record_reuse(job):
                began = time.monotonic()
                try:
                    record_reuse_now(job)
                finally:
                    timings['reuse_seconds'] += time.monotonic() - began
        def current_signature(job):
            began = time.monotonic()
            signature = _signature(job)
            timings['marker_seconds'] += time.monotonic() - began
            return signature

        # Only share path resolution within the current batch. All marker and
        # outcome identity checks still observe the filesystem independently.
        resolved_paths = {}
        def resolved_job(job):
            if job not in resolved_paths:
                resolved_paths[job] = job.resolve()
            return resolved_paths[job]

        def read_headers(batch):
            began = time.monotonic()
            keys = [str(resolved_job(job)) for job, _ in batch]
            rows = self._read_optional(lambda: self.db.execute(
                'SELECT job, signature, context, rowid, length(payload) FROM evidence '
                'WHERE job IN (SELECT value FROM json_each(?))',
                (json.dumps(keys),)).fetchall(), ())
            headers = {key: (signature, context, row_id, size) for key, signature, context, row_id, size in rows}
            timings['header_seconds'] += time.monotonic() - began
            return headers

        def read_payload_batch(batch, headers, signatures):
            # Keep the same persistent row identity as the individual read.
            # Already decoded entries and unusually large payloads do not
            # need a second copy in the batch.
            began = time.monotonic()
            remaining = DECODED_CACHE_BYTES // 16
            pending = {}
            with inventory.lock:
                for job, _ in batch:
                    key = str(resolved_job(job))
                    header = headers.get(key)
                    if header is None:
                        continue
                    signature, context, row_id, size = header
                    if (size <= remaining and signature == _json(signatures[job])
                            and (self.path, key, row_id, signature, context) not in inventory.decoded):
                        pending[row_id] = (key, signature, context)
                        remaining -= size
            payloads = {}
            if len(pending) > 1:
                rows = self._read_optional(lambda: self.db.execute(
                    'SELECT rowid, job, signature, context, payload FROM evidence '
                    'WHERE rowid IN (SELECT value FROM json_each(?))',
                    (json.dumps(list(pending)),)).fetchall(), ())
                payloads = {row_id: payload for row_id, key, signature, context, payload in rows
                            if pending[row_id] == (key, signature, context)}
            timings['payload_seconds'] += time.monotonic() - began
            return payloads

        def observe_batch(batch):
            began = time.monotonic()
            jobs = [job for job, _ in batch]
            observations = inventory.observe_jobs(jobs)
            signatures = {}
            for job, (resolved, signature) in zip(jobs, observations):
                resolved_paths[job] = resolved
                signatures[job] = signature
            timings['marker_seconds'] += time.monotonic() - began
            return signatures

        # Recheck the evidence after validation, as in the serial path. For
        # live selection, re-stat the bounded batch in parallel before exposing
        # any of its results. The observations used for lookahead cannot serve
        # as this final check.
        verified = []

        def publish_record(job, key, signature, context, payload, updated, hit, allocation, answer):
            if hit and record_reuse is not None:
                record_reuse(job)
            if updated:
                save(key, signature, context, payload)
            known[allocation] = answer

        def publish_verified():
            if not verified:
                return
            signatures = observe_batch([(row[0], None) for row in verified])
            for row in verified:
                job, _, signature, *_ = row
                if signature == signatures[job]:
                    publish_record(*row)
                else:
                    refused.append(dict(job=str(job), reason='HISTORY_CHANGED_DURING_VALIDATION'))
            verified.clear()

        def cache_context(cid):
            data = _context(executor, cid)
            if early_route_rejection is not None:
                route_contexts[cid] = data
            contexts[cid] = _json(dict(schema=SCHEMA, validator=validator, context=data))

        export_jobs = ()
        export_owners = None
        # One full-manifest snapshot per lookup. A job missing from it gets
        # the fresh individual read below.
        export_snapshots = {}

        def read_export_owner(job):
            nonlocal export_owners
            if export_owners is None and job in export_jobs:
                export_owners = {}
                if len(export_jobs) > 1:
                    began = time.monotonic()
                    evidence = batch_exports(export_jobs, snapshots=export_snapshots)
                    timings['export_owner_seconds'] += time.monotonic() - began
                    if evidence is not None:
                        timings['export_owner_batches'] += 1
                        timings['export_owner_grouped_jobs'] += len(export_jobs)
                        export_owners = evidence
            if export_owners is not None and job in export_owners:
                return export_owners[job]
            began = time.monotonic()
            try:
                record = export_reader(job)
            finally:
                timings['export_owner_seconds'] += time.monotonic() - began
            if record is not None and export_owners is not None and job in export_jobs:
                export_owners[job] = record
            return record

        # Both the route and outcome validators can ask for the owner. Use
        # the same batch snapshot without changing the live executor.
        validation_executor = executor
        if export_reader is not None and batch_exports is not None and inventory is not None and not details:
            validation_executor = copy(executor)
            validation_executor.prior_export_record = read_export_owner

        def prefetch(batch, headers, signatures):
            pending = {}
            if details or inventory is None:
                return pending
            began = time.monotonic()
            configuration_by_context = {}
            for job, _ in batch:
                if held and resolved_job(job) in held:
                    continue
                # The lookahead is speculative. A matching cached context
                # needs no separate outcome decode; the canonical loop still
                # checks the complete signature again before adoption.
                header = headers.get(str(resolved_job(job)))
                if header and header[1]:
                    try:
                        context = header[1]
                        if context not in configuration_by_context:
                            old = json.loads(context)
                            configuration_by_context[context] = old['context']['expected']['configuration_id']
                        cid = configuration_by_context[context]
                        if cid in ready and cid not in contexts:
                            cache_context(cid)
                        if context == contexts.get(cid):
                            continue
                    except (OSError, ValueError, TypeError, KeyError, subprocess.CalledProcessError):
                        pass  # A speculative miss still goes through full validation.
                # Reuse the first observation for lookahead, avoiding an
                # extra size check and repeated signature for this job.
                signature = signatures[job]
                if not any(value is not None and value[2] >= 100_000
                           for name, value in signature if name in ('OUTCOME.json','COLLECTED_OUTCOME.json')):
                    continue
                try:
                    pending[job] = (signature, inventory.decode_async(job, signature))
                except (OSError, RuntimeError):
                    break  # canonical serial read remains available
            timings['prefetch_seconds'] += time.monotonic() - began
            return pending
        for base in executor.prior_run_dirs:
            if cancelled is not None and cancelled():
                stats['interrupted'] = True
                break
            directory = Path(base) / 'jobs' / executor.method
            resolved_root = None
            if inventory is None and not directory.exists():
                continue
            if details:
                jobs = [(p, None) for p in sorted(directory.iterdir()) if p.is_dir()]
            elif inventory is not None:
                began = time.monotonic()
                # The index is shared with other consumers, even when this
                # selector abandons its own receipt validation.
                index = inventory.index(directory, self, stopped=run_stopped, seeds=seeds)
                timings['index_seconds'] += time.monotonic() - began
                if index is None:
                    if stopped is not None and stopped():
                        stats['interrupted'] = True
                        break
                    if _directory_version(directory) is not None:
                        absence_blocked.update(ready)
                    continue
                began = time.monotonic()
                if track_absence:
                    for cid in ready:
                        for name in sorted(index.configurations.get(cid, ())):
                            absence_jobs[cid].append(directory/name)
                            job_configurations[directory/name] = cid
                matching = {name for cid in ready for name in index.configurations.get(cid, ())}
                if held:
                    resolved_directory = directory.resolve()
                    matching.update(job.name for job in held if job.parent == resolved_directory)
                stats['indexed_out_of_scope'] += len(index.names) - len(matching & index.names.keys())
                # The first batch signature already reads all markers. Avoid
                # probing the same paths separately before scheduling it.
                jobs = [(directory/name, None) for name in sorted(matching)]
                timings['candidate_metadata_seconds'] += time.monotonic() - began
            else:
                jobs = [(job,None) for job in sorted({p.parent for marker in ('*/OUTCOME.json','*/LAUNCH.json') for p in directory.glob(marker)})]
            pending = {}
            for offset, (job, observed_request) in enumerate(jobs):
                if offset % 16 == 0:
                    publish_verified()
                    unavailable_absence_parts.clear()
                    if inventory is not None and stopped is not None and stopped(force=True):
                        stats['interrupted'] = True
                        break
                    for _, future in pending.values():
                        future.cancel()
                    resolved_paths.clear()
                    batch = jobs[offset:offset+16]
                    signatures = observe_batch(batch) if inventory is not None else {}
                    if track_absence:
                        absence_observed.update(signatures)
                    headers = read_headers(batch) if inventory is not None else {}
                    payloads = read_payload_batch(batch, headers, signatures) if inventory is not None else {}
                    export_owners = None
                    if validation_executor is not executor:
                        export_jobs = tuple(path for path, _ in batch
                            if dict(signatures[path])['OUTCOME.json'] is not None
                            and dict(signatures[path])['LAUNCH.json'] is None
                            and (not held or resolved_job(path) not in held))
                    pending = prefetch(batch, headers, signatures)
                if stopped is not None and stopped():
                    stats['interrupted'] = True
                    break
                request_path = job / 'REQUEST.json'
                previous = request_configurations.get(request_path)
                if (not details and inventory is None and previous is not None
                        and previous[1] not in ready and (not held or resolved_job(job) not in held)):
                    try:
                        info = request_path.stat()
                    except FileNotFoundError:
                        pass
                    else:
                        observed_request = (info.st_dev, info.st_ino, info.st_size,
                                            info.st_mtime_ns, info.st_ctime_ns)
                    if observed_request == previous[0]:
                        stats['scanned_jobs'] += 1
                        stats['unrelated_request_hits'] += 1
                        refused.append(dict(job=str(job), reason=unavailable_reason(previous[1])))
                        continue
                signature = signatures.get(job)
                if inventory is not None and not any(
                        value is not None for name, value in signature if name in ('OUTCOME.json', 'LAUNCH.json')):
                    continue
                # An unfinished/absent job is not a reusable outcome. Read
                # its current markers at the normal processing point.
                if signature is None or dict(signature)['OUTCOME.json'] is None:
                    signature = current_signature(job)
                present = {name for name, value in signature if value is not None}
                if inventory is not None and not present.intersection(('OUTCOME.json', 'LAUNCH.json')):
                    continue
                if not present.intersection(('REQUEST.json', 'LAUNCH.json', 'OUTCOME.json')):
                    continue
                stats['scanned_jobs'] += 1
                if 'OUTCOME.json' not in present:
                    # Do not convert raw persistence absence into a new trial
                    # when an existing central adoption and summary match.
                    began = time.monotonic()
                    try:
                        if resolved_job(job) not in held and hasattr(executor,'accepted_summary'):
                            q=O.load_json(request_path);cid=q['configuration_id'];candidate=ready.get(cid)
                            if candidate is not None:
                                proposal=dict(configuration_id=cid,vector=O.interleave(q['N_X'],q['N_Y']))
                                record=executor.accepted_summary(job,proposal,request=q)
                                if record is not None:
                                    known[cid,proposal['vector']]=dict(record,cost=None if candidate['prices'] is None else
                                                                      O.cost(proposal['vector'],candidate['prices']))
                                    if record_reuse is not None:record_reuse(job)
                                    continue
                    except (OSError, ValueError, KeyError, TypeError):
                        pass
                    finally:
                        timings['unresolved_checks'] += 1
                        timings['unresolved_seconds'] += time.monotonic() - began
                    began = time.monotonic()
                    stats['current_unresolved'].append(_current_unresolved(job))
                    timings['unresolved_seconds'] += time.monotonic() - began
                    continue
                if held and resolved_job(job) in held:
                    refused.append(dict(job=str(job), reason='PRIOR_Q3_PERSISTENCE_HOLD'))
                    continue
                request_signature = tuple(signature[0][1] or ())
                key = str(resolved_job(job))
                saved = writes.get(key)
                row_id = None
                if saved is None and inventory is not None:
                    header = headers.get(key)
                    if header is not None:
                        saved, row_id = header[:2], header[2]
                elif saved is None:
                    saved = self._read_optional(lambda: self.db.execute(
                        'SELECT signature, context, payload FROM evidence WHERE job=?', (key,)).fetchone())
                cached = None
                if saved is not None and saved[0] == _json(signature):
                    try:
                        if row_id is None:
                            cached = _unpack(saved[2])
                        else:
                            def read_payload():
                                if row_id in payloads:
                                    return payloads.pop(row_id)
                                row = self._read_optional(lambda: self.db.execute(
                                    'SELECT payload FROM evidence WHERE rowid=? AND job=? AND signature=? AND context=?',
                                    (row_id, key, saved[0], saved[1])).fetchone())
                                if row is None:
                                    raise ValueError('History cache entry replaced')
                                return row[0]
                            began = time.monotonic()
                            cached, memory_hit = inventory.load_payload(
                                (self.path, key, row_id, saved[0], saved[1]), read_payload)
                            timings['payload_seconds'] += time.monotonic() - began
                            stats['memory_hits'] += memory_hit
                    except (ValueError, TypeError, zlib.error, KeyError, pickle.UnpicklingError, EOFError):
                        cached = None
                if cached is not None:
                    request = cached['request']
                    stats['request_cache_hits'] += 1
                else:
                    stats['parsed_jobs'] += 1
                    try:
                        request = json.loads(request_path.read_text())
                    except (OSError, ValueError):
                        refused.append(dict(job=str(job), reason='NO_REQUEST'))
                        continue
                    cached = dict(request=request, record=None)
                    if inventory is None and signature != current_signature(job):
                        refused.append(dict(job=str(job), reason='HISTORY_CHANGED_DURING_VALIDATION'))
                        continue
                    save(key, signature, '', cached)
                cid = request.get('configuration_id')
                deferred = (request.get('origin') or {}).get('defer_until_selected') is True
                if track_absence and deferred:
                    part = job.parents[2]
                    ledger = None
                    if part in unavailable_absence_parts:
                        timings['absence_owner_skips'] += 1
                    else:
                        began = time.monotonic()
                        ledger = self._absence_ledger(executor, [job])
                        timings['absence_owner_seconds'] += time.monotonic() - began
                        timings['absence_owner_checks'] += 1
                        if ledger is None:
                            # Only skip repeated refusals to cache absence.
                            # Owned rows and positive imports stay current.
                            unavailable_absence_parts.add(part)
                    absence_deferred[job] = None if ledger is None else ledger[job.name]
                    if ledger is None:
                        absence_blocked.add(cid)
                if request_signature:
                    request_configurations[request_path] = request_signature, cid
                candidate = ready.get(cid)
                if candidate is None:
                    # Even a currently unavailable configuration may have an
                    # unresolved old owner. Discover its status once per delta,
                    # then refresh only the current markers/process each call.
                    if details and 'outcome_status' not in cached:
                        try:
                            cached['outcome_status'] = json.loads((job / 'OUTCOME.json').read_text()).get('status')
                        except (OSError, ValueError):
                            cached['outcome_status'] = 'UNKNOWN_BAD_OUTCOME'
                        if signature == current_signature(job):
                            old_context = saved[1] if saved is not None and cached.get('record') is not None else ''
                            save(key, signature, old_context, cached)
                    if details and cached['outcome_status'] not in (O.PASS, O.FAIL, 'INCONCLUSIVE'):
                        stats['current_unresolved'].append(_current_unresolved(job, cached['outcome_status']))
                    refused.append(dict(job=str(job), reason=unavailable_reason(cid)))
                    continue
                try:
                    if deferred:
                        began = time.monotonic()
                        try:
                            importable = can_import_q3_history(job, request)
                        finally:
                            timings['deferred_import_seconds'] += time.monotonic() - began
                            timings['deferred_import_checks'] += 1
                    else:
                        importable = can_import_q3_history(job, request)
                    if not importable:
                        continue
                    if cid not in contexts:
                        cache_context(cid)
                    context = contexts[cid]
                    proposal = dict(configuration_id=cid, vector=O.interleave(request['N_X'], request['N_Y']),
                                    origin=request.get('origin', {}))
                    hit = cached.get('record') is not None and saved is not None and saved[1] == context
                    if not hit and saved is not None and cached.get('record') is not None and saved[1]:
                        pair = cid, saved[1]
                        if pair not in comparisons:
                            old, new = json.loads(saved[1]), json.loads(context)
                            old_context, new_context = old['context'], new['context']
                            if 'executor_root' not in new_context:
                                old_context = {key: value for key, value in old_context.items() if key != 'executor_root'}
                            changed = [field for field in old_context.keys() | new_context.keys()
                                       if field not in old_context or field not in new_context
                                       or _json(old_context[field]) != _json(new_context[field])]
                            if old['schema'] != new['schema']:
                                changed.append('schema')
                            if not _same_validator(old['validator'],new['validator']):
                                changed.append('validator')
                            comparisons[pair] = changed
                        hit = not comparisons[pair]
                        for field in comparisons[pair]:
                            stats['context_changes'][field] = stats['context_changes'].get(field, 0) + 1
                    needs_export = export_reader is not None and 'LAUNCH.json' not in present
                    export_checked = hit and needs_export
                    exported_owner = read_export_owner(job) if export_checked else None
                    if hit and cached.get('exported_owner') != exported_owner:
                        hit = False
                    if hit:
                        record = cached['record']
                        stats['cache_hits'] += 1
                    else:
                        if saved is not None:
                            stats['invalidated_jobs'] += 1
                        began = time.monotonic()
                        try:
                            if early_route_rejection is not None:
                                if resolved_root is None:
                                    resolved_root = directory.parent.parent.resolve()
                                if early_route_rejection(request, route_contexts[cid], resolved_root):
                                    timings['route_early_rejections'] += 1
                                    refused.append(dict(job=str(job), reason='DIFFERENT_JOB_KEY_OR_ROUTE'))
                                    continue
                            route_matches = (executor.job_dir(proposal).name == job.name
                                             and validation_executor.prior_same_route(job, cid, request=request))
                        finally:
                            timings['route_seconds'] += time.monotonic() - began
                        if not route_matches:
                            refused.append(dict(job=str(job), reason='DIFFERENT_JOB_KEY_OR_ROUTE'))
                            continue
                        if needs_export and not export_checked:
                            exported_owner = read_export_owner(job)
                        prepared = pending.pop(job, None)
                        decoded = None
                        if prepared is not None and prepared[0] == signature:
                            try:
                                packed = prepared[1].result()
                                if packed is not None and signature == current_signature(job):
                                    decoded = _unpack(packed)
                                    stats['process_decodes'] += 1
                            except Exception:
                                # The canonical read still determines errors.
                                decoded = None
                        previous = getattr(O._PREDECODED_OUTCOME, 'value', None)
                        began = time.monotonic()
                        try:
                            if decoded is not None:
                                O._PREDECODED_OUTCOME.value = (job, decoded)
                            record = validation_executor.ingest_prior(job, proposal)
                        finally:
                            O._PREDECODED_OUTCOME.value = previous
                            timings['validation_seconds'] += time.monotonic() - began
                        stats['validated_jobs'] += 1
                        if record['status'] not in (O.PASS, O.FAIL, 'INCONCLUSIVE'):
                            refused.append(dict(job=str(job), reason='PRIOR_Q3_PERSISTENCE_HOLD'
                                                if record.get('failure_kind')=='PRIOR_RUN_UNKNOWN'
                                                else record['status'] + ':' + str(record.get('reason'))))
                            if details:
                                stats['current_unresolved'].append(_current_unresolved(job, record['status']))
                            continue
                        cached = dict(cached, record=record, outcome_status=record['status'],
                                      exported_owner=exported_owner)
                    if inventory is None and signature != current_signature(job):
                        refused.append(dict(job=str(job), reason='HISTORY_CHANGED_DURING_VALIDATION'))
                        continue
                    updated = not hit or saved[1] != context
                    if details:
                        if 'provenance' not in cached:
                            cached['provenance'] = dict(job=key, sha256=_hashes(job, signature))
                            if signature != current_signature(job):
                                refused.append(dict(job=str(job), reason='HISTORY_CHANGED_DURING_VALIDATION'))
                                continue
                            updated = True
                        stats['evidence'].append(cached['provenance'])
                    job_path = str(job.relative_to(executor.root)) if job.is_relative_to(executor.root) else str(job)
                    began = time.monotonic()
                    cost = None if candidate['prices'] is None else O.cost(proposal['vector'], candidate['prices'])
                    timings['cost_seconds'] += time.monotonic() - began
                    publication = (job, key, signature, context, cached, updated, hit,
                                   (cid, proposal['vector']),
                                   dict(record, job=job_path, source='PRIOR_ROUND_JOB', cost=cost))
                    if inventory is not None:
                        verified.append(publication)
                    else:
                        publish_record(*publication)
                except (OSError, ValueError, KeyError, TypeError, subprocess.CalledProcessError) as exc:
                    refused.append(dict(job=str(job), reason='HISTORY_METADATA_ERROR:' + str(exc)))
            publish_verified()
            if stats['interrupted']:
                for _, future in pending.values():
                    future.cancel()
                break
            for _, future in pending.values():
                future.cancel()
        if track_absence and not stats['interrupted']:
            began = time.monotonic()
            self._record_absences(executor, ready, known, refused, absence_jobs, job_configurations,
                                  absence_observed, absence_deferred, absence_blocked, contexts, cache_context)
            timings['absence_write_seconds'] += time.monotonic() - began
        flush()
        stats.update(known_records=len(known), refused_records=len(refused), wall_seconds=time.monotonic() - started)
        stats['lookup_timing'] = timings
        stats['cache_busy_open'] = self._busy_open
        stats['cache_busy_reads'] = self._busy_reads
        stats['cache_busy_writes'] = self._busy_writes
        if inventory is not None and (stats['wall_seconds'] >= 2 or timings['route_early_rejections']):
            executor.log(event='PRIOR_HISTORY_LOOKUP_TIMING', seconds=stats['wall_seconds'],
                         thread_cpu_seconds=time.thread_time() - cpu_started,
                         scanned=stats['scanned_jobs'], memory_hits=stats['memory_hits'],
                         cache_hits=stats['cache_hits'], validated=stats['validated_jobs'],
                         invalidated=stats['invalidated_jobs'], parsed=stats['parsed_jobs'],
                         process_decodes=stats['process_decodes'], known=stats['known_records'],
                         refused=stats['refused_records'], context_changes=stats['context_changes'],
                         interrupted=stats['interrupted'], **timings)
        self.stats_by_method[executor.method] = stats
        return known, refused, stats
