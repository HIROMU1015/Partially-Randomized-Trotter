"""Local, disposable metadata reuse and congestion feedback for Q3 readiness.

Cache entries are observations, never a host eligibility decision. The fixed
request's adapter dry check and worker's actual fingerprint are still required.
"""
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time

# The positive lookup hint is shorter than a slow dry-check. Never cache missing
# objects, and never use the cache as evidence of a completed evaluation.
HINT_SECONDS = 30


class ReadinessIOLane:
    """Grow with successful saturated waves; back off on slow/failed I/O."""
    def __init__(self, initial):
        self.window = max(1, initial)
        self.successes = 0
        self.latency_reference = None
        self.slow_completions = 0
        self.outstanding_after_backoff = 0

    def observe(self, result, *, inflight, maximum):
        """Called under the controller lock; inflight includes this result."""
        old = self.window
        elapsed = result.get('readiness_seconds')
        reason = str(result.get('reason', '')).lower()
        timeout = ('timed out' in reason or 'timeoutexpired' in reason
                   or 'timeout' in reason and 'readiness' in reason)
        measured = type(elapsed) in (int,float) and 0 <= elapsed < float('inf')
        saturated = inflight >= min(self.window,maximum)
        slow = measured and elapsed >= 60  # ahead of the 90 s dry-check timeout
        if (measured and self.latency_reference is not None and saturated
                and elapsed >= max(10., 3*self.latency_reference)):
            self.slow_completions += 1
        else:
            self.slow_completions = 0
        if measured and result.get('status') == 'PASS' and not slow:
            if self.latency_reference is None:
                self.latency_reference = elapsed
            elif elapsed < 2*self.latency_reference:
                # Learn a fast service-time reference, not the overloaded
                # times that caused demand to inflate the previous window.
                self.latency_reference = .8*self.latency_reference + .2*elapsed
        if self.outstanding_after_backoff:
            self.outstanding_after_backoff -= 1
            return None
        if timeout or slow or self.slow_completions>=2:
            self.window = max(1, (self.window+1)//2)
            self.successes = self.slow_completions = 0
            # Do not contract repeatedly for failures from the same old wave.
            self.outstanding_after_backoff = max(0, inflight-1)
        elif result.get('status') == 'PASS' and type(elapsed) in (int,float) and 0 <= elapsed < 60:
            if saturated:
                self.successes += 1
            if self.successes >= min(self.window, maximum):
                self.window = min(maximum, self.window+max(1,self.window//4))
                self.successes = 0
        return (old, self.window) if old != self.window else None


def _key(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


class ReadinessObservationCache:
    """One invocation's scratch-local observations, shared across subprocesses.

    Per-key flock prevents dozens of concurrent readers from all making the same
    cold Git lookup. A missing or corrupt cache merely falls back to original
    operations. Nothing in this directory is scientific evidence.
    """
    def __init__(self, directory):
        self.directory = Path(directory)

    @staticmethod
    def _identity(path):
        info = path.stat()
        return [info.st_dev, info.st_ino, info.st_mode, info.st_size,
                info.st_mtime_ns, info.st_ctime_ns]

    @staticmethod
    def _read(path):
        try:
            value = json.loads(path.read_bytes())
            return value if isinstance(value, dict) else {}
        except (OSError, ValueError):
            return {}

    def _locked(self, key, action, fallback):
        import fcntl
        path = self.directory/(key+'.json')
        try:
            lock = (self.directory/(key+'.lock')).open('a+b')
        except OSError:
            return fallback()
        with lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX)
            except OSError:
                return fallback()
            result, updated = action(self._read(path))
            if updated is not None:
                temp = None
                try:
                    with tempfile.NamedTemporaryFile(mode='w', dir=self.directory, delete=False) as out:
                        temp = Path(out.name)
                        json.dump(updated,out,separators=(',', ':'))
                    os.replace(temp,path)
                except OSError:
                    pass  # the real check already completed
                finally:
                    if temp is not None:
                        try:temp.unlink(missing_ok=True)
                        except OSError:pass
            return result

    def missing_git_inputs(self, repository, rows, check):
        """Reuse only recent positive existence hints for exact locators."""
        rows = list(rows)
        if not rows:
            return []
        repository_key = _key(['git-availability', str(Path(repository).resolve())])
        observations = self.directory/(repository_key+'.json')

        def identity(row):
            return _key([row['commit'],row['path'],row.get('sha256')])

        def recent(old):
            now = time.monotonic()
            return {k:v for k,v in old.items() if type(v) in (int,float) and 0 <= now-v < HINT_SECONDS}

        def unchecked():
            verified = recent(self._read(observations))
            return [row for row in rows if identity(row) not in verified]

        pending = unchecked()
        if not pending:
            return []

        # Coalesce identical cold batches. Never hold the repository's
        # observation lock while Git is reading from a shared checkout.
        batch = _key(['git-availability-batch', repository_key, sorted({identity(row) for row in pending})])

        def check_batch(_):
            remaining = unchecked()
            if not remaining:
                return [], None
            missing = check(remaining)
            checked = time.monotonic()
            verified = {identity(row) for row in remaining} - {identity(row) for row in missing}
            if verified:
                def publish(old):
                    hints = recent(old)
                    hints.update(dict.fromkeys(verified, checked))
                    return None, hints

                self._locked(repository_key, publish, lambda: None)
            return missing, None

        return self._locked(batch, check_batch, lambda: check(rows))

    def _file_observation(self, path, kind, verify):
        path = Path(path)
        def action(old):
            original = self._identity(path)
            now = time.monotonic()
            # The existing fixed_file_sha guard also bypasses caching for a
            # recently modified file: some filesystems can report the same
            # timestamp/size for two writes in one clock tick.
            recent = time.time_ns()-max(original[-2:]) < 1_000_000_000
            value = old.get('sha256')
            if (not recent and old.get('identity') == original and type(old.get('epoch')) in (int,float)
                    and 0 <= now-old['epoch'] < HINT_SECONDS
                    and isinstance(value,str) and len(value)==64 and all(c in '0123456789abcdef' for c in value)):
                return value, None
            value = verify()
            if self._identity(path) != original:
                raise ValueError('Fixed file changed during readiness observation: '+str(path))
            return value, ({} if recent else dict(identity=original,epoch=time.monotonic(),sha256=value))
        return self._locked(_key([kind,str(path.resolve())]), action, verify)

    def file_sha(self, path):
        return self._file_observation(path,'file-sha',lambda:hashlib.sha256(Path(path).read_bytes()).hexdigest())

    def verified_git_file(self, path, commit, verify):
        return self._file_observation(path,['git-matched-file',commit],verify)
