"""Per-site wait and hold times of the controller's shared condition lock.

The controller serializes its in-memory queue state with one reentrant
condition lock.  A long hold anywhere delays every RPC that needs it, but
the existing ``DISTRIBUTED_RPC_LOCK_*`` events cover only the few sites that
use ``_rpc_queue_lock``.  :class:`ProfiledRLock` measures every outermost
acquisition and attributes it to the first caller frame outside the lock
machinery.  Statistics are aggregated in memory; callers drain a bounded
summary periodically, so the lock path itself never performs I/O.
"""
import contextlib
import os
import sys
import threading
import time

# Compare compiled code filenames, which may differ from ``__file__``.
_SKIP_FILES = {threading.Condition.__enter__.__code__.co_filename,
               contextlib._GeneratorContextManager.__enter__.__code__.co_filename}


class SharedLockProfile:
    """Aggregate acquisition statistics per caller site until drained."""

    def __init__(self, *, helpers=(), slow_seconds=1.0):
        self.helpers = frozenset(helpers)
        self.slow_seconds = slow_seconds
        self._guard = threading.Lock()
        self._labels = {}
        self._sites = {}
        self._started = time.monotonic()

    def site(self, frame):
        """Name the first frame outside threading/contextlib and helper functions."""
        while frame is not None and (frame.f_code.co_filename in _SKIP_FILES
                                     or frame.f_code.co_name in self.helpers):
            frame = frame.f_back
        if frame is None:
            return '?'
        key = (frame.f_code, frame.f_lineno)
        label = self._labels.get(key)
        if label is None:
            code = frame.f_code
            label = '%s:%s:%d' % (os.path.basename(code.co_filename), code.co_name, frame.f_lineno)
            self._labels[key] = label
        return label

    def _stats(self, site):
        stats = self._sites.get(site)
        if stats is None:
            # acquisitions, held, held_max, slow_holds, wait, wait_max, busy
            stats = self._sites[site] = [0, 0., 0., 0, 0., 0., 0]
        return stats

    def acquired(self, site, waited):
        with self._guard:
            stats = self._stats(site)
            stats[0] += 1
            stats[4] += waited
            if waited > stats[5]:
                stats[5] = waited

    def reacquired(self, site, waited):
        """A Condition.wait reacquisition: contention, not a new acquisition."""
        with self._guard:
            stats = self._stats(site)
            stats[4] += waited
            if waited > stats[5]:
                stats[5] = waited

    def busy(self, site, waited):
        """A non-blocking or timed acquisition that did not get the lock."""
        with self._guard:
            stats = self._stats(site)
            stats[6] += 1
            stats[4] += waited
            if waited > stats[5]:
                stats[5] = waited

    def held(self, site, seconds):
        with self._guard:
            stats = self._stats(site)
            stats[1] += seconds
            if seconds > stats[2]:
                stats[2] = seconds
            if seconds >= self.slow_seconds:
                stats[3] += 1

    def drain(self, *, limit=12):
        """Return and reset the statistics since the previous drain."""
        now = time.monotonic()
        with self._guard:
            sites, self._sites = self._sites, {}
            started, self._started = self._started, now
        if not sites:
            return None
        rows = sorted(sites.items(), key=lambda item: -(item[1][1] + item[1][4]))
        def row(site, stats):
            return dict(site=site, acquisitions=stats[0], held_seconds=round(stats[1], 4),
                        held_max_seconds=round(stats[2], 4), slow_holds=stats[3],
                        wait_seconds=round(stats[4], 4), wait_max_seconds=round(stats[5], 4),
                        busy=stats[6])
        rest = [stats for _, stats in rows[limit:]]
        return dict(window_seconds=round(now - started, 3),
                    held_seconds=round(sum(stats[1] for _, stats in rows), 4),
                    wait_seconds=round(sum(stats[4] for _, stats in rows), 4),
                    acquisitions=sum(stats[0] for _, stats in rows),
                    busy=sum(stats[6] for _, stats in rows),
                    slow_seconds=self.slow_seconds,
                    sites=[row(site, stats) for site, stats in rows[:limit]],
                    other_sites=dict(count=len(rest),
                                     held_seconds=round(sum(stats[1] for stats in rest), 4),
                                     wait_seconds=round(sum(stats[4] for stats in rest), 4)))


class ProfiledRLock:
    """A reentrant lock that reports outermost hold times to a profile.

    It implements the private ``_release_save``/``_acquire_restore``/
    ``_is_owned`` protocol, so ``threading.Condition`` releases it fully
    while waiting.  Hold bookkeeping is changed only by the owning thread.
    """
    __slots__ = ('_lock', '_count', '_site', '_since', 'profile')

    def __init__(self, profile):
        self._lock = threading.RLock()
        self._count = 0
        self._site = None
        self._since = 0.
        self.profile = profile

    def acquire(self, blocking=True, timeout=-1):
        if self._count and self._lock._is_owned():
            # Reentrant acquisition by the owner: never waits.
            self._lock.acquire()
            self._count += 1
            return True
        started = time.monotonic()
        if not self._lock.acquire(blocking, timeout):
            self.profile.busy(self.profile.site(sys._getframe(1)), time.monotonic() - started)
            return False
        now = time.monotonic()
        self._count = 1
        self._site = site = self.profile.site(sys._getframe(1))
        self._since = now
        self.profile.acquired(site, now - started)
        return True

    def release(self):
        if not self._lock._is_owned():
            raise RuntimeError('cannot release un-acquired lock')
        if self._count != 1:
            self._count -= 1
            self._lock.release()
            return
        site, held = self._site, time.monotonic() - self._since
        self._count = 0
        self._site = None
        self._lock.release()
        self.profile.held(site, held)

    def __enter__(self):
        return self.acquire()

    def __exit__(self, *_):
        self.release()

    def locked(self):
        return self._count > 0

    def _is_owned(self):
        return self._lock._is_owned()

    def _release_save(self):
        site, count, held = self._site, self._count, time.monotonic() - self._since
        self._count = 0
        self._site = None
        inner = self._lock._release_save()
        self.profile.held(site, held)
        return inner, site, count

    def _acquire_restore(self, state):
        inner, site, count = state
        started = time.monotonic()
        self._lock._acquire_restore(inner)
        now = time.monotonic()
        self._count = count
        self._site = site
        self._since = now
        self.profile.reacquired(site, now - started)

    def __repr__(self):
        return '<%s count=%d site=%r>' % (type(self).__name__, self._count, self._site)


_SKIP_FILES.add(ProfiledRLock.acquire.__code__.co_filename)
_SKIP_FILES = frozenset(_SKIP_FILES)
