"""Small, invocation-local diagnostics for the independent PBS controller."""
from datetime import datetime, timezone
import json
import threading
import time


def mark():
    return time.monotonic(), time.time()


def read_count():
    from .rpe_q3_store import QueueStoreProfile
    try:
        return QueueStoreProfile.thread_rchar()
    except Exception:
        return None


def _utc(epoch):
    return datetime.fromtimestamp(epoch, timezone.utc).isoformat().replace('+00:00', 'Z')


class StartupHistory:
    """Hold only early spans until EXECUTOR_START supplies their common zero."""

    def __init__(self, *, wait_for_executor=False):
        self._lock = threading.Lock()
        self._pending = [] if wait_for_executor else None
        self._origin = None
        self._invocation = None
        self.poll_pending = self.claim_pending = True

    def anchor(self, invocation, monotonic):
        with self._lock:
            self._invocation, self._origin = invocation, monotonic
            pending, self._pending = self._pending, None
        for record in pending or ():
            self._emit(*record)

    def finish(self, stage, start, *, end=None, **fields):
        record = stage, start, end or mark(), fields
        with self._lock:
            if self._pending is not None:
                self._pending.append(record)
                return
        self._emit(*record)

    def _emit(self, stage, start, end, fields):
        try:
            record = dict(event='PBS_STARTUP_HISTORY', stage=stage, start_utc=_utc(start[1]),
                          end_utc=_utc(end[1]), seconds=round(end[0]-start[0], 6), **fields)
            if self._origin is not None:
                record.update(invocation=self._invocation,
                              start_seconds=round(start[0]-self._origin, 6),
                              end_seconds=round(end[0]-self._origin, 6))
            # One write even when prefetch and a worker poll finish together.
            print(json.dumps(record)+'\n', end='', flush=True)
        except Exception:
            pass  # A broken diagnostic stream must not interrupt recovery or dispatch.

    def read(self, stage, operation):
        start, before = mark(), read_count()
        rows = operation()
        after = read_count()
        counts = (dict(active=len(rows[0]), accepted=len(rows[1])) if stage == 'resume_rows'
                  else dict(accepted=len(rows)))
        self.finish(stage, start, read_bytes=None if None in (before, after) else after-before, **counts)
        return rows

    def first_poll(self):
        with self._lock:
            if self.poll_pending:
                self.poll_pending = False
                return mark()

    def committed_claim(self, start, count):
        """Capture the first durable claim here, emit after releasing the queue lock."""
        with self._lock:
            if not self.claim_pending:
                return
            self.claim_pending = False
            return start, mark(), count
