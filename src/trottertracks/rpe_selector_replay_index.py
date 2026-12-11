"""Disposable same-RUN Q3 selector replay records.

Only already adopted ledger rows can use an entry. The ordinary validation
remains authoritative and is repeated asynchronously for every entry used
from disk. No queue or scientific evidence is written here.
"""
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
import json
import os
from pathlib import Path
import threading
import time

from .rpe_q3_store import digest
from .rpe_q3_worker import atomic

VERSION = 1
BOUNDS = ('MSE_lower', 'MSE_upper')


def encode_answer(answer):
    result = dict(answer)
    for name in BOUNDS:
        value = Fraction(result[name])
        result[name] = [hex(value.numerator), hex(value.denominator)]
    return result


def decode_answer(answer):
    result = dict(answer)
    for name in BOUNDS:
        n, d = result[name]
        n, d = int(n, 16), int(d, 16)
        if n < 0 or d <= 0:
            raise ValueError('Invalid adopted rational')
        from .rpe_plan_history_cache import _cached_fraction
        result[name] = getattr(Fraction, '_from_coprime_ints', _cached_fraction)(n, d)
    if not 0 <= result['MSE_lower'] <= result['MSE_upper']:
        raise ValueError('Invalid adopted bounds')
    return result


class SelectorReplayIndex:
    def __init__(self, part, plan_sha256, validator, on_failure):
        part = Path(part).resolve()
        independent = part.parent.name == 'parts' and part.parent.parent.name == 'independent-search'
        run = part.parents[2] if independent else part
        self.shared_stop_path = part.parent.parent/'STOP_REQUESTED.json' if independent else None
        self.cache_available = validator is not None
        self.context = dict(version=VERSION, run=str(run), part=str(part),
                            plan_sha256=plan_sha256, validator=validator)
        self.context_key = digest(self.context)
        self.directory = part/'distributed'/'Q3_SELECTOR_INDEX'
        self.disabled_path = run/'Q3_SELECTOR_INDEX_FAILED.json'
        self.disabled = self.disabled_path.exists()
        self.error = None
        self.error_reported = False
        self.lock = threading.RLock()
        self.entries = {}
        self.method_locks = {}
        self.references = {}
        self.streams = {}
        self.pending_path = self.directory/'VERIFY_PENDING.jsonl'
        self.pending_stream = None
        self.pending = []
        self.scheduled = set()
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='rpe-replay-audit',
                                       initializer=self._lower_priority)
        self.on_failure = on_failure

    @staticmethod
    def _lower_priority():
        try:
            os.setpriority(os.PRIO_PROCESS, threading.get_native_id(), 10)
        except (AttributeError, OSError):
            pass

    def _path(self, method):
        if not isinstance(method, str) or not method.replace('_', '').isalnum():
            raise ValueError('Invalid selector method')
        return self.directory/(method+'.jsonl')

    def _method(self, method):
        with self.lock:
            method_lock = self.method_locks.setdefault(method, threading.Lock())
        with method_lock:
            if method in self.entries:
                return self.entries[method]
            records, references = {}, {}
            try:
                with self._path(method).open('rb') as stream:
                    while True:
                        offset = stream.tell()
                        line = stream.readline()
                        if not line:
                            break
                        try:
                            envelope = json.loads(line)
                            entry = envelope['entry']
                            if (envelope['context'] != self.context_key
                                    or envelope['sha256'] != digest(entry)):
                                continue
                            records[entry['job']] = entry
                            references[method, entry['job']] = (offset, envelope['sha256'])
                        except (ValueError, KeyError, TypeError, AttributeError):
                            continue
            except OSError:
                pass
            with self.lock:
                self.entries[method] = records
                self.references.update(references)
            return records

    def lookup(self, method, job, identity):
        if self.disabled or not self.cache_available:
            return None
        records = self._method(method)
        with self.lock:
            record = records.get(job)
            if not self.disabled and record is not None and record.get('identity') == list(identity):
                return record
        return None

    def remember(self, method, entry):
        if self.disabled or not self.cache_available:
            return
        records = self._method(method)
        with self.lock:
            if self.disabled:
                return
            if records.get(entry['job']) == entry:
                return
            try:
                if method not in self.streams:
                    self.directory.mkdir(parents=True, exist_ok=True)
                    # A newline isolates a torn final record from new entries.
                    stream = self._path(method).open('ab')
                    self.streams[method] = stream
                    stream.write(b'\n'+json.dumps({'metadata': self.context}).encode()+b'\n')
                envelope = dict(context=self.context_key, entry=entry, sha256=digest(entry))
                stream = self.streams[method]
                offset = stream.tell()
                stream.write(json.dumps(envelope, separators=(',', ':')).encode()+b'\n')
                records[entry['job']] = entry
                self.references[method, entry['job']] = (offset, envelope['sha256'])
            except (OSError, ValueError, TypeError):
                pass  # Loss of an index record is an ordinary cold miss.

    def flush(self):
        with self.lock:
            for stream in self.streams.values():
                try:
                    stream.flush()
                except OSError:
                    pass

    def check_external_failure(self):
        if self.error is not None:
            return
        # A new or previously inactive part must also respect an uncleared
        # scientific STOP. After explicit review clears that STOP, the
        # persistent failure record continues disabling the cache.
        if self.shared_stop_path is not None:
            try:
                marker = json.loads(self.shared_stop_path.read_text())
                stopped = marker.get('reason') == 'Q3_SELECTOR_REPLAY_INDEX_MISMATCH'
            except FileNotFoundError:
                stopped = False
            except (OSError, ValueError, AttributeError):
                marker = {}
                stopped = self.disabled_path.exists()
            if stopped:
                report = dict(reason='Same RUN has an unresolved selector index STOP',
                              origin=marker.get('index_context'),
                              index_failure=marker.get('index_failure'))
                self.fail(report, publish=not self.disabled_path.exists())
                return
        if not self.disabled and self.disabled_path.exists():
            self.fail(dict(reason='A peer part disabled the same RUN index'), publish=False)

    def fail(self, report, *, publish=True):
        with self.lock:
            if self.error is not None:
                return
            self.disabled = True
            self.error = RuntimeError('Q3 selector replay index mismatch; review required')
        if self.shared_stop_path is not None:
            try:
                atomic(self.shared_stop_path, dict(reason='Q3_SELECTOR_REPLAY_INDEX_MISMATCH',
                       requested_epoch=time.time(), index_context=self.context, index_failure=report),
                       publish_once=True)
            except OSError:
                pass  # Keep any earlier STOP and still stop this controller.
        if publish:
            try:
                atomic(self.disabled_path, dict(context=self.context, **report), publish_once=True)
            except OSError:
                pass
        self.on_failure(report, self.error)

    @staticmethod
    def _audit_key(method, entry, checksum):
        return (method, entry['job'], tuple(entry['identity']), entry['validation'], entry['route'], checksum)

    def _schedule(self, method, entry, checksum, verification):
        self.scheduled.add(self._audit_key(method, entry, checksum))

        def audit():
            try:
                if not verification():
                    raise ValueError('Current full validation disagrees with indexed answer')
            except Exception as exc:
                self.fail(dict(method=method, job=entry['job'], identity=entry['identity'],
                               configuration=entry['key'][0], vector=entry['key'][1],
                               answer=entry['answer'], reason=str(exc)))

        self.pending.append(self.pool.submit(audit))

    def verify_later(self, method, entry, verification):
        with self.lock:
            if self.disabled or not self.cache_available:
                return False
            try:
                if self.entries[method].get(entry['job']) is not entry:
                    return False
                offset, checksum = self.references[method, entry['job']]
                key = self._audit_key(method, entry, checksum)
                if key in self.scheduled:
                    return True
                # Reference the append-only record, not a second copy of the
                # potentially very large exact fractions. Flush before yield,
                # so abnormal controller exit cannot lose an outstanding audit.
                if method in self.streams:
                    self.streams[method].flush()
                if self.pending_stream is None:
                    self.directory.mkdir(parents=True, exist_ok=True)
                    self.pending_stream = self.pending_path.open('ab')
                    self.pending_stream.write(b'\n')
                reference = dict(method=method, offset=offset, sha256=checksum)
                self.pending_stream.write(json.dumps(reference).encode()+b'\n')
                self.pending_stream.flush()
            except (OSError, KeyError, ValueError):
                return False  # No untracked indexed answer may be yielded.
            self._schedule(method, entry, checksum, verification)
            return True

    def recover_pending(self, verification):
        """Resume the deferred full checks, even for methods no longer selected."""
        if self.disabled:
            return
        try:
            with self.pending_path.open('r+b') as stream:
                while True:
                    offset = stream.tell()
                    line = stream.readline()
                    if not line:
                        break
                    if not line.endswith(b'\n'):
                        # Publication is flushed with its terminating newline
                        # before the selector can use the answer. Discard only
                        # this unpublished tail, so later appends remain valid.
                        stream.truncate(offset)
                        break
                    if not line.strip():
                        continue
                    reference = json.loads(line)
                    method = reference['method']
                    with self._path(method).open('rb') as records:
                        records.seek(reference['offset'])
                        envelope = json.loads(records.readline())
                    entry = envelope['entry']
                    checksum = reference['sha256']
                    if envelope['sha256'] != checksum or digest(entry) != checksum:
                        raise ValueError('Outstanding audit record changed')
                    key = self._audit_key(method, entry, checksum)
                    with self.lock:
                        if key not in self.scheduled:
                            self._schedule(method, entry, checksum, lambda m=method, e=entry: verification(m, e))
        except FileNotFoundError as exc:
            if Path(exc.filename) != self.pending_path:
                self.fail(dict(reason='Outstanding audit record missing'))
        except (OSError, ValueError, KeyError, TypeError) as exc:
            self.fail(dict(reason='Cannot restore outstanding index audit: '+str(exc)))

    def _clear_verified(self):
        with self.lock:
            if self.error is not None or self.disabled or any(not future.done() for future in self.pending):
                return
            try:
                if self.pending_stream is not None:
                    self.pending_stream.close()
                    self.pending_stream = None
                self.pending_path.unlink(missing_ok=True)
            except OSError:
                pass  # A duplicate audit after restart is safe.

    def verify_all(self):
        checked = 0
        while True:
            with self.lock:
                pending = tuple(self.pending[checked:])
                if not pending:
                    break
                checked += len(pending)
            for future in pending:
                future.result()
        self.check_external_failure()
        self.flush()
        if self.error is not None:
            self.error_reported = True
            raise self.error
        self._clear_verified()

    def close(self):
        # Even a handoff drains checks for entries already used; unread
        # selector rows stay in the original queue for the next controller.
        self.pool.shutdown(wait=True)
        self.check_external_failure()
        self._clear_verified()
        with self.lock:
            if self.pending_stream is not None:
                try:
                    self.pending_stream.close()
                except OSError:
                    pass
                self.pending_stream = None
            for stream in self.streams.values():
                try:
                    stream.close()
                except OSError:
                    pass
            self.streams.clear()
