"""Disposable same-RUN Q3 selector replay records.

Only already adopted ledger rows can use an entry. The ordinary validation
remains authoritative and is repeated asynchronously for every entry used
from disk. No queue or scientific evidence is written here.
"""
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
import hashlib
import json
import os
from pathlib import Path
import threading
import time
import zlib

from .rpe_q3_store import digest
from .rpe_q3_worker import atomic

VERSION = 2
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
        self.payload_streams = {}
        self.payload_readers = {}
        self.payload_sizes = {}
        self.audit_readers = {}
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

    def _path(self, method, version=VERSION):
        if not isinstance(method, str) or not method.replace('_', '').isalnum():
            raise ValueError('Invalid selector method')
        # Preserve v1 files for any outstanding audit. Ordinary v2 lookups
        # never parse the legacy, potentially multi-GB JSONL.
        name = method+'.jsonl' if version == 1 else f'{method}.v{version}.jsonl'
        return self.directory/name

    def _payload_path(self, method, version=VERSION):
        return self._path(method, version).with_suffix('.answers.zlib')

    def _method(self, method):
        with self.lock:
            method_lock = self.method_locks.setdefault(method, threading.Lock())
        with method_lock:
            if method in self.entries:
                return self.entries[method]
            records, references = {}, {}
            try:
                with self._path(method, VERSION).open('rb') as stream:
                    while True:
                        offset = stream.tell()
                        line = stream.readline()
                        if not line:
                            break
                        try:
                            envelope = json.loads(line)
                            entry = envelope['entry']
                            if (envelope['context'] != self.context_key
                                    or envelope['sha256'] != digest(entry)
                                    or 'payload' not in entry or 'answer' in entry):
                                continue
                            job = entry['job']
                            records[job] = entry
                            references[method, job] = dict(method=method, job=job, version=VERSION,
                                                          offset=offset, sha256=envelope['sha256'])
                        except (ValueError, KeyError, TypeError, AttributeError):
                            continue
            except OSError:
                pass
            with self.lock:
                self.entries[method] = records
                self.references.update(references)
            return records

    def _read_answer(self, method, version, metadata):
        payload = metadata['payload']
        offset, size = payload['offset'], payload['size']
        if type(offset) is not int or type(size) is not int or offset < 0 or size <= 0:
            raise ValueError('Invalid selector payload locator')
        key = method, version
        with self.lock:
            if version == VERSION and method in self.payload_streams:
                writer = self.payload_streams[method]
                writer.flush()
                self.payload_sizes[key] = writer.tell()
            reader = self.payload_readers.get(key)
            if reader is None:
                reader = self._payload_path(method, version).open('rb')
                self.payload_readers[key] = reader
                self.payload_sizes[key] = os.fstat(reader.fileno()).st_size
            fd = reader.fileno()
            # The immutable shared file is opened once. Bound the requested
            # buffer by its known size; a subsequent short read is a miss.
            if offset+size > self.payload_sizes[key]:
                raise ValueError('Incomplete selector payload')
        data = os.pread(fd, size, offset)
        if len(data) != size or hashlib.sha256(data).hexdigest() != payload['sha256']:
            raise ValueError('Selector payload checksum differs')
        raw = zlib.decompress(data)
        if len(raw) != payload['raw_size']:
            raise ValueError('Selector payload length differs')
        answer = json.loads(raw)
        if not isinstance(answer, dict):
            raise ValueError('Invalid selector answer')
        return dict({k:v for k,v in metadata.items() if k != 'payload'}, answer=answer)

    def lookup(self, method, job, identity):
        if self.disabled or not self.cache_available:
            return None
        records = self._method(method)
        with self.lock:
            record = records.get(job)
            if self.disabled or record is None or record.get('identity') != list(identity):
                return None
            reference = self.references[method, job]
        try:
            entry = self._read_answer(method, reference['version'], record)
        except (OSError, ValueError, KeyError, TypeError, ArithmeticError, zlib.error):
            return None
        return entry, reference

    def remember(self, method, entry):
        if self.disabled or not self.cache_available:
            return
        records = self._method(method)
        # Compression is independent across methods and leaves exact encoded
        # fractions unchanged. Only the small metadata remains resident.
        try:
            raw = json.dumps(entry['answer'], sort_keys=True, separators=(',', ':')).encode()
            compressed = zlib.compress(raw, level=1)
            payload_sha = hashlib.sha256(compressed).hexdigest()
            metadata = {k:v for k,v in entry.items() if k != 'answer'}
        except (ValueError, TypeError, KeyError):
            return
        with self.lock:
            if self.disabled:
                return
            old = records.get(entry['job'])
            if old and old.get('payload', {}).get('sha256') == payload_sha and (
                    {k:v for k,v in old.items() if k != 'payload'} == metadata):
                # Revalidate an existing payload on a miss: a matching
                # checksum alone is insufficient if its file was damaged.
                try:
                    if self._read_answer(method, VERSION, old) == entry:
                        return
                except (OSError, ValueError, KeyError, TypeError, zlib.error):
                    pass
            try:
                if method not in self.streams:
                    self.directory.mkdir(parents=True, exist_ok=True)
                    payload_stream = self._payload_path(method, VERSION).open('ab')
                    self.payload_streams[method] = payload_stream
                    stream = self._path(method, VERSION).open('ab')
                    self.streams[method] = stream
                    stream.write(b'\n'+json.dumps({'metadata': self.context}).encode()+b'\n')
                payload_stream = self.payload_streams[method]
                offset = payload_stream.tell()
                payload_stream.write(compressed)
                metadata['payload'] = dict(offset=offset, size=len(compressed), raw_size=len(raw), sha256=payload_sha)
                envelope = dict(context=self.context_key, entry=metadata, sha256=digest(metadata))
                stream = self.streams[method]
                offset = stream.tell()
                stream.write(json.dumps(envelope, separators=(',', ':')).encode()+b'\n')
                records[entry['job']] = metadata
                self.references[method, entry['job']] = dict(method=method, job=entry['job'], version=VERSION,
                                                              offset=offset, sha256=envelope['sha256'])
            except (OSError, ValueError, TypeError):
                pass  # Unpublished/orphaned auxiliary bytes are a cold miss.

    def flush(self):
        with self.lock:
            for stream in (*self.payload_streams.values(), *self.streams.values()):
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
    def _audit_key(reference):
        return (reference['method'], reference.get('version', 1), reference['offset'], reference['sha256'])

    def _read_reference(self, reference):
        method, version = reference['method'], reference.get('version', 1)
        if version not in (1, VERSION):
            raise ValueError('Unsupported outstanding audit version')
        key = method, version
        stream = self.audit_readers.get(key)
        if stream is None:
            stream = self._path(method, version).open('rb')
            self.audit_readers[key] = stream
        stream.seek(reference['offset'])
        envelope = json.loads(stream.readline())
        metadata = envelope['entry']
        checksum = reference['sha256']
        if envelope['sha256'] != checksum or digest(metadata) != checksum:
            raise ValueError('Outstanding audit record changed')
        if 'job' in reference and reference['job'] != metadata['job']:
            raise ValueError('Outstanding audit job changed')
        return metadata if version == 1 else self._read_answer(method, version, metadata)

    def _schedule(self, reference, verification):
        self.scheduled.add(self._audit_key(reference))

        def audit():
            entry = None
            try:
                entry = self._read_reference(reference)
                if not verification(reference['method'], entry):
                    raise ValueError('Current full validation disagrees with indexed answer')
            except Exception as exc:
                report = dict(method=reference['method'], job=reference.get('job'),
                              reference=reference, reason=str(exc))
                if isinstance(entry, dict):
                    report.update(job=entry.get('job', reference.get('job')),
                                  identity=entry.get('identity'), answer=entry.get('answer'))
                    key = entry.get('key')
                    if isinstance(key, (list, tuple)) and len(key) == 2:
                        report.update(configuration=key[0], vector=key[1])
                self.fail(report)

        # Queue only a compact immutable reference, not encoded/decoded
        # fractions or a closure capturing the large answer.
        self.pending.append(self.pool.submit(audit))

    def verify_later(self, reference, verification):
        method, job = reference['method'], reference['job']
        with self.lock:
            if self.disabled or not self.cache_available:
                return False
            if self.references.get((method, job)) != reference:
                return False
            key = self._audit_key(reference)
            if key in self.scheduled:
                return True
            try:
                if method in self.streams:
                    # Payload first, then its metadata, then the obligation.
                    self.payload_streams[method].flush()
                    self.streams[method].flush()
                if self.pending_stream is None:
                    self.directory.mkdir(parents=True, exist_ok=True)
                    self.pending_stream = self.pending_path.open('ab')
                    self.pending_stream.write(b'\n')
                self.pending_stream.write(json.dumps(reference).encode()+b'\n')
                self.pending_stream.flush()
            except (OSError, KeyError, ValueError):
                return False  # No untracked indexed answer may be yielded.
            self._schedule(reference, verification)
            return True

    def recover_pending(self, verification):
        """Resume deferred checks, including v1 references, without loading answers."""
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
                        stream.truncate(offset)
                        break
                    if not line.strip():
                        continue
                    reference = json.loads(line)
                    key = self._audit_key(reference)
                    with self.lock:
                        if key not in self.scheduled:
                            self._schedule(reference, verification)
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
            for streams in (self.payload_streams, self.streams, self.payload_readers, self.audit_readers):
                for stream in streams.values():
                    try:
                        stream.close()
                    except OSError:
                        pass
                streams.clear()
