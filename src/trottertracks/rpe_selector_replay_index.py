"""Disposable same-RUN Q3 selector replay records.

Only already adopted ledger rows can use an entry. The ordinary validation
remains authoritative: newly used disk entries are checked asynchronously,
and durable unchanged checks are reused. No queue or scientific evidence is
written here.
"""
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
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
# Bump when ingest, evaluation or replay interpretation changes.
ANSWER_VERSION = 1
STALE_IDENTITY = object()
AUDIT_RETRY_DELAYS = (0.1, 0.5)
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
        self.restart_hold_path = (part.parent.parent/'Q3_SELECTOR_INDEX_RESTART_HOLD.json'
                                  if independent else None)
        self.cache_available = validator is not None
        self.context = dict(version=VERSION, run=str(run), part=str(part),
                            plan_sha256=plan_sha256, validator=validator)
        self.context_key = digest(self.context)
        self.directory = part/'distributed'/'Q3_SELECTOR_INDEX'
        self.disabled_path = run/'Q3_SELECTOR_INDEX_FAILED.json'
        self.unavailable_path = run/'Q3_SELECTOR_INDEX_DISABLED.json'
        self.disabled = self.disabled_path.exists() or self.unavailable_path.exists()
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
        self.verified_path = self.directory/f'VERIFIED.{self.context_key}.jsonl'
        self.verified = {}
        self.verified_stream = None
        self.unverified = 0
        self.pending = []
        self.scheduled = set()
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='rpe-replay-audit',
                                       initializer=self._lower_priority)
        self.on_failure = on_failure
        self.checkpoint = None
        if not self.disabled and self.cache_available:
            self._load_verified()

    @staticmethod
    def _lower_priority():
        try:
            os.setpriority(os.PRIO_PROCESS, threading.get_native_id(), 10)
        except (AttributeError, OSError):
            pass

    def _path(self, method, version=None, context=True):
        if not isinstance(method, str) or not method.replace('_', '').isalnum():
            raise ValueError('Invalid selector method')
        version = VERSION if version is None else version
        context = self.context_key if context is True else context
        if context is not None and (not isinstance(context, str) or len(context) != 64
                                    or any(c not in '0123456789abcdef' for c in context)):
            raise ValueError('Invalid selector context')
        # Keep legacy v1/v2 files for outstanding obligations. A new context
        # never scans or appends to unrelated, potentially multi-GB files.
        name = method+'.jsonl' if version == 1 else f'{method}.v{version}.jsonl'
        if context is not None:
            name = f'{method}.v{version}.{context}.jsonl'
        return self.directory/name

    def _payload_path(self, method, version=None, context=True):
        return self._path(method, version, context).with_suffix('.answers.zlib')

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
                                                          offset=offset, sha256=envelope['sha256'], context=self.context_key)
                        except (ValueError, KeyError, TypeError, AttributeError):
                            continue
            except OSError:
                pass
            with self.lock:
                self.entries[method] = records
                self.references.update(references)
            return records

    def _read_answer(self, method, version, metadata, context=True):
        payload = metadata['payload']
        offset, size = payload['offset'], payload['size']
        if type(offset) is not int or type(size) is not int or offset < 0 or size <= 0:
            raise ValueError('Invalid selector payload locator')
        context = self.context_key if context is True else context
        key = method, version, context
        with self.lock:
            if version == VERSION and context == self.context_key and method in self.payload_streams:
                writer = self.payload_streams[method]
                writer.flush()
                self.payload_sizes[key] = writer.tell()
            reader = self.payload_readers.get(key)
            if reader is None:
                reader = self._payload_path(method, version, context).open('rb')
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
        checkpoint_reference = None
        if self.checkpoint is not None and method not in self.entries:
            checkpoint_reference = self.checkpoint.reference(
                method, job, identity, replay_context=self.context_key, replay_version=VERSION)
        if checkpoint_reference is not None:
            try:
                record = self._read_reference_metadata(checkpoint_reference)
                if record['identity'] == list(identity):
                    answer = self._read_answer(method, VERSION, record)
                    with self.lock:
                        if self.disabled:
                            return None
                        if method not in self.entries:
                            self.references[method, job] = checkpoint_reference
                            return answer, checkpoint_reference
            except (OSError, ValueError, KeyError, TypeError, ArithmeticError, zlib.error):
                pass  # Torn/missing pointers go through the ordinary index lookup.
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
        if self.checkpoint is not None:
            self.checkpoint.remember(reference, identity)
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
                                                              offset=offset, sha256=envelope['sha256'], context=self.context_key)
                if self.checkpoint is not None:
                    self.checkpoint.remember(self.references[method, entry['job']], entry['identity'])
            except (OSError, ValueError, TypeError):
                pass  # Unpublished/orphaned auxiliary bytes are a cold miss.

    def flush(self):
        with self.lock:
            for stream in (*self.payload_streams.values(), *self.streams.values()):
                try:
                    stream.flush()
                except OSError:
                    pass
        if self.checkpoint is not None:
            self.checkpoint.flush()

    def check_external_failure(self):
        if self.error is not None:
            return
        # Honor already-published legacy RUN STOPs. New mismatches stop the
        # affected part and fence automatic starts, not running siblings.
        if self.shared_stop_path is not None:
            try:
                marker = json.loads(self.shared_stop_path.read_text())
                if marker.get('reason') == 'Q3_SELECTOR_REPLAY_INDEX_MISMATCH':
                    self.fail(dict(reason='Same RUN has an unresolved legacy index STOP'),
                              publish=not self.disabled_path.exists(), fence=False)
                    return
            except (OSError, ValueError, AttributeError):
                pass
        if self.disabled_path.exists() or self.unavailable_path.exists():
            self.disabled = True

    def disable(self, report):
        """A failed optional check disables caching, never the RUN."""
        with self.lock:
            self.disabled = True
            self.unverified += 1
        try:
            record = dict(context=self.context, kind='UNVERIFIED', **report)
            with self.lock:
                self.directory.mkdir(parents=True, exist_ok=True)
                with (self.directory/'VERIFY_UNAVAILABLE.jsonl').open('ab') as stream:
                    stream.write(json.dumps(record, separators=(',', ':')).encode()+b'\n')
        except OSError:
            pass
        try:
            # Do not publish the legacy MISMATCH marker for a technical
            # failure; an older sibling might otherwise stop the whole RUN.
            atomic(self.unavailable_path, record, publish_once=True)
        except OSError:
            pass

    def fail(self, report, *, publish=True, fence=True):
        with self.lock:
            if self.error is not None:
                return
            self.disabled = True
            self.error = RuntimeError('Q3 selector replay index mismatch; review required')
        if fence and self.restart_hold_path is not None:
            try:
                atomic(self.restart_hold_path, dict(reason='Q3_SELECTOR_REPLAY_INDEX_MISMATCH',
                       requested_epoch=time.time(), index_context=self.context, index_failure=report),
                       publish_once=True)
            except OSError:
                pass
        if publish:
            try:
                # Preserve a peer's first confirmed discrepancy as well.
                data = dict(context=self.context, kind='MISMATCH', **report)
                path = self.disabled_path
                if path.exists():
                    path = self.directory/'MISMATCH.json'
                atomic(path, data, publish_once=True)
            except OSError:
                pass
        self.on_failure(report, self.error)

    @staticmethod
    def _audit_key(reference):
        return (reference['method'], reference.get('version', 1), reference.get('context'),
                reference['offset'], reference['sha256'])

    def _load_verified(self):
        try:
            with self.verified_path.open('rb') as stream:
                for line in stream:
                    try:
                        row = json.loads(line)
                        if row['context'] == self.context_key:
                            self.verified[self._audit_key(row['reference'])] = row['stamp']
                    except (ValueError, KeyError, TypeError):
                        continue
        except OSError:
            pass  # A cold audit is always safe.

    def _record_verified(self, reference, stamp):
        if reference.get('context') != self.context_key or stamp is True:
            return  # Legacy references have no context; Boolean tests no stamp.
        with self.lock:
            try:
                if self.verified_stream is None:
                    self.verified_stream = self.verified_path.open('ab')
                    self.verified_stream.write(b'\n')
                row = dict(context=self.context_key, reference=reference, stamp=stamp)
                self.verified_stream.write(json.dumps(row, separators=(',', ':')).encode()+b'\n')
                self.verified_stream.flush()
                self.verified[self._audit_key(reference)] = stamp
            except (OSError, ValueError, TypeError):
                pass  # Only the speedup is lost.

    def _read_reference_metadata(self, reference, readers=None):
        method, version = reference['method'], reference.get('version', 1)
        context = reference.get('context')
        if version not in (1, 2, VERSION):
            raise ValueError('Unsupported outstanding audit version')
        key = method, version, context
        stream = readers.get(key) if readers is not None else None
        if stream is None:
            stream = self._path(method, version, context).open('rb')
            if readers is not None:
                readers[key] = stream
        with (stream if readers is None else nullcontext(stream)):
            stream.seek(reference['offset'])
            envelope = json.loads(stream.readline())
        metadata = envelope['entry']
        checksum = reference['sha256']
        if (envelope['sha256'] != checksum or digest(metadata) != checksum
                or context is not None and envelope['context'] != context):
            raise ValueError('Outstanding audit record changed')
        if 'job' in reference and reference['job'] != metadata['job']:
            raise ValueError('Outstanding audit job changed')
        return metadata

    def _read_reference(self, reference):
        metadata = self._read_reference_metadata(reference, self.audit_readers)
        version = reference.get('version', 1)
        return metadata if version == 1 else self._read_answer(reference['method'], version, metadata,
                                                                reference.get('context'))

    def _schedule(self, reference, verification):
        self.scheduled.add(self._audit_key(reference))

        def audit():
            entry = None
            for delay in (*AUDIT_RETRY_DELAYS, None):
                try:
                    entry = self._read_reference(reference)
                    result = verification(reference['method'], entry)
                    if result is STALE_IDENTITY:
                        # Invalidate only this entry. A new ledger identity
                        # takes the ordinary replay route.
                        with self.lock:
                            key = (reference['method'], entry['job'])
                            if self.references.get(key) == reference:
                                self.references.pop(key, None)
                                self.entries.get(key[0], {}).pop(key[1], None)
                        return
                    if result is not False and result is not None:
                        self._record_verified(reference, result)
                        return
                    if result is None:
                        raise ValueError('No audit result')
                    report = dict(method=reference['method'], job=entry['job'],
                                  reference=reference, reason='Current full validation disagrees with indexed answer',
                                  identity=entry.get('identity'), answer=entry.get('answer'))
                    key = entry.get('key')
                    if isinstance(key, (list, tuple)) and len(key) == 2:
                        report.update(configuration=key[0], vector=key[1])
                    self.fail(report)
                    return
                except Exception as exc:
                    if delay is not None:
                        time.sleep(delay)
                        continue
                    self.disable(dict(method=reference['method'], job=reference.get('job'),
                                      reference=reference, reason=str(exc), attempts=len(AUDIT_RETRY_DELAYS)+1))
                    return

        # Queue only compact immutable references, not decoded fractions.
        self.pending.append(self.pool.submit(audit))

    def verify_later(self, reference, verification, *, stamp=None):
        method, job = reference['method'], reference['job']
        with self.lock:
            if self.disabled or not self.cache_available:
                return False
            if self.references.get((method, job)) != reference:
                return False
            key = self._audit_key(reference)
            if stamp is not None and self.verified.get(key) == stamp:
                return True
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

    def recover_pending(self, verification, *, stamps_for=None):
        """Resume deferred checks, including v1 references, without loading answers."""
        if self.disabled:
            if self.pending_path.exists():
                self.unverified += 1  # Retained earlier unresolved obligations.
            return
        references = []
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
                    try:
                        reference = json.loads(line)
                        self._audit_key(reference)  # Validate the compact locator.
                        references.append(reference)
                    except (ValueError, KeyError, TypeError) as exc:
                        self.disable(dict(reason='Cannot restore outstanding index audit: '+str(exc)))
            stamps = {}
            verified_refs = [ref for ref in references if self._audit_key(ref) in self.verified]
            if stamps_for is not None and verified_refs:
                try:
                    stamps = stamps_for(verified_refs)
                except Exception:
                    pass  # Busy or unreadable snapshot: retry via ordinary audits.
            for reference in references:
                key = self._audit_key(reference)
                with self.lock:
                    stamp = stamps.get((reference['method'], reference.get('job')))
                    if stamp is not None and self.verified.get(key) == stamp:
                        continue
                    if key not in self.scheduled:
                        self._schedule(reference, verification)
        except FileNotFoundError as exc:
            if Path(exc.filename) != self.pending_path:
                self.disable(dict(reason='Outstanding audit record missing'))
        except (OSError, ValueError, KeyError, TypeError) as exc:
            self.disable(dict(reason='Cannot restore outstanding index audit: '+str(exc)))

    def _clear_verified(self):
        with self.lock:
            if self.error is not None or self.disabled or any(not future.done() or future.cancelled() for future in self.pending):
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
        # Final reporting uses verify_all first. A handoff only waits for
        # the currently running audit; cancelled obligations remain durable.
        self.pool.shutdown(wait=True, cancel_futures=True)
        if self.checkpoint is not None:
            self.checkpoint.close()
        self.check_external_failure()
        self._clear_verified()
        with self.lock:
            if self.pending_stream is not None:
                try:
                    self.pending_stream.close()
                except OSError:
                    pass
                self.pending_stream = None
            if self.verified_stream is not None:
                try:
                    self.verified_stream.close()
                except OSError:
                    pass
                self.verified_stream = None
            for streams in (self.payload_streams, self.streams, self.payload_readers, self.audit_readers):
                for stream in streams.values():
                    try:
                        stream.close()
                    except OSError:
                        pass
                streams.clear()
