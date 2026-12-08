"""Advisory link-walk receipts of accepted Q3 transfers.

A receipt lets a restarted controller skip the link walk of an accepted
transfer whose directories are unchanged. Older RUNs keep one marker file per
attempt (`distributed/publication_checks/<job>/<attempt>.json`). New RUNs
(`publication_check_index`) append the same receipts to one index per RUN
part. A missing, unreadable or interrupted receipt only repeats the walk.
"""

import json
import os
from pathlib import Path
import threading

INDEX = 'publication_checks.jsonl'


class PublicationChecks:
    def __init__(self, run_dir, *, index):
        self.directory = Path(run_dir)/'distributed'
        self.index = index
        self.lock = threading.Lock()
        self.receipts = None
        self.tail_checked = False

    def marker(self, job_id, attempt_id):
        return self.directory/'publication_checks'/job_id/(attempt_id+'.json')

    def read(self, job_id, attempt_id):
        if not self.index:
            return json.loads(self.marker(job_id, attempt_id).read_bytes())
        with self.lock:
            if self.receipts is None:
                self.receipts = self._load()
            receipt = self.receipts.get((job_id, attempt_id))
        if receipt is None:
            raise FileNotFoundError(f'No publication check for {job_id}/{attempt_id}')
        return receipt

    def _load(self):
        receipts = {}
        try:
            with (self.directory/INDEX).open('rb') as stream:
                for line in stream:
                    try:
                        row = json.loads(line)
                    except ValueError:
                        continue  # an append interrupted by a crash
                    if (isinstance(row, dict) and isinstance(row.get('job_id'), str)
                            and isinstance(row.get('attempt_id'), str)):
                        receipts[row.pop('job_id'), row.pop('attempt_id')] = row
        except FileNotFoundError:
            pass
        return receipts

    def save(self, job_id, attempt_id, receipt):
        from .rpe_q3_coordinator import atomic_json

        if not self.index:
            marker = self.marker(job_id, attempt_id)
            marker.parent.mkdir(parents=True, exist_ok=True)
            atomic_json(marker, receipt)
            return
        line = (json.dumps(dict(receipt, job_id=job_id, attempt_id=attempt_id), separators=(',', ':'),
                           default=str) + '\n').encode()
        with self.lock:
            self.directory.mkdir(parents=True, exist_ok=True)
            descriptor = os.open(self.directory/INDEX, os.O_RDWR | os.O_APPEND | os.O_CREAT, 0o600)
            try:
                if not self.tail_checked:
                    # Terminate a line left incomplete by an earlier crash.
                    size = os.fstat(descriptor).st_size
                    if size and os.pread(descriptor, 1, size - 1) != b'\n':
                        line = b'\n' + line
                    self.tail_checked = True
                view = memoryview(line)
                while view:
                    view = view[os.write(descriptor, view):]
            finally:
                os.close(descriptor)
            if self.receipts is not None:
                self.receipts[job_id, attempt_id] = json.loads(json.dumps(receipt, default=str))
