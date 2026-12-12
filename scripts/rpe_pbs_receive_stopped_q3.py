"""Finish exact local Q3 deliveries left behind by a stopped PBS controller."""
import argparse
from contextlib import ExitStack, closing
import fcntl
import json
from pathlib import Path
import runpy
import socket
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
from urllib.parse import urlsplit

# Load only the path resolver here, before the receipt validator selects the
# stopped controller's fixed checkout and imports its trottertracks package.
ledger_path = runpy.run_path(str(Path(__file__).resolve().parents[1]/'src/trottertracks/rpe_pbs_ledger.py'))['ledger_path']


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def directory(parent, name):
    path = parent / name
    require(Path(name).name == name and name not in ('', '.', '..') and path.resolve() == path,
            'Unexpected recovery path')
    return path


class Deliveries:
    def __init__(self, part, root, spec, stack):
        from trottertracks import rpe_method_optimizer as optimizer
        from trottertracks import rpe_q3_coordinator as coordinator

        self.part = part
        self.pending = {}
        self.validators = {}
        self.delivered = set()
        self.error = None
        self.lock = threading.Lock()
        self.store = None
        for name in ('OWNER.lock', 'FAST_DRIVER.lock'):
            lock = stack.enter_context((part / name).open('rb'))
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        control = read(part / 'CONTROLLER_STATUS.json')['controller']
        marker = read(part / 'STOP_REQUESTED.json')
        require(marker.get('reason') == 'PBS_BLOCK_HANDOFF' and marker.get('release_update') and
                control['invocation'] == spec['invocation'], 'Part is outside the stopped handoff')
        endpoint = read(part / 'distributed/ENDPOINT.json')
        pid = int(spec['invocation'].split('-')[0])
        address = urlsplit(endpoint['url'])
        require(endpoint['pid'] == pid and not Path('/proc', str(pid)).exists() and
                address.scheme == 'http' and address.hostname == '127.0.0.1' and address.port,
                'Original controller still exists or its endpoint differs')
        self.port = address.port
        profile = read(part / 'distributed/LOCAL_WORKER.json')
        self.spool = part / 'worker'
        require(Path(profile['work_dir']) == self.spool and profile.get('local_result_manifest') is True
                and profile['host_id'] == 'local', 'Local result transport differs')
        # A receipt validator needs only the fixed problem and the named request.
        # A selector's historical ROUND_RESULT can be several GiB and is irrelevant to ingest.
        scratch = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix='rpe-receipt-check-')))
        validator = optimizer.Executor(root, scratch, {}, {}, read(part / 'PROBLEM.json'), launch_disabled=True)
        self.database = ledger_path(part, write=False)
        with closing(sqlite3.connect(self.database.as_uri() + '?mode=ro', uri=True)) as db:
            db.row_factory = sqlite3.Row
            for job, attempt, sha in spec['owners']:
                require(job not in self.pending, 'Duplicate recovery target')
                source = directory(directory(self.spool, job), attempt)
                row = db.execute('SELECT * FROM jobs WHERE job_id=?', (job,)).fetchone()
                require(row and (row['host_id'], row['attempt_id'], row['request_sha256']) ==
                        ('local', attempt, sha) and row['state'] in ('RUNNING', 'COMPLETED_PENDING_TRANSFER', 'ACCEPTED')
                        and row['adopted_epoch'] is None, 'Q3 queue ownership differs')
                request = json.loads(row['request'])
                assignment = read(source / 'ASSIGNMENT.json')
                job_path = directory(directory(part / 'jobs', row['method']), job)
                require(not row['method'].startswith('PREPARATION:') and
                        (assignment['job_id'], assignment['attempt_id'], assignment['request_sha256']) ==
                        (job, attempt, sha) and coordinator.digest(request) == sha and
                        read(job_path / 'REQUEST.json') == assignment['request'] == request,
                        'Saved request or worker assignment differs')
                state = read(source / 'WORKER_STATE.json')['state']
                validated_source = source
                if state == 'TRANSFERRED':
                    stage = part / 'distributed/transfers' / job / attempt
                    require(row['state'] == 'ACCEPTED' and row['completion_sha256'] and
                            coordinator.verified_staged_result(stage, job_path, row['completion_sha256']),
                            'Missing or mismatched durable receipt')
                    self.delivered.add(job)
                    validated_source = job_path
                else:
                    require(state == 'COMPLETED_PENDING_TRANSFER', 'Worker still owns unfinished work')
                receipt = read(validated_source / 'PROCESS_RETURN.json')
                require(receipt.get('returncode') == 0 and receipt.get('signal') is None, 'Unclean Q3 exit')
                outcome, _ = optimizer.job_outcome(validated_source)
                cid = request['configuration_id']
                require(outcome.get('request_id') == job and outcome.get('route') == request['route']['kind']
                        and outcome['status'] in (optimizer.PASS, optimizer.FAIL, 'INCONCLUSIVE'),
                        'Q3 outcome differs from the frozen request')
                view = validator.for_method(row['method'])
                view.routes = {row['method']: [request['route']]}
                view.expected = {cid: request['expected']}
                proposal = dict(configuration_id=cid, vector=optimizer.interleave(request['N_X'], request['N_Y']))
                require(view.ingest(validated_source, proposal, calls=0)['status'] == outcome['status'],
                        'Pinned Q3 receipt validation failed')
                self.pending[job] = (attempt, sha, source, job_path, outcome['status'])
                self.validators[job] = (view, proposal)

    def rpc(self, path, value):
        from trottertracks import rpe_q3_coordinator as q
        from trottertracks.rpe_q3_worker import result_bundle_paths

        job = value.get('job_id')
        require(path == '/v1/complete' and value.get('host_id') == 'local' and job in self.pending,
                'Receiver accepts only the listed Q3 completions')
        attempt, sha, source, job_path, status = self.pending[job]
        require(value.get('attempt_id') == attempt and value.get('request_sha256') == sha and
                isinstance(value.get('local_files'), dict) and 'files' not in value, 'Completion owner differs')
        with self.lock:
            require(self.error is None, 'Recovery held after receipt validation failure')
            try:
                files = result_bundle_paths(source)
                identities = {}
                digest = q.local_result_digest(files, value['local_files'], identities=identities)
                stage = self.part / 'distributed/transfers' / job / attempt
                row = self.store.row(job)
                require((row['attempt_id'], row['host_id'], row['request_sha256']) == (attempt, 'local', sha)
                        and row['adopted_epoch'] is None, 'Owner changed during handoff')
                require(row['state'] in ('RUNNING', 'COMPLETED_PENDING_TRANSFER', 'ACCEPTED'), 'Owner state changed')
                if row['state'] == 'ACCEPTED':
                    require(row['completion_sha256'] == digest and q.verified_staged_result(stage, job_path, digest),
                            'Existing accepted transfer differs')
                    duplicate = True
                else:
                    stage.mkdir(parents=True, exist_ok=True)
                    q.install_local_result(stage, files, value['local_files'], identities=identities)
                    view, proposal = self.validators[job]
                    from trottertracks import rpe_method_optimizer as optimizer
                    saved, _ = optimizer.job_outcome(stage)
                    receipt = read(stage / 'PROCESS_RETURN.json')
                    require(saved.get('request_id') == job and saved.get('route') == row['request']['route']['kind']
                            and receipt.get('returncode') == 0 and receipt.get('signal') is None
                            and view.ingest(stage, proposal, calls=0)['status'] == status,
                            'Staged result failed the pinned validation')
                    for name, file in files.items():
                        target = job_path / name
                        if target.exists() or target.is_symlink():
                            require(q._same_artifact(file, target), 'Existing published file differs: ' + name)
                    # Publish immutable bytes only after the normal queue transaction accepts this exact owner.
                    _, duplicate = self.store.complete_hashed('local', job, attempt, sha, digest, outcome_status=status)
                self.store.sync_ledger()
                q.publish_staged_files(stage, job_path)
                self.delivered.add(job)
                return dict(ok=True, duplicate=duplicate)
            except TimeoutError:
                raise  # Transfer remains retryable with the same owner.
            except Exception as error:
                self.error = str(error)
                raise


def run(run_dir, root, spec, execute, timeout):
    require(run_dir.is_absolute() and run_dir.resolve() == run_dir and run_dir.name == spec['run'] and
            socket.gethostname().lower() == spec['node'].lower(), 'Wrong RUN or compute node')
    allocation = directory(run_dir / 'allocations', spec['session'])
    state = read(allocation / 'STATE.json')
    require(state['job_id'] == spec['job_id'] and state['state'] == 'EXITED' and
            state.get('exit_reason') == 'CONTROLLER_STOP_DRAIN' and
            read(allocation / 'CONTROL.json').get('stop') is True and not (allocation / 'SESSION_END.json').exists(),
            'Not a pending release drain of the specified reservation')
    sha = subprocess.check_output(['git', '-C', str(root), 'rev-parse', 'HEAD'], text=True).strip()
    require(state['source_sha'] == sha, 'Receipt validator must use the stopped controller checkout')
    sys.path[:0] = [str(root / 'src'), str(root / 'scripts')]
    from trottertracks.rpe_q3_coordinator import serve
    from trottertracks.rpe_q3_store import JobStore

    with ExitStack() as stack:
        parts = {name: Deliveries(directory(run_dir / 'independent-search/parts', name), root, item, stack)
                 for name, item in spec['parts'].items()}
        require(parts and all(lane.pending for lane in parts.values()), 'Empty target list')
        if execute:
            for lane in parts.values():
                lane.store = JobStore(lane.part/'distributed/QUEUE.sqlite3')
                server, thread = serve(lane, '127.0.0.1', lane.port)
                stack.callback(thread.join)
                stack.callback(server.server_close)
                stack.callback(server.shutdown)
            until = time.monotonic() + timeout
            while True:
                for lane in parts.values():
                    require(lane.error is None, lane.error)
                if all(len(lane.delivered) == len(lane.pending) and
                       all(read(v[2] / 'WORKER_STATE.json')['state'] == 'TRANSFERRED' for v in lane.pending.values())
                       for lane in parts.values()):
                    break
                require(time.monotonic() < until, 'Still waiting for worker acknowledgements')
                time.sleep(1)
        return {name: dict(verified=len(lane.pending), delivered=len(lane.delivered)) for name, lane in parts.items()}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--stopped-checkout', type=Path, required=True)
    parser.add_argument('--targets', type=Path, required=True)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--wait-seconds', default=300, type=float)
    args = parser.parse_args()
    print(json.dumps(run(args.run, args.stopped_checkout.resolve(), read(args.targets), args.execute, args.wait_seconds)))
