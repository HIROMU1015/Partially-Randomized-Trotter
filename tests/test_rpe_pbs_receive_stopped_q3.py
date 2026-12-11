from contextlib import ExitStack
from pathlib import Path
import json
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT / 'src')]
from rpe_pbs_receive_stopped_q3 import Deliveries
from trottertracks.rpe_method_optimizer import FAIL
from trottertracks.rpe_q3_store import JobStore
from trottertracks.rpe_q3_worker import local_result_manifest


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


@pytest.fixture
def handoff(tmp_path):
    part = tmp_path / 'part'
    request = dict(artificial=True, request_id='job', method='TEST', configuration_id='cid',
                   expected={}, N_X=[1], N_Y=[2], route={'kind': 'artificial'})
    store = JobStore(part / 'distributed/QUEUE.sqlite3')
    assert store.reserve('TEST', 'job', request, 1, True)
    row = store.claim('local', 1)[0]
    attempt = row['attempt_id']
    store.update('local', 'job', attempt, 'RUNNING', {})
    spec = dict(invocation='999999999-123', owners=[['job', attempt, row['request_sha256']]])
    (part / 'OWNER.lock').touch()
    (part / 'FAST_DRIVER.lock').touch()
    save(part / 'STOP_REQUESTED.json', dict(reason='PBS_BLOCK_HANDOFF', release_update={'source': 'new'}))
    save(part / 'CONTROLLER_STATUS.json', dict(controller=dict(invocation=spec['invocation'])))
    save(part / 'distributed/ENDPOINT.json', dict(pid=999999999, url='http://127.0.0.1:10432'))
    save(part / 'distributed/LOCAL_WORKER.json', dict(host_id='local', work_dir=str(part/'worker'),
                                                     local_result_manifest=True))
    save(part / 'PROBLEM.json', dict(accuracy={}, target=dict(energy_ha=0), rpe={}))
    job = part / 'jobs/TEST/job'
    save(job / 'REQUEST.json', request)
    source = part / 'worker/job' / attempt
    keys = ('job_id', 'attempt_id', 'request_sha256', 'host_id')
    owner = {k: row[k] for k in keys}
    save(source / 'ASSIGNMENT.json', dict(owner, request=request))
    save(source / 'WORKER_STATE.json', dict(state='COMPLETED_PENDING_TRANSFER'))
    save(source / 'PROCESS_RETURN.json', dict(returncode=0, signal=None))
    save(source / 'OUTCOME.json', dict(status=FAIL, request_id='job', route='artificial', identity=dict(
        configuration_id='cid', allocation=[dict(m=0, N_X=1, N_Y=2)], contract_matches=True)))
    return part, spec, store, job, source, owner


def test_recovery_only_accepts_named_completion_and_confirms_exact_replay(handoff):
    part, spec, store, job, source, owner = handoff
    with ExitStack() as locks:
        lane = Deliveries(part, ROOT, spec, locks)
        assert store.row('job')['state'] == 'RUNNING'
        lane.store = store
        payload = dict(owner, local_files=local_result_manifest(source))
        for path, request in [('/v1/poll', payload), ('/v1/complete', dict(payload, attempt_id='other')),
                              ('/v1/complete', dict(payload, job_id='other'))]:
            with pytest.raises(ValueError):
                lane.rpc(path, request)
        assert lane.rpc('/v1/complete', payload) == dict(ok=True, duplicate=False)
        assert lane.rpc('/v1/complete', payload) == dict(ok=True, duplicate=True)
        assert (job/'OUTCOME.json').read_bytes() == (source/'OUTCOME.json').read_bytes()
        assert store.row('job')['adopted_epoch'] is None
        assert [e['event'] for e in store.events()].count('ACCEPT') == 1


def test_conflicting_publication_preserves_original_and_owner(handoff):
    part, spec, store, job, source, owner = handoff
    save(job/'OUTCOME.json', {'prior': True})
    with ExitStack() as locks:
        lane = Deliveries(part, ROOT, spec, locks)
        lane.store = store
        with pytest.raises(ValueError, match='Existing published file'):
            lane.rpc('/v1/complete', dict(owner, local_files=local_result_manifest(source)))
    assert store.row('job')['state'] == 'RUNNING'
    assert json.loads((job/'OUTCOME.json').read_bytes()) == {'prior': True}
