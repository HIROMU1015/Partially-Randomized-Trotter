"""Bounded loopback RPC using only normal requests and synthetic controller work."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from http.client import BadStatusLine, HTTPConnection
from io import BytesIO
import json
from pathlib import Path
import socket
import threading
import time
from types import SimpleNamespace
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from scripts.run_rpe_q3_relay import Relay
from trottertracks import rpe_q3_coordinator as rpc
from trottertracks.rpe_optimizer_concurrent import DistributedExecutor
from trottertracks.rpe_q3_timing import RPCBackoffActive, RPCRetryBackoff
from trottertracks.rpe_q3_worker import Worker


@contextmanager
def service(executor, **limits):
    server, thread = rpc.serve(executor, '127.0.0.1', 0, **limits)
    try:
        yield server, 'http://127.0.0.1:'+str(server.server_address[1])
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def post(url, endpoint, payload=None, *, timeout=2, advertised=None):
    data = json.dumps(payload or {}).encode()
    headers = {'Content-Type':'application/json'}
    if advertised is not None:
        headers[rpc.RPC_TIMEOUT_HEADER] = str(round(advertised*1000))
    try:
        with urlopen(Request(url+endpoint,data,headers),timeout=timeout) as response:
            return response.status, json.load(response)
    except HTTPError as error:
        with error:
            return error.code, json.load(error)


def wait_for(predicate):
    until = time.monotonic()+2
    while time.monotonic() < until:
        if predicate():
            return True
        time.sleep(.01)
    return False


def test_large_poll_survives_slow_reader_within_advertised_deadline():
    data = {'feedback': 'x'*5_600_000}
    with service(SimpleNamespace(rpc=lambda path, value: data)) as (server, _):
        conn = HTTPConnection(*server.server_address, timeout=6)
        try:
            conn.connect()
            conn.sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 128*1024)
            conn.request('POST', '/v1/poll', b'{}', {rpc.RPC_TIMEOUT_HEADER: '5000'})
            with conn.getresponse() as response:
                time.sleep(.45)
                assert json.load(response) == data
        finally:
            conn.close()


def test_protocol_error_backoff_is_poll_only():
    backoff = RPCRetryBackoff()
    with pytest.raises(OSError), backoff.request('/v1/poll'):
        raise BadStatusLine('bad')
    assert backoff.waiting('/v1/poll')
    with pytest.raises(BadStatusLine), backoff.request('/v1/complete'):
        raise BadStatusLine('bad')
    assert not backoff.waiting('/v1/complete')


def test_completion_admission_leaves_a_separate_status_lane():
    active = threading.Barrier(3)
    released = threading.Event()
    completed = []
    def operation(path, value):
        if path == '/v1/complete':
            active.wait(timeout=2)
            assert released.wait(2)
            completed.append(value['job_id'])
        return {'ok':True}

    with service(SimpleNamespace(rpc=operation),
                 lane_limits=dict(completion=2,status=1,state=1,dispatch=1)) as (server,url):
        fd_path = Path('/proc/self/fd')
        baseline_fds = len(list(fd_path.iterdir())) if fd_path.is_dir() else None
        with ThreadPoolExecutor(max_workers=6) as workers:
            waiting = [workers.submit(post,url,'/v1/complete',{'job_id':job}) for job in ('one','two')]
            try:
                active.wait(timeout=2)
                names = {thread.ident for thread in threading.enumerate() if 'process_request_thread' in thread.name}
                assert len(server.inflight) == 2
                for request in range(30):
                    assert post(url,'/v1/complete',{'job_id':f'busy-{request}'})[0] == 503
                assert {thread.ident for thread in threading.enumerate()
                        if 'process_request_thread' in thread.name} == names
                if baseline_fds is not None:
                    assert len(list(fd_path.iterdir())) <= baseline_fds + 5
                assert post(url,'/v1/attempt') == (200,{'ok':True})
            finally:
                released.set()
            assert [task.result()[0] for task in waiting] == [200,200]
        assert sorted(completed) == ['one','two']
        assert wait_for(lambda: not server.inflight and not server.ingress.get_map())
        if baseline_fds is not None:
            assert len(list(fd_path.iterdir())) <= baseline_fds


@pytest.mark.parametrize('client_disconnect', [True,False], ids=['lost-client','advertised-deadline'])
def test_rpc_lock_wait_is_retired_before_the_controller_unlocks(client_disconnect):
    executor = object.__new__(DistributedExecutor)
    executor.state = SimpleNamespace(cv=threading.Condition())
    entered = threading.Event()
    executed = []
    def operation(path, value):
        if path == '/v1/complete':
            entered.set()
            with executor._rpc_queue_lock(path,'local'):
                executed.append(value['job_id'])
        return {'ok':True}

    with service(SimpleNamespace(rpc=operation),
                 lane_limits=dict(completion=1,status=1,state=1,dispatch=1),
                 request_seconds={'/v1/complete':1.5}) as (server,url):
        with executor.state.cv, ThreadPoolExecutor(max_workers=1) as worker:
            future = worker.submit(post,url,'/v1/complete',{'job_id':'same-owned-job'},
                                   timeout=.20 if client_disconnect else 2,
                                   advertised=None if client_disconnect else .15)
            assert entered.wait(1)
            if client_disconnect:
                with pytest.raises(TimeoutError):
                    future.result(timeout=1)
            else:
                code, body = future.result(timeout=1)
                assert code == 503 and body['error'] == 'RPC_RETRY'
            assert wait_for(lambda: not server.inflight)
            assert executed == []
            assert post(url,'/v1/attempt') == (200,{'ok':True})
        assert post(url,'/v1/complete',{'job_id':'same-owned-job'}) == (200,{'ok':True})
        assert executed == ['same-owned-job']


def test_expired_sqlite_writer_does_not_reserve_work(tmp_path):
    import sqlite3

    from trottertracks.rpe_q3_store import JobStore

    store = JobStore(tmp_path/'fixture.sqlite3')
    job = 'normal-fixed-request'
    def operation(path, value):
        assert path == '/v1/complete'
        return {'reserved':store.reserve('ARTIFICIAL',job,{'artificial':True},1,True)}

    with service(SimpleNamespace(rpc=operation)) as (server,url):
        with sqlite3.connect(store.path) as locked:
            locked.execute('BEGIN IMMEDIATE')
            code, body = post(url,'/v1/complete',advertised=.18)
            assert code == 503 and body['error']=='RPC_RETRY'
            assert wait_for(lambda: not server.inflight)
            assert store.row(job) is None
        assert post(url,'/v1/complete') == (200,{'reserved':True})
        assert post(url,'/v1/complete') == (200,{'reserved':True})
        assert sum(row['event']=='RESERVE' for row in store.events()) == 1


@pytest.mark.parametrize('client, endpoint', [('worker', '/v1/state'), ('relay', '/v1/poll')])
def test_clients_back_off_after_503_and_leave_other_endpoints_open(tmp_path, client, endpoint):
    now = [0.]
    attempts = []
    overloaded = True

    def operation(path, value):
        if path == endpoint:
            attempts.append(now[0])
            if overloaded:
                raise rpc.RPCDeferred('overloaded')
        return {'ok': True}

    with service(SimpleNamespace(rpc=operation)) as (server, url):
        if client == 'worker':
            worker = object.__new__(Worker)
            worker.controller, worker.host_id, worker.profile = url, 'local', {}
            worker._http_slots = threading.BoundedSemaphore(1)
            worker._rpc_backoff = RPCRetryBackoff(clock=lambda: now[0])
            send = worker._http
        else:
            config = tmp_path/'relay.json'
            config.write_text(json.dumps(dict(controller={'local_port': server.server_address[1]},
                                              state_directory=str(tmp_path), workers=[])))
            relay = Relay(config)
            relay.rpc_backoff = RPCRetryBackoff(clock=lambda: now[0])
            send = relay.post

        for delay in (1, 2, 4, 8, 16, 30, 30):
            with pytest.raises(HTTPError, match='503') as rejected:
                send(endpoint, {})
            assert rejected.value.closed
            request_count = len(attempts)
            for _ in range(29):  # A suppressed wave creates no new connection.
                with pytest.raises(RPCBackoffActive):
                    send(endpoint, {})
            assert send('/v1/attempt', {}) == {'ok': True}
            now[0] += delay
            now[0] -= .125
            with pytest.raises(RPCBackoffActive):
                send(endpoint, {})
            assert len(attempts) == request_count
            now[0] += .125
        assert attempts == [0, 1, 3, 7, 15, 31, 61]
        overloaded = False
        assert send(endpoint, {}) == {'ok': True}
        overloaded = True
        with pytest.raises(HTTPError, match='503'):
            send(endpoint, {})
        now[0] += 1
        overloaded = False
        assert send(endpoint, {}) == {'ok': True}


def test_one_concurrent_503_wave_and_retry_after_set_the_next_delay():
    now = [0.]
    endpoint = '/v1/complete'
    backoff = RPCRetryBackoff(clock=lambda: now[0])

    def reject(hint):
        raise HTTPError('http://localhost'+endpoint, 503, 'Unavailable',
                        {'Retry-After': hint}, BytesIO())

    with backoff.request(endpoint):  # An earlier request succeeds after the refusals.
        with pytest.raises(HTTPError), backoff.request(endpoint):
            with pytest.raises(HTTPError), backoff.request(endpoint):
                reject('3')
            reject('3')
    now[0] = 2.875
    assert backoff.waiting(endpoint)
    now[0] = 3
    assert not backoff.waiting(endpoint)
    with pytest.raises(HTTPError), backoff.request(endpoint):
        reject('invalid')
    assert backoff.waiting(endpoint)
    now[0] = 9
    assert not backoff.waiting(endpoint)
