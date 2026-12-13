"""Controller-only artificial observations. No worker or scientific workload."""
import math
from pathlib import Path
import sys
import threading
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from trottertracks import rpe_optimizer_concurrent as C
from trottertracks import rpe_q3_coordinator as Q
from trottertracks import rpe_q3_resources as R
from trottertracks import rpe_q3_store as S


def test_native_digest_bound_to_received_bytes_and_fresh_transaction(tmp_path, monkeypatch):
    ex = object.__new__(C.DistributedExecutor)
    ex.native_readiness_lock = threading.Lock()
    ex.native_readiness = {}
    ex.distributed = {}
    store = S.JobStore(tmp_path/'QUEUE.sqlite3')
    req = dict(route={'kind':'artificial'})
    sha = Q.digest(req)
    raw = dict(request_sha256=sha, nested={'value':1}, sha256='untrusted')
    expected = Q.digest(raw)
    decision = dict(request_sha256=sha, eligible_host_ids=['local'], host_fingerprints={'local':expected})
    assert store.reserve('PR_DF','job',req,1,True,eligibility=decision)
    row = store.row('job')
    now = [100.]
    monkeypatch.setattr(C.time, 'monotonic', lambda: now[0])

    def publish(at, facts):
        return ex._record_native_readiness({'job':dict(checked_at=at, request_sha256=sha, facts=facts)})

    with patch.object(Q, 'digest', wraps=Q.digest) as digest:
        assert publish(98., raw)
        first = ex._native_worker_facts()
        raw['nested']['value'] = True  # Equal as Python objects, distinct JSON bytes.
        assert not publish(98., raw)
        assert first['job']['nested']['value'] is not True
        for _ in range(4):
            assert C._observed_eligible(store, row, 'local', ex._native_worker_facts())
        assert not C._observed_eligible(store, row, 'other', first)
        assert not C._observed_eligible(store, row, 'local', {'job':raw})
        assert digest.call_count == 1
        assert publish(99., raw) and digest.call_count == 2
        assert not C._observed_eligible(store, row, 'local', ex._native_worker_facts())
        assert not publish(97., first['job'])
        assert publish(100., None) and not ex._native_worker_facts()
        now[0] = 101.
        assert publish(101., first['job'])
        now[0] += C.NATIVE_READINESS_SECONDS + 1
        assert not ex._native_worker_facts()

    # Even a damaged advisory digest cannot authorize a stale observation.
    stale = C._NativeFacts(raw)
    stale.sha256 = expected
    assert not store.claim('local', 1, host_fingerprints={'job':stale})
    with patch.object(S, 'digest', wraps=S.digest) as checked:
        assert store.claim('local', 1, host_fingerprints=first)
        assert any(call.args[0] is first['job'] for call in checked.call_args_list)


def test_prefetch_reuses_requirements_but_checks_new_profiles_and_reissues():
    ex = object.__new__(C.DistributedExecutor)
    ex.distributed = {'local_worker':{'prefetch_before_poll':True}}
    ex.preparation_probe_offsets = {}
    ex._native_readiness_enabled = lambda host: True
    ex._preparation_probe_targets = lambda: {'local'}
    ex._host_supports_stage = lambda *_: True
    ex.store = SimpleNamespace(preparation_states=lambda jobs: {})
    ex._pending_preparation_assignment = lambda record, host: {'job_id':'j'}
    manifest = dict(commit='fixed', files={'runner':'a'})
    ex._configured_preparation_profile = lambda host: dict(host_id=host, preparation_profiles=[
        dict(stage='compile',provider='HCHAIN_SCOPED',
             profile=dict(host_id=host,preparation_adapter_manifest=manifest))])
    def pending(want):
        spec = dict(stage='compile',provider='HCHAIN_SCOPED',source={'commit':'s'},
                    required_adapter_files={'runner':want})
        return dict(request={'preparation':spec}, decision={'request_sha256':want},
                    failures={'local':'Selected preparation adapter does not provide the requested common capability'})
    ex.preparation_pending = {'j':pending('b')}
    def scan():
        ex._preparation_empty_scans = {}
        return ex._pending_preparation_challenges('local', 1)
    assert not scan()
    key = ex._probe_requirement_keys['j']
    assert not scan() and ex._probe_requirement_keys['j'] is key
    manifest['files']['runner'] = 'b'
    assert scan() == [{'job_id':'j'}]
    ex.preparation_pending['j'] = pending('c')
    assert not scan() and ex._probe_requirement_keys['j'] is not key


def test_price_durations_match_full_fit_and_invalidate_only_changed_groups():
    target = dict(family='HCHAIN_PRICE_LOAD_V1',shape=['shape'],provider='HCHAIN_SCOPED',
                  stage='compile',source='fixed',parallel_axes=False,
                  total_units=12,peak_units=8,path_units=6,axis_jobs=4)
    samples = [dict(attempt_id=str(i), workload=dict(target, total_units=2**i), cpu_count=i+1,
                    peak_rss_bytes=200, elapsed_seconds=i+1.25, completed=i!=3, host='local')
               for i in range(8)]
    other = dict(target, stage='audit')
    samples.append(dict(samples[0], attempt_id='a', workload=other))
    index = R.PreparationForecastIndex(samples)
    group = R._forecast_group(other)
    assert index.price_seconds(other, 1, 'local') == 1.25
    replacements = [dict(samples[0], completed=False), dict(samples[2], elapsed_seconds=200.)]
    updated = index.with_updates(replacements)
    assert updated.duration_caches[group] is index.duration_caches[group]
    for i, sample in enumerate(replacements):
        samples[2*i] = sample
    for units in (1, 6, 12, 96, 800):
        work = dict(target, total_units=units)
        for host in ('local','other'):
            for cpu in (None,1,4):
                reference = R._preparation_forecast(work, samples, host=host, cpu_count=cpu)
                seconds = updated.price_seconds(work, cpu, host)
                assert (math.ceil(seconds) if seconds else None) == reference.get('seconds')
                assert updated.forecast_workload(work, cpu_count=cpu, host=host) == reference
