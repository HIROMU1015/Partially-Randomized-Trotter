"""Synthetic normal demand, ownership and acceptance of reissued price leaves."""
import base64
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys
from threading import Condition
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'scripts'), str(ROOT/'src')]
import run_rpe_hchain_round as runner
from run_rpe_hchain_preparation import publish_preparation
from rpe_hchain_price_reissue import CAPABILITY_FAILURE, PriceReissues
from trottertracks.rpe_preparation_queue import normalize_preparation_request
from trottertracks.rpe_preparation_artifacts import ArtifactCache
from trottertracks.rpe_hchain_science_versions import OUTPUT_VERSIONS
from trottertracks.rpe_q3_store import JobStore

OLD_LAMBDA = ('ValueError: Native H4 tail differs from the fixed signal/price input: '
              'saved=0x1.1p+2, observed=0x1.1000000000001p+2, '
              'positive_ulp_distance=1, policy=EXACT_BINARY64')


@pytest.fixture
def fixture(tmp_path, monkeypatch):
    store = JobStore(tmp_path/'queue.sqlite3')
    cache = ArtifactCache(tmp_path/'cas')
    run = tmp_path/'run'
    run.mkdir()
    events, pending, submitted = [], {}, []
    source = dict(commit='a'*40, files={})
    cell = dict(id='physical', method='PR', system='H4', formula='2nd',
                prefix=0, R_outer=1, m=None, q=1, T=.1, K=2, actual_step=.1)
    plan = dict(owner='owner', binding={'system':'H4'}, target=-1, compiler='compiler',
                scope=dict(price_paths=1), price_cohort='cohort', adaptive_price_calibration=True,
                pr_df_price_lowering=True, cases=[],
                designs=[dict(anchors=[cell],holdout=None,adaptive_status='WAITING_FOR_CALIBRATION')])
    settings = dict(provider_source=source, assets={'controller_path':'assets'},
                    plan={'sha256':'b'*64}, exploratory_cost=True)
    budgets = dict(compile='UNLIMITED',audit='UNLIMITED')
    executor = SimpleNamespace(store=store, artifact_cache=cache, preparation_pending=pending,
        distributed=dict(local_worker={}), state=SimpleNamespace(cv=Condition()),
        _user_stop_requested=lambda:False, log=lambda **v:events.append(deepcopy(v)),
        discard_pending_preparation=lambda job:pending.pop(job,None))
    actual_batch = runner.batch_definition

    def task(*args, **kwargs):
        result = actual_batch(*args, **kwargs)
        result['request']['preparation']['artificial'] = True
        return result

    monkeypatch.setattr(runner,'batch_definition',task)
    monkeypatch.setattr(runner,'ordered_hchain_price_cells',lambda ex,p,c,stage,s:c)
    lower = 'src/trottertracks/rpe_hchain_price_lowering.py'

    # Use the real profile selector and capability check. The stage profile
    # can be selected even when it does not supply the required bytes.
    executor.distributed['local_worker'].update(host_id='local', common_preparation_adapter=dict(
        preparation_adapter_root=str(ROOT), preparation_adapter_manifest=dict(commit='b'*40,
            output_versions=OUTPUT_VERSIONS,
            files=__import__('run_rpe_hchain_preparation').transport_module('rpe_hchain_mapper').adapter_capability_files(
                ROOT, mapper=False, price=True, lowering=True))))

    def make(old=False, changed_cohort=False, stage='compile'):
        value = task(executor, dict(plan,price_cohort='other' if changed_cohort else 'cohort'),
                     [(stage,cell,0)], settings,budgets)['request']
        if old:
            value['preparation'].pop('output_versions', None)
            value['preparation']['required_adapter_files'][lower] = 'c'*64
        return normalize_preparation_request(value)

    def reserve(request):
        request=normalize_preparation_request(request)
        job=request['request_id']
        assert store.reserve('PREPARATION:'+request['preparation']['stage'],job,request,'UNLIMITED',True)
        return job

    def submit(request, **kwargs):
        job=reserve(request)
        submitted.append(job)
        return job

    executor.submit_preparation=submit
    executor.preparation_result=lambda job,**kw: receipts[job]
    executor.adopt_preparation=store.adopt
    receipts={}

    def finish(job, *, reason=None):
        row,=store.claim('local',1,allowed_jobs=[job])
        status='PREPARATION_FAILED' if reason else 'PREPARATION_COMPLETE'
        receipt=dict(status=status, request_id=job,request_sha256=row['request_sha256'],
                     failure_diagnostic=dict(phase='PROVIDER_RETURN'),failure_summary=reason,
                     artifacts={},git_bundles={})
        if reason is None:
            blobs={}
            for name in row['request']['preparation']['outputs']:
                raw=b'synthetic-price'
                sha=hashlib.sha256(raw).hexdigest()
                blobs[sha]=base64.b64encode(raw).decode()
                receipt['artifacts'][name]=sha
            cache.put(blobs)
        out=run/'jobs'/row['method']/job/'OUTCOME.json'
        out.parent.mkdir(parents=True,exist_ok=True)
        out.write_text(json.dumps(receipt))
        store.complete_hashed('local',job,row['attempt_id'],row['request_sha256'],'e'*64,
                              outcome_status=status,failure_phase='PROVIDER_RETURN' if reason else None)
        receipts[job]=receipt

    def initialize():
        executor.hchain_price_reissues=PriceReissues(executor,run,'owner','b'*64)

    def wave(needed=True):
        plans=plan if needed else dict(plan,designs=[])
        runner.adaptive_price_audits(executor,plans,run,SimpleNamespace(path_count=lambda *_:1),
             settings,budgets,{('compile','physical',0)},set(),{})

    return SimpleNamespace(**locals())


def test_unowned_obsolete_price_is_rebuilt_in_normal_demand_and_adopted_once(fixture):
    f=fixture
    old=f.make(old=True);job=old['request_id']
    record=dict(request=old,decision={'eligible_host_ids':[]},failures={'local':CAPABILITY_FAILURE})
    f.pending[job]=deepcopy(record)
    f.initialize();f.wave(needed=False)
    assert not f.submitted
    f.wave();f.wave()
    new,=f.submitted
    assert new!=job
    request=f.store.row(new)['request']
    assert request['preparation']['reissued_preparation']==[
        dict(job_id=job,reason='OBSOLETE_CAPABILITY',attempt_id=None)]
    assert request['original_contract']==old['original_contract']
    archive=next(e for e in f.events if e['event']=='HCHAIN_PRICE_PREPARATION_RETIRED_READINESS')
    assert archive['saved_readiness']==record
    assert not f.store.row(job) and job not in f.pending
    f.finish(new)
    publish_preparation(f.executor,new,f.run)
    publish_preparation(f.executor,new,f.run)
    f.initialize();f.wave()
    assert f.submitted==[new]
    assert sum(e['event']=='ASSIGN' for e in f.store.events())==1
    assert sum(e['event']=='ADOPT' for e in f.store.events())==1


@pytest.mark.parametrize('reason,expected',[(OLD_LAMBDA,True),('ValueError: another scientific gate',False)])
def test_only_old_lambda_terminal_failure_can_reissue_once(fixture,reason,expected):
    f=fixture
    old=f.make(old=True);previous=f.reserve(old);f.finish(previous,reason=reason)
    path=f.run/'jobs/PREPARATION:compile'/previous/'OUTCOME.json'
    saved=path.read_bytes()
    f.initialize();f.wave()
    if expected:
        new,=f.submitted
        assert f.store.row(new)['request']['original_contract']['automatic_retry'] is False
        assert f.store.row(new)['request']['preparation']['reissued_preparation'][0]['job_id']==previous
        f.finish(new,reason='ValueError: retry still failed')
        f.initialize();f.wave()
        assert f.submitted==[new]
    else:assert not f.submitted
    assert path.read_bytes()==saved


@pytest.mark.parametrize('alternative',['queued','accepted','pending','different_cohort','no_longer_incompatible'])
def test_reissue_defers_to_existing_owner_and_fixed_identity(fixture,alternative):
    f=fixture
    old=f.make(old=alternative!='no_longer_incompatible',changed_cohort=alternative=='different_cohort')
    f.pending[old['request_id']]=dict(request=old,decision={'eligible_host_ids':[]},
                                       failures={'local':CAPABILITY_FAILURE})
    if alternative in ('queued','accepted'):
        new=f.reserve(f.make())
        if alternative=='accepted':f.finish(new)
    if alternative=='pending':
        new=f.make()
        f.pending[new['request_id']]=dict(request=new,decision={'eligible_host_ids':[]},failures={})
    f.initialize();f.wave();f.wave()
    assert not f.submitted
    if alternative == 'accepted':
        publish_preparation(f.executor, new, f.run)
        assert (f.run/'prices/physical-0.json').read_bytes() == b'synthetic-price'
        assert f.store.row(new)['adopted_epoch'] is not None


def test_import_successor_that_failed_old_lambda_gets_one_relative_retry(fixture):
    f = fixture
    old = f.make(old=True)
    imported = f.reserve(old)
    f.finish(imported, reason='ModuleNotFoundError: historical provider import')
    old.pop('request_id')
    old['preparation']['supersedes_preparation'] = dict(
        job_id=imported, attempt_id=f.store.row(imported)['attempt_id'], reason='HCHAIN_PROVIDER_IMPORT')
    failed = f.reserve(old)
    f.finish(failed, reason=OLD_LAMBDA)
    f.initialize(); f.wave()
    successor, = f.submitted
    assert f.store.row(successor)['request']['preparation']['reissued_preparation'][0]['job_id'] == failed
    f.finish(successor, reason='ValueError: relative gate rejected')
    f.initialize(); f.wave()
    assert f.submitted == [successor]


def test_demand_reissues_unowned_hold_without_trying_historical_profile(fixture):
    f = fixture
    old = f.make(old=True)
    job = old['request_id']
    record = dict(request=old, decision={'eligible_host_ids':[]}, failures={'local':CAPABILITY_FAILURE})
    f.pending[job] = record
    f.initialize()
    # A historical adapter does not count as an accepted alternative.
    f.executor.distributed['local_worker']['previous_common_preparation_adapters'] = [dict(
        preparation_adapter_root=str(ROOT), preparation_adapter_manifest=dict(
            commit='c'*40, files=old['preparation']['required_adapter_files']))]
    f.wave()
    successor, = f.submitted
    assert successor != job and job not in f.pending
    assert f.store.row(successor)['request']['preparation']['reissued_preparation'][0]['job_id'] == job



def test_matched_audit_uses_same_normal_reissue_and_adoption(fixture, monkeypatch):
    from trottertracks import rpe_hchain_adaptive_price as pricing, rpe_hchain_matched_price as matched
    f = fixture
    old = f.make(old=True, stage='audit')
    job = old['request_id']
    f.pending[job] = dict(request=old, decision={'eligible_host_ids':[]}, failures={'local':CAPABILITY_FAILURE})
    f.initialize()
    candidate = dict(id='candidate', rounds=[dict(f.cell, m=0)])
    plan = dict(f.plan, cases=[candidate])
    rows = {'candidate': dict(M=0, price_axes=[dict(kind='MODEL', m=0, axis='X', unit_price_RZ=6)], prices=[6])}
    results = {'PR_DF': {'scaled_shots': {'estimated_order': [
        dict(M=0, configuration_id='candidate', leads_horizon=True)]}}}
    monkeypatch.setattr(pricing, 'matched_designs', lambda *a, **k: {
        ('circuit', 1):dict(holdout=f.cell, matched_R=1)})
    monkeypatch.setattr(matched, 'progress', lambda *a, **k: (
        dict(status='WAITING_FOR_VALIDATION'), [('audit', f.cell, 0)]))
    worker = SimpleNamespace(group_key=lambda _: 'circuit')
    seen, pending, requests = {('audit','physical',0)}, set(), {}
    for _ in range(2):
        runner.matched_price_wave(f.executor, plan, plan, f.run, worker, worker,
            f.settings, f.budgets, results, rows, seen, pending, requests, {}, prepare_only=True)
    new, = f.submitted
    assert f.store.row(new)['request']['preparation']['stage'] == 'audit'
    f.finish(new)
    publish_preparation(f.executor, new, f.run)
    assert (f.run/'prices/physical-0.json').read_bytes() == b'synthetic-price'
    assert sum(e['event']=='ADOPT' for e in f.store.events()) == 1


def test_newly_observed_ordinary_owner_fences_cached_reissue(fixture):
    f = fixture
    old = f.make(old=True)
    f.pending[old['request_id']] = dict(request=old,decision={'eligible_host_ids':[]},failures={'local':CAPABILITY_FAILURE})
    f.initialize()
    r = f.executor.hchain_price_reissues
    target = ('physical', 0)
    predecessors = r.consider(target, True)
    assert predecessors
    current = f.make()
    job = f.reserve(current)
    r.track_request(job, current)
    task = f.task(f.executor, f.plan, [('compile',f.cell,0)],f.settings,f.budgets)
    assert not r.bind(task, target, predecessors)
    assert r.consider(target, True) is None


@pytest.mark.parametrize('race', ['writer', 'changed', 'busy-cv', 'rollback'])
def test_retirement_rechecks_after_writer_wait_and_preserves_owner(fixture, monkeypatch, race):
    from concurrent.futures import ThreadPoolExecutor
    from contextlib import contextmanager
    from threading import Event

    f = fixture
    request = f.make(old=True)
    job = request['request_id']
    record = dict(request=request, decision={'eligible_host_ids': []}, failures={'local': CAPABILITY_FAILURE})
    f.pending[job] = record
    f.store.save_preparation_readiness({job: record})
    f.initialize()
    manager = f.executor.hchain_price_reissues
    manager.done.add(('physical', 0))
    cv = f.executor.state.cv
    entered, resume, leaving = Event(), Event(), Event()
    original = f.store.retire_price_readiness

    @contextmanager
    def delayed(old):
        assert not cv._is_owned()
        entered.set()
        assert resume.wait(5)
        with original(old) as remove:
            yield remove
            if race == 'rollback':
                raise OSError('synthetic failed commit')
        leaving.set()

    monkeypatch.setattr(f.store, 'retire_price_readiness', delayed)
    with ThreadPoolExecutor(1) as pool:
        result = pool.submit(manager._retire_obsolete, job, 'new')
        assert entered.wait(5)
        with cv:
            if race == 'changed':
                record['decision']['eligible_host_ids'].append('local')
            if race == 'writer':
                f.reserve(request)
                owner, = f.store.claim('local', 1, allowed_jobs=[job])
            if race == 'busy-cv':
                resume.set()
                assert leaving.wait(5)  # No SQLite writer held while waiting for cv.
                f.reserve(request)
                owner, = f.store.claim('local', 1, allowed_jobs=[job])
        resume.set()
        if race == 'rollback':
            with pytest.raises(OSError):
                result.result(timeout=5)
        else:
            result.result(timeout=5)
    assert f.pending[job] is record and not manager.retired
    with f.store._connection() as db:
        assert db.execute('SELECT record FROM preparation_readiness WHERE job_id=?', (job,)).fetchone()[0]
    if race in ('writer', 'busy-cv'):
        assert f.store.row(job)['attempt_id'] == owner['attempt_id']
