"""Artificial accepted preparation receipts; never call a scientific provider."""
from contextlib import closing
import base64
import errno
import hashlib
import json
import shutil
import os
from pathlib import Path
import sqlite3
from types import SimpleNamespace

import pytest

from rpe_hchain_preparation_reuse import SIGNAL_ADAPTER_COMPATIBLE_DIGESTS, reuse_prior_leaves
from rpe_hchain_reporting import intermediate_report, wave_progress
from run_rpe_hchain_preparation import preparation_request
from trottertracks.rpe_hchain_preparation_validation import SIGNAL_RANGE_HOLD, bind_plan, legacy_preparation_declarations
from trottertracks.rpe_preparation_artifacts import ArtifactCache
from trottertracks.rpe_q3_coordinator import digest


def fixture(tmp_path, *, stage='signal', changed_candidate=False, legacy_imports=False, retired_diagnostic=False,
            extra_leaf=False, split_batches=False, mismatched_profile=False, leaf_override=None,
            validation_upgrade=False, legacy_h68=None, h4_adapter=None, partial_signal=None, signal_adapter=None):
    prior=tmp_path/'prior';run=tmp_path/'new';prior.mkdir();run.mkdir()
    for name in ('LAUNCH.json','EXIT.json'):
        (prior/name).write_text(json.dumps({'invocation_id':'ended'}))
    cell=dict(id='leaf',method='PR',R_outer=2,prefix=1)
    another=dict(id='other',method='PR',R_outer=2,prefix=1)
    plan=dict(owner='fixed-owner',binding={'system':'H8'},target=-1,compiler='fixed',
              scope={'system':'H8','price_paths':1},price_cohort='fixed-cohort',
              cases=[dict(rounds=[cell,another])],
              designs=[dict(anchors=[cell,another],holdout=None)])
    if h4_adapter is not None:
        from trottertracks.rpe_q3_evaluation import EXPLORATORY_PF_RECIPE
        plan['binding'] = dict(system='H4', rank=10)
        plan['scope']['system'] = 'H4'
        plan['provider_contract'] = dict(system='H4', rank=10, pf_signal_recipe=EXPLORATORY_PF_RECIPE,
                                         packages={'numpy':'1.26.4', 'qiskit':'1.3.0'})
    if partial_signal:
        plan = bind_plan(plan)
    if legacy_h68:
        plan = bind_plan(plan)
        plan['binding']['system'] = plan['scope']['system'] = legacy_h68
        if legacy_h68 == 'H8':
            plan['verified_saved_preparations'] = {'1': {'saved': 'f'*64, 'scoped': 'e'*64}}
    batch = [cell, another] if extra_leaf else [cell]
    packet=dict(plan,cases=[dict(rounds=batch)] if stage=='signal' else [],
                designs=[] if stage=='signal' else [dict(anchors=batch,holdout=None)])
    settings=dict(plan={'sha256':'a'*64},provider_source={'commit':'b'*40,'files':{'source.py':'c'*64}},
                  assets={'kind':'directory','files':{'asset':'d'*64},'controller_path':'fixed'},
                  openblas_coretype='HASWELL')
    if signal_adapter is not None:
        from trottertracks.rpe_hchain_signal import (EARLY_SIGNAL_STARTUP, FIXED_H68_SIGNAL_SOURCE,
                                                     SIGNAL_PRIMITIVES_FILE, SIGNAL_SNAPSHOT_FILES,
                                                     EARLY_SIGNAL_STARTUP_FILE)
        adapter, status = signal_adapter
        policy = dict(mode='auto', spectral_tail=False)
        if adapter == 'startup':
            protected_file = EARLY_SIGNAL_STARTUP_FILE
            policy['startup'] = dict(rule=EARLY_SIGNAL_STARTUP, dense_working_bytes=2**31)
            settings['assets']['files'][SIGNAL_SNAPSHOT_FILES['H8']] = 'e'*64
        else:
            protected_file = SIGNAL_PRIMITIVES_FILE
            policy['shared_primitives'] = True
        if h4_adapter is not None:
            policy['startup'] = dict(rule=EARLY_SIGNAL_STARTUP, dense_working_bytes=2**31)
            settings['assets']['files'][SIGNAL_SNAPSHOT_FILES['H4']] = 'e'*64
        plan['signal_backend'] = packet['signal_backend'] = policy
        settings['provider_source'] = dict(commit=FIXED_H68_SIGNAL_SOURCE,
                                           files={'scripts/h6_fixed_run/h8_scope_backend.py': 'c'*64})
    if validation_upgrade:
        from trottertracks.rpe_hchain_price_lowering import CONTROLLED_ZZ
        plan['pr_df_price_lowering'] = packet['pr_df_price_lowering'] = CONTROLLED_ZZ
        fixed = prior/'PLAN.json'
        fixed.write_text(json.dumps(plan))
        settings['plan'] = dict(path=str(fixed), sha256=hashlib.sha256(fixed.read_bytes()).hexdigest())
        (prior/'ROUND.json').write_text(json.dumps(dict(hchain=settings)))
    old=ArtifactCache(prior/'distributed/artifacts')
    cache=ArtifactCache(run/'distributed/artifacts',prior_roots=[old.root])
    def put(raw):
        checksum=hashlib.sha256(raw).hexdigest()
        old.put({checksum:base64.b64encode(raw).decode()})
        return checksum
    packet_sha=put(json.dumps(packet).encode())
    manifest={}
    for item in batch:
        basename = f"signals/{item['id']}.json" if stage == 'signal' else f"prices/{item['id']}-0.json"
        value={'owner':plan['owner'],'candidate':dict(item,id='wrong') if changed_candidate else item,
               'data':'saved exact bytes'}
        if stage == 'signal' and (validation_upgrade or partial_signal):
            value['signal'] = {'raw': {'real': .5, 'imag': 0}}
        elif validation_upgrade:
            value.update(preparation_hash='e'*64, pr_df_price_lowering=plan['pr_df_price_lowering'],
                         axes={'X':{'rz':1}, 'Y':{'rz':2}})
        if stage!='signal':
            side = str(Path(basename).with_suffix('.events.json.xz'))
            events = ('artificial events for '+item['id']).encode()
            manifest[side]=put(events)
            value.update(index=0,cohort=plan['price_cohort'],compiler=plan['compiler'],
                         events={'sha256':manifest[side],'size_bytes':len(events),'file':Path(side).name})
        value.update(leaf_override or {})
        manifest[basename]=put(json.dumps(value).encode())
    contract={'evaluation':{'fixed_plan_sha256':settings['plan']['sha256']}}
    db=prior/'distributed/QUEUE.sqlite3'
    with closing(sqlite3.connect(db)) as con, con:
        con.execute('CREATE TABLE jobs(job_id,attempt_id,host_id,request,contract,request_sha256,completion_sha256,eligibility,state,adopted_epoch,method)')
        batches = [[item] for item in batch] if split_batches else [batch]
        for index, items in enumerate(batches):
            job = 'job' if index == 0 else f'job-{index}'
            request=preparation_request(packet,packet_sha,stage,[[item['id'],0] for item in items],
                        source=settings['provider_source'],assets=settings['assets'],openblas_coretype='HASWELL')
            request['request_id'] = job
            prep=request['preparation']
            if h4_adapter == 'changed_source':
                prep['required_adapter_files']['src/trottertracks/r_price_phase1_science.py'] = '0'*64
            if h4_adapter == 'changed_transport':
                prep['required_adapter_files']['scripts/run_rpe_hchain_preparation.py'] = '0'*64
            if signal_adapter is not None:
                files = prep['required_adapter_files']
                if status == 'changed':
                    files[protected_file] = '0'*64
                elif status == 'missing':
                    files.pop(protected_file)
                elif status == 'diagnostic_predecessor':
                    files.update({name: hashes[0] for name, hashes in SIGNAL_ADAPTER_COMPATIBLE_DIGESTS.items()
                                  if name in files})
            if legacy_imports:prep['runtime_requirements']['imports']=['numpy']
            req_sha=digest(request)
            process={'returncode':0,'signal':None}
            receipt=dict(source=prep['source'],returncode=0,signal=None,
                runtime={'openblas_coretype':'HASWELL','packages':prep['runtime_requirements']['packages']},
                numerical_environment={'OPENBLAS_CORETYPE':'HASWELL','OPENBLAS_NUM_THREADS':'1',
                                       'OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1'})
            outcome=dict(status='PREPARATION_COMPLETE',request_id=job,request_sha256=req_sha,
                         stage=stage,source_manifest=prep['source'],artifacts={p:manifest[p] for p in prep['outputs']})
            if partial_signal:
                process['returncode'] = 2
                receipt.update(returncode=1, provider_session_drained=partial_signal != 'live_child')
                outcome.update(status='PREPARATION_FAILED',
                    failure_diagnostic=dict(phase='PROVIDER_RETURN', provider='HCHAIN_SCOPED',
                                            scientific_body_started=True, returncode=1, signal=None))
                missing = 'signals/other.json'
                del outcome['artifacts'][missing]
                if partial_signal in ('range', 'invalid_partition'):
                    held = ['signals/leaf.json'] if partial_signal == 'invalid_partition' else [missing]
                    outcome['artifacts'][SIGNAL_RANGE_HOLD] = put(json.dumps(held).encode())
                    outcome['failure_summary'] = 'ValueError: RAW_OUTCOME_RANGE'
                elif partial_signal == 'unproven':
                    outcome['failure_summary'] = 'ValueError: Native STOP'
                else:
                    outcome['failure_summary'] = 'concurrent.futures.process.BrokenProcessPool: worker exited'
            eligibility = None
            if mismatched_profile:
                eligibility = {'execution_profiles': {'synthetic': {'host_id': 'synthetic'}}}
                outcome['execution_profile_sha256'] = digest({'host_id': 'other'})
            stage_dir=prior/'distributed/transfers'/job/'attempt';stage_dir.mkdir(parents=True)
            files={}
            for filename,obj in (('PROCESS_RETURN.json',process),('OUTCOME.json',outcome),
                                 ('PREPARATION_RECEIPT.json',receipt)):
                raw=json.dumps(obj).encode();(stage_dir/filename).write_bytes(raw)
                files[filename]=base64.b64encode(raw).decode()
            if retired_diagnostic:
                published=prior/'jobs'/('PREPARATION:'+stage)/job;published.mkdir(parents=True)
                raw=b'fixed archived timing\n';(published/'TRANSPORT_TIMING.jsonl').write_bytes(raw)
                files['TRANSPORT_TIMING.jsonl']=base64.b64encode(raw).decode()
            con.execute('INSERT INTO jobs VALUES(?,?,?,?,?,?,?,?,?,?,?)',(job,'attempt','synthetic',
                        json.dumps(request),json.dumps(contract),req_sha,digest(files),json.dumps(eligibility),
                        'ACCEPTED',1,'PREPARATION:'+stage))
    executor=SimpleNamespace(prior_run_dirs=[prior],artifact_cache=cache)
    name = 'signals/leaf.json' if stage == 'signal' else 'prices/leaf-0.json'
    return executor,plan,settings,run,prior,name,manifest,old,db


@pytest.mark.parametrize('stage',['signal','compile'])
def test_exact_leaf_reuse_without_new_owner(tmp_path,stage):
    executor,plan,settings,run,prior,name,manifest,old,_=fixture(tmp_path,stage=stage)
    assert reuse_prior_leaves(executor,plan,settings,{stage:1},run)==1
    assert (run/name).samefile(old.path(manifest[name]))
    assert not (run/'distributed/QUEUE.sqlite3').exists()
    rows=[json.loads(line) for line in (run/'distributed/HCHAIN_PREPARATION_REUSE.jsonl').read_text().splitlines()]
    assert len(rows)==1 and rows[0]['job_id']=='job' and rows[0]['artifacts']==manifest
    assert reuse_prior_leaves(executor,plan,settings,{stage:1},run)==0
    for path,sha in manifest.items():
        assert (run/path).samefile(old.path(sha))
        assert not executor.artifact_cache.path(sha).exists()


@pytest.mark.parametrize('stage,change', [
    ('signal', None), ('compile', None), ('signal','invalid'), ('compile','invalid'),
    ('signal','different_parent'), ('compile','different_parent')])
def test_validation_upgrade_reuses_only_compatible_verified_leaves(tmp_path, stage, change):
    from trottertracks.rpe_hchain_preparation_validation import bind_plan

    override = None
    if change == 'invalid':
        override = ({'signal': {'raw':{'real':1.01,'imag':0}}} if stage == 'signal'
                    else {'preparation_hash':'missing'})
    executor, original, settings, run, _, name, manifest, old, _ = fixture(
        tmp_path, stage=stage, validation_upgrade=True, leaf_override=override)
    plan = bind_plan(original)
    assert plan['owner'] == original['owner']
    if change == 'different_parent':
        plan['verifier_test_field'] = True
    fixed = run/'PLAN.json'
    fixed.write_text(json.dumps(plan))
    settings['plan'] = dict(path=str(fixed), sha256=hashlib.sha256(fixed.read_bytes()).hexdigest())
    assert reuse_prior_leaves(executor, plan, settings, {stage:1}, run) == int(change is None)
    if change is None:
        assert (run/name).samefile(old.path(manifest[name]))
    else:
        assert not (run/name).exists()


@pytest.mark.parametrize('system,stage,change', [
    ('H6','signal',None), ('H6','signal','phase'), ('H8','signal',None), ('H8','compile',None),
    ('H8','signal','phase'), ('H8','signal','phase_type'), ('H8','compile','archive'),
    ('H8','compile','archive_hash'), ('H8','compile','owner'), ('H8','signal','different_kernel'),
    ('H6','signal','signal_backend'),
])
def test_existing_preparation_defaults_preserve_accepted_leaves(tmp_path, system, stage, change):
    executor, original, settings, run, _, name, manifest, old, _ = fixture(
        tmp_path, stage=stage, validation_upgrade=True, legacy_h68=system)
    plan = dict(original, **legacy_preparation_declarations(original))
    if change in ('phase', 'phase_type'):
        plan['signal_phase_cache_policy'] = dict(phase_keys={'2nd': 1, '4th': 2, '4th(m5_best)': 6},
                                                 phase_key_limit=32.0 if change == 'phase_type' else 31)
    if change == 'archive':
        plan['saved_preparation_export']['path'] = 'other.json'
    if change == 'archive_hash':
        plan['verified_saved_preparations'] = {'1': {'saved': '0'*64, 'scoped': 'e'*64}}
    if change == 'owner':
        plan['owner'] = 'changed-owner'
    if change == 'different_kernel':
        settings['spectral_signals'] = True
    if change == 'signal_backend':
        plan['signal_backend'] = dict(mode='state_vector', spectral_tail=False)
    fixed = run/'PLAN.json'
    fixed.write_text(json.dumps(plan))
    settings['plan'] = dict(path=str(fixed), sha256=hashlib.sha256(fixed.read_bytes()).hexdigest())
    assert reuse_prior_leaves(executor, plan, settings, {stage: 1}, run) == int(change is None)
    if change is None:
        assert (run/name).samefile(old.path(manifest[name]))
        assert not (run/'distributed/QUEUE.sqlite3').exists()
    else:
        assert not (run/name).exists()


@pytest.mark.parametrize('upgrade', ['validation', 'defaults', 'legacy_defaults', 'both', 'provider_contract'])
def test_preparation_upgrade_restores_pbs_q3_under_its_original_owner(tmp_path, monkeypatch, upgrade):
    import rpe_hchain_pbs_history as history
    from trottertracks.rpe_hchain_preparation_validation import bind_plan

    predecessor = tmp_path/'ended'
    predecessor.mkdir()
    original = dict(owner='fixed-owner', target=-1, binding={'system':'H8'}, scope={'system':'H8'},
                    cases=[{'method':'PR_DF','id':'recorded'}])
    if upgrade == 'provider_contract':
        original['binding']['rank'] = 28
    if upgrade == 'defaults':
        original = bind_plan(original)
    if upgrade != 'validation':
        original['verified_saved_preparations'] = {'7': {'saved': 'a'*64, 'scoped': 'b'*64}}

    def fixed(path, plan):
        path.write_text(json.dumps(plan))
        return dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())

    old = dict(plan=fixed(predecessor/'PLAN.json', original), adaptive_kappa=True,
               provider_source={'commit':'fixture'}, case_ids=['recorded'])
    (predecessor/'ROUND.json').write_text(json.dumps(dict(hchain=old)))
    monkeypatch.setattr(history, 'ended_pbs_preparation_part', lambda _: predecessor)
    read_checkpoints = []
    monkeypatch.setattr(history, 'AdaptiveCases', lambda plan, seeds, worker, path, sha, **kw:
                        read_checkpoints.append(sha))
    plan = original if upgrade == 'legacy_defaults' else bind_plan(original)
    if upgrade != 'validation':
        plan = dict(plan, **legacy_preparation_declarations(plan))
    if upgrade == 'provider_contract':
        from trottertracks.rpe_q3_evaluation import archived_provider_contract

        plan['provider_contract'] = archived_provider_contract(plan['binding'])
    settings = dict(old, plan=fixed(tmp_path/'PLAN.json', plan), pbs_q3_predecessors=[{}])
    sources = list(history.predecessors(settings, plan, None))
    assert len(sources) == 1 and read_checkpoints == [old['plan']['sha256']]
    cid = 'recorded'
    route = dict(binding=original['binding'], target_energy=original['target'],
                 scope_owner=original['owner'], price_independent=True, configurations={cid:{}})
    request = dict(method='PR_DF', configuration_id=cid, route=route)
    record = dict(job='old-job', configuration_id=cid, N_X=[1], N_Y=[1], status='PASS')
    monkeypatch.setattr(history, 'raw_history', lambda *a, **kw: [(cid, request, record, None, 1)])
    rows, routes, expected = {cid:{'M':0}}, {'PR_DF':[]}, {}
    recovered, held, charged = history.recover(plan, sources, rows, routes, expected, [])
    assert (recovered, held, charged) == ([record], [], {'PR_DF':1})
    assert routes['PR_DF'][0]['scope_owner'] == original['owner']
    assert rows[cid]['ready'] and rows[cid]['signal_source'] == 'old-job/REQUEST.json#signal_packet'
    for different in (dict(plan, target=-2), dict(plan, pr_df_price_lowering='other')):
        settings['plan'] = fixed(tmp_path/'PLAN.json', different)
        with pytest.raises(ValueError, match='different scientific conditions'):
            list(history.predecessors(settings, different, None))


def test_invalid_spectral_setting_cannot_reuse_a_signal_leaf(tmp_path):
    executor, plan, settings, run, _, name, *_ = fixture(tmp_path)
    for flag in (None, 0, 1, 'false'):
        with pytest.raises(ValueError, match='spectral_signals'):
            reuse_prior_leaves(executor, plan, dict(settings, spectral_signals=flag), {'signal': 1}, run)
        assert not (run/name).exists()
    assert reuse_prior_leaves(executor, plan, dict(settings, spectral_signals=False), {'signal': 1}, run) == 1


def test_only_legacy_boolean_spectral_defaults_share_history(tmp_path, monkeypatch):
    import run_rpe_hchain_preparation as prep
    import rpe_hchain_pbs_history as history

    part = tmp_path/'old'
    part.mkdir()
    monkeypatch.setattr(history, 'ended_pbs_preparation_part', lambda ref: part)
    base = dict(plan={'sha256': 'a'*64}, provider_source='fixed', case_ids=['c'])
    case = dict(method='FULL_PF', id='c', rounds=[dict(id='s', method='PF')])
    plan = dict(cases=[case], binding='binding', owner='owner', scope={'system': 'H2'})
    missing = object()
    for old, new, valid in [(missing, False, True), (False, missing, True), (True, True, True),
                            (missing, True, False), (None, False, False), (None, None, False),
                            ('false', False, False), (0, False, False), (1, True, False)]:
        prior = dict(base) if old is missing else dict(base, spectral_signals=old)
        current = dict(base) if new is missing else dict(base, spectral_signals=new)
        (part/'ROUND.json').write_text(json.dumps(dict(hchain=prior)))
        refs = history.predecessors(dict(current, pbs_q3_predecessors=[{}]), plan, None)
        if valid:
            assert len(list(refs)) == 1
        else:
            with pytest.raises(ValueError, match='scientific conditions'):
                list(refs)
    assert not history.same_spectral_setting(base, dict(base, spectral_signals=False),
                                             dict(plan, signal_backend='declared'))
    def command(**options):
        return prep.preparation_request(plan, 'sha', 'signal', [('s',0)], source='fixed',
                                        assets={}, **options)['preparation']['command']
    assert command() == command(spectral_signals=False)
    assert command(spectral_signals=True) == command() + ['--spectral-signals']
    with pytest.raises(ValueError, match='boolean'):
        command(spectral_signals=None)


@pytest.mark.parametrize('adapter,expected', [('same',1), ('changed_transport',1), ('changed_source',0)])
def test_h4_signal_reuse_binds_numerical_adapter_sources(tmp_path, adapter, expected):
    executor, plan, settings, run, _, name, manifest, old, _ = fixture(tmp_path, h4_adapter=adapter)
    assert reuse_prior_leaves(executor, plan, settings, {'signal':1}, run) == expected
    if expected:
        assert (run/name).samefile(old.path(manifest[name]))
    else:
        assert not (run/name).exists()


@pytest.mark.parametrize('adapter', ['startup', 'primitives'])
@pytest.mark.parametrize(('status', 'expected'), [('same', 1), ('changed', 0), ('missing', 0)])
def test_signal_reuse_binds_numerical_adapter(tmp_path, adapter, status, expected):
    executor, plan, settings, run, _, name, _, _, _ = fixture(tmp_path, signal_adapter=(adapter, status))
    assert reuse_prior_leaves(executor, plan, settings, {'signal': 1}, run) == expected
    assert (run/name).exists() == bool(expected)


@pytest.mark.parametrize('h4_adapter', [None, 'same'])
def test_signal_reuse_accepts_the_previous_diagnostic_implementation(tmp_path, h4_adapter):
    override = {'signal': {'raw': {'real': .5, 'imag': 0}}}
    executor, plan, settings, run, _, name, manifest, old, _ = fixture(
        tmp_path, h4_adapter=h4_adapter, signal_adapter=('primitives', 'diagnostic_predecessor'),
        leaf_override=override)
    assert reuse_prior_leaves(executor, plan, settings, {'signal': 1}, run) == 1
    assert (run/name).samefile(old.path(manifest[name]))


@pytest.mark.parametrize('partial_signal,expected', [
    ('range',1), ('interrupted',1), ('live_child',0), ('invalid_partition',0), ('unproven',0), ('bad_signal',0)])
def test_reuse_only_verified_normal_leaves_of_an_ended_signal_batch(tmp_path, partial_signal, expected):
    override = {'signal':{'raw':{'real':1.01,'imag':0}}} if partial_signal == 'bad_signal' else None
    executor, plan, settings, run, prior, name, manifest, old, _ = fixture(
        tmp_path, extra_leaf=True, partial_signal=partial_signal, leaf_override=override)
    donor_manifest = (prior/'distributed/transfers/job/attempt/OUTCOME.json').read_bytes()
    assert reuse_prior_leaves(executor, plan, settings, {'signal':1}, run) == expected
    assert not (run/'signals/other.json').exists()
    if expected:
        assert (run/name).samefile(old.path(manifest[name]))
        records = (run/'distributed/HCHAIN_PREPARATION_REUSE.jsonl').read_text().splitlines()
        assert [json.loads(record)['artifacts'] for record in records] == [{name:manifest[name]}]
    else:
        assert not (run/name).exists()
    assert (prior/'distributed/transfers/job/attempt/OUTCOME.json').read_bytes() == donor_manifest


@pytest.mark.parametrize('link_error', [errno.EXDEV, errno.EROFS])
def test_reuse_copies_directly_when_the_source_cannot_be_linked(tmp_path, monkeypatch, link_error):
    executor, plan, settings, run, _, _, manifest, old, _ = fixture(tmp_path, stage='compile')
    link = os.link

    def link_or_fail(source, target):
        if Path(source).is_relative_to(old.root):
            raise OSError(link_error, 'Synthetic link failure')
        return link(source, target)

    monkeypatch.setattr(os, 'link', link_or_fail)
    assert reuse_prior_leaves(executor, plan, settings, {'compile':1}, run) == 1
    for name, sha in manifest.items():
        assert (run/name).read_bytes() == old.path(sha).read_bytes()
        assert not executor.artifact_cache.path(sha).exists()


def test_reuse_skips_artifacts_for_batches_outside_requested_cells(tmp_path, monkeypatch):
    executor, plan, settings, run, _, name, _, _, _ = fixture(tmp_path, stage='compile')
    plan['designs'][0]['anchors'] = [plan['designs'][0]['anchors'][1]]
    events = []
    executor.log = lambda **event: events.append(event)

    def unexpected_artifact_lookup(*args):
        pytest.fail('Looked up a plan or artifact for an unrelated batch')

    monkeypatch.setattr(ArtifactCache, 'missing', unexpected_artifact_lookup)
    monkeypatch.setattr(ArtifactCache, 'read_verified_bytes', unexpected_artifact_lookup)
    assert reuse_prior_leaves(executor, plan, settings, {'compile':1}, run) == 0
    assert not (run/name).exists()
    assert events == [dict(event='PREPARATION_LEAF_REUSE_SUMMARY', reused=0, rejected={},
                           skipped_unneeded_batches=1)]


def test_reuse_reads_only_requested_leaves_of_an_accepted_batch(tmp_path, monkeypatch):
    executor, plan, settings, run, _, name, manifest, old, _ = fixture(tmp_path, stage='compile', extra_leaf=True)
    plan['designs'][0]['anchors'] = plan['designs'][0]['anchors'][:1]
    unneeded = {sha for path, sha in manifest.items() if path.startswith('prices/other-')}
    find_missing = ArtifactCache.missing
    read_verified = ArtifactCache.read_verified_bytes
    read_blobs = []

    def check_needed_only(cache, hashes):
        hashes = tuple(hashes)
        assert unneeded.isdisjoint(hashes)
        return find_missing(cache, hashes)

    def read_needed_only(cache, sha):
        assert sha not in unneeded
        read_blobs.append(sha)
        return read_verified(cache, sha)

    monkeypatch.setattr(ArtifactCache, 'missing', check_needed_only)
    monkeypatch.setattr(ArtifactCache, 'read_verified_bytes', read_needed_only)
    assert reuse_prior_leaves(executor, plan, settings, {'compile':1}, run) == 1
    assert (run/name).samefile(old.path(manifest[name]))
    assert read_blobs.count(manifest[name]) == 1
    for path in ('prices/other-0.json', 'prices/other-0.events.json.xz'):
        assert not (run/path).exists()
        assert not executor.artifact_cache.path(manifest[path]).exists()


@pytest.mark.parametrize('fail_sync', [False, True])
def test_reuse_syncs_provenance_once_before_publishing_two_original_batches(tmp_path, monkeypatch, fail_sync):
    executor, plan, settings, run, _, _, manifest, _, _ = fixture(
        tmp_path, stage='compile', extra_leaf=True, split_batches=True)
    provenance = run/'distributed/HCHAIN_PREPARATION_REUSE.jsonl'
    original_sync = os.fsync
    commits = []
    read_verified = ArtifactCache.read_verified_bytes
    reads = []

    def read_once(cache, sha):
        reads.append(sha)
        return read_verified(cache, sha)

    def sync(fd):
        if provenance.is_file() and os.path.samestat(os.fstat(fd), provenance.stat()):
            assert all(not (run/path).exists() for path in manifest)
            commits.append([json.loads(line)['job_id'] for line in provenance.read_text().splitlines()])
            if fail_sync:
                raise OSError('Synthetic provenance sync failure')
        original_sync(fd)

    monkeypatch.setattr(os, 'fsync', sync)
    monkeypatch.setattr(ArtifactCache, 'read_verified_bytes', read_once)
    assert reuse_prior_leaves(executor, plan, settings, {'compile':1}, run) == (0 if fail_sync else 2)
    assert commits == [['job', 'job-1']]
    assert len(reads) == len(set(reads)) == 3  # one shared plan and two price receipts
    assert {(run/path).is_file() for path in manifest} == {not fail_sync}


@pytest.mark.parametrize('change',['owner','plan','core','unpinned','unaccepted','unadopted','digest','active',
                                  'missing','candidate','profile'])
def test_changed_or_unresolved_predecessor_is_not_reused(tmp_path,change):
    executor,plan,settings,run,prior,name,manifest,old,db=fixture(
        tmp_path,stage='compile',changed_candidate=change=='candidate',mismatched_profile=change=='profile')
    if change=='owner':plan['owner']='different'
    elif change=='plan':settings['plan']['sha256']='e'*64
    elif change=='core':settings['openblas_coretype']='NEHALEM'
    elif change=='unpinned':settings.pop('openblas_coretype')
    elif change in ('unaccepted','unadopted'):
        with closing(sqlite3.connect(db)) as con,con:
            con.execute("UPDATE jobs SET state='UNKNOWN'" if change=='unaccepted' else 'UPDATE jobs SET adopted_epoch=NULL')
    elif change=='digest':(prior/'distributed/transfers/job/attempt/PROCESS_RETURN.json').write_text('{}')
    elif change=='active':(prior/'EXIT.json').unlink()
    elif change=='missing':old.path(manifest[next(n for n in manifest if n.endswith('.xz'))]).unlink()
    assert reuse_prior_leaves(executor,plan,settings,{'compile':1},run)==0
    assert not (run/name).exists()


@pytest.mark.parametrize('field',['owner','candidate','index','cohort','compiler'])
def test_leaf_identity_mismatch_is_counted_by_reason(tmp_path,field):
    override={'candidate':{'id':'another'},'index':1}.get(field,'different')
    executor,plan,settings,run,_,name,_,_,_=fixture(tmp_path,stage='compile',leaf_override={field:override})
    events=[]
    executor.log=lambda **event:events.append(event)
    assert reuse_prior_leaves(executor,plan,settings,{'compile':1},run)==0
    assert not (run/name).exists()
    assert events==[dict(event='PREPARATION_LEAF_REUSE_SUMMARY',reused=0,
                         rejected={'LEAF_'+field.upper()+'_DIFFERS':1},skipped_unneeded_batches=0)]


def test_intermediate_report_omits_duplicate_exact_arrays_only():
    bound={'numerator':10**1000,'denominator':10**1100+7}
    full={'scope_owner':'fixed','held_tasks':{'x':'hold'},'methods':{'FULL_PF':{
        'best':{'MSE_upper':bound},'stop_reason':'WAITING_FOR_INPUTS',
        'by_configuration':[{'allocations':[{'MSE_upper':bound}]}],
        'evaluated':[{'MSE_upper':bound}]*30,'resume_records':[{'MSE_upper':bound}]*30}}}
    compact=intermediate_report(full)
    result=compact['methods']['FULL_PF']
    assert result['intermediate_evaluation_counts']=={'evaluated':30,'resume_records':30}
    assert result['best']==full['methods']['FULL_PF']['best']
    assert result['by_configuration']==full['methods']['FULL_PF']['by_configuration']
    assert compact['resume_records_exported'] is False and compact['held_tasks']==full['held_tasks']
    assert len(json.dumps(compact))<len(json.dumps(full))/10
    assert len(full['methods']['FULL_PF']['resume_records'])==30

def test_pbs_wave_progress_omits_exact_rows_and_preserves_reports_for_holds():
    row = dict(stop_reason='UNRESOLVED_SCALED_SCOPE', new_calls=9, evaluated_count=40,
               best=dict(configuration_id='a', cost_display='123', MSE_upper=10**10000),
               by_configuration=[dict(allocations=[dict(status='INCONCLUSIVE', MSE_upper=10**10000)])])
    assert wave_progress({'PR_DF': row}) == {'PR_DF': dict(
        stop_reason='UNRESOLVED_SCALED_SCOPE', new_calls=9, evaluated_count=40,
        configurations=1, best_configuration_id='a', best_cost='123')}
    assert wave_progress({'PR_DF': dict(row, execution_holds=[{}])}) is None
    assert wave_progress({'PR_DF': dict(row, stop_reason='SCALED_SHOT_GRID_COMPLETE')}) is None
    assert wave_progress({'PR_DF': dict(
        row, by_configuration=[dict(allocations=[dict(status='UNKNOWN')])])}) is None
    assert wave_progress({'PR_DF': row}, previous_methods={
        'PR_DF': dict(stop_reason='UNKNOWN_RESULT', execution_holds=[{'configuration_id': 'a'}])}) is None
    assert wave_progress({'PR_DF': row}, previous_methods={
        'PR_DF': dict(stop_reason='UNRESOLVED_SCALED_SCOPE', execution_holds=[])}) is not None


def test_lossless_compressed_proof_and_collect_match_legacy(tmp_path,monkeypatch):
    import gzip
    import rpe_hchain_q3 as q
    proof=dict(request_id='fixture',source={'fixed':'source'},identity={'id':'fixed'},
               result=dict(method='Full PF',status='MODEL_BOUND_MEETS_ADOPTED_THRESHOLD',
                           MSE_lower=0,MSE_upper=0,intermediate=[10**1000]*30))
    old=tmp_path/'plain.json';compressed=tmp_path/'HCHAIN_RESULT.json.gz'
    q.write(old,proof,compact=True)
    q.write_compressed_proof(compressed,proof)
    assert gzip.decompress(compressed.read_bytes())==old.read_bytes()
    assert compressed.stat().st_size<old.stat().st_size/10
    monkeypatch.setattr(q,'request_inputs',lambda request:('Full PF',[],[],1,0,proof['source'],proof['identity']))
    request={'request_id':'fixture','hchain_proof_storage':'GZIP_JSON_V1'}
    assert q.run(request,tmp_path,'collect')==0
    assert json.loads((tmp_path/'OUTCOME.json').read_text())==q.outcome(request,proof)
    assert not (tmp_path/'HCHAIN_RESULT.json').exists()
    assert q.run(request,tmp_path,'collect')==0

@pytest.mark.skipif(shutil.which('zstd') is None, reason='requires the zstd tool of the compute nodes')
def test_zstd_proof_holds_the_exact_compact_json_and_collects(tmp_path,monkeypatch):
    import subprocess
    import rpe_hchain_q3 as q
    proof=dict(request_id='fixture',source={'fixed':'source'},identity={'id':'fixed'},
               result=dict(method='Full PF',status='MODEL_BOUND_MEETS_ADOPTED_THRESHOLD',
                           MSE_lower=0,MSE_upper=0,intermediate=[10**1000]*30))
    old=tmp_path/'plain.json';compressed=tmp_path/'HCHAIN_RESULT.json.zst'
    q.write(old,proof,compact=True)
    q.write_zstd_proof(compressed,proof)
    raw=subprocess.run(['zstd','-qdc',str(compressed)],stdout=subprocess.PIPE,check=True).stdout
    assert raw==old.read_bytes() and q.read_proof(compressed)==proof
    assert compressed.stat().st_size<old.stat().st_size/10
    with pytest.raises(FileExistsError):
        q.write_zstd_proof(compressed,proof)
    monkeypatch.setattr(q,'request_inputs',lambda request:('Full PF',[],[],1,0,proof['source'],proof['identity']))
    request={'request_id':'fixture','hchain_proof_storage':'ZSTD_JSON_V1'}
    assert q.run(request,tmp_path,'collect')==0
    assert json.loads((tmp_path/'OUTCOME.json').read_text())==q.outcome(request,proof)
    assert not (tmp_path/'HCHAIN_RESULT.json').exists() and not (tmp_path/'HCHAIN_RESULT.json.gz').exists()
    with pytest.raises(ValueError,match='Unknown H-chain proof storage format'):
        q.run(dict(request,hchain_proof_storage='ZSTD_JSON_V2'),tmp_path,'collect')


@pytest.mark.skipif(shutil.which('zstd') is None, reason='requires the zstd tool of the compute nodes')
def test_hexz_proof_holds_the_exact_compact_json_and_collects(tmp_path,monkeypatch):
    import rpe_hchain_q3 as q
    from trottertracks import rpe_hexz
    proof=dict(request_id='fixture',source={'fixed':'source'},identity={'id':'fixed'},
               result=dict(method='Full PF',status='MODEL_BOUND_MEETS_ADOPTED_THRESHOLD',
                           MSE_lower=0,MSE_upper=str(3**5000)+'/'+str(2**9000),intermediate=[10**1000+7]*30))
    old=tmp_path/'plain.json';stored=tmp_path/'HCHAIN_RESULT.json.hexz'
    q.write(old,proof,compact=True)
    q.write_hexz_proof(stored,proof)
    # Byte-exact: the stored frame restores the same compact JSON as the other formats.
    assert rpe_hexz.read_file(stored)==old.read_bytes()==q.proof_bytes(proof)
    assert q.read_proof(stored)==proof
    assert stored.stat().st_size<old.stat().st_size/10
    assert "'RPE_HEXZ_V1'" in Path(q.__file__).read_text()
    with pytest.raises(FileExistsError):
        q.write_hexz_proof(stored,proof)
    monkeypatch.setattr(q,'request_inputs',lambda request:('Full PF',[],[],1,0,proof['source'],proof['identity']))
    request={'request_id':'fixture','hchain_proof_storage':'HEXZ_JSON_V1'}
    assert q.PROOF_NAMES['HEXZ_JSON_V1']=='HCHAIN_RESULT.json.hexz'
    assert q.run(request,tmp_path,'collect')==0
    assert json.loads((tmp_path/'OUTCOME.json').read_text())==q.outcome(request,proof)
    assert not any((tmp_path/name).exists() for name in
                   ('HCHAIN_RESULT.json','HCHAIN_RESULT.json.gz','HCHAIN_RESULT.json.zst'))

def test_existing_queue_is_not_treated_as_new_graph(tmp_path):
    executor,plan,settings,run,prior,name,manifest,old,db=fixture(tmp_path)
    from trottertracks.rpe_q3_store import JobStore
    executor.store=JobStore(run/'distributed/QUEUE.sqlite3')
    executor.store.reserve('FULL_PF','existing',{'route':{'kind':'artificial'}},1,True)
    assert reuse_prior_leaves(executor,plan,settings,{'signal':1},run)==0
    assert not (run/name).exists()


def test_partition_progress_cannot_masquerade_as_exact_resume_export():
    from trottertracks.rpe_pbs_offline import compact_block_report
    report=intermediate_report({'methods':{'FULL_PF':{'evaluated':[{'x':1}],'resume_records':[{'x':1}]}}})
    compact=compact_block_report(report)
    assert compact['resume_records_exported'] is False
    assert compact['report_phase']=='INTERMEDIATE'


def test_legacy_probe_only_difference_and_retired_diagnostic_allow_exact_reuse(tmp_path):
    executor,plan,settings,run,prior,name,manifest,old,_=fixture(tmp_path,legacy_imports=True,retired_diagnostic=True)
    assert reuse_prior_leaves(executor,plan,settings,{'signal':1},run)==1
    assert (run/name).samefile(old.path(manifest[name]))
    assert not (prior/'distributed/transfers/job/attempt/TRANSPORT_TIMING.jsonl').exists()
