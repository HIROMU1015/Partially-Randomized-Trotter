"""Operational recovery checks with artificial files only."""
import base64
import hashlib
import json
from pathlib import Path
import subprocess
from types import SimpleNamespace
import zlib

import pytest

from trottertracks import rpe_h4_saved_signal_repair as R
from trottertracks import pr_candidate_completion as C


def fixture(tmp_path, monkeypatch):
    repo=tmp_path/'repo'
    repo.mkdir()
    subprocess.run(['git','init','-q',str(repo)],check=True)
    d=repo/'candidate'
    (d/'df_signals/raw').mkdir(parents=True)
    config={'id':'artificial'}
    plan={'configuration_id':config['id'],'rounds':[dict(m=m,decision='REQUEST') for m in range(13)]}
    rows=[dict(m=m,status='VALID',raw_path=f'candidate/df_signals/raw/m{m}.json') for m in range(13)]
    docs={'CONFIGURATION.json':config,'DF_SIGNAL_REQUEST.json':{'plan':plan},
          'df_signals/RESULT.json':dict(configuration_id=config['id'],status='REQUESTED_ROUNDS_COMPLETE',
              requested_rounds=list(range(13)),new_provider_calls=13,unknown_provider_calls=0,automatic_retry=False,rows=rows)}
    docs.update({f'df_signals/raw/m{m}.json':{'artificial':m} for m in range(13)})
    for name,data in docs.items():
        (d/name).write_text(json.dumps(data))
    R.git(repo,'add','candidate')
    R.git(repo,'-c','user.name=Test','-c','user.email=test@example.invalid','commit','-qm','fixture')
    commit=R.git(repo,'rev-parse','HEAD').decode().strip()
    objects={}
    for name in ('df_signals','df_signals/raw',*docs):
        oid=R.git(repo,'rev-parse',commit+':candidate/'+name).decode().strip()
        kind=R.git(repo,'cat-file','-t',oid).decode().strip()
        raw=R.git(repo,'cat-file',kind,oid)
        objects[name]=(kind,oid,hashlib.sha256(raw).hexdigest())
    monkeypatch.setattr(R,'COMMIT',commit)
    monkeypatch.setattr(R,'REQUEST_COMMIT',commit)
    monkeypatch.setattr(R,'CANDIDATE','candidate')
    monkeypatch.setattr(R,'OBJECTS',objects)
    payload=dict(commit=commit,objects={name:base64.b64encode(R.git(repo,'cat-file',kind,oid)).decode()
                                      for name,(kind,oid,_) in objects.items()})
    return repo,config,payload


def test_saved_repair_restores_only_exact_missing_git_objects(tmp_path,monkeypatch):
    repo,config,payload=fixture(tmp_path,monkeypatch)
    assert R.evidence(repo)['configuration']==config
    for name in ('df_signals','df_signals/raw','df_signals/RESULT.json','df_signals/raw/m0.json'):
        oid=R.OBJECTS[name][1]
        (repo/'.git/objects'/oid[:2]/oid[2:]).unlink()
    assert R.evidence(repo) is None
    bad=dict(payload,objects=dict(payload['objects'],**{'df_signals/raw/m0.json':base64.b64encode(b'wrong').decode()}))
    with pytest.raises(ValueError,match='object differs'):
        R.restore_inputs(repo,bad)
    assert R.evidence(repo) is None
    R.restore_inputs(repo,payload)
    assert R.evidence(repo)['configuration']==config
    assert R.git(repo,'rev-parse','HEAD').decode().strip()==R.COMMIT
    R.restore_inputs(repo,payload)  # repeat delivery is idempotent


def test_archived_restore_writes_only_missing_objects_after_exact_verification(tmp_path, monkeypatch):
    repo, _, _ = fixture(tmp_path, monkeypatch)
    present = next(oid for kind, oid, _ in R.OBJECTS.values() if kind == 'blob')
    raw = R.git(repo, 'cat-file', 'blob', present)
    missing_data = b'another saved fixture'
    missing = R.git(repo, 'hash-object', '--stdin', input=missing_data).decode().strip()
    objects = {oid: ('blob', base64.b64encode(zlib.compress(data)).decode())
               for oid, data in ((present, raw), (missing, missing_data))}
    original_git = R.git
    written = []
    def record_git(repo, *args, input=None):
        if args[:2] == ('hash-object', '-w'):
            written.append(input)
        return original_git(repo, *args, input=input)
    monkeypatch.setattr(R, 'git', record_git)
    monkeypatch.setattr(R, 'archived_plan_evidence', lambda *_: None)
    candidate = next(iter(R.ARCHIVED_PLANS))
    with pytest.raises(ValueError, match='object differs'):
        R.restore_archived(repo, candidate, dict(objects, **{present: objects[missing]}))
    assert written == []
    R.restore_archived(repo, candidate, objects)
    R.restore_archived(repo, candidate, objects)
    assert written == [missing_data]
    assert R.git(repo, 'cat-file', 'blob', missing) == missing_data


def test_only_verified_matching_technical_hold_is_reopened(tmp_path,monkeypatch):
    repo,config,payload=fixture(tmp_path,monkeypatch)
    original=dict(key=R.KEY,method='PR_DF',status='HELD_WITH_REASON',
        reason='IN_PROGRESS_OR_AMBIGUOUS_NO_DUPLICATE:df-stage',
        failure_class='TECHNICAL_INPUT_OR_TOOL_FAILURE',retry_protected=True,scientific_failure=False,
        configuration=dict(commit=R.COMMIT,path='candidate/CONFIGURATION.json'))
    alias=dict(original,key='current',reason='PRIOR_PHYSICAL_PREPARATION_FAILED_NO_AUTOMATIC_RETRY:'+R.KEY)
    c=object.__new__(C.Completion)
    c.settings={'exploratory_cost':True,'protected_stops_from':[R.STATE]}
    c.stop_requested=lambda:False
    monkeypatch.setattr(C,'ROOT',repo)
    monkeypatch.setattr(C,'value',lambda loc: {'records':{R.KEY:original}} if loc==R.STATE else config)
    monkeypatch.setattr(C,'physical_evaluation_contract',lambda config:config)
    assert c.saved_df_signal_repair(alias)['job_id']==R.JOB
    assert c.saved_df_signal_repair(original)['job_id']==R.JOB
    for changed in (dict(alias,scientific_failure=True),dict(alias,status='STOPPED'),
                    dict(alias,reason='STAGE_FAILED:DF_SIGNALS'),dict(original,reason='IN_PROGRESS_OR_AMBIGUOUS_NO_DUPLICATE:DF_SIGNALS')):
        assert c.saved_df_signal_repair(changed) is None
    c.stop_requested=lambda:True
    assert c.saved_df_signal_repair(alias) is None


def test_resume_adds_archive_objects_to_existing_delivery(tmp_path,monkeypatch):
    (tmp_path/'.rpe-central/releases/romutail-h4-coarse-3ea3427947').mkdir(parents=True)
    previous=dict(commit=R.COMMIT,objects={'old':'original bytes'})
    monkeypatch.setattr(R,'archived_delivery',lambda repo,candidate:{candidate:'new bytes'})
    assert R.needs_delivery(previous)
    extended=R.delivery_inputs(tmp_path,previous)
    assert extended['objects']==previous['objects']
    assert 'archived' not in previous
    assert set(extended['archived'])==set(R.ARCHIVED_SIGNALS)|set(R.ARCHIVED_PLANS)
    assert not R.needs_delivery(extended)


def test_archived_plan_repair_keeps_new_owner_and_science_holds(tmp_path,monkeypatch):
    key,commit=next(iter(R.ARCHIVED_PLANS.items()))
    config_ref=dict(commit=commit,path=str(Path(R.CANDIDATE).parent/key/'CONFIGURATION.json'))
    held=dict(key=key,method='PR_DF',status='HELD_WITH_REASON',configuration=config_ref,
              reason='IN_PROGRESS_OR_AMBIGUOUS_NO_DUPLICATE:df-plan',
              failure_class='TECHNICAL_INPUT_OR_TOOL_FAILURE',scientific_failure=False,retry_protected=True)
    c=object.__new__(C.Completion)
    c.directory=tmp_path
    c.settings=dict(exploratory_cost=True,protected_stops_from=[R.STATE])
    config={'id':'fixed'}
    monkeypatch.setattr(C,'value',lambda ref: {'records':{key:held}} if ref==R.STATE else config)
    monkeypatch.setattr(C,'physical_evaluation_contract',lambda document:document)
    monkeypatch.setattr(R,'archived_plan_evidence',lambda root,key:dict(key=key,configuration=config))
    assert c.archived_df_plan_repair(held)['key']==key
    assert c.archived_df_plan_repair(dict(held,scientific_failure=True)) is None
    d=tmp_path/'candidates'/key
    d.mkdir(parents=True)
    (d/'DF_SIGNALS.DISTRIBUTED.json').write_text('{}')
    assert c.archived_df_plan_repair(held) is None


def test_df_repair_invokes_metadata_only_and_refuses_existing_owner(tmp_path,monkeypatch):
    c=object.__new__(C.Completion)
    d=tmp_path/'repair';d.mkdir()
    monkeypatch.setattr(C,'ROOT',tmp_path)
    monkeypatch.setattr(C,'publish',lambda *a:'saved-commit')
    observed=[]
    def service(mode,args,d,tag=None):
        observed.append((mode,args))
        return {'status':'CARRIERS_READY'}
    c.service=service
    c.call=lambda *a,**kw:pytest.fail('scientific provider invoked')
    config={'rounds':[{'m':0}]}
    ref={'commit':'original','path':'CONFIGURATION.json'}
    plan={'rounds':[{'m':0,'decision':'REQUEST'}]}
    repair=dict(obtained={'0':{'commit':'raw','path':'m0.json'}},obtained_request=ref,
                result={'new_provider_calls':1},job_id='old')
    answer=c.df_signals(config,ref,d,None,plan=plan,bundles=[],saved_repair=repair)
    assert [mode for mode,args in observed]==['df-stage','df-bundle']
    assert observed[0][1]['obtained']==repair['obtained']
    assert answer['new_signal_calls']==0 and answer['reused_signal_job_id']=='old'
    (d/'DF_SIGNALS.STARTED.json').touch()
    with pytest.raises(C.Held,match='EXISTING_OWNER'):
        c.df_signals(config,ref,d,None,plan=plan,bundles=[],saved_repair=repair)
