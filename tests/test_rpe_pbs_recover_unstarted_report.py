"""Artificial handoff receipts only; no scientific execution."""
import hashlib
import json
import os
from pathlib import Path
import socket
import sqlite3
import subprocess
import sys
from types import SimpleNamespace

import pytest

sys.path[:0]=[str(Path(__file__).resolve().parents[1]/'scripts')]
import rpe_pbs_recover_unstarted_report as recovery
from trottertracks.rpe_q3_store import JobStore


def unstarted(part, queue, method, jid):
    job=part/'jobs'/method/jid;job.mkdir(parents=True)
    req=dict(method=method,request_id=jid,configuration_id='case',N_X=[1],N_Y=[2]);(job/'REQUEST.json').write_text(json.dumps(req))
    with sqlite3.connect(queue) as db:
        db.execute('INSERT INTO jobs(job_id,method,request,request_sha256,contract,state,enqueued_epoch,updated_epoch) VALUES (?,?,?,?,?,?,?,?)',
                   (jid,method,json.dumps(req),recovery.digest(req),'{}','QUEUED',1,1))
        db.execute('INSERT INTO events(job_id,event,epoch,detail) VALUES (?,?,?,?)',(jid,'RESERVE',1,'{}'))
    row=dict(method=method,configuration_id='case',job=str(job),status='UNKNOWN',reason='ADAPTER_EXIT_WITHOUT_OUTCOME',N_X=[1],N_Y=[2],vector=[1,2])
    return job, dict(stop_reason='UNKNOWN_RESULT',held=[row],
        trace=[dict(row,calls=0,answer_source='NEW_Q3_JOB')],by_configuration=[dict(allocations=[row])])


@pytest.fixture
def block(tmp_path):
    root=tmp_path/'namespace';part=root/'independent-search/parts'/('a'*20);part.mkdir(parents=True)
    (part/'OWNER.lock').touch()
    (part/'STOP_REQUESTED.json').write_text(json.dumps(dict(reason='PBS_BLOCK_HANDOFF',clock_id='compute:boot')))
    (part/'BLOCK_STATUS.json').write_text(json.dumps(dict(status='REQUIRES_RESUME_REVIEW',reasons=['UNKNOWN_RESULT'])))
    queue=part/'distributed/QUEUE.sqlite3';JobStore(queue)
    jid='b'*20;method='FULL_PF';job,entry=unstarted(part,queue,method,jid)
    report=dict(methods={method:entry})
    (part/'ROUND_RESULT.json').write_text(json.dumps(report));return root,part,job,queue,{method:jid}


def test_reviewed_unstarted_handoff_keeps_original_report_and_queue(block):
    root,part,job,queue,expected=block;original=(part/'ROUND_RESULT.json').read_bytes();inode=(part/'ROUND_RESULT.json').stat().st_ino
    got=recovery.recover(part,root,expected,clock='compute:boot')
    assert Path(got['archive']).read_bytes()==original and Path(got['archive']).stat().st_ino==inode
    assert not (part/'ROUND_RESULT.json').exists() and (part/'STOP_REQUESTED.json').is_file()
    assert (job/'REQUEST.json').is_file()
    with sqlite3.connect(queue) as db:assert db.execute('SELECT state,attempt_id FROM jobs').fetchall()==[('QUEUED',None)]


@pytest.mark.parametrize('mutation',['owned','execution_file','wrong_request','extra_event','scientific_stop','wrong_trace','other_hold','wrong_clock','active_elsewhere'])
def test_does_not_retire_protected_or_unproven_report(block,mutation):
    root,part,job,queue,expected=block;report=part/'ROUND_RESULT.json'
    if mutation=='owned':
        with sqlite3.connect(queue) as db:db.execute("UPDATE jobs SET attempt_id='old'")
    elif mutation=='active_elsewhere':
        with sqlite3.connect(queue) as db:db.execute("UPDATE jobs SET state='RUNNING'")
    elif mutation=='execution_file':(job/'PROCESS_RETURN.json').write_text('{}')
    elif mutation=='wrong_request':(job/'REQUEST.json').write_text('{}')
    elif mutation=='extra_event':
        with sqlite3.connect(queue) as db:db.execute("INSERT INTO events(job_id,event,epoch,detail) VALUES (?,?,?,?)",(job.name,'STARTING',2,'{}'))
    elif mutation=='scientific_stop':(root/'independent-search/STOP_REQUESTED.json').write_text('{}')
    elif mutation in ('wrong_trace','other_hold'):
        data=json.loads(report.read_bytes());entry=data['methods']['FULL_PF']
        if mutation=='wrong_trace':entry['trace'][0]['calls']=1
        else:entry['held'].append(dict(status='TECHNICAL_HOLD'))
        report.write_text(json.dumps(data))
    elif mutation=='wrong_clock':(part/'STOP_REQUESTED.json').write_text(json.dumps(dict(reason='PBS_BLOCK_HANDOFF',clock_id='wrong')))
    original=report.read_bytes()
    with pytest.raises((ValueError,KeyError)):recovery.recover(part,root,expected,clock='compute:boot')
    assert report.read_bytes()==original and not (part/'technical-stop-history').exists()


@pytest.fixture
def mixed_block(block):
    root,part,other,queue,_=block
    proof={'status':'PASS','configuration_id':'previous-case','calls':1,
           'MSE_upper':{'numerator':11,'denominator':128}}
    expected={'PR_DF':'c'*20,'TRUNCATED_PF':'d'*20}
    entries={}
    for method,jid in expected.items():
        job,result=unstarted(part,queue,method,jid)
        result['trace'].insert(0,proof)
        result['by_configuration'].append({'allocations':[proof]})
        result['resume_records']=[proof]
        entries[method]=result
    # An independent third stop must still be passed to the normal keeper.
    report=part/'ROUND_RESULT.json'
    document=json.loads(report.read_bytes())
    document.update(scope_owner={'fixed':True},report_phase='INTERMEDIATE')
    document['methods'].update(entries)
    report.write_text(json.dumps(document))
    (part/'BLOCK_STATUS.json').write_text(json.dumps(dict(status='RUNNING',host_id='pbs-h8-0')))
    return root,part,queue,expected,proof,document


def test_drained_release_recovers_two_methods_through_normal_keeper(mixed_block,monkeypatch):
    from trottertracks import rpe_pbs_offline as offline

    root,part,queue,expected,proof,document=mixed_block
    report=part/'ROUND_RESULT.json';original=report.read_bytes();inode=report.stat().st_ino
    with sqlite3.connect(queue) as db:
        queued=db.execute('SELECT * FROM jobs ORDER BY job_id').fetchall()
        events=db.execute('SELECT * FROM events ORDER BY sequence').fetchall()
    got=recovery.recover(part,root,expected,clock='compute:boot',release_host='pbs-h8-0')
    assert got['status']=='UNSTARTED_HANDOFF_METHODS_RECOVERED'
    assert got['jobs']==list(expected.values())
    assert Path(got['archive']).read_bytes()==original and Path(got['archive']).stat().st_ino==inode
    recovered=json.loads(report.read_bytes())
    assert recovered['scope_owner']==document['scope_owner']
    assert recovered['methods']['FULL_PF']==document['methods']['FULL_PF']
    for method in expected:
        result=recovered['methods'][method]
        assert result['stop_reason'] is None and result['held']==[]
        assert result['trace']==result['resume_records']==[proof]
        assert result['by_configuration']==[{'allocations':[]},{'allocations':[proof]}]
    with sqlite3.connect(queue) as db:
        assert db.execute('SELECT * FROM jobs ORDER BY job_id').fetchall()==queued
        assert db.execute('SELECT * FROM events ORDER BY sequence').fetchall()==events
    assert (part/'STOP_REQUESTED.json').is_file()

    keeper=object.__new__(offline.OfflineSearch)
    keeper.independent=True
    keeper.profile={'host_id':'pbs-h8-0','pbs':{}}
    keeper.plan={'round':{'hchain':True},'settings':{}}
    keeper.claim=None
    keeper.environment={}
    entry=Path(recovery.__file__).with_name('run_rpe_method_optimizer.py')
    keeper._entry=lambda:entry
    keeper._controller_command=lambda _:['python',str(entry)]
    keeper._recover_fixed_input_failure=lambda *_:None
    launches=[]
    keeper.popen=lambda command,**options:launches.append(command) or SimpleNamespace()
    monkeypatch.setattr(offline,'unit_members',lambda *_:[{'method':m} for m in document['methods']])
    monkeypatch.setattr(offline,'common_controller_root',lambda *_:None)
    monkeypatch.setattr(offline,'part_documents',lambda *_:({}, {'hchain':True,'executor':{'distributed':{}}}))
    assert keeper._start_part(part,{'id':part.name},batch=1)
    command,=launches
    assert [command[i+1] for i,x in enumerate(command) if x=='--pbs-held-method']==['FULL_PF']
    with sqlite3.connect(queue) as db:
        assert db.execute('SELECT * FROM jobs ORDER BY job_id').fetchall()==queued
        assert db.execute('SELECT * FROM events ORDER BY sequence').fetchall()==events


@pytest.mark.parametrize('obstacle',['other_running','target_hold','without_release'])
def test_mixed_report_preserves_all_holds_when_recovery_is_unsafe(mixed_block,obstacle):
    root,part,queue,expected,_,document=mixed_block
    report=part/'ROUND_RESULT.json'
    if obstacle=='other_running':
        # Even an unrelated active attempt prevents the drained recovery.
        with sqlite3.connect(queue) as db:
            db.execute("UPDATE jobs SET state='RUNNING', attempt_id='live' WHERE method='FULL_PF'")
    if obstacle=='target_hold':
        document['methods']['PR_DF']['execution_holds']=[{'configuration_id':'case','reason':'FIXED_INPUT'}]
        report.write_text(json.dumps(document))
    original=report.read_bytes()
    with pytest.raises(ValueError):
        recovery.recover(part,root,expected,clock='compute:boot',
                         release_host=None if obstacle=='without_release' else 'pbs-h8-0')
    assert report.read_bytes()==original and not (part/'technical-stop-history').exists()


def test_partial_report_publication_can_retry_after_archiving(mixed_block,monkeypatch):
    from trottertracks import rpe_q3_worker

    root,part,_,expected,_,_=mixed_block
    report=part/'ROUND_RESULT.json';original=report.read_bytes();inode=report.stat().st_ino

    def fail_publish(*_):
        raise OSError('artificial publication failure')

    with monkeypatch.context() as patch:
        patch.setattr(rpe_q3_worker,'atomic',fail_publish)
        with pytest.raises(OSError,match='artificial publication failure'):
            recovery.recover(part,root,expected,clock='compute:boot',release_host='pbs-h8-0')
    archived,=(part/'technical-stop-history').iterdir()
    assert archived.read_bytes()==report.read_bytes()==original
    got=recovery.recover(part,root,expected,clock='compute:boot',release_host='pbs-h8-0')
    assert Path(got['archive'])==archived and archived.stat().st_ino==inode


@pytest.mark.parametrize('changed', [None, 'active', 'archive'])
def test_partial_recovery_retry_verifies_the_original_and_published_report(mixed_block, changed):
    root,part,_,expected,_,_=mixed_block
    first=recovery.recover(part,root,expected,clock='compute:boot',release_host='pbs-h8-0')
    archived=Path(first['archive'])
    report=part/'ROUND_RESULT.json'
    if changed:
        path=report if changed=='active' else archived
        document=json.loads(path.read_bytes())
        document['scope_owner']={'different':True}
        path.write_text(json.dumps(document))
        with pytest.raises(ValueError,match='report.*differs'):
            recovery.recover(part,root,expected,clock='compute:boot',release_host='pbs-h8-0')
    else:
        published=report.stat().st_ino
        again=recovery.recover(part,root,expected,clock='compute:boot',release_host='pbs-h8-0')
        assert again==dict(first,status='UNSTARTED_HANDOFF_METHODS_ALREADY_RECOVERED')
        assert report.stat().st_ino==published


@pytest.mark.parametrize('swapped', [False, True])
def test_release_inventory_matches_both_drained_pbs_sessions(mixed_block,swapped):
    from rpe_pbs_file_assignment import encode

    root,part,_,expected,_,_=mixed_block
    hosts=['pbs-h8-0','pbs-h8-1']
    plan={'round':{'executor':{'distributed':{'pbs':{'workers':[{'host_id':h} for h in hosts]}}}},
          'packages':[{'id':part.name,'methods':['FULL_PF',*expected]}]}
    sha=hashlib.sha256(encode(plan)).hexdigest()
    plan_path=root/'offline-plans'/(sha+'.json');plan_path.parent.mkdir()
    plan_path.write_bytes(encode(plan))
    sessions={}
    update={'worker_source':'1'*40,'worker_root':'/fixed/release'}
    for index,host in enumerate(hosts):
        token=str(index)*32
        directory=root/'allocations'/token;directory.mkdir(parents=True)
        start={'job_id':str(index+100),'epoch':10}
        end={'reason':'WORKER_EXIT','returncode':0,'epoch':20}
        control={'stop':True,'release_when_idle':True,'transport_release_update':update}
        for filename,record in (
            ('SESSION_START.json',start),('SESSION_END.json',end),('CONTROL.json',control),
            ('STATE.json',{'job_id':start['job_id'],'hostname':socket.gethostname(),'clock_id':'compute:boot'}),
            ('PROFILE.json',{'host_id':host,'pbs':{'offline_plan':{'path':str(plan_path)}}}),
        ):
            (directory/filename).write_text(json.dumps(record))
        sessions[host]={'session':token,'session_start':start,'session_end':end,'control':control}
    if swapped:
        peer=root/'allocations'/sessions[hosts[1]]['session']/'SESSION_END.json'
        peer.write_text(json.dumps({'reason':'WORKER_ERROR','returncode':1,'epoch':20}))
    inventory={'status':'PASS','namespace':root.name,'plan_sha256':sha,'sessions':sessions,
               'packages':{part.name:{'unresolved':[]}}}
    inventory_path=root/'inventory.json'
    inventory_path.write_text(json.dumps(inventory))
    nodefile=root/'pbs-nodes'
    nodefile.write_text(socket.gethostname()+'\n')
    env=dict(os.environ,PBS_JOBID='100',PBS_NODEFILE=str(nodefile))
    env.pop('PYTHONPATH',None)
    command=[sys.executable,'-B',str(Path(recovery.__file__).resolve()),str(plan_path),part.name,
             sessions[hosts[0]]['session'],json.dumps(expected),'--release-inventory',str(inventory_path),'--apply']
    result=subprocess.run(command,cwd=root,env=env,capture_output=True,text=True,timeout=10)
    if swapped:
        assert result.returncode and 'session evidence changed' in result.stderr
        assert not (part/'technical-stop-history').exists()
    else:
        assert result.returncode==0,result.stderr
        assert json.loads(result.stdout)['status']=='UNSTARTED_HANDOFF_METHODS_RECOVERED'
        assert (part/'technical-stop-history').is_dir()
