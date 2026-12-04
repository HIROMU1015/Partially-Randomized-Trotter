"""Artificial handoff receipts only; no scientific execution."""
import json
from pathlib import Path
import sqlite3
import sys

import pytest

sys.path[:0]=[str(Path(__file__).resolve().parents[1]/'scripts')]
import rpe_pbs_recover_unstarted_report as recovery
from trottertracks.rpe_q3_store import JobStore


@pytest.fixture
def block(tmp_path):
    root=tmp_path/'namespace';part=root/'independent-search/parts'/('a'*20);part.mkdir(parents=True)
    (part/'OWNER.lock').touch()
    (part/'STOP_REQUESTED.json').write_text(json.dumps(dict(reason='PBS_BLOCK_HANDOFF',clock_id='compute:boot')))
    (part/'BLOCK_STATUS.json').write_text(json.dumps(dict(status='REQUIRES_RESUME_REVIEW',reasons=['UNKNOWN_RESULT'])))
    queue=part/'distributed/QUEUE.sqlite3';JobStore(queue)
    jid='b'*20;method='FULL_PF';job=part/'jobs'/method/jid;job.mkdir(parents=True)
    req=dict(method=method,request_id=jid,configuration_id='case',N_X=[1],N_Y=[2]);(job/'REQUEST.json').write_text(json.dumps(req))
    with sqlite3.connect(queue) as db:
        db.execute('INSERT INTO jobs(job_id,method,request,request_sha256,contract,state,enqueued_epoch,updated_epoch) VALUES (?,?,?,?,?,?,?,?)',
                   (jid,method,json.dumps(req),recovery.digest(req),'{}','QUEUED',1,1))
        db.execute('INSERT INTO events(job_id,event,epoch,detail) VALUES (?,?,?,?)',(jid,'RESERVE',1,'{}'))
    row=dict(method=method,configuration_id='case',job=str(job),status='UNKNOWN',reason='ADAPTER_EXIT_WITHOUT_OUTCOME',N_X=[1],N_Y=[2],vector=[1,2])
    report=dict(methods={method:dict(stop_reason='UNKNOWN_RESULT',held=[row],trace=[dict(row,calls=0,answer_source='NEW_Q3_JOB')],by_configuration=[dict(allocations=[row])])})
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
