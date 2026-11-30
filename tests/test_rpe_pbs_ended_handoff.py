import json
import sqlite3
from pathlib import Path

import pytest

from trottertracks import rpe_pbs_ended_handoff as H
from trottertracks.rpe_method_optimizer import FAIL
from trottertracks.rpe_search_continuation import verify_prior_q3_holds


def put(path, doc):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc))


def fixture(tmp):
    parent, snapshot = tmp/'parent', tmp/'snapshot'
    part = snapshot/'package'
    problem = dict(problem={'system':'ARTIFICIAL'},rpe={},target={},accuracy={})
    round_ = dict(methods=['PR_DF'],max_new_q3_per_method={'PR_DF':'UNLIMITED'},
                  search_overrides={'requested_widths':{'PR_DF':[1]}},executor={})
    plan = dict(schema='RPE_PBS_OFFLINE_PLAN_V2',settings={'mode':'independent'},problem=problem,
                round=round_,parts=[dict(id='package',method='PR_DF',axis='width',value=1,
                    owner='pbs',q3_budget='UNLIMITED',preparation_budgets={})])
    for path, value in [('RUN_LINEAGE.json',{'retained_pbs_job_id':'1.PBS'}),
                        ('distributed/pbs/STATE.json',{'allocations':{'a':{'observed':{'job_id':'1.PBS'}}}}),
                        ('LAUNCH.json',{'invocation_id':'old'}),('EXIT.json',{'invocation_id':'old'}),
                        ('PBS_PARTITION_PLAN.json',plan)]:put(parent/path,value)
    qstat=tmp/'qstat.txt';qstat.write_text('Job Id: 1.PBS\n    job_state = F\n')
    for name,value in [('ROUND.json',round_),('PROBLEM.json',problem),('FIXED_INPUTS.json',{'problem':problem})]:
        put(part/name,value)
    (part/'distributed').mkdir()
    with sqlite3.connect(part/'distributed/QUEUE.sqlite3') as db:
        db.execute('CREATE TABLE jobs(job_id TEXT, method TEXT, request TEXT, request_sha256 TEXT, '
                   'attempt_id TEXT, host_id TEXT, state TEXT, detail TEXT, completion_sha256 TEXT)')
        for jid,method,state in [('a'*20,'PR_DF','ACCEPTED'),('b'*20,'PR_DF','RUNNING'),
                                 ('prep-'+'c'*24,'PREPARATION:signal','ACCEPTED')]:
            request=dict(request_id=jid,method=method,configuration_id='candidate',N_X=[1],N_Y=[1],
                         route={'kind':'artificial'},expected={})
            detail={'outcome_status':'PREPARATION_FAILED'} if method.startswith('PREPARATION') else {}
            db.execute('INSERT INTO jobs VALUES(?,?,?,?,?,?,?,?,?)',(jid,method,json.dumps(request),H.digest(request),
                       'attempt','local',state,json.dumps(detail),'complete' if state=='ACCEPTED' else None))
            job=part/'jobs'/method.replace(':','-')/jid
            put(job/'REQUEST.json',request);put(job/'LAUNCH.json',{'host_id':'local','attempt_id':'attempt'})
            if method.startswith('PREPARATION'):
                put(job/'OUTCOME.json',{'status':'PREPARATION_FAILED','request_sha256':H.digest(request),'artifacts':{}})
                put(job/'PROCESS_RETURN.json',{'returncode':2})
            elif state=='ACCEPTED':
                put(job/'OUTCOME.json',dict(request_id=jid,status=FAIL,MSE_lower=2,MSE_upper=3,
                     identity=dict(configuration_id='candidate',allocation=[{'m':0,'N_X':1,'N_Y':1}],contract_matches=True)))
                put(job/'PROCESS_RETURN.json',{'returncode':0})
            else:
                worker=part/'worker'/jid/'attempt'
                put(worker/'ASSIGNMENT.json',dict(job_id=jid,attempt_id='attempt',request_sha256=H.digest(request)))
                put(worker/'WORKER_STATE.json',{'state':'UNKNOWN'})
    return parent,snapshot,qstat,problem


def test_read_only_legacy_pbs_snapshot_keeps_unknown_and_failed_owners(tmp_path):
    parent,snapshot,qstat,problem=fixture(tmp_path)
    original_db=(snapshot/'package/distributed/QUEUE.sqlite3').read_bytes()
    out=tmp_path/'isolated'/'offline-history'
    result=H.prepare_history(parent,snapshot,qstat,out,problem)
    assert result['completed_q3']==1 and result['failed_preparation']==1
    assert (out/'jobs/PR_DF'/('a'*20)/'OUTCOME.json').is_file()
    assert not (out/'jobs/PR_DF'/('b'*20)/'OUTCOME.json').exists()
    assert original_db==(snapshot/'package/distributed/QUEUE.sqlite3').read_bytes()
    spec={'methods':['PR_DF'],'executor':result}
    holds=verify_prior_q3_holds(tmp_path,tmp_path/'new',problem,spec)
    assert len(holds)==1 and next(iter(holds.values()))['reason']=='ENDED_PBS_ATTEMPT_UNKNOWN_NO_RETRY'
    assert len(H.prior_failed_preparations(result['prior_run_dirs'],problem))==1
    with pytest.raises(ValueError,match='retry authorization'):
        H.verify_unknown_q3(out,dict(result['prior_q3_holds'][0],replay_exact=True),problem)
    qstat.write_text('Job Id: 1.PBS\n    job_state = R\n')
    with pytest.raises(ValueError,match='not positively ended'):
        H.prior_failed_preparations(result['prior_run_dirs'],problem)


def test_ended_pbs_route_relocation_keeps_exact_scientific_binding(tmp_path):
    from types import SimpleNamespace
    from trottertracks.rpe_method_optimizer import Executor
    parent=tmp_path/'offline-history';job=parent/'jobs/PR_DF'/('a'*20)
    cid='candidate';entry={'configuration':{'commit':'a','path':'cfg'},'signal_packet':{'commit':'b','path':'sig'},
                           'binding_id':'binding','total_configuration_id':'total'}
    route=dict(kind='prdf_d2_common_entry',view_commit='view-source',view='/old/view',interpreter='/old/python',
               configurations={cid:entry},contract_template={'commit':'c','path':'contract'})
    expected={'configuration_id':cid,'binding_id':'binding'}
    request=dict(configuration_id=cid,route=route,expected=expected)
    local=dict(route,view='/new/view',interpreter='/new/python')
    view=SimpleNamespace(route=lambda _:local,expected_for=lambda *_:expected,retired_pbs_history_roots={parent})
    view.prior_route_fields=lambda route,cid:Executor.prior_route_fields(view,route,cid)
    assert Executor.same_route(view,job,cid,request=request)
    view.retired_pbs_history_roots=set()
    assert not Executor.same_route(view,job,cid,request=request)
    view.retired_pbs_history_roots={parent}
    local['view_commit']='different'
    assert not Executor.same_route(view,job,cid,request=request)
    local['view_commit']='view-source';local['configurations']={cid:dict(entry,binding_id='different')}
    assert not Executor.same_route(view,job,cid,request=request)
