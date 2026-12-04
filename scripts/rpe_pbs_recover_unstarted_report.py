"""Resume a reviewed PBS block whose only UNKNOWNs are unstarted reservations.

Run inside the existing allocation. Keep the original report, queue, requests,
raw results and temporary handoff marker; the ordinary keeper resumes the block.
"""
import argparse
from contextlib import closing
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import socket
import sqlite3
import sys
import time


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    require(path.is_file() and not path.is_symlink(), 'Missing/nonregular record: '+str(path))
    return json.loads(path.read_bytes())


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),default=str).encode()).hexdigest()


def recover(part, root, expected, *, clock):
    """Require exact unstarted owners, not a failed scientific result or STOP."""
    part,root=Path(part),Path(root)
    require(part.resolve()==part and part.parent==root/'independent-search/parts', 'Wrong PBS block')
    lock_path=part/'OWNER.lock'
    require(lock_path.is_file() and not lock_path.is_symlink(),'Missing original OWNER lock')
    with lock_path.open('rb') as lock:
        deadline=time.monotonic()+15
        while True:
            try:
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic()>=deadline:raise ValueError('Block still owned by a live controller')
                time.sleep(.1)
        require(not any(p.exists() or p.is_symlink() for p in (
            root/'STOP_REQUESTED.json',root/'independent-search/STOP_REQUESTED.json',
            part/'SEARCH_TERMINATION.json',part/'STOP.json',part/'STOP')), 'Scientific or RUN STOP remains')
        handoff=read(part/'STOP_REQUESTED.json')
        require(handoff.get('reason')=='PBS_BLOCK_HANDOFF' and handoff.get('clock_id')==clock,
                'Not the current allocation clock handoff')
        block=read(part/'BLOCK_STATUS.json')
        require(block.get('status')=='REQUIRES_RESUME_REVIEW' and block.get('reasons')==['UNKNOWN_RESULT'],
                'Block has a different review condition')
        report=part/'ROUND_RESULT.json'
        require(report.is_file() and not report.is_symlink(),'Missing original block report')
        raw=report.read_bytes();methods=json.loads(raw)['methods']
        require(bool(expected) and set(methods)==set(expected),'Report methods differ from reviewed methods')
        dbpath=part/'distributed/QUEUE.sqlite3'
        require(dbpath.resolve()==dbpath and dbpath.is_file(),'Missing exact queue')
        checked=[]
        with closing(sqlite3.connect(dbpath.as_uri()+'?mode=ro',uri=True,timeout=2)) as db:
            db.row_factory=sqlite3.Row
            db.execute('BEGIN')
            require(not db.execute("SELECT 1 FROM jobs WHERE state NOT IN ('QUEUED','ACCEPTED','CANCELLED') LIMIT 1").fetchone(),
                    'Unsettled attempt remains in block')
            for method,jid in sorted(expected.items()):
                require(re.fullmatch(r'[A-Z_]+',method) and re.fullmatch(r'[0-9a-f]{20}',jid),'Invalid reviewed identity')
                result=methods[method];job=part/'jobs'/method/jid
                require(result.get('stop_reason')=='UNKNOWN_RESULT','Report has a different stop')
                row=db.execute('SELECT * FROM jobs WHERE job_id=? AND method=?',(jid,method)).fetchone()
                require(row is not None and row['state']=='QUEUED' and json.loads(row['detail'])=={}
                        and all(row[k] is None for k in ('host_id','attempt_id','assigned_epoch','started_epoch',
                            'completed_epoch','adopted_epoch','completion_sha256')),'Candidate has an owner or result')
                require([r[0] for r in db.execute('SELECT event FROM events WHERE job_id=? ORDER BY sequence',(jid,))]==['RESERVE'],
                        'Candidate has more than its original reservation')
                require(job.resolve()==job and job.is_dir() and {p.name for p in job.iterdir()}=={'REQUEST.json'}
                        and not any(p.exists() or p.is_symlink() for p in (part/'worker'/jid,part/'distributed/transfers'/jid)),
                        'Candidate has execution/evidence files')
                request=read(job/'REQUEST.json')
                require(request==json.loads(row['request']) and digest(request)==row['request_sha256']
                        and (request['method'],request['request_id'])==(method,jid),'Request identity differs')
                def matches(r):
                    return (r.get('status')=='UNKNOWN' and r.get('reason')=='ADAPTER_EXIT_WITHOUT_OUTCOME'
                            and r.get('job')==str(job) and r.get('method')==method
                            and all(r.get(k)==request[k] for k in ('configuration_id','N_X','N_Y'))
                            and r.get('vector')==[v for xy in zip(request['N_X'],request['N_Y']) for v in xy])
                held=result.get('held',[])
                trace=[r for r in result.get('trace',[]) if r.get('status')=='UNKNOWN']
                allocations=[r for c in result.get('by_configuration',[]) for r in c.get('allocations',[]) if r.get('status')=='UNKNOWN']
                require(len(held)==len(trace)==len(allocations)==1 and all(matches(r) for r in (*held,*trace,*allocations))
                        and trace[0].get('calls')==0 and trace[0].get('answer_source')=='NEW_Q3_JOB',
                        'Report is not solely the reviewed unstarted UNKNOWN')
                checked.append(jid)
        # Under OWNER.lock, keep the byte-identical report before retiring its
        # active name. Do not modify any ledger or stop marker. A crash before
        # unlink leaves the original report active and a safe duplicate.
        require(report.read_bytes()==raw and read(part/'STOP_REQUESTED.json')==handoff
                and read(part/'BLOCK_STATUS.json')==block,'Reviewed records changed')
        archive_dir=part/'technical-stop-history'
        require(not archive_dir.is_symlink(),'Noncanonical archive')
        archive_dir.mkdir(exist_ok=True)
        archive=archive_dir/('ROUND.unstarted-handoff-'+hashlib.sha256(raw).hexdigest()+'.json')
        if not archive.exists():os.link(report,archive)
        require(not archive.is_symlink() and archive.read_bytes()==raw,'Archive differs from original')
        report.unlink()
        return dict(status='UNSTARTED_HANDOFF_REPORT_ARCHIVED',jobs=checked,archive=str(archive))


def main():
    if hasattr(sys,'set_int_max_str_digits'):
        sys.set_int_max_str_digits(0)  # saved exact-integer report values
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('plan',type=Path);p.add_argument('part');p.add_argument('token');p.add_argument('expected')
    p.add_argument('--apply',action='store_true',required=True)
    a=p.parse_args();plan=a.plan;root=plan.parent.parent
    require(re.fullmatch(r'[0-9a-f]{32}',a.token) and re.fullmatch(r'[0-9a-f]{20}',a.part),'Invalid session/block')
    session=root/'allocations'/a.token;state=read(session/'STATE.json');start=read(session/'SESSION_START.json')
    profile=read(session/'PROFILE.json');job=os.environ.get('PBS_JOBID');host=socket.gethostname().split('.')[0].lower()
    require(job and start.get('job_id')==state.get('job_id')==job and state.get('ready') is True
            and state.get('independent_active') is False and not (session/'SESSION_END.json').exists()
            and not (session/'CONTROL.json').exists() and state.get('hostname','').split('.')[0].lower()==host
            and host in {n.split('.')[0].lower() for n in Path(os.environ['PBS_NODEFILE']).read_text().split()}
            and profile['pbs']['offline_plan']['path']==str(plan),'Not the live idle selected PBS session')
    jobs=json.loads(a.expected)
    require(any(x['id']==a.part and set(x['methods'])==set(jobs) for x in read(plan)['packages']),'Block not in fixed plan')
    print(json.dumps(recover(root/'independent-search/parts'/a.part,root,jobs,clock=state['clock_id'])))


if __name__=='__main__':main()
