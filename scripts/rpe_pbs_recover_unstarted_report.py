"""Recover reviewed unstarted reservations in a PBS handoff.

Run inside the existing allocation. Keep the original report, queue, requests,
raw results and temporary handoff marker. The ordinary keeper resumes the block.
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

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from trottertracks.rpe_pbs_ledger import ledger_path


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    require(path.is_file() and not path.is_symlink(), 'Missing/nonregular record: '+str(path))
    return json.loads(path.read_bytes())


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),default=str).encode()).hexdigest()


def recover(part, root, expected, *, clock, release_host=None):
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
        protected_stops=(
            root/'STOP_REQUESTED.json',root/'independent-search/STOP_REQUESTED.json',
            part/'SEARCH_TERMINATION.json',part/'STOP.json',part/'STOP')
        require(not any(p.exists() or p.is_symlink() for p in protected_stops), 'Scientific or RUN STOP remains')
        handoff=read(part/'STOP_REQUESTED.json')
        require(handoff.get('reason')=='PBS_BLOCK_HANDOFF' and handoff.get('clock_id')==clock,
                'Not the current allocation clock handoff')
        block=read(part/'BLOCK_STATUS.json')
        report=part/'ROUND_RESULT.json'
        require(report.is_file() and not report.is_symlink(),'Missing original block report')
        raw=report.read_bytes()
        active=json.loads(raw)
        retain_report=release_host is not None
        marker=active.get('unstarted_handoff_recovery') if retain_report else None
        already_applied=isinstance(marker,dict) and marker.get('jobs')==expected
        archive_dir=part/'technical-stop-history'
        require(not archive_dir.is_symlink(),'Noncanonical archive')
        original=raw
        if already_applied:
            sha=marker.get('original_sha256')
            require(isinstance(sha,str) and re.fullmatch(r'[0-9a-f]{64}',sha),'Invalid original report identity')
            archive=archive_dir/('ROUND.unstarted-handoff-'+sha+'.json')
            require(archive.is_file() and not archive.is_symlink(),'Original report archive unavailable')
            original=archive.read_bytes()
            require(hashlib.sha256(original).hexdigest()==sha,'Original report archive differs')
        document=json.loads(original) if already_applied else active
        methods=document['methods']
        selected=set(expected)
        require(bool(selected) and (selected <= methods.keys() if release_host else selected == methods.keys()),
                'Report methods differ from reviewed methods')
        if release_host:
            reasons=sorted({r['stop_reason'] for r in methods.values() if r.get('stop_reason')})
            require((block.get('status')=='RUNNING' and block.get('host_id')==release_host)
                    or (block.get('status')=='REQUIRES_RESUME_REVIEW' and block.get('reasons')==reasons),
                    'Block differs from the ended release or its review condition')
        else:
            require(block.get('status')=='REQUIRES_RESUME_REVIEW' and block.get('reasons')==['UNKNOWN_RESULT'],
                    'Block has a different review condition')
        dbpath=ledger_path(part, write=False)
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
                if retain_report:
                    require(not any(r.get('configuration_id')==request['configuration_id'] or r.get('job')==str(job)
                                    for r in result.get('execution_holds',[])),
                            'Candidate also has a saved execution hold')
                    # The accepted results and unrelated allocations still
                    # belong to this report. Retire only the proven false
                    # answer and its derived method stop.
                    result['stop_reason']=None
                    result['held']=[]
                    result['trace']=[r for r in result['trace'] if r is not trace[0]]
                    for configuration in result['by_configuration']:
                        if 'allocations' in configuration:
                            configuration['allocations']=[r for r in configuration['allocations']
                                                          if r is not allocations[0]]
                checked.append(jid)
        # Under OWNER.lock, keep the byte-identical report before retiring its
        # active name. Do not modify any ledger or stop marker. A crash before
        # unlink leaves the original report active and a safe duplicate.
        require(report.read_bytes()==raw and read(part/'STOP_REQUESTED.json')==handoff
                and read(part/'BLOCK_STATUS.json')==block,'Reviewed records changed')
        require(not any(p.exists() or p.is_symlink() for p in protected_stops), 'Scientific or RUN STOP remains')
        sha=hashlib.sha256(original).hexdigest()
        archive=archive_dir/('ROUND.unstarted-handoff-'+sha+'.json')
        if retain_report:
            document['unstarted_handoff_recovery']={'jobs':expected,'original_sha256':sha}
        if already_applied:
            require(document==active,'Active report differs from the recovered report')
            return dict(status='UNSTARTED_HANDOFF_METHODS_ALREADY_RECOVERED',jobs=checked,archive=str(archive))
        archive_dir.mkdir(exist_ok=True)
        if not archive.exists():os.link(report,archive)
        require(not archive.is_symlink() and archive.read_bytes()==original,'Archive differs from original')
        # Make the archival link durable before replacing the active view.
        for directory in (archive_dir,part):
            descriptor=os.open(directory,os.O_RDONLY)
            try:
                os.fsync(descriptor)
            finally:
                os.close(descriptor)
        if retain_report:
            from trottertracks.rpe_q3_worker import atomic
            atomic(report,document)
        else:
            report.unlink()
        return dict(status='UNSTARTED_HANDOFF_METHODS_RECOVERED' if retain_report else 'UNSTARTED_HANDOFF_REPORT_ARCHIVED',
                    jobs=checked,archive=str(archive))


def verify_release_inventory(plan_path, plan, root, inventory, token, host):
    """Match the ordinary release inventory to every predecessor on disk."""
    from rpe_pbs_file_assignment import check_interrupted_inventory, plan_hosts, validate_release_update

    previous={key: row['session'] for key,row in inventory['sessions'].items()}
    require(set(previous)==set(plan_hosts(plan)) and previous.get(host)==token
            and len(set(previous.values()))==len(previous), 'Release inventory names a different fleet')
    check_interrupted_inventory(inventory,plan,root,previous,release_update=True)
    require(plan_path==root/'offline-plans'/(inventory['plan_sha256']+'.json'),
            'Drained release does not identify the fixed plan path')
    update=inventory['sessions'][host]['control']['transport_release_update']
    validate_release_update(update)
    require(not update.get('keep_running_attempts'), 'Scoped recovery requires a drained release')
    for key, prior in previous.items():
        require(re.fullmatch(r'[0-9a-f]{32}',prior),'Invalid inventory session token')
        directory=root/'allocations'/prior
        require(directory.resolve()==directory,'Noncanonical predecessor session')
        saved=inventory['sessions'][key]
        control=read(directory/'CONTROL.json')
        require(control==saved['control'] and control.get('stop') is True
                and control.get('transport_release_update')==update
                and read(directory/'SESSION_START.json')==saved['session_start']
                and read(directory/'SESSION_END.json')==saved['session_end']
                and read(directory/'PROFILE.json')['pbs']['offline_plan']['path']==str(plan_path),
                'Drained release session evidence changed')


def main():
    if hasattr(sys,'set_int_max_str_digits'):
        sys.set_int_max_str_digits(0)  # saved exact-integer report values
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('plan',type=Path);p.add_argument('part');p.add_argument('token');p.add_argument('expected')
    p.add_argument('--release-inventory',type=Path,
                   help='Ordinary final inventory of a drained release, required for a subset of methods')
    p.add_argument('--apply',action='store_true',required=True)
    a=p.parse_args();plan=a.plan.resolve();root=plan.parent.parent
    require(re.fullmatch(r'[0-9a-f]{32}',a.token) and re.fullmatch(r'[0-9a-f]{20}',a.part),'Invalid session/block')
    session=root/'allocations'/a.token;state=read(session/'STATE.json');start=read(session/'SESSION_START.json')
    profile=read(session/'PROFILE.json');job=os.environ.get('PBS_JOBID');host=socket.gethostname().split('.')[0].lower()
    require(job and start.get('job_id')==state.get('job_id')==job
            and state.get('hostname','').split('.')[0].lower()==host
            and host in {n.split('.')[0].lower() for n in Path(os.environ['PBS_NODEFILE']).read_text().split()}
            and profile['pbs']['offline_plan']['path']==str(plan),'Not the selected PBS reservation and plan')
    jobs=json.loads(a.expected);fixed=read(plan)
    release_host=None
    if a.release_inventory:
        release_host=profile['host_id']
        verify_release_inventory(plan,fixed,root,read(a.release_inventory),a.token,release_host)
    else:
        require(state.get('ready') is True and state.get('independent_active') is False
                and not (session/'SESSION_END.json').exists() and not (session/'CONTROL.json').exists(),
                'Not the live idle selected PBS session')
    methods=next((set(x['methods']) for x in fixed['packages'] if x['id']==a.part),set())
    require(bool(jobs) and (set(jobs)<=methods if release_host else set(jobs)==methods),'Block not in fixed plan')
    print(json.dumps(recover(root/'independent-search/parts'/a.part,root,jobs,clock=state['clock_id'],
                             release_host=release_host)))


if __name__=='__main__':main()
