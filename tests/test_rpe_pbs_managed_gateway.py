"""Ordinary managed reservations: no real PBS submission or scientific work."""
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
import rpe_pbs_gateway as G
import rpe_pbs_pilot as P
from build_rpe_pbs_independent_gateway import build


@pytest.fixture
def scheduler(monkeypatch):
    jobs, submissions, deletions = {}, [], []
    original = subprocess.run
    def run(cmd, *args, **kwargs):
        if cmd[0] == '/opt/pbs/bin/qsub':
            directory = Path(cmd[1]).parent
            job = f'{len(submissions)+1}.prism'
            submissions.append(directory)
            jobs[job] = dict(Job_Name='RPE'+directory.name[:12], job_state='Q',
                             Resource_List=G.read(directory/'SPEC.json')['resources'],
                             resources_used={'walltime':'00:00:00'})
            return subprocess.CompletedProcess(cmd, 0, job, '')
        if cmd[0] == '/opt/pbs/bin/qdel':
            deletions.append(cmd[1]); jobs[cmd[1]]['job_state']='F'
            return subprocess.CompletedProcess(cmd,0,'','')
        return original(cmd,*args,**kwargs)
    monkeypatch.setattr(G,'qstat',lambda *ids:{k:v for k,v in jobs.items() if not ids or k in ids})
    monkeypatch.setattr(subprocess,'run',run)
    # The production gateway now forks qsub asynchronously. Keep the
    # synthetic scheduler in this process so no child can bypass the mock.
    monkeypatch.setattr(G,'submit_async',G.submit_once)
    return SimpleNamespace(jobs=jobs,submissions=submissions,deletions=deletions)


def spec(root, token, host, *, version='v1', resources=None, reason=None):
    return dict(token=token, profile=dict(host_id=host, work_dir=str(root/'workers'/host),
                    pbs=dict(worker_source=version)), resources=resources or dict(queue='workq',ncpus=16,mem='64gb',walltime='12:00:00'),
                python=sys.executable, transport_root=str(root/version), run_id=root.name, reason=reason or {})


def ensure(root, s):
    return G.handle(root,dict(action='ensure',spec=s))


def snapshot(root):
    return G.handle(root,dict(action='snapshot'))['allocations']


def test_standard_gateway_keeps_two_nodes_and_isolates_runs(tmp_path, scheduler):
    root=tmp_path/'run1'; other=tmp_path/'run2'
    a=spec(root,'session-a','pbs-h8-0'); b=spec(root,'session-b','pbs-h8-1')
    first=ensure(root,a); second=ensure(root,b)
    assert first['pilot'] != second['pilot']
    assert ensure(root,a)['existing'] and len(scheduler.submissions)==2
    assert len(scheduler.deletions)==0
    for directory in scheduler.submissions:
        assert '--serve' in (directory/'worker.pbs').read_text()
        assert 'run_rpe_pbs_worker.py' not in (directory/'worker.pbs').read_text()
        assert G.read(directory/'SPEC.json')['run_managed'] is True
    ensure(other,spec(other,'session-c','pbs-h8-0'))
    assert len(scheduler.submissions)==3
    assert len(snapshot(root))==2 and len(snapshot(other))==1
    assert {x['host_id'] for x in snapshot(root)}=={'pbs-h8-0','pbs-h8-1'}


def test_named_reservations_are_independent_of_runs_and_preserve_a_keeper_on_handoff(tmp_path, scheduler, monkeypatch):
    admin = tmp_path/P.RESERVED_NODES
    old, other, next_run = (tmp_path/name for name in ('h4', 'h8', 'h4-v2'))
    logical = 'pbs-0'
    reserve = dict(action='reserve_nodes', slots=['node-a','node-b'],
                   resources=spec(old,'old',logical)['resources'])
    reserved = G.handle(admin,reserve)
    assert set(reserved) == {'node-a','node-b'}
    assert all(row['owner'] is None and row['status']=='Q' for row in reserved.values())
    assert G.handle(admin,reserve) == reserved and len(scheduler.submissions)==2
    assert all('#PBS -l place=exclhost\n' in (path/'worker.pbs').read_text() for path in scheduler.submissions)
    with pytest.raises(ValueError,match='different fixed resources'):
        G.handle(admin,dict(reserve,slots=['new','node-b'],resources=dict(reserve['resources'],ncpus=32)))
    assert len(scheduler.submissions)==2

    def named(root, token, slot):
        return dict(spec(root,token,logical),managed_reservation=dict(slot=slot,minimum_remaining_seconds=300))

    first = named(old,'old','node-a')

    def interrupt_binding(path, value):
        if path == old/'allocations'/'old'/'PILOT.json':
            raise OSError('interrupted attachment')
        G.atomic(path, value)

    with monkeypatch.context() as interrupted:
        interrupted.setattr(P, 'atomic', interrupt_binding)
        with pytest.raises(OSError,match='interrupted attachment'):
            ensure(old,first)
    with pytest.raises(ValueError,match='another run'):
        ensure(other,named(other,'conflict','node-a'))
    assert ensure(old,first)['pilot'] == reserved['node-a']['token']
    assert ensure(old,first)['existing']
    assert ensure(other,named(other,'other','node-b'))['pilot'] == reserved['node-b']['token']
    with pytest.raises(ValueError,match='another run'):
        G.handle(admin,dict(action='release_reserved_node',slot='node-a'))
    G.handle(old,dict(action='delete',token='old'))
    assert not scheduler.deletions  # Stop while still queued retains the standby node.

    scheduler.jobs['1.prism']['job_state']='R'
    assert ensure(old,named(old,'resumed','node-a'))['pilot'] == reserved['node-a']['token']
    generation = scheduler.submissions[0]
    pool = P.reserved_node_pool(old,'node-a')
    original = P.claim(pool,generation,'1.prism')
    assert original == old/'allocations'/'resumed'
    handoff = dict(namespace=old.name, session='resumed', job_id='1.prism',
                   pilot_token=reserved['node-a']['token'], minimum_remaining_seconds=300)
    newer = dict(spec(next_run,'next',logical,version='v2'),managed_handoff=handoff)
    with pytest.raises(ValueError,match='has not drained'):
        ensure(next_run,newer)
    G.handle(old,dict(action='delete',token='resumed'))
    P.end(original,'WORKER_EXIT',returncode=0)
    assert ensure(next_run,newer)['pilot'] == reserved['node-a']['token']
    assert P.claim(pool,generation,'1.prism') == next_run/'allocations'/'next'
    assert snapshot(next_run)[0]['job_id'] == '1.prism'
    assert snapshot(next_run)[0]['host_id'] == logical
    assert snapshot(next_run)[0]['named_reservation'] == 'node-a'
    status = G.handle(admin,dict(action='reserved_nodes_status'))
    assert status['node-a']['owner'] == next_run.name and status['node-b']['owner'] == other.name
    assert len(scheduler.submissions)==2 and not scheduler.deletions


@pytest.mark.parametrize('first_has_null', [False, True])
def test_named_reservation_reuses_omitted_or_null_walltime(tmp_path, scheduler, first_has_null):
    admin = tmp_path/P.RESERVED_NODES
    without_walltime = dict(queue='workq', ncpus=96, mem='350gb')
    null_walltime = dict(without_walltime, walltime=None)
    initial, retry = (null_walltime, without_walltime) if first_has_null else (without_walltime, null_walltime)
    first = dict(action='reserve_nodes', slots=['standby'], resources=initial)
    reserved = G.handle(admin, first)

    assert G.handle(admin, dict(first, resources=retry)) == reserved
    assert len(scheduler.submissions) == 1
    assert '#PBS -l walltime=' not in (scheduler.submissions[0]/'worker.pbs').read_text()
    timed = dict(first, resources=dict(without_walltime, walltime='48:00:00'))
    with pytest.raises(ValueError, match='different fixed resources'):
        G.handle(admin, timed)
    assert len(scheduler.submissions) == 1


def test_named_reservation_never_falls_back_to_a_new_submission(tmp_path, scheduler):
    admin = tmp_path/P.RESERVED_NODES
    root = tmp_path/'run'
    request = spec(root,'first','pbs-0')
    allocation = dict(request,managed_reservation=dict(slot='standby',minimum_remaining_seconds=300))
    with pytest.raises(ValueError,match='has not been requested'):
        ensure(root,allocation)
    assert not scheduler.submissions
    G.handle(admin,dict(action='reserve_nodes',slots=['standby'],resources=request['resources']))
    scheduler.jobs['1.prism']['job_state'] = 'R'
    scheduler.jobs['1.prism']['resources_used'] = {'walltime':'11:59:00'}
    with pytest.raises(ValueError,match='remaining walltime'):
        ensure(root,allocation)
    status = G.handle(admin,dict(action='reserved_nodes_status'))
    assert status['standby']['owner'] is None
    scheduler.jobs['1.prism']['job_state'] = 'F'
    with pytest.raises(ValueError,match='unavailable'):
        ensure(root,allocation)
    assert len(scheduler.submissions)==1


def test_named_reconnect_preserves_ownership_and_recovers_stopped_intent(tmp_path,scheduler,monkeypatch):
    admin, root = tmp_path/P.RESERVED_NODES, tmp_path/'run'
    host = 'pbs-0'
    first = spec(root,'first',host)
    G.handle(admin,dict(action='reserve_nodes',slots=['standby'],resources=first['resources']))
    reservation = dict(slot='standby',minimum_remaining_seconds=30)
    first['managed_reservation'] = reservation
    ensure(root,first)
    G.handle(root,dict(action='delete',token='first'))
    second = dict(spec(root,'second',host),managed_reservation=reservation)
    third = dict(spec(root,'third',host),managed_reservation=reservation)

    def interrupt(path,value):
        if path == root/'allocations'/'second'/'PILOT.json':
            raise OSError('lost attachment')
        G.atomic(path,value)

    with monkeypatch.context() as interrupted:
        interrupted.setattr(P,'atomic',interrupt)
        with pytest.raises(OSError,match='lost attachment'):
            ensure(root,second)
    with pytest.raises(ValueError,match='still being reconciled'):
        ensure(root,third)
    G.handle(root,dict(action='exchange',controls={'second':dict(stop=True)}))
    assert ensure(root,second)['stopped_before_registration']
    assert ensure(root,third)['pilot'] == ensure(root,first)['pilot']
    assert ensure(root,second)['stopped_before_registration']
    scheduler.jobs['1.prism']['job_state']='R'
    pool = P.reserved_node_pool(root,'standby')
    assert P.claim(pool,scheduler.submissions[0],'1.prism') == root/'allocations'/'third'
    assert not (root/'allocations'/'second'/'SESSION_START.json').exists()
    assert len(scheduler.submissions)==1 and not scheduler.deletions


def test_named_controller_retires_stopped_unregistered_intent(tmp_path):
    from trottertracks.rpe_pbs import PbsManager
    manager = object.__new__(PbsManager)
    manager.state = dict(allocations={'stopped':dict(status='INTENT')})
    manager.gateway = SimpleNamespace(call=lambda value:dict(stopped_before_registration=True))
    saves = []
    manager.save = lambda:saves.append(True)
    manager._ensure_spec(dict(token='stopped'))
    assert manager.state['allocations']['stopped']['status']=='SUPERSEDED_UNSUBMITTED'
    assert saves == [True]


def test_replacement_waits_for_drain_then_reuses_same_job_and_keeps_stop_fence(tmp_path,scheduler):
    root=tmp_path/'run'; host='pbs-h6-0'; a=spec(root,'old',host); old=ensure(root,a)
    gen=scheduler.submissions[0]; scheduler.jobs['1.prism']['job_state']='R'
    d=root/'allocations'/'old'; assert P.claim(P.managed_pool(root,host),gen,'1.prism')==d
    b=spec(root,'new',host,version='v2')
    with pytest.raises(ValueError,match='still owned'):
        ensure(root,b)
    G.handle(root,dict(action='exchange',controls={'old':dict(stop=True)}))
    G.handle(root,dict(action='exchange',controls={'old':dict(stop=False,pause=False)}))
    assert G.read(d/'CONTROL.json')['stop'] is True
    with pytest.raises(ValueError,match='still owned'):
        ensure(root,b)
    G.atomic(d/'STATE.json',dict(state='EXITED',accepting=False)); P.end(d,'WORKER_EXIT',returncode=0)
    new=ensure(root,b)
    assert new['pilot']==old['pilot']; assert len(scheduler.submissions)==1 and not scheduler.deletions
    assert G.read(d/'SPEC.json')==a
    assert G.read(root/'allocations'/'new'/'SPEC.json')==b
    assert P.claim(P.managed_pool(root,host),gen,'1.prism')==root/'allocations'/'new'
    rows={x['token']:x for x in snapshot(root)}
    assert rows['old']['status']=='F' and rows['old']['reservation_status']=='R'
    assert rows['new']['status']=='R' and rows['new']['job_id']=='1.prism'
    assert rows['old']['job_id']==rows['new']['job_id']
    assert not (gen/'RELEASE.json').exists()


def test_continuation_reuses_keeper_with_separate_spools_and_fences_old_owner(tmp_path, scheduler):
    old, new, other = (tmp_path/name for name in ('old-run','new-run','other-run'))
    host = 'pbs-h8-0'
    first = spec(old,'old-session',host)
    pilot = ensure(old, first)['pilot']
    gen = scheduler.submissions[0]
    job = scheduler.jobs['1.prism']
    job['job_state'] = 'R'
    previous = old/'allocations'/'old-session'
    assert P.claim(P.managed_pool(old,host),gen,'1.prism') == previous
    transfer = dict(namespace=old.name,session='old-session',job_id='1.prism',
                    pilot_token=pilot,minimum_remaining_seconds=120)
    second = dict(spec(new,'new-session',host,version='v2'), managed_handoff=transfer)
    with pytest.raises(ValueError, match='has not drained'):
        ensure(new,second)
    G.handle(old,dict(action='delete',token='old-session'))
    P.end(previous,'WORKER_EXIT',returncode=0)
    G.handle(other,dict(action='exchange',controls={'stopped':dict(stop=True)}))
    stopped = dict(spec(other,'stopped',host),managed_handoff=transfer)
    with pytest.raises(ValueError,match='has been stopped'):
        ensure(other,stopped)
    assert P.managed_owner(P.managed_pool(old,host))['namespace'] == old.name
    walltime = job['Resource_List'].pop('walltime')
    with pytest.raises(ValueError,match='has not reported the requested allocation walltime'):
        ensure(new,second)
    job['Resource_List']['walltime'] = walltime
    del job['resources_used']
    with pytest.raises(ValueError,match='has not reported.*walltime'):
        ensure(new,second)
    job['resources_used'] = {'walltime':'11:59:59'}
    with pytest.raises(ValueError, match='remaining walltime'):
        ensure(new,second)
    assert not (new/'allocations'/'new-session'/'PILOT.json').exists()
    job['resources_used'] = {'walltime':'04:00:00'}
    oversized = dict(second,resources=dict(second['resources'],mem='65gb'))
    with pytest.raises(ValueError, match='lacks CPU, RAM'):
        ensure(new,oversized)
    assert ensure(new,second)['pilot'] == pilot
    assert ensure(new,second)['existing']
    assert ensure(old,first)['existing']
    with pytest.raises(ValueError, match='belongs to the continuation'):
        ensure(old,spec(old,'late',host))
    with pytest.raises(ValueError, match='already been handed'):
        ensure(other,dict(spec(other,'other-session',host),managed_handoff=transfer))
    with pytest.raises(ValueError, match='belongs to another run'):
        G.handle(old,dict(action='release_managed_node',host_id=host))
    successor = new/'allocations'/'new-session'
    assert P.claim(P.managed_pool(old,host),gen,'1.prism') == successor
    assert G.read(successor/'PROFILE.json')['work_dir'] == str(new/'workers'/host)
    assert snapshot(new)[0]['job_id'] == snapshot(old)[0]['job_id'] == '1.prism'
    assert snapshot(old)[0]['status'] == 'F'
    P.end(successor,'WORKER_EXIT',returncode=0)
    assert ensure(new,spec(new,'next-session',host))['pilot'] == pilot
    next_session = P.claim(P.managed_pool(old,host),gen,'1.prism')
    assert next_session == new/'allocations'/'next-session'
    P.end(next_session,'WORKER_EXIT',returncode=0)
    latest = dict(transfer,namespace=new.name,session='next-session')
    assert ensure(other,dict(spec(other,'third',host),managed_handoff=latest))['pilot'] == pilot
    assert snapshot(other)[0]['job_id'] == '1.prism'
    assert len(scheduler.submissions) == 1 and not scheduler.deletions


def test_run_handoff_replays_owner_commit_after_lost_response(tmp_path,scheduler,monkeypatch):
    old,new=tmp_path/'old-run',tmp_path/'new-run'
    host='pbs-0'
    pilot=ensure(old,spec(old,'old',host))['pilot']
    gen=scheduler.submissions[0]
    scheduler.jobs['1.prism']['job_state']='R'
    previous=P.claim(P.managed_pool(old,host),gen,'1.prism')
    P.end(previous,'WORKER_EXIT',returncode=0)
    transfer=dict(namespace=old.name,session='old',pilot_token=pilot,job_id='1.prism',
                  minimum_remaining_seconds=30)
    request=dict(spec(new,'new',host),managed_handoff=transfer)
    write=P.atomic

    def interrupt(path,value):
        if path == new/'allocations/new/PILOT.json':
            raise OSError('fixture after owner commit')
        write(path,value)

    with monkeypatch.context() as patcher:
        patcher.setattr(P,'atomic',interrupt)
        with pytest.raises(OSError,match='after owner commit'):
            ensure(new,request)
    with pytest.raises(ValueError,match='intent is still being reconciled'):
        ensure(new,spec(new,'competing-intent',host))
    scheduler.jobs['1.prism']['job_state']='F'
    assert ensure(new,request)['pilot']==pilot
    assert snapshot(new)[0]['session_started'] is False
    assert len(scheduler.submissions)==1 and not scheduler.deletions


@pytest.mark.parametrize('named', [False, True])
@pytest.mark.parametrize('old_molecule,new_molecule', [(None,None), (None,'H6'), ('H6','H6')])
def test_controller_attaches_new_run_using_existing_predecessor_records(
        tmp_path, scheduler, named, old_molecule, new_molecule):
    import sqlite3
    from contextlib import closing
    from trottertracks.rpe_pbs import PbsManager, managed_run_handoff, namespaced_remote_root

    parent = tmp_path/'controller'/'search-old'
    run = (tmp_path/'new-evidence'/'search-new') if new_molecule else parent.with_name('search-new')
    host = 'pbs-0'
    settings = dict(remote_root=str(tmp_path/'gateway'), python=sys.executable,
                    transport_root=str(tmp_path/'transport-v2'), transport_source='v2',
                    workers=[dict(host_id=host, profile={})],
                    resources=dict(queue='workq',ncpus=16,mem='64gb',walltime='12:00:00'),
                    managed_run_handoff=dict(parent_run_id=parent.name,sessions={host:'old'}))
    old_settings = dict(settings, molecule_directory=old_molecule) if old_molecule else dict(settings)
    if new_molecule:
        settings['molecule_directory'] = new_molecule
    previous_root = Path(namespaced_remote_root(old_settings, parent))
    new_root = Path(namespaced_remote_root(settings, run))
    if named:
        admin = tmp_path/'gateway'/P.RESERVED_NODES
        reserved = G.handle(admin,dict(action='reserve_nodes',slots=['standby'],resources=settings['resources']))
        old_settings['managed_reservations'] = {host:'standby'}
        del old_settings['managed_run_handoff']
        old_gateway = SimpleNamespace(call=lambda value:G.handle(previous_root,value))
        manager = PbsManager(SimpleNamespace(run_dir=parent),old_settings,gateway=old_gateway)
        try:
            old_spec = manager._submit(host,manager.configured[host],{})
        finally:
            manager.lock.close()
        assert old_spec['managed_reservation']['slot'] == 'standby'
        pilot = reserved['standby']['token']
        physical_pool = P.reserved_node_pool(previous_root,'standby')
    else:
        old_spec = spec(previous_root, 'old', host)
        pilot = ensure(previous_root,old_spec)['pilot']
        physical_pool = P.managed_pool(previous_root,host)
    old_token = old_spec['token']
    settings['managed_run_handoff']['sessions'][host] = old_token
    gen = scheduler.submissions[0]
    scheduler.jobs['1.prism']['job_state'] = 'R'
    previous = P.claim(physical_pool,gen,'1.prism')
    P.end(previous,'WORKER_EXIT',returncode=0)
    pbs = parent/'distributed/pbs'
    for path,value in [
        (parent/'LAUNCH.json',{'invocation_id':'one'}),
        (parent/'EXIT.json',{'invocation_id':'one','returncode':0}),
        (parent/'STOP_REQUESTED.json',{'reason':'USER_REQUESTED_STOP'}),
        (parent/'PROBLEM.json',{'problem':{'system':'ARTIFICIAL'}}),
        (run/'PROBLEM.json',{'problem':{'system':'ARTIFICIAL'}}),
        (pbs/'SETTINGS.json',G.read(pbs/'SETTINGS.json',
            dict(old_settings, remote_root=str(previous_root)))),
        (pbs/'STATE.json',{'allocations':{old_token:{'spec':old_spec,'observed':snapshot(previous_root)[0]}}}),
    ]:
        G.atomic(path,value)
    with closing(sqlite3.connect(parent/'distributed/QUEUE.sqlite3')) as db:
        db.execute('CREATE TABLE jobs (host_id TEXT, state TEXT, attempt_id TEXT)')
        db.execute('INSERT INTO jobs VALUES (?, ?, ?)', (host,'COMPLETED_PENDING_TRANSFER','attempt'))
        db.commit()
        with pytest.raises(ValueError,match='ownership is unresolved'):
            managed_run_handoff(run,settings,[parent])
        db.execute("UPDATE jobs SET state='ACCEPTED'")
        db.commit()
    with pytest.raises(ValueError,match='distinct prior RUN'):
        managed_run_handoff(run,settings,[])
    gateway = SimpleNamespace(call=lambda value:G.handle(new_root,value))
    manager = PbsManager(SimpleNamespace(run_dir=run,prior_run_dirs=[parent]),settings,gateway=gateway)
    try:
        submitted = manager._submit(host, manager.configured[host], {})
        # A persisted binding can become terminal before the keeper claims
        # the new session. The next controller allocation must still hold.
        record = manager.state['allocations'][submitted['token']]
        record.update(status='F',observed=snapshot(new_root)[0])
        assert record['observed']['session_started'] is False
        with pytest.raises(ValueError, match='ended before the continuation'):
            manager._submit(host, manager.configured[host], {})
    finally:
        manager.lock.close()
    assert submitted['managed_handoff']['pilot_token'] == pilot
    if new_molecule and not old_molecule:
        assert submitted['managed_handoff']['namespace_path'] == previous_root.name
        if not named:
            assert P.current_managed_pool(new_root, host) == physical_pool
            assert G.read(new_root/'allocations'/submitted['token']/'PILOT.json')['managed_origin_path'] == previous_root.name
    replacement = P.claim(physical_pool,gen,'1.prism')
    assert replacement == new_root/'allocations'/submitted['token']
    assert G.read(replacement/'SPEC.json')['run_id'] == str(run)
    assert G.read(replacement/'PROFILE.json')['pbs']['worker_source'] == 'v2'
    assert snapshot(new_root)[0]['job_id'] == '1.prism'
    assert snapshot(new_root)[0]['session_started'] is True
    assert len(scheduler.submissions) == 1 and not scheduler.deletions


def test_explicit_release_does_not_cancel_live_worker_or_use_qdel_on_running_node(tmp_path,scheduler):
    root=tmp_path/'run'; host='pbs-0'; ensure(root,spec(root,'old',host)); gen=scheduler.submissions[0]
    scheduler.jobs['1.prism']['job_state']='R'; d=root/'allocations'/'old'
    P.claim(P.managed_pool(root,host),gen,'1.prism')
    with pytest.raises(ValueError,match='Drain'):
        G.handle(root,dict(action='release_managed_node',host_id=host))
    G.handle(root,dict(action='delete',token='old'))
    assert not (gen/'RELEASE.json').exists() and not scheduler.deletions
    P.end(d,'WORKER_EXIT',returncode=0)
    assert G.handle(root,dict(action='release_managed_node',host_id=host))['release_requested']
    assert (gen/'RELEASE.json').exists() and not scheduler.deletions


def test_unused_queued_session_can_be_cancelled_without_touching_other_host(tmp_path,scheduler):
    root=tmp_path/'run'; ensure(root,spec(root,'a','pbs-h8-0'));ensure(root,spec(root,'b','pbs-h8-1'))
    G.handle(root,dict(action='delete',token='a'))
    assert scheduler.deletions==['1.prism']; assert scheduler.jobs['2.prism']['job_state']=='Q'


def test_legacy_token_is_not_converted_or_resubmitted(tmp_path,scheduler):
    root=tmp_path/'run'; s=spec(root,'legacy','pbs-h8-0');d=root/'allocations'/'legacy'
    G.atomic(d/'SPEC.json',s);G.atomic(d/'QSUB_STARTED.json',dict(epoch=1));G.atomic(d/'QSUB_RETURN.json',dict(returncode=0,stdout='42.prism',stderr=''))
    assert ensure(root,s)['existing']; assert not (d/'PILOT.json').exists();assert not scheduler.submissions
    assert G.read(d/'SPEC.json')==s


@pytest.mark.parametrize('new_run', [False, True])
@pytest.mark.parametrize('named', [False, True])
@pytest.mark.parametrize('walltime_mode', ['explicit', 'pbs_default', 'unset'])
def test_keeper_runs_two_artificial_workers_in_one_reservation(tmp_path,scheduler,monkeypatch,new_run,named,walltime_mode):
    root=tmp_path/'run'; next_root=tmp_path/'continuation' if new_run else root
    host='pbs-h8-0'; a=spec(root,'old',host); b=spec(next_root,'new',host,version='v2')
    if walltime_mode != 'explicit':
        a['resources'].pop('walltime')
        b['resources'].pop('walltime')
    if named:
        G.handle(tmp_path/P.RESERVED_NODES,dict(action='reserve_nodes',slots=['standby'],resources=a['resources']))
        reservation = dict(slot='standby',minimum_remaining_seconds=30)
        a['managed_reservation'] = reservation
        if not new_run:
            b['managed_reservation'] = reservation
    # Actual harmless child command under each distinct version root.
    for s in (a,b):
        script=Path(s['transport_root'])/'scripts'/'run_rpe_pbs_worker.py';script.parent.mkdir(parents=True)
        script.write_text('import argparse,json\nfrom pathlib import Path\np=argparse.ArgumentParser();p.add_argument("--profile");a=p.parse_args();d=Path(a.profile).parent\nassert json.loads((d/"ALLOCATION.json").read_text())["job_id"]=="1.prism"\n(d/"ARTIFICIAL_RETURN.json").write_text(json.dumps({"job":"1.prism","version":json.loads(Path(a.profile).read_text())["pbs"]["worker_source"]}))\n(d/"STATE.json").write_text(json.dumps({"state":"EXITED","accepting":False}))\n')
    pilot=ensure(root,a)['pilot'];gen=scheduler.submissions[0];scheduler.jobs['1.prism']['job_state']='R'
    assert ('#PBS -l walltime=' in (gen/'worker.pbs').read_text()) == (walltime_mode=='explicit')
    job = scheduler.jobs['1.prism']
    if walltime_mode == 'pbs_default':
        job['Resource_List']['walltime'] = '03:00:00'
        job['resources_used']['walltime'] = '00:01:00'
    elif walltime_mode == 'unset':
        job.pop('resources_used')
    if new_run:
        b['managed_handoff']=dict(namespace=root.name,session='old',pilot_token=pilot,
                                  job_id='1.prism',minimum_remaining_seconds=30)
    monkeypatch.setenv('PBS_JOBID','1.prism')
    monkeypatch.setattr(P.ctypes,'CDLL',lambda *a,**k:SimpleNamespace(prctl=lambda *a:0))
    waitpid=P.os.waitpid
    monkeypatch.setattr(P.os,'waitpid',lambda pid,*a: (_ for _ in ()).throw(ChildProcessError()) if pid == -1 else waitpid(pid,*a))
    def idle(_):
        if (next_root/'allocations'/'new'/'SESSION_END.json').exists():
            G.handle(next_root,dict(action='release_managed_node',host_id=host))
        elif (root/'allocations'/'old'/'SESSION_END.json').exists():
            ensure(next_root,b)
        else:raise AssertionError('Unexpected idle interval')
    # Keeper idle is synthetic, but Popen.wait(timeout) must retain the real
    # subprocess clock/sleep while its harmless child is actually running.
    monkeypatch.setattr(P,'time',SimpleNamespace(**vars(P.time)))
    monkeypatch.setattr(P.time,'sleep',idle)
    original_end = P.end
    attempts = []
    def flaky_end(path, reason, **detail):
        attempts.append(path.name)
        if len(attempts) == 1:
            raise OSError('temporary shared filesystem failure after worker exit')
        original_end(path, reason, **detail)
    monkeypatch.setattr(P, 'end', flaky_end)
    monkeypatch.setattr(P.time,'sleep',lambda seconds: None if attempts == ['old'] else idle(seconds))
    P.serve(gen)
    assert attempts == ['old','old','new']
    assert len(scheduler.submissions)==1 and not scheduler.deletions
    for namespace,sess,ver in [(root,'old','v1'),(next_root,'new','v2')]:
        d=namespace/'allocations'/sess
        assert G.read(d/'ARTIFICIAL_RETURN.json')==dict(job='1.prism',version=ver)
        assert G.read(d/'SESSION_END.json')['returncode']==0
        saved=G.read(d/'ALLOCATION.json')
        expected={'explicit':43200,'pbs_default':10800,'unset':None}[walltime_mode]
        assert saved['walltime_seconds']==expected
        if expected is None:
            assert saved['remaining_seconds'] is None
        else:
            budget=expected-(60 if walltime_mode=='pbs_default' else 0)
            assert budget-5 <= saved['remaining_seconds'] <= budget


def test_gateway_packaging_default_and_explicit_shared_mode(tmp_path):
    from zipfile import ZipFile
    standard=tmp_path/'common.pyz';shared=tmp_path/'shared.pyz'
    build(standard);build(shared,shared_pilot=True)
    with ZipFile(standard) as z:
        assert b'def ensure(root, spec)' in z.read('__main__.py')
        assert 'rpe_pbs_pilot.py' in z.namelist()
        assert 'rpe_pbs_paths.py' in z.namelist()
    with ZipFile(shared) as z:assert b'def reserve_locked' in z.read('__main__.py')
    for path in (standard,shared):
        p=subprocess.run([sys.executable,str(path),'--help'],capture_output=True,text=True)
        assert p.returncode==0 and '--serve' in p.stdout


def test_controller_checks_capability_before_any_ensure(tmp_path):
    from trottertracks.rpe_pbs import Gateway
    script=tmp_path/'fake.py'
    script.write_text('import sys,json\nlog=open(sys.argv[1],"a")\nfor l in sys.stdin:\n a=json.loads(l)["action"];log.write(a+"\\n");log.flush()\n if a=="managed_capabilities" and sys.argv[2]=="old":\n  print(json.dumps({"ok":False,"error":"Unknown action"}),flush=True)\n else:\n  print(json.dumps({"ok":True,"result":{"managed_keeper":True,"worker_session_replacement":True}}),flush=True)\n')
    for mode in ('old','new'):
        log=tmp_path/(mode+'.log')
        g=Gateway(dict(gateway_script=str(script),remote_root=str(tmp_path),
                       gateway_command=[sys.executable,str(script),str(log),mode]))
        try:
            if mode=='old':
                with pytest.raises(ValueError,match='Unknown action'):
                    g.call(dict(action='ensure',spec={}))
                assert log.read_text().splitlines()==['managed_capabilities']
            else:
                g.call(dict(action='ensure',spec={}))
                with pytest.raises(ValueError,match='does not support managed RUN handoff'):
                    g.call(dict(action='ensure',spec={'managed_handoff':{}}))
                with pytest.raises(ValueError,match='does not support named reservations'):
                    g.call(dict(action='ensure',spec={'managed_reservation':{}}))
                g.call(dict(action='ensure',spec={}))
                assert log.read_text().splitlines()==['managed_capabilities','ensure','ensure']
        finally:g.close()


def test_incompatible_replacement_does_not_reserve_a_second_node(tmp_path,scheduler):
    root=tmp_path/'run'; host='pbs-h8-0'; ensure(root,spec(root,'old',host)); gen=scheduler.submissions[0]
    scheduler.jobs['1.prism']['job_state']='R'; d=root/'allocations'/'old'
    P.claim(P.managed_pool(root,host),gen,'1.prism'); P.end(d,'WORKER_EXIT',returncode=0)
    more=spec(root,'more',host,resources=dict(queue='workq',ncpus=32,mem='64gb',walltime='12:00:00'))
    with pytest.raises(ValueError,match='cannot satisfy'):
        ensure(root,more)
    assert len(scheduler.submissions)==1 and not scheduler.deletions


def test_interrupted_binding_cannot_join_a_subsequent_live_session(tmp_path,scheduler):
    root=tmp_path/'run'; host='pbs-h8-0'; old=spec(root,'interrupted',host)
    first=ensure(root,old); gen=scheduler.submissions[0]
    scheduler.jobs['1.prism']['job_state']='R'
    # Model the durable intent written before a lost session-registration reply.
    (gen/'sessions'/'interrupted.json').unlink()
    ensure(root,spec(root,'later',host))
    with pytest.raises(ValueError,match='still owned'):
        ensure(root,old)
    assert not (gen/'sessions'/'interrupted.json').exists()
    assert len(scheduler.submissions)==1 and not scheduler.deletions


def test_purged_managed_history_requires_live_absence_and_node_lock(tmp_path,scheduler,monkeypatch):
    import fcntl
    root=tmp_path/'run';host='pbs-0';ensure(root,spec(root,'old',host));generation=scheduler.submissions[0]
    pool=P.managed_pool(root,host);session=root/'allocations/old'
    scheduler.jobs['1.prism']['job_state']='R'
    assert P.claim(pool,generation,'1.prism')==session
    G.atomic(generation/'ALLOCATION.json',{'job_id':'1.prism'})
    (generation/'NODE.lock').touch();scheduler.jobs.clear()
    monkeypatch.setattr(P,'owned_live_jobs',lambda:{})
    with (generation/'NODE.lock').open('r') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with pytest.raises(ValueError,match='still owned'):ensure(root,spec(root,'new',host))
        assert not (session/'SESSION_END.json').exists()
    monkeypatch.setattr(P,'owned_live_jobs',lambda:{'1.prism':{'job_state':'R'}})
    with pytest.raises(ValueError,match='still owned'):ensure(root,spec(root,'new',host))
    monkeypatch.setattr(P,'owned_live_jobs',lambda:{})
    result=ensure(root,spec(root,'new',host))
    assert result['pilot']!=generation.name
    assert G.read(session/'SESSION_END.json')['reason']=='HISTORY_ABSENT_NODE_LOCK_FREE'
    assert (generation/'RELEASE.json').exists() and (generation/'HISTORY_ABSENT.json').exists()
    assert P.claim(pool,generation,'1.prism') is None


def test_explicit_release_resolves_ambiguous_submission_without_resubmitting_token(tmp_path,monkeypatch):
    root=tmp_path/'run';host='pbs-0'
    monkeypatch.setattr(G,'submit_async',lambda d:G.atomic(d/'QSUB_STARTED.json',{'epoch':0}))
    monkeypatch.setattr(P,'owned_jobs_by_name',lambda token:{})
    first=ensure(root,spec(root,'old',host));pool=P.managed_pool(root,host)
    generation=pool/'allocations'/first['pilot']
    with pytest.raises(ValueError,match='scheduler reconciliation'):ensure(root,spec(root,'new',host))
    P.stop_session(root/'allocations/old');P.release_managed_node(root,host)
    assert ensure(root,spec(root,'new',host))['pilot']!=first['pilot']
    assert G.read(generation/'SUBMIT_LOST.json')['reason']=='EXPLICIT_RELEASE_AND_NAMED_ABSENCE'
    assert P.claim(pool,generation,'late.fixture') is None


def test_exchange_reuses_only_fully_terminal_session_rows(tmp_path,scheduler,monkeypatch):
    root=tmp_path/'run';host='pbs-0';ensure(root,spec(root,'old',host))
    session=root/'allocations/old';P.end(session,'WORKER_EXIT',returncode=0)
    scheduler.jobs['1.prism']['job_state']='F'
    cache=G.SchedulerCache();finished={}
    first=P.session_snapshot(root,finished,scheduler=cache)
    assert first[0]['reservation_status']=='F' and first[0]['session_end']['returncode']==0
    read=P.read
    def no_history(path,*args,**kwargs):
        if Path(path).is_relative_to(session):pytest.fail('terminal session was reread')
        return read(path,*args,**kwargs)
    monkeypatch.setattr(P,'read',no_history)
    assert P.session_snapshot(root,finished,scheduler=cache)==first
