import hashlib
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'src'), str(ROOT/'scripts')]

import rpe_pbs_file_assignment as assignment
import rpe_pbs_pilot as pilot


def fixture(tmp_path):
    root = tmp_path/('a'*20)
    pool = pilot.reserved_node_pool(root, 'standby')
    generation = pool/'allocations'/('b'*32)
    generation.mkdir(parents=True)
    resources = dict(queue='workq', ncpus=96, mem='350gb', walltime='24:00:00')
    pilot.atomic(pool/'CURRENT.json', dict(token=generation.name))
    pilot.atomic(generation/'SPEC.json', dict(token=generation.name, resources=resources,
                   profile=dict(host_id='standby'), run_managed=True, run_handoff=True))
    runtime = tmp_path/'runtime'
    (runtime/'scripts').mkdir(parents=True)
    for file in ('run_rpe_pbs_worker.py', 'run_rpe_method_optimizer.py'):
        (runtime/'scripts'/file).write_text('')
    plan = dict(schema='RPE_PBS_OFFLINE_PLAN_V2', run_id='search-test', round=dict(science_approved=True),
                settings=dict(mode='independent', source='e'*40, code_root=str(runtime), interpreter=sys.executable),
                parts=[dict(id='one', owner='pbs'), dict(id='two', owner='pbs')],
                packages=[dict(id='package', members=['one', 'two'])])
    sha = hashlib.sha256(assignment.encode(plan)).hexdigest()
    spec = dict(token='c'*32, resources=resources, python=sys.executable,
                transport_root=str(runtime), run_id='/local/search-test', reason=dict(independent_blocks=True),
                managed_reservation=dict(slot='standby', minimum_remaining_seconds=30),
                profile=dict(host_id='pbs-0', pbs=dict(offline_plan=dict(sha256=sha,
                    path=str(root/'offline-plans'/(sha+'.json'))), independent_root=str(root/'independent-search'))))
    packet = tmp_path/'packet'
    assignment.exact_file(packet/'ASSIGNMENT.json', assignment.encode(dict(root=str(root), spec=spec)))
    assignment.exact_file(packet/'OFFLINE_PLAN.json', assignment.encode(plan))
    observed = dict(status='R', job_id='123.prism', scheduler=dict(Job_Name='RPE'+generation.name[:12],
                   Resource_List=resources, resources_used=dict(walltime='01:00:00')))
    return root, pool, generation, packet, spec, plan, observed


def test_existing_keeper_attachment_reuses_original_binding(tmp_path):
    root, pool, generation, packet, spec, plan, observed = fixture(tmp_path)
    with patch.object(assignment, 'on_compute_node'), patch.object(assignment.subprocess, 'check_output', return_value='e'*40), \
            patch.object(pilot, 'physical', return_value=observed), patch.object(pilot.gateway, 'submit_async') as submit:
        first = assignment.apply(packet)
        second = assignment.apply(packet)
        assert first['pilot'] == second['pilot'] == generation.name
        submit.assert_not_called()
    directory = root/'allocations'/spec['token']
    assert pilot.claim(pool, generation, '123.prism') == directory
    assert assignment.read(directory/'PROFILE.json')['pbs']['independent_root'] == str(root/'independent-search')
    assert assignment.read(spec['profile']['pbs']['offline_plan']['path']) == plan
    assert assignment.read(packet/'APPLIED.json')['token'] == spec['token']


def test_new_keeper_inbox_is_scoped_to_its_generation(tmp_path):
    root, pool, generation, packet, spec, plan, observed = fixture(tmp_path)
    inbox = generation/'assignments'/spec['token']
    inbox.parent.mkdir()
    packet.rename(inbox)
    with patch.object(assignment, 'on_compute_node'), patch.object(assignment.subprocess, 'check_output', return_value='e'*40), \
            patch.object(pilot, 'physical', return_value=observed), patch.object(pilot.gateway, 'submit_async') as submit:
        assignment.process_inbox(generation)
        assignment.process_inbox(generation)
        submit.assert_not_called()
    assert (inbox/'APPLIED.json').is_file()
    assert len(list((generation/'sessions').glob('*.json'))) == 1


def test_new_assignment_cannot_take_an_active_session(tmp_path):
    root, pool, generation, packet, spec, plan, observed = fixture(tmp_path)
    with patch.object(assignment, 'on_compute_node'), patch.object(assignment.subprocess, 'check_output', return_value='e'*40), \
            patch.object(pilot, 'physical', return_value=observed):
        assignment.apply(packet)
        pilot.claim(pool, generation, '123.prism')
        other = tmp_path/'other'
        changed = dict(spec, token='d'*32)
        assignment.exact_file(other/'ASSIGNMENT.json', assignment.encode(dict(root=str(root), spec=changed)))
        assignment.exact_file(other/'OFFLINE_PLAN.json', assignment.encode(plan))
        with pytest.raises(ValueError, match='active worker session'):
            assignment.apply(other)
    assert len(list((generation/'sessions').glob('*.json'))) == 1


def test_rejects_central_package_or_changed_plan(tmp_path):
    root, _, _, _, spec, plan, _ = fixture(tmp_path)
    plan['parts'][0]['owner'] = 'central'
    with pytest.raises(ValueError, match='fully PBS-owned'):
        assignment.validate(root, spec, plan)
    plan['parts'][0]['owner'] = 'pbs'
    plan['settings']['changed'] = True
    with pytest.raises(ValueError, match='plan bytes'):
        assignment.validate(root, spec, plan)


def test_explicit_hchain_candidate_subset_is_not_expanded(monkeypatch):
    from trottertracks import rpe_hchain_scope, rpe_pbs_offline
    physical = {'cases':[{'id':'allowed','method':'FULL_PF','width_over_h':1},
                         {'id':'excluded','method':'FULL_PF','width_over_h':2}]}
    monkeypatch.setattr(rpe_hchain_scope, 'fixed_plan', lambda _: (b'', physical))
    spec = dict(methods=['FULL_PF'], hchain=dict(case_ids=['allowed']))
    result = rpe_pbs_offline.partition_round(spec, independent=True)
    assert [p['case_ids'] for p in result] == [['allowed']]
    spec['hchain']['case_ids'] = ['unknown']
    with pytest.raises(ValueError, match='fixed candidate scope'):
        rpe_pbs_offline.partition_round(spec, independent=True)


def test_apply_refuses_login_node(tmp_path, monkeypatch):
    monkeypatch.delenv('PBS_JOBID', raising=False)
    monkeypatch.delenv('PBS_NODEFILE', raising=False)
    with pytest.raises(RuntimeError, match='allocated PBS job'):
        assignment.apply(tmp_path)


def test_publish_uses_only_file_transfer_and_short_shell_commands(tmp_path):
    root, _, generation, packet, spec, _, _ = fixture(tmp_path)
    run = tmp_path/'local-run'
    destination = generation/'assignments'/spec['token']
    assignment.exact_file(run/'LAUNCH.json', assignment.encode(dict(mode='PBS_FILE_ASSIGNMENT',
        token=spec['token'], packet=str(packet))))
    assignment.exact_file(packet/'DELIVERY.json', assignment.encode(dict(run=str(run),
        token=spec['token'], destination=str(destination), ssh_alias='prism')))
    (packet/'attach.pbs').write_text('#!/bin/bash\n')
    with patch.object(assignment.subprocess, 'run') as execute, \
            patch.object(assignment.subprocess, 'check_output') as submit:
        assert assignment.publish(packet)['status'] == 'ASSIGNMENT_PUBLISHED'
        submit.assert_not_called()
        commands = [call.args[0] for call in execute.call_args_list]
        assert [command[0] for command in commands] == ['ssh', 'scp', 'ssh']
        assert all('python' not in ' '.join(command).lower() for command in commands)
        assert 'mv -T -n' in commands[-1][-1]
    with patch.object(assignment.subprocess, 'run') as execute:
        assignment.request_stop(packet)
        assert (run/'STOP_REQUESTED.json').is_file()
        assert len(execute.call_args_list) == 1
        assert '"stop":true' in execute.call_args.args[0][-1]
        with pytest.raises(ValueError, match='no longer'):
            assignment.publish(packet)


def test_legacy_control_job_is_submitted_once_without_login_python(tmp_path):
    root, _, generation, packet, spec, _, _ = fixture(tmp_path)
    run = tmp_path/'local-run'
    assignment.exact_file(run/'LAUNCH.json', assignment.encode(dict(mode='PBS_FILE_ASSIGNMENT',
        token=spec['token'], packet=str(packet))))
    assignment.exact_file(packet/'DELIVERY.json', assignment.encode(dict(run=str(run),
        token=spec['token'], destination=str(tmp_path/'remote'/spec['token']), ssh_alias='prism')))
    (packet/'attach.pbs').write_text('#!/bin/bash\n')
    with patch.object(assignment.subprocess, 'run'), \
            patch.object(assignment.subprocess, 'check_output', return_value='456.prism\n') as submit:
        assert assignment.publish(packet, legacy_submit=True)['job_id'] == '456.prism'
        assert '/opt/pbs/bin/qsub' in submit.call_args.args[0][-1]
        with pytest.raises(FileExistsError):
            assignment.publish(packet, legacy_submit=True)
        submit.assert_called_once()


def test_status_reads_small_receipts_with_shell_only(tmp_path):
    import subprocess
    root, _, generation, packet, spec, _, _ = fixture(tmp_path)
    session = root/'allocations'/spec['token']
    assignment.exact_file(packet/'DELIVERY.json', assignment.encode(dict(destination=str(packet), ssh_alias='prism')))
    assignment.exact_file(packet/'APPLIED.json', assignment.encode({'token':spec['token']}))
    pilot.atomic(session/'SESSION_START.json', {'job_id':'123.prism'})
    pilot.atomic(session/'SESSION_END.json', {'returncode':0})
    real = subprocess.check_output
    def read_shell(command, **kwargs):
        assert command[0] == 'ssh' and 'python' not in command[-1]
        return real(['bash', '-c', command[-1]], **kwargs)
    with patch.object(assignment.subprocess, 'check_output', side_effect=read_shell):
        result = assignment.status(packet)
    assert result['HOLD.json'] is None and result['SESSION_END.json']['returncode'] == 0


@pytest.mark.parametrize('molecular_storage', [False, True])
def test_local_preparation_preserves_normal_pbs_intent_without_connection(tmp_path, molecular_storage):
    from types import SimpleNamespace
    from trottertracks.rpe_pbs import PbsManager
    root, _, _, _, original, plan, _ = fixture(tmp_path)
    run = tmp_path/'search-test'
    pbs = dict(remote_root=str(tmp_path), namespace_by_run=True, ssh_alias='prism',
               resources=original['resources'], transport_root=original['transport_root'],
               transport_source='e'*40, python=sys.executable,
               gateway_python=sys.executable, gateway_script='/fixed/gateway.pyz',
               managed_reservations={'pbs-0':'standby'},
               workers=[dict(host_id='pbs-0', profile=dict(host_id='pbs-0'))])
    distributed = dict(pbs_offline_plan=plan, pbs_dispatch_gateway=dict(path='/fixed/gateway.pyz', sha256='e'*64,
        bounded_results=True, selective_harvest=True, split_exchange=True), pbs_gateway_completion_workers=1)
    molecular_roots = [str(tmp_path/'h8-runs'), str(tmp_path/'preparation-metadata-cache')]
    if molecular_storage:
        pbs['workers'][0]['profile']['storage_limit'] = dict(limit_bytes=50*2**30,
            roots=molecular_roots, include_run_root=True, sample_path=str(tmp_path/'h8-runs'/'sample.json'))
    executor = SimpleNamespace(run_dir=run, distributed=distributed, prior_run_dirs=[])
    manager = PbsManager(executor, pbs)
    try:
        with patch.object(manager.gateway, 'call', side_effect=AssertionError('network forbidden')), \
                patch.object(manager, '_ensure_spec', side_effect=AssertionError('dispatch forbidden')):
            spec = manager._submit('pbs-0', manager.configured['pbs-0'], dict(independent_blocks=True), intent_only=True)
        assignment.validate(Path(manager.settings['remote_root']), spec, plan)
        if molecular_storage:
            actual = spec['profile']['storage_limit']
            assert actual['roots'] == [*molecular_roots, manager.settings['remote_root']]
            assert actual['limit_bytes'] == 50*2**30 and 'include_run_root' not in actual
            assert spec['profile']['preparation_metadata_cache_directory'] == molecular_roots[1]
            assert pbs['workers'][0]['profile']['storage_limit']['roots'] == molecular_roots
            assert str(tmp_path) not in actual['roots']
        assert manager.state['allocations'][spec['token']]['status'] == 'INTENT'
        assert (manager.directory/'offline-plans'/(spec['profile']['pbs']['offline_plan']['sha256']+'.json')).is_file()
    finally:
        manager.lock.close()


def test_prepare_uses_normal_start_preflight_but_starts_no_controller(tmp_path):
    from trottertracks import rpe_local0_search as operations, rpe_pbs_offline, rpe_run_hosts, rpe_saved_layout
    _, _, _, _, original, plan, _ = fixture(tmp_path)
    state = tmp_path/'central'; run = state/'runs/search-test'; run.mkdir(parents=True)
    output = tmp_path/'out'; source = 'e'*40
    pbs = dict(remote_root=str(tmp_path/'remote'), namespace_by_run=True, ssh_alias='prism',
               resources=original['resources'], transport_root=original['transport_root'],
               transport_source=source, python=sys.executable, gateway_python=sys.executable,
               gateway_script='/fixed/gateway.pyz', managed_reservations={'pbs-0':'standby'},
               workers=[dict(host_id='pbs-0', profile=dict(host_id='pbs-0'))])
    distributed = dict(pbs=pbs, pbs_dispatch_gateway=dict(path='/fixed/gateway.pyz', sha256='e'*64,
        bounded_results=True, selective_harvest=True, split_exchange=True), pbs_gateway_completion_workers=1)
    problem = {'problem': {'system':'ARTIFICIAL'}}
    spec = dict(hchain=dict(pbs_offline_search=plan['settings']), executor=dict(distributed=distributed))
    scope = dict(run_id=run.name, code_source=source, signature='fixed',
                 problem_sha256=operations.digest(problem), round_requested_sha256=operations.digest(spec))
    for name,value in [('CONTROLLER_CONFIG.json',dict(code_root=str(ROOT), state_directory=str(state), code_source=source)),
                       ('PROBLEM.json',problem), ('ROUND.requested.json',spec), ('APPLIED_SCOPE.json',scope)]:
        assignment.exact_file(run/name, assignment.encode(value))
    assignment.exact_file(state/'RUNS.json', assignment.encode({run.name:dict(run_directory=str(run))}))
    with patch.object(operations, 'fixed_implementation'), \
            patch.object(operations.Gateway, 'normal_preflight', return_value={'status':'PASS'}) as preflight, \
            patch.object(operations.Gateway, 'result', side_effect=lambda _,status: {'status':status}), \
            patch.object(rpe_saved_layout, 'restore_saved_layout', return_value={}), \
            patch.object(rpe_run_hosts, 'conflicting_hosts', return_value=[]), \
            patch.object(rpe_pbs_offline, 'prepare_plan', return_value=plan), \
            patch.object(assignment.subprocess, 'Popen', side_effect=AssertionError('no subprocess launch')):
        result = assignment.prepare(run, output, '/fixed/packets', '/fixed/gateway.pyz', 'Artificial test start')
    assert result['status'] == 'ASSIGNMENT_PREPARED'
    preflight.assert_called_once()
    assert assignment.read(run/'AUTHORIZATION.json')['scope_signature'] == 'fixed'
    assert assignment.read(run/'LAUNCH.json')['pid'] is None
    assert assignment.read(output/'DELIVERY.json')['destination'].endswith(result['token'])
    assert '--apply-assignment' in (output/'attach.pbs').read_text()


def test_pbs_only_run_is_not_reconnected_by_maintenance(tmp_path):
    import run_rpe_central_maintenance as maintenance
    import recover_stopped_rpe_run as recovery
    state = tmp_path/'state'; run = state/'runs/search-test'
    assignment.exact_file(run/'LAUNCH.json', assignment.encode(dict(mode='PBS_FILE_ASSIGNMENT', pid=None)))
    assignment.exact_file(state/'RUNS.json', assignment.encode({run.name:dict(run_directory=str(run))}))
    assignment.exact_file(state/'CURRENT_TARGET.json', assignment.encode(dict(run_id=run.name)))
    with patch.object(maintenance, 'archive_candidates', return_value={}), \
            patch.object(maintenance.time, 'time', return_value=10), \
            patch.object(maintenance.subprocess, 'run', side_effect=AssertionError('no automatic remote recovery')):
        maintenance.run_pass(state)
        result = recovery.recover(state, run)
    assert assignment.read(state/'maintenance'/(run.name+'.json'))['status'] == 'PBS_INDEPENDENT_MANUAL_COLLECTION'
    assert result['status'] == 'PBS_INDEPENDENT_MANUAL_COLLECTION'


# Multi-node file assignment regression tests.
from trottertracks import rpe_hchain_scope, rpe_local0_search, rpe_pbs
from trottertracks.rpe_pbs_offline import OfflineSearch
from trottertracks.rpe_pbs_state import read_pbs_state


HOSTS = ('pbs-a', 'pbs-b')


def put(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(assignment.encode(value))


def prepared(tmp_path, monkeypatch, hosts=HOSTS, width_count=4, *, shared_quota=True):
    run, output, remote = tmp_path/'run', tmp_path/'packet', tmp_path/'remote'
    problem = dict(problem={'system':'H8'})
    settings = dict(mode='independent', code_root=str(ROOT), interpreter=sys.executable,
                    source='a'*40, packages_per_node=1, memory_bytes_per_task=1024**3)
    quota = dict(limit_bytes=50*1024**3, roots=[str(remote)], sample_path=str(remote/'storage.json'))
    workers = [dict(host_id=host, profile=dict(host_id=host, root=str(ROOT), interpreter=sys.executable,
        dp_workers=1, slots=4, slot_policy={'max_slots':4}, storage_limit=dict(quota))) for host in hosts]
    if not shared_quota:
        workers[-1]['profile']['storage_limit']['limit_bytes'] += 1
    pbs = dict(ssh_alias='ARTIFICIAL', remote_root=str(remote), transport_source='a'*40,
        transport_root=str(ROOT), python=sys.executable, gateway_python=sys.executable,
        resources=dict(ncpus=4, mem='8gb', walltime='01:00:00', queue='workq'), workers=workers,
        managed_reservations={host:'reservation-'+host for host in hosts})
    distributed = dict(pbs=pbs, pbs_dispatch_gateway=dict(path='/fixture/gateway', sha256='fixture',
        split_exchange=True, compute_storage_sampling=True, bounded_results=True, selective_harvest=True),
        pbs_gateway_completion_workers=1, preparation_provider_hosts={'HCHAIN_SCOPED':list(hosts)},
        preparation={'budgets':{'signal':'UNLIMITED','compile':0,'audit':0}})
    spec = dict(science_approved=True, methods=['PR_DF'], round_id='fixed',
        max_new_q3_per_method={'PR_DF':11}, hchain={'pbs_offline_search':settings},
        executor={'distributed':distributed})
    fixed = dict(owner='artificial', binding={'system':'H8'}, scope={'price_paths':1}, designs=[],
        cases=[dict(id=f'case-{i}', method='PR_DF', width_over_h=i, rounds=[]) for i in range(1,width_count+1)])
    monkeypatch.setattr(rpe_hchain_scope, 'fixed_plan', lambda _: (None, fixed))
    monkeypatch.setattr(rpe_local0_search, 'fixed_implementation', lambda _: None)
    # The normal Gateway's scientific preflight is intentionally not run in
    # this synthetic test. Exercise the real prepare callback and PbsManager.
    class MockStart:
        def __init__(self, config, launch): self.launch = launch
        def handle(self, request):
            assert request['action'] == 'start'
            self.launch(run, problem, spec)
            return {'status':'STARTED'}
    monkeypatch.setattr(rpe_local0_search, 'Gateway', MockStart)
    monkeypatch.setattr(rpe_pbs.Gateway, 'call', lambda *a, **k: pytest.fail('network call during prepare'))
    monkeypatch.setattr(subprocess, 'run', lambda *a, **k: pytest.fail('external process during prepare'))
    put(run/'CONTROLLER_CONFIG.json', {'code_root':str(ROOT)})
    put(run/'APPLIED_SCOPE.json', dict(run_id=run.name, scope={}, problem_sha256=rpe_local0_search.digest(problem),
                                    round_requested_sha256=rpe_local0_search.digest(spec)))
    put(run/'PROBLEM.json', problem)
    put(run/'ROUND.requested.json', spec)
    return run, output, {host:str(remote/'inbox'/host) for host in hosts}


def prepare(tmp_path, monkeypatch, **kwargs):
    run, output, inboxes = prepared(tmp_path, monkeypatch, **kwargs)
    result = assignment.prepare(run, output, [f'{host}={path}' for host,path in inboxes.items()],
                                '/fixed/gateway.pyz', 'artificial only')
    return run, output, result


def test_prepare_two_nodes_one_fixed_plan_and_budget(tmp_path, monkeypatch):
    run, output, result = prepare(tmp_path, monkeypatch)
    plan = assignment.read(run/'PBS_PARTITION_PLAN.json')
    assert result['sessions'].keys() == set(HOSTS)
    assert len(set(result['sessions'].values())) == 2
    assert len(plan['packages']) == 2
    assert plan['settings']['file_assignment_shared_stop'] is True
    assert len({case for p in plan['parts'] for case in p['case_ids']}) == 4
    assert sum(p['q3_budget'] for p in plan['parts']) == 11
    assert plan['round']['max_new_q3_per_method'] == {'PR_DF':11}
    assert all(p['owner'] == 'pbs' for p in plan['parts'])
    _, multi, packets = assignment.selected_packets(output)
    assert multi and {p[0] for p in packets} == set(HOSTS)
    state = read_pbs_state(run/'distributed/pbs/STATE.json')
    assert set(state['allocations']) == set(result['sessions'].values())
    assert all(row['status'] == 'INTENT' for row in state['allocations'].values())
    for host, local, delivery, spec, root in packets:
        assert assignment.read(local/'OFFLINE_PLAN.json') == plan
        assert delivery['destination'].endswith('/'+host+'/'+spec['token'])
        assert spec['managed_reservation']['slot'] == 'reservation-'+host
        assert spec['profile']['pbs']['independent_root'] == str(root/'independent-search')
        assert str(root) in spec['profile']['pbs']['offline_plan']['path']


def test_single_packet_unchanged_and_undersized_or_different_quota_rejected(tmp_path, monkeypatch):
    run, output, result = prepare(tmp_path/'one', monkeypatch, hosts=HOSTS[:1])
    assert 'token' in result and 'sessions' not in result
    assert (output/'ASSIGNMENT.json').is_file()
    assert len(assignment.read(run/'PBS_PARTITION_PLAN.json')['packages']) == 1
    assert not assignment.selected_packets(output)[1]
    for name, options, text in [('small', {'width_count':1}, 'fewer independent packages'),
                                ('quota', {'shared_quota':False}, 'same molecule storage quota')]:
        run, output, parents = prepared(tmp_path/name, monkeypatch, **options)
        with pytest.raises(ValueError, match=text):
            assignment.prepare(run,output,[f'{h}={p}' for h,p in parents.items()],'/fixed/gateway.pyz','artificial')
        assert not (run/'LAUNCH.json').exists()


def test_publish_partial_failure_stop_all_and_no_repeated_qsub(tmp_path, monkeypatch):
    run, output, result = prepare(tmp_path, monkeypatch)
    calls=[]
    first, second = (result['sessions'][h] for h in HOSTS)
    def remote(args, **kwargs):
        calls.append(args)
        assert args[0] in ('ssh','scp')
        if args[0]=='ssh' and first in args[-1]:
            raise subprocess.CalledProcessError(1,args)
    monkeypatch.setattr(subprocess, 'run', remote)
    submitted=[]
    def qsub(args, **kwargs):
        assert '/opt/pbs/bin/qsub ' in args[-1]
        submitted.append(args[-1]); return '123.prism\n'
    monkeypatch.setattr(subprocess,'check_output',qsub)
    reply=assignment.publish(output,legacy_submit=True)
    assert reply['status']=='ASSIGNMENT_PUBLICATION_PENDING'
    assert reply['sessions'][HOSTS[1]]['status']=='CONTROL_JOB_SUBMITTED'
    assert len(submitted)==1 and second in submitted[0]
    assignment.publish(output,legacy_submit=True)
    assert len(submitted)==1
    calls.clear()
    stopped=assignment.request_stop(output)
    assert stopped['status']=='PBS_STOP_DELIVERY_PENDING'
    assert 'independent-search/STOP_REQUESTED.json' in calls[0][-1]
    assert any(first in cmd[-1] for cmd in calls) and any(second in cmd[-1] for cmd in calls)
    assert assignment.read(run/'STOP_REQUESTED.json')['reason']=='USER_REQUESTED_STOP'
    with pytest.raises(ValueError, match='no longer'):
        assignment.publish(output)


def test_two_existing_keepers_attach_and_report_distinct_sessions(tmp_path, monkeypatch):
    run, output, result = prepare(tmp_path, monkeypatch)
    _, _, packets=assignment.selected_packets(output)
    monkeypatch.setattr(assignment,'on_compute_node',lambda:None)
    monkeypatch.setattr(subprocess,'check_output',lambda *a,**k:'a'*40)
    monkeypatch.setattr(pilot.gateway,'submit_async',lambda *a,**k:pytest.fail('new PBS reservation'))
    observed={}
    monkeypatch.setattr(pilot,'physical',lambda pool, token, **kwargs:observed[token])
    for i,(host, local, delivery, spec, root) in enumerate(packets):
        pool=pilot.reserved_node_pool(root,spec['managed_reservation']['slot'])
        generation=pool/'allocations'/(str(i+1)*32); generation.mkdir(parents=True)
        pilot.atomic(pool/'CURRENT.json',dict(token=generation.name))
        pilot.atomic(generation/'SPEC.json',dict(token=generation.name,resources=spec['resources'],
            profile=dict(host_id=pool.name),run_managed=True,run_handoff=True))
        job=f'{i+1}.prism'
        observed[generation.name]=dict(status='R',job_id=job,scheduler=dict(Job_Name='RPE'+generation.name[:12],
            Resource_List=spec['resources'],resources_used={'walltime':'00:01:00'}))
        reply=assignment.apply(local)
        assert reply['pilot']==generation.name
        assert pilot.claim(pool,generation,job)==root/'allocations'/spec['token']
        assert assignment.apply(local)['pilot']==generation.name  # same intent, not a second session
    # One ended, one still running: do not report the fleet as fully stopped.
    first_token=result['sessions'][HOSTS[0]]
    def receipts(args,**kwargs):
        ended='{"returncode":0}' if first_token in args[-1] else 'null'
        return '\nAPPLIED.json\n{}\nHOLD.json\nnull\nSESSION_START.json\n{}\nSESSION_END.json\n'+ended+'\n'
    monkeypatch.setattr(subprocess,'check_output',receipts)
    status=assignment.status(output)
    assert status['status']=='STATUS_READ' and not status['all_sessions_ended']
    assert status['sessions'][HOSTS[0]]['SESSION_END.json']=={'returncode':0}


def test_two_workers_claim_disjoint_packages_and_shared_stop_fences_new_work(tmp_path, monkeypatch):
    run, output, result = prepare(tmp_path, monkeypatch)
    plan=assignment.read(run/'PBS_PARTITION_PLAN.json')
    _, _, packets=assignment.selected_packets(output)
    launched=[]
    class Child:
        returncode=None
        def poll(self): return self.returncode
    def launch(*args, **kwargs):
        launched.append(args); return Child()
    searches=[]
    for host, _, _, spec, root in packets:
        directory=root/'allocations'/spec['token']; directory.mkdir(parents=True)
        worker=OfflineSearch(plan,spec['profile'],directory,
            {'cpu_count':4,'maximum_slots':4,'memory_bytes':8*1024**3},popen=launch)
        worker.validated_entry=ROOT/'scripts/run_rpe_method_optimizer.py'
        searches.append(worker)
        assert worker.advance(disconnected=False,runnable=True,batch=4)
    assert searches[0].part!=searches[1].part
    scopes=[assignment.read(s.part/'ROUND.json')['hchain']['case_ids'] for s in searches]
    assert not set(scopes[0]) & set(scopes[1])
    assert set(scopes[0]) | set(scopes[1]) == {'case-1','case-2','case-3','case-4'}
    put(searches[0].directory/'STOP_REQUESTED.json', {'reason':'USER_REQUESTED_STOP'})
    for s in searches:
        assert s.advance(disconnected=False,runnable=True,batch=4)
        assert (s.part/'STOP_REQUESTED.json').is_file()
        s.process.returncode=0
        assert not s.advance(disconnected=False,runnable=True,batch=4)
    assert len(launched)==2


def test_end_inventory_handoff_needs_all_sessions_and_packages(tmp_path, monkeypatch):
    run, output, result = prepare(tmp_path, monkeypatch)
    plan=assignment.read(run/'PBS_PARTITION_PLAN.json')
    _, _, packets=assignment.selected_packets(output)
    monkeypatch.setattr(assignment, 'on_compute_node', lambda:None)
    jobs={}
    for i,(host, _, _, spec, root) in enumerate(packets):
        directory=root/'allocations'/spec['token']
        put(directory/'SPEC.json',spec)
        put(directory/'SESSION_START.json',{'job_id':f'{i}.prism'})
        jobs[host]=f'{i}.prism'
        put(directory/'PILOT.json',{'managed_host':host,'token':str(i)*32})
        if i==0: put(directory/'SESSION_END.json',{'reason':'WORKER_EXIT','returncode':0})
    path=Path(packets[0][3]['profile']['pbs']['offline_plan']['path'])
    put(path,plan)
    with pytest.raises(FileNotFoundError):
        assignment.ended_inventory(path,result['sessions'])
    put(root/'allocations'/result['sessions'][HOSTS[1]]/'SESSION_END.json',{'reason':'WORKER_EXIT','returncode':0})
    part=root/'independent-search'/'parts'/plan['packages'][0]['id']
    queue=part/'distributed/QUEUE.sqlite3'; queue.parent.mkdir(parents=True)
    (part/'OWNER.lock').touch()
    with sqlite3.connect(queue) as db:
        db.execute('CREATE TABLE jobs(job_id,method,state,attempt_id,request_sha256)')
        db.execute("INSERT INTO jobs VALUES('job','PR_DF','UNKNOWN','attempt','sha')")
    held=assignment.ended_inventory(path,result['sessions'])
    assert held['status']=='HOLD'
    assert held['packages'][part.name]['unresolved'][0]['attempt_id']=='attempt'
    with sqlite3.connect(queue) as db: db.execute("UPDATE jobs SET state='ACCEPTED'")
    inventory=assignment.ended_inventory(path,result['sessions'])
    assert inventory['status']=='PASS'
    assert inventory['packages'][plan['packages'][1]['id']]['unstarted'] is True
    launch=assignment.read(run/'LAUNCH.json')
    ended=dict(session_ends={h:r['session_end'] for h,r in inventory['sessions'].items()},pbs_jobs=jobs)
    allocations=read_pbs_state(run/'distributed/pbs/STATE.json')['allocations']
    assert rpe_pbs.file_assignment_fleet_recovery(launch,ended,inventory,plan,allocations,root.name)==inventory['sessions']
    with pytest.raises(ValueError,match='settled final fleet inventory'):
        rpe_pbs.file_assignment_fleet_recovery(launch,ended,held,plan,allocations,root.name)
    # A settled inventory and already exported compact reports can be
    # collected in one explicit SCP operation sequence, without a gateway.
    from shutil import copyfile
    from trottertracks import rpe_pbs_offline
    reports=root/'independent-search'/'reports'/part.name
    put(reports/'ROUND_RESULT.json',{'fixture':'saved summary'})
    inventory['packages'][part.name]['coverage']={'counts':inventory['packages'][part.name]['counts'],
        'reports':{'ROUND_RESULT.json':(reports/'ROUND_RESULT.json').stat().st_size}}
    saved=tmp_path/'inventory.json';put(saved,inventory)
    def scp(args,**kwargs):
        assert args[0]=='scp'
        copyfile(args[-2].split(':',1)[1],args[-1])
    monkeypatch.setattr(subprocess,'run',scp)
    merged=[]
    monkeypatch.setattr(rpe_pbs_offline,'publish_partition_view',lambda run:merged.append(run))
    assert assignment.collect_reports(output,saved)['status']=='REPORTS_COLLECTED'
    assert merged==[run]
    assert (run/'distributed/pbs/offline-history/reports'/part.name/'ROUND_RESULT.json').read_bytes()==(reports/'ROUND_RESULT.json').read_bytes()
    assert not (run/'EXIT.json').exists()  # summary transfer is not raw result adoption
    # Exercise the ordinary handoff reader after simulated explicit raw-result
    # reconciliation, not by turning report collection into an EXIT writer.
    put(run/'STOP_REQUESTED.json', {'reason':'USER_REQUESTED_STOP'})
    put(run/'EXIT.json',dict(ended,invocation_id=launch['invocation_id']))
    successor=tmp_path/'successor';put(successor/'PROBLEM.json',assignment.read(run/'PROBLEM.json'))
    settings=assignment.read(run/'ROUND.requested.json')['executor']['distributed']['pbs']
    settings.pop('managed_reservations')
    settings['managed_run_handoff']={'parent_run_id':run.name,'sessions':result['sessions']}
    actual=rpe_pbs.managed_run_handoff(successor,settings,[run])
    assert {host:row['job_id'] for host,row in actual.items()}==jobs


def test_mixed_named_and_retained_reservations_have_disjoint_hosts():
    distributed={'pbs':{'workers':[{'host_id':h} for h in HOSTS],
        'managed_run_handoff':{'parent_run_id':'old','sessions':{HOSTS[0]:'original'}}}}
    selected=rpe_pbs.select_named_pbs_reservations(distributed,{HOSTS[1]:'spare'},list(HOSTS))
    assert set(selected)==set(HOSTS)
    assert rpe_pbs.managed_reservation_slots(distributed['pbs'])=={HOSTS[1]:'spare'}
    with pytest.raises(ValueError,match='distinct named reservation'):
        rpe_pbs.managed_reservation_slots(dict(distributed['pbs'],managed_reservations={HOSTS[0]:'spare'}))


def test_worker_control_observes_shared_stop_even_if_session_delivery_failed(tmp_path, monkeypatch):
    import importlib.util
    from trottertracks import rpe_pbs_worker, rpe_q3_worker
    # The launcher normally provides this operational alias from its zipapp.
    monkeypatch.setitem(sys.modules,'trottertracks._collection_q3_worker',rpe_q3_worker)
    source=importlib.util.spec_from_file_location('trottertracks._collection_pbs_worker',
        ROOT/'src/trottertracks/_pipeline_pbs_worker.py')
    pipeline=importlib.util.module_from_spec(source);source.loader.exec_module(pipeline)
    durable = tmp_path/'independent-search'; durable.mkdir()
    directory = tmp_path/'allocation'; directory.mkdir()
    for cls in (rpe_pbs_worker.AllocationWorker, pipeline.AllocationWorker):
        worker = object.__new__(cls)
        worker.directory = directory
        worker.profile = {'pbs':{'independent_root':str(durable),'file_assignment_shared_stop':True}}
        assert worker.control() == {}
        put(durable/'STOP_REQUESTED.json',{'reason':'USER_REQUESTED_STOP'})
        assert worker.control() == {'stop':True,'release_when_idle':True}
        worker.profile['pbs'].pop('file_assignment_shared_stop')
        assert worker.control() == {}  # old fixed plans remain unaffected
        (durable/'STOP_REQUESTED.json').unlink()


def test_inventory_accepts_positive_detach_before_start_but_not_missing_receipt(tmp_path, monkeypatch):
    run, output, result = prepare(tmp_path, monkeypatch)
    _, _, packets = assignment.selected_packets(output)
    plan = assignment.read(run/'PBS_PARTITION_PLAN.json')
    root = packets[0][4]
    path = Path(packets[0][3]['profile']['pbs']['offline_plan']['path']); put(path,plan)
    monkeypatch.setattr(assignment,'on_compute_node',lambda:None)
    for token in result['sessions'].values():
        pilot.stop_session(root/'allocations'/token)
    inventory = assignment.ended_inventory(path,result['sessions'])
    assert inventory['status']=='PASS'
    assert all(row['detached_before_start'] for row in inventory['sessions'].values())
    ended = dict(session_ends={host:r['session_end'] for host,r in inventory['sessions'].items()},
                 pbs_jobs=dict.fromkeys(HOSTS))
    launch = assignment.read(run/'LAUNCH.json')
    allocations = read_pbs_state(run/'distributed/pbs/STATE.json')['allocations']
    assert rpe_pbs.file_assignment_fleet_recovery(launch,ended,inventory,plan,allocations,root.name)==inventory['sessions']
    (root/'allocations'/result['sessions'][HOSTS[0]]/'SESSION_END.json').unlink()
    with pytest.raises(FileNotFoundError):
        assignment.ended_inventory(path,result['sessions'])
