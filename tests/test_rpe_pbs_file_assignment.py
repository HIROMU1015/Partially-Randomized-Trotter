import hashlib
import json
from pathlib import Path
import sys
from unittest.mock import patch

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))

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
