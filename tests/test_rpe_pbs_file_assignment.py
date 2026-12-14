from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
from threading import Event
from types import SimpleNamespace
from unittest.mock import patch

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'src'), str(ROOT/'scripts')]

import rpe_pbs_file_assignment as assignment
import rpe_pbs_pilot as pilot


def fixture(tmp_path, molecule=None):
    base = tmp_path/'molecules'/molecule if molecule else tmp_path
    root = base/('a'*20)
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
    if molecule:
        plan['problem'] = {'problem':{'system':molecule}}
        plan['round']['executor'] = {'distributed':{'pbs':{'molecule_directory':molecule}}}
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


def test_pf_fixed_inputs_are_restored_in_the_mapped_provider_before_attachment(tmp_path):
    root, _, _, _, spec, plan, _ = fixture(tmp_path)
    provider = dict(root='/source/provider', source='f'*40, base_source='a'*40)
    plan['round']['pf_price_recheck_provider'] = provider
    original_entry = '/source/original/scripts/prepare_pf_candidate.py'
    plan['round']['pf_completion'] = dict(entry=original_entry)
    remote = str(tmp_path/'fixed/provider')
    base = tmp_path/'fixed/original'
    plan['settings']['path_map'] = {'/source': '/general', '/source/provider': remote,
                                   original_entry: str(base/'scripts/prepare_pf_candidate.py')}
    sha = hashlib.sha256(assignment.encode(plan)).hexdigest()
    spec['profile']['pbs']['offline_plan'] = dict(sha256=sha,
        path=str(root/'offline-plans'/(sha+'.json')))
    packet = tmp_path/'fixed-pf'
    payload = dict(source=provider['source'], blobs={})
    base_payload = dict(source=provider['base_source'], blobs={})
    assignment.exact_file(packet/'OFFLINE_PLAN.json', assignment.encode(plan))
    assignment.exact_file(packet/'ASSIGNMENT.json', assignment.encode(
        dict(root=str(root), spec=spec, pf_provider_inputs=payload, pf_base_provider_inputs=base_payload)))

    observed = []
    def restore(fixed, delivery, *, evidence_repo):
        observed.append((fixed, delivery, evidence_repo))
    def attach(*args):
        code_root = Path(plan['settings']['code_root'])
        assert observed == [(dict(provider, root=remote), payload, code_root),
                            (dict(root=str(base), source=provider['base_source']), base_payload, code_root)]
        return dict(pilot='original')
    recovery = dict(assignment.pf_input_recovery(assignment.ROOT), restore_inputs=restore)
    with patch.object(assignment, 'on_compute_node'), \
         patch.object(assignment.subprocess, 'check_output', return_value='e'*40), \
         patch.object(assignment, 'pf_input_recovery', return_value=recovery), \
         patch.object(pilot, 'attach_managed', side_effect=attach):
        assert assignment.apply(packet)['pilot'] == 'original'


@pytest.mark.parametrize('molecule', [None, 'H6'])
def test_new_keeper_inbox_is_scoped_to_its_generation(tmp_path, molecule):
    root, pool, generation, packet, spec, plan, observed = fixture(tmp_path, molecule)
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
    assert pool == tmp_path/'reserved-nodes/managed-nodes/standby'
    assert pilot.claim(pool, generation, '123.prism') == root/'allocations'/spec['token']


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
        execute.side_effect = [SimpleNamespace(stdout='staged\n'), None, SimpleNamespace(stdout='published\n')]
        assert assignment.publish(packet)['status'] == 'ASSIGNMENT_PUBLISHED'
        submit.assert_not_called()
        commands = [call.args[0] for call in execute.call_args_list]
        assert [command[0] for command in commands] == ['ssh', 'scp', 'ssh']
        assert all('python' not in ' '.join(command).lower() for command in commands)
        assert all('ConnectTimeout=60' in command for command in commands)
        assert execute.call_args_list[0].kwargs['timeout'] == 80
        assert execute.call_args_list[-1].kwargs['timeout'] == 80
        assert 'mv -T -n' in commands[-1][-1]
    with patch.object(assignment.subprocess, 'run') as execute:
        assignment.request_stop(packet)
        assert (run/'STOP_REQUESTED.json').is_file()
        assert len(execute.call_args_list) == 1
        assert 'ConnectTimeout=60' in execute.call_args.args[0]
        assert execute.call_args.kwargs['timeout'] == 80
        assert '"stop":true' in execute.call_args.args[0][-1]
        with pytest.raises(ValueError, match='no longer'):
            assignment.publish(packet)


def scheduler_reply(job_id, token, state, **overrides):
    job = dict(Job_Name='RPE'+token[:12], Job_Owner='operator@prism', job_state=state,
               Output_Path=f'prism:/runs/reserved-nodes/managed-nodes/slot/allocations/{token}/PBS.stdout',
               exec_host='CPUcluster019/0*96')
    job.update(overrides)
    return SimpleNamespace(returncode=0, stderr='', stdout='operator\n'+json.dumps({'Jobs': {job_id: job}}))


@pytest.mark.parametrize(('final_state', 'expected'), [('F', 'PBS_JOB_ENDED'), ('R', 'PBS_EXIT_PENDING')])
def test_explicit_pbs_cancellation_checks_exact_scheduler_end(final_state, expected):
    job, token = '123.prism', 'a'*32
    with patch.object(assignment.subprocess, 'run', side_effect=[
            scheduler_reply(job, token, 'R'), SimpleNamespace(returncode=0),
            scheduler_reply(job, token, final_state)]) as execute:
        result = assignment.cancel_pbs_job('prism', job, token, wait_seconds=0)
    assert result['status'] == expected
    assert result['cancellation'] == 'ACCEPTED'
    assert result['job_state'] == final_state
    commands = [call.args[0][-1] for call in execute.call_args_list]
    assert commands == [f'id -un && exec /opt/pbs/bin/qstat -x -f -F json {job}',
                        f'/opt/pbs/bin/qdel {job}',
                        f'id -un && exec /opt/pbs/bin/qstat -x -f -F json {job}']


@pytest.mark.parametrize('overrides', [dict(Job_Owner='other@prism'), dict(Job_Name='other'),
                                      dict(Output_Path='prism:/runs/allocations/another/PBS.stdout')])
def test_pbs_cancellation_refuses_mismatched_keeper(overrides):
    job, token = '123.prism', 'a'*32
    with patch.object(assignment.subprocess, 'run', return_value=scheduler_reply(job, token, 'R', **overrides)) as execute:
        with pytest.raises(ValueError, match='selected keeper'):
            assignment.cancel_pbs_job('prism', job, token)
    execute.assert_called_once()


@pytest.mark.parametrize(('state', 'expected', 'cancellation'), [
    ('E', 'PBS_EXIT_PENDING', 'ALREADY_EXITING'), ('F', 'PBS_JOB_ENDED', 'NOT_SENT')])
def test_pbs_cancellation_does_not_resend_to_exiting_or_ended_job(state, expected, cancellation):
    job, token = '123.prism', 'a'*32
    with patch.object(assignment.subprocess, 'run', return_value=scheduler_reply(job, token, state)) as execute:
        result = assignment.cancel_pbs_job('prism', job, token, wait_seconds=0)
    assert (result['status'], result['cancellation']) == (expected, cancellation)
    assert all('/opt/pbs/bin/qstat' in call.args[0][-1] for call in execute.call_args_list)


def test_qdel_reply_loss_leaves_status_unconfirmed_without_resending():
    job, token = '123.prism', 'a'*32
    with patch.object(assignment.subprocess, 'run', side_effect=[
            scheduler_reply(job, token, 'R'), subprocess.TimeoutExpired('ssh', 80)]) as execute:
        result = assignment.cancel_pbs_job('prism', job, token)
    assert (result['status'], result['cancellation']) == ('PBS_CANCELLATION_UNCONFIRMED', 'UNCONFIRMED')
    assert execute.call_count == 2


def test_qdel_acceptance_does_not_substitute_for_pbs_job_history():
    job, token = '123.prism', 'a'*32
    absent = SimpleNamespace(returncode=153, stdout='operator\n', stderr='qstat: Unknown Job Id 123.prism')
    with patch.object(assignment.subprocess, 'run', side_effect=[
            scheduler_reply(job, token, 'R'), SimpleNamespace(returncode=0), absent]):
        result = assignment.cancel_pbs_job('prism', job, token)
    assert (result['status'], result['cancellation']) == ('PBS_JOB_UNCONFIRMED', 'ACCEPTED')


@pytest.mark.parametrize('interruption', ['partial_copy', 'lost_rename_reply', 'offline_after_rename'])
def test_publish_resumes_the_same_token_after_interruption(tmp_path, monkeypatch, interruption):
    _, _, generation, packet, spec, _, _ = fixture(tmp_path)
    run = tmp_path/'local-run'
    destination = generation/'assignments'/spec['token']
    assignment.exact_file(run/'LAUNCH.json', assignment.encode(dict(mode='PBS_FILE_ASSIGNMENT',
        token=spec['token'], packet=str(packet))))
    assignment.exact_file(packet/'DELIVERY.json', assignment.encode(dict(run=str(run),
        token=spec['token'], destination=str(destination), ssh_alias='prism')))
    (packet/'attach.pbs').write_text('#!/bin/bash\n')
    real_run = subprocess.run
    copies = []
    interrupted = False
    reconnect_failed = False

    def execute(command, **options):
        nonlocal interrupted, reconnect_failed
        if command[0] == 'scp':
            staging = Path(command[-1].split(':', 1)[1])
            copies.append(staging)
            for source in map(Path, command[-4:-1]):
                (staging/source.name).write_bytes(source.read_bytes())
                if interruption == 'partial_copy' and not interrupted:
                    interrupted = True
                    raise subprocess.TimeoutExpired(command, 20)
            return
        assert command[0] == 'ssh'
        shell = command[-1]
        if interruption == 'offline_after_rename' and interrupted and not reconnect_failed:
            reconnect_failed = True
            raise subprocess.TimeoutExpired(command, 20)
        result = real_run(['/bin/sh', '-c', shell], **options)
        if 'mv -T -n' in shell and interruption != 'partial_copy' and not interrupted:
            interrupted = True
            raise subprocess.TimeoutExpired(command, 20)
        return result

    monkeypatch.setattr(subprocess, 'run', execute)
    receipt = packet/'PUBLISHED.json'
    if interruption == 'offline_after_rename':
        with pytest.raises(subprocess.TimeoutExpired):
            assignment.publish(packet)
        assert destination.is_dir() and not receipt.exists()
    assert assignment.publish(packet)['token'] == spec['token']
    count = 2 if interruption == 'partial_copy' else 1
    assert interrupted and len(copies) == count
    for name in ('ASSIGNMENT.json', 'OFFLINE_PLAN.json', 'attach.pbs'):
        assert (destination/name).read_bytes() == (packet/name).read_bytes()
    receipt.unlink()
    assert assignment.publish(packet)['token'] == spec['token']
    assert len(copies) == count
    receipt.unlink()
    (destination/'attach.pbs').write_text('different packet\n')
    with pytest.raises(ValueError, match='differs from the selected packet'):
        assignment.publish(packet)
    assert not receipt.exists() and len(copies) == count
    assert (destination/'attach.pbs').read_text() == 'different packet\n'


def test_legacy_control_job_is_submitted_once_without_login_python(tmp_path):
    root, _, generation, packet, spec, _, _ = fixture(tmp_path)
    run = tmp_path/'local-run'
    assignment.exact_file(run/'LAUNCH.json', assignment.encode(dict(mode='PBS_FILE_ASSIGNMENT',
        token=spec['token'], packet=str(packet))))
    assignment.exact_file(packet/'DELIVERY.json', assignment.encode(dict(run=str(run),
        token=spec['token'], destination=str(tmp_path/'remote'/spec['token']), ssh_alias='prism')))
    (packet/'attach.pbs').write_text('#!/bin/bash\n')
    with patch.object(assignment.subprocess, 'run',
                      side_effect=[SimpleNamespace(stdout='staged\n'), None, SimpleNamespace(stdout='published\n')]), \
            patch.object(assignment.subprocess, 'check_output', return_value='456.prism\n') as submit:
        assert assignment.publish(packet, legacy_submit=True)['job_id'] == '456.prism'
        assert '/opt/pbs/bin/qsub -f ' in submit.call_args.args[0][-1]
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
        assert 'ConnectTimeout=60' in command and kwargs['timeout'] == 80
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


def prepared(tmp_path, monkeypatch, hosts=HOSTS, width_count=4, *, shared_quota=True,
             stage_capabilities=None, molecule_directory=False, system='H8', packages_per_node=1):
    run, output, remote = tmp_path/'run', tmp_path/'packet', tmp_path/'remote'
    problem = dict(problem={'system':system})
    settings = dict(mode='independent', code_root=str(ROOT), interpreter=sys.executable,
                    source='a'*40, packages_per_node=packages_per_node, memory_bytes_per_task=1024**3)
    quota = dict(limit_bytes=50*1024**3, roots=[str(remote/'older-h8' if molecule_directory else remote)],
                 sample_path=str(remote/'storage.json'))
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
    if stage_capabilities is not None:
        distributed['host_stage_capabilities'] = stage_capabilities
    spec = dict(science_approved=True, methods=['PR_DF'], round_id='fixed',
        max_new_q3_per_method={'PR_DF':11}, hchain={'pbs_offline_search':settings},
        executor={'distributed':distributed})
    if molecule_directory:
        rpe_pbs.pin_molecule_directory(distributed, spec['hchain'], problem)
    fixed = dict(owner='artificial', binding={'system':system}, scope={'price_paths':1}, designs=[],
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
    put(run/'CONTROLLER_CONFIG.json', {'code_root':str(ROOT), 'state_directory':str(tmp_path/'state')})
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


@pytest.mark.parametrize('system', ['H2', 'H4', 'H6', 'H8'])
@pytest.mark.parametrize('hosts', [HOSTS[:1], HOSTS, (*HOSTS, 'pbs-c')])
def test_scoped_assignment_keeps_one_budget_for_either_node_count(tmp_path, monkeypatch, system, hosts):
    run, output, _ = prepare(tmp_path, monkeypatch, system=system, hosts=hosts, packages_per_node=2)
    plan = assignment.read(run/'PBS_PARTITION_PLAN.json')
    assert len(plan['packages']) == (1 if len(hosts) == 1 else 4)
    assert (plan['settings'].get('file_assignment_shared_stop') is True) == (len(hosts) > 1)
    assert sorted(cid for part in plan['parts'] for cid in part['case_ids']) == [f'case-{i}' for i in range(1, 5)]
    assert sum(part['q3_budget'] for part in plan['parts']) == 11
    _, multi, packets = assignment.selected_packets(output)
    assert multi == (len(hosts) > 1)
    assert len(packets) == len(hosts)


@pytest.mark.parametrize('molecule_directory', [False, True])
def test_prepare_two_nodes_one_fixed_plan_and_budget(tmp_path, monkeypatch, molecule_directory):
    run, output, result = prepare(tmp_path, monkeypatch, molecule_directory=molecule_directory)
    plan = assignment.read(run/'PBS_PARTITION_PLAN.json')
    assert result['sessions'].keys() == set(HOSTS)
    assert len(set(result['sessions'].values())) == 2
    assert len(plan['packages']) == 2
    assert plan['settings']['file_assignment_shared_stop'] is True
    assert plan['settings']['common_controller'] is True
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
        assert spec['profile']['pbs']['offline_common_controller'] is True
        assert str(root) in spec['profile']['pbs']['offline_plan']['path']
        if molecule_directory:
            assert root.parent == tmp_path/'remote/molecules/H8'
            assert str(root) in spec['profile']['storage_limit']['roots']
            assert pilot.reserved_node_pool(root, spec['managed_reservation']['slot']) == (
                tmp_path/'remote/reserved-nodes/managed-nodes'/('reservation-'+host))
            with pytest.raises(ValueError, match='fixed molecule directory'):
                assignment.validate(root.parent.with_name('H6')/root.name, spec, plan)
        else:
            assert root.parent == tmp_path/'remote'
    fleet = {host: spec for host, _, _, spec, _ in packets}
    for spec in fleet.values():
        spec['profile']['storage_limit'].update(limit_bytes=100*1024**3,
            reclaim_start_bytes=40*1024**3, reclaim_target_bytes=35*1024**3)
    assignment.validate_fleet(plan, fleet)
    fleet[HOSTS[0]]['profile']['storage_limit']['reclaim_target_bytes'] = 34*1024**3
    with pytest.raises(ValueError, match='same molecule storage quota, cleanup policy'):
        assignment.validate_fleet(plan, fleet)
    fleet[HOSTS[0]]['profile']['storage_limit'].update(reclaim_target_bytes=35*1024**3,
                                                      reclaim_ended_provider_sources=True)
    with pytest.raises(ValueError, match='same molecule storage quota, cleanup policy'):
        assignment.validate_fleet(plan, fleet)


def test_single_packet_unchanged_and_undersized_or_different_quota_rejected(tmp_path, monkeypatch):
    run, output, result = prepare(tmp_path/'one', monkeypatch, hosts=HOSTS[:1])
    assert 'token' in result and 'sessions' not in result
    assert (output/'ASSIGNMENT.json').is_file()
    assert len(assignment.read(run/'PBS_PARTITION_PLAN.json')['packages']) == 1
    assert not assignment.selected_packets(output)[1]
    for name, options, text in [('small', {'width_count':1}, 'fewer independent packages'),
                                ('quota', {'shared_quota':False}, 'same molecule storage quota'),
                                ('stage', {'stage_capabilities':{HOSTS[0]:['signal','q3'],HOSTS[1]:['q3']}}, 'ineligible stage')]:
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
        if args[0] == 'ssh':
            return SimpleNamespace(stdout='staged\n' if 'mkdir -p' in args[-1] else 'published\n')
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
    def import_probe(command, **kwargs):
        assert command[-2:]==['run_rpe_method_optimizer.py','--check-imports']
        assert Path(command[2]).name=='run_rpe_pbs_controller.py'
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(subprocess,'run',import_probe)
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
        return '\nAPPLIED.json\n{}\nHOLD.json\nnull\nSESSION_START.json\n{}\nSESSION_END.json\n'+ended+'\nALLOCATION_END.json\nnull\n'
    monkeypatch.setattr(subprocess,'check_output',receipts)
    status=assignment.status(output)
    assert status['status']=='STATUS_READ' and not status['all_sessions_ended']
    assert status['sessions'][HOSTS[0]]['SESSION_END.json']=={'returncode':0}


def test_late_packet_only_writes_stop_fence_before_locked_keeper_attachment(tmp_path,monkeypatch):
    _,output,_=prepare(tmp_path,monkeypatch)
    _,_,packets=assignment.selected_packets(output)
    _,packet,_,spec,root=packets[0]
    put(root/'independent-search'/'STOP_REQUESTED.json',{'reason':'USER_REQUESTED_STOP'})
    monkeypatch.setattr(assignment,'on_compute_node',lambda:None)
    monkeypatch.setattr(subprocess,'check_output',lambda *args,**kwargs:'a'*40)
    def import_probe(command, **kwargs):
        assert command[-1]=='--check-imports'
        assert command[-2]=='run_rpe_method_optimizer.py'
        assert Path(command[2]).name=='run_rpe_pbs_controller.py'
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(subprocess,'run',import_probe)
    session=root/'allocations'/spec['token']
    def attach(root_arg,selected):
        assert assignment.read(session/'CONTROL.json')['stop'] is True
        assert not (session/'SESSION_END.json').exists()
        # The actual keeper has the ownership lock at this point.
        pilot.stop_session(session)
        return {'stopped_before_registration':True}
    monkeypatch.setattr(pilot,'attach_managed',attach)
    assert assignment.apply(packet)['stopped_before_registration'] is True
    assert assignment.read(session/'SESSION_END.json')['reason']=='DETACHED_BEFORE_START'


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


def test_package_can_move_to_compatible_node_with_different_actual_capacity(tmp_path, monkeypatch):
    run, output, result = prepare(tmp_path, monkeypatch)
    plan=assignment.read(run/'PBS_PARTITION_PLAN.json')
    _, _, packets=assignment.selected_packets(output)
    class Child:
        returncode=None
        def poll(self): return self.returncode
    searches=[]
    for n,(host, _, _, spec, root) in zip((2,4),packets):
        directory=root/'allocations'/spec['token'];directory.mkdir(parents=True)
        worker=OfflineSearch(plan,spec['profile'],directory,
            {'cpu_count':n,'maximum_slots':n,'memory_bytes':n*2*1024**3},popen=lambda *a,**k:Child())
        worker.validated_entry=ROOT/'scripts/run_rpe_method_optimizer.py'
        searches.append(worker)
        assert worker.advance(disconnected=False,runnable=True,batch=n)
    first,second=searches
    original=first.part
    before=assignment.read(original/'ROUND.json')
    assert before['executor']['max_concurrent_jobs']==2
    assert first.advance(disconnected=False,runnable=True,batch=2,stop=True)
    first.process.returncode=0
    assert not first.advance(disconnected=False,runnable=True,batch=2,stop=True)
    put(second.part/'SEARCH_TERMINATION.json',{'reason':'HCHAIN_SCOPE_COMPLETE'})
    second.process.returncode=0
    assert second.advance(disconnected=False,runnable=True,batch=4)
    assert second.part==original
    current=assignment.read(original/'ROUND.json')
    assert current['executor']['max_concurrent_jobs']==4
    assert current['hchain']==before['hchain'] and current['max_new_q3_per_method']==before['max_new_q3_per_method']
    assert (original/'technical-stop-history').is_dir()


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
    monkeypatch.setattr(pilot,'physical',lambda *args,**kwargs:dict(job_id='1.prism',status='R',scheduler={'job_state':'R'}))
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
    monkeypatch.setattr(rpe_pbs_offline,'publish_partition_view',lambda run,**kwargs:merged.append(run))
    assert assignment.collect_reports(output,saved)['status']=='REPORTS_COLLECTED'
    assert merged==[run]
    assert (run/'distributed/pbs/offline-history/reports'/part.name/'ROUND_RESULT.json').read_bytes()==(reports/'ROUND_RESULT.json').read_bytes()
    assert not (run/'EXIT.json').exists()  # summary transfer is not raw result adoption
    # Archive maintenance may recognize the positively ended fleet without
    # treating its summary inventory as a local EXIT or accepted raw result.
    from compact_rpe_central_archives import archive_writers_active
    assert archive_writers_active([run])  # automatic maintenance is unchanged
    assert not archive_writers_active([run],allow_partial=True)
    recovery=run/'PBS_FILE_ASSIGNMENT_RECOVERY.json'
    original=recovery.read_bytes()
    for change in ('missing_host','unresolved','wrong_plan'):
        bad=json.loads(original)
        if change=='missing_host':bad['sessions'].pop(next(iter(bad['sessions'])))
        elif change=='unresolved':next(iter(bad['packages'].values()))['unresolved']=[{'job_id':'held'}]
        else:bad['plan_sha256']='0'*64
        recovery.write_text(json.dumps(bad))
        assert archive_writers_active([run],allow_partial=True)
    recovery.write_bytes(original)
    assert not (run/'EXIT.json').exists()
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
    # The other packet never reached a keeper; the ordinary STOP files are
    # sufficient to reconcile the exact *unregistered* token under its lock.
    put(root/'independent-search'/'STOP_REQUESTED.json',{'reason':'USER_REQUESTED_STOP'})
    inventory=assignment.ended_inventory(path,result['sessions'])
    assert inventory['status']=='PASS' and inventory['sessions'][HOSTS[0]]['detached_before_start']


def test_expired_reservation_uses_scheduler_evidence_not_invented_session_end(tmp_path,monkeypatch):
    from rpe_hchain_preparation_reuse import ended_pbs_preparation_part
    run,output,result=prepare(tmp_path,monkeypatch)
    _,_,packets=assignment.selected_packets(output);plan=assignment.read(run/'PBS_PARTITION_PLAN.json')
    monkeypatch.setattr(assignment,'on_compute_node',lambda:None)
    for i,(host,_,_,spec,root) in enumerate(packets):
        session=root/'allocations'/spec['token'];put(session/'SPEC.json',spec)
        put(session/'PILOT.json',{'managed_host':host,'token':str(i)*32})
        put(session/'SESSION_START.json',{'job_id':f'{i}.pbs'})
        if i==0:put(session/'SESSION_END.json',{'reason':'WORKER_EXIT','returncode':0})
    path=Path(packets[0][3]['profile']['pbs']['offline_plan']['path']);put(path,plan)
    monkeypatch.setattr(pilot,'physical',lambda *args,**kwargs:dict(job_id='1.pbs',status='F',
        scheduler={'job_state':'F','Job_Name':'RPE'+'1'*12}))
    inventory=assignment.ended_inventory(path,result['sessions'])
    assert inventory['status']=='PASS'
    expired=inventory['sessions'][HOSTS[1]]
    assert expired['session_end'] is None and expired['allocation_end']['job_state']=='F'
    assert not (root/'allocations'/expired['session']/'SESSION_END.json').exists()
    assert ended_pbs_preparation_part(dict(session_directory=str(root/'allocations'/expired['session']),
        pbs_job='1.pbs',package=plan['packages'][0]['id'])).name==plan['packages'][0]['id']
    ended=dict(session_ends={h:r['session_end'] for h,r in inventory['sessions'].items()},
        pbs_jobs={h:r['session_start']['job_id'] for h,r in inventory['sessions'].items()},
        allocation_ends={HOSTS[1]:expired['allocation_end']})
    launch=assignment.read(run/'LAUNCH.json');allocations=read_pbs_state(run/'distributed/pbs/STATE.json')['allocations']
    assert rpe_pbs.file_assignment_fleet_recovery(launch,ended,inventory,plan,allocations,root.name)==inventory['sessions']


def test_partial_report_collection_preserves_other_packages_and_allows_later_final(tmp_path, monkeypatch):
    run, output, result=prepare(tmp_path,monkeypatch)
    plan=assignment.read(run/'PBS_PARTITION_PLAN.json')
    _,_,packets=assignment.selected_packets(output)
    root=packets[0][4]
    from shutil import copyfile
    from trottertracks import rpe_pbs_offline
    packages={}
    for i,unit in enumerate(plan['packages']):
        part=unit['id']; report=root/'independent-search'/'reports'/part/'ROUND_RESULT.json'
        put(report,{'fixture':'partial' if i==0 else 'settled'})
        packages[part]=dict(counts={'PR_DF':{'UNKNOWN':1}} if i==0 else {},
            unresolved=[{'job_id':'held'}] if i==0 else [],
            coverage=dict(counts={},termination={'reason':'HCHAIN_SCOPE_COMPLETE'},
                reports={'ROUND_RESULT.json':report.stat().st_size}))
    inventory=dict(status='HOLD',namespace=root.name,plan_sha256=hashlib.sha256(assignment.encode(plan)).hexdigest(),
        sessions={host:{'session':token} for host,token in result['sessions'].items()},packages=packages)
    saved=tmp_path/'inventory.json';put(saved,inventory)
    monkeypatch.setattr(subprocess,'run',lambda args,**kwargs:copyfile(args[-2].split(':',1)[1],args[-1]))
    monkeypatch.setattr(rpe_pbs_offline,'publish_partition_view',lambda *args,**kwargs:None)
    reply=assignment.collect_reports(output,saved)
    assert reply['status']=='REPORTS_PARTIAL' and len(reply['pending_packages'])==1
    coverage=assignment.read(run/'distributed/pbs/offline-history/coverage/file-assignment-final.json')['parts']
    first=plan['packages'][0]['id'];second=plan['packages'][1]['id']
    assert 'termination' not in coverage[first] and coverage[second]['termination']['reason']=='HCHAIN_SCOPE_COMPLETE'
    assert not (run/'PBS_FILE_ASSIGNMENT_RECOVERY.json').exists()
    inventory['status']='PASS';row=packages[first];row.update(counts={},unresolved=[])
    report=root/'independent-search'/'reports'/first/'ROUND_RESULT.json';put(report,{'fixture':'new final'})
    row['coverage']['reports']['ROUND_RESULT.json']=report.stat().st_size
    put(saved,inventory)
    assert assignment.collect_reports(output,saved)['status']=='REPORTS_COLLECTED'
    assert assignment.read(run/'distributed/pbs/offline-history/reports'/first/'ROUND_RESULT.json')=={'fixture':'new final'}


def test_report_collection_expands_a_compressed_compact_report(tmp_path, monkeypatch):
    import shutil
    if shutil.which('zstd') is None:
        pytest.skip('Zstandard CLI is unavailable')
    def real(args,**kwargs):
        # The fixture forbids subprocess.run; Zstandard itself is still the real tool.
        with subprocess.Popen(args,stdout=kwargs.get('stdout')) as process:
            process.wait(timeout=kwargs.get('timeout'))
        if kwargs.get('check') and process.returncode:
            raise subprocess.CalledProcessError(process.returncode,args)
    run, output, result=prepare(tmp_path,monkeypatch)
    plan=assignment.read(run/'PBS_PARTITION_PLAN.json')
    _,_,packets=assignment.selected_packets(output)
    root=packets[0][4]
    from shutil import copyfile
    from trottertracks import rpe_pbs_offline
    packages={}
    expected={}
    for i,unit in enumerate(plan['packages']):
        part=unit['id']; reports=root/'independent-search'/'reports'/part
        put(reports/'ROUND_RESULT.json',{'fixture':'settled %d'%i})
        expected[part]=(reports/'ROUND_RESULT.json').read_bytes()
        name='ROUND_RESULT.json'
        if i==0:
            name=rpe_pbs_offline.COMPRESSED_BLOCK_REPORT
            real(['zstd','-q','--rm','-o',str(reports/name),str(reports/'ROUND_RESULT.json')],check=True)
        packages[part]=dict(counts={},unresolved=[],coverage=dict(counts={},termination={'reason':'HCHAIN_SCOPE_COMPLETE'},
            reports={name:(reports/name).stat().st_size}))
    inventory=dict(status='PASS',namespace=root.name,plan_sha256=hashlib.sha256(assignment.encode(plan)).hexdigest(),
        sessions={host:{'session':token} for host,token in result['sessions'].items()},packages=packages)
    saved=tmp_path/'inventory.json';put(saved,inventory)
    def run_command(args,**kwargs):
        if args[0]=='zstd':
            return real(args,**kwargs)
        assert args[0]=='scp'
        copyfile(args[-2].split(':',1)[1],args[-1])
    monkeypatch.setattr(subprocess,'run',run_command)
    monkeypatch.setattr(rpe_pbs_offline,'publish_partition_view',lambda *args,**kwargs:None)
    assert assignment.collect_reports(output,saved)['status']=='REPORTS_COLLECTED'
    history=run/'distributed/pbs/offline-history/reports'
    for part,raw in expected.items():
        assert sorted(path.name for path in (history/part).iterdir())==['ROUND_RESULT.json']
        assert (history/part/'ROUND_RESULT.json').read_bytes()==raw


def test_multinode_legacy_export_never_marks_missing_receipt_complete(tmp_path):
    search=object.__new__(OfflineSearch)
    search.directory=tmp_path/'independent-search';search.directory.mkdir()
    search.independent=True;search.revision=0;search.profile={}
    search.plan={'settings':{'file_assignment_shared_stop':True},'round':{}}
    part=search.directory/'parts'/'fixture';job=part/'jobs'/'PR_DF'/'job'
    put(job/'REQUEST.json',{'request_id':'job','method':'PR_DF'})
    put(job/'OUTCOME.json',{'status':'ARTIFICIAL'})
    put(part/'SEARCH_TERMINATION.json',{'reason':'HCHAIN_SCOPE_COMPLETE'})
    assert search.export(part)==0
    search.record_coverage(part)
    coverage=assignment.read(search.directory/'COVERAGE.json')['parts'][part.name]
    assert coverage['termination'] is None and coverage['export_pending']==1
    put(job/'PROCESS_RETURN.json',{'returncode':0,'signal':None})
    assert search.export(part)==1
    search.record_coverage(part)
    coverage=assignment.read(search.directory/'COVERAGE.json')['parts'][part.name]
    assert coverage['termination']['reason']=='HCHAIN_SCOPE_COMPLETE' and 'export_pending' not in coverage


@pytest.mark.parametrize('delta', [False, True])
def test_final_export_waits_for_publication_of_accepted_outcome(tmp_path, delta, monkeypatch):
    from test_rpe_q3_technical_recovery import assignment as make_attempt
    search = object.__new__(OfflineSearch)
    search.directory = tmp_path/'shared'
    search.independent, search.revision, search.profile = True, 0, {}
    search.plan = {'schema':'RPE_PBS_OFFLINE_PLAN_V2', 'settings':{'file_assignment_shared_stop':True},
                   'round':{'hchain':{'fixture':True}, 'executor':{'distributed':{'offline_export_delta':delta}}}}
    part = search.directory/'parts'/'block'
    store, row, job = make_attempt(part)
    monkeypatch.setattr(search, '_unexported_jobs', lambda *_: pytest.fail('rescanned H-chain job directories'))
    assert search.export(part) == 0
    from trottertracks.rpe_q3_coordinator import staged_result_digest
    stage = part/'distributed/transfers/job'/row['attempt_id']
    put(stage/'OUTCOME.json', {'request_id':'job','status':'INCONCLUSIVE'})
    put(stage/'PROCESS_RETURN.json', {'returncode':0,'signal':None})
    completion = staged_result_digest({file.name:file for file in stage.iterdir()})
    store.complete_hashed('host','job',row['attempt_id'],row['request_sha256'],completion,
                          outcome_status='INCONCLUSIVE')
    (job/'PROCESS_RETURN.json').hardlink_to(stage/'PROCESS_RETURN.json')
    put(part/'SEARCH_TERMINATION.json', {'reason':'HCHAIN_SCOPE_COMPLETE'})
    assert search.export(part) == 0
    search.record_coverage(part)
    saved = assignment.read(search.directory/'COVERAGE.json')['parts']['block']
    assert saved['termination'] is None and saved['export_pending'] == 1
    (job/'OUTCOME.json').hardlink_to(stage/'OUTCOME.json')
    assert search.export(part) == 1
    search.record_coverage(part)
    saved = assignment.read(search.directory/'COVERAGE.json')['parts']['block']
    assert saved['export_reconciled'] and saved['termination']['reason'] == 'HCHAIN_SCOPE_COMPLETE'


def test_ended_inventory_carries_charged_retry_without_a_current_owner(tmp_path, monkeypatch):
    from test_rpe_q3_technical_recovery import age, proof
    from trottertracks.rpe_q3_store import JobStore
    from trottertracks.rpe_pbs_offline import restrict_round
    from rpe_hchain_pbs_history import recover

    run, output, prepared_run = prepare(tmp_path, monkeypatch)
    plan = assignment.read(run/'PBS_PARTITION_PLAN.json')
    _, _, packets = assignment.selected_packets(output)
    monkeypatch.setattr(assignment, 'on_compute_node', lambda: None)
    for i, (host, _, _, spec, root) in enumerate(packets):
        directory = root/'allocations'/spec['token']
        put(directory/'SPEC.json', spec)
        put(directory/'PILOT.json', {'managed_host':host,'token':str(i)*32})
        put(directory/'SESSION_START.json', {'job_id':f'{i}.fixture'})
        put(directory/'SESSION_END.json', {'reason':'WORKER_EXIT','returncode':0})
        put(directory/'CONTROL.json', dict(stop=True))
    plan_path = Path(spec['profile']['pbs']['offline_plan']['path'])
    put(plan_path, plan)
    unit = plan['packages'][0]
    part = root/'independent-search'/'parts'/unit['id']
    members = [p for p in plan['parts'] if p['id'] in unit['members']]
    block = restrict_round(plan, members)
    put(part/'ROUND.json', block)
    (part/'OWNER.lock').touch()
    _, fixed = rpe_hchain_scope.fixed_plan(block['hchain'])
    seeds = [dict(c, formula='S2', prefix=1) for c in fixed['cases'] if c['id'] in block['hchain']['case_ids']]
    monkeypatch.setattr(rpe_hchain_scope, 'fixed_plan', lambda _: (None, dict(fixed, cases=seeds)))
    cid = seeds[0]['id']
    request = dict(request_id='job', method='PR_DF', configuration_id=cid, N_X=[1], N_Y=[1], route={'kind':'artificial'})
    store = JobStore(part/'distributed/QUEUE.sqlite3')
    cap = block['max_new_q3_per_method']['PR_DF']
    assert store.reserve('PR_DF', 'job', request, cap, True)
    row, = store.claim('local', 1)
    job = part/'jobs/PR_DF/job'
    put(job/'REQUEST.json', request)
    store.update('local', 'job', row['attempt_id'], 'RUNNING')
    store.update('local', 'job', row['attempt_id'], 'UNKNOWN', dict(resource_released=True, technical_q3_exit=proof(row)))
    held_inventory = assignment.ended_inventory(plan_path, prepared_run['sessions'])
    held = held_inventory['packages'][part.name]
    assert held_inventory['status'] == 'PASS' and held['counts']['PR_DF']['UNKNOWN'] == 1
    assert held['technical_q3_holds'][0]['attempt_id'] == row['attempt_id']
    assert held['q3_charges'] == {cid:1} and not held['unresolved']
    assert rpe_pbs.settled_package_inventory(held, plan)
    assert not rpe_pbs.settled_package_inventory(dict(held, technical_q3_holds=[]), plan)
    assert not rpe_pbs.settled_package_inventory(dict(held, technical_q3_holds=held['technical_q3_holds']*2), plan)
    # A same-RUN release resumes these queues: it still inspects the queue
    # and holds the package owner lock, but never reads the charge history.
    import rpe_hchain_pbs_history as history
    calls = []
    original = history.charge_inventory
    def counted(*args, **kwargs):
        calls.append(args[0])
        return original(*args, **kwargs)
    monkeypatch.setattr(history,'charge_inventory',counted)
    controls = [root/'allocations'/spec['token']/'CONTROL.json' for _, _, _, spec, root in packets]
    for control in controls:
        put(control, dict(stop=True,transport_release_update=dict(worker_source='b'*40,worker_root='/fixture/release')))
    release = assignment.ended_inventory(plan_path,prepared_run['sessions'])
    released = release['packages'][part.name]
    assert calls == [] and release['same_run_release'] is True and release['status'] == 'PASS'
    assert 'q3_charges' not in released and not released['unresolved']
    assert released['technical_q3_holds'] == held['technical_q3_holds']
    assignment.check_interrupted_inventory(release,plan,root,prepared_run['sessions'],release_update=True)
    launch = dict(sessions=prepared_run['sessions'])
    allocations = {token:dict(spec=spec) for _, _, _, spec, _ in packets for token in [spec['token']]}
    with pytest.raises(ValueError,match='no settled final fleet inventory'):
        rpe_pbs.settled_file_assignment_inventory(launch,release,plan,allocations,root.name)
    # A shared RUN STOP selects the complete inventory for a new RUN.
    put(root/'independent-search/STOP_REQUESTED.json', {'reason':'fixture'})
    stopped = assignment.ended_inventory(plan_path,prepared_run['sessions'])
    assert 'same_run_release' not in stopped and stopped['packages'] == held_inventory['packages'] and calls == [part]
    (root/'independent-search/STOP_REQUESTED.json').unlink()
    calls.clear()
    ownership=assignment.ended_inventory(plan_path,prepared_run['sessions'],ownership_only=True)
    assert ownership['ownership_only'] is True and ownership['status']=='PASS'
    assert 'q3_charges' not in ownership['packages'][part.name] and calls==[]
    with pytest.raises(ValueError,match='inventory differs'):
        assignment.check_interrupted_inventory(ownership,plan,root,prepared_run['sessions'],release_update=True)
    import fcntl
    with (part/'OWNER.lock').open('rb') as owner:
        fcntl.flock(owner,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with pytest.raises(BlockingIOError):
            assignment.ended_inventory(plan_path,prepared_run['sessions'])
    assert calls == []
    for control in controls:
        put(control, dict(stop=True))
    age(store)
    assert store.requeue_technical_q3('job', row['attempt_id'], cap, job)
    inventory = assignment.ended_inventory(plan_path, prepared_run['sessions'])
    assert calls == [part]
    saved = inventory['packages'][part.name]
    assert inventory['status'] == 'PASS' and saved['q3_charges'] == {cid:1}
    assert recover(fixed, [(saved,part,seeds,None)], {cid:{}}, {}, {}, []) == ([],[],{'PR_DF':1})

    # A stopped session may have no terminal coverage snapshot. An accepted
    # UNKNOWN result must still expose the exact hold for operator recovery.
    from trottertracks.rpe_q3_coordinator import staged_result_digest
    row, = store.claim('local', 1)
    store.update('local', 'job', row['attempt_id'], 'RUNNING')
    code = 'GOOD_SET_NOT_CLOSED_UNDER_ORIGINAL_DECODER'
    stage = part/'distributed/transfers/job'/row['attempt_id']
    for name, value in [('OUTCOME.json', dict(status='UNKNOWN', reason=code, request_id='job')),
                        ('PROCESS_RETURN.json', dict(returncode=0, signal=None, automatic_retry=False))]:
        put(job/name, value)
        put(stage/name, value)
    completion = staged_result_digest({p.name:p for p in stage.iterdir()})
    store.complete_hashed('local','job',row['attempt_id'],row['request_sha256'],completion,outcome_status='UNKNOWN')
    saved = assignment.ended_inventory(plan_path, prepared_run['sessions'])['packages'][part.name]
    hold, = saved['technical_q3_holds']
    assert (hold['reason'], hold['attempt_id'], hold['request_sha256']) == (code, row['attempt_id'], row['request_sha256'])
    assert rpe_pbs.settled_package_inventory(saved, plan) and saved['q3_charges'] == {cid:2}


def test_multi_node_leaf_reuse_requires_quiescent_siblings_and_package_owner(tmp_path,monkeypatch):
    import fcntl
    from rpe_hchain_preparation_reuse import ended_pbs_preparation_part
    run, output, result=prepare(tmp_path,monkeypatch)
    plan=assignment.read(run/'PBS_PARTITION_PLAN.json')
    _,_,packets=assignment.selected_packets(output)
    root=packets[0][4];plan_path=Path(packets[0][3]['profile']['pbs']['offline_plan']['path'])
    put(plan_path,plan)
    for i,(host,_,_,spec,_) in enumerate(packets):
        session=root/'allocations'/spec['token'];put(session/'SPEC.json',spec)
        put(session/'SESSION_START.json',{'job_id':f'{i}.pbs'})
        if i==0:put(session/'SESSION_END.json',{'reason':'WORKER_EXIT','returncode':0})
    reference=dict(session_directory=str(root/'allocations'/result['sessions'][HOSTS[0]]),
        pbs_job='0.pbs',package=plan['packages'][0]['id'])
    with pytest.raises(FileNotFoundError):ended_pbs_preparation_part(reference)
    put(root/'allocations'/result['sessions'][HOSTS[1]]/'SESSION_END.json',{'reason':'WORKER_EXIT','returncode':0})
    path=root/'independent-search'/'parts'/reference['package'];path.mkdir(parents=True)
    owner=path/'OWNER.lock';owner.touch()
    with owner.open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with pytest.raises(BlockingIOError):ended_pbs_preparation_part(reference)
    assert ended_pbs_preparation_part(reference)==path


@pytest.mark.parametrize("option", ["--apply", "--apply-assignment"])
def test_file_assignment_cli_accepts_gateway_apply_alias(monkeypatch, tmp_path, option):
    """The prepared attachment command accepts either fixed compute entry."""
    import sys
    applied = []
    monkeypatch.setattr(assignment, "apply_command", applied.append)
    monkeypatch.setattr(sys, "argv", ["rpe_pbs_file_assignment.py", option, str(tmp_path)])
    assignment.main()
    assert applied == [tmp_path]


@pytest.mark.parametrize('delta', [False, True])
def test_replaced_accepted_attempt_and_incomplete_coverage(tmp_path, monkeypatch, delta):
    from test_rpe_q3_technical_recovery import assignment as make_attempt, age
    from trottertracks.rpe_q3_coordinator import staged_result_digest
    from trottertracks.rpe_pbs_offline import all_parts_finished
    from rpe_pbs_gateway import offline_index

    search = object.__new__(OfflineSearch)
    search.directory = tmp_path/'shared'
    search.independent, search.revision, search.profile = True, 0, {}
    search.plan = dict(schema='RPE_PBS_OFFLINE_PLAN_V2', settings={}, parts=[{'id':'block','owner':'pbs'}],
                       round={'hchain':{'fixture':True},'executor':{'distributed':{'offline_export_delta':delta}}})
    part = search.directory/'parts/block'
    store, first, job = make_attempt(part)
    from types import SimpleNamespace
    from threading import Condition
    from trottertracks import rpe_pbs, rpe_pbs_offline
    import base64
    search.plan['parts'][0]['method'] = 'FULL_PF'
    manager = object.__new__(rpe_pbs.PbsManager)
    manager.directory, manager.settings, manager.offline_plan = tmp_path/'collector', {}, search.plan
    manager.executor = SimpleNamespace(computation_source=None,run_dir=tmp_path,state=SimpleNamespace(cv=Condition()))
    manager.log = lambda *args, **kwargs: None
    manager._save_offline_cursor = lambda *args: None
    manager._offline_progress = lambda *args: (dict(jobs=offline_index(search.directory)[0]), None)
    def chunk(request):
        raw = (search.directory/'jobs'/request['method']/request['job_id']/request['name']).read_bytes()
        return dict(size=len(raw), data=base64.b64encode(raw[request['offset']:]).decode(), file_identity=[1,1])
    monkeypatch.setattr(rpe_pbs, 'Gateway', lambda settings: SimpleNamespace(call=chunk,close=lambda:None))
    monkeypatch.setattr(rpe_pbs_offline, 'publish_partition_view', lambda path:None)
    imported = manager.directory/'offline-history/jobs/FULL_PF/job'

    def stage(row, status):
        source = part/'distributed/transfers/job'/row['attempt_id']
        put(source/'OUTCOME.json', dict(request_id='job',status=status))
        put(source/'PROCESS_RETURN.json', dict(returncode=0,signal=None))
        for name in ('OUTCOME.json','PROCESS_RETURN.json'):
            (job/name).hardlink_to(source/name)
        sha = staged_result_digest({path.name:path for path in source.iterdir()})
        store.complete_hashed('host','job',row['attempt_id'],row['request_sha256'],sha,outcome_status=status)
        return source

    stage(first,'UNKNOWN')
    assert search.export(part) == 1
    manager._collect_independent_history('token')
    assert assignment.read(imported/'IMPORTED.json')['accepted_owner']['attempt_id'] == first['attempt_id']
    put(imported/'Q3_EXECUTION_RESOURCES.json', dict(old_attempt=first['attempt_id']))
    age(store)
    assert store.requeue_technical_q3('job',first['attempt_id'],3,job)
    second, = store.claim('host', 1)
    store.update('host','job',second['attempt_id'],'COMPLETED_PENDING_TRANSFER')
    put(part/'SEARCH_TERMINATION.json',{'reason':'HCHAIN_SCOPE_COMPLETE'})
    search.record_coverage(part)
    assert not all_parts_finished(search.plan,assignment.read(search.directory/'COVERAGE.json')['parts'])
    source = stage(second,'INCONCLUSIVE')
    # A damaged staged receipt still shares the published inode. Digest validation catches it.
    receipt = source/'PROCESS_RETURN.json'
    original = receipt.read_bytes()
    receipt.write_bytes(original+b' ')
    assert search.export(part) == 0
    search.record_coverage(part)
    assert not all_parts_finished(search.plan,assignment.read(search.directory/'COVERAGE.json')['parts'])
    receipt.write_bytes(original)
    assert search.export(part) == 1
    assert search.export(part) == 0
    assert assignment.read(search.directory/'jobs/FULL_PF/job/OUTCOME.json')['status'] == 'INCONCLUSIVE'
    if delta:
        records, cursor = offline_index(search.directory,after=1)
        assert cursor == 2
    else:
        from trottertracks.rpe_pbs_offline import export_count
        assert export_count(search.directory) == 2
        records = assignment.read(search.directory/'RESULTS.json')
    assert records['FULL_PF/job']['accepted_owner']['attempt_id'] == second['attempt_id']
    manager._collect_independent_history('token')
    manager._collect_independent_history('token')
    assert assignment.read(imported/'OUTCOME.json')['status'] == 'INCONCLUSIVE'
    assert assignment.read(imported/'IMPORTED.json')['accepted_owner']['attempt_id'] == second['attempt_id']
    previous, = (imported/'attempt-history').iterdir()
    assert assignment.read(previous/'OUTCOME.json')['status'] == 'UNKNOWN'
    assert (previous/'Q3_EXECUTION_RESOURCES.json').is_file() and not (imported/'Q3_EXECUTION_RESOURCES.json').exists()
    search.record_coverage(part)
    assert all_parts_finished(search.plan,assignment.read(search.directory/'COVERAGE.json')['parts'])
    store.path.rename(store.path.with_suffix('.unavailable'))
    search.record_coverage(part)
    saved = assignment.read(search.directory/'COVERAGE.json')['parts']['block']
    assert saved['termination'] is None and saved['export_hold']=='QUEUE_UNAVAILABLE'


@pytest.mark.parametrize('case', ['ended','wrong-job','result','stop','locked'])
def test_user_stopped_q3_recovers_only_the_matching_scheduler_ended_attempt(tmp_path,monkeypatch,case):
    import fcntl
    import rpe_pbs_release_interruption as recovery
    from test_rpe_q3_technical_recovery import assignment as make_attempt

    run, packet, _ = prepare(tmp_path,monkeypatch,hosts=HOSTS[:1])
    plan = assignment.read(run/'PBS_PARTITION_PLAN.json')
    _, _, [(_,_,_,spec,root)] = assignment.selected_packets(packet)
    host = spec['profile']['host_id']
    token = spec['token']
    physical = 'f'*32
    previous = {host:token}
    old = root/'allocations'/token
    job_id = '7.fixture'
    put(old/'SPEC.json',spec)
    put(old/'PILOT.json',dict(managed_host=host,token=physical))
    put(old/'SESSION_START.json',dict(job_id=job_id))
    put(old/'ALLOCATION.json',dict(job_id=job_id))
    put(old/'CONTROL.json',dict(stop=True))
    put(old/'ALLOCATION_END.json',dict(token=token,physical_token=physical,job_id=job_id,
        job_state='F',job_name='RPE'+physical[:12]))
    fixed = Path(spec['profile']['pbs']['offline_plan']['path'])
    put(fixed,plan)
    part = root/'independent-search/parts'/plan['packages'][0]['id']
    store, row, job = make_attempt(part)
    (part/'OWNER.lock').touch()
    put(part/'ROUND.json',plan['round'])
    put(part/'STOP_REQUESTED.json',dict(reason='PBS_BLOCK_HANDOFF'))
    attempt = part/'worker'/row['job_id']/row['attempt_id']
    ids = {key:row[key] for key in ('job_id','attempt_id','request_sha256')}
    put(attempt/'ASSIGNMENT.json',dict(ids,request=row['request']))
    put(attempt/'PBS_ATTEMPT_OWNER.json',dict(ids, allocation_dir=str(old),token=token,supervisor_pid=7,
                                              pbs_job_id='8.fixture' if case=='wrong-job' else job_id))
    put(attempt/'SUPERVISOR_STARTED.json',dict(pid=7))
    put(attempt/'WORKER_STATE.json',dict(state='RUNNING',detail={}))
    (attempt/'WORKER_PROCESS.lock').touch()
    if case=='result':
        put(attempt/'adapter/HCHAIN_RESULT.json.gz',dict(saved=True))
    if case=='stop':
        (attempt/'STOP').touch()
    monkeypatch.setattr(assignment,'on_compute_node',lambda:None)
    monkeypatch.setattr(recovery,'on_compute_node',lambda:None)
    before = assignment.ended_inventory(fixed,previous,ownership_only=True)
    assert before['status']=='HOLD'
    with (attempt/'WORKER_PROCESS.lock').open('rb') as owner_lock:
        if case=='locked':
            fcntl.flock(owner_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        restored = recovery.reconcile_stopped_attempts(fixed,previous,before)
    assert bool(restored)==(case=='ended')
    saved = store.row(row['job_id'])
    assert saved['attempt_id']==row['attempt_id']
    if case=='ended':
        assert saved['state']=='UNKNOWN' and saved['detail']['resource_released']
        assert saved['detail']['technical_q3_exit']['reason']=='PBS_PHYSICAL_ALLOCATION_ENDED'
        assert saved['detail']['technical_q3_exit']['scientific_execution_started']
        assert assignment.ended_inventory(fixed,previous,ownership_only=True)['status']=='PASS'
        assert not recovery.reconcile_stopped_attempts(fixed,previous,before)
    else:
        assert saved['state']=='RUNNING'
    assert not (old/'SESSION_END.json').exists()


@pytest.mark.parametrize('hosts', [('pbs-a',), HOSTS])
def test_resume_interrupted_reopens_same_packages_after_every_physical_exit(tmp_path, monkeypatch, hosts):
    run, old, _ = prepare(tmp_path, monkeypatch, hosts=hosts)
    plan = assignment.read(run/'PBS_PARTITION_PLAN.json')
    _, multi, packets = assignment.selected_packets(old)
    original = assignment.read(run/'LAUNCH.json')
    previous = {}
    monkeypatch.setattr(assignment, 'on_compute_node', lambda: None)
    for i, (_, _, _, spec, root) in enumerate(packets):
        host, token = spec['profile']['host_id'], spec['token']
        previous[host] = token
        directory = root/'allocations'/token
        start = {'job_id':str(i)+'.test', 'epoch':1}
        physical = str(i)*32
        put(directory/'SPEC.json',spec)
        put(directory/'PILOT.json',dict(managed_host=host,token=physical))
        put(directory/'SESSION_START.json',start)
        put(directory/'ALLOCATION_END.json',dict(token=token,physical_token=physical,job_id=start['job_id'],
            job_state='F',job_name='RPE'+physical[:12]))
    plan_path = Path(spec['profile']['pbs']['offline_plan']['path'])
    put(plan_path,plan)
    from test_rpe_q3_technical_recovery import assignment as make_attempt
    package = plan['packages'][0]['id']
    part = root/'independent-search/parts'/package
    store, row, job = make_attempt(part)
    (part/'OWNER.lock').touch()
    report = assignment.ended_inventory(plan_path,previous)
    assert report['packages'][package]['unresolved'][0]['attempt_id'] == row['attempt_id']
    newer = tmp_path/'resume'
    slots = {host:'new-'+host for host in hosts}
    args = (old,newer,report,slots,['/tmp/fixed-inbox'],'/tmp/fixed-gateway')
    marker = assignment.prepare_interrupted_resume(*args)
    assert assignment.prepare_interrupted_resume(*args) == marker
    with pytest.raises(ValueError, match='selection differs'):
        assignment.prepare_interrupted_resume(old,newer,report,dict.fromkeys(hosts,'another-slot'),args[4],args[5])
    assert marker['invocation_id'] != original['invocation_id']
    assert assignment.read(run/'invocations'/original['invocation_id']/'LAUNCH.json') == original
    with pytest.raises(ValueError):
        assignment.selected_packets(old)
    _, _, current = assignment.selected_packets(newer)
    for _, path, _, spec, root in current:
        assert assignment.read(path/'OFFLINE_PLAN.json') == plan
        recovery = assignment.read(path/'ASSIGNMENT.json')['interrupted_resume']
        assert recovery['previous'] == previous
        assert spec['token'] not in previous.values()
        assignment.verify_interrupted_attachment(root,spec,plan,recovery)
        assignment.verify_interrupted_attachment(root,spec,plan,recovery)
        foreign = dict(spec, transport_root='/different')
        with pytest.raises(ValueError,match='fixed worker'):
            assignment.verify_interrupted_attachment(root,foreign,plan,recovery)
    assert store.row('job')['attempt_id'] == row['attempt_id']
    assert store.row('job')['state'] == 'RUNNING' and (job/'SCIENTIFIC_STARTING.json').is_file()
    control = root/'allocations'/next(iter(previous.values()))/'CONTROL.json'
    put(control,dict(stop=True))
    with pytest.raises(ValueError,match='RUN STOP'):
        assignment.verify_interrupted_attachment(root,spec,plan,recovery)
    control.unlink()
    put(root/'independent-search/STOP_REQUESTED.json',dict(reason='USER_REQUESTED_STOP'))
    with pytest.raises(ValueError,match='RUN STOP'):
        assignment.verify_interrupted_attachment(root,spec,plan,recovery)


def test_transient_inbox_failure_retries_but_invalid_packet_is_held(tmp_path,monkeypatch):
    generation = tmp_path/'keeper'
    packet = generation/'assignments'/('a'*32)
    packet.mkdir(parents=True)
    errors = iter([RuntimeError('qstat failed: temporary'), ValueError('invalid fixed source')])
    def apply(*args, **kwargs):
        raise next(errors)
    monkeypatch.setattr(assignment,'apply',apply)
    now = [10.]
    monkeypatch.setattr(assignment.time, 'monotonic', lambda:now[0])
    retries = {}
    assignment.process_inbox(generation,retries)
    assignment.process_inbox(generation,retries)
    assert not (packet/'HOLD.json').exists() and packet in retries
    now[0] += 30
    assignment.process_inbox(generation,retries)
    assert packet not in retries and assignment.read(packet/'HOLD.json')['reason']=='invalid fixed source'


def test_handoff_resumes_sibling_and_preserves_held_owner(tmp_path, monkeypatch):
    from trottertracks.rpe_q3_store import JobStore
    run, output, _ = prepare(tmp_path,monkeypatch)
    plan = assignment.read(run/'PBS_PARTITION_PLAN.json')
    _, _, packets = assignment.selected_packets(output)
    _, _, _, spec, root = packets[0]
    unit = plan['packages'][0]
    sibling = next(p for p in plan['parts'] if p['id']==unit['members'][-1])
    sibling['method'] = 'FULL_PF'
    plan['round']['methods'].append('FULL_PF')
    plan['round']['max_new_q3_per_method']['FULL_PF'] = 3
    unit['methods'].append('FULL_PF')
    directory = root/'allocations'/spec['token']
    directory.mkdir(parents=True)
    calls = []
    search = OfflineSearch(plan,spec['profile'],directory,dict(cpu_count=4,maximum_slots=4,memory_bytes=8*1024**3),
                           popen=lambda command,**kw:calls.append(command) or SimpleNamespace())
    search.validated_entry = ROOT/'scripts/run_rpe_method_optimizer.py'
    part = search.parts_dir/unit['id']
    put(part/'ROUND_RESULT.json',dict(methods=dict(PR_DF=dict(stop_reason='UNKNOWN_RESULT'),
                                                  FULL_PF=dict(stop_reason='USER_REQUESTED_STOP'))))
    marker = part/'STOP_REQUESTED.json'
    put(marker,dict(reason='PBS_BLOCK_HANDOFF'))
    store = JobStore(part/'distributed/QUEUE.sqlite3')
    assert store.reserve('PR_DF','job',dict(artificial=True),3,True)
    old, = store.claim('local',1)
    assert not search._start_part(part,unit,4)
    assert not calls and marker.exists()
    store.update('local','job',old['attempt_id'],'UNKNOWN',dict(resource_released=True, automatic_retry=False))
    put(marker,dict(reason='USER_REQUESTED_STOP'))
    assert not search._start_part(part,unit,4) and not calls
    put(marker,dict(reason='PBS_BLOCK_HANDOFF'))
    assert search._start_part(part,unit,4)
    assert calls[0][-2:] == ['--pbs-held-method','PR_DF']
    assert store.row('job')['state']=='UNKNOWN' and store.row('job')['attempt_id']==old['attempt_id']


def test_single_allocation_resume_with_different_cpu_and_ram(tmp_path, monkeypatch):
    run, output, _ = prepare(tmp_path, monkeypatch, hosts=('pbs-a',))
    plan = assignment.read(run/'PBS_PARTITION_PLAN.json')
    _, _, packets = assignment.selected_packets(output)
    _, _, _, spec, root = packets[0]
    class Child:
        returncode = None
        def poll(self):
            return self.returncode
    def start(token, cores):
        directory = root/'allocations'/token
        directory.mkdir(parents=True)
        search = OfflineSearch(plan,spec['profile'],directory,dict(cpu_count=cores,maximum_slots=cores,
            memory_bytes=cores*2*1024**3),popen=lambda *a,**k: Child())
        search.validated_entry = ROOT/'scripts/run_rpe_method_optimizer.py'
        assert search.advance(disconnected=False,runnable=True,batch=cores)
        return search
    first = start(spec['token'],4)
    previous = assignment.read(first.part/'ROUND.json')
    assert first.advance(disconnected=False,runnable=True,batch=4,stop=True)
    first.process.returncode = 0
    assert not first.advance(disconnected=False,runnable=True,batch=4,stop=True)
    second = start('d'*32,2)
    current = assignment.read(second.part/'ROUND.json')
    assert current['executor']['max_concurrent_jobs'] == 2
    assert current['hchain'] == previous['hchain']
    assert current['max_new_q3_per_method'] == previous['max_new_q3_per_method']
    assert (second.part/'technical-stop-history').is_dir()


@pytest.mark.parametrize('upgrade', ['none', 'validation', 'defaults'])
def test_successor_checks_started_siblings_and_ancestor_packages(tmp_path, upgrade):
    import sqlite3
    from rpe_hchain_pbs_history import check_predecessor_coverage
    from trottertracks.rpe_hchain_preparation_validation import bind_plan, legacy_preparation_declarations

    original = dict(binding={'system':'H8'}, scope={'system':'H8'}, cases=[{'id':'seed'}])
    if upgrade == 'defaults':
        original = bind_plan(original)
        original['verified_saved_preparations'] = {'7': {'saved': 'a'*64, 'scoped': 'b'*64}}
    fixed_source = tmp_path/'fixed.json'
    put(fixed_source, original)
    settings = dict(plan=dict(path=str(fixed_source), sha256=hashlib.sha256(fixed_source.read_bytes()).hexdigest()),
                    reuse_preparation_leaves=True)
    def make_parent(name, ancestors):
        root = tmp_path/name
        session = root/'allocations/token'
        ref = dict(session_directory=str(session),pbs_job='1.pbs',package='a')
        plan = dict(round={'hchain':dict(settings,pbs_q3_predecessors=ancestors)},
                    packages=[{'id':'a'},{'id':'b'},{'id':'never-started'}])
        fixed = root/'PLAN.json'
        put(fixed,plan)
        put(session/'SPEC.json',dict(token='token',profile={'pbs':dict(independent_root=str(root/'independent'),
            offline_plan=dict(path=str(fixed),sha256=hashlib.sha256(fixed.read_bytes()).hexdigest()))}))
        put(session/'SESSION_START.json',{'job_id':'1.pbs'})
        put(session/'SESSION_END.json',dict(reason='WORKER_EXIT',returncode=0))
        for package,method in [('a','FULL_PF'),('b','PREPARATION:compile')]:
            dbfile = root/'independent/parts'/package/'distributed/QUEUE.sqlite3'
            dbfile.parent.mkdir(parents=True)
            with sqlite3.connect(dbfile) as db:
                db.execute('CREATE TABLE jobs(method)')
                db.execute('INSERT INTO jobs VALUES(?)',(method,))
        return ref
    older = make_parent('first',[])
    previous = make_parent('second',[older])
    successor = dict(settings,pbs_continuation_parent=previous,pbs_q3_predecessors=[previous],
        pbs_preparation_predecessors=[dict(previous,package='b'),dict(older,package='b')])
    if upgrade != 'none':
        fixed_target = tmp_path/'updated.json'
        updated = bind_plan(original)
        if upgrade == 'defaults':
            updated = dict(updated, **legacy_preparation_declarations(updated))
        put(fixed_target, updated)
        successor['plan'] = dict(path=str(fixed_target), sha256=hashlib.sha256(fixed_target.read_bytes()).hexdigest())
    with pytest.raises(ValueError,match='Missing ancestor'):
        check_predecessor_coverage(successor)
    successor['pbs_q3_predecessors'].append(older)
    check_predecessor_coverage(successor)
    successor['pbs_preparation_predecessors'].pop()
    with pytest.raises(ValueError,match='Missing started package'):
        check_predecessor_coverage(successor)

@pytest.mark.parametrize('fleet', [False, True])
@pytest.mark.parametrize('upgrade', ['none', 'validation', 'defaults'])
def test_new_plan_binds_known_parent_with_empty_predecessor_lists(tmp_path, monkeypatch, fleet, upgrade):
    from trottertracks.rpe_pbs_offline import prepare_plan, restrict_round, digest
    from trottertracks.rpe_hchain_preparation_validation import bind_plan, legacy_preparation_declarations
    from rpe_hchain_pbs_history import check_predecessor_coverage
    read_fixed_plan = rpe_hchain_scope.fixed_plan
    run, _, _ = prepared(tmp_path, monkeypatch)
    spec = assignment.read(run/'ROUND.requested.json')
    settings = spec['hchain']['pbs_offline_search']
    _, original = rpe_hchain_scope.fixed_plan(spec['hchain'])
    original['scope']['system'] = original['binding']['system']
    if upgrade == 'defaults':
        original = bind_plan(original)
        original['verified_saved_preparations'] = {'7': {'saved': 'a'*64, 'scoped': 'b'*64}}
    monkeypatch.setattr(rpe_hchain_scope, 'fixed_plan', read_fixed_plan)
    fixed_source = tmp_path/'fixed.json'
    put(fixed_source, original)
    source = dict(path=str(fixed_source), sha256=hashlib.sha256(fixed_source.read_bytes()).hexdigest())
    spec['hchain']['plan'] = source
    if upgrade != 'none':
        fixed_target = tmp_path/'updated.json'
        updated = bind_plan(original)
        if upgrade == 'defaults':
            updated = dict(updated, **legacy_preparation_declarations(updated))
        put(fixed_target, updated)
        spec['hchain']['plan'] = dict(path=str(fixed_target), sha256=hashlib.sha256(fixed_target.read_bytes()).hexdigest())
    pbs = spec['executor']['distributed']['pbs']
    parent = tmp_path/'previous'
    root = tmp_path/'remote'/'old'
    session = root/'allocations'/'token'
    if fleet:
        pbs['managed_run_handoff'] = dict(parent_run_id=parent.name, sessions={'one':'token','two':'token2'})
    else:
        spec['continuation'] = dict(parent_run_id=parent.name, parent_directory=str(parent))
    old = dict(round={'hchain':{'plan':source}}, packages=[{'id':'unit'}])
    put(parent/'PBS_PARTITION_PLAN.json',old)
    put(parent/'distributed/pbs/SETTINGS.json',{'remote_root':str(root)})
    row = dict(session='token',session_start={'job_id':'10.pbs'})
    if fleet:
        put(parent/'LAUNCH.json',dict(mode='PBS_FILE_ASSIGNMENT',sessions={'one':'token','two':'token2'}))
        inventory = dict(sessions={'one':row,'two':dict(row, session='token2')},
                         packages={'unit':{}},plan_sha256=digest(old))
    else:
        put(parent/'LAUNCH.json',dict(mode='PBS_FILE_ASSIGNMENT',token='token'))
        inventory = dict(row,package='unit')
    put(parent/'PBS_FILE_ASSIGNMENT_RECOVERY.json',dict(inventory,status='PASS',namespace=root.name))
    plan = prepare_plan(run,settings,round_spec=spec)
    child = restrict_round(plan,plan['parts'])['hchain']
    assert 'pbs_continuation_parent' not in spec['hchain']
    assert child['pbs_continuation_parent'] == dict(session_directory=str(session),pbs_job='10.pbs',package='unit')
    saved = root/'old-plan.json'
    put(saved,old)
    put(session/'SPEC.json',{'token':'token','profile':{'pbs':{'independent_root':str(root/'independent'),
        'offline_plan':{'sha256':hashlib.sha256(saved.read_bytes()).hexdigest(),'path':str(saved)}}}})
    put(session/'SESSION_START.json',row['session_start'])
    put(session/'SESSION_END.json',dict(reason='WORKER_EXIT',returncode=0))
    folder = root/'independent/parts/unit/distributed'
    folder.mkdir(parents=True)
    with sqlite3.connect(folder/'QUEUE.sqlite3') as db:
        db.execute('CREATE TABLE jobs(method)')
        db.execute("INSERT INTO jobs VALUES('PR_DF')")
    with pytest.raises(ValueError,match='Missing started package'):
        check_predecessor_coverage(child)
    child['pbs_q3_predecessors'] = [child['pbs_continuation_parent']]
    check_predecessor_coverage(child)
    spec['hchain']['pbs_continuation_parent'] = dict(child['pbs_continuation_parent'],pbs_job='wrong')
    with pytest.raises(ValueError,match='differs from the named RUN'):
        prepare_plan(run,settings,round_spec=spec)
    if fleet:
        del spec['hchain']['pbs_continuation_parent']
        unrelated = tmp_path/'unrelated.json'
        put(unrelated, dict(original, target=-2))
        spec['hchain']['plan'] = dict(path=str(unrelated), sha256=hashlib.sha256(unrelated.read_bytes()).hexdigest())
        physical_handoff = prepare_plan(run,settings,round_spec=spec)
        assert 'pbs_continuation_parent' not in physical_handoff['round']['hchain']


@pytest.mark.parametrize('horizon,operator_stop,fault', [
    (horizon, None, fault)
    for horizon in (False, True)
    for fault in (None, 'output', 'unreleased', 'owner', 'no_signal', 'stop')
] + [
    (False, 'selected', None),
    (False, 'unselected', 'selection'),
    (False, 'selected', 'output'),
    (False, 'selected', 'stop'),
])
def test_ended_inventory_preserves_proved_interrupted_hchain_preparation(
        tmp_path, monkeypatch, fault, horizon, operator_stop):
    from trottertracks.rpe_q3_store import JobStore
    from trottertracks.rpe_pbs_offline import restrict_round
    from trottertracks import rpe_pbs
    from trottertracks.rpe_q3_recovery import (
        PREPARATION_HORIZON_HOLD, PREPARATION_OPERATOR_STOP, SUPERVISOR_HORIZON_REASON,
    )
    run,output,prepared=prepare(tmp_path,monkeypatch)
    plan=assignment.read(run/'PBS_PARTITION_PLAN.json')
    _,_,packets=assignment.selected_packets(output)
    monkeypatch.setattr(assignment,'on_compute_node',lambda:None)
    for i,(host,_,_,spec,root) in enumerate(packets):
        allocation=root/'allocations'/spec['token']
        put(allocation/'SPEC.json',spec)
        put(allocation/'PILOT.json',dict(managed_host=host,token=str(i)*32))
        put(allocation/'SESSION_START.json',dict(job_id=f'{i}.fixture'))
        put(allocation/'SESSION_END.json',dict(reason='WORKER_EXIT',returncode=0))
    plan_path=Path(spec['profile']['pbs']['offline_plan']['path'])
    put(plan_path,plan)
    unit=plan['packages'][0]
    part=root/'independent-search'/'parts'/unit['id']
    put(part/'ROUND.json',restrict_round(plan,[p for p in plan['parts'] if p['id'] in unit['members']]))
    (part/'OWNER.lock').touch()
    put(part/'STOP_REQUESTED.json',dict(reason='PBS_BLOCK_HANDOFF'))
    jid='prep-fixture';method='PREPARATION:compile'
    request=dict(request_id=jid,method='HCHAIN',route=dict(kind='artificial'),
                 preparation=dict(provider='HCHAIN_SCOPED',stage='compile',outputs=['prices/output.json']))
    store=JobStore(part/'distributed/QUEUE.sqlite3')
    assert store.reserve(method,jid,request,2,True)
    row,=store.claim('local',1)
    attempt=row['attempt_id']
    worker=part/'worker'/jid/attempt
    job=part/'jobs'/method/jid
    owner=dict(job_id=jid,attempt_id=attempt,request_sha256=row['request_sha256'],
               allocation_dir=str(allocation),token=spec['token'],pbs_job_id=f'{i}.fixture',
               clock_id='fixture:boot',supervisor_pid=1)
    proof=dict(owner,session_ended=True,operator_stop=operator_stop is not None)
    detail=dict(resource_released=fault!='unreleased',automatic_retry=False,pbs_attempt_exit=proof)
    if operator_stop is not None:
        detail['reason'] = PREPARATION_OPERATOR_STOP
        put(worker/'SUPERVISOR_STARTED.json', dict(pid=1))
        put(worker/'PBS_ATTEMPT_STOP_REQUEST.json', owner)
        put(worker/'PBS_ATTEMPT_INTERRUPTED.json', dict(owner, action='SIGNAL_ADAPTER_GROUP'))
    if horizon:
        receipt = dict(job_id=jid, attempt_id=attempt, request_sha256=row['request_sha256'],
                       supervisor_pid=1, reason=SUPERVISOR_HORIZON_REASON, returncode=2,
                       scientific_execution_started=False)
        detail.pop('pbs_attempt_exit')
        detail.update(reason=SUPERVISOR_HORIZON_REASON, prelaunch_rejection=dict(
            kind='SUPERVISOR_FAILED_BEFORE_EXECUTION',job_id=jid,attempt_id=attempt,
            request_sha256=row['request_sha256'],reason=SUPERVISOR_HORIZON_REASON,
            returncode=2,signal=None,scientific_execution_started=False))
        put(worker/'SUPERVISOR_STARTED.json',dict(pid=1))
        put(worker/'SUPERVISOR_LAUNCH.json',dict(pid=1))
        if fault!='no_signal':
            put(worker/'SUPERVISOR_PRELAUNCH_FAILURE.json',receipt)
    store.update('local',jid,attempt,'RUNNING')
    store.update('local',jid,attempt,'UNKNOWN',detail)
    put(job/'REQUEST.json',request)
    put(worker/'ASSIGNMENT.json',dict(job_id=jid,attempt_id=attempt,request_sha256=row['request_sha256'],request=request,method=method))
    put(worker/'PBS_ATTEMPT_OWNER.json',dict(owner,supervisor_pid=2) if fault=='owner' else owner)
    if not horizon:
        put(worker/'PROCESS_RETURN.json',dict(returncode=None,signal=None if fault=='no_signal' else 15,automatic_retry=False))
    put(worker/'WORKER_STATE.json',dict(state='UNKNOWN',detail=detail))
    (worker/'WORKER_PROCESS.lock').touch()
    if fault=='output':put(worker/'prices/output.json',dict(result=1))
    if fault=='stop':(worker/'STOP').touch()
    selected = {(jid, attempt)} if operator_stop == 'selected' else (
        {(jid, 'another-attempt')} if operator_stop == 'unselected' else set())
    result=assignment.ended_inventory(plan_path,prepared['sessions'], retry_stopped_preparation=selected)
    saved=result['packages'][part.name]
    assert store.row(jid)['state']=='UNKNOWN'  # original evidence preserved
    if fault:
        assert result['status']=='HOLD' and saved['unresolved']
        assert not rpe_pbs.settled_package_inventory(saved,plan)
    else:
        hold,=saved['technical_preparation_holds']
        assert hold['attempt_id']==attempt
        if operator_stop:
            assert hold['reason'] == PREPARATION_OPERATOR_STOP
            assert assignment.read(worker/'PBS_ATTEMPT_STOP_REQUEST.json') == owner
        else:
            assert hold['reason']==(PREPARATION_HORIZON_HOLD if horizon else 'WORKER_ABNORMAL_SIGNAL_15')
        assert result['status']=='PASS' and not saved['unresolved']
        assert rpe_pbs.settled_package_inventory(saved,plan)
        assert not rpe_pbs.settled_package_inventory(dict(saved,technical_preparation_holds=[]),plan)
        assert not rpe_pbs.settled_package_inventory(dict(saved,technical_preparation_holds=[hold,hold]),plan)


@pytest.mark.parametrize('fault', [None, 'different-error', 'scientific-output'])
def test_ended_pf_signal_handoff_keeps_read_only_cache_failure(tmp_path, fault):
    from contextlib import closing
    from trottertracks.rpe_q3_recovery import PF_CACHE_READ_ONLY_HOLD, ended_preparation_holds
    from trottertracks.rpe_q3_store import JobStore

    session = 'original-session'
    sessions = {'pbs': dict(session=session, session_start={'job_id':'1.pbs'},
                            session_end=dict(reason='WORKER_EXIT', returncode=0))}
    part = tmp_path/'independent-search/parts/package'
    queue = part/'distributed/QUEUE.sqlite3'
    store = JobStore(queue)
    jid, method = 'old-signal', 'PREPARATION:signal'
    request = dict(request_id=jid, route=dict(kind='preparation'),
                   preparation=dict(provider='PF_SIGNALS', stage='signal', artificial=True,
                                    outputs=['signal/output.json']))
    assert store.reserve(method, jid, request, 1, True)
    row, = store.claim('local', 1)
    attempt = row['attempt_id']
    worker = part/'worker'/jid/attempt
    identity = dict(job_id=jid, attempt_id=attempt, request_sha256=row['request_sha256'])
    proof = dict(identity, kind='FAILED_DRY_CHECK_BEFORE_EXECUTION', returncode=1, signal=None)
    detail = dict(resource_released=True, automatic_retry=False, prelaunch_rejection=proof,
                  reason='ValueError: Existing adapter dry-check failed')
    store.update('local', jid, attempt, 'UNKNOWN', detail)
    put(part/'STOP_REQUESTED.json', dict(reason='PBS_BLOCK_HANDOFF'))
    put(part/'jobs'/method/jid/'REQUEST.json', request)
    put(worker/'ASSIGNMENT.json', dict(identity, request=request, method=method))
    put(worker/'PBS_ATTEMPT_OWNER.json', dict(identity, token=session, pbs_job_id='1.pbs',
        allocation_dir=str(tmp_path/'allocations'/session), supervisor_pid=1))
    put(worker/'WORKER_STATE.json', dict(state='UNKNOWN', detail=detail))
    for name in ('SUPERVISOR_STARTED.json', 'SUPERVISOR_LAUNCH.json'):
        put(worker/name, dict(pid=1))
    put(worker/'WORKER_DRY-CHECK_RETURN.json', dict(returncode=1, signal=None))
    (worker/'WORKER_PROCESS.lock').touch()
    error = '[Errno 13] Permission denied' if fault == 'different-error' else '[Errno 30] Read-only file system'
    (worker/'WORKER_DRY-CHECK.log').write_text(
        f'  File "worker.py", line 12, in _metadata_input_repository\nOSError: {error}: \'/cache/IMPORT.lock\'\n')
    if fault == 'scientific-output':
        put(worker/'signal/output.json', dict(result='synthetic'))

    with closing(sqlite3.connect(queue)) as db:
        holds = list(ended_preparation_holds(part, db, sessions, legacy_pf=True))
    assert store.row(jid)['state'] == 'UNKNOWN'
    if fault:
        assert holds == []
    else:
        hold, = holds
        assert hold['reason'] == PF_CACHE_READ_ONLY_HOLD and hold['attempt_id'] == attempt
        assert rpe_pbs.settled_package_inventory(dict(counts={method:{'UNKNOWN':1}},
            unresolved=[], technical_preparation_holds=holds), {'round':{}})


@pytest.mark.parametrize('fault', [None, 'different-error', 'missing-hold', 'scientific-output', 'same-run'])
def test_ended_hchain_preparation_rejected_by_startup_hold_is_a_technical_hold(tmp_path, fault):
    from contextlib import closing
    from trottertracks.rpe_q3_recovery import PREPARATION_STARTUP_HOLD, ended_preparation_holds
    from trottertracks.rpe_q3_store import JobStore

    session = 'original-session'
    sessions = {'pbs': dict(session=session, session_start={'job_id':'1.pbs'},
                            session_end=dict(reason='WORKER_EXIT', returncode=0))}
    part = tmp_path/'independent-search/parts/package'
    queue = part/'distributed/QUEUE.sqlite3'
    store = JobStore(queue)
    jid, method = 'prep-signal', 'PREPARATION:signal'
    request = dict(request_id=jid, method='HCHAIN', route=dict(kind='artificial'),
                   preparation=dict(provider='HCHAIN_SCOPED', stage='signal', outputs=['signal.json']))
    assert store.reserve(method, jid, request, 1, True)
    row, = store.claim('local', 1)
    attempt = row['attempt_id']
    worker = part/'worker'/jid/attempt
    identity = dict(job_id=jid, attempt_id=attempt, request_sha256=row['request_sha256'])
    proof = dict(identity, kind='FAILED_DRY_CHECK_BEFORE_EXECUTION', returncode=1, signal=None)
    detail = dict(resource_released=True, automatic_retry=False, prelaunch_rejection=proof,
                  reason='ValueError: Existing adapter dry-check failed')
    store.update('local', jid, attempt, 'UNKNOWN', detail)
    put(part/'STOP_REQUESTED.json', dict(reason='PBS_BLOCK_HANDOFF'))
    put(part/'jobs'/method/jid/'REQUEST.json', request)
    put(worker/'ASSIGNMENT.json', dict(identity, request=request, method=method))
    put(worker/'PBS_ATTEMPT_OWNER.json', dict(identity, token=session, pbs_job_id='1.pbs',
        allocation_dir=str(tmp_path/'allocations'/session), supervisor_pid=1))
    put(worker/'WORKER_STATE.json', dict(state='UNKNOWN', detail=detail))
    for name in ('SUPERVISOR_STARTED.json', 'SUPERVISOR_LAUNCH.json'):
        put(worker/name, dict(pid=1))
    put(worker/'WORKER_DRY-CHECK_RETURN.json', dict(returncode=1, signal=None))
    (worker/'WORKER_PROCESS.lock').touch()
    hold = part/'worker/HCHAIN_STARTUP_HOLDS'/('a'*64+'.json')
    if fault != 'missing-hold':
        put(hold, dict(reason='HCHAIN_STARTUP_MISMATCH'))
    error = ('ValueError: HCHAIN_STARTUP_IDENTITY_HOLD: '+str(hold) if fault != 'different-error'
             else 'ValueError: Fixed PLAN differs from the registered input')
    (worker/'WORKER_DRY-CHECK.log').write_text(f'  File "rpe_preparation_worker.py", line 841\n{error}\n')
    if fault == 'scientific-output':
        put(worker/'signal.json', dict(result='synthetic'))

    with closing(sqlite3.connect(queue)) as db:
        holds = list(ended_preparation_holds(part, db, sessions, same_run_interrupted_only=fault == 'same-run'))
    assert store.row(jid)['state'] == 'UNKNOWN'  # original evidence preserved
    if fault:
        assert holds == []
        return
    found, = holds
    assert found['reason'] == PREPARATION_STARTUP_HOLD and found['attempt_id'] == attempt
    settled = dict(counts={method: {'UNKNOWN': 1}}, unresolved=[], technical_preparation_holds=holds)
    assert rpe_pbs.settled_package_inventory(settled, {'round': {'hchain': {'system': 'H2'}}})
    assert not rpe_pbs.settled_package_inventory(settled, {'round': {}})


@pytest.mark.parametrize('fault', [None, 'other-node', 'supervisor-started', 'other-error'])
def test_ended_preparation_handoff_keeps_missing_workdir_failure(tmp_path, monkeypatch, fault):
    from contextlib import closing
    from trottertracks.rpe_q3_recovery import PREPARATION_WORKDIR_HOLD, UNCERTAIN_LAUNCH, ended_preparation_holds
    from trottertracks.rpe_q3_store import JobStore

    part = tmp_path/'independent-search/parts/package'
    queue = part/'distributed/QUEUE.sqlite3'
    store = JobStore(queue)
    jid, method = 'prep-fixture', 'PREPARATION:signal'
    request = dict(request_id=jid, method='HCHAIN', route=dict(kind='artificial'),
                   preparation=dict(provider='HCHAIN_SCOPED', stage='signal', outputs=['signal.json']))
    assert store.reserve(method, jid, request, 1, True)
    row, = store.claim('local', 1)
    attempt = row['attempt_id']
    worker = part/'worker'/jid/attempt
    identity = dict(job_id=jid, attempt_id=attempt, request_sha256=row['request_sha256'])
    detail = dict(reason=UNCERTAIN_LAUNCH, automatic_retry=False)
    store.update('local', jid, attempt, 'UNKNOWN', detail)
    put(part/'STOP_REQUESTED.json', dict(reason='PBS_BLOCK_HANDOFF'))
    put(worker/'ASSIGNMENT.json', dict(identity, request=request))
    put(worker/'ORIGINAL_REQUEST.json', request)
    put(worker/'WORKER_STATE.json', dict(state='UNKNOWN', detail=detail))
    cwd = str(tmp_path/'missing-source')
    put(worker/'WORKER_PROFILE.json', dict(root=cwd, host_id='local'))
    (worker/'WORKER_SUPERVISOR.log').touch()
    if fault == 'supervisor-started':
        put(worker/'SUPERVISOR_STARTED.json', dict(pid=1))
    missing = '/other-source' if fault == 'other-error' else cwd
    (part/'distributed/LOCAL_WORKER.log').write_text(
        "Traceback (most recent call last):\n"
        '  File "worker.py", line 42, in _launch\n'
        "    process = subprocess.Popen(command, cwd=profile['root'], env=env)\n"
        f"FileNotFoundError: [Errno 2] No such file or directory: {missing!r}\n"
    )
    monkeypatch.setenv('PBS_JOBID', '2.pbs' if fault == 'other-node' else '1.pbs')
    sessions = {'pbs': dict(session='old-session', session_start={'job_id': '1.pbs'},
                            session_end=dict(reason='WORKER_EXIT', returncode=0))}
    with closing(sqlite3.connect(queue)) as db:
        holds = list(ended_preparation_holds(part, db, sessions))
    assert store.row(jid)['state'] == 'UNKNOWN'
    if fault:
        assert not holds
    else:
        hold, = holds
        assert hold['reason'] == PREPARATION_WORKDIR_HOLD and hold['attempt_id'] == attempt
        assert rpe_pbs.settled_package_inventory(dict(counts={method: {'UNKNOWN': 1}},
            unresolved=[], technical_preparation_holds=holds), {'round': {'hchain': True}})


@pytest.mark.parametrize('hosts', [('pbs-a',), HOSTS])
@pytest.mark.parametrize('change_storage',[False,True])
def test_clean_release_update_reuses_fixed_run_and_named_reservations(tmp_path, monkeypatch, hosts, change_storage):
    _check_release_update(tmp_path, monkeypatch, hosts, change_storage, retarget=False)


@pytest.mark.parametrize('hosts', [('pbs-a',), HOSTS])
def test_release_retargets_only_the_successor_while_the_original_drains(tmp_path, monkeypatch, hosts):
    _check_release_update(tmp_path, monkeypatch, hosts, change_storage=True, retarget=True)


def _check_release_update(tmp_path, monkeypatch, hosts, change_storage, *, retarget):
    run, old, _ = prepare(tmp_path, monkeypatch, hosts=hosts)
    plan = assignment.read(run/'PBS_PARTITION_PLAN.json')
    _, multi, packets = assignment.selected_packets(old)
    previous = {}
    controls = {}
    physical = {}
    monkeypatch.setattr(assignment, 'on_compute_node', lambda: None)
    checks = []
    monkeypatch.setattr(assignment, 'verify_assignment_runtime', lambda *args: checks.append(args))
    for i, (_, _, _, spec, root) in enumerate(packets):
        host, token = spec['profile']['host_id'], spec['token']
        previous[host] = token
        directory = root/'allocations'/token
        start = {'job_id':str(i)+'.test','epoch':1}
        pilot_token = str(i)*32
        slot = spec['managed_reservation']['slot']
        pool = pilot.reserved_node_pool(root,slot)
        generation = pool/'allocations'/pilot_token
        put(pool/'CURRENT.json',dict(token=pilot_token))
        put(generation/'SPEC.json',dict(resources=spec['resources'],run_managed=True))
        put(pool/'OWNER.json',dict(namespace=root.name,session=token,reservation=slot,logical_host=host))
        pilot.record_managed_origin(pilot.managed_pool(root,host),pool)
        put(generation/'sessions'/(token+'.json'),dict(directory=str(directory)))
        put(directory/'SPEC.json',spec)
        put(directory/'PILOT.json',pilot.managed_binding(root,host,pool,pilot_token))
        put(directory/'SESSION_START.json',start)
        controls[host] = directory/'CONTROL.json'
        physical[host] = dict(slot=slot,token=pilot_token,job_id=start['job_id'])
    path = Path(spec['profile']['pbs']['offline_plan']['path'])
    put(path,plan)
    update = dict(worker_source='b'*40,worker_root='/new/fixed-release',
                  launcher=dict(path='/new/launcher',sha256='c'*64),
                  controller_supply=dict(live_readiness_max_workers=8,ready_queue_waves=2),
                  share_peer_costs=True)
    if change_storage:
        update['storage_limit']=dict(limit_bytes=100*2**30,reclaim_start_bytes=40*2**30,reclaim_target_bytes=35*2**30)

    # A permanent STOP in any session must not be overwritten, and a
    # rejected fleet request must not stop the other host.
    last = controls[hosts[-1]]
    put(last,dict(stop=True))
    with pytest.raises(ValueError,match='permanent session STOP'):
        assignment.request_release_drain(path,previous,update)
    assert assignment.read(last)=={'stop':True}
    assert all(not control.exists() for host,control in controls.items() if host!=hosts[-1])
    last.unlink()  # Synthetic fixture only.
    pending=assignment.drain_and_inventory(path,previous,update,wait_seconds=0)
    assert pending==dict(status='RELEASE_DRAIN_PENDING',sessions=previous,pending=sorted(previous))
    assert checks and checks[-1][0]['transport_root']==update['worker_root']
    assert not (root/'independent-search/STOP_REQUESTED.json').exists()
    original = update
    if retarget:
        update = dict(original, worker_source='d'*40, worker_root='/other/fixed-release')
        with pytest.raises(ValueError, match='permanent session STOP'):
            assignment.request_release_drain(path, previous, update)
        with pytest.raises(ValueError, match='target, phase or fixed settings'):
            assignment.request_release_drain(path, previous, dict(update, share_peer_costs=False),
                                             retarget_from=original['worker_source'])
        assert assignment.request_release_drain(path, previous, update, retarget_from=original['worker_source'])['retargeted']
        assert not assignment.request_release_drain(path, previous, update,
                                                    retarget_from=original['worker_source']).get('retargeted')
        with pytest.raises(ValueError, match='target, phase or fixed settings'):
            assignment.request_release_drain(path, previous, dict(update, worker_source='e'*40),
                                             retarget_from=original['worker_source'])
    for control in controls.values():
        expected = dict(stop=True, release_when_idle=True, transport_release_update=original)
        if retarget:
            expected['transport_release_targets'] = [update]
        assert assignment.read(control) == expected
        put(control.parent/'SESSION_END.json',dict(reason='WORKER_EXIT',returncode=0,epoch=2))
    inventory = assignment.drain_and_inventory(path,previous,update,wait_seconds=0)
    assert inventory['status']=='PASS'
    args = (old,tmp_path/'new',inventory,None,['/tmp/new-inbox'],'/new/fixed-gateway')
    hold = dict(inventory,status='HOLD')
    with pytest.raises(ValueError,match='settled ownership'):
        assignment.prepare_interrupted_resume(old,tmp_path/'new',hold,None,args[4],args[5],release_update=update)
    result = assignment.prepare_interrupted_resume(*args,release_update=update)
    assert result['phase']=='RELEASE_UPDATE_PREPARED'
    assert result['release_bindings']==physical
    assert assignment.prepare_interrupted_resume(*args,release_update=update)==result
    assert assignment.read(run/'PBS_PARTITION_PLAN.json')==plan
    _,_,new = assignment.selected_packets(tmp_path/'new')
    for (_,_,_,before,_),(_,_,_,after,_) in zip(packets,new):
        prior_quota=before['profile']['storage_limit']
        expected=dict(prior_quota,**update.get('storage_limit',{}))
        assert after['profile']['storage_limit']==expected
        assert after['resources']==before['resources']
    def live_physical(pool, token, **kw):
        receipt = next(row for row in physical.values() if row['token']==token)
        return dict(status='R',job_id=receipt['job_id'],
                    scheduler=dict(Job_Name='RPE'+token[:12],
                        Resource_List=new[0][3]['resources'],resources_used=dict(walltime='00:01:00')))
    monkeypatch.setattr(pilot,'physical',live_physical)
    monkeypatch.setattr(pilot.gateway,'submit_async',lambda *args:pytest.fail('new physical reservation'))
    # A failed check must not reserve the successor; a STOP arriving during
    # the concurrent runtime probe must also win before selection is durable.
    _, packet, _, spec, root = new[0]
    recovery = assignment.read(packet/'ASSIGNMENT.json')['interrupted_resume']
    marker = root/'recovery'/hashlib.sha256(assignment.encode(previous)).hexdigest()/'SESSIONS.json'
    def bad_runtime(*args):
        raise ValueError('runtime refused')
    with monkeypatch.context() as m:
        m.setattr(assignment,'verify_assignment_runtime',bad_runtime)
        with pytest.raises(ValueError,match='runtime refused'):
            assignment.verify_release_attachment(root,spec,plan,recovery,update['launcher'])
    assert not marker.exists()
    import threading
    stop = root/'independent-search/STOP_REQUESTED.json'
    ownership_checked = threading.Event()
    actual_inventory = assignment.ended_inventory
    def checked_inventory(*args, **kwargs):
        value = actual_inventory(*args, **kwargs)
        ownership_checked.set()
        return value
    def stop_during_runtime(*args):
        assert ownership_checked.wait(5)
        put(stop,dict(reason='USER_REQUESTED_STOP'))
    with monkeypatch.context() as m:
        m.setattr(assignment,'ended_inventory',checked_inventory)
        m.setattr(assignment,'verify_assignment_runtime',stop_during_runtime)
        with pytest.raises(ValueError,match='RUN STOP'):
            assignment.verify_release_attachment(root,spec,plan,recovery,update['launcher'])
    assert not marker.exists()
    stop.unlink()  # Synthetic fixture only.
    for _, packet, _, spec, root in new:
        host = spec['profile']['host_id']
        assert spec['token']!=previous[host]
        assert spec['managed_reservation']['slot']==physical[host]['slot']
        assert spec['reason']['replay_pilot']=={k:physical[host][k] for k in ('token','job_id')}
        assert spec['profile']['pbs']['worker_source']==update['worker_source']
        assert spec['profile']['pbs']['offline_controller_supply']==update['controller_supply']
        assert assignment.read(packet/'OFFLINE_PLAN.json')==plan
        doc=assignment.read(packet/'ASSIGNMENT.json')
        assert doc['launcher']==update['launcher']
        recovery=doc['interrupted_resume']
        changed=deepcopy(spec)
        changed['resources']['ncpus']+=1
        with pytest.raises(ValueError,match='changed fixed worker'):
            assignment.verify_interrupted_attachment(root,changed,plan,recovery)
        assignment.verify_interrupted_attachment(root,spec,plan,recovery)
        assignment.verify_interrupted_attachment(root,spec,plan,recovery)
        assert assignment.apply(packet)['pilot']==physical[host]['token']
        directory=root/'allocations'/spec['token']
        assert assignment.read(directory/'SPEC.json')==spec
        assert assignment.read(directory/'PROFILE.json')['pbs']['offline_plan']==spec['profile']['pbs']['offline_plan']
        pool=pilot.reserved_node_pool(root,physical[host]['slot'])
        assert pilot.claim(pool,pool/'allocations'/physical[host]['token'],physical[host]['job_id'])==directory
    put(controls[hosts[-1]],dict(stop=True))
    with pytest.raises(ValueError,match='RUN STOP'):
        assignment.verify_interrupted_attachment(root,spec,plan,recovery)

    # The version-update fence must not make a later authorized recovery
    # impossible if the *new* session's physical reservation actually ends.
    active = {}
    for _,_,_,spec,root in new:
        host=spec['profile']['host_id']
        token=active[host]=spec['token']
        directory=root/'allocations'/token
        receipt=physical[host]
        put(directory/'ALLOCATION_END.json',dict(token=token,physical_token=receipt['token'],
            job_id=receipt['job_id'],job_state='F',job_name='RPE'+receipt['token'][:12]))
    ended=assignment.ended_inventory(path,active)
    assert ended['status']=='PASS'
    target=tmp_path/'after-physical-exit'
    assignment.prepare_interrupted_resume(tmp_path/'new',target,ended,
        {host:'replacement-'+host for host in hosts},['/tmp/recovery-inbox'],'/new/fixed-gateway')
    for _,packet,_,spec,root in assignment.selected_packets(target)[2]:
        assert 'replay_pilot' not in spec['reason']
        assert 'release_update_reservation_fence' not in spec['reason']
        assignment.verify_interrupted_attachment(root,spec,plan,assignment.read(packet/'ASSIGNMENT.json')['interrupted_resume'])


def test_peer_cost_hints_use_only_adopted_passes_and_other_packages(tmp_path):
    from fractions import Fraction
    from trottertracks.rpe_method_optimizer import enc, PASS, FAIL
    with sqlite3.connect(':memory:') as db:
        db.execute('CREATE TABLE jobs(job_id,method,state,request,detail,adopted_epoch,attempt_id,completion_sha256)')
        for job,cost,status,adopted,state in (
                ('cheap',enc(Fraction(3,2)),PASS,1,'ACCEPTED'),
                ('a_near',enc(Fraction(3*10**100+1,2*10**100)),PASS,1,'ACCEPTED'),
                ('expensive','7/3','PASS',1,'ACCEPTED'),
                ('unadopted','1/3','PASS',None,'ACCEPTED'),
                ('mse_failure',enc(Fraction(1,4)),FAIL,1,'ACCEPTED'),
                ('bad_float',{'numerator':0.1,'denominator':4},'PASS',1,'ACCEPTED'),
                ('bad_denominator',{'numerator':0,'denominator':0},'PASS',1,'ACCEPTED'),
                ('bad_bool',{'numerator':False,'denominator':1},'PASS',1,'ACCEPTED'),
                ('still_running','1/5','PASS',1,'RUNNING')):
            db.execute('INSERT INTO jobs VALUES(?,?,?,?,?,?,?,?)',
                       (job,'PR_DF',state,json.dumps({'cost':cost}),json.dumps({'outcome_status':status}),
                        adopted,'attempt','completion'))
        assert assignment.adopted_cost_jobs(db,{'PR_DF'})=={'PR_DF':'cheap'}
        assert assignment.adopted_cost_jobs(db,{'FULL_PF'})=={}
    root=tmp_path/'H8'/('a'*20)
    plan=dict(round=dict(hchain={'case_ids':['fixture']},methods=['PR_DF']),
              packages=[dict(id='a'*20),dict(id='b'*20)])
    inventory=dict(packages={'a'*20:{'adopted_cost_jobs':{'PR_DF':'cheap'}},
                              'b'*20:{'adopted_cost_jobs':{'PR_DF':'peer'}}})
    hints=assignment.peer_cost_jobs(inventory,plan,root,{'share_peer_costs':True})
    assert hints['a'*20]==[str(root/'independent-search/parts'/('b'*20)/'jobs/PR_DF/peer')]
    assert hints['b'*20]==[str(root/'independent-search/parts'/('a'*20)/'jobs/PR_DF/cheap')]


def test_release_profile_adds_peer_hints_and_readiness_supply_without_changing_science(tmp_path, monkeypatch):
    from trottertracks.rpe_pbs_offline import part_documents, pbs_units
    run, output, _ = prepare(tmp_path, monkeypatch)
    plan=assignment.read(run/'PBS_PARTITION_PLAN.json')
    _,_,packets=assignment.selected_packets(output)
    _,_,_,spec,root=packets[0]
    units=pbs_units(plan)
    first,other=units
    path=root/'independent-search/parts'/first['id']
    path.mkdir(parents=True)
    profile=deepcopy(spec['profile'])
    profile['slots']=4
    plan['round']['executor']['distributed']['live_readiness_max_workers']=2
    # An explicit execution-only cap still wins over the upgraded common default.
    profile['pbs']['offline_controller_supply']={'live_readiness_max_workers':2}
    problem,before=part_documents(plan,first,profile,path)
    assert before['executor']['distributed']['live_readiness_max_workers']==2
    put(path/'PROBLEM.json',problem);put(path/'ROUND.json',before)
    profile['pbs']['offline_controller_supply']={'controller_parallel':True,'live_readiness_max_workers':8}
    peer=str(root/'independent-search/parts'/other['id']/'jobs/PR_DF/saved')
    profile['pbs']['offline_peer_cost_jobs']={first['id']:[peer],other['id']:[]}
    _,child=part_documents(plan,first,profile,path)
    assert child['executor']['distributed']['live_readiness_max_workers']==8
    assert child['hchain']['offline_peer_cost_incumbent_jobs']==[peer]
    assert child['hchain']['case_ids']==before['hchain']['case_ids']
    assert child['max_new_q3_per_method']==before['max_new_q3_per_method']
    search=object.__new__(OfflineSearch)
    search.plan=plan;search.profile=profile;search.independent=True;search.claim=None
    search.directory=root/'independent-search'
    search._entry=lambda:tmp_path/'entry.py';search._recover_fixed_input_failure=lambda *_:None
    search._controller_command=lambda _:['artificial'];search.environment={}
    search.popen=lambda *a,**k:SimpleNamespace()
    assert search._start_part(path,first,1)
    assert assignment.read(path/'ROUND.json')==child
    profile['pbs']['offline_peer_cost_jobs'][first['id']]=[str(path/'jobs/PR_DF/local')]
    with pytest.raises(ValueError,match='another package'):
        part_documents(plan,first,profile,path)


def test_release_update_preserves_legacy_pf_plan_and_fixed_q3_adapter(tmp_path, monkeypatch):
    root,pool,generation,packet,spec,plan,observed = fixture(tmp_path)
    host=spec['profile']['host_id']
    plan['round']['executor']={'distributed':{'pbs':{'workers':[{'host_id':host}]}}}
    plan['packages'][0]['id']='f'*20
    plan['settings']['common_controller']=True
    fixed=hashlib.sha256(assignment.encode(plan)).hexdigest()
    spec['profile']['pbs'].update(offline_common_controller=True,worker_root=spec['transport_root'],
        worker_source='e'*40,offline_plan=dict(sha256=fixed,path=str(root/'offline-plans'/(fixed+'.json'))),
        offline_controller_overlay={'base_source':'e'*40,'q3_adapter':{'adapter_root':'/fixed-q3',
            'adapter_manifest':{'commit':'a'*40}}})
    path=Path(spec['profile']['pbs']['offline_plan']['path'])
    put(path,plan)
    directory=root/'allocations'/spec['token']
    put(directory/'SPEC.json',spec)
    put(directory/'PILOT.json',pilot.managed_binding(root,host,pool,generation.name))
    put(directory/'SESSION_START.json',dict(job_id='123.prism',epoch=1))
    put(pool/'OWNER.json',dict(namespace=root.name,session=spec['token'],reservation=pool.name,logical_host=host))
    pilot.record_managed_origin(pilot.managed_pool(root,host),pool)
    put(generation/'sessions'/(spec['token']+'.json'),dict(directory=str(directory)))
    monkeypatch.setattr(assignment,'on_compute_node',lambda:None)
    monkeypatch.setattr(assignment,'verify_assignment_runtime',lambda *args:None)
    update=dict(worker_source='d'*40,worker_root='/new/transport',share_peer_costs=True)
    sessions={host:spec['token']}
    assignment.request_release_drain(path,sessions,update)
    put(directory/'SESSION_END.json',dict(reason='WORKER_EXIT',returncode=0,epoch=2))
    inventory=assignment.ended_inventory(path,sessions)
    bindings=assignment.release_update_bindings(inventory,plan,root,sessions,update)
    assert assignment.peer_cost_jobs(inventory,plan,root,update)=={}
    new=assignment.released_worker_spec(spec,'d'*32,bindings[host],update,peers={})
    assert new['profile']['pbs']['offline_plan']==spec['profile']['pbs']['offline_plan']
    assert new['profile']['pbs']['offline_controller_overlay']==spec['profile']['pbs']['offline_controller_overlay']
    assert assignment.read(path)==plan
    original_replay=deepcopy(spec)
    original_replay['reason']['replay_pilot']=new['reason']['replay_pilot']
    retained=assignment.released_worker_spec(original_replay,'d'*32,bindings[host],update,peers={})
    assert 'release_update_reservation_fence' not in retained['reason']
    assert assignment.interrupted_worker_spec(retained)['reason']['replay_pilot']==original_replay['reason']['replay_pilot']
    recovery=dict(previous=sessions,selected={host:new['token']},release_update=update,release_bindings=bindings,peer_cost_jobs={})
    assignment.verify_interrupted_attachment(root,new,plan,recovery)


def test_prepare_and_publish_release_update_cli_uses_existing_operations(tmp_path,monkeypatch,capsys):
    import sys
    prior=tmp_path/'prior'
    output=tmp_path/'new'
    inventory_file=tmp_path/'inventory.json'
    release_file=tmp_path/'release.json'
    inventory=dict(status='PASS')
    update=dict(worker_source='a'*40,worker_root='/fixed/new')
    put(inventory_file,inventory)
    put(release_file,update)
    calls=[]
    def prepare_release(*args,**kwargs):
        calls.append(('prepare',args,kwargs))
        return dict(phase='RELEASE_UPDATE_PREPARED')
    def publish_release(path):
        calls.append(('publish',path))
        return dict(status='ASSIGNMENT_PUBLISHED')
    monkeypatch.setattr(assignment,'prepare_interrupted_resume',prepare_release)
    monkeypatch.setattr(assignment,'publish',publish_release)
    monkeypatch.setattr(sys,'argv',['rpe_pbs_file_assignment.py','--prepare-release-update',str(prior),
        '--output',str(output),'--inventory-file',str(inventory_file),'--release-file',str(release_file),
        '--remote-packet','/fixed/inbox','--remote-script','/fixed/entry','--publish-after-prepare'])
    assignment.main()
    assert calls==[('prepare',(prior,output,inventory,None,['/fixed/inbox'],'/fixed/entry'),
                    {'release_update':update}),('publish',output)]
    assert assignment.json.loads(capsys.readouterr().out)==dict(phase='RELEASE_UPDATE_PREPARED',
        publication=dict(status='ASSIGNMENT_PUBLISHED'))


def test_fast_release_drain_one_entry_interrupts_and_reconciles_after_end(tmp_path,monkeypatch):
    import rpe_pbs_release_interruption as interruption
    sessions={'pbs-a':'a'*32}
    root=tmp_path/'run'
    plan=root/'offline-plans'/'plan.json'
    directory=root/'allocations'/sessions['pbs-a']
    update=dict(worker_source='b'*40,worker_root=str(tmp_path/'new'),q3_drain_grace_seconds=30)
    now=[0]
    calls=[]
    def drain(plan_path,selected,selected_update):
        assert (plan_path,selected,selected_update)==(plan,sessions,update)
        calls.append(('drain',now[0]))
        put(directory/'CONTROL.json',dict(stop=True,transport_release_update=update))
    def interrupt(*args):
        assert args==(plan,sessions,update)
        calls.append(('interrupt',now[0]))
        put(directory/'SESSION_END.json',dict(reason='WORKER_EXIT',returncode=0))
        return [{'job_id':'fixture'}]
    def inventory(*args):
        calls.append(('inventory',now[0]))
        return dict(status='PASS' if any(x[0]=='reconcile' for x in calls) else 'HOLD')
    def reconcile(*args):
        assert args[:3]==(plan,sessions,update)
        calls.append(('reconcile',now[0]))
        return [{'job_id':'fixture'}]
    monkeypatch.setattr(assignment,'request_release_drain',drain)
    monkeypatch.setattr(assignment,'ended_inventory',inventory)
    monkeypatch.setattr(interruption,'request_interruptions',interrupt)
    monkeypatch.setattr(interruption,'reconcile_interruptions',reconcile)
    monkeypatch.setattr(assignment.time,'monotonic',lambda:now[0])
    monkeypatch.setattr(assignment.time,'sleep',lambda seconds:now.__setitem__(0,now[0]+seconds))
    assert assignment.drain_and_inventory(plan,sessions,update,wait_seconds=120)==dict(status='PASS')
    assert [x[0] for x in calls]==['drain','interrupt','inventory','reconcile','inventory']
    assert calls[1][1]==30
    for invalid in (-1,True,1.5,'30'):
        with pytest.raises(ValueError,match='grace'):
            assignment.validate_release_update(dict(update,q3_drain_grace_seconds=invalid))


def test_live_release_request_preserves_running_fleet_sessions(tmp_path, monkeypatch):
    run, old, _ = prepare(tmp_path, monkeypatch, hosts=HOSTS)
    plan = assignment.read(run/'PBS_PARTITION_PLAN.json')
    _, _, packets = assignment.selected_packets(old)
    sessions, controls = {}, {}
    monkeypatch.setattr(assignment, 'on_compute_node', lambda: None)
    checks = []
    monkeypatch.setattr(assignment, 'verify_assignment_runtime', lambda *a, **kw: checks.append(kw))
    monkeypatch.setattr(assignment, 'release_launcher_staleness',
                        lambda target, rolling: ['trottertracks/rpe_pbs_offline.py'] if rolling else [])
    for index, (_, _, _, spec, root) in enumerate(packets):
        host, token = spec['profile']['host_id'], spec['token']
        sessions[host] = token
        directory = root/'allocations'/token
        pilot_token = str(index)*32
        slot = spec['managed_reservation']['slot']
        pool = pilot.reserved_node_pool(root, slot)
        generation = pool/'allocations'/pilot_token
        put(pool/'CURRENT.json', dict(token=pilot_token))
        put(generation/'SPEC.json', dict(resources=spec['resources'],run_managed=True))
        put(pool/'OWNER.json', dict(namespace=root.name,session=token,reservation=slot,logical_host=host))
        pilot.record_managed_origin(pilot.managed_pool(root,host), pool)
        put(generation/'sessions'/(token+'.json'), dict(directory=str(directory)))
        put(directory/'SPEC.json', spec)
        put(directory/'PILOT.json', pilot.managed_binding(root,host,pool,pilot_token))
        put(directory/'SESSION_START.json', dict(job_id=f'{index}.test',epoch=1))
        controls[host] = directory/'CONTROL.json'
    path = Path(spec['profile']['pbs']['offline_plan']['path'])
    put(path, plan)
    update = dict(worker_source='b'*40, worker_root='/new/fixed-release', keep_running_attempts=True)
    for file in controls.values():
        put(file.parent/'CONTROLLER_ROLLOVER.json', dict(protocol=1,status='READY',
            source='a'*40,worker_root='/old/fixed-release'))
    last = controls[HOSTS[-1]]
    put(last, dict(stop=True))
    with pytest.raises(ValueError, match='permanent session STOP'):
        assignment.request_release_drain(path,sessions,update)
    assert all(not file.exists() for file in controls.values() if file != last)
    last.unlink()
    with pytest.raises(ValueError, match='retains? the existing'):
        assignment.drain_and_inventory(path,sessions,update,wait_seconds=0)
    for _ in range(2):
        assert assignment.request_release_drain(path,sessions,update) == dict(
            status='CONTROLLER_RELEASE_REQUESTED',sessions=sessions,
            worker_modules_pending={host: ['trottertracks/rpe_pbs_offline.py'] for host in sessions})
        for file in controls.values():
            assert assignment.read(file) == dict(controller_release_update=update)
            assert not (file.parent/'SESSION_END.json').exists()
    assert checks and len(checks) % 2 == 0
    assert checks[::2] == [dict(controller_rollover=True)] * (len(checks)//2)
    assert checks[1::2] == [dict(controller_rollover=True, previous=True)] * (len(checks)//2)
    with pytest.raises(ValueError, match='changes only the controller'):
        assignment.validate_release_update(dict(update,q3_drain_grace_seconds=5))


def test_release_requires_a_launcher_that_bundles_its_own_worker_modules(tmp_path):
    # 2026-12-10: a launcher's bundled rpe_pbs_offline shadowed the release
    # checkout, so the 7a98 package lanes and the 5798 report reader never ran.
    import zipfile
    import build_rpe_pbs_combined_worker as build
    root = tmp_path/'release'
    sources = build.bundled_sources(root)
    # The launcher runs _pipeline_pbs_worker as its PBS transport; the 7a98
    # lanes were only in rpe_pbs_worker and never ran (2026-12-10 H8).
    assert sources['trottertracks/_collection_pbs_worker.py'] == root/'src/trottertracks/_pipeline_pbs_worker.py'
    # The standalone HEXZ codec is bundled for HCHAIN_RESULT.json.hexz (2026-12-10).
    assert sources['trottertracks/rpe_hexz.py'] == root/'src/trottertracks/rpe_hexz.py'
    for path in sources.values():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('current '+path.name)
    launcher = tmp_path/'pilot-worker.pyz'
    with zipfile.ZipFile(launcher, 'w') as bundle:
        for member, path in sources.items():
            bundle.writestr(member, path.read_text())
        bundle.writestr('trottertracks/_unmapped_extra.py', 'pinned extra')
    target = dict(python=str(launcher), transport_root=str(root))
    assert build.stale_bundled_modules(launcher, root) == []
    assert assignment.release_launcher_staleness(target, rolling=False) == []
    (root/'src/trottertracks/rpe_pbs_offline.py').write_text('newer worker')
    (root/'scripts/run_rpe_pbs_storage_worker.py').write_text('newer storage worker')
    (root/'src/trottertracks/_pipeline_pbs_worker.py').write_text('newer transport')
    stale = ['__main__.py', 'trottertracks/_collection_pbs_worker.py', 'trottertracks/rpe_pbs_offline.py']
    assert build.stale_bundled_modules(launcher, root) == stale
    with pytest.raises(ValueError, match='Rebuild the worker launcher.*rpe_pbs_offline'):
        assignment.release_launcher_staleness(target, rolling=False)
    # A live controller update keeps the worker; it reports what waits.
    assert assignment.release_launcher_staleness(target, rolling=True) == stale
    assert assignment.release_launcher_staleness(dict(target, python='/fixed/python3'), rolling=False) == []


def test_live_rollout_uses_original_packets_and_checks_each_controller(tmp_path, monkeypatch):
    import rpe_pbs_rollout as rollout

    run, prior, _ = prepare(tmp_path, monkeypatch, hosts=HOSTS)
    original = assignment.read(run/'LAUNCH.json')
    update = dict(worker_source='b'*40, worker_root='/fixed/new', keep_running_attempts=True)
    release_file = tmp_path/'update.json'
    put(release_file, update)
    nodes = {host:(f'{i}.test',f'node{i}') for i,host in enumerate(HOSTS)}
    rows = rollout.packet_rows(prior)
    args = SimpleNamespace(prior=prior,output=tmp_path/'unused',release_file=release_file,
        remote_release_file=Path('/fixed/update.json'),remote_packet=['/fixed/inbox'],
        node=[h+'='+j+'@'+n for h,(j,n) in nodes.items()],execute=False,
        drain_wait_seconds=30,attach_wait_seconds=30,first_task_wait_seconds=60,stage_runtime=False)
    requests = []
    start_probes = []
    incompatible = {HOSTS[-1]}
    warming, released = Event(), Event()

    def compute(_, alias, binding, *command, timeout):
        host = next(host for host,node in nodes.items() if node == binding)
        if any(str(arg).endswith('/rpe_pbs_rollover_warmup.py') for arg in command):
            assert command[-3:] == (binding[0], host, update['worker_source'])
            assert timeout == 25
            warming.set()
            assert released.wait(5)
            if getattr(args, 'start_jobs', None):
                raise subprocess.TimeoutExpired(command, timeout)
            return json.dumps(dict(status='WARMED', history_bytes=32))
        if '-c' in command:
            assert command[5] == rows[host][3]['token']
            assert '--apply' not in command
            if '--start-sessions' in command:
                start_probes.append(host)
                selected=json.loads(command[command.index('--start-sessions')+1])
                assert selected=={h:[rows[h][3]['token'],nodes[h][0],h+':boot',2] for h in HOSTS}
                return json.dumps(dict(target_task_starts={'retained':{'host_id':HOSTS[-1]}}))
            status = None if host in incompatible else dict(protocol=1,status='READY',source='a'*40)
            if '--wait-attach' in command:
                assert requests
                status = dict(protocol=1,status='ACTIVE',source=update['worker_source'],update=update,started_epoch=2)
                if getattr(args,'start_jobs',None):
                    assert command[command.index('--wait-task')+1]=='0'
                    assert '--start-jobs' not in command
            return json.dumps(dict(start=dict(job_id=binding[0]),fresh_heartbeat=True,
                local_clock_confirmed=True,staged_release_ready=True,controller_rollover=status,
                rollover_warmup_ready=host==HOSTS[0],
                state=dict(independent_active=True,host_id=host,clock_id=host+':boot')))
        assert '--drain-for-release-update' in command
        assert all(h+'='+r[3]['token'] in command for h,r in rows.items())
        assert warming.wait(5)
        requests.append(host)
        released.set()
        return json.dumps(dict(status='CONTROLLER_RELEASE_REQUESTED'))

    monkeypatch.setattr(rollout, 'compute', compute)
    assert rollout.rollout(args)['mode'] == 'LIVE_CONTROLLER_UPDATE'
    args.execute = True
    assert rollout.rollout(args)['status'] == 'ATTACH_HOLD'
    assert not requests
    incompatible.clear()
    summary = rollout.rollout(args)
    assert summary['status'] == 'INDEPENDENT_ACTIVE'
    assert set(summary['sessions']) == set(HOSTS)
    assert summary['warmup'][HOSTS[0]]['history_bytes'] == 32
    assert len(requests) == 1
    assert assignment.read(run/'LAUNCH.json') == original
    assert not args.output.exists()
    args.start_jobs=['retained']
    summary=rollout.rollout(args)
    assert summary['status']=='INDEPENDENT_ACTIVE'
    assert summary['warmup'][HOSTS[0]]['status'] == 'FALLBACK'
    assert summary['job_start_verification']['started']['retained']['host_id']==HOSTS[-1]
    assert len(start_probes)==1


def test_rollover_history_warmup_reads_only_ended_sealed_paths(tmp_path, monkeypatch):
    import rpe_hchain_pbs_history as history
    import rpe_hchain_preparation_reuse as reuse
    import rpe_pbs_rollover_warmup as warmup

    old, other = tmp_path/'ended', tmp_path/'not-sealed'
    path = tmp_path/'PBS_PREDECESSOR_HISTORY_SEAL.json'
    put(path, dict(version=history.HISTORY_SEAL_VERSION, entries={str(old):'digest'}))
    monkeypatch.setattr(reuse, 'ended_pbs_preparation_part', lambda ref: ref['path'])
    paths = list(warmup.history_files(tmp_path, dict(pbs_q3_predecessors=[
        dict(path=old), dict(path=other), dict(path=old)])))
    assert [p for p in paths if p.name == 'QUEUE.sqlite3'] == [old/'distributed/QUEUE.sqlite3']
    sealed = paths[-1]
    sealed.parent.mkdir(parents=True)
    sealed.write_bytes(b'test' * 16)
    paths[0].parent.mkdir(parents=True)
    paths[0].symlink_to(sealed)  # no reads through disposable-cache links
    assert warmup.warm_history_files(paths, limit=48, file_limit=32) == 32
    assert sealed.read_bytes() == b'test' * 16


@pytest.mark.parametrize(('entry', 'independent', 'allocation', 'requested', 'expected'), [
    ('run_rpe_schedule_search.py', '1', 'allocation', None, '1'),
    ('run_rpe_schedule_search.py', '1', 'allocation', '0', '0'),
    ('run_rpe_schedule_search.py', '1', None, None, None),
    ('run_rpe_schedule_search.py', '0', 'allocation', None, None),
    ('run_rpe_method_optimizer.py', '1', 'allocation', None, None),
])
def test_shared_headroom_default_is_limited_to_allocated_independent_width_search(
        tmp_path, monkeypatch, entry, independent, allocation, requested, expected):
    import os
    import run_rpe_pbs_controller as controller
    from trottertracks import rpe_controller_context
    from trottertracks.rpe_local_audit_pilot import UNIFIED_ENV

    monkeypatch.setenv('PBS_JOBID', 'original')
    monkeypatch.setenv('RPE_PBS_INDEPENDENT_PREPARATION', independent)
    for name, value in (('RPE_PBS_Q3_ALLOCATION_DIR', allocation), (UNIFIED_ENV, requested)):
        monkeypatch.setenv(name, value if value is not None else '')
        if value is None:
            monkeypatch.delenv(name)
    monkeypatch.setattr(controller.sys, 'argv', [str(controller.ROOT), str(tmp_path), 'a'*40, entry])
    monkeypatch.setattr(controller.sys, 'path', list(sys.path))
    monkeypatch.setattr(rpe_controller_context, 'bind', lambda *_: None)
    objects = tmp_path/'objects'
    objects.mkdir()
    monkeypatch.setenv('GIT_ALTERNATE_OBJECT_DIRECTORIES', '')
    git_outputs = {
        ('git', 'rev-parse', 'HEAD'): 'a'*40+'\n',
        ('git', 'rev-parse', '--git-path', 'objects'): str(objects)+'\n',
    }
    monkeypatch.setattr(controller.subprocess, 'check_output', lambda command, **_: git_outputs[tuple(command)])
    targets = []
    monkeypatch.setattr(controller.runpy, 'run_path', lambda path, **_: targets.append(Path(path).name))
    controller.main()
    assert targets == [entry]
    assert os.environ.get(UNIFIED_ENV) == expected


def test_rollover_warmup_requires_the_original_live_allocation(tmp_path, monkeypatch):
    import rpe_pbs_rollover_warmup as warmup

    allocation = tmp_path/'allocations'/'session'
    allocation.mkdir(parents=True)
    put(allocation/'SESSION_START.json', {'job_id':'original'})
    monkeypatch.setattr(assignment, 'on_compute_node', lambda: None)
    monkeypatch.setenv('PBS_JOBID', 'original')
    monkeypatch.setattr(warmup.subprocess, 'check_output', lambda *a, **k: 'expected\n')
    with pytest.raises(ValueError, match='Warmup allocation or release differs'):
        warmup.warmup(allocation, 'different', 'host', 'expected')
    put(allocation/'SESSION_END.json', {'reason':'WORKER_EXIT'})
    with pytest.raises(ValueError, match='Warmup allocation or release differs'):
        warmup.warmup(allocation, 'original', 'host', 'expected')


def test_rollover_warmup_uses_original_h4_catalog_cache(tmp_path, monkeypatch):
    import rpe_pbs_rollover_warmup as warmup
    from trottertracks import rpe_controller_context, rpe_method_optimizer, rpe_pbs_offline

    root, _, _, _, spec, plan, observed = fixture(tmp_path)
    profile = spec['profile']
    allocation = root/'allocations'/spec['token']
    search = Path(profile['pbs']['independent_root'])
    part = search/'parts'/'package'
    job, host, source = observed['job_id'], profile['host_id'], 'f'*40
    put(allocation/'SESSION_START.json', {'job_id':job})
    put(allocation/'SPEC.json', spec)
    put(Path(profile['pbs']['offline_plan']['path']), plan)
    put(part/'BLOCK_STATUS.json', {'status':'RUNNING', 'host_id':host})
    put(part/'ROUND.json', {})
    problem = {'evidence':{'saved_catalog_inputs':{'commit':'a'*40, 'path':'inputs.json'}}}
    put(part/'PROBLEM.json', problem)
    monkeypatch.setenv('PBS_JOBID', job)
    monkeypatch.setenv('RPE_PBS_FIXED_PATH_MAP', '{}')
    monkeypatch.setattr(assignment, 'on_compute_node', lambda: None)
    monkeypatch.setattr(warmup.subprocess, 'check_output', lambda *a, **k: source+'\n')
    monkeypatch.setattr(rpe_controller_context, 'bind', lambda *a: None)
    monkeypatch.setattr(rpe_pbs_offline, 'input_environment', lambda repositories: {})
    with patch.object(rpe_method_optimizer, 'load_catalog_cached') as load:
        assert warmup.warmup(allocation, job, host, source) == dict(
            status='WARMED', part='package', catalog=True)
        load.assert_called_once_with(search, problem, part/'preparation/saved-catalog')
    assert sorted(p.name for p in part.iterdir()) == ['BLOCK_STATUS.json', 'PROBLEM.json', 'ROUND.json']


def test_width_rollover_warms_owned_routes_and_a_bounded_queue(tmp_path, monkeypatch):
    import rpe_pbs_rollover_warmup as warmup
    from trottertracks import rpe_q3_coordinator

    part = tmp_path/'part'
    queue = part/'distributed'/'QUEUE.sqlite3'
    queue.parent.mkdir(parents=True)
    with sqlite3.connect(queue) as db:
        db.execute('CREATE TABLE jobs(method, request, state, detail, attempt_id, enqueued_epoch, job_id)')
        db.executemany('INSERT INTO jobs VALUES(?,?,?,?,?,?,?)', [
            ('PR_DF', json.dumps(dict(method='PR_DF', request_id=f'queued{i}')), 'QUEUED', '{}', None, i, f'queued{i}')
            for i in range(10)] + [('PR_DF', json.dumps(dict(method='PR_DF', request_id='owned')),
                                   'RUNNING', '{}', 'attempt', 10, 'owned')])
    seen = []
    caches = []

    def input_hashes(root, request, cache):
        assert root == tmp_path
        seen.append(request['request_id'])
        caches.append(cache)
        return [{'sha256': 'fixed'}]

    monkeypatch.setattr(rpe_q3_coordinator, 'input_hashes', input_hashes)
    assert warmup.warm_width_route_inputs(tmp_path, part) == 8
    assert seen == ['owned', *(f'queued{i}' for i in range(7))]
    assert all(cache is caches[0] for cache in caches)


@pytest.mark.parametrize('hosts',[('pbs-a',),('pbs-a','pbs-b')])
def test_rollout_plan_hold_resume_and_attach(tmp_path,monkeypatch,hosts):
    import rpe_pbs_rollout as rollout
    run,prior,_=prepare(tmp_path,monkeypatch,hosts=hosts)
    output=tmp_path/'new'
    release_file=tmp_path/'update.json'
    update=dict(worker_source='b'*40,worker_root='/fixed/new')
    put(release_file,update)
    nodes={h:(f'{i}.test',f'node{i}') for i,h in enumerate(hosts)}
    args=SimpleNamespace(prior=prior,output=output,release_file=release_file,
        remote_release_file=Path('/fixed/update.json'),remote_packet=['/fixed/inbox'],
        node=[h+'='+j+'@'+n for h,(j,n) in nodes.items()],execute=False,
        drain_wait_seconds=30,stage_runtime=len(hosts)>1)
    old=rollout.packet_rows(prior)
    calls=[]
    hold=True
    fail_prepare=True
    fail_observe=False
    heartbeat_fresh=True
    verified_jobs={}
    end=dict(reason='WORKER_EXIT',returncode=0,epoch=2)
    def start(h):
        return dict(job_id=nodes[h][0],epoch=1)
    def compute(_,alias,binding,*cmd,timeout):
        h=next(h for h,v in nodes.items() if v==binding)
        if '-c' in cmd:
            token=cmd[5]
            if '--start-sessions' in cmd:
                calls.append(('start_probe',h))
                assert cmd[cmd.index('--wait-task')+1]=='60'
                assert json.loads(cmd[cmd.index('--start-sessions')+1])=={
                    k:[new[k][3]['token'],nodes[k][0],k+':boot',1] for k in hosts}
                return json.dumps(dict(target_task_starts={
                    job:event for jobs in verified_jobs.values() for job,event in jobs.items()}))
            calls.append(('apply' if '--apply' in cmd else 'probe',h))
            if token==old[h][3]['token']:
                return json.dumps(dict(start=start(h),end=end if not hold else None,staged_release_ready=True))
            if fail_observe and h==hosts[0] and '--wait-attach' in cmd:
                raise subprocess.TimeoutExpired('synthetic attached observation',1)
            verification={}
            if '--start-jobs' in cmd:
                assert len(hosts)==1
                assert json.loads(cmd[cmd.index('--start-jobs')+1])==args.start_jobs
                verification['target_task_starts']=verified_jobs.get(h,{})
            elif getattr(args,'start_jobs',None) and '--wait-task' in cmd:
                assert cmd[cmd.index('--wait-task')+1]=='0'
            return json.dumps(dict(start=start(h),end=None,applied=dict(token=token),**verification,
                fresh_heartbeat=heartbeat_fresh,local_clock_confirmed=True,
                state=dict(source_sha=update['worker_source'],independent_active=True,host_id=h,clock_id=h+':boot')))
        if '--drain-and-inventory-for-release-update' in cmd:
            calls.append(('drain',h))
            assert all(h+'='+old[h][3]['token'] in cmd for h in hosts)
            return json.dumps(dict(status='HOLD' if hold else 'PASS',
                sessions={h:dict(session_start=start(h),session_end=end) for h in hosts}))
        assert '--apply' in cmd
        calls.append(('apply',h))
        return '{}'
    monkeypatch.setattr(rollout,'compute',compute)
    new={}
    def prepare_update(prior_,output_,inventory,_,remote_packet,entry,**kw):
        assert inventory['status']=='PASS'
        calls.append(('prepare',None))
        if fail_prepare:
            raise RuntimeError('synthetic local interruption after inventory')
        for h,row in old.items():
            _,path,delivery,spec,root=row
            updated=deepcopy(spec)
            updated['token']='f'*31+str(hosts.index(h))
            delivery=dict(delivery,destination='/fixed/inbox/'+updated['token'],gateway=entry)
            new[h]=(h,path,delivery,updated,root)
        put(run/'LAUNCH.json',dict(packet=str(output),previous_packet=str(prior),
            phase='RELEASE_UPDATE_PREPARED',release_update=update,
            release_bindings={h:dict(job_id=nodes[h][0]) for h in hosts}))
    real_rows=rollout.packet_rows
    monkeypatch.setattr(rollout,'packet_rows',lambda path:new if path==output else real_rows(path))
    monkeypatch.setattr(assignment,'prepare_interrupted_resume',prepare_update)
    def publish(path):
        calls.append(('publish',None))
        return dict(status='ASSIGNMENT_PUBLISHED')
    monkeypatch.setattr(assignment,'publish',publish)
    assert rollout.rollout(args)['status']=='PLAN_ONLY'
    assert not calls
    args.execute=True
    assert rollout.rollout(args)['status']=='HOLD'
    assert not any(c[0] in ('prepare','publish','apply') for c in calls)
    hold=False
    with pytest.raises(RuntimeError,match='after inventory'):
        rollout.rollout(args)
    assert (tmp_path/'new-inventory.json').is_file()
    assert not any(c[0] in ('publish','apply') for c in calls)
    fail_prepare=False
    calls.clear()
    # Same final inventory is reused rather than draining or staging again.
    # Multi-node calls use the original reservations; no extra submission.
    result=rollout.rollout(args)
    assert not any(c[0]=='drain' for c in calls)
    assert result['status']=='INDEPENDENT_ACTIVE'
    assert {h for stage,h in calls if stage=='apply'}==set(hosts)
    assert {'preflight','prepare_successor','publish','attach_and_probe'} <= result['timings_seconds'].keys()
    assert 'drain_and_inventory' not in result['timings_seconds']
    assert sum(1 for stage,_ in calls if stage=='apply')==len(hosts)
    assert (tmp_path/'new-inventory.json').is_file()
    calls.clear()
    assert rollout.rollout(args)['status']=='INDEPENDENT_ACTIVE'
    assert not any(c[0] in ('prepare','drain','publish','apply') for c in calls)
    args.start_jobs=['original-one','original-two']
    args.attach_wait_seconds=10
    args.first_task_wait_seconds=60
    calls.clear()
    verified_jobs[hosts[0]]={'original-one':{'job_id':'original-one'}}
    pending=rollout.rollout(args)
    assert pending['status']=='JOB_START_PENDING'
    assert pending['job_start_verification']['pending']==['original-two']
    assert sum(stage=='start_probe' for stage,_ in calls)==(len(hosts)>1)
    calls.clear()
    verified_jobs.setdefault(hosts[-1],{})['original-two']={'job_id':'original-two'}
    confirmed=rollout.rollout(args)
    assert confirmed['status']=='INDEPENDENT_ACTIVE'
    assert confirmed['job_start_verification']['pending']==[]
    assert set(confirmed['job_start_verification']['started'])==set(args.start_jobs)
    assert sum(stage=='start_probe' for stage,_ in calls)==(len(hosts)>1)
    assert not any(c[0] in ('prepare','drain','publish','apply') for c in calls)
    args.start_jobs=[]
    args.first_task_wait_seconds=0
    heartbeat_fresh=False
    calls.clear()
    assert rollout.rollout(args)['status']=='ATTACH_PENDING'
    assert not any(c[0] in ('prepare','drain','publish','apply') for c in calls)
    # A follow-up observation on an already attached session may lose its
    # connection. Preserve its preflight and every other host's report.
    heartbeat_fresh=True;fail_observe=True;args.attach_wait_seconds=1
    calls.clear()
    observed=rollout.rollout(args)
    assert observed['status']=='ATTACH_HOLD'
    assert observed['sessions'][hosts[0]]['error']
    assert observed['sessions'][hosts[0]]['applied']['token']==new[hosts[0]][3]['token']
    assert set(observed['sessions'])==set(hosts)
    assert not any(c[0] in ('prepare','drain','publish','apply') for c in calls)
    fail_observe=False
    args.node[0]=hosts[0]+'=different.test@node0'
    calls.clear()
    with pytest.raises(ValueError,match='inventoried PBS reservations'):
        rollout.rollout(args)
    assert not calls


@pytest.mark.parametrize('hosts',[('pbs-a',),('pbs-a','pbs-b')])
def test_rollout_resumes_user_stopped_run_in_new_reservations(tmp_path,monkeypatch,hosts):
    """New physical reservations reuse the same RUN; no drain or new namespace."""
    import rpe_pbs_rollout as rollout
    run,prior,_=prepare(tmp_path,monkeypatch,hosts=hosts)
    output=tmp_path/'new'
    release_file=tmp_path/'update.json'
    update=dict(worker_source='b'*40,worker_root='/fixed/new')
    put(release_file,update)
    nodes={h:(f'{i+7}.new',f'newnode{i}') for i,h in enumerate(hosts)}
    slots={h:'replacement-'+h for h in hosts}
    inboxes={h:f'/fixed/{slots[h]}/allocations/{str(i)*32}/assignments' for i,h in enumerate(hosts)}
    args=SimpleNamespace(prior=prior,output=output,release_file=release_file,
        remote_release_file=Path('/fixed/update.json'),remote_packet=[h+'='+p for h,p in inboxes.items()],
        node=[h+'='+j+'@'+n for h,(j,n) in nodes.items()],execute=False,drain_wait_seconds=30,
        reservation=[h+'='+slot for h,slot in slots.items()])
    old=rollout.packet_rows(prior)
    previous={h:row[3]['token'] for h,row in old.items()}
    with pytest.raises(ValueError,match='user STOP'):
        rollout.rollout(args)
    put(run/'STOP_REQUESTED.json',dict(reason='USER_REQUESTED_STOP',sessions=previous))
    with pytest.raises(ValueError,match='stopped or finalized'):
        rollout.rollout(SimpleNamespace(**dict(vars(args),reservation=None)))
    calls=[];new={}
    def compute(_,alias,binding,*cmd,timeout):
        h=next(h for h,v in nodes.items() if v==binding)
        assert '--drain-and-inventory-for-release-update' not in cmd
        token=cmd[5]
        assert token==new[h][3]['token']  # never an old session in another reservation
        assert '--apply' not in cmd
        calls.append(('apply' if '--apply-stopped-inbox' in cmd else 'probe',h))
        return json.dumps(dict(start=dict(job_id=nodes[h][0]),end=None,applied=dict(token=token),
            staged_release_ready=True,fresh_heartbeat=True,
            state=dict(source_sha=update['worker_source'],independent_active=True)))
    monkeypatch.setattr(rollout,'compute',compute)
    def stopped(prior_,output_,reservations,remote_packet,entry,*,release_update):
        assert (prior_,output_,reservations,release_update)==(prior,output,slots,update)
        assert remote_packet==args.remote_packet and entry==update['worker_root']+'/scripts/rpe_pbs_file_assignment.py'
        calls.append(('prepare',None))
        for h,row in old.items():
            _,path,delivery,spec,root=row
            updated=dict(spec,token='e'*31+str(hosts.index(h)))
            new[h]=(h,path,dict(delivery,destination=inboxes[h]+'/'+updated['token'],gateway=entry),updated,root)
        (run/'STOP_REQUESTED.json').unlink()
        put(run/'LAUNCH.json',dict(packet=str(output),previous_packet=str(prior),phase='STOPPED_RESUME_PREPARED',
                                   release_update=update,reservations=slots))
    real_rows=rollout.packet_rows
    monkeypatch.setattr(rollout,'packet_rows',lambda path:new if path==output else real_rows(path))
    monkeypatch.setattr(assignment,'prepare_stopped_resume',stopped)
    monkeypatch.setattr(assignment,'prepare_interrupted_resume',lambda *a,**k:pytest.fail('release-update path'))
    monkeypatch.setattr(assignment,'publish',lambda path:calls.append(('publish',None)) or dict(status='ASSIGNMENTS_PUBLISHED'))
    plan=rollout.rollout(args)
    assert plan['status']=='PLAN_ONLY' and plan['mode']=='STOPPED_RESUME' and not calls
    args.execute=True
    result=rollout.rollout(args)
    assert result['status']=='INDEPENDENT_ACTIVE'
    assert [c[0] for c in calls][:1]==['prepare'] and ('publish',None) in calls
    assert {h for stage,h in calls if stage=='apply'}==set(hosts)
    assert 'drain_and_inventory' not in result['timings_seconds']
    assert {'prepare_successor','preflight','publish','attach_and_probe'}<=result['timings_seconds'].keys()
    # A repeated invocation recognises the prepared same-RUN selection.
    calls.clear()
    assert rollout.rollout(args)['status']=='INDEPENDENT_ACTIVE'
    assert not any(c[0] in ('prepare','publish','apply') for c in calls)
    with pytest.raises(ValueError,match='another update'):
        rollout.rollout(SimpleNamespace(**dict(vars(args),reservation=[h+'=other-'+h for h in hosts])))


def test_rollout_compute_uses_only_attached_node(monkeypatch,tmp_path):
    import rpe_pbs_rollout as rollout
    args=SimpleNamespace(identity=None,known_hosts=tmp_path/'known hosts',ssh_user='researcher')
    def run(cmd,**kw):
        assert cmd[:4]==['ssh','-T','-J','login']
        assert 'ConnectTimeout=60' in cmd
        assert 'StrictHostKeyChecking=yes' in cmd
        assert cmd[-2]=='researcher@node'
        import shlex
        assert shlex.split(cmd[-1])==['/opt/pbs/bin/pbs_attach','-j','123.server','/usr/bin/env',
            'PBS_JOBID=123.server','PBS_NODEFILE=/var/spool/pbs/aux/123.server','/fixed/python','-B','/fixed/entry','--apply','/fixed/inbox']
        return '{}'
    monkeypatch.setattr(subprocess,'check_output',run)
    assert rollout.compute(args,'login',('123.server','node'),'/fixed/python','-B',
                           '/fixed/entry','--apply','/fixed/inbox')=='{}'


@pytest.mark.parametrize('storage_adapter', [False, True])
def test_rollout_build_and_stage_exact_sparse_release(tmp_path, storage_adapter):
    import os
    import socket
    import shutil
    from rpe_pbs_rollout import PROBE
    from rpe_pbs_rollout_stage import build_payload, STAGE, STAGE_AND_CLEAN, file_sha
    repo=tmp_path/'repo'
    repo.mkdir()
    def git(*cmd):
        return subprocess.check_output(['git','-C',str(repo),'-c','user.name=fixture',
            '-c','user.email=fixture@example.invalid',*cmd],text=True,stderr=subprocess.PIPE).strip()
    git('init','-q')
    (repo/'scripts').mkdir()
    (repo/'scripts/rpe_pbs_file_assignment.py').write_text('# fixed entry\n')
    (repo/'src').mkdir()
    (repo/'src/固定.py').write_text('# fixed transport\n')
    adapter_files = {'scripts/run_rpe_optimizer_q3_job.py': b'# fixed Q3 wrapper\n',
                     'src/trottertracks/rpe_q3_evidence.py': b'# fixed Q3 proof storage\n'}
    if storage_adapter:
        for name, raw in adapter_files.items():
            path = repo/name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(raw)
    (repo/'docs').mkdir()
    (repo/'docs/raw.data').write_text('not transport')
    (repo/'docs/runtime.py').write_text('# supplied dependency\n')
    git('add','.');git('commit','-qm','historical fixture')
    historical = git('rev-parse','HEAD')
    if storage_adapter:
        for name in adapter_files:
            (repo/name).unlink()
    (repo/'docs/raw.data').write_text('current evidence')
    git('add','.');git('commit','-qm','fixture')
    source=git('rev-parse','HEAD')
    (repo/'src/固定.py').write_text('# dirty and not authorized\n')
    payload=tmp_path/'payload';payload.mkdir()
    launcher=tmp_path/'local.pyz';launcher.write_bytes(b'fixed launcher');launcher.chmod(0o755)
    runtime=tmp_path/'runtime';release=tmp_path/'release/UPDATE.json'
    dst=release.parent/'launcher.pyz'
    update=dict(worker_source=source,worker_root=str(runtime),launcher=dict(path=str(dst),sha256=file_sha(launcher)),
                runtime_inputs=dict(extra_files=['docs/runtime.py'],
                                    git_inputs=[dict(commit=historical, path='docs/raw.data')]))
    adapter = tmp_path/'adapter'
    if storage_adapter:
        update['q3_storage_adapter'] = {
            'route_kind': 'pf_b_pf6', 'previous_commit': 'a'*40, 'adapter_root': str(adapter),
            'adapter_manifest': {'commit': historical, 'files': {
                name: hashlib.sha256(raw).hexdigest() for name, raw in adapter_files.items()}}}
    assignment.validate_release_update(update)
    manifest=build_payload(payload,repo,update,launcher)
    assert file_sha(payload/'runtime.pack')==manifest['sha256']
    job='123.fixture';node=socket.gethostname()
    nodefile=tmp_path/'nodes';nodefile.write_text(node+'\n')
    env=dict(os.environ,PBS_JOBID=job,PBS_NODEFILE=str(nodefile))
    cmd=[sys.executable,'-B','-c',STAGE,str(payload),str(release),
         assignment.encode(update).decode(),assignment.encode(manifest).decode(),job,node]
    assert json.loads(subprocess.check_output(cmd,env=env))['status']=='STAGED'
    assert (runtime/'src/固定.py').read_text()=='# fixed transport\n'
    assert not (runtime/'docs/raw.data').exists()
    assert (runtime/'docs/runtime.py').read_text() == '# supplied dependency\n'
    assert subprocess.check_output(['git','-C',str(runtime),'show',
                                    historical+':docs/raw.data']) == b'not transport'
    assert assignment.read(release)==update and dst.read_bytes()==launcher.read_bytes()
    assert dst.stat().st_mode & 0o100
    inode=runtime.stat().st_ino
    assert json.loads(subprocess.check_output(cmd,env=env))['status']=='STAGED'
    assert inode==runtime.stat().st_ino
    stage=release.parent/('.rollout-stage-'+'a'*32)
    shutil.copytree(payload,stage)
    cleaned=list(cmd);cleaned[3]=STAGE_AND_CLEAN;cleaned[4]=str(stage)
    assert json.loads(subprocess.check_output(cleaned,env=env))['status']=='STAGED'
    assert not stage.exists() and inode==runtime.stat().st_ino
    probe=[sys.executable,'-B','-c',PROBE,str(tmp_path/'run'),'b'*32,str(release),
           assignment.encode(update).decode(),job,node,str(tmp_path/'packet'),'allow-missing-release']
    assert json.loads(subprocess.check_output(probe,env=env))['staged_release_ready']
    if storage_adapter:
        assert all((adapter/name).read_bytes() == raw for name, raw in adapter_files.items())
        assert not any((runtime/name).exists() for name in adapter_files)
        changed = adapter/'scripts/run_rpe_optimizer_q3_job.py'
        changed.write_text('# changed adapter')
        with pytest.raises(subprocess.CalledProcessError):
            subprocess.check_output(cmd, env=env, stderr=subprocess.PIPE)
        with pytest.raises(subprocess.CalledProcessError):
            subprocess.check_output(probe, env=env, stderr=subprocess.PIPE)
        changed.write_bytes(adapter_files['scripts/run_rpe_optimizer_q3_job.py'])
    # A changed fixed release must not be overwritten by a repeat build.
    (runtime/'src/固定.py').write_text('# changed')
    with pytest.raises(subprocess.CalledProcessError):
        subprocess.check_output(cmd,env=env,stderr=subprocess.PIPE)
    assert (runtime/'src/固定.py').read_text()=='# changed'
    with pytest.raises(subprocess.CalledProcessError):
        subprocess.check_output(probe,env=env,stderr=subprocess.PIPE)


def test_rollout_status_file_reuses_actual_node_and_checks_session(tmp_path):
    import rpe_pbs_rollout as rollout
    spec=dict(token='a'*32)
    rows={'pbs-a':('pbs-a',None,None,spec,None)}
    file=tmp_path/'status.json'
    put(file,dict(token=spec['token'],job='1.test',host='NODE-01.example',
                  start=dict(job_id='1.test')))
    assert rollout.status_node_values(['pbs-a='+str(file)],rows,tmp_path,False)==['pbs-a=1.test@node-01']
    put(file,dict(job='1.test',host='NODE-01.example',
                  old=dict(token='b'*32),new=dict(token=spec['token'],start=dict(job_id='1.test'))))
    assert rollout.status_node_values(['pbs-a='+str(file)],rows,tmp_path,False)==['pbs-a=1.test@node-01']
    put(file,dict(token='b'*32,job='1.test',host='NODE-01.example'))
    with pytest.raises(ValueError,match='selected session'):
        rollout.status_node_values(['pbs-a='+str(file)],rows,tmp_path,False)


def test_q3_storage_runtime_probe_rejects_stale_bundled_export_reader(tmp_path, monkeypatch):
    from zipfile import ZipFile

    source = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    launcher = tmp_path/'worker.pyz'
    member = 'trottertracks/_pipeline_q3_coordinator.py'
    with ZipFile(launcher, 'w') as bundle:
        bundle.writestr(member, b'# old completion verifier')
    profile = {'pbs': {'offline_common_controller': True, 'worker_root': str(ROOT),
                       'worker_source': source, 'q3_storage_adapter': {'route_kind': 'pf_b_pf6'}}}
    spec = {'python': str(launcher), 'transport_root': str(ROOT), 'profile': profile}
    plan = {'settings': {'code_root': str(ROOT), 'source': source, 'interpreter': sys.executable},
            'problem': {'problem': {'system': 'H4'}}, 'round': {}}
    with pytest.raises(ValueError, match='requires the matching worker launcher'):
        assignment.verify_assignment_runtime(spec, plan)
    with ZipFile(launcher, 'w') as bundle:
        bundle.writestr(member, (ROOT/'src/trottertracks/rpe_q3_coordinator.py').read_bytes())
    commands = []
    run = subprocess.run

    def record_probe(args, **kwargs):
        if args[-2:] == ['--check-imports', '--check-q3-storage-profile']:
            commands.append((args, kwargs))
            return
        return run(args, **kwargs)

    monkeypatch.setattr(assignment.subprocess, 'run', record_probe)
    assignment.verify_assignment_runtime(spec, plan)
    args, options = commands[0]
    assert args[-2:] == ['--check-imports', '--check-q3-storage-profile']
    assert json.loads(options['input']) == dict(profile=profile, problem=plan['problem'], spec=plan['round'])


@pytest.mark.parametrize('age,matching_job,expected',[(1,True,True),(120,True,False),(1,False,False)])
def test_rollout_probe_checks_actual_heartbeat_freshness(tmp_path,age,matching_job,expected):
    import os
    import socket
    import time
    import rpe_pbs_rollout as rollout
    root=tmp_path/'root';token='a'*32
    session=root/'allocations'/token
    session.mkdir(parents=True)
    job='123.fixture';node=socket.gethostname()
    put(session/'SESSION_START.json',dict(job_id=job,epoch=time.time()-300))
    # The status is otherwise plausible, but may be stale or from a different reservation.
    put(session/'STATE.json',dict(state='READY',ready=True,independent_active=True,
        source_sha='b'*40,epoch=time.time()-age,hostname=node,
        job_id=job if matching_job else '999.fixture'))
    nodefile=tmp_path/'nodes';nodefile.write_text(node+'\n')
    env=dict(os.environ,PBS_JOBID=job,PBS_NODEFILE=str(nodefile))
    report=json.loads(subprocess.check_output([sys.executable,'-B','-c',rollout.PROBE,
        str(root),token,'','{}',job,node,str(tmp_path/'packet')],env=env))
    assert report['fresh_heartbeat'] is expected


@pytest.mark.parametrize('order,receipt_token,stop,superseded', [
    ('hold-then-applied', 'session', False, True),
    ('applied-then-hold', 'session', False, False),
    ('hold-then-applied', 'other', False, False),
    ('hold-only', 'session', False, False),
    ('hold-then-applied', 'session', True, True),
])
def test_rollout_probe_treats_a_later_apply_receipt_as_superseding_hold(
        tmp_path, order, receipt_token, stop, superseded):
    import os
    import socket
    import time
    import rpe_pbs_rollout as rollout
    root=tmp_path/'root';token='a'*32;job='123.fixture';node=socket.gethostname()
    session=root/'allocations'/token;session.mkdir(parents=True)
    update=dict(worker_source='b'*40)
    if stop:
        update['keep_running_attempts']=True
        put(session/'CONTROL.json',dict(stop=True))
    put(session/'SESSION_START.json',dict(job_id=job,epoch=time.time()-300))
    put(session/'STATE.json',dict(state='READY',ready=True,independent_active=True,
        source_sha=update['worker_source'],epoch=time.time(),hostname=node,job_id=job))
    # An older keeper held the inbox copy before the attached apply ran.
    packet=tmp_path/'packet';old_hold=dict(reason='Interrupted recovery session set differs')
    put(packet/'HOLD.json',old_hold)
    if order!='hold-only':
        put(packet/'APPLIED.json',dict(token=token if receipt_token=='session' else 'c'*32,pilot='d'*32,
                                       stopped_before_registration=False))
        now=time.time_ns()
        first,second=('HOLD.json','APPLIED.json') if order=='hold-then-applied' else ('APPLIED.json','HOLD.json')
        os.utime(packet/first,ns=(now-38*10**9,now-38*10**9))
        os.utime(packet/second,ns=(now,now))
    nodefile=tmp_path/'nodes';nodefile.write_text(node+'\n')
    env=dict(os.environ,PBS_JOBID=job,PBS_NODEFILE=str(nodefile))
    report=json.loads(subprocess.check_output([sys.executable,'-B','-c',rollout.PROBE,
        str(root),token,'',json.dumps(update),job,node,str(packet),
        '--wait-attach','5','--wait-task','0'],env=env,timeout=30))
    assert report.get('superseded_hold')==(old_hold if superseded else None)
    if stop:
        # A session stop still holds the rollout after the receipt.
        assert report['hold']=={'reason':'PBS_SESSION_STOP'}
    else:
        assert report['hold']==(None if superseded else old_hold)


@pytest.mark.parametrize('rolling', [False, True])
def test_rollout_probe_observes_only_new_controller_task_on_its_clock(tmp_path, rolling):
    import os, socket, sqlite3, time
    from rpe_pbs_rollout import PROBE
    root=tmp_path/'run';token='a'*32;job='123.fixture';node=socket.gethostname()
    clock=node+':'+Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    directory=root/'allocations'/token;directory.mkdir(parents=True)
    start=time.time()-30
    put(directory/'SESSION_START.json',dict(epoch=start,job_id=job))
    update=dict(worker_source='b'*40)
    if rolling:
        update['keep_running_attempts'] = True
        put(directory/'CONTROLLER_ROLLOVER.json', dict(protocol=1,status='ACTIVE',
            source=update['worker_source'],update=update,started_epoch=start+8))
    put(directory/'STATE.json',dict(state='READY',ready=True,independent_active=True,
        source_sha='a'*40 if rolling else update['worker_source'],clock_id=clock,monotonic=time.monotonic(),
        host_id='pbs-a',job_id=job,hostname=node))
    plan=root/'plan.json';put(plan,dict(packages=[dict(id='part')]))
    put(directory/'PROFILE.json',dict(pbs=dict(offline_plan=dict(path=str(plan)))))
    packet=tmp_path/'packet';put(packet/'APPLIED.json',dict(token=token))
    part=root/'independent-search/parts/part'
    put(part/'BLOCK_STATUS.json',dict(host_id='pbs-a'))
    database=part/'distributed/QUEUE.sqlite3';database.parent.mkdir()
    with sqlite3.connect(database) as db:
        db.executescript('CREATE TABLE jobs(job_id TEXT,method TEXT);'
                         'CREATE TABLE events(sequence INTEGER,job_id TEXT,event TEXT,epoch REAL,detail TEXT);')
        db.execute('INSERT INTO jobs VALUES (?,?)',('fixture','PREPARATION:signal'))
        for seq,t,c in ((1,start-5,clock),(2,start+1,'foreign'),(3,start+7,clock),(4,start+9,clock)):
            db.execute('INSERT INTO events VALUES (?,?,?,?,?)',(seq,'fixture','STARTING',t,json.dumps({'clock_id':c})))
    nodefile=tmp_path/'nodes';nodefile.write_text(node+'\n')
    env=dict(os.environ,PBS_JOBID=job,PBS_NODEFILE=str(nodefile))
    report=json.loads(subprocess.check_output([sys.executable,'-B','-c',PROBE,
        str(root),token,'',json.dumps(update),job,node,str(packet),
        '--wait-attach','0','--wait-task','.1'],env=env))
    assert report['fresh_heartbeat'] is True
    key = 'seconds_from_controller_start' if rolling else 'seconds_from_session_start'
    assert report['first_task'][key] == (1 if rolling else 7)
    assert report['first_task']['method']=='PREPARATION:signal'

    # A package may have moved since the target began. Its original local
    # clock and new-session boundary still establish that specific start.
    put(part/'BLOCK_STATUS.json',dict(host_id='pbs-b'))
    with sqlite3.connect(database) as db:
        db.executemany('INSERT INTO jobs VALUES (?,?)',
                       [('original-one','PR_DF'),('original-two','TRUNCATED_PF')])
        db.executemany('INSERT INTO events VALUES (?,?,?,?,?)',[
            (5,'original-one','STARTING',start+11,json.dumps({'clock_id':clock})),
            (6,'original-two','STARTING',start-1,json.dumps({'clock_id':clock})),
            (7,'original-two','STARTING',start+12,json.dumps({'clock_id':'foreign'})),
            (8,'original-two','RUNNING',start+13,json.dumps({'clock_id':clock})),
        ])
    probe=[sys.executable,'-B','-c',PROBE,str(root),token,'',json.dumps(update),job,node,str(packet),
           '--start-jobs',json.dumps(['original-one','original-two'])]
    report=json.loads(subprocess.check_output(probe,env=env))
    assert set(report['target_task_starts'])=={'original-one'}
    assert 'first_task' not in report

    # A peer's wall clock is ahead. Its older event must stay excluded even
    # though it occurs after the observer's own session boundary.
    peer_token='c'*32
    peer_clock='other-node:boot'
    peer_job='456.fixture'
    peer_start=start+120
    peer=root/'allocations'/peer_token
    put(peer/'SESSION_START.json',dict(epoch=peer_start-8 if rolling else peer_start,job_id=peer_job))
    put(peer/'STATE.json',dict(clock_id=peer_clock,host_id='pbs-b',job_id=peer_job,
        source_sha=update['worker_source'],independent_active=True))
    if rolling:
        put(peer/'CONTROLLER_ROLLOVER.json',dict(status='ACTIVE',update=update,started_epoch=peer_start))
    with sqlite3.connect(database) as db:
        db.execute('INSERT INTO events VALUES (?,?,?,?,?)',
                   (9,'original-two','STARTING',peer_start-1,json.dumps({'clock_id':peer_clock})))
    sessions={'pbs-a':[token,job,clock,start+8 if rolling else start],
              'pbs-b':[peer_token,peer_job,peer_clock,peer_start]}
    shared=probe+['--start-sessions',json.dumps(sessions)]
    report=json.loads(subprocess.check_output(shared,env=env,timeout=5))
    assert set(report['target_task_starts'])=={'original-one'}
    with sqlite3.connect(database) as db:
        db.execute('INSERT INTO events VALUES (?,?,?,?,?)',
                   (10,'original-two','STARTING',peer_start+2,json.dumps({'clock_id':peer_clock})))
    with_wait=shared[:11]+['--wait-attach','0','--wait-task','60']+shared[11:]
    report=json.loads(subprocess.check_output(with_wait,env=env,timeout=5))
    assert set(report['target_task_starts'])=={'original-one','original-two'}
    assert report['target_task_starts']['original-two']['host_id']=='pbs-b'
    assert report['target_task_starts']['original-two'][key]==2
    put(peer/'SESSION_END.json',dict(epoch=peer_start+3))
    report=json.loads(subprocess.check_output(shared,env=env,timeout=5))
    assert set(report['target_task_starts'])=={'original-one'}

    with sqlite3.connect(database) as db:
        db.execute('INSERT INTO events VALUES (?,?,?,?,?)',
                   (11,'original-two','STARTING',start+14,json.dumps({'clock_id':clock})))
    report=json.loads(subprocess.check_output(probe,env=env))
    assert report['target_task_starts']['original-two']['host_id']=='pbs-a'
    assert report['target_task_starts']['original-two'][key]==(6 if rolling else 14)
    assert set(report['target_task_starts'])=={'original-one','original-two'}


def test_fleet_rollout_plans_once_and_runs_distinct_groups(tmp_path,monkeypatch):
    import rpe_pbs_rollout as R
    manifest=tmp_path/'fleet.json'
    put(manifest,{'H4':{'prior':'a','output':'new-a','node':['local=1.test@node1']},
                  'H6':{'prior':'b','output':'new-b','node':['local=2.test@node2'],'start_jobs':['original']}})
    calls=[]
    def rollout(args):
        assert args.start_jobs==(['original'] if args.prior.name=='b' else None)
        calls.append((args.prior.name,args.execute,args.stage_runtime))
        return dict(status='INDEPENDENT_ACTIVE' if args.execute else 'PLAN_ONLY',
            run=str(args.prior),nodes={'local':(args.node[0].split('=')[1].split('@')[0], 'node')},
            prepared=False)
    monkeypatch.setattr(R,'rollout',rollout)
    args=SimpleNamespace(fleet_plan=manifest,execute=False,stage_runtime=False)
    assert R.fleet_rollout(args)['status']=='FLEET_PLAN_ONLY'
    assert calls==[('a',False,False),('b',False,False)]
    calls.clear();args.execute=True
    assert R.fleet_rollout(args)['status']=='FLEET_INDEPENDENT_ACTIVE'
    assert sorted(calls)==[('a',False,False),('a',True,False),('b',False,False),('b',True,False)]
    put(manifest,{'H4':{'prior':'a','output':'new-a','node':['local=1.test@node']},
                  'H6':{'prior':'b','output':'new-b','node':['local=1.test@node'],'start_jobs':['original']}})
    with pytest.raises(ValueError,match='distinct RUNs'):
        R.fleet_rollout(args)


def test_fleet_stages_fixed_runtime_once_before_any_drain(tmp_path,monkeypatch):
    import rpe_pbs_rollout as R
    manifest=tmp_path/'fleet.json'
    put(manifest,{'H4':{'prior':'a','output':'new-a','node':['local=1.test@node1']},
                  'H6':{'prior':'b','output':'new-b','node':['local=2.test@node2']}})
    release=tmp_path/'update.json';put(release,dict(worker_source='a'*40,worker_root='/fixed/runtime'))
    events=[]
    def rollout(args):
        if args.execute:
            assert ('stage','1.test') in events
            assert args.stage_runtime is False
            events.append(('drain',args.prior.name))
        return dict(status='INDEPENDENT_ACTIVE' if args.execute else 'PLAN_ONLY',
                    run=str(args.prior),prepared=False,
                    nodes={'local':tuple(args.node[0].split('=')[1].split('@'))})
    def packets(path):
        path.mkdir(exist_ok=True)
        put(path/'OFFLINE_PLAN.json',dict(settings=dict(interpreter='/fixed/python')))
        return {'local':('local',path,dict(ssh_alias='fixture',destination='/fixed/inbox/token'),
                         dict(token='token'),'/fixed/root')}
    monkeypatch.setattr(R,'rollout',rollout)
    monkeypatch.setattr(R,'packet_rows',packets)
    monkeypatch.setattr(R,'compute',lambda *a,**k:json.dumps(dict(start=dict(job_id='1.test'),staged_release_ready=False)))
    monkeypatch.setattr(R,'stage_runtime',lambda args,update,alias,binding,interpreter:
                        events.append(('stage',binding[0])) or {'status':'STAGED'})
    args=SimpleNamespace(fleet_plan=manifest,execute=True,stage_runtime=True,
                         release_file=release,remote_release_file=Path('/fixed/UPDATE.json'))
    assert R.fleet_rollout(args)['status']=='FLEET_INDEPENDENT_ACTIVE'
    assert events[0]==('stage','1.test')
    assert events.count(('stage','1.test'))==1
    assert set(events[1:])=={('drain','a'),('drain','b')}


def test_rollout_stage_cleans_only_its_private_input(tmp_path):
    import os
    import socket
    from rpe_pbs_rollout_stage import STAGE_AND_CLEAN
    job='123.fixture';node=socket.gethostname()
    nodefile=tmp_path/'nodes';nodefile.write_text(node+'\n')
    env=dict(os.environ,PBS_JOBID=job,PBS_NODEFILE=str(nodefile))
    release=tmp_path/'UPDATE.json';release.write_text('original release')
    stage=tmp_path/('.rollout-stage-'+'a'*32);stage.mkdir()
    (stage/'UPDATE.json').write_text('broken input')
    other=tmp_path/'keep';other.mkdir()
    cmd=[sys.executable,'-B','-c',STAGE_AND_CLEAN,str(stage),str(release),'{}','{}',job,node]
    # Placement fails on invalid payload, but the confirmed local stage
    # process retires its own private input, not the original fixed release.
    with pytest.raises(subprocess.CalledProcessError):
        subprocess.check_output(cmd,env=env,stderr=subprocess.PIPE)
    assert not stage.exists()
    assert release.read_text()=='original release' and other.is_dir()
    cmd[4]=str(other)
    with pytest.raises(subprocess.CalledProcessError):
        subprocess.check_output(cmd,env=env,stderr=subprocess.PIPE)
    assert other.is_dir()


def test_combined_apply_probe_checks_reservation_before_apply(tmp_path):
    import os,socket,sys
    import rpe_pbs_rollout as rollout
    root=tmp_path/'root';root.mkdir()
    target=tmp_path/'inbox';target.mkdir()
    runtime=tmp_path/'runtime';(runtime/'scripts').mkdir(parents=True)
    update=tmp_path/'update.json';put(update,dict(worker_source='b'*40,worker_root=str(runtime)))
    marker=target/'APPLIED.json'
    entry=runtime/'scripts/rpe_pbs_file_assignment.py'
    token='a'*32
    entry.write_text("import pathlib,sys,json\n"
                     "assert sys.argv[1]=='--apply'\n"
                     "pathlib.Path(sys.argv[2],'APPLIED.json').write_text(json.dumps({'token':"+repr(token)+"}))\n")
    args=[str(root),token,str(update),update.read_text(),'123.test',socket.gethostname(),str(target),'--apply',str(entry)]
    nodefile=tmp_path/'nodes';nodefile.write_text(socket.gethostname()+'\n')
    env=dict(os.environ,PBS_JOBID='different.test',PBS_NODEFILE=str(nodefile))
    failed=subprocess.run([sys.executable,'-B','-c',rollout.PROBE,*args],env=env,capture_output=True,text=True)
    assert failed.returncode and not marker.exists()
    env['PBS_JOBID']='123.test'
    data=json.loads(subprocess.check_output([sys.executable,'-B','-c',rollout.PROBE,*args],env=env,text=True))
    assert data['applied']=={'token':token}
    assert data['start'] is None  # attachment is not a scientific start


@pytest.mark.parametrize('screen', [False, True])
def test_stopped_probe_passes_selected_generation_to_staged_keeper(tmp_path, screen):
    import os,socket,sys
    import rpe_pbs_rollout as rollout
    root=tmp_path/'run'
    runtime=tmp_path/'runtime'
    (runtime/'scripts').mkdir(parents=True)
    token='a'*32
    generation=tmp_path/'allocations'/('b'*32)
    packet=generation/'assignments'/token
    packet.mkdir(parents=True)
    entry=runtime/'scripts/rpe_pbs_file_assignment.py'
    entry.write_text(
        "import json\n"
        "def apply(packet,*,generation):\n"
        "    assert generation==packet.parent.parent\n"
        "    print('keeper verified')\n"
        "    (packet/'APPLIED.json').write_text(json.dumps({'token':packet.name}))\n")
    update=tmp_path/'update.json'
    put(update,dict(worker_source='c'*40,worker_root=str(runtime)))
    if screen:
        put(update,dict(assignment.read(update), local_ledger=True, phase1_screening={'actions':['PRICE']}))
    node=socket.gethostname()
    nodefile=tmp_path/'nodes'
    nodefile.write_text(node+'\n')
    env=dict(os.environ,PBS_JOBID='123.test',PBS_NODEFILE=str(nodefile))
    command=[sys.executable,'-B','-c',rollout.PROBE,str(root),token,str(update),
             update.read_text(),'123.test',node,str(packet),'--apply' if screen else '--apply-stopped-inbox',str(entry)]
    result=subprocess.run(command,env=env,text=True,capture_output=True,check=True)
    assert json.loads(result.stdout)['applied']=={'token':token}
    assert 'keeper verified' in result.stderr
    command[-3]=str(tmp_path/'unrelated'/token)
    failed=subprocess.run(command,env=env,text=True,capture_output=True)
    assert failed.returncode and 'requires the selected keeper inbox' in failed.stderr


def test_stopped_h2_resume_retains_fixed_controller_across_transport_updates(tmp_path):
    from trottertracks.rpe_pbs_offline import OfflineSearch

    old_root, fixed = tmp_path/'h2-controller', tmp_path/'fixed-inputs'
    before = dict(profile={'pbs': dict(offline_common_controller=True, worker_root=str(old_root),
                                        worker_source='a'*40)}, reason={}, token='0'*32)
    old_shots = dict(M=[0, 1], h2_mk_expansion=True, adaptive_bounds=False)
    plan = dict(schema='RPE_PBS_OFFLINE_PLAN_V2', settings=dict(interpreter=sys.executable),
                problem=dict(problem=dict(system='H2'), search=dict(scaled_shots=old_shots)),
                round=dict(hchain=dict(plan=dict(sha256='c'*64))))
    successor = assignment.stopped_resume_spec(before, '1'*32, 'node', dict(
        worker_root=str(tmp_path/'new-transport'), worker_source='b'*40), plan=plan)
    retained = assignment.released_worker_spec(before, '1'*32, dict(slot='node', token='r', job_id='42.pbs'),
        dict(worker_root=str(tmp_path/'new-transport'), worker_source='b'*40), plan=plan)
    next_update = assignment.stopped_resume_spec(successor, '2'*32, 'next-node', dict(
        worker_root=str(tmp_path/'next-transport'), worker_source='d'*40), plan=plan)
    expected = dict(worker_root=str(old_root), worker_source='a'*40)
    assert 'offline_fixed_controller' not in before['profile']['pbs']
    assert successor['profile']['pbs']['offline_fixed_controller'] == expected
    assert retained['profile']['pbs']['offline_fixed_controller'] == expected
    assert next_update['profile']['pbs']['offline_fixed_controller'] == expected
    search = object.__new__(OfflineSearch)
    search.plan, search.profile = plan, next_update['profile']
    assert search._controller_command(fixed/'scripts/run_rpe_method_optimizer.py') == [
        sys.executable, '-B', str(old_root/'scripts/run_rpe_pbs_controller.py'),
        str(fixed), 'a'*40, 'run_rpe_method_optimizer.py']
    assert plan['problem']['search']['scaled_shots'] == old_shots
    search.plan = dict(plan, problem=dict(problem=dict(system='H4')))
    with pytest.raises(ValueError, match='Invalid fixed H2 controller'):
        search._controller_command(fixed/'scripts/run_rpe_method_optimizer.py')


def test_h2_runtime_probe_rejects_controller_that_drops_its_fixed_grid(tmp_path, monkeypatch):
    fixed, old, new = (tmp_path/name for name in ('fixed', 'old-controller', 'new-transport'))
    for root, script in ((fixed, 'run_rpe_method_optimizer.py'), (old, 'run_rpe_pbs_controller.py'),
                         (new, 'run_rpe_pbs_worker.py')):
        (root/'scripts').mkdir(parents=True)
        (root/'scripts'/script).touch()
    package = old/'src/trottertracks'
    package.mkdir(parents=True)
    (package/'__init__.py').touch()
    module = package/'rpe_scaled_shots.py'
    module.write_text("def settings(value): return {k: v for k, v in value.items() if k != 'h2_mk_expansion'}\n")
    monkeypatch.setattr(assignment.subprocess, 'check_output', lambda *args, **kwargs: 'a'*40)
    plan = dict(settings=dict(interpreter=sys.executable, code_root=str(fixed), source='a'*40),
                problem=dict(problem=dict(system='H2'),
                             search=dict(scaled_shots=dict(M=[0, 1], h2_mk_expansion=True))),
                round=dict(hchain=dict(plan={'sha256': 'b'*64})))
    spec = dict(python=sys.executable, transport_root=str(new), profile=dict(pbs=dict(
        offline_common_controller=True, worker_root=str(new), worker_source='c'*40,
        offline_fixed_controller=dict(worker_root=str(old), worker_source='a'*40))))
    with pytest.raises(ValueError, match='does not preserve its shot settings'):
        assignment.verify_assignment_runtime(spec, plan)
    module.write_text("def settings(value): return dict(value)\n")
    assignment.verify_assignment_runtime(spec, plan)


def test_h2_fleet_rejects_mixed_fixed_controllers_on_the_same_transport(tmp_path, monkeypatch):
    run, output, _ = prepare(tmp_path, monkeypatch, hosts=HOSTS)
    _, _, packets = assignment.selected_packets(output)
    plan = assignment.read(run/'PBS_PARTITION_PLAN.json')
    plan['problem']['problem']['system'] = 'H2'
    plan['problem']['search'] = {'scaled_shots': {'h2_mk_expansion': True}}
    fleet = {host: spec for host, _, _, spec, _ in packets}
    for spec in fleet.values():
        spec['profile']['pbs']['offline_fixed_controller'] = dict(worker_root='/fixed/h2', worker_source='a'*40)
    assignment.validate_fleet(plan, fleet)
    fleet[HOSTS[1]]['profile']['pbs']['offline_fixed_controller']['worker_source'] = 'b'*40
    with pytest.raises(ValueError, match='one fixed scientific controller'):
        assignment.validate_fleet(plan, fleet)


@pytest.mark.parametrize('hosts', [HOSTS[:1],HOSTS])
@pytest.mark.parametrize('cancelled',[False,True])
@pytest.mark.parametrize('scheduler_end,retained', [(False,False),(True,False),(False,True)])
def test_stopped_resume_same_run_direct_keeper_and_one_ownership_inventory(tmp_path,monkeypatch,hosts,cancelled,scheduler_end,retained):
    run,old,_=prepare(tmp_path,monkeypatch,hosts=hosts)
    original=assignment.read(run/'LAUNCH.json')
    plan=assignment.read(run/'PBS_PARTITION_PLAN.json')
    _,_,packets=assignment.selected_packets(old)
    previous={spec['profile']['host_id']:spec['token'] for _,_,_,spec,_ in packets}
    slots={h:'replacement-'+h for h in hosts};parents={};physical={}
    monkeypatch.setattr(assignment,'on_compute_node',lambda:None)
    monkeypatch.setattr(assignment,'verify_assignment_runtime',lambda *args:None)
    for i,(_,_,_,spec,root) in enumerate(packets):
        h=spec['profile']['host_id'];token=spec['token'];directory=root/'allocations'/token
        put(directory/'SPEC.json',spec)
        old_pool=pilot.reserved_node_pool(root,spec['managed_reservation']['slot'])
        old_token=str(i)*32
        put(old_pool/'CURRENT.json',dict(token=old_token))
        if not scheduler_end and not retained:
            put(old_pool/'allocations'/old_token/'RELEASE.json',dict(epoch=3))
        put(old_pool/'OWNER.json',dict(namespace=root.name,session=token,reservation=old_pool.name,logical_host=h))
        pilot.record_managed_origin(pilot.managed_pool(root,h),old_pool)
        put(directory/'PILOT.json',pilot.managed_binding(root,h,old_pool,old_token))
        put(directory/'SESSION_START.json',dict(job_id=str(i)+'.old',epoch=1))
        physical[old_token]=dict(status='F',job_id=str(i)+'.old',
                                 scheduler=dict(Job_Name='RPE'+old_token[:12],job_state='F'))
        if not scheduler_end:
            put(directory/'SESSION_END.json',dict(reason='WORKER_EXIT',returncode=0,epoch=2))
        put(directory/'CONTROL.json',dict(stop=True,release_when_idle=True))
        put(old_pool/'allocations'/old_token/'sessions'/(token+'.json'),dict(directory=str(directory)))
        if retained:
            slots[h]=old_pool.name
        pool=pilot.reserved_node_pool(root,slots[h])
        generation=pool/'allocations'/(old_token if retained else str(i+5)*32)
        put(pool/'CURRENT.json',dict(token=generation.name))
        put(generation/'SPEC.json',dict(resources=spec['resources'],run_managed=True))
        parents[h]=str(generation/'assignments')
        physical[generation.name]=dict(status='R',job_id=str(i)+'.old' if retained else str(i+5)+'.test',
            scheduler=dict(Job_Name='RPE'+generation.name[:12],Resource_List=spec['resources'],resources_used=dict(walltime='00:01:00')))
    fixed=Path(spec['profile']['pbs']['offline_plan']['path'])
    put(fixed,plan)
    stop=dict(reason='USER_REQUESTED_STOP',requested_epoch=2,invocation_id=original['invocation_id'],sessions=previous)
    put(run/'STOP_REQUESTED.json',stop)
    if len(hosts)>1:
        put(root/'independent-search/STOP_REQUESTED.json',dict(reason='USER_REQUESTED_STOP',sessions=previous))
    update=dict(worker_source='b'*40,worker_root='/new/common')
    out=tmp_path/'stopped-resume'
    args=(old,out,slots,[h+'='+p for h,p in parents.items()],'/new/fixed-gateway')
    marker=assignment.prepare_stopped_resume(*args,release_update=update)
    assert assignment.prepare_stopped_resume(*args,release_update=update)==marker
    assert marker['phase']=='STOPPED_RESUME_PREPARED'
    assert assignment.read(run/'invocations'/original['invocation_id']/'STOP_REQUESTED.json')==stop
    assert not (run/'STOP_REQUESTED.json').exists()
    assert assignment.read(run/'PBS_PARTITION_PLAN.json')==plan
    with pytest.raises(ValueError):assignment.selected_packets(old)
    checked=[];real=assignment.ended_inventory
    def inventory(*args,**kwargs):
        assert kwargs=={'ownership_only':True}
        checked.append(args)
        return real(*args,**kwargs)
    monkeypatch.setattr(assignment,'ended_inventory',inventory)
    monkeypatch.setattr(pilot,'physical',lambda pool,token,**kw:physical[token])
    monkeypatch.setattr(pilot.gateway,'submit_async',lambda *a:pytest.fail('unexpected qsub'))
    _,_,new=assignment.selected_packets(out)
    if cancelled:
        # No fixed runtime validation or old queue reconciliation is needed
        # to honour the newer STOP of an unregistered attachment.
        monkeypatch.setattr(assignment,'verify_assignment_runtime',lambda *args:pytest.fail('runtime probe on cancelled resume'))
        selected={r[3]['profile']['host_id']:r[3]['token'] for r in new}
        if len(hosts)>1:
            put(root/'independent-search/STOP_REQUESTED.json',dict(reason='USER_REQUESTED_STOP',sessions=selected))
        else:
            put(root/'allocations'/next(iter(selected.values()))/'CONTROL.json',dict(stop=True))
    for _,packet,delivery,spec,root in new:
        h=spec['profile']['host_id'];generation=Path(parents[h]).parent
        assert spec['profile']['pbs']['worker_source']==update['worker_source']
        assert spec['token']!=previous[h]
        assert assignment.read(packet/'OFFLINE_PLAN.json')==plan
        with pytest.raises(ValueError,match='RUN STOP'):
            assignment.verify_interrupted_attachment(root,spec,plan,assignment.read(packet/'ASSIGNMENT.json')['interrupted_resume'])
        with pytest.raises(ValueError,match='keeper inbox'):
            assignment.apply(packet)
        inbox=Path(delivery['destination'])
        inbox.parent.mkdir(parents=True,exist_ok=True)
        import shutil
        shutil.copytree(packet,inbox)
        old_pool=pilot.current_managed_pool(root,h)
        if cancelled:
            assignment.process_inbox(generation)
            applied=assignment.read(inbox/'APPLIED.json')
            assert applied['stopped_before_registration'] is True
            assert assignment.read(root/'allocations'/spec['token']/'SESSION_END.json')['reason']=='DETACHED_BEFORE_START'
            assert not (root/'allocations'/spec['token']/'SESSION_START.json').exists()
            assert pilot.current_managed_pool(root,h)==old_pool and not checked
            continue
        old_token=assignment.read(root/'allocations'/previous[h]/'PILOT.json')['token']
        old_row=physical[old_token]
        if retained:
            monkeypatch.setenv('PBS_JOBID',old_row['job_id'])
            if len(hosts)==1:
                # The already-published packet can be applied from a fixed
                # administrative checkout without changing its worker root.
                monkeypatch.setattr(sys,'argv',['assignment','--apply-stopped-inbox',str(inbox)])
                assignment.main()
            else:
                assignment.process_inbox(generation)
            assert not (generation/'RELEASE.json').exists()
        else:
            if scheduler_end:
                # Have the ownership check obtain the positive terminal record.
                # A later live response with the original identity still blocks
                # changing keepers until the scheduler result has settled.
                original=pilot.physical
                end_record=root/'allocations'/previous[h]/'ALLOCATION_END.json'
                def old_scheduler(pool, token, **kwargs):
                    if token==old_token:
                        return dict(old_row,status='R') if end_record.exists() else old_row
                    return original(pool,token,**kwargs)
                monkeypatch.setattr(pilot,'physical',old_scheduler)
            else:
                physical[old_token]=dict(old_row,status='R')
            retries={}
            assignment.process_inbox(generation,retries)
            assert inbox in retries and not (inbox/'HOLD.json').exists()
            assert pilot.current_managed_pool(root,h)==old_pool
            if scheduler_end:
                monkeypatch.setattr(pilot,'physical',original)
                old_session=root/'allocations'/previous[h]
                assert not (old_session/'SESSION_END.json').exists()
                assert assignment.read(old_session/'ALLOCATION_END.json')['job_state']=='F'
            physical[old_token]=old_row
            retries[inbox]=(0,retries[inbox][1])  # elapsed synthetic backoff
            assignment.process_inbox(generation,retries)
        assert (inbox/'APPLIED.json').is_file(), assignment.read(inbox/'HOLD.json') if (inbox/'HOLD.json').exists() else None
        assert pilot.claim(generation.parents[1],generation,physical[generation.name]['job_id'])==root/'allocations'/spec['token']
        assert assignment.read(root/'allocations'/previous[h]/'CONTROL.json')['stop']
    if cancelled:
        assert (root/'independent-search/STOP_REQUESTED.json').exists()==(len(hosts)>1)
        return
    assert len(checked)==(1 if retained else 2)
    assert not (root/'independent-search/STOP_REQUESTED.json').exists()
    recovery=root/'recovery'/hashlib.sha256(assignment.encode(previous)).hexdigest()
    if len(hosts)==1:
        # The keeper may start the selected session before the rollout probe
        # applies the same packet: that session is not another RUN owner.
        start=root/'allocations'/spec['token']/'SESSION_START.json'
        if not start.exists():
            put(start,dict(job_id=physical[generation.name]['job_id']))
        saved=(recovery/'SESSIONS.json').read_bytes()
        (recovery/'SESSIONS.json').unlink()
        resume=assignment.read(packet/'ASSIGNMENT.json')['interrupted_resume']
        other=root/'allocations'/('f'*32)/'SESSION_START.json'
        put(other,dict(job_id='999.other'))
        with pytest.raises(ValueError,match='Another RUN session has no end evidence'):
            assignment.verify_stopped_attachment(root,spec,plan,resume,generation)
        assert not (recovery/'SESSIONS.json').exists()
        put(other.with_name('SESSION_END.json'),dict(reason='WORKER_EXIT',returncode=0))
        assignment.verify_stopped_attachment(root,spec,plan,resume,generation)
        assert (recovery/'SESSIONS.json').read_bytes()==saved
    if len(hosts)>1:
        assert assignment.read(recovery/'STOP_REQUESTED.json')['sessions']==previous
    else:
        assert not (recovery/'STOP_REQUESTED.json').exists()
        put(root/'independent-search/STOP_REQUESTED.json',dict(reason='USER_REQUESTED_STOP'))
        with pytest.raises(ValueError,match='changed RUN STOP'):
            assignment.verify_stopped_attachment(root,spec,plan,assignment.read(packet/'ASSIGNMENT.json')['interrupted_resume'],generation)
        assert (root/'independent-search/STOP_REQUESTED.json').exists()
    # A subsequent STOP is not removed by replay of a delivered packet.
    put(root/'independent-search/STOP_REQUESTED.json',dict(reason='USER_REQUESTED_STOP',sessions={r[3]['profile']['host_id']:r[3]['token'] for r in new}))
    with pytest.raises(assignment.StoppedResumeCancelled,match='new RUN STOP'):
        assignment.verify_stopped_attachment(root,spec,plan,assignment.read(packet/'ASSIGNMENT.json')['interrupted_resume'],generation)



@pytest.mark.parametrize('retained,fault',[
    (retained,fault) for retained in (False,True) for fault in (
        'controller','OWNER.lock','FAST_DRIVER.lock','worker/WORKER.lock','owner',
        'plan_bytes','saved_controller','saved_owner','job_changed','session_not_clean')
] + [(True,fault) for fault in (
    'keeper_owner','release_requested','wrong_job_context','missing_locator','generation_changed')
])
def test_stopped_resume_fences_selected_reservation(tmp_path,monkeypatch,retained,fault):
    from contextlib import ExitStack
    import fcntl
    from trottertracks.rpe_q3_store import JobStore
    import rpe_pbs_release_interruption
    run,old,_=prepare(tmp_path,monkeypatch,hosts=HOSTS[:1])
    plan=assignment.read(run/'PBS_PARTITION_PLAN.json')
    launch=assignment.read(run/'LAUNCH.json')
    _,_,[(_,_,_,spec,root)]=assignment.selected_packets(old)
    host=spec['profile']['host_id']
    prior=spec['token']
    directory=root/'allocations'/prior
    pool=pilot.reserved_node_pool(root,spec['managed_reservation']['slot'])
    gen=pool/'allocations'/('a'*32)
    put(gen/'SPEC.json',dict(resources=spec['resources'],run_managed=True))
    put(pool/'CURRENT.json',dict(token=gen.name))
    owner=dict(namespace=root.name,session=prior,reservation=pool.name,logical_host=host)
    put(pool/'OWNER.json',owner)
    pilot.record_managed_origin(pilot.managed_pool(root,host),pool)
    put(directory/'SPEC.json',spec)
    put(directory/'PILOT.json',pilot.managed_binding(root,host,pool,gen.name))
    put(directory/'SESSION_START.json',dict(job_id='old.pbs',epoch=1))
    put(directory/'SESSION_END.json',dict(reason='WORKER_EXIT',returncode=0,epoch=2))
    put(directory/'CONTROL.json',dict(stop=True,release_when_idle=True))
    put(gen/'sessions'/(prior+'.json'),dict(directory=str(directory)))
    old_row=dict(status='R' if retained else 'F',job_id='old.pbs',
        scheduler=dict(Job_Name='RPE'+gen.name[:12],Resource_List=spec['resources'],
            resources_used=dict(walltime='00:01:00')))
    rows={gen.name:old_row}
    if not retained:
        put(gen/'RELEASE.json',dict(epoch=3))
        selected_pool=pilot.reserved_node_pool(root,'replacement')
        selected_gen=selected_pool/'allocations'/('b'*32)
        put(selected_gen/'SPEC.json',dict(resources=spec['resources'],run_managed=True))
        put(selected_pool/'CURRENT.json',dict(token=selected_gen.name))
        rows[selected_gen.name]=dict(old_row,status='R',job_id='new.pbs',
            scheduler=dict(old_row['scheduler'],Job_Name='RPE'+selected_gen.name[:12]))
    else:
        selected_pool,selected_gen=pool,gen
    monkeypatch.setenv('PBS_JOBID',rows[selected_gen.name]['job_id'])
    monkeypatch.setattr(assignment,'on_compute_node',lambda:None)
    monkeypatch.setattr(rpe_pbs_release_interruption,'on_compute_node',lambda:None)
    monkeypatch.setattr(assignment,'verify_assignment_runtime',lambda *args:None)
    monkeypatch.setattr(pilot,'physical',lambda pool,token,**kw:rows[token])
    monkeypatch.setattr(pilot.gateway,'submit_async',lambda *a:pytest.fail('unexpected qsub'))
    put(Path(spec['profile']['pbs']['offline_plan']['path']),plan)
    put(run/'STOP_REQUESTED.json',dict(reason='USER_REQUESTED_STOP',requested_epoch=2,
        invocation_id=launch['invocation_id'],sessions={host:prior}))
    out=tmp_path/'successor'
    assignment.prepare_stopped_resume(old,out,{host:selected_pool.name},
        [host+'='+str(selected_gen/'assignments')],'/fixed/entry',
        release_update=dict(worker_source='b'*40,worker_root='/new/common'))
    _,_,[(_,packet,delivery,new,_)]=assignment.selected_packets(out)
    inbox=Path(delivery['destination'])
    import shutil
    shutil.copytree(packet,inbox)
    part=root/'independent-search'/'parts'/plan['packages'][0]['id']
    part.mkdir(parents=True)
    (part/'OWNER.lock').touch()
    store=JobStore(part/'distributed/QUEUE.sqlite3')
    if fault.startswith('saved_'):
        resume=assignment.read(packet/'ASSIGNMENT.json')['interrupted_resume']
        assignment.verify_stopped_attachment(root,new,plan,resume,selected_gen)
        fault=fault.removeprefix('saved_')
    with ExitStack() as stack:
        if fault=='controller':
            process = stack.enter_context(subprocess.Popen(
                [sys.executable,'-c','import sys; sys.stdin.read()',str(part)],stdin=subprocess.PIPE))
            stack.callback(process.stdin.close)
            put(part/'distributed/ENDPOINT.json',dict(pid=process.pid))
        elif fault.endswith('.lock'):
            path=part/fault
            path.parent.mkdir(parents=True,exist_ok=True)
            lock=stack.enter_context(path.open('a+b'))
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        elif fault=='owner':
            assert store.reserve('PR_DF','job',dict(request_id='job',method='PR_DF',route={'kind':'artificial'}),10,True)
            assert store.claim('local',1)
        elif fault=='plan_bytes':
            path=inbox/'OFFLINE_PLAN.json'
            path.write_bytes(path.read_bytes()+b'\n')
        elif fault=='job_changed':
            rows[gen.name]=dict(old_row,job_id='different.pbs')
        elif fault=='session_not_clean':
            put(directory/'SESSION_END.json',dict(reason='WORKER_ERROR',returncode=1,epoch=2))
        elif fault=='keeper_owner':
            owner=dict(owner,session='f'*32)
            put(pool/'OWNER.json',owner)
        elif fault=='release_requested':
            put(gen/'RELEASE.json',dict(epoch=3))
        elif fault=='wrong_job_context':
            monkeypatch.setenv('PBS_JOBID','different.pbs')
        elif fault=='missing_locator':
            (gen/'sessions'/(prior+'.json')).unlink()
        elif fault=='generation_changed':
            put(pool/'CURRENT.json',dict(token='b'*32))
        reason = {
            'controller':'controller still exists',
            'OWNER.lock':'temporarily unavailable',
            'FAST_DRIVER.lock':'lock still held',
            'worker/WORKER.lock':'lock still held',
            'owner':'unresolved attempt ownership',
            'plan_bytes':'OFFLINE_PLAN bytes differ',
            'job_changed':'same running PBS job' if retained else 'no scheduler end evidence',
            'session_not_clean':'requires user-stopped sessions',
            'keeper_owner':'not a retained stopped session',
            'release_requested':'not a retained stopped session',
            'wrong_job_context':'not a retained stopped session',
            'missing_locator':'not a retained stopped session',
            'generation_changed':'different physical reservation',
        }[fault]
        with pytest.raises((OSError,ValueError),match=reason):
            assignment.apply(inbox,generation=selected_gen)
        assert not (inbox/'APPLIED.json').exists()
        assert not (root/'allocations'/new['token']/'PILOT.json').exists()
        assert assignment.read(pool/'OWNER.json')==owner
        assert not (selected_gen/'sessions'/(new['token']+'.json')).exists()

def test_stopped_resume_does_not_override_scientific_stop(tmp_path,monkeypatch):
    run,old,_=prepare(tmp_path,monkeypatch,hosts=HOSTS[:1])
    _,_,rows=assignment.selected_packets(old)
    spec,root=rows[0][3:];host=spec['profile']['host_id'];slot='replacement'
    parent=pilot.reserved_node_pool(root,slot)/'allocations'/('f'*32)/'assignments'
    put(run/'STOP_REQUESTED.json',dict(reason='SCIENTIFIC_STOP'))
    with pytest.raises(ValueError,match='scientific'):
        assignment.prepare_stopped_resume(old,tmp_path/'new',{host:slot},[host+'='+str(parent)],'/fixed/entry',
            release_update=dict(worker_root='/new',worker_source='a'*40))
    assert assignment.read(run/'STOP_REQUESTED.json')['reason']=='SCIENTIFIC_STOP'


def test_shared_user_stop_preserves_existing_scientific_marker(tmp_path,monkeypatch):
    path=tmp_path/'independent-search/STOP_REQUESTED.json'
    put(path,dict(reason='SCIENTIFIC_STOP'))
    run=subprocess.run
    def local_shell(cmd,**kwargs):
        assert cmd[0]=='ssh'
        return run(['sh','-c',cmd[-1]],check=True)
    monkeypatch.setattr(assignment.subprocess,'run',local_shell)
    new=dict(reason='USER_REQUESTED_STOP',sessions={'pbs':'b'*32})
    assignment.remote_control('fixture',path,assignment.encode(new).decode())
    assert assignment.read(path)=={'reason':'SCIENTIFIC_STOP'}
    put(path,dict(reason='USER_REQUESTED_STOP',sessions={'pbs':'a'*32}))
    assignment.remote_control('fixture',path,assignment.encode(new).decode())
    assert assignment.read(path)==new


def test_gateway_stop_does_not_reacquire_state_registry_lock(tmp_path,monkeypatch):
    from trottertracks.rpe_local0_search import Gateway,locked
    run,output,_=prepare(tmp_path,monkeypatch,hosts=HOSTS[:1])
    launch=assignment.read(run/'LAUNCH.json')
    calls=[]
    monkeypatch.setattr(assignment,'remote_control',lambda *args:calls.append(args))
    config=assignment.read(run/'CONTROLLER_CONFIG.json')
    with locked(Path(config['state_directory'])):  # normal Gateway.handle lock
        assert Gateway(config).stop(run)=='STOP_REQUESTED_DRAINING'
    stop=assignment.read(run/'STOP_REQUESTED.json')
    assert stop['invocation_id']==launch['invocation_id'] and stop['sessions']=={HOSTS[0]:launch['token']}
    assert len(calls)==1
    put(run/'STOP_REQUESTED.json',dict(reason='SCIENTIFIC_STOP'))
    with locked(Path(config['state_directory'])):
        Gateway(config).stop(run)
    assert assignment.read(run/'STOP_REQUESTED.json')=={'reason':'SCIENTIFIC_STOP'}


def test_stopped_resume_crash_then_new_local_stop_is_not_retired(tmp_path,monkeypatch):
    run,old,_=prepare(tmp_path,monkeypatch,hosts=HOSTS[:1])
    original=assignment.read(run/'LAUNCH.json')
    _,_,rows=assignment.selected_packets(old);spec,root=rows[0][3:]
    host=spec['profile']['host_id'];slot='replacement'
    inbox=pilot.reserved_node_pool(root,slot)/'allocations'/('a'*32)/'assignments'
    stop=dict(reason='USER_REQUESTED_STOP',requested_epoch=1)
    put(run/'STOP_REQUESTED.json',stop)
    out=tmp_path/'prepared'
    args=(old,out,{host:slot},[host+'='+str(inbox)],'/new/fixed-gateway')
    update=dict(worker_source='b'*40,worker_root='/new/common')
    marker=assignment.prepare_stopped_resume(*args,release_update=update)
    # Simulate interruption between writing the new LAUNCH and retiring
    # the old local marker. A malformed successor must retain that STOP.
    put(run/'STOP_REQUESTED.json',stop)
    packet_path = out/'ASSIGNMENT.json'
    original_packet = assignment.read(packet_path)
    broken = deepcopy(original_packet)
    broken['spec']['token'] = 'e'*32
    put(packet_path, broken)
    with pytest.raises(ValueError, match='Packet does not match the selected RUN'):
        assignment.prepare_stopped_resume(*args,release_update=update)
    assert assignment.read(run/'STOP_REQUESTED.json') == stop
    put(packet_path, original_packet)
    monkeypatch.setattr(assignment,'remote_control',lambda *args:None)
    assignment.request_stop(out)
    active=assignment.read(run/'STOP_REQUESTED.json')
    assert active['invocation_id']==marker['invocation_id']
    assert active['sessions']=={host:marker['token']}
    with pytest.raises(ValueError,match='new RUN STOP'):
        assignment.prepare_stopped_resume(*args,release_update=update)
    assert assignment.read(run/'invocations'/original['invocation_id']/'STOP_REQUESTED.json')==stop


def test_release_runtime_probe_overlaps_inventory_and_both_must_pass(monkeypatch):
    import threading
    entered=threading.Event()
    checked=threading.Event()
    def runtime(*args):
        entered.set()
        assert checked.wait(2)
    def inventory(*args, before_publish):
        assert entered.wait(2)
        checked.set()
        before_publish()
    monkeypatch.setattr(assignment,'verify_assignment_runtime',runtime)
    monkeypatch.setattr(assignment,'verify_interrupted_attachment',inventory)
    assignment.verify_release_attachment(None,None,None,None,None)
    def bad_runtime(*args):
        raise ValueError('runtime refused')
    monkeypatch.setattr(assignment,'verify_assignment_runtime',bad_runtime)
    monkeypatch.setattr(assignment,'verify_interrupted_attachment',lambda *a,before_publish:before_publish())
    with pytest.raises(ValueError,match='runtime refused'):
        assignment.verify_release_attachment(None,None,None,None,None)


@pytest.mark.parametrize('quota', [
    None, {'limit_bytes':100},
    {'limit_bytes':100,'reclaim_start_bytes':40,'reclaim_target_bytes':40},
    {'limit_bytes':100,'reclaim_start_bytes':100,'reclaim_target_bytes':35},
    {'limit_bytes':100,'reclaim_start_bytes':40,'reclaim_target_bytes':False},
    {'limit_bytes':100,'reclaim_start_bytes':40,'reclaim_target_bytes':35,'roots':['/changed']},
])
def test_release_cannot_change_storage_roots_or_use_invalid_watermarks(quota):
    with pytest.raises(ValueError,match='Storage update requires'):
        assignment.validate_release_update(dict(worker_source='b'*40,worker_root='/fixed',storage_limit=quota))


@pytest.mark.parametrize('end,accepted', [
    (dict(reason='WORKER_EXIT', returncode=0), True),
    (dict(reason='WORKER_ERROR', returncode=1), True),
    (dict(reason='WORKER_ERROR', returncode=0), False),
    (dict(reason='WORKER_EXIT', returncode=1), False),
    (dict(reason='WORKER_ERROR', returncode=True), False),
    (dict(reason='WORKER_ERROR'), False),
    (dict(reason='ALLOCATION_END', returncode=1), False),
])
def test_release_drain_end_accepts_exact_normal_or_technical_worker_exit(end, accepted):
    assert assignment.release_drain_end(end) is accepted


def test_release_drain_after_one_technical_worker_error_waits_for_the_other_and_inventories(tmp_path, monkeypatch):
    sessions = {'pbs-a':'a'*32, 'pbs-b':'b'*32}
    root = tmp_path/'run'
    plan = root/'offline-plans'/'plan.json'
    update = dict(worker_source='c'*40, worker_root=str(tmp_path/'new'))
    put(root/'allocations'/sessions['pbs-b']/'SESSION_END.json', dict(reason='WORKER_ERROR', returncode=1))
    calls = []
    def drain(*args):
        calls.append('drain')
        put(root/'allocations'/sessions['pbs-a']/'CONTROL.json', dict(stop=True, transport_release_update=update))
    def inventory(*args):
        calls.append('inventory')
        return dict(status='PASS')
    def sleep(seconds):
        calls.append('sleep')
        put(root/'allocations'/sessions['pbs-a']/'SESSION_END.json', dict(reason='WORKER_EXIT', returncode=0))
    monkeypatch.setattr(assignment, 'request_release_drain', drain)
    monkeypatch.setattr(assignment, 'ended_inventory', inventory)
    monkeypatch.setattr(assignment.time, 'sleep', sleep)
    assert assignment.drain_and_inventory(plan, sessions, update, wait_seconds=60) == dict(status='PASS')
    assert calls == ['drain', 'sleep', 'inventory']
    for end in (dict(reason='WORKER_ERROR', returncode=0), dict(reason='SIGNALLED', returncode=1)):
        put(root/'allocations'/sessions['pbs-b']/'SESSION_END.json', end)
        with pytest.raises(ValueError, match='abnormal session end'):
            assignment.drain_and_inventory(plan, sessions, update, wait_seconds=60)


@pytest.mark.parametrize('outcome', ['ACCEPTED', 'HELD'])
def test_release_drain_accepts_finished_preparations_left_owned_after_normal_end(tmp_path, monkeypatch, outcome):
    """H4/H6 2026-12-12: the keeper ended before transferring finished preparations."""
    import rpe_pbs_release_interruption as interruption
    import rpe_pbs_settle_preparations as settlement
    sessions = {'pbs-a': 'a'*32}
    root = tmp_path/'run'
    plan = root/'offline-plans'/'plan.json'
    put(plan, dict(packages=[dict(id='1'*20)]))
    update = dict(worker_source='c'*40, worker_root=str(tmp_path/'new'), handoff_completed_preparations=True)
    calls = []
    def drain(*args):
        calls.append('drain')
        put(root/'allocations'/sessions['pbs-a']/'CONTROL.json', dict(stop=True, transport_release_update=update))
    def sleep(seconds):
        put(root/'allocations'/sessions['pbs-a']/'SESSION_END.json', dict(reason='WORKER_EXIT', returncode=0))
    def inventory(*args, **kwargs):
        calls.append('inventory')
        return dict(status='PASS' if 'settle' in calls and outcome == 'ACCEPTED' else 'HOLD')
    def reconcile(*args):
        calls.append('reconcile')
        return []
    def settle(selected_root, selected_plan, selected_sessions, held):
        assert (selected_root, selected_sessions, held['status']) == (root, sessions, 'HOLD')
        assert selected_plan == dict(packages=[dict(id='1'*20)])
        calls.append('settle')
        return [dict(job='prep-x', attempt='y', status=outcome, package='1'*20)]
    monkeypatch.setattr(assignment, 'request_release_drain', drain)
    monkeypatch.setattr(assignment, 'ended_inventory', inventory)
    monkeypatch.setattr(assignment.time, 'sleep', sleep)
    monkeypatch.setattr(interruption, 'reconcile_interruptions', reconcile)
    monkeypatch.setattr(settlement, 'settle_finished_after_release', settle)
    result = assignment.drain_and_inventory(plan, sessions, update, wait_seconds=60)
    assert result['status'] == ('PASS' if outcome == 'ACCEPTED' else 'HOLD')
    assert result['ended_preparation_settlement'][0]['status'] == outcome
    expected = ['drain', 'inventory', 'reconcile', 'settle'] + (['inventory'] if outcome == 'ACCEPTED' else [])
    assert calls == expected
    calls.clear()
    put(root/'allocations'/sessions['pbs-a']/'CONTROL.json',
        dict(stop=True, transport_release_update=dict(update, handoff_completed_preparations=False)))
    monkeypatch.setattr(assignment, 'request_release_drain', lambda *a: calls.append('drain'))
    with pytest.raises(ValueError, match='control changed'):
        assignment.drain_and_inventory(plan, sessions, update, wait_seconds=60)


def test_release_inventory_accepts_a_technical_worker_error_and_only_its_open_attempts():
    import hashlib
    root = Path('/fixture/run')
    plan = dict(packages=[dict(id='p')])
    previous = {'pbs-a':'a'*32, 'pbs-b':'b'*32}
    def inventory(status='PASS', unresolved=False, b_end=dict(reason='WORKER_ERROR', returncode=1), proof=None):
        rows = {'pbs-a': dict(session='a'*32, session_end=dict(reason='WORKER_EXIT', returncode=0)),
                'pbs-b': dict(session='b'*32, session_end=b_end, allocation_end=proof)}
        return dict(namespace=root.name, plan_sha256=hashlib.sha256(assignment.encode(plan)).hexdigest(),
                    sessions=rows, packages={'p': dict(unresolved=unresolved)}, status=status)
    assignment.check_interrupted_inventory(inventory(), plan, root, previous, release_update=True)
    open_row = [dict(job_id='j', attempt_id='a', method='PR_DF', state='RUNNING')]
    def held(owners, **kwargs):
        value = inventory('HOLD', unresolved=open_row, **kwargs)
        if owners is not None:
            value['packages']['p']['unresolved_owner_sessions'] = owners
        return value
    # Completed but uncollected attempts of the crashed session wait for its
    # same-reservation successor, as in interrupted resume.
    assignment.check_interrupted_inventory(held(['b'*32]), plan, root, previous, release_update=True)
    for owners in (None, ['a'*32], [None], [], ['b'*32, 'b'*32]):
        with pytest.raises(ValueError, match='settled ownership'):
            assignment.check_interrupted_inventory(held(owners), plan, root, previous, release_update=True)
    with pytest.raises(ValueError, match='settled ownership'):
        assignment.check_interrupted_inventory(held(['b'*32], b_end=dict(reason='WORKER_EXIT', returncode=0)),
                                               plan, root, previous, release_update=True)
    with pytest.raises(ValueError, match='worker exit differs'):
        assignment.check_interrupted_inventory(inventory(b_end=dict(reason='WORKER_ERROR', returncode=0)),
                                               plan, root, previous, release_update=True)
    with pytest.raises(ValueError, match='ended physical reservation'):
        assignment.check_interrupted_inventory(inventory(b_end={}, proof=dict(job_state='F')),
                                               plan, root, previous, release_update=True)


def test_release_update_may_retire_a_lost_host_and_run_packages_concurrently():
    base = dict(worker_source='c'*40, worker_root='/fixed/new')
    assignment.validate_release_update(dict(base, concurrent_packages=2, retired_hosts=['pbs-b']))
    for bad in (dict(concurrent_packages=0), dict(concurrent_packages=True), dict(retired_hosts=[]),
                dict(retired_hosts=['pbs-b','pbs-a']), dict(retired_hosts='pbs-b'),
                dict(keep_running_attempts=True, retired_hosts=['pbs-b'])):
        with pytest.raises(ValueError):
            assignment.validate_release_update(dict(base, **bad))
    plan = dict(round=dict(executor=dict(distributed=dict(pbs=dict(workers=[dict(host_id='pbs-a'), dict(host_id='pbs-b')])))))
    assert assignment.retired_hosts(dict(base, retired_hosts=['pbs-b']), plan) == {'pbs-b'}
    with pytest.raises(ValueError, match='proper subset'):
        assignment.retired_hosts(dict(base, retired_hosts=['pbs-a', 'pbs-b']), plan)
    assert assignment.check_session_hosts(plan, {'pbs-a': 'a'*32}, {'pbs-b'})
    assert not assignment.check_session_hosts(plan, {'pbs-a': 'a'*32}, ())
    assert not assignment.check_session_hosts(plan, {'pbs-b': 'b'*32}, {'pbs-b'})
    before = dict(token='a'*32, reason={}, profile=dict(pbs=dict(offline_common_controller=True)))
    spec = assignment.updated_worker_spec(before, 'd'*32, dict(base, concurrent_packages=2))
    assert spec['profile']['pbs']['offline_concurrent_packages'] == 2


def test_retired_host_requires_exact_end_and_its_crashed_attempts_wait_for_a_remaining_host(tmp_path):
    import hashlib
    root = tmp_path/'run'
    plan = dict(packages=[dict(id='p')],
                round=dict(executor=dict(distributed=dict(pbs=dict(workers=[dict(host_id='pbs-a'), dict(host_id='pbs-b')])))))
    previous = {'pbs-a': 'a'*32, 'pbs-b': 'b'*32}
    crashed = 'e'*32  # the retired host's earlier session, lost with its node
    put(root/'allocations'/crashed/'SESSION_END.json', dict(reason='WORKER_ERROR', returncode=1))
    put(root/'allocations'/crashed/'SESSION_START.json', dict(job_id='9.pbs'))
    put(root/'allocations'/crashed/'SPEC.json', dict(token=crashed, profile=dict(host_id='pbs-b')))
    detached = dict(session='b'*32, session_start=None, session_end=dict(reason='DETACHED_BEFORE_START'),
                    pilot=None, detached_before_start=True)
    def inventory(b_row, owners=None):
        rows = {'pbs-a': dict(session='a'*32, session_end=dict(reason='WORKER_EXIT', returncode=0),
                              pilot=dict(managed_host='pbs-a', token='f'*32), session_start=dict(job_id='1.pbs'),
                              control=dict(stop=True)),
                'pbs-b': b_row}
        package = dict(unresolved=[dict(job_id='j', attempt_id='x', method='PR_DF', state='RUNNING')] if owners else [])
        if owners:
            package['unresolved_owner_sessions'] = owners
        return dict(namespace=root.name, plan_sha256=hashlib.sha256(assignment.encode(plan)).hexdigest(),
                    sessions=rows, packages={'p': package}, status='HOLD' if owners else 'PASS')
    check = assignment.check_interrupted_inventory
    check(inventory(detached, [crashed]), plan, root, previous, release_update=True, retired={'pbs-b'})
    # Without retirement the never-attached session is not an ended worker.
    with pytest.raises(ValueError, match='Missing ended worker'):
        check(inventory(detached), plan, root, previous, release_update=True)
    with pytest.raises(ValueError, match='Only a release update'):
        check(inventory(detached), plan, root, previous, retired={'pbs-b'})
    # Open attempts of a normally ended, unknown or remaining-host session still block.
    other = 'd'*32  # an older crashed session of the remaining host
    put(root/'allocations'/other/'SESSION_END.json', dict(reason='WORKER_ERROR', returncode=1))
    put(root/'allocations'/other/'SESSION_START.json', dict(job_id='8.pbs'))
    put(root/'allocations'/other/'SPEC.json', dict(token=other, profile=dict(host_id='pbs-a')))
    for owners in (['a'*32], [None], ['d'*32]):
        with pytest.raises(ValueError, match='settled ownership'):
            check(inventory(detached, owners), plan, root, previous, release_update=True, retired={'pbs-b'})
    started = dict(session='b'*32, session_start=dict(job_id='2.pbs'), session_end=None, pilot=None)
    with pytest.raises(ValueError, match='no exact session end'):
        check(inventory(started), plan, root, previous, release_update=True, retired={'pbs-b'})
    # Off the compute site the session files cannot be read. The prior
    # packets name the retired host's replaced session (2026-12-10 H8).
    remote = tmp_path/'unreadable'/root.name
    with pytest.raises(ValueError, match='settled ownership'):
        check(inventory(detached, [crashed]), plan, remote, previous, release_update=True, retired={'pbs-b'})
    check(inventory(detached, [crashed]), plan, remote, previous, release_update=True, retired={'pbs-b'},
          predecessors={crashed})
    for owners, named in ((['b'*32], {'b'*32}), ([crashed], set())):
        with pytest.raises(ValueError, match='settled ownership'):
            check(inventory(detached, owners), plan, remote, previous, release_update=True, retired={'pbs-b'},
                  predecessors=named)
    with pytest.raises(ValueError):  # retirement is still required
        check(inventory(detached, [crashed]), plan, remote, previous, release_update=True, predecessors={crashed})


def test_crashed_sessions_of_retired_hosts_come_from_earlier_inventories_of_the_run(tmp_path):
    # 2026-12-10 H8: 041's crashed session was replaced by a never-attached
    # one; the next release's prior packets name only the latter.
    rows = {'a': dict(session='a'*32, session_end=dict(reason='WORKER_ERROR', returncode=1)),
            'b': dict(session='b'*32, session_end=dict(reason='WORKER_ERROR', returncode=1)),
            'c': dict(session='c'*32, session_end=dict(reason='WORKER_EXIT', returncode=0))}
    later = {'b': dict(session='d'*32, session_end=dict(reason='DETACHED_BEFORE_START', returncode=None)),
             'c': dict(session='e'*32, session_end=dict(reason='WORKER_ERROR', returncode=0))}
    for name, sessions in (('one', rows), ('two', later)):
        (tmp_path/'invocations'/name).mkdir(parents=True)
        (tmp_path/'invocations'/name/'INTERRUPTED_INVENTORY.json').write_text(json.dumps(dict(sessions=sessions)))
    assert assignment.crashed_retired_sessions(tmp_path, {'b', 'c'}) == {'b'*32}
    assert assignment.crashed_retired_sessions(tmp_path, set()) == set()


def test_retiring_a_never_attached_session_fences_a_late_keeper(tmp_path):
    root = tmp_path/'run'
    update = dict(worker_source='c'*40, worker_root='/fixed/new', retired_hosts=['pbs-b'])
    directory = root/'allocations'/('b'*32)
    assignment.retire_session(root, 'pbs-b', directory, update)
    assert assignment.read(directory/'SESSION_END.json')['reason'] == 'DETACHED_BEFORE_START'
    control = assignment.read(directory/'CONTROL.json')
    assert control['stop'] is True and control['transport_release_update'] == update
    assignment.retire_session(root, 'pbs-b', directory, update)  # an ended session stays as it is
    running = root/'allocations'/('d'*32)
    put(running/'SESSION_START.json', dict(job_id='1.pbs'))
    with pytest.raises(ValueError, match='never-attached'):
        assignment.retire_session(root, 'pbs-b', running, update)


def prepare_retired_host(tmp_path, monkeypatch, *, detached=False):
    run, old, _ = prepare(tmp_path, monkeypatch, hosts=HOSTS)
    plan = assignment.read(run/'PBS_PARTITION_PLAN.json')
    _, multi, packets = assignment.selected_packets(old)
    monkeypatch.setattr(assignment, 'on_compute_node', lambda: None)
    monkeypatch.setattr(assignment, 'verify_assignment_runtime', lambda *args: None)
    previous, controls, physical = {}, {}, {}
    for i, (_, _, _, spec, root) in enumerate(packets):
        host, token = spec['profile']['host_id'], spec['token']
        previous[host] = token
        if detached and host == HOSTS[1]:
            token = 'e'*32  # The original worker. Its selected successor never started.
            spec = dict(spec, token=token)
        directory = root/'allocations'/token
        start = {'job_id':str(i)+'.test','epoch':1}
        pilot_token = str(i)*32
        slot = spec['managed_reservation']['slot']
        pool = pilot.reserved_node_pool(root,slot)
        generation = pool/'allocations'/pilot_token
        put(pool/'CURRENT.json',dict(token=pilot_token))
        put(generation/'SPEC.json',dict(resources=spec['resources'],run_managed=True))
        put(pool/'OWNER.json',dict(namespace=root.name,session=token,reservation=slot,logical_host=host))
        pilot.record_managed_origin(pilot.managed_pool(root,host),pool)
        put(generation/'sessions'/(token+'.json'),dict(directory=str(directory)))
        put(directory/'SPEC.json',spec)
        put(directory/'PILOT.json',pilot.managed_binding(root,host,pool,pilot_token))
        put(directory/'SESSION_START.json',start)
        controls[host] = directory/'CONTROL.json'
        physical[host] = dict(slot=slot,token=pilot_token,job_id=start['job_id'])
    path = Path(spec['profile']['pbs']['offline_plan']['path'])
    put(path,plan)
    lost = HOSTS[1]
    # The lost node's worker ended with an exact technical error.
    put(controls[lost].parent/'SESSION_END.json', dict(reason='WORKER_ERROR', returncode=1, epoch=2))
    if detached:
        crashed = dict(previous, **{lost:token})
        row = dict(session=token, pilot=assignment.read(directory/'PILOT.json'),
                   session_start=start, session_end=assignment.read(directory/'SESSION_END.json'))
        put(run/'invocations/crash/INTERRUPTED_INVENTORY.json',
            dict(namespace=root.name, plan_sha256=path.stem, status='HOLD',
                 sessions={HOSTS[0]:dict(session=previous[HOSTS[0]]), lost:row}))
        put(root/'recovery'/hashlib.sha256(assignment.encode(crashed)).hexdigest()/'SESSIONS.json',
            dict(previous=crashed, selected=previous, release_bindings=physical))
        # Clean earlier sessions on the same physical reservation need no separate qstat.
        earlier = root/'allocations'/('d'*32)
        put(earlier/'SPEC.json', dict(spec, token=earlier.name))
        put(earlier/'SESSION_START.json', start)
        put(earlier/'PILOT.json', row['pilot'])
        put(earlier/'SESSION_END.json', dict(reason='WORKER_EXIT',returncode=0))
        put(generation/'sessions'/(earlier.name+'.json'), dict(directory=str(earlier)))
    update = dict(worker_source='b'*40, worker_root='/new/fixed-release', concurrent_packages=2, retired_hosts=[lost])
    pending = assignment.drain_and_inventory(path, previous, update, wait_seconds=0)
    assert pending == dict(status='RELEASE_DRAIN_PENDING', sessions=previous, pending=[HOSTS[0]])
    assert not controls[lost].exists()  # an ended retired session is left as it is
    replacement = dict(update, worker_source='9'*40, worker_root='/next/release')
    with pytest.raises(ValueError, match='Retarget only'):
        assignment.request_release_drain(path, previous, replacement, retarget_from=update['worker_source'])
    retained = {HOSTS[0]: previous[HOSTS[0]]}
    assert assignment.request_release_drain(path, retained, replacement,
                                           retarget_from=update['worker_source'])['retargeted']
    assert assignment.read(controls[HOSTS[0]])['transport_release_update'] == update
    assert assignment.request_release_drain(path, retained, update,
                                           retarget_from=replacement['worker_source'])['retargeted']
    put(controls[HOSTS[0]].parent/'SESSION_END.json', dict(reason='WORKER_EXIT', returncode=0, epoch=2))
    inventory = assignment.drain_and_inventory(path, previous, update, wait_seconds=0)
    assert inventory['status'] == 'PASS'
    unretired = {k: v for k, v in update.items() if k != 'retired_hosts'}
    result = assignment.prepare_interrupted_resume(old, tmp_path/'new', inventory, None, ['/tmp/new-inbox'],
                                                   '/new/fixed-gateway', release_update=update)
    assert result['phase'] == 'RELEASE_UPDATE_PREPARED'
    assert result['release_bindings'] == {HOSTS[0]: physical[HOSTS[0]]}
    assert set(result['sessions']) == {HOSTS[0]}
    _, multi, new = assignment.selected_packets(tmp_path/'new')
    (_, packet, _, spec, root), = new
    assert multi and spec['profile']['host_id'] == HOSTS[0]
    assert spec['profile']['pbs']['offline_concurrent_packages'] == 2
    recovery = assignment.read(packet/'ASSIGNMENT.json')['interrupted_resume']
    assert recovery['previous'] == previous and set(recovery['selected']) == {HOSTS[0]}
    assignment.verify_interrupted_attachment(root, spec, plan, recovery)
    def live_physical(pool, token, **kw):
        receipt = next(row for row in physical.values() if row['token']==token)
        return dict(status='R',job_id=receipt['job_id'],
                    scheduler=dict(Job_Name='RPE'+token[:12],
                        Resource_List=spec['resources'],resources_used=dict(walltime='00:01:00')))
    monkeypatch.setattr(pilot,'physical',live_physical)
    monkeypatch.setattr(pilot.gateway,'submit_async',lambda *args:pytest.fail('new physical reservation'))
    assert assignment.apply(packet)['pilot'] == physical[HOSTS[0]]['token']
    return run, root, spec, physical, path, unretired


def test_release_update_retires_a_crashed_host_and_resumes_every_package_on_one_node(tmp_path, monkeypatch):
    _, _, spec, _, path, unretired = prepare_retired_host(tmp_path, monkeypatch)
    # Later releases keep the host retired; omitting it is a different fleet.
    successor = {HOSTS[0]: spec['token']}
    with pytest.raises(ValueError, match='every selected host'):
        assignment.request_release_drain(path, successor, unretired)


@pytest.mark.parametrize('case', ['local', 'nfs', 'no-release', 'no-end', 'wrong-job', 'owner', 'no-parent',
    'lost-local', 'lost-nfs', 'lost-job', 'lost-name', 'lost-running', 'lost-absent', 'lost-reason',
    'lost-owner', 'lost-unknown', 'lost-no-inventory', 'lost-no-detach', 'lost-started', 'lost-binding',
    'lost-bad-code', 'lost-no-stop', 'lost-wrong-plan'])
def test_stopped_resume_after_retirement(tmp_path, monkeypatch, case):
    import shutil
    detached = case.startswith('lost-')
    run, root, spec, physical, path, update = prepare_retired_host(tmp_path, monkeypatch, detached=detached)
    host, lost = HOSTS
    plan = assignment.read(path)
    active = root/'allocations'/spec['token']
    put(active/'SESSION_START.json', dict(job_id=physical[host]['job_id'], epoch=3))
    put(active/'SESSION_END.json', dict(reason='WORKER_EXIT', returncode=0, epoch=4))
    put(active/'CONTROL.json', dict(stop=True))
    stop = dict(reason='USER_REQUESTED_STOP', sessions={host: active.name})
    put(run/'STOP_REQUESTED.json', stop)
    put(root/'independent-search/STOP_REQUESTED.json', stop)
    def generation(h):
        return pilot.current_managed_pool(root, h)/'allocations'/physical[h]['token']
    retired = generation(lost)
    if detached:
        crashed = root/'allocations'/('e'*32)
        child = next(p for p in (root/'allocations').iterdir() if (p/'SESSION_END.json').exists()
                     and assignment.read(p/'SESSION_END.json')['reason']=='DETACHED_BEFORE_START')
        job = physical[lost]['job_id']
        def qstat(*jobs):
            assert jobs == (job,)
            if case == 'lost-absent':
                return {}
            return {('2.other' if case == 'lost-job' else job): dict(
                job_state='R' if case == 'lost-running' else 'F', Exit_status=271,
                Job_Name='RPEwrong' if case == 'lost-name' else 'RPE'+retired.name[:12])}
        monkeypatch.setattr(pilot.gateway, 'qstat', qstat)
        if case == 'lost-reason':
            put(crashed/'SESSION_END.json', dict(reason='UNKNOWN', returncode=1))
        if case == 'lost-no-detach':
            (child/'SESSION_END.json').unlink()
        if case == 'lost-started':
            put(child/'SESSION_START.json', dict(job_id=job))
        if case == 'lost-no-stop':
            (child/'CONTROL.json').unlink()
        archive = run/'invocations/crash/INTERRUPTED_INVENTORY.json'
        if case == 'lost-no-inventory':
            archive.unlink()
        if case == 'lost-wrong-plan':
            put(archive, dict(assignment.read(archive), plan_sha256='0'*64))
        if case == 'lost-bad-code':
            saved = assignment.read(archive)
            saved['sessions'][lost]['session_end']['returncode'] = True
            put(archive, saved)
        if case == 'lost-binding':
            put(crashed/'SESSION_START.json', dict(job_id='9.other'))
    if not detached and case != 'no-release':
        put(retired/'RELEASE.json', dict(epoch=3))
    if not detached and case != 'no-end':
        pilot.gateway.record_scheduler_end(retired, 'wrong' if case == 'wrong-job' else physical[lost]['job_id'],
            dict(job_state='F', Job_Name='RPE'+retired.name[:12]))
    if case in ('owner','lost-owner','lost-unknown'):
        part = root/'independent-search/parts'/plan['packages'][1]['id']
        owner = pilot.managed_owner(retired.parents[1])['session']
        if case != 'lost-unknown':
            put(part/'worker/job/attempt/PBS_ATTEMPT_OWNER.json', dict(token=owner))
        part.mkdir(parents=True, exist_ok=True)
        (part/'OWNER.lock').touch()
        (part/'distributed').mkdir()
        with sqlite3.connect(part/'distributed/QUEUE.sqlite3') as db:
            db.execute('CREATE TABLE jobs(job_id,method,state,attempt_id,request_sha256)')
            db.execute("INSERT INTO jobs VALUES('job','PR_DF','RUNNING','attempt','sha')")
    pool = pilot.reserved_node_pool(root, 'replacement')
    target = pool/'allocations'/('9'*32)
    put(pool/'CURRENT.json', dict(token=target.name))
    put(target/'SPEC.json', dict(resources=spec['resources'], run_managed=True))
    put(target/'KEEPER_CAPABILITIES.json', dict(job_id='9.test', local_ledger_protocol=1))
    monkeypatch.setenv('PBS_JOBID', '9.test')
    out = tmp_path/'resume'
    args = (tmp_path/'new', out, {host: pool.name}, [host+'='+str(target/'assignments')], '/entry')
    with pytest.raises(ValueError, match='preserve'):
        assignment.prepare_stopped_resume(*args, release_update=update)
    assert (run/'STOP_REQUESTED.json').exists()
    update = dict(update, retired_hosts=[lost], local_ledger=case not in ('nfs','lost-nfs'))
    with pytest.raises(ValueError, match='restore a retired host'):
        assignment.stopped_resume_spec(dict(spec, profile=dict(spec['profile'], host_id=lost)),
                                       'c'*32, pool.name, update, plan=plan)
    marker = assignment.prepare_stopped_resume(*args, release_update=update)
    assert set(marker['sessions']) == {host}
    inbox = target/'assignments'/marker['sessions'][host]
    shutil.copytree(out/host, inbox)
    packet = assignment.read(inbox/'ASSIGNMENT.json')
    assert packet['spec']['profile']['pbs']['local_ledger'] == update['local_ledger']
    if case == 'no-parent':
        packet['interrupted_resume']['retirement_parent'] = {host: 'f'*32}
        put(inbox/'ASSIGNMENT.json', packet)
    def attach():
        return assignment.apply(inbox, generation=target)
    if case not in ('local', 'nfs', 'lost-local', 'lost-nfs'):
        error = {'lost-no-stop':'detached before start', 'lost-bad-code':'crash inventory',
                 'lost-wrong-plan':'crash inventory', 'owner':'unresolved ownership', 'no-parent':'saved selection', 'lost-owner':'unresolved ownership',
                 'lost-unknown':'unresolved ownership', 'lost-no-detach':'detached before start',
                 'lost-started':'no end evidence', 'lost-reason':'no end evidence',
                 'lost-no-inventory':'crash inventory', 'lost-binding':'crash inventory'}.get(
                     case, 'finished PBS job' if detached else 'release and PBS end|successor selection')
        with pytest.raises(ValueError, match=error):
            attach()
        assert (root/'independent-search/STOP_REQUESTED.json').is_file()
        assert not (pool/'OWNER.json').exists()
        return
    with pytest.raises(ValueError, match='not been released'):
        attach()
    put(generation(host)/'RELEASE.json', dict(epoch=5))
    live = pilot.physical
    def physical_status(pool, token, **kw):
        if token == target.name:
            return dict(status='R', job_id='9.test', scheduler=dict(Job_Name='RPE'+token[:12],
                        Resource_List=spec['resources'], resources_used=dict(walltime='00:01:00')))
        return live(pool, token, **kw)
    monkeypatch.setattr(pilot, 'physical', physical_status)
    with pytest.raises(BlockingIOError, match='still releasing'):
        attach()
    monkeypatch.setattr(pilot, 'physical', lambda pool, token, **kw: physical_status(pool, token, **kw)
        if token == target.name else dict(status='F', job_id=physical[host]['job_id'],
                                         scheduler=dict(Job_Name='RPE'+token[:12])))
    assert attach()['pilot'] == target.name
    assert assignment.read(path) == plan
    if detached:
        assert not (retired/'RELEASE.json').exists()
        assert not any((p/'ALLOCATION_END.json').exists() for p in (retired, crashed, child))
        assert not (child/'SESSION_START.json').exists()


def test_shadow_determination_release_preserves_fixed_plan():
    from copy import deepcopy
    before=dict(token='a'*32,profile=dict(pbs=dict(offline_common_controller=True)))
    plan=dict(round=dict(hchain=dict(plan=dict(path='/scientific/PLAN.json',sha256='a'*64))))
    original=deepcopy(plan)
    settings=dict(plan_sha256='a'*64,reference=dict(path='/evidence/reference.json.gz',sha256='b'*64),
                  supplement='/evidence/supplement')
    update=dict(worker_root='/fixed',worker_source='c'*40,shadow_determination=settings)
    result=assignment.updated_worker_spec(before,'b'*32,update,plan=plan)
    assert result['profile']['pbs']['offline_shadow_determination']==settings
    assert plan==original
    assert 'offline_shadow_determination' not in before['profile']['pbs']
    with pytest.raises(ValueError,match='another fixed PLAN'):
        assignment.updated_worker_spec(before,'b'*32,dict(update,shadow_determination=dict(settings,plan_sha256='d'*64)),plan=plan)


def test_release_inventory_pass_only_for_verified_completed_handoff(tmp_path, monkeypatch):
    """No Q3 launch: an artificial finished receipt retains its original owner."""
    from trottertracks.rpe_q3_store import JobStore
    from trottertracks import rpe_pbs_pending_q3 as H, rpe_q3_worker as W

    run, output, prepared = prepare(tmp_path, monkeypatch)
    plan = assignment.read(run/'PBS_PARTITION_PLAN.json')
    _, _, packets = assignment.selected_packets(output)
    monkeypatch.setattr(assignment, 'on_compute_node', lambda: None)
    update = dict(worker_source='b'*40, worker_root='/fixed/next', handoff_completed_q3=True)
    first = None
    for i, (host, _, _, spec, root) in enumerate(packets):
        alloc = root/'allocations'/spec['token']
        put(alloc/'SPEC.json', spec)
        put(alloc/'PILOT.json', {'managed_host':host,'token':str(i)*32})
        put(alloc/'SESSION_START.json', {'job_id':f'{i}.fixture'})
        put(alloc/'SESSION_END.json', {'reason':'WORKER_EXIT','returncode':0})
        put(alloc/'CONTROL.json', dict(stop=True,transport_release_update=update))
        put(alloc/'STATE.json', dict(state='EXITED',exit_reason='CONTROLLER_STOP_DRAIN',
                            source_sha='a'*40,clock_id='clock',job_id=f'{i}.fixture'))
        if first is None: first=alloc
    plan_path = Path(spec['profile']['pbs']['offline_plan']['path'])
    put(plan_path, plan)
    part = root/'independent-search'/'parts'/plan['packages'][0]['id']
    part.mkdir(parents=True)
    (part/'OWNER.lock').touch()
    (part/'FAST_DRIVER.lock').touch()
    put(part/'STOP_REQUESTED.json',dict(reason='PBS_BLOCK_HANDOFF',release_update=dict(source='b'*40)))
    put(part/'distributed/ENDPOINT.json',dict(pid=123))
    put(part/'distributed/LOCAL_WORKER_EXIT.json',dict(reason='RELEASE_PENDING_Q3_HANDOFF',returncode=0,controller_pid=123))
    store=JobStore(part/'distributed/QUEUE.sqlite3')
    request=dict(request_id='job',method='PR_DF',configuration_id='fixture',
                 N_X=[1],N_Y=[1],route={'kind':'artificial'})
    assert store.reserve('PR_DF','job',request,1,True)
    row,=store.claim('local',1)
    store.update('local','job',row['attempt_id'],'RUNNING')
    put(part/'jobs/PR_DF/job/REQUEST.json',request)
    leaf=part/'worker/job'/row['attempt_id']
    identity={k:row[k] for k in ('job_id','attempt_id','request_sha256')}
    worker=dict(identity,request=request)
    release=dict(allocation=str(first),token=first.name,pbs_job_id='0.fixture',
                 clock_id='clock',source='a'*40,successor='b'*40)
    put(leaf/'ASSIGNMENT.json',worker)
    put(leaf/'WORKER_PROFILE.json',dict(host_id='local',local_result_manifest=True))
    (part/'worker/WORKER.lock').touch()
    put(leaf/'PBS_ATTEMPT_OWNER.json',dict(identity,allocation_dir=str(first),
        token=first.name,pbs_job_id='0.fixture',clock_id='clock'))
    put(leaf/'PROCESS_RETURN.json',dict(returncode=0,signal=None))
    put(leaf/'OUTCOME.json',dict(status='INCONCLUSIVE',request_id='job',route='artificial'))
    put(leaf/'WORKER_STATE.json',dict(state='COMPLETED_PENDING_TRANSFER',detail={}))
    monkeypatch.setattr(W,'supervisor_session_ended',lambda _:True)
    saved=H.publish(leaf,worker,release)
    report=assignment.ended_inventory(plan_path,prepared['sessions'])
    package=report['packages'][part.name]
    assert report['status']=='PASS' and not package['unresolved']
    assert assignment.pending_q3_deliveries(report)[part.name][0]['completion_sha256']==saved['completion_sha256']
    assert assignment.ended_inventory(plan_path,prepared['sessions'],ownership_only=True)['status']=='HOLD'
    assert store.row('job')['state']=='RUNNING'  # inventory has not accepted or retried it
    (leaf/'OUTCOME.json').chmod(0o600)
    put(leaf/'OUTCOME.json',dict(status='INCONCLUSIVE',request_id='job',route='artificial',changed=True))
    report=assignment.ended_inventory(plan_path,prepared['sessions'])
    assert report['status']=='HOLD'
    assert not report['packages'][part.name].get('successor_q3_deliveries')
    assert report['packages'][part.name]['unresolved'][0]['job_id']=='job'


def test_completed_q3_release_keeps_previously_retired_plan_host():
    # H8 already has one retired logical host in its fixed PLAN; its
    # existing active reservation remains the only selected session.
    assignment.validate_release_update(dict(worker_source='b'*40,
        worker_root='/fixed/next',handoff_completed_q3=True,retired_hosts=['pbs-h8-1']))
    with pytest.raises(ValueError,match='unchanged Q3 storage'):
        assignment.validate_release_update(dict(worker_source='b'*40,
            worker_root='/fixed/next',handoff_completed_q3=True,q3_storage_adapter={'other':True}))

def test_pending_q3_reads_stopped_resume_selection_envelopes(tmp_path, monkeypatch):
    from trottertracks import rpe_pbs_pending_q3 as pending

    part = tmp_path / 'independent-search' / 'parts' / 'part'
    monkeypatch.setenv('PBS_JOBID', 'retained-reservation')
    monkeypatch.setenv('RPE_PBS_Q3_ALLOCATION_DIR', str(tmp_path / 'allocations' / 'successor'))
    recovery = tmp_path / 'recovery'

    def save(name, record):
        directory = recovery / name
        directory.mkdir(parents=True, exist_ok=True)
        (directory / 'SESSIONS.json').write_text(json.dumps(record))

    stopped = dict(previous={'local': 'previous'}, selected={'local': 'successor'},
                   release_update={'worker_source': 'new'}, stopped_run=True)
    save('user-stop', dict(resume=stopped, prior_shared_stop=None))
    assert pending.selected_deliveries(part, 'new') == {}

    save('user-stop', dict(resume=dict(stopped, selected={'local': 'another'}), prior_shared_stop=None))
    proof = {'token': 'previous', 'job_id': 'job'}
    handoff = dict(previous={'local': 'previous'}, selected={'local': 'successor'},
                   release_update={'worker_source': 'new', 'handoff_completed_q3': True},
                   pending_q3_deliveries={'part': [proof]})
    save('release', handoff)
    assert pending.selected_deliveries(part, 'new') == {'job': proof}
    with pytest.raises(ValueError, match='successor or physical reservation differs'):
        pending.selected_deliveries(part, 'wrong')
    save('user-stop', dict(resume=stopped, prior_shared_stop=None))
    with pytest.raises(ValueError, match='Multiple successor selections'):
        pending.selected_deliveries(part, 'new')


def test_screening_release_preserves_plan_and_preparation():
    pbs = dict(offline_common_controller=True, use_common_preparation_adapter=True,
               worker_root='/previous', worker_source='a'*40)
    before = dict(token='a'*32, profile=dict(pbs=pbs))
    plan = dict(round=dict(hchain=dict(plan=dict(sha256='a'*64))))
    screening = dict(plan_sha256='a'*64, risk_view='/fixed/risk', budget='UNLIMITED',
                     actions=['TERMINAL', 'STRICT_CLOSURE', 'PRICE'], parallel_terminal=True, parallel_cost=True)
    update = dict(worker_root='/fixed', worker_source='c'*40, phase1_screening=screening,
                  keep_common_preparation_adapter=True)
    result = assignment.updated_worker_spec(before, 'b'*32, update, plan=plan)
    selected = result['profile']['pbs']
    assert selected['offline_phase1_screening'] == screening
    successor = assignment.updated_worker_spec(result, 'd'*32, dict(worker_root='/new', worker_source='f'*40), plan=plan)
    assert successor['profile']['pbs']['phase1_screening_release'] == dict(worker_root='/fixed', worker_source='c'*40)
    assert selected['preparation_common_release']['worker_root'] == '/previous'
    assert 'offline_phase1_screening' not in pbs and 'phase1_screening' not in plan['round']['hchain']
    for invalid in (dict(plan_sha256='d'*64), dict(actions=['HIGH_PRECISION']), dict(budget=0)):
        with pytest.raises(ValueError):
            assignment.updated_worker_spec(before, 'b'*32, dict(update, phase1_screening=dict(screening, **invalid)), plan=plan)
    with pytest.raises(ValueError, match='Incompatible'):
        assignment.updated_worker_spec(result, 'd'*32, dict(update, phase1_screening=dict(screening, budget=1)), plan=plan)
