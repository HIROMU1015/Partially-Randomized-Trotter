from fractions import Fraction
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
from threading import Condition
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from trottertracks import pf_saved_prices, rpe_live_q3_readiness
from trottertracks.rpe_optimizer_concurrent import DistributedExecutor


def test_balanced_q3_backfill_uses_each_methods_grid_front():
    cases = [('pr', 'PR_DF', -6), ('truncated', 'TRUNCATED_PF', -5),
             ('truncated_one_step', 'TRUNCATED_PF', -4), ('truncated_two_steps', 'TRUNCATED_PF', -3)]

    def proposal(method, k):
        return dict(method=method, origin=dict(kind='RPE_SCALED_SHOTS_V1', M=11, balance_horizon_q3=True,
                                              aliases=[dict(kind='GRID', k=k, divisor=4)]))

    queue = [SimpleNamespace(job=SimpleNamespace(name=name), proposal=proposal(method, k))
             for name, method, k in cases]
    rows = {name: dict(method=method, state='QUEUED', request={}, eligibility={'eligible_host_ids': ['local']})
            for name, method, _ in cases}
    executor = SimpleNamespace(distributed={}, pbs_held_methods=set(), _independent_local_host=lambda host: True,
                               _fits_host_walltime=lambda host, request: True,
                               live_readiness_grid_coordinates={('pr-probe', 'fixture'): (Fraction(-7, 4), 4, ('PR_DF', 11))})

    upper, deferred = DistributedExecutor._upper_grid_backfill(
        executor, 'local', queue, rows, owned_proposals=[proposal('FULL_PF', -10)])

    assert upper == {'pr', 'truncated_one_step', 'truncated_two_steps'}
    assert deferred == {'pr', 'truncated_one_step'}


def test_controller_scope_hold_skips_input_delivery_and_host_probes(tmp_path):
    request = dict(method='PR_DF', route={'kind': 'prdf_d2_common_entry'})
    executor = Mock()
    executor.distributed = dict(local_worker={'host_id': 'local'})
    executor.source_manifest = {}
    executor.run_dir = tmp_path
    executor._host_admission_policy.return_value = ({}, None)
    executor.state.closed = False
    executor.state.cv = Condition()
    hold = dict(reason='COUNT_ONLY_SCOPE_EXCEEDED', scientific_evaluation_calls=0)
    with patch.object(rpe_live_q3_readiness, 'controller_scope_hold', return_value=hold), patch.object(
            rpe_live_q3_readiness, 'controller_input_hashes', side_effect=AssertionError('unexpected input delivery')):
        decision = rpe_live_q3_readiness.probe(executor, request, 'job', dict(eligible_host_ids=[]))
    assert decision['controller_scope'] == hold
    assert not decision['eligible_host_ids']
    assert (tmp_path/'distributed/q3-readiness/job/CONTROLLER_SCOPE.json').is_file()


def test_new_run_readiness_receipts_share_one_compressed_store(tmp_path):
    import zlib
    from trottertracks.rpe_readiness_records import STORE, ReadinessRecords, saved_receipts
    request = dict(method='PR_DF', route={'kind': 'prdf_d2_common_entry'})
    executor = Mock()
    executor.distributed = dict(local_worker={'host_id': 'local'}, readiness_record_store=True)
    executor.source_manifest = {}
    executor.run_dir = tmp_path
    executor._host_admission_policy.return_value = ({}, None)
    executor.state.closed = False
    hold = dict(reason='COUNT_ONLY_SCOPE_EXCEEDED', scientific_evaluation_calls=0)
    with patch.object(rpe_live_q3_readiness, 'controller_scope_hold', return_value=hold):
        rpe_live_q3_readiness.probe(executor, request, 'job', dict(eligible_host_ids=[]))
    assert not (tmp_path/'distributed/q3-readiness').exists()
    saved = saved_receipts(tmp_path)
    assert list(saved) == [('job', 'CONTROLLER_SCOPE.json')] and saved['job', 'CONTROLLER_SCOPE.json']['scope'] == hold

    records = ReadinessRecords(tmp_path, store=True)
    receipt = dict(assignment={'job_id': 'other'}, observations={'local': dict(status='PASS', readiness_seconds=1.5)},
                   complete=True)
    assert records.read('other') is None
    records.write('other', receipt)
    records.write('other', dict(receipt, complete=False))
    assert ReadinessRecords(tmp_path, store=True).read('other') == dict(receipt, complete=False)
    legacy = ReadinessRecords(tmp_path/'legacy', store=False)
    legacy.write('other', receipt)
    stored = sqlite3.connect(tmp_path/'distributed'/STORE).execute(
        "SELECT document FROM receipts WHERE job_id='other'").fetchone()[0]
    # The same JSON text as an older RUN's per-job file, compressed.
    assert zlib.decompress(stored) == (tmp_path/'legacy/distributed/q3-readiness/other/READINESS.json').read_bytes().replace(
        b'"complete": true', b'"complete": false')
    assert saved_receipts(tmp_path/'legacy') == {('other', 'READINESS.json'): receipt}


def test_legacy_local_scope_cannot_veto_an_adaptive_host_probe(tmp_path):
    from trottertracks.rpe_q3_evaluation import ADAPTIVE

    entry = tmp_path/'legacy_q3.py'
    entry.write_text(
        'from types import SimpleNamespace\n'
        'def horizon_of(request): return 1\n'
        'def scoped_case(view, request):\n'
        '    return {"allocation": {"shots": []}}, {"options": {"maximum_round_outcomes": 4225,\n'
        '        "maximum_verification_pairs": 55043173, "total_state_refinement": {"maximum_transition_pairs": 141559036}}}\n'
        'def route(*args):\n'
        '    return SimpleNamespace(bounds=lambda shots: {"maximum_round_outcomes": 4356})\n'
        'def in_scope(bounds, options): return bounds["maximum_round_outcomes"] <= options["maximum_round_outcomes"]\n')
    request = dict(method='FULL_PF', route=dict(kind='pf_b_pf6',view_commit='fixture'))

    def local_scope(request, _profile):
        return json.loads(subprocess.check_output([sys.executable,'-B','-c',rpe_live_q3_readiness._SCOPE_CHECK],
            text=True,input=json.dumps(dict(entry=str(entry),request=request,views={'fixture':str(tmp_path)}))))

    class HostProbeReached(Exception):
        pass

    executor = SimpleNamespace(distributed=dict(local_worker={'host_id':'local'}), source_manifest={},
                               state=SimpleNamespace(closed=False), _host_admission_policy=lambda: ({},None))
    with patch.object(rpe_live_q3_readiness,'controller_scope_hold',side_effect=local_scope), patch.object(
            rpe_live_q3_readiness,'controller_input_hashes',side_effect=HostProbeReached):
        assert local_scope(request,None)['reason'] == 'COUNT_ONLY_SCOPE_EXCEEDED'
        request['execution_profile'] = dict(q3_evaluation_policy=ADAPTIVE)
        with pytest.raises(HostProbeReached):
            rpe_live_q3_readiness.probe(executor,request,'job',dict(eligible_host_ids=[]))


def test_ready_cpu_counts_only_work_that_can_be_sent_to_the_worker():
    executor = object.__new__(DistributedExecutor)
    executor.hosts = {'worker': {'resource_report': {'resources': {'allowed_cpu_count': 8}}}}
    executor.distributed = {}
    executor.allocation_config = {'priority_groups': []}
    executor.pbs_manager = None
    executor.ready_queue_waves = 2
    executor._offer_free = Mock(return_value=1)
    executor._offer_fresh = Mock(return_value=True)
    executor._host_admission = Mock(return_value={'accepting': True})
    executor._host_supports_stage = Mock(return_value=True)
    executor._fits_host_walltime = Mock(return_value=True)

    def row(job, cpu, eligible, stage=None):
        request = {'preparation': {'stage': stage}} if stage else {}
        profile = {'task_cpu_count': cpu}
        return dict(job_id=job, host_id='worker', request=request, request_sha256='fixed-'+job,
                    eligibility=dict(eligible=eligible, execution_profiles={'worker': profile}))

    rows = {value['job_id']: value for value in (
        row('running', 3, True), row('q3', 2, True), row('audit', 1, True, 'audit'),
        row('wrong-host', 20, False, 'compile'))}
    executor.store = SimpleNamespace(rows_for=lambda jobs: {job: rows[job] for job in jobs},
                                     eligible=lambda request, eligibility, *_, **__: eligibility['eligible'])
    ready = [SimpleNamespace(job=Path(job)) for job in ('q3', 'audit', 'wrong-host')]
    supply = executor._ready_cpu_supply(ready, [rows['running']], {}, None)['worker']
    assert supply['available_cpu'] == 5
    assert supply['ready_cpu_by_stage'] == {'q3': 2, 'audit': 1}
    assert supply['missing_cpu'] == 7


def test_pbs_keeps_replacement_work_that_fits_after_a_running_job_finishes():
    from trottertracks import rpe_pbs

    executor = object.__new__(DistributedExecutor)
    executor.hosts = {'pbs-0': {'resource_report': {'pbs': {'resource_pool': {
        'cpu_count': 8, 'memory_bytes': 13 * rpe_pbs.GIB}}}}}
    executor.pbs_manager = SimpleNamespace(configured={'pbs-0': {'profile': {}}}, settings={})
    executor.distributed = {}
    executor.allocation_config = {'priority_groups': []}
    executor.ready_queue_waves = 2
    executor.live_readiness_refill_seconds = 5
    executor._offer_free = Mock(return_value=1)
    executor._host_supports_stage = Mock(return_value=True)
    executor._fits_host_walltime = Mock(return_value=True)
    executor._offer_fresh = Mock(return_value=True)
    executor._host_admission = Mock(return_value={'accepting': True})
    jobs = {
        'running': dict(cpus=2, gib=8),
        'next': dict(cpus=4, gib=6, preparation={'stage': 'compile'}),
        'too_large': dict(cpus=1, gib=13),
    }
    rows = {name: dict(job_id=name, host_id='pbs-0', request=request, eligibility={}, request_sha256='fixed-'+name)
            for name, request in jobs.items()}
    executor.store = SimpleNamespace(rows_for=lambda jobs: {job: rows[job] for job in jobs},
                                     eligible=lambda *_, **__: True)
    with patch.object(rpe_pbs, 'resource_need',
                      side_effect=lambda request, *_: (request['cpus'], request['gib'] * rpe_pbs.GIB)), \
         patch.object(rpe_pbs, 'task_estimate', return_value=20):
        ready = [SimpleNamespace(job=Path(name)) for name in ('next', 'too_large')]
        supply = executor._ready_cpu_supply(ready, [rows['running']], {}, None)['pbs-0']
    assert supply['compatible_ready_jobs'] == 1
    assert supply['ready_jobs_fitting_free_resources'] == 0
    assert supply['ready_cpu_seconds_by_stage'] == {'compile': 80}


def test_partial_price_preflight_has_same_roles_and_leaves_blocked_pair_out():
    plan = dict(new_compile_cells=[dict(m=1, role='CALIBRATION'), dict(m=5, role='HOLDOUT')],
                maximum_new_compile=4, calibration_rounds=[1, 2], holdout_round=5)
    selected = pf_saved_prices.independent_plan(plan, {'1': [{'axis': 'X', 'action': 'HELD'}]})
    assert selected['new_compile_cells'] == [dict(m=5, role='HOLDOUT')]
    assert selected['maximum_new_compile'] == 2
    assert selected['calibration_rounds'] == [1, 2]
    assert selected['holdout_round'] == 5
    assert plan['maximum_new_compile'] == 4


def test_four_host_compile_admission_preserves_legacy_request_placement():
    executor = object.__new__(DistributedExecutor)
    executor.distributed = dict(pf_legacy_compile_hosts=['server2'],
        preparation_provider_hosts={'PF_COMPILE': ['local', 'server2', 'local0-wsl', 'pbs-0']})
    prep = {'stage': 'compile', 'provider': 'PF_COMPILE', 'inputs': {}}
    request = {'preparation': prep}
    assert executor._host_supports_stage('server2', request)
    assert not executor._host_supports_stage('local', request)
    prep['inputs']['private/pf-transport/scripts/run_pf_preparation_stage.py'] = 'fixed'
    assert all(executor._host_supports_stage(host, request)
               for host in ('local', 'server2', 'local0-wsl', 'pbs-0'))
    assert not executor._host_supports_stage('server1', request)


def test_technical_preparation_successor_preserves_original_host_placement():
    executor = object.__new__(DistributedExecutor)
    placements = {'prep-first':['local', 'local0-wsl']}
    executor.distributed = dict(preparation_request_hosts=placements)
    request = dict(request_id='prep-retry', preparation=dict(stage='compile',
        supersedes_preparation=dict(job_id='prep-first', inherit_host_placement=True)))
    assert executor._host_supports_stage('local', request)
    assert executor._host_supports_stage('local0-wsl', request)
    assert not executor._host_supports_stage('pbs-0', request)
    placements['prep-retry'] = ['local0-wsl', 'pbs-0']
    assert executor._host_supports_stage('local0-wsl', request)
    assert not executor._host_supports_stage('local', request)
    assert not executor._host_supports_stage('pbs-0', request)


def test_portable_pf_request_ships_verified_wrapper_and_snapshot(tmp_path):
    import hashlib
    import json
    from trottertracks import rpe_preparation_bridge as bridge

    config = tmp_path/'config'
    snapshot = tmp_path/'snapshot'
    snapshot.write_bytes(b'saved snapshot')
    sha = hashlib.sha256(snapshot.read_bytes()).hexdigest()
    config.write_text(json.dumps(dict(provider_root='/fixed/provider', systems={'H4': {
        'inputs': {'snapshot': dict(path='/fixed/snapshot', sha256=sha)}}})))
    source = dict(PF_NATIVE_ORIGIN_CONFIG='/fixed/config',
                  PF_NATIVE_ORIGIN_SHA256=hashlib.sha256(config.read_bytes()).hexdigest(),
                  PF_NATIVE_H4_INPUTS=('snapshot',))
    producer = object.__new__(bridge.DistributedPreparationBridge)
    producer.settings = dict(controller_paths={'/fixed/config': {'path': str(config)},
                                               '/fixed/snapshot': {'path': str(snapshot)}})
    producer._blob = lambda data: hashlib.sha256(data).hexdigest()
    script = Path('/controller/scripts/run_pf_preparation_stage.py')
    inputs, bindings, checks = {}, {}, []
    with patch.object(bridge.runpy, 'run_path', return_value=source):
        runtime = producer._pf_native_runtime(script, inputs, bindings, checks)
    assert runtime['runtime'] == dict(input_config='/fixed/config', provider_root='/fixed/provider')
    assert inputs['private/pf-native/snapshot'] == sha
    assert bindings[str(script)] == '@WORK@/private/pf-transport/scripts/rpe_pf_shared_fingerprints.py'
    assert 'private/pf-transport/scripts/run_pf_preparation_stage.py' in inputs
    assert 'private/pf-transport/scripts/rpe_pf_shared_fingerprints.py' in inputs
    assert {row['path']:row['sha256'] for row in checks} == inputs
