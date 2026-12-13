"""Synthetic resource bounds/slot trials and metadata-only relay discovery."""
import pytest
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from trottertracks import rpe_q3_resources as R
from trottertracks import rpe_q3_worker as W
spec=importlib.util.spec_from_file_location('_resource_relay',ROOT/'scripts/run_rpe_q3_relay.py')
Relay=importlib.util.module_from_spec(spec);spec.loader.exec_module(Relay)


def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);path.write_text(value)


def profile(**policy):
    return dict(host_id='ARTIFICIAL',slots=1,dp_workers=2,
                slot_policy=dict(mode='auto',initial_slots=1,**policy))


def resources(cpu=8,memory=16000000,free=16000000):
    return dict(allowed_cpu_count=cpu,allowed_memory_bytes=memory,
                remaining_group_memory_bytes=free,machine_mem_available_bytes=free)


def feedback(count,seconds,wait=0,**extra):
    return dict(controller_invocation='ARTIFICIAL_CLOCK',usable_results=count,adopted_results=count,
                measurement_seconds=seconds,decision_wait_seconds=wait,ready_jobs=8,**extra)


@pytest.mark.parametrize('facts', [None, {}, {'mixed_task_class_quotas': True},
                                  {'ready_task_classes': ['q3:other']}, {'ready_task_class_order': []}])
def test_mixed_compile_restart_without_queue_order_keeps_existing_occupancy(facts):
    policy = dict(separate_task_resources=True, pack_measured_task_classes=True)
    jobs = [dict(state='ASSIGNED', resource_class='q3:PR_DF')]
    # With no queue to backfill, the mixed trial policy must preserve the ordinary offer.
    _, ordinary = R.decide_slots(profile(**policy), {}, resources(), jobs, facts)
    _, mixed = R.decide_slots(profile(**policy, mixed_hchain_compile_shape_trials=True),
                              {}, resources(), jobs, facts)
    assert mixed['occupied'] == 1 and mixed['slots'] == 0
    for key in ('capacity', 'slots', 'admitted_task_classes', 'admitted_task_class_slots'):
        assert mixed.get(key) == ordinary.get(key)


class ResourceTests(unittest.TestCase):
    def test_pbs_utilization_uses_cpu_intervals_and_fresh_pss(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'stat'
            write(path, 'cpu  14 0 5 52 3 1 0 0 4 0\n')
            before = R.node_cpu_ticks(tmp)
            write(path, 'cpu  26 0 7 55 6 2 0 0 9 0\n')
            after = R.node_cpu_ticks(tmp)
        self.assertEqual((before, after), ((20, 75), (35, 96)))
        snapshot = dict(machine_mem_total_bytes=400, machine_mem_available_bytes=300,
                        allowed_memory_bytes=200)
        observed = dict(clock_id='node-boot', monotonic=40.)
        active = [
            dict(state='RUNNING', resource_class='q3:PR_DF', current_pss_bytes=60,
                 pss_last_attempt=dict(observed, monotonic=38.)),
            dict(state='RUNNING', resource_class='preparation:compile:provider', current_pss_bytes=40,
                 pss_last_attempt=dict(observed, monotonic=35.)),
            dict(state='TRANSFERRED', current_pss_bytes=600, pss_last_attempt=observed),
        ]
        report = R.pbs_utilization(snapshot, active, observed, before, after)
        self.assertEqual(report['node_cpu_percent'], 71.4)
        self.assertEqual(report['node_memory_percent'], 25.0)
        self.assertEqual(report['node_max_resource_percent'], 71.4)
        self.assertEqual(report['owned_pss_percent'], 50.0)
        self.assertEqual(report['running_by_stage'], {'q3':1, 'compile':1})
        active[1]['pss_last_attempt'] = dict(observed, clock_id='previous-boot')
        partial = R.pbs_utilization(snapshot, active, observed, None, after)
        self.assertIsNone(partial['node_cpu_percent'])
        self.assertIsNone(partial['owned_pss_percent'])
        self.assertEqual(partial['owned_pss_observed_jobs'], 1)

    def test_mixed_owners_do_not_each_consume_the_q3_peak_for_readiness(self):
        p = profile(separate_task_resources=True, pack_measured_task_classes=True, max_slots=96,
                    resource_limits={'cpu_count':96})
        memory = 300*1024**3
        measured = dict(state='TRANSFERRED', terminal_success=True, peak_rss_bytes=10**8)
        jobs = [dict(measured, resource_class='compile', dp_workers=1, observed_cpu_cores=1),
                dict(measured, resource_class='q3', dp_workers=8, observed_cpu_cores=7.04)]
        jobs += [dict(jobs[0],state='RUNNING') for _ in range(18)]
        jobs.append(dict(jobs[1],state='STARTING'))
        _, offer = R.decide_slots(p, {}, resources(96,memory,memory), jobs)
        self.assertEqual(offer['occupied_cpu_cores'],26)
        self.assertEqual(R.preparation_readiness_limit(p,offer),70)
        old = dict(offer)
        del old['occupied_cpu_cores']
        self.assertEqual(R.preparation_readiness_limit(p,old),1)
        offer['resources']['remaining_group_memory_bytes']=8*1024**3
        self.assertEqual(R.preparation_readiness_limit(p,offer),4)

    def test_process_cgroup_allocation_bounds_are_not_machine_idle_resources(self):
        with tempfile.TemporaryDirectory()as temporary:
            base=Path(temporary);proc=base/'proc';group=base/'cgroup'
            write(proc/'self/cgroup','0::/scope\n')
            write(proc/'meminfo','MemTotal: 1000000 kB\nMemAvailable: 900000 kB\n')
            write(group/'scope/cpu.max','200000 100000\n')
            write(group/'scope/cpuset.cpus.effective','0-7\n')
            write(group/'scope/memory.max','200000000\n')
            write(group/'scope/memory.current','50000000\n')
            write(group/'memory.max','500000000\n')
            with patch.object(R.os,'cpu_count',return_value=96):
                got=R.resource_snapshot(profile(),proc_root=proc,cgroup_root=group,
                    affinity={0,1,2,3},environ={'SLURM_CPUS_PER_TASK':'3'})
            self.assertEqual(got['machine_cpu_count'],96)
            self.assertEqual(got['allowed_cpu_count'],2)
            self.assertEqual(got['allowed_memory_bytes'],200000000)
            self.assertEqual(got['remaining_group_memory_bytes'],150000000)
            self.assertEqual(got['remaining_group_memory_path'],str(group/'scope'))
            self.assertIn('NONEXCLUSIVE',got['cpu_scope'])
            self.assertTrue(got['observational_only'])

    def test_cpu_not_delegated_and_unreadable_cgroup_are_distinct(self):
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            proc, group = base/'proc', base/'cgroup'
            write(proc/'self/cgroup', '0::/scope\n')
            write(group/'cgroup.controllers', 'cpu memory')
            write(group/'cgroup.subtree_control', 'memory')
            write(group/'scope/memory.max', 'max')
            snapshot = R.resource_snapshot(profile(controller_cpu_reserve=2), proc_root=proc,
                                           cgroup_root=group, affinity=set(range(32)), environ={})
            self.assertTrue(snapshot['allocation_bounds_complete'])
            self.assertEqual(snapshot['allowed_cpu_count'], 30)
            write(group/'cgroup.subtree_control', 'cpu memory')
            snapshot = R.resource_snapshot(profile(), proc_root=proc, cgroup_root=group,
                                           affinity=set(range(32)), environ={})
            self.assertFalse(snapshot['allocation_bounds_complete'])
            self.assertIn('cpu', snapshot['missing_controls'])

    def test_finite_support_does_not_inherit_preparation_or_legacy_peaks(self):
        p = profile(separate_task_resources=True)
        prep = dict(resource_class='preparation:compile:TEST', state='TRANSFERRED',terminal_success=True,
                    dp_workers=1, observed_cpu_cores=32, peak_rss_bytes=10000000)
        finite = dict(resource_class='q3:finite_support', state='TRANSFERRED',terminal_success=True,
                      dp_workers=2, observed_cpu_cores=1.5, peak_rss_bytes=1000000)
        previous = dict(peak_job_cpu_cores=32, peak_job_rss_bytes=12000000)
        facts = feedback(0, 0)
        facts['ready_task_classes'] = ['q3:finite_support']
        state, _ = R.decide_slots(p, previous, resources(cpu=30), [prep, finite], facts)
        facts = dict(facts, usable_results=1, measurement_seconds=10)
        _, report = R.decide_slots(p, state, resources(cpu=30), [prep, finite], facts)
        self.assertEqual(report['capacity'], 2)
        self.assertEqual(report['peak_job_cpu_cores'], 1.5)
        self.assertEqual(report['peak_job_rss_bytes'], 1000000)

    def test_verified_q3_backlog_recovers_from_stale_compile_memory_class(self):
        p = profile(separate_task_resources=True)
        compile_class, q3_class = 'preparation:compile:TEST', 'q3:finite_support'
        heavy = dict(resource_class=compile_class, state='TRANSFERRED',terminal_success=True, peak_rss_bytes=14000000)
        first = dict(feedback(0, 0), ready_jobs=0, capacity_ready_jobs=0)
        state, offer = R.decide_slots(p, dict(task_resource_classes=[compile_class]), resources(), [heavy], first)
        self.assertEqual(offer['capacity'], 0)
        demand = dict(first, capacity_ready_jobs=4, ready_task_classes=[q3_class])
        state, offer = R.decide_slots(p, state, resources(), [heavy], demand)
        self.assertEqual(offer['capacity'], 1)
        self.assertEqual(state['task_resource_peaks'][compile_class]['peak_rss_bytes'], 14000000)
        q3 = dict(resource_class=q3_class, state='TRANSFERRED',terminal_success=True, peak_rss_bytes=1000000)
        demand.update(usable_results=1, measurement_seconds=10)
        _, offer = R.decide_slots(p, state, resources(), [heavy, q3], demand)
        self.assertEqual(offer['capacity'], 2)

    def test_cold_queued_class_cannot_limit_or_consume_a_measured_offer(self):
        p = profile(separate_task_resources=True)
        measured, cold = 'q3:count_dp:known', 'q3:count_dp:new'
        jobs = [dict(resource_class=measured, state='TRANSFERRED',terminal_success=True, peak_rss_bytes=1000000)]
        facts = feedback(0, 0, ready_task_classes=[measured, cold],
                         ready_task_class_order=[measured, cold, measured, measured, measured])
        state, offer = R.decide_slots(p, {}, resources(), jobs, facts)
        state, offer = R.decide_slots(p, state, resources(), jobs,
                                     dict(facts, usable_results=1, measurement_seconds=10))
        self.assertEqual((offer['capacity'], offer['admitted_task_classes']), (2, [measured]))
        cold_first = dict(facts, usable_results=1, measurement_seconds=11,
                          ready_task_class_order=[cold, measured, measured])
        running = dict(jobs[0], state='RUNNING')
        state, offer = R.decide_slots(p, state, resources(), [running], cold_first)
        self.assertEqual((offer['slots'], offer['admitted_task_classes']), (0, [cold]))
        state, offer = R.decide_slots(p, state, resources(), jobs, cold_first)
        self.assertEqual((offer['slots'], offer['admitted_task_classes']), (1, [cold]))
        first_sample = dict(resource_class=cold, state='RUNNING', peak_rss_bytes=2000000)
        state, offer = R.decide_slots(p, state, resources(), jobs + [first_sample], facts)
        self.assertEqual((offer['slots'], offer['isolated_resource_class']), (0, cold))

    def test_v1_cpu_cpuset_and_memory_ancestors_are_honoured(self):
        with tempfile.TemporaryDirectory()as temporary:
            base=Path(temporary);proc=base/'proc';group=base/'cgroup'
            write(proc/'self/cgroup','2:cpu,cpuacct:/scope\n3:cpuset:/scope\n4:memory:/scope\n')
            write(proc/'meminfo','MemTotal: 1000000 kB\nMemAvailable: 900000 kB\n')
            write(group/'cpu,cpuacct/cpu.cfs_quota_us','200000')
            write(group/'cpu,cpuacct/cpu.cfs_period_us','100000')
            write(group/'cpuset/cpuset.cpus','0-3')
            write(group/'memory/memory.limit_in_bytes','128000000')
            write(group/'memory/memory.usage_in_bytes','28000000')
            got=R.resource_snapshot(profile(),proc_root=proc,cgroup_root=group,affinity=set(range(16)),environ={})
            self.assertEqual(got['cgroup_version'],'v1')
            self.assertTrue(got['allocation_bounds_complete'])
            self.assertEqual(got['allowed_cpu_count'],2)
            self.assertEqual(got['allowed_memory_bytes'],128000000)
            self.assertEqual(got['remaining_group_memory_bytes'],100000000)
            self.assertEqual(got['remaining_group_memory_path'],str(group/'memory'))
            (group/'cpu,cpuacct/cpu.cfs_period_us').unlink()
            partial=R.resource_snapshot(profile(),proc_root=proc,cgroup_root=group,affinity=set(range(16)),environ={})
            self.assertFalse(partial['allocation_bounds_complete'])
            self.assertIn('cpu',partial['missing_controls'])
            jobs=[dict(state='TRANSFERRED',terminal_success=True,peak_rss_bytes=1000000)]
            state,_=R.decide_slots(profile(),{},partial,jobs,feedback(0,0),now=0)
            state,offer=R.decide_slots(profile(),state,partial,jobs,feedback(1,10,2),now=10)
            self.assertEqual(offer['capacity'],1)
            self.assertIn('Allocation boundary detection incomplete',' '.join(offer['reasons']))

    def test_hybrid_wsl_uses_v1_cpu_and_memory_limits(self):
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            proc, group = base/'proc', base/'cgroup'
            write(proc/'self/cgroup', '5:memory:/init.scope\n2:cpu:/init.scope\n1:cpuset:/\n0::/init.scope\n')
            write(proc/'meminfo', 'MemTotal: 16000000 kB\nMemAvailable: 12000000 kB\n')
            write(group/'unified/cgroup.controllers', '')
            write(group/'unified/init.scope/cgroup.controllers', '')
            for directory in (group/'cpu', group/'cpu/init.scope'):
                write(directory/'cpu.cfs_quota_us', '-1')
                write(directory/'cpu.cfs_period_us', '100000')
            for directory in (group/'memory', group/'memory/init.scope'):
                write(directory/'memory.limit_in_bytes', '9223372036854771712')
            write(group/'cpuset/cpuset.cpus', '0-15')
            got = R.resource_snapshot(profile(), proc_root=proc, cgroup_root=group,
                                      affinity=set(range(16)), environ={})
            self.assertEqual(got['cgroup_version'], 'hybrid')
            self.assertTrue(got['allocation_bounds_complete'])
            self.assertEqual(got['missing_controls'], [])
            self.assertEqual(got['allowed_cpu_count'], 16)
            self.assertEqual(got['allowed_memory_bytes'], 16000000*1024)
            jobs = [dict(state='TRANSFERRED', terminal_success=True, peak_rss_bytes=1000000000)]
            state, _ = R.decide_slots(profile(), {}, got, jobs, feedback(0, 0), now=0)
            _, offer = R.decide_slots(profile(), state, got, jobs, feedback(1, 10), now=10)
            self.assertEqual(offer['capacity'], 2)
            # A genuinely unreadable v1 boundary must still prohibit expansion.
            (group/'cpu/cpu.cfs_period_us').unlink()
            (group/'cpu/init.scope/cpu.cfs_period_us').unlink()
            incomplete = R.resource_snapshot(profile(), proc_root=proc, cgroup_root=group,
                                             affinity=set(range(16)), environ={})
            self.assertFalse(incomplete['allocation_bounds_complete'])
            self.assertIn('cpu', incomplete['missing_controls'])

    def test_hybrid_split_controllers_preserve_finite_limits(self):
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            proc, group = base/'proc', base/'cgroup'
            write(proc/'self/cgroup', '2:cpu:/scope\n0::/scope\n')
            write(proc/'meminfo', 'MemTotal: 1000000 kB\nMemAvailable: 900000 kB\n')
            write(group/'cpu/cpu.cfs_quota_us', '200000')
            write(group/'cpu/cpu.cfs_period_us', '100000')
            write(group/'unified/cgroup.controllers', 'memory')
            write(group/'unified/scope/memory.max', '128000000')
            write(group/'unified/scope/memory.current', '28000000')
            got = R.resource_snapshot(profile(), proc_root=proc, cgroup_root=group,
                                      affinity=set(range(16)), environ={})
            self.assertTrue(got['allocation_bounds_complete'])
            self.assertEqual(got['allowed_cpu_count'], 2)
            self.assertEqual(got['allowed_memory_bytes'], 128000000)
            self.assertEqual(got['remaining_group_memory_bytes'], 100000000)

    def test_owned_tree_reads_only_explicit_supervisor_and_children(self):
        with tempfile.TemporaryDirectory()as temporary:
            base=Path(temporary)
            for pid,rss,child in ((11,20,'12'),(12,30,'')):
                write(base/str(pid)/'status','VmRSS: '+str(rss)+' kB\nVmHWM: '+str(rss+10)+' kB\n')
                values=['R']+['0']*20;values[11]='10';values[12]='20';values[13]='5';values[14]='5'
                write(base/str(pid)/'stat',str(pid)+' (owned process) '+' '.join(values))
                write(base/str(pid)/'task'/str(pid)/'children',child)
            got=R.owned_tree_sample(11,proc_root=base)
            self.assertEqual(got['rss_bytes'],50*1024)
            self.assertEqual(got['rss_high_water_sum_bytes'],70*1024)
            self.assertAlmostEqual(got['cpu_seconds'],80/R.os.sysconf('SC_CLK_TCK'))
            self.assertEqual(got['sampled_pids'],2)
            self.assertGreater(got['cpu_seconds'],0)

    def test_cold_trial_measured_improvement_revert_and_drain(self):
        p=profile();jobs=[dict(state='TRANSFERRED',terminal_success=True,peak_rss_bytes=1000000,dp_workers=2)]
        state,offer=R.decide_slots(p,{},resources(),[],feedback(0,0),now=0)
        self.assertEqual(offer['capacity'],1)
        state,offer=R.decide_slots(p,state,resources(),jobs,feedback(1,10,10),now=10)
        self.assertEqual(offer['capacity'],2)
        self.assertEqual(offer['stage'],'RESOURCE_BOUNDED_EXPLORATORY_TRIAL')
        state,offer=R.decide_slots(p,state,resources(),jobs,feedback(2,15,14),now=15)
        self.assertEqual(offer['capacity'],2)
        self.assertEqual(offer['stage'],'MEASURED_THROUGHPUT_AND_WAIT')
        state,offer=R.decide_slots(p,state,resources(),jobs,feedback(3,20,18),now=20)
        self.assertEqual(offer['capacity'],3)
        state,offer=R.decide_slots(p,state,resources(),jobs,feedback(4,40,40),now=40)
        self.assertEqual(offer['capacity'],2)
        self.assertEqual(offer['stage'],'MEASURED_TRIAL_REVERT_DRAIN')
        running=[dict(state='RUNNING',peak_rss_bytes=1000000,dp_workers=2)]*2
        state,offer=R.decide_slots(p,state,resources(cpu=1),running,feedback(4,41,41),now=41)
        self.assertEqual(offer['capacity'],1)
        self.assertEqual(offer['slots'],0)
        self.assertTrue(offer['running_jobs_may_exceed_reduced_capacity'])

    def test_equal_trial_is_not_improvement_and_polling_does_not_inflate_rate(self):
        p=profile();jobs=[dict(state='TRANSFERRED',terminal_success=True,peak_rss_bytes=1000000)]
        state,_=R.decide_slots(p,{},resources(),jobs,feedback(0,0),now=0)
        for second in (1,2,30,99):
            state,_=R.decide_slots(p,state,resources(),jobs,feedback(0,second),now=second)
        state,offer=R.decide_slots(p,state,resources(),jobs,feedback(1,100,10),now=100)
        self.assertEqual(state['trial']['rate'],.01)
        state,offer=R.decide_slots(p,state,resources(),jobs,feedback(2,200,20),now=200)
        self.assertEqual(offer['capacity'],1)
        self.assertEqual(offer['stage'],'MEASURED_TRIAL_REVERT_DRAIN')

    def test_unknown_holds_slot_but_validated_completion_releases_cpu(self):
        _,offer=R.decide_slots(profile(),{},resources(),[dict(state='UNKNOWN')])
        self.assertEqual(offer['slots'],0)
        _,offer=R.decide_slots(profile(),{},resources(),[dict(state='COMPLETED_PENDING_TRANSFER')])
        self.assertEqual(offer['slots'],1)
        _,offer=R.decide_slots(dict(slots=3),{},resources(cpu=1),[dict(state='RUNNING')])
        self.assertEqual(offer['capacity'],3)
        self.assertEqual(offer['slots'],2)
        self.assertEqual(offer['stage'],'EXPLICIT_FIXED_PROFILE')

    def test_measured_class_offer_uses_spare_cpu_without_charging_light_work_at_heavy_peak(self):
        p = profile(separate_task_resources=True, pack_measured_task_classes=True)
        light = dict(resource_class='light', observed_cpu_cores=4, peak_rss_bytes=1_000_000)
        heavy = dict(resource_class='heavy', observed_cpu_cores=31, peak_rss_bytes=4_000_000)
        jobs = [dict(light, state='RUNNING'), dict(heavy, state='TRANSFERRED',terminal_success=True), dict(light, state='TRANSFERRED',terminal_success=True)]
        order = feedback(0, 1, ready_task_class_order=['heavy'] + ['light']*12)
        _, offer = R.decide_slots(p, {}, resources(cpu=30), jobs, order)
        self.assertEqual(offer['admitted_task_classes'], ['light'])
        self.assertEqual(offer['slots'], 6)
        self.assertEqual(offer['capacity'], 7)
        jobs[1]['state'] = 'RUNNING'
        _, offer = R.decide_slots(p, {}, resources(cpu=30), jobs, order)
        self.assertEqual(offer['slots'], 0)

    def test_mixed_measured_offer_charges_per_class_and_legacy_offer_is_unchanged(self):
        p = profile(separate_task_resources=True, pack_measured_task_classes=True)
        jobs = [dict(resource_class='heavy',state='TRANSFERRED',terminal_success=True,dp_workers=5,peak_rss_bytes=2_000_000),
                dict(resource_class='light',state='TRANSFERRED',terminal_success=True,dp_workers=2,peak_rss_bytes=1_000_000)]
        demand = feedback(0,1,ready_task_class_order=['heavy']+['light']*9)
        _, legacy = R.decide_slots(p,{},resources(cpu=9),jobs,demand)
        self.assertEqual((legacy['slots'],legacy['admitted_task_classes']),(1,['heavy']))
        self.assertNotIn('admitted_task_class_slots',legacy)
        _, mixed = R.decide_slots(p,{},resources(cpu=9),jobs,dict(demand,mixed_task_class_quotas=True))
        self.assertEqual(mixed['admitted_task_class_slots'],{'heavy':1,'light':2})
        self.assertEqual(mixed['slots'],3)

    def test_declared_trial_can_pack_with_measured_without_fabricating_rss(self):
        p=profile(separate_task_resources=True,pack_measured_task_classes=True)
        jobs=[dict(resource_class='measured',state='TRANSFERRED',terminal_success=True,dp_workers=2,peak_rss_bytes=1000000)]
        demand=feedback(0,1,ready_task_class_order=['declared','measured'],mixed_task_class_quotas=True,
                        declared_task_class_resources={'declared':{'memory_bytes':1000000,'cpu':2}})
        state,offer=R.decide_slots(p,{},resources(cpu=8),jobs,demand)
        self.assertEqual(offer['admitted_task_class_slots'],{'declared':1,'measured':1})
        self.assertEqual(offer['declared_trial_classes'],['declared'])
        self.assertNotIn('declared',state['task_resource_peaks'])

    def test_blocked_measured_class_does_not_hide_a_cold_class_on_an_idle_host(self):
        p = profile(separate_task_resources=True, pack_measured_task_classes=True)
        heavy = dict(resource_class='compile', state='TRANSFERRED',terminal_success=True, peak_rss_bytes=20_000_000)
        cold = dict(resource_class='q3', state='RUNNING', peak_rss_bytes=1_000_000)
        demand = feedback(0, 0, ready_task_class_order=['compile', 'q3', 'q3'])
        state, offer = R.decide_slots(p, {}, resources(), [heavy], demand)
        self.assertEqual((offer['slots'], offer['admitted_task_classes']), (1, ['q3']))
        self.assertEqual(offer['isolated_resource_class'], 'q3')
        _, offer = R.decide_slots(p, state, resources(), [heavy, cold], demand)
        self.assertEqual(offer['slots'], 0)

    def test_mailbox_feedback_persists_and_resume_keeps_slot_state(self):
        with tempfile.TemporaryDirectory()as temporary:
            p=dict(profile(),root=str(ROOT),interpreter=sys.executable,route_views={},work_dir=temporary)
            with patch.object(R,'resource_snapshot',return_value=resources()):
                first=W.mailbox(p,'resources',dict(capacity_feedback=feedback(0,0)))
                second=W.mailbox(p,'status')
            self.assertEqual(first['capacity'],1)
            self.assertEqual(second['capacity'],1)
            self.assertTrue((Path(temporary)/'SLOT_STATE.json').exists())
            self.assertEqual(json.loads((Path(temporary)/'CAPACITY_FEEDBACK.json').read_text())['usable_results'],0)
            self.assertFalse(list(Path(temporary).glob('*/*/ASSIGNMENT.json')))


class DiscoveryTests(unittest.TestCase):
    def relay(self,base,workers):
        config=base/'relay.json';write(config,json.dumps(dict(state_directory=str(base/'state'),
            controller={},workers=workers,external_tunnel=True,poll_seconds=.02)))
        return Relay.Relay(config)

    def test_storage_sampling_does_not_wait_on_mailbox_status(self):
        import threading
        with tempfile.TemporaryDirectory() as temporary:
            worker={'host_id':'fixture'};relay=self.relay(Path(temporary),[worker]);release=threading.Event();started=threading.Event();calls=[]
            def remote(_worker,action,payload):
                calls.append((action,payload))
                if action=='storage-sample':
                    started.set(); release.wait(3); return {'ok':True},0
                return {'host_id':'fixture','storage_async_supported':True},0
            try:
                with patch.object(relay,'remote',side_effect=remote):
                    relay._mailbox_status(worker)
                    relay._mailbox_status(worker)
                    self.assertTrue(started.wait(1))
                    self.assertFalse(relay.storage_futures['fixture'].done())
                    self.assertTrue([p for action,p in calls if action=='status'][-1]['cached_storage'])
            finally:
                release.set()
                if relay.storage_pool:relay.storage_pool.shutdown(wait=True)

    def test_expired_high_water_sample_is_refreshed_before_reporting_slots(self):
        # The old mailbox loop could always read the five-second-old sample
        # just before the next asynchronous measurement completed.
        for used, accepting in ((46, True), (50, False)):
            with self.subTest(used=used), tempfile.TemporaryDirectory() as temporary:
                relay = self.relay(Path(temporary), [{'host_id':'fixture'}])
                worker = relay.config['workers'][0]
                relay.storage_supported.add('fixture')
                calls=[]
                def remote(_worker, action, payload):
                    calls.append(action)
                    if action=='storage-sample':
                        return {'storage': {'used_bytes':used, 'accepting_new_jobs':accepting}}, .1
                    self.assertTrue(payload['cached_storage'])
                    stale=calls.count('status') == 1
                    reason='STORAGE_MEASUREMENT_PENDING' if stale else (None if accepting else 'STORAGE_LIMIT_REACHED')
                    return {'host_id':'fixture','storage_async_supported':True,
                            'slots':int(accepting and not stale),
                            'resource_report':{'storage':{'reason':reason}}}, .1
                try:
                    with patch.object(relay,'remote',side_effect=remote):
                        status, _ = relay._mailbox_status(worker)
                    self.assertEqual(calls.count('storage-sample'),1)
                    self.assertEqual(calls.count('status'),2)
                    self.assertEqual(status['slots'],int(accepting))
                finally:
                    if relay.storage_pool:relay.storage_pool.shutdown(wait=True)

    def test_pending_storage_measurement_never_manufactures_an_offer(self):
        from concurrent.futures import Future
        with tempfile.TemporaryDirectory() as temporary:
            relay=self.relay(Path(temporary),[{'host_id':'fixture'}]);worker=relay.config['workers'][0]
            relay.storage_supported.add('fixture')
            pending=Future();relay.storage_futures['fixture']=pending
            status={'host_id':'fixture','storage_async_supported':True,'slots':0,
                    'resource_report':{'storage':{'reason':'STORAGE_MEASUREMENT_PENDING'}}}
            with patch.object(relay,'remote',return_value=(status,.1)) as remote:
                result,_=relay._mailbox_status(worker)
            self.assertEqual(result['slots'],0)
            self.assertEqual(remote.call_count,1)
            self.assertFalse(pending.done())

    def test_all_ready_host_offers_precede_claims_even_when_wsl_listed_first(self):
        with tempfile.TemporaryDirectory()as temporary:
            workers=[dict(host_id='wsl',transport='wsl'),dict(host_id='a'),dict(host_id='b')]
            relay=self.relay(Path(temporary),workers);calls=[]
            def remote(worker,action,value=None):
                self.assertEqual(action,'status')
                return dict(host_id=worker['host_id'],slots=1,capacity=1,source_sha='ARTIFICIAL',attempts=[],cached_prefixes=[]),0
            def post(path,value):
                calls.append((value['host_id'],value.get('observe_only',False)))
                return dict(assignments=[])
            with patch.object(relay,'remote',side_effect=remote),patch.object(relay,'post',side_effect=post):
                relay.cycle()
            relay.discovery_pool.shutdown(wait=True)
            first_claim=next(i for i,(_,observe)in enumerate(calls)if not observe)
            self.assertEqual({h for h,observe in calls[:first_claim]if observe},{'a','b','wsl'})
            self.assertEqual([h for h,observe in calls if not observe],['a','b','wsl'])

    def test_unresponsive_preferred_host_does_not_block_wsl_or_duplicate_status(self):
        with tempfile.TemporaryDirectory()as temporary:
            workers=[dict(host_id='missing'),dict(host_id='wsl',transport='wsl')]
            relay=self.relay(Path(temporary),workers);gate=threading.Event();calls=[];statuses=[]
            def remote(worker,action,value=None):
                statuses.append(worker['host_id'])
                if worker['host_id']=='missing':gate.wait(2)
                return dict(host_id=worker['host_id'],slots=1,capacity=1,source_sha='ARTIFICIAL',attempts=[],cached_prefixes=[]),0
            def post(path,value):
                calls.append((value['host_id'],value.get('observe_only',False)))
                return dict(assignments=[])
            try:
                with patch.object(relay,'remote',side_effect=remote),patch.object(relay,'post',side_effect=post):
                    started=time.monotonic();relay.cycle()
                    self.assertLess(time.monotonic()-started,.3)
                    self.assertIn(('wsl',False),calls)
                    relay.cycle()
                    self.assertEqual(statuses.count('missing'),1)
                    gate.set();relay.discovery_pool.shutdown(wait=True)
            finally:
                gate.set()
                relay.discovery_pool.shutdown(wait=True)

    def test_slow_preferred_ack_does_not_block_wsl_delivery_or_repeat_ack(self):
        with tempfile.TemporaryDirectory()as temporary:
            workers=[dict(host_id='preferred'),dict(host_id='wsl',transport='wsl')]
            relay=self.relay(Path(temporary),workers)
            gate=threading.Event();ack_started=threading.Event();wsl_polled=threading.Event();acks=[]
            def remote(worker,action,value=None):
                if action=='ack':
                    self.assertEqual(worker['host_id'],'preferred')
                    acks.append(value)
                    ack_started.set();gate.wait(2)
                    return dict(ok=True),0
                self.assertEqual(action,'status')
                attempts=[]
                if worker['host_id']=='preferred':
                    attempts=[dict(job_id='ARTIFICIAL',attempt_id='attempt',state='COMPLETED_PENDING_TRANSFER',request_sha256='hash',files={})]
                return dict(host_id=worker['host_id'],slots=1,capacity=1,source_sha='ARTIFICIAL',attempts=attempts,cached_prefixes=[]),0
            def post(path,value):
                if path=='/v1/poll':
                    if value['host_id']=='wsl' and not value.get('observe_only'):wsl_polled.set()
                    return dict(assignments=[])
                return dict(ok=True)
            try:
                with patch.object(relay,'remote',side_effect=remote),patch.object(relay,'post',side_effect=post):
                    started=time.monotonic();relay.cycle()
                    self.assertLess(time.monotonic()-started,.3)
                    self.assertTrue(ack_started.wait(.3))
                    self.assertTrue(wsl_polled.wait(.3),'Blocked preferred ACK prevented independent WSL poll')
                    relay.cycle()
                    self.assertEqual(len(acks),1)
                    self.assertEqual(len(relay.pending_recoveries['preferred']),1)
            finally:
                gate.set();relay.discovery_pool.shutdown(wait=True);relay.recovery_pool.shutdown(wait=True)


if __name__=='__main__':unittest.main()


def test_hchain_q3_cpu_policy_is_class_specific_and_retains_larger_footprint():
    from trottertracks.rpe_host_profiles import select_host_profile
    from trottertracks.rpe_pbs_worker import request_cpu_footprint
    base=dict(host_id='test',dp_workers=7,task_cpu_count=8,
              q3_cpu_policy=dict(from_dp_workers=7,classes={'FULL_PF:4':4}))
    req=dict(method='FULL_PF',route=dict(kind='hchain_scoped_q3',view_commit='fixed'),N_X=[8],N_Y=[8])
    chosen=select_host_profile(base,dict(request=req))
    assert (chosen['dp_workers'],chosen['task_cpu_count'])==(3,4)
    assert request_cpu_footprint(base,req)==4
    assert 'q3_cpu_policy' not in chosen
    assert select_host_profile(chosen,dict(request=req))==chosen
    large=dict(req,N_X=[16],N_Y=[16])
    assert request_cpu_footprint(base,large)==8
    assert request_cpu_footprint(base,dict(req,method='PR_DF'))==8
    pf = dict(req, route=dict(kind='pf_b_pf6', view_commit='fixed-h4'))
    assert request_cpu_footprint(base,pf)==8  # H6 policy never affects H4 implicitly.
    h4 = dict(base, q3_cpu_policy=dict(from_dp_workers=7, classes={'FULL_PF:4':4},
                                     route_kinds=['pf_b_pf6']))
    assert request_cpu_footprint(h4,pf)==4
    assert request_cpu_footprint(h4,req)==8
    assert select_host_profile(h4,dict(request=pf))['dp_workers']==3


def test_hchain_smaller_worker_inherits_conservative_memory_peak():
    from trottertracks.rpe_q3_resources import seed_reduced_q3_cpu_classes
    old='q3:count_dp:FULL_PF:fixed::7:26:4'
    new='q3:count_dp:FULL_PF:fixed::3:26:4'
    peaks={old:dict(peak_rss_bytes=100,dp_workers=8,observed_cpu_cores=3.5)}
    seed_reduced_q3_cpu_classes(peaks,dict(from_dp_workers=7,classes={'FULL_PF:4':4}))
    assert peaks[new]==dict(peak_rss_bytes=100,dp_workers=4,observed_cpu_cores=3.5)
    assert peaks[old]['dp_workers']==8
    peaks[new]['peak_rss_bytes']=200
    seed_reduced_q3_cpu_classes(peaks,dict(from_dp_workers=7,classes={'FULL_PF:4':4}))
    assert peaks[new]['peak_rss_bytes']==200


def test_policy_packs_24_small_jobs_into_96_cpus_with_old_larger_worker_sample():
    old='q3:count_dp:PR_DF:fixed::7:26:4'
    new='q3:count_dp:PR_DF:fixed::3:26:4'
    p=dict(profile(separate_task_resources=True,pack_measured_task_classes=True,max_slots=96),
           dp_workers=7,task_cpu_count=8,q3_cpu_policy=dict(from_dp_workers=7,classes={'PR_DF:4':4}))
    state=dict(task_resource_peaks={old:dict(peak_rss_bytes=1024**3,dp_workers=8,observed_cpu_cores=3.5)})
    f=feedback(1,10,capacity_ready_jobs=32,ready_task_classes=[new],ready_task_class_order=[new]*32)
    _,offer=R.decide_slots(p,state,resources(cpu=96,memory=350*1024**3,free=350*1024**3),[],f)
    assert offer['capacity']==24 and offer['slots']==24
    assert offer['stage']=='MEASURED_TASK_HEADROOM'


def test_fractional_cpu_load_is_summed_not_rounded_per_preparation():
    kind = 'preparation:signal:HCHAIN_SCOPED:fixed:1::'
    p = profile(separate_task_resources=True, pack_measured_task_classes=True, max_slots=96)
    state = dict(task_resource_peaks={kind:dict(peak_rss_bytes=1024**3, dp_workers=1,
                                              observed_cpu_cores=1.005)})
    f = feedback(1, 10, ready_task_classes=[kind], ready_task_class_order=[kind]*100,
                 mixed_task_class_quotas=True)
    _, offer = R.decide_slots(p, state, resources(cpu=96, memory=350*1024**3, free=350*1024**3), [], f)
    assert offer['slots'] == 95
    assert offer['admitted_task_class_slots'] == {kind:95}
    assert 95 * 1.005 <= 96 < 96 * 1.005
    # An explicit, genuinely multi-core footprint is still charged in full.
    state['task_resource_peaks'][kind]['dp_workers'] = 2
    _, offer = R.decide_slots(p, state, resources(cpu=96, memory=350*1024**3, free=350*1024**3), [], f)
    assert offer['slots'] == 48


def test_hchain_cold_stage_trial_packs_once_and_does_not_become_a_measured_peak():
    signal = 'preparation:signal:HCHAIN_SCOPED:fixed:1::'
    compile = 'preparation:compile:HCHAIN_SCOPED:fixed:1::'
    audit = 'preparation:audit:HCHAIN_SCOPED:fixed:1::'
    p = profile(separate_task_resources=True, pack_measured_task_classes=True,
                mixed_cold_preparation_trials=True, preparation_trial_memory_bytes=2_000_000)
    state = dict(task_resource_peaks={signal:dict(peak_rss_bytes=1_000_000, dp_workers=1)})
    jobs = [dict(state='RUNNING',resource_class=signal,current_rss_bytes=1_000_000,dp_workers=1)]*3
    demand = feedback(1, 10, ready_task_class_order=[compile]*10+[signal]*10,
                      mixed_task_class_quotas=True)
    state, offer = R.decide_slots(p, state, resources(cpu=8, memory=24_000_000, free=21_000_000), jobs, demand, now=1)
    assert offer['admitted_task_class_slots'] == {compile:1, signal:4}
    assert offer['cold_preparation_trial_classes'] == [compile]
    assert compile not in state['task_resource_peaks']
    # The running provisional measurement retains its reservation even if
    # another cold class becomes first in the queue; neither is measured yet.
    jobs.append(dict(state='RUNNING', resource_class=compile, current_rss_bytes=2_000_000,
                     peak_rss_bytes=2_000_000, dp_workers=1))
    demand['ready_task_class_order'] = [audit]*10+[compile]*10+[signal]*10
    state, offer = R.decide_slots(p, state, resources(cpu=8, memory=24_000_000, free=19_000_000), jobs, demand, now=80)
    assert offer['admitted_task_class_slots'] == {signal:4}
    assert not set((compile,audit)) & state['task_resource_peaks'].keys()
    assert 'isolated_resource_class' not in offer
    jobs[-1].update(state='TRANSFERRED',terminal_success=True,peak_rss_bytes=2_000_000)
    state, offer = R.decide_slots(p, state, resources(cpu=8, memory=24_000_000, free=21_000_000), jobs, demand, now=81)
    assert state['task_resource_peaks'][compile]['peak_rss_bytes'] == 2_000_000
    assert offer['admitted_task_class_slots'][audit] == 1


def test_cold_preparation_trial_waits_for_one_memory_reservation_not_whole_node():
    signal = 'preparation:signal:HCHAIN_SCOPED:fixed:1::'
    compile = 'preparation:compile:HCHAIN_SCOPED:fixed:1::'
    p = profile(separate_task_resources=True, pack_measured_task_classes=True,
                mixed_cold_preparation_trials=True, preparation_trial_memory_bytes=4_000_000)
    state = dict(task_resource_peaks={signal:dict(peak_rss_bytes=1_000_000,dp_workers=1)})
    jobs = [dict(state='RUNNING',resource_class=signal,current_rss_bytes=1_000_000,dp_workers=1)]*6
    demand = feedback(1,10,ready_task_class_order=[compile]+[signal]*10,mixed_task_class_quotas=True)
    state, offer = R.decide_slots(p,state,resources(cpu=8,memory=12_000_000,free=6_000_000),jobs,demand,now=1)
    assert offer['slots'] == 0 and offer['capacity'] == 6
    # Only two of six tasks must end to make the 6 MB trial reservation fit.
    state, offer = R.decide_slots(p,state,resources(cpu=8,memory=12_000_000,free=8_000_000),jobs[:4],demand,now=2)
    assert offer['admitted_task_class_slots'] == {compile:1}
    assert offer['capacity'] == 5
    # Unrelated provider/runtime samples are not an estimate for a new class.
    state, offer = R.decide_slots(p,{},resources(cpu=8),[],demand,now=1)
    assert offer['isolated_resource_class'] == compile and offer['slots'] == 1


def test_unsuccessful_provisional_stage_trial_falls_back_to_isolated_measurement():
    signal='preparation:signal:HCHAIN_SCOPED:fixed:1::'
    compile='preparation:compile:HCHAIN_SCOPED:fixed:1::'
    p=profile(separate_task_resources=True,pack_measured_task_classes=True,
              mixed_cold_preparation_trials=True,preparation_trial_memory_bytes=2_000_000)
    state=dict(task_resource_peaks={signal:dict(peak_rss_bytes=1_000_000,dp_workers=1)})
    demand=feedback(1,10,ready_task_class_order=[compile]*4+[signal]*4,mixed_task_class_quotas=True)
    trial=dict(state='RUNNING',resource_class=compile,dp_workers=1,peak_rss_bytes=2_000_000)
    state,offer=R.decide_slots(p,state,resources(),[trial],demand,now=1)
    assert state['cold_preparation_trial_active']==compile
    assert 'isolated_resource_class' not in offer
    state,offer=R.decide_slots(p,state,resources(),[],demand,now=2)
    assert offer['isolated_resource_class']==compile and offer['slots']==1
    assert compile not in state['task_resource_peaks']
    trial.update(state='TRANSFERRED',terminal_success=True)
    state,offer=R.decide_slots(p,state,resources(),[trial],demand,now=3)
    assert state['cold_preparation_trial_fallback']==[]
    assert state['task_resource_peaks'][compile]['peak_rss_bytes']==2_000_000


def test_forecast_index_matches_scan_and_does_not_share_mutable_results():
    from unittest.mock import patch
    target = dict(family='PF_STEP_COUNT_V1', shape=['H4','FULL'], provider='PF_COMPILE',
                  stage='compile', source='fixed', parallel_axes=False,
                  peak_units=10, total_units=20, path_units=20, axis_jobs=2)
    samples = [dict(workload=target, cpu_count=2, peak_rss_bytes=1000,
                    completed=True, elapsed_seconds=5, host='local'),
               dict(workload=dict(target, source='other'), cpu_count=2, peak_rss_bytes=999999)]
    request = {'preparation':{}}
    with patch.object(R, 'preparation_workload', return_value=target):
        expected = R.preparation_forecast(request, samples, cpu_count=2, host='local')
        index = R.PreparationForecastIndex(samples)
        assert index.forecast(request, cpu_count=2, host='local') == expected
        index.forecast(request, cpu_count=2, host='local').clear()
        assert index.forecast(request, cpu_count=2, host='local') == expected
        assert index.group_caches[R._forecast_group(target)].cache_info().hits == 2


def test_cold_fallback_reduction_requires_completed_matching_host_and_scale():
    from unittest.mock import patch
    target = dict(family='PF_STEP_COUNT_V1', shape=['H4','FULL'], provider='PF_COMPILE',
                  stage='compile', source='fixed', parallel_axes=False,
                  peak_units=10, total_units=20, path_units=20, axis_jobs=2)
    sample = dict(workload=target, cpu_count=2, peak_rss_bytes=1000, completed=True, host='local')
    with patch.object(R, 'preparation_workload', return_value=target):
        estimate = lambda rows: R.comparable_preparation_memory({}, rows, cpu_count=2, host='local')
        assert estimate([sample]) == 1500
        assert estimate([dict(sample, completed=False)]) is None
        assert estimate([dict(sample, host='other')]) is None
        assert estimate([dict(sample, workload=dict(target, total_units=10))]) is None
        assert R.comparable_preparation_memory({}, [sample], cpu_count=2, host='local', runtime_sha256='fixed') is None
        assert R.comparable_preparation_memory({}, [dict(sample,runtime_profile_sha256='fixed')],
                                               cpu_count=2, host='local', runtime_sha256='fixed') == 1500


def test_comparable_q3_reservations_pack_without_persisting_inferred_measurement():
    measured='q3:count_dp:FULL_PF:fixed::3:26:8'
    pending='q3:count_dp:FULL_PF:fixed::3:26:7'
    larger='q3:count_dp:FULL_PF:fixed::3:26:9'
    foreign='q3:count_dp:FULL_PF:other::3:26:7'
    initial=dict(task_resource_peaks={measured:dict(peak_rss_bytes=1024**3,dp_workers=4,observed_cpu_cores=3)})
    p=dict(profile(separate_task_resources=True,pack_measured_task_classes=True,max_slots=96),dp_workers=3)
    f=feedback(1,10,capacity_ready_jobs=16,ready_task_classes=[pending],ready_task_class_order=[pending]*16)
    saved,offer=R.decide_slots(p,initial,resources(cpu=96,memory=350*1024**3,free=350*1024**3),[],f)
    assert offer['slots']>1 and offer['comparable_trial_classes']==[pending]
    assert pending not in saved['task_resource_peaks']
    assert not R.comparable_q3_class_reservations(initial['task_resource_peaks'],[larger,foreign])


def test_owned_cpu_baseline_skips_reaping_race_and_recovers():
    from trottertracks.rpe_q3_resources import owned_cpu_observation
    stamp=lambda t:{'clock_id':'clock','monotonic':t}
    first=owned_cpu_observation({'cpu_seconds':12,'cpu_sample_consistent':True},{},stamp(10))
    invalid=owned_cpu_observation({'cpu_seconds':100,'cpu_sample_consistent':False},first,stamp(11))
    assert invalid==first
    last=owned_cpu_observation({'cpu_seconds':16,'cpu_sample_consistent':True},invalid,stamp(12))
    assert last['observed_cpu_cores']==2


def test_provisional_q3_does_not_become_measured_from_running_rss():
    gib=1024**3
    source='q3:count_dp:PR_DF:v:a:1:26:16'
    pending='q3:count_dp:PR_DF:v:a:1:26:15'
    p=profile(separate_task_resources=True,pack_measured_task_classes=True)
    facts=feedback(0,1,ready_task_classes=[pending],ready_task_class_order=[pending]*30,
                   mixed_task_class_quotas=True)
    measured=dict(task_resource_peaks={source:dict(peak_rss_bytes=20*gib,dp_workers=1)})
    env=resources(cpu=96,memory=350*gib,free=350*gib)
    state,first=R.decide_slots(p,measured,env,[],facts,now=1)
    assert first['slots']==11
    active=[dict(resource_class=pending,state='RUNNING',peak_rss_bytes=200*1024**2,
                 current_rss_bytes=200*1024**2,dp_workers=1) for _ in range(11)]
    state,second=R.decide_slots(p,state,env,active,facts,now=2)
    assert second['slots']==0
    assert pending not in state['task_resource_peaks']
    assert pending in second['comparable_trial_classes']
    final=dict(active[0],state='TRANSFERRED',terminal_success=True,peak_rss_bytes=21*gib)
    state,_=R.decide_slots(p,state,env,[final],facts,now=3)
    assert state['task_resource_peaks'][pending]['peak_rss_bytes']==21*gib


def test_packing_accounts_for_reserved_growth_in_available_memory():
    p=profile(separate_task_resources=True,pack_measured_task_classes=True)
    kind='q3:count_dp:fixture';gib=1024**3
    previous=dict(task_resource_peaks={kind:dict(peak_rss_bytes=4*gib,dp_workers=1)})
    active=[dict(resource_class=kind,state='RUNNING',peak_rss_bytes=gib,current_rss_bytes=gib,dp_workers=1)]
    f=feedback(0,1,ready_task_classes=[kind],ready_task_class_order=[kind]*10,mixed_task_class_quotas=True)
    _,offer=R.decide_slots(p,previous,resources(cpu=16,memory=32*gib,free=10*gib),active,f,now=1)
    assert offer['slots']==0  # 10 GiB available, less 5 GiB still reserved for growth.


def test_pack_cold_head_eventually_drains_other_classes_without_signalling():
    p=profile(separate_task_resources=True,pack_measured_task_classes=True,cold_class_drain_seconds=5)
    known='q3:measured';cold='q3:cold'
    previous=dict(task_resource_peaks={known:dict(peak_rss_bytes=1000000,dp_workers=1)})
    active=[dict(resource_class=known,state='RUNNING',peak_rss_bytes=1000000,current_rss_bytes=1000000)]
    f=feedback(0,1,ready_task_classes=[cold,known],ready_task_class_order=[cold,known,known])
    state,offer=R.decide_slots(p,previous,resources(),active,f,now=1)
    assert offer['slots']>0
    state,offer=R.decide_slots(p,state,resources(),active,f,now=7)
    assert offer['slots']==0 and offer['isolated_resource_class']==cold
    _,offer=R.decide_slots(p,state,resources(),[],f,now=8)
    assert offer['slots']==1 and offer['isolated_resource_class']==cold


def test_cold_q3_wait_survives_rotating_readiness_proofs():
    p = profile(separate_task_resources=True, pack_measured_task_classes=True, cold_class_drain_seconds=30)
    prep = 'preparation:audit:HCHAIN_SCOPED:fixed:2'
    full = 'q3:count_dp:FULL_PF:fixture'
    truncated = 'q3:count_dp:TRUNCATED_PF:fixture'
    peak = dict(peak_rss_bytes=1_000_000, dp_workers=2)
    state = dict(task_resource_peaks={prep: peak})
    active = [dict(peak, resource_class=prep, state='RUNNING')]
    base = feedback(0, 1, ready_task_class_order=[prep, prep, full, truncated], mixed_task_class_quotas=True)

    for now, head in ((1, full), (12, truncated), (33, None)):
        state, offer = R.decide_slots(p, state, resources(), active, dict(base, q3_headroom_class=head), now=now)
        assert 'isolated_resource_class' not in offer
        assert offer['slots'] > 0

    state, offer = R.decide_slots(p, state, resources(), active, dict(base, q3_headroom_class=full), now=34)
    assert offer['slots'] == 0 and offer['isolated_resource_class'] == full
    _, offer = R.decide_slots(p, state, resources(), [], dict(base, q3_headroom_class=full), now=35)
    assert offer['slots'] == 1 and offer['isolated_resource_class'] == full


def test_legacy_running_peak_is_not_inherited_as_terminal_measurement():
    p=profile(separate_task_resources=True,pack_measured_task_classes=True)
    kind='q3:count_dp:PR_DF:v:a:1:26:15'
    previous=dict(schema='RPE_Q3_SLOT_STATE_V1',task_resource_peaks={kind:{'peak_rss_bytes':200}})
    f=feedback(0,1,ready_task_classes=[kind],ready_task_class_order=[kind]*10)
    state,offer=R.decide_slots(p,previous,resources(),[],f,now=1)
    assert kind not in state['task_resource_peaks'] and offer['slots']==1


def test_cross_release_resource_seed_requires_declared_compatible_sources():
    a='q3:count_dp:PR_DF:old:old:2:26:16';b='q3:count_dp:PR_DF:new:new:2:26:15'
    measured={a:dict(peak_rss_bytes=123456,dp_workers=2)}
    assert not R.comparable_q3_class_reservations(measured,[b])
    assert R.comparable_q3_class_reservations(measured,[b],
        compatible_sources=[{'from':['old','old'],'to':['new','new']}])[b]['peak_rss_bytes']==123456


def test_failed_terminal_samples_do_not_establish_measured_class():
    kind='q3:count_dp:PR_DF:source:view:1:26:15'
    p=profile(separate_task_resources=True,pack_measured_task_classes=True)
    f=feedback(0,1,ready_task_classes=[kind],ready_task_class_order=[kind]*10)
    jobs=[dict(resource_class=kind,state='TRANSFERRED',terminal_success=False,peak_rss_bytes=1000000,dp_workers=1),
          dict(resource_class=kind,state='EXITED',peak_rss_bytes=1000000,dp_workers=1)]
    state,offer=R.decide_slots(p,{},resources(),jobs,f,now=1)
    assert kind not in state['task_resource_peaks'] and offer['slots']==1
    jobs[0]['terminal_success']=True
    state,_=R.decide_slots(p,state,resources(),jobs,f,now=2)
    assert state['task_resource_peaks'][kind]['peak_rss_bytes']==1000000


def test_cross_release_cold_trial_runs_alongside_measured_work_until_it_exceeds_the_estimate():
    old='q3:count_dp:PR_DF:old:old:1:26:16';new='q3:count_dp:PR_DF:new:new:1:26:15'
    p=profile(separate_task_resources=True,pack_measured_task_classes=True)
    prior=dict(task_resource_peaks={old:dict(peak_rss_bytes=1000000,dp_workers=1)})
    active=[dict(resource_class=old,state='RUNNING',peak_rss_bytes=1000000,current_rss_bytes=1000000,dp_workers=1)]
    f=feedback(0,1,ready_task_classes=[new],ready_task_class_order=[new]*10,mixed_task_class_quotas=True)
    state,offer=R.decide_slots(p,prior,resources(),active,f,now=1)
    # The no-smaller same-shape estimate is an upper bound: several attempts
    # may share the remaining CPU/RAM, never a measured local peak.
    assert offer['admitted_task_class_slots']=={new:7} and new not in state['task_resource_peaks']
    active.append(dict(resource_class=new,state='RUNNING',peak_rss_bytes=500000,current_rss_bytes=500000,dp_workers=1))
    state,offer=R.decide_slots(p,state,resources(),active,f,now=2)
    assert offer['admitted_task_class_slots']=={new:6} and new not in state['task_resource_peaks']
    # Once an owner exceeds the estimate, admit no further attempt of it;
    # the running owners are kept and their reservation grows.
    active[-1].update(peak_rss_bytes=1200000,current_rss_bytes=1200000)
    state,offer=R.decide_slots(p,state,resources(),active,f,now=3)
    assert offer['slots']==0 and offer['provisional_overrun_classes']==[new]
    assert offer['occupied']==2 and new not in state['task_resource_peaks']


def test_owned_sample_persists_only_material_changes_and_cpu_window():
    from trottertracks.rpe_q3_resources import owned_sample_changed
    sample=dict(state='RUNNING',peak_rss_bytes=100,current_rss_bytes=70,cpu_seconds=1,cpu_baseline={'monotonic':1})
    assert not owned_sample_changed(sample,dict(sample,current_rss_bytes=80,cpu_seconds=2))
    assert owned_sample_changed(sample,dict(sample,peak_rss_bytes=101))
    assert owned_sample_changed(sample,dict(sample,cpu_baseline={'monotonic':6}))


def test_hchain_preparation_cpu_footprint_ignores_inherited_q3_workers():
    from trottertracks.rpe_pbs_worker import runtime_cpu_footprint
    request = {'preparation': {'provider': 'HCHAIN_SCOPED'}}
    runtime = dict(dp_workers=2, preparation_provider='HCHAIN_SCOPED')
    assert R.runtime_cpu_footprint(runtime, request=request) == 1
    assert runtime_cpu_footprint({}, runtime) == 1
    assert runtime_cpu_footprint({}, dict(runtime, task_cpu_count=3)) == 3
    assert R.runtime_cpu_footprint({'dp_workers': 2}) == 2
    assert runtime_cpu_footprint({'pbs': {'library_threads': 3}}, {'dp_workers': 2}) == 6
    p = profile(separate_task_resources=True, pack_measured_task_classes=True)
    kind = 'preparation:signal:HCHAIN_SCOPED:artificial'
    state, offer = R.decide_slots(p, {}, resources(cpu=30, memory=10**9, free=10**9),
        [dict(state='TRANSFERRED', terminal_success=True, resource_class=kind,
              dp_workers=R.runtime_cpu_footprint(runtime, request=request), peak_rss_bytes=1000)],
        feedback(1, 1, ready_task_class_order=[kind]*30, ready_task_classes=[kind],
                 mixed_task_class_quotas=True))
    assert offer['capacity'] == 30 and offer['slots'] == 30


def test_rebuilt_measured_class_releases_old_isolated_trial_with_ram_guard():
    kind = 'q3:finite_support:PR_DF:view:adapter:2:26:10'
    p = profile(separate_task_resources=True,pack_measured_task_classes=True)
    f = feedback(0,1,ready_task_classes=[kind],ready_task_class_order=[kind]*41,mixed_task_class_quotas=True)
    running = dict(resource_class=kind,state='RUNNING',dp_workers=2,current_rss_bytes=90_000_000,
                   peak_rss_bytes=90_000_000)
    previous = dict(isolated_resource_class=kind,target_slots=1)
    actual = resources(cpu=48,memory=4_000_000_000,free=2_000_000_000)
    state, cold = R.decide_slots(p,previous,actual,[running],f,now=1)
    assert cold['slots']==0 and cold['stage']=='ISOLATED_RESOURCE_CLASS_TRIAL'
    measured = dict(resource_class=kind,state='TRANSFERRED',terminal_success=True,dp_workers=2,peak_rss_bytes=95_141_888)
    state, warm = R.decide_slots(p,state,actual,[running,measured],f,now=2)
    assert warm['stage']=='MEASURED_TASK_HEADROOM'
    assert 1 < warm['capacity'] <= 24
    assert 'isolated_resource_class' not in state
    _, limited = R.decide_slots(p,state,resources(cpu=48,memory=4_000_000_000,free=10_000_000),
                                [running,measured],f,now=3)
    assert limited['slots']==0


def test_configured_cold_q3_reservation_keeps_measured_preparations_running():
    prep='preparation:compile:HCHAIN_SCOPED:fixed:1::'
    q3='q3:count_dp:FULL_PF:view:adapter:7:26:9'
    p=profile(separate_task_resources=True,pack_measured_task_classes=True,
              q3_trial_memory_bytes=60_000_000)
    previous=dict(task_resource_peaks={prep:dict(peak_rss_bytes=1_000_000,dp_workers=1)})
    f=feedback(0,1,ready_task_classes=[q3,prep],ready_task_class_order=[q3]*3+[prep]*80,
               mixed_task_class_quotas=True,q3_trial_runtime_cpus={q3:8})
    actual=resources(cpu=96,memory=150_000_000,free=150_000_000)
    state,offer=R.decide_slots(p,previous,actual,[],f,now=1)
    assert offer['cold_q3_trial_classes']==[q3]
    assert offer['admitted_task_class_slots'][q3]==1
    assert offer['admitted_task_class_slots'][prep]==60
    assert q3 not in state['task_resource_peaks']
    active=[dict(state='RUNNING',resource_class=q3,dp_workers=8,peak_rss_bytes=20_000_000,current_rss_bytes=20_000_000)]
    f['ready_task_class_order']=[prep]*80+[q3]*2
    active[0]['attempt_id'] = 'original'
    state,offer=R.decide_slots(p,state,actual,active,f,now=2)
    assert offer['admitted_task_class_slots']=={prep:60}
    assert q3 not in state['task_resource_peaks']
    hot = [dict(active[0], peak_rss_bytes=80_000_000, current_rss_bytes=80_000_000)]
    _,offer = R.decide_slots(p,state,actual,hot,f,now=2)
    assert offer['admitted_task_class_slots']=={prep:20}  # observed 80M still reserves 120M
    # Even during the mixed trial, a drop of actual RAM admission stops
    # additional preparation allocations rather than counting the trial twice.
    state,limited=R.decide_slots(p,state,resources(cpu=96,memory=150_000_000,free=30_000_000),active,f,now=3)
    assert limited['slots']==0
    # A trial ending without a valid sample retains the original isolated
    # path rather than repeatedly co-running an unmeasured class.
    f['ready_task_class_order']=[q3]+[prep]*80
    ended = dict(active[0], state='EXITED', external_trial_interruption=True)
    for changes, mixed in (({}, True), ({'attempt_id':'older'}, False),
                           ({'peak_rss_bytes':80_000_000}, False), ({'external_trial_interruption':False}, False)):
        resumed,offer = R.decide_slots(p,state,actual,[dict(ended,**changes)],f,now=4)
        assert (offer.get('cold_q3_trial_classes') == [q3]) == mixed
        assert (q3 in resumed.get('cold_q3_trial_fallback', ())) != mixed
        if mixed:
            assert offer['admitted_task_class_slots'] == {q3:1, prep:60}
            assert not resumed['task_resource_peaks'].get(q3, {}).get('peak_rss_bytes')
    state,measured=R.decide_slots(p,state,actual,[],f,now=4)
    assert measured['admitted_task_class_slots'] == {prep:80}
    assert q3 in state['cold_q3_trial_fallback']
    # The priority Q3 cannot starve behind a continuing stream of measured work.
    state,isolated=R.decide_slots(p,state,actual,[],f,now=34)
    assert isolated['isolated_resource_class']==q3 and isolated['slots']==1


def test_cold_q3_trial_requires_exact_cpu_declaration_and_combined_ram():
    prep='preparation:compile:HCHAIN_SCOPED:fixed:1::'
    q3='q3:count_dp:FULL_PF:view:adapter:7:26:9'
    p=profile(separate_task_resources=True,pack_measured_task_classes=True,q3_trial_memory_bytes=60_000_000)
    prev=dict(task_resource_peaks={prep:dict(peak_rss_bytes=1_000_000,dp_workers=1)})
    f=feedback(0,1,ready_task_class_order=[q3]+[prep]*10,mixed_task_class_quotas=True)
    _,cold=R.decide_slots(p,prev,resources(cpu=96,memory=150_000_000,free=150_000_000),[],f,now=1)
    assert cold['stage']=='ISOLATED_RESOURCE_CLASS_TRIAL'
    f['q3_trial_runtime_cpus']={q3:8}
    _,low=R.decide_slots(p,prev,resources(cpu=96,memory=150_000_000,free=40_000_000),[],f,now=2)
    assert low['slots']==0


def test_finite_support_serial_accounting_retains_science_and_memory():
    # Exact immutable adapter/kernel, not an inference from shot size.
    runtime={'dp_workers':2,'adapter_manifest':{'commit':'fixed','files':dict(R._FINITE_SUPPORT_SERIAL_FILES)}}
    request={'method':'PR_DF','route':{'view_commit':'view'},'N_X':[8]*13,'N_Y':[8]*13}
    evaluator='RPE_FINITE_SUPPORT_MSE_V1'
    assert R.runtime_cpu_footprint(runtime,request=request,evaluator=evaluator)==1
    assert R.runtime_cpu_footprint(runtime,request=request,evaluator=None)==2
    assert R.runtime_cpu_footprint(dict(runtime,library_threads=2),request=request,evaluator=evaluator)==2
    assert R.runtime_cpu_footprint(dict(runtime,task_cpu_count=2),request=request,evaluator=evaluator)==2
    assert R.runtime_cpu_footprint(dict(runtime,adapter_manifest={'commit':'fixed','files':{}}),evaluator=evaluator)==2
    kind=R.measured_resource_class(request,evaluator,runtime)
    normal=R.measured_resource_class(request,None,runtime)
    p=dict(profile(separate_task_resources=True,pack_measured_task_classes=True),route_profiles=[{'view_commit':'view','profile':runtime}])
    old=dict(task_resource_peaks={
        kind:dict(dp_workers=2,peak_rss_bytes=1_000_000,observed_cpu_cores=.95),
        normal:dict(dp_workers=2,peak_rss_bytes=3_000_000)})
    f=feedback(0,1,ready_task_class_order=[kind]*96,mixed_task_class_quotas=True)
    state,offer=R.decide_slots(p,old,resources(cpu=96,memory=350_000_000,free=350_000_000),[],f,now=1)
    assert offer['capacity']==96
    assert state['task_resource_peaks'][kind]==dict(dp_workers=1,peak_rss_bytes=1_000_000,observed_cpu_cores=.95)
    assert state['task_resource_peaks'][normal]['dp_workers']==2
    assert old['task_resource_peaks'][kind]['dp_workers']==2


def test_hchain_price_workload_classes_use_exact_cas_and_never_borrow_broad_peak(tmp_path):
    import hashlib
    from trottertracks.rpe_preparation_artifacts import ArtifactCache
    cache=ArtifactCache(tmp_path/'cas')
    def packet(q):
        plan=dict(scope=dict(system='fixture',price_paths=3),binding={'rank':2},compiler={'fixed':True},
                  designs=[dict(anchors=[dict(id='cell',q=q,prefix=2,R_outer=4,method='PR',formula='fixture')],holdout=None)])
        raw=json.dumps(plan,sort_keys=True).encode();sha=hashlib.sha256(raw).hexdigest()
        cache.put_file(_write_fixture(raw,sha),sha)
        return {'preparation':{'provider':'HCHAIN_SCOPED','stage':'compile','source':{'commit':'fixed'},
                   'inputs':{'PLAN.json':sha},'command':['--targets','[["cell",0]]']}}
    def _write_fixture(raw,sha):
        p=tmp_path/sha;p.write_bytes(raw);return p
    small,large=packet(2),packet(128)
    a=R.preparation_workload(small,artifact_cache=cache)
    b=R.preparation_workload(large,artifact_cache=cache)
    assert a['peak_units']==14 and b['peak_units']==896
    # A fixed provider may request a later validation look beyond the base
    # price_paths. Estimation must not silently lose its memory class.
    later=json.loads(json.dumps(large))
    later['preparation']['command'][1]='[["cell",31]]'
    assert R.preparation_workload(later,artifact_cache=cache)==b
    later['preparation']['command'][1]='[["cell",-1]]'
    assert R.preparation_workload(later,artifact_cache=cache) is None
    broken=json.loads(json.dumps(small))
    broken['preparation']['inputs']['PLAN.json']='0'*64
    assert R.preparation_workload(broken,artifact_cache=cache) is None
    # The priority/dynamic-backfill forecast can reuse the exact H-chain PLAN
    # workload rather than treating every compile as an unknown duration.
    from types import SimpleNamespace
    from trottertracks.rpe_optimizer_concurrent import DistributedExecutor
    ex=SimpleNamespace(artifact_cache=cache,hosts={},distributed={'preparation_resource_observations':[
        dict(workload=a,host='local',completed=True,cpu_count=1,elapsed_seconds=12.,
             peak_rss_bytes=1000)]})
    row={'request':small,'eligibility':{'execution_profiles':{'local':{'task_cpu_count':1}}}}
    assert not DistributedExecutor._preparation_forecast(ex,'local',row)
    assert DistributedExecutor._preparation_forecast(ex,'local',row,include_hchain=True)['seconds']==12.
    assert not DistributedExecutor._preparation_forecast(ex,'local',dict(row,request=broken),include_hchain=True)
    runtime={'task_cpu_count':1}
    broad=R.measured_resource_class(small,runtime=runtime,preparation_detail=True)
    light=R.measured_resource_class(small,runtime=runtime,preparation_detail=True,workload=a)
    heavy=R.measured_resource_class(large,runtime=runtime,preparation_detail=True,workload=b)
    assert light!=heavy and light.startswith(broad+':HCHAIN_PRICE_LOAD_V1:')
    p=profile(separate_task_resources=True,pack_measured_task_classes=True)
    state=dict(task_resource_peaks={broad:dict(peak_rss_bytes=4_000_000,dp_workers=1)})
    f=feedback(0,1,ready_task_class_order=[light]*80,mixed_task_class_quotas=True)
    facts=resources(cpu=32,memory=60_000_000,free=60_000_000)
    state,offer=R.decide_slots(p,state,facts,[],f,now=1)
    assert offer['capacity']==1 and offer['isolated_resource_class']==light and light not in state['task_resource_peaks']
    completed=dict(state='TRANSFERRED',terminal_success=True,resource_class=light,dp_workers=1,peak_rss_bytes=1_000_000)
    state,offer=R.decide_slots(p,state,facts,[completed],f,now=2)
    assert offer['capacity']==32 and state['task_resource_peaks'][light]['peak_rss_bytes']==1_000_000
    assert state['task_resource_peaks'][broad]['peak_rss_bytes']==4_000_000


def test_independent_q3_headroom_does_not_let_preparation_consume_its_last_slot():
    prep='preparation:compile:HCHAIN_SCOPED:fixed:1::'
    q3='q3:count_dp:FULL_PF:view:adapter:8:26:5'
    p=profile(separate_task_resources=True,pack_measured_task_classes=True,max_slots=96)
    peaks={prep:dict(peak_rss_bytes=1_000_000,dp_workers=1),
           q3:dict(peak_rss_bytes=10_000_000,dp_workers=8)}
    prev=dict(task_resource_peaks=peaks)
    f=feedback(0,1,ready_task_class_order=[prep]*200+[q3]*10,
               mixed_task_class_quotas=True,q3_headroom_class=q3)
    memory=2_000_000_000
    def jobs(n):
        return [dict(resource_class=prep,state='RUNNING',**peaks[prep]) for _ in range(n)]
    # Without eight free cores do not refill with preparations, but retain owners.
    _,wait=R.decide_slots(p,prev,resources(96,memory,memory),jobs(90),f,now=1)
    assert wait['slots']==0 and wait['occupied']==90
    # Admit one Q3, then use the remainder for preparations.
    _,offer=R.decide_slots(p,prev,resources(96,memory,memory),jobs(80),f,now=2)
    assert offer['admitted_task_class_slots']=={q3:1,prep:8}
    assert offer['slots']==9 and offer['capacity']==89
    # Stale feedback never reserves an extra headroom job once one is active.
    _,active=R.decide_slots(p,prev,resources(96,memory,memory),
        jobs(80)+[dict(resource_class=q3,state='RUNNING',**peaks[q3])],f,now=3)
    assert active['admitted_task_class_slots']=={prep:8}


def test_independent_cold_q3_headroom_keeps_unrelated_preparation_slots():
    prep='preparation:compile:HCHAIN_SCOPED:fixed:1::'
    q3='q3:count_dp:FULL_PF:view:adapter:8:26:5'
    p=profile(separate_task_resources=True,pack_measured_task_classes=True,max_slots=96,
              q3_trial_memory_bytes=100_000_000)
    prev=dict(task_resource_peaks={prep:dict(peak_rss_bytes=1_000_000,dp_workers=1)})
    f=feedback(0,1,ready_task_class_order=[q3]*10+[prep]*200,
               mixed_task_class_quotas=True,q3_headroom_class=q3,q3_trial_runtime_cpus={q3:8})
    memory=2_000_000_000
    _,offer=R.decide_slots(p,prev,resources(96,memory,memory),[],f,now=1)
    assert offer['admitted_task_class_slots']=={q3:1,prep:88}
    assert q3 in offer['cold_q3_trial_classes']


@pytest.mark.parametrize('evaluator', ['count_dp', 'finite_support'])
def test_independent_measured_count_dp_cpu_packs_fractional_demand(evaluator):
    kind='q3:'+evaluator+':PR_DF:view:adapter:1:26:15'
    p=profile(separate_task_resources=True,pack_measured_task_classes=True,measured_q3_cpu=True)
    f=feedback(0,1,ready_task_classes=[kind],ready_task_class_order=[kind]*95,
               mixed_task_class_quotas=True,
               declared_task_class_resources={kind:dict(cpu=2,memory_bytes=100_000)})
    r=resources(cpu=96,memory=10**9,free=10**9)
    sample=dict(state='TRANSFERRED',terminal_success=True,resource_class=kind,
                dp_workers=2,peak_rss_bytes=100_000,observed_cpu_cores=1.)
    _,offer=R.decide_slots(p,{},r,[sample],f,now=1)
    assert offer['capacity']==76
    # No observation or an explicit wider reservation retains the old charge.
    _,unknown=R.decide_slots(p,{},r,[dict(sample,observed_cpu_cores=0)],f,now=1)
    assert unknown['capacity']==48
    f['declared_task_class_resources'][kind]['cpu']=4
    _,wider=R.decide_slots(p,{},r,[sample],f,now=1)
    assert wider['capacity']==24
    if evaluator=='finite_support':
        # A serial runtime already charged one CPU keeps that charge.
        f['declared_task_class_resources'][kind]['cpu']=1
        _,serial=R.decide_slots(p,{},r,[dict(sample,dp_workers=1)],f,now=1)
        assert serial['capacity']==95


def test_adjacent_q3_trial_memory_uses_only_same_runtime_and_retains_fallback():
    old='q3:count_dp:FULL_PF:view:adapter:1:26:8'
    new='q3:count_dp:FULL_PF:view:adapter:1:26:9'
    other='q3:count_dp:FULL_PF:other:adapter:1:26:9'
    p=profile(separate_task_resources=True,pack_measured_task_classes=True,
              q3_trial_memory_bytes=60_000_000,adjacent_q3_trial_memory=True)
    previous=dict(task_resource_peaks={old:dict(peak_rss_bytes=1_000_000,dp_workers=2)})
    f=feedback(0,1,ready_task_classes=[old,new],ready_task_class_order=[new]+[old]*80,
               mixed_task_class_quotas=True,q3_trial_runtime_cpus={new:2,other:2})
    r=resources(cpu=96,memory=100_000_000,free=100_000_000)
    state,offer=R.decide_slots(p,previous,r,[],f,now=1)
    assert offer['cold_q3_trial_classes']==[new]
    assert offer['admitted_task_class_slots']=={new:1,old:47}
    assert new not in state['task_resource_peaks']
    assert R._adjacent_q3_trial_memory(previous['task_resource_peaks'],other,60_000_000)==60_000_000
    active=dict(state='RUNNING',attempt_id='one',resource_class=new,dp_workers=2,
                peak_rss_bytes=10_000_000,current_rss_bytes=10_000_000)
    state,offer=R.decide_slots(p,state,r,[active],f,now=2)
    assert state['cold_q3_trial_reservation_bytes']==15_000_000
    # The unsuccessful attempt never becomes a measured peak or a repeated mixed trial.
    for interruption in (False,True):
        ended,offer=R.decide_slots(p,state,r,[dict(active,state='EXITED',
            external_trial_interruption=interruption)],f,now=3)
        assert new in ended['cold_q3_trial_fallback']
        assert new not in ended['task_resource_peaks']
        assert new not in offer.get('cold_q3_trial_classes', ())


def test_only_queued_cold_trial_retain_reservation_after_claim():
    known='q3:count_dp:FULL_PF:view:adapter:1:26:8'
    new='q3:count_dp:FULL_PF:view:adapter:1:26:9'
    p=profile(separate_task_resources=True,pack_measured_task_classes=True,
              q3_trial_memory_bytes=60_000_000,adjacent_q3_trial_memory=True)
    previous=dict(task_resource_peaks={known:dict(peak_rss_bytes=1_000_000,dp_workers=2)})
    f=feedback(0,1,ready_task_classes=[known,new],ready_task_class_order=[new]+[known]*80,
               mixed_task_class_quotas=True,q3_trial_runtime_cpus={new:2})
    r=resources(cpu=96,memory=100_000_000,free=100_000_000)
    state,offer=R.decide_slots(p,previous,r,[],f,now=1)
    assert offer['admitted_task_class_slots']=={new:1,known:47}
    assert state['cold_q3_trial_offer']==new
    active=dict(state='RUNNING',attempt_id='one',resource_class=new,dp_workers=2,
                peak_rss_bytes=1_000_000,current_rss_bytes=1_000_000)
    f.update(ready_task_classes=[known],ready_task_class_order=[known]*80,q3_trial_runtime_cpus={})
    state,offer=R.decide_slots(p,state,r,[active],f,now=2)
    assert offer['admitted_task_class_slots']=={known:47}
    assert state['cold_q3_trial_active']==new
    assert state['cold_q3_trial_reservation_bytes']==6_000_000
    assert new not in state['task_resource_peaks']
    # An external shutdown before exceeding the next reservation may still
    # retry in a mixed lane; no synthetic success was manufactured.
    f.update(ready_task_classes=[known,new],ready_task_class_order=[new]+[known]*80,
             q3_trial_runtime_cpus={new:2})
    state,offer=R.decide_slots(p,state,r,[dict(active,state='EXITED',
        external_trial_interruption=True)],f,now=3)
    assert new not in state['cold_q3_trial_fallback']
    assert offer['admitted_task_class_slots']=={new:1,known:47}


def test_adjacent_price_trial_is_common_and_only_uses_matching_layout():
    stem='preparation:audit:HCHAIN_SCOPED:fixed:2:::HCHAIN_PRICE_LOAD_V1:shape:False:'
    small=stem+'10:11:2:10'
    nearby=stem+'11:12:2:11'
    distant=stem+'19:20:2:19'
    other=nearby.replace(':fixed:', ':other:')
    busy='q3:count_dp:FULL_PF:view:adapter:2:10:8'
    measured={small:dict(peak_rss_bytes=1_000_000,dp_workers=2),
              busy:dict(peak_rss_bytes=10_000_000,dp_workers=2)}
    p=profile(separate_task_resources=True,pack_measured_task_classes=True,
              mixed_cold_preparation_trials=True)
    jobs=[dict(state='RUNNING',resource_class=busy,dp_workers=2,
               peak_rss_bytes=10_000_000,current_rss_bytes=10_000_000)]
    f=feedback(1,10,ready_task_class_order=[nearby]*8,mixed_task_class_quotas=True)
    facts=resources(cpu=8,memory=40_000_000,free=30_000_000)
    state,offer=R.decide_slots(p,dict(task_resource_peaks=measured),facts,jobs,f,now=1)
    # Six CPUs remain beside the running Q3: three two-CPU attempts.
    assert offer['admitted_task_class_slots']=={nearby:3}
    assert offer['cold_preparation_trial_classes']==[nearby]
    assert nearby not in state['task_resource_peaks']
    assert R._coarse_hchain_reservations(measured,[nearby,distant,other])=={}
    assert R._adjacent_hchain_price_peak(measured,R._detailed_hchain_price_class(distant)) is None
    assert R._adjacent_hchain_price_peak(measured,R._detailed_hchain_price_class(other)) is None
    assert R._coarse_hchain_reservations({nearby:measured[small]},[small])[small]['peak_rss_bytes']==1_000_000
    # A remaining memory reservation below the estimated trial must not start it.
    f['ready_task_class_order']=[nearby]
    _,limited=R.decide_slots(p,dict(task_resource_peaks=measured),
        resources(cpu=8,memory=17_000_000,free=7_000_000),jobs,f,now=1)
    assert limited['slots']==0

def test_empirical_q3_trial_without_fixed_memory_reservation():
    measured='q3:count_dp:TRUNCATED_PF:view:adapter:7:22:6'
    target='q3:count_dp:TRUNCATED_PF:view:adapter:7:20:7'
    far='q3:count_dp:TRUNCATED_PF:view:adapter:7:20:8'
    longer='q3:count_dp:TRUNCATED_PF:view:adapter:7:24:6'
    different=target.replace(':view:', ':other:')
    p=profile(separate_task_resources=True,pack_measured_task_classes=True,adjacent_q3_trial_memory=True)
    peaks={measured:dict(peak_rss_bytes=1_000_000,dp_workers=8)}
    assert R._adjacent_q3_trial_memory(peaks,target,0)==6_000_000
    # Beyond the adjacent bin, a no-smaller width/horizon sample still bounds
    # the class with fourfold growth per missing shot bit (not a horizon).
    assert R._adjacent_q3_trial_memory(peaks,far,0)==24_000_000
    assert R._adjacent_q3_trial_memory(peaks,far,20_000_000)==20_000_000
    assert R._adjacent_q3_trial_memory(peaks,longer,0)==0
    assert R._adjacent_q3_trial_memory(peaks,different,0)==0
    narrower=target.replace(':7:20:', ':3:20:')
    assert R._adjacent_q3_trial_memory(peaks,narrower,0)==6_000_000
    assert R._adjacent_q3_trial_memory(peaks,target.replace(':7:20:', ':8:20:'),0)==0
    exact_narrower=measured.replace(':7:22:', ':3:22:')
    assert R._adjacent_q3_trial_memory(dict(peaks,**{exact_narrower:dict(peak_rss_bytes=500_000)}),
                                      narrower,0)==3_000_000
    f=feedback(0,1,ready_task_class_order=[target]+[measured]*20,
               mixed_task_class_quotas=True,q3_trial_runtime_cpus={target:8})
    facts=resources(cpu=32,memory=40_000_000,free=40_000_000)
    state,offer=R.decide_slots(p,dict(task_resource_peaks=peaks),facts,[],f,now=1)
    assert offer['admitted_task_class_slots']=={target:1,measured:3}
    assert offer['cold_q3_trial_classes']==[target]
    assert target not in state['task_resource_peaks']
    # The measured evidence is an estimate and still must fit current RAM.
    _,limited=R.decide_slots(p,dict(task_resource_peaks=peaks),
        resources(cpu=32,memory=5_000_000,free=5_000_000),[],f,now=1)
    assert target not in limited.get('cold_q3_trial_classes', ())


def test_parallel_empirical_q3_trials_are_accounted_per_class_and_per_attempt():
    a='q3:count_dp:FULL_PF:view:adapter:2:20:6'
    b=a.replace('FULL_PF','TRUNCATED_PF')
    aa=a[:-1]+'7'
    bb=b[:-1]+'7'
    unknown=aa.replace(':view:', ':other:')
    measured={a:dict(peak_rss_bytes=1_000_000,dp_workers=3),
              b:dict(peak_rss_bytes=1_000_000,dp_workers=3)}
    p=profile(separate_task_resources=True,pack_measured_task_classes=True,adjacent_q3_trial_memory=True)
    f=feedback(0,1,ready_task_class_order=[aa,aa,bb,bb,a,b,unknown],
               q3_trial_runtime_cpus={aa:3,bb:3,unknown:3},mixed_task_class_quotas=True)
    r=resources(cpu=24,memory=60_000_000,free=60_000_000)
    state,offer=R.decide_slots(p,dict(task_resource_peaks=measured),r,[],f,now=1)
    assert offer['admitted_task_class_slots']=={aa:2,bb:2,a:1,b:1}
    assert set(state['cold_q3_trial_offers'])=={aa,bb}
    # At a frontier all lower-bin work may already be complete. Prior
    # compatible samples still suffice to pack two distinct bounded trials.
    frontier=dict(f,ready_task_class_order=[unknown,aa,bb])
    _,offer=R.decide_slots(p,dict(task_resource_peaks=measured),r,[],frontier,now=1)
    assert offer['admitted_task_class_slots']=={aa:1,bb:1}
    jobs=[dict(state='RUNNING',attempt_id='A',resource_class=aa,dp_workers=3,peak_rss_bytes=1_000_000),
          dict(state='RUNNING',attempt_id='B',resource_class=bb,dp_workers=3,peak_rss_bytes=1_000_000)]
    f['q3_trial_runtime_cpus']={}
    f['ready_task_class_order']=[a,b]
    state,offer=R.decide_slots(p,state,r,jobs,f,now=2)
    assert set(state['cold_q3_trials'])=={aa,bb}
    assert offer['admitted_task_class_slots']=={a:1,b:1}
    jobs[0]['state']='EXITED'
    f['ready_task_class_order']=[bb,a,b]
    state,offer=R.decide_slots(p,state,r,jobs,f,now=3)
    assert state['cold_q3_trial_fallback']==[aa]
    assert set(state['cold_q3_trials'])=={bb}
    # The running bounded trial is within its estimate: another may join it.
    assert offer['admitted_task_class_slots']=={bb:1,a:1,b:1}


def test_empirical_q3_overrun_holds_until_local_terminal_sample_across_polls():
    base='q3:count_dp:FULL_PF:view:adapter:2:20:6'
    kind=base[:-1]+'7'
    p=profile(separate_task_resources=True,pack_measured_task_classes=True,adjacent_q3_trial_memory=True)
    r=resources(cpu=24,memory=100_000_000,free=100_000_000)
    f=feedback(0,1,ready_task_class_order=[kind]*5+[base],
               q3_trial_runtime_cpus={kind:3},mixed_task_class_quotas=True)
    state,offer=R.decide_slots(p,dict(task_resource_peaks={base:dict(peak_rss_bytes=1_000_000,dp_workers=3)}),r,[],f,now=1)
    assert offer['admitted_task_class_slots'][kind]==5
    running=dict(state='RUNNING',attempt_id='A',resource_class=kind,dp_workers=3,
                 peak_rss_bytes=8_000_000,current_rss_bytes=8_000_000)
    for now in (2,3,4):
        state,offer=R.decide_slots(p,json.loads(json.dumps(state)),r,[running],f,now=now)
        assert offer['provisional_overrun_classes']==[kind]
        assert offer['admitted_task_class_slots']=={base:1}
        assert state['cold_q3_trials'][kind]['reservation_bytes']==12_000_000
        assert kind not in state['task_resource_peaks']
    # Successful local completion of a sibling establishes a measured class.
    completed=dict(running,state='TRANSFERRED',attempt_id='B',terminal_success=True)
    state,offer=R.decide_slots(p,state,r,[running,completed],f,now=5)
    assert not state.get('provisional_overrun_classes')
    assert not offer.get('provisional_overrun_classes')
    assert state['task_resource_peaks'][kind]['peak_rss_bytes']==8_000_000
    assert offer['admitted_task_class_slots'][kind]>0


def test_pbs_compile_shape_trial_keeps_bounded_q3_and_other_work_running():
    gib=2**30
    old='preparation:compile:HCHAIN_SCOPED:fixed:1:::HCHAIN_PRICE_LOAD_V1:old:False:10:11:2:10'
    new=old.replace(':old:',':new:')
    known='q3:count_dp:TRUNCATED_PF:view:adapter:7:22:6'
    q3=known[:-1]+'7'
    measured={old:dict(peak_rss_bytes=2*gib,dp_workers=1),
              known:dict(peak_rss_bytes=gib,dp_workers=8,observed_cpu_cores=2.,average_cpu_cores=1.)}
    p=profile(separate_task_resources=True,pack_measured_task_classes=True,
              mixed_cold_preparation_trials=True,mixed_hchain_compile_shape_trials=True,
              adjacent_q3_trial_memory=True,measured_q3_cpu=True)
    f=feedback(0,1,ready_task_class_order=[new,q3]+[known]*80,
               q3_trial_runtime_cpus={q3:8},mixed_task_class_quotas=True)
    jobs=[dict(state='RUNNING',resource_class=known,dp_workers=8,
               peak_rss_bytes=gib,current_rss_bytes=gib) for _ in range(57)]
    actual=resources(cpu=96,memory=350*gib,free=293*gib)
    state,offer=R.decide_slots(p,dict(task_resource_peaks=measured),actual,jobs,f,now=1)
    assert offer['admitted_task_class_slots'][new]==1
    assert offer['admitted_task_class_slots'][q3]==1
    assert offer['capacity']>57
    assert new not in state['task_resource_peaks']
    assert q3 not in state['task_resource_peaks']
    # No extrapolation to an unrelated SOURCE, an audit, or a distant bin.
    for target in (new.replace(':fixed:',':different:'),new.replace(':compile:',':audit:'),
                   new.replace(':10:11:2:10',':20:21:2:20')):
        assert R._nearby_compile_shape_peak(measured,R._detailed_hchain_price_class(target)) is None
    _,limited=R.decide_slots(p,dict(task_resource_peaks=measured),
        resources(cpu=96,memory=88*gib,free=31*gib),jobs,f,now=1)
    assert new not in limited.get('admitted_task_class_slots',{})


def test_preparation_cpu_charge_uses_complete_adapter_cpu_time_not_short_peak():
    kind='preparation:compile:HCHAIN_SCOPED:fixed:1:::HCHAIN_PRICE_LOAD_V1:shape:False:10:11:2:10'
    p=profile(separate_task_resources=True,pack_measured_task_classes=True)
    f=feedback(0,1,ready_task_class_order=[kind]*100,mixed_task_class_quotas=True)
    sample=dict(state='TRANSFERRED',terminal_success=True,resource_class=kind,dp_workers=1,
                peak_rss_bytes=100_000,observed_cpu_cores=9.2,
                average_cpu_cores=R.preparation_average_cpu(dict(returncode=0,signal=None,cpu_seconds=10,wall_seconds=10)))
    r=resources(cpu=96,memory=100_000_000,free=100_000_000)
    state,offer=R.decide_slots(p,{},r,[sample],f,now=1)
    assert offer['capacity']==76
    assert state['task_resource_peaks'][kind]['observed_cpu_cores']==9.2
    assert offer['measured_preparation_cpu_classes']==[kind]
    f['declared_task_class_resources']={kind:dict(cpu=4,memory_bytes=100_000)}
    _,offer=R.decide_slots(p,state,r,[],f,now=2)
    assert offer['capacity']==24
    assert R.preparation_average_cpu(dict(returncode=1,signal=None,cpu_seconds=1,wall_seconds=1)) is None
    assert R.preparation_average_cpu(dict(returncode=0,signal=None,wall_seconds=1)) is None


def test_completed_pf_signal_cpu_charge_uses_measured_exact_class_not_declared_width():
    kind='preparation:signal:PF_SIGNALS:fixed:8::'
    p=profile(separate_task_resources=True,pack_measured_task_classes=True)
    f=feedback(0,1,ready_task_class_order=[kind]*100,mixed_task_class_quotas=True,
               declared_task_class_resources={kind:dict(cpu=8,memory_bytes=100_000)})
    sample=dict(state='TRANSFERRED',terminal_success=True,resource_class=kind,dp_workers=1,
                peak_rss_bytes=100_000,observed_cpu_cores=8.,average_cpu_cores=1.)
    r=resources(cpu=96,memory=100_000_000,free=100_000_000)
    state,offer=R.decide_slots(p,{},r,[sample],f,now=1)
    assert offer['capacity']==76
    assert offer['measured_preparation_cpu_classes']==[kind]
    _,offer=R.decide_slots(p,state,r,[],f,now=2)
    assert offer['capacity']==76
    # A different fixed signal provider footprint must not borrow that CPU
    # observation and fall below its own declared allowance.
    other=kind.replace('fixed','other')
    assert other not in offer['measured_preparation_cpu_classes']


def test_q3_measured_average_cpu_replaces_high_water_for_same_class_only():
    kind='q3:count_dp:TRUNCATED_PF:view:adapter:7:22:6'
    p=profile(separate_task_resources=True,pack_measured_task_classes=True,measured_q3_cpu=True)
    f=feedback(0,1,ready_task_class_order=[kind]*100,mixed_task_class_quotas=True)
    sample=dict(state='TRANSFERRED',terminal_success=True,resource_class=kind,dp_workers=8,
                peak_rss_bytes=100_000,observed_cpu_cores=7.9,average_cpu_cores=2.)
    r=resources(cpu=96,memory=100_000_000,free=100_000_000)
    _,offer=R.decide_slots(p,{},r,[sample],f,now=1)
    assert offer['capacity']==38
    sample.pop('average_cpu_cores')
    _,legacy=R.decide_slots(p,{},r,[sample],f,now=1)
    assert legacy['capacity']==9


def test_inferred_preparation_failure_falls_back_without_losing_another_trial():
    stem='preparation:audit:HCHAIN_SCOPED:fixed:1:::HCHAIN_PRICE_LOAD_V1:shape:False:'
    old=stem+'12:12:2:12'
    a=stem+'11:11:2:11'
    b=stem+'10:10:2:10'
    q='q3:count_dp:FULL_PF:view:adapter:2:20:6'
    measured={old:dict(peak_rss_bytes=1_000_000,dp_workers=1),
              q:dict(peak_rss_bytes=1_000_000,dp_workers=3)}
    p=profile(separate_task_resources=True,pack_measured_task_classes=True,
              mixed_cold_preparation_trials=True)
    f=feedback(0,1,ready_task_class_order=[a,b]+[q]*20,mixed_task_class_quotas=True,
               declared_task_class_resources={k:dict(cpu=1,memory_bytes=1_500_000,explicit_memory_bytes=0)
                                              for k in (a,b)})
    r=resources(cpu=24,memory=100_000_000,free=100_000_000)
    state,offer=R.decide_slots(p,dict(task_resource_peaks=measured),r,[],f,now=1)
    assert offer['admitted_task_class_slots'][a]==offer['admitted_task_class_slots'][b]==1
    jobs=[dict(state='RUNNING',resource_class=k,attempt_id=k,dp_workers=1,peak_rss_bytes=1_000_000)
          for k in (a,b)]
    state,offer=R.decide_slots(p,state,r,jobs,f,now=2)
    assert state['cold_preparation_trials_active']==sorted([a,b])
    jobs[0].update(state='EXITED',peak_rss_bytes=50_000_000)
    state,offer=R.decide_slots(p,state,r,jobs,f,now=3)
    assert state['cold_preparation_trial_fallback']==[a]
    assert state['cold_preparation_trials_active']==[b]
    assert a not in offer.get('coarse_preparation_trial_classes',())
    assert a not in offer.get('admitted_task_class_slots',{})
    # The other completed class becomes measured, and the failed class
    # gets its own isolated measurement instead of borrowing the old peak.
    jobs[1].update(state='TRANSFERRED',terminal_success=True)
    state,offer=R.decide_slots(p,state,r,jobs,f,now=34)
    assert offer['isolated_resource_class']==a and offer['slots']==1
    jobs[0].update(state='TRANSFERRED',terminal_success=True)
    state,offer=R.decide_slots(p,state,r,jobs,f,now=35)
    assert a not in state['cold_preparation_trial_fallback']
    assert state['task_resource_peaks'][a]['peak_rss_bytes']==50_000_000


def test_due_unbounded_head_stops_replacing_mixed_trials():
    a='q3:count_dp:FULL_PF:view:adapter:2:20:6'
    b=a.replace('FULL_PF','TRUNCATED_PF')
    aa,bb=a[:-1]+'7',b[:-1]+'7'
    unbounded='preparation:audit:HCHAIN_SCOPED:fixed:1:::HCHAIN_PRICE_LOAD_V1:unknown:False:30:30:2:30'
    measured={kind:dict(peak_rss_bytes=1_000_000,dp_workers=3) for kind in (a,b)}
    p=profile(separate_task_resources=True,pack_measured_task_classes=True,
              mixed_cold_preparation_trials=True,adjacent_q3_trial_memory=True)
    f=feedback(0,1,ready_task_class_order=[unbounded,aa]+[a]*20,
               q3_trial_runtime_cpus={aa:3},mixed_task_class_quotas=True)
    r=resources(cpu=24,memory=100_000_000,free=100_000_000)
    state,offer=R.decide_slots(p,dict(task_resource_peaks=measured),r,[],f,now=1)
    assert offer['admitted_task_class_slots'][aa]==1
    jobs=[dict(state='RUNNING',resource_class=aa,attempt_id='a',dp_workers=3,
               peak_rss_bytes=1_000_000,current_rss_bytes=1_000_000)]
    f.update(ready_task_class_order=[unbounded,bb]+[a]*20,q3_trial_runtime_cpus={bb:3})
    state,offer=R.decide_slots(p,state,r,jobs,f,now=40)
    assert bb not in offer.get('admitted_task_class_slots',{})
    assert offer['admitted_task_class_slots'][a]>0
    jobs[0].update(state='TRANSFERRED',terminal_success=True)
    state,offer=R.decide_slots(p,state,r,jobs,f,now=41)
    assert offer['isolated_resource_class']==unbounded and offer['slots']==1

def test_observation_derived_controller_declaration_is_provisional_not_an_explicit_bound():
    kind='preparation:audit:HCHAIN_SCOPED:fixed:1:::HCHAIN_PRICE_LOAD_V1:shape:False:10:10:2:10'
    p=profile(separate_task_resources=True,pack_measured_task_classes=True)
    f=feedback(0,1,ready_task_class_order=[kind]*10,mixed_task_class_quotas=True,
               declared_task_class_resources={kind:dict(cpu=1,memory_bytes=1_000_000,explicit_memory_bytes=0)})
    r=resources(cpu=8,memory=100_000_000,free=100_000_000)
    state,offer=R.decide_slots(p,{},r,[],f,now=1)
    assert offer['admitted_task_class_slots']=={kind:8}
    assert offer['coarse_preparation_trial_classes']==[kind]
    # A borrowed observation stops further admissions once exceeded.
    hot=[dict(state='RUNNING',resource_class=kind,attempt_id='a',dp_workers=1,
              peak_rss_bytes=2_000_000,current_rss_bytes=2_000_000)]
    _,offer=R.decide_slots(p,state,r,hot,f,now=2)
    assert offer['slots']==0 and offer['provisional_overrun_classes']==[kind]
    # An actual task-bound reservation, not an observation borrowed from
    # another class, retains the normal multiple-slot behavior.
    f['declared_task_class_resources'][kind]['explicit_memory_bytes']=1_000_000
    _,offer=R.decide_slots(p,{},r,[],f,now=1)
    assert offer['admitted_task_class_slots']=={kind:8}


def test_physical_node_move_does_not_reuse_foreign_measured_slot_state(monkeypatch):
    kind='preparation:compile:HCHAIN_SCOPED:fixture:1::'
    p=profile(separate_task_resources=True,pack_measured_task_classes=True)
    feedback=dict(ready_jobs=60,capacity_ready_jobs=60,ready_task_classes=[kind],ready_task_class_order=[kind]*60)
    prior=dict(schema='RPE_Q3_SLOT_STATE_V1',task_resource_peak_scope='SUCCESSFUL_TERMINAL_ONLY',
        task_resource_peaks={kind:dict(peak_rss_bytes=10**8,dp_workers=1,observed_cpu_cores=1)},
        decision_clock=dict(clock_id='old-node:boot'),target_slots=1)
    limits=resources(cpu=96,memory=350*1024**3,free=350*1024**3)
    monkeypatch.setattr(R,'stamp',lambda:dict(clock_id='new-node:boot',monotonic=2,epoch=2))
    state,offer=R.decide_slots(p,prior,limits,[],feedback)
    assert state['resource_host']=='new-node' and not state['task_resource_peaks']
    assert offer['slots']==1 and offer['stage']=='ISOLATED_RESOURCE_CLASS_TRIAL'
    monkeypatch.setattr(R,'stamp',lambda:dict(clock_id='old-node:reboot',monotonic=3,epoch=3))
    state,offer=R.decide_slots(p,prior,limits,[],feedback)
    assert state['task_resource_peaks'] and offer['slots']==60
    # Unbound legacy peaks are not host measurements in independent PBS.
    monkeypatch.setenv('RPE_PBS_INDEPENDENT_PREPARATION','1')
    prior.pop('decision_clock')
    state,offer=R.decide_slots(p,prior,limits,[],feedback)
    assert state['resource_host']=='old-node' and not state['task_resource_peaks']
    assert offer['slots']==1


def test_peer_terminal_samples_admit_provisional_local_work_while_long_first_compile_runs():
    # Mirrors the two H8 allocations, without any numerical work.
    prefix='preparation:compile:HCHAIN_SCOPED:fixed:1:::HCHAIN_PRICE_LOAD_V1:'
    cold=prefix+'shape-a:False:9:10:2:9'
    exact=prefix+'shape-b:False:10:11:2:10'
    q3='q3:count_dp:FULL_PF:fixed::7:26:5'
    peer_q3='q3:count_dp:FULL_PF:fixed::7:26:7'
    gib=1024**3
    peers={exact:dict(peak_rss_bytes=7*gib,dp_workers=1),
           peer_q3:dict(peak_rss_bytes=7*gib,dp_workers=8)}
    p=profile(separate_task_resources=True,pack_measured_task_classes=True,
              mixed_cold_preparation_trials=True,mixed_hchain_compile_shape_trials=True,max_slots=96)
    f=feedback(0,1,ready_task_class_order=[q3]*3+[exact]*17+[cold]*43,
               ready_task_classes=[cold,exact,q3],mixed_task_class_quotas=True,q3_headroom_class=q3)
    job=dict(resource_class=cold,state='RUNNING',attempt_id='cold-attempt',dp_workers=1,
             peak_rss_bytes=11*gib,current_rss_bytes=10*gib,observed_cpu_cores=1)
    r=resources(96,350*gib,340*gib)
    previous=dict(isolated_resource_class=cold,target_slots=1,cold_class_wait={'kind':q3,'since':0})
    state,offer=R.decide_slots(p,previous,r,[job],f,now=1)
    assert offer['slots']==0 and offer['stage']=='ISOLATED_RESOURCE_CLASS_TRIAL'
    # Same-node-type sibling samples are provisional upper bounds with a
    # 1.25 margin: whole classes are packed, not one attempt per class.
    state,offer=R.decide_slots(p,state,r,[job],f,now=2,peer_peaks=peers)
    assert offer['admitted_task_class_slots']=={q3:3,exact:17}
    assert offer['same_node_type_resource_classes']==[exact,peer_q3]
    assert offer['cold_preparation_trial_classes']==[cold]
    assert not state['task_resource_peaks']
    assert state['inherited_resource_peaks'][exact]['peak_rss_bytes']==7*gib
    # A peer receipt disappears after claim: keep the persisted bound for
    # the owner. The owner exceeds 1.25x the peer sample: no new attempt.
    claimed=dict(state='RUNNING',resource_class=exact,attempt_id='claimed',dp_workers=1,
                 peak_rss_bytes=15*gib,current_rss_bytes=15*gib)
    state,offer=R.decide_slots(p,state,r,[job,claimed],f,now=3,peer_peaks={})
    assert offer['provisional_overrun_classes']==[exact]
    assert exact not in offer['admitted_task_class_slots']
    assert state['inherited_resource_peaks'][exact]['peak_rss_bytes']==7*gib
    assert not state['task_resource_peaks']
    # A successful local receipt becomes measured; the failed borrowed
    # class is withdrawn and never borrowed again until measured locally.
    completed=dict(job,state='TRANSFERRED',terminal_success=True)
    failed=dict(claimed,state='EXITED')
    state,offer=R.decide_slots(p,state,r,[completed,failed],f,now=4,peer_peaks=peers)
    assert state['task_resource_peaks'][cold]['peak_rss_bytes']==11*gib
    assert state['inherited_resource_fallback']==[exact]
    assert exact not in state['inherited_resource_peaks']
    assert exact not in offer['same_node_type_resource_classes']
    assert q3 not in state['task_resource_peaks']


def test_peer_resource_samples_require_compatible_runtime_and_keep_only_memory_and_cpu_width():
    prefix='preparation:compile:HCHAIN_SCOPED:fixed:1:::HCHAIN_PRICE_LOAD_V1:'
    kind=prefix+'shape:False:9:10:2:9'
    q3='q3:count_dp:FULL_PF:fixed::7:26:7'
    runtime=dict(interpreter='/fixed/python',task_cpu_count=1)
    base=dict(interpreter='/fixed/python',dp_workers=7,
              preparation_profiles=[dict(stage='compile',provider='HCHAIN_SCOPED',
                  source_commit='fixed',profile=runtime)])
    peaks={kind:dict(peak_rss_bytes=100,dp_workers=1,observed_cpu_cores=.1),
           q3:dict(peak_rss_bytes=200,dp_workers=8,average_cpu_cores=.5)}
    assert R.peer_resource_samples(base,base,peaks)=={
        kind:dict(peak_rss_bytes=100,dp_workers=1),q3:dict(peak_rss_bytes=200,dp_workers=8)}
    import copy
    changed=copy.deepcopy(base);changed['interpreter']='/different/python'
    changed['preparation_profiles'][0]['profile']['task_cpu_count']=2
    assert R.peer_resource_samples(base,changed,peaks)=={}


def test_legacy_peer_trials_migrate_to_inherited_bounds_and_failure_fallback():
    gib=1024**3
    active='q3:count_dp:FULL_PF:fixed::7:26:7'
    failed='q3:count_dp:FULL_PF:fixed::7:26:8'
    other='q3:count_dp:FULL_PF:fixed::7:26:9'
    p=profile(separate_task_resources=True,pack_measured_task_classes=True,pss_memory_accounting=True)
    limits=resources(96,350*gib,330*gib)
    peers={kind:dict(peak_rss_bytes=7*gib,dp_workers=8) for kind in (active,failed,other)}
    state=dict(task_resource_peak_scope='SUCCESSFUL_TERMINAL_ONLY',task_resource_peaks={},
               peer_resource_fallback=[failed],
               peer_resource_trials={active:dict(peak_rss_bytes=14*gib,dp_workers=8,active=False)})
    job=dict(state='RUNNING',resource_class=active,attempt_id='claimed-before-upgrade',
             dp_workers=8,peak_rss_bytes=5*gib,current_rss_bytes=5*gib,observed_cpu_cores=4)
    f=feedback(0,1,ready_task_classes=[failed,other],ready_task_class_order=[failed,other],
               mixed_task_class_quotas=False)
    state,offer=R.decide_slots(p,state,limits,[job],f,now=1,peer_peaks=peers)
    assert not {'peer_resource_trials','peer_resource_fallback'}&state.keys()
    assert state['inherited_resource_fallback']==[failed]
    assert state['inherited_resource_peaks'][active]['peak_rss_bytes']==14*gib
    assert set(state['inherited_resource_peaks'])=={active,other}
    assert not state['task_resource_peaks']
    # The peer receipt is now unavailable: the owned bound is retained.
    state,offer=R.decide_slots(p,state,limits,[job],dict(f,mixed_task_class_quotas=True),now=2,peer_peaks={})
    assert state['inherited_resource_peaks'][active]['peak_rss_bytes']==14*gib
    # A nonmeasured exit withdraws the class, keeping the earlier failure.
    state,offer=R.decide_slots(p,state,limits,[dict(job,state='EXITED')],f,now=3,peer_peaks=peers)
    assert state['inherited_resource_fallback']==[active,failed]
    assert set(state['inherited_resource_peaks'])=={other}


def test_inherited_bound_detects_fast_failed_attempt_without_running_poll():
    gib=2**30;kind='q3:count_dp:FULL_PF:fixed::7:26:7'
    p=profile(separate_task_resources=True,pack_measured_task_classes=True)
    limits=resources(96,350*gib,330*gib)
    peers={kind:dict(peak_rss_bytes=7*gib,dp_workers=8)}
    f=feedback(0,1,ready_task_classes=[kind],ready_task_class_order=[kind]*4,
               mixed_task_class_quotas=True)
    old=dict(state='EXITED',resource_class=kind,attempt_id='earlier-failure',
             dp_workers=8,peak_rss_bytes=0,terminal_success=False)
    state,offer=R.decide_slots(p,{},limits,[old],f,now=1,peer_peaks=peers)
    assert offer['admitted_task_class_slots']=={kind:4}
    assert state['inherited_resource_peaks'][kind]['seen_exits']==['earlier-failure']
    state,offer=R.decide_slots(p,state,limits,[old],f,now=2,peer_peaks=peers)
    assert offer['admitted_task_class_slots']=={kind:4}
    assert not state.get('inherited_resource_fallback')
    failed=dict(old,attempt_id='claimed-and-failed-between-polls')
    state,offer=R.decide_slots(p,state,limits,[old,failed],f,now=3,peer_peaks=peers)
    assert state['inherited_resource_fallback']==[kind]
    assert kind not in offer.get('same_node_type_resource_classes',())
    assert not state['task_resource_peaks']


def node_resources(cpu=96,memory=350*1024**3,free=350*1024**3,model='Fixture CPU',mem_total=377*10**9):
    return dict(resources(cpu=cpu,memory=memory,free=free),machine_cpu_count=96,machine_affinity_cpu_count=96,
                machine_mem_total_bytes=mem_total,machine_cpu_model=model)


def test_node_type_reads_cpu_model_count_and_memtotal(tmp_path):
    proc=tmp_path/'proc'
    write(proc/'meminfo','MemTotal: 1000 kB\nMemAvailable: 900 kB\n')
    write(proc/'cpuinfo','processor\t: 0\nmodel name\t: Fixture CPU @ 2GHz\n\nprocessor\t: 1\nmodel name\t: Fixture CPU @ 2GHz\n')
    snapshot=R.resource_snapshot({},proc_root=proc,cgroup_root=tmp_path/'none',affinity={0,1},environ={})
    node=R.resource_node_type(snapshot)
    assert node==dict(cpu_count=snapshot['machine_cpu_count'],affinity_cpu_count=2,
                      mem_total_bytes=1024000,cpu_model='Fixture CPU @ 2GHz')
    assert R.same_resource_node_type(node,dict(node,mem_total_bytes=1020000))
    for change in (dict(cpu_model='Other CPU'),dict(affinity_cpu_count=1),dict(mem_total_bytes=900000),dict(cpu_count=None)):
        assert not R.same_resource_node_type(node,dict(node,**change))
    assert not R.same_resource_node_type(None,node)


def test_same_node_type_move_keeps_provisional_peaks_and_confirms_locally(monkeypatch):
    # H8: a recreated reservation lands on another node of the same type.
    gib=1024**3
    kind='preparation:compile:HCHAIN_SCOPED:fixture:1::'
    p=profile(separate_task_resources=True,pack_measured_task_classes=True,max_slots=96)
    f=dict(ready_jobs=60,capacity_ready_jobs=60,ready_task_classes=[kind],ready_task_class_order=[kind]*60,
           mixed_task_class_quotas=True)
    old_node=R.resource_node_type(node_resources())
    prior=dict(schema='RPE_Q3_SLOT_STATE_V1',task_resource_peak_scope='SUCCESSFUL_TERMINAL_ONLY',
        task_resource_peaks={kind:dict(peak_rss_bytes=10*gib,dp_workers=1,observed_cpu_cores=1,terminal_samples=9)},
        resource_host='old-node',resource_node_type=old_node,target_slots=40,isolated_resource_class='stale',
        cold_q3_trials={'q3:stale':{'attempt_id':'old'}})
    monkeypatch.setenv('RPE_PBS_INDEPENDENT_PREPARATION','1')
    monkeypatch.setattr(R,'stamp',lambda:dict(clock_id='new-node:boot',monotonic=2,epoch=2))
    state,offer=R.decide_slots(p,prior,node_resources(mem_total=376*10**9),[],f,now=1)
    # Not one isolated attempt: 350 GiB // ceil(1.5*1.25*10 GiB) attempts at once.
    assert offer['stage']!='ISOLATED_RESOURCE_CLASS_TRIAL'
    assert offer['admitted_task_class_slots']=={kind:18}
    assert offer['same_node_type_resource_classes']==[kind]
    assert not state['task_resource_peaks'] and state['resource_host']=='new-node'
    assert state['inherited_resource_peaks'][kind]['peak_rss_bytes']==10*gib
    assert state['target_slots']==18 and 'isolated_resource_class' not in state
    assert 'q3:stale' not in state.get('cold_q3_trials',{})
    # The first local completion confirms the class without the margin,
    # keeping the larger observation; local sample counts start afresh.
    done=dict(state='TRANSFERRED',terminal_success=True,resource_class=kind,attempt_id='local',
              dp_workers=1,peak_rss_bytes=8*gib,observed_cpu_cores=1)
    state,offer=R.decide_slots(p,state,node_resources(),[done],f,now=2)
    assert 'inherited_resource_peaks' not in state
    assert state['task_resource_peaks'][kind]['peak_rss_bytes']==10*gib
    assert state['task_resource_peaks'][kind]['terminal_samples']==1
    assert offer['admitted_task_class_slots']=={kind:23}
    # A different node type (or an unknown one) never supplies peaks.
    for other in (node_resources(model='Other CPU'),resources(96,350*gib,350*gib)):
        state,offer=R.decide_slots(p,prior,other,[],f,now=1)
        assert not state.get('inherited_resource_peaks') and not state['task_resource_peaks']
        assert offer['stage']=='ISOLATED_RESOURCE_CLASS_TRIAL' and offer['slots']==1


def test_inherited_class_withdraws_after_local_failure_and_holds_when_exceeded(monkeypatch):
    gib=1024**3
    kind='q3:count_dp:FULL_PF:fixed::7:26:7'
    p=profile(separate_task_resources=True,pack_measured_task_classes=True,max_slots=96)
    f=feedback(0,1,ready_task_classes=[kind],ready_task_class_order=[kind]*20,mixed_task_class_quotas=True)
    prior=dict(task_resource_peak_scope='SUCCESSFUL_TERMINAL_ONLY',resource_host='old-node',
               resource_node_type=R.resource_node_type(node_resources()),
               task_resource_peaks={kind:dict(peak_rss_bytes=8*gib,dp_workers=8,average_cpu_cores=4.)})
    monkeypatch.setattr(R,'stamp',lambda:dict(clock_id='new-node:boot',monotonic=2,epoch=2))
    state,offer=R.decide_slots(p,prior,node_resources(),[],f,now=1)
    assert offer['admitted_task_class_slots']=={kind:12}  # 96 CPUs // 8 (CPU bound)
    running=[dict(state='RUNNING',resource_class=kind,attempt_id=str(n),dp_workers=8,
                  peak_rss_bytes=9*gib,current_rss_bytes=9*gib) for n in range(2)]
    state,offer=R.decide_slots(p,state,node_resources(),running,f,now=2)
    assert offer['admitted_task_class_slots']=={kind:10}  # 9 GiB is within 1.25 x 8 GiB
    running[0].update(peak_rss_bytes=11*gib,current_rss_bytes=11*gib)
    state,offer=R.decide_slots(p,state,node_resources(),running,f,now=3)
    assert offer['slots']==0 and offer['provisional_overrun_classes']==[kind]
    state,offer=R.decide_slots(p,state,node_resources(),[dict(running[1],state='EXITED')],f,now=4)
    assert state['inherited_resource_fallback']==[kind] and 'inherited_resource_peaks' not in state
    assert offer['isolated_resource_class']==kind and offer['slots']==1


def test_three_local_rss_samples_reduce_only_their_reservation_margin():
    kind='preparation:compile:HCHAIN_SCOPED:fixed:1::'
    p=profile(separate_task_resources=True,pack_measured_task_classes=True,max_slots=96)
    f=feedback(0,1,ready_task_classes=[kind],ready_task_class_order=[kind]*90,mixed_task_class_quotas=True)
    gib=1024**3
    def offer(samples,**extra):
        state=dict(task_resource_peaks={kind:dict(peak_rss_bytes=10*gib,dp_workers=1,terminal_samples=samples,**extra)})
        return R.decide_slots(p,state,resources(96,300*gib,300*gib),[],f,now=1)[1]['admitted_task_class_slots'][kind]
    assert offer(2)==20 and offer(3)==25  # 300 GiB // 15 GiB, then // 12 GiB
    # A worker summary counts its successful local attempts.
    summary=dict(state='TRANSFERRED',terminal_success=True,resource_class=kind,dp_workers=1,
                 peak_rss_bytes=10*gib,terminal_samples=3)
    state,_=R.decide_slots(p,{},resources(96,300*gib,300*gib),[summary],f,now=1)
    assert state['task_resource_peaks'][kind]['terminal_samples']==3
    # A sparsely sampled PSS peak is never charged below 1.2 x the summed
    # RSS peak: min(1.5 x 10 GiB PSS, 1.2 x RSS).
    pss=profile(separate_task_resources=True,pack_measured_task_classes=True,max_slots=96,pss_memory_accounting=True)
    for rss,slots in ((11*gib,22),(13*gib,20)):
        state=dict(task_resource_peaks={kind:dict(peak_rss_bytes=rss,peak_pss_bytes=10*gib,
            peak_pss_charge_bytes=10*gib,pss_samples=5,dp_workers=1,terminal_samples=9)})
        _,result=R.decide_slots(pss,state,resources(96,300*gib,300*gib),[],f,now=1)
        assert result['admitted_task_class_slots'][kind]==slots


def test_unmeasured_q3_uses_same_method_bound_instead_of_configured_160_gib():
    gib=1024**3
    measured='q3:count_dp:TRUNCATED_PF:view:adapter:8:26:6'
    target='q3:count_dp:TRUNCATED_PF:view:adapter:8:20:6'   # six rounds smaller: not adjacent
    p=profile(separate_task_resources=True,pack_measured_task_classes=True,max_slots=96,
              adjacent_q3_trial_memory=True,q3_trial_memory_bytes=160*gib)
    peaks={measured:dict(peak_rss_bytes=26*gib,dp_workers=8)}
    f=feedback(0,1,ready_task_classes=[target],ready_task_class_order=[target]*8,
               mixed_task_class_quotas=True,q3_trial_runtime_cpus={target:8})
    state,offer=R.decide_slots(p,dict(task_resource_peaks=peaks),resources(96,350*gib,341*gib),[],f,now=1)
    assert offer['cold_q3_trial_classes']==[target]
    # 1.5 x the no-smaller 26 GiB sample (39 GiB), several at once.
    assert R._adjacent_q3_trial_memory(peaks,target,160*gib)==39*gib
    assert offer['admitted_task_class_slots']=={target:8}
    assert target not in state['task_resource_peaks']
    # No same-method sample of no smaller width/horizon: the configured
    # startup value remains, one attempt at a time.
    wider='q3:count_dp:TRUNCATED_PF:view:adapter:8:30:6'
    f.update(ready_task_classes=[wider],ready_task_class_order=[wider]*8,q3_trial_runtime_cpus={wider:8})
    state,offer=R.decide_slots(p,dict(task_resource_peaks=peaks),resources(96,350*gib,341*gib),[],f,now=1)
    assert R._adjacent_q3_trial_memory(peaks,wider,160*gib)==160*gib


def test_adjacent_q3_growth_uses_nearby_successes_of_exact_class():
    stem = 'q3:count_dp:TRUNCATED_PF:view:adapter:3:26:'
    target = stem + '8'
    local = {stem + str(bits): dict(peak_rss_bytes=peak,
                                   terminal_samples=5, memory_basis='PSS')
             for bits, peak in ((4, 100), (5, 180), (6, 350), (7, 700))}
    assert R._adjacent_q3_trial_memory(local, target, 0, local_peaks=local) == 2100
    assert R._adjacent_q3_trial_memory(local, target, 0) == 4200
    thin = {k: dict(v, terminal_samples=4) if k.endswith(':5') else v for k, v in local.items()}
    assert R._adjacent_q3_trial_memory(local, target, 0, local_peaks=thin) == 4200
    foreign = {k.replace(':3:26:', ':7:26:'): v for k, v in local.items()}
    assert R._adjacent_q3_trial_memory(local, target, 0, local_peaks=foreign) == 4200
    rss = {k: dict(v, memory_basis='RSS_FALLBACK') for k, v in local.items()}
    assert R._adjacent_q3_trial_memory(local, target, 0, local_peaks=rss) == 4200
    high = dict(local, **{stem + '7': dict(local[stem + '7'], peak_rss_bytes=1575)})
    assert R._adjacent_q3_trial_memory(high, target, 8000, local_peaks=high) == 10632
    far = stem + '9'
    assert R._adjacent_q3_trial_memory(local, far, 0, local_peaks=local) == 16800


def test_pbs_tuning_only_lowers_exact_local_one_bit_fallback():
    prefix = 'q3:count_dp:TRUNCATED_PF:base:worker:7:20'
    target = f'{prefix}:9'
    sample = dict(peak_rss_bytes=100, terminal_samples=5, memory_basis='PSS')
    peaks = {f'{prefix}:8': sample}
    assert R._adjacent_q3_trial_memory(peaks, target, 0, local_peaks=peaks) == 600
    assert R._adjacent_q3_trial_memory(peaks, target, 0, local_peaks=peaks,
                                     default_one_bit_growth=3) == 450
    assert R._adjacent_q3_trial_memory(peaks, target, 0, default_one_bit_growth=3) == 600
    assert R._adjacent_q3_trial_memory(peaks, f'{prefix}:10', 0, local_peaks=peaks,
                                     default_one_bit_growth=3) == 2400
    running = [dict(state='RUNNING', resource_class=target, dp_workers=7)]
    limits = dict(allowed_memory_bytes=2500, allowed_cpu_count=12)
    trial = R._cold_q3_trial(peaks, peaks, [target], running, limits, 1000,
                            {target: 7}, (), {target: {'reservation_bytes': 600}},
                            adjacent_memory=True, local_peaks=peaks, default_one_bit_growth=3)
    assert trial[target]['trial_reservation_bytes'] == 600


def test_adjacent_q3_growth_ignores_peer_peaks_already_merged_into_slot_state():
    mib = 2**20
    stem = 'q3:count_dp:TRUNCATED_PF:view:adapter:3:26:'
    target = stem + '8'
    p = profile(separate_task_resources=True, pack_measured_task_classes=True,
                adjacent_q3_trial_memory=True, max_slots=16)
    f = feedback(0, 1, ready_task_classes=[target], ready_task_class_order=[target]*4,
                 mixed_task_class_quotas=True, q3_trial_runtime_cpus={target: 4})
    bounds = resources(32, 10*1024*mib, 9*1024*mib)
    jobs = [dict(state='TRANSFERRED', terminal_success=True, resource_class=stem + str(bits),
                 peak_rss_bytes=peak*mib, terminal_samples=5, dp_workers=3)
            for bits, peak in ((4, 100), (5, 150), (6, 600), (7, 900))]
    peer = {stem + '5': dict(peak_rss_bytes=300*mib, dp_workers=3)}

    before = dict(inherited_resource_peaks=peer)
    saved, offer = R.decide_slots(p, before, bounds, jobs, f, now=1)
    assert saved['task_resource_peaks'][stem + '5']['peak_rss_bytes'] == 300*mib
    assert offer['admitted_task_class_slots'] == {target: 1}

    # The existing admission envelope retains the larger peer observation
    # through a restart. Calibration must still use only the actual local
    # 150 MiB sample, or preserve the fallback if receipts are unavailable.
    for local in (jobs, []):
        _, offer = R.decide_slots(p, saved, bounds, local, f, now=2)
        assert offer['admitted_task_class_slots'] == {target: 1}

    # Healthy local evidence still reduces the estimate.
    smaller_growth = [dict(job, peak_rss_bytes=peak*mib)
                      for job, peak in zip(jobs, (100, 180, 350, 700))]
    _, offer = R.decide_slots(p, before, bounds, smaller_growth, f, now=3)
    assert offer['admitted_task_class_slots'] == {target: 4}


def test_hchain_mixed_packing_keeps_compile_lane_without_reserving_all_ram_for_compile():
    gib=2**30
    compile='preparation:compile:HCHAIN_SCOPED:fixed:2:::HCHAIN_PRICE_LOAD_V1:shape:False:9:10:2:9'
    q3='q3:count_dp:PR_DF:view:adapter:2:26:5'
    peaks={compile:dict(peak_rss_bytes=32*gib,dp_workers=2),
           q3:dict(peak_rss_bytes=gib,dp_workers=2)}
    waiting=[compile]*40+[q3]*80
    resources_=dict(machine_mem_available_bytes=350*gib)
    args=(waiting,[compile,q3],peaks,[],resources_,96,350*gib,96)
    old=R._measured_class_slots(*args,mixed=True)
    new=R._measured_class_slots(*args,mixed=True,prefer_hchain_mix=True)
    quota=new[-1]
    assert old[-1][compile]>quota[compile]>=1
    assert quota[q3]>old[-1].get(q3,0)
    assert sum(n*R.class_memory_reservation(peaks[k]) for k,n in quota.items())<=350*gib
    assert sum(n*R._class_cpu_charge(peaks[k],96) for k,n in quota.items())<=96
    assert sum(n*R._class_cpu_charge(peaks[k],96) for k,n in quota.items()) >= 90


def test_multiple_detailed_compile_classes_keep_independent_bounded_reservations():
    gib=2**30
    base='preparation:compile:HCHAIN_SCOPED:fixed:2:::HCHAIN_PRICE_LOAD_V1:'
    small=base+'same:False:9:10:2:9'
    bigger=base+'observed:False:10:11:2:10'
    active=base+'same:False:10:11:2:10'
    ready=base+'new:False:10:11:2:10'
    measured={small:dict(peak_rss_bytes=38*gib,dp_workers=2),
              bigger:dict(peak_rss_bytes=12*gib,dp_workers=2)}
    bounds=resources(cpu=96,memory=350*gib,free=346*gib)
    # Exact-shape upward trial still charges fourfold growth.
    assert R._adjacent_hchain_price_peak(measured,R._detailed_hchain_price_class(active))==152*gib
    # A different shape has comparable no-smaller work, retains 4x that
    # peak AND 2x the largest compatible peak as the floor.
    assert R._nearby_compile_shape_peak(measured,R._detailed_hchain_price_class(ready))==76*gib
    assert R._nearby_compile_shape_peak({small:measured[small]},R._detailed_hchain_price_class(ready))==152*gib
    admitted=R._cold_hchain_preparation_trial(measured,measured,[ready,active],{active},bounds,
                                                2*gib,compile_shape_trials=True)
    assert set(admitted)=={active,ready}
    owner=dict(state='RUNNING',resource_class=active,current_rss_bytes=4*gib)
    quota=R._measured_class_slots([ready]*10,[ready],admitted,[owner],bounds,96,350*gib,96,mixed=True)[-1]
    assert quota=={ready:1}
    assert sum(R.class_memory_reservation(admitted[k]) for k in (ready,active))<=350*gib
    # On later polls keep both owned reservations; no fallback to an
    # unconstrained unknown class simply because two trials are now active.
    assert set(R._cold_hchain_preparation_trial(measured,measured,[ready],{active,ready},bounds,
                                                2*gib,compile_shape_trials=True))=={active,ready}
    assert not R._cold_hchain_preparation_trial(measured,measured,[ready],{active,ready},bounds,
                                                2*gib,compile_shape_trials=False)


def test_compile_reservation_uses_tighter_compatible_serial_bound_and_two_axes():
    gib=2**30
    base='preparation:compile:HCHAIN_SCOPED:fixed:'
    detail=':::HCHAIN_PRICE_LOAD_V1:'
    serial=lambda s,b:base+'1'+detail+s+':False:'+b
    parallel=lambda s,b:base+'2'+detail+s+':False:'+b
    same=parallel('same','10:11:2:10')
    new=parallel('new','10:11:2:10')
    measured={
        parallel('same','9:10:2:9'):dict(peak_rss_bytes=38*gib,dp_workers=2),
        serial('same','9:10:2:9'):dict(peak_rss_bytes=16*gib,dp_workers=1),
        serial('comparable','10:11:2:10'):dict(peak_rss_bytes=12*gib,dp_workers=1),
    }
    r=resources(cpu=96,memory=350*gib,free=346*gib)
    trials=R._cold_hchain_preparation_trial(measured,measured,[same,new],{same},r,
                                           2*gib,compile_shape_trials=True)
    assert trials[same]['peak_rss_bytes']==128*gib  # 8x same-shape smaller serial
    assert trials[new]['peak_rss_bytes']==96*gib   # 2 axes x 4 shape margin
    assert sum(R.class_memory_reservation(v) for v in trials.values())==336*gib
    # Wrong source, smaller serial bins, or unrelated stages cannot provide
    # a cross-axis/cross-shape bound.
    target=R._detailed_hchain_price_class(new)
    assert R._parallel_axis_compile_shape_peak({serial('same','9:10:2:9'):measured[serial('same','9:10:2:9')]},target) is None
    assert R._parallel_axis_compile_shape_peak({serial('comparable','10:11:2:10').replace(':fixed:',':other:'):dict(peak_rss_bytes=gib)},target) is None


def test_serial_surrogate_cannot_erase_large_observed_parallel_peak():
    gib=2**30
    prefix='preparation:compile:HCHAIN_SCOPED:fixed:'
    shape=':::HCHAIN_PRICE_LOAD_V1:same:False:'
    target=prefix+'2'+shape+'10:11:2:10'
    observed=prefix+'2'+shape+'9:10:2:9'
    serial=prefix+'1'+shape+'9:10:2:9'
    samples={observed:dict(peak_rss_bytes=30*gib),serial:dict(peak_rss_bytes=gib)}
    r=resources(cpu=96,memory=350*gib,free=350*gib)
    trial=R._cold_hchain_preparation_trial(samples,samples,[target],set(),r,
                                           2*gib,compile_shape_trials=True)
    assert trial[target]['peak_rss_bytes']==60*gib  # retain 2x actual parallel floor


def test_owned_cpu_recent_rate_before_complete_window():
    from trottertracks.rpe_q3_resources import owned_cpu_observation, owned_sample_changed, seen_cpu_cores
    stamp=lambda t:{'clock_id':'clock','monotonic':t}
    first=owned_cpu_observation({'cpu_seconds':0,'cpu_sample_consistent':True},{},stamp(10),window_seconds=5.)
    assert 'recent_cpu_cores' not in first and seen_cpu_cores(first)==0
    short=owned_cpu_observation({'cpu_seconds':1.8,'cpu_sample_consistent':True},first,stamp(12),window_seconds=5.)
    assert short['observed_cpu_cores']==0 and short['cpu_baseline']==first['cpu_baseline']
    assert short['recent_cpu_cores']==0.9 and seen_cpu_cores(short)==0.9
    tiny=owned_cpu_observation({'cpu_seconds':0.5,'cpu_sample_consistent':True},first,stamp(10.5),window_seconds=5.)
    assert 'recent_cpu_cores' not in tiny
    full=owned_cpu_observation({'cpu_seconds':5,'cpu_sample_consistent':True},short,stamp(15),window_seconds=5.)
    assert full['observed_cpu_cores']==1 and full['recent_cpu_cores']==1 and full['cpu_baseline']['monotonic']==15
    # The per-sample rate alone does not force a durable rewrite.
    assert not owned_sample_changed(dict(short, recent_cpu_cores=0.1), short)


def test_shared_node_readiness_headroom_counts_only_own_lane():
    from trottertracks.rpe_q3_resources import pbs_readiness_headroom, shared_node_cpus
    resources=dict(machine_cpu_count=96,allowed_cpu_count=48,allocation_bounds_complete=True,
                   machine_mem_available_bytes=300*1024**3)
    # Node-wide 49% busy: the old rule leaves one check for a 48-CPU lane.
    assert pbs_readiness_headroom(resources,49.)==1
    assert pbs_readiness_headroom(resources,49.,own_cpu_cores=30.,node_cpus=96)==18
    assert pbs_readiness_headroom(resources,99.,own_cpu_cores=30.,node_cpus=96)==1
    assert pbs_readiness_headroom(dict(resources,allowed_cpu_count=96),49.,own_cpu_cores=30.,node_cpus=96)==48
    assert shared_node_cpus(dict(slot_policy=dict(resource_limits=dict(cpu_count=48,shared_node_cpu_count=96))))==96
    assert shared_node_cpus(dict(slot_policy=dict(resource_limits=dict(cpu_count=94))))is None
    assert shared_node_cpus({}) is None
