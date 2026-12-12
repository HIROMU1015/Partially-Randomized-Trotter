"""Synthetic process telemetry and scheduling tests, no scientific execution."""
import math
from pathlib import Path
from trottertracks import rpe_q3_resources as R

G=1024**3
COLD='q3:count_dp:FULL_PF:view:adapter:3:18:10'
LIGHT='preparation:audit:HCHAIN_SCOPED:fixed:2:::fixture'
LONG='q3:count_dp:FULL_PF:view:adapter:3:20:8'


def put(p,val):
    p.parent.mkdir(parents=True,exist_ok=True);p.write_text(val)


def test_pss_is_complete_tree_and_independent_of_rss(tmp_path):
    for pid,rss,pss,swap,children in ((11,100,40,5,'12'),(12,100,40,3,'')):
        p=tmp_path/str(pid)
        put(p/'status',f'VmRSS: {rss} kB\nVmHWM: 120 kB\n')
        put(p/'smaps_rollup',f'Rss: {rss} kB\nPss: {pss} kB\nSwapPss: {swap} kB\nPrivate_Dirty: 30 kB\n')
        vals=['R']+['0']*20
        put(p/'stat',f'{pid} (owned) '+' '.join(vals))
        put(p/'task'/str(pid)/'children',children)
    sample=R.owned_tree_sample(11,proc_root=tmp_path,include_pss=True)
    assert sample['rss_bytes']==200*1024
    assert sample['pss_bytes']==80*1024 and sample['swap_pss_bytes']==8*1024
    assert sample['private_dirty_bytes']==60*1024
    (tmp_path/'12/smaps_rollup').unlink()
    partial=R.owned_tree_sample(11,proc_root=tmp_path,include_pss=True)
    assert partial['rss_bytes']==200*1024 and partial['pss_bytes'] is None
    assert partial['private_dirty_bytes'] is None


def test_pss_history_is_fresh_and_unmaterialized_swap_not_lost():
    clock=lambda t:dict(clock_id='node:boot',monotonic=t)
    p=R.owned_pss_observation(dict(pss_bytes=5*G,swap_pss_bytes=G),{},clock(0))
    p=R.owned_pss_observation(dict(pss_bytes=6*G,swap_pss_bytes=G),p,clock(5))
    assert p['peak_pss_bytes']==6*G and p['peak_pss_charge_bytes']==7*G
    assert p['pss_history'][-1]['bytes']==7*G
    x=R._allocation_memory_view(dict(p,peak_rss_bytes=99*G,current_rss_bytes=99*G),active=True,clock=clock(7))
    assert x['peak_rss_bytes']==7*G and x['current_rss_bytes']==6*G
    assert R._allocation_memory_view(dict(p,peak_rss_bytes=99*G),active=True,clock=clock(20))['peak_rss_bytes']==99*G
    bad=R.owned_pss_observation(dict(pss_bytes=None),p,clock(10))
    assert bad['current_pss_bytes'] is None and not bad['pss_history'] and bad['peak_pss_bytes']==6*G


def profile():
    return dict(dp_workers=4,slots=1,slot_policy=dict(mode='auto',initial_slots=1,
        separate_task_resources=True,pack_measured_task_classes=True,
        pss_memory_accounting=True,dynamic_cold_q3_backfill=True))


def resources(free=45*G):
    return dict(allowed_cpu_count=16,allowed_memory_bytes=64*G,
                machine_mem_available_bytes=free,allocation_bounds_complete=True)


def raw_peaks():
    return {LIGHT:dict(peak_rss_bytes=8*G,peak_pss_bytes=G,peak_pss_charge_bytes=G,
                       pss_samples=5,dp_workers=1,max_wall_seconds=10),
            LONG:dict(peak_rss_bytes=4*G,dp_workers=4,max_wall_seconds=500)}


def cold_job(times=(80,85,90,95), values=(8,8,9,9)):
    history=[dict(clock_id='node:boot',monotonic=t,bytes=v*G) for t,v in zip(times,values)]
    return dict(state='RUNNING',resource_class=COLD,attempt_id='owned',dp_workers=4,
                peak_rss_bytes=150*G,current_rss_bytes=150*G,
                peak_pss_bytes=max(values)*G,peak_pss_charge_bytes=max(values)*G,pss_samples=len(values),
                current_pss_bytes=values[-1]*G,current_pss_charge_bytes=values[-1]*G,
                pss_history=history,pss_last_attempt=dict(clock_id='node:boot',monotonic=times[-1]))


def feedback():
    return dict(ready_task_classes=[COLD,LIGHT,LONG],ready_task_class_order=[COLD,LIGHT,LIGHT,LONG],
                mixed_task_class_quotas=True,usable_results=1,measurement_seconds=10,
                controller_invocation='test',ready_task_class_seconds_upper={LIGHT:10,LONG:500})


def test_growth_limited_light_parallelism_and_raw_rss_preservation(monkeypatch):
    monkeypatch.setattr(R,'stamp',lambda:dict(clock_id='node:boot',monotonic=100,epoch=100))
    previous=dict(task_resource_peaks=raw_peaks(),isolated_resource_class=COLD)
    state,offer=R.decide_slots(profile(),previous,resources(),[cold_job()],feedback(),now=100)
    assert offer['stage']=='GROWTH_BOUNDED_LIGHT_BACKFILL'
    assert offer['admitted_task_class_slots']=={LIGHT:2}
    assert offer['capacity']==3 and COLD not in offer['admitted_task_classes'] and LONG not in offer['admitted_task_classes']
    assert state['task_resource_peaks'][LIGHT]['peak_rss_bytes']==8*G
    assert state['task_resource_peaks'][LIGHT]['peak_pss_bytes']==G
    assert COLD not in state['task_resource_peaks']  # running is not a measured class
    assert offer['memory_accounting']=='PSS_WHEN_COMPLETE_ELSE_RSS'
    # Growth or absence of a fresh complete sample suppresses new admissions.
    for job in (cold_job(values=(8,12,20,35)),cold_job(times=(50,55,60,65))):
        # An already running light job drains rather than being signalled.
        active_light=dict(state='RUNNING',resource_class=LIGHT,dp_workers=1,peak_rss_bytes=G,current_rss_bytes=G)
        new,off=R.decide_slots(profile(),state,resources(20*G),[job,active_light],feedback(),now=100)
        assert off['slots']==0
        assert off['occupied']==2


def test_pss_class_forecast_preserves_old_rss_fallback(monkeypatch):
    monkeypatch.setattr(R,'stamp',lambda:dict(clock_id='node:boot',monotonic=100,epoch=100))
    state,offer=R.decide_slots(profile(),dict(task_resource_peaks=raw_peaks()),resources(50*G),[],
        dict(ready_task_classes=[LIGHT],ready_task_class_order=[LIGHT]*6,mixed_task_class_quotas=True),now=100)
    assert offer['admitted_task_class_slots']=={LIGHT:6}
    assert offer['peak_job_rss_bytes']==8*G
    assert offer['peak_job_memory_bytes']==G
    assert state['task_resource_peaks'][LONG]['peak_rss_bytes']==4*G
    assert 'peak_pss_bytes' not in state['task_resource_peaks'][LONG]
    assert R._allocation_memory_view(dict(peak_rss_bytes=5*G))['peak_rss_bytes']==5*G


def test_isolated_compile_can_share_only_with_short_measured_work(monkeypatch):
    monkeypatch.setattr(R, 'stamp', lambda: dict(clock_id='node:boot', monotonic=100, epoch=100))
    compile_kind = 'preparation:compile:HCHAIN_SCOPED:fixed:2:::fixture'
    job = dict(cold_job(values=(8, 8, 8, 8)), resource_class=compile_kind, dp_workers=2)
    prior = dict(task_resource_peaks=raw_peaks(), isolated_resource_class=compile_kind)
    f = dict(feedback(), ready_task_class_order=[compile_kind, LIGHT, LONG])
    p = profile()
    _, off = R.decide_slots(p, prior, resources(), [job], f, now=100)
    assert off['slots'] == 0
    p['slot_policy']['dynamic_cold_compile_backfill'] = True
    _, off = R.decide_slots(p, prior, resources(), [job], f, now=100)
    assert off['slots'] == 0  # only prelaunch PSS has been observed
    start = dict(clock_id='node:boot', monotonic=84)
    job['compile_start_clock'] = start
    _, off = R.decide_slots(p, prior, resources(), [job], f, now=100)
    assert off['admitted_task_class_slots'] == {LIGHT: 1}
    assert off['stage'] == 'GROWTH_BOUNDED_LIGHT_BACKFILL'
    # Preserve recent and previous phase headroom when memory climbs or drops.
    for values in ((8, 12, 20, 35), (28, 25, 12, 8)):
        observed = dict(cold_job(values=values), resource_class=compile_kind, compile_start_clock=start)
        _, off = R.decide_slots(p, prior, resources(26*G), [observed], f, now=100)
        assert off['slots'] == 0 and off['occupied'] == 1
    # A waiting compile cannot share under the isolated-trial rule until its
    # own process has started and yielded fresh PSS samples.
    _, off = R.decide_slots(p, prior, resources(), [dict(job, state='STARTING')], f, now=100)
    assert off['slots'] == 0


def test_isolated_compile_reserves_unused_declared_memory_before_backfill(monkeypatch):
    monkeypatch.setattr(R, 'stamp', lambda: dict(clock_id='node:boot', monotonic=100, epoch=100))
    kind = 'preparation:compile:HCHAIN_SCOPED:fixed:2:::fixture'
    job = dict(cold_job(values=(8, 8, 8, 8)), resource_class=kind, dp_workers=2,
               compile_start_clock=dict(clock_id='node:boot', monotonic=84))
    prior = dict(task_resource_peaks=raw_peaks(), isolated_resource_class=kind)
    f = dict(feedback(), ready_task_class_order=[kind, LIGHT])
    p = profile()
    p['slot_policy']['dynamic_cold_compile_backfill'] = True

    _, offer = R.decide_slots(p, prior, resources(), [dict(job, declared_memory_bytes=32*G)], f, now=100)
    assert offer['admitted_task_class_slots'] == {LIGHT: 1}
    assert offer['growth_bounded_backfill']['growth_reserve_bytes'] == 24*G

    for lead, facts in (
        (dict(job, declared_memory_bytes=64*G), f),
        (job, dict(f, declared_task_class_resources={
            kind: dict(memory_bytes=64*G, explicit_memory_bytes=64*G, cpu=2)})),
    ):
        _, offer = R.decide_slots(p, prior, resources(), [lead], facts, now=100)
        assert offer['slots'] == 0
        assert offer['occupied'] == 1


def test_mixed_compile_reservations_can_backfill_only_measured_short_q3(monkeypatch):
    clock=dict(clock_id='node:boot',monotonic=100,epoch=100)
    monkeypatch.setattr(R,'stamp',lambda:clock)
    first='preparation:compile:HCHAIN_SCOPED:fixed:2:::first'
    second='preparation:compile:HCHAIN_SCOPED:fixed:2:::second'
    next_compile='preparation:compile:HCHAIN_SCOPED:fixed:2:::next'
    short='q3:count_dp:FULL_PF:view:adapter:3:10:8'
    job=dict(cold_job(values=(8,8,8,8)),dp_workers=2,
             compile_start_clock=dict(clock_id='node:boot',monotonic=84))
    leads=[dict(job,resource_class=first),dict(job,resource_class=second,attempt_id='other')]
    p=profile()
    p['slot_policy'].update(dynamic_cold_compile_backfill=True,mixed_cold_preparation_trials=True,
                            mixed_hchain_compile_shape_trials=True,preparation_trial_memory_bytes=32*G)
    peaks=raw_peaks()
    peaks[short]=dict(peaks[LIGHT])
    prior=dict(task_resource_peaks=peaks)
    waiting=[short,short,LIGHT,LONG,next_compile]
    f=dict(feedback(),ready_task_classes=waiting,ready_task_class_order=waiting)
    reservation=dict(peak_rss_bytes=32*G,trial_reservation_bytes=32*G,dp_workers=2)
    monkeypatch.setattr(R,'_cold_hchain_preparation_trial',
                        lambda *args,**kwargs: {k:dict(reservation) for k in (first,second,next_compile)})
    _,offer=R.decide_slots(p,prior,resources(60*G),leads,f,now=100)
    assert offer['admitted_task_class_slots']=={short:2}
    assert offer['growth_bounded_backfill']['growth_reserve_bytes']==math.ceil(.6*64*G)
    assert offer['occupied']==2
    for blockers,values in (
        (leads,resources(35*G)),
        ([leads[0],dict(leads[1],compile_start_clock=dict(clock,monotonic=93))],resources(60*G)),
        ([leads[0],dict(leads[1],declared_memory_bytes=40*G)],resources(60*G)),
    ):
        _,offer=R.decide_slots(p,prior,values,blockers,f,now=100)
        assert offer['slots']==0 and offer['occupied']==2
    f['ready_task_class_order']=[next_compile,*waiting[:-1]]
    _,offer=R.decide_slots(p,prior,resources(60*G),leads,f,now=100)
    assert offer['slots']==0  # preserve the next compile's drain


def test_short_ready_classes_get_bounded_turn_before_isolated_start(monkeypatch):
    monkeypatch.setattr(R,'stamp',lambda:dict(clock_id='node:boot',monotonic=100,epoch=100))
    state,offer=R.decide_slots(profile(),dict(task_resource_peaks=raw_peaks()),resources(),[],feedback(),now=1)
    assert offer['admitted_task_classes']==[LIGHT]
    state,offer=R.decide_slots(profile(),state,resources(),[],feedback(),now=200)
    assert offer['stage']=='ISOLATED_RESOURCE_CLASS_TRIAL'
    assert offer['admitted_task_classes']==[COLD] and offer['capacity']==1


def test_incomplete_pss_and_explicit_light_reservation(monkeypatch):
    monkeypatch.setattr(R,'stamp',lambda:dict(clock_id='node:boot',monotonic=100,epoch=100))
    incomplete=dict(peak_rss_bytes=8*G,peak_pss_bytes=G,peak_pss_charge_bytes=None,pss_samples=9)
    assert R._allocation_memory_view(incomplete)['peak_rss_bytes']==8*G
    assert R.terminal_memory_metrics(incomplete,{})=={}
    f=feedback()
    f['declared_task_class_resources']={LIGHT:dict(memory_bytes=12*G,cpu=1)}
    state,offer=R.decide_slots(profile(),dict(task_resource_peaks=raw_peaks(),isolated_resource_class=COLD),
                              resources(),[cold_job()],f,now=100)
    assert offer['slots']==0


def test_preparation_forecast_separates_pss_and_rss(monkeypatch):
    target=dict(family='PF_STEP_COUNT_V1',shape=['H4','FULL'],provider='PF_COMPILE',
                stage='compile',source='fixed',parallel_axes=False,
                peak_units=10,total_units=20,path_units=20,axis_jobs=2)
    monkeypatch.setattr(R,'preparation_workload',lambda request:target)
    raw=dict(workload=target,cpu_count=2,peak_rss_bytes=8000,completed=True,host='local')
    pss=dict(raw,peak_pss_bytes=1000,peak_pss_charge_bytes=1200,pss_samples=3)
    index=R.PreparationForecastIndex([raw,pss])
    a=index.forecast({},cpu_count=2,host='local')
    b=index.forecast({},cpu_count=2,host='local',prefer_pss=True)
    assert a['memory_bytes']==12000 and b['memory_bytes']==1800
    assert R.comparable_preparation_memory({},[raw,pss],cpu_count=2,host='local',prefer_pss=True)==1800
    assert index.forecast({},cpu_count=2,host='foreign',prefer_pss=True)['memory_bytes']==12000
def test_pbs_backfill_tuning_expires_and_requires_the_node_clock(tmp_path):
    import json

    from trottertracks.rpe_q3_worker import pbs_backfill_tuning

    path = tmp_path / 'tuning.json'
    data = dict(clock_id='node:current-boot', until_monotonic=120, window_seconds=90, one_bit_growth=3.5)
    clock = dict(clock_id=data['clock_id'], monotonic=60)
    path.write_text(json.dumps(data))
    assert pbs_backfill_tuning(path, clock) == dict(dynamic_backfill_max_seconds=90,
                                                  q3_default_one_bit_growth=3.5)
    assert not pbs_backfill_tuning(path, dict(clock, monotonic=120))
    assert not pbs_backfill_tuning(path, dict(clock, clock_id='node:old-boot'))
    path.write_text(json.dumps(dict(data, overlap_pilot=True)))
    assert pbs_backfill_tuning(path, clock)['pbs_overlap_pilot'] is True
    path.write_text(json.dumps(dict(data, one_bit_growth=2)))
    assert not pbs_backfill_tuning(path, clock)


def test_pbs_overlap_pilot_uses_headroom_without_reopening_unknown_classes():
    ready = 'q3:count_dp:PR_DF:view:adapter:1:26:7'
    unmeasured = 'q3:count_dp:TRUNCATED_PF:view:adapter:1:26:9'
    clock = dict(clock_id='node:boot', monotonic=30)
    report = dict(stage='DECLARED_OR_MEASURED_TASK_HEADROOM', occupied=3, slots=0,
                  occupied_cpu_cores=4, limits=dict(memory_slots=3, cpu_slots=16),
                  resources=dict(allowed_memory_bytes=100*G, allowed_cpu_count=16,
                                 machine_mem_available_bytes=85*G, allocation_bounds_complete=True),
                  feedback=dict(mixed_task_class_quotas=True, ready_jobs_now=8,
                      ready_task_class_order=[unmeasured, ready, ready, ready, ready, ready, ready, ready, ready],
                      declared_task_class_resources={ready: dict(cpu=2)}))
    job = dict(state='RUNNING', resource_class=unmeasured, memory_basis='PSS',
               current_pss_charge_bytes=5*G,
               pss_history=[dict(clock_id='node:boot', monotonic=t, bytes=5*G) for t in (12,20,28)])
    peaked = dict(peak_rss_bytes=30*G, trial_reservation_bytes=30*G)
    light = dict(peak_rss_bytes=2*G, memory_basis='PSS', terminal_samples=10, dp_workers=1)
    test = lambda r, jobs: R._pbs_overlap_offer(r, jobs, {ready: light}, {unmeasured: peaked},
                                               {'max_slots':16}, clock)
    offer = test(report, [job]*3)
    assert offer['quotas'] == {ready:6}
    assert offer['growth_guard_bytes'] == 50*G
    scarce = dict(report, resources=dict(report['resources'], remaining_group_memory_bytes=51*G))
    assert test(scarce, [job]*3)['slots'] == 0
    assert test(report, [job, job, dict(job, state='STARTING')]) is None
    assert test(dict(report, limits=dict(memory_slots=3, cpu_slots=3)), [job]*3) is None
