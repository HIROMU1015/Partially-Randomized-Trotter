"""Artificial coverage of post-rollout operational fixes, no scientific leaves."""
from collections import OrderedDict
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import threading
import json

import pytest

from trottertracks import rpe_preparation_bridge as B
from trottertracks import rpe_pbs_offline as P
from trottertracks import rpe_optimizer_concurrent as O
from trottertracks import rpe_worker_storage as S
from trottertracks import pr_candidate_completion as C
from trottertracks.rpe_preparation_worker import digest, select_preparation_profile, preparation_profile_core
import run_rpe_pbs_storage_worker as W


def test_git_missing_probe_reuses_only_short_lived_negative_results(tmp_path,monkeypatch):
    bridge=B.DistributedPreparationBridge(SimpleNamespace(run_dir=tmp_path),tmp_path)
    now=[100.]
    monkeypatch.setattr(B.time,'monotonic',lambda:now[0])
    expr='a'*40+'^{commit}'
    calls=[]
    def missing(data):
        calls.append(data)
        return SimpleNamespace(stdout=expr+' missing\n')
    assert bridge._probe_git_inputs('repo',[expr],missing) is None
    assert bridge._probe_git_inputs('repo',[expr],missing) is None
    assert len(calls)==1
    assert bridge._probe_git_inputs('other',[expr],missing) is None
    now[0]+=11
    def present(data):
        calls.append(data)
        return SimpleNamespace(stdout='a'*40+' commit 2\n')
    assert bridge._probe_git_inputs('repo',[expr],present)==[('a'*40,'commit')]
    # A previously found object can be removed; do not accept positive cache.
    assert bridge._probe_git_inputs('repo',[expr],missing) is None
    assert len(calls)==4


@pytest.mark.parametrize('provider',['DF_SIGNALS','PF_SIGNALS','HCHAIN_SCOPED'])
def test_independent_preparation_storage_pause_is_not_candidate_hold(provider):
    ex=object.__new__(O.DistributedExecutor)
    ex.distributed={'independent_local_search':True,'execution_hosts':['local'],'preparation_profiles':{'local':{}}}
    ex.pbs_manager=None
    ex.hosts={'local':{'accepting_new_jobs':False,'resource_report':{'storage':{'reason':'STORAGE_USAGE_UNAVAILABLE'}}}}
    ex._host_admission_policy=lambda:(None,None)
    ex._host_admission=lambda *_:dict(accepting=True,max_slots=None,optional=False)
    ex._host_supports_stage=lambda *_:True
    req={'request':{'preparation':{'provider':provider}},'decision':{'eligible_host_ids':[]}}
    assert ex._preparation_probe_hold(req) is None
    ex.hosts['local']['resource_report']['storage']['reason']='STORAGE_LIMIT_REACHED'
    assert ex._preparation_probe_hold(req)['host_reasons']=={'local':'STORAGE_LIMIT_REACHED'}


def h8_profiles():
    problem={'problem':{'system':'H8'}}
    spec={'hchain':{'provider_source':{'commit':P._H8_PARALLEL_PRICE_SOURCE}}}
    def rule(stage):
        return dict(provider='HCHAIN_SCOPED',stage=stage,source_commit=P._H8_PARALLEL_PRICE_SOURCE,
                    profile=dict(host_id='local',task_cpu_count=1,root='/fixed'))
    selected={'host_id':'local','slot_policy':{'resource_limits':{'cpu_count':96}},
              'preparation_profiles':[rule(s) for s in ('signal','compile','audit')]}
    return problem,spec,selected


@pytest.mark.parametrize('system',['H6','H8'])
def test_h8_parallel_compile_profile_and_handoff_are_exact(system):
    problem,spec,old=h8_profiles()
    problem['problem']['system']=system
    new=deepcopy(old)
    P.parallel_hchain_compile_profile(problem,spec,new)
    assert [r['profile']['task_cpu_count'] for r in new['preparation_profiles']]==[1,2,1]
    migrated=deepcopy(old)
    P.migrate_parallel_hchain_compile_profile(migrated, new, source=P._parallel_compile_source(problem, spec))
    assert migrated==new and old['preparation_profiles'][1]['profile']['task_cpu_count']==1
    for bad_problem,bad_spec in (({'problem':{'system':'H4'}},spec),(problem,{'hchain':{'provider_source':{'commit':'other'}}})):
        copy=deepcopy(old);P.parallel_hchain_compile_profile(bad_problem,bad_spec,copy)
        assert copy==old


@pytest.mark.parametrize('system', ['H2', 'H4'])
def test_new_scoped_compile_uses_two_cpus_and_migrates_only_matching_profiles(system):
    problem, spec, old = h8_profiles()
    problem['problem']['system'] = system
    source = 'a'*40
    spec['hchain'].update(provider_source=dict(commit=source), provider_directory='scripts/h2_df',
                          parallel_price_axes=True)
    for rule in old['preparation_profiles']:
        rule['source_commit'] = source

    new = deepcopy(old)
    P.parallel_hchain_compile_profile(problem, spec, new)
    assert [r['profile']['task_cpu_count'] for r in new['preparation_profiles']] == [1, 2, 1]
    migrated = deepcopy(old)
    P.migrate_parallel_hchain_compile_profile(migrated, new, source=source)
    assert migrated == new
    unsupported = deepcopy(old)
    P.parallel_hchain_compile_profile(problem, {'hchain': dict(spec['hchain'], parallel_price_axes=False)}, unsupported)
    assert unsupported == old

    request = dict(preparation=dict(provider='HCHAIN_SCOPED', stage='compile', source=dict(commit=source)))
    previous = preparation_profile_core(select_preparation_profile(old, {'request': request}))
    assignment = dict(request=request, attempt_id='owned', host_execution_profile=previous,
                      host_execution_profile_sha256=digest(previous))
    assert select_preparation_profile(new, assignment)['task_cpu_count'] == 1
    executor = object.__new__(O.DistributedExecutor)
    executor._independent_local_host = lambda host: host == 'local'
    executor._configured_preparation_profile = lambda _: new
    saved = dict(execution_profiles={'local': previous}, eligible_host_ids=['local'])
    assert executor._preparation_runtime_readiness_update(request, saved)['eligible_host_ids'] == []


def test_h8_parallel_compile_rechecks_only_unowned_previous_cpu_proof():
    problem,spec,old=h8_profiles()
    new=deepcopy(old);P.parallel_hchain_compile_profile(problem,spec,new)
    request=dict(route={'kind':'preparation'},preparation=dict(provider='HCHAIN_SCOPED',
        stage='compile',source={'commit':P._H8_PARALLEL_PRICE_SOURCE}))
    previous=preparation_profile_core(select_preparation_profile(old,{'request':request}))
    row=dict(job_id='job',state='QUEUED',attempt_id=None,detail={},request=request,
        contract={'evaluation':{'fixed':True}},eligibility=dict(eligible_host_ids=['local'],
        host_fingerprints={'local':'old'},execution_profiles={'local':previous},reasons=[]))
    ex=object.__new__(O.DistributedExecutor)
    ex.distributed={'independent_local_search':True,'execution_hosts':['local'],
                    'preparation_profiles':{'local':new}}
    ex.state=SimpleNamespace(approved=True)
    ex.preparation_pending={}
    saved=[];updated=[]
    def set_eligibility(job,decision,*,retain_queued):
        assert retain_queued;updated.append(decision)
    ex.store=SimpleNamespace(save_preparation_readiness=lambda x:saved.append(x),
        set_eligibility=set_eligibility,row=lambda job:dict(row,eligibility=updated[-1]))
    for wrong in (dict(row,attempt_id='owned'),dict(row,state='RUNNING'),dict(row,detail={'prelaunch_recovery':True})):
        assert ex._restore_changed_preparation_readiness(wrong) is None
    result=ex._restore_changed_preparation_readiness(row)
    assert result['state']=='QUEUED' and not result['eligibility']['eligible_host_ids']
    assert result['contract']==row['contract'] and result['request']==request
    assert saved[-1]['job']['decision']==updated[-1]


def test_legacy_spectral_signal_uses_common_adapter_only_for_new_ownership():
    _, _, old = h8_profiles()
    historical = old['preparation_profiles'][0]['profile']
    historical.update(task_cpu_count=2, preparation_adapter_root='/old',
                      preparation_adapter_manifest={'commit':'a'*40, 'files':{}})
    new = deepcopy(old)
    new['common_signal_adapter'] = P.common_signal_adapter(Path(__file__).resolve().parents[1], 'b'*40)
    request = dict(preparation=dict(provider='HCHAIN_SCOPED',stage='signal',
        source={'commit':P._H8_PARALLEL_PRICE_SOURCE},
        command=['--spectral-signals','--targets','["a"]']))
    previous = preparation_profile_core(select_preparation_profile(old, {'request':request}))
    selected = select_preparation_profile(new, {'request':request})
    assert selected['preparation_adapter_manifest']['commit'] == 'b'*40
    assert 'src/trottertracks/rpe_hchain_signal_primitives.py' in selected['preparation_adapter_manifest']['files']
    assert selected['root'] == historical['root'] and selected['task_cpu_count'] == 2
    assignment = dict(request=request, attempt_id='owned', host_execution_profile=previous,
                      host_execution_profile_sha256=digest(previous))
    assert preparation_profile_core(select_preparation_profile(new, assignment)) == previous
    pinned = dict(preparation=dict(request['preparation'], required_adapter_commit='a'*40))
    assert select_preparation_profile(new, {'request':pinned})['preparation_adapter_root'] == '/old'
    executor = object.__new__(O.DistributedExecutor)
    executor._independent_local_host = lambda host: host == 'local'
    executor._configured_preparation_profile = lambda _: new
    saved = dict(execution_profiles={'local': previous}, eligible_host_ids=['local'])
    assert executor._preparation_runtime_readiness_update(request, saved)['eligible_host_ids'] == []


@pytest.mark.parametrize('legacy', [True, False])
@pytest.mark.parametrize('node_cpus', [3, 96])
def test_common_outer_power_cpu_budget_follows_preparation_assignment(tmp_path, legacy, node_cpus):
    from trottertracks.rpe_preparation_artifacts import ArtifactCache
    from trottertracks.rpe_q3_resources import runtime_cpu_footprint

    _, _, base = h8_profiles()
    profile = base['preparation_profiles'][0]['profile']
    root = Path(__file__).resolve().parents[1]
    common = base['common_signal_adapter'] = P.common_signal_adapter(root, 'b'*40)
    profile.update(task_cpu_count=2)
    profile.update(
        dict(preparation_adapter_root='/old', preparation_adapter_manifest={'commit':'a'*40, 'files':{}})
        if legacy else common)
    base['slot_policy']['resource_limits']['cpu_count'] = node_cpus
    cache = ArtifactCache(tmp_path/'cas')
    path = tmp_path/'PLAN.json'
    plan = dict(cases=[dict(rounds=[
        dict(id='long', q=4096, R_outer=1259),
        dict(id='short', q=8, R_outer=1259),
        dict(id='full', q=4096, R_outer=None),
    ])])
    if not legacy:
        plan.update(signal_backend=dict(mode='auto', spectral_tail=True, shared_primitives=True))
    path.write_text(json.dumps(plan))
    sha = cache.put_file(path)
    prep = dict(provider='HCHAIN_SCOPED', stage='signal', source={'commit':P._H8_PARALLEL_PRICE_SOURCE},
                inputs={'PLAN.json':sha})
    if not legacy:
        prep['required_adapter_files'] = common['preparation_adapter_manifest']['files']

    def request(*cells):
        command = ['--targets', json.dumps([[cell, 0] for cell in cells])]
        if legacy:
            command.append('--spectral-signals')
        return dict(request_id='fixture', preparation=dict(prep, command=command))

    executor = object.__new__(O.DistributedExecutor)
    executor.artifact_cache = cache
    executor._independent_local_host = lambda host: host == 'local'
    executor._configured_preparation_profile = lambda host: base
    executor._task_release = lambda req, host: None
    req = request('long')
    previous = preparation_profile_core(select_preparation_profile(
        dict(base, common_signal_adapter=None) if legacy else base, {'request':req}))
    # A queued release retry gets a fresh proof for the wider profile.
    saved = dict(execution_profiles={'local':previous}, eligible_host_ids=['local'])
    assert executor._preparation_runtime_readiness_update(req, saved)['eligible_host_ids'] == []
    assignment = executor._pending_preparation_assignment({'request':req}, 'local')
    bound = assignment['host_execution_profile']
    assert bound['preparation_adapter_manifest']['commit'] == 'b'*40
    assert runtime_cpu_footprint(bound, request=req) == min(node_cpus, 4)
    # Metadata check and the worker spool both preserve the width without
    # opening a PLAN packet while accepting an assignment.
    selected = select_preparation_profile(base, assignment)
    assert preparation_profile_core(selected) == bound
    claimed = dict(assignment, attempt_id='fresh')
    assert preparation_profile_core(select_preparation_profile(selected, claimed)) == bound
    assert preparation_profile_core(select_preparation_profile(base, dict(claimed,
        host_execution_profile=previous, host_execution_profile_sha256=digest(previous)))) == previous
    light = executor._pending_preparation_assignment({'request':request('short', 'full')}, 'local')
    assert light['host_execution_profile']['task_cpu_count'] == 2


def _pinned_fixed_signal_fixture(tmp_path):
    from trottertracks.rpe_preparation_artifacts import ArtifactCache

    _, _, base = h8_profiles()
    profile = base['preparation_profiles'][0]['profile']
    root = Path(__file__).resolve().parents[1]
    common = base['common_signal_adapter'] = P.common_signal_adapter(root, 'b'*40)
    validation = 'src/trottertracks/rpe_hchain_preparation_validation.py'
    files = common['preparation_adapter_manifest']['files']
    files[validation] = 'v'*64
    files['src/trottertracks/rpe_q3_evaluation.py'] = 'e'*64
    # The historical adapter pinned an older runner and range check, and the
    # same preparation validation as the common runner.
    pinned = {'scripts/run_rpe_hchain_preparation.py':'r'*64, validation:'v'*64,
              'src/trottertracks/rpe_q3_evaluation.py':'o'*64}
    old = dict(preparation_adapter_root='/old', preparation_adapter_manifest={'commit':'a'*40, 'files':pinned})
    profile.update(task_cpu_count=2, **old)
    cache = ArtifactCache(tmp_path/'cas')
    path = tmp_path/'PLAN.json'
    path.write_text(json.dumps(dict(cases=[dict(rounds=[dict(id='long', q=4096, R_outer=1259)])])))
    command = ['@PYTHON@', '-B', '@TRANSPORT@/scripts/run_rpe_hchain_preparation.py',
               '--provider', '@SOURCE@/scripts/h6_fixed_run', '--stage', 'signal',
               '--targets', json.dumps([['long', 0]]), '--spectral-signals']
    prep = dict(provider='HCHAIN_SCOPED', stage='signal', source={'commit':P._H8_PARALLEL_PRICE_SOURCE},
                inputs={'PLAN.json':cache.put_file(path)}, command=command, required_adapter_files=pinned)
    return base, old, cache, dict(request_id='fixture', preparation=prep)


def test_pinned_fixed_h68_signal_uses_common_runner_with_outer_power_cpus(tmp_path):
    from trottertracks.rpe_preparation_worker import check_required_adapter

    base, old, cache, request = _pinned_fixed_signal_fixture(tmp_path)
    common = base['common_signal_adapter']
    selected = select_preparation_profile(base, {'request':request}, artifact_cache=cache)
    assert selected['preparation_adapter_manifest'] == common['preparation_adapter_manifest']
    assert selected['task_cpu_count'] == 4
    spec = request['preparation']
    check_required_adapter(spec, selected['preparation_adapter_manifest'], base)
    with pytest.raises(ValueError, match='requested common capability'):
        check_required_adapter(spec, dict(common['preparation_adapter_manifest'], commit='c'*40), base)
    check_required_adapter(spec, old['preparation_adapter_manifest'], base)

    # An attempt already claimed on the historical adapter keeps it.
    previous = preparation_profile_core(select_preparation_profile(
        dict(base, common_signal_adapter=None), {'request':request}))
    assert previous['preparation_adapter_manifest'] == old['preparation_adapter_manifest']
    claimed = dict(request=request, attempt_id='owned', host_execution_profile=previous,
                   host_execution_profile_sha256=digest(previous))
    assert preparation_profile_core(select_preparation_profile(base, claimed, artifact_cache=cache)) == previous

    # A queued retry with a proof for the historical profile gets a fresh proof.
    executor = object.__new__(O.DistributedExecutor)
    executor.artifact_cache = cache
    executor._independent_local_host = lambda host: host == 'local'
    executor._configured_preparation_profile = lambda host: base
    executor._task_release = lambda req, host: None
    saved = dict(execution_profiles={'local':previous}, eligible_host_ids=['local'])
    assert executor._preparation_runtime_readiness_update(request, saved)['eligible_host_ids'] == []
    assignment = executor._pending_preparation_assignment({'request':request}, 'local')
    bound = assignment['host_execution_profile']
    assert bound['preparation_adapter_manifest'] == common['preparation_adapter_manifest']
    assert bound['task_cpu_count'] == 4
    fresh = dict(assignment, attempt_id='fresh')
    assert preparation_profile_core(select_preparation_profile(base, fresh)) == bound


@pytest.mark.parametrize('change', ['validation', 'provider', 'commit', 'not_spectral', 'missing_file'])
def test_pinned_signal_keeps_its_adapter_outside_the_fixed_h68_rule(tmp_path, change):
    from trottertracks.rpe_preparation_worker import check_required_adapter

    base, old, cache, request = _pinned_fixed_signal_fixture(tmp_path)
    spec = request['preparation']
    files = base['common_signal_adapter']['preparation_adapter_manifest']['files']
    if change == 'validation':
        files['src/trottertracks/rpe_hchain_preparation_validation.py'] = 'w'*64
    elif change == 'provider':
        spec['command'][4] = '@SOURCE@/scripts/h2_df'
    elif change == 'commit':
        spec['required_adapter_commit'] = 'a'*40
    elif change == 'not_spectral':
        spec['command'].remove('--spectral-signals')
    else:
        spec['required_adapter_files']['src/trottertracks/rpe_h4_raw_inputs.py'] = 'h'*64
        old['preparation_adapter_manifest']['files']['src/trottertracks/rpe_h4_raw_inputs.py'] = 'h'*64
    selected = select_preparation_profile(base, {'request':request}, artifact_cache=cache)
    assert selected['preparation_adapter_manifest'] == old['preparation_adapter_manifest']
    # Exactly the profile selected before the common runner existed.
    assert selected == select_preparation_profile(dict(base, common_signal_adapter=None), {'request':request})
    with pytest.raises(ValueError, match='requested common capability'):
        check_required_adapter(spec, base['common_signal_adapter']['preparation_adapter_manifest'], base)


def test_claimed_spectral_signal_can_be_redelivered_after_two_release_changes():
    _, _, fixed = h8_profiles()
    fixed['preparation_profiles'][0]['profile'].update(task_cpu_count=2,
        preparation_adapter_root='/historic', preparation_adapter_manifest={'commit':'a'*40, 'files':{}})
    root = Path(__file__).resolve().parents[1]
    request = dict(preparation=dict(provider='HCHAIN_SCOPED', stage='signal',
        source={'commit':P._H8_PARALLEL_PRICE_SOURCE}, command=['--spectral-signals','--targets','["a"]']))
    profiles = [dict(deepcopy(fixed), common_signal_adapter=P.common_signal_adapter(root, version*40))
                for version in 'bcd']
    selected = select_preparation_profile(profiles[0], {'request':request})
    bound = preparation_profile_core(selected)
    claimed = dict(request=request, attempt_id='existing', host_execution_profile=bound,
                   host_execution_profile_sha256=digest(bound))
    for old, new in zip(profiles, profiles[1:]):
        P.inherit_common_signal_adapters(old, new)
    newest = profiles[-1]
    assert select_preparation_profile(newest, {'request':request})['preparation_adapter_manifest']['commit'] == 'd'*40
    replay = select_preparation_profile(newest, claimed)
    assert preparation_profile_core(replay) == bound
    assert preparation_profile_core(select_preparation_profile(replay, claimed)) == bound
    with pytest.raises(ValueError, match='another verified stage profile'):
        select_preparation_profile(newest, dict(claimed, attempt_id=None))
    different = dict(bound, preparation_adapter_root='/unregistered')
    with pytest.raises(ValueError, match='another verified stage profile'):
        select_preparation_profile(newest, dict(claimed, host_execution_profile=different,
                                               host_execution_profile_sha256=digest(different)))


def test_q3_headroom_for_existing_pending_proof_has_bounded_grace():
    ex=object.__new__(O.DistributedExecutor);ex.state=SimpleNamespace(preparation_q3_headroom_waits={})
    ex._independent_hchain_host=lambda h:True
    ex._host_has_executing_q3=lambda h,owned:bool(owned)
    first='q3:first';second='q3:second';compile='preparation:compile:x'
    assert ex._preparation_q3_headroom('local',[compile],[first],[],100)==first
    assert ex._preparation_q3_headroom('local',[compile],[second],[],105)==second
    assert ex._preparation_q3_headroom('local',[compile],[second],[],121) is None
    assert ex._preparation_q3_headroom('local',[compile,second],[],[],122)==second
    assert ex._preparation_q3_headroom('local',[compile,second],[],[1],123) is None


def test_clock_age_and_shared_historical_epoch_are_not_raw_wall_time(tmp_path,monkeypatch):
    path=tmp_path/'sample';path.write_text('{}')
    monkeypatch.setattr(S,'stamp',lambda:dict(clock_id='local',epoch=1000.,monotonic=50.))
    same=dict(sampled_epoch=5000.,sample_clock=dict(clock_id='local',epoch=5000.,monotonic=40.))
    assert S.fixed_sample_age(path,path.stat(),same,max_age=30)==10.
    foreign=dict(same,sample_clock=dict(same['sample_clock'],clock_id='peer'))
    monkeypatch.setattr(S,'shared_filesystem_age',lambda *a,**kw:7.)
    assert S.fixed_sample_age(path,path.stat(),foreign,max_age=30)==7.
    record=dict(sampled_epoch=5000.,sample_clock={'clock_id':'peer'},
                report=dict(historical_subtotal_epoch=4900.,historical_subtotal_clock_id='peer',accepting_new_jobs=True))
    assert W.translated_storage_report(record,950.)['historical_subtotal_epoch']==850.
    record['report']['historical_subtotal_epoch']=5001.
    assert not W.translated_storage_report(record,950.)['accepting_new_jobs']


def test_queue_delta_read_finishes_outside_snapshot_lock(tmp_path):
    ex=object.__new__(O.DistributedExecutor)
    ex.state=SimpleNamespace(cv=threading.Condition())
    ex.queue_snapshot_lock=threading.Lock();ex.queue_snapshot_revision=None;ex.queue_snapshot_rows={}
    task=SimpleNamespace(job=tmp_path/'job', status='QUEUED')
    ex.state.tasks = O.TaskIndex()
    ex.state.tasks[task.job] = task
    first,release=threading.Event(),threading.Event()
    def delta(tasks,rev,known):
        if threading.current_thread().name=='older':
            first.set();assert release.wait(5)
            return 1,{'job'},{'job':{'state':'QUEUED','marker':'old'}}
        return 2,{'job'},{'job':{'state':'QUEUED','marker':'new'}}
    ex.store=SimpleNamespace(queue_rows_delta=delta)
    ex._ready_queue=lambda **kw:[]
    result=[]
    thread=threading.Thread(target=lambda:result.append(ex._ready_queue_snapshot()),name='older')
    thread.start()
    try:
        assert first.wait(5)
        _,new=ex._ready_queue_snapshot()
        assert new['job']['marker']=='new'
    finally:
        release.set();thread.join(5)
    assert result[0][1]['job']['marker']=='old'
    assert ex.queue_snapshot_revision==2 and ex.queue_snapshot_rows['job']['marker']=='new'


def test_continuation_exact_unpriced_remains_exploratory_only(tmp_path,monkeypatch):
    c=object.__new__(C.Completion);c.directory=tmp_path;c.registry=tmp_path/'registry.json';c.registry.write_text('{}')
    c.settings={'exploratory_cost':True}
    intake={'configuration':'config','signal_packet':'signal'}
    quote=dict(complete=False,rows=[{'m':0,'axis':'X','unit_price_RZ':None}])
    c.path=lambda key:'/fixed'
    current=deepcopy(quote)
    c.service=lambda mode,*args,**kw: intake if mode=='intake' else current
    c.quote_with_steps=lambda config,q:q;c.quote_horizon_prefix=lambda config,request,q:q
    logs=[];c.log=lambda **kw:logs.append(kw)
    record=dict(key='candidate',method='PR_DF',request={},configuration='config',signal={},
                intake=intake,quote='quote',prices=None)
    monkeypatch.setattr(C,'value',lambda ref: quote if ref=='quote' else {})
    monkeypatch.setattr(C,'intake_locators',lambda r:('config','signal'))
    c.verify_continuation_inputs(record)
    c.settings['exploratory_cost']=False
    with pytest.raises(ValueError,match='CONTINUATION_PRICE_EVIDENCE_DIFFERS'):
        c.verify_continuation_inputs(record)
    c.settings['exploratory_cost']=True
    quote.update(complete=True,rows=[{'m':0,'axis':'X','unit_price_RZ':3,'registered_rule':'old'}])
    with pytest.raises(ValueError,match='CONTINUATION_PRICE_EVIDENCE_DIFFERS'):
        c.verify_continuation_inputs(dict(record,prices=[3]))
    assert logs[-1]['lost_prices'][0]['rule']=='old'


def test_parallel_axis_trial_uses_serial_measurement_only_as_provisional_peak():
    from trottertracks import rpe_q3_resources as R
    key='preparation:compile:HCHAIN_SCOPED:source:1:::HCHAIN_PRICE_LOAD_V1:shape:False:9:10:2:9'
    parallel=key.replace(':source:1:',':source:2:')
    target=R._detailed_hchain_price_class(parallel)
    measured={key:{'peak_rss_bytes':100,'dp_workers':1}}
    assert R._parallel_axis_compile_peak(measured,target)==200
    bigger=parallel.replace(':9:10:2:9',':10:11:2:10')
    assert R._parallel_axis_compile_peak(measured,R._detailed_hchain_price_class(bigger))==800
    distinct=parallel.replace(':shape:',':another:')
    assert R._parallel_axis_compile_peak(measured,R._detailed_hchain_price_class(distinct)) is None
    assert R._parallel_axis_compile_peak(measured,R._detailed_hchain_price_class(parallel.replace(':compile:',':audit:'))) is None


def test_restarted_parallel_compile_keeps_the_pending_reservation(tmp_path):
    from trottertracks.rpe_q3_store import resume_readiness_pending
    ex=object.__new__(O.DistributedExecutor)
    ex.distributed={'independent_local_search':True,'execution_hosts':['local']}
    request=dict(route={'kind':'preparation'},preparation=dict(provider='HCHAIN_SCOPED',stage='compile',
        source={'commit':P._H8_PARALLEL_PRICE_SOURCE}))
    decision=dict(eligible_host_ids=[],host_fingerprints={},execution_profiles={},
                  reasons=['NO_REQUEST_SPECIFIC_HOST_EVIDENCE'])
    row=dict(job_id='j',state='QUEUED',attempt_id=None,detail={},request=request,
             request_sha256='fixed',eligibility=decision)
    ex.preparation_pending={'j':dict(request=request,decision=decision)}
    ex._restore_queued_eligibility=lambda row,policy:decision
    calls=[]
    def set_eligibility(job,decision,*,retain_queued):
        assert resume_readiness_pending(decision);calls.append(retain_queued);return False
    ex.store=SimpleNamespace(eligible=lambda *a,**kw:False,
        set_eligibility=set_eligibility,row=lambda job:row)
    assert ex._restore_queued_row(row,{})==row
    assert calls==[True]


def test_h8_owned_serial_compile_replays_exact_bound_profile():
    problem,spec,old=h8_profiles()
    new=deepcopy(old);P.parallel_hchain_compile_profile(problem,spec,new)
    request=dict(preparation=dict(provider='HCHAIN_SCOPED',stage='compile',
        source={'commit':P._H8_PARALLEL_PRICE_SOURCE}))
    previous=preparation_profile_core(select_preparation_profile(old,{'request':request}))
    assignment=dict(request=request,attempt_id='old-attempt',host_execution_profile=previous,
                    host_execution_profile_sha256=digest(previous))
    assert select_preparation_profile(new,assignment)['task_cpu_count']==1
    with pytest.raises(ValueError,match='verified stage profile'):
        select_preparation_profile(new,dict(assignment,attempt_id=None))
    with pytest.raises(ValueError,match='verified stage profile'):
        select_preparation_profile(new,dict(assignment,host_execution_profile_sha256='bad'))
    assert select_preparation_profile(new,{'request':request})['task_cpu_count']==2


def test_assigned_preparation_rechecks_profile_after_live_memory_binding():
    from trottertracks.rpe_local_audit_pilot import PBS_POLICY, UNIFIED
    from trottertracks.rpe_preparation_worker import digest

    _, _, host = h8_profiles()
    request = dict(route={'kind':'preparation'}, preparation=dict(provider='HCHAIN_SCOPED',
        stage='compile', source={'commit':P._H8_PARALLEL_PRICE_SOURCE}))
    profile = select_preparation_profile(host, {'request':request})
    bound = preparation_profile_core(profile)
    assignment = dict(request=request, attempt_id='attempt', host_execution_profile=bound,
        host_execution_profile_sha256=digest(bound), **{UNIFIED:True})
    owned = dict(profile, **{UNIFIED:True, PBS_POLICY:dict(allocation_dir='/fixed/allocation')})
    assert select_preparation_profile(owned, assignment) == owned
    with pytest.raises(ValueError, match='verified stage profile'):
        select_preparation_profile(dict(owned, interpreter='/different/python'), assignment)
    with pytest.raises(ValueError, match='verified stage profile'):
        select_preparation_profile(owned, dict(assignment, **{UNIFIED:False}))


def test_live_preparation_completion_accepts_the_exact_legacy_allocation_binding():
    from trottertracks.rpe_completion_acceptance import preparation_result_manifest
    from trottertracks.rpe_local_audit_pilot import PBS_POLICY, UNIFIED
    from trottertracks.rpe_preparation_worker import digest

    profile = {'interpreter':'/fixed/python', 'task_cpu_count':2}
    allocation = {'allocation_dir':'/fixed/allocation', 'job_id':'job', 'memory_bytes':800}
    source = {'commit':'fixed'}
    row = dict(job_id='prep', request_sha256='sha', host_id='local', detail={UNIFIED:True},
               request={'preparation':dict(stage='signal', source=source)},
               eligibility={'execution_profiles':{'local':profile}})
    outcome = dict(request_id='prep', request_sha256='sha', stage='signal', source_manifest=source,
                   status='PREPARATION_COMPLETE', execution_profile_sha256=digest(profile))
    assert preparation_result_manifest(row, {'returncode':0}, outcome) == {}
    outcome['execution_profile_sha256'] = digest(dict(profile, **{UNIFIED:True, PBS_POLICY:allocation}))
    assert preparation_result_manifest(row, {'returncode':0}, outcome, legacy_live_binding=allocation) == {}
    with pytest.raises(ValueError, match='execution profile differs'):
        preparation_result_manifest(row, {'returncode':0}, outcome,
                                    legacy_live_binding=dict(allocation, job_id='another'))


def test_preparation_retry_keeps_the_first_staged_timing_bytes(tmp_path):
    from base64 import b64encode
    from trottertracks.rpe_completion_acceptance import keep_staged_transfer_timing

    name = 'TRANSPORT_TIMING.jsonl'
    saved = tmp_path/name
    first = b'{"event":"WORKER_TRANSFER_START"}\n'
    saved.write_bytes(first)
    retry = {name:b64encode(first+first).decode(), 'OUTCOME.json':'original'}
    assert keep_staged_transfer_timing(retry, saved) == dict(retry, **{name:b64encode(first).decode()})
    changed = {name:b64encode(first+b'{"event":"CHANGED"}\n').decode()}
    assert keep_staged_transfer_timing(changed, saved) == changed


def test_continuation_price_metadata_is_bound_to_current_registry_revision(tmp_path,monkeypatch):
    c=object.__new__(C.Completion);c.directory=tmp_path;c.registry=tmp_path/'registry.json'
    c.registry.write_text('{"entries":[]}')
    c.settings={'exploratory_cost':True}
    intake={'configuration':'config','signal_packet':'signal'}
    quote=dict(complete=False,rows=[{'m':0,'axis':'X','unit_price_RZ':None}])
    c.path=lambda key:'/fixed'
    paths=[]
    def service(mode,args,directory,**kwargs):
        if mode=='intake':return intake
        paths.append(Path(directory))
        return deepcopy(quote)
    c.service=service
    c.quote_with_steps=lambda config,q:q;c.quote_horizon_prefix=lambda config,request,q:q
    c.log=lambda **kw:None
    record=dict(key='candidate',method='PR_DF',request={},configuration='config',signal={},
                intake=intake,quote='quote',prices=None)
    monkeypatch.setattr(C,'value',lambda ref: quote if ref=='quote' else {})
    monkeypatch.setattr(C,'intake_locators',lambda r:('config','signal'))
    c.verify_continuation_inputs(record)
    c.verify_continuation_inputs(record)
    assert paths[0]==paths[1]
    c.registry.write_text('{"entries":[{"name":"new"}]}')
    c.verify_continuation_inputs(record)
    assert paths[2]!=paths[0]
    assert json.loads((paths[0]/'PRICE_RULES.json').read_text())=={'entries':[]}
    assert json.loads((paths[2]/'PRICE_RULES.json').read_text())=={'entries':[{'name':'new'}]}


def test_invalid_shared_history_clock_does_not_override_hard_storage_hold():
    record=dict(sampled_epoch=5000.,sample_clock={'clock_id':'peer'},
                report=dict(historical_subtotal_epoch=4000.,historical_subtotal_clock_id='wrong',
                            accepting_new_jobs=False,reason='STORAGE_LIMIT_REACHED'))
    assert W.translated_storage_report(record,950.)['reason']=='STORAGE_LIMIT_REACHED'


def test_h8_unreserved_stale_serial_readiness_is_invalidated_before_reservation():
    problem,spec,old=h8_profiles()
    new=deepcopy(old);P.parallel_hchain_compile_profile(problem,spec,new)
    request=dict(route={'kind':'preparation'},preparation=dict(provider='HCHAIN_SCOPED',stage='compile',
        source={'commit':P._H8_PARALLEL_PRICE_SOURCE}))
    previous=preparation_profile_core(select_preparation_profile(old,{'request':request}))
    record=dict(request=request,budget=5,approved=True,contract={'fixed':True},
        decision=dict(eligible_host_ids=['local'],host_fingerprints={'local':'old'},
                      execution_profiles={'local':previous},reasons=[]))
    ex=object.__new__(O.DistributedExecutor)
    ex.distributed={'independent_local_search':True,'execution_hosts':['local'],
                    'preparation_profiles':{'local':new}}
    ex.preparation_pending={'unreserved':deepcopy(record),'owned':deepcopy(record)}
    saved=[]
    ex.store=SimpleNamespace(save_preparation_readiness=lambda updates:saved.append(deepcopy(updates)))
    ex._restore_unreserved_preparation_readiness({'owned':('PREPARATION:compile','RUNNING')})
    assert list(saved[0])==['unreserved']
    assert ex.preparation_pending['owned']==record
    updated=ex.preparation_pending['unreserved']
    assert updated['request']==record['request'] and updated['contract']==record['contract']
    assert updated['budget']==5 and not updated['decision']['eligible_host_ids']


def test_allocation_sample_cannot_renew_after_wall_clock_step(tmp_path,monkeypatch):
    gib=2**30
    sample=tmp_path/'sample.json'
    policy={'limit_bytes':50*gib,'roots':[str(tmp_path)],'sample_path':str(sample)}
    epoch=1000.
    record=dict(policy=S.policy_identity(policy),sampled_epoch=epoch,
        local_observation_clock=dict(clock_id='local',epoch=epoch,monotonic=100.),
        report=dict(limit_bytes=50*gib,used_bytes=10*gib,accepting_new_jobs=True,
                    reason=None,historical_subtotal_epoch=900.))
    sample.write_text(json.dumps(record))
    now=dict(clock_id='local',epoch=900.,monotonic=110.)
    monkeypatch.setattr(S,'stamp',lambda:dict(now))
    monkeypatch.setattr(S.time,'time',lambda:now['epoch'])
    assert S.allocation_storage_report(policy,sample)['accepting_new_jobs']
    # Wall time now looks fresh while the actual sample is over 30s old.
    now.update(epoch=1001.,monotonic=200.)
    assert not S.allocation_storage_report(policy,sample)['accepting_new_jobs']
    # A historical subtotal retains its original elapsed age too.
    record['report']['historical_subtotal_epoch']=epoch-S.HISTORICAL_STORAGE_RECHECK+5
    sample.write_text(json.dumps(record))
    now.update(epoch=1001.,monotonic=110.)
    assert not S.allocation_storage_report(policy,sample)['accepting_new_jobs']


def test_axis_slot_existing_provider_path_uses_two_axes_and_restores_slot():
    from run_rpe_hchain_preparation import price_axis_slot
    old=object()
    pool=SimpleNamespace(_axis_slot=old,AXIS_RESERVED=1,use_spare_axis=lambda:True)
    provider=SimpleNamespace(pool=pool)
    with price_axis_slot(provider,1):assert pool._axis_slot is old
    with price_axis_slot(provider,2):assert pool._axis_slot.value==pool.AXIS_RESERVED
    assert pool._axis_slot is old


def test_timeout_fallback_cannot_renew_old_good_storage_sample(tmp_path,monkeypatch):
    gib=2**30
    sample=tmp_path/'sample.json'
    policy={'limit_bytes':50*gib,'roots':[str(tmp_path)],'sample_path':str(sample)}
    identity=S.policy_identity(policy)
    prior=dict(policy=identity,sampled_epoch=1000.,
        local_observation_clock=dict(clock_id='local',epoch=1000.,monotonic=100.),
        report=dict(limit_bytes=50*gib,used_bytes=10*gib,accepting_new_jobs=True,
                    reason=None,filesystem_free_bytes=100*gib))
    now=dict(clock_id='local',epoch=1010.,monotonic=800.)
    current=dict(policy=identity,sampled_epoch=1010.,sample_clock=dict(now),
        report=dict(limit_bytes=50*gib,used_bytes=None,accepting_new_jobs=False,
                    reason='STORAGE_USAGE_UNAVAILABLE',measurement_error='TimeoutExpired'),
        independent_low_water_seconds=600,last_good=prior)
    sample.write_text(json.dumps(current))
    monkeypatch.setattr(S,'stamp',lambda:dict(now))
    monkeypatch.setattr(S.time,'time',lambda:now['epoch'])
    monkeypatch.setattr(S,'_independent_free_sample',lambda *a:100*gib)
    assert not S.allocation_storage_report(policy,sample)['accepting_new_jobs']
    current['last_good']['local_observation_clock']['monotonic']=700.
    sample.write_text(json.dumps(current))
    assert S.allocation_storage_report(policy,sample)['accepting_new_jobs']


@pytest.mark.parametrize('hchain',[False,True])
def test_measured_preparation_time_priority_retains_dispatch_lanes(hchain):
    from types import MethodType
    def task(job, kind, rank):
        return SimpleNamespace(job=SimpleNamespace(name=job),proposal={},rule={'kind':kind},
            demand=True,status='QUEUED',owner=job,enqueue=rank,
            view=SimpleNamespace(method='PREPARATION:compile' if kind=='preparation' else 'FULL_PF'))
    tasks=[task('q3','q3',0),task('signal','preparation',1),task('slow','preparation',2),
           task('unknown','preparation',3),task('fast','preparation',4),task('deferred','preparation',5)]
    rows={t.job.name:{'request':{'preparation':{'stage':'signal' if t.job.name=='signal' else 'compile'}},
                       'job_id':t.job.name} for t in tasks if t.rule['kind']=='preparation'}
    rows['q3']={'request':{},'job_id':'q3'}
    seconds={'signal':0.1,'slow':20,'fast':2,'deferred':1}
    # An optional price-validation lane must not overtake mandatory work.
    if not hchain:tasks[-1].optional_price_validation=True
    ex=SimpleNamespace(distributed=dict(independent_local_search=True,execution_hosts=['local'],
                                      preparation_time_priority=True,preparation_resource_observations=[{}]),
        local_pbs_horizon=False,state=SimpleNamespace(owner_clock={}),
        hchain_preparation_priority=({'signal':(0,), 'slow':(1,1), 'unknown':(1,2),
              'fast':(1,3), 'deferred':(3,)} if hchain else None),
        _preparation_forecast=lambda host,row,**kw:{'seconds':seconds.get(row['job_id'])},
        _task_ready=lambda *_,**kw:True)
    ex._independent_local_host=MethodType(O.DistributedExecutor._independent_local_host,ex)
    queue=O.DistributedExecutor._ready_queue(ex,tasks=tasks,rows=rows,
        readiness={t.job.name:True for t in tasks})
    assert [t.job.name for t in queue]==['q3','signal','fast','unknown','slow','deferred']
    ex.distributed['preparation_time_priority']=False
    queue=O.DistributedExecutor._ready_queue(ex,tasks=tasks,rows=rows,
        readiness={t.job.name:True for t in tasks})
    assert [t.job.name for t in queue]==['q3','signal','slow','unknown','fast','deferred']
