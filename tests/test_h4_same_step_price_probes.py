"""Artificial physical price-only probes and exact adaptive model intake."""
from contextlib import nullcontext
from copy import deepcopy
from fractions import Fraction as F
import json
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace

import pytest

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
from trottertracks import rpe_h4_price_probe as P
from trottertracks import pf_pr_rpe_pipeline as pipeline
from trottertracks import pr_step_price_registry as registry
from test_pr_step_price_registry import Documents, implementation, missing_quote, config
import run_pr_df_candidate_prices as C


def fixture():
    cfg=config(.1,pauli=False);s=cfg['spec'];s['binding']['system']='H4'
    for row in cfg['rounds']:
        physical=dict(system='H4',method='PR',formula='2nd',prefix=s['L_D'],T=float(P.exact(row['T'])),
                      q=row['q_PF'],delta=float(P.exact(row['actual_delta_pf'])),R_outer=row['R_outer'],K=2)
        physical['id']=pipeline.candidate_id(physical);row['physical_candidate']=physical
        row['structure']=pipeline.structure(physical)
    imp=implementation(False)
    def from_b(cfg,m,physical,*,input_source,execution_source,expected_scalar):
        row=cfg['rounds'][m]
        assert row['physical_candidate']==physical
        pc=dict(physical_candidate=physical,structure=row['structure'],binding=s['binding'],split=s['split'],
                one_body_policy='DETERMINISTIC',law=row['law_binding'],price_profile=dict(s['profile'],lowering_id=imp['lowering_id']),
                implementation={'adapter':'PR_CANDIDATE_PRICE_CONTEXT_V1'},preparation_hash=None,
                expected_scalar=expected_scalar,input_source=input_source,execution_source=execution_source)
        req=dict(schema='PR_CANDIDATE_PRICE_REQUEST_V1',configuration_id=cfg['id'],m=m,identity={'real_round':m},
                 law_binding=row['law_binding'],axes=['X','Y'],physical_context=pc,context_key=P.key(pc))
        req['request_id']=P.key(req);return req
    cref=dict(commit='ARTIFICIAL',path='configuration.json')
    template=from_b(cfg,0,cfg['rounds'][0]['physical_candidate'],input_source={'configuration':cref},
                    execution_source={'commit':'ARTIFICIAL','path':C.CALLER},expected_scalar=.2)
    return cfg,imp,cref,template,from_b


def test_same_step_factory_uses_actual_binary64_piece_times_and_no_rpe_identity():
    cfg,_,_,template,_=fixture()
    anchors,holdouts=P.coordinates(template)
    assert anchors==[(1,1),(2,1),(1,2)]
    assert holdouts[0]==(4,2) and holdouts[-1]==(32,2)
    # For binary64 .1 the old T/q kernel cannot represent q=6 at exactly .1.
    assert (6,2) not in holdouts and (5,2) in holdouts
    request=P.bind_probe(template,5,2,candidate_api=pipeline)
    pc=request['physical_context'];c=pc['physical_candidate']
    assert c['q']==5 and c['R_outer']==2 and c['T']/c['q']==.1
    assert pc['binding']==template['physical_context']['binding']
    assert pc['price_profile']==template['physical_context']['price_profile']
    assert pc['law']['event_mapping']['kind']=='PHYSICAL_SAME_STEP_PRICE_PROBE_V1'
    assert 'kappa' not in pc['law'] and request['price_probe']['template_round']==0
    assert c['id']!=cfg['rounds'][0]['physical_candidate']['id']
    with pytest.raises(ValueError,match='exact compiled'):P.bind_probe(template,6,2,candidate_api=pipeline)
    with pytest.raises(ValueError):P.bind_probe(template,33,2,candidate_api=pipeline)


def test_provider_metadata_builds_real_and_virtual_probes_with_original_path_counts(tmp_path,monkeypatch):
    cfg,_,cref,_,from_b=fixture()
    monkeypatch.setattr(C,'ROOT',tmp_path);monkeypatch.setattr(C,'fixed',lambda _:None)
    monkeypatch.setattr(C,'read',lambda loc:cfg if loc==cref else dict(runtime={},saved_input_files={},local_support={}))
    monkeypatch.setattr(C,'scalar_metadata',lambda *_:dict(scalar=.2,tail_source={'commit':'fixed','path':'tail'},record={'scalar':.2}))
    monkeypatch.setattr(C,'runtime',lambda:SimpleNamespace(D=SimpleNamespace(from_b=from_b,p=pipeline),
        P=SimpleNamespace(trial_seed_function=lambda _:lambda c,cohort,i,j,k:i*10000+j*100+k)))
    monkeypatch.setattr(C,'probe_api',lambda:P)
    plan=C.plan_probes(cref,'ARTIFICIAL',list(range(13)))
    actual=C.prepare_probe(plan,[1,1],'actual','fixture')
    virtual=C.prepare_probe(plan,[1,2],'virtual','fixture')
    holdout=C.prepare_probe(plan,[4,2],'holdout','fixture')
    assert not actual['cells'][0]['request'].get('price_probe')
    assert virtual['cells'][0]['request']['price_probe']['q']==1
    assert virtual['max_wrapper_compiles']==8 and holdout['max_wrapper_compiles']==4
    assert holdout['cells'][0]['role']=='HOLDOUT'
    assert actual['configuration_id']==virtual['configuration_id']==cfg['id']


def test_registry_accepts_adaptive_probe_refit_and_rejects_changed_evidence(monkeypatch):
    cfg,imp,cref,template,_=fixture();reader=Documents();reader.add(cref['path'],cfg)
    anchors,holdouts=P.coordinates(template)
    plan=dict(configuration=cref,configuration_id=cfg['id'],actual_step=cfg['rounds'][0]['actual_delta_pf'],
              template_request=template,covered_rounds=list(range(13)),anchors=[list(x)for x in anchors],holdouts=[list(x)for x in holdouts])
    pref=reader.add('PLAN.json',plan)
    observations=[];known=[];history=[]
    monkeypatch.setattr(registry,'df_validator',lambda _:lambda cell,index,axis,path,**kw:path)
    points=plan['anchors']+plan['holdouts'][:2]
    for i,point in enumerate(points):
        role='CALIBRATION' if i<3 else 'HOLDOUT';q,r=point;n=4 if role=='CALIBRATION'else 2
        request=P.bind_probe(template,q,r,candidate_api=pipeline)
        physical=request['physical_context']['physical_candidate']['id']
        models=None if role=='CALIBRATION' else P.fit_models(plan,known)
        rows=[]
        for axis in ('X','Y'):
            mean=10+20*q+3*q*r if i<4 else int(P.predict(models,q,r,axis))
            if i==3:mean+=30
            paths=[dict(index=j,C=mean,seeds=[i*1000+j]) for j in range(n)]
            rows.append(dict(axis=axis,q=q,R=r,physical_id=physical,n_paths=n,mean_C=P.enc(mean),paths=paths))
        cell=dict(m=0,role=role,request=request,indices=list(range(n)))
        inp=reader.add(f'{i}/INPUTS.json',dict(same_step_probe_plan=plan,probe_point=point,cells=[cell]))
        mean=reader.add(f'{i}/MEANS.json',dict(point=point,rows=rows))
        obs=dict(point=point,role=role,inputs_source=inp,means_source=mean,rows=rows)
        if models is not None:
            obs['model_source']=reader.add(f'{i}/MODEL.json',dict(status='FROZEN_2_AXIS_MODELS',holdout_not_opened=True,models=models))
            prices=[dict(m=row['m'],axis=axis,configuration_id=cfg['id'],physical_id=row['physical_candidate']['id'],
                C_ref=P.enc(P.predict(models,row['q_PF'],row['R_outer'],axis))) for row in cfg['rounds'] for axis in ('X','Y')]
            obs['price_source']=reader.add(f'{i}/PRICES.json',dict(rows=prices))
            history.append(P.compare(models,obs))
        observations.append(obs)
        if i!=len(points)-1:known.append(obs)
    assert not history[0]['within'] and history[1]['within']
    package=dict(kind='PR_DF_ADAPTIVE_STEP_MODEL',configuration_source=cref,implementation=imp,probe_plan_source=pref,
        inputs_source=pref,observations=observations,model_source=observations[-1]['model_source'],price_source=observations[-1]['price_source'],
        holdout_source=reader.add('CHECK.json',dict(history=history,final=history[-1])))
    reg=registry.StepPriceRegistry(reader)
    assert reg.ingest(package)['status']=='REGISTERED'
    quote=reg.quote(cfg,imp,missing_quote(cfg,'PR_DF'))
    assert quote['complete'] and quote['model_validations']==[]
    changed=deepcopy(package);changed['observations'][-1]['rows'][0]['mean_C']=P.enc(1)
    with pytest.raises(ValueError):registry.StepPriceRegistry(reader).ingest(changed)


def test_shared_actual_step_groups_preserve_existing_evidence_holds():
    cfg,_,_,_,_=fixture();quote=missing_quote(cfg,'PR_DF')
    [group]=P.groups(cfg,quote)['groups']
    assert group['covered_rounds']==list(range(13)) and group['adaptive_price_probe']
    quote['rows'][0]['direct_alternatives']=[{'source':'original'}]
    assert P.groups(cfg,quote)['groups']==[]


def test_additional_cohort_preserves_unfinished_and_overlapping_price_owners(tmp_path):
    from trottertracks import pr_candidate_completion as controller

    _, _, _, template, _ = fixture()
    request = P.bind_probe(template, 4, 30, candidate_api=pipeline)
    initial = tmp_path/'candidates'/'fixture'/'df_price_groups'/'campaign'/'probe-q4-r30'
    source = initial/'df_prices'/'INPUTS.json'
    prior = dict(request=request, role='CALIBRATION', cohort='initial', seeds=[[1]])
    controller.put(source, {'cells':[prior]})
    marker = initial/'DF_CALIBRATION.DISTRIBUTED.json'
    controller.put(marker, {})
    new = initial.with_name('probe-q4-r30-extra-calibration')/'df_prices'/'INPUTS.json'
    extra = dict(prior, cohort='extra', seeds=[[2]])
    worker = SimpleNamespace(directory=tmp_path, df_price_owner_roots=lambda: (),
                             df_attempt_observation=lambda _: {})
    check = controller.Completion.df_existing_price_attempt.__get__(worker)
    assert check(new, extra, {'X'}, verified_initial_input=source) == marker
    controller.put(initial/'DF_CALIBRATION.RETURN.json', dict(returncode=0))
    assert check(new, dict(extra, seeds=[[1]]), {'X'}, verified_initial_input=source) == marker
    assert check(new, extra, {'X'}) == marker
    assert check(new, extra, {'X'}, verified_initial_input=source) is None


@pytest.mark.parametrize(('old_role','new_role'), [('HOLDOUT','CALIBRATION'), ('CALIBRATION','HOLDOUT')])
def test_cross_role_probe_requires_an_accepted_disjoint_owner(tmp_path, old_role, new_role):
    from trottertracks import pr_candidate_completion as controller

    _, _, _, template, _ = fixture()
    request = P.bind_probe(template,4,2,candidate_api=pipeline)
    original = tmp_path/'candidates'/'fixture'/'df_price_groups'/'original'/'probe-q4-r2'
    prior = dict(request=request,role=old_role,cohort='original',seeds=[[1],[2]])
    controller.put(original/'df_prices/INPUTS.json',dict(cells=[prior],source='fixed',
                                                        same_step_probe_plan={'fixture':True}))
    marker = original/f'DF_{old_role}.DISTRIBUTED.json'
    controller.put(marker,dict(job_id='owner'))
    returned = original/f'DF_{old_role}.RETURN.json'
    controller.put(returned,dict(returncode=0,source='fixed',job_id='owner',transport='distributed'))
    status = dict(state='COMPLETED_PENDING_TRANSFER',job_id='owner',completion_sha256='receipt')
    worker = SimpleNamespace(directory=tmp_path,df_price_owner_roots=lambda:(),
                             df_attempt_observation=lambda _:status)
    worker.df_completed_price_probe = controller.Completion.df_completed_price_probe.__get__(worker)
    check = controller.Completion.df_existing_price_attempt.__get__(worker)
    new = original.parent.with_name('new')/'probe-q4-r2'/'df_prices/INPUTS.json'
    cohort = dict(prior,role=new_role,cohort='new',seeds=[[3],[4]])
    assert check(new,cohort,{'X'},independent_probe=True)==marker
    status.update(state='ACCEPTED',job_id='foreign')
    assert check(new,cohort,{'X'},independent_probe=True)==marker
    status['job_id']='owner'
    assert check(new,dict(cohort,seeds=[[2],[4]]),{'X'},independent_probe=True)==marker
    assert check(new,cohort,{'X'})==marker
    assert check(new,cohort,{'X'},independent_probe=True) is None


@pytest.mark.parametrize('extra', (None, 'extra-calibration', 'extra-validation', 'shared', 'legacy-holdout'))
def test_controller_probe_campaign_resumes_and_refits_without_duplicate_acquire(tmp_path,monkeypatch,extra):
    from trottertracks import pr_candidate_completion as controller
    from trottertracks import pr_price_rules

    cfg,imp,cref,template,from_b=fixture()
    legacy_holdout = extra == 'legacy-holdout'
    shared = extra == 'shared' or legacy_holdout
    if shared:
        extra = None

    def make_plan(probe_template, rounds, matched_R=None, *, source='test-source'):
        anchors,holdouts=P.coordinates(probe_template,matched_R)
        result = dict(covered_rounds=rounds, template_request=probe_template,
                      actual_step=cfg['rounds'][rounds[0]]['actual_delta_pf'], configuration=cref,
                      configuration_id=cfg['id'], source=source,
                      anchors=[list(p) for p in anchors], holdouts=[list(p) for p in holdouts])
        if matched_R is not None:
            result['matched_R'] = matched_R
        return result

    plan = make_plan(template,list(range(13)),30 if extra else None)
    plans = {}
    first_R = 1 if legacy_holdout else 18
    if shared:
        for m, matched_R in enumerate((first_R,30)):
            row = cfg['rounds'][m]
            physical = dict(row['physical_candidate'],R_outer=matched_R)
            physical['id'] = pipeline.candidate_id(physical)
            row.update(R_outer=matched_R,physical_candidate=physical,structure=pipeline.structure(physical))
            row['candidate'].update(R_outer=matched_R,event_count=row['q_PF']*matched_R)
            source = 'later-source' if m else 'test-source'
            selected = from_b(cfg,m,physical,input_source={'configuration':cref},
                              execution_source=dict(commit=source,path=C.CALLER),expected_scalar=.2)
            plans[matched_R] = make_plan(selected,[m],matched_R if matched_R>2 else None,source=source)
    monkeypatch.setattr(controller,'ROOT',tmp_path)
    stored={};completed=[];commits=[];real_check=controller.subprocess.check_output
    def fixed(loc):
        return cfg if loc == cref else json.loads(stored[loc['commit']+':'+loc['path']])
    monkeypatch.setattr(controller,'value',fixed)
    def runner_bytes(commit, path):
        assert commit in ('test-source','later-source') and path == C.CALLER
        return b'same fixed price runner'
    monkeypatch.setattr(pr_price_rules,'GitReader',lambda root:SimpleNamespace(root=root,read=fixed,blob=runner_bytes))
    monkeypatch.setattr(registry,'df_validator',lambda _:lambda cell,index,axis,path,**kw:path)
    def publish(paths,message):
        files={controller.rel(f):f.read_bytes() for p in paths for f in ([p]if p.is_file()else p.rglob('*')) if f.is_file()}
        token='commit-'+str(len(commits));commits.append(token)
        stored.update({token+':'+p:raw for p,raw in files.items()});return token
    def checkout(cmd,**kw):
        if cmd[:2]==['git','show'] and cmd[2] in stored:
            return stored[cmd[2]]
        return real_check(cmd,**kw)
    monkeypatch.setattr(controller,'publish',publish);monkeypatch.setattr(controller.subprocess,'check_output',checkout)
    seeds_by_cohort = {}
    interrupted = set()
    def call(cmd,d,stage,output=None,**kw):
        if output is not None and output.exists():return controller.read(output)
        if stage=='DF_PROBE_PLAN':
            match = int(cmd[cmd.index('--matched-R')+1]) if '--matched-R' in cmd else first_R
            value=plans[match] if shared else plan
        elif stage=='DF_PRICE_PREPARE':
            active=controller.read(cmd[cmd.index('--probe-plan')+1])
            q,r=json.loads(cmd[cmd.index('--probe-point')+1])
            request=P.bind_probe(active['template_request'],q,r,candidate_api=pipeline)
            role='CALIBRATION' if [q,r] in active['anchors'] else 'HOLDOUT'
            cohort=cmd[cmd.index('--cohort')+1]
            n=4 if role=='CALIBRATION' else 2
            first=seeds_by_cohort.setdefault((cohort,q,r), 1+10*len(seeds_by_cohort))
            value=dict(cells=[dict(request=request,role=role,cohort=cohort,seeds=[[first+i] for i in range(n)],
                indices=list(range(n)),axis_evidence={'0':{'X':{'status':'MISSING'},'Y':{'status':'MISSING'}}})],
                max_wrapper_compiles=2*n, source=active['source'],output_directory=controller.rel(output.parent),
                same_step_probe_plan=active,probe_point=[q,r])
        elif stage in ('DF_CALIBRATION','DF_HOLDOUT'):
            marker=d/(stage+'.RETURN.json')
            if extra and d.name.endswith(extra) and d.name not in interrupted:
                interrupted.add(d.name)
                controller.put(d/(stage+'.DISTRIBUTED.json'),dict(job_id='extra-probe'))
                raise controller.PreparationWait('waiting for the additional probe')
            if not marker.exists():
                completed.append((d.name,stage))
                controller.put(marker,dict(returncode=0,source=cmd[cmd.index('--source')+1]))
            return
        elif stage=='DF_PROBE_MEANS':
            [cell]=controller.read(d/'df_prices'/'INPUTS.json')['cells'];c=cell['request']['physical_context']['physical_candidate'];q,r=c['q'],c['R_outer']
            # Deliberately fail the first holdout, then match the subsequent fit.
            n=len(cell['indices'])
            if extra or shared:
                noise = ((extra == 'extra-calibration' and (q,r)==(4,30) and not d.name.endswith(extra))
                         or (extra == 'extra-validation' and (q,r)==(9,30) and not d.name.endswith(extra)))
                amounts = [50+q*(5+r)+(30*(-1)**j if noise else 0) for j in range(n)]
                paths=[dict(C=v,index=j,seeds=cell['seeds'][j]) for j,v in enumerate(amounts)]
                value=dict(point=[q,r],rows=[dict(axis=a,q=q,R=r,physical_id=c['id'],n_paths=n,
                    mean_C=P.enc(F(sum(amounts), n)),paths=paths) for a in ('X','Y')])
                controller.put(output,value)
                return value
            if n==4:mean=10+20*q+3*q*r
            elif [q,r]==plan['holdouts'][0]:mean=10+20*q+3*q*r+30
            else:mean=P.predict(controller.read(d/'df_prices'/'FROZEN_MODELS.json')['models'],q,r,'X')
            value=dict(rows=[dict(axis=a,q=q,R=r,physical_id=c['id'],n_paths=n,mean_C=P.enc(mean))for a in ('X','Y')])
        else:raise AssertionError(stage)
        controller.put(output,value);return value
    active_source='test-source'
    worker=SimpleNamespace(settings={},stage_source=lambda _:active_source,path=lambda p:p,call=call,
        directory=tmp_path,df_price_owner_roots=lambda:(),df_attempt_observation=lambda p:{},
        shared_preparation_lock=lambda _:nullcontext())
    worker.df_existing_price_attempt = controller.Completion.df_existing_price_attempt.__get__(worker)
    worker.df_completed_price_probe = controller.Completion.df_completed_price_probe.__get__(worker)
    reg=tmp_path/'registry.json';controller.put(reg,dict(entries=[dict(name='DF_LD7',implementation=imp)]))
    group=dict(covered_rounds=plan['covered_rounds'],group_id='fixture')
    run=tmp_path/'candidates'/'fixture'/'df_price_groups'/'campaign'
    function=controller.Completion.adaptive_df_price_group
    if shared:
        first_group = dict(group,group_id='first',covered_rounds=[0])
        if not legacy_holdout:
            first_group['matched_R'] = first_R
        first=function(worker,cref,{},run,reg,first_group)
        first_count = 4 if legacy_holdout else 6
        assert len(completed)==first_count
        active_source='later-source'
        second=run.with_name('second')
        second_group=dict(group,group_id='second',covered_rounds=[1],matched_R=30)
        original = run/'probe-q1-r1'
        returned = original/'DF_CALIBRATION.RETURN.json'
        receipt = controller.read(returned)
        returned.unlink()
        controller.put(original/'DF_CALIBRATION.DISTRIBUTED.json',dict(job_id='original'))
        with pytest.raises(controller.DFOriginalPriceAttempt):
            function(worker,cref,{},second,reg,second_group)
        assert len(completed)==first_count
        controller.put(returned,receipt)
        package=function(worker,cref,{},second,reg,second_group)
        new_work = [('probe-q4-r30','DF_CALIBRATION'),('probe-q9-r30','DF_HOLDOUT')]
        shared_count = 4
        if legacy_holdout:
            new_work.insert(0,('probe-q4-r2','DF_CALIBRATION'))
            shared_count = 3
            assert first['observations'][3]['role']=='HOLDOUT'
            assert package['observations'][3]['role']=='CALIBRATION'
        assert completed[first_count:]==new_work
        assert package['observations'][:shared_count]==[dict(obs,cohort_step='') for obs in first['observations'][:shared_count]]
        assert package['probe_compile_axes_planned']==(20 if legacy_holdout else 12)
        reader=SimpleNamespace(root=ROOT,read=fixed,blob=runner_bytes)
        assert registry.StepPriceRegistry(reader).ingest(package)['status']=='REGISTERED'
        reader.blob=lambda commit,path:commit.encode()
        with pytest.raises(ValueError,match='SHARED_DF_CALIBRATION_PROVIDER_DIFFERS'):
            registry.StepPriceRegistry(reader).ingest(package)
        shutil.rmtree(run)
        assert function(worker,cref,{},second,reg,second_group)['observations']==package['observations']
        assert len(completed)==first_count+len(new_work)
        return
    if extra:
        with pytest.raises(controller.PreparationWait, match='additional probe'):
            function(worker,cref,{},run,reg,dict(group, matched_R=30))
        [leaf] = interrupted
        assert controller.Completion.df_execution_leaf(run).name == leaf
        with pytest.raises(controller.Held, match='MATCHED_PRICE_VALIDATION_HELD'):
            function(worker,cref,{},run,reg,dict(group, matched_R=30))
        assert completed.count((leaf,'DF_CALIBRATION' if extra == 'extra-calibration' else 'DF_HOLDOUT')) == 1
        assert all((name.startswith('probe-q4-') or name.startswith('probe-q9-')) for name,_ in completed[5:])
        report = controller.read(run/'ADAPTIVE_VALIDATION.json')
        assert report['history'][0]['status'] == 'HOLD'
        return
    package=function(worker,cref,{},run,reg,group)
    assert len(completed)==5 and len(package['observations'])==5
    assert controller.Completion.df_execution_leaf(run).name==completed[-1][0]
    assert controller.read(run/'ADAPTIVE_VALIDATION.json')['history'][0]['within'] is False
    recovered=function(worker,cref,{},run,reg,group)
    assert len(completed)==5 and recovered['model_source']==package['model_source']


@pytest.mark.parametrize('noisy', [False, True])
def test_h4_matched_campaign_uses_fresh_validation_and_replays_frozen_prices(monkeypatch, noisy):
    cfg, imp, cref, _, from_b = fixture()
    row = cfg['rounds'][0]
    row['R_outer'] = 30
    physical = dict(row['physical_candidate'], R_outer=30)
    physical.pop('id')
    physical['id'] = pipeline.candidate_id(physical)
    row.update(physical_candidate=physical, structure=pipeline.structure(physical))
    row['candidate'].update(R_outer=30, event_count=row['q_PF']*30)
    template = from_b(cfg, 0, physical, input_source={'configuration':cref},
                      execution_source={'commit':'ARTIFICIAL','path':C.CALLER}, expected_scalar=.2)
    anchors, holdouts = P.coordinates(template, 30)
    assert anchors[-1] == (4, 30) and holdouts[0] == (9, 30)
    plan = dict(configuration=cref, configuration_id=cfg['id'], actual_step=row['actual_delta_pf'],
                template_request=template, covered_rounds=[0], matched_R=30,
                anchors=[list(p) for p in anchors], holdouts=[list(p) for p in holdouts])
    reader = Documents()
    reader.add(cref['path'], cfg)
    pref = reader.add('MATCHED.json', plan)
    calls = []

    def acquire(point, models=None, *, cohort=''):
        q, r = point
        label = str(len(calls))
        calls.append((point, cohort))
        role = 'CALIBRATION' if models is None else 'HOLDOUT'
        n = 4 if models is None else 2
        offsets = [-30, 30, -30, 30] if noisy and point == [4, 30] and not cohort else [0] * n
        request = P.bind_probe(template, q, r, candidate_api=pipeline)
        cell = dict(role=role, request=request, cohort=label, indices=list(range(n)))
        rows = []
        for axis in ('X', 'Y'):
            paths = [dict(index=i, C=50+q*(5+r)+offset, seeds=[100*int(label)+i])
                     for i, offset in enumerate(offsets)]
            rows.append(dict(axis=axis,q=q,R=r,physical_id=request['physical_context']['physical_candidate']['id'],
                             n_paths=n,paths=paths,mean_C=P.enc(F(sum(p['C'] for p in paths), n))))
        obs = dict(point=point, role=role, cohort_step=cohort, rows=rows,
                   inputs_source=reader.add(label+'/INPUTS.json', dict(same_step_probe_plan=plan, probe_point=point, cells=[cell])),
                   means_source=reader.add(label+'/MEANS.json', dict(point=point, rows=rows)))
        if models is not None:
            obs['model_source'] = reader.add(label+'/MODELS.json',
                dict(status='FROZEN_2_AXIS_MODELS', holdout_not_opened=True, models=models))
            obs['price_source'] = reader.add(label+'/PRICES.json', dict(rows=[
                dict(m=0,axis=axis,configuration_id=cfg['id'],physical_id=physical['id'],
                     C_ref=P.enc(P.predict(models,row['q_PF'],30,axis))) for axis in ('X','Y')]))
        return obs

    observations, history = P.matched_campaign(plan, acquire)
    if noisy:
        assert calls[-3:] == [([9,30],''),([4,30],'extra-calibration'),([9,30],'fresh-validation')]
        assert history[0]['status'] == 'HOLD'
        return
    monkeypatch.setattr(registry,'df_validator',lambda _:lambda cell,index,axis,path,**kw:path)
    last = observations[-1]
    package = dict(kind='PR_DF_ADAPTIVE_STEP_MODEL',configuration_source=cref,implementation=imp,probe_plan_source=pref,
        inputs_source=pref,observations=observations,model_source=last['model_source'],price_source=last['price_source'],
        holdout_source=reader.add('MATCHED-CHECK.json',dict(history=history,final=history[-1])))
    reg = registry.StepPriceRegistry(reader)
    assert reg.ingest(package)['status'] == 'REGISTERED'
    assert reg.state['entries'][0]['domain']['matched_R'] == 30
