"""Metadata and artificial receipt tests: no signals, native compiles or Q3."""
from copy import deepcopy
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace
import sys
import pytest

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
from trottertracks import baseline_signal_pipeline as C, pf_candidate_space as K
from trottertracks import rpe_h4_pf_price_probe as PF,rpe_h4_pauli_price_probe as PA
from trottertracks.pf_distributed_preparation import run_adaptive_prices
from trottertracks.pr_step_price_registry import StepPriceRegistry
from test_pr_step_price_registry import Documents,pauli_fixture,missing_quote


def pf_value(method,p,formula):
    cfg=K.configure(ROOT,method,p,formula,'1')
    def plan(root,cfg,source):
        target=dict(quantity='ORIGINAL_DF_H_TARGET_ENERGY',binding=cfg['spec']['binding'],energy_shift_ha=0,source={'artificial':True})
        return dict(pending=C.prepare(root,cfg,target=target,references=[]))
    evidence=SimpleNamespace(plan=plan,accepted_direct=lambda *_:[])
    value=dict(configuration=cfg,prepared=plan(ROOT,cfg,None),direct_prices=[])
    value['adaptive_groups']=PF.design(value)
    return value,evidence


@pytest.mark.parametrize('method,p,formula',[('FULL_PF',10,'2nd'),('FULL_PF',10,'4th'),('TRUNCATED_PF',4,'2nd'),('TRUNCATED_PF',7,'4th(m5_best)')])
def test_deterministic_pf_probe_uses_original_mapper_and_exact_piece_times(method,p,formula):
    value,evidence=pf_value(method,p,formula);[g]=value['adaptive_groups'];q=g['holdouts'][0]
    before=deepcopy(value['configuration']);probe=PF.build_probe(ROOT,value,g,q,{'artificial':True},evidence=evidence,baseline=C)
    assert probe['price_probe_only'] and probe['configuration']['spec']['M']==0
    assert value['configuration']==before and before['spec']['M']==12
    [row]=probe['prepared']['pending']['requests'];physical=row['physical_candidate']
    assert physical['q']==q and physical['prefix']==p and physical['formula']==formula
    assert PF.piece_times(physical,before['rounds'][0]['structure']['signed_weights'])==tuple(g['piece_times_hex'])
    with pytest.raises(ValueError):PF.build_probe(ROOT,value,g,33,{'artificial':True},evidence=evidence,baseline=C)


def test_pf_refit_is_frozen_before_each_independent_point_and_quotes_original_rounds(tmp_path):
    value,_=pf_value('FULL_PF',10,'2nd');[g]=value['adaptive_groups'];order=[];known_models={}
    def probe(group,q,role):
        order.append((role,q));mean=10+20*q
        if role=='holdout':
            assert q in known_models
            if q==g['holdouts'][0]:mean+=30
            else:mean=PF.linear.predict(known_models[q]['X'],dict(one=1,q=q))
        from trottertracks.pf_pr_rpe_pipeline import candidate_id
        parent=value['prepared']['pending']['requests'][0]['physical_candidate'];T=PF.same_step_time(parent,q,[1.]);phys=candidate_id(dict(parent,T=T,q=q,delta=T/q))
        return dict(q=q,physical_id=phys,prices=[dict(m=0,axis=a,physical_id=phys,unit_price_RZ=PF.enc(mean),kind='DIRECT_COMPILED_DETERMINISTIC',gate='C_IMPLEMENTATION_GUARD_PASS',price_evidence={'source':f'{q}/{a}'})for a in ('X','Y')])
    def freeze(group,obs,q):
        order.append(('freeze',q));m=PF.fit(value,group,obs);known_models[q]=m;return dict(models=m,source={'commit':'ARTIFICIAL','path':str(q)})
    results=run_adaptive_prices(value,tmp_path,probe=probe,freeze=freeze,finish=lambda x:x)
    [result]=results;assert not result['history'][0]['within'] and result['history'][1]['within']
    assert order==[('calibration',1),('calibration',2),('freeze',g['holdouts'][0]),('holdout',g['holdouts'][0]),('freeze',g['holdouts'][1]),('holdout',g['holdouts'][1])]
    table=PF.table(value,results,{'commit':'ARTIFICIAL','path':'ADAPTIVE_MODELS.json'})
    assert table['coverage']=='COMPLETE' and len(table['axes'])==26
    assert table['configuration_id']==value['configuration']['id']
    from trottertracks.pf_distributed_preparation import terminal_model_prices
    from trottertracks.pf_optimizer_connection import physical_ids
    from trottertracks.rpe_pf_price_validation import describe_candidate
    parent=value['configuration'];extended=C.configure(ROOT,dict(parent['spec'],M=13))
    model=dict(configuration_id=parent['id'],groups=results,long_q_error_bound=None)
    extended_prices=terminal_model_prices(parent,extended,'FULL_PF',table,model,physical_ids(ROOT,extended)[13])
    assert len(extended_prices)==2 and all(r['m']==13 for r in extended_prices)
    reader=Documents();reader.add('ADAPTIVE_MODELS.json',model)
    candidate=dict(method='FULL_PF',configuration_id=parent['id'],configuration_body=parent,price_axes=table['axes'])
    assert describe_candidate(ROOT,candidate,reader)==[]
    failed=deepcopy(result);failed['models']=None
    with pytest.raises(ValueError):PF.table(value,[failed],{'artificial':True})


def test_pauli_bounded_design_and_original_audit_registry_replay():
    reader,cfg,imp,template=pauli_fixture();step=Fraction(.2)
    group=next(g for g in PA.groups(cfg,missing_quote(cfg))if PA.exact(g['actual_step'])==step)
    assert group['anchors']==[[2,1],[4,1],[2,2]] and group['holdouts'][0]==[8,2]
    observations=[];history=[];known=[]
    for i,(q,r) in enumerate(group['anchors']+group['holdouts'][:2]):
        suffix=f'probe{i}/';p=deepcopy(template);binding=reader.read(template['binding_source']);req=binding['request']
        req.update(q=q,R=r,T=float(step*q),candidate_id=f'PROBE-{i}')
        req['physical_cell'].update(q=q,R=r,T=float(step*q));binding['step_seeds']=[[i*1000+j*q+k for k in range(q)]for j in range(2)]
        p['binding_source']=reader.add(suffix+'BINDING.json',binding)
        raw=reader.read(template['raw_source']);raw['binding']=p['binding_source'];p['raw_source']=reader.add(suffix+'RESULT.json',raw)
        inputs=reader.read(template['audit_inputs_source']);price=reader.read(template['price_source']);audit=reader.read(template['audit_source'])
        for row in price['calibration_cell']['rows']:
            v=reader.read(row['receipt']);v['request']=req;v['record']['metrics']['rz_count']=11+5*q+2*q*r
            if i==3:v['record']['metrics']['rz_count']+=30
            if i==4:v['record']['metrics']['rz_count']=int(PA.linear.predict(models[row['axis']],dict(one=1,q=q,qR=q*r)))
            loc=reader.add(suffix+row['receipt']['path'],v);row.update(q=q,R=r,physical_id=req['candidate_id'],compiled_RZ=v['record']['metrics']['rz_count'],receipt=loc)
            path=next(p for p in inputs['paths']if p['path_id']==row['path_id']);path['axes'][row['axis']]['receipt']=loc
        audit['segments']={pid:[dict(context='LATER',body_rz=2*r)for _ in range(q-1)]for pid in audit['paths_ok']}
        p['price_source']=reader.add(suffix+'PRICE.json',price);p['audit_source']=reader.add(suffix+'AUDIT.json',audit);p['audit_inputs_source']=reader.add(suffix+'INPUTS.json',inputs)
        p['preparation_group']['driver_metadata']['request']=req
        p['preparation_group']['driver_request']['driver_spec']['adaptive_probe']=[q,r]
        obs=PA.observe([q,r],p,reader.read)
        if i>=3:
            models=PA.fit(cfg,group,known,imp)
            # Set final held-out observation to the exact predicted integral count where possible.
            if i==4:
                for row in price['calibration_cell']['rows']:
                    v=reader.read(row['receipt']);v['record']['metrics']['rz_count']=round(PA.linear.predict(models[row['axis']],dict(one=1,q=q,qR=q*r)))
                    row['compiled_RZ']=v['record']['metrics']['rz_count'];reader.add(row['receipt']['path'],v)
                reader.add(p['price_source']['path'],price);obs=PA.observe([q,r],p,reader.read)
            frozen=reader.add(suffix+'MODEL.json',dict(group=group,observations=known,models=models,holdout=[q,r]))
            history.append(dict(PA.compare(models,obs),model_source=frozen))
        observations.append(obs)
        if i!=4:known.append(obs)
    assert history[0]['within'] is False and history[1]['within'] is True
    package=dict(kind='PR_PAULI_ADAPTIVE_STEP_MODEL',configuration_source=template['configuration_source'],implementation=imp,
                 group=group,observations=observations,history=history,model_source=history[-1]['model_source'])
    registry=StepPriceRegistry(reader);assert registry.ingest(package)['status']=='REGISTERED'
    modified=deepcopy(package);modified['observations'][-1]['rows'][0]['mean_C']=PA.enc(1)
    with pytest.raises(ValueError):StepPriceRegistry(reader).ingest(modified)


def test_normal_h4_scope_selects_all_four_adaptive_price_methods(tmp_path):
    import json
    from trottertracks.rpe_local0_search import resolve,request_service
    p,r=tmp_path/'problem.json',tmp_path/'round.json'
    methods={m:dict(family='PR' if m.startswith('PR') else 'PF') for m in ('FULL_PF','TRUNCATED_PF','PR_DF','PR_PAULI')}
    p.write_text(json.dumps(dict(problem=dict(system='H4',hamiltonian_data=dict(expected=dict(fragment_count=10))),rpe=dict(M=12),methods=methods,search=dict(max_steps_per_method=10))))
    r.write_text(json.dumps(dict(methods=list(methods),max_new_q3_per_method={m:0 for m in methods})))
    config=dict(problem=str(p),round=str(r),entry='method',code_source='a'*40)
    req=dict(action='planonly',scope=dict(methods=list(methods),adaptive_price_calibration=True))
    _,spec,canonical=resolve(request_service(config,req),req)
    assert set(canonical['adaptive_price_methods'])==set(methods)
    assert spec['pf_completion']['adaptive_price_calibration']
    assert spec['candidate_completion']['adaptive_price_calibration']
    assert spec['candidate_completion']['adaptive_pauli_price_calibration']
    assert spec['candidate_completion']['pauli_adaptive_provider_source']==config['code_source']
