"""Same-step deterministic price probes via the fixed H4 PF provider.

The generated M=0 objects are price-only metadata. Signal and Q3 always use
 the original RPE configuration. The existing selected compiler/C audit owns
 every direct observation.
"""
from copy import deepcopy
from fractions import Fraction
from .rpe_h4_price_probe import enc, exact, key, piece_times, same_step_time
from .rpe_hchain_adaptive_price import VALIDATION_Q, VALIDATION_TOLERANCE
from . import price_model_validation as linear

SCOPE = 'COMMON_ADAPTIVE_PF_SAME_STEP_PRICE_REFERENCE'


def design(value):
    cfg=value['configuration'];requests=value['prepared']['pending']['requests']
    known={(r['m'],r['axis']) for r in value['direct_prices']}
    groups={}
    for req in requests:
        row=cfg['rounds'][req['m']];c=req['physical_candidate'];weights=row['structure']['signed_weights']
        family={k:cfg['spec'][k] for k in ('binding','split','formula','profile','law')}
        step=exact(row['actual_delta_pf']);times=piece_times(c,weights)
        gid=key(dict(family=family,step=enc(step),piece_times_hex=list(times)))
        g=groups.setdefault(gid,dict(group_id=gid,actual_step=enc(step),piece_times_hex=list(times),rounds=[],template=req['m']))
        g['rounds'].append(req['m'])
    output=[]
    for g in groups.values():
        if all((m,a) in known for m in g['rounds'] for a in ('X','Y')):continue
        req=requests[g['template']];c=req['physical_candidate'];weights=cfg['rounds'][g['template']]['structure']['signed_weights']
        if len(g['rounds'])==1 and c['q']<=VALIDATION_Q[-1]:
            g.update(mode='DIRECT',anchors=[c['q']],holdouts=[])
        else:
            possible=[q for q in range(1,VALIDATION_Q[-1]+1) if same_step_time(c,q,weights) is not None]
            if len(possible)<3:
                g.update(mode='UNAVAILABLE',anchors=[],holdouts=[])
            else:
                a,b=possible[:2];holdouts=[];previous=b
                for target in VALIDATION_Q:
                    eligible=[q for q in possible if q>previous]
                    if not eligible:break
                    q=min(eligible,key=lambda q:(abs(q-target),q));holdouts.append(q);previous=q
                g.update(mode='AFFINE_Q',anchors=[a,b],holdouts=holdouts)
        output.append(g)
    return output


def base_plan(root,cfg,source,evidence):
    prepared=evidence.plan(root,cfg,source);direct=evidence.accepted_direct(root,prepared)
    pool=evidence.mean_pool(str(root));means=[]
    for req in prepared['pending']['requests']:
        hits=pool.get(evidence.physical_key(req['physical_candidate']),[])
        means.append(dict(m=req['m'],physical_id=req['physical_candidate']['id'],acquisition='REUSE_SAVED_MEAN' if hits else 'NEW_MEAN_REQUIRED',saved_source=hits[0]['source'] if hits else None))
    value=dict(schema='D_PF_SELECTED_EVIDENCE_PLAN_V1',configuration=cfg,prepared=prepared,direct_prices=direct,
        signal_rounds=means,new_signal_means=sum(r['saved_source'] is None for r in means),new_compile_cells=[],
        calibration_rounds=[],holdout_round=None,actual_width=cfg['spec']['delta_pf'],maximum_new_compile=0,
        new_Q3=0,price_scope=SCOPE)
    value['adaptive_groups']=design(value)
    value['maximum_new_compile']=2*sum(len(g['anchors'])+len(g['holdouts']) for g in value['adaptive_groups'])
    return value


def build_probe(root,value,group,q,source,*,evidence,baseline,selected_axes=False):
    if group not in design(value) or q not in group['anchors']+group['holdouts']:
        raise ValueError('PF probe outside exact common design')
    cfg=value['configuration'];m=group['template'];parent=value['prepared']['pending']['requests'][m]['physical_candidate']
    weights=cfg['rounds'][m]['structure']['signed_weights'];time=same_step_time(parent,q,weights)
    if time is None:raise ValueError('PF probe cannot preserve exact native piece times')
    spec=deepcopy(cfg['spec']);spec.update(h=enc(Fraction(time)),M=0,delta_pf=enc(Fraction(time)/q))
    probe=baseline.configure(root,spec);prepared=evidence.plan(root,probe,source)
    [row]=prepared['pending']['requests'];physical=row['physical_candidate']
    if (physical['q']!=q or physical['T']!=time or physical['delta']!=parent['delta'] or
            piece_times(physical,weights)!=tuple(group['piece_times_hex']) or
            any(physical[k]!=parent[k] for k in ('system','method','prefix','formula','R_outer','K')) or
            any(probe['spec'][k]!=cfg['spec'][k] for k in ('binding','split','formula','profile','law'))):
        raise ValueError('Fixed PF mapper changed the physical probe domain')
    direct=evidence.accepted_direct(root,prepared);axes=[a for a in ('X','Y') if not any(r['axis']==a for r in direct)]
    if axes and len(axes)!=2 and not selected_axes:raise ValueError('One saved PF axis requires axis-aware fixed provider')
    role='CALIBRATION' if q in group['anchors'] else 'HOLDOUT'
    result=dict(schema='D_PF_SELECTED_EVIDENCE_PLAN_V1',configuration=probe,prepared=prepared,direct_prices=direct,
        new_compile_cells=[dict(m=0,axes=axes,role=role)] if axes else [],calibration_rounds=[0] if role=='CALIBRATION' else [],
        holdout_round=0 if role=='HOLDOUT' else None,actual_width=probe['spec']['delta_pf'],maximum_new_compile=len(axes),
        price_scope=SCOPE,price_probe_only=True,parent_configuration_id=cfg['id'],group=group,probe_q=q)
    if selected_axes and axes:result['selected_axis_compile']=True
    return result


def fit(value,group,observations):
    cfg=value['configuration'];models={}
    for axis in ('X','Y'):
        rows=[]
        for item in observations:
            r=next(r for r in item['prices'] if r['axis']==axis)
            if r['gate'] not in ('C_IMPLEMENTATION_GUARD_PASS','EXISTING_C_ADMITTED_PHYSICAL_MATCH'):
                raise ValueError('PF same-step model requires original C-admitted direct prices')
            rows.append(linear.record(cell_id=r['physical_id'],role='CALIBRATION',route=dict(group_id=group['group_id']),axis=axis,
                features=dict(one=1,q=item['q']),rz_count=r['unit_price_RZ'],kind='DIRECT_COMPILED_DETERMINISTIC',
                source=r['price_evidence'],implementation=dict(lowering_id='H46_LONG_TIME_NATIVE_COMPOSE'),profile=cfg['spec']['profile']))
        models[axis]=linear.fit(rows,features=['one','q'],design_source=dict(group=group['group_id'],rule='COMMON_ADAPTIVE_Q_V1'))
    return models


def compare(models,observation):
    rows=[]
    for r in observation['prices']:
        q=observation['q'];obs=exact(r['unit_price_RZ']);pred=linear.predict(models[r['axis']],dict(one=1,q=q))
        if obs<=0:raise ValueError('Positive independent PF price required')
        error=(obs-pred)/obs;rows.append(dict(axis=r['axis'],q=q,observed=enc(obs),predicted=enc(pred),relative_error=enc(error),
            within=pred>0 and abs(error)<=VALIDATION_TOLERANCE,receipt=r['price_evidence']))
    return dict(q=observation['q'],rows=rows,within=len(rows)==2 and all(r['within'] for r in rows),tolerance=enc(VALIDATION_TOLERANCE))


def verify_result(value,result):
    """Replay the common fit/independent order without any scientific calls."""
    g=result['group'];obs=result['observations'];points=[o['q'] for o in obs]
    if g not in design(value) or points!=g['anchors']+g['holdouts'][:len(points)-len(g['anchors'])]:
        raise ValueError('PF adaptive probe order differs')
    if g['mode']=='DIRECT':
        if result.get('models') is not None or result['history'] or points!=g['anchors']:
            raise ValueError('Direct PF probe cannot carry a fitted model')
        return
    known=obs[:len(g['anchors'])];history=[];accepted=None
    for independent,prior in zip(obs[len(known):],result['history'],strict=True):
        models=fit(value,g,known);check=compare(models,independent)
        record=dict(prior);record.pop('model_source')
        if record!=check:raise ValueError('PF adaptive independent comparison differs')
        history.append(check);known.append(independent)
        if check['within']:
            accepted=models
            if independent!=obs[-1]:raise ValueError('Extra PF probe after accepted holdout')
    if result.get('models')!=accepted or (accepted is None and points!=g['anchors']+g['holdouts']):
        raise ValueError('PF adaptive model must stop only on agreement or at the bound')


def table(value,results,model_source):
    """Keep direct observations; apply only accepted affine models to original rounds."""
    cfg=value['configuration'];known={(r['m'],r['axis']):deepcopy(r) for r in value['direct_prices']};holdouts=[]
    for result in results:
        verify_result(value,result)
        g=result['group'];observations=result['observations'];model=result.get('models')
        if model is not None:
            check=result['history'][-1]
            if not check['within']:raise ValueError('Unvalidated PF price model must not be quoted')
            holdouts.extend(check['rows'])
        for m in g['rounds']:
            req=value['prepared']['pending']['requests'][m];target=req['physical_candidate']
            direct={r['axis']:r for o in observations for r in o['prices'] if r['physical_id']==target['id']}
            for a in ('X','Y'):
                if (m,a) in known:continue
                if a in direct:
                    known[m,a]=dict(direct[a],m=m,price_evidence=dict(direct[a]['price_evidence'],price_probe_only=True,source_probe_m=0))
                elif model:
                    price=linear.predict(model[a],dict(one=1,q=target['q']))
                    if price<=0:continue
                    known[m,a]=dict(m=m,axis=a,physical_id=target['id'],unit_price_RZ=enc(price),kind='CONDITIONAL_AFFINE_PRICE_REFERENCE',
                        price_evidence=dict(source=model_source,group_id=g['group_id'],axis=a),gate='MODEL_REFERENCE_LONG_Q_UNCERTAINTY_UNKNOWN',
                        q=target['q'],T=cfg['rounds'][m]['T'],actual_delta_pf=g['actual_step'],model_error_bound_RZ=None)
    rows=[known[k] for k in sorted(known)]
    return dict(configuration_id=cfg['id'],axes=rows,holdout=holdouts,model=model_source,scope=SCOPE,qualified_for_candidate=False,
                price_error_bound=None,coverage='COMPLETE' if len(rows)==2*len(cfg['rounds']) else 'PARTIAL_DIRECT_PRICE_EVIDENCE')
