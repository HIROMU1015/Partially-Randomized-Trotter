"""Bounded same-step PR-Pauli price design; every observed point retains P1–P6."""
from fractions import Fraction
from .rpe_h4_price_probe import exact,enc,key
from .rpe_hchain_adaptive_price import VALIDATION_Q,VALIDATION_TOLERANCE
from . import price_model_validation as linear


def coordinates(step):
    # The existing Pauli audit needs a first and a later PF block. Its
    # request contract also requires *exact* T=q*step in binary64.
    possible=[q for q in range(2,VALIDATION_Q[-1]+1) if Fraction(float(step*q))==step*q]
    if len(possible)<3:raise ValueError('No independent exact Pauli q design within q=32')
    a,b=possible[:2];holdouts=[];previous=b
    for target in VALIDATION_Q:
        eligible=[q for q in possible if q>previous]
        if not eligible:break
        q=min(eligible,key=lambda q:(abs(q-target),q));holdouts.append([q,2]);previous=q
    return [[a,1],[b,1],[a,2]],holdouts


def groups(cfg,quote):
    known={(r['m'],r['axis']):r for r in quote['rows']};s=cfg['spec'];result=[]
    if s['formula']!='2nd' or s['finite_K']!=2:raise ValueError('Existing S2 K=2 Pauli audit required')
    by_step={}
    for row in cfg['rounds']:by_step.setdefault(exact(row['actual_delta_pf']),[]).append(row['m'])
    for step,rounds in by_step.items():
        missing=[known[m,a]for m in rounds for a in ('X','Y')if known[m,a].get('unit_price_RZ') is None]
        if not missing:continue
        if any(r.get('direct_alternatives') or (r.get('needs') or {}).get('entry_ids') for r in missing):continue
        anchors,holdouts=coordinates(step)
        gid=key(dict(family={k:s[k]for k in ('binding','split','law','profile','formula','finite_K')},step=enc(step),rule='PAULI_ADAPTIVE_QR_V1'))
        result.append(dict(group_id=gid,covered_rounds=rounds,actual_step=enc(step),anchors=anchors,holdouts=holdouts))
    return result


def observe(point,package,read):
    price=read(package['price_source']);binding=read(package['binding_source']);req=binding['request'];q,r=point
    if (req['q'],req['R'])!=(q,r):raise ValueError('Pauli probe receipt q/R differs')
    raw=price['calibration_cell']['rows'];rows=[]
    for axis in ('X','Y'):
        paths=[v for v in raw if v['axis']==axis]
        if len(paths)!=2 or len({v['path_id']for v in paths})!=2:raise ValueError('Pauli audit needs two independent paths')
        rows.append(dict(axis=axis,physical_id=req['candidate_id'],q=q,R=r,n_paths=2,
                         mean_C=enc(Fraction(sum(v['compiled_RZ']for v in paths),2))))
    return dict(point=point,rows=rows,package=package,seeds=binding['step_seeds'])


def fit(cfg,group,observations,imp):
    models={}
    for axis in ('X','Y'):
        rows=[]
        for obs in observations:
            row=next(r for r in obs['rows']if r['axis']==axis);q,r=obs['point']
            rows.append(linear.record(cell_id=row['physical_id'],role='CALIBRATION',route=dict(group=group['group_id']),axis=axis,
                features=dict(one=1,q=q,qR=q*r),rz_count=row['mean_C'],kind='DIRECT_COMPILED_FINITE_SAMPLE',
                source=obs['package']['price_source'],implementation=imp,profile=cfg['spec']['profile'],n_paths=2,law=cfg['spec']['law']))
        models[axis]=linear.fit(rows,features=['one','q','qR'],design_source=dict(group=group['group_id'],rule='PAULI_ADAPTIVE_QR_V1'))
    return models


def compare(models,obs):
    rows=[];q,r=obs['point']
    for row in obs['rows']:
        v=exact(row['mean_C']);pred=linear.predict(models[row['axis']],dict(one=1,q=q,qR=q*r))
        if v<=0:raise ValueError('Positive Pauli finite-cohort mean required')
        error=(pred-v)/v
        rows.append(dict(axis=row['axis'],prediction=enc(pred),observed=enc(v),relative_error=enc(error),within=pred>0 and abs(error)<=VALIDATION_TOLERANCE))
    return dict(point=obs['point'],rows=rows,within=len(rows)==2 and all(v['within']for v in rows),tolerance=enc(VALIDATION_TOLERANCE))
