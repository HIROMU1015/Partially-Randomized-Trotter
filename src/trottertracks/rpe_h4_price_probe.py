"""H4 physical-price probes through the existing source-bound DF adapter.

Only the calibration circuit's q/R/time changes. The parent RPE round is
validated by the original provider first; probes are not new RPE rounds.
This module performs metadata arithmetic only, never sampling or compiling.
"""
from copy import deepcopy
from fractions import Fraction
import hashlib
import json
import math

from .rpe_hchain_adaptive_price import VALIDATION_Q


def exact(value):
    return Fraction(value['numerator'], value['denominator']) if isinstance(value,dict) else Fraction(value)


def enc(value):
    v=exact(value);return dict(numerator=v.numerator,denominator=v.denominator)


def key(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def piece_times(candidate, weights):
    """Exactly the fixed provider's binary64 T*w/q expression."""
    return tuple((candidate['T']*w/candidate['q']).hex() for w in weights)


def same_step_time(candidate, q, weights):
    if type(q) is not int or not 1<=q<=VALIDATION_Q[-1]:
        raise ValueError('Direct price probe q must be within 1..32')
    step=candidate['T']/candidate['q']
    if step.hex()!=float(candidate['delta']).hex():
        raise ValueError('Original price candidate has inconsistent binary64 step')
    wanted=piece_times(candidate,weights)
    center=step*q
    # Some decimal widths cannot be represented at a particular q using
    # binary64 T/q. Check neighbours, not a tolerance or a changed step.
    choices=(center,math.nextafter(center,0.),math.nextafter(center,math.inf))
    for time in choices:
        trial=dict(candidate,T=time,q=q)
        if (time/q).hex()==step.hex() and piece_times(trial,weights)==wanted:
            return time
    return None


def coordinates(template, matched_R=None):
    """Common small independent q/qR design, using representable probe times."""
    pc=template['physical_context'];c=pc['physical_candidate'];weights=pc['structure']['signed_weights']
    possible=[q for q in range(1,VALIDATION_Q[-1]+1) if same_step_time(c,q,weights) is not None]
    if len(possible)<3:
        raise ValueError('Insufficient exact same-step q probes within q=32')
    a,b=possible[:2];r=len(weights)
    anchors=[(a,r),(b,r),(a,r+1)]
    if matched_R is not None:
        if type(matched_R) is not int or matched_R <= r+1 or not {4, 9} <= set(possible):
            raise ValueError('Matched PR price requires exact same-step q=4 and q=9 probes')
        anchors = list(dict.fromkeys([*anchors, (4, r+1), (4, matched_R)]))
        return anchors, [(q, matched_R) for q in (9, 14) if q in possible]
    holdouts=[];previous=b
    for target in VALIDATION_Q:
        candidates=[q for q in possible if q>previous]
        if not candidates:break
        q=min(candidates,key=lambda q:(abs(q-target),q))
        holdouts.append((q,r+1));previous=q
    if not holdouts:raise ValueError('Independent exact same-step validation is unavailable')
    return anchors,holdouts


def bind_probe(template, q, r, *, candidate_api, probe_index=0):
    """Map one physical probe without pretending it has a paper κ or RPE m.

    ``template`` must be the original adapter.from_b output for an admitted
    physical round. The native context, sampler and full wrapper stay intact.
    """
    original=deepcopy(template);identity=original.pop('request_id')
    if key(original)!=identity or key(original['physical_context'])!=original['context_key']:
        raise ValueError('Original fixed price request differs')
    pc=original['physical_context'];parent=pc['physical_candidate'];weights=pc['structure']['signed_weights']
    if (parent['system']!='H4' or parent['method']!='PR' or pc['split'].get('tail_dictionary')
            or pc['one_body_policy']!='DETERMINISTIC' or pc['law']['definition']['model']!='ideal_finite_RTE_law'):
        raise ValueError('Existing H4 PR-DF price provider required')
    if type(r) is not int or r<len(weights):raise ValueError('Probe R is below the fixed formula minimum')
    time=same_step_time(parent,q,weights)
    if time is None:raise ValueError('Requested q cannot preserve the exact compiled piece times')
    c=dict(parent,T=time,q=q,delta=time/q,R_outer=r)
    c['id']=candidate_api.candidate_id(c);structure=candidate_api.structure(c)
    if (structure['signed_weights']!=weights or structure['formula_id']!=pc['structure']['formula_id']
            or structure['event_count']!=q*r):raise ValueError('Probe changed the fixed physical formula')
    # Keep the original law SOURCE, but do not misrepresent a deliberately
    # chosen probe R as an RPE κ-mapped observation.
    definition=deepcopy(pc['law']['definition'])
    declaration=definition.get('A_declaration')
    if declaration is not None:declaration.update(candidate_id=c['id'],q_PF=q,R_outer=r,K=c['K'])
    law=dict(definition=definition,configuration_id=original['configuration_id'],candidate_id=c['id'],
             event_mapping={'kind':'PHYSICAL_SAME_STEP_PRICE_PROBE_V1'})
    probe=dict(kind='H4_SAME_STEP_PRICE_PROBE_V1',template_request_id=identity,
               template_round=original['m'],target_step=enc(parent['T']/parent['q']),
               piece_times_hex=list(piece_times(parent,weights)),q=q,R=r)
    pc.update(physical_candidate=c,structure=structure,law=law)
    # m here is a private acquisition pathname index, not a RPE time label.
    original.update(m=probe_index,identity={'parent':deepcopy(template['identity']),'price_probe':probe},
                    law_binding=law,price_probe=probe,context_key=key(pc))
    original['request_id']=key(original)
    return original


def groups(configuration, quote, *, matched=False):
    """Independent exact-step groups, without requiring actual m to contain q=1,2."""
    config_rows={r['m']:r for r in configuration['rounds']}
    missing={};actions={};grouped={}
    for r in quote['rows']:
        index=r['m'],r['axis'];row=config_rows[r['m']]
        if (index in actions or (r.get('q'),r.get('R'))!=(row['q_PF'],row['R_outer'])
                or r.get('physical_id') not in (row['physical_candidate']['id'],row['candidate']['id'])):
            raise ValueError('Adaptive price quote physical axes differ')
        actions[index]=dict(m=r['m'],axis=r['axis'],physical_id=r.get('physical_id'),
                            action='REUSE_PRICE' if r.get('unit_price_RZ') is not None else 'NO_SAFE_PRICE_ACTION')
        if r.get('unit_price_RZ') is None:missing[index]=r
    if quote['configuration_id']!=configuration['id'] or set(actions)!={(m,a)for m in config_rows for a in ('X','Y')}:
        raise ValueError('Adaptive price quote coverage differs')
    for m,row in config_rows.items():
        weights = row['structure']['signed_weights']
        times=piece_times(row['physical_candidate'], weights)
        match = row['R_outer'] if matched and row['R_outer'] > len(weights)+1 else None
        grouped.setdefault((exact(row['actual_delta_pf']),times,match),[]).append(m)
    output=[];s=configuration['spec']
    for (step,times,match),ms in grouped.items():
        axes=[(m,a)for m in ms for a in ('X','Y')if(m,a)in missing]
        if not axes:continue
        if s['formula']!='2nd' or s['finite_K']!=2 or any(config_rows[m]['structure']['signed_weights']!=[1.] for m in ms):
            for k in axes:actions[k]['reason']='OUTSIDE_EXISTING_H4_DF_S2_K2_PRICE_MODEL'
            continue
        # Ambiguous saved receipts must be resolved before a new campaign.
        if any(missing[k].get('direct_alternatives') or (missing[k].get('needs') or {}).get('entry_ids') for k in axes):
            for k in axes:actions[k]['reason']='RECONCILE_ORIGINAL_PRICE_EVIDENCE'
            continue
        payload=dict(family={k:s[k]for k in ('binding','split','formula','finite_K','law','profile')},
                     actual_step=enc(step),piece_times_hex=list(times),rule='COMMON_ADAPTIVE_QR_V1')
        if match is not None:
            payload['matched_R'] = match
        gid=key(payload)
        output.append(dict(group_id=gid,actual_step=enc(step),covered_rounds=ms,
                           axis_keys=[dict(m=m,axis=a)for m,a in axes],status='CALIBRATION_DESIGN_READY',
                           adaptive_price_probe=True,design=dict(calibration_rounds=[],holdout_round=None),
                           **({'matched_R': match} if match is not None else {})))
        for k in axes:actions[k].update(action='CALIBRATION_REQUEST',group_id=gid)
    return dict(status='COMMON_ADAPTIVE_PRICE_GROUPS',groups=output,round_actions=list(actions.values()),execution_performed=False)


def fit_models(plan, observations):
    """Use the shared exact fitter on verified, distinct finite-cohort means."""
    from . import price_model_validation as linear
    context=plan['template_request']['physical_context']
    route=dict(binding=context['binding'],split=context['split'],actual_step=plan['actual_step'],
               piece_times_hex=list(piece_times(context['physical_candidate'],context['structure']['signed_weights'])))
    cohorts = {}
    for observation in observations:
        cohorts.setdefault(tuple(observation['point']), []).append(observation)
    result={}
    for axis in ('X','Y'):
        records=[]
        for (q,r), observations_at_point in cohorts.items():
            entries = [next(row for row in o['rows'] if row['axis'] == axis) for o in observations_at_point]
            row = entries[0]
            if (row['q'],row['R'])!=(q,r):raise ValueError('Probe mean features differ')
            n = sum(entry['n_paths'] for entry in entries)
            mean = sum(exact(entry['mean_C'])*entry['n_paths'] for entry in entries) / n
            sources = [o['means_source'] for o in observations_at_point]
            records.append(linear.record(cell_id=row['physical_id'],role='CALIBRATION',route=route,axis=axis,
                features={'one':1,'q':q,'qR':q*r},rz_count=mean,kind='DIRECT_COMPILED_FINITE_SAMPLE',
                source=sources[0] if len(sources) == 1 else sources,
                implementation=dict(lowering_id=context['price_profile']['lowering_id'],
                    provider=context['implementation']),profile=context['price_profile'],n_paths=n,
                law=dict(model='ideal_finite_RTE_law',K=context['physical_candidate']['K'])))
        result[axis]=linear.fit(records,features=['one','q','qR'],design_source={'maximum_direct_q':VALIDATION_Q[-1],
            'rule':'COMMON_ADAPTIVE_QR_V1','actual_step':plan['actual_step']})
    return result


def predict(models,q,r,axis):
    from . import price_model_validation as linear
    return linear.predict(models[axis],{'one':1,'q':q,'qR':q*r})


def compare(models, observation):
    from .rpe_hchain_adaptive_price import VALIDATION_TOLERANCE
    q,r=observation['point'];rows=[]
    for axis in ('X','Y'):
        row=next(x for x in observation['rows'] if x['axis']==axis)
        measured=exact(row['mean_C']);predicted=predict(models,q,r,axis)
        if measured<=0:raise ValueError('Positive independent full-wrapper mean required')
        relative=(predicted-measured)/measured
        rows.append(dict(axis=axis,predicted=enc(predicted),observed=enc(measured),relative_error=enc(relative),
                         within=abs(relative)<=VALIDATION_TOLERANCE))
    return dict(within=all(r['within'] for r in rows),rows=rows,tolerance=enc(VALIDATION_TOLERANCE),
                point=observation['point'],means_source=observation['means_source'])


def matched_campaign(plan, acquire):
    """Use two independent cohorts through the fixed H4 path-count interface."""
    from statistics import variance
    from .rpe_hchain_matched_price import comparison, prediction_weights

    q9 = plan['holdouts'][0]
    initial = []
    history = []
    all_observations = []

    def obtain(point, models=None, *, cohort=''):
        observation = acquire(point, models, cohort=cohort)
        all_observations.append(observation)
        return observation

    def samples(observations, axis):
        raw = {}
        for observation in observations:
            row = next(row for row in observation['rows'] if row['axis'] == axis)
            raw.setdefault(tuple(observation['point']), []).extend(exact(path['C']) for path in row['paths'])
        return raw

    def check(calibration, point, *, cohort='', earlier=()):
        models = fit_models(plan, calibration)
        latest = obtain(point, models, cohort=cohort)
        checks = {}
        add_calibration = False
        for axis in ('X', 'Y'):
            before = samples(calibration, axis)
            after = samples([*earlier, latest], axis)[tuple(point)]
            weights = prediction_weights([[Fraction(1), Fraction(q), Fraction(q*r)] for q, r in before],
                                         [Fraction(1), Fraction(point[0]), Fraction(point[0]*point[1])])
            parts = {p: w*w*variance(values)/len(values)
                     for w, (p, values) in zip(weights, before.items(), strict=True)}
            checks[axis] = comparison(predict(models, *point, axis), sum(parts.values()), after,
                                      minimum_samples=min(len(after), *(len(v) for v in before.values())))
            add_calibration |= (checks[axis]['grade'] == 'HOLD'
                                and parts[(4, plan['matched_R'])] >= checks[axis]['validation_variance'])
        grades = {c['grade'] for c in checks.values()}
        grade = 'FAIL' if 'FAIL' in grades else 'HOLD' if 'HOLD' in grades else 'PASS'
        history.append(dict(status=grade, within=grade == 'PASS', checks=checks, point=point,
                            means_source=latest['means_source'], add_calibration=add_calibration))
        return latest

    for point in plan['anchors']:
        initial.append(obtain(point))
    calibration = list(initial)
    validated = [check(calibration, q9)]
    if history[-1]['status'] == 'HOLD':
        if history[-1]['add_calibration']:
            calibration.append(obtain([4, plan['matched_R']], cohort='extra-calibration'))
            validated = [check(calibration, q9, cohort='fresh-validation')]
        else:
            extra = check(calibration, q9, cohort='extra-validation', earlier=validated)
            validated.append(extra)
    if history[-1]['status'] == 'FAIL' and len(plan['holdouts']) > 1:
        check([*calibration, *validated], plan['holdouts'][1])
    return all_observations, history
