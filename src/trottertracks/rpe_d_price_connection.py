"""Passive D request/path/externally supplied mean -> existing B price inputs.

No Runtime/Adapter construction, event sampling, preparation, compile, averaging,
fit, interval construction or scientific qualification takes place here.
"""
import ast
from copy import deepcopy
from fractions import Fraction
from functools import lru_cache
from types import SimpleNamespace

from . import rpe_optimization_pipeline as I
from .rpe_hchain_price_lowering import PRICE_ROUNDOFF_POLICY, within_price_roundoff

MODULE='src/trottertracks/rpe_d_price_connection.py'
PATH='PR_CANDIDATE_PAIRED_PATH_PRICE'
MEAN='FULL_WRAPPER_MEAN_COMPILED_PRICE'
# D's Pauli-tail price connection at D's fixed SOURCE (same blob at f2a2c3af):
# read-only reuse of its pure round_request() and route/SOURCE constants.
D_PAULI=dict(commit='8b28dce02cc5b5da1a8f4f1718f0b9f855759978',path='src/trottertracks/pauli_tail_price_connection.py')
D_CONSTANTS=('MODULE','DICTIONARY_KIND','SCALAR_QUANTITY','LOWERING_ID','ROUTE','D2_SOURCE','NATIVE','WRAPPER',
             'NATIVE_POLICY','QUANTITY')


@lru_cache(maxsize=None)
def _d_pauli(root):
    """D's unchanged pure round_request() and its route constants."""
    from .r_price_phase1_science import functions
    tree=ast.parse(I.C.blob(root,D_PAULI['commit'],D_PAULI['path']))
    nodes=[n for n in tree.body if isinstance(n,ast.Assign) and len(n.targets)==1
           and isinstance(n.targets[0],ast.Name) and n.targets[0].id in D_CONSTANTS]
    consts=dict(dict=dict)  # literal/dict(...) constants only (no I/O, no imports)
    exec(compile(ast.Module(body=nodes,type_ignores=[]),D_PAULI['commit']+':'+D_PAULI['path'],'exec'),consts)
    if set(D_CONSTANTS)-set(consts):raise ValueError('D Pauli constants unavailable')
    scope=dict(deepcopy=deepcopy,Fraction=Fraction)
    functions(root,D_PAULI['commit'],D_PAULI['path'],('round_request',),scope)
    return SimpleNamespace(round_request=scope['round_request'],**{k:consts[k] for k in D_CONSTANTS})


def pauli_requests(root,request,*,axes=('X','Y')):
    """C Pauli planner rows checked against D's own round_request (metadata only).

    D's request echoes B's identity/law and its schedule facts (T, q, R, K,
    prefix, candidate id, lambda_P); they must equal the C physical context.
    No sampling, circuit, compile or price. Prices enter later only through
    the guard with D's sidecar (route PR_PAULI_TAIL, D's LOWERING_ID).
    """
    I._validate(root,request);api=I.providers(str(root));B=api.B
    if request['provider']!='A_PR_PAULI':raise ValueError('Pauli-tail planner request required')
    d=_d_pauli(str(root));config=request['configuration'];tail=config['spec']['split']['tail_dictionary']
    from .price_implementation_guard import PAULI_D2
    if tail.get('kind')!=d.DICTIONARY_KIND or d.LOWERING_ID!=PAULI_D2 or d.ROUTE!='PR_PAULI_TAIL':
        raise ValueError('D Pauli dictionary kind/lowering/route differs from the C guard')
    dictionary=request.get('pauli_dictionary')
    if dictionary is None:dictionary=I._pinned_json(str(root),tail['source']['commit'],tail['source']['path'])
    packet=dict(configuration=config,dictionary_identity=tail,rounds=[dict(m=r['m'],candidate_id=r['candidate']['id'],
        identity=r['identity'],law_binding=r['law_binding']) for r in config['rounds']])
    rows=I.price_requests(root,request,axes=axes)
    for row in rows:
        r=d.round_request(packet,row['m'],dictionary);c=row['physical_context']['physical_candidate']
        if (r['candidate_id']!=c['id'] or r['T']!=B.a.exact_scalar(c['T'])
                or (r['q'],r['R'],r['K'],r['prefix'])!=(c['q'],c['R_outer'],c['K'],c['prefix'])
                or B.a.exact_scalar(r['lambda_P'])!=B.a.exact_scalar(config['spec']['split']['lambda_R'])
                or not I.C.p.same(r['identity'],row['identity']) or not I.C.p.same(r['law_binding'],row['law_binding'])):
            raise ValueError('D Pauli round request differs from C planner physical context')
        row.update(expected_route=d.ROUTE,expected_lowering_id=d.LOWERING_ID,expected_native_policy=d.NATIVE_POLICY,
            expected_scalar_quantity=d.SCALAR_QUANTITY,expected_lowering_source=deepcopy(d.D2_SOURCE),
            d_pauli_round=dict(source=dict(D_PAULI,function='round_request'),candidate_id=r['candidate_id'],
                T=B.a.exact_value(r['T']),q=r['q'],R_outer=r['R'],K=r['K'],prefix=r['prefix'],lambda_P=r['lambda_P']),
            source=dict(module=MODULE,D_PAULI=deepcopy(D_PAULI)))
    return rows


def extension(d_request):
    return dict(lowering_id=d_request['physical_context']['price_profile']['lowering_id'],
        source=dict(commit=I.D_ADAPTER_SOURCE,path='src/trottertracks/efficient_controlled_zz.py'))


def pending_requests(root,request,*,input_source,execution_source,axes=('X','Y'),preparation_hashes=None,expected_scalar=None):
    """Use D.from_a_job (which calls from_b) and D.pending_price_records only."""
    I._validate(root,request);api=I.providers(str(root));hashes=preparation_hashes or {}
    if not input_source or not execution_source:raise ValueError('D input and execution SOURCE are required')
    if request['provider']!='A_PR':
        rows=I.price_requests(root,request,axes=axes)
        for row in rows:row.update(price_status='OUTSIDE_DOMAIN',reason='PUBLISHED_D_ADAPTER_IS_H4_PR_ONLY')
        return rows
    jobs=request['pending']['jobs']
    if not set(hashes)<=set(range(len(jobs))):raise ValueError('Foreign preparation-hash round')
    rows=[]
    for job in jobs:
        d=api.Price.from_a_job(request['configuration'],job,input_source=input_source,
            execution_source=execution_source,axes=axes,preparation_hash=hashes.get(job['m']),
            expected_scalar=expected_scalar)
        for row in api.Price.pending_price_records(d):
            row.update(m=job['m'],configuration_id=request['configuration']['id'],
                physical_context=I.price_context(request,job['m']),d_request=deepcopy(d),
                profile_extension=extension(d))
            rows.append(row)
    return rows


def _requests(root,request,pending):
    api=I.providers(str(root));result={};seen=set()
    for row in pending:
        d=row.get('d_request')
        if d is None:raise ValueError('No supported D request; preserve OUTSIDE_DOMAIN separately')
        api.Price.check_request(d);m=d['m']
        if type(m) is not int or m not in range(request['configuration']['spec']['M']+1):raise ValueError('Foreign D round')
        pc=d['physical_context']
        expected=api.Price.from_a_job(request['configuration'],request['pending']['jobs'][m],
            input_source=pc['input_source'],execution_source=pc['execution_source'],axes=d['axes'],
            preparation_hash=pc['preparation_hash'],expected_scalar=pc.get('expected_scalar'))
        if not I.C.p.same(d,expected):raise ValueError('D request does not belong to this physical configuration')
        if (row.get('axis') not in d['axes'] or not I.C.p.same(row.get('identity'),d['identity'])
                or not I.C.p.same(row.get('law_binding'),d['law_binding'])
                or not I.C.p.same(row.get('physical_context'),I.price_context(request,m))):
            raise ValueError('Pending record axis/physical/law differs from D request')
        key=(m,row['axis'])
        if key in seen:raise ValueError('Duplicate pending axis')
        seen.add(key);result[d['request_id']]=d
    for d in result.values():
        if {(d['m'],a) for a in d['axes']}-seen:raise ValueError('Missing pending record for a requested axis')
    # A schedule may change q/R/law by round, but cannot change its restored
    # input or preparation definition half way through the same price input.
    anchors=[dict({k:d['physical_context'][k] for k in ('binding','split','input_source','execution_source','implementation','price_profile','preparation_hash')},
                  expected_scalar=d['physical_context'].get('expected_scalar')) for d in result.values()]
    if anchors and any(not I.C.p.same(x,anchors[0]) for x in anchors[1:]):
        raise ValueError('Mixed preparation/input/execution/compiler/scalar domain in one schedule')
    return result


def _paths(requests,paths,exact_scalar):
    """Metadata binding only. Keep values and law diagnostics, never average."""
    by_request={k:[] for k in requests};seen=set();resolved=None
    for path in paths:
        d=path.get('request') or {};key=d.get('request_id')
        if key not in requests or not I.C.p.same(d,requests[key]):raise ValueError('Foreign path request/SOURCE/law')
        if (path.get('quantity')!=PATH or path.get('mean_compiled_price') is not None
                or path.get('confidence_interval') is not None or path.get('qualified_expectation') is not False):
            raise ValueError('A path record is not mean or interval evidence')
        pc=d['physical_context'];src=path.get('source') or {}
        if not I.C.p.same(src.get('execution'),pc['execution_source']) or not I.C.p.same(src.get('input'),pc['input_source']):
            raise ValueError('Path input/execution SOURCE mismatch')
        if (not path.get('cohort') or type(path.get('index')) is not int or path['index']<0
                or type(path.get('conditional')) is not bool):raise ValueError('Path cohort/index/conditional role missing')
        role=(key,path['cohort'],path['index'],path['conditional'])
        if role in seen:raise ValueError('Duplicate path identity; do not double-count')
        seen.add(role)
        axes=[]
        for record in path.get('records',[]):
            axis=record.get('axis')
            if (axis not in d['axes'] or axis in axes
                    or record.get('compiled_quantity')!='FULL_WRAPPER_PATH_COMPILED_RZ_COUNT'
                    or record.get('structural_quantity')!='FULL_WRAPPER_PATH_STRUCTURAL_RZ_COUNT'):
                raise ValueError('Path axis/quantity mismatch')
            axes.append(axis)
        r=path.get('resolved_context') or {}
        fields=('preparation_hash','tail_hash','lambda_R','scalar','deterministic_fragments','randomized_fragments')
        if any(r.get(k) is None for k in fields):raise ValueError('Resolved path preparation metadata missing')
        if pc['preparation_hash'] is not None and r['preparation_hash']!=pc['preparation_hash']:
            raise ValueError('Resolved preparation hash differs')
        if pc.get('expected_scalar') is not None and not within_price_roundoff(r['scalar'], pc['expected_scalar']):
            raise ValueError(f'Resolved scalar differs from the requested total scalar; policy={PRICE_ROUNDOFF_POLICY}')
        prefix=pc['physical_candidate']['prefix'];rank=pc['binding']['rank']
        if (not within_price_roundoff(exact_scalar(r['lambda_R']), exact_scalar(pc['split']['lambda_R']))
                or r['deterministic_fragments']!=list(range(prefix)) or r['randomized_fragments']!=list(range(prefix,rank))):
            raise ValueError(f'Resolved lambda or fragment split differs from request; policy={PRICE_ROUNDOFF_POLICY}')
        expected={k:r[k] for k in fields}
        if resolved is None:
            resolved = expected
        elif (any(not I.C.p.same(resolved[k], expected[k])
                  for k in ('preparation_hash', 'tail_hash', 'deterministic_fragments', 'randomized_fragments'))
              or not within_price_roundoff(resolved['scalar'], expected['scalar'])
              or not within_price_roundoff(exact_scalar(resolved['lambda_R']), exact_scalar(expected['lambda_R']))):
            raise ValueError(f'Mixed resolved preparation/tail within schedule; policy={PRICE_ROUNDOFF_POLICY}')
        by_request[key].append(path)
    return by_request


def bind_results(root,request,pending,*,paths=(),prices=(),bindings=(),interval_contract=None):
    """Map external mean evidence, or return D's unavailable responses.

    bindings are the existing B sidecars plus d_request_id and d_context_key.
    Path/structural/finite-cohort data never become qualified expectations here.
    B retains final expectation/model/law/interval qualification checks.
    """
    I._validate(root,request);api=I.providers(str(root))
    requests=_requests(root,request,pending);grouped=_paths(requests,paths,api.B.a.exact_scalar)
    selected={};unmapped=[];out=[];out_bindings=[];cohorts={}
    for price in prices:
        m=price.get('identity',{}).get('m');axis=price.get('axis');key=(m,axis)
        if key in selected:raise ValueError('Select one mean cohort/SOURCE per axis; do not pool')
        selected[key]=price
    expected_cells={(d['m'],a) for d in requests.values() for a in d['axes']}
    if not set(selected)<=expected_cells:raise ValueError('External price has an unrequested round/axis')
    if any((b.get('identity',{}).get('m'),b.get('axis')) not in expected_cells for b in bindings):
        raise ValueError('External binding has an unrequested round/axis')
    for d in requests.values():
        pc=d['physical_context'];ext=extension(d)
        source_refs=[dict(source=p['source'],cohort=p['cohort'],index=p['index'],conditional=p['conditional'],
            axes=[r['axis'] for r in p.get('records',[])]) for p in grouped[d['request_id']]]
        unavailable=api.Price.pending_price_records(d,path_source=source_refs or None)
        for missing in unavailable:
            m=d['m'];axis=missing['axis'];candidate=selected.get((m,axis));chosen=missing;side=None
            matches=[b for b in bindings if b.get('axis')==axis and b.get('identity',{}).get('m')==m]
            if len(matches)>1:raise ValueError('Ambiguous external mean binding')
            if candidate is not None:
                if candidate.get('quantity')!=MEAN:raise ValueError('Path or structural quantity cannot supply a mean')
                if (any(p['conditional'] and p['cohort']==candidate.get('cohort') for p in grouped[d['request_id']])
                        and candidate.get('forced_cohort') is not True):
                    raise ValueError('Conditional path cohort cannot be relabelled as normal mean evidence')
                if (not I.C.p.same(candidate.get('identity'),d['identity'])
                        or not I.C.p.same(candidate.get('law_binding'),d['law_binding'])):raise ValueError('Mean identity/law mismatch')
                measurement=api.B.p.measurement(dict(identity=d['identity'],structure=d['identity']['structure']),axis)
                if any(not I.C.p.same(candidate.get(k),measurement[k]) for k in ('measurement_axis','observable','outcome_convention','units')):
                    raise ValueError('Mean axis/wrapper/unit mismatch')
                side=matches[0] if matches else None
                required=('source','price_source','profile_extension','physical_context','d_request_id','d_context_key')
                if not candidate.get('source') or side is None or any(side.get(k) is None for k in required):
                    unmapped.append(dict(m=m,axis=axis,reason='MEAN_SOURCE_OR_D_BINDING_MISSING'));side=None
                else:
                    if (not I.C.p.same(side['price_source'],candidate['source']) or side.get('cohort')!=candidate.get('cohort')
                            or not I.C.p.same(side.get('identity'),d['identity']) or not I.C.p.same(side.get('law_binding'),d['law_binding'])
                            or side['d_request_id']!=d['request_id'] or side['d_context_key']!=d['context_key']
                            or not I.C.p.same(side['physical_context'],I.price_context(request,m))
                            or not I.C.p.same(side['profile_extension'],ext)
                            or not I.C.p.same(candidate.get('price_profile'),pc['price_profile'])):
                        raise ValueError('Mean SOURCE/physical/compiler/lowering/cohort binding differs')
                    chosen=deepcopy(candidate);side=deepcopy(side)
            if side is None:
                side=dict(identity=deepcopy(d['identity']),law_binding=deepcopy(d['law_binding']),axis=axis,
                    cohort=chosen['cohort'],price_source=deepcopy(chosen['source']),
                    source=dict(module=MODULE,D=I.D_ADAPTER_SOURCE),profile_extension=deepcopy(ext),
                    physical_context=I.price_context(request,m),d_request_id=d['request_id'],d_context_key=d['context_key'],mean_interval=None)
            chosen.update(m=m,physical_context=I.price_context(request,m))
            out.append(chosen);out_bindings.append(side)
            cohorts[d['identity']['candidate']['id'],axis]=chosen['cohort']
    return dict(prices=out,cohorts=cohorts,price_extension=extension(next(iter(requests.values()))) if requests else None,
        price_bindings=out_bindings,interval_contract=deepcopy(interval_contract),paths=deepcopy(list(paths)),
        supplied_prices=deepcopy(list(prices)),supplied_bindings=deepcopy(list(bindings)),unmapped=unmapped,
        status='EXTERNAL_MEAN_EVIDENCE_OR_PENDING_NOT_QUALIFIED_BY_MAPPING',
        numerical_mean_or_interval_computation=False,source=dict(module=MODULE,D=I.D_ADAPTER_SOURCE))
