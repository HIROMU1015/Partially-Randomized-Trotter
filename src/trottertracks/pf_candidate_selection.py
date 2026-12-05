"""PF preparation decisions before the existing shot/Q3 search.

Only metadata ranks incomplete candidates. Saved T1/T2 evidence orders requests;
no shift, structural gate count or local diagnostic is a Q3 veto/price bound.
The selected canonical configuration goes to D's existing completion protocol.
"""
from copy import deepcopy
from fractions import Fraction
import json
import hashlib
import logging
import os
from pathlib import Path
import shutil
import subprocess

from . import pf_optimizer_connection as PF
from . import pf_provider_recovery as provider_recovery

RULE='UNSEEN_PREFIX_SAVED_EVIDENCE_V1'
PIECES={'2nd':1,'4th':3,'4th(m5_best)':11}
PRICE_RECHECK_STATES = frozenset(('PRICE_EVIDENCE_REQUIRED', 'PRIOR_OWNER_HOLD',
                                'PRICE_RECHECK_AVAILABLE', 'PRICE_ACTION_UNAVAILABLE',
                                'PRICE_OWNER_WAITING', 'PRICE_NOT_EVALUATED'))
PF_NATIVE_INPUT = provider_recovery.NATIVE_INPUT


def missing_price_actions(candidate, actions):
    """Explicitly record axes absent from both partial evidence and owner decisions."""
    accounted = {(row['m'], row['axis']) for row in actions}
    return [*actions, *(dict(m=row['m'], axis=row['axis'], action='CHECK_MISSING_AXIS_OWNER',
                            reason='Missing price: run the original owner and saved-price preflight',
                            new_calculation=False)
                        for row in candidate.get('price_needs', ())
                        if (row['m'], row['axis']) not in accounted)]


def preparation_progress(candidate, record, *, price_requested=False):
    """Readiness for Q3 and completeness of pricing are different facts."""
    ready = bool(candidate.get('ready') and not candidate.get('execution_needs'))
    if candidate.get('prices') is not None:
        price = 'AVAILABLE'
    elif record.get('status') in PRICE_RECHECK_STATES:
        price = record['status']
    else:
        price = 'REQUIRED_FOR_RANKING' if price_requested else 'DEFERRED_UNTIL_MSE'
    return dict(q3='READY' if ready else 'INPUTS_REQUIRED', price=price,
                price_requested=bool(price_requested))


def metadata_tool_revision(settings, tool):
    """Only the metadata tool and selected interpreter/provider can reopen it."""
    path=Path(__file__).resolve().parents[2]/'scripts'/tool
    data={'tool': hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None}
    for key in ('interpreter','entry'):
        item=Path(settings[key]) if settings.get(key) else None
        try:
            stat=item.stat() if item else None
            data[key]=(str(item),stat.st_size,stat.st_mtime_ns) if stat else str(item)
        except OSError:
            data[key]=str(item)
    return hashlib.sha256(json.dumps(data,sort_keys=True).encode()).hexdigest()


def metadata_tool_failure(error, folder, settings):
    if not isinstance(error,subprocess.CalledProcessError):
        return None
    command=error.cmd if isinstance(error.cmd,(list,tuple)) else []
    tool=next((Path(str(arg)).name for arg in command if Path(str(arg)).name in
               ('check_pf_preparation_owner.py','run_pf_preparation_stage.py')),None)
    if tool is None or (tool=='run_pf_preparation_stage.py' and '--plan-signal-index' not in command):
        return None
    protected=any(next(folder.rglob(pattern),None) is not None for pattern in
                  ('*.DISTRIBUTED.json','*.STARTED.json','*.RETURN.json','STOP.json'))
    return dict(tool=tool,returncode=error.returncode,pre_dispatch=not protected,
        revision=metadata_tool_revision(settings,tool),workspace=str(folder),
        retry_policy='RECHECK_AFTER_METADATA_CHANGE' if not protected else 'RECONCILE_ORIGINAL_ATTEMPT')


def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    text=json.dumps(value,ensure_ascii=False,indent=2,default=str)+'\n'
    if path.exists():
        if path.read_text()!=text:raise ValueError('Preserve prior PF selection: '+str(path))
    else:path.write_text(text)


def shared_selection_snapshot(run, selection):
    """Publish one immutable ranking list for a wave, never one per candidate."""
    body={'candidates':selection['candidates']}
    # Preserve the exact ranking, including the candidate evidence records.
    encoded=json.dumps(body,ensure_ascii=False,separators=(',',':'),default=str)
    sha=hashlib.sha256(encoded.encode()).hexdigest()
    path=Path(run)/'pf_auto/selection-inventory'/f'{sha}.json'
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():
        if path.read_text()!=encoded+'\n':raise ValueError('PF selection inventory differs')
    else:
        # The wave coordinator is the single writer; publish atomically.
        import os,tempfile
        with tempfile.NamedTemporaryFile('w',dir=path.parent,delete=False) as stream:
            temporary=Path(stream.name)
            try:
                stream.write(encoded+'\n');stream.flush();os.fsync(stream.fileno());stream.close()
                try:os.link(temporary,path)
                except FileExistsError:
                    if path.read_text()!=encoded+'\n':raise ValueError('PF selection inventory differs')
            finally:temporary.unlink(missing_ok=True)
        descriptor=os.open(path.parent,os.O_RDONLY)
        try:os.fsync(descriptor)
        finally:os.close(descriptor)
    return path,sha


def selection_for_candidate(selection, chosen, shared, candidate_directory):
    if shared is None:
        return dict(selection,selected=chosen)
    import os
    path,sha=shared
    folder=Path(candidate_directory)/'pf_auto'
    return dict({key:value for key,value in selection.items() if key!='candidates'},
                selected=chosen,candidate_inventory=dict(path=os.path.relpath(path,folder),sha256=sha))


def read_full_selection(path):
    """Explicit full-ranking reader; normal Resume only needs selected identity."""
    path=Path(path);selection=json.loads(path.read_text())
    if reference:=selection.get('candidate_inventory'):
        raw=(path.parent/reference['path']).read_bytes()
        if not raw.endswith(b'\n') or hashlib.sha256(raw[:-1]).hexdigest()!=reference['sha256']:
            raise ValueError('Saved PF selection inventory differs')
        selection['candidates']=json.loads(raw)['candidates']
    return selection


def evaluated_prefixes(context):
    return sorted({p['L_D'] for p in context['catalog']['candidates']
        if p['method']=='TRUNCATED_PF' and p.get('q3_status') in ('MODEL_BOUND_MEETS_ADOPTED_THRESHOLD','MODEL_BOUND_EXCEEDS_ADOPTED_THRESHOLD','INCONCLUSIVE') and type(p.get('L_D'))is int})


def inspect(context,methods,*,include_full=False):
    evaluated=evaluated_prefixes(context);rows=[]
    for c in context['candidates']:
        if c['method'] not in methods:continue
        if c['method']!='TRUNCATED_PF' and not (include_full and c['method']=='FULL_PF'
                                               and c.get('configuration_body')):continue
        k=c['key'];e=c.get('priority_evidence')or{};t1=e.get('T1')or{}
        p=k.get('p');width=Fraction(k['delta_over_h']);shift=t1.get('delta_E_trunc_B0I_ha')
        score=(0 if p not in evaluated else 1,-len(e.get('T2')or[]),abs(float(shift))if shift is not None else float('inf'),PIECES.get(k['formula'],999),-width,c['configuration_id'])
        rows.append(dict(configuration_id=c['configuration_id'],method=c['method'],key=deepcopy(k),ready=c['ready'],needs=deepcopy(c['needs']),
            prefix_has_saved_Q3=p in evaluated,priority=dict(unseen_prefix_first=score[0],saved_T2_step_descriptors=len(e.get('T2')or[]),saved_abs_T1_shift=None if shift is None else abs(float(shift)),signed_piece_count=score[3],coarser_requested_width_tiebreak=str(width)),
            evidence=deepcopy(e),_score=score))
    rows.sort(key=lambda r:r['_score'])
    for r in rows:r.pop('_score')
    return rows,evaluated


def select(context,methods,excluded=(),*,include_full=False,price_rechecks=(),route_rechecks=()):
    rows,evaluated=inspect(context,methods,include_full=include_full)
    rounds={c['configuration_id']:len(c.get('caps', [None]*13)) for c in context['candidates']}
    for row in rows:
        if row['configuration_id'] in price_rechecks:
            row['ready'] = False
            row['needs'] = [f"PRICE_{2*rounds[row['configuration_id']]}AXIS"]
        if row['configuration_id'] in route_rechecks:
            row['ready'] = False
            row['needs'].append('Q3_ROUTE_CONFIGURATION_OR_TEMPLATE')
    eligible=[r for r in rows if not r['ready'] and r['needs'] and r['configuration_id'] not in excluded]
    chosen=deepcopy(eligible[0])if eligible else None
    incumbents=[p for p in context['catalog']['candidates']if p['method']=='TRUNCATED_PF'and p['status']=='FEASIBLE'and p.get('conditional_cost')is not None]
    from .saved_rpe_cost_catalog import frac
    incumbent=min(incumbents,key=lambda p:frac(p['conditional_cost']))if incumbents else None
    return dict(schema='PF_AUTOMATIC_PREPARATION_SELECTION_V1',rule=RULE,selection_source='OPTIMIZER_INCOMPLETE_CANDIDATE_QUEUE',
        priority_scope='REQUEST_ORDER_ONLY_NOT_Q3_REJECTION_OR_PRICE_BOUND',candidate_count=len(rows),candidates=rows,
        evaluated_prefixes=evaluated,unevaluated_prefixes=sorted({r['key']['p']for r in rows}-set(evaluated)),
        p10_alias='FULL_PF_CANONICAL_ID; NEVER_A_SECOND_B0I_EVALUATION',
        saved_incumbent=None if incumbent is None else {k:deepcopy(incumbent.get(k))for k in ('configuration_id','L_D','formula','conditional_cost','q3_status','N_X','N_Y')},
        selected=chosen,reason=None if chosen is None else 'UNSEEN_PREFIX_THEN_SAVED_STEP_REUSE_THEN_T1_SOFT_PRIORITY_THEN_SIGNED_PIECES_AND_WIDTH; ALL_OTHER_CANDIDATES_REMAIN_ELIGIBLE')


def missing_pf_routes(root, context, routes, records):
    """Expose saved-signal candidates that cannot reach the ordinary Q3 route."""
    from subprocess import CalledProcessError
    from .rpe_method_optimizer import Reader, route_supports_configuration

    missing = set()
    reader = context.get('reader') or Reader(Path(root))
    for candidate in context['candidates']:
        cid = candidate['configuration_id']
        method = candidate['method']
        if (method not in PF.METHODS or cid in records or not cid or not candidate['ready']
                or not candidate.get('signal_source')
                or (candidate.get('configuration_body') or {}).get('id') != cid):
            continue
        rules = [rule for rule in routes.get(method, ()) if rule.get('kind') == 'pf_b_pf6']
        if not rules:
            continue
        for rule in rules:
            try:
                if route_supports_configuration(rule, cid, reader):
                    break
            except (KeyError, ValueError, TypeError, OSError, CalledProcessError):
                continue
        else:
            missing.add(cid)
    return missing


def _artifact_mode(settings,routes,methods):
    if settings.get('mode')!='artificial':return False
    active=[r for m in methods for r in routes.get(m,[])]
    if not active or any(r.get('kind')!='artificial'for r in active):
        raise ValueError('Artificial PF preparation requires only artificial Q3 routes')
    return True


def hydrate_publication(root, reader, problem, candidates, registry, facts, stop_requested=None):
    """Yield a private metadata snapshot between reads when its consumer stops."""
    if stop_requested is None:
        return PF.hydrate(root, reader, problem, candidates, registry, facts)

    from itertools import islice
    from types import SimpleNamespace
    from .rpe_method_optimizer import _read_git_blobs

    class PublicationDeferred(Exception):
        pass

    def check_stop():
        if stop_requested():
            raise PublicationDeferred

    def preload(rows):
        locators = {}
        for entry in rows.values():
            parent = entry.get('horizon_parent') or {}
            for loc in (entry.get('configuration'), entry.get('signal_packet'), entry.get('prices'),
                        entry.get('q3_inputs'), parent.get('configuration'), parent.get('signal_packet')):
                if (isinstance(loc, dict) and isinstance(loc.get('commit'), str)
                        and isinstance(loc.get('path'), str)):
                    locators[loc['commit'], loc['path']] = None
        if len(locators) < 2:
            return {}
        try:
            resolved = {}
            for commit, path in locators:
                check_stop()
                resolved[commit, path] = (reader.commit(commit), path)
            raw = _read_git_blobs(reader.root, resolved.values(), timeout=5)
        except (OSError, KeyError, TypeError, ValueError, subprocess.SubprocessError):
            return {}  # Ordinary hydration still supplies binding and input errors.
        return {key: raw[source] for key, source in resolved.items() if source in raw}

    blobs = {}

    def read(locator):
        check_stop()
        raw = blobs.get((locator.get('commit'), locator.get('path')))
        if raw is not None:
            value = json.loads(raw)
            for key in locator.get('selector', []):
                value = value[int(key)] if isinstance(value, list) else value[key]
            return value
        return reader.read(locator)

    if not registry['configurations'] or registry.get('artificial') is True:
        return None if stop_requested() else PF.hydrate(root, reader, problem, candidates, registry, facts)
    guarded = SimpleNamespace(read=read)
    entries = iter(registry['configurations'].items())
    expected = {}
    try:
        while batch := dict(islice(entries, 8)):
            check_stop()
            blobs = preload(batch)
            expected.update(PF.hydrate(root, guarded, problem, candidates,
                                       dict(registry, configurations=batch), facts))
    except PublicationDeferred:
        return None
    return None if stop_requested() else expected


def _refresh(root,problem,context,methods,registry,artificial,*,stop_requested=None):
    from . import rpe_method_optimizer as O
    if stop_requested is not None and stop_requested():
        return None
    if (not artificial and problem.get('search', {}).get('exploratory_cost') is True
            and 'facts' in context and 'expected' in context):
        from .rpe_preparation_round import snapshot_context

        # Only PF registry entries changed. Hydrate their existing scoped
        # candidates with the same guards used by O.prepare.
        reader = O.Reader(Path(root))
        received = PF.load_registry(root, reader, registry)
        old = context['pf_evidence_registry']['configurations']
        additions = {cid: entry for cid, entry in received['configurations'].items() if entry != old.get(cid)}
        if not additions:
            return context
        updated = snapshot_context(context)
        plan = dict(problem, methods={m: problem['methods'][m] for m in methods})
        expected = hydrate_publication(root, reader, plan, updated['candidates'],
                                       dict(received, configurations=additions), context['facts'], stop_requested)
        if expected is None:
            return None
        for cid, binding in expected.items():
            previous = updated['expected'].get(cid) or {}
            for key in ('total_configuration_id', 'binding_id'):
                if previous.get(key) is not None and binding.get(key) is not None and previous[key] != binding[key]:
                    raise ValueError('PF registry conflicts with saved Q3 binding: ' + key)
            updated['expected'][cid] = dict(previous, **{k: v for k, v in binding.items() if v is not None})
        if updated.get('saved') is not None and expected:
            prices = {c['configuration_id']: c['prices'] for c in updated['candidates']
                      if c['configuration_id'] in expected and c['prices'] is not None}
            restored = O.SavedBackend([p for p in context['catalog']['candidates']
                                       if p['configuration_id'] in expected], prices)
            updated['saved'].table.update(restored.table)
        updated['pf_evidence_registry']['configurations'].update(additions)
        return updated
    updated=dict(problem,pf_evidence_registry=registry,artificial_pf_evidence=artificial)
    after=O.prepare(root,updated,methods=methods,preparation_dir=context.get('preparation_dir'))
    return after


def prepare(root,problem,context,spec,run,routes,*,stage_executor=None,excluded=(),selection=None,
            audit_receipts=None):
    """One automatic finite selection, existing D request, same optimizer context.

    plan never starts science; complete is the existing explicitly authorized
    provider path. artificial is only a fixture route and cannot enter C.
    A saved request/response is reused on resume, including UNKNOWN/STOP.
    """
    root=Path(root);run=Path(run);methods=spec['methods']
    settings=deepcopy(spec.get('pf_completion')or problem.get('pf_completion')or{})
    if settings and problem.get('search', {}).get('exploratory_cost') is True:
        settings['exploratory_cost'] = True
    automatic_scope=problem.get('methods',{}).get('TRUNCATED_PF',{})
    if not settings and ('TRUNCATED_PF' not in methods or automatic_scope.get('p_values') is None):
        return context,routes,None
    settings.setdefault('mode','plan');mode=settings['mode']
    if mode not in ('plan','complete','artificial'):raise ValueError('Unknown PF preparation mode')
    artificial=_artifact_mode(settings,routes,methods)
    folder=run/'pf_auto';folder.mkdir(parents=True,exist_ok=True)
    selection_path=folder/'SELECTION.json'
    manual=bool(settings.get('selected'))
    if manual:
        selection=dict(schema='PF_AUTOMATIC_PREPARATION_SELECTION_V1',selection_source='CALLER_SUPPLIED_SELECTED_LEGACY',selected=settings['selected'])
        write(selection_path,selection);selected=deepcopy(settings['selected']);chosen_id=None
    else:
        if selection_path.exists():selection=json.loads(selection_path.read_text())
        else:
            selection=selection or select(context,methods,excluded,include_full='TRUNCATED_PF' not in methods)
            write(selection_path,selection)
        chosen=selection['selected']
        if chosen is None:return context,routes,dict(status='NO_INCOMPLETE_PF_CANDIDATE',selection=selection)
        matches=[c for c in context['candidates']if c['configuration_id']==chosen['configuration_id']]
        if len(matches)!=1 or matches[0]['key']!=chosen['key']:raise ValueError('Selected PF identity changed on resume')
        candidate=matches[0];chosen_id=candidate['configuration_id']
        if not candidate.get('configuration_body'):raise ValueError('Selected PF candidate lacks canonical metadata')
        selected=[dict(configuration_body=deepcopy(candidate['configuration_body']))]
    if settings.get('max_candidates',1)!=1:raise ValueError('This finite preparation hook selects one candidate per round')
    status_path=folder/'STATUS.json'
    if not settings.get('entry'):
        status=dict(status='PLANNED_D_ENTRY_REQUIRED',selection=selection,selected=selected,required_next='Configure the fixed D provider workspace/entry, then use its existing finite plan; no p/shot selection is required',new_scientific_calls=0)
        write(folder/'D_REQUEST.json',dict(selected=selected,mode='plan'));write(status_path,status)
        return context,routes,status
    completion={k:deepcopy(v)for k,v in settings.items()if k not in ('max_candidates','selected')}
    completion.update(selected=selected,mode='plan'if mode=='plan'else'complete')
    if stage_executor is not None:
        binding=next((r for m in ('FULL_PF','TRUNCATED_PF') for r in routes.get(m,[])
                      if r.get('kind')=='pf_b_pf6' and r.get('view') and r.get('view_commit')),None)
        if binding:
            completion['binding_view']={k:binding[k]for k in ('view','view_commit')}
    completion.setdefault('output_root',str(folder/'provider_output'))
    completion.setdefault('registry_file',str(folder/'REGISTRY.json'))
    helper_spec=dict(spec,methods=sorted({item['configuration_body']['spec']['split'].get('original_PF_method')=='B0I'and'TRUNCATED_PF'or'FULL_PF'for item in selected})if not manual else [m for m in methods if m in PF.METHODS],pf_completion=completion)
    from .pr_candidate_completion import Held, PreparationWait
    try:
        options = {'stage_executor':stage_executor} if stage_executor is not None else {}
        if audit_receipts is not None:
            options['audit_receipts'] = audit_receipts
        response=PF.complete_selected(root,helper_spec,folder,**options)
    except Held as error:
        # The fixed selector and stage markers retain the owner and request.
        # A candidate lacking an eligible host/receipt must not cancel PR or
        # already READY PF work using the same distributed executor.
        status = dict(status='PREPARATION_WAITING' if isinstance(error, PreparationWait)
                      else 'PREPARATION_INCOMPLETE',selection=selection,reason=str(error))
        # The metadata preflight wraps CalledProcessError in Held. Retain
        # its typed pre-dispatch evidence, so a changed runtime can recover it.
        failure = metadata_tool_failure(error.__cause__, folder, settings)
        if failure is not None:
            status['metadata_tool_failure'] = failure
        return context,routes,status
    except PF.CompletionRequestMismatch as error:
        return context,routes,dict(status='PREPARATION_INCOMPLETE',selection=selection,
                                   reason='PF_COMPLETION_REQUEST_MISMATCH',request_path=str(error.path),
                                   differing_fields=error.fields)
    # Keep D's original metadata plan reachable from the caller's fixed results,
    # without changing the producer plan or inventing missing scientific values.
    copied=[]
    for item in response.get('response',{}).get('items',[]):
        source=Path(item.get('output',''))/'PLAN.json'
        if source.is_file():
            target=folder/'D_PLAN.json'
            if target.exists()and target.read_bytes()!=source.read_bytes():raise ValueError('D plan changed on resume')
            if not target.exists():shutil.copyfile(source,target)
            copied.append(str(target))
    if mode=='plan':
        status=dict(status='D_PLAN_ONLY_NO_SCIENCE',selection=selection,response=response,copied_plans=copied,new_scientific_calls=0)
    else:
        registered = response['registry_file']
        if settings.get('exploratory_cost') and chosen_id is not None:
            previous = context['pf_evidence_registry']['configurations'].get(chosen_id)
            if previous and previous.get('signal_packet') and previous.get('q3_inputs'):
                registered = json.loads(Path(registered).read_bytes())
                entry = registered['configurations'].get(chosen_id)
                if entry:
                    fields = ('method', 'p', 'formula', 'delta_over_h', 'total_configuration_id')
                    if any(entry.get(k) != previous.get(k) for k in fields):
                        raise ValueError('PF shortlist price update changed its configuration')
                    # Keep the exact canonical signal and route already used by Q3.
                    registered['configurations'][chosen_id] = (
                        dict(previous, prices=entry['prices'], price_scope=entry['price_scope'])
                        if entry.get('prices') else previous)
        context=_refresh(root,problem,context,methods,registered,artificial)
        registry=context['pf_evidence_registry'];routes=PF.registry_routes(routes,registry)
        if chosen_id is not None:
            returned=next(c for c in context['candidates']if c['configuration_id']==chosen_id)
            if returned['key']!=selection['selected']['key']:raise ValueError('Preparation returned another p/formula/width')
            ready=returned['ready'];needs=returned['needs']
        else:ready=True;needs=[]
        status=dict(status='READY_RETURNED_TO_SAME_OPTIMIZER'if ready else'PREPARATION_INCOMPLETE',selection=selection,response=response,artificial_only=artificial,remaining_needs=needs)
    price_checks = [row for row in response['response'].get('items', [])
                    if row.get('status') in ('PRICE_EVIDENCE_REQUIRED', 'PRIOR_OWNER_HOLD')
                    or row.get('deferred_price_rounds') or row.get('original_owner_directories')]
    if price_checks and mode != 'plan':
        item = price_checks[0]
        owner_input = folder/'pf_completion/ORIGINAL_OWNER_REQUEST.json'
        owner = json.loads(owner_input.read_text()) if owner_input.exists() else {}
        directories = (set(owner.get('prior_owner_directories', ())) |
                       set(item.get('original_owner_directories', ())))
        status['price_reconciliation'] = dict(item, original_owner_directories=sorted(directories))
        if item['status'] in ('PRICE_EVIDENCE_REQUIRED', 'PRIOR_OWNER_HOLD'):
            status.update(status=item['status'], reason=item['reason'])
    write(status_path,status)
    return context,routes,status


def repair_metadata_waves(records, repairs):
    """Re-select only a wave whose original owner check failed before a stage."""
    from .rpe_search_continuation import _has_local_owner
    repaired={}
    records=deepcopy(records)
    for repair in repairs:
        path=Path(repair['state_file']).resolve()
        if hashlib.sha256(path.read_bytes()).hexdigest()!=repair['sha256']:
            raise ValueError('PF metadata repair wave changed')
        original=json.loads(path.read_text());parent=path.parent.parent
        launch=json.loads((parent/'LAUNCH.json').read_text())
        ended=json.loads((parent/'EXIT.json').read_text())
        failure=json.loads((parent/'KAPPA_STATE.json').read_text()).get('stop')or{}
        if (launch.get('invocation_id')!=ended.get('invocation_id') or ended.get('returncode')!=1
                or failure.get('reason')!='RUNTIME_EXCEPTION' or failure.get('error_type')!='CalledProcessError'
                or 'check_pf_preparation_owner.py' not in failure.get('message','')
                or 'returned non-zero exit status 1' not in failure.get('message','')
                or _has_local_owner(launch.get('pid'),parent)):
            raise ValueError('PF metadata repair requires an ended owner-check failure')
        for cid in repair['configuration_ids']:
            row=original[cid];directory=path.parent/'candidates'/cid
            expected={'pf_auto/SELECTION.json','pf_auto/pf_completion/REQUEST.json',
                      'pf_auto/pf_completion/ORIGINAL_OWNER_REQUEST.json'}
            files={p.relative_to(directory).as_posix() for p in directory.rglob('*') if p.is_file()}
            if (row.get('status')!='PREPARATION_SCHEDULED' or row.get('configurations')
                    or records.get(cid)!=row or files!=expected or cid not in failure['message']):
                raise ValueError('PF metadata repair would retry a stage or change its selection: '+cid)
            selection=json.loads((directory/'pf_auto/SELECTION.json').read_text())['selected']
            request=json.loads((directory/'pf_auto/pf_completion/REQUEST.json').read_text())
            owner=json.loads((directory/'pf_auto/pf_completion/ORIGINAL_OWNER_REQUEST.json').read_text())
            if (selection['configuration_id']!=cid or selection['key']!=row['key']
                    or [v['configuration_body']['id'] for v in request['selected']]!=[cid]
                    or [v['configuration_body']['id'] for v in owner['selected']]!=[cid]):
                raise ValueError('PF metadata repair candidate identity differs: '+cid)
            repaired[cid]=dict(original_record=deepcopy(row),state_file=str(path),sha256=repair['sha256'],
                               reason='OWNER_CHECK_FAILED_BEFORE_ANY_SCIENTIFIC_STAGE')
            records.pop(cid)
    return records,repaired


def prepare_available(root, problem, context, spec, run, routes, stage_executor, *, stop_requested, announce,
                      wait_for_work=None, refill_requested=None):
    """Run the next bounded wave as soon as its predecessor is saved."""
    recheck_waiting = True
    previous = None
    provider = spec.get('pf_price_recheck_provider')
    checked_blobs = set()

    def publish_ready(context, routes):
        nonlocal previous
        if context is not previous:
            announce(context, routes)
            previous = context

    publish_ready(context, routes)
    refill = {} if refill_requested is None else {'refill_requested': refill_requested}
    executor=getattr(stage_executor,'executor',None)
    def receipt_revision():
        if executor is None or not hasattr(executor,'store'):
            return (),False
        with executor.store._connection() as db:
            rows=db.execute("""SELECT job_id,state,completion_sha256,adopted_epoch,request FROM jobs
                WHERE method LIKE 'PREPARATION:%' AND (state IN ('ASSIGNED','STARTING','RUNNING','COMPLETED_PENDING_TRANSFER')
                OR (state='ACCEPTED' AND adopted_epoch IS NULL))""").fetchall()
        selected=[tuple(row[:4]) for row in rows if str(json.loads(row[4]).get('preparation',{}).get('provider','')).startswith('PF_')]
        return tuple(sorted(row for row in selected if row[1]=='ACCEPTED')),any(row[1]!='ACCEPTED' for row in selected)
    consumed,_=receipt_revision()
    while True:
        context, routes, status = prepare_next(root, problem, context, spec, run, routes, stage_executor,
                                               stop_requested=stop_requested, recheck_waiting=recheck_waiting,
                                               announce=publish_ready, **refill)
        recheck_waiting = False
        publish_ready(context, routes)
        if stop_requested():
            return context, routes, status
        if provider:
            reported = provider_recovery.pending_blob_reports(status.get('records', {}), provider['source'])
            if reported - checked_blobs:
                # A failed publication can expose another exact fixed blob.
                # Recheck the group once even if this was the last wave.
                checked_blobs.update(reported)
                recheck_waiting = True
        if status['status'] != 'PREPARATION_WAVE_PROCESSED':
            if recheck_waiting:
                continue
            # A new PF receipt can immediately enable its audit or registration
            # while the same executor and independent selectors remain alive.
            current,active=receipt_revision()
            while current==consumed and active and not stop_requested():
                with executor.state.cv:
                    executor.state.cv.wait(.5)
                current,active=receipt_revision()
            if current!=consumed and not stop_requested():
                consumed=current;recheck_waiting=True
                continue
            return context, routes, status
        if wait_for_work is not None and not wait_for_work():
            return context, routes, dict(status='PREPARATION_WAVE_YIELDED', records=status['records'])


def restore_price_checks(waves, records):
    """Recover legacy summary rows from provider checks, before normal duplicate checks."""
    from .pf_saved_prices import candidate_roots

    roots = [base for wave in waves for base in reversed(candidate_roots(wave))]
    for cid, row in records.items():
        if (row.get('status') != 'PREPARATION_INCOMPLETE' or row.get('configurations')
                or row.get('reason') != 'PF_EVIDENCE_INCOMPLETE'):
            continue
        # Prefer the current run's detailed receipt, then its older inputs.
        for base in roots:
            folder = base/cid/'pf_auto'
            leaf = folder/'pf_completion'
            if (leaf/'PROVIDER_SOURCE.json').exists() or (leaf/'provider_workspace').exists():
                continue
            if not (leaf/'RESPONSE.json').is_file():
                continue
            try:
                selected = json.loads((folder/'SELECTION.json').read_bytes())['selected']
                check = json.loads((leaf/'ORIGINAL_OWNER_CHECK.json').read_bytes())
                items = json.loads((leaf/'RESPONSE.json').read_bytes())['items']
                owner = json.loads((leaf/'ORIGINAL_OWNER_REQUEST.json').read_bytes())
                if (selected['configuration_id'] != cid or selected['key'] != row['key']
                        or [i['configuration_body']['id'] for i in owner['selected']] != [cid]
                        or check['rows'] != items or len(items) != 1 or items[0]['configuration_id'] != cid
                        or items[0]['status'] not in ('PRIOR_OWNER_HOLD', 'PRICE_EVIDENCE_REQUIRED')):
                    continue
            except (OSError, KeyError, TypeError, ValueError):
                continue
            item = items[0]
            directories = set(owner.get('prior_owner_directories', ())) | set(item.get('original_owner_directories', ()))
            directories.add(str(Path(owner['output_root'])/cid))
            row.update(status=item['status'], reason=item['reason'], method=selected['method'],
                       price_reconciliation=dict(item, original_owner_directories=sorted(directories)),
                       price_prior_owner_directories=sorted(directories), prior_price_check=str(leaf/'ORIGINAL_OWNER_CHECK.json'))
            break


def fixed_pf_input_digest(provider):
    """Confirm the restored PF input equals the pinned producer's Git blob."""
    root = Path(provider['root'])
    path = root/PF_NATIVE_INPUT
    try:
        actual = path.read_bytes()
        env = dict(os.environ, GIT_NO_LAZY_FETCH='1')
        prefix = ['git', '-C', str(root)]
        head = subprocess.check_output([*prefix, 'rev-parse', 'HEAD'], env=env, timeout=5,
                                       stderr=subprocess.PIPE).decode().strip()
        if head != provider['source']:
            return None
        expected = subprocess.check_output([*prefix, 'cat-file', 'blob', head+':'+PF_NATIVE_INPUT],
                                           env=env, timeout=5, stderr=subprocess.PIPE)
    except (OSError, subprocess.SubprocessError):
        return None
    return hashlib.sha256(expected).hexdigest() if actual == expected else None


def reconsider_prices(root, run, spec, settings, records, *, shortlist=(), partial_axes=None,
                      verified_provider_inputs=None, live_receipts=None):
    from concurrent.futures import ThreadPoolExecutor
    from .pf_saved_prices import (catalog_receipt_locators, completed_partial, prior_waves, receipt_locators,
                                  receipt_objects, reconciliation_locators, reconciliation_snapshot)

    partial_axes = partial_axes or {}
    waves = [run/'pf_auto', *prior_waves(run, spec)]
    restore_price_checks(waves, records)
    pending = [(cid, row) for cid, row in records.items()
               if (not row.get('configurations') and (row['status'] in PRICE_RECHECK_STATES
                   or str(row.get('reason') or '').startswith('PF_SAVED_SIGNAL_REUSE_HOLD:')))
               or (cid in shortlist and row['status'] in PRICE_RECHECK_STATES |
                   {'READY_RETURNED_TO_SAME_OPTIMIZER'})]
    recheck_provider = spec.get('pf_price_recheck_provider')
    restored_inputs = {}
    restored_publications = {}
    if recheck_provider and recheck_provider.get('root'):
        base = provider_recovery.base_provider(recheck_provider, settings.get('entry'))
        for fixed in (recheck_provider, base):
            if fixed is None:
                continue
            path = str(Path(fixed['root'])/PF_NATIVE_INPUT)
            missing_reason = f'FileNotFoundError: [Errno 2] No such file or directory: {path!r}'
            missing = {cid for cid, row in pending
                       if row['status'] == 'PRICE_ACTION_UNAVAILABLE' and row.get('reason') == missing_reason
                       and row.get('price_recheck_provider_source', fixed['source']) == fixed['source']}
            if missing and (digest := fixed_pf_input_digest(fixed)):
                # Keep the existing recheck revision and distinguish an
                # original-provider repair even when both share the same blob.
                revision = digest if fixed is recheck_provider else fixed['source'] + ':' + digest
                restored_inputs.update(dict.fromkeys(missing, revision))
        if verified_provider_inputs and provider_recovery.NATIVE_INPUT in verified_provider_inputs:
            for cid, row in records.items():
                if (row.get('status') != 'PREPARATION_INCOMPLETE' or row.get('configurations')
                        or row.get('price_recheck_provider_source') != recheck_provider['source']
                        or not row.get('price_recheck_directory')
                        or not provider_recovery.failed_preflight_publication(row.get('reason'))):
                    continue
                missing = provider_recovery.reported_missing_blobs(row['reason'])
                if missing:
                    if not missing <= verified_provider_inputs.items():
                        continue
                else:
                    # Old stderr dropped the path and object ID. Require the
                    # recovered metadata inputs observed for this failure.
                    if not set(provider_recovery.PUBLICATION_INPUTS) <= verified_provider_inputs.keys():
                        continue
                    missing = {(name, verified_provider_inputs[name]) for name in provider_recovery.PUBLICATION_INPUTS}
                # The original failure may be reported with or without its
                # Git diagnostic on the next pass. Treat a subset as the
                # same repaired condition.
                previous = {tuple(pair) for pair in row.get('price_publication_inputs', ())}
                if missing <= previous:
                    continue
                leaf = run/row['price_recheck_directory']/'candidates'/cid/'pf_auto/pf_completion'
                if provider_recovery.owns_unpublished_preflight(leaf, cid, recheck_provider):
                    restored_publications[cid] = sorted(previous | missing)
                    pending.append((cid, row))
    if not pending:
        return
    # Trace finalized legacy duplicate findings without cloning a provider
    # just to inspect the catalog. A new price locator still wakes the
    # normal provider and C's original admission gate.
    for _, row in pending:
        item = row.get('price_reconciliation', {})
        unresolved = [axis for axes in item.get('deferred_price_rounds', {}).values() for axis in axes
                      if axis.get('findings') and 'checked_legacy_evidence' not in axis]
        if unresolved:
            origins = catalog_receipt_locators(root, unresolved)
            for axis in unresolved:
                found, missing = origins[axis['physical_id'], axis['axis']]
                axis.setdefault('checked_legacy_evidence', [])
                if found or missing:
                    axis.update(checked_receipts=found, unavailable_receipts=missing)
    audits = receipt_locators(waves, index=True, live_receipts=live_receipts)
    locators = {cid: reconciliation_locators(waves, settings, row, audits=audits) for cid, row in pending}
    objects = receipt_objects(root, (loc['commit']+':'+loc['path']
                                    for receipts in locators.values() for loc in receipts))

    def inspect(item):
        cid, row = item
        scoped = (settings.get('exploratory_cost') is True or
                  spec.get('search_overrides', {}).get('exploratory_cost') is True)
        version = 'RECEIPT_RECOVERY_V2' if scoped else 'RECEIPT_RECOVERY_V1'
        if scoped and (row.get('price_reconciliation', {}).get('original_signal_holds')
                       or str(row.get('reason') or '').startswith('PF_SAVED_SIGNAL_REUSE_HOLD:')):
            version = 'RECEIPT_RECOVERY_SIGNAL_V1'
        if scoped and cid in shortlist and (recheck_provider or settings.get('selected_axis_compile')):
            # The new planner can price a candidate even when the strict
            # calibration+holdout design was impossible.  Wake once for a
            # changed decision rule, not on every idle cycle.
            version += ':EXPLORATORY_DIRECT_V1'
            if cid in partial_axes:
                version += ':PARTIAL_AXES_V2:' + json.dumps(partial_axes[cid], sort_keys=True)
        # Keep the verified input revision after the reason changes so the
        # repair opens only one additional generation.
        if dependency := restored_inputs.get(cid, row.get('price_recheck_provider_input')):
            version += ':FIXED_PF_INPUT:' + dependency
        if publication := restored_publications.get(cid, row.get('price_publication_inputs')):
            revision = hashlib.sha256(json.dumps(publication).encode()).hexdigest()
            version += ':FIXED_PF_PUBLICATION:' + revision
        fingerprint = version + ':' + reconciliation_snapshot(root, row, locators[cid], objects=objects, scoped=scoped)
        if recheck_provider:
            fingerprint = recheck_provider['source'] + ':' + fingerprint
        elif settings.get('selected_axis_compile') is True:
            fingerprint = 'SELECTED_AXIS_V1:'+fingerprint
        return cid, row, fingerprint

    with ThreadPoolExecutor(max_workers=settings.get('max_candidates', 1)) as pool:
        decisions = list(pool.map(inspect, pending))
    for cid, row, snapshot in decisions:
        if row.get('price_recheck_snapshot') == snapshot:
            continue
        if cid in restored_inputs:
            row['price_recheck_provider_input'] = restored_inputs[cid]
        if cid in restored_publications:
            row['previous_preparation_hold'] = row['reason']
            row['price_publication_inputs'] = restored_publications[cid]
        previous = run/row.get('price_recheck_directory', (
            'pf_auto/price-recovery' if row.get('price_receipt_recheck') else 'pf_auto'))
        leaf = previous/'candidates'/cid/'pf_auto/pf_completion'
        prior_outputs = row.get('price_prior_owner_directories', [])
        if recheck_provider:
            # The new provider's default owner paths differ from those of
            # the original D checkout. Retain both duplicate checks.
            original = (Path(root) / settings['entry']).resolve().parents[1]
            prior_outputs = sorted(set(prior_outputs) | {
                str(original / '.pf_evidence_private' / cid),
                str(original / 'docs/research/d_pf_on_demand_evidence_20261116/selected' / cid)})
            row['price_recheck_provider_source'] = recheck_provider['source']
        consumed = completed_partial(row, leaf, cid)
        if consumed is None and (leaf/'provider_workspace').exists():
            provider = leaf/'provider_workspace/docs/research/distributed_selected_pf'/cid
            prior_outputs = sorted(set(prior_outputs) | {str(provider)})
        generation = int(row.get('price_recheck_generation', 0)) + 1
        row.update(status='PRICE_RECHECK_AVAILABLE', price_recheck_snapshot=snapshot,
                   price_recheck_generation=generation,
                   price_recheck_directory=f'pf_auto/price-recovery/recheck-{generation}',
                   price_prior_owner_directories=prior_outputs,
                   previously_audited_price_axes=(consumed if consumed is not None else
                                                  row.get('previously_audited_price_axes', [])))


def reconcile_received_preparation(run, records, stage_executor):
    """Continue the same PF leaf from a verified compile or received stage."""
    reconcile = getattr(stage_executor, 'received_after_reservation_stop', None)
    if reconcile is None:
        return
    for cid, row in records.items():
        reason = row.get('reason') or ''
        if (row['status'] not in ('PREPARATION_INCOMPLETE', 'PREPARATION_WAITING') or row.get('configurations')
                or reason.startswith('PREPARATION_RESULT_MISMATCH:')):
            continue
        base = run/row.get('price_recheck_directory', (
            'pf_auto/price-recovery' if row.get('price_receipt_recheck') else 'pf_auto'))
        leaf = base/'candidates'/cid/'pf_auto/pf_completion'
        folder = leaf/'provider_workspace/docs/research/distributed_selected_pf'/cid
        inspect = getattr(stage_executor, 'hold_evidence', None)
        recovery_reason = (row.get('previous_preparation_hold', reason)
                           if reason == 'PF_COMPLETION_REQUEST_MISMATCH' else reason)
        if inspect is not None and (evidence := inspect(folder, recovery_reason)) is not None:
            row['preparation_recovery'] = evidence
            recoveries = getattr(stage_executor, 'settings', {}).get('pf_stage_audit_recoveries', {})
            if (evidence['job_id'] in recoveries and
                    evidence.get('attempt_id') == recoveries[evidence['job_id']]['audit_attempt']):
                row.update(status='PREPARATION_WAITING', previous_preparation_hold=recovery_reason)
                continue
            if (reason.startswith('DISTRIBUTED_PREPARATION_OPERATIONAL_HOLD:')
                    and evidence['action'] == 'PRESERVE_FAILED_ATTEMPT'):
                stage = reason.split(':', 2)[1]
                row['previous_preparation_hold'] = reason
                row['reason'] = (f'STAGE_FAILED:{stage}:DISTRIBUTED_PREPARATION_FAILED:NO_AUTOMATIC_RETRY:'
                                 + str({'job_id': evidence['job_id'], 'attempt_id': evidence['attempt_id']}))
                continue
        if reason.startswith('STAGE_FAILED:'):
            recover = getattr(stage_executor, 'recoverable_transport', None)
            if recover is not None and recover(folder, reason):
                row.update(status='PREPARATION_WAITING', previous_preparation_hold=reason)
            continue
        if (leaf/'RESPONSE.json').exists() or (folder/'STOP.json').exists():
            continue
        unreserved = getattr(stage_executor, 'resume_unreserved_stage', None)
        if reconcile(folder, reason) or (unreserved and unreserved(folder, reason)):
            row.update(status='PREPARATION_WAITING', previous_preparation_hold=reason)
            continue
        needs_audit = getattr(stage_executor, 'needs_original_compile_audit', None)
        for compile_stage, audit in (('PF_COMPILE', 'PF_AUDIT'), ('PF_HOLDOUT_COMPILE', 'PF_HOLDOUT_AUDIT')):
            marker = folder/(compile_stage+'.DISTRIBUTED.json')
            if (needs_audit is None or not marker.is_file()
                    or any((folder/(audit+suffix)).exists() for suffix in (
                        '.INPUT.json', '.DISTRIBUTED.json', '.STARTED.json', '.RETURN.json'))):
                continue
            try:
                job = json.loads(marker.read_bytes())['job_id']
            except (OSError, KeyError, ValueError):
                continue
            if needs_audit(folder, compile_stage, job, audit):
                row.update(status='PREPARATION_WAITING', previous_preparation_hold=reason,
                           preparation_recovery=dict(action='AUDIT_ORIGINAL_COMPILE', job_id=job, next_stage=audit))
                break


def recover_candidate_price_receipts(run, candidates, stage_executor, *, root=None, settings=None, pending_roots=None):
    """Recover successful PF leaves even after their signal entered Q3."""
    import subprocess
    from types import SimpleNamespace
    from .pf_distributed_preparation import resume_unreserved_original_audit
    from .pf_saved_prices import candidate_roots
    from .pr_candidate_completion import Held, PreparationWait
    importer = getattr(stage_executor, 'import_received_stage', None)
    if importer is None or not candidates:
        return
    resumed = set()
    for base in candidate_roots(run/'pf_auto'):
        for cid in candidates:
            folder = base/cid/'pf_auto/pf_completion/provider_workspace/docs/research/distributed_selected_pf'/cid
            if pending_roots and pending_roots.get(cid) == base:
                for pending in sorted((folder/'recovered_prices').glob('*/AUDIT_PENDING.json')):
                    if not pending.resolve().is_relative_to(run.resolve()):
                        continue
                    try:
                        resume_unreserved_original_audit(root, folder, pending, settings, stage_executor)
                    except PreparationWait as error:
                        if error.job_id:
                            resumed.add(cid)
                        stage_executor.executor.log(event='PF_ORIGINAL_AUDIT_WAIT', configuration=cid, reason=str(error))
                    except (Held, OSError, KeyError, TypeError, ValueError, SyntaxError, subprocess.SubprocessError) as error:
                        stage_executor.executor.log(event='PF_ORIGINAL_AUDIT_HOLD', configuration=cid, reason=str(error))
            markers = [folder/(name+'.DISTRIBUTED.json') for name in ('PF_COMPILE', 'PF_AUDIT')]
            markers.extend(sorted((folder/'recovered_prices').glob('*/PF_AUDIT.DISTRIBUTED.json')))
            for marker in markers:
                stage = marker.name.split('.')[0]
                if not marker.is_file() or marker.with_name(stage+'.RETURN.json').exists():
                    continue
                try:
                    imported = importer(SimpleNamespace(log=stage_executor.executor.log), marker, stage)
                    if (not imported and pending_roots and pending_roots.get(cid) == base
                            and marker.with_name('AUDIT_PENDING.json').is_file()):
                        job = json.loads(marker.read_text())['job_id']
                        row = stage_executor.executor.store.row(job)
                        if row and row['state'] not in ('ACCEPTED', 'CANCELLED'):
                            resumed.add(cid)
                except (Held, PreparationWait, OSError, KeyError, ValueError) as error:
                    stage_executor.executor.log(event='PF_SHORTLIST_RECEIPT_PENDING',
                                                configuration=cid, stage=stage, reason=str(error))

    return resumed

def prepare_next(root,problem,context,spec,run,routes,stage_executor,*,stop_requested=None,recheck_waiting=True,
                 announce=None, refill_requested=None):
    """A durable PF wave, with each candidate and native owner in its own directory."""
    from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
    from .pf_saved_prices import price_axis_actions
    from .rpe_preparation_round import snapshot_context
    from .rpe_release_registry import write as atomic_write

    run=Path(run)
    settings=spec.get('pf_completion') or problem.get('pf_completion') or {}
    limit=settings.get('max_candidates',1)
    if type(limit) is not int or limit<1:raise ValueError('PF max_candidates must be a positive integer')
    if settings.get('selected'):
        result = prepare(root,problem,context,spec,run,routes,stage_executor=stage_executor)
        if announce is not None:
            announce(*result[:2])
        return result
    index=run/'pf_auto'/'WAVES.json'
    if index.exists():
        records=json.loads(index.read_text())
    else:
        from .pf_optimizer_connection import read_source
        previous=settings.get('prior_waves_from')
        records=read_source(root,context['reader'],previous) if previous else {}
        from .rpe_preparation_repair import retry_records
        records,retries=retry_records(records,settings.get('preparation_retry_from',()),pf=True)
        if retries:atomic_write(index.with_name('PREPARATION_REPAIRS.json'),retries)
        records,repaired=repair_metadata_waves(records,settings.get('metadata_repair_from',()))
        if repaired:atomic_write(index.with_name('METADATA_REPAIRS.json'),repaired)
        for row in records.values():
            if row.get('status')=='PREPARATION_SCHEDULED':
                row.update(status='PRIOR_OWNER_HOLD',reason='Reconcile the scheduled wave in its original run',
                           original_wave=previous)
    registry=deepcopy(context['pf_evidence_registry'])
    for record in records.values():
        registry['configurations'].update(record.get('configurations',{}))
    if stop_requested is not None and stop_requested():
        return context,routes,dict(status='PREPARATION_WAVE_YIELDED',records=records)
    stop_options = {} if stop_requested is None else {'stop_requested': stop_requested}
    if records:
        restored = registry != context['pf_evidence_registry']
        if restored:
            refreshed = _refresh(root,problem,context,spec['methods'],registry,registry.get('artificial',False),
                                 **stop_options)
            if refreshed is None:
                return context,routes,dict(status='PREPARATION_WAVE_YIELDED',records=records)
            context = refreshed
        routes=PF.registry_routes(routes,registry)
        if restored and announce is not None:
            announce(context, routes)
    recovery = run/'pf_auto'/'price-recovery'
    distributed_completion = stage_executor is not None and settings.get('mode') == 'complete'
    live_audits = getattr(stage_executor, 'pf_audit_receipts', None)
    audit_receipts = None
    if distributed_completion and live_audits is not None and settings.get('recover_saved_price_rounds', True):
        from .pf_saved_prices import PFAuditBatch, prior_waves
        audit_receipts = PFAuditBatch(live_audits, prior_waves(run, spec))
    shortlist = {c['configuration_id'] for c in context['candidates'] if c.get('prices') is None
                 and c['configuration_id'] in spec.get('exploratory_price_candidates', ())}
    resumed_audits = set()
    if distributed_completion:
        pending_roots = {cid: run/record.get('price_recheck_directory', (
            'pf_auto/price-recovery' if record.get('price_receipt_recheck') else 'pf_auto'))/'candidates'
                         for cid, record in records.items() if cid in shortlist}
        resumed_audits = recover_candidate_price_receipts(
            run, records.keys() | shortlist, stage_executor, root=root, settings=settings,
            pending_roots=pending_roots) or set()
    if distributed_completion and recheck_waiting:
        reconcile_received_preparation(run, records, stage_executor)
        for row in records.values():
            failure=row.get('metadata_tool_failure') or {}
            if row.get('status')=='PREPARATION_INCOMPLETE' and failure.get('pre_dispatch'):
                revision=metadata_tool_revision(settings,failure['tool'])
                if revision!=failure['revision']:
                    row.update(status='PRICE_RECEIPT_RECHECK_AVAILABLE',price_receipt_recheck=True,
                        price_recheck_directory='pf_auto/tool-recovery/'+revision[:20],
                        price_prior_owner_directories=row.get('price_prior_owner_directories',[]),
                        previously_audited_price_axes=row.get('previously_audited_price_axes',[]))
            if (row.get('reason') == 'PF_COMPLETION_REQUEST_MISMATCH'
                    and not row.get('configurations')
                    and set(row.get('differing_fields', ())) <=
                    {'output_root', 'registry_file', 'recover_saved_price_rounds'}):
                row['status'] = 'PREPARATION_WAITING'
    verified_provider_inputs = None
    if (distributed_completion and recheck_waiting and (provider := spec.get('pf_price_recheck_provider'))
            and (stop_requested is None or not stop_requested())):
        reported = provider_recovery.pending_blob_reports(records, provider['source'])
        try:
            verified_provider_inputs = provider_recovery.restore_inputs(provider, evidence_repo=root, reported=reported)
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            logging.getLogger(__name__).warning('Fixed PF provider recovery held: %s', error)
    if distributed_completion and settings.get('recover_saved_price_rounds', True):
        for cid, row in records.items():
            if (row['status'] != 'PREPARATION_INCOMPLETE' or row.get('configurations')
                    or row.get('price_receipt_recheck')):
                continue
            prior = run/'pf_auto'/'candidates'/cid/'pf_auto'/'pf_completion'
            check = prior/'ORIGINAL_OWNER_CHECK.json'
            if not check.is_file() or (prior/'PROVIDER_SOURCE.json').exists() or (prior/'provider_workspace').exists():
                continue
            checked = json.loads(check.read_text())['rows']
            if (len(checked) == 1 and checked[0].get('configuration_id') == cid
                    and checked[0].get('status') == 'PRIOR_OWNER_HOLD'
                    and checked[0].get('reason') == 'ValueError: Review existing receipt/job before new work'):
                atomic_write(recovery/'original'/f'{cid}.json', row)
                # Recheck only before a producer or scientific attempt existed.
                row.update(status='PRICE_RECEIPT_RECHECK_AVAILABLE', price_receipt_recheck=True)
        price_settings = dict(settings, exploratory_cost=problem.get('search', {}).get('exploratory_cost') is True)
        reconsider_prices(root, run, spec, price_settings, records, shortlist=shortlist - resumed_audits,
                          partial_axes={c['configuration_id']: c['price_needs'] for c in context['candidates']
                                        if c.get('price_needs')},
                          verified_provider_inputs=verified_provider_inputs,
                          live_receipts=audit_receipts or live_audits)
        for row in records.values():
            if row['status'] in PRICE_RECHECK_STATES and 'price_reconciliation' in row:
                row['price_axis_actions'] = price_axis_actions(row['price_reconciliation'])
        if records:
            atomic_write(index, records)
    if records:
        newly_ready = False
        for candidate in context['candidates']:
            record = records.get(candidate['configuration_id'])
            if record is not None:
                progress = preparation_progress(candidate, record,
                    price_requested=candidate['configuration_id'] in shortlist)
                if candidate['configuration_id'] in shortlist and candidate.get('price_needs'):
                    actions = missing_price_actions(candidate, price_axis_actions(record.get('price_reconciliation', {})))
                    if actions != record.get('price_axis_actions'):
                        record['price_axis_actions'] = actions
                        newly_ready = True
                if record.get('stage_progress') != progress:
                    record['stage_progress'] = progress
                    newly_ready = True
            if (candidate['ready'] and candidate['configuration_id'] not in shortlist
                    and record and record['status'] in
                    PRICE_RECHECK_STATES | {'PREPARATION_WAITING', 'PREPARATION_INCOMPLETE'}):
                if record.get('reason'):
                    record.setdefault('previous_preparation_hold', record['reason'])
                record.update(status='READY_RETURNED_TO_SAME_OPTIMIZER', reason=None)
                record.pop('price_reconciliation', None)
                newly_ready = True
            elif record and record['status'] == 'PREPARATION_INCOMPLETE' and not record.get('reason'):
                record.update(reason='PF_EVIDENCE_INCOMPLETE', remaining_needs=candidate['needs'])
                newly_ready = True
        if newly_ready:
            atomic_write(index, records)
    pending={cid for cid,row in records.items() if row.get('status')=='PREPARATION_SCHEDULED'}
    revisit = {cid for cid, row in records.items() if row['status'] in
               ('PRICE_RECEIPT_RECHECK_AVAILABLE', 'PRICE_RECHECK_AVAILABLE')}
    waiting = {cid for cid, row in records.items() if row['status'] == 'PREPARATION_WAITING'} if recheck_waiting else set()
    missing_routes = missing_pf_routes(root, context, routes, records) if (
        distributed_completion and problem.get('search', {}).get('exploratory_cost') is True) else set()
    selection=select(context,spec['methods'],records.keys()-pending-revisit-waiting,
                     price_rechecks=shortlist & (revisit | waiting | pending | (shortlist - records.keys())),
                     route_rechecks=missing_routes,
                     include_full=distributed_completion or limit>1 or 'TRUNCATED_PF' not in spec['methods']
                     or any(records[cid].get('method') == 'FULL_PF' for cid in pending | revisit | waiting))
    if selection['selected'] is None and not pending:
        return context,routes,dict(status='NO_INCOMPLETE_PF_CANDIDATE',records=records)
    workers=limit if stage_executor is not None else 1
    queued = []
    if pending:
        wave=[row for row in selection['candidates'] if row['configuration_id'] in pending]
        if len(wave)!=len(pending) or any(row['key']!=records[row['configuration_id']]['key'] for row in wave):
            raise ValueError('Previously selected PF wave no longer matches its configurations')
    else:
        wave=[];families=set()
        # Widths of the same prefix/formula can share early physical rounds.
        # New independent work gets a turn even if a saved wait is unchanged.
        tiers = {}
        from .rpe_schedule_search import coarse_priority
        axes = spec.get('search_overrides', {}).get('coarse_axes', {})
        recovery = set(spec.get('q3_recovery_preparation', ()))
        for row in selection['candidates']:
            cid = row['configuration_id']
            if row['ready'] or not row['needs'] or (cid in records and cid not in revisit and cid not in waiting):
                continue
            priority = (cid not in recovery, coarse_priority(axes, row['method'], row['key']),
                        cid not in records or 'previous_preparation_hold' not in records[cid],
                        cid in waiting, cid in revisit)
            tiers.setdefault(priority, {}).setdefault(row['key'].get('delta_over_h'), []).append(row)
        from itertools import zip_longest
        queued = [row for tier in sorted(tiers) for group in zip_longest(*tiers[tier].values())
                  for row in group if row is not None]
        for row in queued:
            family=(row['method'],row['key'].get('p'),row['key']['formula'])
            cid=row['configuration_id']
            if family in families:
                continue
            wave.append(row);families.add(family)
            record = records.setdefault(cid, {})
            record.update(status='PREPARATION_SCHEDULED', key=row['key'])
            record.setdefault('configurations', {})
            if len(wave)==workers:break
        atomic_write(index,records)
        started = {row['configuration_id'] for row in wave}
        queued = [row for row in queued if row['configuration_id'] not in started]

    if not wave:
        return context,routes,dict(status='NO_INCOMPLETE_PF_CANDIDATE',records=records)
    compact=(spec.get('executor',{}).get('distributed') or {}).get('compact_candidate_requests') is True
    shared=shared_selection_snapshot(run,selection) if compact else None
    def acquire(chosen):
        if stop_requested is not None and stop_requested():return None
        cid=chosen['configuration_id']
        record = records[cid]
        one_settings = dict(settings, max_candidates=1)
        if record.get('price_recheck_directory'):
            base = run/record['price_recheck_directory']
            if record.get('price_recheck_provider_source'):
                provider = spec.get('pf_price_recheck_provider') or {}
                if provider.get('source') != record['price_recheck_provider_source']:
                    raise ValueError('PF price recheck provider changed on resume')
                one_settings.update(entry=str(Path(provider['root'])/'scripts/prepare_pf_candidate.py'),
                                    selected_axis_compile=True)
            one_settings['prior_owner_directories'] = sorted(
                set(settings.get('prior_owner_directories', ())) | set(record['price_prior_owner_directories']))
            one_settings['previously_audited_price_axes'] = record['previously_audited_price_axes']
            owner_file = base/'candidates'/cid/'pf_auto/pf_completion/ORIGINAL_OWNER_REQUEST.json'
            if owner_file.is_file():
                if json.loads(owner_file.read_text()).get('partial_price_recovery'):
                    one_settings['partial_price_recovery'] = True
            elif cid in shortlist and one_settings.get('selected_axis_compile') and any(
                    c.get('price_needs') for c in context['candidates'] if c['configuration_id'] == cid):
                one_settings['partial_price_recovery'] = True
        else:
            base = recovery if record.get('price_receipt_recheck') else run/'pf_auto'
        one_spec = dict(spec, pf_completion=one_settings)
        candidate_folder=base/'candidates'/cid
        try:
            after,_,status=prepare(root,problem,snapshot_context(context),one_spec,candidate_folder,
                                  deepcopy(routes),stage_executor=stage_executor,
                                  selection=selection_for_candidate(selection,chosen,shared,candidate_folder),
                                  **({'audit_receipts':audit_receipts} if audit_receipts is not None else {}))
        except subprocess.CalledProcessError as error:
            failure=metadata_tool_failure(error,candidate_folder,one_settings)
            if failure is None:
                raise
            after=snapshot_context(context)
            status=dict(status='PREPARATION_INCOMPLETE',reason='PREPARATION_TOOL_FAILURE:'+failure['tool'],
                        metadata_tool_failure=failure)
        returned = next(c for c in after['candidates'] if c['configuration_id'] == cid)
        return chosen,status,after['pf_evidence_registry']['configurations'].get(cid),returned

    updated=False;processed=False
    current = None
    def family(row):
        return row['method'], row['key'].get('p'), row['key']['formula']

    with ThreadPoolExecutor(max_workers=workers) as pool:
        active = {pool.submit(acquire, row): row for row in wave}

        def refill():
            if (not settings.get('refill_candidate_preparation')
                    or (stop_requested is not None and stop_requested())
                    or (refill_requested is not None and not refill_requested())):
                return
            occupied = {family(row) for row in active.values()}
            for row in list(queued):
                if len(active) >= workers:
                    break
                if family(row) in occupied:
                    continue
                queued.remove(row)
                cid = row['configuration_id']
                record = records.setdefault(cid, {})
                record.update(status='PREPARATION_SCHEDULED', key=row['key'])
                record.setdefault('configurations', {})
                atomic_write(index, records)
                occupied.add(family(row))
                active[pool.submit(acquire, row)] = row

        def completed():
            while active:
                done, _ = wait(active, return_when=FIRST_COMPLETED)
                for task in done:
                    yield task
                    del active[task]
                    refill()

        for task in completed():
            result=task.result()
            if result is None:continue
            chosen,status,entry,returned=result;cid=chosen['configuration_id']
            disposition = status['status']
            price_actions = price_axis_actions(status['price_reconciliation']) if 'price_reconciliation' in status else []
            if (distributed_completion and settings.get('recover_saved_price_rounds', True) and
                    disposition in ('PRICE_EVIDENCE_REQUIRED', 'PRIOR_OWNER_HOLD')):
                from .pf_saved_prices import live_price_owners
                if live_price_owners(status['price_reconciliation']):
                    disposition = 'PRICE_OWNER_WAITING'
                elif any(action['action'] == 'NO_NEW_CALCULATION_UNEVALUATED' for action in price_actions):
                    disposition = 'PRICE_NOT_EVALUATED'
                else:
                    disposition = 'PRICE_ACTION_UNAVAILABLE'
            reason = status.get('reason')
            if reason is None and status.get('remaining_needs'):
                reason = 'PF_EVIDENCE_INCOMPLETE'
            former = records[cid].get('configurations', {}) if cid in shortlist else {}
            records[cid].update(status=disposition,reason=reason,key=chosen['key'],method=chosen['method'],
                                configurations={cid:entry} if entry is not None else former)
            for field in ('request_path', 'differing_fields', 'price_reconciliation', 'remaining_needs','metadata_tool_failure'):
                if field in status:
                    records[cid][field] = status[field]
                else:
                    records[cid].pop(field, None)
            if disposition == 'READY_RETURNED_TO_SAME_OPTIMIZER':
                records[cid].pop('previous_preparation_hold', None)
            if 'price_reconciliation' in status:
                records[cid]['price_prior_owner_directories'] = status['price_reconciliation']['original_owner_directories']
                records[cid]['price_axis_actions'] = missing_price_actions(returned, price_actions)
            else:
                records[cid].pop('price_axis_actions', None)
            if entry is not None:
                registry['configurations'][cid]=entry;updated=True
            # Never label an unpriced MSE-feasible candidate as fully prepared.
            # The canonical signal/Q3 entry remains in the registry regardless.
            records[cid]['stage_progress'] = preparation_progress(
                returned, records[cid], price_requested=cid in shortlist)
            processed |= cid not in waiting or status['status'] != 'PREPARATION_WAITING'
            atomic_write(index,records)
            if entry is not None and announce is not None:
                # Publish each catalog snapshot after its wave record is durable.
                # The other candidates in this wave keep the original context.
                snapshot = deepcopy(registry)
                base = current[0] if current is not None else context
                refreshed = _refresh(root, problem, base, spec['methods'], snapshot, snapshot.get('artificial', False),
                                     **stop_options)
                if refreshed is not None:
                    current = (refreshed, PF.registry_routes(routes, snapshot))
                    announce(*current)
    if current is not None:
        context, routes = current
    elif updated:
        refreshed = _refresh(root,problem,context,spec['methods'],registry,registry.get('artificial',False),
                             **stop_options)
        if refreshed is not None:
            context, routes = refreshed, PF.registry_routes(routes,registry)
    return context,routes,dict(status='PREPARATION_WAVE_PROCESSED' if processed else 'PREPARATION_WAVE_YIELDED',
                              records=records)
