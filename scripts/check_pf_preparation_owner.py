"""Read the selected original D producer before making a task-owned clone.

This is metadata/preflight only. It never calls signals/acquire/freeze/finish.
Unregistered partial results and consumed STOPs remain at their original owner.
"""
import argparse
import importlib.util
import json
import subprocess
from pathlib import Path
import sys
from run_pf_preparation_stage import (PRICE_PLAN_HOLDS, bind_preflight_snapshot, cache_mean_pool,
                                      saved_price_helpers, use_exploratory_plan, use_adaptive_pf_plan)


def reusable_entry(root, entry, *, exploratory, selected_axes):
    if not entry or not all(entry.get(k) for k in ('signal_packet', 'prices', 'q3_inputs')):
        return False
    if not (exploratory and selected_axes):
        return True
    # The fixed provider may predate the controller's registry reader.
    # Inspect only the original locator, without importing another optimizer.
    source = entry['prices']
    try:
        if isinstance(source, dict) and 'commit' in source and 'path' in source:
            table = json.loads(subprocess.check_output(
                ['git', 'show', source['commit']+':'+source['path']], cwd=root, stderr=subprocess.DEVNULL))
            for key in source.get('selector', ()):
                table = table[int(key)] if isinstance(table, list) else table[key]
        elif isinstance(source, str):
            table = json.loads((root/Path(source)).read_bytes())
        else:
            table = source
        return (isinstance(table, dict) and bool(table.get('axes'))
                and table.get('coverage') != 'PARTIAL_DIRECT_PRICE_EVIDENCE')
    except (OSError, ValueError, KeyError, TypeError, IndexError, subprocess.CalledProcessError):
        return False


def inspect(root,request,observations,signal_index=None,saved_price_index=None):
    root=Path(root).resolve();sys.path[:0]=[str(root/'scripts'),str(root/'src')]
    spec=importlib.util.spec_from_file_location('original_pf_provider',root/'scripts/prepare_pf_candidate.py')
    provider=importlib.util.module_from_spec(spec);spec.loader.exec_module(provider)
    source=provider.source_gate();rows=[]
    bind_preflight_snapshot()
    exploratory = request.get('exploratory_cost') is True
    if request.get('adaptive_price_calibration') is True:
        use_adaptive_pf_plan()
    elif exploratory:
        use_exploratory_plan(recover_partial=request.get('partial_price_recovery') is True)
    scoped_recovery = exploratory and saved_price_index is not None
    evidence_root = Path(json.loads(Path(saved_price_index).read_bytes())['root']) if scoped_recovery else root
    helpers, extra = None, None
    for item in request['selected']:
        configuration=provider.selected_configuration(item);cid=configuration['id']
        registry=Path(request['registry_file']);entry=None
        if registry.is_file():entry=json.loads(registry.read_text()).get('configurations',{}).get(cid)
        if reusable_entry(root, entry, exploratory=exploratory, selected_axes=request.get('selected_axis_compile')):
            rows.append(dict(configuration_id=cid,status='REUSE_COMPLETE_ORIGINAL_OWNER',entry=entry));continue
        owners={Path(request['output_root'])/cid,root/provider.STUDY/'selected'/cid,
                root/'.pf_evidence_private'/cid}
        owners.update(Path(p)for p in request.get('prior_owner_directories',[]))
        found=[]
        for directory in sorted(owners):
            if not directory.is_dir():continue
            # Explicit selected directories only, bounded depth; no project or
            # private-circuit archive scan and no process signalling.
            if not scoped_recovery:
                for pattern in ['*.json','*/*.json','*/*/*.json','*/*/*/*.json']:
                    for path in directory.glob(pattern):
                        if any(word in path.name.upper()for word in ['STARTED','STARTING','LAUNCH','STOP','RESULT','STATUS']):
                            found.append(str(path))
            completed=directory/'COMPLETION.json'
            if completed.is_file():
                saved=json.loads(completed.read_text());candidate=saved.get('registry_entry')
                if saved.get('configuration_id')==cid and reusable_entry(root, candidate, exploratory=exploratory,
                        selected_axes=request.get('selected_axis_compile')):
                    entry=candidate;break
        if reusable_entry(root, entry, exploratory=exploratory, selected_axes=request.get('selected_axis_compile')):
            rows.append(dict(configuration_id=cid,status='REUSE_COMPLETE_ORIGINAL_OWNER',entry=entry));continue
        if found:
            rows.append(dict(configuration_id=cid,status='PRIOR_OWNER_HOLD',
                reason='Selected original owner has running, UNKNOWN, STOP or unregistered partial scientific artifacts; recover/admit those before another execution',
                original_paths=sorted(set(found)), original_owner_directories=sorted(map(str, owners))));continue
        # Preserve D's exact selected-cell duplicate check at the ORIGINAL
        # root, where its live/private owner markers can still be observed.
        from trottertracks import pf_evidence_preparation as E
        if signal_index is not None:
            cache_mean_pool(root,signal_index)
            signal_index=None
        if saved_price_index is not None:
            helpers = saved_price_helpers()
            extra = helpers['use_saved_prices'](saved_price_index)
            saved_price_index = None
        try:
            if request.get('selected_axis_compile') is True and not getattr(provider, 'SELECTED_AXIS_COMPILE', False):
                rows.append(dict(configuration_id=cid, status='PRICE_EVIDENCE_REQUIRED',
                                 reason='Selected axis compile requires a compatible fixed PF provider'))
                continue
            options = {'allow_single_axis': True} if request.get('selected_axis_compile') is True else {}
            plan=E.make_plan(root,configuration,source,**options)
        except ValueError as error:
            if str(error) not in PRICE_PLAN_HOLDS:
                raise
            rows.append(dict(configuration_id=cid,status='PRICE_EVIDENCE_REQUIRED',
                             reason=str(error),signal_deferred_for_price=True))
            continue
        owner_evidence = None
        if scoped_recovery:
            owner_evidence = helpers['scoped_original_owners'](plan, owners)
            original_prices = helpers['audited_prices'](evidence_root, owner_evidence['prices'], E)
            for key, hits in original_prices.items():
                extra[key].extend(hits)
            if original_prices:
                plan = E.make_plan(root, configuration, source, **options)
        consumed = {tuple(axis) for axis in request.get('previously_audited_price_axes', ())}
        admitted = {(p['physical_id'], p['axis']) for p in plan['direct_prices']} if consumed else set()
        if consumed - admitted and owner_evidence:
            missing = consumed - admitted
            owner_evidence['holds'].append(dict(path=str(saved_price_index), stage='audit',
                axes=[(r['m'], axis) for r in plan['prepared']['pending']['requests'] for axis in ('X', 'Y')
                      if (r['physical_candidate']['id'], axis) in missing],
                state='WAITING_FOR_PRIOR_AUDIT_ADMISSION'))
        elif consumed - admitted:
            rows.append(dict(configuration_id=cid, status='PRICE_EVIDENCE_REQUIRED',
                             reason='Previously completed PF axes must pass saved-price admission before further work',
                             missing_audited_axes=sorted(consumed - admitted)))
            continue
        destination=Path(observations)/cid;destination.mkdir(parents=True,exist_ok=True)
        try:
            discovered = ([row['price_evidence']['source'] for row in plan['direct_prices']
                           if row['price_evidence']['source'] in owner_evidence['prices']]
                          if owner_evidence and owner_evidence['prices'] else [])
            deferred = {}
            if helpers:
                report = destination/'DUPLICATE_ROUNDS.json'
                deferred = helpers['unresolved_rounds'](root, plan, report, extra, discover=True)
                if report.exists():
                    from_native = json.loads(report.read_bytes())['discovered_admitted_receipts']
                    discovered.extend(from_native)
                else:
                    from_native = []
                if from_native:
                    plan = E.make_plan(root, configuration, source, **options)
                    deferred = helpers['unresolved_rounds'](
                        root, plan, destination/'REMAINING_DUPLICATES.json', extra, discover=True)
            original_audits = []
            if owner_evidence:
                deferred, original_audits = helpers['reconcile_original_prices'](
                    evidence_root, plan, deferred, owner_evidence)
            cleared = helpers['independent_plan'](plan, deferred) if deferred else plan
            available = [cell for cell in cleared.get('new_compile_cells', ())
                         if not deferred or cell['role'] != 'HOLDOUT']
            raw_calibration = helpers['original_calibration'](
                root, plan, deferred, Path('docs/research/distributed_selected_pf')/cid
            ) if deferred and not owner_evidence else None
            needs_signal = plan.get('new_signal_means', 0) and cid not in request.get('independent_saved_signals', {})
            if deferred and not available and not needs_signal and not raw_calibration and not exploratory:
                rows.append(dict(configuration_id=cid, status='PRICE_EVIDENCE_REQUIRED',
                    reason=('No independently clear wrapper axis' if plan.get('selected_axis_compile')
                            else 'No independently clear pair of X/Y wrappers'), deferred_price_rounds=deferred,
                    discovered_price_receipts=discovered))
                continue
            provider.preflight(cleared, destination)
            row = dict(configuration_id=cid,status='ORIGINAL_OWNER_PREFLIGHT_PASS')
            if owner_evidence:
                signal_sources = owner_evidence['signals']
                signal_holds = [item for item in owner_evidence['holds'] if item['stage'] in ('signal', 'all')]
                if signal_sources:
                    row['original_signal'] = min(signal_sources, key=lambda item: (item['commit'], item['owner']))
                elif signal_holds and (plan.get('new_signal_means') or any(item['state'] == 'STOP' for item in signal_holds)):
                    row['original_signal_holds'] = signal_holds
                if original_audits:
                    row['original_audits'] = original_audits
                if any(item['stage'] in ('model', 'all') for item in owner_evidence['holds']):
                    row['original_model_hold'] = True
                row['original_owner_directories'] = sorted(map(str, owners))
            if helpers:
                row.update(reused_guarded_axes=sum(price['price_evidence']['admission']['path'].endswith('/GUARD_CHECK.json')
                                                   for price in plan['direct_prices']),
                           clear_compile_rounds=[cell['m'] for cell in available])
            if deferred:
                row['deferred_price_rounds'] = deferred
            if raw_calibration:
                row['original_calibration'] = raw_calibration
            if discovered:
                row['discovered_price_receipts'] = discovered
            rows.append(row)
        except (OSError, KeyError, TypeError, ValueError) as error:
            rows.append(dict(configuration_id=cid,status='PRIOR_OWNER_HOLD',reason=type(error).__name__+': '+str(error)))
    return dict(schema='PF_ORIGINAL_OWNER_METADATA_V1',source=source,rows=rows,scientific_calls=0,compile_calls=0)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--provider-root',type=Path,required=True)
    parser.add_argument('--request',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--signal-index',type=Path)
    parser.add_argument('--saved-price-index',type=Path)
    args=parser.parse_args();request=json.loads(args.request.read_text())
    result=inspect(args.provider_root,request,args.output.parent/'original_preflight',args.signal_index,args.saved_price_index)
    args.output.write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':main()
