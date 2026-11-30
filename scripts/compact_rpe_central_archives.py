#!/usr/bin/env python3
"""Archive and expire delivery copies from fully verified, inactive central runs."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
from types import SimpleNamespace
import subprocess
import sys
import tempfile

from recover_stopped_rpe_run import load, live_driver, optional, read_rows


def allocated(path):
    return path.stat().st_blocks * 512


def bundle_validation_sources(run,preparation):
    sources=dict(load(run/'ROUND.json')['executor']['distributed']['preparation']['bundle_validation_sources'])
    manifest=preparation['source'];commit=manifest['commit']
    if commit not in sources:
        # Older PF provider selections created a pinned SOURCE after the
        # ROUND was frozen. Its saved workspace marker supplies the original
        # fixed view; verify the same commit and source bytes, not a new view.
        workspace=Path(preparation['controller_root']).resolve(strict=True)
        if workspace.name!='provider_workspace' or not workspace.is_relative_to(run/'pf_auto'):
            raise ValueError('Missing fixed bundle validation SOURCE: '+commit)
        marker=load(workspace.parent/'PROVIDER_SOURCE.json')
        if marker['source']!=commit:raise ValueError('Saved provider SOURCE differs: '+commit)
        baseline=Path(marker['root']).resolve(strict=True)
        if subprocess.check_output(['git','rev-parse','HEAD'],cwd=baseline,text=True).strip()!=commit:
            raise ValueError('Fixed provider validation view SOURCE differs: '+commit)
        for name,expected in manifest['files'].items():
            raw=subprocess.check_output(['git','show',commit+':'+name],cwd=baseline)
            if hashlib.sha256(raw).hexdigest()!=expected:
                raise ValueError('Fixed provider SOURCE file differs: '+name)
        sources[commit]=str(baseline)
    return sources


def verify_result(run, archive, request_file, sha):
    from recover_stopped_rpe_run import fixed_modules
    fixed_modules(run)
    from trottertracks.rpe_preparation_bridge import DistributedPreparationBridge
    from trottertracks.rpe_preparation_artifacts import ArtifactCache, artifact_path

    code = Path(__file__).resolve().parents[1]/'src/trottertracks/rpe_preparation_retention.py'
    spec = importlib.util.spec_from_file_location('trottertracks._archive_verification_tools', code)
    retention = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(retention)

    request = load(request_file)
    preparation = request['preparation']
    if preparation.get('workspaces'):
        raise ValueError('Independent restore of auxiliary preparation workspaces is not configured')
    job = request_file.parent
    outcome = load(job/'OUTCOME.json')
    sources = bundle_validation_sources(run,preparation)
    baseline = sources[preparation['source']['commit']]
    retained = ArtifactCache(run/'distributed/artifacts')
    with tempfile.TemporaryDirectory(prefix='rpe-archive-verification-') as scratch:
        temp = Path(scratch)
        cache = ArtifactCache(temp/'cache')
        retention.restore(request,sha,archive=archive,cache_directory=cache.root)
        needed = {*preparation['inputs'].values(), *outcome.get('artifacts', {}).values(),
                  *(item['sha256'] for item in preparation['input_git_bundles'])} - {sha}
        for key in needed:
            target = cache.path(key)
            original = retained.path(key)
            if original.is_symlink():
                raise ValueError('Symlink in retained job inputs')
            if original.is_file():
                target.parent.mkdir(parents=True,exist_ok=True)
                shutil.copyfile(original,target)
            else:
                archived = retention.archived_bundle(
                    {retained.root: retention.archive_directories(retained.root)}, key)
                if archived is None:
                    raise ValueError('Retained job input is unavailable: '+key)
                root, item = archived
                retention.restore_archived_bundle(item, root, key, cache.root)
        executor = SimpleNamespace(artifact_cache=cache,run_dir=temp)
        repo = temp/'provider'
        subprocess.run(['git','clone','--shared','--no-checkout',baseline,str(repo)],
                       capture_output=True,check=True)
        bridge = DistributedPreparationBridge(executor,repo,dict(bundle_validation_sources=sources))
        bridge.alias_path.parent.mkdir(parents=True,exist_ok=True)
        bridge._validate_bundle_inputs(preparation)
        outputs = temp/'saved'
        cache.materialize(outcome['artifacts'],outputs)
        request['preparation']['controller_root'] = str(repo)
        bindings = preparation.get('path_bindings', {})
        preparation['path_bindings'] = {str(temp/'private') if value == '@WORK@/private' else name:value
                                        for name,value in bindings.items()}
        bridge._import_result(dict(outcome,artifact_directory=str(outputs)),request)
        for name, key in outcome['artifacts'].items():
            if name.startswith('workspace/') and not name.endswith('.bundle') and preparation['inputs'].get(name) != key:
                if retention.file_sha256(repo/artifact_path(name.removeprefix('workspace/'))) != key:
                    raise ValueError('Restored preparation result differs')
    return dict(bundle=sha, input_check='PASS', saved_result_replay='PASS')


def run_catalog(state):
    keys = load(state/'RUNS.json')
    return {run_id:Path(row['run_directory']).resolve() for run_id,row in keys.items()}


def ended_pbs_assignment(run, launch, receipt):
    """Match an explicitly collected normal file-assignment status to its token.

    A remote exit is not a local driver EXIT.json. Do not synthesize one.
    Only the exact assignment's terminal receipt excludes it as a writer.
    """
    try:
        if not launch.get('invocation_id') or not launch.get('token'):return False
        packet=Path(launch['packet'])
        delivery=load(packet/'DELIVERY.json');spec=load(packet/'ASSIGNMENT.json')['spec']
        applied=receipt['APPLIED.json'];start=receipt['SESSION_START.json'];end=receipt['SESSION_END.json']
        managed=spec['managed_handoff']
        stop=load(run/'STOP_REQUESTED.json')
        return (Path(delivery['run']).resolve()==run.resolve()
                and Path(spec['run_id']).resolve()==run.resolve()
                and launch['token']==delivery['token']==spec['token']==applied['token']
                and applied['pilot']==managed['pilot_token']
                and start['job_id']==managed['job_id']
                and receipt['HOLD.json'] is None
                and not applied['stopped_before_registration']
                and end['reason']=='WORKER_EXIT' and end['returncode']==0
                and start['epoch']<=end['epoch'] and stop['requested_epoch']<=end['epoch'])
    except (OSError,KeyError,TypeError,ValueError):
        return False


def ended_pbs_fleet(run, launch):
    """Use the ordinary collected multi-node inventory, never contact PBS here.

    This establishes only that the selected fleet is no longer a writer.
    Its own data still need the ordinary EXIT/ownership and candidate checks.
    """
    try:
        from rpe_pbs_file_assignment import selected_packets
        from trottertracks.rpe_pbs import settled_file_assignment_inventory
        from trottertracks.rpe_pbs_state import read_pbs_state

        if not launch.get('invocation_id') or not launch.get('sessions'):
            return False
        selected, multi, packets = selected_packets(Path(launch['packet']))
        if not multi or selected.resolve() != run.resolve():
            return False
        recovery = load(run/'PBS_FILE_ASSIGNMENT_RECOVERY.json')
        plan = load(run/'PBS_PARTITION_PLAN.json')
        allocations = read_pbs_state(run/'distributed/pbs/STATE.json')['allocations']
        if ({host: spec['token'] for host, _, _, spec, _ in packets} != launch['sessions']
                or any(allocations[spec['token']]['spec'] != spec for _, _, _, spec, _ in packets)):
            return False
        settled_file_assignment_inventory(launch,recovery,plan,allocations,packets[0][4].name)
        return True
    except (OSError,KeyError,TypeError,ValueError,IndexError):
        return False


def archive_writers_active(runs, pbs_end_receipts=None, *, allow_partial=False):
    pbs_end_receipts=pbs_end_receipts or {}
    for run in runs:
        if live_driver(run):
            return True
        launch = optional(run/'LAUNCH.json')
        if launch.get('mode') == 'PBS_FILE_ASSIGNMENT':
            if not launch.get('invocation_id') or optional(run/'EXIT.json').get('invocation_id') != launch['invocation_id']:
                terminal = (allow_partial and ended_pbs_fleet(run,launch) if 'sessions' in launch
                            else ended_pbs_assignment(run,launch,pbs_end_receipts.get(run.name,{})))
                if not terminal:
                    return True
    return False


def staged_hashes(archive):
    return {row['artifact_sha256'] for row in load(archive/'ARCHIVE.json')['requests']}


def compact(state, batch, *, allow_partial=False, stage_only=None, staged_archive=None, skip_staged=(),
            verify_workers=1,pbs_end_receipts=None,exclude_hashes=(),continue_holds=False):
    from archive_rpe_preparation_inputs import archive_inputs, file_sha256, sync_path
    from run_rpe_central_maintenance import archive_candidates, save

    current = load(state/'CURRENT_TARGET.json')['run_id']
    registry = run_catalog(state)
    if stage_only is not None:
        stage_only = stage_only.resolve()
        if stage_only.exists():
            return {'status':'DEFERRED_EXISTING_STAGE'}
        if any(stage_only.is_relative_to(p) for p in [*registry.values(),state.parent/'archives',state]):
            raise ValueError('Stage must be outside registered runs and the live archive catalog')
    if stage_only is None and archive_writers_active(registry.values(),pbs_end_receipts,allow_partial=allow_partial):
        return {'status':'DEFERRED_ACTIVE_CONTROLLER'}
    catalog = archive_candidates(registry.values(),registry.get(current), allow_partial=allow_partial)
    if staged_archive is None:
        already_staged = set().union(*(staged_hashes(path) for path in skip_staged))
        already_staged.update(exclude_hashes)
        candidates = [row for row in catalog['candidates'] if row['sha256'] not in already_staged][:batch]
    else:
        # Staged archives do not confer eligibility. Use the exact stored SHA
        # set only if every original remains a current compaction candidate.
        wanted = staged_hashes(staged_archive)
        candidates = [row for row in catalog['candidates'] if row['sha256'] in wanted]
        if {row['sha256'] for row in candidates} != wanted:
            return {'status':'DEFERRED_STAGED_REFERENCES_CHANGED'}
    if len(candidates) < 2:
        return {'status':'NO_COMPACTION_BATCH','candidates':len(candidates)}
    shas = sorted(row['sha256'] for row in candidates)
    key = hashlib.sha256(''.join(shas).encode()).hexdigest()[:16]
    root = stage_only.parent if stage_only is not None else state.parent/'archives/preparation-inputs'
    root.mkdir(parents=True,exist_ok=True)
    name = 'automatic-'+key
    final = root/name
    marker = root/(name+'.reclaimed.json')
    last = state/'maintenance'/'ARCHIVE_COMPACTION.json'
    if stage_only is None and marker.exists():
        return {'status':'ALREADY_ARCHIVED'}
    if (stage_only is None and not allow_partial and last.is_file() and load(last).get('batch') == key
            and load(last)['status'] in ('NO_SAVINGS','INPUT_OR_RESULT_HOLD')):
        return load(last)
    with tempfile.TemporaryDirectory(prefix='.rpe-compact-',dir=root) as temporary:
        temporary = Path(temporary)
        built = temporary/name
        if staged_archive is None:
            archive_inputs([Path(row['request']) for row in candidates],built, selected_hashes=set(shas))
        else:
            shutil.copytree(staged_archive,built)
            for entry in built.iterdir():
                sync_path(entry)
            sync_path(built)
        retained_bytes = allocated(built)+sum(allocated(p) for p in built.iterdir())
        expected = sum(row['allocated_bytes'] for row in candidates)
        if retained_bytes >= expected:
            return dict(status='NO_SAVINGS',batch=key,input_bytes=expected,archive_bytes=retained_bytes,
                        excluded_hashes=shas)
        def verify_candidate(row):
            command = [sys.executable,'-B',__file__,'--verify',str(built),'--state-directory',str(state),
                       '--request',row['request'],'--sha256',row['sha256']]
            try:
                completed = subprocess.run(command,text=True,capture_output=True,check=True,
                                           timeout=None if allow_partial else 150)
                check=json.loads(completed.stdout)
                if check.get('bundle')!=row['sha256'] or check.get('input_check')!='PASS' or check.get('saved_result_replay')!='PASS':
                    raise ValueError('Verification did not report an exact PASS')
                return row['sha256'],check,None
            except (OSError,ValueError,subprocess.SubprocessError) as error:
                detail=getattr(error,'stderr',None) or str(error)
                if isinstance(detail,bytes):detail=detail.decode(errors='replace')
                return row['sha256'],None,dict(status='INPUT_OR_RESULT_HOLD',batch=key,
                                               job_id=row['job_id'],sha256=row['sha256'],
                                               reason=detail[-1200:])
        checks = {};holds=[]
        # Verification uses isolated temporary workspaces and reads only the
        # immutable stage. Ordinary auto-maintenance stays sequential.
        if verify_workers==1:
            for sha,check,error in map(verify_candidate,candidates):
                if error is not None:
                    if not continue_holds:return error
                    holds.append(error)
                else:checks[sha]=check
        else:
            with ThreadPoolExecutor(max_workers=verify_workers) as pool:
                for sha,check,error in pool.map(verify_candidate,candidates):
                    if error is not None:
                        if not continue_holds:return error
                        holds.append(error)
                    else:checks[sha]=check
        if holds:
            candidates=[row for row in candidates if row['sha256'] in checks]
            expected=sum(row['allocated_bytes'] for row in candidates)
            if len(candidates)<2 or retained_bytes>=expected:
                return dict(status='PRESERVED_BATCH_HOLDS',batch=key,holds=holds,
                            excluded_hashes=[row['sha256'] for row in holds])
        if stage_only is not None:
            # Publish only a separate, verified archive. No reclaimed marker,
            # original deletion, or modification to any registered run.
            if stage_only.exists():
                return {'status':'DEFERRED_EXISTING_STAGE'}
            built.rename(stage_only)
            sync_path(root)
            return dict(status='STAGED',batch=key,bundles=len(candidates),
                        potential_net_allocated_bytes=expected-retained_bytes,archive=str(stage_only))
        with ExitStack() as stack:
            gate = stack.enter_context((state/'REGISTRY.lock').open('rb'))
            fcntl.flock(gate,fcntl.LOCK_EX)
            if registry != run_catalog(state) or archive_writers_active(registry.values(),pbs_end_receipts,allow_partial=allow_partial):
                return {'status':'DEFERRED_OWNERSHIP_CHANGED'}
            current = load(state/'CURRENT_TARGET.json')['run_id']
            now = archive_candidates(registry.values(),registry.get(current), allow_partial=allow_partial)
            if not all(row in now['candidates'] for row in candidates):
                return {'status':'DEFERRED_REFERENCES_CHANGED'}
            for run in {registry[row['run_id']] for row in candidates}:
                for lock_name in ('FAST_DRIVER.lock','distributed/pbs/MANAGER.lock'):
                    lock_path = run/lock_name
                    if lock_path.is_file():
                        fd = stack.enter_context(lock_path.open('rb'))
                        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
            files = {}
            for row in candidates:
                sha = row['sha256']
                root_path = registry[row['run_id']]/'distributed/artifacts'
                blob = root_path/sha[:2]/sha
                if (blob.resolve() != blob or blob.stat().st_nlink != 1 or file_sha256(blob) != sha):
                    return {'status':'DEFERRED_FILE_CHANGED'}
                files[sha] = dict(row,source_path=str(blob),bytes=blob.stat().st_size)
            if final.exists():
                return {'status':'DEFERRED_EXISTING_ARCHIVE'}
            built.rename(final)
            sync_path(root)
            save(marker,dict(archive=str(final),bundles=files,replay_checks=checks,
                             removed_allocated_bytes=expected,archive_allocated_bytes=retained_bytes,
                             net_allocated_bytes=expected-retained_bytes))
            sync_path(marker)
            sync_path(root)
            for row in files.values():
                blob = Path(row['source_path'])
                blob.unlink()
                sync_path(blob.parent)
    return dict(status='ARCHIVED',batch=key,bundles=len(files),net_allocated_bytes=expected-retained_bytes,
                archive=str(final),holds=holds)


def stage_batches(state,directory,batch,*,skip_staged=(),verify_workers=1):
    """Continue independent verification batches, preserving every finished stage."""
    directory=directory.resolve();directory.mkdir(parents=True,exist_ok=True)
    existing=sorted(p for p in directory.glob('batch-*') if p.is_dir()
                    and p.name.split('-')[-1].isdigit() and (p/'ARCHIVE.json').is_file())
    completed=list(skip_staged)+existing
    number=max((int(p.name.split('-')[-1]) for p in existing),default=0)+1
    while True:
        stage=directory/f'batch-{number:03d}'
        result=compact(state,batch,allow_partial=True,stage_only=stage,skip_staged=completed,
                       verify_workers=verify_workers)
        print(json.dumps(result),flush=True)
        if result['status']!='STAGED':return result
        completed.append(stage)
        number+=1


def compact_batches(state,batch,*,verify_workers=1,pbs_end_receipts=None):
    """Apply the normal verified compaction transaction, one batch at a time."""
    excluded=set();held=set();no_savings=set()
    while True:
        result=compact(state,batch,allow_partial=True,verify_workers=verify_workers,
                       pbs_end_receipts=pbs_end_receipts,exclude_hashes=excluded,continue_holds=True)
        print(json.dumps(result),flush=True)
        failures={row['sha256'] for row in result.get('holds',[])}
        held.update(failures);excluded.update(failures)
        if result['status']=='ARCHIVED':continue
        if result['status'] in ('NO_SAVINGS','PRESERVED_BATCH_HOLDS') and result.get('excluded_hashes'):
            if result['status']=='NO_SAVINGS':no_savings.update(result['excluded_hashes'])
            excluded.update(result['excluded_hashes']);continue
        if result['status']=='NO_COMPACTION_BATCH' and excluded:
            result=dict(status='COMPACTION_FINISHED_WITH_PRESERVED_CANDIDATES',
                        verification_holds=len(held),no_savings=len(no_savings),
                        other_candidates=result['candidates'])
            print(json.dumps(result),flush=True)
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--state-directory',type=Path,required=True)
    parser.add_argument('--batch',type=int,default=8)
    parser.add_argument('--allow-partial',action='store_true',
                        help='Include ended runs only for bundles disjoint from unsettled attempts and pending readiness')
    parser.add_argument('--verify',type=Path)
    parser.add_argument('--request',type=Path)
    parser.add_argument('--sha256')
    staging = parser.add_mutually_exclusive_group()
    staging.add_argument('--stage-only',type=Path,metavar='NEW_ARCHIVE',
                         help='Build and verify a separate archive without removing originals')
    staging.add_argument('--staged-archive',type=Path,
                         help='Reuse an existing stage after fresh eligibility and replay checks')
    staging.add_argument('--stage-batches',type=Path,
                         help='Continue verified staging in separate numbered batches')
    staging.add_argument('--compact-batches',action='store_true',
                         help='Repeat verified compaction until no eligible batch remains or a hold occurs')
    parser.add_argument('--skip-staged',action='append',type=Path,default=[],
                        help='Exclude an already staged archive from the next stage-only batch')
    parser.add_argument('--verify-workers',type=int,default=1,
                        help='Parallel isolated replay checks for explicit compaction or staging')
    parser.add_argument('--pbs-ended-status',nargs=2,action='append',default=[],
                        metavar=('RUN_ID','STATUS_JSON'),help='Explicitly collected terminal legacy single-node file-assignment status')
    args = parser.parse_args()
    state = args.state_directory.resolve(strict=True)
    if args.verify:
        run = args.request.resolve(strict=True).parents[3]
        print(json.dumps(verify_result(run,args.verify,args.request.resolve(),args.sha256)))
    else:
        if args.batch < 2:
            parser.error('--batch needs at least two candidate bundles')
        if (args.stage_only or args.staged_archive or args.stage_batches or args.compact_batches) and not args.allow_partial:
            parser.error('staging requires explicit --allow-partial')
        if args.skip_staged and not (args.stage_only or args.stage_batches):
            parser.error('--skip-staged requires --stage-only')
        if args.verify_workers<1 or args.verify_workers!=1 and not args.allow_partial:
            parser.error('parallel verification requires explicit --allow-partial')
        if args.pbs_ended_status and not args.allow_partial:
            parser.error('PBS terminal receipts require explicit --allow-partial')
        pbs_end_receipts={run_id:load(Path(path)) for run_id,path in args.pbs_ended_status}
        if args.stage_batches:
            stage_batches(state,args.stage_batches,args.batch,skip_staged=args.skip_staged,
                          verify_workers=args.verify_workers)
            return
        if args.compact_batches:
            compact_batches(state,args.batch,verify_workers=args.verify_workers,pbs_end_receipts=pbs_end_receipts)
            return
        print(json.dumps(compact(state,args.batch,allow_partial=args.allow_partial,
                                 stage_only=args.stage_only.absolute() if args.stage_only else None,
                                 staged_archive=args.staged_archive.resolve(strict=True) if args.staged_archive else None,
                                 skip_staged=args.skip_staged,verify_workers=args.verify_workers,
                                 pbs_end_receipts=pbs_end_receipts)))


if __name__ == '__main__':
    main()
