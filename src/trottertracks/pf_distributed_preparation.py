"""Split the selected D PF protocol over the existing shared worker queue.

The original provider plans, preflights, freezes and registers the selected
configuration. Numerical signal/compile and C receipt admission use typed tasks.
All producer publication is in a new owned clone, never its fixed source view.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from copy import deepcopy
import fcntl
import hashlib
import json
import os
import shutil
import stat
import subprocess
import sys
import uuid
from tempfile import TemporaryDirectory


def read(path):return json.loads(Path(path).read_text())
def put(path,value,*,if_changed=False):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    raw = (json.dumps(value,ensure_ascii=False,indent=2)+'\n').encode('utf-8')
    if not if_changed or not path.is_file() or path.read_bytes() != raw:
        path.write_bytes(raw)
def git(root,*args):return subprocess.check_output(['git',*args],cwd=root,text=True).strip()


def fixed_plan(workspace, folder):
    path = folder/'PLAN.json'
    raw = path.read_bytes()
    return json.loads(raw), dict(path=path.relative_to(workspace).as_posix(),
                                 sha256=hashlib.sha256(raw).hexdigest())


def write_metadata_input(path, value, reference, fields, *, fixed):
    from .rpe_release_registry import write

    payload = dict(plan_ref=reference, **fields)
    if path.exists():
        prior = read(path)
        if 'value' in prior:
            # Preserve the original inline representation of an existing phase.
            payload = dict(value=value, **fields)
        if prior == payload:
            return 'plan_ref' in payload
        if fixed or ('plan_ref' in prior and prior['plan_ref'] != reference):
            raise ValueError('PF metadata request changed on resume:'+fields['phase'])
    write(path, payload)
    return 'plan_ref' in payload


def require_new_provider_workspace_capacity(runtime):
    """An independent planner must not expand the spool while admission is closed."""
    if os.environ.get('RPE_PBS_INDEPENDENT_PREPARATION') != '1':
        return
    executor = getattr(runtime, 'executor', None)
    storage = ((getattr(executor, 'hosts', {}).get('local', {}).get('resource_report') or {})
               .get('storage') or {})
    if storage.get('accepting_new_jobs') is False:
        from .pr_candidate_completion import PreparationWait
        raise PreparationWait('PF_NEW_WORKSPACE_STORAGE_HOLD:'+str(storage.get('reason')))


def _create_private_provider_workspace(original, workspace, source):
    """Create a private PF checkout backed by the fixed source's Git objects."""
    from .pf_candidate_space import PORT_SOURCE

    workspace=Path(workspace)
    if workspace.exists():
        raise ValueError('Unidentified PF producer workspace; preserve it')
    # These per-candidate clones publish small receipts on shared storage.
    # Keep their regular Git commands from spawning competing repack jobs.
    subprocess.run(['git','clone','-c','gc.auto=0','-c','maintenance.auto=false',
                    '--shared','--no-checkout',str(original),str(workspace)],check=True,
                   stdout=subprocess.DEVNULL,stderr=subprocess.PIPE)
    from .rpe_metadata_bundle import flatten_new_clone_alternates
    flatten_new_clone_alternates(workspace)
    directories = ('scripts', 'src', 'configs', 'references')
    if source == PORT_SOURCE:
        # Constructing a sparse index for this tree can rewrite thousands of
        # objects already in the alternate. A path-compressed full index keeps
        # the objects shared. Exclude the historical PDF and notebook copies.
        subprocess.run(['git','config','index.version','4'],cwd=workspace,check=True,capture_output=True)
        patterns = ['/*', '!/*/', *('/'+name+'/' for name in directories),
                    '!/*.pdf', '!/abe_trotter_project.ipynb']
        command = ['git','sparse-checkout','set','--no-cone','--stdin']
    else:
        subprocess.run(['git','sparse-checkout','init','--cone','--sparse-index'],cwd=workspace,check=True,
                       capture_output=True)
        patterns = directories
        command = ['git','sparse-checkout','set','--stdin']
    subprocess.run(command,cwd=workspace,check=True,input='\n'.join(patterns)+'\n',
                   text=True,capture_output=True)
    subprocess.run(['git','checkout','-b','selected-preparation',source],cwd=workspace,check=True,
                   stdout=subprocess.DEVNULL,stderr=subprocess.PIPE)



def provider_source_cache(run, runtime):
    """Use the monitored molecule's disposable fixed-source cache only on PBS."""
    if (os.environ.get('RPE_PBS_INDEPENDENT_PREPARATION') != '1'
            or not getattr(runtime, 'settings', {}).get('local_shared_git_inputs')):
        return None
    from .rpe_pbs_paths import run_molecule
    for part in Path(run).resolve().parents:
        if (part.parent.name == 'parts' and part.parent.parent.name == 'independent-search'
                and len(part.parents) >= 4 and run_molecule(part.parents[2])):
            return part.parents[3]/'cache/pf-provider-source-v1'
    return None


def _source_template(original, source, cache):
    """Materialize a fixed source exactly once; no candidate writes this tree."""
    original, cache = Path(original).resolve(), Path(cache).absolute()
    if cache.resolve() != cache:
        raise ValueError('Shared PF cache is not local to the molecule')
    key = hashlib.sha256((str(original)+'\0'+source).encode()).hexdigest()[:24]
    directory = cache/key
    receipt = dict(root=str(original), source=source)
    cache.mkdir(mode=0o700,parents=True, exist_ok=True)
    with (cache/(key+'.lock')).open('a+b') as owner:
        fcntl.flock(owner, fcntl.LOCK_EX)
        template = directory/'checkout'
        if directory.exists():
            if (directory.resolve()!=directory or not template.is_dir()
                    or read(directory/'SOURCE.json')!=receipt):
                raise ValueError('Existing fixed PF source cache does not match its source')
            return template
        with TemporaryDirectory(prefix='.pf-source-',dir=cache) as temporary:
            stage = Path(temporary)/'template'
            stage.mkdir()
            checkout = stage/'checkout'
            _create_private_provider_workspace(original,checkout,source)
            # Source files are never linked directly to the scientific original.
            # Only this disposable, verified materialization is shared. Provider
            # output directories and Git mutable state remain candidate-private.
            for parent, dirs, files in os.walk(checkout):
                if Path(parent)==checkout and '.git' in dirs:
                    dirs.remove('.git')
                for name in files:
                    path=Path(parent)/name
                    if path.is_symlink():
                        continue
                    mode=path.stat().st_mode
                    if not stat.S_ISREG(mode):
                        raise ValueError('Unexpected fixed PF source file')
                    path.chmod(stat.S_IMODE(mode)&0o500)
            if git(checkout,'rev-parse','HEAD') != source:
                raise ValueError('Shared PF checkout differs from the fixed source')
            subprocess.run(['git','diff','--quiet','HEAD','--'],cwd=checkout,check=True)
            # The PORT checkout uses a full v4 index. Split-index shares the
            # large immutable base while keeping generated candidate entries
            # in the private index; sparse-index providers keep their old form.
            from .pf_candidate_space import PORT_SOURCE
            if source == PORT_SOURCE:
                git(checkout,'config','core.splitIndex','true')
                git(checkout,'config','splitIndex.maxPercentChange','100')
                git(checkout,'update-index','--split-index')
                for name in (checkout/'.git').glob('sharedindex.*'):
                    name.chmod(stat.S_IMODE(name.stat().st_mode)&~0o222)
            put(stage/'SOURCE.json',receipt)
            os.rename(stage,directory)
        return template


def _share_source_marker(workspace, template, source):
    from .rpe_q3_coordinator import atomic_json
    atomic_json(workspace.parent/'SHARED_PROVIDER_SOURCE.json',
                dict(template=str(template),source=source,permissions='owner-readonly'))


def create_provider_workspace(original, workspace, source, *, shared_cache=None):
    """Private Git/evidence state backed by one immutable fixed-source copy."""
    workspace=Path(workspace)
    if shared_cache is None:
        return _create_private_provider_workspace(original,workspace,source)
    if workspace.exists():
        raise ValueError('Unidentified PF producer workspace; preserve it')
    template=_source_template(original,source,shared_cache)
    def copy_file(src,dst):
        path=Path(src);rel=path.relative_to(template)
        # Normal Git state (HEAD, refs, config, private index) must never
        # share a writable inode. Git objects and split-index bases are
        # immutable; the ordinary source files are explicitly read-only.
        if (rel.parts[0]=='.git' and not
                (len(rel.parts)==2 and rel.name.startswith('sharedindex.'))):
            return shutil.copy2(src,dst)
        info=path.lstat()
        if not stat.S_ISREG(info.st_mode) or info.st_mode&0o222:
            raise ValueError('Shared PF input is not immutable: '+str(path))
        os.link(src,dst)
        return dst
    with TemporaryDirectory(prefix='.pf-candidate-',dir=workspace.parent) as temporary:
        stage=Path(temporary)/'checkout'
        shutil.copytree(template,stage,symlinks=True,copy_function=copy_file)
        os.rename(stage,workspace)
    _share_source_marker(workspace,template,source)


def adopt_provider_source_cache(original, workspace, source, cache):
    """Convert existing clean source copies without touching candidate evidence."""
    from .rpe_worker_storage import provider_source_blobs
    workspace=Path(workspace)
    marker=workspace.parent/'SHARED_PROVIDER_SOURCE.json'
    if marker.is_file() and not marker.is_symlink():
        saved=read(marker)
        if saved.get('source')!=source:
            raise ValueError('Shared PF source marker differs from the fixed source')
        path=Path(saved.get('template',''))
        if (saved.get('permissions')=='owner-readonly' and path.is_absolute()
                and path.resolve()==path and path.is_relative_to(Path(cache).resolve()) and path.is_dir()):
            return 0
    template=_source_template(original,source,cache)
    base=provider_source_blobs(workspace,source)
    current=provider_source_blobs(workspace,git(workspace,'rev-parse','HEAD'))
    names=[];identities={}
    def identity(info):
        return (info.st_dev,info.st_ino,info.st_size,info.st_mtime_ns,info.st_ctime_ns,info.st_mode)
    for name,binding in base.items():
        path,shared=workspace/name,template/name
        if (current.get(name)!=binding or '\n' in name or '\r' in name
                or path.resolve()!=path or shared.resolve()!=shared
                or not path.is_file() or not shared.is_file()):
            continue
        left,right=path.stat(),shared.stat()
        if (left.st_dev!=right.st_dev or left.st_ino==right.st_ino or right.st_mode&0o222
                or stat.S_IMODE(left.st_mode)&0o500!=stat.S_IMODE(right.st_mode)):
            continue
        names.append(name)
        identities[name]=(identity(left),identity(right))
    reclaimed=0
    if names:
        rows=subprocess.check_output(['git','hash-object','--no-filters','--stdin-paths'],
             cwd=workspace,input=os.fsencode('\n'.join(names)+'\n'),stderr=subprocess.PIPE).splitlines()
        shared_rows=subprocess.check_output(['git','hash-object','--no-filters','--stdin-paths'],
             cwd=template,input=os.fsencode('\n'.join(names)+'\n'),stderr=subprocess.PIPE).splitlines()
        if len(rows)!=len(names) or len(shared_rows)!=len(names):
            raise ValueError('Incomplete fixed PF source comparison')
        if any(oid!=base[name][0] for name,oid in zip(names,shared_rows)):
            raise ValueError('Shared PF cache no longer matches its fixed Git source')
        for name,oid in zip(names,rows):
            if oid!=base[name][0]:
                continue
            path,shared=workspace/name,template/name
            before=path.stat()
            if (identity(before),identity(shared.stat()))!=identities[name]:
                continue
            temp=path.with_name('.pf-source-link-'+uuid.uuid4().hex)
            try:
                os.link(shared,temp)
                os.replace(temp,path)
            finally:
                temp.unlink(missing_ok=True)
            if before.st_nlink==1:
                reclaimed+=before.st_blocks*512
    _share_source_marker(workspace,template,source)
    return reclaimed


def run_preflight(command, **options):
    """Limit a failed metadata probe to its candidate and tolerate a departing PID."""
    from .pr_candidate_completion import Held, PreparationWait

    for attempt in range(2):
        try:
            return subprocess.run(command, check=True, stderr=subprocess.PIPE, **options)
        except subprocess.CalledProcessError as error:
            stderr = (error.stderr or b'').decode(errors='replace')
            vanished = 'ProcessLookupError: [Errno 3]' in stderr and 'in active_price_jobs' in stderr
            if vanished and attempt == 0:
                continue
            lines = stderr.splitlines()
            # Retain exact missing-blob diagnostics ahead of the traceback.
            # Older records kept only its final frames.
            missing = [line for line in lines[:-8] if line.startswith('error: invalid object ')]
            detail = '\n'.join([*missing, *lines[-8:]]) or str(error)
            failure = PreparationWait if vanished else Held
            raise failure('PF_METADATA_PREFLIGHT_HOLD:'+detail) from error


def publish_pf_locators(workspace, root, *documents):
    """Publish exact PF evidence from an owned checkout, not its entire Git history."""
    import re
    from .rpe_live_q3_readiness import copy_git_locators
    from .pr_candidate_completion import PreparationWait

    def locators(value):
        if isinstance(value, dict):
            if (isinstance(value.get('commit'), str) and re.fullmatch('[0-9a-f]{40}', value['commit'])
                    and isinstance(value.get('path'), str)):
                yield value['commit'], value['path']
            for child in value.values():
                yield from locators(child)
        elif isinstance(value, list):
            for child in value:
                yield from locators(child)

    pending = set(locators(list(documents)))
    seen = set()
    try:
        while pending:
            copy_git_locators(workspace, root, pending)
            seen.update(pending)
            follow = set()
            for commit, path in sorted(pending):
                if path.endswith('.json'):
                    content = json.loads(git(root, 'show', commit+':'+path))
                    follow.update(locators(content))
            pending = follow - seen
    except (OSError, subprocess.SubprocessError, ValueError) as error:
        raise PreparationWait('PF_PUBLICATION_LOCATOR_UNAVAILABLE: '+str(error)) from error


def selected_workspace_request(request, workspace):
    destination = workspace/'docs/research/distributed_selected_pf'
    return dict(request, output_root=str(destination), registry_file=str(destination/'REGISTRY.json'))


def place_saved_price_inputs(root, workspace, prices):
    """Transfer selected guard receipts without traversing their Git history."""
    from .pr_candidate_completion import PreparationWait

    refs = set()
    admissions = set()
    for row in prices:
        evidence = row['price_evidence']
        admission = evidence['admission']
        if not admission['path'].endswith('/GUARD_CHECK.json'):
            continue
        for entry in (evidence['source'], admission):
            refs.add((entry['commit'], entry['path']))
        key = admission['commit'], admission['path'], tuple(admission.get('selector', ()))
        admissions.add(key)
    try:
        for commit, path, selector in admissions:
            guard = json.loads(git(root, 'show', commit+':'+path))
            for index in selector:
                guard = guard[index]
            refs.update((item['evidence']['commit'], item['evidence']['path'])
                        for item in guard.get('guard', guard)['checked'])
        # The raw price and proof can reference the original compile plan.
        # Bring that exact plan into the workspace before publishing results.
        publish_pf_locators(root, workspace, [dict(commit=commit, path=path) for commit, path in refs])
    except (PreparationWait, subprocess.CalledProcessError) as error:
        raise PreparationWait('PF_SAVED_PRICE_GIT_INPUT_HOLD: '+str(error)) from error


def recover_signal_publication(workspace, commit, owner):
    """Read the accepted signal bundle and its fixed input delta from the old run."""
    from .pf_saved_prices import bound_owner_input, distributed_owner_return
    from .rpe_preparation_artifacts import ArtifactCache, artifact_path

    stage = 'PF_SIGNALS'
    owner = Path(owner)
    marker = read(owner/(stage+'.DISTRIBUTED.json'))
    if not bound_owner_input(marker, owner/(stage+'.INPUT.json')):
        raise ValueError('Accepted PF signal input differs from the prior request')
    state, returned = distributed_owner_return(owner, marker, stage)
    if state != 'ENDED' or commit not in returned['git_heads']:
        raise ValueError('No accepted PF signal publication for '+commit)
    job = Path(returned['accepted_job'])
    outcome = read(job/'OUTCOME.json')
    [bundle] = [entry for entry in outcome['git_bundles']
                if entry.get('workspace', 'workspace') == 'workspace' and entry['head'] == commit]
    run = job.parents[2]
    cache = ArtifactCache(run/'distributed/artifacts')
    source_ref = bundle.get('ref', 'HEAD')
    result_ref = 'refs/rpe-preparation/recovered/'+commit

    def fetch(path, ref, target):
        subprocess.run(['git', 'fetch', '--no-tags', '--no-write-fetch-head', str(path), ref+':'+target],
                       cwd=workspace, check=True, capture_output=True)

    def has_commit(sha):
        return subprocess.run(['git', 'cat-file', '-e', sha+'^{commit}'], cwd=workspace,
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0

    def fetch_input(row):
        sha, ref = row['sha256'], row.get('ref', 'HEAD')
        path = cache.path(sha)
        target = result_ref+'/inputs/'+sha
        if path.is_file() and not cache.missing([sha]):
            fetch(path, ref, target)
            return
        # Retention may have compacted the input bundle after the run ended.
        # Reconstruct only the declared request's exact bytes, in temporary
        # storage, so the original run's archive and cache remain untouched.
        from .rpe_preparation_retention import restore

        with TemporaryDirectory(prefix='rpe-pf-signal-input-') as temporary:
            recovered = ArtifactCache(temporary, prior_roots=[cache.root])
            if not recovered.missing([sha]):
                fetch(recovered.path(sha), ref, target)
                return
        # Older manually built archives may have only a recipe, without a
        # reclamation receipt. Keep the existing exact-request fallback.
        for parent in run.parents:
            archives = parent/'archives/preparation-inputs'
            if not archives.is_dir():
                continue
            for recipe in sorted(archives.glob('*/'+sha+'.recipe.json.gz')):
                with TemporaryDirectory(prefix='rpe-pf-signal-input-') as temporary:
                    recovered = ArtifactCache(temporary)
                    restore(marker['request'], sha, archive=recipe.parent, cache_directory=recovered.root)
                    fetch(recovered.path(sha), ref, target)
                return
        raise FileNotFoundError('Missing accepted PF signal input bundle '+sha)

    if input_head := bundle.get('input_head'):
        if not has_commit(input_head):
            inputs = [row for row in marker['request']['preparation'].get('input_git_bundles', ())
                      if not row.get('workspace_objects')]
            for row in inputs:
                fetch_input(row)
                if has_commit(input_head):
                    break
            if not has_commit(input_head):
                raise ValueError('The saved inputs do not provide the accepted PF signal parent')
    if 'path' in bundle:
        name = artifact_path(bundle['path']).as_posix()
        sha = outcome['artifacts'][name]
        if cache.missing([sha]):
            raise FileNotFoundError('Missing accepted PF signal output bundle '+sha)
        path = cache.path(sha)
        heads = git(workspace, 'bundle', 'list-heads', str(path), source_ref).splitlines()
        if len(heads) != 1 or heads[0].split()[0] != commit:
            raise ValueError('Accepted PF signal bundle publication changed')
        # Keep inputs under a sibling ref: Git cannot store a ref and a
        # directory of refs with that same name.
        fetch(path, source_ref, result_ref+'/output')
    elif input_head != commit:
        raise ValueError('Accepted PF signal publication is missing its output bundle')


def reuse_signal(root, workspace, folder, plan, saved, *, waves=()):
    """Carry the original completed signal into an explicitly scoped continuation."""
    from .pr_candidate_completion import Held
    relative=folder.relative_to(workspace).as_posix()
    commit=saved['commit']
    source_root = root

    def blob(name):
        return subprocess.check_output(['git','show',commit+':'+relative+'/'+name],cwd=source_root,
                                       stderr=subprocess.PIPE)
    try:
        exists = subprocess.run(['git', 'cat-file', '-e', commit+'^{commit}'], cwd=root,
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0
        if not exists:
            from .pf_saved_prices import archived_signal_owner

            owner = saved.get('owner') or archived_signal_owner(waves, commit)
            if owner:
                recover_signal_publication(workspace, commit, owner)
                source_root = workspace
        prior=json.loads(blob('PLAN.json'))
        status=json.loads(blob('signal_run01/STATUS.json'))
        handoff=json.loads(blob('signal_run01/MEAN_HANDOFF.json'))
        if (prior['configuration']!=plan['configuration'] or
                prior['prepared']['pending']['requests']!=plan['prepared']['pending']['requests'] or
                handoff['configuration_id']!=plan['configuration']['id'] or
                handoff['target']!=plan['prepared']['target'] or
                status['status']!='COMPLETE_THIRTEEN_ROUNDS' or len(handoff['means'])!=13):
            raise ValueError('Original completed signal does not match the selected PF plan')
        files=['STATUS.json','MEAN_HANDOFF.json',*(f'round_{m}.json' for m in range(13))]
        original={name:blob('signal_run01/'+name) for name in files}
        if source_root == root:
            subprocess.run(['git','fetch','--no-tags','--no-write-fetch-head',str(root),commit],cwd=workspace,
                           check=True,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE)
        else:
            subprocess.run(['git','fetch','--no-tags','--no-write-fetch-head',str(workspace),
                            commit+':refs/rpe-preparation/recovered/'+commit+'/output'],cwd=root,
                           check=True,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE)
        output=folder/'signal_run01';output.mkdir(exist_ok=True)
        for name, raw in original.items():
            path=output/name
            if path.exists():
                if path.read_bytes()!=raw:raise ValueError('Existing PF signal differs from the original artifact')
            else:
                with path.open('xb') as stream:stream.write(raw)
        put(folder/'SAVED_SIGNAL_REUSE.json',dict(configuration_id=handoff['configuration_id'],
            original_source=dict(commit=commit,path=relative+'/signal_run01/MEAN_HANDOFF.json'),
            reused_means=13,new_means=0))
    except (OSError, KeyError, IndexError, TypeError, ValueError, subprocess.CalledProcessError) as error:
        raise Held('PF_SAVED_SIGNAL_REUSE_HOLD:'+str(error)) from error


def reuse_calibration(root, workspace, folder, plan, rounds, receipt, *, phase='calibration'):
    """Restore exact completed calibration or holdout compile artifacts."""
    if phase not in ('calibration', 'holdout'):
        raise ValueError('Unsupported PF compile reuse phase: '+phase)
    from .pr_candidate_completion import Held
    relative=(folder/phase/'run01').relative_to(workspace).as_posix()
    commit=receipt['raw_commit']
    try:
        selected_axes = plan.get('selected_axis_compile') is True
        expected = ({str(cell['m']): cell['axes'] for cell in plan['new_compile_cells'] if cell['m'] in rounds}
                    if selected_axes else {str(m): ['X','Y'] for m in rounds})
        received = receipt.get('axes_by_round', {str(m): ['X','Y'] for m in rounds})
        if (receipt['status']!='COMPILE_RECEIPTS_READY' or receipt['phase']!=phase or
                receipt['relative']!=relative or receipt['rounds']!=rounds or expected != received):
            raise ValueError('Collected calibration differs from the selected PF leaf')
        def blob(path):
            return subprocess.check_output(['git','show',commit+':'+path],cwd=root)
        origin=json.loads(blob(folder.relative_to(workspace).as_posix()+'/PLAN.json'))
        result=json.loads(blob(relative+'/RESULT.json'))
        wrappers = result['results']
        axes_match = (all(len(row['wrappers']) == 2 for row in wrappers) if not selected_axes else
                      {row['cell']['m'] for row in wrappers} == set(rounds)
                      and all(set(row['wrappers']) == {
                          {'X': 'cosine', 'Y': 'sine'}[axis] for axis in expected[str(row['cell']['m'])]
                      } for row in wrappers))
        if (origin['configuration']!=plan['configuration'] or
                origin['prepared']['pending']['requests']!=plan['prepared']['pending']['requests'] or
                result['child_exit_code']!=0 or len(wrappers)!=len(rounds)
                or not axes_match or not all(row['ok'] for row in wrappers)):
            raise ValueError('Collected native calibration does not match the selected PF plan')
        names=git(root,'ls-tree','-r','--name-only',commit,'--',relative).splitlines()
        subprocess.run(['git','fetch','--no-tags','--no-write-fetch-head',str(root),commit],cwd=workspace,check=True,
                       stdout=subprocess.DEVNULL,stderr=subprocess.PIPE)
        for name in names:
            path=workspace/Path(name)
            path.relative_to(folder/phase/'run01')
            path.parent.mkdir(parents=True,exist_ok=True)
            raw=blob(name)
            if path.exists():
                if path.read_bytes()!=raw:raise ValueError('Existing calibration artifact differs')
            else:
                with path.open('xb') as stream:stream.write(raw)
        put(folder/('PF_COMPILE.RESULT.json' if phase=='calibration' else 'PF_HOLDOUT_COMPILE.RESULT.json'),receipt)
    except (OSError,KeyError,ValueError,subprocess.CalledProcessError) as error:
        raise Held('PF_SAVED_CALIBRATION_REUSE_HOLD:'+str(error)) from error
    return receipt


def track_collected_prices(workspace, compiled):
    """Make the worker's byte-identical collected files tracked for the C guard."""
    relative=Path(compiled['relative'])
    if relative.is_absolute() or '..' in relative.parts:
        raise ValueError('Collected PF price path leaves its workspace')
    git(workspace,'add','--sparse','--',str(relative))
    if git(workspace,'diff','--cached','--name-only','--',str(relative)):
        git(workspace,'-c','user.name=HIROMU1015','-c','user.email=u411612g@ecs.osaka-u.ac.jp',
            'commit','-m','Track recovered PF raw price inputs without replacing their original SOURCE',
            '--',str(relative))


def stage_original_audit(root, workspace, folder, value, audit):
    """Stage a projection of an original publication for the unchanged C guard."""
    from .pf_saved_prices import raw_compile_documents
    from .pr_candidate_completion import Held

    receipt = audit['compiled']
    axes = audit['axes_by_round']
    target = folder/'recovered_prices'/receipt['raw_commit']
    raw = target/'raw'
    relative = raw.relative_to(workspace).as_posix()
    wanted = {(int(m), a) for m, names in axes.items() for a in names}
    try:
        result, prices, sidecars, proofs = raw_compile_documents(root, value, receipt)
        selected = [(p, deepcopy(s)) for p, s in zip(prices, sidecars, strict=True)
                    if (p['m'], p['axis']) in wanted]
        if {(p['m'], p['axis']) for p, _ in selected} != wanted:
            raise ValueError('Original PF audit axes differ from the fixed recovery')
        origin = dict(commit=receipt['raw_commit'], path=receipt['relative']+'/RESULT.json')
        for _, side in selected:
            # The projected raw proof is byte-equivalent in content to the
            # original. Its locator follows the fixed C binding convention.
            side['implementation_evidence']['path'] = relative+'/IMPLEMENTATION_EVIDENCE.json'
        documents = {
            'RESULT.json': dict(original_compile=origin, axes_by_round=axes,
                                child_exit_code=result['child_exit_code']),
            'PRICES.json': [p for p, _ in selected],
            'SIDECARS_UNBOUND.json': [s for _, s in selected],
            'IMPLEMENTATION_EVIDENCE.json': proofs,
        }
        subprocess.run(['git', 'fetch', '--no-tags', '--no-write-fetch-head', str(root), origin['commit']],
                       cwd=workspace, check=True, capture_output=True)
        for name, body in documents.items():
            path = raw/name
            if not path.exists():
                put(path, body)
            elif read(path) != body:
                raise ValueError('Preserve original PF audit projection: '+str(path))
        track_collected_prices(workspace, {'relative': relative})
        commit = git(workspace, 'log', '-1', '--format=%H', '--', relative)
        staged = dict(status='COMPILE_RECEIPTS_READY', phase=receipt['phase'], route=receipt['route'],
                      raw_commit=commit, relative=relative, axes_by_round=axes,
                      rounds=sorted(int(m) for m in axes), original_compile=origin)
        # The existing input collector binds each provisional sidecar to
        # this durable raw publication.
        put(target/'ORIGINAL_COMPILE.RESULT.json', staged)
        return target, staged
    except (OSError, KeyError, TypeError, ValueError, subprocess.CalledProcessError) as error:
        raise Held('PF_SAVED_CALIBRATION_REUSE_HOLD:'+str(error)) from error


def provider_context(workspace, folder, settings, source, plan):
    """Bind the same fixed provider files for the first call and its continuation."""
    import hashlib

    files = ['scripts/prepare_pf_candidate.py', 'src/trottertracks/pf_evidence_preparation.py',
             'scripts/run_pf_m0_prices.py', 'scripts/run_pf_p7_h_prices.py', 'scripts/run_truncated_p7_prices.py']
    if plan.get('selected_axis_compile'):
        files += ['scripts/h46_long_time_native.py', 'scripts/pf_price_stages.py',
                  'scripts/pf_native_price_fast.py', 'scripts/run_full_pf_shortlist_prices.py']
    hashes = {name: hashlib.sha256(subprocess.check_output(
        ['git', 'show', source + ':' + name], cwd=workspace)).hexdigest() for name in files}
    return SimpleNamespace(directory=folder, settings=settings, source=source, preparation_root=workspace,
                           log=lambda **row: None, preparation_source_manifest=dict(commit=source, files=hashes))


def resume_unreserved_original_audit(root, folder, pending, settings, runtime):
    """Continue an already projected audit once its exact Git input can be packed."""
    import ast
    import re

    directory = pending.parent
    stage = 'PF_AUDIT'
    stage_input = directory/(stage+'.INPUT.json')
    output = directory/(stage+'.RESULT.json')
    if ((folder/'STOP.json').exists() or (directory/'STOP.json').exists()
            or any((directory/(stage+suffix)).exists()
                   for suffix in ('.DISTRIBUTED.json', '.STARTED.json', '.RESULT.json', '.RETURN.json'))
            or not stage_input.is_file()):
        return
    # Existing holds predate typed Git errors. Recognize the exact bundle
    # operation and verify its advertised ref and prerequisites in this workspace.
    reason = read(pending)['reason']
    prefix = "DISTRIBUTED_PREPARATION_OPERATIONAL_HOLD:PF_AUDIT:INPUT_OR_SOURCE_METADATA_UNAVAILABLE:Command '"
    suffix = "' returned non-zero exit status 128."
    if not reason.startswith(prefix) or not reason.endswith(suffix):
        return
    command = ast.literal_eval(reason[len(prefix):-len(suffix)])
    if (not isinstance(command, list) or len(command) < 12
            or command[:8] != ['git', '-c', 'pack.window=0', '-c', 'pack.reuseDeltas=false',
                               '-c', 'pack.reuseObjects=false', 'bundle']
            or command[8] != 'create'):
        return
    ref, *prerequisites = command[10:]
    if (not re.fullmatch(r'refs/rpe-preparation/input-bundles/(?:inputs|base)-[0-9a-f]{40}', ref)
            or not all(re.fullmatch(r'\^[0-9a-f]{40}', prior) for prior in prerequisites)):
        return

    workspace = folder.parents[3]
    if subprocess.run(['git', 'rev-list', '--objects', '--missing=error', '--quiet', ref, *prerequisites],
                      cwd=workspace, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode:
        return
    leaf = workspace.parent
    fixed = read(leaf/'PROVIDER_SOURCE.json')
    stage_data = read(stage_input)
    plan = read(folder/'PLAN.json')
    compiled = read(directory/'ORIGINAL_COMPILE.RESULT.json')
    original = compiled.get('original_compile', {})
    owner = next((row for row in read(leaf/'ORIGINAL_OWNER_CHECK.json')['rows']
                  if row['configuration_id'] == folder.name), {})
    if (stage_data != dict(value=plan, relative_output=directory.relative_to(workspace).as_posix(),
                           phase='audit', source=read(folder/'preflight.METADATA_RESULT.json')['source'],
                           compiled=compiled)
            or plan['configuration']['id'] != folder.name
            or original.get('commit') != directory.name
            or not any(audit['compiled']['raw_commit'] == directory.name
                       and audit['axes_by_round'] == compiled['axes_by_round']
                       for audit in owner.get('original_audits', ()))):
        raise ValueError('Pending audit differs from its original PF plan')
    settings = dict(settings, selected_axis_compile=plan.get('selected_axis_compile', False))
    context = provider_context(workspace, folder, settings, fixed['source'], plan)
    command = [settings.get('interpreter', sys.executable), '-B',
               str(Path(root)/'scripts/run_pf_preparation_stage.py'), '--provider-root', str(workspace),
               '--input', str(stage_input), '--output', str(output)]
    runtime.call(context, command, directory, stage, output, science=True, wait=False)


def saved_for_configuration(settings, field, configuration_id):
    """Reuse a completed leaf only for its canonical configuration identity."""
    plural = {'saved_signal': 'saved_signals',
              'saved_holdout_compile': 'saved_holdout_compiles',
              'saved_calibration': 'saved_calibrations',
              'saved_calibration_audit': 'saved_calibration_audits'}[field]
    values = settings.get(plural, {})
    if not isinstance(values, dict):
        raise ValueError('PF '+plural+' must map canonical configuration IDs to saved receipts')
    return values.get(configuration_id, settings.get(field))


def adaptive_price_owner(waves, own, physical_id):
    """Read only selected PF plans that already own a scientific compile."""
    from .pf_saved_prices import candidate_roots
    for wave in waves:
        for base in candidate_roots(wave):
            pattern='*/pf_auto/pf_completion/provider_workspace/docs/research/distributed_selected_pf/*/'
            for plan in (*base.glob(pattern+'PLAN.json'), *base.glob(pattern+'price_probes/*/q*/PLAN.json')):
                leaf=plan.parent
                if leaf==own or not any((leaf/(stage+suffix)).exists() for stage in ('PF_COMPILE','PF_HOLDOUT_COMPILE') for suffix in ('.DISTRIBUTED.json','.STARTED.json','.RETURN.json')):
                    continue
                body=read(plan);targets={r['m'] for r in body['new_compile_cells']}
                if any(req['m'] in targets and req['physical_candidate']['id']==physical_id for req in body['prepared']['pending']['requests']):
                    return leaf
    return None


def run_adaptive_prices(value, folder, *, probe, freeze, finish):
    """Common bounded point order; immutable refit before the next holdout."""
    from . import rpe_h4_pf_price_probe as api
    from .pr_candidate_completion import Held
    results=[]
    for group in value['adaptive_groups']:
        if group['mode']=='UNAVAILABLE':continue
        observations=[probe(group,q,'calibration') for q in group['anchors']]
        history=[];models=None
        if group['mode']=='DIRECT':
            results.append(dict(group=group,observations=observations,history=history,models=None));continue
        for q in group['holdouts']:
            frozen=freeze(group,observations,q)
            if frozen['models']!=api.fit(value,group,observations):raise Held('PF_ADAPTIVE_FROZEN_MODEL_MISMATCH')
            independent=probe(group,q,'holdout');check=api.compare(frozen['models'],independent)
            history.append(dict(check,model_source=frozen['source']))
            observations.append(independent)
            if check['within']:
                models=frozen['models'];break
        if models is not None:
            results.append(dict(group=group,observations=observations,history=history,models=models))
        else:
            # Direct receipts remain reusable even after the last bounded
            # independent check fails; never quote the unvalidated model.
            results.append(dict(group=group,observations=observations,history=history,models=None))
    return finish(results)


def complete_selected(root, spec, run, request, entry, output, runtime, *, inherited_registry=None,
                      audit_receipts=None):
    """Complete the fixed PF contract and retain only unique data on a local hold."""
    from .pr_candidate_completion import Held, PreparationWait

    try:
        return _complete_selected(root, spec, run, request, entry, output, runtime,
                                  inherited_registry=inherited_registry, audit_receipts=audit_receipts)
    except Held as error:
        if (not isinstance(error, PreparationWait) and inherited_registry is None
                and getattr(runtime, 'settings', {}).get('compact_held_pf_source') is True):
            run = Path(run)
            marker = run/'PROVIDER_SOURCE.json'
            if marker.is_file():
                wave = next((parent for parent in reversed(run.parents) if parent.name == 'pf_auto'), run)
                _compact_selected_source(run/'provider_workspace', marker, wave/'cache/pf-metadata')
        raise


def _compact_selected_source(workspace, marker, cache_path):
    from .rpe_preparation_artifacts import ArtifactCache
    from .rpe_worker_storage import compact_provider_source

    try:
        compact_provider_source(workspace, read(marker)['source'], metadata_cache=ArtifactCache(cache_path))
    except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError):
        pass  # Optional maintenance must preserve the original result or hold.


def cleanup_published_pf_workspace(run, response, *, storage_policy=None, stop_requested=lambda: False):
    """Release repeated Git objects once every candidate has published its PF evidence."""
    import fcntl
    from .rpe_metadata_bundle import remove_repeated_provider_trees

    if not isinstance(response, dict):
        return
    items = response.get('items') or ()
    finished = ('READY_FOR_SAME_OPTIMIZER', 'REUSED_COMPLETED_REGISTRY',
                'REUSE_COMPLETE_ORIGINAL_OWNER', 'REUSED_PUBLISHED_COMPLETE_INPUTS')
    if not isinstance(items, list) or not items or any(
            not isinstance(item, dict) or item.get('status') not in finished for item in items):
        return
    marker = run/'PROVIDER_SOURCE.json'
    receipt = run/'PROVIDER_TREE_CLEANUP.json'
    output = run/'RESPONSE.json'
    if (not marker.is_file() or marker.is_symlink() or output.is_symlink()
            or run.resolve() != run or receipt.exists()):
        return
    try:
        from .rpe_preparation_artifacts import ArtifactCache
        from .rpe_worker_storage import _cleanup_exclusions, _overlaps_exclusion, compact_provider_source
        from .rpe_q3_coordinator import _sync_directory, atomic_json

        workspace = run/'provider_workspace'
        if storage_policy and _overlaps_exclusion(workspace, _cleanup_exclusions(storage_policy)):
            return
        with output.open('rb') as published:
            fcntl.flock(published, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if receipt.exists() or json.load(published) != response:
                return
            os.fsync(published.fileno())
            _sync_directory(run)
            fixed = read(marker)
            retained = run/'RETAINED_PROVIDER_SOURCE.json'
            if not retained.is_file() or any((workspace/name).exists() for name in read(retained)['files']):
                wave = next((parent for parent in reversed(run.parents) if parent.name == 'pf_auto'), run)
                compact_provider_source(workspace, fixed['source'],
                                        metadata_cache=ArtifactCache(wave/'cache/pf-metadata'))
            count, reclaimed = remove_repeated_provider_trees(
                workspace, fixed['root'], fixed['source'], stop_requested=stop_requested)
            if not stop_requested():
                atomic_json(receipt, dict(source=fixed['source'], removed_files=count, allocated_bytes=reclaimed))
    except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError):
        pass  # A later read of the published response can retry optional cleanup.


def reconcile_published_pf_workspaces(parts, policy, stop_requested):
    """Catch interrupted candidate cleanup by checking already published responses."""
    for part in parts:
        candidates = part/'pf_auto/candidates'
        for response in candidates.glob('*/pf_auto/pf_completion/RESPONSE.json'):
            if stop_requested():
                return
            if (response.parent/'PROVIDER_TREE_CLEANUP.json').exists() or response.is_symlink():
                continue
            try:
                cleanup_published_pf_workspace(response.parent, read(response), storage_policy=policy,
                                               stop_requested=stop_requested)
            except (OSError, ValueError):
                continue  # A response file may still be getting published.


def _complete_selected(root,spec,run,request,entry,output,runtime,*,inherited_registry=None,
                       audit_receipts=None):
    """Original finite PF contract; no independent candidate/shot selection."""
    from .pr_candidate_completion import PreparationWait
    if not Path(entry).is_file():
        raise PreparationWait('Fixed PF provider entry is unavailable: '+str(entry))
    original=Path(entry).resolve().parents[1];run=Path(run)
    owner_input=run/'ORIGINAL_OWNER_REQUEST.json';owner_output=run/'ORIGINAL_OWNER_CHECK.json'
    outer=next((p for p in run.parents if p.name=='pf_auto'),run)
    wave_root = next((p for p in reversed(run.parents) if p.name == 'pf_auto'), outer)
    signal_index=wave_root/'cache'/'pf-saved-signal-index'
    from .rpe_preparation_artifacts import ArtifactCache
    from .rpe_worker_storage import write_shared_json
    metadata_cache = ArtifactCache(wave_root/'cache'/'pf-metadata')
    metadata_root = Path(__file__).resolve().parents[2]
    metadata_env = os.environ.copy()
    live_receipts = audit_receipts or getattr(runtime, 'pf_audit_receipts', None)
    snapshot = getattr(runtime, 'settings', {}).get('df_snapshot_directory')
    if snapshot:
        metadata_env['RPE_PF_PREFLIGHT_SNAPSHOT'] = str(snapshot)
    price_args = []
    settings = spec['pf_completion']
    exploratory = settings.get('exploratory_cost') is True
    if exploratory and inherited_registry is None:
        request = dict(request, exploratory_cost=True)
    if settings.get('adaptive_price_calibration') and inherited_registry is None and not owner_input.exists():
        if not exploratory or request.get('selected_axis_compile') or request.get('partial_price_recovery'):
            request = dict(request, adaptive_price_calibration=True)
    elif owner_input.exists() and read(owner_input).get('adaptive_price_calibration'):
        request = dict(request, adaptive_price_calibration=True)
    saved_signals = {}
    from .pf_saved_prices import prior_waves
    earlier_waves = audit_receipts.earlier_waves if audit_receipts is not None else prior_waves(wave_root.parent, spec)
    if inherited_registry is not None:
        # Resume the exact owner check and plan already bound to this workspace.
        request = read(owner_input)
    elif settings.get('recover_saved_price_rounds', True):
        from .pf_saved_prices import candidate_roots, completed_partial, price_indexes
        price_index = run/'SAVED_PRICE_INDEX.json'
        if not price_index.exists():
            write_shared_json(metadata_cache, price_index,
                              dict(root=str(root), locators=price_indexes([wave_root, *earlier_waves], settings,
                                                                         live_receipts=live_receipts)))
        price_args = ['--saved-price-index', str(price_index)]
        if not owner_input.exists():
            owners = set(request.get('prior_owner_directories', ()))
            consumed = {tuple(axis) for axis in request.get('previously_audited_price_axes', ())}
            for item in request['selected']:
                cfg = item['configuration_body']['id']
                for waves in (wave_root, *earlier_waves):
                    for base in candidate_roots(waves):
                        leaf = base/cfg/'pf_auto/pf_completion'
                        if leaf == run:
                            continue
                        provider = leaf/'provider_workspace/docs/research/distributed_selected_pf'/cfg
                        if not provider.is_dir():
                            continue
                        audited = completed_partial({}, leaf, cfg) if len(request['selected']) == 1 else None
                        if audited is None:
                            owners.add(str(provider))
                        else:
                            consumed.update(tuple(axis) for axis in audited)
                            result = provider/'PF_SIGNALS.RESULT.json'
                            if result.is_file():
                                saved = dict(commit=read(result)['publication'])
                                if (provider/'PF_SIGNALS.DISTRIBUTED.json').is_file():
                                    saved['owner'] = str(provider)
                                saved_signals[cfg] = saved
            request = dict(request, prior_owner_directories=sorted(owners))
            if consumed:
                request['previously_audited_price_axes'] = [list(axis) for axis in sorted(consumed)]
            if saved_signals:
                request['independent_saved_signals'] = saved_signals
        else:
            # Bind the prior scope of this scientific leaf at its first precheck.
            fixed_owner = read(owner_input)
            request = dict(request, prior_owner_directories=fixed_owner.get('prior_owner_directories', []))
            if 'previously_audited_price_axes' in fixed_owner:
                request['previously_audited_price_axes'] = fixed_owner['previously_audited_price_axes']
            if 'independent_saved_signals' in fixed_owner:
                request['independent_saved_signals'] = fixed_owner['independent_saved_signals']
    if not owner_input.exists():
        put(owner_input,request)
    elif read(owner_input) != request:
        raise ValueError('Original PF owner request changed on resume')
    registry_output = inherited_registry or request['registry_file']
    if not owner_output.exists() or not (run/'PROVIDER_SOURCE.json').exists():
        run_preflight([spec['pf_completion'].get('interpreter',sys.executable),'-B',
            str(metadata_root/'scripts/check_pf_preparation_owner.py'),'--provider-root',str(original),
            '--request',str(owner_input),'--output',str(owner_output),'--signal-index',str(signal_index),
            *price_args],env=metadata_env)
    owner=read(owner_output)
    discovered = [ref for row in owner['rows'] for ref in row.get('discovered_price_receipts', ())]
    if discovered and price_args:
        from .pf_saved_prices import unique_locators
        resolved_index = run/'RESOLVED_PRICE_INDEX.json'
        if not resolved_index.exists():
            index_data = read(price_index)
            index_data['locators'] = unique_locators([*index_data['locators'], *discovered])
            write_shared_json(metadata_cache, resolved_index, index_data)
        price_args = ['--saved-price-index', str(resolved_index)]
    held=[row for row in owner['rows']if row['status'] in ('PRIOR_OWNER_HOLD','PRICE_EVIDENCE_REQUIRED')]
    if held:
        if not Path(registry_output).exists():put(registry_output,dict(schema='D_PF_EVIDENCE_REGISTRY_V1',configurations={}))
        put(output,dict(schema='D_PF_EVIDENCE_COMPLETION_V1',items=held,registry_file=registry_output))
        return
    reused=[row for row in owner['rows']if row['status']=='REUSE_COMPLETE_ORIGINAL_OWNER']
    if len(reused)==len(owner['rows']):
        registry=read(request['registry_file'])if Path(request['registry_file']).exists()else dict(schema='D_PF_EVIDENCE_REGISTRY_V1',configurations={})
        for row in reused:registry['configurations'][row['configuration_id']]=row['entry']
        publish_pf_locators(original, root, registry, reused)
        put(registry_output,registry);put(output,dict(schema='D_PF_EVIDENCE_COMPLETION_V1',items=reused,registry_file=registry_output))
        return
    workspace=run/'provider_workspace';marker=run/'PROVIDER_SOURCE.json'
    shared_cache=provider_source_cache(run,runtime)
    if not marker.exists():
        require_new_provider_workspace_capacity(runtime)
        source=git(original,'rev-parse','HEAD')
        create_provider_workspace(original,workspace,source,shared_cache=shared_cache)
        put(marker,dict(root=str(original),source=source))
    from .rpe_worker_storage import restore_provider_source
    restore_provider_source(workspace)
    fixed=read(marker)
    if fixed['root']!=str(original):raise ValueError('PF provider changed on resume')
    if shared_cache is not None:
        adopt_provider_source_cache(original,workspace,fixed['source'],shared_cache)
    selected=selected_workspace_request(request, workspace)
    inp=workspace/'docs/research/distributed_selected_pf/REQUEST.json'
    plan_output=run/'PLAN_RESPONSE.json'
    if not inp.exists():put(inp,selected)
    elif inherited_registry is not None:
        from .pr_candidate_completion import Held
        [item] = read(plan_output)['items']
        original_workspace = Path(item['output']).parents[3]
        if read(inp) != selected_workspace_request(request, original_workspace):
            raise Held('INHERITED_PF_SELECTED_CONTRACT_CHANGED')
    elif read(inp)!=selected:raise ValueError('PF selected contract changed')
    if not plan_output.exists():
        subprocess.run([spec['pf_completion'].get('interpreter',sys.executable),'-B',
            str(metadata_root/'scripts/run_pf_preparation_stage.py'),'--provider-root',str(workspace),
            '--input',str(inp),'--output',str(plan_output),'--plan-signal-index',str(signal_index),*price_args],
            cwd=workspace,check=True)
    response=read(plan_output);items=[]
    owner_rows = {row['configuration_id']: row for row in owner['rows']}
    for item in response['items']:
        if item['status']=='REUSED_COMPLETED_REGISTRY':items.append(item);continue
        original_folder=Path(item['output'])
        folder=(workspace/'docs/research/distributed_selected_pf'/item['configuration_id']
                if inherited_registry is not None else original_folder)
        value, plan_ref = fixed_plan(workspace, folder)
        owner_row = owner_rows[item['configuration_id']]
        deferred = owner_row.get('deferred_price_rounds', {})
        original_calibration = owner_row.get('original_calibration')
        original_audits = owner_row.get('original_audits', ())
        signal_holds = owner_row.get('original_signal_holds', ())
        scoped = exploratory and 'original_owner_directories' in owner_row
        if price_args:
            # Only the admitted prices actually selected by this plan need
            # object delivery to tasks running in the owned producer clone.
            place_saved_price_inputs(root, workspace, value['direct_prices'])
        if (folder/'STOP.json').exists():raise ValueError('Preserve consumed PF STOP; no automatic retry')
        source=dict(commit=fixed['source'],caller='scripts/prepare_pf_candidate.py')
        def local(phase,*,stage_folder=folder,stage_value=None,metadata_options=(),**fields):
            stage_folder.mkdir(parents=True,exist_ok=True)
            phase_in=stage_folder/(phase+'.METADATA_INPUT.json');phase_out=stage_folder/(phase+'.METADATA_RESULT.json')
            stage_plan, reference = value, plan_ref
            if stage_value is not None:
                stage_plan, reference = fixed_plan(workspace, stage_folder)
                if json.dumps(stage_plan) != json.dumps(stage_value):
                    raise ValueError('PF probe plan differs from the saved plan')
            compact = write_metadata_input(phase_in, stage_plan, reference,
                                           dict(relative_output=str(stage_folder.relative_to(workspace)),
                                                phase=phase, source=source, **fields),
                                           fixed='adaptive_groups' in value or stage_value is not None)
            if not phase_out.exists():
                # Fresh interpreter: the D provider's package must not mix
                # with the controller's already imported trottertracks.
                local_scripts = metadata_root/'scripts'
                if compact:
                    local_scripts = local_scripts/'pf_metadata'
                command = [spec['pf_completion'].get('interpreter',sys.executable),'-B',
                    str(local_scripts/'run_pf_preparation_stage.py'),'--provider-root',str(workspace),
                    '--input',str(phase_in),'--output',str(phase_out),*metadata_options]
                if phase == 'preflight' or phase.startswith('probe-'):
                    run_preflight(command,cwd=workspace,env=metadata_env)
                else:
                    subprocess.run(command,cwd=workspace,check=True,env=metadata_env)
            return read(phase_out)
        source=local('preflight', **({'deferred_price_rounds': deferred} if deferred else {}))['source']
        context=provider_context(workspace, folder, spec.get('pf_completion', {}), fixed['source'], value)
        if inherited_registry is not None:
            context.inherited_preparation_root = original_folder.parents[3]
        def stage_input_for(phase, **fields):
            return dict(value=value, relative_output=str(folder.relative_to(workspace)),
                        phase=phase, source=source, **fields)

        def call(phase, tag, *, stage_folder=folder, stage_value=None, stage_source=None, **fields):
            stage_in=stage_folder/(tag+'.INPUT.json');stage_out=stage_folder/(tag+'.RESULT.json')
            stage_input = stage_input_for(phase, **fields)
            stage_input['relative_output'] = stage_folder.relative_to(workspace).as_posix()
            if stage_value is not None:stage_input['value']=stage_value
            if stage_source is not None:stage_input['source']=stage_source
            if inherited_registry is not None and stage_in.exists():
                if read(stage_in) != stage_input:
                    raise Held('INHERITED_PF_STAGE_INPUTS_CHANGED:'+tag)
            else:
                put(stage_in, stage_input, if_changed=tag == 'PF_SIGNALS')
            cmd=[spec['pf_completion'].get('interpreter',sys.executable),'-B',
                str(Path(root)/'scripts/run_pf_preparation_stage.py'),'--provider-root',str(workspace),
                '--input',str(stage_in),'--output',str(stage_out)]
            recovered_audit = getattr(runtime, 'recovered_audit', None)
            if phase == 'audit' and recovered_audit is not None:
                result = recovered_audit(stage_folder, tag, stage_input, fields['compiled'])
                if result is not None:
                    return result
            options = {'wait': False} if scoped and phase in ('compile', 'audit') else {}
            return runtime.call(context,cmd,stage_folder,tag,stage_out,science=True,**options)
        def compile_inputs(cohort, cells):
            fields = dict(cohort=cohort, rounds=[cell['m'] for cell in cells])
            if value.get('selected_axis_compile'):
                fields['axes_by_round'] = {str(cell['m']): cell['axes'] for cell in cells}
            return fields

        def compile_stage(tag, cohort, cells):
            return call('compile', tag, **compile_inputs(cohort, cells))

        def adaptive_prices():
            import fcntl
            from .pr_candidate_completion import PreparationWait, Held
            from .pf_saved_prices import price_indexes
            waves=[wave_root,*earlier_waves]
            def probe(group,q,role):
                leaf=folder/'price_probes'/group['group_id'][:24]/('q%d'%q)
                # The per-family lock is held during plan/owner check and
                # enqueue. If a nonblocking call yields, its original queue
                # marker protects the leaf on the next pass.
                locks=wave_root/'cache'/'adaptive-pf-price-locks';locks.mkdir(parents=True,exist_ok=True)
                with (locks/(group['group_id']+'.lock')).open('a') as lock:
                    fcntl.flock(lock,fcntl.LOCK_EX)
                    leaf.mkdir(parents=True,exist_ok=True);index=leaf/'PRICE_INDEX.json'
                    if not index.exists():
                        from .rpe_h4_price_probe import same_step_time
                        from .pf_pr_rpe_pipeline import candidate_id
                        parent=value['prepared']['pending']['requests'][group['template']]['physical_candidate']
                        weights=value['configuration']['rounds'][group['template']]['structure']['signed_weights']
                        time=same_step_time(parent,q,weights)
                        physical=candidate_id(dict(parent,T=time,q=q,delta=time/q))
                        owner=adaptive_price_owner(waves,leaf,physical)
                        if owner is not None and not any((owner/(tag+'.RESULT.json')).exists() for tag in ('PF_AUDIT','PF_HOLDOUT_AUDIT')):
                            raise PreparationWait('ORIGINAL_PF_PHYSICAL_PRICE_OWNER:'+str(owner))
                        write_shared_json(metadata_cache, index, dict(root=str(root),
                                          locators=price_indexes(waves, settings, live_receipts=live_receipts)))
                    plan=local('probe-plan',stage_folder=leaf,group=group,q=q,metadata_options=['--saved-price-index',str(index)])
                    [req]=plan['prepared']['pending']['requests'];physical=req['physical_candidate']['id']
                    rows=deepcopy(plan['direct_prices']);cells=plan['new_compile_cells']
                    if rows:place_saved_price_inputs(root,workspace,rows)
                    if cells:
                        tag='PF_COMPILE' if role=='calibration' else 'PF_HOLDOUT_COMPILE'
                        audit='PF_AUDIT' if role=='calibration' else 'PF_HOLDOUT_AUDIT'
                        if not any((leaf/(tag+suffix)).exists() for suffix in ('.DISTRIBUTED.json','.STARTED.json','.RETURN.json')):
                            owner=adaptive_price_owner(waves,leaf,physical)
                            if owner is not None:raise PreparationWait('ORIGINAL_PF_PHYSICAL_PRICE_OWNER:'+str(owner))
                        fixed_probe=local('preflight',stage_folder=leaf,stage_value=plan)['source']
                        fields=dict(cohort=role,rounds=[0])
                        if plan.get('selected_axis_compile'):fields['axes_by_round']={'0':cells[0]['axes']}
                        compiled=call('compile',tag,stage_folder=leaf,stage_value=plan,stage_source=fixed_probe,**fields)
                        track_collected_prices(workspace,compiled)
                        rows+=call('audit',audit,stage_folder=leaf,stage_value=plan,stage_source=fixed_probe,compiled=compiled)['prices']
                        publish_pf_locators(workspace,root,rows)
                    if len(rows)!=2 or {r['axis'] for r in rows}!={'X','Y'} or any(r['physical_id']!=physical for r in rows):
                        raise Held('PF_ADAPTIVE_DIRECT_AXIS_PRICE_INCOMPLETE')
                    return dict(q=q,prices=rows,physical_id=physical)
            def freeze(group,observations,q):
                leaf=folder/'price_probes'/group['group_id'][:24]/('q%d'%q)
                return local('probe-freeze',stage_folder=leaf,group=group,observations=observations,q=q)
            def finish(results):
                return local('probe-table',results=results)['prices']
            return run_adaptive_prices(value,folder,probe=probe,freeze=freeze,finish=finish)

        def exploratory_prices(values):
            covered = {(r['m'], r['axis']) for r in values}
            need = {(m, a) for m in value['calibration_rounds'] for a in ('X', 'Y')}
            frozen = None
            if need and need <= covered and not owner_row.get('original_model_hold'):
                try:
                    frozen = local('freeze', prices=values)['model']
                except subprocess.CalledProcessError as error:
                    put(folder/'EXPLORATORY_PRICE_ISSUE.json', dict(stage='PF_MODEL_FREEZE', reason=str(error)))
            return local('exploratory-prices', prices=values, model=frozen)['prices']

        def prices():
            if 'adaptive_groups' in value:return adaptive_prices()
            values=deepcopy(value['direct_prices'])
            cells=[r for r in value['new_compile_cells']if r['role']!='HOLDOUT']
            calibration=[r['m'] for r in cells]
            if calibration:
                saved=saved_for_configuration(spec['pf_completion'],'saved_calibration',value['configuration']['id'])
                compiled=(reuse_calibration(root,workspace,folder,value,calibration,saved) if saved else
                          compile_stage('PF_COMPILE','calibration',cells))
                track_collected_prices(workspace,compiled)
                saved_audit=saved_for_configuration(spec['pf_completion'],'saved_calibration_audit',value['configuration']['id'])
                if saved_audit:
                    prices=saved_audit['prices']
                    expected={(cell['m'],axis) for cell in cells for axis in cell.get('axes',('X','Y'))}
                    if (saved_audit['status']!='AUDIT_PASS' or len(prices)!=len(expected) or
                            {(p['m'],p['axis']) for p in prices}!=expected or
                            any(p['gate']!='C_IMPLEMENTATION_GUARD_PASS' or
                                p['price_evidence']['source']['path']!=compiled['relative']+'/PRICES.json'
                                for p in prices)):
                        raise ValueError('Collected audit does not match the selected calibration')
                    commits=sorted({p['price_evidence']['source']['commit'] for p in prices})
                    subprocess.run(['git','fetch','--no-tags','--no-write-fetch-head',str(root),*commits],cwd=workspace,
                                   check=True,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE)
                    put(folder/'SAVED_CALIBRATION_AUDIT_REUSE.json',saved_audit)
                else:
                    prices=call('audit','PF_AUDIT',compiled=compiled)['prices']
                values+=prices
            if exploratory:
                return exploratory_prices(values)
            frozen=call('freeze','PF_MODEL_FREEZE',prices=values)['model']
            holdout_cells=[r for r in value['new_compile_cells']if r['role']=='HOLDOUT']
            holdout=[r['m'] for r in holdout_cells]
            if holdout:
                recover = getattr(runtime, 'recovered_holdout_prices', None)
                recovered = recover(folder, stage_input_for('compile', **compile_inputs('holdout', holdout_cells))) if recover else None
                if recovered is not None:
                    commits = sorted({row['price_evidence']['source']['commit'] for row in recovered})
                    subprocess.run(['git','fetch','--no-tags','--no-write-fetch-head',str(root),*commits],
                                   cwd=workspace,check=True,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE)
                    return call('finish','PF_FINISH',prices=values+recovered,model=frozen)['prices']
                saved=saved_for_configuration(spec['pf_completion'],'saved_holdout_compile',value['configuration']['id'])
                compiled=(reuse_calibration(root,workspace,folder,value,holdout,saved,phase='holdout') if saved else
                          compile_stage('PF_HOLDOUT_COMPILE','holdout',holdout_cells))
                track_collected_prices(workspace,compiled)
                values+=call('audit','PF_HOLDOUT_AUDIT',compiled=compiled)['prices']
            return call('finish','PF_FINISH',prices=values,model=frozen)['prices']
        original_signal = owner_row.get('original_signal')
        saved_signal = (saved_for_configuration(settings, 'saved_signal', value['configuration']['id'])
                        or original_signal
                        or request.get('independent_saved_signals', {}).get(value['configuration']['id']))
        if original_signal and saved_signal['commit'] == original_signal['commit']:
            saved_signal = original_signal

        def signals():
            if saved_signal:
                reuse_signal(root,workspace,folder,value,saved_signal,waves=(wave_root, *earlier_waves))
                return None
            return call('signal','PF_SIGNALS')

        def available_prices(get_prices):
            from .pr_candidate_completion import Held
            try:
                return get_prices()
            except Held as error:
                if not exploratory or 'adaptive_groups' in value:
                    raise
                put(folder/'EXPLORATORY_PRICE_ISSUE.json', dict(stage='PF_CALIBRATION', reason=str(error)))
                return exploratory_prices(deepcopy(value['direct_prices']))

        if 'adaptive_groups' in value and (deferred or signal_holds or original_calibration or original_audits or owner_row.get('original_model_hold')):
            raise PreparationWait('ORIGINAL_PF_ADAPTIVE_CAMPAIGN_RECONCILIATION_REQUIRED')
        if deferred or signal_holds:
            from .pf_saved_prices import independent_plan
            # Preserve calibration/holdout roles while admitting independently clear work.
            cells = [cell for cell in independent_plan(value,deferred)['new_compile_cells']
                     if cell['role'] != 'HOLDOUT']
            def audits(result):
                from .pr_candidate_completion import Held

                for audit in original_audits:
                    try:
                        target, compiled = stage_original_audit(root, workspace, folder, value, audit)
                        result.extend(call('audit', 'PF_AUDIT', stage_folder=target, compiled=compiled)['prices'])
                    except Held as error:
                        put(folder/'recovered_prices'/audit['compiled']['raw_commit']/'AUDIT_PENDING.json',
                            dict(reason=str(error)))
                if original_calibration:
                    compiled = reuse_calibration(root, workspace, folder, value,
                        original_calibration['rounds'], original_calibration)
                    put(folder/'SAVED_CALIBRATION_REUSE.json', original_calibration)
                    track_collected_prices(workspace, compiled)
                    result.extend(call('audit', 'PF_AUDIT', compiled=compiled)['prices'])
                elif cells:
                    compiled = compile_stage('PF_COMPILE', 'calibration', cells)
                    track_collected_prices(workspace, compiled)
                    result.extend(call('audit', 'PF_AUDIT', compiled=compiled)['prices'])
            can_signal = saved_signal or not signal_holds
            audited = []
            def audit_prices():
                from .pr_candidate_completion import Held
                try:
                    audits(audited)
                except Held as error:
                    put(folder/'EXPLORATORY_PRICE_ISSUE.json', dict(stage='PF_CALIBRATION', reason=str(error)))
                return exploratory_prices(deepcopy(value['direct_prices']) + audited)
            with ThreadPoolExecutor(max_workers=1) as pool:
                signal = pool.submit(signals) if can_signal and (
                    exploratory or value.get('new_signal_means', 0) and not saved_signal) else None
                if exploratory:
                    prices_source = available_prices(audit_prices)
                else:
                    audits(audited)
                saved_signal_result = signal.result() if signal is not None else None
            if exploratory and can_signal:
                registered = local('register', prices=prices_source,
                    registry=str(Path(selected['registry_file']).relative_to(workspace)),
                    binding_view=selected.get('binding_view'))
                registered.update(deferred_price_rounds=deferred, original_audits=original_audits,
                                  audited_independent_prices=audited,
                                  original_owner_directories=sorted({str(folder),
                                      *owner_row.get('original_owner_directories', [])}))
                items.append(registered)
                continue
            commits = {row['price_evidence']['source']['commit'] for row in audited}
            if saved_signal_result:
                commits.add(saved_signal_result['publication'])
            if commits:
                subprocess.run(['git','fetch','--no-tags','--no-write-fetch-head',str(workspace),*sorted(commits)],
                               cwd=root,check=True,capture_output=True)
            items.append(dict(status='PRICE_EVIDENCE_REQUIRED', configuration_id=item['configuration_id'],
                              reason=('Original PF signal owner requires reconciliation' if signal_holds and not can_signal
                                      else 'Outstanding PF price receipts require reconciliation'),
                              deferred_price_rounds=deferred, audited_independent_prices=audited,
                              original_calibration=original_calibration,
                              original_signal_holds=signal_holds, original_audits=original_audits,
                              original_owner_directories=sorted({str(folder),
                                  *owner_row.get('original_owner_directories', [])}),
                              independent_signal=saved_signal_result or saved_signal))
            continue
        if saved_signal:
            signals()
            price_source=available_prices(prices)
        else:
            # The native PF contract has no signal -> calibration dependency.
            with ThreadPoolExecutor(max_workers=2)as pool:
                signal=pool.submit(signals);price=pool.submit(prices)
                signal.result();price_source=available_prices(price.result)
        registered = local('register',prices=price_source,
            registry=str(Path(selected['registry_file']).relative_to(workspace)),
            binding_view=selected.get('binding_view'))
        if scoped:
            registered['original_owner_directories'] = sorted({str(folder), *owner_row['original_owner_directories']})
        items.append(registered)
    # The registry refers to exact output objects. It does not need the
    # unrelated history of a local sparse/partial provider checkout.
    registry_path = Path(selected['registry_file'])
    registry = read(registry_path) if registry_path.exists() else dict(schema='D_PF_EVIDENCE_REGISTRY_V1',configurations={})
    publish_pf_locators(workspace, root, registry, items)
    put(registry_output,registry)
    put(output,dict(response,items=items,registry_file=registry_output))
    _compact_selected_source(workspace, marker, metadata_cache.root)


def terminal_model_prices(parent, config, method, table, model, physical_id):
    """Extend the parent's adopted width-specific affine model without refitting."""
    from .pf_optimizer_connection import AXES
    from .price_model_validation import predict
    from .saved_rpe_cost_catalog import enc, frac

    from .rpe_h4_pf_price_probe import SCOPE, fit, compare
    from .rpe_h4_price_probe import piece_times
    if table.get('scope')==SCOPE:
        if (table.get('configuration_id')!=parent['id'] or model.get('configuration_id')!=parent['id']
                or table.get('qualified_for_candidate') is not False or model.get('long_q_error_bound') is not None):
            raise ValueError('Adaptive terminal PF model is not bound to the parent')
        terminal=config['rounds'][-1];prior=parent['rounds'][-1];q=terminal['q_PF'];width=frac(terminal['actual_delta_pf'])
        times=list(piece_times(dict(T=float(frac(terminal['T'])),q=q),terminal['structure']['signed_weights']))
        matches=[result for result in model['groups'] if result.get('models') and
                 frac(result['group']['actual_step'])==width and result['group']['piece_times_hex']==times and
                 prior['m'] in result['group']['rounds']]
        if len(matches)!=1 or terminal['structure']!=prior['structure'] or q<=prior['q_PF']:
            raise ValueError('No admitted adaptive PF model for the terminal round')
        [result]=matches;observations=result['observations'];fitted=fit(dict(configuration=parent),result['group'],observations[:-1])
        check=compare(fitted,observations[-1]);record=dict(result['history'][-1]);record.pop('model_source')
        if fitted!=result['models'] or check!=record or not check['within']:
            raise ValueError('Adaptive PF independent validation evidence differs')
        prices=[]
        for a in AXES:
            estimate=predict(fitted[a],dict(one=1,q=q))
            if estimate<=0:raise ValueError('Adaptive terminal PF price is nonpositive')
            prices.append(dict(m=terminal['m'],axis=a,physical_id=physical_id,unit_price_RZ=enc(estimate),
                kind='CONDITIONAL_AFFINE_PRICE_REFERENCE',price_evidence=dict(source=table['model'],group_id=result['group']['group_id'],axis=a),
                gate='MODEL_REFERENCE_LONG_Q_UNCERTAINTY_UNKNOWN',q=q,T=terminal['T'],actual_delta_pf=terminal['actual_delta_pf'],model_error_bound_RZ=None))
        return prices

    scope = 'CONDITIONAL_COMPARISON_MODEL_WITH_EXPLICIT_LONG_Q_UNKNOWN'
    kind = 'CONDITIONAL_AFFINE_PRICE_REFERENCE'
    gate = 'MODEL_REFERENCE_LONG_Q_UNCERTAINTY_UNKNOWN'
    exploratory = table.get('scope') == 'EXPLORATORY_CALIBRATION_ONLY'
    if (table.get('scope') not in (scope, 'EXPLORATORY_CALIBRATION_ONLY') or table.get('configuration_id') != parent['id']
            or table.get('qualified_for_candidate') is not False
            or model['configuration_id'] != parent['id'] or model['holdout_refit'] is not False
            or model['long_q_error_bound'] is not None):
        raise ValueError('Terminal PF has no matching adopted long-q model')
    terminal = config['rounds'][-1]
    prior = parent['rounds'][-1]
    width = frac(parent['spec']['delta_pf'])
    q = terminal['q_PF']
    if (terminal['m'] != config['spec']['M'] or terminal['structure'] != prior['structure']
            or frac(terminal['T']) != q * width or frac(terminal['actual_delta_pf']) != width
            or q <= prior['q_PF']):
        raise ValueError('Terminal PF round differs from the adopted model schedule')
    prefix = {(row['m'], row['axis']): row for row in table['axes']}
    holdouts = {row['axis']: row for row in table['holdout']}
    prices = []
    for axis in AXES:
        axis_model = model['models'][axis]
        domain = axis_model['domain']
        evidence = dict(source=table['model'], axis=axis)
        reference = prefix[prior['m'], axis]
        if exploratory:
            if (axis_model['model'] != 'PRICE_LINEAR_FEATURE_MODEL_V1'
                    or axis_model['features'] != ['one', 'q'] or domain['route'] != method
                    or domain['axis'] != axis or domain['profile'] != parent['spec']['profile']):
                raise ValueError('Terminal PF calibration model differs from '+axis)
            estimate = predict(axis_model, dict(one=1, q=q))
            if estimate <= 0:
                raise ValueError('Terminal PF model produced a nonpositive price for '+axis)
            prices.append(dict(m=terminal['m'], axis=axis, physical_id=physical_id,
                unit_price_RZ=enc(estimate), kind='EXPLORATORY_AFFINE_PRICE_REFERENCE',
                price_evidence=evidence, gate='CALIBRATION_ONLY', q=q, T=terminal['T'],
                actual_delta_pf=terminal['actual_delta_pf'], unvalidated_extrapolation=True,
                model_error_bound_RZ=None))
            continue
        holdout = holdouts[axis]
        observed = prefix[model['holdout_round'], axis]
        if (axis_model['model'] != 'PRICE_LINEAR_FEATURE_MODEL_V1'
                or axis_model['features'] != ['one', 'q']
                or domain['route'] != method or domain['axis'] != axis
                or domain['kind'] != 'DIRECT_COMPILED_DETERMINISTIC'
                or domain['profile'] != parent['spec']['profile']
                or reference['kind'] != kind or reference['gate'] != gate
                or reference['price_evidence'] != evidence or reference['q'] != prior['q_PF']
                or frac(reference['actual_delta_pf']) != width
                or holdout['m'] != model['holdout_round'] or holdout['q'] >= q
                or observed['gate'] != 'C_IMPLEMENTATION_GUARD_PASS'
                or observed['price_evidence'] != holdout['receipt']):
            raise ValueError('Terminal PF model, admitted prefix or holdout mismatch for '+axis)
        estimate = predict(axis_model, dict(one=1, q=q))
        if estimate <= 0:
            raise ValueError('Terminal PF model produced a nonpositive price for '+axis)
        prices.append(dict(m=terminal['m'], axis=axis, physical_id=physical_id,
            unit_price_RZ=enc(estimate), kind=kind, price_evidence=evidence, gate=gate,
            q=q, T=terminal['T'], actual_delta_pf=terminal['actual_delta_pf'],
            unvalidated_extrapolation=True, model_error_bound_RZ=None))
    return prices


def complete_terminal_prices(root, runtime, parent_entries, *, stop_requested, on_ready, selected=None):
    """Register 14-round evidence using the same price rule as the admitted parent."""
    from concurrent.futures import ThreadPoolExecutor, as_completed
    from hashlib import sha256
    from .pf_optimizer_connection import AXES, physical_ids
    from .pr_candidate_completion import Held
    from .rpe_release_registry import write

    if selected is None:
        selected = runtime.settings.get('pf_terminal_price_leaves', {})
    state_path = runtime.executor.run_dir/'pf_auto'/'TERMINAL_PRICES.json'
    states = read(state_path) if state_path.is_file() else {}

    def fixed(root, loc):
        raw = subprocess.check_output(['git','show',loc['commit']+':'+loc['path']],cwd=root,stderr=subprocess.PIPE)
        value = json.loads(raw)
        for key in loc.get('selector', ()):
            value = value[key]
        return value

    def run(parent_id, leaf):
        workspace = Path(leaf['workspace']).resolve()
        if not workspace.is_relative_to(runtime.executor.run_dir.resolve()):
            raise ValueError('Terminal PF workspace leaves the current run')
        from .rpe_worker_storage import restore_provider_source
        restore_provider_source(workspace)
        folder = workspace/leaf['relative_output']
        cfg = fixed(workspace, leaf['configuration'])
        parent_entry = parent_entries[parent_id]
        parent = fixed(root, parent_entry['configuration'])
        if (parent['id'] != parent_id or cfg['spec']['M'] != 13
                or dict(cfg['spec'], M=12) != parent['spec']):
            raise ValueError('Terminal PF scope differs from the admitted parent')
        ids = physical_ids(root if leaf.get('terminal_reference') else workspace, cfg)
        if ids[13] != leaf['physical_id'] or {m:ids[m] for m in range(13)} != physical_ids(root, parent):
            raise ValueError('Terminal PF physical schedule differs from its fixed receipt')
        parent_table = fixed(root, parent_entry['prices'])
        axes = parent_table['axes']
        if ({(x['m'],x['axis']) for x in axes if ids[x['m']]==x['physical_id']}
                != {(m,axis) for m in range(13) for axis in AXES} or len(axes)!=26):
            raise ValueError('Terminal PF needs 26 matching prefix prices')
        if stop_requested():
            return dict(status='WAITING_STOP')
        plan_path = folder/'PLAN.json'
        if sha256(plan_path.read_bytes()).hexdigest() != leaf['plan_sha256']:
            raise ValueError('Terminal PF plan changed')
        if read(plan_path)['configuration'] != cfg:
            raise ValueError('Terminal PF plan differs from the fixed configuration')
        if leaf['entry']['price_scope'] != parent_table.get('scope'):
            raise ValueError('Terminal PF price scope differs from the admitted parent')
        if not parent_table.get('model'):
            raise ValueError('Terminal PF requires the adopted parent price model')
        model = fixed(root, parent_table['model'])
        prices = terminal_model_prices(parent, cfg, parent_entry['method'], parent_table, model, ids[13])
        for row in axes:
            if 'configuration_id' in row:
                row['configuration_id'] = cfg['id']
        out = folder/'AXIS_PRICES_MODEL.json'
        table = dict(parent_table, configuration_id=cfg['id'], axes=axes+prices)
        if out.exists():
            if read(out) != table:
                raise ValueError('Previously registered terminal PF price table differs')
        else:
            put(out, table)
        relative = str(out.relative_to(workspace))
        git(workspace, 'add', '--sparse', '--', relative)
        if git(workspace,'diff','--cached','--name-only','--',relative):
            git(workspace,'commit','-m','Record PF terminal prices from the adopted parent model','--',relative)
        tip=git(workspace,'log','-1','--format=%H','--',relative)
        subprocess.run(['git','fetch','--no-tags','--no-write-fetch-head',str(workspace),
                        tip+':refs/rpe-preparation/pf-terminal/'+cfg['id']],
                       cwd=root,check=True,capture_output=True)
        entry=dict(leaf['entry'], prices=dict(commit=tip,path=relative))
        return dict(status='READY', configuration_id=cfg['id'], entry=entry, parent_prices=parent_entry['prices'],
                    verified_terminal_axes=dict(m=13, physical_id=ids[13], axes=list(AXES)))

    def process(item):
        parent_id, leaf = item
        try:
            return parent_id, run(parent_id, leaf)
        except (Held, ValueError, KeyError, OSError, subprocess.CalledProcessError) as error:
            return parent_id, dict(status='WAITING', reason=str(error))

    pending = []
    for key, leaf in selected.items():
        parent_entry = parent_entries.get(key, {})
        if not parent_entry.get('prices'):
            continue
        previous = states.get(key, {})
        locs = {field:parent_entry.get(field) for field in ('configuration','signal_packet')}
        if (previous.get('status') == 'READY' and previous.get('parent_prices') == parent_entry['prices']
                and previous['entry'].get('horizon_parent') == locs):
            on_ready(previous['configuration_id'], previous['entry'])
        else:
            # Older receipts lack the parent table locator. Recreate its checked
            # model quote against the immutable output before attaching it.
            pending.append((key, leaf))
    if not pending:
        return
    with ThreadPoolExecutor(max_workers=len(pending),thread_name_prefix='pf-terminal-prices') as pool:
        for future in as_completed(pool.submit(process,item) for item in pending):
            parent_id, state = future.result()
            prior = states.get(parent_id, {})
            if state['status'] != 'READY':
                if prior.get('status') == 'READY':
                    state['previous_adoption'] = prior
                elif 'previous_adoption' in prior:
                    state['previous_adoption'] = prior['previous_adoption']
            states[parent_id] = state
            write(state_path,states)
            if state['status']=='READY':
                on_ready(state['configuration_id'], state['entry'])
