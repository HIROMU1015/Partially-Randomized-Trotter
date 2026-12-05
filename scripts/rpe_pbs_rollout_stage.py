"""Package and place an exact sparse common transport release, not scientific SOURCE."""
import hashlib
from pathlib import Path, PurePosixPath
import shutil
import subprocess

from rpe_pbs_file_assignment import encode, runtime_inputs

PATTERNS = ('/src/','/scripts/','/tools/','/configs/','/schemas/','/pyproject.toml',
            '/requirements.txt','/requirements-gpu.txt','/AGENTS.md','/PROJECT_MAP.md')


def file_sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def build_runtime_pack(pack, repository, source, *, git_inputs=(), extra_files=()):
    """Pack a fixed sparse checkout and the Git objects it explicitly reads."""
    selected = {p.strip('/').encode() for p in PATTERNS}
    extras = set()
    for value in extra_files:
        path = PurePosixPath(value)
        if not path.parts or path.is_absolute() or '..' in path.parts or str(path) != value:
            raise ValueError('Expected a fixed repository-relative runtime file')
        extras.add(value.encode())
    patterns = (*PATTERNS, *('/'+name.decode() for name in sorted(extras)))

    def git(*args):
        return subprocess.check_output(['git','-C',str(repository),*args],text=True).strip()

    if git('rev-parse',source+'^{commit}') != source:
        raise ValueError('Expected the exact transport commit')
    objects = {source,git('rev-parse',source+'^{tree}')}
    for path in extras:
        if git('cat-file', '-t', f'{source}:{path.decode()}') != 'blob':
            raise ValueError('Expected a fixed runtime file: '+path.decode())
    tree = subprocess.check_output(['git','-C',str(repository),'ls-tree','-r','-t','-z',source])
    for line in tree.rstrip(b'\0').split(b'\0'):
        if not line:
            continue
        meta,path = line.split(b'\t',1)
        _,kind,oid = meta.split()
        if kind == b'tree' or path.split(b'/')[0] in selected or path in extras:
            objects.add(oid.decode())
    historical = {}
    for locator in git_inputs:
        commit = locator['commit']
        path = PurePosixPath(locator['path'])
        if (path.is_absolute() or '..' in path.parts or not path.parts
                or git('rev-parse', commit+'^{commit}') != commit):
            raise ValueError('Expected a fixed source Git blob')
        blob = git('rev-parse', f'{commit}:{path}')
        if git('cat-file', '-t', blob) != 'blob':
            raise ValueError('Expected a Git blob: '+str(path))
        historical[f'{commit}:{path}'] = blob
        objects.update((commit, git('rev-parse', commit+'^{tree}'), blob))
        for parent in path.parents:
            if parent.parts:
                objects.add(git('rev-parse', f'{commit}:{parent}'))
    with pack.open('xb') as stream:
        subprocess.run(['git','-C',str(repository),'pack-objects','--stdout'],
                       input=('\n'.join(sorted(objects))+'\n').encode(),stdout=stream,check=True)
    manifest = dict(head=source, patterns=patterns, sha256=file_sha(pack))
    if historical:
        manifest['git_inputs'] = historical
    return manifest


def build_payload(directory, repository, update, launcher=None, *, git_inputs=(), extra_files=()):
    """Build the release from Git objects, using independent fixed adapter files."""
    directory, repository = Path(directory), Path(repository)
    fixed_files, fixed_inputs = runtime_inputs(update)
    manifest = build_runtime_pack(directory/'runtime.pack', repository, update['worker_source'],
                                  git_inputs=(*fixed_inputs, *git_inputs),
                                  extra_files=(*fixed_files, *extra_files))
    manifest['target'] = update['worker_root']
    if adapter := update.get('q3_storage_adapter'):
        binding = adapter['adapter_manifest']
        manifest['q3_adapter'] = build_runtime_pack(directory/'q3-adapter.pack', repository, binding['commit'],
                                                   extra_files=binding['files'])
        manifest['q3_adapter']['target'] = adapter['adapter_root']
    if binding := update.get('launcher'):
        if launcher is None or file_sha(launcher) != binding['sha256']:
            raise ValueError('Supply the exact fixed launcher file')
        shutil.copy2(launcher,directory/'launcher.pyz')
        manifest['launcher']=binding
    elif launcher is not None:
        raise ValueError('Launcher must be part of the fixed release update')
    (directory/'RUNTIME.json').write_bytes(encode(manifest))
    (directory/'UPDATE.json').write_bytes(encode(update))
    return manifest


# This is sent as an inline compute-node command. The login node does not
# expand Git packs, inspect payload contents or execute this code.
STAGE = r"""
import hashlib,json,os,socket,subprocess,sys,tempfile,shutil,fcntl
from pathlib import Path
directory,release_file,expected,expected_manifest,job,node=sys.argv[1:]
if (os.environ.get('PBS_JOBID')!=job or socket.gethostname().split('.')[0].lower()!=node.split('.')[0].lower()
        or node.split('.')[0].lower() not in {n.split('.')[0].lower() for n in Path(os.environ['PBS_NODEFILE']).read_text().split()}):
    raise ValueError('Stage must execute inside the selected PBS allocation')
directory,release_file=Path(directory),Path(release_file)
update=json.loads((directory/'UPDATE.json').read_bytes())
manifest=json.loads((directory/'RUNTIME.json').read_bytes())
if update!=json.loads(expected) or manifest!=json.loads(expected_manifest) or manifest['head']!=update['worker_source'] or manifest['target']!=update['worker_root'] or manifest.get('launcher')!=update.get('launcher'):
    raise ValueError('Staged transport binding differs')
def sha(path):
    with path.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
def git(path,*args,**kw):
    return subprocess.check_output(['git','-c','gc.autoDetach=false','-c','maintenance.auto=false','-C',str(path),*args],stderr=subprocess.PIPE,**kw)
def verify(path,binding,*,required=(),hashes=None):
    if (path.resolve()!=path or Path(git(path,'rev-parse','--show-toplevel').decode().strip())!=path
            or git(path,'rev-parse','HEAD').decode().strip()!=binding['head']
            or git(path,'diff','--name-only',binding['head'],'--')):
        raise ValueError('Fixed transport runtime differs')
    for name in required:
        if not (path/name).is_file():
            raise ValueError('Fixed runtime dependency is missing: '+name)
    for name, expected_sha in (hashes or {}).items():
        if sha(path/name)!=expected_sha:
            raise ValueError('Fixed Q3 adapter dependency differs: '+name)
    for expression, blob in binding.get('git_inputs', {}).items():
        if git(path,'rev-parse',expression).decode().strip()!=blob or git(path,'cat-file','-t',blob)!=b'blob\n':
            raise ValueError('Fixed historical Git input differs: '+expression)
def stage(archive,binding,**checks):
    if sha(archive)!=binding['sha256']:raise ValueError('Staged runtime pack differs')
    target=Path(binding['target'])
    target.parent.mkdir(parents=True,exist_ok=True)
    with (target.parent/('.'+target.name+'.stage.lock')).open('a+b') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not target.exists():
            with tempfile.TemporaryDirectory(prefix='.runtime-stage-',dir=target.parent) as tmp:
                view=Path(tmp)/'view';view.mkdir()
                git(view,'init','-q')
                with archive.open('rb') as pack:git(view,'index-pack','--stdin',stdin=pack)
                shallow={binding['head'], *(key.split(':',1)[0] for key in binding.get('git_inputs',{}))}
                (view/'.git/shallow').write_text(''.join(commit+'\n' for commit in sorted(shallow)))
                git(view,'sparse-checkout','set','--no-cone',*binding['patterns'])
                git(view,'checkout','--detach',binding['head'])
                verify(view,binding,**checks)
                view.rename(target)
        verify(target,binding,**checks)
    return target
adapter=update.get('q3_storage_adapter')
adapter_binding=manifest.get('q3_adapter')
if adapter is not None:
    if (not adapter_binding or adapter_binding['head']!=adapter['adapter_manifest']['commit']
            or adapter_binding['target']!=adapter['adapter_root']):
        raise ValueError('Staged Q3 adapter binding differs')
    stage(directory/'q3-adapter.pack',adapter_binding,hashes=adapter['adapter_manifest']['files'])
elif adapter_binding is not None:
    raise ValueError('Unexpected Q3 adapter in staged release')
required=['scripts/rpe_pbs_file_assignment.py',*update.get('runtime_inputs',{}).get('extra_files',[])]
target=stage(directory/'runtime.pack',manifest,required=required)
def publish(source,target,digest):
    target.parent.mkdir(parents=True,exist_ok=True)
    if sha(source)!=digest:raise ValueError('Staged fixed file differs')
    if not target.exists():
        # Copy to the target filesystem, then publish once via hardlink.
        with tempfile.TemporaryDirectory(dir=target.parent,prefix='.fixed-stage-') as tmp:
            file=Path(tmp)/'payload'
            shutil.copy2(source,file)
            with file.open('rb') as stream:os.fsync(stream.fileno())
            try:os.link(file,target)
            except FileExistsError:pass
    if target.is_symlink() or sha(target)!=digest:raise ValueError('Existing fixed file differs: '+str(target))
if update.get('launcher'):
    binding=update['launcher']
    publish(directory/'launcher.pyz',Path(binding['path']),binding['sha256'])
publish(directory/'UPDATE.json',release_file,sha(directory/'UPDATE.json'))
print(json.dumps(dict(status='STAGED',source=manifest['head'],path=str(target),job=job)))
"""


# The private incoming directory belongs only to this invocation. Clean it
# from the staging process itself (also on a confirmed placement failure),
# rather than opening another SSH connection or assuming a lost reply ended it.
STAGE_AND_CLEAN = r"""
import os,re,shutil,socket,sys
from pathlib import Path
_incoming=Path(sys.argv[1])
_release=Path(sys.argv[2])
_job,_node=sys.argv[-2:]
if (os.environ.get('PBS_JOBID')!=_job
        or socket.gethostname().split('.')[0].lower()!=_node.split('.')[0].lower()
        or _node.split('.')[0].lower() not in {n.split('.')[0].lower() for n in Path(os.environ['PBS_NODEFILE']).read_text().split()}):
    raise ValueError('Stage must execute inside the selected PBS allocation')
if (_incoming.parent!=_release.parent or not re.fullmatch(r'\.rollout-stage-[0-9a-f]{32}',_incoming.name)
        or _incoming.resolve()!=_incoming or not _incoming.is_dir()):
    raise ValueError('Expected this rollout private incoming directory')
try:
    exec(compile("""+repr(STAGE)+r""",'<rollout-stage>','exec'))
finally:
    try:
        shutil.rmtree(_incoming)
    except OSError as error:
        print('Private stage cleanup requires reconciliation: '+str(_incoming)+': '+str(error),file=sys.stderr)
"""
