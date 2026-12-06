"""Synthetic, filesystem-only checks of the PBS storage re-review changes."""
import json
import fcntl
import os
from pathlib import Path
import subprocess
import time
from unittest.mock import patch

import pytest
from trottertracks import rpe_worker_storage as S
from trottertracks.rpe_pbs_paths import worker_git_environment, reap_worker_zombies
import run_rpe_pbs_storage_worker as launcher

GIB = 1024**3


def test_active_shared_metadata_compacts_exact_pack_union(tmp_path):
    root = tmp_path/'molecules/H4/cache/preparation-metadata'
    repo = root/'fixed/objects.git'
    repo.parent.mkdir(parents=True)
    subprocess.run(['git','init','-q','--bare',str(repo)],check=True)
    def git(*args, **kw):
        return subprocess.check_output(['git','-C',str(repo),*args],**kw)
    shared = git('hash-object','-w','--stdin',input=b'fixed payload'*32768).strip()
    pack = repo/'objects/pack'
    import hashlib
    for n in range(16):
        unique = git('hash-object','-w','--stdin',input=hashlib.sha256(str(n).encode()).digest()).strip()
        git('-c','pack.writeReverseIndex=false','pack-objects','--compression=0',
            '--no-reuse-object',str(pack/'pack'), input=shared+b'\n'+unique+b'\n')
    original = S._packed_objects(pack)
    lock = repo.parent/'IMPORT.lock'
    lock.touch()
    with lock.open('r+b') as owner:
        fcntl.flock(owner,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert S._compact_metadata_root(root,tmp_path,(),None,live=True)==0
    original_output=S._maintenance_output
    staged=[]
    before_names={p.name for p in pack.iterdir()}
    def raced(command,**kw):
        if 'pack-objects' in command:
            with lock.open('rb') as owner:
                fcntl.flock(owner,fcntl.LOCK_EX|fcntl.LOCK_NB)
                new=git('hash-object','-w','--stdin',input=b'new import during compaction').strip()
                git('pack-objects',str(pack/'pack'),input=new+b'\n')
        return original_output(command,**kw)
    with patch.object(S,'_maintenance_output',side_effect=raced):
        assert S._compact_metadata_root(root,tmp_path,(),None,live=True)==0
    assert before_names<={p.name for p in pack.iterdir()}
    original=S._packed_objects(pack)
    def output(command,**kw):
        if 'pack-objects' in command:
            # An importer can acquire its ordinary lock during the costly
            # pack build; it is held only at the publication boundary.
            with lock.open('rb') as owner:
                fcntl.flock(owner,fcntl.LOCK_EX|fcntl.LOCK_NB)
            staged.append(True)
        return original_output(command,**kw)
    with patch.object(S,'_exchange_pack_directories',side_effect=AssertionError('live exchange forbidden')), \
         patch.object(S,'_maintenance_output',side_effect=output):
        assert S._compact_metadata_root(root,tmp_path,(),None,live=True)>0
    assert staged
    assert S._packed_objects(pack)==original
    assert len(list(pack.glob('*.pack')))==1
    assert git('cat-file','blob',shared.decode())==b'fixed payload'*32768


def ends(run):
    session = run/'allocations/old'
    session.mkdir(parents=True)
    (session/'SESSION_START.json').write_text(json.dumps({'job_id':'fixture','epoch':1}))
    (session/'SESSION_END.json').write_text(json.dumps({'reason':'WORKER_EXIT','returncode':0,'epoch':2}))


def test_ended_measurement_accepts_exact_abnormal_exit_without_permitting_cleanup(tmp_path):
    run=tmp_path/'run';ends(run)
    session=run/'allocations/old';end=session/'SESSION_END.json'
    end.write_text(json.dumps({'reason':'WORKER_ERROR','returncode':1,'epoch':2}))
    assert S._ended_namespace_generation(run) is None
    assert S._ended_namespace_generation(run,measurement=True) is None
    physical='a'*32
    (session/'PILOT.json').write_text(json.dumps({'token':physical,'managed_host':'pbs-fixture'}))
    (session/'ALLOCATION.json').write_text(json.dumps({'job_id':'fixture'}))
    assert S._ended_namespace_generation(run,measurement=True)
    proof=dict(token='old',physical_token=physical,job_id='fixture',job_state='F',job_name='RPE'+physical[:12])
    (session/'ALLOCATION_END.json').write_text(json.dumps(proof))
    assert S._ended_namespace_generation(run) is None
    assert S._ended_namespace_generation(run,measurement=True)
    end.unlink()
    assert S._ended_namespace_generation(run,measurement=True)
    (session/'ALLOCATION_END.json').write_text(json.dumps(dict(proof,job_id='other')))
    assert S._ended_namespace_generation(run,measurement=True) is None


def test_ended_controller_pack_subset_preserves_keep_and_linked_pack(tmp_path):
    import hashlib
    repo=tmp_path/'repo.git'
    subprocess.run(['git','init','--bare','-q',str(repo)],check=True)
    def git(*args,**kw):return subprocess.check_output(['git','-C',str(repo),*args],**kw)
    shared=git('hash-object','-w','--stdin',input=b'shared payload'*10000).strip()
    pack=repo/'objects/pack';hashes=[]
    for n in range(5):
        unique=git('hash-object','-w','--stdin',input=hashlib.sha256(str(n).encode()).digest()).strip()
        name=git('-c','pack.writeReverseIndex=false','pack-objects','--compression=0',
            '--no-reuse-object',str(pack/'pack'),input=shared+b'\n'+unique+b'\n').decode().strip()
        hashes.append('pack-'+name)
    (pack/(hashes[0]+'.keep')).touch()
    os.link(pack/(hashes[1]+'.pack'),tmp_path/'linked.pack')
    protected={p.name:p.stat().st_ino for p in pack.iterdir() if p.stem in hashes[:2]}
    original=S._packed_objects(pack)
    assert S._compact_unkept_controller_packs(pack,tmp_path,tmp_path,before_publish=lambda:False)==0
    assert len(list(pack.glob('*.pack')))==5
    late=tmp_path/'late-linked.pack'
    def add_link():
        if not late.exists():
            os.link(pack/(hashes[2]+'.pack'),late)
        return True
    assert S._compact_unkept_controller_packs(pack,tmp_path,tmp_path,before_publish=add_link)==0
    assert len(list(pack.glob('*.pack')))==5
    assert late.samefile(pack/(hashes[2]+'.pack'))
    late.unlink()
    assert S._compact_unkept_controller_packs(pack,tmp_path,tmp_path,before_publish=lambda:True)>0
    assert S._packed_objects(pack)==original
    assert len(list(pack.glob('*.pack')))==3
    assert {p.name:p.stat().st_ino for p in pack.iterdir() if p.stem in hashes[:2]}==protected
    assert git('cat-file','blob',shared.decode())==b'shared payload'*10000


def test_ended_controller_compaction_holds_all_part_locks_and_checks_generation(tmp_path,monkeypatch):
    namespace=tmp_path/'molecules/H4'/('a'*20);ends(namespace)
    pack=namespace/'independent-search/.git/objects/pack';pack.mkdir(parents=True)
    parts=[]
    for name in ('one','two'):
        part=namespace/'independent-search/parts'/name;part.mkdir(parents=True)
        (part/'OWNER.lock').touch()
        (part/'STOP_REQUESTED.json').write_text(json.dumps({'reason':'PBS_BLOCK_HANDOFF'}))
        parts.append(part)
    local=tmp_path/'local';local.mkdir();scratch=tmp_path/'scratch';scratch.mkdir()
    monkeypatch.setenv('PBS_JOBFS',str(local))
    monkeypatch.setattr(S,'_local_storage_roots',lambda roots:True)
    calls=[]
    def compact(directory,scratch_root,local_root,*,before_publish):
        calls.append(directory)
        assert local_root==local
        for part in parts:
            with (part/'OWNER.lock').open('rb') as owner:
                with pytest.raises(BlockingIOError):
                    fcntl.flock(owner,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert before_publish()
        (namespace/'allocations/new').mkdir()
        assert not before_publish()
        return 0
    monkeypatch.setattr(S,'_compact_unkept_controller_packs',compact)
    with (parts[1]/'OWNER.lock').open('rb') as owner:
        fcntl.flock(owner,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert S._compact_ended_controller_packs(namespace,scratch,())==0
    assert not calls
    assert S._compact_ended_controller_packs(namespace,scratch,())==0
    assert calls==[pack]


def test_impossible_proactive_watermark_preserves_dp_cache_until_actual_pressure(tmp_path,monkeypatch):
    molecule=tmp_path/'molecules/H4';active=molecule/('a'*20)
    spool=active/'independent-search/parts/p/worker';spool.mkdir(parents=True)
    cache=molecule/'cache/dp';cache.mkdir(parents=True)
    bundle_index=spool.parent/'preparation/BUNDLE_CACHE.jsonl'
    bundle_index.parent.mkdir();bundle_index.touch()
    control=tmp_path/'control';control.mkdir()
    policy=dict(roots=[str(molecule)],limit_bytes=100*GIB,sample_path=str(control/'usage.json'),
                cleanup_on_completion=True,reclaim_start_bytes=40*GIB,reclaim_target_bytes=35*GIB)
    measured=dict(reason=None,used_bytes=60*GIB,limit_bytes=100*GIB,reclaim_pending=True,
                  reclaim_start_bytes=40*GIB,reclaim_target_bytes=35*GIB,reclaim_watermarks_explicit=True)
    monkeypatch.setattr(S,'_compact_metadata_root',lambda *a,**kw:0)
    monkeypatch.setattr(S,'_reconcile_transferred_workspaces',lambda *a,**kw:dict(status='CHECKED',copied_files=0,shared_files=0,shared_bytes=0))
    monkeypatch.setattr(S,'share_independent_q3_copies',lambda *a,**kw:dict(files=0,bytes=0))
    monkeypatch.setattr(S,'_reclaim',lambda spools,roots,used,goal,**kw:(used,0))
    monkeypatch.setattr(S,'_share_transferred_git_packs',lambda *a,**kw:0)
    monkeypatch.setattr(S,'_used_bytes',lambda *a,**kw:GIB)
    calls=[]
    from trottertracks import rpe_pbs_delivery_retention as delivery
    archives=[]
    monkeypatch.setattr(delivery,'compact',lambda part,**kw:archives.append(part) or {'net_bytes':0})
    class Cache:
        def __init__(self,path):self.last_evicted_bytes=GIB
        def reclaim(self,target):calls.append(target);return 1
    monkeypatch.setattr(S,'PrefixStore',Cache)
    kwargs=dict(spools=[spool],pbs_runs=str(molecule),active_namespace=active)
    assert S.reclaim_from_measurement(policy,measured,**kwargs)['evicted_prefix_checkpoints']==0
    assert not calls
    assert S.reclaim_from_measurement(policy,measured,**kwargs)['evicted_prefix_checkpoints']==0
    assert archives==[spool.parent]  # no repeated zero-saving active scans
    # A backwards wall-clock adjustment must not prolong the fallback
    # cooldown. The original same-boot monotonic stamp is authoritative.
    marker=control/'STORAGE_ACTIVE_RECONCILE.json'
    record=json.loads(marker.read_bytes())
    record.update(epoch=100000,maintenance_clock=dict(clock_id='fixture',monotonic=1,epoch=100000))
    marker.write_text(json.dumps(record))
    monkeypatch.setattr(S,'stamp',lambda:dict(clock_id='fixture',monotonic=2000,epoch=1000))
    assert S.reclaim_from_measurement(policy,measured,**kwargs)['evicted_prefix_checkpoints']==0
    assert archives==[spool.parent,spool.parent]
    assert S.reclaim_from_measurement(policy,dict(measured,used_bytes=95*GIB),**kwargs)['evicted_prefix_checkpoints']==1
    assert len(calls)==1
    assert archives==[spool.parent,spool.parent,spool.parent]  # real admission pressure still permits work


def test_ended_subtotal_reuse_has_generation_and_time_bounds(tmp_path, monkeypatch):
    molecule = tmp_path/'molecules/H4'
    old, active = molecule/('a'*20), molecule/('b'*20)
    ends(old)
    active.mkdir()
    (old/'payload').write_bytes(b'x'*4096)
    os.link(old/'payload',active/'shared')
    (active/'new').write_bytes(b'y'*4096)
    sample = tmp_path/'usage.json'
    policy = dict(limit_bytes=100*GIB,roots=[str(molecule)],sample_path=str(sample),cleanup_on_completion=True)
    identity = S.policy_identity(policy)
    # Real completed baseline; no previous historical estimate.
    sample.write_text(json.dumps(dict(policy=identity,sampled_epoch=time.time(),
        report=dict(used_bytes=4096,accepting_new_jobs=True))))
    scans = []
    actual = S._parallel_used_bytes
    def scan(roots, **kw):
        scans.append((tuple(roots),tuple(kw['excluded_paths'])))
        return actual(roots,**kw)
    monkeypatch.setattr(S,'_parallel_used_bytes',scan)
    def measure():
        seen = {}
        result = S._historical_storage_measure(policy,identity,sample,timeout=10,observations=seen)
        return result,seen
    first, seen = measure()
    assert first is not None and not seen[str(old)]['reused']
    assert len(scans)==2
    second, seen = measure()
    assert second is not None and seen[str(old)]['reused']
    assert len(scans)==3 and scans[-1][1]==(str(old),)
    assert second[0]>=actual([str(molecule)],timeout=10,excluded_paths=(),observations={})
    cache = sample.with_suffix('.ended-runs')/(old.name+'.json')
    record=json.loads(cache.read_bytes())
    record['epoch']-=S.HISTORICAL_STORAGE_RECHECK+1
    cache.write_text(json.dumps(record))
    renewed,seen=measure()
    assert renewed is not None and not seen[str(old)]['reused']
    assert cache.exists() and len(scans)==5
    assert measure()[1][str(old)]['reused'] and len(scans)==6
    (old/'allocations/new').mkdir()
    assert measure()[0] is None  # A new owner invalidates the ended scope.


def test_soft_pressure_uses_reserve_not_soft_watermark(tmp_path,monkeypatch):
    policy = dict(limit_bytes=100*GIB,roots=[str(tmp_path)],reclaim_start_bytes=40*GIB,
                  reclaim_target_bytes=35*GIB)
    record = dict(used_bytes=70*GIB,limit_bytes=100*GIB,filesystem_free_bytes=200*GIB,
        filesystem_min_free_bytes=10*GIB,accepting_new_jobs=True,reason=None,reclaim_pending=True,
        independent_reserve_lease=True,recent_growth_bytes=GIB,measurement_seconds=100)
    monkeypatch.setattr(S,'_independent_free_sample',lambda *args:190*GIB)
    assert S.reusable_low_water_sample(policy,record,60,max_age=600)['used_bytes']==80*GIB
    assert launcher.next_storage_scan_age(dict(report=record),max_age=30,sample_seconds=5,low_water_seconds=600)>30
    monkeypatch.setattr(S,'_independent_free_sample',lambda *args:179*GIB)
    assert S.reusable_low_water_sample(policy,record,60,max_age=600) is None
    monkeypatch.setattr(S,'_independent_free_sample',lambda *args:200*GIB)
    assert S.reusable_low_water_sample(policy,dict(record,recent_growth_bytes=16*GIB),60,max_age=600) is None


def test_optional_history_cleanup_rotates_without_scanning_other_live_run(tmp_path,monkeypatch):
    molecule = tmp_path/'molecules/H4'
    old = [molecule/(x*20) for x in 'abc']
    active, other = molecule/('d'*20),molecule/('e'*20)
    for run in old:
        ends(run)
    all_spools=[]
    for run in [*old,active,other]:
        spool=run/'independent-search/parts/p/worker'
        spool.mkdir(parents=True)
        all_spools.append(spool)
    control=tmp_path/'control'
    control.mkdir()
    policy=dict(roots=[str(molecule)],limit_bytes=100*GIB,sample_path=str(control/'usage.json'),
        cleanup_on_completion=True,reclaim_ended_provider_sources=True)
    measured=dict(reason=None,used_bytes=90*GIB,limit_bytes=100*GIB,reclaim_pending=True,
                  root_subtotals={str(old[0]):{'bytes':GIB},str(old[1]):{'bytes':37*GIB},str(old[2]):{'bytes':9*GIB}})
    # Historical CAS-only parts with no delivery index must reach the
    # ended-part sharing path, but never scan the other live namespace.
    from trottertracks import rpe_pbs_delivery_retention as delivery
    for run in [*old,other]:
        (run/'independent-search/parts/p/distributed/artifacts').mkdir(parents=True)
    scans=[]; closed=[]; delivered=[]
    monkeypatch.setattr(delivery,'compact',lambda part,**kw:delivered.append(part) or {'net_bytes':0})
    monkeypatch.setattr(S,'_compact_metadata_root',lambda *a,**kw:0)
    monkeypatch.setattr(S,'_reconcile_transferred_workspaces',lambda *a,**kw:dict(status='CHECKED',copied_files=0,shared_files=0,shared_bytes=0))
    monkeypatch.setattr(S,'share_independent_q3_copies',lambda *a,**kw:dict(files=0,bytes=0))
    def reclaim(spools,roots,used,goal,**kw):
        scans.append(set(spools))
        return used,0
    def compact(*a,**kw):
        closed.append(kw['namespaces'])
        return 0,0
    monkeypatch.setattr(S,'_reclaim',reclaim)
    monkeypatch.setattr(S,'_share_transferred_git_packs',lambda *a,**kw:0)
    monkeypatch.setattr(S,'_compact_ended_provider_copies',compact)
    for n in range(4):
        S.reclaim_from_measurement(policy,measured,spools=[all_spools[3]],
            pbs_runs=str(molecule),active_namespace=active)
        # Subsequent exact measurements report only the molecule total.
        measured['root_subtotals']={str(molecule):{'bytes':90*GIB}}
    assert closed==[{old[1]},{old[2]},{old[0]}]
    assert scans==[{all_spools[1],all_spools[3]},{all_spools[2]},{all_spools[0]},set()]
    assert delivered==[old[i]/'independent-search/parts/p' for i in (1,2,0)]


def test_git_housekeeping_environment_preserves_other_settings():
    original=dict(GIT_CONFIG_COUNT='1',GIT_CONFIG_KEY_0='core.abbrev',GIT_CONFIG_VALUE_0='12')
    env=worker_git_environment(original)
    assert original['GIT_CONFIG_COUNT']=='1'
    assert env['GIT_CONFIG_COUNT']=='4'
    assert worker_git_environment(env)==env
    assert env['GIT_CONFIG_VALUE_0']=='12'
    assert env['GIT_CONFIG_VALUE_1']=='0'
    assert env['GIT_CONFIG_VALUE_2']=='false'
    assert env['GIT_CONFIG_VALUE_3']=='false'


@pytest.mark.skipif(not Path('/proc/self/task').is_dir(),reason='Linux supervisor only')
def test_zombie_reaper_does_not_take_tracked_child_status():
    tracked=subprocess.Popen(['sh','-c','exit 7'])
    zombie=os.fork()
    if zombie==0:
        os._exit(0)
    try:
        deadline=time.monotonic()+3
        def state(pid):
            return Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()[0]
        while time.monotonic()<deadline and (state(zombie)!='Z' or state(tracked.pid)!='Z'):
            time.sleep(.01)
        assert reap_worker_zombies(exclude={tracked.pid})>=1
        assert tracked.wait()==7
        with pytest.raises(ChildProcessError):
            os.waitpid(zombie,os.WNOHANG)
    finally:
        tracked.wait()
        try:
            os.waitpid(zombie,0)
        except ChildProcessError:
            pass


def test_large_maintenance_input_survives_repeated_wait_timeout():
    """A delayed consumer must receive all stdin, not stall on a partial pipe."""
    import sys
    import threading
    from trottertracks import rpe_worker_storage as storage
    from unittest.mock import patch
    data=b'fixture\n'*(256*1024)
    with patch.object(storage._storage_thread,'stop',threading.Event(),create=True):
        out=storage._maintenance_output([sys.executable,'-c',
            'import time,sys;time.sleep(.6);print(len(sys.stdin.buffer.read()))'],
            input=data,timeout=4)
        assert int(out)==len(data)
        assert storage._maintenance_output([sys.executable,'-c',
            'import time,sys;time.sleep(.3);print(sys.stdin.read())'],
            input='fixture',text=True,timeout=3)=='fixture\n'


def test_large_maintenance_input_remains_cancellable():
    import sys
    import time
    import threading
    import subprocess
    import pytest
    from unittest.mock import patch
    from trottertracks import rpe_worker_storage as storage
    stop=threading.Event()
    timer=threading.Timer(.5,stop.set);timer.start();started=time.monotonic()
    try:
        with patch.object(storage._storage_thread,'stop',stop,create=True):
            with pytest.raises(subprocess.TimeoutExpired):
                storage._maintenance_output([sys.executable,'-c','import time;time.sleep(30)'],
                    input=b'x'*(2*1024**2),timeout=20)
    finally:
        timer.cancel();timer.join()
    assert time.monotonic()-started<5


def test_live_controller_pack_union_keeps_private_objects_without_copying_alternates(tmp_path,monkeypatch):
    from trottertracks.rpe_metadata_bundle import compact_controller_import_packs
    repo=tmp_path/'independent-search';repo.mkdir()
    alternate=tmp_path/'alternate';alternate.mkdir()
    def alt_git(*args,**kw):return subprocess.check_output(['git','-C',str(alternate),*args],stderr=subprocess.PIPE,**kw)
    alt_git('init','-q');shared=alt_git('hash-object','-w','--stdin',input=b'also in the fixed alternate').strip()
    borrowed=alt_git('hash-object','-w','--stdin',input=b'only in the fixed alternate').strip()
    alt_git('pack-objects',str(alternate/'.git/objects/pack/pack'),input=shared+b'\n'+borrowed+b'\n')
    alt_git('prune-packed')
    def git(*args,**kw):return subprocess.check_output(['git','-C',str(repo),*args],stderr=subprocess.PIPE,**kw)
    git('init','-q');pack=repo/'.git/objects/pack'
    (repo/'.git/objects/info/alternates').write_text(str(alternate/'.git/objects')+'\n')
    oids=[];names=[]
    for n in range(12):
        oid=git('hash-object','-w','--stdin',input=bytes([n])*512).strip();oids.append(oid)
        # The unkept private packs include an object also present in the
        # alternate. Native --geometric --local drops this private copy.
        name=git('pack-objects',str(pack/'pack'),input=oid+b'\n'+(shared+b'\n' if n else b'')).strip().decode();names.append(name)
    git('prune-packed')
    keep=pack/('pack-'+names[0]+'.keep');keep.touch()
    original=S._packed_objects(pack)
    assert shared in original and borrowed not in original
    scratch=tmp_path/'scratch';scratch.mkdir()
    monkeypatch.setenv('PBS_JOBFS',str(scratch));monkeypatch.setattr(S,'_local_storage_roots',lambda roots:True)
    monkeypatch.setenv('GIT_ALTERNATE_OBJECT_DIRECTORIES',str(alternate/'.git/objects'))
    with (repo/'.git/rpe-controller-repack.lock').open('a+b') as owner:
        fcntl.flock(owner,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert not compact_controller_import_packs(repo,minimum=4)
        assert len(list(pack.glob('*.pack')))==12
    with (repo/'.git/rpe-controller-import.lock').open('a+b') as importer:
        fcntl.flock(importer,fcntl.LOCK_SH)
        assert not compact_controller_import_packs(repo,minimum=4)
        assert S._packed_objects(pack)==original and len(list(pack.glob('*.pack')))==12
    assert compact_controller_import_packs(repo,minimum=4)
    assert len(list(pack.glob('*.pack')))<12 and keep.is_file()
    assert S._packed_objects(pack)==original
    monkeypatch.delenv('GIT_ALTERNATE_OBJECT_DIRECTORIES');(repo/'.git/objects/info/alternates').unlink()
    assert git('cat-file','blob',shared.decode())==b'also in the fixed alternate'
    for n,oid in enumerate(oids):assert git('cat-file','blob',oid.decode())==bytes([n])*512


def test_ended_legacy_index_shares_native_base_and_preserves_stage(tmp_path):
    src=tmp_path/'src';src.mkdir()
    def git(repo,*args,**kw):return subprocess.check_output(['git','-C',str(repo),'-c','user.name=fixture','-c','user.email=f@example.invalid',*args],stderr=subprocess.PIPE,**kw)
    git(src,'init','-q')
    for n in range(500): (src/f'common-file-{n:04d}.txt').write_text(str(n))
    git(src,'add','.');git(src,'commit','-qm','base');source=git(src,'rev-parse','HEAD').decode().strip()
    bases=[];private=[];cache=tmp_path/'index-cache'
    for n in range(2):
        repo=tmp_path/f'candidate-{n}';git(src,'clone','-q','--no-hardlinks',str(src),str(repo))
        (repo/'generated').write_text(str(n));git(repo,'add','generated');git(repo,'commit','-qm','candidate')
        git(repo,'update-index','--index-version=4');index=repo/'.git/index';old=index.stat().st_size
        expected=git(repo,'ls-files','--stage','-v','-z');head=git(repo,'rev-parse','HEAD')
        amount=S.compact_legacy_provider_index(repo,source,cache,minimum=1)
        assert index.stat().st_size<old//2 and git(repo,'ls-files','--stage','-v','-z')==expected
        assert git(repo,'rev-parse','HEAD')==head and git(repo,'status','--porcelain')==b''
        base,=list((repo/'.git').glob('sharedindex.*'));bases.append(base);private.append(index)
        if n:assert amount>0
    assert bases[0].samefile(bases[1]) and not private[0].samefile(private[1])
    # A dirty staged index must be preserved, not silently rebuilt.
    git(repo,'update-index','--no-split-index');(repo/'generated').write_text('dirty');git(repo,'add','generated')
    original=index.read_bytes();assert S.compact_legacy_provider_index(repo,source,cache,minimum=1)==0
    assert index.read_bytes()==original


def test_soft_watermark_expiry_and_timeout_keep_split_measurement(tmp_path,monkeypatch):
    molecule=tmp_path/'molecules/H4';old=molecule/('a'*20);active=molecule/('b'*20)
    ends(old);active.mkdir()
    (old/'payload').write_bytes(b'x'*4096)
    (active/'current').write_bytes(b'y'*8192)
    sample=tmp_path/'usage.json'
    policy=dict(limit_bytes=100*GIB,roots=[str(molecule)],sample_path=str(sample),
                cleanup_on_completion=True,reclaim_start_bytes=40*GIB,reclaim_target_bytes=35*GIB)
    identity=S.policy_identity(policy)
    def receipt(report):
        sample.write_text(json.dumps(dict(policy=identity,sampled_epoch=time.time(),report=report)))
    healthy=dict(used_bytes=65*GIB,accepting_new_jobs=True,reclaim_pending=True)
    receipt(healthy)
    actual=S._parallel_used_bytes
    scans=[]
    def scan(roots,**kw):
        scans.append((tuple(roots),tuple(kw['excluded_paths'])))
        return actual(roots,**kw)
    monkeypatch.setattr(S,'_parallel_used_bytes',scan)
    def measure():
        return S._historical_storage_measure(policy,identity,sample,timeout=10,observations={})
    assert measure() is not None and len(scans)==2
    cache=sample.with_suffix('.ended-runs')/(old.name+'.json')
    # Force expiry. Pressure at the *soft* watermark must not discard the
    # historical path in favor of a much longer joint walk.
    data=json.loads(cache.read_bytes());data['epoch']-=S.HISTORICAL_STORAGE_RECHECK+1
    cache.write_text(json.dumps(data))
    assert measure() is not None and len(scans)==4
    assert scans[-1]==((str(molecule),),(str(old),))
    receipt(dict(used_bytes=None,accepting_new_jobs=False,reason='STORAGE_USAGE_UNAVAILABLE',
                 measurement_error='TimeoutExpired'))
    # Retry uses the still-valid completed historical measurement, but
    # measures active data again; no offer can be based on the failure alone.
    assert measure() is not None and len(scans)==5
    assert scans[-1]==((str(molecule),),(str(old),))
    receipt(dict(used_bytes=101*GIB,accepting_new_jobs=False,reason='STORAGE_LIMIT_REACHED'))
    assert measure() is None and len(scans)==5  # hard pressure still needs joint measurement
    receipt(dict(used_bytes=None,accepting_new_jobs=False,reason='STORAGE_USAGE_UNAVAILABLE',
                 measurement_error='PermissionError'))
    assert measure() is None and len(scans)==5


def test_long_successful_capacity_scan_does_not_immediately_repeat():
    report=dict(limit_bytes=100*GIB,used_bytes=61*GIB,accepting_new_jobs=True,reason=None,
                independent_reserve_lease=True,reclaim_pending=True,measurement_seconds=356)
    kw=dict(max_age=30,sample_seconds=5,low_water_seconds=600)
    assert launcher.next_storage_scan_age(dict(report=report),**kw)==199
    # The next sweep has the observed duration plus an explicit margin
    # before the same 600-second lease expires.
    assert 199+356+45==600
    assert launcher.next_storage_scan_age(dict(report=dict(report,used_bytes=95*GIB)),**kw)==20
