import base64
from collections import Counter
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace
from unittest.mock import patch
import pytest

from trottertracks.rpe_q3_timing import compact_queue_reasons, read_lines
from trottertracks.rpe_worker_storage import compact_provider_source, restore_provider_source
from trottertracks.rpe_preparation_artifacts import ArtifactCache
from trottertracks.rpe_pbs import PbsManager
from rpe_romutail_retention import compact_readonly_pbs_replies, deduplicate_old_artifacts, archive_old_logs


def test_queue_delta_is_lossless_across_resume(tmp_path):
    initial = {f'job-{i}': 'WAIT' for i in range(1000)}
    changed = dict(initial, **{'job-1': 'READY'}); del changed['job-2']
    def row(inv, reasons, previous=None):
        return dict(event='QUEUE_WAIT_STATE', invocation=inv, **compact_queue_reasons(reasons, previous))
    events = [row('first', initial), row('first', changed, initial), row('first', changed, changed),
              row('second', initial)]
    log = tmp_path/'PROGRESS.jsonl'
    log.write_text(''.join(json.dumps(event)+'\n' for event in events))
    restored = read_lines(log)
    assert [x['reasons'] for x in restored] == [initial,changed,changed,initial]
    assert restored[1]['reason_counts'] == Counter(changed.values())
    assert len(json.dumps(events[2])) < len(json.dumps(events[0]))/20


def test_provider_retains_unique_source_and_evidence(tmp_path):
    root = tmp_path/'provider_workspace'; root.mkdir()
    def git(*args):
        return subprocess.check_output(['git',*args],cwd=root,stderr=subprocess.PIPE,text=True).strip()
    git('init'); git('config','user.name','test'); git('config','user.email','test@example.invalid')
    for path in ('src/base.py','scripts/changed.py','docs/archive/old.md','docs/research/raw.json'):
        target=root/path; target.parent.mkdir(parents=True,exist_ok=True);target.write_text(path)
    git('add','.'); git('commit','-m','base');source=git('rev-parse','HEAD')
    (root/'scripts/changed.py').write_text('local work')
    (root/'src/local.py').write_text('not tracked')
    assert compact_provider_source(root,source)>0
    assert not (root/'src/base.py').exists()
    assert not (root/'docs/archive/old.md').exists()
    assert (root/'scripts/changed.py').read_text()=='local work'
    assert (root/'src/local.py').read_text()=='not tracked'
    assert (root/'docs/research/raw.json').read_text()=='docs/research/raw.json'
    restore_provider_source(root)
    assert (root/'src/base.py').read_text()=='src/base.py'
    assert (root/'docs/archive/old.md').read_text()=='docs/archive/old.md'
    assert not (tmp_path/'RETAINED_PROVIDER_SOURCE.json').exists()


@pytest.mark.parametrize('periodic', [False, True])
def test_published_independent_pf_removes_only_fixed_tree_copies(tmp_path, monkeypatch, periodic):
    from trottertracks.pf_distributed_preparation import reconcile_published_pf_workspaces
    from trottertracks.pf_optimizer_connection import complete_selected

    source = tmp_path/'source'
    source.mkdir()
    def git(root, *args):
        return subprocess.check_output(['git', *args], cwd=root, stderr=subprocess.PIPE).decode().strip()
    git(source, 'init')
    (source/'src').mkdir()
    (source/'src/base.py').write_text('fixed')
    git(source, 'add', 'src')
    git(source, '-c', 'user.name=test', '-c', 'user.email=test@example.invalid', 'commit', '-m', 'fixed')
    commit = git(source, 'rev-parse', 'HEAD')
    tree = git(source, 'rev-parse', 'HEAD:src')
    part = tmp_path/'part'
    run = part/'pf_auto/candidates/candidate/pf_auto/pf_completion'
    run.mkdir(parents=True)
    workspace = run/'provider_workspace'
    git(source, 'clone', '--shared', str(source), str(workspace))
    path = Path(tree[:2])/tree[2:]
    copy = workspace/'.git/objects'/path
    copy.parent.mkdir()
    copy.write_bytes((source/'.git/objects'/path).read_bytes())
    copy.chmod(0o444)
    (workspace/'src/unique.py').write_text('candidate data')
    git(workspace, 'add', 'src')
    unique = git(workspace, 'write-tree')
    (run/'PROVIDER_SOURCE.json').write_text(json.dumps({'root': str(source), 'source': commit}))
    response = run/'RESPONSE.json'
    spec = dict(science_approved=True, methods=['FULL_PF'], pf_completion=dict(
        selected=[{'configuration_body': {'id': 'candidate'}}], output_root='out', registry_file='registry'))
    monkeypatch.setenv('RPE_PBS_INDEPENDENT_PREPARATION', '1')
    def finish(status):
        response.write_text(json.dumps({'items': [{'status': status}]}))
        if periodic:
            policy = dict(limit_bytes=1, roots=[str(part)], sample_path=str(part/'USAGE.json'))
            reconcile_published_pf_workspaces([part], policy, lambda: False)
            return json.loads(response.read_bytes())
        return complete_selected(source, spec, run.parent, stage_executor=object())['response']
    finish('PRICE_EVIDENCE_REQUIRED')
    assert copy.is_file()
    result = finish('READY_FOR_SAME_OPTIMIZER')
    assert result['items'][0]['status'] == 'READY_FOR_SAME_OPTIMIZER'
    assert not copy.exists()
    assert not (workspace/'src/base.py').exists()
    assert git(workspace, 'cat-file', '-t', tree) == 'tree'
    assert git(workspace, 'cat-file', '-t', unique) == 'tree'
    assert (workspace/'src/unique.py').read_text() == 'candidate data'
    assert json.loads((run/'PROVIDER_TREE_CLEANUP.json').read_text())['removed_files'] == 1
    finish('READY_FOR_SAME_OPTIMIZER')
    restore_provider_source(workspace)
    assert (workspace/'src/base.py').read_text() == 'fixed'


def test_pf_indexes_and_restore_layouts_share_only_identical_bytes(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from trottertracks.rpe_worker_storage import write_shared_json

    cache = ArtifactCache(tmp_path/'cache')
    owners = [tmp_path/name for name in ('first', 'second')]
    index = {'locators': ['価格']}
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(lambda owner: write_shared_json(cache, owner/'SAVED_PRICE_INDEX.json', index), owners))
    first, second = (owner/'SAVED_PRICE_INDEX.json' for owner in owners)
    expected = (json.dumps(index, ensure_ascii=False, indent=2)+'\n').encode()
    assert first.samefile(second) and first.read_bytes() == expected
    assert not first.stat().st_mode & 0o222

    a,b = (owner/'provider_workspace' for owner in owners)
    a.mkdir()
    def git(*args, cwd=a):
        return subprocess.check_output(['git', *args], cwd=cwd, text=True, stderr=subprocess.PIPE).strip()
    git('init')
    (a/'src').mkdir()
    tracked = a/'src/試験'
    tracked.write_text('fixed source')
    git('add','src')
    git('-c','user.name=test','-c','user.email=test@example.invalid','commit','-m','artificial')
    source = git('rev-parse','HEAD')
    git('clone','--local',str(a),str(b))
    for workspace in (a,b):
        assert compact_provider_source(workspace, source, metadata_cache=cache) > 0
    left, right = (owner/'RETAINED_PROVIDER_SOURCE.json' for owner in owners)
    assert left.samefile(right)
    original = right.read_bytes()
    assert original == (json.dumps(json.loads(original), indent=2)+'\n').encode()
    # Another compaction updates the mode of one owner only.
    tracked.write_text('fixed source')
    tracked.chmod(0o600)
    assert compact_provider_source(a, source, metadata_cache=cache) > 0
    assert not left.samefile(right) and right.read_bytes() == original
    for workspace in (a,b):
        restore_provider_source(workspace)
        assert (workspace/'src/試験').read_text() == 'fixed source'
    assert tracked.stat().st_mode & 0o777 == 0o600


def test_prior_cache_shares_verified_content(tmp_path):
    old=ArtifactCache(tmp_path/'old'); raw=b'input data'; sha=hashlib.sha256(raw).hexdigest()
    old.put({sha:base64.b64encode(raw).decode()})
    current=ArtifactCache(tmp_path/'new',prior_roots=[old.root]); assert current.missing([sha])==[]
    assert current.path(sha).samefile(old.path(sha))
    assert current.get([sha])==old.get([sha])
    assert current.missing(['a'*64])==['a'*64]


def test_pbs_readonly_response_replayed_without_duplicate_body(tmp_path):
    manager=PbsManager.__new__(PbsManager);manager.directory=tmp_path
    token='token'; manager.state={'allocations':{token:{'spec':{'profile':{'host_id':'pbs'}}}}};manager.allocations=[]
    cache=ArtifactCache(tmp_path/'cas'); raw=b'abc'*10000; sha=hashlib.sha256(raw).hexdigest();cache.put({sha:base64.b64encode(raw).decode()})
    calls=[]
    def rpc(endpoint,payload):
        calls.append(endpoint);return dict(blobs=cache.get(payload['hashes']))
    manager.executor=SimpleNamespace(rpc=rpc,artifact_cache=cache)
    request=dict(endpoint='/v1/artifacts/get',request_id='one',payload=dict(host_id='pbs',hashes=[sha]))
    result=manager._dispatch(token,request)
    assert manager._dispatch(token,request)==result and len(calls)==1
    assert not (tmp_path/'responses'/token/'one.json').exists()
    assert (tmp_path/'responses-replay'/token/'one.json').stat().st_size<1000
    from pytest import raises
    with raises(ValueError,match='changed content'):
        manager._dispatch(token,dict(request,payload=dict(host_id='pbs',hashes=[])))


def stopped_run(state, name):
    run=state.parent/name;run.mkdir(); (run/'LAUNCH.json').write_text('{"invocation_id":"sample"}'); (run/'EXIT.json').write_text('{"invocation_id":"sample"}')
    index=state/'RUNS.json'; rows=json.loads(index.read_text()) if index.exists() else {}; rows[name]=dict(run_directory=str(run)); index.write_text(json.dumps(rows))
    (state/'REGISTRY.lock').touch(); return run


def test_old_retention_only_verified_readonly_replies(tmp_path):
    state=tmp_path/'state';state.mkdir(); old=stopped_run(state,'old'); other=stopped_run(state,'other')
    raw=b'known input'; sha=hashlib.sha256(raw).hexdigest(); encoded=base64.b64encode(raw).decode()
    a=ArtifactCache(old/'distributed/artifacts'); b=ArtifactCache(other/'distributed/artifacts')
    a.put({sha:encoded});b.put({sha:encoded}); assert not a.path(sha).samefile(b.path(sha))
    assert deduplicate_old_artifacts(state,minimum_bytes=1)['shared_files']==1
    assert a.path(sha).samefile(b.path(sha))
    replies=old/'distributed/pbs/responses/token';replies.mkdir(parents=True)
    record=dict(request_sha256='f'*64,response=dict(ok=True,result=dict(blobs={sha:encoded})))
    (replies/'good.json').write_text(json.dumps(record));record['response']['result']['blobs'][sha]='bad';(replies/'bad.json').write_text(json.dumps(record))
    (replies/'state.json').write_text(json.dumps(dict(request_sha256='e'*64,response=dict(ok=True,result=dict(accepted=True)))))
    outcome=compact_readonly_pbs_replies(state,minimum_bytes=1)
    assert outcome['compacted_responses']==1 and not (replies/'good.json').exists()
    assert (replies/'bad.json').is_file() and (replies/'state.json').is_file()
    assert json.loads((replies.parent.parent/'responses-replay/token/good.json').read_text())['hashes']==[sha]
    (old/'PROGRESS.jsonl').write_text('live append target\n'); archived=old/'invocations/sample/PROGRESS.jsonl'; archived.parent.mkdir(parents=True); archived.write_text('history\n');mount=tmp_path/'external';mount.mkdir()
    with patch('rpe_romutail_retention.mounted_separately',return_value=True):
        result=archive_old_logs(state,mount,minimum_bytes=1)
    assert len(result['archived_files'])==1 and archived.is_symlink()
    assert archived.read_text()=='history\n'
    assert not (old/'PROGRESS.jsonl').is_symlink()


def test_terminal_rpc_archive_retains_original_replay_path(tmp_path):
    from rpe_romutail_retention import archive_terminal_rpc_sessions
    state=tmp_path/'state';state.mkdir();run=stopped_run(state,'old');mount=tmp_path/'external';mount.mkdir()
    p=run/'distributed/pbs';closed='a'*32;owned='b'*32
    for token in (closed, owned):
        source=p/'responses'/token;source.mkdir(parents=True)
        (source/'one.json').write_bytes(b'{"request_sha256":"test","response":{"ok":true}}\n')
    (p/'STATE.json').write_text(json.dumps({'allocations':{closed:{'status':'F'},owned:{'status':'R'}}}))
    original=(p/'responses'/closed/'one.json').read_bytes()
    with patch('rpe_romutail_retention.mounted_separately',return_value=True):
        result=archive_terminal_rpc_sessions(state,mount,run_id='old')
    assert len(result['sessions'])==1
    assert (p/'responses'/closed).is_symlink() and (p/'responses'/closed/'one.json').read_bytes()==original
    assert not (p/'responses'/owned).is_symlink()
    manifest=Path(result['sessions'][0]['archive']).with_name(closed+'.archive.json')
    assert json.loads(manifest.read_text())['entries']['one.json']['sha256']==hashlib.sha256(original).hexdigest()


def test_share_only_exact_completed_event_triples(tmp_path):
    from rpe_romutail_retention import share_stopped_event_originals
    state=tmp_path/'state';state.mkdir();run=stopped_run(state,'old')
    for candidate, values in [('same',[b'abc']*3),('different',[b'abc',b'abc',b'xyz'])]:
        directory=run/'completion/candidates'/candidate
        for name,raw in zip(('events_PRIVATE.json','axes_X/events_PRIVATE.json','axes_Y/events_PRIVATE.json'),values):
            p=directory/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(raw)
        (directory/'SHARED_EVENTS.json').write_text('{"digest":"saved"}')
    result=share_stopped_event_originals(state,'old')
    assert result['groups']==1 and result['shared_files']==2
    same=run/'completion/candidates/same';different=run/'completion/candidates/different'
    assert (same/'events_PRIVATE.json').samefile(same/'axes_X/events_PRIVATE.json')
    assert not (different/'events_PRIVATE.json').samefile(different/'axes_X/events_PRIVATE.json')


def test_install_files_keeps_shared_events_and_local_cas(tmp_path):
    from trottertracks.rpe_q3_coordinator import install_files
    from trottertracks.rpe_preparation_artifacts import worker_cache
    root=tmp_path/'transfer';raw=b'private events';encoded=base64.b64encode(raw).decode()
    names=['events_PRIVATE.json','axes_X/events_PRIVATE.json','axes_Y/events_PRIVATE.json']
    install_files(root,dict.fromkeys(names,encoded));install_files(root,dict.fromkeys(names,encoded))
    assert all((root/n).samefile(root/names[0]) for n in names)
    central=ArtifactCache(tmp_path/'central');sha=hashlib.sha256(raw).hexdigest();central.put({sha:encoded})
    worker=worker_cache(dict(work_dir=str(tmp_path/'worker'), central_artifact_cache_directory=str(central.root)))
    assert worker.missing([sha])==[] and worker.path(sha).samefile(central.path(sha))
    worker.path(sha).unlink();assert central.path(sha).read_bytes()==raw


def test_compact_hchain_report_is_json_identical(tmp_path):
    from trottertracks.rpe_local0_search import write
    data={'numbers':[1,2,3],'name':'日本語','nested':{'x':True}}
    full=tmp_path/'full.json';compact=tmp_path/'compact.json'
    write(full,data);write(compact,data,compact=True)
    assert json.loads(full.read_text())==json.loads(compact.read_text())==data
    assert compact.stat().st_size<full.stat().st_size


def test_share_only_accepted_request_with_matching_queue_digest(tmp_path):
    import sqlite3
    from rpe_romutail_retention import share_stopped_accepted_requests
    from trottertracks.rpe_q3_store import digest
    state=tmp_path/'state';state.mkdir();run=stopped_run(state,'old');d=run/'distributed';d.mkdir()
    request={'request_id':'original'}; raw=json.dumps(request).encode()
    with sqlite3.connect(d/'QUEUE.sqlite3') as db:
        db.execute('CREATE TABLE jobs(job_id,method,attempt_id,request_sha256,state)')
        for job, state_name, key in [('good','ACCEPTED',digest(request)),('unknown','UNKNOWN',digest(request)),('wrong','ACCEPTED','bad')]:
            db.execute('INSERT INTO jobs VALUES(?,?,?,?,?)',(job,'M','a',key,state_name))
            for p in (run/'jobs/M'/job/'REQUEST.json',d/'transfers'/job/'a/REQUEST.json'):
                p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(raw)
    result=share_stopped_accepted_requests(state,'old')
    assert result['shared_files']==1
    for job, expected in [('good',True),('unknown',False),('wrong',False)]:
        assert (run/'jobs/M'/job/'REQUEST.json').samefile(d/'transfers'/job/'a/REQUEST.json')==expected


def test_share_provider_packs_only_when_both_files_match(tmp_path):
    from rpe_romutail_retention import share_stopped_provider_git_packs
    state=tmp_path/'state';state.mkdir();run=stopped_run(state,'old')
    name='pack-'+'a'*40; paths=[]
    for candidate,index in [('first',b'index'),('second',b'index'),('different',b'other')]:
        root=run/'pf_auto/candidates'/candidate/'pf_auto/pf_completion/provider_workspace/.git/objects/pack'
        root.mkdir(parents=True);(root/(name+'.pack')).write_bytes(b'packed');(root/(name+'.idx')).write_bytes(index);paths.append(root)
    result=share_stopped_provider_git_packs(state,'old')
    assert result['shared_files']==2
    assert (paths[0]/(name+'.pack')).samefile(paths[1]/(name+'.pack'))
    assert not (paths[0]/(name+'.pack')).samefile(paths[2]/(name+'.pack'))


def test_selective_rpc_archive_keeps_tiny_replies_and_reuses_verified_copy(tmp_path):
    from rpe_romutail_retention import archive_terminal_rpc_large_files
    state=tmp_path/'state';state.mkdir();run=stopped_run(state,'old');mount=tmp_path/'external';mount.mkdir()
    p=run/'distributed/pbs';token='a'*32;source=p/'responses'/token;source.mkdir(parents=True)
    (p/'STATE.json').write_text(json.dumps({'allocations':{token:{'status':'F'}}}))
    large=b'abcd'*10000;(source/'large.json').write_bytes(large);(source/'small.json').write_bytes(b'{}')
    saved=mount/'RomuTail-auto-coldstore/pbs-responses/old/sample'/token;saved.mkdir(parents=True)
    (saved/'large.json').write_bytes(large)
    with patch('rpe_romutail_retention.mounted_separately',return_value=True):
        result=archive_terminal_rpc_large_files(state,mount,run_id='old',minimum_bytes=100)
        again=archive_terminal_rpc_large_files(state,mount,run_id='old',minimum_bytes=100)
    assert result['sessions'][0]['files']==1 and not again['sessions']
    assert (source/'large.json').is_symlink() and (source/'large.json').read_bytes()==large
    assert not (source/'small.json').is_symlink() and (source/'small.json').read_bytes()==b'{}'


def test_storage_inventory_marks_release_and_alternate_and_never_authorizes_deletion(tmp_path):
    from rpe_romutail_retention import storage_dependency_inventory
    base=tmp_path/'repo/.rpe-central';state=base/'state';state.mkdir(parents=True)
    release=base/'releases/used';run=release/'search-evidence/old';run.mkdir(parents=True)
    planning=base/'planning/input';planning.mkdir(parents=True)
    extra=base/'deployment/unknown';extra.mkdir(parents=True)
    (state/'RUNS.json').write_text(json.dumps({'old':{'run_directory':str(run)}}))
    alternate=base.parent/'.git/objects/info/alternates';alternate.parent.mkdir(parents=True);alternate.write_text(str(planning/'objects')+'\n')
    data=storage_dependency_inventory(state);lookup={row['path']:row for row in data['entries']}
    assert lookup[str(release)]['status']=='REFERENCED'
    assert lookup[str(planning)]['status']=='REFERENCED'
    assert lookup[str(extra)]['status']=='UNCONFIRMED_NOT_A_DELETION_CANDIDATE'
    assert data['status']=='INVENTORY_ONLY' and extra.is_dir()


def test_stopped_provider_source_sharing_works_without_restore(tmp_path):
    from rpe_romutail_retention import share_stopped_provider_sources,inventory_provider_sources
    state=tmp_path/'state';state.mkdir();run=stopped_run(state,'old')
    root=run/'pf_auto/candidates/one/pf_auto/pf_completion/provider_workspace';root.mkdir(parents=True)
    def git(*args):return subprocess.check_output(['git',*args],cwd=root,text=True,stderr=subprocess.PIPE).strip()
    git('init');git('config','user.name','fixture');git('config','user.email','fixture@example.invalid')
    src=root/'src/file.py';src.parent.mkdir();src.write_text('fixture')
    git('add','.');git('commit','-m','fixture');source=git('rev-parse','HEAD')
    (root.parent/'PROVIDER_SOURCE.json').write_text(json.dumps({'source':source}))
    src.write_text('next fixture');git('add','.');git('commit','-m','new fixture');next_source=git('rev-parse','HEAD')
    git('checkout','--detach',source)
    other=run/'pf_auto/candidates/two/pf_auto/pf_completion/provider_workspace';other.parent.mkdir(parents=True)
    subprocess.run(['git','clone','--shared',str(root),str(other)],check=True,capture_output=True)
    (other.parent/'PROVIDER_SOURCE.json').write_text(json.dumps({'source':source}))
    (other/'src/unique.py').write_text('untracked evidence')
    current=stopped_run(state,'current')
    (state/'CURRENT_TARGET.json').write_text(json.dumps({'run_id':'current'}))
    (current/'RUN_LINEAGE.json').write_text(json.dumps({'parent_directory':str(run)}))
    before=inventory_provider_sources(state,'old')
    assert before['eligible_files']==2 and before['potential_shared_files']==1
    assert before['potential_reclaimed_bytes']==src.stat().st_blocks*512
    assert before['protected_by_lineage'] and not (other/'src/file.py').samefile(src)
    assert src.stat().st_mode&0o222
    assert share_stopped_provider_sources(state,'old')['shared_files']==0
    (current/'RUN_LINEAGE.json').unlink()
    result=share_stopped_provider_sources(state,'old')
    assert result['shared_files']==1 and (other/'src/file.py').samefile(src)
    assert src.read_text()=='fixture' and (other/'src/unique.py').read_text()=='untracked evidence'
    assert not src.stat().st_mode&0o222
    assert not (other.parent/'RETAINED_PROVIDER_SOURCE.json').exists()
    assert share_stopped_provider_sources(state,'old')['shared_files']==0
    subprocess.run(['git','restore','--source='+next_source,'--worktree','--','src/file.py'],cwd=other,check=True,capture_output=True)
    assert src.read_text()=='fixture' and (other/'src/file.py').read_text()=='next fixture'


def test_diagnostic_archive_preserves_and_verifies_original_bytes(tmp_path):
    from rpe_romutail_retention import verify_diagnostic_archive,restore_diagnostic_archive
    import lzma
    import sqlite3
    state=tmp_path/'state';state.mkdir();run=stopped_run(state,'old')
    db=run/'distributed/QUEUE.sqlite3';db.parent.mkdir()
    with sqlite3.connect(db) as conn:
        conn.execute('CREATE TABLE jobs(job_id TEXT,method TEXT,attempt_id TEXT,state TEXT)')
        conn.execute("INSERT INTO jobs VALUES('job','FULL','attempt','ACCEPTED')")
    diag=run/'jobs/FULL/job/TRANSPORT_TIMING.jsonl';diag.parent.mkdir(parents=True);diag.write_bytes(b'{"fixture":true}\n')
    archive=tmp_path/'diag.jsonl.xz';raw=diag.read_bytes()
    with lzma.open(archive,'wt') as writer:
        writer.write(json.dumps({'schema':'RPE_DIAGNOSTIC_ARCHIVE_V1','run_id':'old'})+'\n')
        writer.write(json.dumps({'path':diag.relative_to(run).as_posix(),'sha256':hashlib.sha256(raw).hexdigest(),
                                 'data':base64.b64encode(raw).decode()})+'\n')
    assert verify_diagnostic_archive(archive,'old')==1
    assert diag.read_bytes()==b'{"fixture":true}\n'
    diag.unlink()  # synthetic fixture only
    assert restore_diagnostic_archive(state,'old',archive)['restored']==1
    assert diag.read_bytes()==b'{"fixture":true}\n'

def test_retention_protects_transitive_live_ancestors_and_rechecks_lock(tmp_path):
    from rpe_romutail_retention import stopped_runs
    from recover_stopped_rpe_run import stopped_lock
    from pytest import raises
    state=tmp_path/'state';state.mkdir()
    grand=stopped_run(state,'grand'); parent=stopped_run(state,'parent')
    child=stopped_run(state,'child'); unrelated=stopped_run(state,'unrelated')
    (parent/'RUN_LINEAGE.json').write_text(json.dumps({'parent_directory':str(grand)}))
    (child/'ROUND.json').write_text(json.dumps({'executor':{'prior_run_dirs':[str(parent)]}}))
    (child/'EXIT.json').unlink()
    assert [run for run,_ in stopped_runs(state)]==[unrelated]
    with raises(BlockingIOError):
        with stopped_lock(state,grand,{'invocation_id':'sample'},protect_references=True):
            raise AssertionError('unexpected permission to compact ancestor')
    (child/'EXIT.json').write_text('{"invocation_id":"sample"}')
    assert {run for run,_ in stopped_runs(state)}=={grand,parent,child,unrelated}

def test_change_only_report_keeps_inode_and_mtime(tmp_path):
    from trottertracks.rpe_local0_search import write
    target=tmp_path/'ROUND_RESULT.json'
    value={'integer':2**100,'text':'α'*100000}
    write(target,value,compact=True,only_changed=True);before=target.stat()
    write(target,value,compact=True,only_changed=True);after=target.stat()
    assert (after.st_ino,after.st_mtime_ns)==(before.st_ino,before.st_mtime_ns)
    write(target,dict(value,new=True),compact=True,only_changed=True)
    assert json.loads(target.read_text())['new'] is True


def test_alternate_readiness_and_index_without_mutating_source(tmp_path):
    from rpe_romutail_retention import alternate_relocation_readiness
    from compact_rpe_git_objects import refresh_multi_pack_index
    source=tmp_path/'source';source.mkdir()
    def git(*args):
        return subprocess.check_output(['git','-C',str(source),*args],text=True,stderr=subprocess.PIPE).strip()
    git('init');git('config','user.name','fixture');git('config','user.email','fixture@example.invalid')
    first=source/'first';first.write_text('one');git('add','.');git('commit','-m','first')
    git('repack','-d')
    second=source/'second';second.write_text('two');git('add','.');git('commit','-m','second')
    git('repack')
    objects=source/'.git/objects'
    result=refresh_multi_pack_index(objects)
    assert result['status']=='VERIFIED' and result['after']['multi_pack_index']
    assert result['before']['pack_count']==result['after']['pack_count']
    assert alternate_relocation_readiness(source,objects)['status']=='OBJECTS_AVAILABLE'
    empty=tmp_path/'empty';empty.mkdir()
    assert alternate_relocation_readiness(source,empty)['status']=='HOLD_MISSING_OBJECTS'
    (empty/'info').mkdir();(empty/'info/alternates').write_text(str(objects)+'\n')
    assert alternate_relocation_readiness(source,empty)['status']=='HOLD_TARGET_NOT_INDEPENDENT'
    assert not (objects/'info/alternates').exists()


def test_queue_common_reason_rebase_preserves_exact_old_and_new_rows(tmp_path):
    from trottertracks.rpe_q3_timing import expand_queue_reasons
    first={f'{i:020x}':'ALL_ELIGIBLE_SLOTS_BUSY' for i in range(10000)}
    second=dict.fromkeys(first,'DISPATCH_READINESS_OR_POLL_WAIT')
    del second['00000000000000000000'];second['added']='DISPATCH_READINESS_OR_POLL_WAIT'
    second['00000000000000000001']='PREPARATION_DEPENDENCY_OR_ARTIFACT_WAIT'
    changed=dict(second,added='HOST_ADMISSION_HOLD')
    raw=[{'event':'QUEUE_WAIT_STATE','invocation':'old','reasons':first},
         {'event':'QUEUE_WAIT_STATE','invocation':'old',**compact_queue_reasons(second,first)},
         {'event':'QUEUE_WAIT_STATE','invocation':'old',**compact_queue_reasons(changed,second)},
         {'event':'QUEUE_WAIT_STATE','invocation':'new',**compact_queue_reasons(first)},
         {'event':'QUEUE_WAIT_STATE','invocation':'new',**compact_queue_reasons({},first)}]
    assert 'reason_rebase' in raw[1] and len(json.dumps(raw[1]))<1000
    assert 'reason_updates' in raw[2]
    # A standalone latest snapshot still contains exact counts.
    assert raw[1]['reason_counts']==Counter(second.values())
    log=tmp_path/'PROGRESS.jsonl';log.write_text(''.join(json.dumps(r)+'\n' for r in raw))
    expected=[first,second,changed,first,{}]
    assert [r['reasons'] for r in read_lines(log)]==expected
    snapshots={}
    assert [expand_queue_reasons(r,snapshots)['reasons'] for r in read_lines(log,expand_queue=False)]==expected


@pytest.mark.parametrize('cold_cache', [False, True])
@pytest.mark.parametrize('configured', [False, True])
def test_archived_predecessor_bundle_restores_on_demand(tmp_path, cold_cache, configured):
    import gzip
    from pytest import raises
    from trottertracks.rpe_preparation_retention import file_sha256

    state = tmp_path/'central/state'
    predecessor = tmp_path/'historical-release/search-old'
    successor = tmp_path/'new-release/search-new'
    for run in (predecessor, successor):
        run.mkdir(parents=True)
        if configured:
            (run/'CONTROLLER_CONFIG.json').write_text(json.dumps({'state_directory':str(state)}))
    original = predecessor/'distributed/artifacts'
    if cold_cache:
        cold = tmp_path/'coldstore/artifacts'
        cold.mkdir(parents=True)
        original.parent.mkdir()
        original.symlink_to(cold, target_is_directory=True)
    old = ArtifactCache(original)
    current = ArtifactCache(successor/'distributed/artifacts', prior_roots=[original])
    raw = b'old exact preparation Git pack'
    sha = hashlib.sha256(raw).hexdigest()
    # The catalog can be published after the cache is constructed.
    assert not current.available([sha])
    archive = (state.parent if configured else predecessor.parent)/'archives/preparation-inputs/retained'
    archive.mkdir(parents=True)
    request = predecessor/'jobs/PREPARATION:signal/job/REQUEST.json'
    request.parent.mkdir(parents=True)
    source = '1'*40
    ref = 'refs/rpe-preparation/input-bundles/base-'+'2'*40
    request.write_text(json.dumps({'preparation':{'source':{'commit':source},'input_hashes':[],
                                                  'input_git_bundles':[{'sha256':sha,'ref':ref}]}}))
    (archive/'pack-entries.bin').write_bytes(raw)
    with gzip.open(archive/(sha+'.recipe.json.gz'),'wt') as stream:
        json.dump(dict(sha256=sha,source=source,ref=ref,header='',trailer='',entries=[[0,len(raw)]]),stream)
    (archive/'ARCHIVE.json').write_text(json.dumps({'requests':[
        dict(request=str(request),request_sha256=file_sha256(request),artifact_sha256=sha)]}))
    (archive.parent/'retained.reclaimed.json').write_text(json.dumps(dict(
        archive=str(archive),bundles={sha:dict(run_id=predecessor.name,
            request=str(request),source_path=str(original/sha[:2]/sha))})))
    assert current.available([sha])
    assert not current.path(sha).exists() and not old.path(sha).exists()
    assert current.get([sha]) == {sha:base64.b64encode(raw).decode()}
    assert current.path(sha).read_bytes()==raw and not old.path(sha).exists()
    # A changed archived byte must not be presented as an ordinary cache miss.
    current.path(sha).unlink()
    (archive/'pack-entries.bin').write_bytes(b'x'*len(raw))
    with raises(ValueError,match='SHA-256 differs'):
        current.missing([sha])
    assert not current.path(sha).exists() and not old.path(sha).exists()
    (archive/'pack-entries.bin').write_bytes(raw)
    request.write_text('{}')
    with raises(ValueError,match='REQUEST differs'):
        current.missing([sha])
    assert not current.path(sha).exists()


@pytest.mark.parametrize('partial_success',[False,True])
def test_real_git_base_archive_preserves_exact_bytes_and_selection(tmp_path,partial_success):
    from archive_rpe_preparation_inputs import archive_inputs
    from trottertracks.rpe_preparation_retention import restore
    from pytest import raises

    repo = tmp_path/'git-source'
    repo.mkdir()
    def git(*args):
        return subprocess.check_output(['git','-C',str(repo),*args],stderr=subprocess.PIPE,text=True).strip()
    git('init','-q')
    (repo/'fixture.txt').write_text('artificial Git data\n')
    import random
    (repo/'fixture.bin').write_bytes(random.Random(0).randbytes(256*1024))
    git('add','fixture.txt','fixture.bin')
    git('-c','user.name=Fixture','-c','user.email=fixture@example.invalid','commit','-qm','fixture')
    tip = git('rev-parse','HEAD')
    run = tmp_path/'run'
    cache = ArtifactCache(run/'distributed/artifacts')
    bundles = []
    refs=[('base',tip),('inputs',tip)]
    if partial_success:refs.append(('inputs','f'*40 if tip!='f'*40 else 'e'*40))
    for kind,ref_id in refs:
        ref = 'refs/rpe-preparation/input-bundles/'+kind+'-'+ref_id
        git('update-ref',ref,tip)
        path = tmp_path/(kind+'-'+ref_id+'.bundle')
        git('bundle','create',str(path),ref)
        sha = cache.put_file(path)
        bundles.append(dict(ref=ref,sha256=sha))
    request = {'preparation':{'source':{'commit':tip},'input_hashes':[],'input_git_bundles':bundles}}
    from compact_rpe_central_archives import bundle_validation_sources
    workspace=run/'pf_auto/candidates/example/pf_auto/pf_completion/provider_workspace'
    workspace.mkdir(parents=True)
    (workspace.parent/'PROVIDER_SOURCE.json').write_text(json.dumps(dict(root=str(repo),source=tip)))
    (run/'ROUND.json').write_text(json.dumps({'executor':{'distributed':{'preparation':{
        'bundle_validation_sources':{}}}}}))
    provider=dict(controller_root=str(workspace),source=dict(commit=tip,files={
        'fixture.txt':hashlib.sha256((repo/'fixture.txt').read_bytes()).hexdigest()}))
    assert bundle_validation_sources(run,provider)=={tip:str(repo)}
    provider['source']['files']['fixture.txt']='0'*64
    with raises(ValueError,match='SOURCE file differs'):
        bundle_validation_sources(run,provider)
    request_path = run/'jobs/PREPARATION:signal/job/REQUEST.json'
    request_path.parent.mkdir(parents=True)
    request_path.write_text(json.dumps(request))
    sha = bundles[0]['sha256']
    archive = tmp_path/'archive'
    report = archive_inputs([request_path],archive,selected_hashes={sha})
    assert report['bundle_count']==1
    assert not (archive/(bundles[1]['sha256']+'.recipe.json.gz')).exists()
    reconstructed = ArtifactCache(tmp_path/'fresh')
    assert restore(request,sha,archive=archive,cache_directory=reconstructed.root)['status']=='RESTORED'
    assert reconstructed.path(sha).read_bytes()==cache.path(sha).read_bytes()
    with raises(ValueError,match='archived base'):
        restore(request,sha,repository=repo)

    from archive_rpe_preparation_inputs import archive_cache_bundles, restore_cache_bundle

    orphan_archive = tmp_path/'archive-cache'
    archive_cache_bundles(cache.root, [row['sha256'] for row in bundles], orphan_archive)
    restored_cache = ArtifactCache(tmp_path/'restored-cache')
    for row in bundles:
        key = row['sha256']
        assert restore_cache_bundle(orphan_archive, key, restored_cache.root) == 'RESTORED'
        assert restored_cache.path(key).read_bytes() == cache.path(key).read_bytes()

    # Exercise the real archive writer, receipt publication, deletion and
    # successor restoration in isolation. Mock only the fixed scientific
    # acceptance subprocess; the fixture has no scientific inputs.
    from compact_rpe_central_archives import compact,stage_batches
    from trottertracks.rpe_q3_store import JobStore

    request['route'] = {'kind':'preparation'}
    request['preparation']['stage'] = 'signal'
    request['preparation']['artificial'] = True
    request_path.write_text(json.dumps(request))
    store = JobStore(run/'distributed/QUEUE.sqlite3')
    assert store.reserve('PREPARATION:signal','job',request,2,True)
    row, = store.claim('local',1)
    store.complete('local','job',row['attempt_id'],row['request_sha256'],{})
    store.adopt('job')
    (request_path.parent/'OUTCOME.json').write_text(json.dumps(
        dict(status='PREPARATION_COMPLETE',request_sha256=row['request_sha256'])))
    (request_path.parent/'PREPARATION_RECEIPT.json').write_text('{"returncode":0,"signal":null}')
    blocked = cache.put_file(repo/'fixture.txt')
    pending = {'route':{'kind':'preparation'},'preparation':{'stage':'signal','artificial':True,
        'input_git_bundles':[{'sha256':blocked,'ref':bundles[0]['ref']}]}}
    assert store.reserve('PREPARATION:signal','pending',pending,2,True)
    (run/'LAUNCH.json').write_text('{"invocation_id":"ended"}')
    (run/'EXIT.json').write_text('{"invocation_id":"ended","returncode":0}')
    current = tmp_path/'successor'
    current.mkdir()
    state = tmp_path/'state'
    state.mkdir()
    (state/'REGISTRY.lock').touch()
    (state/'RUNS.json').write_text(json.dumps({run.name:{'run_directory':str(run)},
        current.name:{'run_directory':str(current)}}))
    (state/'CURRENT_TARGET.json').write_text(json.dumps({'run_id':current.name}))
    original_run = subprocess.run
    def verify_fixture(command, *args, **kwargs):
        if '--verify' in command:
            assert kwargs['timeout'] is None
            return SimpleNamespace(stdout=json.dumps({'bundle':command[command.index('--sha256')+1],
                                                     'input_check':'PASS','saved_result_replay':'PASS'}))
        return original_run(command,*args,**kwargs)
    with patch('compact_rpe_central_archives.subprocess.run',side_effect=verify_fixture):
        (current/'LAUNCH.json').write_text('{"mode":"PBS_FILE_ASSIGNMENT","invocation_id":"remote"}')
        staged = tmp_path/'staging'/'verified-archive'
        batch=len(bundles)
        result = compact(state,batch,allow_partial=True,stage_only=staged,verify_workers=2)
        assert result['status']=='STAGED' and staged.is_dir()
        assert result['potential_net_allocated_bytes']>0
        assert all(cache.path(row['sha256']).exists() for row in bundles)
        assert not (state.parent/'archives').exists()
        assert compact(state,batch,allow_partial=True,stage_only=tmp_path/'another',
                       skip_staged=[staged])['status']=='NO_COMPACTION_BATCH'
        assert stage_batches(state,tmp_path/'batch-dir',batch,skip_staged=[staged],
                             verify_workers=2)['status']=='NO_COMPACTION_BATCH'
        assert compact(state,batch,allow_partial=True,staged_archive=staged)['status']=='DEFERRED_ACTIVE_CONTROLLER'
        (current/'EXIT.json').write_text('{"invocation_id":"remote","returncode":0}')
        def verify_one_hold(command,*args,**kwargs):
            if '--verify' in command and command[command.index('--sha256')+1]==bundles[0]['sha256']:
                raise subprocess.CalledProcessError(1,command,stderr='fixture mismatch')
            return verify_fixture(command,*args,**kwargs)
        with patch('compact_rpe_central_archives.subprocess.run',side_effect=verify_one_hold):
            held=compact(state,batch,allow_partial=True,staged_archive=staged,continue_holds=True)
        assert held['holds'][0]['reason']=='fixture mismatch'
        if partial_success:
            assert held['status']=='ARCHIVED' and held['bundles']==2
            compacted=held
        else:
            assert held['status']=='PRESERVED_BATCH_HOLDS' and all(cache.path(row['sha256']).exists() for row in bundles)
            compacted = compact(state,batch,allow_partial=True,staged_archive=staged)
    assert compacted['status']=='ARCHIVED'
    assert compacted['net_allocated_bytes']>0
    held_sha=bundles[0]['sha256'] if partial_success else None
    assert all(cache.path(row['sha256']).exists()==(row['sha256']==held_sha) for row in bundles)
    marker=Path(compacted['archive']).with_name(Path(compacted['archive']).name+'.reclaimed.json')
    assert set(json.loads(marker.read_text())['bundles'])=={row['sha256'] for row in bundles if row['sha256']!=held_sha}
    assert cache.path(blocked).is_file() and store.row('pending')['state']=='QUEUED'
    successor = ArtifactCache(current/'distributed/artifacts',prior_roots=[cache.root])
    for bundle in bundles:
        sha = bundle['sha256']
        assert successor.missing([sha])==[]
        assert hashlib.sha256(successor.path(sha).read_bytes()).hexdigest()==sha
        assert cache.path(sha).exists()==(sha==held_sha)


def test_prior_cache_copies_verified_bytes_across_filesystems(tmp_path):
    import errno
    import os

    old = ArtifactCache(tmp_path/'old')
    current = ArtifactCache(tmp_path/'current',prior_roots=[old.root])
    raw = b'cold disk immutable delivery bytes'
    sha = hashlib.sha256(raw).hexdigest()
    old.put({sha:base64.b64encode(raw).decode()})
    link = os.link
    def cross_device(source, target):
        if Path(source)==old.path(sha):
            raise OSError(errno.EXDEV,'different filesystem')
        return link(source,target)
    with patch('trottertracks.rpe_preparation_artifacts.os.link',side_effect=cross_device):
        assert current.missing([sha])==[]
    assert current.path(sha).read_bytes()==raw and not current.path(sha).samefile(old.path(sha))


def test_compaction_batch_reports_preserved_candidates(tmp_path):
    from compact_rpe_central_archives import compact_batches
    results=[{'status':'ARCHIVED','holds':[{'sha256':'a'*64}]},
             {'status':'NO_SAVINGS','excluded_hashes':['b'*64]},
             {'status':'NO_COMPACTION_BATCH','candidates':1}]
    seen=[]
    def fixture(*args,**kwargs):
        seen.append(set(kwargs['exclude_hashes']))
        return results.pop(0)
    with patch('compact_rpe_central_archives.compact',side_effect=fixture):
        result=compact_batches(tmp_path,8)
    assert seen==[set(),{'a'*64},{'a'*64,'b'*64}]
    assert result==dict(status='COMPACTION_FINISHED_WITH_PRESERVED_CANDIDATES',
                        verification_holds=1,no_savings=1,other_candidates=1)


def test_partial_archive_candidates_preserve_unsettled_and_other_run_references(tmp_path):
    from run_rpe_central_maintenance import archive_candidates

    old = tmp_path/'old'
    other = tmp_path/'other'
    for run in (old,other):
        run.mkdir()
        (run/'LAUNCH.json').write_text('{"invocation_id":"fixture"}')
        (run/'EXIT.json').write_text('{"invocation_id":"fixture","returncode":0}')
    cache = ArtifactCache(old/'distributed/artifacts')
    safe, blocked, external = [hashlib.sha256(x).hexdigest() for x in (b'safe',b'blocked',b'external')]
    for sha, raw in zip((safe,blocked,external),(b'safe',b'blocked',b'external')):
        cache.put({sha:base64.b64encode(raw).decode()})
    ref = 'refs/rpe-preparation/input-bundles/base-'+'a'*40
    request = {'preparation':{'input_git_bundles':[{'sha256':sha,'ref':ref}
                                                    for sha in (safe,blocked,external)]}}
    job = old/'jobs/PREPARATION:signal/accepted'
    job.mkdir(parents=True)
    (job/'REQUEST.json').write_text(json.dumps(request))
    (job/'OUTCOME.json').write_text(json.dumps(dict(status='PREPARATION_COMPLETE',request_sha256='saved')))
    (job/'PREPARATION_RECEIPT.json').write_text('{"returncode":0,"signal":null}')
    rows = {old:[dict(job_id='accepted',method='PREPARATION:signal',state='ACCEPTED',
                      adopted_epoch=1,request_sha256='saved',request=request),
                 dict(state='UNKNOWN',request={'preparation':{'workspaces':{'legacy':{
                      'input_git_bundles':[{'sha256':blocked,'ref':ref}]}}}})],
            other:[dict(state='UNKNOWN',request={'preparation':{'inputs':{'packet':external}}})]}
    assert archive_candidates([old,other],None,rows)['count']==0
    selected = archive_candidates([old,other],None,rows,allow_partial=True)
    assert [row['sha256'] for row in selected['candidates']]==[safe]
    assert all(cache.path(sha).is_file() for sha in (safe,blocked,external))


def test_worker_transport_overlay_needs_no_new_archive_module(tmp_path):
    import importlib.util
    import sys
    from trottertracks import rpe_preparation_artifacts as native

    name = 'trottertracks._pipeline_preparation_artifacts'
    spec = importlib.util.spec_from_file_location(name,native.__file__)
    transport = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(transport)
    # A fixed worker may predate the central archive reader entirely.
    with patch.dict(sys.modules,{'trottertracks.rpe_preparation_retention':None}):
        cache = transport.ArtifactCache(tmp_path/'part/distributed/artifacts')
        data = b'worker fixture'
        sha = hashlib.sha256(data).hexdigest()
        assert not cache.available([sha])
        assert cache.missing([sha])==[sha]
        cache.put({sha:base64.b64encode(data).decode()})
        assert cache.get([sha])=={sha:base64.b64encode(data).decode()}



def test_archive_compaction_defers_unended_independent_pbs(tmp_path):
    from compact_rpe_central_archives import archive_writers_active

    run = tmp_path/'independent'
    run.mkdir()
    (run/'LAUNCH.json').write_text('{"mode":"PBS_FILE_ASSIGNMENT","invocation_id":"remote"}')
    assert archive_writers_active([run])
    packet=tmp_path/'packet';packet.mkdir()
    (run/'LAUNCH.json').write_text(json.dumps(dict(mode='PBS_FILE_ASSIGNMENT',invocation_id='remote',
                                                  token='token',packet=str(packet))))
    (packet/'DELIVERY.json').write_text(json.dumps(dict(run=str(run),token='token')))
    (packet/'ASSIGNMENT.json').write_text(json.dumps(dict(spec=dict(run_id=str(run),token='token',
                                                                  managed_handoff=dict(pilot_token='pilot',job_id='job')))))
    (run/'STOP_REQUESTED.json').write_text('{"requested_epoch":2}')
    receipt={'APPLIED.json':dict(token='token',pilot='pilot',stopped_before_registration=False),
             'HOLD.json':None,'SESSION_START.json':dict(job_id='job',epoch=1),
             'SESSION_END.json':dict(reason='WORKER_EXIT',returncode=0,epoch=3)}
    assert not archive_writers_active([run],{run.name:receipt})
    assert not (run/'EXIT.json').exists()
    receipt['APPLIED.json']['token']='different'
    assert archive_writers_active([run],{run.name:receipt})
    (run/'EXIT.json').write_text('{"invocation_id":"remote","returncode":0}')
    assert not archive_writers_active([run])


def test_predecessor_pbs_part_cas_is_reused(tmp_path):
    from trottertracks.rpe_preparation_artifacts import predecessor_artifact_roots

    old = tmp_path/'old/independent-search'
    prior = ArtifactCache(old/'parts/package/distributed/artifacts')
    sha = prior.put_file(__import__('pathlib').Path(__file__))
    current = ArtifactCache(tmp_path/'new/independent-search/parts/package/distributed/artifacts',
                            prior_roots=predecessor_artifact_roots([old]))
    assert not current.missing([sha])
    assert current.path(sha).samefile(prior.path(sha))


@pytest.mark.parametrize("cold,active",[(False,False),(True,False),(True,True)])
def test_ended_pbs_orphan_delivery_compaction(tmp_path,cold,active,monkeypatch):
    import random
    import sqlite3
    from compact_rpe_pbs_delivery_cache import compact
    from archive_rpe_preparation_inputs import restore_cache_bundle

    root = tmp_path/'molecules/H4'/('a'*20)/'independent-search/parts/package'
    cache = ArtifactCache(root/'distributed/artifacts')
    repo = tmp_path/'repo'
    repo.mkdir()
    def git(*args):
        return subprocess.check_output(['git','-C',str(repo),'-c','user.name=fixture',
            '-c','user.email=fixture@example.invalid',*args],text=True,stderr=subprocess.PIPE).strip()
    git('init','-q')
    (repo/'shared').write_bytes(random.Random(0).randbytes(2*1024**2))
    git('add','shared')
    git('commit','-qm','shared')
    hashes = []
    for i in range(5):
        (repo/'plan').write_text(str(i))
        git('add','plan');git('commit','-qm',str(i))
        ref = 'refs/rpe-preparation/input-bundles/inputs-'+git('rev-parse','HEAD')
        git('update-ref',ref,'HEAD')
        path = tmp_path/f'{i}.bundle';git('bundle','create',str(path),ref)
        hashes.append(cache.put_file(path))
    (root/'preparation').mkdir(parents=True)
    (root/'preparation/BUNDLE_CACHE.jsonl').write_text(''.join(json.dumps({'sha256':sha})+'\n' for sha in hashes))
    (root/'OWNER.lock').touch()
    (root/'STOP_REQUESTED.json').write_text(json.dumps({'reason':'PBS_BLOCK_HANDOFF'}))
    with sqlite3.connect(root/'distributed/QUEUE.sqlite3') as db:
        db.execute('CREATE TABLE jobs(job_id TEXT, method TEXT, state TEXT, request TEXT)')
        db.execute('INSERT INTO jobs VALUES (?,?,?,?)',('unknown','PREPARATION:signal','UNKNOWN',hashes[0]))
        if cold:
            db.execute('INSERT INTO jobs VALUES (?,?,?,?)',('queued','PREPARATION:signal','QUEUED',hashes[1]))
            db.execute('INSERT INTO jobs VALUES (?,?,?,?)',('accepted','PREPARATION:signal','ACCEPTED',hashes[2]))
            if active:
                for i in (3,4):
                    db.execute('INSERT INTO jobs VALUES (?,?,?,?)',(f'done-{i}','PREPARATION:signal','CANCELLED',hashes[i]))
    if cold:
        leaf = root/'jobs/PREPARATION:signal/accepted'
        leaf.mkdir(parents=True)
        (leaf/'OUTCOME.json').write_text(json.dumps({'artifacts':{'raw':hashes[2]}}))
        duplicate = root.parents[3]/'cache/artifacts'/hashes[1][:2]/hashes[1]
        duplicate.parent.mkdir(parents=True)
        __import__('os').link(cache.path(hashes[1]),duplicate)
    allocation = root.parents[2]/'allocations/old'
    allocation.mkdir(parents=True)
    (allocation/'SESSION_END.json').write_text(json.dumps({'reason':'WORKER_EXIT','returncode':0,'epoch':2}))
    (allocation/'SESSION_START.json').write_text(json.dumps({'job_id':'fixture','epoch':1}))
    selected = [3,4] if cold else [1,2,3,4]
    if active:
        from trottertracks import rpe_pbs_delivery_retention as delivery
        from trottertracks import rpe_worker_storage as storage
        import time
        # Synthetic old files, with no need to wait five real minutes.
        monkeypatch.setattr(storage,'filesystem_clock',lambda p:(Path(p).stat().st_dev,time.time_ns()+600*10**9))
        (allocation/'SESSION_END.json').unlink()
        (root/'STOP_REQUESTED.json').unlink()
        # Also test removal of a truly terminal shared cache hardlink.
        terminal_duplicate = root.parents[3]/'cache/artifacts'/hashes[3][:2]/hashes[3]
        terminal_duplicate.parent.mkdir(parents=True,exist_ok=True)
        __import__('os').link(cache.path(hashes[3]),terminal_duplicate)
        # A node clock ten minutes ahead cannot make fresh bundles cold.
        fresh=max(max(cache.path(sha).stat().st_mtime_ns,cache.path(sha).stat().st_ctime_ns) for sha in hashes)
        with monkeypatch.context() as m:
            m.setattr(storage,'filesystem_clock',lambda p:(Path(p).stat().st_dev,fresh+10*10**9))
            m.setattr(delivery.time,'time',lambda: (fresh/10**9)+3600)
            assert compact(root,active=True)['status']=='NO_UNREFERENCED_BUNDLES'
            m.setattr(storage,'filesystem_clock',lambda p:None)
            assert compact(root,active=True)['status']=='NO_UNREFERENCED_BUNDLES'
    before = compact(root,preserve_referenced=cold,active=active)
    assert before['status']=='CANDIDATES_ONLY' and set(before['hashes']) == {hashes[i] for i in selected}
    if active:
        pending=root/'distributed/PREPARATION_PENDING.json'
        pending.write_text(json.dumps({'artifacts':[hashes[3]]}))
        assert set(compact(root,active=True)['hashes'])=={hashes[4]}
        pending.unlink()
        build=delivery.archive_cache_bundles
        def new_reference(*args,**kwargs):
            result=build(*args,**kwargs)
            with sqlite3.connect(root/'distributed/QUEUE.sqlite3') as db:
                db.execute('INSERT INTO jobs VALUES (?,?,?,?)',('new-queued','PREPARATION:signal','QUEUED',hashes[3]))
            return result
        monkeypatch.setattr(delivery,'archive_cache_bundles',new_reference)
        with pytest.raises(ValueError,match='Delivery cache changed'):
            compact(root,apply=True,active=True)
        assert cache.path(hashes[3]).exists() and terminal_duplicate.exists()
        with sqlite3.connect(root/'distributed/QUEUE.sqlite3') as db:
            db.execute("DELETE FROM jobs WHERE job_id='new-queued'")
        monkeypatch.setattr(delivery,'archive_cache_bundles',build)
    result = compact(root,apply=True,preserve_referenced=cold,active=active)
    assert result['status']=='ARCHIVED' and result['net_bytes']>0
    assert cache.path(hashes[0]).is_file()
    if cold:
        assert cache.path(hashes[2]).is_file() and duplicate.exists()
        assert cache.path(hashes[1]).is_file()
    if active:
        assert not terminal_duplicate.exists()
    for i in selected:
        sha = hashes[i]
        assert not cache.path(sha).exists()
        fresh = ArtifactCache(root.parents[3]/'new/independent-search/parts/package/distributed/artifacts',
                              prior_roots=[cache.root])
        assert not fresh.missing([sha])
        assert fresh.path(sha).read_bytes() == (tmp_path/f'{i}.bundle').read_bytes()
        restore_cache_bundle(Path(result['archive']),sha,cache.root)
        assert cache.path(sha).read_bytes() == (tmp_path/f'{i}.bundle').read_bytes()
    if active:
        catalog = root.parents[3]/'archives/delivery-cache'
        previous = set(catalog.iterdir())
        again = compact(root,apply=True,active=True)
        assert again['status']=='ARCHIVED_REUSE' and again['net_bytes']>0
        assert set(catalog.iterdir())==previous
        assert all(not cache.path(hashes[i]).exists() for i in selected)

        # Earlier releases could archive the central bundle while leaving
        # an independently allocated worker copy. A fresh queue reference
        # must protect that copy; once settled the verified archive suffices.
        sha = hashes[3]
        leftover = root.parents[3]/'cache/artifacts'/sha[:2]/sha
        leftover.write_bytes((tmp_path/'3.bundle').read_bytes())
        with sqlite3.connect(root/'distributed/QUEUE.sqlite3') as db:
            db.execute('INSERT INTO jobs VALUES (?,?,?,?)',('new-queued','PREPARATION:signal','QUEUED',sha))
        assert compact(root,apply=True,active=True)['status']=='NO_UNREFERENCED_BUNDLES'
        assert leftover.is_file()
        with sqlite3.connect(root/'distributed/QUEUE.sqlite3') as db:
            db.execute("DELETE FROM jobs WHERE job_id='new-queued'")
        other = root.parent/'other'/'distributed'/'QUEUE.sqlite3'
        other.parent.mkdir(parents=True)
        with sqlite3.connect(other) as db:
            db.execute('CREATE TABLE jobs(job_id TEXT, method TEXT, state TEXT, request TEXT)')
            db.execute('INSERT INTO jobs VALUES (?,?,?,?)',('other-queued','PREPARATION:signal','QUEUED',sha))
        assert compact(root,apply=True,active=True)['status']=='NO_UNREFERENCED_BUNDLES'
        assert leftover.is_file()
        with sqlite3.connect(other) as db:
            db.execute("DELETE FROM jobs")
        original_bytes = leftover.read_bytes()
        # A valid archive does not authorize a deletion of a mismatched
        # local file, even when it still has a valid Git bundle header.
        with leftover.open('ab') as stream:
            stream.write(b'corrupt')
        assert compact(root,apply=True,active=True)['status']=='NO_UNREFERENCED_BUNDLES'
        assert leftover.is_file()
        leftover.write_bytes(original_bytes)
        result2 = compact(root,apply=True,active=True)
        assert result2['status']=='SHARED_CACHE_RECONCILED' and result2['net_bytes']>0
        assert not leftover.exists()
        restore_cache_bundle(Path(result['archive']),sha,cache.root)
        assert cache.path(sha).read_bytes()==(tmp_path/'3.bundle').read_bytes()
        # With two separately allocated live copies, sharing must preserve
        # both paths and their exact bytes, even when reused by a queue.
        leftover.write_bytes(cache.path(sha).read_bytes())
        with sqlite3.connect(root/'distributed/QUEUE.sqlite3') as db:
            db.execute('INSERT INTO jobs VALUES (?,?,?,?)',('new-queued','PREPARATION:signal','QUEUED',sha))
        assert compact(root,apply=True,active=True)['status']=='SHARED_CACHE_RECONCILED'
        assert leftover.samefile(cache.path(sha))


@pytest.mark.parametrize('parent_exists', [False, True])
def test_running_cache_discovers_new_delivery_catalog_without_rescan_per_hash(tmp_path, monkeypatch, parent_exists):
    import gzip
    from trottertracks import rpe_preparation_retention as R

    molecule = tmp_path/'H4'
    prior = [molecule/f'old-{i}/independent-search/parts/package/distributed/artifacts' for i in range(2)]
    cache = ArtifactCache(molecule/'new/independent-search/parts/package/distributed/artifacts',
                          prior_roots=prior)
    direct = ArtifactCache(molecule/'direct/independent-search/parts/package/distributed/artifacts',
                           prior_roots=prior)
    catalog = molecule/'archives/delivery-cache'
    if parent_exists:
        (catalog.parent/'preparation-inputs').mkdir(parents=True)
    payloads = [b'original delivery one', b'original delivery two', b'original delivery three']
    hashes = [hashlib.sha256(raw).hexdigest() for raw in payloads]
    # Force directory discovery and a negative catalog lookup before publication.
    assert not cache.available(hashes)
    assert cache.missing(hashes) == hashes
    assert direct.missing(hashes) == hashes
    assert not catalog.exists()

    directory = catalog/'committed'
    directory.mkdir(parents=True)
    bundles, offset = {}, 0
    with (directory/'pack-entries.bin').open('wb') as out:
        for sha,raw in zip(hashes,payloads):
            bundles[sha] = {'bytes':len(raw)}
            with gzip.open(directory/(sha+'.recipe.json.gz'),'wt') as stream:
                json.dump({'sha256':sha,'header':'','trailer':'','entries':[[offset,len(raw)]]},stream)
            out.write(raw)
            offset += len(raw)
    (directory/'ARCHIVE.json').write_text(json.dumps(
        {'schema':'RPE_PREPARATION_CACHE_PACK_ARCHIVE_V1','cache_directory':str(prior[1]),'bundles':bundles}))

    # Restoration can be the very first lookup after publishing.
    assert not direct.missing(hashes)
    assert [direct.path(sha).read_bytes() for sha in hashes] == payloads

    # Count only catalog metadata operations, not actual blob verification.
    original_stat = Path.stat
    stats = Counter()
    def counted(path, *args, **kwargs):
        if path.name in ('archives','delivery-cache','preparation-inputs'):
            stats[path] += 1
        return original_stat(path,*args,**kwargs)
    monkeypatch.setattr(Path,'stat',counted)
    R._archive_catalog.cache_clear()
    assert cache.available(hashes)
    # The initial pathlib.glob may itself stat the directory once while
    # building the new catalog. It must not do so for every hash.
    assert stats[catalog] <= 2 and stats[catalog.parent] == 1 and max(stats.values()) <= 2
    before = R._archive_catalog.cache_info()
    stats.clear()
    # The next call notices any directory revision change, but identical
    # catalogs do not reread manifest files or scan per hash/prior run.
    assert cache.available(hashes)
    after = R._archive_catalog.cache_info()
    assert stats[catalog] == 1 and max(stats.values()) == 1
    assert not any(p.name == 'archives' for p in stats)
    assert set(stats) <= {catalog,catalog.parent/'preparation-inputs'}
    assert after.misses == before.misses and after.hits > before.hits
    assert not cache.missing(hashes)
    assert [cache.path(sha).read_bytes() for sha in hashes] == payloads
    assert not any((root/sha[:2]/sha).exists() for root in prior for sha in hashes)
    # Ordinary hits do not revisit the archive hierarchy.
    stats.clear()
    assert cache.available(hashes) and not cache.missing(hashes)
    assert not stats


def test_shared_delivery_repair_progresses_past_unshareable_first_batch(tmp_path, monkeypatch):
    from trottertracks import rpe_pbs_delivery_retention as delivery, rpe_worker_storage as storage
    root = tmp_path/'molecules/H4'/('a'*20)/'independent-search/parts/package'
    shared=root.parents[3]/'cache/artifacts'
    central=root/'distributed/artifacts'
    hashes=[f'{i:064x}' for i in range(3)]
    (root/'preparation').mkdir(parents=True)
    (root/'preparation/BUNDLE_CACHE.jsonl').write_text(''.join(json.dumps({'sha256':sha})+'\n' for sha in hashes))
    for sha in hashes:
        for cache in (shared,central):
            path=cache/sha[:2]/sha
            path.parent.mkdir(parents=True,exist_ok=True)
            with path.open('wb') as stream:
                stream.truncate(1024**2)
    calls=[]
    def share(duplicate,original,sha):
        calls.append(sha)
        return 4096 if sha==hashes[-1] else 0
    monkeypatch.setattr(storage,'share_cached_copy',share)
    assert delivery._reconcile_shared_delivery(root,active=True,max_bundles=2)==0
    assert delivery.shared_repair_pending(root)
    assert delivery._reconcile_shared_delivery(root,active=True,max_bundles=2)>0
    assert hashes[-1] in calls
    assert not delivery.shared_repair_pending(root)


def test_ended_nonindexed_cas_duplicates_are_shared_not_deleted(tmp_path):
    import os
    from trottertracks import rpe_pbs_delivery_retention as delivery
    part=tmp_path/'molecules/H4'/('a'*20)/'independent-search/parts/package'
    cache=ArtifactCache(part/'distributed/artifacts')
    shared=ArtifactCache(part.parents[3]/'cache/artifacts')
    payload=b'exact fixture'*(100*1024)
    import hashlib
    sha=hashlib.sha256(payload).hexdigest()
    for path in (cache.path(sha),shared.path(sha)):
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_bytes(payload)
    (part/'preparation').mkdir(parents=True)
    (part/'preparation/BUNDLE_CACHE.jsonl').touch()
    another=tmp_path/'linked';os.link(shared.path(sha),another)
    assert delivery._reconcile_shared_delivery(part,active=True,max_bundles=24)==0
    assert delivery._reconcile_shared_delivery(part,active=False,max_bundles=24)>0
    assert cache.path(sha).samefile(shared.path(sha))
    assert another.read_bytes()==cache.path(sha).read_bytes()==payload


def test_ended_cas_sharing_without_delivery_index_is_lossless(tmp_path):
    import hashlib
    from trottertracks import rpe_pbs_delivery_retention as delivery
    part=tmp_path/'molecules/H4'/('a'*20)/'independent-search/parts/package'
    cache=ArtifactCache(part/'distributed/artifacts')
    shared=ArtifactCache(part.parents[3]/'cache/artifacts')
    payload=b'fixture bytes'*(100*1024)
    sha=hashlib.sha256(payload).hexdigest()
    for path in (cache.path(sha),shared.path(sha)):
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_bytes(payload)
    solo=hashlib.sha256(b'only copy').hexdigest()
    shared.path(solo).parent.mkdir(parents=True,exist_ok=True)
    shared.path(solo).write_bytes(b'only copy')
    (part/'OWNER.lock').touch()
    (part/'STOP_REQUESTED.json').write_text(json.dumps({'reason':'PBS_BLOCK_HANDOFF'}))
    session=part.parents[2]/'allocations/old'
    session.mkdir(parents=True)
    (session/'SESSION_START.json').write_text(json.dumps({'job_id':'fixture','epoch':1}))
    with pytest.raises((ValueError,FileNotFoundError)):
        delivery.compact(part,apply=True,preserve_referenced=True)
    (session/'SESSION_END.json').write_text(json.dumps({'reason':'WORKER_EXIT','returncode':0,'epoch':2}))
    result=delivery.compact(part,apply=True,preserve_referenced=True)
    assert result['status']=='SHARED_CACHE_RECONCILED' and result['net_bytes']>0
    assert cache.path(sha).samefile(shared.path(sha))
    assert cache.path(sha).read_bytes()==payload
    assert shared.path(solo).read_bytes()==b'only copy'
    assert not (part/'preparation/BUNDLE_CACHE.jsonl').exists()
    assert delivery.compact(part,apply=True,preserve_referenced=True)['status']=='NO_UNREFERENCED_BUNDLES'


@pytest.mark.parametrize('mode', ['active', 'ended', 'shared'])
def test_delivery_without_large_files_skips_queue_reads(tmp_path, monkeypatch, mode):
    from trottertracks import rpe_pbs_delivery_retention as delivery

    part = tmp_path/'molecules/H4'/('a'*20)/'independent-search/parts/package'
    shared = mode == 'shared'
    cache = part.parents[3]/'cache/artifacts' if shared else part/'distributed/artifacts'
    small, missing = 'a'*64, 'b'*64
    blob = cache/small[:2]/small
    blob.parent.mkdir(parents=True)
    blob.write_bytes(b'x' * (1024**2-1))
    index = part/'preparation/BUNDLE_CACHE.jsonl'
    index.parent.mkdir(parents=True)
    index.write_text(''.join(json.dumps({'sha256': sha})+'\n' for sha in (small, missing)))

    def unexpected_queue_read(*args, **kwargs):
        pytest.fail('Queue was read without a file meeting the size floor')

    monkeypatch.setattr(delivery, 'protected_delivery_hashes', unexpected_queue_read)
    monkeypatch.setattr(delivery, 'referenced_hashes', unexpected_queue_read)
    assert delivery.candidates(part, active=mode == 'active', shared_cache=shared) == []
    assert blob.is_file()


def test_delivery_completed_only_and_closed_reference_does_not_pin_private_copy(tmp_path,monkeypatch):
    import os,sqlite3,time
    from trottertracks import rpe_pbs_delivery_retention as D, rpe_worker_storage as S
    molecule=tmp_path/'molecules/H4'
    current=molecule/('a'*20)/'independent-search/parts/p';old=molecule/('b'*20)/'independent-search/parts/p'
    terminal='a'*64;orphan='b'*64
    for part in (current,old):
        db=part/'distributed/QUEUE.sqlite3';db.parent.mkdir(parents=True)
        with sqlite3.connect(db) as cx:
            cx.execute('CREATE TABLE jobs(job_id TEXT, method TEXT, state TEXT, request TEXT)')
            cx.execute('INSERT INTO jobs VALUES(?,?,?,?)',('done','PREPARATION:signal','CANCELLED',terminal))
    allocation=old.parents[2]/'allocations/done';allocation.mkdir(parents=True)
    (allocation/'SESSION_START.json').write_text(json.dumps(dict(job_id='fixture',epoch=1)))
    (allocation/'SESSION_END.json').write_text(json.dumps(dict(reason='WORKER_EXIT',returncode=0,epoch=2)))
    (old/'STOP_REQUESTED.json').write_text(json.dumps(dict(reason='PBS_BLOCK_HANDOFF')))
    (current/'preparation').mkdir();(current/'preparation/BUNDLE_CACHE.jsonl').write_text(''.join(json.dumps(dict(sha256=h))+'\n' for h in (terminal,orphan)))
    root=current/'distributed/artifacts'
    for h in (terminal,orphan):
        p=root/h[:2]/h;p.parent.mkdir(parents=True);p.write_bytes(b'x'*1024**2)
    monkeypatch.setattr(S,'filesystem_clock',lambda p:(p.stat().st_dev,time.time_ns()+7200*10**9))
    monkeypatch.setattr(S,'_maintenance_output',lambda *a,**k:'a'*40+' refs/rpe-preparation/input-bundles/inputs-'+'a'*40+'\n')
    assert {sha for sha,_ in D.candidates(current,True,active=True,completion_only=True)}=={terminal}
    assert {sha for sha,_ in D.candidates(current,True,active=True)}=={terminal,orphan}
    # A shared worker copy still has the old terminal locator: protect it.
    shared=molecule/'cache/artifacts'/terminal[:2]/terminal;shared.parent.mkdir(parents=True)
    os.link(root/terminal[:2]/terminal,shared)
    assert D.candidates(current,True,active=True,completion_only=True)==[]
    shared.unlink()
    with sqlite3.connect(old/'distributed/QUEUE.sqlite3') as cx:
        cx.execute("UPDATE jobs SET state='QUEUED'")
    assert D.candidates(current,True,active=True,completion_only=True)==[]
    # A terminal input reference cannot mask another retained owner/detail
    # locator to that same object, even inside a closed old namespace.
    with sqlite3.connect(old/'distributed/QUEUE.sqlite3') as cx:
        cx.execute("UPDATE jobs SET state='CANCELLED'")
        cx.execute('ALTER TABLE jobs ADD COLUMN detail TEXT')
        cx.execute('INSERT INTO jobs VALUES(?,?,?,?,?)',('unresolved','PREPARATION:signal','UNKNOWN','c'*64,
                    json.dumps(dict(saved_input=terminal))))
    assert D.candidates(current,True,active=True,completion_only=True)==[]
    with sqlite3.connect(old/'distributed/QUEUE.sqlite3') as cx:
        cx.execute("DELETE FROM jobs WHERE job_id='done'")
    assert D.candidates(current,True,active=True,completion_only=True)==[]
    with sqlite3.connect(old/'distributed/QUEUE.sqlite3') as cx:
        cx.execute("DELETE FROM jobs")
    with sqlite3.connect(current/'distributed/QUEUE.sqlite3') as cx:
        cx.execute('ALTER TABLE jobs ADD COLUMN adopted_epoch REAL')
        cx.execute("UPDATE jobs SET state='ACCEPTED'")
    assert D.candidates(current,True,active=True,completion_only=True)==[]
    leaf=current/'jobs/PREPARATION:signal/done';leaf.mkdir(parents=True)
    (leaf/'OUTCOME.json').write_text(json.dumps(dict(artifacts={})))
    with sqlite3.connect(current/'distributed/QUEUE.sqlite3') as cx:
        cx.execute('UPDATE jobs SET adopted_epoch=1')
    assert {sha for sha,_ in D.candidates(current,True,active=True,completion_only=True)}=={terminal}
    with sqlite3.connect(current/'distributed/QUEUE.sqlite3') as cx:
        cx.execute('CREATE TABLE preparation_readiness(job_id TEXT,record TEXT)')
        cx.execute('INSERT INTO jobs VALUES(?,?,?,?,?)',('not-adopted','PREPARATION:signal','ACCEPTED','c'*64,None))
        cx.execute('INSERT INTO preparation_readiness VALUES(?,?)',('not-adopted',json.dumps(dict(input_hash=terminal))))
    assert D.candidates(current,True,active=True,completion_only=True)==[]
