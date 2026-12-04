"""Exact saved H4 signal receipt repair, without invoking a scientific provider.

The 2026-11-26 continuation snapshot retained a technical df-stage hold.
The original queue adopted all thirteen raw rounds before the metadata layer
lost its return marker. The original receipt's SHA256s identify the raw bytes;
the later existing Git tree names those same bytes. Deliver only missing
immutable objects, never a new attempt or an updated scientific configuration.
"""
import base64
import hashlib
import json
from pathlib import Path
import os
import subprocess

STATE = {'commit':'b8d5f9d48409f23f2a9d01f7b9fa0a69d2ec33e3','path':'STATE.json'}
KEY = '3bcf336f2660c19baef4'
JOB = 'prep-b0ffaf643dcd7587d2d981a8'
ATTEMPT = '8f6b1e4e3a224101877811ad6c24b562'
REQUEST_SHA256 = '05c9c9af6443e32ae05ebce0b458c84838d16d9ebdeefeea691f24b9b9f6a5ee'
CANDIDATE = 'search-evidence/search-78ee25e2f10dcaccee5c/completion/candidates/3bcf336f2660c19baef4'
COMMIT = 'd99d43e3ed4f27612eeea30c8b2a8886ed9e5c51'
REQUEST_COMMIT = '09df978186fe9e64c705c800388db4ca683947fd'
# kind, Git object ID, exact original bytes (accepted artifact SHA256 for blobs).
OBJECTS = {
    'df_signals': ('tree', '83a1ecd712893a3178aa3d5fc4ff0053eee53b9b', 'c0e85e6a726bc2a57f174320a0ca1ab5fec8ed1944dbaaafd6f66fa014187e1b'),
    'df_signals/raw': ('tree', 'ba2377d682b3f4b152a01ff247f9eb6d3cc64282', '830b4245ab2cd7f76d64513fa98c95d85112974c129487db972a27d62540f68f'),
    'CONFIGURATION.json': ('blob', '7076a79590d310c457b5b7f8426e194c1795017f', '45440d2bf3d0a41e3437e55c7e8257f171b1beaba531d765a5582f08380bfb66'),
    'DF_SIGNAL_REQUEST.json': ('blob', 'c4b4ca0cff11d40587b0f8c308e749a58e1409e7', 'c73adce76af6f93e51615ceb00100238d6c3eb5a3ff89d5116ffb1a1b6ba4c40'),
    'df_signals/RESULT.json': ('blob', 'f9f59cd6285202aca9941b777f70f811504e88af', '7a1f7b90a17daad6872ffc573fce6330c4f509d8cd38f3cff4c81da327f29fed'),
    'df_signals/raw/m0.json': ('blob', '6e698b33ace0f8afbfc7980ce184373b54d716fe', 'd0caebeb824044d389d3a56fc8257703afb27780e4255fe994803fc4053c17d8'),
    'df_signals/raw/m1.json': ('blob', '54424d46a4adba07bc69879bb17c524603a18d95', '25ca0a6333645a324772781a126f5504d1194e84131a05b05d8974ef64817a5c'),
    'df_signals/raw/m2.json': ('blob', '753133c4043f3412f4b5eab4196f5154441605b5', 'a97c2088f07e230137a9a311dec0f144cf33874605e7b9901483b1cdb9b55f1a'),
    'df_signals/raw/m3.json': ('blob', '8998625af350ad031d86e680a37fd5bca5d48fdc', 'fe32d6dbc839fdd216859a213ec0366858bb7f2a25627da255d657dc90e0b2d1'),
    'df_signals/raw/m4.json': ('blob', 'e948e6cc9b6c43749303486d136cc8a4ccabb23c', 'fb8f4943aa6ab5733490c9ee4bf5351bb99e8b756a566ba0beff8bf2f533766f'),
    'df_signals/raw/m5.json': ('blob', '9e3b5d711e99f93fd9d0723aaae82ca37556d9ad', 'c6ae5a707df573f884a0d5aa4b4435d7a19ab79bdb9fd885acb2ce82e761ab38'),
    'df_signals/raw/m6.json': ('blob', 'ebe2a3c1e859f3c8034a36be5be8e438dd2472bd', 'b5790a8c73735e5df90215de81be476ae96ca3f65ed49f77d26167fed29b2c77'),
    'df_signals/raw/m7.json': ('blob', 'e75532f375063ea2db50e4fb00e85e3d964f7a15', 'c4ce28cc3a6a59474511bee2ae84a5d1c85f691e3869ef3e5ac77e1a8282af02'),
    'df_signals/raw/m8.json': ('blob', '05e876628195fe9b733a2ae83c59b297fc38a8f5', 'b18a7e8fc4936e082023ea053280719bd785688578e4ee94863d9307b822d6ea'),
    'df_signals/raw/m9.json': ('blob', '94a64b28c3a454e94a2672ef1af41d7d1da9f0fa', 'abb744254342d617ccd3c0e37615c1b5e73eaf30ce9a7735637a2501daed0b5a'),
    'df_signals/raw/m10.json': ('blob', 'c6671b868cde5f38d4ebacc7a56e5ef3fe7e6896', '7a6791ee0672b33aa2f6aed4d3dd31d376f37b7386a893eff9b61ca087c58829'),
    'df_signals/raw/m11.json': ('blob', '6698b01149134e22d6ac0bd0dd691ac4ad745643', '3925c2746660b51b8390c1ddd65d8a2e90ea090ecc22572ee45516649d81e738'),
    'df_signals/raw/m12.json': ('blob', 'a91bf1b01cd16ddf2b8c8c1a6cda70a63c439a5d', 'a3055fb200fee846c2be739ea1c767c85fae8bdfd4699f0f70393abf4c8fc3f4'),
}


def git(repo, *args, input=None):
    return subprocess.check_output(['git','-C',str(repo),*args], input=input,
        env=dict(os.environ,GIT_NO_LAZY_FETCH='1'),stderr=subprocess.PIPE,timeout=20)


def applies(plan):
    return (plan.get('problem',{}).get('problem',{}).get('system')=='H4'
            and STATE in plan.get('round',{}).get('candidate_completion',{}).get('protected_stops_from',()))


def delivery_inputs(repo):
    # No raw results are embedded in public source. Read only the known old
    # fixed checkout, and only verified objects selected by the receipt.
    repo=Path(repo).resolve()
    relative=Path('.rpe-central/releases/romutail-h4-coarse-3ea3427947')
    old=next((parent/relative for parent in (repo,*repo.parents)
              if (parent/relative).is_dir()),None)
    if old is None:
        return None
    payload={}
    for name,(kind,oid,sha) in OBJECTS.items():
        if git(old,'rev-parse',COMMIT+':'+CANDIDATE+'/'+name).decode().strip()!=oid:
            raise ValueError('Saved H4 object path changed: '+name)
        raw=git(old,'cat-file',kind,oid)
        if hashlib.sha256(raw).hexdigest()!=sha:
            raise ValueError('Saved H4 object bytes changed: '+name)
        payload[name]=base64.b64encode(raw).decode()
    return dict(commit=COMMIT,objects=payload)


def restore_inputs(repo, payload):
    if payload is None:
        return
    if payload.get('commit')!=COMMIT or set(payload.get('objects',{}))!=set(OBJECTS):
        raise ValueError('Saved H4 delivery differs from the fixed receipt')
    verified={}
    for name,(kind,oid,sha) in OBJECTS.items():
        raw=base64.b64decode(payload['objects'][name],validate=True)
        if (hashlib.sha256(raw).hexdigest()!=sha
                or git(repo,'hash-object','-t',kind,'--stdin',input=raw).decode().strip()!=oid):
            raise ValueError('Saved H4 delivery object differs: '+name)
        verified[name]=raw
    # Parents precede their descendants. Anchor every object in the already
    # present immutable configuration commit, and never change its ref/HEAD.
    for name,(kind,oid,_) in OBJECTS.items():
        if git(repo,'rev-parse',COMMIT+':'+CANDIDATE+'/'+name).decode().strip()!=oid:
            raise ValueError('Saved H4 tree binding differs: '+name)
        try:
            present=git(repo,'cat-file',kind,oid)==verified[name]
        except subprocess.CalledProcessError:
            present=False
        if not present:
            if git(repo,'hash-object','-w','-t',kind,'--stdin',input=verified[name]).decode().strip()!=oid:
                raise ValueError('Restored H4 object differs: '+name)


def original_record(record):
    return (record.get('key')==KEY and record.get('method')=='PR_DF'
            and record.get('status')=='HELD_WITH_REASON'
            and record.get('reason')=='IN_PROGRESS_OR_AMBIGUOUS_NO_DUPLICATE:df-stage'
            and record.get('failure_class')=='TECHNICAL_INPUT_OR_TOOL_FAILURE'
            and record.get('retry_protected') is True and record.get('scientific_failure') is False
            and record.get('configuration')==dict(commit=COMMIT,path=CANDIDATE+'/CONFIGURATION.json'))


def evidence(repo):
    """Read only exact accepted inputs. Missing/mismatching bytes stay held."""
    def checked(name,commit=COMMIT):
        raw=git(repo,'show',commit+':'+CANDIDATE+'/'+name)
        if hashlib.sha256(raw).hexdigest()!=OBJECTS[name][2]:
            raise ValueError('Saved H4 artifact differs from its accepted receipt: '+name)
        return json.loads(raw)
    try:
        configuration=checked('CONFIGURATION.json')
        frozen=checked('DF_SIGNAL_REQUEST.json',REQUEST_COMMIT)
        result=checked('df_signals/RESULT.json')
        rounds={str(m):dict(commit=COMMIT,path=CANDIDATE+f'/df_signals/raw/m{m}.json') for m in range(13)}
        if (frozen['plan']['configuration_id']!=configuration['id']
                or result['configuration_id']!=configuration['id']
                or result['status']!='REQUESTED_ROUNDS_COMPLETE'
                or result['requested_rounds']!=list(range(13))
                or result['new_provider_calls']!=13 or result['unknown_provider_calls']!=0
                or result['automatic_retry'] is not False
                or len(result['rows'])!=13 or len(frozen['plan']['rounds'])!=13
                or any(row['decision']!='REQUEST' for row in frozen['plan']['rounds'])
                or {str(r['m']):r['raw_path'] for r in result['rows'] if r['status']=='VALID'}!={m:loc['path'] for m,loc in rounds.items()}):
            return None
        for m in rounds:
            checked('df_signals/raw/m'+m+'.json')
        return dict(obtained=rounds,obtained_request=dict(commit=REQUEST_COMMIT,path=CANDIDATE+'/DF_SIGNAL_REQUEST.json'),
                     result=result,job_id=JOB,attempt_id=ATTEMPT,request_sha256=REQUEST_SHA256,
                     configuration=configuration,plan=frozen['plan'])
    except (OSError,ValueError,TypeError,KeyError,subprocess.SubprocessError):
        return None
