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
import sys
import zlib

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

# Accepted signal jobs whose controller stopped while assembling the carrier
# or intake. Each tuple binds the two fixed commits and the original OUTCOME.
ARCHIVED_SIGNALS = {
    '8c5c6829581cb60afb0c': (
        'df-stage', '74f3fc72e6f5629b0afab75e9c4de31fadb30f05', 'af93396cd95d79335b9eead97a6777c201acd041',
        'prep-a3983f6d71021a326994c948', '94df5e0759ec4f1c86b9bac51fe0adc3',
        'f3d99949b966cf0fff1fd4b0bb662f7a121fc4b470b79d9afa8de27b2a7b2593',
        '99f6d342a6630640cfce03edbf1f646d741efb89', 'e628a59e25ddc0bcb30048879915001743a4bd715d8ae92d2a1efe90217660a9'),
    '6fd656b88bae89998c24': (
        'intake', 'c682cffd6938f26ce3a81dc1df1c01c05f6eca29', 'b77959b8c2226d5ecc40bb272f90b31c530f9eb1',
        'prep-8017b6cc90040ecad107e88e', '6882fb31ca01412f971e0ac21ae98808',
        '072bbde1cce11a6363b89d266f808067bc598db01b542da3ec792fc1e959ff77',
        '387102d47783777657ee20125cf298159475e14c', 'a1eafaa818172a6fc3875fddfab381985317c218b8405ae9a345cd50da861e8b'),
    'd5c7a0f9b1c263185e4b': (
        'intake', '7b3c01f0cb406b8609e4b7450bf3967b3e28f68c', '58cf232622ecd0b30d284749ffd584c5c5e708c2',
        'prep-164847e65867e1558394a41a', 'b605bb35e0da4c17b552b5793182260a',
        'c798becf057fef060ff1f42ea96b95670ac7afb829c42c3a3eccb72d51ce6a4e',
        '60bfe723b8cb68bef8f581b198c8fac87bd7e3c7', 'b70c6a6d09566ed7849ae8cc3510354da3d311bbf6a36bc1568f5a0b16e4732b'),
}

# These stopped candidates finished metadata planning before any signal
# request was reserved. The frozen configuration must be used on restart.
ARCHIVED_PLANS = {
    '60deb6c449122236fd4e': 'e15b8923b7f7ad9659ac8dbd49a1f1d85a990f91',
    'b84083431009784dafae': 'b342e56d0683e462ab6d8be21c0d979ad7f7052f',
}


def git(repo, *args, input=None):
    return subprocess.check_output(['git','-C',str(repo),*args], input=input,
        env=dict(os.environ,GIT_NO_LAZY_FETCH='1'),stderr=subprocess.PIPE,timeout=20)


def read_git_objects(repo, locations):
    locations = tuple(dict.fromkeys(locations))
    if not locations:
        return {}
    if any(any(delimiter in location for delimiter in '\r\n\0') for location in locations):
        raise ValueError('Non-line archived H4 Git locator')
    result = git(repo, '--no-replace-objects', 'cat-file', '--batch',
                 input=os.fsencode('\n'.join(locations)+'\n'))
    objects = {}
    offset = 0
    for location in locations:
        end = result.index(b'\n', offset)
        line = result[offset:end]
        offset = end + 1
        if line == os.fsencode(location) + b' missing':
            continue
        header = line.split()
        if len(header) != 3 or not header[2].isdigit():
            raise ValueError('Invalid saved H4 Git batch header: '+location)
        oid, kind, size = header
        end = offset + int(size)
        if result[end:end+1] != b'\n':
            raise ValueError('Truncated saved H4 Git object: '+location)
        objects[location] = (oid.decode('ascii'), kind.decode('ascii'), result[offset:end])
        offset = end + 1
    if offset != len(result):
        raise ValueError('Trailing saved H4 Git batch data')
    return objects


def read_git_blobs(repo, locations):
    locations = tuple(dict.fromkeys(locations))
    objects = read_git_objects(repo, locations)
    if len(objects) != len(locations) or any(kind != 'blob' for _, kind, _ in objects.values()):
        raise ValueError('An archived H4 Git blob is unavailable')
    return {location: raw for location, (_, _, raw) in objects.items()}


def missing_objects(repo, objects):
    """Verify supplied typed objects and compare them with the local Git bytes."""
    for oid, (kind, raw) in objects.items():
        header = f'{kind} {len(raw)}\0'.encode('ascii')
        if hashlib.sha1(header + raw).hexdigest() != oid:
            raise ValueError('Saved H4 delivery object differs: '+oid)
    existing = read_git_objects(repo, objects)
    for name, actual in existing.items():
        if actual != (name, *objects[name]):
            raise ValueError('Local saved H4 Git object differs: '+name)
    return set(objects) - existing.keys()


def applies(plan):
    return (plan.get('problem',{}).get('problem',{}).get('system')=='H4'
            and STATE in plan.get('round',{}).get('candidate_completion',{}).get('protected_stops_from',()))


def needs_delivery(payload):
    archived = (payload or {}).get('archived', {})
    return not payload or not {*ARCHIVED_SIGNALS,*ARCHIVED_PLANS}.issubset(archived)


def delivery_inputs(repo, previous=None):
    # No raw results are embedded in public source. Read only the known old
    # fixed checkout, and only verified objects selected by the receipt.
    repo=Path(repo).resolve()
    relative=Path('.rpe-central/releases/romutail-h4-coarse-3ea3427947')
    old=next((parent/relative for parent in (repo,*repo.parents)
              if (parent/relative).is_dir()),None)
    if old is None:
        return None
    payload = dict(previous or {})
    if not payload:
        objects={}
        for name,(kind,oid,sha) in OBJECTS.items():
            if git(old,'rev-parse',COMMIT+':'+CANDIDATE+'/'+name).decode().strip()!=oid:
                raise ValueError('Saved H4 object path changed: '+name)
            raw=git(old,'cat-file',kind,oid)
            if hashlib.sha256(raw).hexdigest()!=sha:
                raise ValueError('Saved H4 object bytes changed: '+name)
            objects[name]=base64.b64encode(raw).decode()
        payload.update(commit=COMMIT,objects=objects)
    archived = dict(payload.get('archived', {}))
    for candidate in (*ARCHIVED_SIGNALS,*ARCHIVED_PLANS):
        if candidate in archived:
            continue
        try:
            archived[candidate] = archived_delivery(old, candidate)
        except (OSError, ValueError, TypeError, KeyError, subprocess.SubprocessError) as error:
            print('Saved H4 signal delivery held for '+candidate+': '+str(error), file=sys.stderr)
    return dict(payload,archived=archived)


def restore_inputs(repo, payload):
    if payload is None:
        return
    if payload.get('commit')!=COMMIT or set(payload.get('objects',{}))!=set(OBJECTS):
        raise ValueError('Saved H4 delivery differs from the fixed receipt')
    verified={}
    for name,(kind,oid,sha) in OBJECTS.items():
        raw=base64.b64decode(payload['objects'][name],validate=True)
        if hashlib.sha256(raw).hexdigest()!=sha:
            raise ValueError('Saved H4 delivery object differs: '+name)
        verified[oid] = (kind, raw)
    missing = missing_objects(repo, verified)
    locations = {f'{COMMIT}:{CANDIDATE}/{name}': oid for name, (_, oid, _) in OBJECTS.items()}
    # Parents precede their descendants. Anchor every object in the already
    # present immutable configuration commit, and never change its ref/HEAD.
    if missing:
        for location, oid in locations.items():
            if git(repo, '--no-replace-objects', 'rev-parse', location).decode().strip() != oid:
                raise ValueError('Saved H4 tree binding differs: '+location)
            if oid in missing:
                kind, raw = verified[oid]
                if git(repo,'hash-object','-w','-t',kind,'--stdin',input=raw).decode().strip()!=oid:
                    raise ValueError('Restored H4 object differs: '+location)
                missing.remove(oid)
    elif git(repo, '--no-replace-objects', 'rev-parse', *locations).decode().splitlines() != list(locations.values()):
        raise ValueError('Saved H4 tree binding differs from the fixed receipt')

    for candidate, objects in payload.get('archived', {}).items():
        if candidate not in ARCHIVED_SIGNALS and candidate not in ARCHIVED_PLANS:
            raise ValueError('Unknown archived H4 signal candidate: '+candidate)
        try:
            restore_archived(repo, candidate, objects)
        except (OSError, ValueError, TypeError, KeyError, zlib.error, subprocess.SubprocessError) as error:
            print('Saved H4 signal recovery held for '+candidate+': '+str(error), file=sys.stderr)


def original_record(record, candidate=None):
    candidate = candidate or KEY
    if candidate == KEY:
        stage, commit = 'df-stage', COMMIT
    elif candidate in ARCHIVED_PLANS:
        stage, commit = 'df-plan', ARCHIVED_PLANS[candidate]
    else:
        stage, commit = ARCHIVED_SIGNALS[candidate][:2]
    path = CANDIDATE if candidate == KEY else str(Path(CANDIDATE).parent/candidate)
    return (record.get('key')==candidate and record.get('method')=='PR_DF'
            and record.get('status')=='HELD_WITH_REASON'
            and record.get('reason')=='IN_PROGRESS_OR_AMBIGUOUS_NO_DUPLICATE:'+stage
            and record.get('failure_class')=='TECHNICAL_INPUT_OR_TOOL_FAILURE'
            and record.get('retry_protected') is True and record.get('scientific_failure') is False
            and record.get('configuration')==dict(commit=commit,path=path+'/CONFIGURATION.json'))


def archived_evidence(repo, candidate, outcome_bytes=None):
    """Recover accepted rounds together with the original fixed reuse inputs."""
    _, commit, request_commit, job, attempt, request_sha, blob, outcome_sha = ARCHIVED_SIGNALS[candidate]
    path = str(Path(CANDIDATE).parent/candidate)
    configuration_ref = dict(commit=commit,path=path+'/CONFIGURATION.json')
    request_ref = dict(commit=request_commit,path=path+'/DF_SIGNAL_REQUEST.json')
    result_ref = dict(commit=commit,path=path+'/df_signals/RESULT.json')

    def locator(ref):
        return ref['commit']+':'+ref['path']

    first = [locator(ref) for ref in (configuration_ref, request_ref, result_ref)]
    if outcome_bytes is None:
        first.append(blob)
    saved = read_git_blobs(repo, first)
    if outcome_bytes is None:
        outcome_bytes = saved[blob]
    if hashlib.sha256(outcome_bytes).hexdigest() != outcome_sha:
        raise ValueError('Archived H4 outcome differs')
    outcome = json.loads(outcome_bytes)
    if (outcome['request_id'], outcome['request_sha256'], outcome['status']) != (job, request_sha, 'PREPARATION_COMPLETE'):
        raise ValueError('Archived H4 outcome does not match its accepted request')

    def accepted(ref):
        raw = saved[locator(ref)]
        if hashlib.sha256(raw).hexdigest() != outcome['artifacts']['workspace/'+ref['path']]:
            raise ValueError('Archived H4 accepted artifact differs: '+ref['path'])
        return json.loads(raw)

    configuration = accepted(configuration_ref)
    frozen = accepted(request_ref)
    result = accepted(result_ref)
    plan = frozen['plan']
    needed = [row['m'] for row in plan['rounds'] if row['decision'] == 'REQUEST']
    reused = [row['saved'] for row in plan['rounds'] if row['decision'] == 'REUSE']
    raw_refs = {str(m):dict(commit=commit,path=path+f'/df_signals/raw/m{m}.json') for m in needed}
    bundles = list({(row['packet']['commit'],row['packet']['path']):row['packet'] for row in reused}.values())
    locations = [locator(ref) for ref in (frozen['configuration'], *raw_refs.values(), *bundles)]
    saved.update(read_git_blobs(repo, [location for location in locations if location not in saved]))
    if (saved[locator(configuration_ref)] != saved[locator(frozen['configuration'])]
            or sorted([*needed, *(saved['m'] for saved in reused)]) != list(range(len(configuration['rounds'])))
            or plan['configuration_id'] != configuration['id'] or result['configuration_id'] != configuration['id']
            or result['status'] != 'REQUESTED_ROUNDS_COMPLETE' or result['requested_rounds'] != needed
            or result['unknown_provider_calls'] != 0 or result['automatic_retry'] is not False
            or result['new_provider_calls'] != len(needed)
            or [(row['m'],row['status']) for row in result['rows']] != [(m,'VALID') for m in needed]):
        raise ValueError('Archived H4 result is incomplete or differs from its fixed plan')
    for row in result['rows']:
        ref = raw_refs[str(row['m'])]
        if row['raw_path'] != ref['path']:
            raise ValueError('Archived H4 raw result path differs')
        accepted(ref)

    # The existing saved-packet validator still checks these against the
    # physical contract. Include dependencies even for unselected packet rounds
    # because that validator treats a packet as one immutable unit.
    refs = [configuration_ref, frozen['configuration'], frozen['tail_descriptor'], request_ref, result_ref, *raw_refs.values(),
            *bundles, *(row['source'] for row in reused)]
    for bundle in bundles:
        packet = json.loads(saved[locator(bundle)])
        refs.extend([packet['configuration_source'], *(mean['source'] for mean in packet['means'])])
    refs = list({(ref['commit'],ref['path']):ref for ref in refs}.values())
    locations = [locator(ref) for ref in refs if locator(ref) not in saved]
    if any(any(delimiter in location for delimiter in '\r\n\0') for location in locations):
        raise ValueError('Non-line archived H4 Git locator')
    present = git(repo, '--no-replace-objects', 'cat-file', '--batch-check=%(objecttype)',
                  input=os.fsencode('\n'.join(locations)+'\n')).splitlines() if locations else []
    if present != [b'blob'] * len(locations):
        raise ValueError('An archived H4 Git blob is unavailable')
    return dict(key=candidate,configuration=configuration,configuration_ref=configuration_ref,plan=plan,
                result=result,obtained=raw_refs,obtained_request=request_ref,job_id=job,attempt_id=attempt,
                request_sha256=request_sha,bundles=bundles,refs=refs)


def archived_plan_evidence(repo, candidate):
    """Read the original stopped controller's completed metadata without a science receipt."""
    commit = ARCHIVED_PLANS[candidate]
    path = str(Path(CANDIDATE).parent/candidate)
    names = ('CONFIGURATION.json','df-plan.INPUT.json','df-plan.STARTED.json','df-plan.json')
    refs = [dict(commit=commit,path=path+'/'+name) for name in names]
    locations = [commit+':'+ref['path'] for ref in refs]
    saved = read_git_blobs(repo, locations)
    configuration, inputs, started, plan = (json.loads(saved[location]) for location in locations)
    if (started.get('science') is not False or inputs['configuration'] != configuration
            or plan['configuration_id'] != configuration['id'] or plan.get('new_signal_calls') != 0
            or plan.get('saved_signal_conflicts')
            or [row['m'] for row in plan['rounds']] != [row['m'] for row in configuration['rounds']]
            or any(row['decision'] not in ('REQUEST','REUSE') for row in plan['rounds'])):
        raise ValueError('Archived H4 plan differs from its metadata-only configuration')
    descriptor = configuration['spec']['split']['lambda_source']
    refs.append(descriptor.get('index',descriptor))
    return dict(key=candidate,configuration=configuration,refs=refs)


def archived_delivery(repo, candidate):
    if candidate in ARCHIVED_PLANS:
        evidence = archived_plan_evidence(repo,candidate)
    else:
        _, _, _, job, _, _, blob, _ = ARCHIVED_SIGNALS[candidate]
        run = Path(CANDIDATE).parents[2]
        outcome = (repo/run/'jobs/PREPARATION:signal'/job/'OUTCOME.json').read_bytes()
        evidence = archived_evidence(repo,candidate,outcome)
    # A sparse checkout may have a commit with only some of these trees.
    # Supply the selected blobs and their ancestor trees by Git object ID.
    expressions = {}
    for ref in evidence['refs']:
        path, commit = Path(ref['path']), ref['commit']
        expressions[commit+':'+path.as_posix()] = 'blob'
        expressions[commit] = 'commit'
        expressions[commit+'^{tree}'] = 'tree'
        for parent in path.parents:
            if parent != Path('.'):
                expressions[commit+':'+parent.as_posix()] = 'tree'
    oids = git(repo,'rev-parse',*expressions).decode().splitlines()
    if len(oids) != len(expressions):
        raise ValueError('Archived H4 Git tree resolution is incomplete')
    def encode(raw):
        return base64.b64encode(zlib.compress(raw)).decode()

    objects = {oid: (kind, encode(git(repo,'cat-file',kind,oid)))
               for oid,kind in dict(zip(oids,expressions.values())).items()}
    if candidate in ARCHIVED_SIGNALS:
        objects[blob] = ('blob',encode(outcome))
    return objects


def restore_archived(repo, candidate, objects):
    verified = {}
    for oid, (kind, encoded) in objects.items():
        if kind not in ('blob','tree','commit'):
            raise ValueError('Unsupported archived H4 Git object type')
        raw = zlib.decompress(base64.b64decode(encoded,validate=True))
        verified[oid] = (kind,raw)
    missing = missing_objects(repo, verified)
    for oid, (kind, raw) in verified.items():
        if oid in missing and git(repo,'hash-object','-w','-t',kind,'--stdin',input=raw).decode().strip() != oid:
            raise ValueError('Restored archived H4 Git object differs: '+oid)
    if candidate in ARCHIVED_PLANS:
        archived_plan_evidence(repo,candidate)
    else:
        archived_evidence(repo,candidate)


def evidence(repo, candidate=None):
    """Read only exact accepted inputs. Missing/mismatching bytes stay held."""
    if candidate is not None and candidate != KEY:
        try:
            return archived_evidence(repo,candidate)
        except (OSError,ValueError,TypeError,KeyError,subprocess.SubprocessError):
            return None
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
        return dict(key=KEY,configuration_ref=dict(commit=COMMIT,path=CANDIDATE+'/CONFIGURATION.json'),
                     obtained=rounds,obtained_request=dict(commit=REQUEST_COMMIT,path=CANDIDATE+'/DF_SIGNAL_REQUEST.json'),
                     result=result,job_id=JOB,attempt_id=ATTEMPT,request_sha256=REQUEST_SHA256,
                     configuration=configuration,plan=frozen['plan'])
    except (OSError,ValueError,TypeError,KeyError,subprocess.SubprocessError):
        return None
