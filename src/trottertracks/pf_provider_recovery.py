"""Restore the fixed inputs shared by PF planning and metadata publication."""
import base64
import json
import os
from pathlib import Path
import re
import stat
import subprocess
from tempfile import NamedTemporaryFile


NATIVE_INPUT = 'references/h46_m5_tol_pilot_inputs_v1.json'
# Older sparse PBS provider releases failed native Git publication on each
# of these fixed blobs. Only paths tracked at the supplied SHA are delivered.
PUBLICATION_INPUTS = ('.gitignore', 'artifacts/validation_manifest.json',
                      'docs/research/d_full_pf_s2_2h_q3_e2e_20261116/first_snapshot/INVOCATIONS.jsonl')
INPUTS = (NATIVE_INPUT, *PUBLICATION_INPUTS)
PREFLIGHT_PUBLICATION = 'Fix distributed PF input plan and duplicate preflight'


def base_provider(provider, entry):
    """Resolve the original producer pinned by the recheck contract."""
    if not provider.get('base_source') or not isinstance(entry, str):
        return None
    path = Path(entry)
    if path.is_absolute() and path.parts[-2:] == ('scripts', 'prepare_pf_candidate.py'):
        return dict(root=str(path.parents[1]), source=provider['base_source'])
    return None


def git(repo, *args, input=None):
    return subprocess.check_output(['git', '-C', str(repo), *args], input=input,
                                   env=dict(os.environ, GIT_NO_LAZY_FETCH='1'),
                                   stderr=subprocess.PIPE, timeout=20)


def fixed_blobs(repo, source, paths=INPUTS):
    if not isinstance(source, str) or not re.fullmatch(r'[0-9a-f]{40}', source):
        raise ValueError('PF input recovery requires a full fixed commit')
    bindings = {}
    for row in git(repo, '--literal-pathspecs', 'ls-tree', '-z', source, '--', *sorted(paths)).split(b'\0'):
        if row:
            header, name = row.split(b'\t', 1)
            mode, kind, oid = header.decode().split()
            if kind == 'blob' and mode in ('100644', '100755'):
                bindings[name.decode()] = (oid, int(mode, 8) & 0o777)
    return bindings


def delivery_inputs(provider, evidence_repo, paths=INPUTS):
    """Read the exact small dependency set on the delivery side."""
    source = provider['source']
    blobs = {}
    for repo in dict.fromkeys((Path(provider['root']), Path(evidence_repo))):
        if not repo.is_dir():
            continue
        try:
            bindings = fixed_blobs(repo, source, paths)
        except (OSError, subprocess.SubprocessError):
            continue
        for name, (oid, _) in bindings.items():
            if name in blobs:
                continue
            try:
                blobs[name] = base64.b64encode(git(repo, 'cat-file', 'blob', oid)).decode()
            except (OSError, subprocess.SubprocessError):
                continue
        if set(blobs) == set(paths):
            break
    return dict(source=source, blobs=blobs)


def restore_inputs(provider, payload=None, *, evidence_repo=None, reported=()):
    """Install only blobs named by the fixed tree; materialize the native input."""
    repo = Path(provider['root']).resolve()
    source = provider['source']
    if git(repo, 'rev-parse', 'HEAD').decode().strip() != source:
        raise ValueError('PF provider HEAD differs from its fixed commit')
    bindings = fixed_blobs(repo, source, set(INPUTS) | {name for name, _ in reported})
    bindings = {name: binding for name, binding in bindings.items()
                if name in INPUTS or (name, binding[0]) in reported}
    incoming = {}
    if payload is not None:
        if not isinstance(payload, dict) or payload.get('source') != source:
            raise ValueError('PF delivery does not name the fixed provider commit')
        incoming = payload.get('blobs')
        if (not isinstance(incoming, dict) or not set(incoming) <= bindings.keys()
                or not all(isinstance(data, str) for data in incoming.values())):
            raise ValueError('PF delivery contains objects outside the fixed provider inputs')
    if not bindings:
        return {}
    oids = sorted({oid for oid, _ in bindings.values()})
    inventory = git(repo, 'cat-file', '--batch-check', input=('\n'.join(oids)+'\n').encode()).splitlines()
    if len(inventory) != len(oids):
        raise ValueError('Incomplete PF Git object inventory')
    available = {oid for oid, item in zip(oids, inventory)
                 if item.split()[:2] == [oid.encode(), b'blob']}
    if evidence_repo is not None and any(oid not in available and name not in incoming
                                         for name, (oid, _) in bindings.items()):
        needed = {name for name, (oid, _) in bindings.items() if oid not in available}
        locally_staged = delivery_inputs(provider, evidence_repo, needed)['blobs']
        incoming = {**{name: data for name, data in locally_staged.items() if name in bindings}, **incoming}
    supplied = {}
    for name, encoded in incoming.items():
        data = base64.b64decode(encoded, validate=True)
        if git(repo, 'hash-object', '--stdin', input=data).decode().strip() != bindings[name][0]:
            raise ValueError('Delivered PF Git object differs: '+name)
        supplied[name] = data
    for name, data in supplied.items():
        oid, _ = bindings[name]
        if oid not in available:
            if git(repo, 'hash-object', '-w', '--stdin', input=data).decode().strip() != oid:
                raise ValueError('Installed PF Git object differs: '+name)
            available.add(oid)
    verified = {name: oid for name, (oid, _) in bindings.items() if oid in available}
    if NATIVE_INPUT in verified:
        native = repo/NATIVE_INPUT
        if native.resolve() != native or native.is_symlink():
            raise ValueError('Invalid fixed PF input path')
        oid, mode = bindings[NATIVE_INPUT]
        data = git(repo, 'cat-file', 'blob', oid)
        native.parent.mkdir(exist_ok=True)
        if not native.exists():
            with NamedTemporaryFile(dir=native.parent) as temporary:
                temporary.write(data)
                temporary.flush()
                os.fchmod(temporary.fileno(), mode)
                try:
                    os.link(temporary.name, native)
                except FileExistsError:
                    pass
        if not stat.S_ISREG(native.lstat().st_mode) or native.read_bytes() != data:
            raise ValueError('Existing PF native input differs from the fixed blob')
    return verified


def failed_preflight_publication(reason):
    """Recognize the failed Git save even in legacy, truncated stderr."""
    return (isinstance(reason, str) and reason.startswith('PF_METADATA_PREFLIGHT_HOLD:')
            and f"publication=publish([out],'{PREFLIGHT_PUBLICATION}')" in reason
            and f"'commit', '-m', '{PREFLIGHT_PUBLICATION}']' returned non-zero exit status" in reason)


def reported_missing_blobs(reason):
    """Select the paths and object IDs printed by Git, never arbitrary refs."""
    matches = re.findall(r"^(?:PF_METADATA_PREFLIGHT_HOLD:)?error: invalid object "
                         r"100(?:644|755) ([0-9a-f]{40}) for '([^'\r\n]+)'$",
                         reason, re.MULTILINE)
    return {(name, oid) for oid, name in matches
            if not Path(name).is_absolute() and Path(name).as_posix() == name and '..' not in Path(name).parts}


def pending_blob_reports(records, source):
    return {binding for row in records.values()
            if row.get('status') == 'PREPARATION_INCOMPLETE'
            and row.get('price_recheck_provider_source') == source
            and failed_preflight_publication(row.get('reason'))
            for binding in reported_missing_blobs(row['reason'])}


def owns_unpublished_preflight(leaf, cid, provider):
    """The saved plan reached publication, with no later stage in this leaf."""
    workspace = leaf/'provider_workspace'
    output = workspace/'docs/research/distributed_selected_pf'/cid
    try:
        fixed = json.loads((leaf/'PROVIDER_SOURCE.json').read_bytes())
        [plan] = json.loads((leaf/'PLAN_RESPONSE.json').read_bytes())['items']
        request = json.loads((output/'preflight.METADATA_INPUT.json').read_bytes())
        if (output.resolve() != output or fixed['source'] != provider['source']
                or Path(fixed['root']).resolve() != Path(provider['root']).resolve()
                or plan['status'] != 'PLAN_ONLY' or plan['configuration_id'] != cid or Path(plan['output']) != output
                or request['phase'] != 'preflight' or request['source']['commit'] != provider['source']
                or not all((output/name).is_file() for name in ('CONFIGURATION.json', 'PLAN.json', 'PREFLIGHT.json'))):
            return False
        before_science = {'CONFIGURATION.json', 'PLAN.json', 'PREFLIGHT.json',
                          'PREFLIGHT_EXECUTION.json', 'preflight.METADATA_INPUT.json', 'STAGES.jsonl'}
        return all(p.name in before_science and p.is_file() and not p.is_symlink() for p in output.iterdir())
    except (OSError, ValueError, KeyError, TypeError):
        return False
