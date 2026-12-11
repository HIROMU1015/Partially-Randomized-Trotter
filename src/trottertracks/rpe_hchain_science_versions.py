"""Versions of the scientific outputs produced by a fixed H-chain release.

Change only the entries whose output interpretation or values change. A new
signal model, numerical recipe, circuit lowering, price definition, evaluator,
or change in the result contract requires the affected version to increase.
Scheduling, delivery, logging and equivalent implementation changes retain it.
"""
import ast
from functools import lru_cache
from pathlib import Path

OUTPUT_VERSIONS = {
    'signal': 1,
    'compile': 1,
    'audit': 1,
    'q3': 1,
    'price_preparation': 1,
    'evaluator': 1,
}

VERSION_SOURCE = 'src/trottertracks/rpe_hchain_science_versions.py'
STAGE_OUTPUTS = {
    'signal': ('signal',),
    'compile': ('compile', 'price_preparation'),
    'audit': ('audit', 'price_preparation'),
    'q3': ('q3', 'evaluator'),
}


@lru_cache(maxsize=32)
def output_versions(root):
    """Read the declaration from the selected fixed root without importing it."""
    path = Path(root)/VERSION_SOURCE
    if not path.is_file():
        return {}
    declarations = [node.value for node in ast.parse(path.read_bytes()).body
                    if isinstance(node, ast.Assign) and any(isinstance(target, ast.Name)
                    and target.id == 'OUTPUT_VERSIONS' for target in node.targets)]
    if len(declarations) != 1:
        raise ValueError('Expected one H-chain scientific output version declaration')
    versions = ast.literal_eval(declarations[0])
    if (not isinstance(versions, dict) or set(versions) != set(OUTPUT_VERSIONS)
            or not all(type(version) is int and version > 0 for version in versions.values())):
        raise ValueError('Invalid H-chain scientific output versions')
    return versions


def stage_versions(versions, stage):
    keys = STAGE_OUTPUTS.get(stage, ())
    return {name: versions[name] for name in keys} if versions else {}


def preparation_science_id(request):
    """Identity of the fixed work. The full request still binds each attempt."""
    from .rpe_q3_coordinator import digest

    spec = dict(request['preparation'])
    versions = spec.get('output_versions')
    if not versions:
        return None
    if (spec.get('provider') != 'HCHAIN_SCOPED' or not isinstance(versions, dict)
            or set(versions) != set(STAGE_OUTPUTS.get(spec.get('stage'), ()))
            or any(type(value) is not int or value < 1 for value in versions.values())):
        raise ValueError('Invalid H-chain preparation output versions')
    for key in ('required_adapter_files', 'required_adapter_commit', 'scientific_job_sha256',
                'reissued_preparation', 'supersedes_preparation'):
        spec.pop(key, None)
    return digest(dict({k:v for k,v in request.items() if k != 'request_id'}, preparation=spec))


def compatible_preparation(spec, manifest, *, exact=False):
    """Match explicitly versioned requirements and preserve legacy pins."""
    manifest = manifest or {}
    required = spec.get('required_adapter_files') or {}
    files = manifest.get('files') or {}
    if 'required_adapter_commit' in spec and spec['required_adapter_commit'] != manifest.get('commit'):
        return False
    if want := spec.get('output_versions'):
        have = manifest.get('output_versions') or {}
        if (VERSION_SOURCE not in files or not required.keys() <= files.keys()
                or any(have.get(stage) != version for stage,version in want.items())):
            return False
        if not exact and 'required_adapter_commit' not in spec:
            return True
    return all(files.get(name) == sha for name,sha in required.items())
