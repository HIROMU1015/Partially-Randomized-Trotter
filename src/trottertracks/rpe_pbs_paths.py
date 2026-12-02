"""Shared path rules for the PBS controller and standalone keeper."""
from pathlib import Path
import re


MOLECULES_DIRECTORY = 'molecules'
RESERVED_NODES = 'reserved-nodes'


def hydrogen_chain(value):
    return isinstance(value, str) and re.fullmatch(r'H[1-9][0-9]*', value) is not None


def is_molecule_directory(root):
    return root.parent.name == MOLECULES_DIRECTORY and hydrogen_chain(root.name)


def run_molecule(root):
    if is_molecule_directory(root.parent) and re.fullmatch(r'[0-9a-f]{20}', root.name):
        return root.parent.name
    return None


def runs_base(root):
    return root.parents[2] if run_molecule(root) else root.parent


def decode_run_path(root, namespace, relative=None):
    if not isinstance(namespace, str) or not re.fullmatch(r'[A-Za-z0-9_-]{1,120}', namespace):
        raise ValueError('Unsafe PBS RUN namespace')
    base = runs_base(root)
    if relative is None:
        return (base if namespace == RESERVED_NODES else root.parent)/namespace
    path = Path(relative)
    target = base/path
    if (path.is_absolute() or '..' in path.parts or path.name != namespace
            or not re.fullmatch(r'[0-9a-f]{20}', namespace) or runs_base(target) != base
            or (run_molecule(root) and run_molecule(target) not in (None, run_molecule(root)))):
        raise ValueError('PBS RUN reference lies outside the expected reservation namespace')
    return target


def encode_run_path(root, target):
    if decode_run_path(root, target.name) == target:
        return {}
    relative = str(target.relative_to(runs_base(root)))
    decode_run_path(root, target.name, relative)
    return dict(namespace_path=relative)
