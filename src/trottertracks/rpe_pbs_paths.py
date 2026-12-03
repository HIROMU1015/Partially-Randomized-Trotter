"""Shared path rules for the PBS controller and standalone keeper."""
from pathlib import Path
import os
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

def worker_git_environment(env=None):
    """Scope Git housekeeping to the worker; never change shared Git config."""
    env = dict(os.environ if env is None else env)
    count = int(env.get('GIT_CONFIG_COUNT', '0'))
    for key, value in {'gc.auto': '0', 'gc.autoDetach': 'false', 'maintenance.auto': 'false'}.items():
        matches = [i for i in range(count) if env.get(f'GIT_CONFIG_KEY_{i}', '').lower() == key.lower()]
        if matches and env.get(f'GIT_CONFIG_VALUE_{matches[-1]}') == value:
            continue
        env[f'GIT_CONFIG_KEY_{count}'] = key
        env[f'GIT_CONFIG_VALUE_{count}'] = value
        count += 1
    env['GIT_CONFIG_COUNT'] = str(count)
    return env


def reap_worker_zombies(*, exclude=()):
    """Reap only exited children of this supervisor, at its polling boundary."""
    root = Path(f'/proc/self/task/{os.getpid()}')
    try:
        children = (root/'children').read_text().split()
    except OSError:
        return 0
    reaped = 0
    for name in children:
        try:
            pid = int(name)
            if pid in exclude:
                continue
            fields = Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()
            if fields[0] != 'Z' or int(fields[1]) != os.getpid():
                continue
            observed, _ = os.waitpid(pid, os.WNOHANG)
            reaped += int(observed == pid)
        except (OSError, ValueError, IndexError):
            continue
    return reaped
