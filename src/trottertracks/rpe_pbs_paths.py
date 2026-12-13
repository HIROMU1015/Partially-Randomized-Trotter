"""Shared path rules for the PBS controller and standalone keeper."""
from pathlib import Path
import os
import re


MOLECULES_DIRECTORY = 'molecules'
RESERVED_NODES = 'reserved-nodes'


def hydrogen_chain(value):
    return isinstance(value, str) and re.fullmatch(r'H[1-9][0-9]*', value) is not None


def adaptive_kappa_percent(settings):
    """The same versioned controller override in UPDATE, ROUND and replay."""
    if 'adaptive_kappa_rule' not in settings:
        return None
    rule = settings['adaptive_kappa_rule']
    if (not isinstance(rule, dict) or set(rule) != {'version', 'relative_percent'}
            or type(rule['version']) is not int or rule['version'] != 1
            or type(rule['relative_percent']) is not int or rule['relative_percent'] not in (5, 10, 20)):
        raise ValueError('Invalid adaptive κ rule: expected version 1 and 5, 10 or 20 percent')
    return rule['relative_percent']


def uses_fixed_h2_shot_grid(plan):
    problem = plan.get('problem') or {}
    return (problem.get('problem', {}).get('system') == 'H2'
            and problem.get('search', {}).get('scaled_shots', {}).get('h2_mk_expansion') is True
            and bool(plan.get('round', {}).get('hchain')))


def offline_controller_release(plan, pbs):
    pinned = pbs.get('offline_fixed_controller')
    if pinned is not None:
        if (not uses_fixed_h2_shot_grid(plan) or not pbs.get('offline_common_controller')
                or not isinstance(pinned, dict) or set(pinned) != {'worker_root', 'worker_source'}
                or not isinstance(pinned['worker_root'], str) or not Path(pinned['worker_root']).is_absolute()
                or not isinstance(pinned['worker_source'], str)
                or not re.fullmatch(r'[0-9a-f]{40}', pinned['worker_source'])):
            raise ValueError('Invalid fixed H2 controller release binding')
        return pinned
    return pbs


def offline_controller_command(plan, pbs, entry, *options, fixed_root=None):
    """Use the selected controller and the RUN's fixed checkout in all PBS entry points."""
    release = offline_controller_release(plan, pbs)
    launcher = Path(release['worker_root'])/'scripts/run_rpe_pbs_controller.py'
    settings = plan['settings']
    if fixed_root is None:
        fixed_root = settings['code_root']
    return [settings['interpreter'], '-B', str(launcher), str(fixed_root),
            release['worker_source'], entry, *options]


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
