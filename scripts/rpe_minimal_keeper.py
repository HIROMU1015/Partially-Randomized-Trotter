"""Stable PBS reservation owner. Control changes never cause the owner to exit."""
import json
import os
import shutil
import tempfile
import subprocess
import sys
import time
from pathlib import Path


def local_code(control, node):
    source = Path(control['code'])
    if not control.get('local_code', True):
        return source
    base = Path(os.environ.get('RPE_LITE_LOCAL', tempfile.gettempdir()))
    directory = base/f'rpe-lite-{os.getuid()}'/'code'/node
    directory.mkdir(exist_ok=True, parents=True)
    target = directory/str(control['version'])
    if not target.exists():
        stage = Path(tempfile.mkdtemp(dir=directory))
        for name in ('src', 'scripts'):
            shutil.copytree(source/name, stage/name, ignore=shutil.ignore_patterns('__pycache__'))
        stage.rename(target)
    return target


def supervise(path, node, *, poll=2):
    children = {}
    cleanup = None
    while True:
        try:
            control = json.loads(path.read_bytes())
            root = Path(control['run'])
            state = control['state']
            entry = local_code(control, node)/'scripts/run_rpe_minimal.py'
            roles = ['worker'] + (['planner'] if control.get('planner') == node else [])
            for role in roles:
                child = children.get(role)
                if child and child.poll() is None:
                    continue
                if state == 'stopped':
                    if role != 'worker' or cleanup == root:
                        continue
                    # Collect finished wrappers and stop survivors even after a crash.
                    cleanup = root
                elif state in ('running', 'paused'):
                    cleanup = None
                else:
                    continue
                children[role] = subprocess.Popen(
                    [sys.executable, '-B', str(entry), role, str(path), node, str(root), str(control['version'])])
        except (OSError, ValueError, KeyError) as exc:
            print(exc, file=sys.stderr, flush=True)
        time.sleep(poll)


if __name__ == '__main__':
    supervise(Path(sys.argv[1]).resolve(), sys.argv[2])
