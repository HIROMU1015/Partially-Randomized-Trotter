#!/usr/bin/env python3
"""Remove obsolete validator directories of a molecule's prior-Q3 history cache.

`<molecule>/cache/prior-q3-v1/<host>/<digest>/` holds disposable SQLite copies
of exact records already validated from saved job directories. The digest
names the validator sources of one code version; a version only opens its
own digest (other digests are optional read-only index seeds). This keeps
every digest that a live session's code, or an explicitly named code root,
would use, plus anything touched recently, and removes the rest. A removed
digest is rebuilt from the saved job directories if that version runs again.
"""

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess
import sys
import time

DIGEST = re.compile(r'[0-9a-f]{64}')
PROBE = '''
import hashlib, json, sys
sys.path[:0] = [sys.argv[1]+'/scripts', sys.argv[1]+'/src']
from trottertracks import rpe_plan_history_cache as H, rpe_method_optimizer as M, rpe_optimizer_concurrent as C
names = set()
for cls in (M.Executor, C.ConcurrentExecutor, C.DistributedExecutor):
    identity = dict(schema=H.SCHEMA, python=list(sys.version_info[:2]),
                    validator=H._validator_sources(H._validator(object.__new__(cls))))
    names.add(hashlib.sha256(H._json(identity).encode()).hexdigest())
print(json.dumps(sorted(names)))
'''


def read(path):
    try:
        value = json.loads(Path(path).read_bytes())
    except (OSError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


def code_digests(root, python):
    """Digests the code at root would open under this interpreter."""
    output = subprocess.run([python, '-B', '-c', PROBE, str(root)], check=True, timeout=300,
                            stdout=subprocess.PIPE, text=True).stdout
    names = json.loads(output)
    if not names or not all(DIGEST.fullmatch(name) for name in names):
        raise ValueError('Unexpected history cache digest from '+str(root))
    return set(names)


def live_code_roots(molecule):
    roots = set()
    for directory in molecule.iterdir():
        if not re.fullmatch(r'[a-f0-9]{20}', directory.name):
            continue
        for allocation in (directory/'allocations').glob('*'):
            if (allocation/'SESSION_START.json').is_file() and not (allocation/'SESSION_END.json').exists():
                root = read(allocation/'CONTROLLER_ROLLOVER.json').get('worker_root')
                if not root:
                    raise ValueError('Cannot identify the code of live session '+str(allocation))
                roots.add(Path(root))
    return roots


def open_paths(prefix):
    """Paths under prefix that this user's processes on this node hold open or mapped."""
    found = set()
    uid = os.getuid()
    for pid in filter(str.isdigit, os.listdir('/proc')):
        try:
            if os.stat('/proc/'+pid).st_uid != uid:
                continue
            for fd in os.listdir(f'/proc/{pid}/fd'):
                try:
                    target = os.readlink(f'/proc/{pid}/fd/{fd}')
                except OSError:
                    continue
                if target.startswith(prefix):
                    found.add(target)
            with open(f'/proc/{pid}/maps') as maps:
                found.update(line.split()[-1] for line in maps if prefix in line)
        except OSError:
            continue
    return found


def newest_change(directory):
    times = [directory.lstat().st_mtime]
    times.extend(path.lstat().st_mtime for path in directory.iterdir())
    return max(times)


def plan(molecule, keep, *, idle_seconds, local_host, now=None):
    """Return (removable [(directory, bytes)], kept {directory: reason}).

    Open handles can only be checked on this node, so another host's
    directories must also be idle for a day.
    """
    now = time.time() if now is None else now
    base = molecule/'cache'/'prior-q3-v1'
    removable, kept = [], {}
    for host in sorted(path for path in base.iterdir() if path.is_dir() and not path.is_symlink()):
        for directory in sorted(host.iterdir()):
            if directory.is_symlink() or not directory.is_dir() or not DIGEST.fullmatch(directory.name):
                kept[str(directory)] = 'UNEXPECTED_ENTRY'
            elif directory.name in keep:
                kept[str(directory)] = 'LIVE_OR_SELECTED_CODE'
            elif now-newest_change(directory) < (idle_seconds if host.name == local_host
                                                  else max(idle_seconds, 86400)):
                kept[str(directory)] = 'RECENTLY_CHANGED'
            elif any(not path.is_file() or path.is_symlink() for path in directory.iterdir()):
                kept[str(directory)] = 'UNEXPECTED_ENTRY'
            else:
                removable.append((directory, sum(path.lstat().st_blocks*512 for path in directory.iterdir())))
    return removable, kept


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--molecule', type=Path, required=True, help='runs/molecules/<molecule>')
    parser.add_argument('--keep-code', type=Path, action='append', default=[],
                        help='Also keep the digests of this code root (for example the next release)')
    parser.add_argument('--python', default=sys.executable, help='Interpreter the sessions use')
    parser.add_argument('--idle-hours', type=float, default=6.0)
    parser.add_argument('--apply', action='store_true')
    args = parser.parse_args()
    if not os.environ.get('PBS_JOBID') or not args.molecule.is_absolute():
        parser.error('Use an absolute path inside an existing PBS compute allocation')
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from rpe_pbs_file_assignment import on_compute_node
    on_compute_node()
    os.nice(10)
    roots = live_code_roots(args.molecule) | set(args.keep_code)
    keep = set().union(*(code_digests(root, args.python) for root in sorted(roots)))
    host = socket.gethostname().split('.')[0].lower()
    removable, kept = plan(args.molecule, keep, idle_seconds=args.idle_hours*3600, local_host=host)
    removed = 0
    for directory, size in removable:
        held = open_paths(str(directory)+'/')
        if held:
            kept[str(directory)] = 'OPEN_ON_THIS_NODE'
            continue
        if args.apply:
            shutil.rmtree(directory)
            removed += size
        print(json.dumps(dict(event='REMOVED' if args.apply else 'REMOVABLE', directory=str(directory),
                              bytes=size)), flush=True)
    print(json.dumps(dict(event='FINISHED', host=host, code_roots=sorted(map(str, roots)), keep=sorted(keep),
                          kept=kept, removed_bytes=removed,
                          removable_bytes=sum(size for directory, size in removable
                                              if str(directory) not in kept))), flush=True)


if __name__ == '__main__':
    raise SystemExit(main())
