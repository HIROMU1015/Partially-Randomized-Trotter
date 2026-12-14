"""Bound /proc tag inspection without blocking a worker or its shutdown."""

import os
from pathlib import Path
import subprocess
import sys
import threading
import time


SCAN_TIMEOUT = 2.0
# Only the membership decision crosses the process boundary. The helper can
# remain in uninterruptible I/O after SIGKILL; the caller never joins it then.
_PROBE_NAME = "rpe-tag-probe"
_PROBE_FD = "rpe-proc-tag-inspection"
_SCAN = f"""
import os
import pathlib
import sys
import time
started = time.monotonic()
try:
    marker = os.memfd_create('{_PROBE_FD}')
    pathlib.Path('/proc/self/comm').write_text('{_PROBE_NAME}')
except (AttributeError, OSError):
    pass
since = int(sys.argv.pop(1)[8:]) if sys.argv[1].startswith('--since=') else 0
targets = {{os.fsencode(value) for value in sys.argv[1:]}}
uid = os.getuid()
def inspect_pid(path):
    try:
        name, rest = (path/'stat').read_bytes().rsplit(b')', 1)
        if name.partition(b'(')[2] == b'{_PROBE_NAME}':
            return False
        fields = rest.split()
        if fields[0] == b'D':
            # A tagged descendant cannot predate its own supervisor.
            # Parent and age alone cannot identify an old Python probe.
            return not since or int(fields[19]) >= since
        if targets.intersection((path/'environ').read_bytes().split(bytes(1))):
            sys.exit(0)
    except (FileNotFoundError, ProcessLookupError):
        pass
    return False

pending = []
try:
    for path in pathlib.Path('/proc').glob('[0-9]*'):
        try:
            if int(path.name) != os.getpid() and path.stat().st_uid == uid:
                if inspect_pid(path):
                    pending.append(path)
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            continue
    # One shared schedule for all blocked PIDs. Most I/O clears in tens
    # of ms, but the observed p99 reached 1.55 s. Leave room for startup.
    for ms in (10, 25, 50, 100, 175, 275, 400, 550, 725, 925, 1150, 1400, 1600, 1800):
        if not pending:
            break
        delay = started + ms/1000 - time.monotonic()
        if delay > 0:
            time.sleep(delay)
        elif ms != 1800:
            continue
        pending = [path for path in pending if inspect_pid(path)]
except (OSError, ValueError, IndexError):
    sys.exit(2)
sys.exit(2 if pending else 1)
"""

_lock = threading.Lock()
_scan = None
_observed = {}
_exit_lock = threading.Lock()
_exit_probe = None


def _cancel(process):
    try:
        process.kill()
    except ProcessLookupError:
        pass
    # Reap even when the caller never polls this tag again. Keep the
    # single-flight slot occupied until the kernel confirms process exit.
    if process.poll() is None and isinstance(getattr(process, 'pid', None), int):
        threading.Thread(target=process.wait, daemon=True, name='rpe-probe-reap').start()


def blocked_probe(pid):
    """Only our own blocked, marked leaf can be left for the next subreaper.

    comm, stat and fd links are kernel metadata. Reading cmdline, maps or
    environ here could block the drain on the very same page fault.
    """
    try:
        path = Path('/proc')/str(pid)
        if (path/'comm').read_bytes().strip() != _PROBE_NAME.encode():
            return False
        fields = (path/'stat').read_bytes().rsplit(b')', 1)[1].split()
        if fields[0] != b'D' or int(fields[1]) != os.getpid():
            return False
        return any(os.readlink(fd) == '/memfd:'+_PROBE_FD+' (deleted)' for fd in (path/'fd').iterdir())
    except (OSError, ValueError, IndexError):
        return False


def _arguments(since):
    return [sys.executable, '-B', '-c', _SCAN] + (['--since='+str(since)] if since else [])


def remains(target, *, wait=True, since=0):
    """Return false only after a completed scan found no matching process.

    Capacity polling uses an asynchronous observation. An end-of-attempt
    proof starts a fresh scan and waits only within its deadline. At most one
    probe is outstanding per caller process, including a killed but unreaped
    probe. Ambiguity always retains the original attempt owner.
    """
    global _scan
    key = (target, since)
    with _lock:
        now = time.monotonic()
        if _scan is not None:
            value, process, deadline, expired = _scan
            code = process.poll()
            if code is None:
                if not expired and now >= deadline:
                    _cancel(process)
                    _scan = value, process, deadline, True
                if deadline <= now or wait or value == key:
                    return True
            else:
                # Only a complete asynchronous scan can release an observed
                # slot, and never a scan that missed its deadline.
                if not expired and now < deadline:
                    _observed[value] = (code != 1, deadline)
                _scan = None
        if not wait:
            for value in tuple(_observed):
                if _observed[value][1] <= now:
                    del _observed[value]
            if key in _observed:
                return _observed[key][0]
            if _scan is not None:
                return True
        try:
            process = subprocess.Popen(_arguments(since) + [target],
                                       stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                       stderr=subprocess.DEVNULL)
        except OSError:
            return True
        deadline = time.monotonic() + SCAN_TIMEOUT
        _scan = key, process, deadline, False
    if not wait:
        return True
    try:
        return process.wait(timeout=max(0., deadline-time.monotonic())) != 1
    except subprocess.TimeoutExpired:
        with _lock:
            if _scan is not None and _scan[1] is process and not _scan[3]:
                _cancel(process)
                _scan = key, process, deadline, True
        return True


def any_remains(targets, *, since=0):
    """One bounded scan for several tags, used only to decide a worker exit.

    The asynchronous observation in remains() decides one tag per call and
    expires after SCAN_TIMEOUT. A worker that ends with many ended attempts
    needs one decision for all of them. Ambiguity, including an earlier
    killed but unreaped probe, keeps the attempts pending.
    """
    global _exit_probe
    targets = sorted(set(targets))
    if not targets:
        return False
    with _exit_lock:
        if _exit_probe is not None:
            if _exit_probe.poll() is None:
                return True
            _exit_probe = None
        try:
            process = subprocess.Popen(_arguments(since) + targets,
                                       stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                       stderr=subprocess.DEVNULL)
        except OSError:
            return True
        try:
            return process.wait(timeout=SCAN_TIMEOUT) != 1
        except subprocess.TimeoutExpired:
            _cancel(process)
            _exit_probe = process
            return True
