"""Bound /proc tag inspection without blocking a worker or its shutdown."""

import os
import subprocess
import sys
import threading
import time


SCAN_TIMEOUT = 2.0
# Only the membership decision crosses the process boundary. The helper can
# remain in uninterruptible I/O after SIGKILL; the caller never joins it then.
_SCAN = """
import os
import pathlib
import sys
targets = {os.fsencode(value) for value in sys.argv[1:]}
uid = os.getuid()
try:
    for path in pathlib.Path('/proc').glob('[0-9]*'):
        try:
            if int(path.name) != os.getpid() and path.stat().st_uid == uid:
                if targets.intersection((path/'environ').read_bytes().split(bytes(1))):
                    sys.exit(0)
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            continue
except OSError:
    sys.exit(2)
sys.exit(1)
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


def remains(target, *, wait=True):
    """Return false only after a completed scan found no matching process.

    Capacity polling uses an asynchronous observation. An end-of-attempt
    proof starts a fresh scan and waits only within its deadline. At most one
    probe is outstanding per caller process, including a killed but unreaped
    probe. Ambiguity always retains the original attempt owner.
    """
    global _scan
    with _lock:
        now = time.monotonic()
        if _scan is not None:
            value, process, deadline, expired = _scan
            code = process.poll()
            if code is None:
                if not expired and now >= deadline:
                    _cancel(process)
                    _scan = value, process, deadline, True
                if deadline <= now or wait or value == target:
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
            if target in _observed:
                return _observed[target][0]
            if _scan is not None:
                return True
        try:
            process = subprocess.Popen([sys.executable, '-B', '-c', _SCAN, target],
                                       stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                       stderr=subprocess.DEVNULL)
        except OSError:
            return True
        deadline = time.monotonic() + SCAN_TIMEOUT
        _scan = target, process, deadline, False
    if not wait:
        return True
    try:
        return process.wait(timeout=max(0., deadline-time.monotonic())) != 1
    except subprocess.TimeoutExpired:
        with _lock:
            if _scan is not None and _scan[1] is process and not _scan[3]:
                _cancel(process)
                _scan = target, process, deadline, True
        return True


def any_remains(targets):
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
            process = subprocess.Popen([sys.executable, '-B', '-c', _SCAN, *targets],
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
