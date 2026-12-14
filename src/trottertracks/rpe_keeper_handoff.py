"""Same-allocation poller generations. Only the current poller mutates the spool.

The retiring process execs this module after joining its RPC threads and closing
WORKER.lock. It retains the parent PID of its own supervisors, but releases its
Python heap. Its observation is never a receipt, an exit proof or an admission.
"""
import json
import math
import os
from pathlib import Path
import sys
import time


def _read(path):
    return json.loads(path.read_bytes())


def _publish(path, value):
    tmp = path.with_name(f'.{path.name}.{os.getpid()}')
    tmp.write_text(json.dumps(value, allow_nan=False))
    tmp.replace(path)


def _ticks(pid):
    return int(Path(f'/proc/{pid}/stat').read_bytes().rsplit(b')', 1)[1].split()[19])


def _marker(part, pid):
    return part/'distributed'/f'KEEPER_WATCH.{pid}.json'


def watching(part, pid, controller):
    """Acknowledge only this child after it has relinquished all writer roles."""
    try:
        info = _read(_marker(part, pid))
        return (info['controller'] == controller and info['pid'] == pid
                and info['ticks'] == _ticks(pid) and info['phase'] == 'WATCHING')
    except (OSError, ValueError, IndexError, KeyError, TypeError):
        return False


def retire(part, attempts):
    """Only a live rollover may leave an observer. Old gateways use protocol 1."""
    if not attempts:
        return
    try:
        allocation = Path(os.environ['RPE_PBS_Q3_ALLOCATION_DIR'])
        scope = _read(part/'STOP_REQUESTED.json')['controller_rollover']
        update = _read(allocation/'CONTROL.json')['controller_release_update']
        if (scope['allocation'] != str(allocation) or scope['source'] != update['worker_source']
                or update.get('keeper_handoff') != 1 or not update.get('keep_running_attempts')):
            return
        pid = os.getpid()
        record = dict(pid=pid, controller=os.getppid(), ticks=_ticks(pid), phase='CLOSING',
                      allocation=str(allocation), target=scope['source'],
                      attempts=[str(p.relative_to(part/'worker')) for p in attempts])
        _publish(_marker(part,pid), record)
        os.execv(sys.executable, [sys.executable, '-B', __file__, str(part)])
    except (OSError, KeyError, ValueError, TypeError, IndexError) as error:
        # The supervisor and the durable spool, not this advisory reaper, own
        # the result. Protocol 1 already recovers them on a poller crash.
        print(f'Keeper observer unavailable: {error}', file=sys.stderr)


def outstanding(work, attempts):
    pending = set()
    for name in attempts:
        try:
            record = _read(work/name/'WORKER_STATE.json')
            if record['state'] in ('TRANSFERRED', 'SUPERSEDED'):
                continue
            if record['state'] == 'UNKNOWN':
                detail = record.get('detail') or {}
                if (not detail.get('collection_retry_pending') and
                        (detail.get('resource_released') or not (work/name/'PBS_ATTEMPT_OWNER.json').exists())):
                    continue
        except (OSError, KeyError, TypeError, ValueError):
            pass  # Never infer release from a missing receipt or a storage error.
        pending.add(name)
    return pending


def watch(part):
    path = _marker(part, os.getpid())
    info = _read(path)
    if info['ticks'] != _ticks(os.getpid()) or info['phase'] != 'CLOSING':
        raise ValueError('Stale keeper observer')
    pending = set(info['attempts'])
    _publish(path, dict(info, phase='WATCHING'))
    while True:
        try:
            while os.waitpid(-1, os.WNOHANG)[0]:
                pass
            children = True
        except ChildProcessError:
            children = False
        pending = outstanding(part/'worker', pending)
        if not children and (not pending or (Path(info['allocation'])/'SESSION_END.json').is_file()):
            break
        time.sleep(2)
    path.unlink(missing_ok=True)


def preparation_limit(part):
    """A temporary admission hint bound to the current session, never a STOP."""
    if part is None or not (root := os.environ.get('RPE_PBS_Q3_ALLOCATION_DIR')):
        return None
    try:
        item = _read(Path(root)/'KEEPER_PREPARATION_LIMIT.json')
        seconds = item['seconds']
        if (item['session'] == Path(root).name and item['job'] == os.environ.get('PBS_JOBID')
                and type(seconds) in (int, float) and math.isfinite(seconds) and seconds > 0):
            return seconds
    except (OSError, TypeError, KeyError, ValueError, OverflowError):
        pass
    return None


def deferred(executor, host, row, limit):
    if not limit or not row['request'].get('preparation'):
        return False
    try:
        estimate = executor._preparation_forecast(host, row, include_hchain=True, time_only=True).get('seconds')
    except (OSError, ValueError, KeyError, OverflowError):
        return False  # An unavailable estimate cannot establish a long task.
    return type(estimate) in (float, int) and math.isfinite(estimate) and estimate > limit


if __name__ == '__main__':
    watch(Path(sys.argv[1]))
