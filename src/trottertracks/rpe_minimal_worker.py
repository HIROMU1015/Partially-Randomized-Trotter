"""One polling worker per PBS node. All science runs in fresh process groups."""
import sys
import contextlib
import math
import resource
import json
import os
import shutil
import signal
import subprocess
import tempfile
import time
from collections import deque
from pathlib import Path

from .rpe_minimal_local import local_dir, stage_inputs
from .rpe_minimal_store import (Streams, append, legacy_failure, publish, read, recover, replace, result_path)


def available_memory():
    with open('/proc/meminfo') as f:
        return next(int(line.split()[1])*1024 for line in f if line.startswith('MemAvailable:'))


def kill_group(pgid):
    try:
        os.killpg(pgid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def command(run, task, work):
    request = task['request']
    replace(work/'REQUEST.json', request)
    if 'preparation' in request:
        if adapter := task.get('samer_adapter') or task.get('precision_adapter'):
            if task.get('serial_axes'):
                adapter = dict(adapter, task_cpu_count=1)
            entry = Path(adapter['preparation_adapter_root'])/'scripts/rpe_minimal_preparation.py'
            return [run['preparation_python'], '-B', str(entry), str(work), str(run['run_file']),
                    json.dumps(adapter)]
        entry = run['preparation_entry']
        spec = request['preparation']
        if (run.get('molecule') == 'H6' and spec['stage'] == 'signal'
                and 'src/trottertracks/rpe_hchain_mapper.py' in spec.get('required_adapter_files',{})):
            entry = str(Path(__file__).resolve().parents[2]/'scripts/rpe_minimal_preparation.py')
        return [run['preparation_python'], '-B', entry, str(work), str(run['run_file'])]
    if request['route']['kind'] != 'hchain_scoped_q3':
        raise ValueError('Only scoped H-chain requests are supported')
    resolved = dict(request, hchain_input_cache=run['inputs'])
    if 'view_commit' in request['route']:
        resolved['route'] = dict(request['route'], view=run['views'][request['route']['view_commit']])
    resolved['execution_profile'] = dict(request['execution_profile'], dp_workers=1)
    replace(work/'input.json', resolved)
    replace(work/'views.json', run['views'])
    return [run['python'], '-B', str(Path(run['science_root'])/'scripts/run_rpe_optimizer_q3_job.py'),
            '--mode', 'execute', '--output', str(work), '--request', str(work/'input.json'),
            '--route-views', str(work/'views.json')]


def identity(pid):
    try:
        fields = Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()
        return None if fields[0] == 'Z' else int(fields[19])
    except (ProcessLookupError, FileNotFoundError):
        return None


def process_stat(pid, group):
    with open(f'/proc/{pid}/stat', 'rb') as stream:
        fields = stream.read().rsplit(b')', 1)[1].split()
    if int(fields[2]) != group or int(fields[3]) != group or fields[0] in (b'D', b'Z'):
        raise ValueError('Changed process group or blocked process')
    return int(fields[19]), fields[0], sum(map(int, fields[11:15]))


def children(pid):
    tasks = f'/proc/{pid}/task'
    result = []
    for thread in os.listdir(tasks):
        with open(f'{tasks}/{thread}/children', 'rb') as stream:
            result.extend(map(int, stream.read().split()))
    return result


def sleeping_provider(info):
    # The session leader runs wrapper(), its one child writes the preparation
    # receipt. Neither may be signalled. Only the next level is the provider.
    group = info['pid']
    if group != info['pgid'] or process_stat(group, group)[0] != info['ticks']:
        return
    adapter, = children(group)
    adapter_start = process_stat(adapter, group)[0]
    provider, = children(adapter)
    todo = [provider]
    tree = {}
    cpu = 0
    for pid in todo:
        if pid in (group, adapter) or pid in tree:
            return
        start, state, ticks = process_stat(pid, group)
        if state != b'S':
            return
        tree[pid] = start
        cpu += ticks
        todo.extend(children(pid))
    return (adapter, adapter_start, tree), cpu


def kill_provider(group, tree):
    # Stop the provider first so a Pool cannot replace a killed child.
    # Its children can be reparented but must still belong to this session.
    killed = False
    for pid, start in tree.items():
        try:
            current, state, _ = process_stat(pid, group)
            if current != start or (not killed and state != b'S'):
                if not killed:
                    return False
                continue
            os.kill(pid, signal.SIGKILL)
            killed = True
        except (OSError, ValueError, IndexError):
            if not killed:
                return False
    return killed


def wrapper():
    # EOF before delivery means the worker disappeared before registering this group.
    packet = sys.stdin.buffer.read()
    if not packet:
        return
    root, marker, task, info = json.loads(packet)
    run = dict(read(Path(root)/'RUN.json'), run_file=str(Path(root)/'RUN.json'))
    local = Path(marker).parent.parent
    work = Path(tempfile.mkdtemp(dir=local, prefix='rpe-'))
    try:
        init = time.monotonic()
        run['inputs'] = str(stage_inputs(task['request'], Path(run['inputs']), work, Path(root)/'results/inputs'))
        input_seconds = time.monotonic()-init
        cmd = command(run, task, work)
        start = time.time()
        with (work/'body.log').open('wb') as log:
            code = subprocess.call(cmd, cwd=work, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
        if code:
            raise ValueError(f'exit {code}')
        usage = resource.getrusage(resource.RUSAGE_CHILDREN)
        metrics = dict(node=info['node'], version=info['version'], started=start, ended=time.time(),
                       startup_seconds=init-info['launch'], input_seconds=input_seconds,
                       cpu_seconds=usage.ru_utime+usage.ru_stime, peak_bytes=usage.ru_maxrss*1024,
                       exit_code=code)
        if task.get('compile_shape'):
            metrics.update(compile_shape=task['compile_shape'], serial_axes=task.get('serial_axes', False))
        if task.get('standby'):
            metrics['standby'] = True
        row = publish(Path(root), task, work, metrics)
        info['finished'] = True
        if 'difference' in row:
            info['difference'] = row['difference']
    except Exception as exc:
        info['error'] = f'{exc} in {work}'
        # Keep the request, log and any partial outputs as failure evidence.
        shutil.rmtree(work/'input-cas', ignore_errors=True)
        with contextlib.suppress(OSError):
            (work/'input.json').unlink(missing_ok=True)
    replace(Path(marker), info)
    if 'finished' in info:
        shutil.rmtree(work, ignore_errors=True)


def archived_compile(row, holds):
    # An explicit future release preserves the original immutable failure.
    # Never move a pointer during intake, or infer permission from a signal.
    if not holds or row.get('outcome_status') != 'PREPARATION_FAILED':
        return False
    entry = holds.get(row['key'])
    if not entry or not entry.get('release') or row['kind'] != 'PREPARATION:compile':
        return False
    path = Path(row['directory']).with_suffix('.held')
    return (entry['output'] in row.get('outputs', ()) and path.is_symlink()
            and read(path/'RESULT.json')['key'] == row['key'])


class Worker:
    def __init__(self, root, node, version, *, memory=available_memory, clock=time.monotonic, held_compile=None):
        self.root, self.node, self.clock = root, node, clock
        self.directory = root/'nodes'/node
        self.directory.mkdir(parents=True, exist_ok=True)
        self.local = local_dir(root, node)
        self.markers = self.local/'running'
        self.local.mkdir(exist_ok=True, parents=True)
        self.markers.mkdir(exist_ok=True, parents=True)
        self.index = root/'index'/(node+'.jsonl')
        self.version, self.memory = version, memory
        self.active, self.queue, self.errors = {}, {}, {}
        self.held_compile = held_compile or {}
        self.streams = Streams()
        self.heartbeat = self.directory/'heartbeat.json'
        self.received = 0
        self.seq = 0
        self.sleeping = {}
        self.next_check = 0
        self.stall_killed = 0
        self.stall_killed_keys = []
        with contextlib.suppress(FileNotFoundError):
            previous = read(self.heartbeat)
            self.stall_killed = previous.get('stall_killed', 0)
            self.stall_killed_keys = previous.get('stall_killed_keys', [])
            self.seq, self.errors = previous['seq'], previous.get('errors', {})
        self.next_beat = 0
        self.children = []
        self.boot = Path('/proc/sys/kernel/random/boot_id').read_text().strip()
        # A restart replays the whole inbox. Only the last assignment can fail.
        errors, self.errors = self.errors, {}
        self.receive()
        for key, error in errors.items():
            if key in self.queue and self.queue[key]['number'] == error[0]:
                self.errors[key] = error
                del self.queue[key]
        done = set()
        for row in self.streams.tail(self.index):
            if legacy_failure(row):
                continue
            key = row['key']
            if archived_compile(row, self.held_compile):
                # Never revive the old inbox entry during a restart.
                if self.queue.get(key, {}).get('number', 0) > self.held_compile[key]['number']:
                    continue
            done.add(key)
        for key in done:
            self.queue.pop(key, None)
        for marker in self.markers.glob('*.json'):
            key = marker.stem
            if key in done:
                self.remove_marker(key)
                continue
            # Reserve the queued work until collect can read its marker.
            self.active[key] = self.queue.pop(key, dict(key=key, cpu=0, memory=0))
        self.collect()
        for key, task in list(self.queue.items()):
            try:
                row = recover(result_path(root, task))
            except FileNotFoundError:
                continue
            except (OSError, ValueError, KeyError, TypeError) as exc:
                print(key, exc, file=sys.stderr)
                self.active[key] = task
            else:
                try:
                    self.accept(task, row)
                except (OSError, KeyError, TypeError, ValueError) as exc:
                    print(key, exc, file=sys.stderr)
                    self.active[key] = task
            del self.queue[key]

    def accept(self, task, row):
        # A wrapper already running at upgrade can still publish an old-style
        # failure. Remove its pointer before the planner sees a retryable error.
        if reason := legacy_failure(row, collecting=True):
            target = Path(row['directory'])
            target.rename(target.with_suffix('.signal'))
            self.report(task, reason)
        else:
            append(self.index, row)

    def remove_marker(self, key):
        try:
            (self.markers/(key+'.json')).unlink(missing_ok=True)
        except OSError as exc:
            print(key, exc, file=sys.stderr)

    def receive(self):
        for msg in self.streams.tail(self.directory/'inbox.jsonl'):
            for key in msg.get('withdraw', ()):
                self.queue.pop(key, None)
                self.errors.pop(key, None)
                if key in self.active:
                    self.cancel(key, 'withdrawn')
            for task in msg.get('assign', ()):
                key = task['key']
                self.received = max(self.received, task['number'])
                if msg.get('priority_only'):
                    if key in self.queue and self.queue[key]['number'] == task['number']:
                        self.queue[key] = task
                elif key not in self.active:
                    self.queue[key] = task
                    if self.errors.get(key, [0])[0] != task['number']:
                        self.errors.pop(key, None)
        for key in self.errors:
            self.queue.pop(key, None)

    def report(self, task, reason):
        self.errors[task['key']] = [task['number'], reason]
        self.next_beat = 0

    def cancel(self, key, reason):
        info = self.active[key]
        if 'pid' not in info:
            return
        # The successor can drop an obsolete packet from its queue, but a
        # wrapper inherited at cutover must finish under its original key.
        if reason == 'withdrawn' and info.get('version', self.version) != self.version:
            return
        try:
            if info['boot'] == self.boot and identity(info['pid']) in (None, info['ticks']):
                kill_group(info['pgid'])
        except (OSError, KeyError, ValueError) as exc:
            print(key, exc, file=sys.stderr)
            return
        del self.active[key]
        self.remove_marker(key)
        self.report(info, reason)

    def start(self, task, ops):
        key = task['key']
        threads = math.ceil(task['cpu'])
        env = dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
                   RAYON_NUM_THREADS=str(threads), QISKIT_NUM_PROCS=str(threads),
                   PYTHONPATH=str(Path(__file__).resolve().parents[1]), PYTHONDONTWRITEBYTECODE='1')
        launch = time.monotonic()
        proc = subprocess.Popen([sys.executable, '-B', '-m', __name__], env=env,
                                start_new_session=True, stdin=subprocess.PIPE)
        self.children.append(proc)
        marker = self.markers/(key+'.json')
        info = {k: task[k] for k in ('key', 'kind', 'number', 'cpu', 'memory')}
        info.update(disk=task.get('disk', ops.get('disk_per_task', 1024**2)),
                    launch=launch, pid=proc.pid, ticks=identity(proc.pid), pgid=proc.pid, node=self.node, boot=self.boot,
                    version=self.version, deadline=self.clock()+task['seconds']*ops['factor']+ops['grace'])
        try:
            replace(marker, info)
            with proc.stdin:
                proc.stdin.write(json.dumps([str(self.root), str(marker), task, info]).encode())
        except Exception:
            kill_group(proc.pid)
            raise
        self.active[key] = info

    def collect(self):
        self.children = [p for p in self.children if p.poll() is None]
        for key, old in list(self.active.items()):
            try:
                self.collect_one(key, old)
            except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
                print(key, exc, file=sys.stderr)

    def collect_one(self, key, old):
        marker = self.markers/(key+'.json')
        try:
            info = read(marker)
        except FileNotFoundError:
            if 'pid' in old:
                return
            info = old
        if 'pid' not in old and 'pid' in info:
            withdrawn = 'request' not in old
            self.active[key] = old = info
            if withdrawn and not info.get('finished'):
                self.cancel(key, 'withdrawn')
                return
        alive = ('pid' in old and old['boot'] == self.boot
                 and identity(old['pid']) == old['ticks'])
        if alive and not info.get('finished'):
            return
        try:
            row = recover(result_path(self.root, old))
        except FileNotFoundError:
            if not alive and 'pid' in old:
                # A manual withdrawal only labels an already exited wrapper.
                # Never send another signal or learn from a partial result.
                if self.held_compile.get(key, {}).get('number') == old['number']:
                    info['error'] = 'withdrawn'
                if info.get('error') == 'withdrawn' or info.get('error', '').startswith('killed by signal '):
                    del self.active[key]
                    self.remove_marker(key)
                    self.report(old, info['error'])
                else:
                    self.cancel(key, info.get('error', 'wrapper died'))
            return
        if 'difference' in info:
            row['difference'] = info['difference']
        self.accept(old, row)
        del self.active[key]
        self.remove_marker(key)
        self.next_beat = 0

    def check_stalls(self):
        now = self.clock()
        if now < self.next_check:
            return
        self.next_check = now + 30
        previous, self.sleeping = self.sleeping, {}
        for key, info in self.active.items():
            if not info.get('kind', '').startswith('PREPARATION:') or info.get('boot') != self.boot:
                continue
            try:
                sample = sleeping_provider(info)
                if not sample:
                    continue
                identity, ticks = sample
                old, window = previous.get(key, (None, deque()))
                if not window or identity != old or now - window[-1][0] > 60 or ticks < window[-1][1]:
                    window.clear()
                window.append((now, ticks))
                while len(window) > 1 and now - window[1][0] >= 600:
                    window.popleft()
                self.sleeping[key] = identity, window
                if now - window[0][0] < 600 or ticks - window[0][1] > os.sysconf('SC_CLK_TCK'):
                    continue
                # Recheck the whole tree before sending the first signal.
                if sleeping_provider(info) == sample and kill_provider(info['pid'], identity[2]):
                    del self.sleeping[key]
                    self.stall_killed += 1
                    self.stall_killed_keys = [key, *self.stall_killed_keys[:9]]
                    self.next_beat = 0
            except (OSError, IndexError, KeyError, TypeError, ValueError):
                self.sleeping.pop(key, None)

    def tick(self, control):
        state = control['state'] if Path(control['run']) == self.root else 'stopped'
        if state != 'stopped' and control['version'] != self.version:
            return 75
        ops = read(self.root/'OPS.json')
        self.held_compile = control.get('held_compile', {})
        self.collect()
        self.receive()
        if state == 'stopped':
            for key in list(self.active):
                self.cancel(key, 'stopped')
        cap = ops['nodes'][self.node]
        cpu = round(cap['cpu'] - sum(v['cpu'] for v in self.active.values()), 1)
        mem = min(self.memory(), cap['memory'] - sum(v['memory'] for v in self.active.values()))
        if state == 'running':
            self.check_stalls()
            required = ops.get('disk_reserve', 0)
            reserved = sum(info.get('disk', 0) for info in self.active.values())
            for key, task in sorted(self.queue.items(), key=lambda pair: ordering(pair[1])):
                if task.get('price_deferred'):
                    continue  # reversible same-number update, never cancel a running task
                if task['memory'] > cap['memory'] and (
                        task.get('compile_shape') or (control.get('h68_stage1') and
                            task['kind'] == 'PREPARATION:compile' and task.get('price_units'))):
                    continue  # queued reservation can shrink on a later refresh
                if task['cpu'] > cpu:
                    continue
                try:
                    free_disk = shutil.disk_usage(self.local).free
                except OSError:
                    free_disk = float('inf')
                del self.queue[key]
                disk = task.get('disk', ops.get('disk_per_task', 1024**2))
                need = required + reserved + disk
                if free_disk < need:
                    if reserved:
                        self.queue[key] = task
                        continue
                    self.report(task, 'disk')
                    continue
                if task['memory'] > mem and self.active:
                    # A preloaded job can wait for this node's own allocations.
                    self.queue[key] = task
                    continue
                if task['memory'] > mem or time.time()+task['seconds'] > cap.get('end', float('inf')):
                    self.report(task, 'memory' if task['memory'] > mem else 'reservation')
                    continue
                try:
                    self.start(task, ops)
                except (OSError, ValueError, KeyError) as exc:
                    self.report(task, 'launch: '+str(exc))
                    continue
                reserved += disk
                cpu = round(cpu - task['cpu'], 1)
                mem -= task['memory']
                self.next_beat = 0
        if self.clock() >= self.next_beat or getattr(self, 'last_state', None) != state:
            self.seq += 1
            replace(self.heartbeat, dict(seq=self.seq, cpu=max(0, cpu), memory=max(0, mem),
                running=list(self.active), received=self.received,
                stall_killed=self.stall_killed, stall_killed_keys=self.stall_killed_keys,
                overdue={k:self.clock()-v['deadline'] for k,v in self.active.items()
                         if 'deadline' in v and self.clock() >= v['deadline']},
                queued=list(self.queue), errors=self.errors,
                version=self.version, state=state))
            self.next_beat = self.clock() + 30
            self.last_state = state
        if state == 'stopped':
            return 1 if self.active else 0


def ordering(task):
    return task['priority'], -task['seconds'], task['key']


if __name__ == '__main__':
    wrapper()
