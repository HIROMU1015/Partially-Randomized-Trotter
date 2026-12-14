"""One polling worker per PBS node. All science runs in fresh process groups."""
import sys
import contextlib
import resource
import json
import os
import shutil
import signal
import subprocess
import tempfile
import time
from pathlib import Path

from .rpe_minimal_local import local_dir, stage_inputs, trim
from .rpe_minimal_store import (Streams, append, publish, read, recover, replace, result_path)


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
        return [run['preparation_python'], '-B', run['preparation_entry'], str(work), str(run['run_file'])]
    if request['route']['kind'] != 'hchain_scoped_q3':
        raise ValueError('Only scoped H-chain requests are supported')
    resolved = dict(request, hchain_input_cache=run['inputs'])
    if 'view_commit' in request['route']:
        resolved['route'] = dict(request['route'], view=run['views'][request['route']['view_commit']])
    resolved['execution_profile'] = dict(request['execution_profile'], dp_workers=task['cpu'])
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


def wrapper():
    # EOF before delivery means the worker disappeared before registering this group.
    packet = sys.stdin.buffer.read()
    if not packet:
        return
    root, marker, task, info, cache_enabled = json.loads(packet)
    run = dict(read(Path(root)/'RUN.json'), run_file=str(Path(root)/'RUN.json'))
    local = Path(marker).parent.parent
    work = Path(tempfile.mkdtemp(dir=local, prefix='rpe-'))
    try:
        init = time.monotonic()
        run['inputs'] = str(stage_inputs(task['request'], Path(run['inputs']), local, work, cache_enabled))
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
        if task.get('standby'):
            metrics['standby'] = True
        row = publish(Path(root), task, work, metrics)
        info['finished'] = True
        if 'difference' in row:
            info['difference'] = row['difference']
    except Exception as exc:
        info['error'] = f'{exc} in {work}'
    replace(Path(marker), info)
    if 'finished' in info:
        shutil.rmtree(work, ignore_errors=True)


class Worker:
    def __init__(self, root, node, version, *, memory=available_memory, clock=time.monotonic):
        self.root, self.node, self.clock = root, node, clock
        self.directory = root/'nodes'/node
        self.directory.mkdir(parents=True, exist_ok=True)
        self.local = local_dir(root, node)
        self.markers = self.local/'running'
        self.cache = self.local/'cache'
        self.cache.mkdir(exist_ok=True, parents=True)
        self.next_trim = 0
        self.markers.mkdir(exist_ok=True, parents=True)
        self.index = root/'index'/(node+'.jsonl')
        self.version, self.memory = version, memory
        self.active, self.queue, self.errors = {}, {}, {}
        self.streams = Streams()
        self.heartbeat = self.directory/'heartbeat.json'
        self.seq = 0
        with contextlib.suppress(FileNotFoundError):
            previous = read(self.heartbeat)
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
        done = {row['key'] for row in self.streams.tail(self.index)}
        for key in done:
            self.queue.pop(key, None)
        for marker in self.markers.glob('*.json'):
            info = read(marker)
            key = info['key']
            if key in done:
                marker.unlink()
                continue
            self.active[key] = info
            if key not in self.queue and not info.get('finished'):
                self.cancel(key, 'withdrawn')
            self.queue.pop(key, None)
        self.collect()
        for key, task in list(self.queue.items()):
            try:
                row = recover(result_path(root, task))
            except FileNotFoundError:
                continue
            append(self.index, row)
            del self.queue[key]

    def receive(self):
        for msg in self.streams.tail(self.directory/'inbox.jsonl'):
            for key in msg.get('withdraw', ()):
                self.queue.pop(key, None)
                self.errors.pop(key, None)
                if key in self.active:
                    self.cancel(key, 'withdrawn')
            for task in msg.get('assign', ()):
                key = task['key']
                if key not in self.active:
                    self.queue[key] = task
                    if self.errors.get(key, [0])[0] != task['number']:
                        self.errors.pop(key, None)
        for key in self.errors:
            self.queue.pop(key, None)

    def report(self, task, reason):
        self.errors[task['key']] = [task['number'], reason]
        self.next_beat = 0

    def cancel(self, key, reason):
        info = self.active.pop(key)
        if info['boot'] == self.boot and identity(info['pid']) in (None, info['ticks']):
            kill_group(info['pgid'])
        (self.markers/(key+'.json')).unlink(missing_ok=True)
        self.report(info, reason)

    def start(self, task, ops):
        key = task['key']
        env = dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
                   RAYON_NUM_THREADS=str(task['cpu']), QISKIT_NUM_PROCS=str(task['cpu']),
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
                proc.stdin.write(json.dumps([str(self.root), str(marker), task, info, ops.get('cache_inputs', True)]).encode())
        except Exception:
            kill_group(proc.pid)
            raise
        self.active[key] = info

    def collect(self):
        self.children = [p for p in self.children if p.poll() is None]
        for key, old in list(self.active.items()):
            marker = self.markers/(key+'.json')
            alive = old['boot'] == self.boot and identity(old['pid']) == old['ticks']
            info = read(marker)
            if info.get('finished') or not alive:
                try:
                    row = recover(result_path(self.root, info))
                except FileNotFoundError:
                    if not alive:
                        self.cancel(key, info.get('error', 'wrapper died'))
                    continue
                if 'difference' in info:
                    row['difference'] = info['difference']
                append(self.index, row)
                marker.unlink()
                del self.active[key]
                self.next_beat = 0
            elif self.clock() >= old['deadline']:
                self.cancel(key, 'timeout')

    def tick(self, control):
        state = control['state'] if Path(control['run']) == self.root else 'stopped'
        if state != 'stopped' and control['version'] != self.version:
            return 75
        ops = read(self.root/'OPS.json')
        self.collect()
        self.receive()
        if state == 'stopped':
            for key in list(self.active):
                self.cancel(key, 'stopped')
        cap = ops['nodes'][self.node]
        cpu = cap['cpu'] - sum(v['cpu'] for v in self.active.values())
        mem = min(self.memory(), cap['memory'] - sum(v['memory'] for v in self.active.values()))
        if state == 'running':
            required = ops.get('disk_reserve', 0)
            if self.clock() >= self.next_trim or shutil.disk_usage(self.local).free < required:
                trim(self.cache, ops.get('cache_fraction', .2), required)
                self.next_trim = self.clock()+30
            reserved = sum(info.get('disk', 0) for info in self.active.values())
            for key, task in sorted(self.queue.items(), key=lambda pair: ordering(pair[1])):
                if task['cpu'] > cpu:
                    continue
                del self.queue[key]
                free_disk = shutil.disk_usage(self.local).free
                disk = task.get('disk', ops.get('disk_per_task', 1024**2))
                need = required + reserved + disk
                if free_disk < need:
                    trim(self.cache, ops.get('cache_fraction', .2), need)
                    if shutil.disk_usage(self.local).free < need:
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
                    self.report(task, str(exc))
                    continue
                reserved += disk
                cpu -= task['cpu']
                mem -= task['memory']
                self.next_beat = 0
        if self.clock() >= self.next_beat or getattr(self, 'last_state', None) != state:
            self.seq += 1
            replace(self.heartbeat, dict(seq=self.seq, cpu=max(0, cpu), memory=max(0, mem),
                running=list(self.active), queued=list(self.queue), errors=self.errors,
                version=self.version, state=state))
            self.next_beat = self.clock() + 30
            self.last_state = state
        return 0 if state == 'stopped' else None


def ordering(task):
    return task['priority'], -task['seconds'], task['key']


if __name__ == '__main__':
    wrapper()
