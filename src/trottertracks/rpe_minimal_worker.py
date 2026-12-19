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


def available_memory(path='/proc/meminfo'):
    with open(path) as f:
        return next(int(line.split()[1])*1024 for line in f if line.startswith('MemAvailable:'))


GIB = 1 << 30
FLOOR = 40 * GIB
LOW = 24 * GIB
BACKFILL_CPU_RESERVE = 8
BACKFILL_MEMORY = 16 * GIB
BACKFILL_SECONDS = 1800


def measured_room(cores, used):
    if used is None:
        return 0
    return max(0, cores - BACKFILL_CPU_RESERVE - used)


def reserve_compile_head(task):
    # H6/H8 put the price rank first and retain the rest of the sort key.
    return (task.get('priority', [])[:1] == [-1] and task.get('kind') == 'PREPARATION:compile'
            and bool(task.get('price_units')) and not task.get('backfill_only')
            and not task.get('pf_spare') and not task.get('price_deferred'))


def head_slack(active, free, needed):
    """Normal bytes usable without delaying any sufficient set of releases."""
    deficit = needed - free
    if deficit <= 0:
        return 0  # Physical memory, not the reservation ledger, is limiting.
    # Even all the reservations smaller than the crossing size together
    # cannot cover the deficit. Any sufficient release includes at least
    # one reservation that large. Never count releases from the extra pool.
    total = 0
    for size in sorted(t['memory'] for t in active if not t.get('backfill')):
        total += size
        if total >= deficit:
            return max(0, min(free, size - deficit))
    return 0


def large_backfill(cap):
    return cap.get('large_backfill') is True and 'task_memory' not in cap


def backfill_bytes(task, ratios):
    """Charge a measured band only in the extra pool. Keep the original lease."""
    size = task['memory']
    if ratios and task.get('kind') in ('PREPARATION:compile', 'PREPARATION:audit'):
        for limit, ratio in ratios.get(task['kind'], ()):
            if size <= limit * GIB:
                return math.ceil(size * ratio) if 0 < ratio < math.inf else size
    return size


def backfill_size(task, *, h6=False, expanded=False):
    long_pf = (h6 and task.get('precision_adapter') and not task.get('diagnostic')
               and task.get('pf_backfill', '').startswith(('FULL_PF/', 'TRUNCATED_PF/')))
    if task.get('pf_spare') and not long_pf:
        return False
    return expanded or (task['memory'] <= BACKFILL_MEMORY and (task['seconds'] <= BACKFILL_SECONDS or bool(long_pf)))


def group_usage(groups):
    """One /proc pass for just the wrapper sessions that can be reclaimed."""
    totals = {}
    if not groups:
        return totals
    page, hz = os.sysconf('SC_PAGE_SIZE'), os.sysconf('SC_CLK_TCK')
    with os.scandir('/proc') as procs:
        for entry in procs:
            if not entry.name.isdecimal():
                continue
            try:
                with open(entry.path+'/stat', 'rb') as f:
                    fields = f.read().rsplit(b') ', 1)[1].split()
            except (FileNotFoundError, ProcessLookupError):
                continue
            group = int(fields[2])
            if group in groups and int(fields[3]) == group and fields[0] != b'Z':
                rss, cpu = totals.get(group, (0, 0.))
                totals[group] = rss+int(fields[21])*page, cpu+sum(map(int, fields[11:15]))/hz
    return totals


class LiveMemory:
    def __init__(self, previous):
        self.history = deque()
        self.tasks = {}
        self.stats = dict(started=0, finished=0, stopped=0, stopped_cpu=0., cooldown=0.,
                          reclaim=False, minimum=None, regular_signal9=0)
        self.stats.update(previous)

    def budget(self, worker, available, enabled, *, headroom=FLOOR, ratios=None):
        if not enabled:
            self.history.clear()
            self.stats['reclaim'] = False
            return 0
        now = worker.clock()
        s = self.stats
        s['minimum'] = min(available, s['minimum'] if s['minimum'] is not None else available)
        self.history.append((now, available))
        while len(self.history) > 1 and self.history[1][0] <= now-60:
            self.history.popleft()
        start, first = self.history[0]
        drop = max(0, first-available)*60/max(1, now-start)
        extra = [v for v in worker.active.values() if v.get('backfill')]
        s['reclaim'] = available < LOW or (s['reclaim'] and available < FLOOR)
        if not extra and s['reclaim']:
            s['reclaim'] = False
            return 0
        if not s['reclaim'] and (available <= FLOOR or now < s['cooldown']):
            return 0
        extra = [v for v in extra if 'returning' not in v]
        if s['reclaim'] and not extra:
            return 0
        usage = group_usage({v['pgid'] for v in extra})
        if s['reclaim']:
            v = max(extra, key=lambda x:x['launch'])
            group = v['pgid']
            if (v['boot'] == worker.boot and v['pid'] == group and group in usage
                    and process_stat(group, group)[0] == v['ticks']):
                # Only a marked extra, one per tick. Check for a committed result
                # and for surviving group members before returning the assignment.
                marker = worker.markers/(v['key']+'.json')
                record = read(marker)
                if (not record.get('backfill') or record.get('finished') or record.get('error')
                        or record['number'] != v['number'] or record['ticks'] != v['ticks']
                        or record['pgid'] != group or record['boot'] != worker.boot):
                    return 0
                record['returning'] = usage[group][1]
                replace(marker, record)
                try:
                    os.killpg(group, signal.SIGTERM)
                except OSError:
                    record.pop('returning')
                    replace(marker, record)
                    raise
                v.update(record)
                s['cooldown'] = now+300
                worker.next_beat = 0
            return 0
        if any(v['pgid'] not in usage or usage[v['pgid']][0] <= 0 for v in extra):
            return 0
        growth = sum(max(0, backfill_bytes(v, ratios)-usage[v['pgid']][0]) for v in extra)
        return max(0, available-headroom-drop-growth)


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
    work = local/info['scratch'] if 'scratch' in info else Path(tempfile.mkdtemp(dir=local, prefix='rpe-'))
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
        if info.get('backfill'):
            metrics['backfill'] = True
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
        self.h68 = self.h6 = False
        self.cpu_since_sample = 0
        self.actual_cpu = None
        with contextlib.suppress(FileNotFoundError):
            molecule = read(root/'RUN.json').get('molecule')
            self.h68 = molecule in ('H6','H8')
            self.h6 = molecule == 'H6'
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
        previous = {}
        with contextlib.suppress(FileNotFoundError):
            previous = read(self.heartbeat)
            self.stall_killed = previous.get('stall_killed', 0)
            self.stall_killed_keys = previous.get('stall_killed_keys', [])
            self.seq, self.errors = previous['seq'], previous.get('errors', {})
        self.next_beat = 0
        self.live = LiveMemory(previous.get('backfill', {}))
        self.holding = None
        self.head_waits = previous.get('head_waits', {})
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
        if not task.get('backfill') and reason.startswith(('killed by signal 9,', 'exit -9 ')):
            self.live.stats['regular_signal9'] += 1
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
        self.live.tasks.pop(key, None)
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
        if task.get('backfill'):
            info['backfill'] = True
        info.update(disk=task.get('disk', ops.get('disk_per_task', 1024**2)),
                    launch=launch, pid=proc.pid, ticks=identity(proc.pid), pgid=proc.pid, node=self.node, boot=self.boot,
                    version=self.version, deadline=self.clock()+task['seconds']*ops['factor']+ops['grace'])
        try:
            if info.get('backfill'):
                info['scratch'] = Path(tempfile.mkdtemp(dir=self.local, prefix='rpe-extra-')).name
            replace(marker, info)
            with proc.stdin:
                proc.stdin.write(json.dumps([str(self.root), str(marker), task, info]).encode())
        except Exception:
            kill_group(proc.pid)
            raise
        self.active[key] = info

    def collect(self):
        for proc in self.children:
            if proc.poll() == -signal.SIGKILL and any(v.get('pid') == proc.pid
                    and not v.get('backfill') for v in self.active.values()):
                self.live.stats['regular_signal9'] += 1
                self.next_beat = 0
        self.children = [p for p in self.children if p.returncode is None]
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
            if info.get('backfill') and not withdrawn:
                self.live.tasks[key] = old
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
                if old.get('backfill') and 'returning' in old:
                    if group_usage({old['pgid']}):
                        return
                    name = old.get('scratch', '')
                    if name.startswith('rpe-extra-') and Path(name).name == name:
                        shutil.rmtree(self.local/name, ignore_errors=True)
                    self.queue[key] = self.live.tasks.pop(key)
                    del self.active[key]
                    self.remove_marker(key)
                    stats = self.live.stats
                    if self.queue[key].get('pf_backfill'):
                        stats['pf_stopped'] = stats.get('pf_stopped', 0) + 1
                    if old['memory'] > BACKFILL_MEMORY:
                        stats['large_stopped'] = stats.get('large_stopped', 0) + 1
                        stats['large_stopped_cpu'] = stats.get('large_stopped_cpu', 0.) + old['returning']
                    stats['stopped'] += 1
                    stats['stopped_cpu'] += old['returning']
                    stats['cooldown'] = self.clock()+300
                    self.next_beat = 0
                    return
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
        if old.get('backfill'):
            task = self.live.tasks.pop(key, None)
            if task and task.get('pf_backfill'):
                self.live.stats['pf_finished'] = self.live.stats.get('pf_finished', 0) + 1
            if old['memory'] > BACKFILL_MEMORY:
                self.live.stats['large_finished'] = self.live.stats.get('large_finished', 0) + 1
            self.live.stats['finished'] += 1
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

    @staticmethod
    def cpu_ticks():
        fields = list(map(int, Path('/proc/stat').read_text().splitlines()[0].split()[1:9]))
        return sum(fields)-fields[3]-fields[4], sum(fields)

    def heartbeat_usage(self, cores, available):
        # Heartbeats can also be triggered by individual job completions.
        # Accumulate at least ten seconds, without delaying the heartbeat.
        try:
            now = self.clock()
            start = getattr(self, 'usage_start', None)
            if start is None or now-start[0] >= 10:
                busy, total = self.cpu_ticks()
                self.usage_start = now,busy,total
                self.cpu_since_sample = 0
                self.actual_cpu = None
                if start and total>start[2] and busy>=start[1]:
                    self.actual_cpu = round(cores*(busy-start[1])/(total-start[2]),3)
            return dict(actual_cpu=self.actual_cpu, mem_available=available)
        except (OSError, ValueError, IndexError):
            self.usage_start = self.actual_cpu = None
            return dict(actual_cpu=None, mem_available=available)

    def sample_node(self):
        # A secondary worker need not be reachable by SSH. Only this thread
        # runs at nice 19. Neither sampling nor its timer blocks dispatch.
        import threading
        try:
            os.setpriority(os.PRIO_PROCESS, threading.get_native_id(), 19)
            while True:
                a, b = self.cpu_ticks()
                time.sleep(10)
                x, y = self.cpu_ticks()
                oom = next(int(v.split()[1]) for v in Path('/proc/vmstat').read_text().splitlines()
                           if v.startswith('oom_kill '))
                self.sample = dict(time=time.time(), cpu=round(96*(x-a)/(y-b),2),
                                   mem=round(available_memory()/GIB,2), oom=oom)
                time.sleep(890)
        except Exception as exc:
            print('secondary node sample:', exc, file=sys.stderr)

    def record_head_wait(self, head, sample, capacity):
        # Attribute only the interval ending at this beat to the previous
        # head. A missing CPU sample never blocks dispatch.
        if self.holding is not None:
            row = self.head_waits[self.holding]
            last = getattr(self, 'hold_sample', None)
            if last and sample and sample[0] > last[0] and sample[1] >= last[1]:
                dt = sample[0] - last[0]
                busy = (sample[1] - last[1]) / os.sysconf('SC_CLK_TCK')
                idle = max(0., capacity*dt - busy)
                if row['seconds'] < 1800 <= row['seconds']+dt:
                    row['idle_at_30m'] = row['idle'] + idle*(1800-row['seconds'])/dt
                row['seconds'] += dt
                row['idle'] += idle
        self.hold_sample = sample
        self.holding = str(head['number']) if head else None
        if head:
            self.head_waits.setdefault(self.holding, dict(key=head['key'],
                                       since=time.time(), seconds=0., idle=0.))

    def tick(self, control):
        state = control['state'] if Path(control['run']) == self.root else 'stopped'
        if state != 'stopped' and control['version'] != self.version:
            return 75
        if (control.get('h68_stage1') and control.get('planner') != self.node
                and not hasattr(self,'sample')):
            import threading
            self.sample = None
            try:
                threading.Thread(target=self.sample_node, daemon=True).start()
            except RuntimeError as exc:
                print('secondary node sample:', exc, file=sys.stderr)
        ops = read(self.root/'OPS.json')
        self.held_compile = control.get('held_compile', {})
        self.collect()
        self.receive()
        if state == 'stopped':
            for key in list(self.active):
                self.cancel(key, 'stopped')
        cap = ops['nodes'][self.node]
        cpu = round(cap['cpu'] - sum(v['cpu'] for v in self.active.values()), 1)
        # A shared H8 node can backfill its own queue only by explicit opt-in.
        # Keep the original task limit and the ordinary reservation ledger.
        limited = 'task_memory' in cap
        peak = self.h68 and not self.h6 and cap.get('peak_backfill') is True
        shared_peak = limited and peak and ops.get('live_cpu_backfill') is True
        enabled = ops.get('live_memory_backfill') is True and (not limited or shared_peak)
        measured = enabled and self.h68 and ops.get('live_cpu_backfill') is True
        expanded = measured and (large_backfill(cap) or shared_peak)
        ratios = cap.get('peak_ratios') if expanded and peak else None
        before_starts = cpu
        head = None
        extra = 0
        available = cap['memory']
        observed = None
        try:
            observed = available = self.memory()
            # Admission only. Keep the existing LOW/FLOOR reclaim thresholds.
            if expanded:
                extra = self.live.budget(self, available, state == 'running', headroom=80*GIB, ratios=ratios)
            else:
                extra = self.live.budget(self, available, enabled and state == 'running')
        except (OSError, StopIteration, ValueError, IndexError, KeyError, TypeError) as exc:
            print('backfill unavailable:', exc, file=sys.stderr)
        normal_free = cap['memory'] - sum(v['memory'] for v in self.active.values()
                                         if not v.get('backfill'))
        mem = min(available, normal_free)
        if state == 'running':
            self.check_stalls()
            required = ops.get('disk_reserve', 0)
            reserved = sum(info.get('disk', 0) for info in self.active.values())
            more = []
            memory_blocked = False
            normal_head = self.h68
            floor = cap.get('min_available', 0)
            slack = 0
            for key, task in sorted(self.queue.items(), key=lambda pair: ordering(pair[1])):
                if limited and (task['memory'] > cap['task_memory'] or task.get('backfill_only')):
                    # A queued estimate may grow, or predate the node limit.
                    # Give this key back through the normal reservation path.
                    del self.queue[key]
                    self.report(task, 'reservation')
                    continue
                if floor and (observed is None or observed < floor):
                    break
                if task.get('price_deferred'):
                    continue  # reversible same-number update, never cancel a running task
                blocked_for_backfill = task.get('pf_spare') or (memory_blocked and task.get('backfill_only'))
                if task['memory'] > mem:
                    memory_blocked = True
                if task['memory'] > cap['memory'] and (
                        task.get('compile_shape') or (control.get('h68_stage1') and
                            task['kind'] == 'PREPARATION:compile' and task.get('price_units'))):
                    continue  # queued reservation can shrink on a later refresh
                if task['cpu'] > cpu:
                    if not task.get('backfill_only') and not task.get('pf_spare'):
                        normal_head = False
                    if not measured or not backfill_size(task, h6=self.h6, expanded=expanded):
                        continue
                    blocked_for_backfill = True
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
                # Only a memory-blocked normal head can reserve space. Earlier
                # tasks keep their order and the extra pass keeps its own limits.
                if normal_head and not blocked_for_backfill and task['memory'] > mem:
                    normal_head = False
                    if (reserve_compile_head(task) and task['memory'] <= cap['memory']
                            and time.time()+task['seconds'] <= cap.get('end', float('inf'))):
                        head = task
                        head_disk = disk
                        if observed is not None and (backfill_bytes(task, ratios) > extra or not backfill_size(
                                task, h6=self.h6, expanded=expanded)):
                            slack = min(head_slack(self.active.values(), normal_free, task['memory']),
                                        observed - max(floor, task['memory']))
                spare_start = (head and task is not head and not blocked_for_backfill
                               and not task.get('backfill_only') and backfill_size(task)
                               and task['memory'] <= slack and task['memory'] <= mem
                               and round(task['cpu'] + head['cpu'], 6) <= cpu
                               and time.time()+task['seconds'] <= cap.get('end', float('inf'))
                               and free_disk >= need + head_disk)
                if (head and not spare_start) or (task['memory'] > mem and self.active) or blocked_for_backfill:
                    if (backfill_bytes(task, ratios) <= extra and backfill_size(task, h6=self.h6, expanded=expanded)
                            and time.time()+task['seconds'] <= cap.get('end', float('inf'))):
                        more.append((key, task, disk, free_disk))
                    # A preloaded job can wait for this node's own allocations.
                    self.queue[key] = task
                    continue
                if task['memory'] > mem or time.time()+task['seconds'] > cap.get('end', float('inf')):
                    self.report(task, 'memory' if task['memory'] > mem else 'reservation')
                    continue
                if floor:
                    # Several starts can share one tick. Check at each launch.
                    try:
                        observed = self.memory()
                    except (OSError, StopIteration, ValueError, IndexError, KeyError, TypeError):
                        observed = None
                    if observed is None or observed < floor:
                        self.queue[key] = task
                        break
                try:
                    self.start(task, ops)
                except (OSError, ValueError, KeyError) as exc:
                    self.report(task, 'launch: '+str(exc))
                    continue
                reserved += disk
                cpu = round(cpu - task['cpu'], 1)
                self.cpu_since_sample += task['cpu']
                mem -= task['memory']
                normal_free -= task['memory']
                if spare_start:
                    slack -= task['memory']
                if spare_start or ratios:
                    # New ordinary starts have not yet appeared in MemAvailable.
                    extra -= task['memory']
                self.next_beat = 0
            # Spend each measured gap once, even across several polling ticks.
            room = (measured_room(cap['cpu'], self.actual_cpu) - self.cpu_since_sample
                    if measured else cpu - (BACKFILL_CPU_RESERVE if self.h68 else 0))
            for key, task, disk, free_disk in more:
                if (task['cpu'] > round(room, 6)
                        or backfill_bytes(task, ratios) > extra
                        or free_disk < required + reserved + disk):
                    continue
                if floor:
                    try:
                        observed = self.memory()
                    except (OSError, StopIteration, ValueError, IndexError, KeyError, TypeError):
                        observed = None
                    if observed is None or observed < floor:
                        break
                try:
                    self.start(dict(task, backfill=True), ops)
                except (OSError, ValueError, KeyError) as exc:
                    print(key, exc, file=sys.stderr)
                    continue
                self.live.tasks[key] = self.queue.pop(key)
                if task.get('pf_backfill'):
                    self.live.stats['pf_started'] = self.live.stats.get('pf_started', 0) + 1
                self.live.stats['started'] += 1
                if task['memory'] > BACKFILL_MEMORY:
                    self.live.stats['large_started'] = self.live.stats.get('large_started', 0) + 1
                room -= task['cpu']
                self.cpu_since_sample += task['cpu']
                extra -= backfill_bytes(task, ratios)
                reserved += disk
                cpu = round(cpu-task['cpu'], 1)
                self.next_beat = 0
        if head and head['key'] not in self.queue:  # Started in the extra pass.
            head = None
        if (str(head['number']) if head else None) != self.holding:
            self.next_beat = 0
        if self.clock() >= self.next_beat or getattr(self, 'last_state', None) != state:
            self.seq += 1
            previous_sample = getattr(self, 'usage_start', None)
            usage = self.heartbeat_usage(cap['cpu'], observed) if control.get('h68_stage1') else {}
            if measured and previous_sample != getattr(self, 'usage_start', None):
                # The interval just sampled barely includes launches in this tick.
                self.cpu_since_sample = before_starts - cpu
            if self.holding is not None or head:
                sample = None
                with contextlib.suppress(OSError, ValueError, IndexError):
                    sample = self.clock(), self.cpu_ticks()[0]
                self.record_head_wait(head, sample, cap['cpu'])
            replace(self.heartbeat, dict(seq=self.seq, cpu=max(0, cpu), memory=max(0, mem), **usage,
                running=list(self.active), received=self.received,
                **(dict(holding=self.holding, head_waits=self.head_waits) if self.head_waits else {}),
                backfill=self.live.stats, wall=time.time(), sample=getattr(self,'sample',None),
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
