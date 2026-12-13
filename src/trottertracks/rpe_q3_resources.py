"""Read-only resource offers and gradual slot trials for one owned Q3 worker.

Affinity/cgroup/allocation bounds describe what this process may use; host-wide
idle memory is only a pressure observation. No scheduler or OS control is changed.
The cold-start offer is empirical, and never presented as measured H4 capacity.
"""
from copy import deepcopy
from contextlib import contextmanager
import threading
from functools import lru_cache
import hashlib
import json
import math
import os
from pathlib import Path
import time
from collections import Counter, defaultdict

from .rpe_q3_timing import stamp


SCHEMA = 'RPE_Q3_RESOURCE_OFFER_V1'
# A validated completion retains evidence ownership, not CPU/RAM occupancy.
OCCUPIED = {'ASSIGNED', 'STARTING', 'RUNNING', 'UNKNOWN'}


def _read(path):
    try:
        return Path(path).read_text().strip()
    except OSError:
        return None


def _positive(value):
    try:
        value = float(value)
        return value if math.isfinite(value) and value > 0 else None
    except (TypeError, ValueError):
        return None


def _cpus(value):
    result = set()
    for item in (value or '').split(','):
        if not item:
            continue
        parts = item.split('-')
        lo, hi = int(parts[0]), int(parts[-1])
        if lo < 0 or hi < lo or hi-lo > 1000000:
            raise ValueError('Invalid CPU set')
        result.update(range(lo, hi+1))
    return result


def controller_cpu_count():
    """Use the central process allowance, including any OS quota."""
    report = resource_snapshot({}, environ={})
    return max(1, int(report['allowed_cpu_count'] or report['machine_cpu_count'] or 1))


def controller_metadata_workers(*, concurrent_producers=1, snapshot=None, lane_bytes=1024**3):
    """Size metadata/pack-preparation lanes against observed free RAM and CPUs.

    This is not a scientific worker or fixed host CPU limit. A controller
    lane can retain JSON and a Git pack subprocess simultaneously. Keep half
    of current available RAM for existing owners, collection and the OS;
    divide the remaining budget among parallel producer families.
    """
    report=resource_snapshot({},environ={}) if snapshot is None else snapshot
    cpus=max(1,int(report.get('allowed_cpu_count') or report.get('machine_cpu_count') or 1))
    headroom=[report[k] for k in ('machine_mem_available_bytes','remaining_group_memory_bytes')
              if type(report.get(k)) is int and report[k]>=0]
    if not headroom:return cpus
    if type(concurrent_producers) is not int or concurrent_producers<1 or type(lane_bytes) is not int or lane_bytes<1:
        raise ValueError('Positive metadata resource estimate required')
    return min(cpus,max(1,min(headroom)//(2*concurrent_producers*lane_bytes)))


def preparation_readiness_limit(profile, report):
    """Metadata lookahead may grow beyond cold scientific admission.

    This does not reserve scientific slots. Bound active checks by the actual
    allocation, free memory and the existing worker pool; retain one lookahead
    at saturation, or the startup window if no resource sample is available.
    """
    if 'readiness_headroom_limit' in report:
        return report['readiness_headroom_limit']
    policy = profile.get('slot_policy') or {}
    initial = policy.get('initial_slots', 1)
    bound = policy.get('max_slots', initial)
    resources = report.get('resources') or {}
    cpu = (policy.get('resource_limits') or {}).get('cpu_count', 1)
    if resources.get('allowed_cpu_count'):
        cpu = min(cpu, resources['allowed_cpu_count'])
    peak = report.get('peak_job_cpu_cores') or profile.get('task_cpu_count', 1)
    occupied_cpu = report.get('occupied_cpu_cores')
    if type(occupied_cpu) not in (int, float) or not math.isfinite(occupied_cpu) or occupied_cpu < report.get('occupied', 0):
        occupied_cpu = report.get('occupied', 0) * max(1, peak)
    spare = max(1, int(cpu - occupied_cpu))
    if not resources:
        return max(1, min(spare, initial, bound))
    metadata = controller_metadata_workers(snapshot=resources)
    headroom_known = any(type(resources.get(key)) is int and resources[key] >= 0
                         for key in ('machine_mem_available_bytes', 'remaining_group_memory_bytes'))
    if not headroom_known or resources.get('allocation_bounds_complete') is False:
        metadata = min(metadata, initial)
    return max(1, min(bound, spare, metadata))


@lru_cache(maxsize=None)
def _cpu_model(proc_root):
    for line in (_read(Path(proc_root)/'cpuinfo') or '').splitlines():
        key, _, value = line.partition(':')
        if key.strip() in ('model name', 'Model', 'cpu model') and value.strip():
            return value.strip()
    return None


def resource_snapshot(profile, *, proc_root='/proc', cgroup_root='/sys/fs/cgroup', affinity=None, environ=None):
    """Observe process/allocation bounds; do not equate idle host CPUs to a grant."""
    proc, groups = Path(proc_root), Path(cgroup_root)
    env = os.environ if environ is None else environ
    if affinity is None:
        try:
            affinity = os.sched_getaffinity(0)
        except (AttributeError, OSError):
            affinity = None
    cpu_bounds = []
    if affinity:
        cpu_bounds.append(dict(kind='PROCESS_AFFINITY_NONEXCLUSIVE', value=len(affinity)))
    group_path = ''
    memberships = (_read(proc/'self/cgroup') or '').splitlines()
    v1 = []
    for line in memberships:
        parts = line.split(':',2)
        if len(parts) != 3:continue
        if line.startswith('0::'):
            group_path = parts[2].lstrip('/')
        elif parts[1]:
            v1.append((parts[1].split(','),parts[2].lstrip('/')))
    has_v2 = any(line.startswith('0::') for line in memberships)
    v1_controllers = {controller for controllers, _ in v1 for controller in controllers}
    version = 'hybrid' if v1 and has_v2 else 'v1' if v1 else 'v2'
    boundary_reads = dict(cpu=False,memory=False)
    missing_controls = []
    # In hybrid layouts (including WSL), the unified hierarchy often lives
    # below /sys/fs/cgroup/unified. A controller attached to v1 does not
    # expose its limits in that hierarchy.
    v2_root = groups/'unified' if version == 'hybrid' and (groups/'unified').is_dir() else groups
    selected = v2_root/group_path
    ancestors = []
    if version != 'v1' and selected.is_relative_to(v2_root):
        ancestors = [selected] + [p for p in selected.parents if p.is_relative_to(v2_root)]
    memory_bounds, memory_remaining = [], []
    for directory in ancestors:
        cpu_set = _read(directory/'cpuset.cpus.effective') if 'cpuset' not in v1_controllers else None
        if cpu_set:
            try:
                count = len(_cpus(cpu_set))
                if count: cpu_bounds.append(dict(kind='CGROUP_CPUSET', value=count, path=str(directory)))
            except ValueError:
                pass
        if 'cpu' not in v1_controllers:
            cpu_raw = _read(directory/'cpu.max')
            quota = (cpu_raw or '').split()
            if len(quota) == 2 and _positive(quota[1]) and (quota[0] == 'max' or _positive(quota[0])):
                boundary_reads['cpu'] = True
                if quota[0] != 'max':
                    cpu_bounds.append(dict(kind='CGROUP_CPU_QUOTA', value=float(quota[0])/float(quota[1]), path=str(directory)))
            elif has_v2 and cpu_raw is None:
                # The v2 mount root has no cpu.max. Other groups expose it
                # precisely when their parent delegates the CPU controller.
                enabled = _read(directory.parent/'cgroup.subtree_control')
                if directory == v2_root:
                    readable = _read(directory/'cgroup.controllers') is not None
                else:
                    readable = enabled is not None and 'cpu' not in enabled.split() and directory.is_dir()
                if readable:
                    boundary_reads['cpu'] = True
                else:
                    missing_controls.append('cpu')
            elif cpu_raw is not None:
                missing_controls.append('cpu')
        if 'memory' not in v1_controllers:
            memory_raw = _read(directory/'memory.max')
            if memory_raw is not None:boundary_reads['memory']=True
            maximum = _positive(memory_raw)
            if maximum:
                memory_bounds.append(dict(kind='CGROUP_MEMORY_MAX', value=int(maximum), path=str(directory)))
                used_raw = _read(directory/'memory.current')
                if used_raw is None or not used_raw.isdecimal():
                    missing_controls.append('memory_usage')
                else:
                    memory_remaining.append((max(0, int(maximum)-int(used_raw)), str(directory)))
    if v1:
        for controllers,relative in v1:
            for controller in ('cpu','cpuset','memory'):
                if controller not in controllers:continue
                candidates=[groups/','.join(controllers),groups/controller]
                mount=next((candidate for candidate in candidates if candidate.is_dir()),candidates[0])
                current=mount/relative
                chain=([current]+[p for p in current.parents if p.is_relative_to(mount)]) if current.is_relative_to(mount) else []
                observed=False
                for directory in chain:
                    if controller=='cpu':
                        quota_raw=_read(directory/'cpu.cfs_quota_us')
                        period_raw=_read(directory/'cpu.cfs_period_us')
                        if quota_raw is not None and _positive(period_raw):
                            observed=True;boundary_reads['cpu']=True
                            quota,period=_positive(quota_raw),_positive(period_raw)
                            if quota:cpu_bounds.append(dict(kind='CGROUP_V1_CPU_QUOTA',value=quota/period,path=str(directory)))
                    elif controller=='cpuset':
                        text=_read(directory/'cpuset.cpus')
                        if text is not None:
                            observed=True
                            try:
                                count=len(_cpus(text))
                                if count:cpu_bounds.append(dict(kind='CGROUP_V1_CPUSET',value=count,path=str(directory)))
                            except ValueError:pass
                    else:
                        text=_read(directory/'memory.limit_in_bytes')
                        if text is not None:
                            observed=True;boundary_reads['memory']=True
                            maximum=_positive(text)
                            # Linux uses huge sentinel values for an unlimited v1 group.
                            if maximum and maximum<2**60:
                                memory_bounds.append(dict(kind='CGROUP_V1_MEMORY_MAX',value=int(maximum),path=str(directory)))
                                used_raw=_read(directory/'memory.usage_in_bytes')
                                if used_raw is None or not used_raw.isdecimal():
                                    missing_controls.append('memory_usage')
                                else:
                                    memory_remaining.append((max(0, int(maximum)-int(used_raw)), str(directory)))
                if not observed:missing_controls.append(controller)
    complete = all(boundary_reads.values()) and not missing_controls
    for name in ('SLURM_CPUS_PER_TASK', 'PBS_NP', 'NSLOTS'):
        amount = _positive(env.get(name))
        if amount: cpu_bounds.append(dict(kind='ALLOCATION_ENV_'+name, value=amount))
    policy = profile.get('slot_policy') or {}
    declared = policy.get('resource_limits') or {}
    cpu_reserve = policy.get('controller_cpu_reserve', 0)
    if type(cpu_reserve) is not int or cpu_reserve < 0:
        raise ValueError('Controller CPU reserve must be a non-negative integer')
    if cpu_reserve and cpu_bounds:
        observed = min(bound['value'] for bound in cpu_bounds)
        cpu_bounds.append(dict(kind='CONTROLLER_CPU_HEADROOM', value=max(1, observed-cpu_reserve)))
    amount = _positive(declared.get('cpu_count'))
    if amount: cpu_bounds.append(dict(kind='DECLARED_RESEARCH_CPU_BOUND', value=amount))
    meminfo = {}
    for line in (_read(proc/'meminfo') or '').splitlines():
        key, _, value = line.partition(':')
        try: meminfo[key] = int(value.split()[0])*1024
        except (ValueError, IndexError): pass
    amount = _positive(declared.get('memory_bytes'))
    if amount:
        memory_bounds.append(dict(kind='DECLARED_RESEARCH_MEMORY_BOUND', value=int(amount)))
    # A scheduler's per-task memory grant is a bound, not global MemAvailable.
    for name in ('SLURM_MEM_PER_NODE',):
        amount = _positive(env.get(name))
        if amount: memory_bounds.append(dict(kind='ALLOCATION_ENV_'+name, value=int(amount*1024*1024)))
    remaining, memory_group = min(memory_remaining, default=(None, None))
    return dict(schema='RPE_Q3_RESOURCE_SNAPSHOT_V1', clock=stamp(),
        machine_cpu_count=os.cpu_count(), machine_mem_total_bytes=meminfo.get('MemTotal'),
        machine_cpu_model=_cpu_model(str(proc)), machine_affinity_cpu_count=len(affinity) if affinity else None,
        machine_mem_available_bytes=meminfo.get('MemAvailable'),
        allowed_cpu_count=min((x['value'] for x in cpu_bounds), default=None), cpu_bounds=cpu_bounds,
        allowed_memory_bytes=min((x['value'] for x in memory_bounds), default=meminfo.get('MemTotal')),
        memory_bounds=memory_bounds,
        remaining_group_memory_bytes=remaining, remaining_group_memory_path=memory_group,
        memory_scope='BOUNDED_ALLOCATION' if memory_bounds else 'HOST_PHYSICAL_NONEXCLUSIVE_NO_RESERVATION',
        cpu_scope='PROCESS_ALLOWANCE_NONEXCLUSIVE_NOT_MACHINE_IDLE_CPUS',
        cgroup_version=version, allocation_bounds_complete=complete,
        boundary_detection='OBSERVED' if complete else 'PARTIAL_OR_UNREADABLE',
        missing_controls=sorted(set(missing_controls+[name for name,seen in boundary_reads.items() if not seen])),
        observational_only=True)


def node_cpu_ticks(proc_root='/proc'):
    """Return aggregate Linux busy and total CPU ticks for the node."""
    raw = _read(Path(proc_root)/'stat')
    values = raw.partition('\n')[0].split() if raw else []
    if not values or values[0] != 'cpu' or len(values) < 5:
        return None
    try:
        # Guest time is already included in user/nice. I/O wait is idle CPU.
        ticks = [int(value) for value in values[1:9]]
    except ValueError:
        return None
    total = sum(ticks)
    return total - sum(ticks[3:5]), total


def node_cpu_percent(previous_cpu, cpu):
    if cpu is not None and previous_cpu is not None:
        busy = cpu[0] - previous_cpu[0]
        total = cpu[1] - previous_cpu[1]
        if 0 <= busy <= total and total > 0:
            return 100 * busy / total
    return None


def pbs_readiness_headroom(resources, cpu_percent, *, own_cpu_cores=None, node_cpus=None):
    """Size the next metadata wave using observed CPU and available RAM.

    With a static share of a node shared by other package lanes, the share
    is compared with this worker's own tasks and the node with the node-wide
    measurement; the sibling lanes' work is not charged to this share.
    """
    machine_cpus = _positive(resources.get('machine_cpu_count'))
    allowed_cpus = _positive(resources.get('allowed_cpu_count'))
    if (cpu_percent is None or machine_cpus is None or allowed_cpus is None
            or resources.get('allocation_bounds_complete') is not True):
        return 1
    if not any(type(resources.get(key)) is int and resources[key] >= 0
               for key in ('machine_mem_available_bytes', 'remaining_group_memory_bytes')):
        return 1
    busy_cores = machine_cpus * cpu_percent / 100
    if (own_cpu_cores is not None and type(node_cpus) is int and node_cpus > allowed_cpus
            and node_cpus <= machine_cpus):
        spare = max(1, int(min(allowed_cpus - own_cpu_cores, node_cpus - busy_cores)))
    else:
        spare = max(1, int(min(machine_cpus, allowed_cpus) - busy_cores))
    return min(spare, controller_metadata_workers(snapshot=resources))


def pbs_part_base_memory(*, pss=False):
    """Sample the poller and its parent controller, without their attempt trees."""
    total = 0
    for pid in (os.getpid(), os.getppid()):
        if pid <= 1:
            continue
        proc = Path('/proc')/str(pid)
        sources = [('status', 'VmRSS:')]
        if pss:
            sources.insert(0, ('smaps_rollup', 'Pss:'))
        for name, field in sources:
            value = next((line.split()[1] for line in (_read(proc/name) or '').splitlines()
                          if line.startswith(field) and len(line.split()) > 1), None)
            if amount := _positive(value):
                total += int(amount)*1024
                break
    return total


def pbs_utilization(resources, jobs, observed, previous_cpu, cpu):
    """Summarize observed node use and the owned attempts' fresh PSS."""
    cpu_percent = node_cpu_percent(previous_cpu, cpu)
    if cpu_percent is not None:
        cpu_percent = round(cpu_percent, 1)
    total_memory = _positive(resources.get('machine_mem_total_bytes'))
    free_memory = resources.get('machine_mem_available_bytes')
    memory_percent = (round(100 * (total_memory-free_memory) / total_memory, 1)
                      if total_memory and type(free_memory) is int and 0 <= free_memory <= total_memory else None)
    owners = [job for job in jobs if job['state'] in OCCUPIED]
    pss = []
    for job in owners:
        last = job.get('pss_last_attempt') or {}
        value = job.get('current_pss_bytes')
        if (type(value) is int and value > 0 and last.get('clock_id')==observed['clock_id']
                and 0 <= observed['monotonic']-last.get('monotonic',-math.inf) <= PSS_SAMPLE_MAX_AGE):
            pss.append(value)
    allowed = _positive(resources.get('allowed_memory_bytes'))
    owned_percent = round(100 * sum(pss) / allowed, 1) if allowed and len(pss)==len(owners) else None
    node_percent = max((v for v in (cpu_percent, memory_percent) if v is not None), default=None)
    running = Counter(job['resource_class'].split(':')[1]
                      if job.get('resource_class','').startswith('preparation:') else 'q3'
                      for job in owners if job['state']=='RUNNING')
    return dict(node_cpu_percent=cpu_percent, node_memory_percent=memory_percent,
                node_max_resource_percent=node_percent, allocation_memory_bytes=resources.get('allowed_memory_bytes'),
                owned_pss_memory_scope=resources.get('memory_scope'),
                owned_pss_bytes=sum(pss), owned_pss_percent=owned_percent,
                owned_pss_observed_jobs=len(pss), owned_jobs=len(owners), running_by_stage=dict(running))


def owned_tree_sample(pid, *, proc_root='/proc', include_pss=False, all_threads=False):
    """Sample only explicitly owned supervisor/child PIDs, without process scans."""
    proc = Path(proc_root); todo = [pid]; seen = set(); rss = 0; hwm = 0; cpu = 0.
    ticks = os.sysconf('SC_CLK_TCK')
    cpu_identity={};consistent=True
    pss=0; swap_pss=0; private_dirty=0; private_complete=bool(include_pss); pss_complete=bool(include_pss)
    child_sets={}
    def children(directory):
        if not (include_pss or all_threads):
            return set(map(int, (_read(directory/'task'/directory.name/'children') or '').split()))
        # Any thread may create a subprocess. An unreadable thread makes
        # this physical-memory sample incomplete rather than artificially low.
        result=set()
        for thread in (directory/'task').iterdir():
            value=_read(thread/'children')
            if value is None:raise OSError('unreadable children')
            result.update(map(int,value.split()))
        return result
    while todo:
        current = todo.pop()
        if type(current) is not int or current <= 0 or current in seen: continue
        seen.add(current)
        directory = proc/str(current)
        current_rss=current_hwm=current_swap=0
        for line in (_read(directory/'status') or '').splitlines():
            if line.startswith('VmRSS:'):
                current_rss=int(line.split()[1])*1024
            elif line.startswith('VmHWM:'):
                current_hwm=int(line.split()[1])*1024
            elif line.startswith('VmSwap:'):
                current_swap=int(line.split()[1])*1024
        rss+=current_rss
        text = _read(directory/'stat')
        blocked = text and text.rsplit(')',1)[-1].strip().startswith('D ')
        if include_pss and current_rss and blocked:
            pss_complete = private_complete = False
        elif include_pss and current_rss:
            rollup={key: value.strip().split()[0] for line in (_read(directory/'smaps_rollup') or '').splitlines()
                    for key, sep, value in (line.partition(':'),) if sep and value.strip()}
            try:
                value=int(rollup['Pss'])*1024
                if value<=0:raise ValueError('empty PSS')
                pss+=value
                # PSS is resident memory; reserve swapped pages as possible
                # future residency as well. Older kernels fall back to VmSwap.
                swap_pss+=int(rollup.get('SwapPss',current_swap//1024))*1024
            except (KeyError,ValueError):
                pss_complete=False
            try:
                private_dirty+=int(rollup['Private_Dirty'])*1024
            except (KeyError,ValueError):
                private_complete=False
        # Individual high-water marks need not be simultaneous. Keep this
        # diagnostic separate from the sampled aggregate RSS peak.
        hwm+=max(current_rss,current_hwm)
        if text and ')' in text:
            values = text.rsplit(')', 1)[1].split()
            try:
                cpu += (float(values[11])+float(values[12]))/ticks
                cpu+=(max(0.,float(values[13]))+max(0.,float(values[14])))/ticks
                cpu_identity[current]=(values[1],values[13],values[14],values[19])
            except (IndexError,ValueError):consistent=False
        else:consistent=False
        try:
            owned_children=children(directory)
            todo.extend(owned_children)
            if include_pss or all_threads:
                child_sets[current] = owned_children
        except (OSError,ValueError):
            consistent=False;pss_complete=False
    # Reaping a child during traversal can move its CPU into the parent's
    # cumulative child counter. Never learn a peak from such a mixed sample.
    for current,identity in cpu_identity.items():
        text=_read(proc/str(current)/'stat')
        try:
            values=text.rsplit(')',1)[1].split()
            if (values[1],values[13],values[14],values[19])!=identity:consistent=False
        except (AttributeError,IndexError):consistent=False
        if include_pss or all_threads:
            try:
                unchanged = children(proc/str(current)) == child_sets.get(current)
            except (OSError, ValueError):
                unchanged = False
            pss_complete = pss_complete and unchanged
            consistent = consistent and (unchanged or not all_threads)
    return dict(rss_bytes=rss,rss_high_water_sum_bytes=hwm,cpu_seconds=cpu,
                sampled_pids=len(seen),cpu_sample_consistent=consistent and bool(cpu_identity),
                **({'pss_bytes':pss if pss_complete and consistent and pss>0 and bool(cpu_identity) else None,
                    'private_dirty_bytes':private_dirty if private_complete and pss_complete and consistent else None,
                    'swap_pss_bytes':swap_pss if pss_complete and consistent and pss>0 and bool(cpu_identity) else None}
                   if include_pss else {}))


PSS_SAMPLE_INTERVAL = 5.
PSS_SAMPLE_MAX_AGE = 12.
PSS_HISTORY_POINTS = 8


def pss_sample_due(previous, observed):
    old=previous.get('pss_last_attempt') or {}
    return (old.get('clock_id')!=observed['clock_id']
            or observed['monotonic']-old.get('monotonic',float('-inf'))>=PSS_SAMPLE_INTERVAL)


def owned_pss_observation(sample, previous, observed):
    """Record complete physical-memory samples separately from summed RSS.

    Missing or partial tree reads are never treated as a small PSS. A recent
    valid sample may be reused between scheduled polls, but not after a failed read.
    """
    last=previous.get('pss_last_attempt') or {}
    history=list(previous.get('pss_history') or ())
    if last.get('clock_id')!=observed['clock_id']:
        history=[];last={}
    peak=previous.get('peak_pss_bytes',0)
    charge_peak=previous.get('peak_pss_charge_bytes',0)
    count=previous.get('pss_samples',0)
    current=previous.get('current_pss_bytes') if history else None
    charge=previous.get('current_pss_charge_bytes') if history else None
    swap=previous.get('current_swap_pss_bytes') if history else None
    private=previous.get('current_private_dirty_bytes') if history else None
    if 'pss_bytes' in sample:
        last=dict(clock_id=observed['clock_id'],monotonic=observed['monotonic'])
        value=sample['pss_bytes']
        current=charge=swap=private=None
        if type(value) is int and value>0:
            swap=sample.get('swap_pss_bytes') or 0
            current=value;charge=value+swap;peak=max(peak,value);charge_peak=max(charge_peak,charge);count+=1
            private=sample.get('private_dirty_bytes')
            history=(history+[dict(clock_id=last['clock_id'],monotonic=last['monotonic'],bytes=charge)])[-PSS_HISTORY_POINTS:]
        else:
            history=[]  # require a new complete window for dynamic admission
    elif not last or observed['monotonic']-last.get('monotonic',0)>PSS_SAMPLE_MAX_AGE:
        current=charge=swap=private=None
    if not last and not peak:return {}
    return dict(current_pss_bytes=current,current_swap_pss_bytes=swap,current_pss_charge_bytes=charge,
                current_private_dirty_bytes=private,
                peak_pss_bytes=peak,peak_pss_charge_bytes=charge_peak,pss_samples=count,
                pss_last_attempt=last,pss_history=history)


def _valid_pss_peak(sample):
    peak=sample.get('peak_pss_bytes')
    charge=sample.get('peak_pss_charge_bytes',peak)
    count=sample.get('pss_samples')
    if (type(peak) is int and peak>0 and type(charge) is int and charge>=peak
            and type(count) is int and count>=2):
        return peak,charge,count
    return None


def terminal_memory_metrics(previous, receipt, attempt=None):
    """Optional successful telemetry; do not replace stored RSS or result bytes."""
    result={}
    valid=[values for sample in (previous,receipt) if (values:=_valid_pss_peak(sample))]
    if valid:
        peak,charge,samples=map(max,zip(*valid))
        result.update(peak_pss_bytes=peak,peak_pss_charge_bytes=charge,pss_samples=samples)
    wall=_positive(receipt.get('max_wall_seconds')) or _positive(receipt.get('wall_seconds'))
    if wall is None and attempt is not None:
        try:
            returned=json.loads((Path(attempt)/'PROCESS_RETURN.json').read_bytes())
            if returned.get('returncode')==0 and returned.get('signal') is None:
                wall=_positive(returned.get('wall_seconds'))
        except (OSError,ValueError,TypeError):pass
    wall=max(wall or 0,_positive(previous.get('max_wall_seconds')) or 0)
    if wall>0:result['max_wall_seconds']=wall
    return result


def _allocation_memory_view(sample, *, active=False, clock=None):
    """Return a private arithmetic view; its internal RSS key is an effective
    memory charge, never written back into the recorded RSS sample."""
    result=dict(sample,memory_basis='RSS_FALLBACK',raw_peak_rss_bytes=sample.get('peak_rss_bytes',0))
    valid=_valid_pss_peak(sample)
    if valid:
        _,peak,_=valid
        if not active:
            result.update(peak_rss_bytes=peak,memory_basis='PSS')
        else:
            last=sample.get('pss_last_attempt') or {};current=sample.get('current_pss_charge_bytes',sample.get('current_pss_bytes'))
            if (type(current) is int and current>0 and clock
                    and last.get('clock_id')==clock.get('clock_id')
                    and 0<=clock['monotonic']-last.get('monotonic',-1)<=PSS_SAMPLE_MAX_AGE):
                result.update(peak_rss_bytes=max(peak,current),current_rss_bytes=sample.get('current_pss_bytes') or current,memory_basis='PSS')
    return result


# A rate over a shorter span than the peak window still shows how much of a
# newly started task's CPU the node-wide measurement has already counted.
RECENT_CPU_MIN_SECONDS = 1.


def owned_cpu_observation(sample,previous,observed,*,window_seconds=0):
    """Keep a last valid cumulative CPU baseline across unstable samples.

    ``observed_cpu_cores`` is the high-water rate over complete windows.
    ``recent_cpu_cores`` is the rate since the current baseline, reported
    once it spans RECENT_CPU_MIN_SECONDS even if the window is incomplete.
    """
    old=previous.get('cpu_baseline') or {}
    peak=previous.get('observed_cpu_cores',0)
    if sample.get('cpu_sample_consistent') is not True:
        return dict(cpu_seconds=old.get('seconds',0),cpu_baseline=old,observed_cpu_cores=peak)
    now=dict(seconds=sample['cpu_seconds'],clock_id=observed['clock_id'],monotonic=observed['monotonic'])
    if old.get('clock_id')==now['clock_id']:
        elapsed=now['monotonic']-old['monotonic']
        delta=now['seconds']-old['seconds']
        if elapsed>0 and delta>=0:
            recent={'recent_cpu_cores':delta/elapsed} if elapsed>=RECENT_CPU_MIN_SECONDS else {}
            if elapsed>=window_seconds:
                return dict(cpu_seconds=now['seconds'],cpu_baseline=now,observed_cpu_cores=max(peak,delta/elapsed),**recent)
            return dict(cpu_seconds=now['seconds'],cpu_baseline=old,observed_cpu_cores=peak,**recent)
    return dict(cpu_seconds=now['seconds'],cpu_baseline=now,observed_cpu_cores=peak)


def seen_cpu_cores(job):
    """CPU of an owned task that a current node-wide measurement already contains."""
    values = [job.get(key) for key in ('observed_cpu_cores', 'recent_cpu_cores')]
    return max([0, *(value for value in values if type(value) in (int, float) and math.isfinite(value))])


def shared_node_cpus(profile):
    """Whole-node CPUs when this worker holds only a static share of the node.

    Several package lanes can share one acquired node, each with a fixed CPU
    share. The node-wide CPU measurement then includes the sibling lanes.
    """
    value = (((profile or {}).get('slot_policy') or {}).get('resource_limits') or {}).get('shared_node_cpu_count')
    return value if type(value) is int and value > 0 else None



def owned_sample_changed(previous, job):
    # Current instantaneous RSS/cumulative CPU are reported in memory. The
    # durable sample needs the high-water marks, state and CPU-window anchor.
    return any(previous.get(key)!=value for key,value in job.items()
               if key not in ('current_rss_bytes','cpu_seconds','recent_cpu_cores'))


def child_cpu_seconds():
    try:
        import resource
        usage = resource.getrusage(resource.RUSAGE_CHILDREN)
        return usage.ru_utime + usage.ru_stime
    except (ImportError, OSError, ValueError):
        return None


@contextmanager
def sample_q3_execution(pid, enabled, *, interval=.25, measure_pss=False):
    """Observe only the adapter owned by the current attempt; one final record."""
    if not enabled:
        yield None
        return
    stop = threading.Event()
    sample = dict(peak_rss_bytes=0, samples=0)
    def observe():
        last_pss=float('-inf')
        while not stop.is_set():
            try:
                now=time.monotonic(); measure=measure_pss and now-last_pss>=2*PSS_SAMPLE_INTERVAL
                observed=owned_tree_sample(pid, include_pss=measure)
                if measure:
                    last_pss=now
                    value=observed.get('pss_bytes')
                    if type(value) is int and value>0:
                        sample['peak_pss_bytes']=max(sample.get('peak_pss_bytes',0),value)
                        sample['peak_pss_charge_bytes']=max(sample.get('peak_pss_charge_bytes',0),value+(observed.get('swap_pss_bytes') or 0))
                        sample['pss_samples']=sample.get('pss_samples',0)+1
                rss=observed['rss_bytes']
                sample['rss_high_water_sum_bytes']=max(sample.get('rss_high_water_sum_bytes',0),observed.get('rss_high_water_sum_bytes',rss))
                if rss > 0:
                    sample['peak_rss_bytes'] = max(sample['peak_rss_bytes'], rss)
                    sample['samples'] += 1
            except Exception:
                # Operational sampling must never fail an otherwise valid task.
                pass
            stop.wait(interval)
    thread = threading.Thread(target=observe, name='q3-owned-resource-sample', daemon=True)
    try:
        thread.start()
    except RuntimeError:
        yield None
        return
    try:
        yield sample
    finally:
        stop.set()
        thread.join()


def q3_execution_observation(assignment, profile, receipt, sample, cpu_before):
    """Return timing metadata only for a fully exited successful Q3 adapter."""
    # The launcher can carry the operational identity helper alongside an older
    # fixed scientific checkout. Do not require changing that checkout.
    try:
        from ._pipeline_host_profiles import q3_cpu_measurement_key, q3_measurement_host
    except ImportError:
        from .rpe_host_profiles import q3_cpu_measurement_key, q3_measurement_host
    if not assignment or not sample or sample['samples'] < 2 or receipt.get('returncode') != 0 or receipt.get('signal') is not None:
        return None
    request = assignment['request']
    key = q3_cpu_measurement_key(request, profile)
    cpus = (assignment.get('pbs_launch_resources') or {}).get('cpu', profile.get('task_cpu_count') or profile.get('dp_workers'))
    dp = profile.get('dp_workers')
    if not key or type(cpus) is not int or type(dp) is not int or dp < 1 or cpus-dp not in (0,1):
        return None
    cpu_after = child_cpu_seconds()
    cpu = max(0.,cpu_after-cpu_before) if cpu_after is not None and cpu_before is not None else None
    return dict(schema='RPE_Q3_EXECUTION_RESOURCES_V1', key=key,
        memory_class_key=q3_cpu_measurement_key(request, profile, memory_class=True),
        job_id=assignment['job_id'], attempt_id=assignment['attempt_id'], request_sha256=assignment['request_sha256'],
        host_id=profile['host_id'], policy_host_id=q3_measurement_host(profile),
        method=request['method'], route_kind=request['route']['kind'],
        task_cpu_count=cpus, dp_workers=dp, wall_seconds=receipt['wall_seconds'], cpu_seconds=cpu,
        **({'cpu_measurement_node': os.uname().nodename} if 'q3_initial_cpu_count' in profile else {}),
        **({'serial_evaluator': True} if finite_support_serial(profile, assignment.get('q3_evaluator')) else {}), **sample)


def valid_q3_execution_receipt(sample, request, receipt, outcome, *, policy_host, attempt=None):
    """Check optional operational metadata against the existing result receipt."""
    from .rpe_q3_worker import digest
    try:
        return (sample['schema']=='RPE_Q3_EXECUTION_RESOURCES_V1'
            and sample['policy_host_id']==policy_host
            and sample['job_id']==request['request_id']==outcome['request_id']
            and sample['request_sha256']==digest(request)
            and isinstance(sample['attempt_id'],str) and bool(sample['attempt_id'])
            and isinstance(sample['key'],str) and len(sample['key'])==64
            and (attempt is None or sample['attempt_id']==attempt)
            and sample['method']==request['method'] and sample['route_kind']==request['route']['kind']
            and type(sample['dp_workers']) is int and sample['dp_workers']>=1
            and type(sample['task_cpu_count']) is int and sample['task_cpu_count']-sample['dp_workers'] in (0,1)
            and sample['wall_seconds']==receipt['wall_seconds'] and sample['wall_seconds']>0
            and type(sample['samples']) is int and sample['samples']>=2
            and type(sample['peak_rss_bytes']) is int and sample['peak_rss_bytes']>0
            and receipt['returncode']==0 and receipt.get('signal') is None
            and outcome['status'] in ('MODEL_BOUND_MEETS_ADOPTED_THRESHOLD','MODEL_BOUND_EXCEEDS_ADOPTED_THRESHOLD','INCONCLUSIVE'))
    except (KeyError, TypeError, ValueError):
        return False


def _outcome_file_version(st):
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns


def terminal_outcome_fields(attempt, cache=None):
    """Extract the two strings used by resource accounting for a completed attempt."""
    path = Path(attempt) / 'OUTCOME.json'
    try:
        if cache is not None and attempt in cache:
            previous, fields = cache[attempt]
            if _outcome_file_version(path.stat()) == previous:
                return fields
        with path.open('rb') as stream:
            if cache is not None:
                version = _outcome_file_version(os.fstat(stream.fileno()))
            # Decimal proof integers can have hundreds of thousands of digits.
            # Ignoring numeric tokens also keeps a numeric request_id distinct from a string.
            outcome = json.load(stream, parse_int=lambda _: None)
            if not isinstance(outcome, dict):
                return {}
            fields = {key: outcome[key] for key in ('request_id', 'status')
                      if isinstance(outcome.get(key), str)}
            if cache is not None:
                cache[attempt] = (version, fields)
            return fields
    except (OSError, ValueError):
        return {}  # Unavailable or incomplete evidence can be read again on the next poll.


def successful_terminal_sample(attempt, *, validated_q3_peak=0, outcome=None):
    """Count completed workloads, including receipt-bound inconclusive Q3."""
    try:
        receipt=json.loads((Path(attempt)/'PROCESS_RETURN.json').read_bytes())
        if outcome is None:
            outcome = terminal_outcome_fields(attempt)
        return (receipt.get('returncode')==0 and receipt.get('signal') is None
                and (outcome.get('status') in ('PREPARATION_COMPLETE',
                    'MODEL_BOUND_MEETS_ADOPTED_THRESHOLD','MODEL_BOUND_EXCEEDS_ADOPTED_THRESHOLD')
                     or outcome.get('status') == 'INCONCLUSIVE' and validated_q3_peak > 0))
    except (OSError,ValueError,AttributeError):
        return False


def terminal_q3_resources(attempt,assignment,profile, *, outcome=None):
    """Use finer supervisor resources only with the exact successful receipt."""
    try:
        def read(name):return json.loads((attempt/name).read_bytes())
        sample=read('Q3_EXECUTION_RESOURCES.json');receipt=read('PROCESS_RETURN.json')
        if outcome is None:
            outcome = terminal_outcome_fields(attempt)
        try:
            from ._pipeline_host_profiles import q3_measurement_host
        except ImportError:
            from .rpe_host_profiles import q3_measurement_host
        host=q3_measurement_host(profile)
        if valid_q3_execution_receipt(sample,assignment['request'],receipt,outcome,
                                      policy_host=host,attempt=assignment['attempt_id']):
            return sample
    except (OSError,ValueError,TypeError,KeyError,ImportError):pass
    return {}


def terminal_q3_peak(attempt,assignment,profile):
    return terminal_q3_resources(attempt,assignment,profile).get('peak_rss_bytes', 0)


def _fixed_workload_document(root, name, sha):
    """Read only the declared immutable planning input (never scientific execution)."""
    path = Path(root) / name.removeprefix('workspace/')
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != sha:
        raise ValueError('Workload input hash differs')
    return json.loads(raw)


def preparation_workload(request, *, artifact_cache=None):
    """Physical work counts, independent of configuration ID or target host.

    Unknown/older schemas retain their existing resource policy. Counts are
    operational proxies, not RZ estimates or scientific admission decisions.
    """
    prep = request.get('preparation') or {}
    inputs = prep.get('inputs', {})
    if (prep.get('provider') == 'HCHAIN_SCOPED' and prep.get('stage') in ('compile','audit')
            and artifact_cache is not None and isinstance(inputs,dict)):
        # H-chain already transfers a compact content-addressed PLAN packet
        # for each exact logical batch. No new science or request bytes are
        # needed to classify its price workload.
        try:
            sha=inputs['PLAN.json']
            cmd=prep['command']
            targets=cmd[cmd.index('--targets')+1]
            return deepcopy(_hchain_price_workload(str(artifact_cache.path(sha)), sha, prep['stage'],
                (prep.get('source') or {}).get('commit'), targets))
        except (OSError,ValueError,KeyError,TypeError,IndexError,AttributeError):
            return None
    if not isinstance(inputs, dict) or not prep.get('controller_root'):
        return None
    candidates = [(name, sha) for name, sha in inputs.items() if name.startswith('workspace/') and
                  name.endswith(('/df_prices/INPUTS.json', '/PF_COMPILE.INPUT.json', '/PF_HOLDOUT_COMPILE.INPUT.json'))]
    if len(candidates) != 1:
        return None
    name, sha = candidates[0]
    return _workload_from_input(prep['controller_root'], name, sha, prep.get('stage'), prep.get('provider'),
                                (prep.get('source') or {}).get('commit'), bool(prep.get('parallel_df_price_axes')),
                                prep.get('df_event_layout'))


@lru_cache(maxsize=16384)
def _hchain_price_workload(path, sha, stage, source, targets):
    """Use the existing H-chain price-priority proxy on an exact PLAN packet."""
    raw=Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest()!=sha:
        raise ValueError('H-chain resource PLAN packet hash differs')
    plan=json.loads(raw)
    cells={}
    for design in plan['designs']:
        for cell in design['anchors'] if stage=='compile' else [design['holdout']]:
            if cell is not None:
                cells[cell['id']]=cell
    selected=json.loads(targets)
    if (not isinstance(selected,list) or not selected or
            len({tuple(target) for target in selected})!=len(selected)):
        raise ValueError('Invalid H-chain resource target list')
    selected_cells = []
    for cid,index in selected:
        cell = cells[cid]
        # The fixed provider/transport enforces the permitted path count.
        # Resource classification accepts an explicitly requested nonnegative
        # path even if a later validation look exceeds the scope's base count.
        # This estimate neither admits a path nor changes its scientific scope.
        if type(index) is not int or index<0:
            raise ValueError('Invalid H-chain workload target index')
        selected_cells.append(cell)
    return hchain_price_workload_from_cells(plan, stage, source, selected_cells)


def hchain_price_workload_from_cells(plan, stage, source, cells):
    """The common price planner and fixed packet reader use the same load proxy."""
    costs=[];shapes=set()
    for cell in cells:
        q=cell['q'];prefix=cell['prefix'];outer=cell['R_outer'] or 0
        if (type(q) is not int or q<1 or type(prefix) is not int or prefix<0
                or type(outer) is not int or outer<0):
            raise ValueError('Invalid H-chain workload metadata')
        # Same non-scientific load proxy as the existing price priority.
        costs.append(q*(prefix+1)+q*outer)
        shapes.add(json.dumps([cell['method'],cell.get('formula')],sort_keys=True,separators=(',',':')))
    if not costs:raise ValueError('Empty H-chain price workload')
    binding=hashlib.sha256(json.dumps(dict(binding=plan.get('binding'),compiler=plan.get('compiler'),
        system=plan['scope'].get('system')),sort_keys=True,separators=(',',':')).encode()).hexdigest()
    return dict(family='HCHAIN_PRICE_LOAD_V1',shape=[binding,*sorted(shapes)],stage=stage,
                provider='HCHAIN_SCOPED',source=source,peak_units=max(costs),
                total_units=2*sum(costs),path_units=sum(costs),axis_jobs=2*len(costs),
                path_count=len(costs),parallel_axes=False)


def fixed_pf_compile_memory_floor(request):
    """Admission floor for the H4 resource-refined adapter, not other providers.

    Mirror its measured cell-memory envelope and 3 GiB headroom so an
    impossible assignment does not wait in that adapter forever. The adapter
    is a fixed scientific transport input and cannot import new controller code.
    """
    prep = request.get('preparation') or {}
    if prep.get('provider') not in ('PF_COMPILE', 'PF_HOLDOUT_COMPILE') or prep.get('inputs', {}).get(
            'private/pf-transport/scripts/run_pf_preparation_stage.py') != (
            '8defe58d81bc2125e2999e8ccf5c1b16083583014a254362b3b4b93b2750efb6'):
        return None
    workload = preparation_workload(request)
    if not workload or workload['family'] != 'PF_STEP_COUNT_V1':
        return None
    units = workload['peak_units']
    gib = 1024**3
    low, high = 6147, 45056
    if units <= low:
        cell = max(8*gib, (22*gib*units+low-1)//low)
    elif units <= high:
        cell = 22*gib + (8*gib*(units-low)+high-low-1)//(high-low)
    else:
        cell = (30*gib*units+high-1)//high
    return cell + 3*gib


@lru_cache(maxsize=2048)
def _workload_from_input(root, name, sha, stage, provider, source, parallel_axes, df_event_layout=None):
    try:
        doc = _fixed_workload_document(root, name, sha)
        cells = []; event_shapes = []
        if name.endswith('/df_prices/INPUTS.json'):
            family = 'DF_EVENT_COUNT_V1'
            for cell in doc['cells']:
                req = cell['request']; ctx = req['physical_context']; physical = ctx['physical_candidate']
                binding = ctx['binding']
                shape = [physical['system'], physical['method'], physical['formula'], binding['basis'],
                         binding['rank'], binding['compiler'], binding['control']]
                count = ctx['structure']['event_count']
                if type(count) is not int or count < 1:
                    return None
                paths = len(cell['indices']); axes = len(req['axes'])
                if paths and axes:
                    cells.append((shape, count, paths, axes, count + physical['q'] * (physical['prefix'] + 1)))
                    event_shapes.append((physical['prefix'], physical.get('K')))
        else:
            family = 'PF_STEP_COUNT_V1'
            configuration = doc['value']['configuration']; spec = configuration['spec']; binding = spec['binding']
            shape = [binding['system'], spec['method'], spec['formula'], binding['basis'],
                     binding['rank'], binding['compiler'], binding['control']]
            rounds = {r['m']: r for r in configuration['rounds']}
            for m in doc['rounds']:
                physical = rounds[m].get('physical', rounds[m]); count = physical.get('q_PF')
                axes = len(doc['axes_by_round'][str(m)])
                if type(count) is not int or count < 1:
                    return None
                if axes:cells.append((shape, count, 1, axes, count * (spec['L_D'] + 1)))
        if not cells or any(c[0] != cells[0][0] for c in cells):
            return None
        result = dict(family=family, shape=cells[0][0], stage=stage, provider=provider, source=source,
                    peak_units=max(c[4] for c in cells), total_units=sum(c[4]*c[2]*c[3] for c in cells),
                    path_units=sum(c[1]*c[2] for c in cells), axis_jobs=sum(c[2]*c[3] for c in cells),
                    path_count=sum(c[2] for c in cells),
                    parallel_axes=parallel_axes)
        if df_event_layout and family == 'DF_EVENT_COUNT_V1':
            result['df_event_layout'] = df_event_layout
            result['event_shapes'] = [list(x) for x in sorted(set(event_shapes),key=repr)]
            result['path_workers'] = result['path_count']
        return result
    except (OSError, ValueError, TypeError, KeyError, AttributeError, IndexError):
        return None



@lru_cache(maxsize=1024)
def _event_path_counts(root, name, sha):
    doc = _fixed_workload_document(root, name, sha)
    return [(cell['m'], cell['request']['physical_context']['structure']['event_count'], tuple(cell['indices']))
            for cell in doc['cells']]


# The existing finite-support adapter dispatches a serial NumPy/Fraction
# kernel rather than the ordinary parallel DP. Scope the reduced CPU
# reservation to its verified immutable adapter/kernel bytes, not the
# molecule or a guessed shot threshold. The science DP setting stays fixed.
_FINITE_SUPPORT_SERIAL_FILES = {
    'scripts/run_rpe_optimizer_q3_job.py': '94e83b45874b51be2a6af3ffef2820af17310ce230b02d11a98f1732890b737b',
    'src/trottertracks/rpe_large_shot_bounds.py': '80e851014196dec7e044d4caaf9fd08fdf5aa647a818483aa7ee6f820e6bc605',
}
_CACHED_FINITE_SUPPORT_SERIAL_FILES = {
    'scripts/run_rpe_optimizer_q3_job.py': '9d91acc34ea437dfd6baab7b802278b5100079990b4aba9f768232363e7e844a',
    'src/trottertracks/rpe_large_shot_bounds.py': 'e06a0945c3502eb46966d48ff0eff056b2273315e37b4e9c402d79232d498d14',
}


def finite_support_serial(runtime, evaluator, *, library_threads=1):
    files = (runtime.get('adapter_manifest') or {}).get('files', {})
    return (evaluator == 'RPE_FINITE_SUPPORT_MSE_V1' and library_threads == 1
            and runtime.get('library_threads', (runtime.get('pbs') or {}).get('library_threads', 1)) == 1
            and any(all(files.get(name) == sha for name, sha in expected.items())
                    for expected in (_FINITE_SUPPORT_SERIAL_FILES, _CACHED_FINITE_SUPPORT_SERIAL_FILES)))


def runtime_cpu_footprint(runtime, *, request=None, evaluator=None, library_threads=1):
    """Reserve the workers actually used by the selected execution stage."""
    provider = ((request or {}).get('preparation') or {}).get('provider', runtime.get('preparation_provider'))
    task_cpus = int(runtime.get('task_cpu_count') or 1)
    if provider == 'HCHAIN_SCOPED':
        # H-chain providers use task_cpu_count, with fixed inner BLAS threads.
        # The inherited Q3 DP worker setting is unused by these preparations.
        return task_cpus
    if not provider and finite_support_serial(runtime, evaluator, library_threads=library_threads):
        # The verified serial evaluator does not enter the DP pool. Preserve
        # an explicitly larger requested CPU reservation.
        return task_cpus
    return max(int(runtime.get('dp_workers') or 1) * library_threads, task_cpus)


def owned_preparation_observation(attempt, assignment, profile, peak, *, memory_sample=None):
    """Read only size/usage from this attempt; no new result or raw file is made."""
    request = assignment['request']; prep = request.get('preparation') or {}
    if not prep or type(peak) is not int or peak <= 0:return None
    observation = dict(job_id=assignment['job_id'], attempt_id=assignment['attempt_id'],
                       request_sha256=assignment['request_sha256'], peak_rss_bytes=peak,
                       cpu_count=(runtime_cpu_footprint(profile, request=request) if prep.get('provider') == 'HCHAIN_SCOPED'
                                  else max(1, profile.get('task_cpu_count') or profile.get('dp_workers') or 1)))
    attempt = Path(attempt)
    # Count each completed raw path once, even with both axis hard links.
    inputs = prep.get('inputs') or {}
    if not isinstance(inputs, dict):return observation
    for name, sha in inputs.items():
        if not name.startswith('workspace/') or not name.endswith('/df_prices/INPUTS.json'):continue
        try:
            cells = _event_path_counts(str(attempt/'workspace'), name, sha)
            base = (attempt/name).parent
            data = base/'calibration'/'acquisition'
            if not data.exists():data = base/'holdout'/'acquisition'
            units = size = 0
            for m, count, indices in cells:
                for index in indices:
                    path = data/f'm{m}'/f'p{index}'
                    # Paired workers store a single axes_XY trajectory. Old
                    # split workers may have X/Y hard links or separate files.
                    candidates=[path/'events_PRIVATE.json', *[path/axis/'events_PRIVATE.json'
                                for axis in ('axes_XY','axes_X','axes_Y')]]
                    unique={}
                    for event_file in candidates:
                        if not event_file.is_file():continue
                        parent=event_file.parent
                        if not ((parent/'STRUCTURAL.json').is_file() or
                                parent==path and (path/'SHARED_EVENTS.json').is_file()):continue
                        stat=event_file.stat();unique[(stat.st_dev,stat.st_ino)]=stat.st_size
                    if unique:
                        units += count;size += sum(unique.values())
            if units and size:observation.update(stored_path_units=units, unique_event_bytes=size)
        except (OSError, ValueError, TypeError, KeyError, AttributeError):pass
    try:
        receipt = json.loads((attempt/'PROCESS_RETURN.json').read_text())
        outcome = json.loads((attempt/'OUTCOME.json').read_text())
        observation['completed'] = (receipt.get('returncode') == 0 and receipt.get('signal') is None
                                    and outcome.get('status') == 'PREPARATION_COMPLETE')
        elapsed = receipt.get('wall_seconds')
        if type(elapsed) in (int, float) and math.isfinite(elapsed) and elapsed > 0:
            observation['elapsed_seconds'] = elapsed
    except (OSError, ValueError, TypeError):pass
    if observation.get('completed') is True and memory_sample is not None:
        observation.update({k:v for k,v in terminal_memory_metrics(memory_sample,{},None).items()
                            if k in ('peak_pss_bytes','peak_pss_charge_bytes','pss_samples')})
    return observation

def _near_scale_envelope(target, samples, *, margin=1.0):
    """Fixed overhead plus variable workload; never let a tiny sample dominate.

    All values are normalized to comparable workers before fitting. Adjacent
    logarithmic scales (including the closest observed scale when outside the
    range) determine the variable term. A single scale cannot identify an
    intercept, so retain conservative proportional growth in that case.
    """
    if not samples:return None
    distinct = {size for size, _ in samples}
    if len(distinct) == 1:
        return margin * max(value * max(1, target/size) for size, value in samples)
    overhead = min(value for _, value in samples)
    distance = min(abs(math.log2(target/size)) for size, _ in samples)
    neighbors = [(size,value) for size,value in samples
                 if abs(math.log2(target/size)) <= distance + 1]
    # Only measured variation supplies a slope. Do not extrapolate fixed
    # interpreter memory or launch/collection time as if it grew per event.
    estimates = [overhead + max(0, value-overhead)*target/size for size,value in neighbors]
    if target >= max(distinct) and all(value <= overhead for _,value in neighbors):
        estimates += [value*target/size for size,value in neighbors]
    return margin * max(estimates)


def preparation_forecast(request, observations, *, cpu_count=None, host=None, prefer_pss=False):
    """Conservative envelope from comparable owned attempts, including partial peaks.

    Time only uses completed observations. Storage is based on unique path
    records (not X/Y hard-link counts). A smaller trial cannot silently lower
    the static reservation. An unfinished peak is a lower bound, not a timing sample.
    """
    if not observations:return {}
    target = preparation_workload(request)
    if target is None:return {}
    return _preparation_forecast(target, observations, cpu_count=cpu_count, host=host, prefer_pss=prefer_pss)


_FORECAST_FIELDS = ('family', 'shape', 'provider', 'stage', 'source', 'parallel_axes')


@lru_cache(maxsize=256)
def _price_group(shape, stage, source):
    return json.dumps(['HCHAIN_PRICE_LOAD_V1', shape, 'HCHAIN_SCOPED', stage, source, False],
                      separators=(',', ':'))


def _forecast_group(workload):
    shape = workload.get('shape')
    if (workload.get('family') == 'HCHAIN_PRICE_LOAD_V1' and workload.get('provider') == 'HCHAIN_SCOPED'
            and workload.get('parallel_axes') is False and isinstance(shape, list)
            and all(isinstance(item, str) for item in shape)
            and isinstance(workload.get('stage'), str) and isinstance(workload.get('source'), str)):
        return _price_group(tuple(shape), workload['stage'], workload['source'])
    return json.dumps([workload.get(k) for k in _FORECAST_FIELDS], sort_keys=True, separators=(',', ':'))


def _duration_sample(observation, sample, host, cpu_count, layout):
    workers = observation.get('cpu_count')
    elapsed = observation.get('elapsed_seconds')
    matching = layout == sample.get('df_event_layout')
    if (observation.get('completed') is True and host == observation.get('host') and
            type(elapsed) in (int, float) and math.isfinite(elapsed) and elapsed > 0 and
            type(workers) is int and workers > 0 and (matching or not sample.get('df_event_layout'))):
        return sample['total_units'], elapsed * max(1, workers/(cpu_count or workers)), matching


def _duration_estimate(units, samples):
    matching = [(size, value) for size, value, same in samples if same]
    timed = matching if any(.5 <= size/units <= 2 for size, _ in matching) else [
        (size, value) for size, value, _ in samples]
    return _near_scale_envelope(units, timed)


class PreparationForecastIndex:
    """Immutable observation revision with per-workload forecast caches."""

    def __init__(self, observations):
        grouped=defaultdict(list)
        self.attempt_groups={}
        for sample in observations:
            group=_forecast_group(sample.get('workload') or {})
            grouped[group].append(sample)
            if sample.get('attempt_id'):self.attempt_groups[sample['attempt_id']]=group
        self.groups={group:tuple(samples) for group,samples in grouped.items()}
        self.group_caches={group:self._cache(samples) for group,samples in self.groups.items()}
        self.duration_caches = {group:self._duration_cache(samples) for group,samples in self.groups.items()
                                if (samples[0].get('workload') or {}).get('family') == 'HCHAIN_PRICE_LOAD_V1'}

    @staticmethod
    def _timing(item):
        work = item.get('workload') or {}
        if not all(type(work.get(k)) is int and work[k] > 0
                   for k in ('peak_units', 'total_units', 'path_units', 'axis_jobs')):
            return None
        host, layout = item.get('host'), work.get('df_event_layout')
        if sample := _duration_sample(item, work, host, None, layout):
            return (host, item['cpu_count'], layout, sample[0]), sample[1]

    @staticmethod
    def _extend_ranges(ranges, samples):
        # Within one size/width the slope is monotone in elapsed time.
        # The envelope needs the minimum for overhead and the maximum for
        # the slope, including the single-scale and flat-tail cases.
        for item in samples:
            if (timing := PreparationForecastIndex._timing(item)) is None:
                continue
            key, elapsed = timing
            low, high = ranges.get(key, (elapsed, elapsed))
            ranges[key] = min(low, elapsed), max(high, elapsed)
        return ranges

    @staticmethod
    def _duration_cache(samples, ranges=None):
        # Keep construction lazy on Resume. A published range map is never
        # modified in place, even if two feedback snapshots warm it together.
        def projected():
            nonlocal ranges
            if ranges is None:
                ranges = PreparationForecastIndex._extend_ranges({}, samples)
            return ranges

        @lru_cache(maxsize=4096)
        def seconds(units, cpu_count, host, layout):
            timed = []
            for (source, workers, tag, size), (low, high) in projected().items():
                if source != host or (tag and tag != layout):
                    continue
                scale = max(1, workers/(cpu_count or workers))
                timed.append((size, low * scale, tag == layout))
                if low != high:
                    timed.append((size, high * scale, tag == layout))
            return _duration_estimate(units, timed)
        seconds.warm_ranges = lambda: ranges
        return seconds

    def price_seconds(self, target, cpu_count, host):
        if not target:
            return None
        layout = target.get('df_event_layout')
        if target.get('family') == 'HCHAIN_PRICE_LOAD_V1':
            group = _forecast_group(target)
            cached = self.duration_caches.get(group)
            if not cached:
                return None
            try:
                value = cached(target['total_units'], cpu_count, host, layout)
            except TypeError:
                # A structured layout or other unhashable metadata still
                # has the original equality-based reference path.
                if layout is None:
                    timed = []
                    for item in self.groups[group]:
                        if self._timing(item) is not None:
                            sample = _duration_sample(item, item['workload'], host, cpu_count, None)
                            if sample is not None:
                                timed.append(sample)
                    return _duration_estimate(target['total_units'], timed)
            else:
                return math.ceil(value) if value and layout is not None else value
        return self.forecast_workload(target, cpu_count=cpu_count, host=host).get('seconds')

    @staticmethod
    def _cache(samples):
        @lru_cache(maxsize=512)
        def forecast(target_json,cpu_count,host,prefer_pss):
            return _preparation_forecast(json.loads(target_json),samples,cpu_count=cpu_count,host=host,prefer_pss=prefer_pss)
        return forecast

    def with_updates(self, changed):
        """Replace only groups touched by accepted sample deltas."""
        result=object.__new__(PreparationForecastIndex)
        result.groups=self.groups.copy();result.group_caches=self.group_caches.copy()
        result.duration_caches = self.duration_caches.copy()
        result.attempt_groups=self.attempt_groups.copy()
        # A completion wave can replace many attempts in the same group.
        # Filter its old members once, not once per arriving attempt.
        updates = {item['attempt_id']: item for item in changed}
        replacements = defaultdict(list)
        for attempt, item in updates.items():
            old=result.attempt_groups.get(attempt)
            new=_forecast_group(item.get('workload') or {})
            if old is not None:
                replacements.setdefault(old, [])
            replacements[new].append(item)
            result.attempt_groups[attempt]=new
        for group, additions in replacements.items():
            previous = self.duration_caches.get(group)
            ranges = previous.warm_ranges() if previous else None
            records = []
            for sample in self.groups.get(group, ()):
                attempt = sample.get('attempt_id')
                if attempt not in updates:
                    records.append(sample)
                elif ranges is not None and (old := self._timing(sample)) is not None:
                    # A replacement can remove an extremum or move groups.
                    # Only that group's next timing request needs a rebuild.
                    if result.attempt_groups[attempt] != group or old != self._timing(updates[attempt]):
                        ranges = None
            records.extend(additions)
            result.groups[group]=tuple(records)
            result.group_caches[group]=self._cache(result.groups[group])
            if records and (records[0].get('workload') or {}).get('family') == 'HCHAIN_PRICE_LOAD_V1':
                if ranges is not None:
                    try:
                        updated = self._extend_ranges(ranges.copy(), additions)
                    except TypeError:
                        ranges = None  # Structured metadata uses the reference fit.
                    else:
                        if ranges == updated:
                            continue
                        ranges = updated
                result.duration_caches[group] = self._duration_cache(result.groups[group], ranges)
            else:
                result.duration_caches.pop(group, None)
        return result

    def forecast(self, request, *, cpu_count=None, host=None, prefer_pss=False):
        return self.forecast_workload(preparation_workload(request),cpu_count=cpu_count,host=host,prefer_pss=prefer_pss)

    def forecast_workload(self, target, *, cpu_count=None, host=None, prefer_pss=False):
        if not target:return {}
        cache=self.group_caches.get(_forecast_group(target))
        return dict(cache(json.dumps(target,sort_keys=True,separators=(',',':')),cpu_count,host,prefer_pss)) if cache else {}


def comparable_preparation_memory(request, observations, *, cpu_count, host, runtime_sha256=None, prefer_pss=False):
    """Replace only a cold full-node fallback using a completed comparable trial.

    Smaller workloads, partial peaks and another host/runtime are insufficient
    to reduce a reservation. Existing owned/static reservations are untouched.
    """
    target = preparation_workload(request)
    if target is None or not host or not observations:
        return None
    upper = []; physical = []
    for item in observations:
        sample = item.get('workload') or {}
        if (item.get('host') != host or item.get('completed') is not True
                or (runtime_sha256 is not None and item.get('runtime_profile_sha256') != runtime_sha256)
                or item.get('cpu_count') != cpu_count
                or any(sample.get(k) != target.get(k) for k in _FORECAST_FIELDS)
                or sample.get('df_event_layout') != target.get('df_event_layout')
                or sample.get('event_shapes') != target.get('event_shapes')):
            continue
        if any(type(sample.get(k)) is not int or sample[k] < target[k]
               for k in ('peak_units', 'total_units', 'axis_jobs', 'path_units')):
            continue
        peak = item.get('peak_rss_bytes')
        if type(peak) is int and peak > 0:
            upper.append(math.ceil(1.5*peak))
        view=_allocation_memory_view(item)
        if prefer_pss and view.get('memory_basis')=='PSS':
            physical.append(math.ceil(1.5*view['peak_rss_bytes']))
    return max(physical or upper, default=None)


def _preparation_forecast(target, observations, *, cpu_count=None, host=None, prefer_pss=False):
    forecasts = {}; legacy_storage=[]; matching_storage=[];memory_samples=[];layout_memory=[];time_samples=[]
    pss_layout=[];pss_other=[]
    keys = _FORECAST_FIELDS
    def add(key, value):
        forecasts[key] = max(forecasts.get(key, 0), math.ceil(value))
    for observation in observations or ():
        sample = observation.get('workload') or {}
        if any(sample.get(k) != target[k] for k in keys):continue
        if not all(type(sample.get(k)) is int and sample[k] > 0 for k in ('peak_units','total_units','path_units','axis_jobs')):
            continue
        workers = observation.get('cpu_count')
        peak = observation.get('peak_rss_bytes')
        if type(workers) is int and workers > 0 and type(peak) is int and peak > 0:
            active = min(sample.get('path_workers',sample['axis_jobs']), workers)
            target_active = min(target.get('path_workers',target['axis_jobs']), cpu_count or workers)
            item = (sample['peak_units'], peak / active * target_active)
            if target.get('df_event_layout') == sample.get('df_event_layout'):
                layout_memory.append(item)
            elif not sample.get('df_event_layout'):
                memory_samples.append(item)
            view=_allocation_memory_view(observation)
            if (prefer_pss and observation.get('completed') is True and observation.get('host')==host
                    and view.get('memory_basis')=='PSS'):
                physical=(sample['peak_units'], view['peak_rss_bytes']/active*target_active)
                if target.get('df_event_layout')==sample.get('df_event_layout'):pss_layout.append(physical)
                elif not sample.get('df_event_layout'):pss_other.append(physical)
        stored = observation.get('unique_event_bytes'); units = observation.get('stored_path_units')
        if type(stored) is int and stored > 0 and type(units) is int and units > 0:
            estimate = stored * target['path_units']/units
            if target.get('df_event_layout'):
                if (sample.get('df_event_layout') == target['df_event_layout']
                        and sample.get('event_shapes') == target.get('event_shapes')):
                    matching_storage.append(estimate)
                elif not sample.get('df_event_layout'):
                    legacy_storage.append(estimate)
            elif not sample.get('df_event_layout'):
                legacy_storage.append(estimate)
        duration = _duration_sample(observation, sample, host, cpu_count, target.get('df_event_layout'))
        if duration is not None:
            time_samples.append(duration)
    comparable_layout = any(.5 <= size/target['peak_units'] <= 2 for size,_ in layout_memory)
    comparable_pss=any(.5 <= size/target['peak_units'] <= 2 for size,_ in pss_layout)
    physical=_near_scale_envelope(target['peak_units'],pss_layout if comparable_pss else pss_layout+pss_other,margin=1.5)
    if physical is not None:
        add('memory_bytes',physical)
    elif estimate := _near_scale_envelope(target['peak_units'], layout_memory if comparable_layout else layout_memory+memory_samples, margin=1.5):
        add('memory_bytes', estimate)
    if estimate := _duration_estimate(target['total_units'], time_samples):add('seconds', estimate)
    if matching_storage or legacy_storage:add('storage_bytes',max(matching_storage or legacy_storage))
    return forecasts

def resource_class(request, evaluator=None):
    preparation = request.get('preparation')
    if preparation:
        return 'preparation:' + preparation['stage'] + ':' + preparation['provider']
    return 'q3:' + ('finite_support' if evaluator == 'RPE_FINITE_SUPPORT_MSE_V1' else 'count_dp')


def measured_resource_class(request, evaluator=None, runtime=None, *, preparation_detail=False, workload=None):
    """Group comparable requests for capacity estimates, not result identity."""
    category = resource_class(request, evaluator)
    runtime = runtime or {}
    if preparation := request.get('preparation'):
        if not preparation_detail:
            return category
        # Source and the fixed resource footprint affect memory measurements.
        # A previous provider's peak must not govern every later provider.
        source = (preparation.get('source') or {}).get('commit', '')
        category = ':'.join(map(str, (category, source, runtime.get('task_cpu_count', ''),
                                      runtime.get('task_memory_bytes', ''), runtime.get('dp_workers', ''))))
        if workload:
            # Powers-of-two classes reuse nearby scales instead of making a
            # class for every candidate. They are never scientific identities.
            factors = [workload[k].bit_length() for k in ('peak_units', 'total_units', 'axis_jobs', 'path_units')]
            shape = hashlib.sha256(json.dumps(workload['shape'], separators=(',', ':')).encode()).hexdigest()
            category += ':' + ':'.join(map(str, (workload['family'], shape, workload['parallel_axes'], *factors)))
            if workload.get('df_event_layout'):category += ':'+workload['df_event_layout']
        return category
    shots = tuple(request.get('N_X', ())) + tuple(request.get('N_Y', ()))
    if not shots or any(type(value) is not int or value < 1 for value in shots):
        return category
    adapter = (runtime.get('adapter_manifest') or {}).get('commit', '')
    view = request.get('route', {}).get('view_commit', '')
    return ':'.join(map(str, (category, request.get('method', ''), view, adapter,
                              runtime.get('dp_workers', ''), len(shots), max(shots).bit_length())))


def _finite_support_cpu_reservations(profile, peaks):
    """Convert legacy CPU estimates only for the same verified serial runtime.

    Keep the original memory peaks and observed CPU high-water values. A
    profile with different adapter bytes, library threads or an explicit
    larger reservation retains its ordinary accounting.
    """
    runtimes = [(None, profile)] + [(r.get('view_commit'), r['profile'])
        for r in profile.get('route_profiles', ()) if isinstance(r.get('profile'), dict)]
    for kind, sample in peaks.items():
        fields = kind.split(':')
        if len(fields) != 8 or fields[:2] != ['q3', 'finite_support']:
            continue
        selected = [runtime for view, runtime in runtimes
            if (view is None or view == fields[3])
            and str(runtime.get('dp_workers', '')) == fields[5]
            and (runtime.get('adapter_manifest') or {}).get('commit') == fields[4]]
        if selected and all(finite_support_serial(runtime,'RPE_FINITE_SUPPORT_MSE_V1') for runtime in selected):
            sample['dp_workers'] = max(runtime_cpu_footprint(runtime,evaluator='RPE_FINITE_SUPPORT_MSE_V1')
                                       for runtime in selected)


def seed_reduced_q3_cpu_classes(peaks, policy):
    """Use the same class's larger-worker RSS as conservative startup evidence."""
    if not policy:
        return
    for category, sample in list(peaks.items()):
        fields = category.split(':')
        if len(fields) != 8 or fields[:2] != ['q3', 'count_dp']:
            continue
        method, old_workers, bits = fields[2], fields[5], fields[7]
        target = policy.get('classes', {}).get(method+':'+bits)
        if (type(target) is not int or target < 2 or not old_workers.isdigit()
                or int(old_workers) != policy.get('from_dp_workers')
                or target-1 >= int(old_workers) or not sample.get('peak_rss_bytes')):
            continue
        fields[5] = str(target-1)
        entry = peaks.setdefault(':'.join(fields), {})
        entry['peak_rss_bytes'] = max(entry.get('peak_rss_bytes',0), sample['peak_rss_bytes'])
        entry['dp_workers'] = max(entry.get('dp_workers',0), target)
        entry['observed_cpu_cores'] = max(entry.get('observed_cpu_cores',0),
                                         min(target, sample.get('observed_cpu_cores',0)))


def comparable_q3_class_reservations(measured, waiting, *, compatible_sources=()):
    """Conservative provisional cost from the same exact runtime at no smaller shots."""
    reservations={}
    for kind in set(waiting):
        if not isinstance(kind,str) or measured.get(kind,{}).get('peak_rss_bytes'):
            continue
        fields=kind.split(':')
        if len(fields)!=8 or fields[:2]!=['q3','count_dp'] or not fields[-1].isdigit():
            continue
        samples=[]
        for previous,sample in measured.items():
            other=previous.split(':')
            same_runtime=(len(other)==8 and other[:-1]==fields[:-1])
            compatible=(len(other)==8 and other[:3]==fields[:3] and other[5:-1]==fields[5:-1]
                        and any(pair=={'from':other[3:5],'to':fields[3:5]} for pair in compatible_sources))
            if ((same_runtime or compatible) and other[-1].isdigit()
                    and int(other[-1])>=int(fields[-1]) and sample.get('peak_rss_bytes',0)>0):
                samples.append(sample)
        if samples:
            reservations[kind]={key:max(sample.get(key,0) for sample in samples)
                               for key in ('peak_rss_bytes','dp_workers','observed_cpu_cores')}
    return reservations


def cross_release_trial_reservations(measured, waiting):
    """Resource estimates only: one trial from the same count-DP workload shape.

    Source equality is still required for scientific reuse. An unknown
    backend or larger shot workload retains the ordinary isolation path.
    """
    result={}
    for kind in waiting:
        if not isinstance(kind,str):continue
        fields=kind.split(':')
        if len(fields)!=8 or fields[:2]!=['q3','count_dp'] or not fields[-1].isdigit():continue
        samples=[]
        for old,sample in measured.items():
            parts=old.split(':')
            if (len(parts)==8 and parts[:3]==fields[:3] and parts[5:-1]==fields[5:-1]
                    and parts[-1].isdigit() and int(parts[-1])>=int(fields[-1])
                    and sample.get('peak_rss_bytes',0)>0):samples.append(sample)
        if samples:
            result[kind]={key:max(sample.get(key,0) for sample in samples)
                          for key in ('peak_rss_bytes','dp_workers','observed_cpu_cores')}
    return result


def execution_average_cpu(sample):
    cpu = _positive(sample.get('cpu_seconds'))
    wall = _positive(sample.get('wall_seconds'))
    return _positive(cpu / wall) if cpu and wall else None


def preparation_average_cpu(receipt):
    """Use complete child CPU time, not a partial or failed observation."""
    if receipt.get('returncode') != 0 or receipt.get('signal') is not None:
        return None
    return execution_average_cpu(receipt)


def _class_cpu_charge(sample, cpu):
    if sample.get('measured_pf_signal_cpu') is True:
        # The exact source/task footprint has a completed CPU-time sample;
        # declared task width is an allowance, not simultaneous consumption.
        return min(cpu, max(1., 1.25 * sample['average_cpu_cores']))
    if sample.get('measured_preparation_cpu') is True:
        return max(sample.get('declared_cpu', 0), sample.get('dp_workers', 0),
                   min(cpu, max(1., 1.25 * sample['average_cpu_cores'])))
    if sample.get('measured_q3_cpu') is True:
        # CPU time / elapsed time is a fractional core demand. Sum the
        # estimates with headroom instead of rounding every job separately.
        demand = _positive(sample.get('average_cpu_cores')) or sample.get('observed_cpu_cores', 0)
        return min(cpu, max(1., 1.25 * demand))
    return max(sample.get('declared_cpu', 0),
               min(cpu, max(1, sample.get('dp_workers', 0), sample.get('observed_cpu_cores', 0))))


def _measured_count_dp_cpu(kind, sample, measured):
    fields = kind.split(':')
    # Finite-support classes carry the same DP worker field. Their serial
    # evaluator is otherwise recognized only by pinned adapter file hashes;
    # on 2026-12-09 (H2) every finite-support class was charged 2 CPUs
    # while its completed jobs used about 1.0-1.2, so CPU accounting showed
    # about 100 of 96 cores at 48% node CPU and ready Q3 waited.
    if (len(fields) != 8 or fields[0] != 'q3' or fields[1] not in ('count_dp', 'finite_support')
            or not fields[5].isdigit()):
        return False
    # Only the same exact class's completed observations may lower ordinary
    # DP+controller reservations. Do not lower explicit wider reservations,
    # preparation footprints, or provisional/cross-source samples.
    workers = int(fields[5])
    if fields[1] == 'finite_support' and max(sample.get('declared_cpu', 0), sample.get('dp_workers', 0)) < 2:
        return False  # a recognized serial runtime already reserves one CPU
    observed = _positive(measured.get('average_cpu_cores')) or measured.get('observed_cpu_cores', 0)
    return (workers > 0 and measured.get('peak_rss_bytes', 0) > 0
            and 0 < observed < float('inf')
            and max(sample.get('declared_cpu', 0), sample.get('dp_workers', 0)) <= workers + 1)


def _q3_bit_growth(local_peaks, kind, memory_basis):
    """Learn one-bit growth from nearby successful peaks of the exact runtime."""
    prefix, shot_bits = kind.rsplit(':', 1)
    bits = int(shot_bits)
    ratios = []
    for upper in range(max(2, bits - 3), bits + 2):
        small = local_peaks.get(f'{prefix}:{upper - 1}', {})
        large = local_peaks.get(f'{prefix}:{upper}', {})
        pair = (small, large)
        if any(sample.get('memory_basis', 'RSS_FALLBACK') != memory_basis
               or type(sample.get('terminal_samples')) is not int
               or sample['terminal_samples'] < 5
               or not _positive(sample.get('peak_rss_bytes')) for sample in pair):
            continue
        ratios.append((upper, large['peak_rss_bytes'] / small['peak_rss_bytes']))
    peak_ratio = max((ratio for _, ratio in ratios), default=0)
    if peak_ratio > 4:
        return peak_ratio
    if len(ratios) >= 3 and any(abs(upper - bits) <= 1 for upper, _ in ratios):
        return max(2., peak_ratio)
    return None


def _adjacent_q3_trial_memory(measured, kind, configured, *, local_peaks=None, default_one_bit_growth=4):
    """A single provisional estimate from compatible, nearby Q3 measurements.

    An explicitly configured reservation remains available as a fallback.
    With no configured value, only measured evidence can enable a mixed
    trial: the same method and fixed runtime, the same or one larger horizon,
    and at most one smaller shot-bit bin. Prefer the same DP worker width;
    a wider measured width can conservatively supply its full peak when no
    exact-width sample exists. Never extrapolate a larger width or horizon.
    """
    baseline = configured if type(configured) is int and configured > 0 else 0
    fields = kind.split(':')
    if (len(fields) != 8 or fields[:2] != ['q3', 'count_dp']
            or not all(x.isdigit() for x in fields[5:])):
        return baseline
    workers, rounds, bits = map(int, fields[5:])
    if workers < 1 or rounds < 2 or bits < 1:
        return baseline
    estimates, wider, physical, physical_wider = [], [], [], []
    growth_by_basis = {}
    for previous, sample in measured.items():
        old = previous.split(':')
        peak = sample.get('peak_rss_bytes', 0)
        if (len(old) != 8 or old[:5] != fields[:5]
                or not all(x.isdigit() for x in old[5:]) or not peak > 0):
            continue
        old_workers, old_rounds, old_bits = map(int, old[5:])
        if old_workers < workers or not rounds <= old_rounds <= rounds + 2 or old_bits < bits - 1:
            continue
        growth = None
        fallback_growth = 4
        basis = sample.get('memory_basis', 'RSS_FALLBACK')
        local_anchor = (local_peaks or {}).get(previous, {})
        if (old_bits == bits - 1 and old_workers == workers and old_rounds == rounds
                and local_anchor.get('memory_basis', 'RSS_FALLBACK') == basis
                and type(local_anchor.get('terminal_samples')) is int and local_anchor['terminal_samples'] >= 5):
            if basis not in growth_by_basis:
                growth_by_basis[basis] = _q3_bit_growth(local_peaks, kind, basis)
            growth = growth_by_basis[basis]
            if basis == 'PSS':
                fallback_growth = default_one_bit_growth
        # Keep the existing 1.5x margin on either empirical or default growth.
        multiplier = (growth or fallback_growth) if old_bits < bits else 1
        estimate = (math.ceil(peak * 1.5 * multiplier), growth is not None)
        if basis == 'PSS':
            (physical if old_workers==workers else physical_wider).append(estimate)
        else:
            (estimates if old_workers==workers else wider).append(estimate)
    estimate, calibrated = max(physical or estimates or physical_wider or wider, default=(0, False))
    if not estimate:
        # Before the configured startup reservation, bound the class by any
        # sample of the same method/runtime with no smaller DP width and
        # horizon (never extrapolated). Missing shot bits use the same
        # fourfold growth per bit as above. Each bound is an upper bound
        # under that monotone model, so use the tightest one.
        bounds = []
        for previous, sample in measured.items():
            old = previous.split(':')
            peak = sample.get('peak_rss_bytes', 0)
            if (len(old) != 8 or old[:5] != fields[:5]
                    or not all(x.isdigit() for x in old[5:]) or not peak > 0):
                continue
            old_workers, old_rounds, old_bits = map(int, old[5:])
            if old_workers >= workers and old_rounds >= rounds:
                bounds.append(math.ceil(peak * 1.5 * 4**max(0, bits - old_bits)))
        estimate = min(bounds, default=0)
    if baseline and estimate and not calibrated:
        return min(baseline, estimate)  # retain existing configured policy
    return estimate or baseline


def class_memory_reservation(sample):
    """Memory charged per attempt: 1.5 x the class peak (PSS when complete).

    After three successful local samples, the same evidence is less uncertain:
    charge min(1.5 x peak, 1.2 x the larger of that peak and the summed-RSS
    peak). Summed RSS over-counts shared pages, so the result is never below
    1.2 x either measured peak. Provisional estimates keep their reservation.
    """
    if sample.get('trial_reservation_bytes'):
        return sample['trial_reservation_bytes']
    peak = sample['peak_rss_bytes']
    reservation = math.ceil(1.5*peak)
    samples, raw = sample.get('terminal_samples', 0), sample.get('raw_peak_rss_bytes', peak)
    if type(samples) is int and samples >= 3:
        reservation = min(reservation, math.ceil(1.2*max(peak, raw if type(raw) is int else peak)))
    return reservation


def _measured_class_slots(waiting, offered, peaks, jobs, resources, cpu, memory, explicit, *, mixed=False, hold=(), single_trials=(), reserve_trial_headroom=(), q3_headroom=None, prefer_hchain_mix=False):
    """Pack measured demand in priority order, charging each class separately."""
    def footprint(kind):
        sample = peaks[kind]
        # CPU time / wall time is a fractional load, not a thread count.
        # Rounding each 1.005-core job to two cores wastes almost half of a
        # node. Sum the actual estimate while keeping the configured CPU
        # footprint as its lower bound.
        cpu_need = _class_cpu_charge(sample, cpu)
        return cpu_need, class_memory_reservation(sample)

    free_cpu, free_memory = cpu, memory
    unmaterialized = 0
    occupied = [job for job in jobs if job['state'] in OCCUPIED]
    for job in occupied:
        kind = job.get('resource_class')
        if not peaks.get(kind, {}).get('peak_rss_bytes'):
            return 0, [], len(occupied), len(occupied), {}
        cpu_need, rss = footprint(kind)
        free_cpu -= cpu_need
        free_memory -= rss
        # Available memory already includes the currently sampled RSS, but
        # not the portion reserved for later growth or an unstarted attempt.
        current = job.get('current_rss_bytes', 0)
        unmaterialized += max(0, rss - max(0, current or 0))
    for key in ('remaining_group_memory_bytes', 'machine_mem_available_bytes'):
        if resources.get(key) is not None:
            free_memory = min(free_memory, max(0, resources[key]-unmaterialized))
    counts = Counter(waiting)
    # Independent upper bounds for the offered mix before packing. Each
    # bound assumes all free resource goes to its least expensive class.
    footprints = [footprint(kind) for kind in counts if kind in offered]
    cpu_bound = len(occupied) + max((int(max(0,free_cpu)//need) for need,_ in footprints),default=0)
    memory_bound = len(occupied) + max((int(max(0,free_memory)//rss) for _,rss in footprints),default=0)
    quotas = {}
    total = 0
    # A direct-local H-chain worker can be busy with preparations even
    # though a Q3 is already host-compatible. Admit one such Q3 before
    # refilling preparation, using the same measured or trial footprint.
    # Do not drain for an impossible footprint or preempt existing jobs.
    if (mixed and q3_headroom in counts and q3_headroom in offered and q3_headroom not in hold
            and not any((job.get('resource_class') or '').startswith('q3:') for job in occupied)):
        need, rss = footprint(q3_headroom)
        if need <= cpu and rss <= memory:
            if (free_cpu < need or free_memory < rss
                    or explicit is not None and len(occupied) >= explicit):
                return 0, [], cpu_bound, memory_bound, {}
            quotas[q3_headroom] = total = 1
            free_cpu -= need
            free_memory -= rss
            counts[q3_headroom] -= 1
    order = list(counts)
    if mixed and prefer_hchain_mix:
        compile_classes = [k for k in order if k.startswith('preparation:compile:HCHAIN_SCOPED:')
                           and k in offered and k not in hold and counts[k]]
        q3_classes = [k for k in order if k.startswith('q3:') and k in offered
                      and k not in hold and counts[k]]
        if compile_classes and q3_classes:
            def bytes_per_cpu(k):
                cpus, rss = footprint(k)
                return rss/cpus
            # Filling the first compile class can exhaust RAM while using
            # very few cores. Keep a preparation lane and any first cold
            # trial, then prefer ready Q3 work that uses less reserved RAM
            # per CPU than compile. Every job keeps its full reservation.
            cheap = [k for k in q3_classes if bytes_per_cpu(k) < min(map(bytes_per_cpu,compile_classes))]
            if cheap:
                head = waiting[0]
                cold_due = (head in reserve_trial_headroom and head in offered
                            and head not in hold and counts[head] and not quotas.get(head)
                            and not any(j.get('resource_class')==head for j in occupied))
                lead = head if cold_due else (compile_classes[0] if not any(
                    (j.get('resource_class') or '').startswith('preparation:compile:HCHAIN_SCOPED:')
                    for j in occupied) and not any(k in quotas for k in compile_classes) else None)
                if lead is not None:
                    need, rss = footprint(lead)
                    if (free_cpu >= need and free_memory >= rss
                            and (explicit is None or len(occupied)+total < explicit)):
                        quotas[lead] = quotas.get(lead, 0)+1
                        total += 1
                        counts[lead] -= 1
                        free_cpu -= need
                        free_memory -= rss
                    elif cold_due:
                        # Preserve the existing first-trial drain rule.
                        return total, list(quotas), cpu_bound, memory_bound, quotas
                order = cheap + [k for k in order if k not in cheap]
    for kind in order:
        if kind not in offered:
            continue
        cpu_need, rss = footprint(kind)
        cpu_slots = max(0, int(free_cpu // cpu_need))
        memory_slots = max(0, int(free_memory // rss))
        fits = min(cpu_slots, memory_slots, counts[kind])
        if kind in hold:
            fits = 0
        elif kind in single_trials:
            fits=min(fits, 0 if quotas.get(kind) or any(job.get('resource_class')==kind for job in occupied) else 1)
        if explicit is not None:
            fits = min(fits, explicit-len(occupied)-total)
        if (fits <= 0 and not quotas.get(kind) and kind in reserve_trial_headroom and kind == waiting[0]
                and not any(job.get('resource_class') == kind for job in occupied)):
            # Do not refill the last free resources indefinitely ahead of the
            # next cold trial. Wait only until that one reservation fits.
            break
        if fits > 0:
            quotas[kind] = quotas.get(kind, 0) + fits
            total += fits
            if not mixed:
                return fits, [kind], len(occupied)+cpu_slots, len(occupied)+memory_slots, quotas
            free_cpu -= fits*cpu_need
            free_memory -= fits*rss
    return total, list(quotas), cpu_bound, memory_bound, quotas


def _cold_hchain_preparation_trial(measured, known, waiting, occupied, resources, minimum_memory, *, compile_shape_trials=False):
    """Reserve compatible provisional preparation classes alongside measured work.

    Detailed compile classes may have independent empirical bounds; broad
    or unrelated preparation estimates retain the single-trial rule. The
    joint packer charges the complete bounds, not the running low-water
    RSS. Without comparable evidence retain isolated measurement.
    """
    def key(kind):
        items = kind.split(':') if isinstance(kind, str) else []
        if (len(items) >= 7 and items[0] == 'preparation' and
                items[2] == 'HCHAIN_SCOPED' and items[4].isdigit() and int(items[4]) > 0):
            return items[3], int(items[4])
        return None

    def detailed_compile(kind):
        layout = _detailed_hchain_price_class(kind)
        return layout is not None and layout[0][1] == 'compile'

    cold = sorted(k for k in occupied if k and k.startswith('preparation:')
                  and not known.get(k, {}).get('peak_rss_bytes'))
    if (cold and any(key(k) is None for k in cold)
            or len(cold)>1 and (not compile_shape_trials or not all(map(detailed_compile,cold)))):
        return {}
    # Preserve every existing bounded compile reservation. A different
    # compatible compile shape can also be offered if the joint packer can
    # afford its complete reservation. Broad/other-stage trials stay single.
    primary = cold[0] if cold else next((k for k in waiting if key(k) is not None
                   and not known.get(k, {}).get('peak_rss_bytes')), None)
    if primary is None:
        return {}
    candidates = [primary]
    if compile_shape_trials and detailed_compile(primary):
        candidates = list(dict.fromkeys(k for k in [*cold,*waiting]
            if detailed_compile(k) and not known.get(k,{}).get('peak_rss_bytes')))
    memory = resources.get('allowed_memory_bytes')
    cpu = resources.get('allowed_cpu_count')
    result = {}
    if not memory or not cpu:
        return result
    for candidate in candidates:
        compatible = key(candidate)
        layout = _detailed_hchain_price_class(candidate)
        if layout is not None:
            adjacent = _adjacent_hchain_price_peak(measured, layout)
            if compile_shape_trials and layout[0][1] == 'compile':
                # Compare independent evidence for this exact shape before
                # borrowing a different shape. Serial data retain the full
                # two-axis charge; never use a one-axis peak as two-axis RSS.
                serial = _parallel_axis_compile_peak(measured,layout)
                if adjacent is not None:
                    # Do not let a low serial peak undercut already observed
                    # parallel memory. Retain >=2x its compatible actual
                    # peak (adjacent is the existing 4x estimate).
                    bounds = [adjacent, max(serial,math.ceil(adjacent/2)) if serial is not None else None]
                else:
                    nearby = _nearby_compile_shape_peak(measured,layout)
                    if serial is not None and nearby is not None:
                        serial = max(serial,math.ceil(nearby/2))
                    bounds = [nearby, serial,_parallel_axis_compile_shape_peak(measured,layout)]
                adjacent = min((v for v in bounds if v is not None),default=None)
            if adjacent is None:
                continue
            peak = max(minimum_memory or 0, adjacent)
        else:
            samples = [s for k, s in measured.items() if key(k) == compatible and s.get('peak_rss_bytes', 0) > 0]
            if not samples:
                continue
            peak = max(minimum_memory or 0, *(s['peak_rss_bytes'] for s in samples))
        if math.ceil(peak * 1.5) > memory or compatible[1] > cpu:
            continue
        result[candidate] = dict(peak_rss_bytes=peak, dp_workers=compatible[1], declared_cpu=compatible[1],
                                 **({} if layout is not None else {'unbounded_estimate': True}))
    return result


def _detailed_hchain_price_class(kind):
    fields = kind.split(':') if isinstance(kind, str) else []
    if (len(fields) >= 14 and fields[0] == 'preparation' and fields[2] == 'HCHAIN_SCOPED'
            and fields[7] == 'HCHAIN_PRICE_LOAD_V1' and all(f.isdigit() for f in fields[10:14])):
        return tuple(fields[:10] + fields[14:]), tuple(map(int, fields[10:14]))
    return None


def _adjacent_hchain_price_peak(measured, target):
    """Provisional peak for one nearby class, never a cross-layout or broad peak."""
    layout, units = target
    estimates = []
    for kind, sample in measured.items():
        old = _detailed_hchain_price_class(kind)
        if old is None or old[0] != layout or not sample.get('peak_rss_bytes', 0):
            continue
        previous = old[1]
        # Axis/path parallelism is held fixed. No extrapolation across more
        # than one workload bin or from an unrelated source/shape.
        if (previous[2] != units[2] or not all(a <= b + 1 for a, b in zip(units, previous))
                or not any(a > b for a, b in zip(units, previous))):
            continue
        estimates.append(4 * sample['peak_rss_bytes'])
    return max(estimates, default=None)


def _nearby_compile_shape_peak(measured, target):
    """One PBS compile trial for a new shape within the same fixed runtime.

    Match source, stage, CPU, parallel-axis policy and event layout. Use
    only nearby workload bins and completed compatible peaks. A no-smaller
    bin supports a 4x shape margin with a 2x floor over all comparable peaks;
    smaller-only evidence retains the 4x growth margin. Do not borrow this estimate for audits
    (especially the long-path H2 audit), or for a distant workload.
    """
    layout, units = target
    if layout[1] != 'compile':
        return None
    compatible = lambda value: value[:8] + value[9:]
    peaks, no_smaller = [], []
    for kind, sample in measured.items():
        old = _detailed_hchain_price_class(kind)
        if (old is None or compatible(old[0]) != compatible(layout)
                or not sample.get('peak_rss_bytes', 0)):
            continue
        previous = old[1]
        if previous[2] != units[2] or not all(a <= b + 1 for a,b in zip(units, previous)):
            continue
        peak = sample['peak_rss_bytes']
        peaks.append(peak)
        if all(a <= b for a,b in zip(units,previous)):
            no_smaller.append(peak)
    if not peaks:
        return None
    if no_smaller:
        # Same or larger workload bins avoid an extra, redundant fourfold
        # scaling of an unrelated smaller shape. Still retain four times
        # the comparable no-smaller peak and twice EVERY compatible peak
        # as a floor, before the normal 1.5x reservation margin.
        # Exact-shape upward-bin estimates use _adjacent_hchain_price_peak
        # first, and no-smaller evidence is required for this refinement.
        return max(4*max(no_smaller),2*max(peaks))
    return 4*max(peaks)


def _parallel_axis_compile_peak(measured, target):
    """Allow one two-axis compile trial from a same-shape serial peak.

    The fixed provider forks the two independent axes. Charge both serial
    peaks, with the existing outer 1.5 admission margin. Nearby larger
    workloads need the ordinary additional fourfold growth allowance.
    This is only a provisional estimate, never a measured parallel class.
    """
    layout, units=target
    if layout[1]!='compile' or layout[4]!='2':
        return None
    serial=(*layout[:4],'1',*layout[5:])
    estimates=[]
    for kind,sample in measured.items():
        old=_detailed_hchain_price_class(kind)
        if old is None or old[0]!=serial or not sample.get('peak_rss_bytes',0)>0:
            continue
        previous=old[1]
        if previous[2]!=units[2] or not all(a<=b+1 for a,b in zip(units,previous)):
            continue
        multiplier=2 if all(a<=b for a,b in zip(units,previous)) else 8
        # A different fork width can change proportional sharing and COW.
        # Use the recorded RSS for this cross-CPU estimate, not a prior PSS.
        peak=sample.get('raw_peak_rss_bytes',sample['peak_rss_bytes'])
        if sample.get('memory_basis')=='PSS' and not sample.get('raw_peak_rss_bytes'):
            continue
        estimates.append(multiplier*peak)
    return max(estimates,default=None)



def _parallel_axis_compile_shape_peak(measured, target):
    """Bound a new two-axis shape using no-smaller serial compile evidence.

    Same fixed source, stage and other workload properties are mandatory.
    Charge two serial axes and the existing fourfold cross-shape margin
    (then the normal 1.5 reservation). No borrowing from smaller bins.
    These remain empirical provisional bounds, not local peak measurements.
    """
    layout,units=target
    if layout[1]!='compile' or layout[4]!='2':
        return None
    serial=(*layout[:4],'1',*layout[5:])
    compatible=lambda value:value[:8]+value[9:]
    estimates=[];parallel_peaks=[]
    for kind,sample in measured.items():
        old=_detailed_hchain_price_class(kind)
        if old is None or not sample.get('peak_rss_bytes',0)>0:
            continue
        previous=old[1]
        if previous[2]!=units[2]:
            continue
        if (compatible(old[0])==compatible(layout)
                and all(a<=b+1 for a,b in zip(units,previous))):
            parallel_peaks.append(sample['peak_rss_bytes'])
        if compatible(old[0])!=compatible(serial) or not all(a<=b for a,b in zip(units,previous)):
            continue
        if sample.get('memory_basis')=='PSS' and not sample.get('raw_peak_rss_bytes'):
            continue
        estimates.append(8*sample.get('raw_peak_rss_bytes',sample['peak_rss_bytes']))
    if not estimates:
        return None
    # A larger observed parallel shape must not disappear merely because
    # there was a cheap serial surrogate. Retain the same cross-shape floor.
    return max(max(estimates),2*max(parallel_peaks,default=0))


def _coarse_hchain_reservations(measured, waiting):
    """Reuse completed no-smaller samples only within the exact price layout.

    The previous broad provider/stage peak does not bound an unseen long
    price path. An adjacent smaller class is a distinct provisional trial;
    a larger unknown scale retains isolation.
    """
    result = {}
    samples = [(key, sample) for kind, sample in measured.items()
               if (key := _detailed_hchain_price_class(kind)) and sample.get('peak_rss_bytes', 0) > 0]
    for kind in waiting:
        if measured.get(kind, {}).get('peak_rss_bytes') or not (target := _detailed_hchain_price_class(kind)):
            continue
        compatible = [sample for (layout, units), sample in samples
                      if layout == target[0] and all(a >= b for a, b in zip(units, target[1]))]
        if compatible:
            result[kind] = {key: max(sample.get(key, 0) for sample in compatible)
                            for key in ('peak_rss_bytes', 'dp_workers', 'observed_cpu_cores')}
    return result


def _cold_q3_trial(measured, known, waiting, jobs, resources, memory, runtime_cpus, fallback,
                   active_trials, *, adjacent_memory=False, local_peaks=None, default_one_bit_growth=4):
    """Reserve cold classes independently, using bounded empirical estimates.

    A configured-only startup reservation still permits just one speculative
    class. Nearby compatible samples permit additional distinct classes; the
    normal joint CPU/RAM packer may admit several attempts of each, until one
    exceeds its estimate.
    """
    if (not adjacent_memory and (type(memory) is not int or memory <= 0)
            or resources.get('allocation_bounds_complete') is False
            or not resources.get('allowed_memory_bytes') or not resources.get('allowed_cpu_count')):
        return {}
    occupied = [job for job in jobs if job['state'] in OCCUPIED]
    unknown = [job for job in occupied if (job.get('resource_class') or '').startswith('q3:')
               and not known.get(job.get('resource_class'), {}).get('peak_rss_bytes')]
    if len({job['resource_class'] for job in unknown}) > 1 and not adjacent_memory:
        return {}
    measured_work = any(measured.get(k, {}).get('peak_rss_bytes') for k in
                        set(waiting) | {job.get('resource_class') for job in occupied})
    running = {job['resource_class']:job for job in unknown}
    candidates = dict.fromkeys([*running, *waiting])
    result = {}
    configured_only = False
    for kind in candidates:
        if (not kind.startswith('q3:') or kind in fallback
                or known.get(kind, {}).get('peak_rss_bytes')):
            continue
        job = running.get(kind)
        previous = active_trials.get(kind)
        if job is not None and kind not in active_trials and kind not in runtime_cpus:
            continue
        cpus = job.get('dp_workers') if job is not None else runtime_cpus.get(kind)
        if type(cpus) is not int or cpus <= 0:
            continue
        empirical = (_adjacent_q3_trial_memory(measured, kind, 0, local_peaks=local_peaks,
                                               default_one_bit_growth=default_one_bit_growth)
                     if adjacent_memory else 0)
        if not measured_work and not empirical and not (job is not None and previous):
            continue
        if job is None and result and (not adjacent_memory or not empirical or configured_only):
            continue
        estimate = (_adjacent_q3_trial_memory(measured, kind, memory, local_peaks=local_peaks,
                                              default_one_bit_growth=default_one_bit_growth)
                    if adjacent_memory else memory)
        if job is not None and previous:
            estimate = max(estimate, previous.get('reservation_bytes', 0))
        if (type(estimate) is not int or estimate <= 0
                or estimate > resources['allowed_memory_bytes'] or cpus > resources['allowed_cpu_count']):
            continue
        result[kind] = dict(peak_rss_bytes=estimate, trial_reservation_bytes=estimate,
                            dp_workers=cpus, declared_cpu=cpus)
        if not empirical:
            # The configured startup value has no measured basis: one attempt.
            result[kind]['unbounded_estimate'] = True
        configured_only = configured_only or not empirical
    return result


def resource_runtime(profile):
    """Compare execution profiles independently of spool and transport paths."""
    from .rpe_preparation_worker import preparation_profile_core
    core = preparation_profile_core(profile)
    for key in ('host_id', 'storage_limit', 'prefix_cache_directory', 'host_prefix_cache_directories',
                'parallel_hchain_readiness', 'persist_resource_offer'):
        core.pop(key, None)
    for manifest, root in (('preparation_adapter_manifest', 'preparation_adapter_root'),
                           ('adapter_manifest', 'adapter_root')):
        if isinstance(core.get(manifest), dict) and core[manifest].get('files'):
            core[manifest] = core[manifest]['files']
            core.pop(root, None)
    return core


def peer_resource_samples(previous, current, peaks):
    """Only compatible terminal classes; foreign CPU rates never transfer."""
    def stages(profile):
        return {(r['stage'], r.get('source_commit')):resource_runtime(r['profile'])
                for r in profile.get('preparation_profiles', ()) if r.get('provider')=='HCHAIN_SCOPED'}
    old, new = stages(previous), stages(current)
    q3_same = (resource_runtime(previous)==resource_runtime(current)
               and previous.get('route_profiles')==current.get('route_profiles'))
    result = {}
    for kind, sample in peaks.items():
        fields = kind.split(':')
        if _detailed_hchain_price_class(kind) and fields[1]=='compile':
            key = (fields[1],fields[3])
            if key not in new or old.get(key)!=new[key]:
                continue
        elif not (len(fields)==8 and fields[:2]==['q3','count_dp'] and q3_same):
            continue
        peak, cpu = sample.get('peak_rss_bytes'), sample.get('dp_workers')
        if type(peak) is int and peak>0 and type(cpu) is int and cpu>0:
            result[kind]=dict(peak_rss_bytes=peak,dp_workers=cpu)
    return result


def _unsampled_terminal_attempts(jobs):
    """Attempt IDs for exits that could not establish a local memory peak."""
    result = defaultdict(set)
    for job in jobs:
        if (job.get('state') in ('EXITED','COMPLETED_PENDING_TRANSFER','TRANSFERRED')
                and not (job.get('terminal_success') is True and job.get('peak_rss_bytes',0)>0)
                and job.get('resource_class')
                and isinstance(job.get('attempt_id'),str)):
            result[job['resource_class']].add(job['attempt_id'])
    return result


INHERITED_PEAK_MARGIN = 1.25
_INHERITED_FIELDS = ('peak_rss_bytes', 'dp_workers', 'observed_cpu_cores', 'average_cpu_cores',
                     'peak_pss_bytes', 'peak_pss_charge_bytes', 'pss_samples', 'max_wall_seconds')


def resource_node_type(snapshot):
    """Hardware type of resource telemetry, never a host or scientific identity."""
    snapshot = snapshot or {}
    node = dict(cpu_count=snapshot.get('machine_cpu_count'),
                affinity_cpu_count=snapshot.get('machine_affinity_cpu_count'),
                mem_total_bytes=snapshot.get('machine_mem_total_bytes'),
                cpu_model=snapshot.get('machine_cpu_model'))
    if (all(type(node[k]) is int and node[k] > 0 for k in ('cpu_count', 'affinity_cpu_count', 'mem_total_bytes'))
            and isinstance(node['cpu_model'], str) and node['cpu_model']):
        return node
    return None


def same_resource_node_type(a, b):
    """Same CPU model, CPU/affinity counts and MemTotal (firmware/kernel
    reservations may differ by at most 2%). Unknown types never match."""
    def valid(node):
        return isinstance(node, dict) and resource_node_type(dict(
            machine_cpu_count=node.get('cpu_count'), machine_affinity_cpu_count=node.get('affinity_cpu_count'),
            machine_mem_total_bytes=node.get('mem_total_bytes'), machine_cpu_model=node.get('cpu_model'))) is not None
    if not valid(a) or not valid(b):
        return False
    m, n = a['mem_total_bytes'], b['mem_total_bytes']
    return (all(a[k] == b[k] for k in ('cpu_count', 'affinity_cpu_count', 'cpu_model'))
            and abs(m-n) <= .02*max(m, n))


@lru_cache(maxsize=1)
def _current_node_type():
    return resource_node_type(resource_snapshot({}, environ={}))


def current_node_type():
    node = _current_node_type()
    return dict(node) if node else None


def merge_resource_peaks(*sources):
    """Class maxima of successful terminal samples (no counts, owners or trials)."""
    result = {}
    for source in sources:
        for kind, sample in (source or {}).items():
            if (not isinstance(kind, str) or not isinstance(sample, dict)
                    or type(sample.get('peak_rss_bytes')) is not int or sample['peak_rss_bytes'] <= 0):
                continue
            entry = result.setdefault(kind, {})
            for key in _INHERITED_FIELDS:
                value = sample.get(key)
                if type(value) in (int, float) and math.isfinite(value) and value > 0:
                    entry[key] = max(entry.get(key, 0), value)
    return result


def relocated_slot_state(state, host, node_type, *, independent=False):
    """Slot state for this physical host.

    Another (or, in independent PBS, an unknown) host's measurements never
    become local measured peaks, and its admission/trial state is dropped.
    Measurements from the same node type remain provisional upper bounds
    (``inherited_resource_peaks``) until this host completes the class.
    A different or unknown node type starts with ordinary measurement.
    """
    saved = slot_resource_host(state)
    if host is None or saved == host or (saved is None and not independent):
        return state
    if (state.get('task_resource_peak_scope') != 'SUCCESSFUL_TERMINAL_ONLY'
            or not same_resource_node_type(state.get('resource_node_type'), node_type)):
        return {}
    inherited = merge_resource_peaks(state.get('inherited_resource_peaks'), state.get('task_resource_peaks'))
    return dict(inherited_resource_peaks=inherited) if inherited else {}


def provisional_peak_view(sample, margin=INHERITED_PEAK_MARGIN):
    """Arithmetic copy of another host's sample with an upper-bound margin."""
    view = dict(sample)
    for key in ('peak_rss_bytes', 'raw_peak_rss_bytes', 'peak_pss_bytes', 'peak_pss_charge_bytes'):
        if type(view.get(key)) is int and view[key] > 0:
            view[key] = math.ceil(margin*view[key])
    for key in ('terminal_samples', 'seen_exits'):
        view.pop(key, None)
    return view


def _update_inherited_peaks(state, peaks, jobs, peer_peaks):
    """Confirm, extend or withdraw provisional same-node-type peaks.

    A local successful completion confirms the class without the margin,
    keeping the larger of the two observations. A local exit without a
    successful sample (not already present when the class was inherited)
    withdraws it, so the class returns to ordinary local measurement.
    """
    inherited = deepcopy(state.pop('inherited_resource_peaks', None) or {})
    fallback = set(state.pop('inherited_resource_fallback', ()))
    # One-time migration of the former single-trial peer reservations.
    for kind, trial in (state.pop('peer_resource_trials', None) or {}).items():
        if isinstance(trial, dict) and type(trial.get('peak_rss_bytes')) is int and kind not in inherited:
            inherited[kind] = dict(peak_rss_bytes=trial['peak_rss_bytes'], dp_workers=trial.get('dp_workers', 0),
                                   seen_exits=list(trial.get('seen_attempts', ())))
    fallback.update(state.pop('peer_resource_fallback', ()))
    unsampled = _unsampled_terminal_attempts(jobs)
    for kind, sample in merge_resource_peaks(peer_peaks).items():
        if kind in fallback or peaks.get(kind, {}).get('peak_rss_bytes'):
            continue
        old = inherited.get(kind)
        inherited[kind] = dict(merge_resource_peaks({kind: old or {}}, {kind: sample})[kind],
            seen_exits=(old or {}).get('seen_exits', sorted(unsampled.get(kind, ()))))
    for kind in list(inherited):
        entry = inherited[kind]
        if not isinstance(entry, dict) or not entry.get('peak_rss_bytes'):
            inherited.pop(kind)
        elif peaks.get(kind, {}).get('peak_rss_bytes'):
            peaks[kind].update(merge_resource_peaks({kind: peaks[kind]}, {kind: inherited.pop(kind)})[kind])
        elif unsampled.get(kind, set()) - set(entry.setdefault('seen_exits', sorted(unsampled.get(kind, ())))):
            inherited.pop(kind)
            fallback.add(kind)
    fallback = {kind for kind in fallback if not peaks.get(kind, {}).get('peak_rss_bytes')}
    if inherited:
        state['inherited_resource_peaks'] = inherited
    if fallback:
        state['inherited_resource_fallback'] = sorted(fallback)
    return inherited


def physical_resource_host(clock=None):
    """Physical hostname, excluding the per-boot timing identity."""
    clock=stamp() if clock is None else clock
    value=clock.get('clock_id') if isinstance(clock,dict) else None
    return value.split(':',1)[0] if isinstance(value,str) and ':' in value and value.split(':',1)[0] else None


def slot_resource_host(state):
    return state.get('resource_host') or physical_resource_host(state.get('decision_clock') or {})


def terminal_execution_host(path, job_id, attempt_id):
    """Identify the physical host of an exact successful execute receipt."""
    path=Path(path)
    try:
        if not path.is_file() or path.resolve()!=path:
            return None
        with path.open() as stream:
            rows=[json.loads(line) for line in stream]
        assigned=[r for r in rows if r.get('event')=='WORKER_ASSIGNMENT_DURABLE']
        starts=[r for r in rows if r.get('event')=='ADAPTER_PROCESS_START' and r.get('mode')=='execute']
        ends=[r for r in rows if r.get('event')=='ADAPTER_PROCESS_END' and r.get('mode')=='execute']
        if (len(assigned)!=1 or assigned[0].get('job_id')!=job_id or assigned[0].get('attempt_id')!=attempt_id
                or len(starts)!=1 or len(ends)!=1 or ends[0].get('returncode')!=0
                or starts[0].get('clock_id')!=ends[0].get('clock_id')):
            return None
        return physical_resource_host(starts[0])
    except (OSError,ValueError,TypeError,AttributeError):
        return None


def _light_task_duration(kind, measured, forecasts, policy):
    # Use the slower of exact successful class measurements and the current
    # workload forecast; double the estimate for the short backfill window.
    times=[_positive(measured.get(kind,{}).get('max_wall_seconds')),
           _positive(forecasts.get(kind))]
    available=[x for x in times if x is not None]
    if not available:return None
    duration=max(5.,2*max(available))
    window=_positive(policy.get('dynamic_backfill_max_seconds',60))
    return duration if window and duration<=window else None


def _backfill_growth(lead, clock, total, *, compile_trial, explicit_memory):
    if lead['state'] != 'RUNNING' or lead.get('memory_basis') != 'PSS':
        return None
    start = clock['monotonic'] - 40
    if compile_trial:
        # Dry-check/input staging PSS says little about the compiler body.
        body = lead.get('compile_start_clock') or {}
        body_start = body.get('monotonic')
        if (body.get('clock_id') != clock['clock_id'] or type(body_start) not in (int, float)
                or not math.isfinite(body_start) or body_start > clock['monotonic']):
            return None
        start = max(start, body_start)
    history=lead.get('pss_history') or ()
    recent=[x for x in history if x.get('clock_id')==clock['clock_id']
            and start<=x.get('monotonic',-1)<=clock['monotonic']
            and type(x.get('bytes')) is int and x['bytes']>0]
    if len(recent)<3 or recent[-1]['monotonic']-recent[0]['monotonic']<8:
        return None
    if clock['monotonic']-recent[-1]['monotonic']>PSS_SAMPLE_MAX_AGE:return None
    rates=[];jumps=[]
    for a,b in zip(recent,recent[1:]):
        dt=b['monotonic']-a['monotonic']
        if dt<=0 or dt>PSS_SAMPLE_MAX_AGE:return None
        delta=max(0,b['bytes']-a['bytes']);rates.append(delta/dt);jumps.append(delta)
    growth_floor=max(2*1024**3,.20*total,2*max(jumps,default=0))
    current_charge = lead.get('current_pss_charge_bytes') or lead['current_rss_bytes']
    if compile_trial:
        # A later compiler phase can rebuild data released by an earlier
        # phase, even if the recent PSS is flat or falling.
        regrowth = max(0, lead['peak_rss_bytes'] - current_charge)
        growth_floor = max(.30*total, growth_floor + regrowth)
    lead_reservation = max(lead.get('declared_memory_bytes', 0), explicit_memory)
    growth_floor = max(growth_floor, lead_reservation - current_charge)
    return growth_floor, max(rates,default=0.), max(0,current_charge-lead['current_rss_bytes'])


def _growth_bounded_light_backfill(isolated, waiting, measured, effective, jobs, resources, policy, feedback, clock,
                                  *, compile_leads=()):
    """Charge each running trial's growth and each short job's full footprint."""
    compile_trial = bool(compile_leads) or isolated.startswith('preparation:compile:')
    if not compile_trial and not isolated.startswith('q3:'):
        return None
    enabled = 'dynamic_cold_compile_backfill' if compile_trial else 'dynamic_cold_q3_backfill'
    if (not policy.get('pss_memory_accounting') or policy.get(enabled) is not True
            or resources.get('allocation_bounds_complete') is False
            or not feedback.get('mixed_task_class_quotas')):
        return None
    total=_positive(resources.get('allowed_memory_bytes'));cpu=_positive(resources.get('allowed_cpu_count'))
    available=[resources[k] for k in ('remaining_group_memory_bytes','machine_mem_available_bytes')
               if type(resources.get(k)) is int and resources[k]>=0]
    if not total or not cpu or not available:return None
    occupied=[j for j in jobs if j['state'] in OCCUPIED]
    lead_classes=set(compile_leads or (isolated,))
    leads=[j for j in occupied if j.get('resource_class') in lead_classes]
    if len(leads)!=len(lead_classes):
        return None
    forecasts=feedback.get('ready_task_class_seconds_upper') or {}
    declarations=feedback.get('declared_task_class_resources') or {}
    safety=max(1024**3,.10*total)
    free=min(min(available),total-sum(max(0,j.get('current_rss_bytes',0) or 0) for j in occupied))-safety
    free_cpu=cpu
    growth_models=[]
    for job in leads:
        kind=job['resource_class']
        observed=_backfill_growth(job,clock,total,compile_trial=compile_trial,
            explicit_memory=declarations.get(kind,{}).get('explicit_memory_bytes',0))
        if observed is None:
            return None
        floor,rate,unmaterialized=observed
        growth_models.append((floor,rate))
        free-=unmaterialized
        free_cpu-=_class_cpu_charge(job,cpu)

    def growth_in(seconds):
        return sum(max(floor,2*rate*seconds) for floor,rate in growth_models)

    active_window=0.
    for job in occupied:
        kind=job.get('resource_class');sample=measured.get(kind,{})
        if kind in lead_classes:continue
        if not sample.get('peak_rss_bytes'):return None
        if not compile_leads:
            duration=_light_task_duration(kind,measured,forecasts,policy)
            if duration is None:return None
            active_window=max(active_window,duration)
        footprint=effective.get(kind,sample)
        reserved=max(math.ceil(1.5*footprint['peak_rss_bytes']),footprint.get('trial_reservation_bytes',0),job.get('declared_memory_bytes',0))
        free-=max(0,reserved-max(0,job.get('current_rss_bytes',0) or 0))
        free_cpu-=_class_cpu_charge(footprint,cpu)
    quotas={};used=0.;window=active_window
    explicit=policy.get('max_slots')
    for kind in waiting:
        if kind in lead_classes or (compile_leads and not kind.startswith('q3:')):continue
        sample=measured.get(kind,{});duration=_light_task_duration(kind,measured,forecasts,policy)
        if not sample.get('peak_rss_bytes') or duration is None:continue
        if compile_leads and sample.get('memory_basis')!='PSS':
            continue
        footprint=effective.get(kind,sample)
        charge=max(math.ceil(1.5*footprint['peak_rss_bytes']),footprint.get('trial_reservation_bytes',0))
        # Only light classes, with a footprint conservative relative to this
        # allocation, may be introduced during an unknown phase.
        if charge>.10*total:continue
        cpus=_class_cpu_charge(footprint,cpu);new_window=max(window,duration)
        growth=growth_in(new_window)
        if (free_cpu<cpus or used+charge+growth>free
                or type(explicit) is int and len(occupied)+sum(quotas.values())>=explicit):continue
        quotas[kind]=quotas.get(kind,0)+1;used+=charge;free_cpu-=cpus;window=new_window
    if not quotas:return None
    return dict(quotas=quotas,slots=sum(quotas.values()),growth_reserve_bytes=math.ceil(growth_in(window)),
                safety_bytes=math.ceil(safety),light_reservation_bytes=math.ceil(used),
                window_seconds=window,observed_growth_bytes_per_second=sum(rate for _,rate in growth_models),
                available_bytes=int(min(available)))


def _pbs_overlap_offer(report, jobs, measured_local, peaks, policy, clock):
    """Admit measured local Q3 from observed headroom during an opt-in trial."""
    limits = report['limits']
    occupied = report['occupied']
    if (report['stage'] not in ('MEASURED_TASK_HEADROOM', 'DECLARED_OR_MEASURED_TASK_HEADROOM')
            or report['slots'] or limits['memory_slots'] > occupied or limits['cpu_slots'] <= occupied
            or not report['feedback'].get('mixed_task_class_quotas')):
        return None
    resources = report['resources']
    total = _positive(resources.get('allowed_memory_bytes'))
    cpus = _positive(resources.get('allowed_cpu_count'))
    cpu_used = report.get('occupied_cpu_cores')
    if not total or not cpus or _positive(cpu_used) is None or resources.get('allocation_bounds_complete') is not True:
        return None
    running = [job for job in jobs if job['state'] in OCCUPIED]
    if not running or any(job['state'] != 'RUNNING' or job.get('memory_basis') != 'PSS'
                          or not _positive(job.get('current_pss_charge_bytes')) for job in running):
        return None
    from .rpe_pbs_attempt_control import STOP_GRACE_SECONDS

    horizon = 2 * PSS_SAMPLE_MAX_AGE + STOP_GRACE_SECONDS
    used = sum(job['current_pss_charge_bytes'] for job in running)
    limits_now = [value for key in ('machine_mem_available_bytes', 'remaining_group_memory_bytes')
                  if type(value := resources.get(key)) is int and value >= 0]
    if not limits_now:
        return None
    free = min(total - used, *limits_now)
    growth, bursts = 0., []
    for job in running:
        history = [point for point in job.get('pss_history', ()) if point.get('clock_id') == clock['clock_id']
                   and 0 <= clock['monotonic'] - point['monotonic'] <= horizon]
        if len(history) < 3 or clock['monotonic'] - history[-1]['monotonic'] > PSS_SAMPLE_MAX_AGE:
            return None
        intervals = [(b['monotonic'] - a['monotonic'], max(0, b['bytes'] - a['bytes']))
                     for a,b in zip(history, history[1:])]
        if any(not 0 < elapsed <= PSS_SAMPLE_MAX_AGE for elapsed, _ in intervals):
            return None
        growth += max(increase / elapsed for elapsed, increase in intervals) * horizon
        footprint = peaks.get(job['resource_class'], {})
        if not _positive(footprint.get('peak_rss_bytes')):
            return None
        bursts.append(max(0, class_memory_reservation(footprint) - job['current_pss_charge_bytes']))
    # Keep a common margin for coincident large jumps and the observed trend.
    # Do not debit the sum of all active task peaks from the available memory.
    guard = max(1024**3, math.ceil(2*growth), sum(sorted(bursts, reverse=True)[:2]))
    headroom = free - guard
    cpu_headroom = cpus - cpu_used
    available = (policy.get('max_slots') or math.floor(cpus)) - occupied
    feedback = report['feedback']
    waiting = Counter((feedback.get('ready_task_class_order') or ())[:feedback.get('ready_jobs_now', 0)])
    candidates = []
    for kind, demand in waiting.items():
        sample = measured_local.get(kind, {})
        if (kind.startswith('q3:') and sample.get('memory_basis') == 'PSS'
                and sample.get('terminal_samples', 0) >= 5 and sample.get('peak_rss_bytes')):
            charge = class_memory_reservation(sample)
            declared = (feedback.get('declared_task_class_resources') or {}).get(kind, {})
            width = max(_class_cpu_charge(sample, cpus), declared.get('cpu', 0))
            candidates.append((charge, kind, width, demand))
    offered = {}
    admitted_bytes = 0
    for charge, kind, width, demand in sorted(candidates):
        fits = min(demand, math.floor(headroom / charge), math.floor(cpu_headroom / width), available)
        if fits > 0:
            offered[kind] = fits
            batch = fits * charge
            headroom -= batch
            admitted_bytes += batch
            cpu_headroom -= fits * width
            available -= fits
    return dict(quotas=offered, slots=sum(offered.values()), baseline_slots=report['slots'],
                observed_pss_bytes=used, available_bytes=int(free), growth_guard_bytes=guard,
                new_batch_bytes=admitted_bytes, response_seconds=horizon)


def decide_slots(profile, previous, resources, jobs, feedback=None, *, now=None, peer_peaks=None):
    """Pure bounded one-slot trials; reductions drain, and never signal a job."""
    now = time.monotonic() if now is None else float(now)
    policy = profile.get('slot_policy') or {}
    initial = policy.get('initial_slots', profile.get('slots', 1))
    if type(initial) is not int or initial < 1: raise ValueError('Positive initial_slots required')
    state = deepcopy(previous or {})
    decision_clock=stamp()
    host=physical_resource_host(decision_clock)
    node_type=resource_node_type(resources)
    if policy.get('mode')=='auto' and policy.get('separate_task_resources'):
        # Slot-state telemetry belongs to the physical machine, not the
        # logical 'local' identifier of a relocated PBS part. Only peaks of
        # the same node type remain, as provisional upper bounds.
        state=relocated_slot_state(state,host,node_type,
            independent=os.environ.get('RPE_PBS_INDEPENDENT_PREPARATION')=='1')
    occupied = sum(job.get('state') in OCCUPIED for job in jobs)
    if policy.get('mode') != 'auto':
        occupied = sum(job.get('state') in ('ASSIGNED','STARTING','RUNNING') for job in jobs)
        capacity = profile.get('slots', 1)
        if type(capacity) is not int or capacity < 1: raise ValueError('Positive fixed slots required')
        return state, dict(schema=SCHEMA, mode='FIXED', capacity=capacity,
            slots=max(0,capacity-occupied), occupied=occupied, stage='EXPLICIT_FIXED_PROFILE', reasons=['Legacy/explicit worker slots retained'])
    target = max(1, int(state.get('target_slots', initial)))
    feedback = deepcopy(feedback or state.get('feedback') or {})
    unmeasured_class = False
    offered_classes = None
    class_quotas = None
    headroom = None
    measured_demand = feedback.get('capacity_ready_jobs', feedback.get('ready_jobs', 0))
    isolated = None
    declared_classes = set()
    inferred_classes = set()
    cross_release_trials = set()
    preparation_trials = set()
    inherited_classes = set()
    overrun = set()
    q3_trials = set()
    coarse_preparation = set()
    pack_classes = policy.get('pack_measured_task_classes') is True
    use_pss=policy.get('pss_memory_accounting') is True
    raw_jobs=jobs
    dynamic_backfill=None
    if policy.get('separate_task_resources'):
        if state.get('schema')=='RPE_Q3_SLOT_STATE_V1' and state.get('task_resource_peak_scope')!='SUCCESSFUL_TERMINAL_ONLY':
            # Legacy automatic slot state may contain a small running RSS.
            # Rebuild from retained terminal receipts on first new-version poll.
            state['task_resource_peaks']={}
        state['task_resource_peak_scope']='SUCCESSFUL_TERMINAL_ONLY'
        peaks = state.setdefault('task_resource_peaks', {})
        seed_reduced_q3_cpu_classes(peaks, profile.get('q3_cpu_policy'))
        local_measured_peaks = {}
        active = set(feedback.get('ready_task_classes', ()))
        occupied_classes = {job.get('resource_class') for job in jobs if job['state'] in OCCUPIED}
        running_lower = {}
        for job in jobs:
            kind = job.get('resource_class')
            if kind is None:
                continue
            if job['state'] in OCCUPIED:
                active.add(kind)
                # A partial running sample must never turn an inferred or
                # isolated class into a measured one on the next poll.
                entry = running_lower.setdefault(kind, {})
            elif job['state'] in ('COMPLETED_PENDING_TRANSFER','TRANSFERRED','EXITED'):
                entry = (peaks if job.get('terminal_success') is True and job['state']!='EXITED'
                         else running_lower).setdefault(kind,{})
            else:
                continue
            for metric in ('peak_rss_bytes', 'observed_cpu_cores', 'dp_workers'):
                entry[metric] = max(entry.get(metric, 0), job.get(metric, 0))
            if job.get('terminal_success') is True and entry is peaks.get(kind):
                entry.update(terminal_memory_metrics(entry,job))
                average = _positive(job.get('average_cpu_cores'))
                if average:
                    entry['average_cpu_cores'] = max(entry.get('average_cpu_cores', 0), average)
                # Worker class summaries count their successful local
                # attempts; an individual pending receipt is one sample.
                samples = job.get('terminal_samples', 1)
                entry['terminal_samples'] = max(entry.get('terminal_samples', 0),
                                                samples if type(samples) is int and samples > 0 else 1)
                if (pack_classes and policy.get('adjacent_q3_trial_memory') is True
                        and kind.startswith('q3:count_dp:') and type(samples) is int and samples >= 5
                        and job.get('measurement_host', host) == host):
                    # The worker supplies a host-filtered terminal aggregate.
                    # SLOT_STATE peaks may already include peer or wider-worker
                    # envelopes, even after a previous invocation.
                    local_measured_peaks[kind] = _allocation_memory_view(job) if use_pss else job
        inherited = _update_inherited_peaks(state, peaks, jobs, peer_peaks)

        # Explicit request-bound reservations can admit a trial without
        # claiming that it is a measured RSS sample. Keep them separate from
        # persisted observed peaks; unknown classes remain isolated.
        declarations=deepcopy(feedback.get('declared_task_class_resources') or {})
        for job in jobs:
            if job['state'] not in OCCUPIED:continue
            memory=job.get('declared_memory_bytes'); cpus=job.get('dp_workers');kind=job.get('resource_class')
            if kind and type(memory) is int and memory>0 and type(cpus) is int and cpus>0:
                old=declarations.get(kind,{})
                declarations[kind]=dict(old,memory_bytes=max(memory,old.get('memory_bytes',0)),
                                        cpu=max(cpus,old.get('cpu',0)))
                if 'explicit_memory_bytes' in old:
                    declarations[kind]['explicit_memory_bytes']=max(memory, old['explicit_memory_bytes'])
        _finite_support_cpu_reservations(profile, peaks)
        measured_peaks=peaks
        if use_pss:
            # Preserve the raw old RSS and independent PSS observations in
            # state. Only the arithmetic copies use an effective footprint.
            measured_peaks={k:_allocation_memory_view(v) for k,v in peaks.items()}
            jobs=[_allocation_memory_view(j,active=j['state'] in OCCUPIED,clock=decision_clock) for j in raw_jobs]
            running_lower={}
            for job in jobs:
                if job.get('resource_class') is None or job.get('terminal_success') is True and job['state'] not in OCCUPIED:continue
                entry=running_lower.setdefault(job['resource_class'],{})
                for key in ('peak_rss_bytes','observed_cpu_cores','dp_workers'):
                    entry[key]=max(entry.get(key,0),job.get(key,0))
        if inherited:
            # Same-node-type measurements of another host are upper bounds
            # with a margin. They are packed like measured classes, never
            # persisted as local peaks, and confirmed by a local completion.
            view={k:provisional_peak_view(_allocation_memory_view(v) if use_pss else v) for k,v in inherited.items()}
            seed_reduced_q3_cpu_classes(view, profile.get('q3_cpu_policy'))
            _finite_support_cpu_reservations(profile, view)
            view={k:v for k,v in view.items() if not measured_peaks.get(k,{}).get('peak_rss_bytes')}
            inherited_classes.update(view)
            measured_peaks=dict(measured_peaks,**view)
        peaks=deepcopy(measured_peaks)
        if pack_classes:
            # Both adjacent-shape and no-smaller-layout reservations are
            # provisional until the exact class has completed successfully.
            preparation_fallback = {kind for kind in state.get('cold_preparation_trial_fallback', ())
                                    if not measured_peaks.get(kind, {}).get('peak_rss_bytes')}
            previous_preparation_trials = set(state.pop('cold_preparation_trials_active', ()))
            if legacy := state.pop('cold_preparation_trial_active', None):
                previous_preparation_trials.add(legacy)
            unmeasured_preparation = {kind for kind in previous_preparation_trials
                                      if not measured_peaks.get(kind, {}).get('peak_rss_bytes')}
            preparation_fallback.update(unmeasured_preparation - occupied_classes)
            state['cold_preparation_trial_fallback'] = sorted(preparation_fallback)
            waiting_all = active | set(feedback.get('ready_task_class_order',())) | occupied_classes
            coarse = _coarse_hchain_reservations(measured_peaks, waiting_all - preparation_fallback)
            peaks.update(coarse)
            coarse_preparation.update(coarse)
            inferred=comparable_q3_class_reservations(measured_peaks, waiting_all,
                compatible_sources=profile.get('q3_resource_compatible_sources',()))
            for kind,sample in inferred.items():
                peaks[kind]=sample
                inferred_classes.add(kind)
            cross = cross_release_trial_reservations(measured_peaks,
                [kind for kind in waiting_all if not peaks.get(kind,{}).get('peak_rss_bytes') and kind not in declarations])
            peaks.update(cross)
            cross_release_trials.update(cross)
            inferred_classes.update(cross)
        for kind,declared in declarations.items():
            memory=declared.get('memory_bytes'); cpus=declared.get('cpu')
            if type(memory) is not int or memory<=0 or type(cpus) is not int or cpus<=0:continue
            if (pack_classes and kind.startswith('preparation:')
                    and not measured_peaks.get(kind, {}).get('peak_rss_bytes')
                    and declared.get('explicit_memory_bytes', memory) < memory):
                if kind in preparation_fallback:
                    continue  # inferred controller estimate is not a fresh bound
                coarse_preparation.add(kind)
            sample=peaks.setdefault(kind,{})
            if memory>sample.get('peak_rss_bytes',0):
                sample['peak_rss_bytes']=memory
                declared_classes.add(kind)
            if cpus>sample.get('dp_workers',0):declared_classes.add(kind)
            sample['declared_cpu']=cpus
            sample['dp_workers']=max(cpus,sample.get('dp_workers',0))
        if pack_classes and (policy.get('q3_trial_memory_bytes') or policy.get('adjacent_q3_trial_memory') is True):
            fallback = {k for k in state.get('cold_q3_trial_fallback', ())
                        if not measured_peaks.get(k, {}).get('peak_rss_bytes')}
            previous_trials = state.get('cold_q3_trials', {}).copy()
            # Migrate the single-class state used by older fixed workers.
            if previous_cold := state.pop('cold_q3_trial_active', None):
                previous_trials.setdefault(previous_cold, dict(
                    attempt_id=state.pop('cold_q3_trial_attempt', None),
                    reservation_bytes=state.pop('cold_q3_trial_reservation_bytes', 0)))
            offers = state.pop('cold_q3_trial_offers', [])
            if legacy_offer := state.pop('cold_q3_trial_offer', None):
                offers = list(set(offers) | {legacy_offer})
            active_trials = {}
            for kind, previous in previous_trials.items():
                if measured_peaks.get(kind, {}).get('peak_rss_bytes'):
                    continue
                if kind in occupied_classes:
                    active_trials[kind] = previous
                    continue
                # A mixed trial that ended without a successful sample
                # may not be retried in mixed mode unless its exact ended
                # attempt proves external interruption within the next bound.
                retry_memory = policy.get('q3_trial_memory_bytes', 0)
                if policy.get('adjacent_q3_trial_memory') is True:
                    retry_memory = _adjacent_q3_trial_memory(
                        measured_peaks, kind, retry_memory, local_peaks=local_measured_peaks)
                interrupted = previous.get('attempt_id') and any(
                    job.get('attempt_id') == previous['attempt_id'] and job.get('resource_class') == kind
                    and job['state'] == 'EXITED' and job.get('external_trial_interruption') is True
                    and math.ceil(job.get('peak_rss_bytes', 0)*1.5) <= retry_memory
                    for job in jobs)
                if not interrupted:
                    fallback.add(kind)
            state['cold_q3_trial_fallback'] = sorted(fallback)
            provisional = _cold_q3_trial(measured_peaks, peaks,
                feedback.get('ready_task_class_order', ()), jobs, resources,
                policy.get('q3_trial_memory_bytes', 0), feedback.get('q3_trial_runtime_cpus') or {}, fallback,
                dict.fromkeys(offers) | active_trials,
                adjacent_memory=policy.get('adjacent_q3_trial_memory') is True,
                local_peaks=local_measured_peaks,
                default_one_bit_growth=policy.get('q3_default_one_bit_growth', 4))
            peaks.update(provisional)
            q3_trials.update(provisional)
            for kind in q3_trials & occupied_classes:
                active_trials[kind] = dict(attempt_id=next(job.get('attempt_id') for job in jobs
                    if job['state'] in OCCUPIED and job.get('resource_class') == kind),
                    reservation_bytes=provisional[kind]['trial_reservation_bytes'])
            state['cold_q3_trials'] = active_trials
        if pack_classes and policy.get('mixed_cold_preparation_trials') is True:
            # The existing per-task estimate provides the floor, even when
            # a preceding signal/compile stage had a smaller observed RSS.
            provisional = _cold_hchain_preparation_trial(measured_peaks, peaks,
                [kind for kind in feedback.get('ready_task_class_order', ()) if kind not in preparation_fallback], occupied_classes,
                resources, policy.get('preparation_trial_memory_bytes', 0),
                compile_shape_trials=policy.get('mixed_hchain_compile_shape_trials') is True)
            provisional = {kind: sample for kind, sample in provisional.items() if kind not in preparation_fallback}
            peaks.update(provisional)
            preparation_trials.update(provisional)
        if pack_classes:
            # Retain all running provisional preparation classes, even if a
            # later poll no longer has enough headroom to offer another.
            active_preparation = sorted((unmeasured_preparation | preparation_trials | coarse_preparation)
                                        & occupied_classes)
            state['cold_preparation_trials_active'] = active_preparation
            if active_preparation:
                state['cold_preparation_trial_active'] = active_preparation[0]
        # Running observations increase an established/provisional
        # reservation, but cannot by themselves establish a measured class.
        # Several attempts of a provisional class may run together; once
        # one exceeds the estimate, admit no further attempt of that class
        # until a local completion measures it (owners are never stopped).
        provisional_classes = (inherited_classes | cross_release_trials | preparation_trials
                               | q3_trials | coarse_preparation | inferred_classes)
        # A running trial may enlarge its persisted reservation on the first
        # overrun. That enlarged charge protects its existing owner; it is
        # not a successful terminal measurement authorizing new attempts on
        # the next poll. Keep the admission hold while the class is occupied
        # and still lacks a local successful sample.
        overrun.update(kind for kind in state.pop('provisional_overrun_classes', ())
                       if kind in occupied_classes and not state['task_resource_peaks'].get(kind, {}).get('peak_rss_bytes'))
        for kind, sample in running_lower.items():
            if peaks.get(kind, {}).get('peak_rss_bytes'):
                if kind in provisional_classes and sample.get('peak_rss_bytes', 0) > peaks[kind]['peak_rss_bytes']:
                    overrun.add(kind)
                if 'trial_reservation_bytes' in peaks[kind]:
                    peaks[kind]['trial_reservation_bytes'] = max(peaks[kind]['trial_reservation_bytes'],
                        math.ceil(sample.get('peak_rss_bytes', 0)*1.5))
                for metric, value in sample.items():
                    peaks[kind][metric] = max(peaks[kind].get(metric,0),value)
                if kind in state.get('cold_q3_trials', {}) and 'trial_reservation_bytes' in peaks[kind]:
                    state['cold_q3_trials'][kind]['reservation_bytes'] = peaks[kind]['trial_reservation_bytes']
        if overrun & occupied_classes:
            state['provisional_overrun_classes'] = sorted(overrun & occupied_classes)
        # Keep single-class fields readable by older workers and diagnostics.
        if active_trials := state.get('cold_q3_trials'):
            kind = next(iter(active_trials))
            state['cold_q3_trial_active'] = kind
            state['cold_q3_trial_attempt'] = active_trials[kind]['attempt_id']
            state['cold_q3_trial_reservation_bytes'] = active_trials[kind]['reservation_bytes']
        measured_cpu_classes = set()
        if policy.get('measured_q3_cpu') is True:
            for kind, sample in peaks.items():
                if _measured_count_dp_cpu(kind, sample, measured_peaks.get(kind, {})):
                    sample['measured_q3_cpu'] = True
                    measured_cpu_classes.add(kind)
        if pack_classes:
            for kind, sample in peaks.items():
                completed = measured_peaks.get(kind, {})
                if (kind.startswith('preparation:signal:PF_SIGNALS:')
                        and completed.get('peak_rss_bytes') and _positive(completed.get('average_cpu_cores'))):
                    sample['measured_pf_signal_cpu'] = True
                    measured_cpu_classes.add(kind)
                elif (kind.startswith('preparation:') and ':HCHAIN_SCOPED:' in kind
                        and completed.get('peak_rss_bytes') and _positive(completed.get('average_cpu_cores'))):
                    sample['measured_preparation_cpu'] = True
                    measured_cpu_classes.add(kind)
        # Preserve queue order and repeated demand. Before the first successful
        # poll, use each current ready/occupied class once in stable class order.
        active = sorted(active)
        waiting = list(feedback.get('ready_task_class_order', active))
        active = active or state.get('task_resource_classes', [])
        state['task_resource_classes'] = active
        if 'ready_task_class_order' in feedback:
            cold_running = {kind for kind in occupied_classes if kind is not None and
                            not peaks.get(kind, {}).get('peak_rss_bytes')}
            previous_trial = state.get('isolated_resource_class')
            # The request is advisory; recheck against this offer's actual
            # occupied classes, since controller feedback can be one poll old.
            headroom = feedback.get('q3_headroom_class')
            if (headroom not in waiting or not isinstance(headroom, str) or not headroom.startswith('q3:')
                    or any(isinstance(kind, str) and kind.startswith('q3:') for kind in occupied_classes)):
                headroom = None
            lead = headroom or (waiting[0] if waiting else None)
            cold_head = lead if lead and not peaks.get(lead,{}).get('peak_rss_bytes') else None
            cold_wait = state.get('cold_class_wait')
            if cold_head is None:
                state.pop('cold_class_wait',None)
            elif not cold_wait or cold_wait.get('kind')!=cold_head or now<cold_wait.get('since',now):
                cold_wait={'kind':cold_head,'since':now};state['cold_class_wait']=cold_wait
            if pack_classes:
                # Rotating worker proofs can interrupt headroom for a class
                # that is still waiting. Only a current proof may drain work.
                q3_waits = {kind: since for kind, since in state.get('cold_q3_waits', {}).items()
                            if kind in waiting and kind not in occupied_classes and now >= since
                            and not peaks.get(kind, {}).get('peak_rss_bytes')}
                if headroom is not None and headroom == cold_head:
                    cold_wait['since'] = q3_waits.setdefault(headroom, cold_wait['since'])
                if q3_waits:
                    state['cold_q3_waits'] = q3_waits
                else:
                    state.pop('cold_q3_waits', None)
            drain_after=policy.get('cold_class_drain_seconds',30)
            if type(drain_after) not in (int,float) or not math.isfinite(drain_after) or drain_after<0:
                raise ValueError('Invalid cold class drain interval')
            short_before_cold={}
            if cold_head and policy.get('dynamic_cold_q3_backfill') is True:
                for kind in set(waiting):
                    if kind==cold_head or not measured_peaks.get(kind,{}).get('peak_rss_bytes'):continue
                    duration=_light_task_duration(kind,measured_peaks,feedback.get('ready_task_class_seconds_upper') or {},policy)
                    if duration is not None:short_before_cold[kind]=duration
                if short_before_cold:
                    grace=_positive(policy.get('cold_class_backfill_grace_seconds',120)) or drain_after
                    drain_after=max(drain_after,min(grace,drain_after+max(short_before_cold.values())))
            drain_due=bool(cold_head and cold_wait and now-cold_wait['since']>=drain_after)
            # A failed trial still measures alone. During its existing fairness
            # interval use the idle node for known work, then drain for the Q3.
            mixed_trials = q3_trials | preparation_trials | coarse_preparation
            active_mixed_trials = mixed_trials & occupied_classes
            measured_first = (feedback.get('mixed_task_class_quotas') is True
                              and ((cold_head in state.get('cold_q3_trial_fallback', ())
                                    and any(measured_peaks.get(k, {}).get('peak_rss_bytes') for k in set(waiting)))
                                   or bool(mixed_trials & set(waiting)) or short_before_cold))
            # An isolated first attempt keeps the node until it is measured,
            # unless a bounded estimate (e.g. a same-node-type sibling's or a
            # nearby local measurement) now covers its class.
            bounded = (previous_trial in q3_trials or previous_trial in preparation_trials
                       and not peaks[previous_trial].get('unbounded_estimate'))
            if (previous_trial is not None and previous_trial in occupied_classes
                    and not measured_peaks.get(previous_trial, {}).get('peak_rss_bytes')
                    and not bounded):
                isolated = previous_trial
            elif cold_running:
                isolated = min(cold_running)
            elif cold_head and not active_mixed_trials and (not pack_classes or drain_due or (not occupied and not measured_first)):
                # Give the highest-priority cold request a turn after current
                # work drains. Do not use a measured offer to start it.
                isolated = cold_head
            if isolated is not None:
                offered_classes = [isolated]
                state['isolated_resource_class'] = isolated
            else:
                state.pop('isolated_resource_class', None)
                # Once the unbounded lead's grace expires, finish existing
                # mixed trials without starting replacements. Otherwise a
                # stream of overlapping provisional classes can postpone its
                # isolated measurement indefinitely. Known work can continue
                # until those current trials finish.
                deferred_trials = (mixed_trials - occupied_classes) if drain_due and active_mixed_trials else set()
                offered_classes = sorted({k for k in waiting if k not in deferred_trials
                                          and peaks.get(k, {}).get('peak_rss_bytes')})
                if short_before_cold and not drain_due and not active_mixed_trials:
                    # The extra grace is for short work, not another long
                    # measured job that would delay the isolated trial.
                    offered_classes=[k for k in offered_classes if k in short_before_cold]
                measured_demand = sum(k in offered_classes for k in waiting)
            active = sorted(set(offered_classes).union(k for k in occupied_classes if k is not None))
        selected = [peaks.get(kind, {}) for kind in active]
        peak = max((job.get('peak_rss_bytes', 0) for job in selected), default=0)
        # Keep every relevant measured peak even if another class is new.
        unmeasured_class = any(not job.get('peak_rss_bytes') for job in selected)
        observed_cpu = max((job.get('observed_cpu_cores', 0) for job in selected), default=0)
        dp = max([int(profile.get('dp_workers') or 1)] + [int(job.get('dp_workers') or 1) for job in selected])
    else:
        peak = max([float(state.get('peak_job_rss_bytes', 0))] + [float(j.get('peak_rss_bytes', 0)) for j in jobs])
        dp = max([int(profile.get('dp_workers') or 1)] + [int(j.get('dp_workers') or 1) for j in jobs])
        observed_cpu = max([float(state.get('peak_job_cpu_cores', 0))] + [float(j.get('observed_cpu_cores', 0)) for j in jobs])
    cpu = _positive(resources.get('allowed_cpu_count'))
    cpu_per_job = max(dp, observed_cpu)
    cpu_limit = max(1, int(cpu//min(cpu_per_job,cpu))) if cpu else initial
    memory = resources.get('allowed_memory_bytes')
    free = [x for x in (resources.get('remaining_group_memory_bytes'), resources.get('machine_mem_available_bytes')) if x is not None]
    # Peak includes sampled owned children. Reserve one measured job footprint
    # of headroom while increasing; no estimate is manufactured before sampling.
    memory_limit = int(memory//(peak*1.5)) if memory and peak else initial
    if free and peak:
        memory_limit = min(memory_limit, occupied+int(max(0,min(free))//(peak*1.5)))
    limits = [max(0,cpu_limit), max(0,memory_limit)]
    explicit = policy.get('max_slots')
    if explicit is not None:
        if type(explicit) is not int or explicit < 1: raise ValueError('Positive max_slots required')
        limits.append(explicit)
    ceiling = min(limits)
    if resources.get('allocation_bounds_complete') is False or unmeasured_class:
        ceiling = min(ceiling, initial)
    if isolated is not None:
        ceiling = min(ceiling, 1)
    reasons = []; stage = state.get('stage', 'COLD_START_UNMEASURED')
    if ceiling < target:
        target = ceiling; state.pop('trial', None); stage = 'RESOURCE_REDUCTION_DRAIN'
        reasons.append('Observed process allowance or memory headroom decreased; existing jobs drain')
    prior = state.get('rate_anchor') or {}
    domain = feedback.get('controller_invocation')
    same_domain = domain is not None and domain == prior.get('controller_invocation')
    count = int(feedback.get('usable_results', 0)); before_count = int(prior.get('usable_results', 0))
    elapsed = _positive(feedback.get('measurement_seconds'))
    previous_elapsed = _positive(prior.get('measurement_seconds')) or 0
    progress = same_domain and count > before_count and elapsed and elapsed > previous_elapsed
    rate = (count-before_count)/(elapsed-previous_elapsed) if progress else None
    wait = feedback.get('decision_wait_seconds'); prior_wait = prior.get('decision_wait_seconds')
    latency = max(0,float(wait)-float(prior_wait))/(count-before_count) if progress and wait is not None and prior_wait is not None else None
    if progress:
        baseline = state.get('baseline')
        trial = state.get('trial')
        if trial and rate is not None:
            base_rate = float(trial.get('rate') or 0)
            base_wait = trial.get('decision_wait_per_result')
            no_rate_regression = rate >= base_rate
            no_wait_regression = base_wait is None or latency is None or latency <= base_wait
            improvement = rate > base_rate or (base_wait is not None and latency is not None and latency < base_wait)
            useful = no_rate_regression and no_wait_regression and improvement
            if not useful:
                target = max(1,min(ceiling,int(trial['from_slots']))); stage='MEASURED_TRIAL_REVERT_DRAIN'
                reasons.append('Extra slot did not improve usable result rate/selected-result latency')
                state.pop('trial',None)
            else:
                stage='MEASURED_THROUGHPUT_AND_WAIT' if latency is not None else 'MEASURED_THROUGHPUT_WAIT_UNMEASURED'
                reasons.append('Trial retained using new usable results; latency missing is recorded')
                state.pop('trial',None)
        else:
            stage='MEASURED_THROUGHPUT_AND_WAIT' if latency is not None else 'MEASURED_THROUGHPUT_WAIT_UNMEASURED'
        # A one-slot trial establishes the next measurement, rather than using
        # machine-wide free CPU as evidence that more Q3s are useful.
        if not trial and peak and target < ceiling and int(measured_demand) > target and rate:
            state['trial']=dict(from_slots=target, rate=rate, decision_wait_per_result=latency)
            target += 1; stage='RESOURCE_BOUNDED_EXPLORATORY_TRIAL'
            reasons.append('One extra slot trial after usable completion with resource headroom and READY work')
        state['baseline']=dict(rate=rate, decision_wait_per_result=latency, slots=target)
    if not same_domain or progress:
        state['rate_anchor'] = deepcopy(feedback)
    if resources.get('allocation_bounds_complete') is False:
        reasons.append('Allocation boundary detection incomplete; do not grow above the initial offer')
    if isolated is not None:
        stage = 'ISOLATED_RESOURCE_CLASS_TRIAL'
        reasons.append('A class without a resource sample runs without other work on the host')
    if not reasons:
        reasons.append('Insufficient new usable completions for another slot trial' if peak else 'Cold start: per-job memory and useful throughput not measured')
    if (pack_classes and offered_classes is not None and isolated is None and cpu and memory
            and resources.get('allocation_bounds_complete') is not False and not unmeasured_class):
        mixed = feedback.get('mixed_task_class_quotas') is True
        slots, offered_classes, cpu_limit, memory_limit, quotas = _measured_class_slots(
            waiting, offered_classes, peaks, jobs, resources, cpu, memory, explicit, mixed=mixed,
            hold=overrun, single_trials={k for k in preparation_trials | q3_trials if peaks[k].get('unbounded_estimate')},
            reserve_trial_headroom=preparation_trials | q3_trials | coarse_preparation,
            q3_headroom=headroom,
            prefer_hchain_mix=policy.get('mixed_hchain_compile_shape_trials') is True)
        if mixed:
            class_quotas = quotas
        target = occupied + slots
        state.pop('trial', None)
        stage = 'MEASURED_TASK_HEADROOM'
        reasons = ['Offer fitting work by task class after reserving the costs of existing attempts']
        if not target:
            # A measured request that cannot fit must not prevent an
            # independent, unmeasured class from getting its first sample.
            isolated = next((kind for kind in waiting if not peaks.get(kind, {}).get('peak_rss_bytes')), None)
            if isolated is not None:
                target = 1
                offered_classes = [isolated]
                class_quotas = None
                state['isolated_resource_class'] = isolated
                stage = 'ISOLATED_RESOURCE_CLASS_TRIAL'
                reasons = ['No measured class fits; sample one unmeasured class on the idle host']
    if occupied and pack_classes and policy.get('separate_task_resources'):
        compile_leads=()
        if isolated is None and target==occupied and policy.get('mixed_hchain_compile_shape_trials') is True:
            # Leave room for the next first trial when the ordinary packer
            # has deliberately drained for it. Otherwise a bounded offer
            # can use fresh compile-body PSS for the already running trials.
            cold_head = waiting and waiting[0] in (preparation_trials | q3_trials | coarse_preparation)
            if not cold_head or waiting[0] in occupied_classes or waiting[0] in overrun:
                compile_leads=tuple(kind for kind in state.get('cold_preparation_trials_active', ())
                                    if kind.startswith('preparation:compile:HCHAIN_SCOPED:'))
        if isolated is not None or compile_leads:
            backfill_peaks = ({kind:sample for kind,sample in measured_peaks.items() if kind not in inherited_classes}
                              if compile_leads else measured_peaks)
            dynamic_backfill=_growth_bounded_light_backfill(isolated,
                [kind for kind in feedback.get('ready_task_class_order',()) if kind not in overrun],
                backfill_peaks,peaks,jobs,resources,policy,feedback,decision_clock,
                compile_leads=compile_leads)
        if dynamic_backfill:
            class_quotas=dynamic_backfill['quotas']
            offered_classes=list(class_quotas)
            target=occupied+dynamic_backfill['slots']
            stage='GROWTH_BOUNDED_LIGHT_BACKFILL'
            state.pop('trial',None)
            reasons=['Measured short classes fit actual free memory after observed trial growth and phase headroom']
    offered_trials = [kind for kind in (class_quotas or {}) if kind in q3_trials and class_quotas[kind] > 0]
    if offered_trials:
        # Keep the exact offered classes across claim/feedback turnover.
        state['cold_q3_trial_offers'] = offered_trials
        state['cold_q3_trial_offer'] = offered_trials[0]
    if inherited_classes:
        reasons.append('Same-node-type measurements of another host reserve provisional local work with a margin')
    if overrun:
        reasons.append('A running provisional class exceeded its estimate; admit no further attempt of it until measured')
    provisional = declared_classes or inferred_classes or preparation_trials or q3_trials or coarse_preparation or inherited_classes
    if provisional and stage=='MEASURED_TASK_HEADROOM':stage='DECLARED_OR_MEASURED_TASK_HEADROOM'
    reported_peak = max((v.get('peak_rss_bytes',0) for v in measured_peaks.values()),default=0) if provisional else peak
    raw_reported_peak=reported_peak
    if use_pss and policy.get('separate_task_resources'):
        raw_reported_peak=max([0,*[v.get('peak_rss_bytes',0) for v in state['task_resource_peaks'].values()],
                                *[j.get('peak_rss_bytes',0) for j in raw_jobs]])
    state.update(schema='RPE_Q3_SLOT_STATE_V1', target_slots=target, peak_job_rss_bytes=raw_reported_peak, peak_job_cpu_cores=observed_cpu,
                 stage=stage, feedback=feedback, decision_clock=decision_clock, monotonic=now)
    if host is not None:state['resource_host']=host
    if node_type is not None:state['resource_node_type']=node_type
    report=dict(schema=SCHEMA, mode='AUTO', capacity=target, slots=max(0,target-occupied),
                separate_task_resources=bool(policy.get('separate_task_resources')),
                occupied=occupied, stage=stage, reasons=reasons, resources=resources,
                limits=dict(cpu_slots=cpu_limit,memory_slots=memory_limit,explicit_max_slots=explicit,memory_sample_headroom_factor=1.5),
                dp_workers_per_q3=dp, peak_job_rss_bytes=raw_reported_peak, peak_job_cpu_cores=observed_cpu, feedback=feedback,
                memory_estimate_scope='SAMPLED_OWNED_RSS_HEURISTIC_NOT_A_PEAK_MEMORY_GUARANTEE',
                trial=state.get('trial'), running_jobs_may_exceed_reduced_capacity=occupied>target)
    if cpu and policy.get('separate_task_resources'):
        if measured_cpu_classes:
            report['measured_q3_cpu_classes'] = sorted(k for k in measured_cpu_classes if k.startswith('q3:'))
            if any(k.startswith('preparation:') for k in measured_cpu_classes):
                report['measured_preparation_cpu_classes'] = sorted(k for k in measured_cpu_classes if k.startswith('preparation:'))
        owners = [job for job in jobs if job['state'] in OCCUPIED]
        if all(_positive(job.get('dp_workers')) for job in owners):
            # Each owner's fixed runtime and its own class high-water mark
            # constrain metadata lookahead even before an RSS trial finishes.
            report['occupied_cpu_cores'] = sum(
                _class_cpu_charge(peaks[job['resource_class']], cpu)
                if job.get('resource_class') in measured_cpu_classes
                else max(_class_cpu_charge(job, cpu), _class_cpu_charge(peaks.get(job.get('resource_class'), {}), cpu))
                for job in owners)
    if declared_classes:
        report['declared_trial_classes']=sorted(declared_classes)
        report['memory_estimate_scope']='MAX_OF_DECLARED_RESERVATION_AND_SAMPLED_RSS_WITH_HEADROOM'
    if inferred_classes:
        report['comparable_trial_classes']=sorted(inferred_classes)
        report['memory_estimate_scope']='PROVISIONAL_SAME_RUNTIME_LARGER_SHOT_SAMPLE_WITH_HEADROOM'
    if cross_release_trials:
        report['cross_release_trial_classes']=sorted(cross_release_trials)
        report['memory_estimate_scope']='PROVISIONAL_SAME_WORKLOAD_SHAPE_CROSS_SOURCE_WITH_HEADROOM'
    if preparation_trials:
        report['cold_preparation_trial_classes']=sorted(preparation_trials)
        report['memory_estimate_scope']='PROVISIONAL_HCHAIN_PREPARATION_WITH_HEADROOM'
    if coarse_preparation:
        report['coarse_preparation_trial_classes']=sorted(coarse_preparation)
        report['memory_estimate_scope']='PRIOR_BROAD_PREPARATION_CLASS_WITH_HEADROOM'
    if q3_trials:
        report['cold_q3_trial_classes']=sorted(q3_trials)
        report['memory_estimate_scope']='PROVISIONAL_Q3_TRIAL_RESERVATION_WITH_HEADROOM'
    if inherited_classes:
        report['same_node_type_resource_classes']=sorted(inherited_classes)
        report['memory_estimate_scope']='PROVISIONAL_SAME_NODE_TYPE_MEASUREMENT_WITH_MARGIN'
    if overrun:
        report['provisional_overrun_classes']=sorted(overrun)
    if use_pss:
        state['peak_job_memory_bytes']=reported_peak
        report['peak_job_memory_bytes']=reported_peak
        report['memory_accounting']='PSS_WHEN_COMPLETE_ELSE_RSS'
        if policy.get('separate_task_resources'):
            report['pss_measured_classes']=sorted(k for k,v in measured_peaks.items() if v.get('memory_basis')=='PSS')
    if dynamic_backfill:
        report['growth_bounded_backfill']=dynamic_backfill
        report['memory_estimate_scope']='PSS_GROWTH_BOUNDED_SHORT_WORK_ADVISORY_NOT_PEAK_GUARANTEE'
    if offered_classes is not None:
        report['admitted_task_classes'] = offered_classes
    if class_quotas is not None:
        report['admitted_task_class_slots'] = class_quotas
    if isolated is not None:
        report['isolated_resource_class'] = isolated
    if (policy.get('pbs_overlap_pilot') is True and use_pss and pack_classes
            and policy.get('separate_task_resources')):
        offer = _pbs_overlap_offer(report, jobs, local_measured_peaks, peaks, policy, decision_clock)
        if offer is not None:
            report['pbs_overlap_pilot'] = offer
            if offer['slots']:
                report.update(slots=offer['slots'], capacity=occupied+offer['slots'],
                    admitted_task_classes=list(offer['quotas']), admitted_task_class_slots=offer['quotas'])
    return state, report


def load_observation_deltas(path):
    """Replay complete durable sample batches; an incomplete last append is not an ACK."""
    path = Path(path).with_suffix('.jsonl')
    if not path.is_file():
        return
    with path.open('rb') as stream:
        for raw in stream:
            if not raw.endswith(b'\n'):
                break
            for item in json.loads(raw):
                yield item


def save_observation_delta(path, updated, changed):
    """Keep the old JSON checkpoint readable and append subsequent envelope changes."""
    from .rpe_q3_coordinator import atomic_json
    path = Path(path)
    journal = path.with_suffix('.jsonl')
    if not path.is_file():
        atomic_json(path,list(updated.values()))
        return
    fresh = not journal.is_file()
    if not fresh and journal.stat().st_size > max(1024**2,2*path.stat().st_size):
        # The new checkpoint includes every old journal event. If interrupted
        # before unlink, replay of that same old journal must not undo the
        # current update: append the new batch first, then compact.
        compact = True
    else:
        compact = False
    with journal.open('a+b') as stream:
        stream.seek(0,2)
        size=stream.tell()
        if size:
            stream.seek(-1,2)
            if stream.read(1)!=b'\n':
                start=max(0,size-4096)
                while True:
                    stream.seek(start)
                    end=stream.read(size-start).rfind(b'\n')
                    if end>=0 or start==0:
                        stream.truncate(start+end+1)
                        break
                    start=max(0,start-4096)
        stream.write(json.dumps(list(changed.values()),ensure_ascii=False,allow_nan=False,separators=(',',':')).encode()+b'\n')
        stream.flush();os.fsync(stream.fileno())
    # The single owner already fsyncs the appended file. Directory
    # persistence is necessary only for creation/removal, not each append.
    if fresh:
        fd=os.open(path.parent,os.O_RDONLY)
        try:os.fsync(fd)
        finally:os.close(fd)
    if compact:
        atomic_json(path,list(updated.values()))
        journal.unlink()
        fd=os.open(path.parent,os.O_RDONLY)
        try:os.fsync(fd)
        finally:os.close(fd)
