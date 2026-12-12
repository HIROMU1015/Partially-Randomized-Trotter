"""Explicit, exclusive non-PBS host partitions for independent RPE runs.

The run registry is already locked by the normal operation gateway at Start or
Resume. Host ownership is derived from existing launch and admission records,
not a second reservation ledger. Resource offers within each run are unchanged.
"""
from copy import deepcopy
import json
from pathlib import Path, PurePosixPath
import sqlite3

from .rpe_pbs_ledger import ledger_path


def non_pbs_hosts(distributed):
    local = distributed.get('local_worker') or {}
    return ([local['host_id']] if local.get('host_id') and local.get('slots', 0) > 0 else []) + [
        w['host_id'] for w in (distributed.get('relay') or {}).get('workers', ())
        if w.get('enabled', True) is not False]


def select_non_pbs_hosts(distributed, selected):
    available = non_pbs_hosts(distributed)
    if (not isinstance(selected, list) or not selected or
            any(not isinstance(h, str) or h not in available for h in selected) or
            len(set(selected)) != len(selected) or len(set(available)) != len(available)):
        raise ValueError('Non-PBS hosts must select distinct configured enabled workers')
    distributed['execution_hosts'] = list(selected)
    distributed['exclusive_non_pbs_hosts'] = True
    if (distributed.get('local_worker') or {}).get('host_id') not in selected:
        distributed.pop('local_worker', None)
    if distributed.get('relay'):
        relay = distributed['relay']
        relay['workers'] = [w for w in relay['workers']
                            if w['host_id'] in selected and w.get('enabled', True) is not False]
        if not relay['workers']:
            distributed.pop('relay')
    distributed.pop('pbs', None)
    if 'required_hosts' in distributed:
        distributed['required_hosts'] = [h for h in distributed['required_hosts'] if h in selected]
    if 'preparation_profiles' in distributed:
        distributed['preparation_profiles'] = {h: p for h, p in distributed['preparation_profiles'].items() if h in selected}
    if 'preparation_provider_hosts' in distributed:
        distributed['preparation_provider_hosts'] = {p: [h for h in hosts if h in selected]
                                                     for p, hosts in distributed['preparation_provider_hosts'].items()}
    return list(selected)


def isolated_profile(profile, system):
    """Build a new molecular spool/cache profile; never rewrite an existing one.

    The caller stages the resulting JSON on the intended host. Count the old
    roots and all molecular subdirectories under their shared parent so that
    the physical-host storage allowance is not duplicated for each molecule.
    """
    if not isinstance(system, str) or not system.startswith('H') or not system[1:].isdigit():
        raise ValueError('Expected a hydrogen-chain system name')
    result = deepcopy(profile)
    keys = ('work_dir', 'artifact_cache_directory', 'preparation_metadata_cache_directory')
    mapping = {}
    for key in keys:
        value = result.get(key)
        if value:
            path = PurePosixPath(value)
            if not path.is_absolute(): raise ValueError('Expected an absolute worker path')
            mapping[value] = str(path.parent / 'molecules' / system / path.name)
    rewritten_limits = set()
    def rewrite(row):
        for key in keys:
            if key in row and row[key] in mapping:
                row[key] = mapping[row[key]]
        limit = row.get('storage_limit')
        if limit and id(limit) not in rewritten_limits:
            rewritten_limits.add(id(limit))
            # Keep old roots, and add just the new molecular data tree.
            roots = list(limit['roots'])
            for orig in mapping:
                parent = str(PurePosixPath(orig).parent / 'molecules')
                if parent not in roots: roots.append(parent)
            limit['roots'] = roots
            if limit.get('sample_path'):
                path = PurePosixPath(limit['sample_path'])
                limit['sample_path'] = str(path.parent / 'molecules' / system / path.name)
    rewrite(result)
    for rule in result.get('preparation_profiles', ()):
        rewrite(rule['profile'])
    return result


def _load(path):
    return json.loads(path.read_text())


def _chosen(distributed):
    configured = non_pbs_hosts(distributed)
    return set(configured).intersection(distributed.get('execution_hosts', configured))


def _paused_and_drained(run, host):
    admission = run/'HOST_ADMISSION.json'
    if not admission.is_file() or _load(admission).get('hosts', {}).get(host, {}).get('accepting') is not False:
        return False
    db = ledger_path(run, write=False)
    if not db.is_file(): return False
    try:
        with sqlite3.connect(db.resolve().as_uri()+'?mode=ro', uri=True, timeout=2) as connection:
            for state, detail in connection.execute("SELECT state, detail FROM jobs WHERE host_id=? AND state IN ('ASSIGNED','STARTING','RUNNING','UNKNOWN','COMPLETED_PENDING_TRANSFER')", (host,)):
                if state != 'UNKNOWN' or json.loads(detail).get('resource_released') is not True:
                    return False
    except sqlite3.Error:
        return False
    return True


def _spool(distributed, host):
    profile = (distributed.get('preparation_profiles') or {}).get(host, {})
    local = distributed.get('local_worker') or {}
    if local.get('host_id') == host:
        profile = local
    return profile.get('work_dir')


def invocation_active(run):
    launch = run/'LAUNCH.json'
    if not launch.is_file(): return False
    ended = run/'EXIT.json'
    return not ended.is_file() or _load(ended).get('invocation_id') != _load(launch).get('invocation_id')


def _active_host_layout(peer, pinned):
    """Older runs can select a compatible operations overlay on Resume."""
    other = dict(pinned)
    selected = _chosen(other)
    local = peer/'distributed/LOCAL_WORKER.json'
    if local.is_file():
        other['local_worker'] = _load(local)
        selected.update(non_pbs_hosts({'local_worker':other['local_worker']}))
    relay = peer/'distributed/relay/CONFIG.json'
    if relay.is_file():
        observed = _load(relay)
        # Reserve both pinned and actually deployed active endpoints. The
        # actual relay file is authoritative for current spool/profile paths.
        configured = {w['host_id']:w for w in (other.get('relay') or {}).get('workers',())}
        configured.update({w['host_id']:w for w in observed.get('workers',())})
        other['relay'] = {'workers':list(configured.values())}
        selected.update(non_pbs_hosts({'relay':observed}))
    other['execution_hosts'] = sorted(selected)
    return other


def _same_spool(first, second, host):
    spool = _spool(first, host)
    if spool is not None and spool == _spool(second, host): return True
    def remote_profile(d):
        return next((w.get('profile') for w in (d.get('relay') or {}).get('workers',()) if w['host_id']==host),None)
    profile = remote_profile(first)
    return profile is not None and profile == remote_profile(second)


def conflicting_hosts(state, run, distributed):
    """Return overlaps with active peers; a pause is sufficient only after drain.

    Check both directions, so a later unpartitioned run cannot take a host from
    an existing exclusive run. Legacy runs without an exclusive peer retain
    their previous semantics. No worker or remote host is contacted here.
    """
    registry = state/'RUNS.json'
    if not registry.is_file(): return []
    selected = _chosen(distributed)
    if not selected: return []
    conflicts = []
    for run_id, entry in _load(registry).items():
        peer = Path(entry['run_directory']).resolve()
        if peer == run.resolve() or not invocation_active(peer): continue
        # An active legacy deployment may use ROUND.json rather than the
        # normal pinned requested document.
        settings = peer/'ROUND.requested.json'
        if not settings.is_file(): settings = peer/'ROUND.json'
        other = _load(settings).get('executor', {}).get('distributed') or {}
        if not (distributed.get('exclusive_non_pbs_hosts') or other.get('exclusive_non_pbs_hosts')):
            continue
        other = _active_host_layout(peer, other)
        for host in sorted(selected & _chosen(other)):
            same_spool = _same_spool(distributed, other, host)
            if same_spool or not _paused_and_drained(peer, host):
                conflicts.append(dict(run_id=run_id, host_id=host,
                                      reason='SHARED_WORK_DIR' if same_spool else 'HOST_NOT_DRAINED'))
    return conflicts
