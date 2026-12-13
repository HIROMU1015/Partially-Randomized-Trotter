"""Run-independent, single-node PBS reservation and run-scoped worker sessions.

Package with rpe_pbs_gateway.py as a zipapp. --root is the ordinary controller
gateway protocol. Administrative actions operate on the same shared pool.
"""
import argparse
from contextlib import ExitStack, contextmanager
import ctypes
import fcntl
import getpass
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import time
import uuid

import rpe_pbs_gateway as gateway
from rpe_pbs_gateway import atomic, read, safe_id
try:
    from rpe_pbs_paths import RESERVED_NODES, decode_run_path, encode_run_path, run_molecule, runs_base, worker_git_environment, reap_worker_zombies
except ModuleNotFoundError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
    from trottertracks.rpe_pbs_paths import RESERVED_NODES, decode_run_path, encode_run_path, run_molecule, runs_base, worker_git_environment, reap_worker_zombies

try:
    from rpe_pbs_ledger import KEEPER_LEDGER_ENV, LEDGER_PROTOCOL
except ModuleNotFoundError:
    from trottertracks.rpe_pbs_ledger import KEEPER_LEDGER_ENV, LEDGER_PROTOCOL


TERMINAL = {'F', 'X', 'SUBMIT_REJECTED', 'SUBMIT_LOST','RELEASED_UNSUBMITTED', 'HISTORY_ABSENT_NODE_LOCK_FREE'}
SUBMIT_RECHECK_SECONDS = 30
POOL_NAME = 'shared-node'
RESOURCES = dict(queue='workq', ncpus=96, mem='350gb', walltime='24:00:00')
SUCCESSOR_RESOURCES = dict(RESOURCES, walltime='72:00:00')


@contextmanager
def locked(pool):
    pool.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (pool/'POOL.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def owned_live_jobs():
    selected = subprocess.run(['/opt/pbs/bin/qselect', '-u', getpass.getuser()],
                              capture_output=True, text=True, check=True)
    ids = selected.stdout.split()
    return gateway.qstat(*ids) if ids else {}


def owned_jobs_by_name(token):
    """Search only this user's exact physical submission name, including history."""
    name = 'RPE'+token[:12]
    selected = subprocess.run(['/opt/pbs/bin/qselect', '-x', '-u', getpass.getuser(), '-N', name],
                              capture_output=True, text=True, check=True)
    ids = selected.stdout.split()
    jobs = gateway.qstat(*ids) if ids else {}
    if set(ids) != set(jobs):
        raise RuntimeError('PBS named submission history changed during reconciliation')
    return jobs


def physical(pool, token, finished=None, *, scheduler=None, force=False, commit_loss=False):
    directory = pool/'allocations'/safe_id(token)
    row = gateway.snapshot(pool, finished, [directory], scheduler=scheduler, force=force)[0]
    if row['status']=='SUBMIT_PENDING' and (directory/'RELEASE.json').is_file():
        # Serialize with submit_once; only positive absence of its one-shot
        # marker under the same lock permits an unsubmitted terminal state.
        with (directory/'SUBMIT.lock').open('a') as lock:
            try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:return row
            if (not (directory/'QSUB_STARTED.json').exists() and not (directory/'JOB_ID.json').exists()
                    and not any((session/'SESSION_START.json').exists() for session in sessions(directory))):
                if commit_loss:
                    for session in sessions(directory):
                        if not (session/'SESSION_START.json').exists():end(session,'RELEASED_UNSUBMITTED')
                row['status']='RELEASED_UNSUBMITTED'
                return row
    if row['status']=='SUBMIT_AMBIGUOUS_HOLD':
        # snapshot already performs the exact named lookup. Do not repeat it
        # on every exchange. Absence alone is never permission to resubmit.
        if read(directory/'SPEC.json', {}).get('run_managed') is True and (directory/'RELEASE.json').is_file():
            loss = read(directory/'SUBMIT_LOST.json')
            if loss is not None:
                if (loss.get('token') != token or loss.get('receipt') is not None
                        or any((session/'SESSION_START.json').exists() for session in sessions(directory))):
                    raise ValueError('Released ambiguous submission evidence differs')
                row['status'] = 'SUBMIT_LOST'
            elif commit_loss:
                with (directory/'SUBMIT.lock').open('a') as lock:
                    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                    except BlockingIOError:return row
                    fresh = gateway.snapshot(pool,finished,[directory],scheduler=scheduler,force=True)[0]
                    if fresh['status'] != 'SUBMIT_AMBIGUOUS_HOLD':return fresh
                    if not any((session/'SESSION_START.json').exists() for session in sessions(directory)):
                        for session in sessions(directory):end(session,'RELEASED_SUBMISSION_ABSENT')
                        atomic(directory/'SUBMIT_LOST.json',dict(token=token,receipt=None,
                            job_name='RPE'+token[:12],history_checked_epoch=time.time(),reason='EXPLICIT_RELEASE_AND_NAMED_ABSENCE'))
                        row['status']='SUBMIT_LOST'
        return row
    if (row['status']=='HISTORY_MISSING_RECONCILE_SPOOL'
            and read(directory/'SPEC.json', {}).get('run_managed') is True):
        ended = read(directory/'HISTORY_ABSENT.json')
        if ended is not None:
            if ended.get('job_id') != row['job_id'] or not (directory/'RELEASE.json').is_file():
                raise ValueError('Expired physical reservation evidence differs')
            row['status']='HISTORY_ABSENT_NODE_LOCK_FREE'
        elif commit_loss and row.get('job_id'):
            # A history miss is insufficient. Reuse the predecessor proof:
            # a positive live-query absence, exact allocation receipt, and
            # an acquired node lock. The caller owns POOL.lock; fence before
            # releasing NODE.lock. Never classify an attempt as accepted.
            job_id=row['job_id']
            if read(directory/'ALLOCATION.json',{}).get('job_id') != job_id:return row
            try:
                with (directory/'NODE.lock').open('r') as lock:
                    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                    if job_id in owned_live_jobs():return row
                    atomic(directory/'RELEASE.json',dict(epoch=time.time(),reason='HISTORY_ABSENT_NODE_LOCK_FREE'))
                    for session in sessions(directory):end(session,'HISTORY_ABSENT_NODE_LOCK_FREE')
                    atomic(directory/'HISTORY_ABSENT.json',dict(job_id=job_id,epoch=time.time()))
                    row['status']='HISTORY_ABSENT_NODE_LOCK_FREE'
            except (OSError,subprocess.CalledProcessError,RuntimeError):return row
        return row
    if row['status'] == 'SUBMIT_REJECTED':
        # Even a nonzero qsub exit can be a lost connection after submission.
        managed = read(directory/'SPEC.json', {}).get('run_managed') is True
        if managed:
            receipt = row.get('receipt') or {}
            loss = read(directory/'SUBMIT_LOST.json')
            if loss is not None:
                if (loss.get('token') != token or loss.get('receipt') != receipt
                        or not (directory/'RELEASE.json').is_file()
                        or any((session/'SESSION_START.json').exists() for session in sessions(directory))):
                    raise ValueError('Managed submission loss evidence differs')
                row['status'] = 'SUBMIT_LOST'
                return row
            if time.time()-receipt.get('epoch', time.time()) < SUBMIT_RECHECK_SECONDS:
                row['status'] = 'SUBMIT_ERROR_RECONCILE'
                return row
            # A returned nonzero qsub with no matching scheduler record is
            # distinct from an absent response; only the former can end an
            # unstarted managed generation after this checked history lookup.
            jobs = owned_jobs_by_name(token) if scheduler is None else scheduler.discover(
                lambda: owned_jobs_by_name(token), key=('managed_submission',token), force=force or commit_loss)
        else:
            jobs = owned_live_jobs() if scheduler is None else scheduler.discover(owned_live_jobs, force=force)
        matches = [job for job, detail in jobs.items()
                   if detail.get('Job_Name') == 'RPE'+token[:12]]
        if len(matches) > 1:
            raise ValueError('Ambiguous physical PBS reservation')
        if matches:
            atomic(directory/'JOB_ID.json', dict(job_id=matches[0], recovered=True))
            return gateway.snapshot(pool, finished, [directory], scheduler=scheduler, force=True)[0]
        if managed and not jobs and not any((session/'SESSION_START.json').exists() for session in sessions(directory)):
            # Do not resubmit this token. A fresh generation may be attached
            # by the existing controller after closing the unstarted session.
            if commit_loss:
                # Caller owns the pool lock. Fence the old keeper before
                # ending any session; even a late scheduler delivery must
                # not claim a scientific attempt under this generation.
                if not (directory/'RELEASE.json').exists():
                    atomic(directory/'RELEASE.json', dict(epoch=time.time(), reason='SUBMIT_LOST'))
                for session in sessions(directory):
                    end(session, 'SUBMIT_REJECTED_BEFORE_SESSION_START')
                atomic(directory/'SUBMIT_LOST.json', dict(token=token, receipt=receipt,
                    job_name='RPE'+token[:12], history_checked_epoch=time.time()))
            row['status'] = 'SUBMIT_LOST'
        else:
            row['status'] = 'SUBMIT_ERROR_RECONCILE'
    return row


def reserve_locked(pool, *, replace_job_id=None, alongside_search_job_id=None, alongside_search_job_ids=()):
    current = read(pool/'CURRENT.json')
    resources = RESOURCES
    if current:
        token = current['token']
        directory = pool/'allocations'/token
        observed = physical(pool, token)
        if observed['status'] not in TERMINAL:
            if (directory/'RELEASE.json').exists():
                raise ValueError('Explicit release in progress; reconcile this allocation first')
            gateway.submit_once(directory)
            return token
        if replace_job_id is not None:
            resources = read(directory/'SPEC.json')['resources']
            if (observed['job_id'] != replace_job_id or observed['status'] not in ('F', 'X')
                    or resources not in (RESOURCES, SUCCESSOR_RESOURCES)):
                raise ValueError('Expected the identified, ended full-node reservation')
    elif replace_job_id is not None:
        raise ValueError('No recorded reservation to replace')
    jobs = owned_live_jobs()
    alongside=set(alongside_search_job_ids)
    if alongside_search_job_id:alongside.add(alongside_search_job_id)
    for job_id, job in jobs.items():
        name = job.get('Job_Name', '')
        if not name.startswith('RPE') or job.get('job_state') in TERMINAL:
            continue
        # An operator may identify one independently managed search. Managed
        # pilot generations and unclassified scheduler records still block.
        if job_id in alongside and re.fullmatch(r'RPEsearch-[0-9a-f]{5}', name):
            continue
        raise ValueError('Another RPE PBS allocation is still present; reconcile it first')
    token = prepare_generation(pool, resources)
    atomic(pool/'CURRENT.json', dict(token=token))
    gateway.submit_once(pool/'allocations'/token)
    return token


def prepare_generation(pool, resources, predecessor=None, *, after_exit=False, when_available=False,
                       managed_host=None, exclusive_host=False):
    token = uuid.uuid4().hex
    directory = pool/'allocations'/token
    directory.mkdir(parents=True)
    command = [sys.executable, '-B', str(Path(sys.argv[0]).resolve()),
               '--serve', str(directory)]
    script = ['#!/bin/bash', '#PBS -N RPE' + token[:12], '#PBS -q ' + resources['queue'],
              '#PBS -l select=1:ncpus={ncpus}:mem={mem}'.format(**resources)]
    walltime = gateway.requested_walltime(resources)
    if walltime is not None:
        script.append('#PBS -l walltime=' + walltime)
    script.append('#PBS -r n')
    if exclusive_host:
        script.append('#PBS -l place=exclhost')
    if after_exit:
        job_id = predecessor['job_id']
        if not re.fullmatch(r'[0-9]+\.[A-Za-z0-9.-]+', job_id):
            raise ValueError('A qualified PBS dependency job ID is required')
        script.append('#PBS -W depend=afterany:' + job_id)
    if resources.get('initial_hold'):
        script.append('#PBS -h')
    script += [
              '#PBS -o ' + str(directory/'PBS.stdout'), '#PBS -e ' + str(directory/'PBS.stderr'),
              'set -eu', 'umask 077', 'exec ' + shlex.join(command)]
    (directory/'worker.pbs').write_text('\n'.join(script) + '\n')
    spec = dict(token=token, resources=resources, profile=dict(host_id=managed_host or 'pbs-0'))
    if managed_host is not None:
        spec['run_managed'] = True
        spec['run_handoff'] = True
    if predecessor:
        spec['predecessor'] = predecessor
    if after_exit:
        spec['after_predecessor_exit'] = True
    if when_available:
        spec['retain_predecessor'] = True
    atomic(directory/'SPEC.json', spec)
    return token


def successor_mode(spec):
    if spec.get('retain_predecessor'):
        return 'available'
    return 'after-exit' if spec.get('after_predecessor_exit') else 'drain'


def cancel_dependency_hold(pool, directory, predecessor):
    """Withdraw exactly one unstarted successor held on this predecessor."""
    marker = directory/'REPLACED_DEPENDENCY_HOLD.json'
    row = physical(pool, directory.name)
    job_id = row['job_id']
    proof = dict(job_id=job_id, predecessor=predecessor)
    if read(marker) == proof and row['status'] in TERMINAL:
        return
    scheduler = gateway.qstat(job_id).get(job_id, {})
    dependency = scheduler.get('depend', '').split('@', 1)[0]
    if (row['status'] != 'H' or scheduler.get('job_state') != 'H' or
            dependency != 'afterany:'+predecessor or (directory/'ALLOCATION.json').exists()
            or any(sessions(directory))):
        raise ValueError('Only an unstarted successor held on this predecessor can be replaced')
    atomic(marker, proof)
    result = gateway.handle(pool, dict(action='delete', token=directory.name))
    if result['returncode'] or physical(pool, directory.name)['status'] not in TERMINAL:
        raise RuntimeError('The previous held successor is not confirmed cancelled')


def stage_successor(pool, job_id, *, after_exit=False, when_available=False):
    if after_exit and when_available:
        raise ValueError('Select one PBS handover mode')
    mode = 'available' if when_available else 'after-exit' if after_exit else 'drain'
    with locked(pool):
        current = read(pool/'CURRENT.json', {})['token']
        old = pool/'allocations'/safe_id(current)
        spec = read(old/'SPEC.json')
        if spec.get('predecessor', {}).get('job_id') == job_id:
            if successor_mode(spec) != mode:
                raise ValueError('The existing successor has a different handover mode')
            return physical(pool, current)
        allowed_resources = (RESOURCES, SUCCESSOR_RESOURCES) if mode != 'drain' else (RESOURCES,)
        if read(old/'JOB_ID.json', {}).get('job_id') != job_id or spec['resources'] not in allowed_resources:
            raise ValueError('The selected PBS predecessor is no longer current')
        if (old/'RELEASE.json').exists():
            raise ValueError('Current pilot already has a release request')
        successor = read(old/'SUCCESSOR.json')
        if successor is not None:
            directory = pool/'allocations'/safe_id(successor['token'])
            next_spec = read(directory/'SPEC.json')
            if successor_mode(next_spec) != mode:
                if (when_available and successor_mode(next_spec) == 'after-exit' and
                        next_spec.get('predecessor') == dict(token=current, job_id=job_id)):
                    if physical(pool, current)['status'] != 'R':
                        raise ValueError('Expected a running predecessor')
                    cancel_dependency_hold(pool, directory, job_id)
                    successor = None
                else:
                    raise ValueError('The staged successor has a different handover mode')
        if successor is None:
            observed = physical(pool, current)
            if observed['job_id'] != job_id or observed['status'] != 'R':
                raise ValueError('Expected a running predecessor')
            jobs = owned_live_jobs()
            # Separate research pools keep their own queues when this pool
            # has its predecessor ownership explicitly identified.
            pool_names = {'RPE'+p.name[:12] for p in (pool/'allocations').iterdir() if (p/'SPEC.json').is_file()}
            for key, detail in jobs.items():
                name = detail.get('Job_Name', '')
                if (key != job_id and detail.get('job_state') not in TERMINAL
                        and (name in pool_names if mode != 'drain' else name.startswith('RPE'))):
                    raise ValueError('Conflicting RPE reservation in queue')
            token = prepare_generation(pool, SUCCESSOR_RESOURCES, dict(token=current, job_id=job_id),
                                       after_exit=after_exit, when_available=when_available)
            successor = dict(token=token)
            atomic(old/'SUCCESSOR.json', successor)
        directory = pool/'allocations'/safe_id(successor['token'])
        gateway.submit_once(directory)
        return physical(pool, directory.name)


def retire_predecessor(pool, generation, predecessor, job_id, *, natural_exit=None, retain=False):
    """Called on the acquired successor, before allowing any worker to start."""
    old = pool/'allocations'/safe_id(predecessor['token'])
    with locked(pool):
        if (read(old/'SUCCESSOR.json') != dict(token=generation.name) or
                read(old/'JOB_ID.json')['job_id'] != predecessor['job_id']):
            raise ValueError('Predecessor ownership changed')
        current = read(pool/'CURRENT.json')['token']
        if current not in (old.name, generation.name) or (generation/'RELEASE.json').exists():
            raise ValueError('Successor was released or superseded')
        release = read(old/'RELEASE.json')
        if release and release.get('successor') != generation.name:
            raise ValueError('Independent release of predecessor')
        if natural_exit or retain:
            atomic(pool/'CURRENT.json', dict(token=generation.name))
            handover = dict(state='ACTIVE', old_job_id=predecessor['job_id'], new_job_id=job_id, epoch=time.time())
            if retain:
                handover['retained_predecessor'] = predecessor['token']
            else:
                handover['old_scheduler_state'] = natural_exit
            atomic(generation/'HANDOVER.json', handover)
            return
        if not release:
            atomic(old/'RELEASE.json', dict(epoch=time.time(), successor=generation.name))
        for directory in sessions(old):
            if not (directory/'SESSION_END.json').exists():
                stop_session(directory)
        atomic(pool/'CURRENT.json', dict(token=generation.name))
        atomic(generation/'HANDOVER.json', dict(state='DRAINING_PREDECESSOR',
            old_job_id=predecessor['job_id'], new_job_id=job_id, epoch=time.time()))


def predecessor_finished(pool, predecessor):
    old = pool/'allocations'/predecessor['token']
    row = physical(pool, old.name)
    if row['job_id'] != predecessor['job_id']:
        raise ValueError('Wrong predecessor job ID')
    if row['status'] in ('F', 'X'):
        return row['status']
    if row['status']=='HISTORY_ABSENT_NODE_LOCK_FREE':
        return 'ABSENT_FROM_LIVE_QUEUE_AND_NODE_LOCK_FREE'
    # PBS can purge an expired job while its successor is still queued.
    # Check both the scheduler's live set and the lock held by the old node.
    if row['status'] == 'HISTORY_MISSING_RECONCILE_SPOOL':
        if predecessor['job_id'] in owned_live_jobs():
            return None
        if read(old/'ALLOCATION.json', {}).get('job_id') != predecessor['job_id']:
            raise ValueError('Missing predecessor allocation receipt')
        with (old/'NODE.lock').open('r') as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return None
        return 'ABSENT_FROM_LIVE_QUEUE_AND_NODE_LOCK_FREE'
    return None


def sessions(generation):
    for path in sorted((generation/'sessions').glob('*.json')):
        yield Path(read(path)['directory'])


def end(directory, reason, **detail):
    if not (directory/'SESSION_END.json').exists():
        atomic(directory/'SESSION_END.json', dict(reason=reason, epoch=time.time(), **detail))


def stop_session(directory):
    prior=read(directory/'CONTROL.json',{})
    atomic(directory/'CONTROL.json', dict(prior,stop=True, release_when_idle=True))
    if not (directory/'SESSION_START.json').exists():
        end(directory, 'DETACHED_BEFORE_START')


def update_session_control(directory, control):
    """Never turn a permanent STOP into a resume. Pause is separate."""
    prior=read(directory/'CONTROL.json',{})
    if prior.get('stop'):return
    if control.get('stop') or (control.get('release_when_idle') and not (directory/'SESSION_START.json').exists()):
        stop_session(directory)
    else:
        # A pause keeps the session and its owned attempts intact, even if idle.
        selected = dict(control,release_when_idle=False) if control.get('pause') else dict(control)
        if selected.get('contact_protocol')==2 and 'contact' in selected:
            selected['contact_received_epoch']=(prior.get('contact_received_epoch')
                if prior.get('contact')==selected['contact'] else time.time())
        if selected != prior:
            atomic(directory/'CONTROL.json', selected)


def successor_work_dir(root, generation):
    return root/'workers'/'pbs-0'/'.generations'/generation.name


def attach(root, pool, spec):
    token = safe_id(spec['token'])
    directory = root/'allocations'/token
    if spec['profile']['host_id'] != 'pbs-0' or spec['resources'] != RESOURCES:
        raise ValueError('Run resources differ from the shared full-node profile')
    if Path(spec['profile']['work_dir']).resolve() != root/'workers'/'pbs-0':
        raise ValueError('Run worker spool does not belong to this namespace')
    with locked(pool):
        prior = read(directory/'SPEC.json')
        if prior is not None and prior != spec:
            raise ValueError('Existing allocation specification differs')
        binding = read(directory/'PILOT.json')
        if prior is not None and binding is None:
            # This token belongs to a historical, directly submitted PBS job.
            if not (directory/'QSUB_STARTED.json').exists():
                raise ValueError('Legacy intent without a submit receipt needs reconciliation')
            return dict(token=token, existing=True)
        if binding is None:
            replay = spec.get('reason', {}).get('replay_pilot')
            replacement = spec.get('reason', {}).get('retained_replacement')
            if retained := spec.get('reason', {}).get('retained_pilot'):
                generation = safe_id(retained['token'])
                target = pool/'allocations'/generation
                observed = physical(pool, generation)
                if (observed.get('job_id') != retained['job_id'] or observed['status'] != 'R'
                        or (target/'RELEASE.json').exists()
                        or read(target/'SPEC.json')['resources'] not in (RESOURCES, SUCCESSOR_RESOURCES)):
                    raise ValueError('Selected existing PBS node is unavailable')
                binding = dict(token=generation)
            elif replacement:
                generation = safe_id(replacement['pilot_token'])
                target = pool/'allocations'/generation
                current = read(pool/'CURRENT.json', {}).get('token')
                handover = read(target/'HANDOVER.json', {})
                if (current != generation or handover.get('state') != 'ACTIVE'
                        or handover.get('retained_predecessor') != replacement['predecessor']
                        or (target/'RELEASE.json').exists() or physical(pool, generation)['status'] != 'R'):
                    raise ValueError('The selected replacement PBS node is unavailable')
                binding = dict(token=generation)
            elif replay:
                current = read(pool/'CURRENT.json', {})
                generation = safe_id(replay['token'])
                observed = physical(pool, generation)
                if (current.get('token') != generation or observed['status'] != 'R'
                        or observed['job_id'] != replay['job_id']
                        or (pool/'allocations'/generation/'RELEASE.json').exists()):
                    raise ValueError('Original PBS reservation is unavailable for attempt replay')
                binding = dict(token=generation)
            else:
                binding = dict(token=reserve_locked(pool, alongside_search_job_ids=spec.get('reason',{}).get('alongside_search_job_ids',())))
            atomic(directory/'PILOT.json', binding)
        generation = pool/'allocations'/binding['token']
        profile = dict(spec['profile'])
        profile['pbs'] = dict(profile.get('pbs') or {}, allocation_dir=str(directory))
        if read(generation/'SPEC.json').get('retain_predecessor'):
            profile['work_dir'] = str(successor_work_dir(root, generation))
        atomic(directory/'PROFILE.json', profile)
        atomic(directory/'SPEC.json', spec)
        entry = generation/'sessions'/(token+'.json')
        locator = dict(directory=str(directory))
        if entry.exists() and read(entry) != locator:
            raise ValueError('Worker session token belongs to a different run')
        atomic(entry, locator)
    return dict(token=token, existing=prior is not None, pilot=binding['token'])


def managed_pool(root, host):
    """An ordinary run owns one physical reservation pool per logical host."""
    return root/'managed-nodes'/safe_id(host)


def session_pool(root, binding):
    host = binding.get('managed_host')
    if host is None:
        return runs_base(root)/POOL_NAME
    origin = binding.get('managed_origin')
    origin_root = root if origin is None else decode_run_path(
        root, origin, binding.get('managed_origin_path'))
    return managed_pool(origin_root, binding.get('managed_origin_host', host))


def current_managed_pool(root, host):
    local = managed_pool(root, host)
    origin = read(local/'ORIGIN.json')
    if origin is None:
        return local
    origin_root = decode_run_path(root, origin['namespace'], origin.get('namespace_path'))
    return managed_pool(origin_root, origin.get('host', host))


def managed_binding(root, host, pool, token):
    binding = dict(token=token, managed_host=host)
    if pool != managed_pool(root, host):
        origin = pool.parents[1]
        binding['managed_origin'] = origin.name
        if hint := encode_run_path(root, origin):
            binding['managed_origin_path'] = hint['namespace_path']
        if pool.name != host:
            binding['managed_origin_host'] = pool.name
    return binding


def record_managed_origin(local_pool, pool):
    target = pool.parents[1]
    origin = dict(namespace=target.name, **encode_run_path(local_pool.parents[1], target))
    if local_pool.name != pool.name:
        origin['host'] = pool.name
    atomic(local_pool/'ORIGIN.json', origin)


def reserved_node_pool(root, slot):
    return managed_pool(runs_base(root)/RESERVED_NODES, slot)


def named_reservation_pool(pool):
    return pool.parents[1].name == RESERVED_NODES


def managed_owner(pool):
    return read(pool/'OWNER.json', {'namespace': pool.parents[1].name})


@contextmanager
def managed_pool_locks(*pools):
    with ExitStack() as stack:
        for pool in sorted(set(pools)):
            stack.enter_context(locked(pool))
        yield


def bind_run_handoff(root, local_pool, pool, source, spec):
    """Move a live reservation to one explicit successor under both locks."""
    transfer = spec['managed_handoff']
    target = dict(namespace=root.name, session=spec['token'], handoff=transfer)
    owner = managed_owner(pool)
    if owner != target and owner['namespace'] != source.parents[1].name:
        raise ValueError('Managed PBS reservation has already been handed to another run')
    host = local_pool.name
    if (local_pool/'CURRENT.json').exists() or current_managed_pool(root, host) not in (local_pool,pool):
        raise ValueError('Successor host already has another managed PBS reservation')
    current = read(pool/'CURRENT.json', {}).get('token')
    if current != transfer['pilot_token']:
        raise ValueError('The selected PBS reservation is no longer current')
    generation = pool/'allocations'/safe_id(current)
    binding = managed_binding(root, host, pool, current)
    if owner == target:
        return binding  # Finish a committed handoff even if the node expired meanwhile.
    if read(root/'allocations'/spec['token']/'CONTROL.json', {}).get('stop'):
        raise ValueError('The continuation worker session has been stopped')
    fixed = read(generation/'SPEC.json', {})
    if fixed.get('run_handoff') is not True:
        raise ValueError('The physical PBS reservation predates managed RUN handoff')
    bound = read(source/'PILOT.json', {})
    started = read(source/'SESSION_START.json', {})
    ended = read(source/'SESSION_END.json', {})
    if (bound.get('token') != current or source not in set(sessions(generation))
            or started.get('job_id') != transfer['job_id']
            or ended.get('reason') not in ('WORKER_EXIT', 'WORKER_ERROR')
            or (generation/'RELEASE.json').exists()):
        raise ValueError('Managed PBS predecessor has not drained or its binding differs')
    for session in sessions(generation):
        if not (session/'SESSION_END.json').exists():
            raise ValueError('Managed PBS reservation still has an active worker session')
        if read(session/'SESSION_START.json', {}).get('epoch', 0) > started['epoch']:
            raise ValueError('A later worker session has used the selected PBS reservation')
    staged = read(generation/'SUCCESSOR.json')
    if staged:
        successor = physical(pool, staged['token'], commit_loss=True)
        if successor['status'] not in TERMINAL:
            raise ValueError('Staged PBS successor still requires reconciliation')
    observed = physical(pool, current, force=True)
    if (observed['status'] != 'R' or observed['job_id'] != transfer['job_id']
            or observed['scheduler'].get('Job_Name') != 'RPE'+current[:12]):
        raise ValueError('The selected physical PBS reservation is no longer running')
    resources = observed['scheduler'].get('Resource_List', {})
    _, remaining = gateway.allocation_walltime(observed['scheduler'],
        requested=fixed['resources'].get('walltime'), require_usage=True)
    need = spec['resources']
    minimum = transfer['minimum_remaining_seconds']
    if (type(minimum) is not int or minimum < 0 or (remaining is not None and remaining <= minimum)
            or not compatible_resources(fixed['resources'], need)
            or int(resources['ncpus']) < need['ncpus']
            or gateway.memory_bytes(resources['mem']) < gateway.memory_bytes(need['mem'])):
        raise ValueError('The selected PBS reservation lacks CPU, RAM or remaining walltime')
    # Record the locator before changing ownership. A retry after either
    # write has the same durable request and cannot steal a later owner.
    record_managed_origin(local_pool, pool)
    atomic(pool/'OWNER.json', target)
    return binding


def bind_reserved_node(root, local_pool, pool, spec, *, stopped_previous=None, expected_generation=None):
    """Assign a pre-reserved node to this run, without submitting a new job."""
    slot = pool.name
    session = spec['token']
    owner = managed_owner(pool)
    if owner['namespace'] not in (RESERVED_NODES, root.name):
        raise ValueError('Named PBS reservation already belongs to another run')
    origin=current_managed_pool(root,local_pool.name)
    if (local_pool/'CURRENT.json').exists():
        raise ValueError('Run host already has a direct managed PBS reservation')
    retained = False
    if stopped_previous is None:
        if origin not in (local_pool,pool):
            raise ValueError('Run host already has a different PBS reservation')
    else:
        # Both pool bindings are locked. The exact retained keeper needs
        # a clean worker end; a replacement still needs scheduler end evidence.
        predecessor=root/'allocations'/safe_id(stopped_previous)
        old_binding=read(predecessor/'PILOT.json')
        old_pool=session_pool(root,old_binding)
        stop=read(predecessor/'CONTROL.json',{})
        ended=read(predecessor/'SESSION_END.json',{})
        started=read(predecessor/'SESSION_START.json',{})
        scheduler_ended = not ended and gateway.matches_scheduler_end(
            read(predecessor/'ALLOCATION_END.json',{}), stopped_previous,
            old_binding.get('token'), started.get('job_id'))
        if (not named_reservation_pool(old_pool) or origin not in (old_pool,pool)
                or old_binding.get('managed_host')!=local_pool.name
                or stop.get('stop') is not True or 'transport_release_update' in stop
                or not (scheduler_ended or (ended.get('reason')=='WORKER_EXIT' and ended.get('returncode')==0))):
            raise ValueError('Original named reservation session is not a stopped predecessor')
        old_generation=old_pool/'allocations'/safe_id(old_binding['token'])
        retained = (old_pool == pool and expected_generation == old_binding['token']
                    and origin == pool)
        if retained:
            old_owner = dict(namespace=root.name, session=stopped_previous, reservation=slot,
                             logical_host=local_pool.name)
            successor_owner = dict(old_owner, session=session)
            if (scheduler_ended or os.environ.get('PBS_JOBID') != started.get('job_id')
                    or (old_generation/'RELEASE.json').exists()
                    or owner not in (old_owner, successor_owner)
                    or predecessor not in set(sessions(old_generation))):
                raise ValueError('Original named reservation is not a retained stopped session')
        else:
            if not scheduler_ended and not (old_generation/'RELEASE.json').exists():
                raise ValueError('Original named reservation has not been released')
            terminal=physical(old_pool,old_binding['token'],force=True,commit_loss=not scheduler_ended)
            ended_scheduler=(terminal.get('status') in ('F','X')
                    and (terminal.get('scheduler') or {}).get('Job_Name')=='RPE'+old_binding['token'][:12])
            expired=(terminal.get('status')=='HISTORY_ABSENT_NODE_LOCK_FREE'
                     and read(old_generation/'HISTORY_ABSENT.json',{}).get('job_id')==started.get('job_id'))
            previously_observed = scheduler_ended and terminal.get('status')=='HISTORY_MISSING_RECONCILE_SPOOL'
            if (terminal.get('job_id')==started.get('job_id')
                    and (terminal.get('scheduler') or {}).get('Job_Name')=='RPE'+old_binding['token'][:12]
                    and terminal.get('status') in ('R','E')):
                # The exact original keeper has ended its session and has a
                # release request, but PBS has not finished releasing it yet.
                # Let the existing keeper inbox retry (no qdel/new submission).
                raise BlockingIOError('Original named reservation is still releasing')
            if terminal.get('job_id')!=started.get('job_id') or not (ended_scheduler or expired or previously_observed):
                raise ValueError('Original named reservation has no scheduler end evidence')
    current = read(pool/'CURRENT.json', {}).get('token')
    if expected_generation is not None and current!=expected_generation:
        raise ValueError('Selected replacement keeper generation changed')
    if current is None:
        raise ValueError('Named PBS reservation has not been requested')
    binding = managed_binding(root, local_pool.name, pool, current)
    generation = pool/'allocations'/safe_id(current)
    target = dict(namespace=root.name, session=session, reservation=slot,
                  logical_host=local_pool.name)
    if owner == target and not retained:
        return binding  # The ownership write committed before the session intent.
    if owner['namespace'] == root.name:
        if current_managed_pool(root, local_pool.name) != pool:
            raise ValueError('Named PBS reservation already belongs to another logical host')
        if owner.get('logical_host', local_pool.name) != local_pool.name:
            raise ValueError('Named PBS reservation already belongs to another logical host')
    if read(root/'allocations'/session/'CONTROL.json', {}).get('stop'):
        raise ValueError('The named reservation session has been stopped')
    if (generation/'RELEASE.json').exists() or any(
            not (directory/'SESSION_END.json').exists() for directory in sessions(generation)):
        raise ValueError('Named PBS reservation is released or has an active worker session')
    if (owner != target and owner['namespace'] == root.name
            and not (generation/'sessions'/(owner['session']+'.json')).is_file()):
        previous = root/'allocations'/safe_id(owner['session'])
        if ((previous/'SESSION_START.json').exists()
                or not read(previous/'CONTROL.json', {}).get('stop')):
            raise ValueError('Original named reservation assignment is still being reconciled')
        end(previous, 'DETACHED_BEFORE_START')
    row = physical(pool, current, force=True)
    if (row['status'] not in ('Q','H','W','R') or not row.get('job_id')
            or row['scheduler'].get('Job_Name') != 'RPE'+current[:12]):
        raise ValueError('Named PBS reservation is unavailable')
    if retained and (row['status'] != 'R' or row['job_id'] != started['job_id']):
        raise ValueError('Original named reservation is no longer the same running PBS job')
    replay = (spec.get('reason') or {}).get('replay_pilot')
    if replay and (row['status'] != 'R' or (current, row['job_id']) != (replay['token'], replay['job_id'])):
        raise ValueError('Original named PBS reservation is unavailable for replay')
    actual = row['scheduler']['Resource_List']
    have = read(generation/'SPEC.json')['resources']
    need = spec['resources']
    _, remaining = gateway.allocation_walltime(row['scheduler'],
        requested=have.get('walltime'), require_usage=row['status'] == 'R')
    minimum = (spec.get('managed_reservation') or {}).get('minimum_remaining_seconds', 0)
    if (type(minimum) is not int or minimum < 0 or (remaining is not None and remaining <= minimum)
            or not compatible_resources(have, need) or int(actual['ncpus']) < need['ncpus']
            or gateway.memory_bytes(actual['mem']) < gateway.memory_bytes(need['mem'])):
        raise ValueError('Named PBS reservation lacks CPU, RAM or remaining walltime')
    record_managed_origin(local_pool, pool)
    atomic(pool/'OWNER.json', target)
    return binding


def reserved_node_snapshot(root, slots, *, resources=None):
    """Submit at most one keeper for each explicit name, or list existing nodes."""
    result = {}
    pools = {slot:reserved_node_pool(root, slot) for slot in slots}
    with managed_pool_locks(*pools.values()):
        if resources is not None:
            requested = dict(resources, walltime=resources.get('walltime'))
            for slot, pool in pools.items():
                current = read(pool/'CURRENT.json', {}).get('token')
                if not current:
                    continue
                fixed = read(pool/'allocations'/safe_id(current)/'SPEC.json')['resources']
                # Existing reservations may store either JSON null or an omitted key.
                if dict(fixed, walltime=fixed.get('walltime')) != requested:
                    raise ValueError('Named PBS reservation has different fixed resources: '+slot)
        for slot, pool in pools.items():
            current = read(pool/'CURRENT.json', {}).get('token')
            if current is None:
                if resources is None:
                    continue
                current = prepare_generation(pool, resources, managed_host=slot, exclusive_host=True)
                atomic(pool/'CURRENT.json', dict(token=current))
            generation = pool/'allocations'/safe_id(current)
            fixed = read(generation/'SPEC.json')['resources']
            if resources is not None:
                gateway.submit_once(generation)
            row = physical(pool, current, force=True)
            owner = managed_owner(pool)
            result[slot] = dict(token=current, job_id=row.get('job_id'), status=row['status'],
                                resources=fixed, owner=None if owner['namespace']==RESERVED_NODES else owner['namespace'],
                                release_requested=(generation/'RELEASE.json').is_file())
    return result


def reserved_nodes_action(root, value):
    if root.name != RESERVED_NODES:
        raise ValueError('Use the named PBS reservation namespace')
    if value['action'] == 'release_reserved_node':
        return release_managed_node(root, safe_id(value['slot']))
    if value['action'] == 'reserved_nodes_status':
        return reserved_node_snapshot(root, sorted(path.parent.name for path in
            (root/'managed-nodes').glob('*/CURRENT.json')))
    slots = value['slots']
    if not isinstance(slots, list) or not slots:
        raise ValueError('Supply distinct named PBS reservation slots')
    slots = [safe_id(slot) for slot in slots]
    if len(set(slots)) != len(slots):
        raise ValueError('Supply distinct named PBS reservation slots')
    resources = value['resources']
    if (not isinstance(resources, dict) or set(resources)-{'walltime'} != {'queue','ncpus','mem'}
            or resources['queue'] not in ('workq','large') or type(resources['ncpus']) is not int
            or resources['ncpus'] < 1 or gateway.memory_bytes(resources['mem']) < 1):
        raise ValueError('Supply explicit PBS queue, CPU and RAM')
    gateway.requested_walltime(resources)
    return reserved_node_snapshot(root, slots, resources=resources)


def fence_unstarted(root, value):
    """Retire a durably assigned, never-launched attempt after keeper drain.

    No scheduler absence or missing spool is sufficient. The old worker's
    exact assignment and session-end receipt must both exist, and the pool
    lock prevents a successor from opening the spool while the fence is set.
    """
    directory = root/'allocations'/safe_id(value['token'])
    binding = read(directory/'PILOT.json', {})
    host = binding.get('managed_host')
    if host is None:
        return None
    pool = session_pool(root, binding)
    with locked(pool):
        session = read(directory/'SESSION_START.json', {})
        ended = read(directory/'SESSION_END.json', {})
        allocation = read(directory/'ALLOCATION.json', {})
        if (ended.get('reason') not in ('WORKER_EXIT', 'WORKER_ERROR')
                or type(ended.get('returncode')) is not int
                or not session.get('job_id') or session.get('job_id') != allocation.get('job_id')
                or type(session.get('epoch')) not in (int,float)
                or type(ended.get('epoch')) not in (int,float)
                or ended['epoch'] < session['epoch']):
            return None
        # An active successor may have read an ASSIGNED record already.
        for generation in (pool/'allocations').glob('*'):
            for other in sessions(generation):
                if (other/'SESSION_START.json').is_file() and not (other/'SESSION_END.json').is_file():
                    return None
        profile = read(directory/'PROFILE.json', {})
        if profile.get('host_id') != host or not profile.get('work_dir'):
            return None
        work = Path(profile['work_dir']).resolve()
        generation = pool/'allocations'/safe_id(binding['token'])
        if directory not in set(sessions(generation)):
            return None
        return _fence_worker_unstarted(directory,work,session['job_id'],value,
                                       'KEEPER_SESSION_ENDED_BEFORE_LAUNCH')


def fence_legacy_unstarted(root, value):
    """Use positive exact scheduler F/X evidence for a historical direct worker."""
    directory=root/'allocations'/safe_id(value['token'])
    if (directory/'PILOT.json').exists():return None
    spec=read(directory/'SPEC.json',{})
    profile=read(directory/'PROFILE.json',{})
    allocation=read(directory/'ALLOCATION.json',{})
    ended=read(directory/'ALLOCATION_END.json',{})
    job=allocation.get('job_id')
    if (not job or spec.get('token')!=directory.name or not profile.get('work_dir')
            or profile.get('host_id')!=(spec.get('profile') or {}).get('host_id')
            or read(directory/'JOB_ID.json',{}).get('job_id')!=job
            or ended.get('job_id')!=job or ended.get('token')!=directory.name
            or ended.get('physical_token')!=directory.name or ended.get('job_state') not in ('F','X')
            or ended.get('job_name')!='RPE'+directory.name[:12]):
        return None
    return _fence_worker_unstarted(directory,Path(profile['work_dir']).resolve(),job,value,
                                   'DIRECT_ALLOCATION_ENDED_BEFORE_LAUNCH')


def _fence_worker_unstarted(directory, work, job_id, value, kind):
    # The spool lock also rules out a legacy/direct worker, not just a
    # successor known to the keeper. An absent lock is not positive proof.
    try:
        worker_lock = (work/'WORKER.lock').open('rb')
    except FileNotFoundError:
        return None
    with worker_lock:
        try:
            fcntl.flock(worker_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return None
        attempt = work/safe_id(value['job_id'])/safe_id(value['attempt_id'])
        if not attempt.is_dir() or attempt.resolve() != attempt:
            return None
        assignment = read(attempt/'ASSIGNMENT.json', {})
        state = read(attempt/'WORKER_STATE.json', {})
        saved = read(attempt/'WORKER_PROFILE.json', {})
        identity = {k:value[k] for k in ('job_id','attempt_id','request_sha256')}
        if (any(assignment.get(k) != v for k,v in identity.items())
                or read(attempt/'ORIGINAL_REQUEST.json') != assignment.get('request')
                or (saved.get('pbs') or {}).get('allocation_dir') != str(directory.resolve())):
            return None
        proof = {'kind':kind,'token':directory.name,
                 'pbs_job_id':job_id, **identity}
        detail = dict(reason='PBS_SESSION_ENDED_BEFORE_LAUNCH', resource_released=True,
                      scientific_execution_started=False, automatic_retry=False, pbs_admission_exit=proof)
        if state.get('state') == 'UNKNOWN' and state.get('detail') == detail:
            return state  # response loss: replay the same durable fence
        allowed = {'ASSIGNMENT.json','ORIGINAL_REQUEST.json','WORKER_PROFILE.json','WORKER_STATE.json',
                   'TRANSPORT_TIMING.jsonl','OWNED_RESOURCES.json'}
        if state.get('state') != 'ASSIGNED' or {p.name for p in attempt.iterdir()} - allowed:
            return None
        # The existing worker tests ASSIGNED before every launch. UNKNOWN is
        # a permanent non-launch fence, not a fabricated completion.
        fenced = dict(state, state='UNKNOWN', detail=detail)
        atomic(attempt/'WORKER_STATE.json', fenced)
        fd = os.open(str(attempt), os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
        return fenced


def compatible_resources(have, need):
    # A reservation is never resized during replacement. The worker obtains
    # its actual CPU/RAM/remaining-walltime from PBS at each session start.
    return (have['queue'] == need['queue'] and have['ncpus'] >= need['ncpus']
            and gateway.memory_bytes(have['mem']) >= gateway.memory_bytes(need['mem']))


def stage_managed_successor(root, value):
    """Stage one same-resource afterany keeper for an exact managed session.

    This is an opt-in capability for new scopes. The successor has no worker
    session until the ordinary attach path reconciles the previous owner.
    """
    token = safe_id(value['token'])
    directory = root/'allocations'/token
    binding = read(directory/'PILOT.json', {})
    host = binding.get('managed_host')
    if host is None:
        raise ValueError('Expected a run-managed session')
    pool = session_pool(root, binding)
    if named_reservation_pool(pool):
        raise ValueError('Named PBS reservations require an explicitly reserved replacement')
    with locked(pool):
        owner = managed_owner(pool)
        if owner['namespace'] != root.name:
            raise ValueError('Managed PBS reservation belongs to the continuation run')
        current = read(pool/'CURRENT.json', {}).get('token')
        if current != binding['token']:
            raise ValueError('Managed predecessor is no longer current')
        old = pool/'allocations'/safe_id(current)
        spec = read(old/'SPEC.json')
        control = read(directory/'CONTROL.json', {})
        if (not spec.get('run_managed') or directory not in set(sessions(old))
                or (directory/'SESSION_END.json').exists()
                or control.get('stop') or control.get('pause')
                or (old/'RELEASE.json').exists()):
            raise ValueError('Managed predecessor is not accepting a successor')
        row = physical(pool, current)
        job_id = value['job_id']
        if (row['status'] != 'R' or row['job_id'] != job_id
                or read(old/'ALLOCATION.json', {}).get('job_id') != job_id):
            raise ValueError('Expected exact running managed reservation')
        predecessor = dict(token=current, job_id=job_id)
        successor = read(old/'SUCCESSOR.json')
        if successor is None:
            next_token = prepare_generation(pool, spec['resources'], predecessor,
                                            after_exit=True, managed_host=host)
            successor = dict(token=next_token)
            atomic(old/'SUCCESSOR.json', successor)
        target = pool/'allocations'/safe_id(successor['token'])
        expected = read(target/'SPEC.json')
        if (expected.get('predecessor') != predecessor
                or expected.get('resources') != spec['resources']
                or expected.get('run_managed') is not True
                or expected.get('profile', {}).get('host_id') != host
                or successor_mode(expected) != 'after-exit'
                or (target/'RELEASE.json').exists()):
            raise ValueError('Existing successor differs or is released')
        gateway.submit_async(target)
        return dict(token=target.name, predecessor=predecessor)


def attach_managed(root, spec, *, stopped_previous=None, expected_generation=None):
    """Ordinary multi-host PBS: submit a keeper, then attach a run session.

    The controller's session token, REQUEST/attempt ownership and spool are
    distinct from the physical PBS token. A later normal Resume may attach a
    new fixed worker to the same live node only after its predecessor ended.
    Legacy directly submitted tokens are never converted here.
    """
    root = Path(root).resolve()
    token = safe_id(spec['token'])
    host = safe_id(spec['profile']['host_id'])
    resources = spec['resources']
    if type(resources['ncpus']) is not int or resources['ncpus'] < 1:
        raise ValueError('Explicit positive PBS ncpus required')
    gateway.memory_bytes(resources['mem'])
    gateway.requested_walltime(resources)
    if resources['queue'] not in ('workq', 'large'):
        raise ValueError('Unconfigured queue')
    local_pool = managed_pool(root, host)
    transfer = spec.get('managed_handoff')
    reserved = spec.get('managed_reservation')
    if transfer is not None and reserved is not None:
        raise ValueError('Select a named reservation or a managed RUN handoff')
    source = None
    if transfer is not None:
        predecessor = decode_run_path(root, transfer['namespace'], transfer.get('namespace_path'))
        if predecessor == root:
            raise ValueError('Managed PBS handoff requires a different run')
        source = predecessor/'allocations'/safe_id(transfer['session'])
        old_binding = read(source/'PILOT.json', {})
        if old_binding.get('managed_host') != host:
            raise ValueError('Managed PBS predecessor is not bound to this host')
        pool = session_pool(predecessor, old_binding)
    elif reserved is not None:
        pool = reserved_node_pool(root, safe_id(reserved['slot']))
    else:
        pool = current_managed_pool(root, host)
    named = named_reservation_pool(pool)
    directory = root/'allocations'/token
    predecessor_pool=(session_pool(root,read(root/'allocations'/safe_id(stopped_previous)/'PILOT.json'))
                      if stopped_previous is not None else pool)
    with managed_pool_locks(local_pool, pool, predecessor_pool):
        if stopped_previous is not None and current_managed_pool(root,host) not in (predecessor_pool,pool):
            raise ValueError('Stopped predecessor reservation changed during attachment')
        if expected_generation is not None and read(pool/'CURRENT.json',{}).get('token')!=expected_generation:
            raise ValueError('Selected replacement keeper generation changed')
        prior = read(directory/'SPEC.json')
        binding = read(directory/'PILOT.json')
        if prior is not None and prior != spec:
            raise ValueError('Existing allocation specification differs')
        if prior is not None and binding is None:
            raise ValueError('Existing direct allocation must not be converted')
        if binding is not None and binding.get('managed_host') != host:
            raise ValueError('Existing allocation belongs to a different managed pool')
        if binding is not None and session_pool(root, binding) != pool:
            raise ValueError('Existing allocation belongs to a different physical pool')
        if binding is not None and expected_generation is not None and binding['token'] != expected_generation:
            raise ValueError('Existing allocation belongs to a different physical generation')
        if (named and not (directory/'SESSION_START.json').exists()
                and read(directory/'CONTROL.json', {}).get('stop')):
            stop_session(directory)
            if prior is None:
                return dict(token=token, stopped_before_registration=True)
        if binding is None and source is not None:
            binding = bind_run_handoff(root, local_pool, pool, source, spec)
            atomic(directory/'PILOT.json', binding)
        elif binding is None and named:
            if reserved is None and managed_owner(pool)['namespace'] != root.name:
                raise ValueError('Named PBS reservation already belongs to another run')
            binding = bind_reserved_node(root, local_pool, pool, spec, stopped_previous=stopped_previous,
                                         expected_generation=expected_generation)
            atomic(directory/'PILOT.json', binding)
        if current_managed_pool(root, host) != pool:
            raise ValueError('Managed PBS pool changed during attachment')
        owner = managed_owner(pool)
        if owner['namespace'] != root.name:
            if prior is not None and (directory/'SESSION_END.json').is_file():
                return dict(token=token, existing=True, pilot=binding['token'])
            raise ValueError('Managed PBS reservation belongs to the continuation run')
        if ('handoff' in owner and owner['session'] != token
                and not (pool/'allocations'/owner['handoff']['pilot_token']/
                         'sessions'/(owner['session']+'.json')).is_file()):
            raise ValueError('Original managed PBS handoff intent is still being reconciled')
        if binding is None:
            current = read(pool/'CURRENT.json', {}).get('token')
            reason = spec.get('reason') or {}
            replay = reason.get('replay_pilot')
            if reason.get('retained_pilot') or reason.get('retained_replacement'):
                raise ValueError('Shared-pilot continuation requires its original gateway')
            if current:
                generation = pool/'allocations'/safe_id(current)
                observed = physical(pool, current, commit_loss=True)
                if replay and (current != replay['token'] or observed.get('job_id') != replay['job_id']
                               or observed['status'] != 'R'):
                    raise ValueError('Original managed PBS reservation is unavailable for replay')
                if observed['status'] in TERMINAL:
                    if named:
                        raise ValueError('Named PBS reservation ended; select another reservation for the next run')
                    successor = read(generation/'SUCCESSOR.json')
                    if successor is not None:
                        target = pool/'allocations'/safe_id(successor['token'])
                        next_row = physical(pool, target.name, commit_loss=True)
                        if next_row['status'] not in TERMINAL and not (target/'RELEASE.json').exists():
                            raise ValueError('Managed successor is staged; await its exact handover')
                        if next_row['status'] not in TERMINAL and (target/'QSUB_STARTED.json').exists():
                            raise ValueError('Managed successor release is not reconciled')
                    current = None
                elif observed['status'] in ('SUBMIT_ERROR_RECONCILE', 'SUBMIT_AMBIGUOUS_HOLD'):
                    raise ValueError('Previous managed submission requires scheduler reconciliation')
                elif (generation/'RELEASE.json').exists():
                    raise ValueError('Managed PBS reservation release is pending')
                elif any(not (session/'SESSION_END.json').exists() for session in sessions(generation)):
                    raise ValueError('Previous managed worker session is still owned')
                elif not compatible_resources(read(generation/'SPEC.json')['resources'], resources):
                    raise ValueError('Existing managed PBS reservation cannot satisfy requested resources')
            elif replay:
                raise ValueError('Original managed PBS reservation is unavailable for replay')
            if current is None:
                if named:
                    raise ValueError('Named PBS reservation has not been requested')
                current = prepare_generation(pool, resources, managed_host=host)
                atomic(pool/'CURRENT.json', dict(token=current))
            binding = managed_binding(root, host, pool, current)
            atomic(directory/'PILOT.json', binding)
        generation = pool/'allocations'/safe_id(binding['token'])
        if (named and owner['session'] != token
                and not (generation/'sessions'/(token+'.json')).is_file()):
            if (directory/'SESSION_END.json').is_file():
                return dict(token=token, stopped_before_registration=True)
            raise ValueError('A later named PBS session owns the reservation')
        # A repeated ensure does not overwrite a running session's fixed files
        # or restart a completed session. Complete only an interrupted intent.
        if prior is None:
            profile = dict(spec['profile'])
            profile['pbs'] = dict(profile.get('pbs') or {}, allocation_dir=str(directory))
            atomic(directory/'PROFILE.json', profile)
            atomic(directory/'SPEC.json', spec)
        entry = generation/'sessions'/(token+'.json')
        locator = dict(directory=str(directory))
        previous = read(entry)
        if previous is not None and previous != locator:
            raise ValueError('Worker session token belongs to a different run')
        if previous is None:
            # The initial binding may have survived a lost response before
            # the session locator was written. Do not add that interrupted
            # intent behind a subsequently acquired owner of this node.
            if any(session != directory and not (session/'SESSION_END.json').exists()
                   for session in sessions(generation)):
                raise ValueError('Previous managed worker session is still owned')
            atomic(entry, locator)
        # Reconcile the same durable reservation on any lost response.
        if transfer is None and not named:
            gateway.submit_async(generation)
    return dict(token=token, existing=prior is not None, pilot=binding['token'])


def release_unused_successor(pool,generation):
    """Fence only an unattached opt-in successor, not the current reservation.

    The caller owns the managed pool lock. A concurrent submit can finish
    after the fence, but can no longer claim a session or start science.
    """
    successor=read(generation/'SUCCESSOR.json')
    if successor is None:return
    target=pool/'allocations'/safe_id(successor['token'])
    expected=read(target/'SPEC.json',{})
    if (expected.get('predecessor')!=dict(token=generation.name,job_id=read(generation/'ALLOCATION.json',{}).get('job_id'))
            or not expected.get('run_managed') or list(sessions(target))):
        return
    if not (target/'RELEASE.json').exists():
        atomic(target/'RELEASE.json',dict(epoch=time.time(),reason='MANAGED_SESSION_STOP_UNUSED_SUCCESSOR'))
    try:
        row=physical(pool,target.name)
        if row.get('job_id') and row['status'] in ('Q','H','W'):
            gateway.handle(pool,dict(action='delete',token=target.name))
    except (OSError,ValueError,RuntimeError,subprocess.CalledProcessError):
        # The durable release remains pending; never cancel the predecessor
        # session or turn an unknown target into a successful deletion.
        return


def managed_exchange(root, value, finished=None, scheduler=None):
    controls = dict(value.get('controls', {}))
    for token, control in list(controls.items()):
        directory = root/'allocations'/safe_id(token)
        binding = read(directory/'PILOT.json')
        if binding is not None:
            pool=session_pool(root,binding)
            with locked(pool):
                update_session_control(directory, control)
                if (control.get('stop') and binding.get('managed_host')
                        and managed_owner(pool)['namespace'] == root.name):
                    generation=pool/'allocations'/safe_id(binding['token'])
                    if not any(d!=directory and not (d/'SESSION_END.json').exists() for d in sessions(generation)):
                        release_unused_successor(pool,generation)
            del controls[token]
    return gateway.exchange(root, dict(value, controls=controls), finished,
                            lambda root, finished: session_snapshot(root, finished, scheduler=scheduler))


def release_managed_node(root, host):
    """Explicit physical release, not the worker's normal stop/detach."""
    root = root.resolve()
    pool = current_managed_pool(root, host)
    with managed_pool_locks(managed_pool(root, host), pool):
        if current_managed_pool(root, host) != pool or managed_owner(pool)['namespace'] != root.name:
            raise ValueError('Managed PBS reservation belongs to another run')
        current = read(pool/'CURRENT.json', {}).get('token')
        if not current:
            return dict(status='UNRESERVED')
        generation = pool/'allocations'/safe_id(current)
        row = physical(pool, current, commit_loss=True)
        if any(not (directory/'SESSION_END.json').exists() for directory in sessions(generation)):
            raise ValueError('Drain and reconcile managed worker sessions before releasing the PBS reservation')
        successor = read(generation/'SUCCESSOR.json')
        if successor is not None:
            target = pool/'allocations'/safe_id(successor['token'])
            if any(not (d/'SESSION_END.json').exists() for d in sessions(target)):
                raise ValueError('Drain the staged successor before physical release')
            atomic(target/'RELEASE.json', dict(epoch=time.time(), reason='MANAGED_PREDECESSOR_RELEASE'))
            # Serialize the fence with the existing one-shot submit marker;
            # if qsub is already in progress, keep the release pending.
            with (target/'SUBMIT.lock').open('a') as submit_lock:
                try:
                    fcntl.flock(submit_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    raise RuntimeError('Managed successor submission requires reconciliation')
            next_row = physical(pool, target.name)
            if next_row['status'] not in TERMINAL:
                if next_row.get('job_id') and next_row['status'] in ('Q','H','W'):
                    result = gateway.handle(pool, dict(action='delete', token=target.name))
                    if result['returncode']:
                        raise RuntimeError('Managed successor release is pending')
                elif next_row['status'] != 'R' and (target/'QSUB_STARTED.json').exists():
                    raise RuntimeError('Managed successor submission requires reconciliation')
        if row['status'] not in TERMINAL:
            atomic(generation/'RELEASE.json', dict(epoch=time.time()))
            if row['job_id'] and row['status'] in ('Q', 'H', 'W'):
                result = gateway.handle(pool, dict(action='delete', token=current))
                if result['returncode']:
                    raise RuntimeError('PBS physical release is pending')
        return dict(status=row['status'], job_id=row['job_id'], release_requested=True)


def detach_managed_session(root, directory):
    binding = read(directory/'PILOT.json')
    pool = session_pool(root, binding)
    with locked(pool):
        stop_session(directory)
        # Existing controller cancellation of an unstarted queued submission
        # may still withdraw its unused reservation. Never qdel a running node
        # merely to replace a worker.
        if (binding.get('managed_host') is not None and not named_reservation_pool(pool)
                and managed_owner(pool)['namespace'] == root.name
                and not (directory/'SESSION_START.json').exists()):
            generation = pool/'allocations'/safe_id(binding['token'])
            if not any(not (s/'SESSION_END.json').exists() for s in sessions(generation)):
                row = physical(pool, binding['token'])
                if row['job_id'] and row['status'] in ('Q', 'H', 'W'):
                    atomic(generation/'RELEASE.json', dict(epoch=time.time()))
                    return gateway.handle(pool, dict(action='delete', token=binding['token']))
        return dict(returncode=0, detached=True)

def session_snapshot(root, finished=None, *, scheduler=None, force=False):
    pool = runs_base(root)/POOL_NAME
    current = read(pool/'CURRENT.json', {}).get('token')
    handover = read(pool/'allocations'/safe_id(current)/'HANDOVER.json', {}) if current else {}
    retained = handover.get('retained_predecessor') if handover.get('state') == 'ACTIVE' else None
    legacy, shared, cached_rows = [], [], []
    cache = getattr(scheduler,'terminal_session_rows',{}) if scheduler is not None else {}
    for directory in sorted((root/'allocations').glob('*')):
        if not force and directory in cache:
            cached_rows.append(cache[directory])
        elif (directory/'SPEC.json').exists():
            (shared if (directory/'PILOT.json').exists() else legacy).append(directory)
    result = cached_rows + gateway.snapshot(root, finished, legacy, scheduler=scheduler, force=force)
    observations = {}
    ended_sessions = {directory: read(directory/'SESSION_END.json') for directory in shared}
    terminal_sessions = {}
    if scheduler is not None:
        for directory, ended in ended_sessions.items():
            if ended and directory not in scheduler.terminal_sessions:
                token = read(directory/'PILOT.json')['token']
                terminal_sessions.setdefault(token, []).append(directory)
    for directory in shared:
        binding = read(directory/'PILOT.json')
        token = binding['token']
        physical_pool = session_pool(root, binding)
        key = (physical_pool, token)
        if key not in observations:
            observations[key] = physical(physical_pool, token, finished, scheduler=scheduler,
                                         force=force or token in terminal_sessions)
            generation=physical_pool/'allocations'/token
            status=observations[key]['status']
            if ((status == 'SUBMIT_LOST' and not (generation/'SUBMIT_LOST.json').exists())
                    or status == 'HISTORY_MISSING_RECONCILE_SPOOL'
                    or status == 'SUBMIT_AMBIGUOUS_HOLD' and (generation/'RELEASE.json').is_file()):
                def reconcile():
                    with locked(physical_pool):
                        return physical(physical_pool,token,finished,scheduler=scheduler,force=True,commit_loss=True)
                reconciled = reconcile() if scheduler is None else scheduler.discover(
                    reconcile,key=('physical_reconcile',str(physical_pool),token),force=force)
                # A cached previous live observation cannot supersede a
                # newer history miss. Only positive terminal evidence can.
                if reconciled['status'] in TERMINAL or reconciled['status']==status:
                    observations[key]=reconciled
            if token in terminal_sessions:
                scheduler.terminal_sessions.update(terminal_sessions[token])
        row = dict(observations[key])
        row.update(token=directory.name, directory=str(directory), pilot_token=token, reservation_status=row['status'],
                   allocation=read(directory/'ALLOCATION.json'), worker=read(directory/'STATE.json'))
        started = (directory/'SESSION_START.json').is_file()
        if binding.get('managed_host') is not None:
            row['host_id'] = binding['managed_host']
            row['session_started'] = started
            if named_reservation_pool(physical_pool):
                row['named_reservation'] = physical_pool.name
        gateway.record_scheduler_end(directory, row.get('job_id'), row.get('scheduler') or {}, physical_token=token)
        ended = ended_sessions[directory]
        if row['status'] in ('SUBMIT_LOST','HISTORY_ABSENT_NODE_LOCK_FREE'):
            ended = read(directory/'SESSION_END.json')
        if ended:
            row.update(status='F', exit_status=ended.get('returncode'), session_end=ended)
        elif row['status'] == 'R' and not started:
            row['status'] = 'Q'  # Another run may still be draining on this node.
        control=read(directory/'CONTROL.json',{})
        if control.get('stop') or control.get('pause'):
            row['worker'] = dict(row.get('worker') or {}, accepting=False)
        if binding.get('managed_host') is None and retained == token and control.get('stop'):
            row['retained_replacement'] = current
        row['session_status'] = row['status']
        if scheduler is not None and ended and row['reservation_status'] in TERMINAL:
            cache[directory]=row
        else:
            cache.pop(directory,None)
        result.append(row)
    return result


def handle(root, value, finished, scheduler=None):
    pool = runs_base(root)/POOL_NAME
    action = value['action']
    if action == 'managed_capabilities':
        return dict(managed_keeper=True, mode='shared-pool', worker_session_replacement=True)
    if action == 'ensure':
        if 'managed_handoff' in value['spec'] or 'managed_reservation' in value['spec']:
            raise ValueError('Managed RUN handoff and named reservations require the standard keeper gateway')
        return attach(root, pool, value['spec'])
    if action == 'snapshot':
        return dict(allocations=session_snapshot(root, finished, scheduler=scheduler, force=True))
    if action == 'exchange':
        return managed_exchange(root, value, finished, scheduler)
    if action == 'delete':
        directory = root/'allocations'/safe_id(value['token'])
        if (directory/'PILOT.json').exists():
            return detach_managed_session(root, directory)
    return gateway.handle(root, value, finished, scheduler)


class SessionNeedsReconciliation(ValueError):
    pass


def claim(pool, generation, job_id):
    with locked(pool):
        if (generation/'RELEASE.json').exists():
            return None
        for directory in sessions(generation):
            if (directory/'SESSION_END.json').exists():
                continue
            if (directory/'SESSION_START.json').exists():
                raise SessionNeedsReconciliation('Previously started worker must be reconciled before reuse')
            if read(directory/'CONTROL.json', {}).get('stop'):
                stop_session(directory)
                continue
            if read(directory/'CONTROL.json', {}).get('pause'):
                continue
            if read(generation/'SPEC.json').get('retain_predecessor'):
                profile = read(directory/'PROFILE.json', {})
                if profile.get('work_dir') != str(successor_work_dir(directory.parents[1], generation)):
                    continue  # Older gateways can bind but cannot share the predecessor's spool.
            atomic(directory/'SESSION_START.json', dict(job_id=job_id, epoch=time.time()))
            return directory
    return None


def retry_session_io(operation, *args, **kwargs):
    # Retry only idempotent operations. Worker execution is outside this loop.
    delay = 1
    while True:
        try:
            return operation(*args, **kwargs)
        except OSError as error:
            print('PBS keeper session I/O temporarily unavailable: '+str(error), file=sys.stderr, flush=True)
            time.sleep(delay)
            delay = min(30, 2*delay)


def serve(generation):
    pool = generation.parents[1]
    generation_spec = retry_session_io(read, generation/'SPEC.json')
    predecessor = generation_spec.get('predecessor')
    after_exit = generation_spec.get('after_predecessor_exit') is True
    requested = generation_spec['resources'] if generation_spec.get('run_managed') else RESOURCES
    while True:
        try:
            actual = gateway.record_allocation(generation)
            if predecessor:
                observed = physical(pool, generation.name)
                expected_wall = (requested if generation_spec.get('run_managed') else SUCCESSOR_RESOURCES).get('walltime')
                if (observed['status'] != 'R' or observed['job_id'] != actual['job_id'] or
                        observed['scheduler'].get('Job_Name') != 'RPE'+generation.name[:12] or
                        (expected_wall is not None and actual['walltime_seconds'] != gateway.seconds(expected_wall))):
                    raise ValueError('Successor scheduler receipt differs')
            break
        except (KeyError, OSError, RuntimeError, subprocess.SubprocessError) as error:
            if not predecessor and not (isinstance(error, (OSError, subprocess.TimeoutExpired))
                                        or str(error).startswith('qstat failed:')):
                raise
            if (generation/'RELEASE.json').exists():
                return
            time.sleep(5)
    job_id = actual['job_id']
    if (actual['ncpus'] != requested['ncpus'] or actual['memory_bytes'] != gateway.memory_bytes(requested['mem'])):
        raise ValueError('Scheduler allocation differs from requested pool')
    # PBS is Linux. Reap detached supervisors from a finished worker before
    # lending its resource pool to a different run, including UNKNOWN exits.
    if ctypes.CDLL(None, use_errno=True).prctl(36, 1, 0, 0, 0) != 0:  # PR_SET_CHILD_SUBREAPER
        raise OSError(ctypes.get_errno(), 'Cannot track detached worker children')
    remaining = actual['remaining_seconds']
    deadline = float('inf') if remaining is None else time.monotonic() + remaining
    with retry_session_io((generation/'NODE.lock').open, 'a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        retry_session_io(atomic, generation/'KEEPER_CAPABILITIES.json',
                         dict(job_id=job_id, local_ledger_protocol=LEDGER_PROTOCOL))
        if predecessor and generation_spec.get('retain_predecessor'):
            retire_predecessor(pool, generation, predecessor, job_id, retain=True)
        elif predecessor:
            if not after_exit:
                retire_predecessor(pool, generation, predecessor, job_id)
            while time.monotonic() < deadline and not (generation/'RELEASE.json').exists():
                try:
                    state = predecessor_finished(pool, predecessor)
                except (OSError, RuntimeError, subprocess.SubprocessError):
                    state = None  # A transient scheduler outage must not open admission.
                if state:
                    if after_exit:
                        retire_predecessor(pool, generation, predecessor, job_id, natural_exit=state)
                    else:
                        atomic(generation/'HANDOVER.json', dict(state='ACTIVE', old_job_id=predecessor['job_id'],
                            old_scheduler_state=state, new_job_id=job_id, epoch=time.time()))
                    break
                time.sleep(5)
            if read(generation/'HANDOVER.json', {}).get('state') != 'ACTIVE':
                return
        retries = {}
        while time.monotonic() < deadline and not retry_session_io((generation/'RELEASE.json').exists):
            try:
                # New keepers receive a file packet on shared storage.  All
                # assignment validation and registration run here, on PBS.
                from rpe_pbs_file_assignment import process_inbox
                process_inbox(generation, retries)
                directory = claim(pool, generation, job_id)
            except (OSError, SessionNeedsReconciliation) as error:
                # A failed rename can leave an ambiguous start receipt. Keep
                # this reservation without launching or claiming a second owner.
                print('PBS keeper claim temporarily unavailable: '+str(error), file=sys.stderr, flush=True)
                time.sleep(30 if isinstance(error, SessionNeedsReconciliation) else 5)
                continue
            if directory is None:
                time.sleep(1)
                continue
            spec = retry_session_io(read, directory/'SPEC.json')
            command = [spec['python'], '-B', str(Path(spec['transport_root'])/'scripts/run_rpe_pbs_worker.py'),
                       '--profile', str(directory/'PROFILE.json')]
            def record_session_allocation():
                atomic(directory/'ALLOCATION.json', dict(actual,
                       remaining_seconds=None if remaining is None else max(0, int(deadline-time.monotonic())),
                       recorded_epoch=time.time()))
            with retry_session_io((directory/'PBS.stdout').open,'ab') as out, retry_session_io((directory/'PBS.stderr').open,'ab') as err:
                retry_session_io(record_session_allocation)
                returncode = 127
                if time.monotonic() < deadline:
                    try:
                        environment = worker_git_environment()
                        environment[KEEPER_LEDGER_ENV] = str(LEDGER_PROTOCOL)
                        with subprocess.Popen(command, stdout=out, stderr=err, env=environment) as worker:
                            while True:
                                try:
                                    returncode = worker.wait(timeout=5)
                                    break
                                except subprocess.TimeoutExpired:
                                    reap_worker_zombies(exclude={worker.pid})
                    except OSError as error:
                        print('PBS worker launch failed: '+str(error), file=sys.stderr, flush=True)
            # Whether or not the worker exited cleanly, reap every detached
            # child before offering this node to another session.
            while True:
                try:
                    os.waitpid(-1, 0)
                except ChildProcessError:
                    break
            reason = 'WORKER_EXIT' if returncode == 0 else 'WORKER_ERROR'
            retry_session_io(end, directory, reason, returncode=returncode)


def admin(pool, action, *, replace_job_id=None, alongside_search_job_id=None):
    with locked(pool):
        current = read(pool/'CURRENT.json')
        if action in ('reserve', 'reacquire'):
            token = reserve_locked(pool, replace_job_id=replace_job_id,
                                   alongside_search_job_id=alongside_search_job_id)
        elif current:
            token = current['token']
        else:
            return dict(status='UNRESERVED')
        row = physical(pool, token)
        generation = pool/'allocations'/token
        if action == 'release' and row['status'] not in TERMINAL:
            atomic(generation/'RELEASE.json', dict(epoch=time.time()))
            for directory in sessions(generation):
                if not (directory/'SESSION_END.json').exists():
                    stop_session(directory)
            if row['job_id'] and row['status'] in ('Q','H','W'):
                result = gateway.handle(pool, dict(action='delete', token=token))
                if result['returncode']:
                    raise RuntimeError('PBS release pending: '+result['stderr'])
        return dict(token=token, job_id=row['job_id'], status=row['status'],
                    release_requested=(generation/'RELEASE.json').exists(),
                    resources=read(generation/'SPEC.json')['resources'], scheduler=row['scheduler'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--root', type=Path)
    group.add_argument('--serve', type=Path)
    group.add_argument('--pool', type=Path)
    group.add_argument('--apply-assignment', type=Path)
    parser.add_argument('--action', choices=('reserve','reacquire','status','release','stage-72h',
                        'stage-after-exit','stage-when-available'), default='status')
    parser.add_argument('--replace-job-id')
    parser.add_argument('--alongside-search-job-id')
    args = parser.parse_args()
    os.umask(0o077)
    if args.apply_assignment:
        from rpe_pbs_file_assignment import apply_command
        apply_command(args.apply_assignment)
        return
    if args.alongside_search_job_id and args.action != 'reacquire':
        parser.error('--alongside-search-job-id is only valid for reacquire')
    if args.action in ('stage-72h', 'stage-after-exit', 'stage-when-available'):
        if not args.pool or not args.replace_job_id:
            parser.error(args.action + ' needs --pool and --replace-job-id')
        print(json.dumps(stage_successor(args.pool.resolve(), args.replace_job_id,
                                        after_exit=args.action == 'stage-after-exit',
                                        when_available=args.action == 'stage-when-available')))
    elif args.action == 'reacquire':
        if not args.pool or not args.replace_job_id:
            parser.error('reacquire needs --pool and --replace-job-id')
        print(json.dumps(admin(args.pool.resolve(), args.action, replace_job_id=args.replace_job_id,
                               alongside_search_job_id=args.alongside_search_job_id)))
    elif args.serve:
        serve(args.serve.resolve())
    elif args.pool:
        print(json.dumps(admin(args.pool.resolve(), args.action)))
    else:
        root = args.root.resolve()
        if not re.fullmatch(r'[0-9a-f]{20}', root.name):
            raise ValueError('Pilot requires the ordinary per-run PBS namespace')
        root.mkdir(parents=True, exist_ok=True)
        finished = {}
        scheduler = gateway.SchedulerCache()
        for line in sys.stdin:
            try:
                answer = dict(ok=True, result=handle(root, json.loads(line), finished, scheduler))
            except Exception as error:
                answer = dict(ok=False, error=type(error).__name__ + ': ' + str(error))
            print(json.dumps(answer, separators=(',', ':')), flush=True)


if __name__ == '__main__':
    main()
