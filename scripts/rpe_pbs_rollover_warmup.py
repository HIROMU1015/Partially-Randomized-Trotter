"""Warm fixed inputs and existing history files in the selected PBS allocation."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import rpe_pbs_file_assignment as assignment
from trottertracks.rpe_pbs_ledger import ledger_path


def warm_history_files(paths, limit=32 * 1024**2, file_limit=8 * 1024**2):
    """Read a bounded number of pages without opening or locking live SQLite."""
    remaining = limit
    for path in paths:
        if not remaining:
            break
        if not path.is_file() or path.is_symlink():
            continue
        try:
            with path.open('rb') as stream:
                left = min(remaining, file_limit)
                while left and (chunk := stream.read(min(left, 1024**2))):
                    left -= len(chunk)
                    remaining -= len(chunk)
        except FileNotFoundError:
            continue  # an advisory file was evicted during the warmup
    return limit - remaining


def history_files(part, settings):
    from rpe_hchain_pbs_history import PredecessorHistorySeal
    from rpe_hchain_preparation_reuse import ended_pbs_preparation_part

    seal = PredecessorHistorySeal(part/'PBS_PREDECESSOR_HISTORY_SEAL.json')
    yield part/'distributed/PREPARATION_GRAPH.json'
    yield part/'PBS_PREDECESSOR_ADOPTED_CHECKS.json'
    yield part/'PBS_PREDECESSOR_TRANSFER_CACHE.json'
    seen = set()
    for ref in settings.get('pbs_q3_predecessors', ()):
        previous = ended_pbs_preparation_part(ref)
        if previous in seen or str(previous) not in seal.entries:
            continue
        seen.add(previous)
        yield ledger_path(previous, write=False)


def warm_width_route_inputs(root, part):
    from run_rpe_schedule_search import startup_q3_requests
    from trottertracks.rpe_q3_coordinator import input_hashes

    # Check the same small cohort size as the width controller's startup
    # installer. The Git pages are shared with the successor, which still
    # checks its current queue and validates its routes.
    cache = {}
    warmed = 0
    for request in startup_q3_requests(part, warmup_limit=8) or ():
        try:
            checked = input_hashes(root, request, cache=cache)
        except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError):
            continue
        warmed += bool(checked)
    return warmed


def warmup(allocation, job, host, source):
    assignment.on_compute_node()
    root = allocation.parent.parent
    code = Path(__file__).resolve().parents[1]
    if (os.environ['PBS_JOBID'] != job or allocation.parent != root/'allocations'
            or (allocation/'SESSION_END.json').exists()
            or assignment.read(allocation/'SESSION_START.json')['job_id'] != job
            or subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=code, text=True).strip() != source):
        raise ValueError('Warmup allocation or release differs')
    spec = assignment.read(allocation/'SPEC.json')
    profile = spec['profile']
    pbs = profile['pbs']
    search = root/'independent-search'
    plan_path = Path(pbs['offline_plan']['path'])
    if (spec['token'] != allocation.name or profile['host_id'] != host
            or Path(pbs['independent_root']) != search or plan_path.parent != root/'offline-plans'):
        raise ValueError('Warmup package scope differs')
    plan = assignment.read(plan_path)
    digest = hashlib.sha256(assignment.encode(plan)).hexdigest()
    if plan_path.name != digest+'.json' or pbs['offline_plan']['sha256'] != digest:
        raise ValueError('Warmup PLAN identity differs')

    sys.path.insert(0, str(code/'src'))
    from trottertracks import rpe_controller_context as context
    from trottertracks.rpe_pbs_offline import fixed_validation_repositories, input_environment

    settings = plan['settings']
    pinned = Path(settings['code_root']).resolve()
    fixed = pinned if search.is_relative_to(pinned) else search
    context.bind(fixed, source)
    parts = []
    for package in plan['packages']:
        name = package['id']
        if Path(name).name != name:
            raise ValueError('Invalid warmup package')
        part = search/'parts'/name
        try:
            block = assignment.read(part/'BLOCK_STATUS.json')
        except FileNotFoundError:
            continue
        if block.get('host_id') == host and block.get('status') == 'RUNNING':
            parts.append(part)
    if len(parts) != 1:
        return dict(status='NO_SINGLE_RUNNING_PART')
    part, = parts
    round_spec = assignment.read(part/'ROUND.json')
    hchain = round_spec.get('hchain')
    if hchain:
        from trottertracks.rpe_hchain_scope import fixed_plan

        fixed_plan(hchain)
        warmed = warm_history_files(history_files(part, hchain))
        return dict(status='WARMED', part=part.name, history_bytes=warmed)

    from trottertracks.rpe_method_optimizer import load_catalog_cached

    problem = assignment.read(part/'PROBLEM.json')
    if not problem.get('evidence', {}).get('saved_catalog_inputs'):
        return dict(status='NO_SAVED_CATALOG', part=part.name)
    environment = input_environment([pinned, fixed, *fixed_validation_repositories(plan), code])
    os.environ['RPE_PBS_FIXED_PATH_MAP'] = json.dumps(settings.get('path_map', {}))
    if 'GIT_ALTERNATE_OBJECT_DIRECTORIES' in environment:
        os.environ['GIT_ALTERNATE_OBJECT_DIRECTORIES'] = environment['GIT_ALTERNATE_OBJECT_DIRECTORIES']
    # This is the ordinary catalog cache, with its own content key and atomic
    # publication. A controller seeing a miss still rebuilds normally.
    load_catalog_cached(fixed, problem, part/'preparation/saved-catalog')
    report = dict(status='WARMED', part=part.name, catalog=True)
    if (ledger_path(part, write=False)).is_file():
        os.environ['GIT_NO_LAZY_FETCH'] = '1'
        report['route_inputs_warmed'] = warm_width_route_inputs(fixed, part)
    return report


if __name__ == '__main__':
    directory, job, host, source = sys.argv[1:]
    os.nice(10)
    print(json.dumps(warmup(Path(directory), job, host, source)))
