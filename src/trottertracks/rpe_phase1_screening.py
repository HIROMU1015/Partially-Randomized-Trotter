"""Select the next independent phase-one checks, never high precision MSE."""
from collections import Counter, defaultdict
from copy import deepcopy
import hashlib
from pathlib import Path

from .rpe_df_closure_screening import confirmation_rounds, recorded_closure
from .rpe_hchain_determination import digest
from .rpe_large_shot_bounds import supports
from .rpe_phase2_candidate_reduction import PASS, FAIL, classify, order_key, price_discriminants
from .rpe_phase2_decision import allocation_id
from .rpe_phase2_risk import VERSION
from .rpe_phase2_terminal_bound import VERSION as TERMINAL
from .rpe_price_policy import fraction


KINDS = ('TERMINAL', 'STRICT_CLOSURE', 'PRICE')
WORKER = 'scripts/run_rpe_phase1_screen_worker.py'
PRICE_WORKER = 'scripts/run_rpe_phase1_price_worker.py'


def worker_files(root, kinds=KINDS):
    from .rpe_hchain_mapper import H4_SIGNAL_ADAPTER_FILES
    names = [WORKER, 'scripts/rpe_hchain_q3.py']
    modules = ['rpe_phase2_risk', 'rpe_phase2_decision', 'rpe_hchain_determination', 'rpe_price_policy',
               'rpe_q3_evaluation', 'rpe_preparation_artifacts']
    if 'TERMINAL' in kinds:
        names.append('scripts/run_rpe_phase2_resolution.py')
        modules.extend(['rpe_phase2_terminal_bound','rpe_phase2_risk_v2','rpe_large_shot_bounds'])
    if 'STRICT_CLOSURE' in kinds or 'PRICE' in kinds:
        names.extend(['scripts/run_rpe_hchain_preparation.py','scripts/run_rpe_hchain_phase2_worker.py'])
        modules.extend(['rpe_hchain_mapper','rpe_hchain_signal','rpe_hchain_signal_startup'])
    if 'STRICT_CLOSURE' in kinds:
        names.extend(['scripts/run_rpe_phase2_raw_closure.py', *H4_SIGNAL_ADAPTER_FILES])
        modules.extend(['rpe_phase2_closure','rpe_df_closure_screening','rpe_hchain_signal_primitives'])
    if 'PRICE' in kinds:
        modules.append('rpe_hchain_price_lowering')
        # A continued profile may still pin a pre-fix release.
        if (Path(root) / PRICE_WORKER).is_file():
            names.append(PRICE_WORKER)
    names.extend('src/trottertracks/' + name + '.py' for name in modules)
    return {name: hashlib.sha256((Path(root) / name).read_bytes()).hexdigest() for name in names}


def validate_settings(settings, option, root):
    optional = {'parallel_terminal', 'parallel_cost', 'fixed_r_model', 'p4_mode', 'p4_min_affected'}
    if (not root or not settings or settings.get('shadow_determination')
            or not isinstance(option, dict)
            or set(option) - optional != {'plan_sha256','risk_view','actions','budget'}
            or option.get('p4_mode', 'LEGACY') not in ('LEGACY', 'DEFER', 'IMPACT')
            or ('p4_min_affected' in option or option.get('p4_mode') == 'IMPACT') and (
                option.get('p4_mode') != 'IMPACT' or type(option.get('p4_min_affected')) is not int
                or option['p4_min_affected'] < 1)
            or type(option.get('parallel_terminal', False)) is not bool
            or type(option.get('parallel_cost', False)) is not bool
            or option['plan_sha256'] != settings['plan']['sha256']
            or not Path(option['risk_view']).is_absolute()
            or not isinstance(option['actions'], list) or not option['actions']
            or option.get('parallel_terminal') and 'TERMINAL' not in option['actions']
            or option.get('parallel_cost') and not {'PRICE', 'STRICT_CLOSURE'}.intersection(option['actions'])
            or set(option['actions']) - set(KINDS)
            or option['budget'] != 'UNLIMITED' and not (
                type(option['budget']) is int and option['budget'] > 0)):
        raise ValueError('Invalid independent phase-one screening settings')
    if 'fixed_r_model' in option:
        model = option['fixed_r_model']
        if (not isinstance(model,dict) or set(model) - {'calibration_sha256'} != {'directory','final_sha256','groups'}
                or 'calibration_sha256' in model and (not isinstance(model['calibration_sha256'],str)
                                                        or len(model['calibration_sha256']) != 64)
                or not isinstance(model['directory'],str) or not Path(model['directory']).is_absolute()
                or not isinstance(model['final_sha256'],str) or len(model['final_sha256']) != 64
                or not isinstance(model['groups'],list) or not model['groups']
                or not all(isinstance(k,str) for k in model['groups'])
                or option.get('p4_mode') not in ('DEFER','IMPACT')):
            raise ValueError('Expected a pinned fixed-R validation and explicit phase-one price mode')


def configure(selected, settings, option, root, commit):
    """Only a new independent profile explicitly requesting screening gets a route."""
    validate_settings(settings, option, root)
    from .rpe_phase2_decision import policy_for
    risk = policy_for('', {})['risk_source']
    source = settings['provider_source']['commit']
    rules = selected['preparation_profiles']
    base, = [r for r in rules if r['provider'] == 'HCHAIN_SCOPED' and r['stage'] == 'compile'
             and (not r.get('source_commit') or r['source_commit'] == source)]
    if any(r['provider'] == 'HCHAIN_DETERMINATION' and r['stage'] == 'determination' for r in rules):
        raise ValueError('Ambiguous independent determination profile')
    profile = deepcopy(base['profile'])
    profile.setdefault('preparation_sources', {})[risk] = option['risk_view']
    profile.update(preparation_adapter_root=str(root), task_cpu_count=1,
                   preparation_adapter_manifest=dict(commit=commit, files=worker_files(root)))
    rules.append(dict(stage='determination', provider='HCHAIN_DETERMINATION',
                      source_commit=source, profile=profile))
    settings['phase1_screening'] = deepcopy(option)


def enable_local_determination(distributed):
    # The worker route and the scheduler's stage list must agree. An absent
    # list already allows all stages. Leave provider/request placement intact.
    caps = (distributed.get('host_stage_capabilities') or {}).get('local')
    if caps is not None and 'determination' not in caps:
        distributed['host_stage_capabilities']['local'] = [*caps, 'determination']


def compatible_screening(before, after):
    # An explicit controller update may add a comparison layer once. Original
    # actions, worker, budget, plan and all earlier comparison inputs stay pinned.
    if before is None:
        return True
    extra = set(after) - set(before)
    return (extra <= {'fixed_r_model', 'p4_mode', 'p4_min_affected'}
            and all(k in after and after[k] == value for k, value in before.items()))


def migrate_screening(previous, current):
    """Only add the requested route. Never replace an earlier policy or worker."""
    before, after = previous['hchain'], current['hchain']
    option = after['phase1_screening']
    if (before.get('shadow_determination') or before['plan']['sha256'] != option['plan_sha256']
            or not compatible_screening(before.get('phase1_screening'), option)):
        raise ValueError('Incompatible continued screening policy')
    before['phase1_screening'] = deepcopy(option)
    enable_local_determination(previous['executor']['distributed'])
    def profiles(spec):
        dist = spec['executor']['distributed']
        return dist['local_worker'], dist['preparation_profiles']['local']
    for old, new in zip(profiles(previous), profiles(current), strict=True):
        def routes(profile):
            return [r for r in profile['preparation_profiles'] if r['stage'] == 'determination'
                    and r['provider'] == 'HCHAIN_DETERMINATION']
        rule, = routes(new)
        existing = routes(old)
        if not existing:
            old['preparation_profiles'].append(deepcopy(rule))
        elif existing != [rule]:
            raise ValueError('Incompatible continued screening worker')


def check_action(a, kind, **fields):
    spec = dict(kind=kind, phase=1, allocation=a['allocation'], configuration_id=a['configuration_id'],
                N_X=a['N_X'], N_Y=a['N_Y'], evaluator=VERSION, **fields)
    return dict(spec, id=digest(spec))


def terminal_failed(proof, status, upper, threshold):
    """Use the same strict comparison for independent checks and grid selection."""
    lower = fraction(proof['lower'])
    if (status != 'INCONCLUSIVE' or proof['terminal_version'] != TERMINAL
            or not 0 <= lower <= fraction(upper)):
        raise ValueError('Terminal result inconsistent with Q3')
    return lower > threshold


def plan_checks(cases, rows, prices, completed, *, actions, paths, threshold,
                model=None, p4_mode='LEGACY', p4_min_affected=None, price_cohorts=None, cohort=None, ceilings=None):
    """Rebuild decisions from accepted observations. Prices never change MSE."""
    scoped, allocations, pending, closure = {}, [], {}, {}
    terminal, measured = {}, {}
    for action, receipt in completed:
        if action['kind'] == 'TERMINAL':
            terminal[action['allocation']] = receipt
        elif action['kind'] == 'STRICT_CLOSURE':
            expected = dict(zip(action['rounds'], action['physical_rounds'], strict=True))
            if {m: item['physical_id'] for m, item in receipt['rounds'].items()} != expected:
                raise ValueError('Different strict closure rounds')
            for item in receipt['rounds'].values():
                pid = item['physical_id']
                status = recorded_closure(item)['status']
                if status == 'UNMEASURED' or measured.setdefault(pid, status) != status:
                    raise ValueError('Conflicting or incomplete strict closure')
    seen = set()
    for row in rows:
        cid = row['configuration_id']
        if cid not in cases:
            continue
        case = cases[cid]
        horizon = case.get('M', len(case['rounds']) - 1)
        pids = [cell['id'] for cell in case['rounds']]
        if len(pids) != horizon + 1:
            raise ValueError('Inconsistent determination schedule')
        scoped[cid] = dict(method=case['method'], rounds=pids, M=horizon)
        if cohort:
            scoped[cid]['cohort'] = cohort(case)
        needed = confirmation_rounds(horizon, row.get('signal_closure') or {},
                                     row.get('closure_screening_rounds') or {})
        pending[cid] = [str(m) for m, pid in enumerate(pids) if str(m) in needed and pid not in measured]
        if any(pid in measured and measured[pid] != 'WITHIN_STRICT_TOLERANCE' for pid in pids):
            closure[cid] = 'FAIL'
        elif not pending[cid]:
            closure[cid] = 'PASS'
        for a in row.get('allocations') or ():
            status = a['status']
            if status not in (PASS, 'INCONCLUSIVE'):
                continue
            aid = allocation_id(dict(a, configuration_id=cid))
            if (aid in seen or a['N_X'] != a['N_Y'] or len(a['N_X']) != horizon + 1
                    or any(type(n) is not int or n <= 0 for n in a['N_X'])):
                raise ValueError('Duplicate or mismatched scoped allocation')
            seen.add(aid)
            proof = terminal.get(aid)
            if proof and terminal_failed(proof, status, a['MSE_upper'], threshold):
                status = FAIL
            allocations.append(dict(configuration_id=cid, allocation=aid, mse=status, N_X=a['N_X'],
                                    N_Y=a['N_Y'], registered=a.get('cost'), job=a.get('job')))
    direct = {k: p if p['stage'] == 'P4' else dict(stage='P1', point=p.get('point'))
              for k, p in prices.items()}
    result = classify(allocations, scoped, direct, closure, ceilings=ceilings)
    if model:
        from .rpe_phase1_model import narrow
        narrow(result, {cid: cases[cid] for cid in scoped}, direct, closure, model)
    candidates = defaultdict(list)
    heads = {}
    for a in result['details'].values():
        if a['cost']['point'] is None and a['registered'] is not None:
            a['cost']['point'] = fraction(a['registered'])
        if a['reason'] == 'STRICT_MSE_FAIL':
            a['reason'] = 'TERMINAL_MSE_FAIL'
        if a['reason'] != 'ACTIVE':
            continue
        cid = a['configuration_id']
        if a['mse'] == PASS:
            candidates[a['cohort']].append(a)
        elif cid not in heads or (sum(a['N_X']), order_key(a)) < (sum(heads[cid]['N_X']), order_key(heads[cid])):
            heads[cid] = a

    jobs, reserved = [], set()
    def add(a, kind, **fields):
        if kind not in actions or not a['job'] or len(a['N_X']) > 13:
            return
        jobs.append((a['cohort'], check_action(a, kind, **fields)))

    # First acquire a ceiling, one promising PASS per comparison group.
    for cohort, group in sorted(candidates.items()):
        for a in sorted(group, key=order_key):
            cid = a['configuration_id']
            ids = scoped[cid]['rounds']
            if scoped[cid]['M'] > 12:
                continue
            if pending[cid]:
                rounds = [m for m in pending[cid] if ids[int(m)] not in reserved]
                physical = [ids[int(m)] for m in rounds]
                if rounds and 'STRICT_CLOSURE' in actions and a['job']:
                    add(a, 'STRICT_CLOSURE', rounds=rounds, physical_rounds=physical)
                    reserved.update(physical)
                    break
            elif p4_mode == 'LEGACY' and a['cost']['missing'] and paths >= 8 and scoped[cid]['method'] == 'PR_DF':
                # Do not reserve a shared cell on behalf of a still-open cohort.
                if price_cohorts is not None and cohort not in price_cohorts:
                    continue  # A later PASS may still need strict closure.
                if 'PRICE' in actions and a['job']:
                    missing = a['cost']['missing']
                    if cohort in result['incumbents']:
                        # Re-evaluate after the largest remaining term, before
                        # filling the rest of a potentially dominated challenger.
                        def contribution(pid):
                            return sum(n * fraction(direct.get((p, axis), {}).get('point') or 0)
                                       for p, n in zip(ids, a['N_X']) if p == pid for axis in 'XY')
                        missing = [max(missing, key=contribution)]
                    for pid in missing:
                        if pid not in reserved:
                            add(a, 'PRICE', stage='P4', physical_id=pid)
                            reserved.add(pid)
                    break

    # A competing cell is useful when its estimated contribution alone
    # could close the remaining gap. This is only a priority test.
    if p4_mode != 'DEFER' and 'PRICE' in actions and paths >= 8:
        impacts = price_discriminants(result, scoped, direct)
        for pid in sorted(impacts, key=lambda p: (-impacts[p]['count'], p)):
            if p4_mode == 'IMPACT' and impacts[pid]['count'] < p4_min_affected:
                continue
            if pid not in reserved:
                for aid in impacts[pid]['affected']:
                    a = result['details'][aid]
                    if price_cohorts is not None and a['cohort'] not in price_cohorts:
                        continue
                    if a['job'] and len(a['N_X']) <= 13 and scoped[a['configuration_id']]['method'] == 'PR_DF':
                        add(a, 'PRICE', stage='P4', physical_id=pid)
                        reserved.add(pid)
                        break
    for a in sorted(heads.values(), key=order_key):
        n = a['N_X'][-1]
        if (a['allocation'] not in terminal and len(a['N_X']) <= 13
                and supports([dict(N_X=n, N_Y=n)])):
            add(a, 'TERMINAL', terminal_version=TERMINAL)
        elif a['allocation'] not in terminal:
            a['reason'] = 'TERMINAL_UNSUPPORTED'
    counts = defaultdict(Counter)
    for a in result['details'].values():
        if a['reason'] == 'ACTIVE':
            if a['mse'] == PASS:
                a['reason'] = ('CLOSURE_PENDING' if pending[a['configuration_id']] else
                               'DIRECT_PRICE_PENDING' if a['cost']['missing'] else 'DIRECT_INTERVAL_OVERLAP')
            elif a is not heads[a['configuration_id']]:
                a['reason'] = 'DEFERRED'
            else:
                a['reason'] = 'UNRESOLVED' if a['allocation'] in terminal else 'PENDING'
        counts[a['cohort']][a['reason']] += 1
    return jobs, result, dict(counts)
