"""Reuse reconciled H-chain predecessor inputs and Q3 in the common controller."""
import hashlib
from collections import Counter
from contextlib import closing
from functools import lru_cache
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import sqlite3
import subprocess
import sys
import time

from rpe_hchain_q3 import METHOD_LABELS, Q3HistoryInputCache, prepared_route, request_inputs
from trottertracks import rpe_method_optimizer as optimizer


def method_cost_incumbents(root, settings, plan, problem, methods, *, ended=False):
    """Use explicitly selected, adopted Q3 PASS results as cost ceilings.

    ended: the owning package is a verified ended predecessor; read its
    ledger immutably, without creating SQLite side files in that package.
    """
    jobs = settings.get('method_cost_incumbent_jobs', [])
    if not isinstance(jobs, list) or any(not isinstance(job, str) or not job for job in jobs):
        raise ValueError('method_cost_incumbent_jobs must list Q3 job directories')
    if not jobs:
        return {}

    from trottertracks.rpe_accepted_history import accepted_summary
    from trottertracks.rpe_q3_store import digest
    from trottertracks.rpe_scaled_shots import settings as shot_settings

    policy = shot_settings(problem['search']['scaled_shots'])
    if policy.get('adaptive_boundaries'):
        raise ValueError('Saved method cost ceilings require the common scaled-shot evaluator')
    threshold = optimizer.tau(problem)
    incumbents = {}
    for locator in jobs:
        job = (Path(root) / locator).resolve()
        method = job.parent.name
        try:
            if job.parent.parent.name != 'jobs' or method not in METHOD_LABELS:
                raise ValueError('Expected a saved Q3 job directory')
            if method not in methods:
                continue
            parent = job.parents[2]
            request = json.loads((job / 'REQUEST.json').read_bytes())
            if (request['method'], request['request_id']) != (method, job.name):
                raise ValueError('Q3 request identity differs')
            if ended:
                from rpe_hchain_preparation_reuse import read_ended_pbs_queue
                ledger = read_ended_pbs_queue(parent / 'distributed/QUEUE.sqlite3')
            else:
                ledger = closing(sqlite3.connect((parent / 'distributed/QUEUE.sqlite3').as_uri() + '?mode=ro',
                                                 uri=True, timeout=2))
            with ledger as db:
                adopted = db.execute(
                    """SELECT 1 FROM jobs WHERE job_id=? AND method=? AND request_sha256=?
                       AND state='ACCEPTED' AND adopted_epoch IS NOT NULL AND attempt_id IS NOT NULL
                       AND completion_sha256 IS NOT NULL AND json_extract(detail,'$.outcome_status')=?""",
                    (job.name, method, digest(request), optimizer.PASS)).fetchone()
            if not adopted:
                raise ValueError('Q3 request has no matching adopted PASS')

            route = request['route']
            if route['binding'] != plan['binding']:
                raise ValueError('Hamiltonian or state binding differs')
            _, _, _, h, target, _, identity = request_inputs(
                dict(request, hchain_input_cache=str(parent / 'distributed/artifacts')),
                expected_compiler=plan['compiler'])
            if h != float(optimizer.frac(plan['scope']['h'])) or target != plan['target'] or identity['M'] not in policy['M']:
                raise ValueError('Q3 base time, target or requested horizon differs')
            if (job / 'OUTCOME.json').is_file():
                result, _ = optimizer.job_outcome(job)
                if (result.get('request_id'), result.get('route'), result.get('identity')) != (
                        job.name, route['kind'], identity) or result.get('artificial'):
                    raise ValueError('Q3 outcome identity differs')
            else:
                result = accepted_summary(job, request=request, root=root)
            if (not result or result['status'] != optimizer.PASS
                    or not 0 <= optimizer.frac(result['MSE_lower']) <= optimizer.frac(result['MSE_upper']) <= threshold):
                raise ValueError('Saved MSE bounds do not establish a PASS')
            cost = optimizer.frac(request['cost'])
        except (OSError, KeyError, ValueError, TypeError, ArithmeticError, sqlite3.Error) as error:
            raise ValueError(f'Invalid method cost incumbent {job}: {error}') from error
        if method not in incumbents or cost < incumbents[method]['cost']:
            incumbents[method] = dict(job=str(job), M=identity['M'], cost=cost,
                                      configuration_id=identity['configuration_id'])
            if method == 'PR_DF' and settings.get('adaptive_kappa') is True:
                incumbents[method]['retain_adaptive_frontier'] = True
    return incumbents



def merge_cost_hints(incumbents, hints, root, settings, plan, problem, methods, *, ended=False):
    """Lower method ceilings only with hints that pass the exact adopted-result gate.

    A missing archived input or stale optional hint is not adopted and does
    not stop the local package. Returns the number of adopted hints.
    """
    if not hints:
        return 0
    from trottertracks.rpe_scaled_shots import settings as shot_settings
    if len(shot_settings(problem['search']['scaled_shots'])['M']) != 1:
        return 0  # Never compare prices at different horizons.
    adopted = 0
    for hint in hints:
        try:
            peer = method_cost_incumbents(root, dict(settings,method_cost_incumbent_jobs=[hint]),
                                          plan,problem,methods,ended=ended)
        except (OSError,ValueError,KeyError,TypeError,ArithmeticError,sqlite3.Error,subprocess.SubprocessError):
            continue
        adopted += bool(peer)
        for method, row in peer.items():
            if method not in incumbents or row['cost'] < incumbents[method]['cost']:
                incumbents[method] = row
    return adopted


def method_cost_incumbents_with_peers(root, settings, plan, problem, methods):
    """Optional same-RUN peer hints use the existing exact adopted-result gate.

    Explicitly configured incumbents retain their strict behavior.
    """
    incumbents = method_cost_incumbents(root, settings, plan, problem, methods)
    hints = settings.get('offline_peer_cost_incumbent_jobs', [])
    if not isinstance(hints,list):
        raise ValueError('Invalid peer cost hint list')
    merge_cost_hints(incumbents, hints, root, settings, plan, problem, methods)
    return incumbents


def predecessor_cost_hints(parts, methods):
    """Cheapest adopted PASS job per method of each ended predecessor package.

    The successor's declared Q3 ancestry covers every started package of the
    earlier RUNs, including other packages. Only the read-only ended ledger is
    opened here; each hint must still pass the exact adopted-result gate.
    """
    from rpe_hchain_preparation_reuse import read_ended_pbs_queue
    from rpe_pbs_file_assignment import adopted_cost_jobs
    hints = []
    for part in parts:
        try:
            with read_ended_pbs_queue(Path(part)/'distributed/QUEUE.sqlite3') as db:
                jobs = adopted_cost_jobs(db, set(methods))
        except (OSError, ValueError, sqlite3.Error):
            continue
        hints.extend(str(Path(part)/'jobs'/method/job) for method, job in sorted(jobs.items()))
    return hints

def summary_continuation(settings):
    """New explicitly selected continuation; old PBS metadata-only stays fixed."""
    return (settings.get('legacy') or {}).get('reuse_accepted_summary') is True


def verify_summary_predecessors(settings, cases):
    """Ownership, not raw scientific evidence, remains a continuation condition.

    Independent packages can own future candidates after the central driver
    exits. Use only the existing local session/harvest/partition records.
    """
    if not summary_continuation(settings): return
    from trottertracks.rpe_pbs_state import read_pbs_state
    from trottertracks.rpe_q3_recovery import unsettled_coverage
    selected = {case['id'] for case in cases}
    for location in settings['legacy'].get('predecessor_run_dirs', []):
        parent = Path(location).resolve()
        partition = json.loads((parent/'PBS_PARTITION_STATUS.json').read_bytes())
        relevant = {p['id'] for p in partition['parts'] if selected.intersection(p['case_ids'])}
        if not relevant: continue
        launch = json.loads((parent/'LAUNCH.json').read_bytes())
        ended = json.loads((parent/'EXIT.json').read_bytes()) if (parent/'EXIT.json').is_file() else {}
        state = read_pbs_state(parent/'distributed/pbs/STATE.json')
        allocations = state.get('allocations', {})
        if (not launch.get('invocation_id') or launch['invocation_id'] != ended.get('invocation_id')
                or not allocations or any(row.get('status') != 'F' or row.get('harvested') is not True
                                         for row in allocations.values())):
            raise ValueError('Previous independent exploration ownership not settled: '+str(parent))
        packages = [p for p in partition['packages'] if relevant.intersection(p['members'])]
        for package in packages:
            coverage = partition['coverage'].get(package['id'])
            if not coverage or not isinstance(coverage.get('counts'), dict):
                raise ValueError('Previous independent package has no final ownership inventory: '+package['id'])
            # A final harvest may have stopped before scientific completion;
            # only unresolved attempts, rather than unevaluated rows, forbid
            # moving the scope to a new owner.
            if unsettled_coverage(coverage):
                raise ValueError('Previous independent package has unresolved attempts: '+package['id'])


def checked(settings, plan, *, verify_files=False, metadata_only=False, receipt_plan=None, cache_path=None):
    if "legacy" not in settings:
        return None
    fixed = settings["legacy"]
    summary = summary_continuation(settings)
    if summary and fixed.get("controller_metadata_only"):
        raise ValueError("Choose accepted summary continuation or the fixed PBS metadata-only mode")
    metadata_only = metadata_only or summary
    root = Path(fixed["directory"]).resolve()
    raw = (root / "LEGACY.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != fixed["sha256"]:
        raise ValueError("Legacy H-chain handoff changed")
    history = json.loads(raw, parse_int=optimizer._outcome_int)
    if (history["schema"] != "RPE_HCHAIN_LEGACY_V1" or history["owner"] != plan["owner"]
            or history["plan_sha256"] != settings["plan"]["sha256"]):
        raise ValueError("Legacy H-chain handoff belongs to another fixed scope")
    if verify_files:
        # The PBS-only controller needs the fixed Q3 request and its bundled
        # candidate inputs. Large preparation/raw result files stay at the
        # compute site, where the normal child performs the full verification.
        needed = ({name for files in history["cases"].values() for name in files.values()} |
                  {folder + "/REQUEST.json" for folder in history["jobs"]} |
                  {"PLAN.json", "PURE_RTE_COST_SCREEN.json"}) if metadata_only else None
        summary_cases, summary_jobs = None, None
        if summary:
            # Original computation receipts and individual source artifacts are
            # not inputs to the selector. Retain exact prepared packet groups
            # and the requests that are available for scientific identity checks.
            # Missing packets are candidate-local, not a reason to stop others.
            summary_cases = {cid:files for cid,files in history['cases'].items()
                             if all((root/name).is_file() for name in files.values())}
            summary_jobs = [folder for folder in history['jobs'] if (root/folder/'REQUEST.json').is_file()]
            needed = ({name for files in summary_cases.values() for name in files.values()} |
                      {folder+'/REQUEST.json' for folder in summary_jobs} | {'PLAN.json'})
            if (root/'PURE_RTE_COST_SCREEN.json').is_file(): needed.add('PURE_RTE_COST_SCREEN.json')
        allowed_receipts = receipt_names(receipt_plan) if receipt_plan is not None else None
        verified = set()
        # Disposable run-local cache, never part of the legacy evidence.
        # Bind it to the fixed manifest and root; rehash any changed identity.
        cache_path = Path(cache_path) if cache_path is not None else None
        cache_binding = dict(root=str(root), manifest_sha256=fixed["sha256"])
        cached = {}
        if cache_path is not None:
            try:
                old = json.loads(cache_path.read_bytes())
                if old.get("binding")==cache_binding and isinstance(old.get("files"),dict):
                    cached = old["files"]
            except (OSError,ValueError,AttributeError):
                pass
        updated = {}

        def verify(name,*,request_identity=False):
            if name in verified:return updated.get(name,{}).get('configuration_id')
            expected = history["files"][name]
            relative = PurePosixPath(name)
            path = root / relative
            if (relative.is_absolute() or ".." in relative.parts or path.is_symlink()
                    or not path.resolve().is_relative_to(root)):
                raise ValueError(f"Legacy H-chain evidence changed: {name}")
            row = _checked_legacy_file(path, expected, cached.get(name), request_identity=request_identity)
            if row is None:
                raise ValueError(f"Legacy H-chain evidence changed: {name}")
            if time.time_ns()-max(row['identity'][-2:]) >= 1_000_000_000:
                updated[name] = row
            verified.add(name)
            return row.get('configuration_id')

        selected_jobs = None
        if receipt_plan is not None:
            selected = {case["id"] for case in receipt_plan["cases"]}
            all_case_files = {name for files in history["cases"].values() for name in files.values()}
            selected_case_files = {name for cid, files in history["cases"].items()
                                   if cid in selected for name in files.values()}
            # V1 legacy manifests have no folder->case index. Hash each small
            # REQUEST to bind that mapping, but avoid all unselected raw
            # results and candidate packets. The full inventory and all
            # charges are still checked below, independent of the block.
            selected_jobs = []
            all_jobs = set(history["jobs"])
            for folder in (summary_jobs if summary else history["jobs"]):
                name = folder + "/REQUEST.json"
                if verify(name,request_identity=True) in selected:
                    selected_jobs.append(folder)
            selected_job_set = set(selected_jobs)

        def required(name):
            if needed is not None and name not in needed:return False
            if allowed_receipts is None:return True
            if name.startswith(('signals/','prices/')):
                return name in allowed_receipts
            if name in all_case_files:
                return name in selected_case_files
            folder = str(PurePosixPath(name).parent)
            if folder in all_jobs:
                return folder in selected_job_set
            return True

        for name in history["files"]:
            if required(name):verify(name)
        for name in history["files"]:
            if not metadata_only and required(name) and name.startswith("prices/") and name.endswith(".json"):
                receipt = json.loads((root / name).read_bytes())["events"]
                if isinstance(receipt, dict):
                    sidecar = str(Path(name).with_suffix(".events.json.xz"))
                    if history["files"].get(sidecar) != receipt["sha256"]:
                        raise ValueError(f"Legacy event archive differs: {name}")
        candidate_ids = {case["id"] for case in plan["cases"]}
        charges = (*history["records"], *history["holds"])
        identities = {(row["configuration_id"], tuple(row["N_X"]), tuple(row["N_Y"])) for row in charges}
        if (len(identities) != len(charges) or any(row[0] not in candidate_ids for row in identities)
                or sum(q3_charge(row) for row in charges) != sum(history["spent"].values())):
            raise ValueError("Legacy H-chain Q3 charge inventory is inconsistent")
        from trottertracks.rpe_q3_recovery import UNCERTAIN_LAUNCH, legacy_retryable
        # These holds belong to the already reconciled, hash-pinned history
        # and their previous charges are included above. Do not edit LEGACY.
        history = dict(history, holds=[dict(row, technical_recovery=True, legacy_terminal=row.get('reason') != UNCERTAIN_LAUNCH)
            if legacy_retryable(row) else row for row in history['holds']])
        if cache_path is not None and updated != cached:
            # One owning package/controller writes this disposable cache.
            # Failure to cache never invalidates otherwise verified evidence.
            try:
                from trottertracks.rpe_q3_worker import atomic
                atomic(cache_path,dict(binding=cache_binding,files=updated))
            except OSError:
                pass
        if summary:
            for record in history['records']:
                if (record.get('status') not in (optimizer.PASS, optimizer.FAIL, 'INCONCLUSIVE')
                        or record.get('MSE_lower') is None or record.get('MSE_upper') is None):
                    raise ValueError('Legacy accepted summary contains an unresolved or incomplete result')
                for vector in (record['N_X'],record['N_Y']):
                    if len(vector) != plan['scope']['M']+1 or any(type(n) is not int or n<1 for n in vector):
                        raise ValueError('Legacy accepted summary allocation differs from fixed PLAN')
            history = dict(history, cases=summary_cases, jobs=summary_jobs,
                           summary_unavailable_cases=sorted(set(history['cases'])-set(summary_cases)),
                           accepted_summary_continuation=True)
        if selected_jobs is not None:
            history = dict(history, jobs=selected_jobs)
    return root, history


def _identity(path):
    info = path.stat()
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def _read_digest(path, identity):
    with path.open('rb') as stream:
        value = hashlib.file_digest(stream, 'sha256').hexdigest()
    if _identity(path) != identity:
        raise ValueError('Legacy evidence changed during hash verification: '+str(path))
    return value


_verified_digest = lru_cache(maxsize=16384)(_read_digest)


def _checked_legacy_file(path, expected, prior=None, *, request_identity=False):
    """Recheck a link-count/ctime-only race without accepting changed bytes."""
    prior = prior if isinstance(prior, dict) else {}
    for _ in range(3):
        identity = _identity(path)
        row = dict(identity=list(identity), sha256=expected)
        stable = time.time_ns()-max(identity[-2:]) >= 1_000_000_000
        trusted = stable and all(prior.get(k)==v for k,v in row.items())
        try:
            if request_identity:
                if trusted and isinstance(prior.get('configuration_id'), str):
                    row['configuration_id'] = prior['configuration_id']
                else:
                    raw = path.read_bytes()
                    if hashlib.sha256(raw).hexdigest() != expected:
                        return None
                    row['configuration_id'] = json.loads(raw)['configuration_id']
            elif not trusted:
                if digest(path) != expected:
                    return None
        except ValueError:
            after = _identity(path)
            if after[:4] != identity[:4] or after == identity:
                raise
            continue
        after = _identity(path)
        if after == identity:
            return row
        if after[:4] != identity[:4]:
            break
        # Creating another hardlink changes only ctime. Retry under the new
        # identity and rehash the exact expected bytes, never trust old ctime.
    raise ValueError('Legacy evidence changed during hash verification: '+str(path))


def digest(path):
    path = Path(path)
    identity = _identity(path)
    # A freshly written file can have the same stat timestamp after another
    # write on a coarse-grained filesystem. Only cache stable old identities.
    if time.time_ns()-max(identity[-2:]) < 1_000_000_000:
        return _read_digest(path, identity)
    return _verified_digest(path, identity)


def receipt_names(plan):
    """Exact selected receipt closure, including the shared price design leaves."""
    from run_rpe_hchain_preparation import planned_inputs
    allowed = {f"signals/{cid}.json" for cid in planned_inputs(plan, "signal")}
    for stage in ("compile", "audit"):
        for cid, cell in planned_inputs(plan, stage).items():
            for index in range(plan["scope"]["price_paths"] if cell["method"] == "PR" else 1):
                allowed.add(f"prices/{cid}-{index}.json")
                allowed.add(f"prices/{cid}-{index}.events.json.xz")
    return allowed


def restore_receipts(run, legacy, *, plan=None, available_only=False, cache_path=None):
    root, history = legacy
    allowed = receipt_names(plan) if plan is not None else None
    # The same RUN keeps its existing installed receipts. Cache only exact
    # source/target byte checks, bound to their paths and expected hashes.
    cache_path=Path(cache_path) if cache_path is not None else None
    cached={};updated={}
    if cache_path is not None:
        try:
            saved=json.loads(cache_path.read_bytes())
            if saved.get('root')==str(root) and isinstance(saved.get('files'),dict):
                cached=saved['files']
        except (OSError,ValueError,AttributeError):
            pass

    def verify_file(path,name,expected,kind):
        if path.is_symlink():
            return False
        key=kind+':'+name
        row=_checked_legacy_file(path,expected,cached.get(key))
        if row is None:
            return False
        if time.time_ns()-max(row['identity'][-2:])>=1_000_000_000:
            updated[key]=row
        return True
    for name, expected in history["files"].items():
        if not name.startswith(("signals/", "prices/")) or (allowed is not None and name not in allowed):
            continue
        source = root / name
        if available_only:
            # A missing old receipt is not evidence corruption. Do not copy a
            # half-available price/sidecar pair or an unverified receipt.
            if not source.is_file(): continue
            if name.startswith('prices/'):
                if name.endswith('.events.json.xz'):
                    receipt = source.with_name(source.name.removesuffix('.events.json.xz')+'.json')
                    if not receipt.is_file(): continue
                elif name.endswith('.json'):
                    sidecar = str(Path(name).with_suffix('.events.json.xz'))
                    if sidecar in history['files'] and not (root/sidecar).is_file(): continue
            if not verify_file(source,name,expected,'source'):
                raise ValueError('Available legacy receipt differs: '+name)
        target = run / name
        target.parent.mkdir(exist_ok=True)
        if not target.exists():
            try:
                os.link(source, target)
            except OSError:
                shutil.copyfile(source, target)
        if target.is_symlink() or (not target.samefile(source) and not verify_file(target,name,expected,'target')):
            raise ValueError(f"Run already has different saved H-chain evidence: {name}")
    if cache_path is not None and updated!=cached:
        try:
            from trottertracks.rpe_q3_worker import atomic
            atomic(cache_path,dict(root=str(root),files=updated))
        except OSError:
            pass


def install(plan, legacy, rows, routes, expected, *, input_cache=None):
    root, history = legacy
    inputs = Q3HistoryInputCache() if input_cache is None else input_cache
    # Index once: large H6 continuations contain thousands of launches.
    by_case = {}
    for folder in history["jobs"]:
        original = json.loads((root / folder / "REQUEST.json").read_bytes())
        by_case.setdefault(original["configuration_id"], []).append(original)
    for cid, files in history["cases"].items():
        if cid not in rows:
            continue
        paths = {key: root / relative for key, relative in files.items()}
        entry = dict(configuration_id=cid, configuration=str(paths["configuration"]),
                     configuration_sha256=history["files"][files["configuration"]],
                     signal_packet=str(paths["signal_packet"]),
                     signal_packet_sha256=history["files"][files["signal_packet"]])
        route = prepared_route(entry, paths["registered_prices"], owner=history.get("case_owners", {}).get(cid, plan["owner"]), target=plan["target"],
                               binding=plan["binding"], interpreter=sys.executable)
        row = rows[cid]
        method = row["method"]
        axes = json.loads(paths["registered_prices"].read_bytes())["methods"][METHOD_LABELS[method]]["axes"]
        # Verify at the current adapter boundary for every original allocation,
        # including the charged attempt with a held result.
        for original in by_case.get(cid, []):
            request_inputs(dict(original, route=route), read_inline_input=inputs.inline)
        row.update(ready=True, needs=[], prices=[optimizer.frac(axis["unit_price_RZ"]) for axis in axes],
                   signal_source=entry["signal_packet"], price_axes=axes, price_status="SOURCE_BOUND_HCHAIN_PRICES")
        expected[cid] = dict(M=row["M"], signal_source=entry["signal_packet"])
        routes[method].append(route)


def q3_charge(row):
    attempt = row.get('technical_attempt_charge', 1)
    retries = row.get('technical_retry_charges', 0)
    if type(attempt) is not int or attempt not in (0, 1) or type(retries) is not int or retries < 0:
        raise ValueError('Invalid historical retry charge')
    return attempt + retries


def charges_by_case(records, holds):
    charges = Counter()
    for row in (*records, *holds):
        charges[row['configuration_id']] += q3_charge(row)
    return charges


def charges_by_method(case_charges, candidates):
    spent = Counter()
    for cid, charge in case_charges.items():
        spent[candidates[cid]['method']] += charge
    return spent


def selected_history(history, candidates):
    records = [r for r in history['records'] if r['configuration_id'] in candidates]
    holds = [r for r in history['holds'] if r['configuration_id'] in candidates]
    spent = charges_by_method(charges_by_case(records, holds), candidates)
    return dict(history, records=records, holds=holds, spent=dict(spent))


def recovered_summary_holds(settings, history, rows):
    """Carry exact positively ended independent Q3 holds into the new RUN.

    The caller has already verified terminal scheduler ownership and final
    coverage. Retain the old charge; a new call consumes the new RUN budget.
    """
    from trottertracks.rpe_q3_recovery import validation_hold
    holds=list(history['holds']); spent=Counter(history['spent'])
    seen={(h['parent_directory'],h['method'],h['job_id']) for h in holds}
    for location in settings['legacy'].get('predecessor_run_dirs', []):
        parent=Path(location)
        partition=json.loads((parent/'PBS_PARTITION_STATUS.json').read_bytes())
        cases={p['id']:set(p['case_ids']) for p in partition['parts']}
        for package in partition['packages']:
            coverage=partition['coverage'].get(package['id'],{})
            allowed=set().union(*(cases[part] for part in package['members']))
            if not coverage.get('termination') or not allowed.intersection(rows):continue
            for row in coverage.get('technical_q3_holds', []):
                cid,method=row['configuration_id'],row['method']
                if cid not in rows:continue
                if cid not in allowed or method!=rows[cid]['method']:
                    raise ValueError('Historical technical Q3 hold outside its package scope')
                vector=optimizer.interleave(row['N_X'],row['N_Y'])
                if len(vector)!=2*(rows[cid]['M']+1) or any(type(n) is not int or n<1 for n in vector):
                    raise ValueError('Historical technical Q3 allocation differs from fixed scope')
                charge = q3_charge(row)
                directory=str(parent/'distributed/pbs/offline-history/jobs'/method/row['job_id'])
                key=(directory,method,row['job_id'])
                if key in seen:continue
                seen.add(key);spent[method]+=charge
                holds.append(dict(row,parent_directory=directory,
                                  technical_recovery=not validation_hold(row['reason']),legacy_terminal=True))
    return dict(history,holds=holds,spent=dict(spent))


def recovered_summary_records(settings, plan, history, rows, routes, expected, *,
                              by_case=False, input_cache=None):
    """Continue from additional results already imported by older packages.

    Those imports carry the exact prepared inputs in the original request.
    Use the same validation as the normal H-chain adapter; no new evaluation
    or reanalysis of the saved bound. Retain packet identity across candidates.
    """
    from rpe_hchain_q3 import declared_provider_contract
    from trottertracks.rpe_pbs_state import read_pbs_state
    inputs = Q3HistoryInputCache() if input_cache is None else input_cache
    def key(r):return r['configuration_id'],tuple(r['N_X']),tuple(r['N_Y'])
    # A previously charged hold must not hide a later validated result.
    seen={key(r) for r in history['records']}
    installed={cid:rule for method_rules in routes.values() for rule in method_rules
               for cid in rule.get('configuration_ids',[])}
    records=[];charges=Counter();rejected=0
    for location in settings['legacy'].get('predecessor_run_dirs',[]):
        parent=Path(location)
        partition=json.loads((parent/'PBS_PARTITION_STATUS.json').read_bytes())
        by_part={p['id']:set(p['case_ids']) for p in partition['parts']}
        packages={p['id']:set().union(*(by_part[part] for part in p['members'])) for p in partition['packages']}
        tokens=set(read_pbs_state(parent/'distributed/pbs/STATE.json')['allocations'])
        old=parent/'distributed/pbs/offline-history/jobs'
        for marker in sorted(old.glob('*/*/IMPORTED.json')):
            folder=marker.parent
            try:
                receipt=json.loads(marker.read_bytes());request=json.loads((folder/'REQUEST.json').read_bytes())
                cid=request['configuration_id']
                if cid not in rows:continue
                ident=key(request)
                if ident in seen:continue
                route=request['route'];method=rows[cid]['method']
                if (request['method']!=method or request['request_id']!=folder.name or receipt['token'] not in tokens
                        or cid not in packages[receipt['part']] or route['binding']!=plan['binding']
                        or route['target_energy']!=plan['target']):raise ValueError('Imported request is outside the fixed scope')
                if plan.get('provider_contract') and route.get('provider_contract')!=declared_provider_contract(plan['binding'],plan['provider_contract']):
                    raise ValueError('Imported provider contract differs')
                result=json.loads((folder/'OUTCOME.json').read_bytes(),parse_int=optimizer._outcome_int)
                process=json.loads((folder/'PROCESS_RETURN.json').read_bytes())
                if (result['status'] not in (optimizer.PASS,optimizer.FAIL,'INCONCLUSIVE') or process.get('returncode')!=0
                        or result.get('request_id')!=folder.name or result.get('route')!=route['kind']
                        or result['MSE_lower'] is None or result['MSE_upper'] is None
                        or result.get('identity')!=request_inputs(request, read_inline_input=inputs.inline)[-1]):
                    raise ValueError('Imported result is not an accepted exact evaluation')
                retry_charges=receipt.get('technical_retry_charges',0)
                if type(retry_charges) is not int or retry_charges<0:
                    raise ValueError('Invalid historical Q3 retry charge')
                seen.add(ident)
                charges[cid if by_case else method] += 1 + retry_charges
                bundle=route['configurations'][cid]
                if cid in installed:
                    current=installed[cid]['configurations'][cid]
                    if {k:v['sha256'] for k,v in current.items()}!={k:v['sha256'] for k,v in bundle.items()}:
                        rejected+=1;continue
                else:
                    # The current worker can consume these same inline bytes;
                    # the recorded old interpreter/path is not a scientific input.
                    registry=json.loads(bundle['registered_prices']['json'])
                    axes=registry['methods'][METHOD_LABELS[method]]['axes']
                    selected=dict(route,interpreter=sys.executable,configuration_ids=[cid],configurations={cid:bundle})
                    selected.pop('view',None)
                    locator=str(folder/'REQUEST.json')+'#signal_packet'
                    rows[cid].update(ready=True,needs=[],prices=[optimizer.frac(axis['unit_price_RZ']) for axis in axes],
                                     signal_source=locator,price_axes=axes,price_status='SOURCE_BOUND_HCHAIN_PRICES')
                    expected[cid]=dict(M=rows[cid]['M'],signal_source=locator)
                    routes[method].append(selected);installed[cid]=selected
                records.append(dict(configuration_id=cid,N_X=request['N_X'],N_Y=request['N_Y'],status=result['status'],
                                    MSE_lower=result['MSE_lower'],MSE_upper=result['MSE_upper'],
                                    source='ACCEPTED_CENTRAL_SUMMARY',job=str(folder),
                                    **({'technical_retry_charges':retry_charges} if retry_charges else {})))
            except (OSError,ValueError,KeyError,TypeError):rejected+=1
    return records,dict(charges),rejected


def remaining(budgets, history):
    return {method: cap if cap == "UNLIMITED" else max(0, cap - history["spent"].get(method, 0))
            for method, cap in budgets.items()}


def resource_peaks(legacy, runtime, *, memory_root=None):
    """Translate verified old H-chain RSS into the matching current Q3 classes.

    Resource estimates are not scientific outcomes. Only the same evaluator,
    interpreter, CPU allocation and exact recorded allocation are eligible.
    """
    from trottertracks.rpe_q3_resources import measured_resource_class
    from rpe_hchain_q3 import RISK_COMMIT
    root, history = legacy
    memory_root = Path(memory_root) if memory_root is not None else root
    def key(row):
        return row["configuration_id"], tuple(row["N_X"]), tuple(row["N_Y"])
    completed = {key(row):row["status"] for row in history["records"]}
    peaks, counts = {}, {}
    rejected = 0
    for folder in history["jobs"]:
        name = folder + "/Q3_MEMORY.json"
        if name not in history["files"]:
            continue
        path = memory_root / name
        request_path = root / folder / "REQUEST.json"
        if not path.is_file():
            continue
        if (_checked_legacy_file(path,history["files"][name]) is None or
                _checked_legacy_file(request_path,history["files"][folder+"/REQUEST.json"]) is None):
            raise ValueError("Legacy resource receipt changed: " + folder)
        request = json.loads(request_path.read_bytes(),parse_int=optimizer._outcome_int)
        sample = json.loads(path.read_bytes())
        route = request["route"]
        cpu = route.get("allocated_cpus")
        runtime_cpu = max(runtime.get("task_cpu_count") or 1, runtime.get("dp_workers") or 1)
        shots = optimizer.interleave(request["N_X"], request["N_Y"])
        peak = sample.get("sampled_peak_rss_bytes")
        if (route.get("kind") not in ("h6_df19_scoped_q3","h8_df28_scoped_q3")
                or route.get("view_commit") != RISK_COMMIT
                or route.get("interpreter") != runtime.get("interpreter")
                or type(cpu) is not int or cpu != runtime_cpu
                or runtime.get("dp_workers") != max(1,cpu-1)
                or sample.get("method") != request["method"] or sample.get("shots") != list(shots)
                or sample.get("status") != "FINISHED" or sample.get("usable") is not True
                or sample.get("returncode") != 0 or key(request) not in completed
                or sample.get("outcome_status") != completed[key(request)]
                or type(peak) is not int or peak <= 0):
            rejected += 1
            continue
        category = measured_resource_class(request, runtime=runtime, preparation_detail=True)
        entry = peaks.setdefault(category,dict(peak_rss_bytes=0,observed_cpu_cores=0,dp_workers=runtime_cpu))
        entry["peak_rss_bytes"] = max(entry["peak_rss_bytes"],peak)
        counts[category] = counts.get(category,0)+1
    return dict(schema="RPE_HCHAIN_LEGACY_RESOURCE_PEAKS_V1",source_job=history["source_job"],
                task_resource_peaks=peaks,counts=counts,rejected=rejected)


def seed_resource_state(previous, seed):
    """Merge without shrinking a live class peak or altering owned jobs."""
    from copy import deepcopy
    state = deepcopy(previous)
    peaks = state.setdefault("task_resource_peaks",{})
    for category,sample in seed["task_resource_peaks"].items():
        entry = peaks.setdefault(category,{})
        for metric in ("peak_rss_bytes","observed_cpu_cores","dp_workers"):
            entry[metric] = max(entry.get(metric,0),sample.get(metric,0))
    isolated = state.get("isolated_resource_class")
    if isolated in seed["task_resource_peaks"]:
        state.pop("isolated_resource_class",None)
    state["legacy_resource_source"] = dict(source_job=seed["source_job"],counts=seed["counts"])
    return state


def seed_local_worker(legacy, distributed):
    profile = distributed.get("local_worker") or {}
    if not (profile.get("slot_policy") or {}).get("separate_task_resources"):
        return
    work = Path(profile["work_dir"])
    work.mkdir(parents=True,exist_ok=True)
    path = work / "SLOT_STATE.json"
    state = json.loads(path.read_bytes()) if path.is_file() else {}
    if state.get("legacy_resource_source",{}).get("source_job") == legacy[1]["source_job"]:
        return
    seed = resource_peaks(legacy,profile)
    if seed["task_resource_peaks"]:
        from trottertracks.rpe_q3_worker import atomic
        atomic(path,seed_resource_state(state,seed))
