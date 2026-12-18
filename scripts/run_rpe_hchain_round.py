"""Provide scoped H-chain candidates to the ordinary distributed round."""
import base64
from collections import ChainMap, Counter, defaultdict
from contextlib import contextmanager, nullcontext
from copy import deepcopy
from functools import partial
from concurrent.futures import ThreadPoolExecutor, wait
from itertools import groupby
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
from queue import SimpleQueue
import signal
import sqlite3
import subprocess
import sys
from threading import Event, Thread
import time
from types import SimpleNamespace

from rpe_hchain_q3 import Q3HistoryInputCache, ScopedSignalInputCache, prepared_case, prepared_signals, request_inputs
import rpe_hchain_legacy as legacy_io
from rpe_hchain_price_reissue import price_probe_keys
from run_rpe_hchain_preparation import (
    planned_inputs, preparation_request, publish_live_signals, publish_preparation, recover_failed_batch,
)
from trottertracks import rpe_hchain_scope as scope
from trottertracks.rpe_hchain_prices import PriceModelHold, PriceModels, same_relocated_model
from trottertracks.rpe_preparation_round import KappaPriceUpdates
from trottertracks import rpe_method_optimizer as optimizer
from trottertracks.rpe_pbs_ledger import ledger_path
from trottertracks import rpe_scaled_shots as scaled
from trottertracks.rpe_local0_search import write
from trottertracks.rpe_preparation_round import ReadySnapshotSource as HChainReadySource
from trottertracks.rpe_pbs_attempt_control import controller_rollover_for_run, defer_rollover_reports, report_handoff_for_run
from trottertracks.rpe_search_view import publish_search_view
from trottertracks.rpe_startup_history import StartupHistory, mark as startup_mark


def selected_plan(settings, problem, methods):
    _, plan = scope.fixed_plan(settings)
    if (plan["binding"] != problem["problem"]["binding"] or plan["target"] != problem["target"]["energy_ha"]
            or plan["scope"]["M"] != problem["rpe"]["M"]):
        raise ValueError("H-chain plan differs from the applied problem")
    cases = [case for case in plan["cases"] if case["method"] in methods]
    if "case_ids" in settings:
        ids = settings["case_ids"]
        wanted = set(ids)
        cases = [case for case in cases if case["id"] in wanted]
        if len(wanted) != len(ids) or wanted != {case["id"] for case in cases}:
            raise ValueError("H-chain partition differs from the fixed candidate scope")
    return plan, cases


def candidate(plan, case):
    method, cid = case["method"], case["id"]
    system = plan["scope"]["system"]
    horizon = case.get('M', plan['scope']['M'])
    pr = method == "PR_DF"
    key = dict(n_atoms=int(system[1:]), formula=case["formula"],
               width_over_h=str(optimizer.frac(case["width_over_h"])))
    key["L_D" if pr else "p"] = case["prefix"]
    row = dict(configuration_id=cid, name=f"{system}:{method}:{cid[:12]}", method=method,
               family="PR" if pr else "PF", key=key, caps=scaled.base_shots(horizon),
               labels=[], saved_points=[], M=horizon, ready=False, prices=None, signal_source=None,
               needs=["SIGNAL_OR_PRICE_EVIDENCE"], price_status="INCOMPLETE_HCHAIN_PREPARATION")
    if pr:
        key.update(kappa=str(optimizer.frac(case["kappa"])), K=case["K"])
        row["kappa_value"] = key["kappa"]
    return row


def prioritize_scoped_cases(plan, settings, *, unlimited):
    """Use a fixed order when supplied; otherwise derive it from the PLAN grid."""
    if 'exploration_priority' in plan:
        return plan
    from trottertracks.rpe_pbs_offline import uses_fixed_h68_provider
    from trottertracks.rpe_schedule_search import scoped_coarse_priorities

    # Retain the preparation order of the frozen provider, including its
    # finite rounds. Apply the new default only inside an independent PBS job.
    if not (unlimited and os.environ.get('RPE_HCHAIN_RESOURCE_ALLOCATION')
            or uses_fixed_h68_provider(settings, plan['scope']['system'])):
        return plan
    return dict(plan, exploration_priority=scoped_coarse_priorities(plan['cases']))


def preflight_context(problem, spec, *, run=None):
    scope.provider_root(spec["hchain"])
    plan, cases = selected_plan(spec["hchain"], problem, spec["methods"])
    rows = {case["id"]: candidate(plan, case) for case in cases}
    expected, routes = {}, {method: [] for method in spec["methods"]}
    distributed = spec["executor"]["distributed"]
    metadata_only = bool(spec["hchain"].get("legacy", {}).get("controller_metadata_only"))
    if metadata_only and (not distributed.get("pbs") or distributed.get("local_worker")
                         or (distributed.get("relay") or {}).get("workers")
                         or spec["hchain"].get("pbs_offline_search", {}).get("mode") != "independent"):
        raise ValueError("Metadata-only preflight requires a PBS-only independent scope")
    legacy_io.verify_summary_predecessors(spec['hchain'], cases)
    legacy = legacy_io.checked(spec["hchain"], plan, verify_files=True, metadata_only=metadata_only,
                               cache_path=Path(run)/"LEGACY_HASH_CACHE.json" if run is not None else None)
    if legacy is not None:
        history_inputs = Q3HistoryInputCache()
        legacy_io.install(plan, legacy, rows, routes, expected, input_cache=history_inputs)
        if legacy_io.summary_continuation(spec['hchain']):
            legacy=legacy[0],legacy_io.recovered_summary_holds(spec['hchain'],legacy[1],rows)
            history = legacy[1]
            case_charges = legacy_io.charges_by_case(history['records'], history['holds'])
            records, imported_charges, rejected = legacy_io.recovered_summary_records(
                spec['hchain'], plan, history, rows, routes, expected, by_case=True, input_cache=history_inputs)
            case_charges.update(imported_charges)
            spent = dict(Counter(history['spent']) + legacy_io.charges_by_method(imported_charges, rows))
            legacy=legacy[0],dict(history,records=[*history['records'],*records],spent=spent, q3_charges_by_case=dict(case_charges),
                                  recovered_summary_imports=len(records),rejected_summary_imports=rejected)
    return dict(candidates=list(rows.values()), expected=expected, routes=routes, legacy=legacy[1] if legacy else None)


def load_provider(directory,contract=None):
    original = list(sys.path)
    try:
        sys.path.insert(0, str(directory))
        provider = importlib.import_module((contract or {}).get("entry_module","run_h6_scope"))
        worker = importlib.import_module((contract or {}).get("worker_module","h6_scope_worker"))
        if any(Path(module.__file__).resolve().parent != directory for module in (provider, worker)):
            raise ValueError("Imported H-chain provider differs from its fixed checkout")
        if provider.__name__ == "run_h6_scope" and hasattr(provider, "receipt_counts"):
            from trottertracks.rpe_hchain_preparation_validation import bind_archived_prices
            bind_archived_prices(provider)
        return provider, worker
    finally:
        sys.path[:] = original


def circuit_size(cell):
    """Rank work from the fixed schedule and preliminary circuit length."""
    events = cell["q"] * (cell["R_outer"] or 0)
    return cell["q"] * (cell["prefix"] + 1) + events, events


def preparation_order(kind, cell, base_priority):
    """Among actual compiles prefer smaller estimated gate/event counts."""
    size = circuit_size(cell)
    return (size, base_priority) if kind == "price" else (base_priority, size)


def signal_batch_policy(plan, worker):
    """Use a provider-declared phase-cache policy, retaining fixed H8 defaults."""
    from trottertracks.rpe_hchain_preparation_validation import legacy_signal_phase_cache_policy
    from trottertracks.rpe_hchain_signal import uses_live_signal_startup

    policy=getattr(worker,'SIGNAL_BATCH_POLICY',None)
    provider_policy=(plan.get('provider_contract') or {}).get('signal_phase_cache_policy')
    declared=plan.get('signal_phase_cache_policy',provider_policy)
    if provider_policy is not None and declared!=provider_policy:
        raise ValueError('Provider signal batch policy differs from fixed PLAN')
    if declared is not None:
        if policy is not None and policy!=declared:raise ValueError('Provider signal batch policy differs from fixed PLAN')
        policy=declared
    elif 'signal_phase_cache_policy' in plan and policy is not None:
        raise ValueError('Provider signal batch policy differs from fixed PLAN')
    elif (policy is None and 'signal_phase_cache_policy' not in plan
          and not uses_live_signal_startup(plan.get('signal_backend', {}))):
        policy=legacy_signal_phase_cache_policy(plan)
    if policy is None:
        return {},None
    weights=policy['phase_keys'];limit=policy['phase_key_limit']
    if (not isinstance(weights,dict) or not weights or type(limit) is not int or limit<1
            or any(type(value) is not int or not 0<value<=limit for value in weights.values())):
        raise ValueError('Invalid provider signal phase-cache batch policy')
    return weights,limit


def split_preparation_batches(entries, sizes, phase_weights, phase_limit):
    """Split an ordered wave at stage, leaf-count and phase-cache boundaries."""
    pending, phase_keys = [], 0
    for stage, cell, index in entries:
        keys = 0
        if stage == 'signal' and phase_limit is not None:
            if cell['formula'] not in phase_weights:
                raise ValueError('Provider has no signal phase-cache policy for formula: '+cell['formula'])
            keys = phase_weights[cell['formula']]
        if pending and (pending[0][0] != stage or len(pending) >= sizes.get(stage, 1)
                        or (phase_limit is not None and phase_keys + keys > phase_limit)):
            yield pending
            pending, phase_keys = [], 0
        pending.append((stage, cell, index))
        phase_keys += keys
    if pending:
        yield pending


def preparation_priority(plan, run, worker, *, common):
    """Rank new scoped PBS work with the H4 circuit-size estimate."""
    if not common:
        name = (plan.get('provider_contract') or {}).get('priority_function', 'h8_preparation_priority')
        return getattr(worker, name)(plan, run, circuit_size)

    signals = {path.stem for path in (run/'signals').glob('*.json')}
    designs = plan['designs']
    prices = {path.stem for path in (run/'prices').glob('*.json')} if designs else set()
    pending_prices = {}
    for design in designs:
        for cell in (*design['anchors'], design['holdout']):
            if cell is None or cell['id'] in pending_prices:
                continue
            cid = cell['id']
            count = sum(f'{cid}-{index}' not in prices for index in range(worker.path_count(plan, cell)))
            pending_prices[cid] = count * max(1, sum(circuit_size(cell)).bit_length())

    coarse = plan.get('exploration_priority', {})
    first_cells = [cell for case in plan['cases'] if coarse.get(case['id'], 0) == 0 for cell in case['rounds']]
    first_signals = {cell['id'] for cell in first_cells}
    first_groups = {worker.group_key(cell) for cell in first_cells}
    dependencies = {}
    for design in designs:
        anchors = {cell['id'] for cell in design['anchors']}
        holdout = design['holdout']
        fitted = anchors | ({holdout['id']} if holdout is not None else set())
        dependencies[worker.design_key(design)] = (anchors, ()) if design['mode'] == 'DIRECT' else (None, fitted)
    scores = {}
    for case in plan['cases']:
        required = {}
        for cell in case['rounds']:
            cid = cell['id']
            direct, fitted = dependencies.get(worker.group_key(cell), (None, ()))
            if direct is not None and cid not in direct:
                # This direct design cannot complete the whole candidate.
                break
            if cid not in signals:
                repeats = cell['q'] * (cell['R_outer'] or 0)
                required['signal', cid] = cell['q'].bit_length() + repeats.bit_length()
            for dep in (cid,) if direct is not None else fitted:
                if effort := pending_prices.get(dep):
                    required['price', dep] = effort
        else:
            score = sum(required.values()).bit_length()
            for key in required:
                scores[key] = min(scores.get(key, score), score)

    first_prices = {cell['id'] for design in designs if worker.design_key(design) in first_groups
                    for cell in (*design['anchors'], design['holdout']) if cell is not None}
    fallback = max(scores.values(), default=0) + 1

    def priority(job):
        kind, cell, _, _, _ = job
        cid = cell['id']
        first = first_signals if kind == 'signal' else first_prices
        return int(cid not in first), scores.get((kind, cid), fallback)

    return priority


def preparation_horizons(plan, worker):
    """A shared leaf takes the earliest horizon that requires it."""
    horizons = {}
    designs = {worker.design_key(d): d for d in plan['designs']}
    for case in plan['cases']:
        M = case.get('M', plan['scope']['M'])
        for cell in case['rounds']:
            key = 'signal', cell['id']
            horizons[key] = min(M, horizons.get(key, M))
        for cid in price_dependencies(plan, worker, case, designs):
            key = 'price', cid
            horizons[key] = min(M, horizons.get(key, M))
    return horizons


def batches(plan, run, worker, sizes, budgets, *, common_priority=False, finish_small=False, outputs=None):
    priority = preparation_priority(plan, run, worker, common=common_priority)
    horizons = preparation_horizons(plan, worker) if finish_small else {}
    work = []
    for stage in scope.STAGES:
        if not budgets.get(stage):
            continue
        kind = "signal" if stage == "signal" else "price"
        for cell in planned_inputs(plan, stage).values():
            paths = plan["scope"]["price_paths"] if kind == "price" and cell["method"] == "PR" else 1
            for index in range(paths):
                name = f"signals/{cell['id']}.json" if kind == "signal" else f"prices/{cell['id']}-{index}.json"
                if (name in outputs if outputs is not None else (run / name).is_file()):
                    continue
                rank = preparation_order(kind, cell, priority((kind, cell, index, name, plan["owner"])))
                M = horizons.get((kind, cell['id']), plan['scope']['M'] + 1) if finish_small else 0
                work.append((M, rank, stage, cell, index))
    work.sort(key=lambda entry: (entry[0], entry[1], entry[2], entry[3]["id"], entry[4]))
    # Count an upper bound per target, even when times repeat across targets.
    phase_policy = signal_batch_policy(plan, worker)
    for _, horizon in groupby(work, key=lambda entry: entry[0]):
        entries = ((stage, cell, index) for _, _, stage, cell, index in horizon)
        yield from split_preparation_batches(entries, sizes, *phase_policy)


def preparation_packet(plan, batch):
    """Pure scoped PLAN subset, independent of the dispatch and storage backend."""
    metadata = {k: plan[k] for k in (
        "owner", "binding", "target", "compiler", "scope", "price_cohort", "verified_saved_preparations",
        "saved_preparation_export", "provider_contract", "signal_backend",
        "adaptive_price_calibration", "matched_pr_price", "matched_pr_all_formulas", "pr_price_domain_validation",
        "pr_df_price_lowering", "price_policy", "price_refinement",
        "preparation_validation", "price_input_sources", "startup_git_inputs", "samer_calibration", "samer_paths", "leader_direct") if k in plan}
    stage = batch[0][0]
    cells = {cell["id"]: cell for _, cell, _ in batch}
    packet = dict(metadata, cases=[], designs=[])
    if stage == "signal":
        packet["cases"] = [dict(rounds=list(cells.values()))]
        if plan.get('adaptive_case_definitions'):
            packet['adaptive_cases'] = [case for case in plan['adaptive_case_definitions']
                                        if any(c['id'] in cells for c in case['rounds'])]
    elif stage == "compile":
        packet["designs"] = [dict(anchors=list(cells.values()), holdout=None)]
    else:
        packet["designs"] = [dict(anchors=[], holdout=cell) for cell in cells.values()]
    if stage != 'signal' and plan.get('matched_pr_price') and plan.get('adaptive_case_definitions'):
        packet['adaptive_cases'] = plan['adaptive_case_definitions']
    raw = json.dumps(packet, separators=(",", ":"), sort_keys=True).encode()
    checksum = hashlib.sha256(raw).hexdigest()
    targets = [[cell["id"], index] for _, cell, index in batch]
    return packet, stage, targets, raw, checksum


def batch_definition(executor, plan, batch, settings, budgets, *, pending_prices=None):
    packet, stage, targets, raw, checksum = preparation_packet(plan, batch)
    if pending_prices and len(targets) == 1:
        cell, index = targets[0]
        # Only the minimal driver supplies this wave-local view. The fixed
        # RUN, packet digest, stage and target must all be the same.
        previous = pending_prices.get((stage, checksum, f'prices/{cell}-{index}.json'))
        if previous:
            return dict(request=previous, contract=previous['original_contract'],
                        approved=True, budget=budgets[stage])
    from trottertracks.rpe_preparation_worker import common_preparation_request_root
    distributed = getattr(executor, 'distributed', {})
    adapter_root = common_preparation_request_root(distributed.get('local_worker') or {}, stage,
                                                   legacy_spectral=settings.get('spectral_signals', False)
                                                   and 'signal_backend' not in plan)
    adapter_root = distributed.get('stage_adapter_roots', {}).get(stage, adapter_root)
    executor.artifact_cache.put({checksum: base64.b64encode(raw).decode()})
    request = preparation_request(packet, checksum, stage, targets, source=settings["provider_source"],
                                  assets=settings["assets"], spectral_signals=settings.get("spectral_signals", False),
                                  openblas_coretype=settings.get("openblas_coretype"),fixed_plan_sha256=settings["plan"]["sha256"],
                                  adapter_root=adapter_root)
    contract = dict(request["original_contract"], fixed_plan_sha256=settings["plan"]["sha256"])
    return dict(request=request, contract=contract, approved=True, budget=budgets[stage])


def task_graph(executor, plan, run, worker, settings, budgets):
    definitions = []
    distributed = getattr(executor, 'distributed', {})
    for batch in batches(plan, run, worker, settings["batch_sizes"], budgets,
                         common_priority=distributed.get('common_preparation_priority') is True,
                         finish_small=distributed.get('finish_small_scaled_points') is True):
        task = batch_definition(executor, plan, batch, settings, budgets)
        definitions.append(dict(name=f"hchain-{batch[0][0]}-{len(definitions)}", **task))
    return dict(tasks=definitions)


def determination_price_estimates(executor, plan, cases, settings):
    """Look up measured single-path compile costs only for rounds considered by the wave."""
    from functools import lru_cache
    from trottertracks.rpe_q3_resources import PreparationForecastIndex, hchain_price_workload_from_cells

    distributed = getattr(executor, 'distributed', {})
    observations = distributed.get('preparation_resource_observations') or ()
    if not observations:
        return {}
    cached = getattr(executor, '_preparation_forecast_index', None)
    index = cached[1] if cached and cached[0] is observations else PreparationForecastIndex(observations)
    source = settings['provider_source']['commit']
    cells = {cell['id']:cell for case in cases.values() for cell in case['rounds']}
    host = (distributed.get('local_worker') or {}).get('host_id')

    class Estimates:
        @lru_cache(maxsize=None)
        def for_cell(self, physical_id):
            cell = cells[physical_id]
            workload = hchain_price_workload_from_cells(plan, 'compile', source, [cell])
            forecast = index.forecast_workload(workload, host=host, cpu_count=1)
            paths = plan['scope']['price_paths'] if cell['method']=='PR' else 1
            seconds = forecast.get('seconds')
            return dict(estimated_serial_seconds=paths*seconds if seconds else None,
                        memory_bytes=forecast.get('memory_bytes'))

        def get(self, physical_id, default=None):
            return self.for_cell(physical_id)

    return Estimates()


def ordered_hchain_price_cells(executor, plan, cells, stage, settings):
    """Rank an eligible price wave by observed duration before queue admission.

    The same workload proxy and forecast index are used regardless of molecule.
    Unknown shapes fall back to the same-stage measured rate, then circuit size.
    This is a scheduling estimate, never a scientific pruning condition.
    """
    from statistics import median
    from trottertracks.rpe_q3_resources import PreparationForecastIndex, hchain_price_workload_from_cells

    distributed = getattr(executor, 'distributed', {})
    observations = distributed.get('preparation_resource_observations') or ()
    source = (settings.get('provider_source') or {}).get('commit')
    local = distributed.get('local_worker') or {}
    host_id = local.get('host_id')
    timed = [o for o in observations if o.get('completed') is True
             and (o.get('workload') or {}).get('family') == 'HCHAIN_PRICE_LOAD_V1'
             and o['workload'].get('source') == source and o['workload'].get('stage') == stage
             and type(o.get('elapsed_seconds')) in (int, float)
             and math.isfinite(o['elapsed_seconds']) and o['elapsed_seconds'] > 0
             and type(o['workload'].get('total_units')) is int and o['workload']['total_units'] > 0
             and (host_id is None or o.get('host') == host_id)]
    if not timed:
        return sorted(cells, key=circuit_size)
    cached = getattr(executor, '_preparation_forecast_index', None)
    index = cached[1] if cached is not None and cached[0] is observations else PreparationForecastIndex(observations)
    hosts = {o.get('host') for o in timed}
    configured = {}
    profiles = dict(distributed.get('preparation_profiles') or {})
    if host_id is not None:
        profiles.setdefault(host_id, local)
    for host, profile in profiles.items():
        selected = [p.get('profile', {}).get('task_cpu_count') for p in profile.get('preparation_profiles', ())
                    if p.get('stage') == stage and p.get('source_commit') == source
                    and p.get('provider') == 'HCHAIN_SCOPED']
        if selected and all(type(n) is int and n > 0 for n in selected):
            configured[host] = min(selected)
    rate = median(o['elapsed_seconds']/o['workload']['total_units'] *
                  max(1, (o.get('cpu_count') or 1)/(configured.get(o.get('host')) or o.get('cpu_count') or 1))
                  for o in timed)

    def rank(cell):
        workload = hchain_price_workload_from_cells(plan, stage, source, [cell])
        forecasts = [x for host in hosts if (x := index.forecast_workload(
            workload, host=host, cpu_count=configured.get(host)).get('seconds')) is not None]
        return (median(forecasts) if forecasts else max(1, workload['total_units']*rate), *circuit_size(cell))

    return sorted(cells, key=rank)


def adaptive_price_audits(executor, plan, run, provider, settings, budgets, seen, pending, requests, *,
                          dynamic_ranks=None, skip_cells=(), worker=None, pending_prices=None, horizons=None):
    """Reconcile missing direct anchors and the next independent validation.

    The initial graph normally owns all direct compiles. On a continuation,
    an old candidate may become necessary again without an existing leaf in
    that graph. Only the currently selected (non-pruned, not-ready) plan can
    request it. Do not create another owner for a graph or adaptive task.
    """
    if executor._user_stop_requested():
        return
    finish_small = getattr(executor, 'distributed', {}).get('finish_small_scaled_points') is True
    if horizons is None:
        horizons = preparation_horizons(plan, worker or provider) if finish_small else {}
    default_M = plan['scope']['M'] + 1 if finish_small else 0
    skip_cells = set(skip_cells)
    required = {
        'compile': [c for d in plan['designs'] if d.get('adaptive_status') == 'DIRECT' for c in d['anchors']],
        'audit': [d['holdout'] for d in plan['designs'] if d.get('adaptive_status') == 'WAITING_FOR_VALIDATION'],
    }
    if settings.get('exploratory_cost') is True:
        required['compile'].extend(c for d in plan['designs']
            if d.get('adaptive_status') == 'WAITING_FOR_CALIBRATION' for c in d['anchors'])
    for stage, cells in required.items():
        if not budgets.get(stage):
            continue
        missing = {}
        reissues = getattr(executor, 'hchain_price_reissues', None)
        for cell in cells:
            cid = cell['id']
            if cid in skip_cells or cid in missing:
                continue
            indices = []
            for index in range(provider.path_count(plan, cell)):
                was_seen = any((other,cid,index) in seen for other in ('compile','audit'))
                if was_seen and (reissues is None or not reissues.may_reissue((cid,index))):
                    continue
                if (run/'prices'/f"{cid}-{index}.json").is_file():
                    seen.add((stage,cid,index))
                    if reissues:
                        reissues.done.add((cid,index))
                    continue
                predecessors = reissues.consider((cid,index), was_seen) if reissues else None if was_seen else []
                if predecessors is not None:
                    indices.append((index, predecessors))
            if indices:
                missing[cid] = cell, indices
        ordered = ordered_hchain_price_cells(executor, plan, [v[0] for v in missing.values()], stage, settings)
        if finish_small:
            ordered.sort(key=lambda cell: horizons.get(('price', cell['id']), default_M))
        for cell in ordered:
            for index, predecessors in missing[cell['id']][1]:
                if executor._user_stop_requested():
                    return
                task = batch_definition(executor, plan, [(stage, cell, index)], settings, budgets, pending_prices=pending_prices)
                request = task['request']
                if reissues and not reissues.bind(task, (cell['id'],index), predecessors):
                    continue
                job = executor.submit_preparation(request, budget=task['budget'], approved=True, contract=task['contract'])
                if reissues:
                    reissues.submitted((cell['id'],index),job,predecessors)
                seen.add((stage,cell['id'],index))
                pending.add(job)
                requests[job] = request
                if dynamic_ranks is not None:
                    rank = dispatch_preparation_order('price',cell,(0,1))
                    dynamic_ranks[job] = (horizons.get(('price', cell['id']), default_M), *rank) if finish_small else rank


def matched_price_wave(executor, plan, fixed_plan, run, provider, worker, settings, budgets,
                       results, rows, seen, pending, requests, cache, *, dynamic_ranks=None, prepare_only=False,
                       nonpositive=None, matched_recovery=None, revisions=None, price_progress=None,
                       pending_prices=None, on_price_hold=None):
    """Check matched PR prices for the evaluated leaders, independently of Q3."""
    from trottertracks import price_model_validation as linear
    from trottertracks import rpe_hchain_matched_price as matched
    from trottertracks.rpe_hchain_adaptive_price import matched_designs
    from trottertracks.rpe_price_policy import PricePolicy

    if revisions is None and 'price_policy' in plan:
        plan = {k:v for k,v in plan.items() if k!='price_policy'}
    policy = revisions.policy if revisions is not None else None
    # A versioned price policy is separately selected explicitly (SHADOW
    # or APPLY); its domain campaigns do not revise legacy registration.
    domain_enabled = revisions is not None or plan.get('pr_price_domain_validation') is True

    contenders = {(row.get('leads_group', row['M']), row['configuration_id']) for result in results.values()
                  for field in ('estimated_order', 'unpriced_feasible')
                  for row in result.get('scaled_shots', {}).get(field, ()) if 'M' in row}
    counts = Counter(group for group, _ in contenders)
    groups = {cid:group for group, cid in contenders}
    winners = {row['configuration_id'] for row in results.get('PR_DF', {}).get('scaled_shots', {}).get(
        'estimated_order', ()) if row.get('leads_group') or row.get('leads_horizon')}
    if revisions is not None:
        revisions.register(provider, plan, plan['cases'], rows)
        handoff = getattr(revisions,'determination_price_candidates',())
        selected_groups = revisions.prioritize([*results.get('PR_DF', {}).get('by_configuration', ()),*handoff])
        winners = set(selected_groups['candidates'])
    recovery_ids = set()
    if nonpositive:
        recovery_ids = {cid for cid in plan.get('exploratory_price_cases', ())
                        if rows[cid].get('prices') is None and
                        rows[cid].get('preparation_hold', '').startswith(('Nonpositive H-chain price prediction',
                                                                       'PR price outside calibrated R'))}
    if not (winners or recovery_ids) or executor._user_stop_requested():
        return False
    original_ids = {case['id'] for case in fixed_plan['cases']}
    selected = [case for case in plan['cases'] if case['id'] in winners or case['id'] in recovery_ids]
    finish_small = getattr(executor, 'distributed', {}).get('finish_small_scaled_points') is True
    if revisions is not None:
        ranks = {}
        for rank, group in enumerate(selected_groups['groups']):
            for cid in group['candidates']:
                ranks.setdefault(cid, rank)
        selected.sort(key=lambda case: (ranks.get(case['id'],len(ranks)), case['id']))
    elif finish_small:
        selected.sort(key=lambda case: rows[case['id']]['M'])
    # Every package has the same fixed probe mapper. Include adaptive cases
    # introduced in this package so their physical probes can be rederived.
    changed = False
    work_in_flight = {}
    if price_progress:
        from collections import ChainMap
        fixed_cells = {c['id']:c for case in fixed_plan['cases'] for c in case['rounds']}
    for case in selected:
        cid = case['id']
        row = rows[cid]
        recovering = cid in recovery_ids
        if not recovering and row.get('price_axes') is None:
            continue
        allow_extra = recovering or plan.get('refine_price_uncertainty') is not True or counts[groups.get(cid, row['M'])] > 1
        extra = [case] if cid not in original_ids else []
        packet = dict(plan, matched_pr_price=True, adaptive_case_definitions=extra)
        if revisions is not None:
            packet.update(matched_pr_all_formulas=True,pr_price_domain_validation=True)
        accepted, matches = {}, []
        source = (dict(fixed_cells=ChainMap({cell['id']:cell for c in extra for cell in c['rounds']},
                                             fixed_cells)) if price_progress else
                  dict(fixed_cases=[*fixed_plan['cases'], *extra]))
        campaigns = matched_designs([case], worker, **source, policy=policy,
                                    all_formulas=(revisions is not None or plan.get('matched_pr_all_formulas') is True),
                                    domain_validation=domain_enabled)
        # One endpoint fit can cover every affected R in this case's group.
        # Keep the legacy campaign tied to its exact R.
        covered = set()
        ordered_campaigns = (sorted(campaigns.items(), key=lambda item: -item[0][1])
                             if domain_enabled else campaigns.items())
        for key, design in ordered_campaigns:
            group, target = key
            domain = 'domain_checks' in design
            covers_range = domain and design.get('R_domain', [None,None]) != [target,target]
            if covers_range and group in covered:
                continue
            keys = {k for k in campaigns if k[0] == group and k[1] <= target} if covers_range else {key}
            cells = [cell for cell in case['rounds'] if (worker.group_key(cell), cell['R_outer']) in keys]
            if recovering:
                if not domain_enabled:
                    cells = [cell for cell in cells if cell['id'] not in matched_recovery
                             and any((cell['id'], axis) in nonpositive for axis in ('X', 'Y'))]
                if not any((cell['id'], axis) in nonpositive and cell['id'] not in matched_recovery
                           for cell in cells for axis in ('X', 'Y')):
                    continue
            elif not any(axis['kind'] != 'DIRECT_COMPILED_RZ' and case['rounds'][axis['m']] in cells
                         for axis in row['price_axes']):
                continue
            probe = design['holdout']['id']
            try:
                result = cache.get(probe) or (work_in_flight.get(probe) if domain_enabled else None)
                if result is None or (result.get('refinement_deferred') and allow_extra):
                    if revisions is not None and domain:
                        result, work = revisions.campaign(provider,plan,design,worker,cells)
                    else:
                        result, work = (price_progress or matched.progress)(provider, plan, run, design, allow_extra=allow_extra)
                    if work:
                        work_in_flight[probe] = result
                    else:
                        cache[probe] = result
                        if revisions is not None and result['status']=='PRICE_POLICY_ESCALATION':
                            executor.log(event='PRICE_POLICY_ESCALATION', group=str(group), R=target, reasons=result.get('reasons'))
                    if revisions is not None:
                        revisions.measurements[probe] = dict(group=str(group), R=target, status=result['status'],
                            pending_paths=len(work), qR_work=sum(c['q']*c['R_outer'] for _,c,_ in work))
                    for stage, cell, index in work:
                        if revisions is not None and revisions.mode=='SHADOW':
                            continue
                        identity = stage, cell['id'], index
                        if not budgets.get(stage) or executor._user_stop_requested():
                            continue
                        was_seen = any((other, cell['id'], index) in seen for other in ('compile', 'audit'))
                        reissues = getattr(executor, 'hchain_price_reissues', None)
                        predecessors = (reissues.consider((cell['id'],index), was_seen) if reissues
                                        else None if was_seen else [])
                        if predecessors is None:
                            continue
                        work_packet = packet
                        if result.get('refinement'):
                            work_packet = dict(packet, price_refinement=dict(root=probe, trace=result['refinement']))
                        task = batch_definition(executor, work_packet, [(stage, cell, index)], settings, budgets, pending_prices=pending_prices)
                        request = task['request']
                        if reissues and not reissues.bind(task, (cell['id'],index), predecessors):
                            continue
                        job = executor.submit_preparation(request, budget=task['budget'], approved=True,
                                                          contract=task['contract'])
                        if reissues:
                            reissues.submitted((cell['id'],index),job,predecessors)
                        seen.add(identity)
                        pending.add(job)
                        requests[job] = request
                        if finish_small and dynamic_ranks is not None:
                            dynamic_ranks[job] = (row['M'], *dispatch_preparation_order('price', cell, (0, 1)))
                state = {k: v for k, v in result.items() if k in ('status', 'path', 'sha256', 'refinement_deferred')}
                if covers_range and (result['status'].startswith('WAITING_') or result['status'] in ('VALIDATED','VALIDATED_SUBDOMAINS')):
                    covered.add(group)
                if result['status'] == 'VALIDATED':
                    accepted.update(dict.fromkeys(keys, result))
                    if revisions is not None:
                        revisions.accept(provider,result,cells)

                    if recovering:
                        for cell in cells:
                            if cell['id'] in matched_recovery:
                                continue
                            if all(linear.predict(result['models'][axis], provider.features(cell)) > 0
                                   for axis in ('X', 'Y')):
                                matched_recovery[cell['id']] = result
                                changed = True
            except (OSError, ValueError, KeyError, TypeError) as error:
                if revisions is not None and revisions.mode=='SHADOW':
                    raise  # The optional stream is disabled, not the search.
                if on_price_hold is not None:
                    on_price_hold(design, error)
                state = dict(status='MATCHED_PRICE_INPUT_HOLD', reason=str(error))
            matches.append(dict(state, R_outer=design['matched_R'],
                                actual_step=design['holdout']['actual_step']))
        if revisions is not None:
            continue  # Registration and historical Q3 identity are immutable.
        if domain_enabled and matches and recovering:
            row['matched_pr_price'] = matches
        if prepare_only or recovering:
            continue  # Keep the current selector's price evidence fixed.
        if matches:
            row['matched_pr_price'] = matches
        for axis in row['price_axes']:
            cell = case['rounds'][axis['m']]
            proof = accepted.get((worker.group_key(cell), cell['R_outer']))
            if proof is None or axis['kind'] == 'DIRECT_COMPILED_RZ':
                continue
            value = linear.predict(proof['models'][axis['axis']], provider.features(cell))
            if value <= 0:
                continue
            price = optimizer.enc(value)
            if axis['unit_price_RZ'] != price or axis.get('matched_R') != cell['R_outer']:
                axis.update(unit_price_RZ=price, matched_R=cell['R_outer'], price_evidence=dict(
                    path=proof['path'], sha256=proof['sha256'], calibration_step=cell['actual_step'],
                    target_step=cell['actual_step'], direct_observation=False))
                changed = True
        if accepted:
            row['prices'] = [optimizer.frac(axis['unit_price_RZ']) for axis in row['price_axes']]
    return changed


def kappa_inputs(cases, worker, settings, *, policy=None):
    """Physical targets needed by any of these cases, including price probes."""
    from trottertracks.rpe_hchain_adaptive_price import designs, matched_designs

    signals = {cell['id'] for c in cases for cell in c['rounds']}
    prices = signals.copy()
    if cases and settings.get('adaptive_price_calibration'):
        probes = designs(cases, worker)
        if settings.get('matched_pr_price'):
            probes.extend(matched_designs(cases, worker,
                all_formulas=policy is not None or settings.get('matched_pr_all_formulas', False),
                domain_validation=policy is not None or settings.get('pr_price_domain_validation', False),
                policy=policy).values())
        for design in probes:
            prices.update(cell['id'] for cell in (*design['anchors'], design.get('holdout'),
                          *design.get('adaptive_holdouts', ())) if cell is not None)
    return signals, prices


def activate_kappa_rule(adaptive, executor, rule, candidates, settings, *, policy=None):
    """Retire only still-pending legacy splits before opening the first poll.

    Use the ordinary resume snapshot and readiness map, never the accepted
    history. Save the transition first so an interrupted cancellation is
    idempotent on resume. A mixed batch or an owned attempt stays intact.
    """
    active = getattr(executor, 'kappa_resume_rows', ())
    if hasattr(executor, 'kappa_resume_rows'):
        del executor.kappa_resume_rows
    invocation = getattr(executor, 'invocation', None)
    if not candidates or 'PR_DF' in getattr(executor, 'pbs_held_methods', ()):
        adaptive.activate(rule, invocation, ())
        return set()
    physical = adaptive.physical_cases
    worker = adaptive.worker
    # Only a physical target exclusive to retired cases can be withdrawn.
    # Match both an ordinary compile and a validation/audit of the same cell.
    by_case = {c['id']: kappa_inputs([c], worker, settings, policy=policy)
               for c in physical if c['id'] in candidates}
    retained = [c for c in physical if c['id'] not in candidates]
    signals, prices = kappa_inputs(retained, worker, settings, policy=policy)
    owners = (defaultdict(set), defaultdict(set))
    for cid, inputs in by_case.items():
        for index, retained_cells in enumerate((signals, prices)):
            for cell in inputs[index] - retained_cells:
                owners[index][cell].add(cid)
    requests = {job: entry['request'] for job, entry in getattr(executor, 'preparation_pending', {}).items()}
    requests.update((row['job_id'], row['request']) for row in active
                    if row['method'] == 'PR_DF' or row['method'].startswith('PREPARATION:'))
    jobs = {}
    extra = set()
    protected = {h.get('configuration_id') for h in getattr(executor, 'prior_q3_holds', ())}
    for job, request in requests.items():
        prep = request.get('preparation')
        if prep is None:
            cid = request.get('configuration_id')
            if cid in candidates:
                jobs[job] = {cid}
                extra.add(cid)
            continue
        if (request.get('original_contract', {}).get('scope_owner') != adaptive.plan['owner']
                or prep.get('provider') != 'HCHAIN_SCOPED' or prep.get('supersedes_preparation')
                or prep.get('comparison_of') or prep.get('stage') not in ('signal', 'compile', 'audit')):
            continue
        kind = int(prep['stage'] != 'signal')
        targets = ({Path(name).stem for name in prep['outputs']} if not kind else
                   {Path(name).stem.rsplit('-', 1)[0] for name in prep['outputs']})
        if targets and targets <= owners[kind].keys():
            jobs[job] = set().union(*(owners[kind][target] for target in targets))
            extra.update(jobs[job])
    for row in active:
        if row['state'] == 'UNKNOWN' or row['detail'].get('prelaunch_recovery'):
            protected.update(jobs.get(row['job_id'], ()))
    adaptive.activate(rule, invocation, extra - protected)
    from trottertracks.rpe_pbs_ledger import TRANSIENT_LOCATION_ERRORS
    from trottertracks.rpe_q3_store import QueueConnectionBusy
    for job, ids in jobs.items():
        if executor._user_stop_requested():
            break
        if not ids <= adaptive.retired_ids:
            continue
        try:
            retire_kappa_job(executor, job, requests[job], adaptive.relative_percent)
        except (QueueConnectionBusy, OSError, sqlite3.OperationalError) as exc:
            if not (isinstance(exc, QueueConnectionBusy) or getattr(exc, 'errno', None) in TRANSIENT_LOCATION_ERRORS
                    or getattr(exc, 'sqlite_errorcode', None) in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED,
                                                                  sqlite3.SQLITE_IOERR_READ)):
                raise
            executor.log(event='KAPPA_CANCEL_DEFERRED', job=job, reason=str(exc))
    # Replay the original batches verbatim if even one physical cell remains.
    return {cell for cell, uses in owners[0].items() if uses <= adaptive.retired_ids}


def retire_kappa_job(executor, job, request, percent):
    """Recheck ownership under the normal lock, one job at a time."""
    with executor.state.cv:
        row = executor.store.row(job)
        if row is not None:
            if (row.get('attempt_id') is not None or row['detail'].get('prelaunch_recovery')
                    or row['request'] != request):
                return
            reason = dict(reason='ADAPTIVE_KAPPA_RELATIVE_STOP', relative_percent=percent)
            if row['state'] == 'QUEUED':
                task = executor.state.tasks.get(executor.run_dir/'jobs'/row['method']/job)
                if task is not None:
                    if task.status != 'QUEUED':
                        return
                    executor._cancel(task, cancellation=reason)
                elif not executor.store.cancel(row['method'], job, cancellation=reason):
                    return
                if executor.store.row(job)['state'] != 'CANCELLED':
                    return
            elif row['state'] != 'CANCELLED' or row['detail'].get('cancellation') != reason:
                return
        if 'preparation' in request:
            executor.discard_pending_preparation(job)


def adaptive_signal_batches(plan, adaptive, worker, size, *, finish_small=False, start_wave=0):
    """Replay batches from candidate waves, independent of receipt arrival.

    Seed/shared physical cells never acquire a second preparation owner.
    Stable batch membership lets Resume submit the original exact request.
    """
    seen = {c['id'] for case in adaptive.seed for c in case['rounds']}
    phase_weights, phase_limit = signal_batch_policy(plan, worker)
    retired = getattr(adaptive, 'retired_signals', ())
    for index, wave in enumerate(adaptive.waves):
        candidates = [case for case in wave if case['id'] not in adaptive.aliases]
        cells = {c['id']: c for case in candidates for c in case['rounds'] if c['id'] not in seen}
        seen.update(cells)
        if index < start_wave:
            continue
        packet_plan = dict(plan, adaptive_case_definitions=candidates)
        horizons = preparation_horizons(dict(plan, cases=candidates, designs=[]), worker) if finish_small else {}
        def horizon(cell):
            return horizons.get(('signal', cell['id']), 0)
        ordered = sorted(cells.values(), key=lambda c: (horizon(c), circuit_size(c), c['id']))
        for _, same_M in groupby(ordered, key=horizon):
            entries = (('signal', cell, 0) for cell in same_M)
            for batch in split_preparation_batches(entries, {'signal': size}, phase_weights, phase_limit):
                if not all(cell['id'] in retired for _, cell, _ in batch):
                    yield packet_plan, batch


def submit_adaptive_signals(executor, plan, adaptive, run, worker, settings, budgets, seen, pending, requests, *,
                            dynamic_ranks=None, start_wave=0, outputs=None):
    if not budgets.get('signal') or executor._user_stop_requested():
        return
    finish_small = getattr(executor, 'distributed', {}).get('finish_small_scaled_points') is True
    for packet, batch in adaptive_signal_batches(plan, adaptive, worker, settings['batch_sizes'].get('signal', 1),
                                                  finish_small=finish_small, start_wave=start_wave):
        identity = tuple(cell['id'] for _, cell, _ in batch)
        if identity in seen:
            continue
        seen.add(identity)
        if all((f"signals/{cid}.json" in outputs if outputs is not None else
                (run/'signals'/f"{cid}.json").is_file()) for cid in identity):
            continue
        task = batch_definition(executor, packet, batch, settings, budgets)
        request = task['request']
        job = executor.submit_preparation(request, budget=task['budget'], approved=True, contract=task['contract'])
        pending.add(job)
        requests[job] = request
        if dynamic_ranks is not None:
            rank = min(dispatch_preparation_order('signal',cell,(0,1)) for _,cell,_ in batch)
            if finish_small:
                ids = set(identity)
                M = min(case.get('M', plan['scope']['M']) for case in packet['adaptive_case_definitions']
                        if any(cell['id'] in ids for cell in case['rounds']))
                rank = (M, *rank)
            dynamic_ranks[job] = rank


def price_dependencies(plan, worker, case, designs):
    """Price cells a case needs, by the fixed provider's dependency identity
    (direct anchors versus shared fitted anchors/holdout)."""
    if not designs:
        return
    for cell in case["rounds"]:
        design = designs.get(worker.group_key(cell))
        if not design: continue
        dependencies = (x for x in design["anchors"] if x["id"] == cell["id"]) if design["mode"] == "DIRECT" else (*design["anchors"], design.get("holdout"))
        for dep in dependencies:
            if dep is not None:
                yield dep["id"]


def approximate_price_priorities(plan, worker, screen):
    """Best already-available approximate RZ of each price dependency.

    No new estimate, evaluation or pruning is introduced. A missing estimate
    does not exclude the cell.
    """
    estimates = getattr(getattr(screen, "approximation", None), "estimates", {})
    if not estimates:
        return {}
    from fractions import Fraction
    excluded = getattr(screen, "state", {}).get("excluded", {})
    designs = {worker.design_key(d): d for d in plan["designs"]}
    result = {}
    for case in plan["cases"]:
        if case["id"] in excluded or case["id"] not in estimates:
            continue
        value = estimates[case["id"]].get("estimated_total_RZ")
        try:
            cost = Fraction(value["numerator"], value["denominator"]) if isinstance(value, dict) else Fraction(value)
        except (TypeError, ValueError, KeyError, ZeroDivisionError):
            continue
        if cost <= 0: continue
        for key in price_dependencies(plan, worker, case, designs):
            result[key]=min(result.get(key,cost),cost)
    return result



def directory_stamp(directory):
    try:
        st = directory.stat()
    except FileNotFoundError:
        return ()
    except OSError:
        return None
    return st.st_dev, st.st_ino, st.st_mtime_ns, st.st_ctime_ns


def publication_stamp(directory):
    """Reconcile once after the last timestamp tick can no longer hide another write."""
    stamp = directory_stamp(directory)
    if not stamp:
        return stamp
    return stamp, time.time_ns()-stamp[-1] < 1_000_000_000


def published_inputs(run):
    return publication_stamp(run/'signals'), publication_stamp(run/'prices')


class SavedPriceOrdering:
    """Read verified price receipts for queue ranking only.

    The legacy screen can actually exclude candidates using an estimate and
    has a fixed reference/comparison domain. This observer cannot retire any
    candidate, leaf or attempt and does not write the legacy screen state.
    """
    def __init__(self, provider, plan, run):
        from fractions import Fraction
        from collections import defaultdict
        from types import SimpleNamespace

        self.provider, self.plan, self.run = provider, plan, run
        self.state = {'excluded': {}}
        self.partial_prices = defaultdict(Fraction)
        self.observed_prices = defaultdict(Fraction)
        self.observed_paths = Counter()
        self.direct_ids = {cell['id'] for design in plan['designs'] if design['mode'] == 'DIRECT'
                           for cell in design['anchors']}
        # Adaptive grids can extend down to one shot per axis. Do not treat
        # the initial grid's minimum as a proven eventual cost lower bound.
        self.minimum_shots = (1,) * (plan['scope']['M'] + 1)
        try:
            policy = scaled.settings(dict(plan['scope']['scaled_shots'], M=[plan['scope']['M']]))
            grid = policy['grid']
            self.nominal_shots = tuple(scaled.dyadic_count(b, min(grid['min_k'], 0), grid['divisor'])
                                       for b in scaled.base_shots(plan['scope']['M']))
        except (ValueError, KeyError, TypeError):
            self.nominal_shots = self.minimum_shots
        self.receipt_inputs = {}
        self.path_counts = {}
        for stage in ('compile', 'audit'):
            for cell in planned_inputs(plan, stage).values():
                paths = provider.path_count(plan, cell)
                self.path_counts[cell['id']] = paths
                for index in range(paths):
                    self.receipt_inputs[f"{cell['id']}-{index}.json"] = (cell, index, paths)
        self.by_cell = defaultdict(list)
        for case in plan['cases']:
            for cid in dict.fromkeys(cell['id'] for cell in case['rounds']):
                self.by_cell[cid].append(case)
        self.seen = {}
        self.pending = {}
        self.inventory = None
        self.approximation = SimpleNamespace(estimates={})

    def notify(self, names):
        for name in names:
            receipt = name.removeprefix('prices/')
            if name.startswith('prices/') and receipt in self.receipt_inputs and receipt not in self.seen:
                self.pending[receipt] = None

    def changed(self):
        return self.inventory is None or self.inventory != directory_stamp(self.run / 'prices')

    def refresh(self, *, limit=256):
        """Rank only verified observations. Reconcile other writers and missing files."""
        from fractions import Fraction
        directory = self.run / 'prices'
        dirty = {}

        def update(name, value, direction):
            cid = self.receipt_inputs[name][0]['id']
            self.observed_prices[cid] += direction * value
            self.observed_paths[cid] += direction
            if cid in self.direct_ids:
                self.partial_prices[cid] += direction * value
                if not self.observed_paths[cid]:
                    self.partial_prices.pop(cid)
            for case in self.by_cell.get(cid, ()):
                dirty[case['id']] = case

        stamp = directory_stamp(directory)
        unstable = False
        if stamp is None or stamp != self.inventory:
            try:
                with os.scandir(directory) as entries:
                    present = dict.fromkeys(e.name for e in entries if e.name in self.receipt_inputs)
            except FileNotFoundError:
                present = {}
            except OSError:
                return True  # Keep verified observations on transient NFS errors.
            unstable = stamp is None or stamp != directory_stamp(directory)
            # A busy producer can change the directory on every scan. Keep
            # verifying arrivals, but only infer deletions from a stable view.
            if not unstable:
                for name in self.seen.keys() - present.keys():
                    update(name, self.seen.pop(name), -1)
                self.pending = {name: None for name in self.pending if name in present}
            self.pending.update((name, None) for name in present if name not in self.seen)
            # Several creates can share one filesystem clock tick. Reconcile
            # once more on the next refresh before trusting a fresh stamp.
            self.inventory = None if unstable or (stamp and time.time_ns()-stamp[-1] < 1_000_000_000) else stamp
        from itertools import islice
        for name in list(islice(self.pending, limit)):
            self.pending.pop(name)
            cell, index, paths = self.receipt_inputs[name]
            try:
                axes = self.provider.receipt_counts(self.plan, cell, directory / name, index)
                if set(axes) != {'X', 'Y'} or any(type(n) is not int or n <= 0 for n in axes.values()):
                    continue
                value = Fraction(sum(axes.values()), paths)
            except OSError:
                self.pending[name] = None  # Retry behind the other leaves.
                continue
            except (ValueError, KeyError, TypeError, ZeroDivisionError):
                continue
            self.seen[name] = value
            update(name, value, 1)
        estimates = self.approximation.estimates
        for cid, case in dirty.items():
            if not all(self.observed_paths[cell['id']] for cell in case['rounds']):
                estimates.pop(cid, None)
                continue
            estimates[cid] = {'estimated_total_RZ': sum(
                self.observed_prices[cell['id']] * self.path_counts[cell['id']]
                * self.nominal_shots[cell['m']] / self.observed_paths[cell['id']]
                for cell in case['rounds'])}
        return unstable or bool(self.pending)


def saved_price_ordering(provider, plan, run, distributed):
    if (distributed.get('saved_price_ordering') is True
            and callable(getattr(provider, 'receipt_counts', None))
            and callable(getattr(provider, 'path_count', None))):
        return SavedPriceOrdering(provider, plan, run)
    return None


def cost_floor_deferred_prices(plan, worker, screen, ceilings):
    """Price cells needed only by candidates whose proven cost floor exceeds the ceiling.

    The floor is the price screen's receipt-based lower bound (observed price
    paths times each round's minimum shots), never an approximate estimate.
    The ceiling is the method's current adopted-PASS cost limit. This only
    moves such leaves behind the others; no leaf is skipped or retired.
    """
    partial = getattr(screen, "partial_prices", None)
    shots = getattr(screen, "minimum_shots", None)
    if not ceilings or not partial or shots is None:
        return set()
    excluded = getattr(screen, "state", {}).get("excluded", {})
    designs = {worker.design_key(d): d for d in plan["designs"]}
    needed, beyond = set(), set()
    for case in plan["cases"]:
        if case["id"] in excluded:
            continue
        ceiling = ceilings.get(case["method"]) if case.get('M', plan['scope']['M']) == plan['scope']['M'] else None
        try:
            over = ceiling is not None and sum(partial.get(cell["id"], 0) * shots[cell["m"]]
                                               for cell in case["rounds"]) > ceiling
        except (KeyError, IndexError, TypeError):
            return set()  # Unknown screen layout: keep the existing order.
        (beyond if over else needed).update(price_dependencies(plan, worker, case, designs))
    return beyond - needed



def fixed_pf_price_pruning(plan, worker, ordering, ceilings, rows, protected=()):
    """Proven one-shot price floors; never prune adaptive PR family inputs.

    The frozen PF candidates do not generate new kappa points. Only verified
    DIRECT receipts contribute to this lower bound, even for missing paths.
    Shared leaves, any candidate with a Q3 identity and ready rows survive.
    """
    protected = set(protected)
    proofs = {}
    for case in plan['cases']:
        cid, method = case['id'], case['method']
        horizon = case.get('M', plan['scope']['M'])
        ceiling = ceilings.get((method, horizon))
        if (method not in ('FULL_PF','TRUNCATED_PF') or ceiling is None or ceiling <= 0
                or cid in protected or rows.get(cid, {}).get('ready') is not False):
            continue
        contributions = [(cell['id'], ordering.partial_prices.get(cell['id'], 0))
                         for cell in case['rounds']]
        lower = sum(cost for _, cost in contributions)
        if lower > ceiling:
            proofs[cid] = dict(method=method, M=horizon, lower_bound_RZ=lower,
                               method_cost_cutoff=ceiling, minimum_shots_per_axis=1,
                               direct_price_contributions=[dict(cell_id=cell, lower_bound_RZ=cost)
                                                           for cell, cost in contributions if cost > 0])
    return proofs


def exclusively_pruned_price_cells(plan, worker, excluded):
    designs = {worker.design_key(d):d for d in plan['designs']}
    obsolete, retained = set(), set()
    for case in plan['cases']:
        (obsolete if case['id'] in excluded else retained).update(
            price_dependencies(plan, worker, case, designs))
    return obsolete - retained


def accepted_price_ceilings(plan, incumbents, results, threshold):
    """Only a same-horizon, MSE-feasible selected price may suppress work."""
    scope = plan['scope']
    horizons = set(scope.get('horizons', [scope['M']]))
    ceilings = {}

    def record(method, M, raw_cost):
        if M not in horizons:
            return
        try:
            cost = optimizer.frac(raw_cost)
        except (ValueError, TypeError, KeyError, ArithmeticError):
            return
        if cost > 0:
            key = method, M
            ceilings[key] = min(ceilings.get(key, cost), cost)

    # External incumbents already passed exact ownership, horizon, registered
    # price and PASS checks. Never apply such a cost to another M.
    for method, best in (incumbents or {}).items():
        record(method, best.get('M', scope['M']), best.get('cost'))
    for method, result in results.items():
        scaled_result = result.get('scaled_shots') or {}
        if scaled_result.get('cost_stage') == 'EXPLORATORY_SHORTLIST':
            continue
        overall = scaled_result.get('all_M_best')
        winners = [] if overall is None else [(overall.get('M'), overall)]
        if len(horizons) > 1:
            winners.extend((row.get('M'), best) for row in result.get('by_configuration', ())
                           if (best := row.get('best')) and best.get('status') == optimizer.PASS
                           and not best.get('conflicting_results'))
        for M, best in winners:
            try:
                if 0 <= optimizer.frac(best['MSE_lower']) <= optimizer.frac(best['MSE_upper']) <= threshold:
                    record(method, M, best['cost'])
            except (ValueError, TypeError, KeyError, ArithmeticError):
                continue
    return ceilings


def method_cost_ceilings(plan, incumbents, results):
    """Each method's lowest adopted-PASS cost at the fixed scope horizon."""
    ceilings = {}
    rows = list((incumbents or {}).items())
    rows += [(m, best) for m, value in (results or {}).items()
             if (best := (value.get("scaled_shots") or {}).get("all_M_best")) is not None]
    for method, row in rows:
        if row.get("M", plan["scope"].get("M")) != plan["scope"].get("M"):
            continue  # Never compare prices at different horizons.
        try:
            cost = optimizer.frac(row["cost"])
        except (KeyError, TypeError, ValueError, ZeroDivisionError):
            continue
        ceilings[method] = min(ceilings.get(method, cost), cost)
    return ceilings


def dispatch_preparation_order(kind, cell, base_priority, cost=None, *, small_price_size=64):
    """Short prices first; compare saved approximate total RZ for larger prices.

    The threshold changes ordering only, never eligibility or the fixed budget.
    Unknown costs fall back to the existing size and nearest-ready ordering.
    """
    size = circuit_size(cell)
    if kind == "signal":
        return (0, *base_priority, *size)
    if size[0] <= small_price_size:
        return (1, *size, *base_priority)
    if cost is not None:
        return (2, 0, cost, *size, *base_priority)
    return (2, 1, *size, *base_priority)


def install_preparation_priorities(executor, ranks, *, kappa=None):
    if hasattr(executor, 'set_hchain_preparation_priority'):
        if kappa is None:
            executor.set_hchain_preparation_priority(ranks)
        else:
            executor.set_hchain_preparation_priority(ranks, kappa=kappa)
    else:
        executor.hchain_preparation_priority = ranks
        if kappa is not None:
            executor.state.hchain_kappa_priorities = kappa


def pending_signal_outputs(pending, requests):
    producers = {}
    for job in pending:
        preparation = requests.get(job, {}).get('preparation', {})
        if preparation.get('stage') == 'signal':
            for output in preparation['outputs']:
                producers[output] = job
    return producers


def q3_launch_priority(frontiers, ranked, minimum):
    """A runnable selector can borrow launch order only while inputs are stocked."""
    if type(minimum) is not int or minimum <= 0 or ranked < minimum:
        return False
    current = frontiers.copy().values()
    return (any(row.get('reason') == 'SELECTING_READY_HEAD' and row.get('ready_heads', 0) > 0
                for row in current)
            and not any(row.get('reason') == 'INPUT_WAITING' for row in current))


@contextmanager
def periodic_q3_frontier_diagnostics(executor, enabled, report):
    """Keep the advisory clock independent of slow input publication scans."""
    if not enabled:
        yield
        return
    ended = Event()
    period = 300
    start = time.monotonic()
    if getattr(executor, 'invocation', None):
        start += int(executor.invocation.rsplit('-', 1)[-1]) / 1e9 - time.time()

    def observe():
        deadline = start + period
        while not ended.wait(max(0., deadline-time.monotonic())):
            try:
                report()
            except (OSError, ValueError, KeyError, TypeError, RuntimeError, sqlite3.Error) as error:
                executor.log(event='Q3_FRONTIER_DIAGNOSTIC_UNAVAILABLE',
                             reason=f'{type(error).__name__}: {error}'[:240])
            now = time.monotonic()
            deadline += period * (1 + max(0, int((now-deadline)//period)))

    observer = Thread(target=observe, name='rpe-q3-frontier-observer', daemon=True)
    observer.start()
    try:
        yield
    finally:
        ended.set()


def log_q3_frontier_diagnostics(executor, methods, frontiers, source, rows, signals, producers, withheld,
                                *, plan, worker, pending):
    """Join a bounded selector sample to the live producer and existing queue."""
    price_index = getattr(getattr(executor, 'hchain_price_reissues', None), 'jobs', None)
    designs = None
    for method in methods:
        detail = dict(frontiers.get(method, dict(reason='SELECTOR_STARTUP')))
        blockers = detail.pop('inputs', ())
        if (io := detail.pop('selection_io', None)) is not None:
            detail['selection_io'] = io.snapshot()
        inputs, seen = [], set()
        delivery = source.diagnostic_delivery(method, [b['configuration'] for b in blockers]) if source else {}
        sample_delivery = delivery.pop('sampled', {})

        def add(kind, key, blocker, *, job=None, produced=None, detail=None):
            identity = kind, key
            if identity in seen or len(inputs) >= 20:
                return
            seen.add(identity)
            item = dict(kind=kind, key=key, configuration=blocker['configuration'],
                        condition=blocker['condition'])
            if job is not None:
                item['job'] = job
            if produced is not None:
                item['producer'] = produced
            if detail:
                item['detail'] = str(detail)[:110]
            inputs.append(item)

        for blocker in blockers:
            if len(inputs) >= 20:
                break
            cid = blocker['configuration']
            original = cid if cid in rows else blocker.get('source') or cid
            row = rows.get(original, {})
            condition = blocker['condition']
            publication = sample_delivery.get(cid)
            if condition.startswith('stage_history:'):
                add('prior_q3', cid, blocker, produced=publication)
                continue
            if row.get('ready') and condition != 'register:known_prices_or_exploratory':
                add('ready_snapshot', cid, blocker, produced=publication,
                    detail='READY_IN_PRODUCER')
                continue
            entry = getattr(signals, 'by_id', {}).get(original)
            absence = ()
            if entry is not None:
                absence = tuple(cell['id'] for cell in entry[1]['rounds'] if cell['id'] not in signals.signals)
            if absence:
                for signal in absence:
                    output = f'signals/{signal}.json'
                    add('signal', signal, blocker, job=producers.get(output), produced='NOT_PUBLISHED')
                continue
            hold = row.get('preparation_hold')
            if row.get('signal_source') or condition == 'register:known_prices_or_exploratory':
                previous = len(inputs)
                if price_index is not None and entry is not None:
                    if designs is None:
                        designs = {worker.design_key(design): design for design in plan['designs']}
                    for cell in price_dependencies(plan, worker, entry[1], designs):
                        for index in range(plan['scope']['price_paths'] if method == 'PR_DF' else 1):
                            jobs = price_index.get((cell, index), ())
                            visible = next((job for job in jobs if job in pending or job in withheld), None)
                            if visible:
                                add('price_evidence', f'{cell}/{index}', blocker, job=visible,
                                    produced=row.get('price_status'))
                            if len(inputs) >= 20:
                                break
                        if len(inputs) >= 20:
                            break
                if len(inputs) == previous:
                    add('price_evidence', cid, blocker, produced=row.get('price_status'), detail=hold)
            else:
                add('signal_evidence', cid, blocker, produced='FILES_PRESENT' if entry is not None else None,
                    detail=hold or (blocker.get('needs') or (None,))[0])

        jobs = {item['job'] for item in inputs if 'job' in item}
        try:
            states = executor.store.preparation_states(jobs) if jobs else {}
        except (OSError, sqlite3.Error):
            states = None
        for item in inputs:
            job = item.get('job')
            if job is None:
                item['state'] = 'NO_EXACT_JOB_KEY'
                continue
            stage, item['state'] = (states.get(job, (None, 'NO_ROW')) if states is not None
                                    else (None, 'LEDGER_UNAVAILABLE'))
            if stage in ('PREPARATION:compile', 'PREPARATION:audit'):
                item['kind'] = stage.partition(':')[2]
                item['purpose'] = 'price_calibration' if item['kind'] == 'compile' else 'price_validation'
            if receipt := withheld.get(job):
                item['producer_watch'] = receipt['status']
        queue = getattr(executor.state, 'last_queue_status', None) or {}
        detail.update(delivery=delivery, inputs=inputs, active=queue.get('active'), capacity=queue.get('capacity'),
                      queue=queue.get('active_jobs', {}).get(method, {}),
                      queue_reasons=Counter(queue.get('queued_task_reasons', {})).most_common(5))
        # Keep this event bounded even if a producer reports verbose text.
        while inputs and len(json.dumps(detail, ensure_ascii=False).encode()) > 4500:
            inputs.pop()
        executor.for_method(method).log(event='Q3_FRONTIER_DIAGNOSTIC', **detail)


def kappa_candidate_priorities(adaptive, completed, settled, excluded, rows, previous, changed):
    if changed is None:
        return adaptive.work_priorities(dict(completed, **settled), excluded, configurations=rows)
    # Refresh just the affected families, including siblings with earlier
    # evidence. Keep the snapshot in use by concurrent selectors immutable.
    families = {adaptive.family_by_id[cid] for cid in changed if cid in adaptive.family_by_id}
    affected = {adaptive.aliases.get(c['id'], c['id'])
                for key in families for c in adaptive.cases_by_family[key]}
    outcomes = {cid: settled.get(cid, completed.get(cid)) for cid in affected
                if cid in settled or cid in completed}
    ranks = previous.copy()
    for cid in affected:
        ranks.pop(cid, None)
    ranks.update(adaptive.work_priorities(outcomes, excluded, configurations=rows))
    return ranks


def kappa_preparation_priorities(plan, worker, rows, pending, requests, candidates):
    """Map an unfinished κ point to its already-requested signal and price jobs."""
    if not candidates or not pending:
        return {}
    signals = pending_signal_outputs(pending, requests)
    prices = defaultdict(set)
    for job in pending:
        preparation = requests.get(job, {}).get('preparation', {})
        if preparation.get('stage') in ('compile', 'audit'):
            for name in preparation['outputs']:
                if name.startswith('prices/') and name.endswith('.json'):
                    prices[Path(name).stem.rsplit('-', 1)[0]].add(job)
    if not (signals or prices):
        return {}
    designs = {worker.design_key(design): design for design in plan['designs']} if prices else {}
    ranks = {}
    for case in plan['cases']:
        cid = case['id']
        if cid not in candidates:
            continue
        jobs = set()
        if not rows[cid]['ready']:
            jobs.update(job for cell in case['rounds'] if (job := signals.get(f"signals/{cell['id']}.json")))
        if designs and rows[cid]['prices'] is None:
            for dependency in price_dependencies(plan, worker, case, designs):
                jobs.update(prices.get(dependency, ()))
        remaining, *cost = candidates[cid]
        rank = (remaining, len(jobs), *cost)
        for job in jobs:
            ranks[job] = min(ranks.get(job, rank), rank)
    return ranks


def rank_waited_signal_inputs(ranks, waiting, cases, pending, requests):
    """Prefer pending batches that can unblock the selector's actual frontier."""
    if not waiting:
        return ranks
    producers = pending_signal_outputs(pending & ranks.keys(), requests)
    remaining = {}
    releases = Counter()
    for case in cases:
        if case['id'] not in waiting:
            continue
        jobs = {producers.get(f"signals/{cell['id']}.json") for cell in case['rounds']}
        jobs.discard(None)
        if len(jobs) == 1:
            releases[next(iter(jobs))] += 1
        for job in jobs:
            remaining[job] = min(remaining.get(job, len(jobs)), len(jobs))
    if not remaining:
        return ranks
    # The first two keys are horizon and stage. Keep both and preserve all
    # existing ties, including the ordinary circuit-size ranking.
    return {job: (*rank[:2], remaining.get(job, math.inf), -releases[job], *rank[2:]) if rank[1] == 0 else rank
            for job, rank in ranks.items()}


def reissue_demanded_preparations(executor, jobs, pending, requests, withheld):
    """Keep watching an immutable successor of a demanded, unowned leaf."""
    from trottertracks.rpe_q3_store import QueueConnectionBusy

    replacements = {}
    for old in jobs:
        try:
            new = executor.reissue_held_preparation(old)
            if new is None:
                continue
            record = executor.preparation_pending.get(new) or executor.store.row(new)
        except (OSError, QueueConnectionBusy):
            continue
        if record is None:
            continue
        requests[new] = record['request']
        pending.discard(old)
        pending.add(new)
        withheld.pop(old, None)
        replacements[old] = new
    return replacements


def preparation_priority_descriptors(graph, executor):
    from trottertracks.rpe_preparation_queue import preparation_job_id
    descriptors = []
    for task in graph['tasks']:
        if task.get('dependencies'):
            raise ValueError('Unexpected H-chain preparation dependencies')
        request = task['request']; prep = request['preparation']
        command = prep['command']
        targets = json.loads(command[command.index('--targets')+1])
        job = preparation_job_id(request, source_manifest=executor.source_manifest, dependencies=[])
        descriptors.append((job, prep['stage'], targets))
    return descriptors


def preparation_priorities(graph, executor, plan, run, worker, screen=None, *, small_price_size=64, descriptors=None,
                           ceilings=None, q3_first=False):
    """Re-rank the frozen tasks using saved completion filenames, never resize them.

    Prices needed only by candidates proven above the method ceiling go last.
    """
    distributed = getattr(executor, 'distributed', {})
    common = distributed.get('common_preparation_priority') is True
    finish_small = distributed.get('finish_small_scaled_points') is True
    if descriptors is None:
        descriptors = preparation_priority_descriptors(graph, executor)
    # The exploratory graph contains only signals. Its Q3 work becomes ready
    # before price preparation, whose separate waves are ranked on submission.
    signal_only = common and q3_first and all(stage == 'signal' for _, stage, _ in descriptors)
    priority_plan = dict(plan, designs=[]) if signal_only else plan
    priority = preparation_priority(priority_plan, run, worker, common=common)
    horizons = preparation_horizons(priority_plan, worker) if finish_small else {}
    inputs = {stage: planned_inputs(priority_plan, stage) for stage in scope.STAGES}
    costs = {} if signal_only else approximate_price_priorities(plan, worker, screen)
    deferred = set() if signal_only else cost_floor_deferred_prices(plan, worker, screen, ceilings)
    ranks = {}
    for job, stage, targets in descriptors:
        kind = 'signal' if stage == 'signal' else 'price'
        rank = min(dispatch_preparation_order(kind, inputs[stage][cid],
                    priority((kind, inputs[stage][cid], index, None, plan['owner'])), costs.get(cid),
                    small_price_size=small_price_size) for cid, index in targets)
        if kind == 'price' and deferred and all(cid in deferred for cid, _ in targets):
            rank = (3, *rank)
        if finish_small:
            rank = (min(horizons.get((kind, cid), plan['scope']['M'] + 1) for cid, _ in targets), *rank)
        ranks[job] = rank
    return ranks

class ScopedSignalReadiness:
    """Track the affected configurations between live signal publications."""

    def __init__(self, provider):
        self.cache = ScopedSignalInputCache(provider)
        self.cases = None
        self.signals = set()
        self.excluded = set()
        self.retry = set()
        self.unseen = set()
        self.reconcile_at = 0.
        self.inventory = None

    def notify(self, cell):
        # Wake the inverse mapping even on a same-tick re-publication.
        # The directory reconciliation still establishes actual presence.
        if cell not in self.signals:
            self.unseen.add(cell)

    def scan_due(self, now):
        return bool(self.unseen) or now >= self.reconcile_at

    @staticmethod
    def inventory_key(directory, published):
        stamp = publication_stamp(directory)
        return (stamp, len(published)) if stamp else None

    def affected(self, cases, signals, excluded):
        if self.cases is not cases:
            self.cases = cases
            self.by_id = {case['id']: (index, case) for index, case in enumerate(cases)}
            self.by_signal = defaultdict(set)
            for case in cases:
                for cell in case['rounds']:
                    self.by_signal[cell['id']].add(case['id'])
            affected = self.by_id.values()
        else:
            configurations = self.retry | (self.excluded - set(excluded))
            for signal in signals - self.signals:
                configurations.update(self.by_signal.get(signal, ()))
            affected = sorted(self.by_id[cid] for cid in configurations if cid in self.by_id)
        self.unseen.difference_update(signals)
        self.reconcile_at = time.monotonic() + 300.
        self.signals = signals
        self.excluded = set(excluded)
        self.retry.clear()
        return (case for _, case in affected)


def install_signal_ready(provider, plan, run, rows, routes, expected, spec, excluded, *, final,
                         publish=None, signal_published=None, log=None, readiness=None, ready_marks=None):
    began = time.monotonic()
    changed = set()
    publication_delays = []
    methods = spec['methods']
    caps = spec['max_new_q3_per_method']
    if any(caps[method] != 'UNLIMITED' for method in methods):
        readiness = None
    if not plan['cases'] or not methods:
        return changed
    candidates = {method: [] for method in methods}

    def collect(cases):
        for case in cases:
            cid = case['id']
            if case['method'] in candidates and cid not in excluded and not rows[cid]['ready']:
                candidates[case['method']].append(case)
        return any(candidates.values())

    # Without an incremental watch, the normal candidate pass alone can
    # prove that there is no work. Keep finite-method ordering intact.
    if readiness is None and not collect(plan['cases']):
        return changed
    directory = run / 'signals'
    key = None
    if readiness is not None and signal_published is not None:
        key = readiness.inventory_key(directory, signal_published)
        if (not final and key is not None and readiness.inventory == key
                and readiness.cases is plan['cases'] and not readiness.retry and not readiness.scan_due(began)
                and readiness.excluded == set(excluded)):
            return changed
        readiness.inventory = None
    try:
        if key is None:
            signals = {path.stem for path in directory.glob('*.json')}
        else:
            with os.scandir(directory) as entries:
                signals = {Path(entry.name).stem for entry in entries if entry.name.endswith('.json')}
            if key == readiness.inventory_key(directory, signal_published):
                readiness.inventory = key
    except OSError:
        return changed
    if readiness is not None and not collect(readiness.affected(plan['cases'], signals, excluded)):
        return changed
    price_cases = set(plan.get('exploratory_price_cases') or ())
    signal_cache = (readiness.cache if readiness is not None else
                    ScopedSignalInputCache(provider) if publish is not None else None)
    initial_cache_hits = signal_cache.hits if signal_cache is not None else 0

    def install_batch(prepared, *, stream=False):
        published = {}
        ready_routes = {}
        for case, entry, route in prepared:
            cid, method = entry['configuration_id'], case['method']
            row = rows[cid]
            row.update(ready=True, needs=[], signal_source=entry['signal_packet'],
                       price_status='WAITING_FOR_SCOPED_EXPLORATORY_PRICE')
            if 'signal_closure' in entry:
                row['signal_closure'] = entry['signal_closure']
            if 'terminal_shot_minimum' in entry:
                row['terminal_shot_minimum'] = entry['terminal_shot_minimum']
            row.pop('preparation_hold', None)
            expected[cid] = dict(M=row['M'], signal_source=row['signal_source'])
            routes[method].append(route)
            changed.add(method)
            delay = None
            if signal_published:
                latest = max((signal_published.get(cell['id'], 0.) for cell in case['rounds']), default=0.)
                if latest:
                    delay = time.monotonic()-latest
                    publication_delays.append(delay)
            if ready_marks is not None:
                # The controller reports each candidate's first Q3 launch
                # against this mark (signal -> ready -> Q3 start).
                ready_marks.setdefault(cid, (time.monotonic(), delay))
            if stream and cid not in price_cases:
                published[cid] = row
                ready_routes.setdefault(method, []).append(route)
        if published:
            publish(published, ready_routes, {cid: expected[cid] for cid in published})

    def verify(ready, *, require_all=False):
        batch = []
        stream = publish is not None and not require_all
        stream_chunk = 1
        for case in ready:
            try:
                entry, route = prepared_signals(provider, run, plan, case, interpreter=sys.executable,
                                                signal_cache=signal_cache)
                batch.append((case, entry, route))
            except (OSError, ValueError, KeyError, TypeError) as error:
                rows[case['id']]['preparation_hold'] = str(error)
                if readiness is not None:
                    readiness.retry.add(case['id'])
            if stream and len(batch) >= stream_chunk:
                install_batch(batch, stream=True)
                batch.clear()
                stream_chunk = min(stream_chunk * 2, 32)
        if not require_all or len(batch) == len(ready):
            install_batch(batch, stream=stream)

    ready = {method: [case for case in cases if all(cell['id'] in signals for cell in case['rounds'])]
             for method, cases in candidates.items()}
    finish_small = spec.get('executor', {}).get('distributed', {}).get('finish_small_scaled_points') is True
    # In an independent RUN the producer materializes these receipts
    # immutably, in this same thread between readiness scans.
    with (readiness.cache.published_scan() if readiness is not None else nullcontext()):
        if publish is not None and finish_small and all(caps[method] == 'UNLIMITED' for method in methods):
            # Until the signal fixes its terminal-shot floor, each placeholder
            # can block the grid at the smallest k and its own M. Publish that
            # M across methods before verifying any larger horizon.
            horizon = lambda case: rows[case['id']]['M']
            ordered = sorted((case for cases in ready.values() for case in cases), key=horizon)
            for _, cases in groupby(ordered, key=horizon):
                verify(cases)
        else:
            for method, cases in ready.items():
                require_all = not final and caps[method] != 'UNLIMITED'
                if not require_all or len(cases) == len(candidates[method]):
                    verify(cases, require_all=require_all)
    elapsed = time.monotonic()-began
    if log is not None and (changed or elapsed >= 2):
        log(event='HCHAIN_SIGNAL_READY_TIMING', methods=sorted(changed), seconds=elapsed,
            checked_candidates=sum(map(len, candidates.values())),
            ready_candidates=sum(map(len, ready.values())),
            observed_candidates=len(publication_delays),
            acceptance_to_ready_max=max(publication_delays, default=None),
            shared_signal_reads_reused=signal_cache.hits - initial_cache_hits if signal_cache is not None else 0)
    return changed


def exploratory_price_candidates(results, *, adaptive, group=None):
    """Price only candidates where observed Q3 can affect exploratory selection."""
    eligible = set()
    for result in results.values():
        rows = result.get('by_configuration', ())
        # Peer hints are outside the configured comparison.
        key = group or (lambda row: row.get('M'))
        priced = {key(row) for row in rows
                  if row.get('best') is not None and row.get('prices') is not None}
        for row in rows:
            if row.get('prices') is not None:
                continue
            statuses = {point['status'] for point in row.get('allocations', ())
                        if point.get('smallest_grid_k') is not None}
            if statuses & {optimizer.PASS, 'INCONCLUSIVE'} or (
                    adaptive and key(row) in priced and statuses
                    and statuses <= {optimizer.FAIL, scaled.TERMINAL_MSE_PRUNED}
                    and result['stop_reason'] not in HCHAIN_LIMIT_STOPS):
                eligible.add(row['configuration_id'])
    return eligible


def candidate_ready_marks(executor):
    """The executor's per-candidate signal-ready marks, created on first use."""
    marks = getattr(executor, 'hchain_candidate_ready', None)
    if marks is None:
        marks = executor.hchain_candidate_ready = {}
    return marks


def price_hold_kind(error):
    if isinstance(error, PriceModelHold):
        return error.kind
    if isinstance(error, OSError):
        return 'EVIDENCE_IO'
    if isinstance(error, subprocess.CalledProcessError):
        return 'PROVIDER_FAILED'
    if isinstance(error, KeyError):
        return 'MISSING_INPUT'
    reason = str(error)
    if reason.startswith('Nonpositive H-chain price prediction'):
        return 'NONPOSITIVE_PRICE'
    if reason == 'Prepared prices and accepted Q3 use different signals':
        return 'CIRCUIT_MISMATCH'
    if reason.startswith('H-chain price missing'):
        return 'CALIBRATION_UNAVAILABLE'
    return 'INVALID_PRICE_INPUT'


def log_kappa_delta(log, *, epoch=None, **counts):
    """The existing event timestamp marks this batch, not an all-family scan."""
    if log is not None and any(counts.values()):
        try:
            log(event="HCHAIN_KAPPA_DELTA", last_epoch=epoch if epoch is not None else time.time(), **counts)
        except OSError:
            pass  # Advisory counters must not gate the search.


def drain_kappa_prices(source, log):
    updates = getattr(source, 'kappa_updates', None)
    if updates is None:
        return
    count = 0
    last = None
    while not updates.applied.empty():
        cid, last = updates.applied.get_nowait()
        updates.unapplied.discard(cid)
        count += 1
    log_kappa_delta(log, epoch=last, selector_applied=count)


def published_cells(names):
    cells = set()
    for name in names:
        if name.startswith('signals/') and name.endswith('.json'):
            cells.add(Path(name).stem)
        elif name.startswith('prices/') and name.endswith('.json'):
            cells.add(Path(name).stem.rsplit('-', 1)[0])
    return cells


def refresh_after_prices(intake, recover):
    # An unrelated arrival schedules another pass, but must not starve
    # recovery for verified holds in the current generation.
    if intake is not None and intake.retry:
        return True
    return recover() or (intake is not None and intake.arrivals)


class PriceInputsChanged(Exception):
    """Retry unpublished work after the producer has installed new evidence."""


class PriceIntake:
    """One reader for independent RUNs. Only the driver adopts or publishes."""

    def __init__(self, run, pool, collect, stopped, interval=30.):
        self.run, self.pool, self.collect, self.stopped = run, pool, collect, stopped
        self.interval = interval
        self.next_check = time.monotonic() + interval
        self.generation = self.stamp()
        self.retry = self.arrivals = False
        self.dependencies = None
        self.read_started = False

    def bind(self, plan):
        # Before reading, unrelated arrivals can join the starting snapshot.
        # Anchor and holdout evidence is immutable. Direct alternatives and
        # matched recoveries can also depend on any selected physical cell.
        self.dependencies = {cell['id'] for case in plan['cases'] for cell in case['rounds']}
        for design in plan['designs']:
            self.dependencies.update(cell['id'] for cell in design['anchors'])
            for cell in design.get('adaptive_holdouts', ()):
                self.dependencies.add(cell['id'])
            if design.get('holdout'):
                self.dependencies.add(design['holdout']['id'])

    def stamp(self):
        # Immutable receipts, with the PLAN, recovery map, κ policy and
        # registration order owned by this driver for the entire call.
        return tuple(directory_stamp(self.run / name) for name in ('signals', 'prices', 'matched_price_models'))

    def service(self):
        if time.monotonic() < self.next_check:
            return False
        if not self.stopped():
            before = self.stamp()
            cells = self.collect()
            if cells:
                self.arrivals = True
                after = self.stamp()
                # Notifications describe this collector only. Once any evidence
                # has been read, a directory change can mask another writer,
                # even if all notified cells are unrelated to this fit.
                if (not self.read_started and self.generation == before and None not in after
                        and self.dependencies is not None and None not in cells
                        and self.dependencies.isdisjoint(cells) and after[2] == before[2]):
                    self.generation = after
                else:
                    self.retry = True
        self.next_check = time.monotonic() + self.interval
        return True

    def check(self, *, publish=False):
        if self.service() or publish:
            if self.retry or self.stopped() or self.generation != self.stamp():
                self.retry = True
                raise PriceInputsChanged

    def read(self, function, *args, **kwargs):
        # A slow file read must not block adoption. Do not pass rows,
        # routes or the executor to the reader. Always join before reuse.
        self.check(publish=True)
        self.read_started = True
        work = self.pool.submit(function, *args, **kwargs)
        try:
            while not work.done():
                wait([work], timeout=max(0., self.next_check - time.monotonic()))
                self.service()  # Even a superseded read may still be in flight.
            result = work.result()
            self.check(publish=True)
            return result
        finally:
            if not work.done() and not work.cancel():
                wait([work])

    def active_designs(self, progress, provider, plan, cache):
        self.bind(plan)
        active = []
        for start in range(0, len(plan['designs']), 16):
            batch = dict(plan, designs=plan['designs'][start:start+16])
            additions = {}
            result = self.read(progress, provider, batch, self.run,
                               cache=ChainMap(additions, cache), wait_for_calibration=True)
            cache.update(additions)
            active.extend(result['designs'])
        return active

    def fit(self, provider, subset, run, *, require_holdout):
        designs = subset['designs']
        if len(designs) <= 16:
            return self.read(provider.price_models, subset, run, require_holdout=require_holdout)
        # In the common provider each design is independent. Keep the
        # provider's iteration and last-write order across group boundaries.
        models, errors = {}, {}
        for start in range(0, len(designs), 16):
            batch = dict(subset, designs=designs[start:start+16])
            fitted, failed = self.read(provider.price_models, batch, run, require_holdout=require_holdout)
            models.update(fitted)
            errors.update(failed)
        return models, errors


def install_ready(provider, plan, run, rows, routes, expected, spec, *, final, excluded=(),
                  publish_signals=None, signal_published=None, log=None, signal_readiness=None,
                  ready_marks=None, nonpositive=None, matched_recovery=None, kappa_updates=None,
                  repriced_methods=None, intake=None):
    methods = spec["methods"]
    caps = spec["max_new_q3_per_method"]
    finite = [method for method in methods if caps[method] != "UNLIMITED"]
    changed = set()
    price_cases = plan.get('exploratory_price_cases')
    if price_cases is None:
        installed = {cid for cid, row in rows.items() if row["ready"]} | set(excluded)
    else:
        previously_ready = {cid for cid in price_cases if rows[cid]['ready']}
        changed = install_signal_ready(provider, plan, run, rows, routes, expected, spec, excluded, final=final,
                                       publish=publish_signals, signal_published=signal_published, log=log,
                                       readiness=signal_readiness, ready_marks=ready_marks)
        installed = {cid for cid in price_cases if rows[cid]['prices'] is not None or not rows[cid]['ready']} | set(excluded)
        plan = provider.select_cases(plan, [case for case in plan['cases'] if case['id'] in price_cases])
        finite = []  # Signal admission, above, already owns finite-method ordering.
    remaining=[case for case in plan['cases'] if case['id'] not in installed]
    priority = plan.get('exploration_priority')
    ordered_backfill = bool(priority and all(caps[method] == 'UNLIMITED' for method in methods)
                            and os.environ.get('RPE_PBS_INDEPENDENT_PREPARATION') == '1')
    # Fixed providers can use the priority table as an eligibility filter.
    # Independent PBS can fill spare slots from any ready priority tier.
    probe_plan = ({key: value for key, value in plan.items() if key != 'exploration_priority'}
                  if ordered_backfill else plan)
    if not remaining:
        return changed
    try:
        if intake is not None and not final:
            ready = intake.read(provider.ready_batch, probe_plan, run, methods, installed, require_all=finite)
        else:
            ready = (provider.select_cases(plan,remaining) if final else
                     provider.ready_batch(probe_plan, run, methods, installed, require_all=finite))
    except PriceInputsChanged:
        return changed
    except (OSError,subprocess.CalledProcessError):
        # Preserve a finite method's all-ready contract. Independent unlimited
        # candidate metadata may be recovered separately after a local IO
        # error. Do not catch a whole-plan binding/identity mismatch here.
        recovered=[]
        for method in methods:
            cases=[case for case in remaining if case['method']==method]
            batches=[cases] if method in finite else [[case] for case in cases]
            for batch in batches:
                if not batch:continue
                try:
                    subset=provider.select_cases(probe_plan,batch)
                    observed=subset if final else provider.ready_batch(subset,run,[method],installed,
                                                                       require_all=[method] if method in finite else [])
                    recovered.extend(observed['cases'])
                except (OSError,subprocess.CalledProcessError) as error:
                    for case in batch:
                        row = rows[case['id']]
                        row['preparation_hold'] = str(error)
                        if price_cases is not None:
                            row['price_hold'] = str(error)
        if recovered and not final and not finite and priority and not ordered_backfill:
            tier=min(priority[case['id']] for case in recovered)
            recovered=[case for case in recovered if priority[case['id']]==tier]
        ready=provider.select_cases(plan,recovered)
    if not ready["cases"]:
        return changed
    if intake is not None:
        intake.bind(ready)
    model_dir = run / "price_models"
    model_dir.mkdir(exist_ok=True)
    def models_for(subset):
        adaptive_price = subset.get('adaptive_price_calibration') is True
        if adaptive_price:
            subset = dict(subset, designs=[d for d in subset['designs']
                           if d.get('adaptive_status') in ('DIRECT', 'VALIDATED')])
        if intake is None:
            fitted, errors = provider.price_models(subset, run, require_holdout=not final)
        else:
            fitted, errors = intake.fit(provider, subset, run, require_holdout=not final)
        models = PriceModels(fitted, errors)
        if intake is not None:
            models.check_inputs = intake.check
        models.designs = {provider.group_key(d['anchors'][0]): d for d in subset.get('designs', ())
                          if d.get('anchors') and d['mode'] != 'DIRECT'}
        if subset.get('pr_price_domain_validation'):
            for design in subset['designs']:
                anchors = design['anchors']
                if design['mode'] == 'AFFINE_QR' and anchors and anchors[0]['K'] == 2 and (
                        subset.get('matched_pr_all_formulas') or anchors[0]['formula'] == '2nd'):
                    values = [cell['R_outer'] for cell in anchors]
                    models.r_bounds[provider.group_key(anchors[0])] = min(values), max(values)
        for key,model in list(models.items()):
            if intake is not None:
                intake.check()
            try:
                if model['estimate'] is not None:
                    if adaptive_price:
                        declaration = model['estimate']['design_source']
                        declaration.pop('maximum_direct_round', None)
                        declaration['maximum_direct_q'] = 32
                    # candidate_inputs references the provider's group path.
                    # A validated design is terminal; never replace its proof.
                    path=model_dir/(provider.digest(str(key))+'.json')
                    if path.exists():
                        saved=provider.read(path)
                        if adaptive_price:
                            if not same_relocated_model(saved, model, run):
                                raise PriceModelHold('MODEL_MISMATCH',
                                    f'Saved price model differs from the validated adaptive design for {key}')
                            # Newly registered axes must point to accessible, verified receipts.
                        else:
                            models[key] = saved
                    else:
                        if intake is not None:
                            intake.check(publish=True)
                        provider.retain(path,model)
            except (OSError, ValueError, KeyError, TypeError, AttributeError, subprocess.CalledProcessError) as error:
                kind = error.kind if isinstance(error, PriceModelHold) else 'MODEL_EVIDENCE_UNAVAILABLE'
                models.errors[str(key)] = kind, f'Price model {key}: {error}'
                models.pop(key)  # never replace a saved model with a new one
        return models
    try:
        shared_models=models_for(ready)
    except PriceInputsChanged:
        return changed
    except (OSError,subprocess.CalledProcessError):
        shared_models=None
    ready_cases = ready['cases']
    if ordered_backfill:
        ready_cases = sorted(ready_cases, key=lambda case: priority[case['id']])
    if kappa_updates is not None and kappa_updates.preferred:
        # Signal publication has already completed. Prefer closed PASS grids
        # within the provider's ready price batch, without a filesystem scan.
        ready_cases = sorted(ready_cases, key=lambda case: case['id'] not in kappa_updates.preferred)
    registered = checked = 0
    last_registered = last_checked = None
    holds = Counter()
    examples = defaultdict(dict)
    changed_holds = {}
    for case in ready_cases:
        cid, method = case["id"], case["method"]
        try:
            if intake is not None:
                intake.check()
            models=shared_models if shared_models is not None else models_for(provider.select_cases(ready,[case]))
            axes, entry, route = prepared_case(provider, run, plan, case, models, interpreter=sys.executable,
                                              common_prices=spec.get('hchain', {}).get('common_price_registration') is True,
                                              nonpositive=nonpositive, matched_recovery=matched_recovery)
            notify = kappa_updates is not None and method == 'PR_DF' and price_cases is not None
            if notify:
                registered += 1
                last_registered = time.time()
            prices = [optimizer.frac(axis["unit_price_RZ"]) for axis in axes]
            if price_cases is not None:
                signal_route = next((rule for rule in routes[method] if cid in rule['configuration_ids']), None)
                if signal_route is None:
                    raise ValueError('Signal route unavailable for price installation')
                if notify and (not rows[cid].get('signal_source')
                               or rows[cid]['signal_source'] != expected[cid]['signal_source']
                               or rows[cid]['M'] != expected[cid]['M']
                               or len(prices) != 2 * (rows[cid]['M'] + 1) or any(p <= 0 for p in prices)):
                    raise ValueError('Price axes or signal source differ from the ready configuration')
                if not same_priced_circuits(run, cid, route, signal_route):
                    raise ValueError('Prepared prices and accepted Q3 use different signals')
                one = [1] * (rows[cid]['M'] + 1)
                request_inputs(dict(route=route, method=method, configuration_id=cid, expected=expected[cid]
                    | {'configuration_id': cid}, N_X=one, N_Y=one, cost=optimizer.enc(sum(prices))))
            if intake is not None:
                intake.check(publish=True)
        except PriceInputsChanged:
            break  # Flush the already published prefix, including κ notifications.
        except (OSError, ValueError, KeyError, TypeError, subprocess.CalledProcessError) as error:
            reason = str(error)
            kind = price_hold_kind(error)
            holds[kind] += 1
            if len(examples[kind]) < 3:
                examples[kind][cid] = reason
                if rows[cid].get('preparation_hold') != reason:
                    changed_holds[cid] = reason
            rows[cid]["preparation_hold"] = reason
            if price_cases is not None:
                rows[cid]['price_hold'] = reason
            continue
        rows[cid].update(ready=True, needs=[], prices=prices, price_axes=axes,
                         price_status="SOURCE_BOUND_HCHAIN_PRICES")
        if 'terminal_shot_minimum' in entry:
            rows[cid]['terminal_shot_minimum'] = entry['terminal_shot_minimum']
        rows[cid].pop('preparation_hold', None)
        rows[cid].pop('price_hold', None)
        if notify:
            checked += 1
            last_checked = time.time()
        if price_cases is not None and cid in previously_ready:
            if notify:
                kappa_updates.publish(rows[cid])
            elif repriced_methods is not None:
                repriced_methods.add(method)
        if price_cases is None:
            rows[cid]['signal_source'] = entry['signal_packet']
            expected[cid] = dict(M=rows[cid]["M"], signal_source=entry["signal_packet"])
            routes[method].append(route)
        changed.add(method)
    log_kappa_delta(log, epoch=last_registered, registered=registered)
    log_kappa_delta(log, epoch=last_checked, checked=checked)
    if holds and log is not None:
        # A held candidate keeps waiting for its price; never leave that silent.
        log(event='HCHAIN_PRICE_INSTALL_HOLDS', candidates=sum(holds.values()),
            reasons=dict(holds), examples=dict(examples), changed_holds=changed_holds)
    return changed


SIGNAL_PACKET_OWNER_FIELDS = ('run_id', 'scope_owner')


def _prepared_document(run, item):
    """A prepared Q3 input, inline or in this RUN's content-addressed store."""
    sha = item['sha256']
    raw = item['json'].encode('utf-8') if 'json' in item else (
        Path(run)/'distributed/artifacts'/sha[:2]/sha).read_bytes()
    if hashlib.sha256(raw).hexdigest() != sha:
        raise ValueError('Prepared Q3 input bytes differ from their hash')
    return json.loads(raw)


def _same_price_configuration(current, previous):
    if current == previous:
        return True
    if not all(isinstance(config, dict) and isinstance(config.get('spec'), dict)
               for config in (current, previous)):
        return False
    # A requested step is a cap. The rounds record the steps actually compiled.
    rounds = current.get('rounds')
    physical_fields = {'m', 'q_PF', 'R_outer', 'actual_delta_pf'}
    if not isinstance(rounds, list) or not rounds or not all(
            isinstance(row, dict) and physical_fields <= row.keys() for row in rounds):
        return False
    steps = [config['spec'].get('delta_pf') for config in (current, previous)]
    if any(not isinstance(step, dict) or step.keys() != {'numerator', 'denominator'} for step in steps):
        return False
    if current != dict(previous, spec=dict(previous['spec'], delta_pf=steps[0])):
        return False
    try:
        left, right = (float(optimizer.frac(step)) for step in steps)
    except (TypeError, ValueError, ArithmeticError):
        return False
    return 0 < left < math.inf and left == right


def same_priced_circuits(run, cid, priced, accepted):
    """Whether prices prepared now apply to the circuits of the accepted Q3 route.

    Normally both routes carry the same prepared bytes. An accepted route can
    instead come from an earlier owner of the same fixed plan (PBS predecessor
    history). Its signal packet then differs only in the owner fields and in
    the last floating-point bits of the recomputed raw means. Prices depend on
    the physical rounds alone. Compare the requested step at binary64 precision
    and keep exact comparisons for the physical rounds and other configuration fields.
    """
    names = ('configuration', 'signal_packet')
    current, previous = priced['configurations'][cid], accepted['configurations'][cid]
    if set(previous) - set(names) and any(current.get(name, {}).get('sha256') != item['sha256']
                                          for name, item in previous.items() if name not in names):
        return False
    if all(current[name]['sha256'] == previous[name]['sha256'] for name in names):
        return True
    if not _same_price_configuration(_prepared_document(run, current['configuration']),
                                     _prepared_document(run, previous['configuration'])):
        return False

    def circuits(packet):
        fixed = {key: value for key, value in packet.items()
                 if key not in SIGNAL_PACKET_OWNER_FIELDS and key != 'methods'}
        rounds = {label: [{key: value for key, value in row.items()
                           if key not in ('signal', 'signal_diagnostics')} for row in rows]
                  for label, rows in packet['methods'].items()}
        return fixed, rounds
    return circuits(_prepared_document(run, current['signal_packet'])) == circuits(
        _prepared_document(run, previous['signal_packet']))


def price_screen(provider, plan, run, settings, *, full_plan=None):
    if not settings.get("saved_price_screen"):
        return None
    from trottertracks.rpe_hchain_price_lowering import selected

    if selected(plan):
        raise ValueError('The legacy price screen cannot use the scoped PR-DF lowering')
    if settings.get("legacy") and full_plan is not None:
        # Use the previous decision only when it belongs to the same PLAN.
        path = Path(settings["legacy"]["directory"]) / "PURE_RTE_COST_SCREEN.json"
        if path.is_file():
            from types import SimpleNamespace
            record = json.loads(path.read_bytes())
            expected = full_plan.get('pure_rte_screen_sha256')
            if not expected or record['scope_owner'] != full_plan['owner'] or record['input_sha256'] != expected:
                raise ValueError('Saved price screening belongs to another plan')
            ids = {case["id"] for case in plan["cases"]}
            excluded = ids.intersection(record["excluded"])
            retained = provider.select_cases(plan,[case for case in plan["cases"] if case["id"] not in excluded])
            required = {cell["id"] for stage in ("compile","audit") for cell in planned_inputs(retained,stage).values()}
            skipped = set(record["skip_price_cells"]) - required
            state = dict(skip_price_cells=sorted(skipped))
            write(run / "PURE_RTE_COST_SCREEN_INHERITED.json",dict(source=str(path),excluded=sorted(excluded),skip_price_cells=sorted(skipped)))
            return SimpleNamespace(state=state, update=lambda *_: excluded)
    path = Path(provider.__file__).with_name(provider.pure_rte.FORECAST)
    forecast = provider.read(path) if path.is_file() else None
    if forecast is not None and forecast["comparison_id"] != provider.pure_rte.comparison_id(plan):
        if full_plan is None or forecast["comparison_id"] != provider.pure_rte.comparison_id(full_plan):
            forecast = None
        else:
            # Validate the original comparison before narrowing it. The
            # estimates and scientific parameters are unchanged; no new model.
            ids = {case["id"] for case in plan["cases"]}
            reference = forecast["incumbent"]
            forecast = dict(forecast, original_comparison_id=forecast["comparison_id"],
                comparison_id=provider.pure_rte.comparison_id(plan),
                estimates=[row for row in forecast["estimates"] if row["configuration_id"] in ids],
                incumbent=reference if reference and reference["configuration_id"] in ids else None)
    return provider.build_price_pruning(plan, run, forecast=forecast)


def pruned_price_batch(request, skip_cells):
    preparation = request["preparation"]
    if preparation["stage"] not in ("compile", "audit"):
        return False
    prices = [Path(name).stem.rsplit("-", 1)[0] for name in preparation["outputs"] if name.endswith(".json")]
    return bool(prices) and all(cell in skip_cells for cell in prices)


def exclusive_pruned_price_cells(designs, pruned_designs, design_key):
    """A physical price probe can be retired only if every design using it is pruned."""
    obsolete, retained = set(), set()
    for design in designs:
        cells = {cell["id"] for cell in (
            *design["anchors"], *design.get("adaptive_holdouts", ()), design.get("holdout"))
                 if cell is not None}
        (obsolete if design_key(design) in pruned_designs else retained).update(cells)
    return obsolete - retained


def retire_pruned_batches(executor, pending, requests, skip_cells, *, seen=None,
                         reason="CONFIGURATION_PRICE_PRUNED", withheld=None, readiness_owner=None):
    """Release only proven obsolete, never-owned prices and their readiness.

    A batched request is indivisible: retain it if even one cell is needed.
    A durable claim, recovery reservation or landed result is never cancelled.
    Retired keys become eligible for the original request again if a later
    adaptive case needs them; the existing store enforces exact identity.
    """
    retired = set()
    with executor.state.cv:
        # Readiness can outlive the runner's initial pending snapshot, or
        # temporarily move to withheld while host metadata is unavailable.
        waiting = dict.fromkeys(pending)
        if readiness_owner is not None:
            for job, record in getattr(executor, "preparation_pending", {}).items():
                request = record["request"]
                if (request.get("original_contract", {}).get("scope_owner") == readiness_owner
                        and request.get("request_id") == job):
                    waiting[job] = request
        for job, restored in waiting.items():
            request = requests.get(job, restored)
            if (request is None or not pruned_price_batch(request, skip_cells)
                    or request["preparation"].get("supersedes_preparation")
                    # Adaptive admission rebuilds singleton requests. Keep
                    # legacy bundles to preserve their exact replay identity.
                    or seen is not None and len(price_probe_keys(request)) != 1):
                continue
            row = executor.store.row(job)
            if row is not None:
                if row.get("attempt_id") is not None or (row.get("detail") or {}).get("prelaunch_recovery"):
                    continue
                if row["state"] == "QUEUED":
                    task = executor.state.tasks.get(executor.run_dir / "jobs" / row["method"] / job)
                    cancellation = dict(reason=reason)
                    if task is None:
                        executor.store.cancel(row["method"], job, cancellation=cancellation)
                    elif task.status == "QUEUED":
                        executor._cancel(task, cancellation=cancellation)
                    else:
                        continue
                    current = executor.store.row(job)
                    if (current is None or current["state"] != "CANCELLED"
                            or current.get("attempt_id") is not None):
                        continue
                elif row["state"] != "CANCELLED":
                    continue
            executor.discard_pending_preparation(job)
            pending.discard(job)
            if withheld is not None:
                withheld.pop(job, None)
            requests[job] = request
            retired.add(job)
            executor.log(event="HCHAIN_PRICE_PRUNED", job=job, reason=reason)
        if seen is not None and retired:
            watched = set().union(*(price_probe_keys(requests[job])
                                    for job in pending if job in requests))
            if readiness_owner is not None:
                for record in getattr(executor, "preparation_pending", {}).values():
                    request = record["request"]
                    if request.get("original_contract", {}).get("scope_owner") == readiness_owner:
                        watched.update(price_probe_keys(request))
            obsolete = set().union(*(price_probe_keys(requests[job]) for job in retired))
            seen.difference_update(obsolete - watched)
    return retired



def reconcile_fixed_price_pruning(executor, graph_tasks, retired, pending, requests, withheld, skip_cells):
    """Reconcile only original graph leaves; reopen an unchanged request if a floor expires.

    Dynamic/adaptive probes use their ordinary admission path. An owned
    attempt or retry is never cancelled by this reversible scheduling step.
    """
    reopened = set()
    for job in tuple(retired):
        task = graph_tasks[job]
        if pruned_price_batch(task['request'], skip_cells):
            continue
        resumed = executor.submit_preparation(task['request'], budget=task['budget'],
            approved=task['approved'], contract=task['contract'], eligibility=task.get('eligibility'))
        if resumed != job:
            raise ValueError('Reopened fixed price leaf changed its request identity')
        pending.add(job)
        reopened.add(job)
        retired.remove(job)
        withheld.pop(job, None)
    # Readiness probes publish asynchronously under this condition.
    with executor.state.cv:
        fixed_pending = (pending | set(withheld) |
                         set(getattr(executor, 'preparation_pending', {}))).intersection(graph_tasks)
    removed = retire_pruned_batches(executor, fixed_pending, requests, skip_cells,
        reason='PROVEN_RECEIPT_COST_FLOOR', withheld=withheld)
    pending.difference_update(removed)
    retired.update(removed)
    return removed, reopened


def partition_for_run(run, spec):
    from trottertracks.rpe_pbs_offline import prepare_plan
    settings = spec["hchain"].get("pbs_offline_search")
    # Children remove pbs_offline_search. A parent may also select exact IDs.
    if not settings or settings.get("mode") != "independent":
        return None
    marker = run / "PBS_PARTITION_PLAN.json"
    if marker.is_file():
        partition = json.loads(marker.read_bytes())
        if partition["settings"]["source"] != settings["source"]:
            raise ValueError("Independent H-chain run retains its pinned optimizer")
        return partition
    if (run / "distributed" / "PREPARATION_GRAPH.json").exists():
        return None
    partition = prepare_plan(run, settings, round_spec=spec)
    if partition is not None:
        write(marker, partition)
    return partition


def wait_partition(run, executor):
    from trottertracks.rpe_pbs_offline import publish_partition_view
    manager = executor.pbs_manager
    if manager is None:
        raise ValueError("Independent H-chain partition requires a PBS manager")
    while not executor._user_stop_requested():
        publish_partition_view(run)
        if manager.independent_finished():
            return True
        if manager.detached or manager.thread is None or not manager.thread.is_alive():
            return False
        with executor.state.cv:
            if executor.state.failure:
                raise RuntimeError(executor.state.failure) from getattr(executor.state, 'primary_exception', None)
            executor.state.cv.wait(2)
    return False


HCHAIN_LIMIT_STOPS = {"Q3_BUDGET_EXHAUSTED", "STEP_LIMIT"}
# Advisory PR_DF κ-family progress refresh for CONTROLLER_STATUS.json.
KAPPA_PROGRESS_SECONDS = 30.


def termination_reason(methods, *, exhausted=False):
    reasons = set(methods.values())
    if reasons - (scaled.GRID_COMPLETE_STOPS | HCHAIN_LIMIT_STOPS | {"WAITING_FOR_INPUTS"}):
        return None
    if "WAITING_FOR_INPUTS" in reasons and not exhausted:
        return None
    if exhausted:
        return "HCHAIN_INPUTS_EXHAUSTED"
    if "STEP_LIMIT" in reasons:
        return "EXPLICIT_STEP_LIMIT"
    if "Q3_BUDGET_EXHAUSTED" in reasons:
        return "Q3_BUDGET_EXHAUSTED"
    return "HCHAIN_SCOPE_COMPLETE"


def write_scope_termination(run, record, selection):
    if selection is not None:
        record['fixed_case_selection'] = selection
        if (record['reason'] == 'HCHAIN_SCOPE_COMPLETE' and
                (selection['excluded'] or selection.get('assigned_count',selection['selected_count']) < selection['fixed_count'])):
            record.update(reason='COMPLETE_WITHIN_SELECTED_CASES', scientific_scope_complete=False)
    write(run / "SEARCH_TERMINATION.json", record)


def finish_block(run, results, methods, *, exhausted=None, selection=None):
    if set(results) != set(methods):
        return
    stops = {method: row.get("stop_reason") for method, row in results.items()}
    withheld = exhausted if "WAITING_FOR_INPUTS" in stops.values() else None
    reason = termination_reason(stops, exhausted=bool(withheld))
    if reason is not None:
        record = dict(reason=reason, methods=stops, scientific_scope_complete=reason == "HCHAIN_SCOPE_COMPLETE")
        if withheld:
            record["withheld"] = withheld
        write_scope_termination(run, record, selection)


REWATCHABLE_PREPARATION_STATES = {"QUEUED", "ASSIGNED", "STARTING", "RUNNING",
                                 "COMPLETED_PENDING_TRANSFER", "ACCEPTED"}


def rewatch_preparations(store, withheld, pending):
    """Resume observation when the queue has made progress on the same job."""
    watchable = [job for job, receipt in withheld.items()
                 if receipt["status"] in ("UNKNOWN", "HOST_ELIGIBILITY_HOLD")]
    if not watchable:
        return False
    states = store.preparation_states(watchable)
    resumed = {job for job, (_, state) in states.items() if state in REWATCHABLE_PREPARATION_STATES}
    pending.update(resumed)
    for job in resumed:
        del withheld[job]
    return bool(resumed)


def rewatch_owned_preparations(store, owner, pending, requests, seen_audits, seen_signals, withheld, *,
                              reissues=None):
    """Observe restored queue owners even when the selector did not submit them.

    A readiness reservation may be restored asynchronously after the initial
    pending snapshot on Resume. Only observe the existing request; do not
    submit, retry, or change its scope or owner.
    """
    find = getattr(store, 'unsettled_hchain_preparation_ids', None)
    if find is None:
        return False
    added = False
    jobs = [job for job in find() if job not in pending and job not in withheld]
    for job, row in store.rows_for(jobs).items():
        request = row['request']
        prep = request.get('preparation') or {}
        if (request.get('request_id') != job or prep.get('provider') != 'HCHAIN_SCOPED'
                or request.get('original_contract', {}).get('scope_owner') != owner
                or prep.get('stage') not in ('signal', 'compile', 'audit')):
            continue
        command = prep['command']
        targets = json.loads(command[command.index('--targets') + 1])
        if prep['stage'] == 'signal':
            seen_signals.add(tuple(cid for cid, _ in targets))
        else:
            seen_audits.update((prep['stage'], cid, index) for cid, index in targets)
        requests[job] = request
        if reissues is not None and prep['stage'] != 'signal':
            reissues.track_request(job, request)
        pending.add(job)
        added = True
    return added


def rewatch_preparation_imports(store, owner, pending, requests, seen_audits, seen_signals, *, legacy_h4_run=None):
    """Retain the retry lineage of dynamic batches when an adapter changes."""
    from trottertracks.rpe_preparation_queue import legacy_h4_price_import_failure

    candidates = store.failed_preparation_imports(legacy_h4_owner=owner if legacy_h4_run is not None else None)
    for job, row in store.rows_for(candidates).items():
        request = row['request']
        if request['original_contract']['scope_owner'] != owner:
            continue
        if row['detail'].get('failure_phase') == 'PROVIDER_RETURN':
            path = legacy_h4_run/'jobs'/row['method']/job/'OUTCOME.json'
            try:
                outcome = json.loads(path.read_bytes())
                if not legacy_h4_price_import_failure(request, outcome):
                    continue
            except (OSError, ValueError, TypeError, AttributeError):
                continue
        prep = request['preparation']
        command = prep['command']
        targets = json.loads(command[command.index('--targets') + 1])
        if prep['stage'] == 'signal':
            seen_signals.add(tuple(cid for cid, _ in targets))
        else:
            seen_audits.update((prep['stage'], cid, index) for cid, index in targets)
        pending.add(job)
        requests[job] = request


def exhausted_preparation_counts(store, withheld, rows, excluded, execution_hosts):
    """Classify a held single-host block without changing its queue or budget."""
    from trottertracks.rpe_q3_store import proven_prelaunch_exit
    # An ACCEPTED result can race the final watcher poll. Never publish an
    # exhaustion marker from stale hold receipts in that case.
    if (any(receipt.get('status') == 'PREPARATION_RETRY_WAITING_FOR_SOURCE' for receipt in withheld.values())
            or rewatch_preparations(store, dict(withheld), set())):
        return None
    counts = Counter(receipt.get('status', 'UNKNOWN') for receipt in withheld.values())
    counts.update('CANDIDATE_ASSEMBLY_HOLD' for cid,row in rows.items()
                  if cid not in excluded and not row['ready'] and row.get('preparation_hold'))
    if store.idle_revision() is not None:
        return dict(counts)
    # A fixed independent block cannot redispatch to another host. Only an
    # exact rejected preparation may count as exhausted; arbitrary UNKNOWN,
    # running or Q3 owners still prevent this operational terminal marker.
    if len(execution_hosts or ()) != 1 or not hasattr(store, 'resume_rows'):
        return None
    active, _ = store.resume_rows()
    if not active or any(row['job_id'] not in withheld or row['host_id'] != execution_hosts[0]
                         or row['request'].get('preparation',{}).get('provider') != 'HCHAIN_SCOPED'
                         or not proven_prelaunch_exit(row) for row in active):
        return None
    for row in active:
        counts[withheld[row['job_id']].get('status','UNKNOWN')] -= 1
        counts['PRELAUNCH_HELD'] += 1
    return {key:value for key,value in counts.items() if value}


def finish_parent_partition(run, manager, partition, results=None, *, exhausted=None, selection=None):
    """Publish parent completion only after classifying every child and local method."""
    from trottertracks.rpe_pbs_offline import all_parts_finished, pbs_units
    coverage = manager.independent_coverage()
    if coverage is None or not all_parts_finished(partition, coverage):
        return

    reasons = {}
    for unit in pbs_units(partition):
        ident = unit["id"]
        record = coverage[ident]["termination"]
        reason = record["reason"]
        if reason == "COMPLETE_WITHIN_SELECTED_CASES":
            reason = termination_reason(record.get("methods", {}))
            if reason is None:
                return
        elif reason == "HCHAIN_SCOPE_COMPLETE":
            # Legacy coverage may label budget/step cutoffs as completion.
            reason = termination_reason(record.get("methods", {}))
            if reason is None:
                return
            if reason == "HCHAIN_SCOPE_COMPLETE" and record.get("scientific_scope_complete") is False:
                reason = "HCHAIN_INPUTS_EXHAUSTED"
        reasons[ident] = reason

    methods = {method: row["stop_reason"] for method, row in (results or {}).items()}
    local_withheld = exhausted if "WAITING_FOR_INPUTS" in methods.values() else None
    local_reason = termination_reason(methods, exhausted=bool(local_withheld))
    if local_reason is None:
        return
    outcomes = {*reasons.values(), local_reason}
    if "HCHAIN_INPUTS_EXHAUSTED" in outcomes:
        reason = "HCHAIN_INPUTS_EXHAUSTED"
    elif "EXPLICIT_STEP_LIMIT" in outcomes:
        reason = "EXPLICIT_STEP_LIMIT"
    elif "Q3_BUDGET_EXHAUSTED" in outcomes:
        reason = "Q3_BUDGET_EXHAUSTED"
    elif outcomes == {"HCHAIN_SCOPE_COMPLETE"}:
        reason = "HCHAIN_SCOPE_COMPLETE"
    else:
        return
    record = dict(reason=reason, scientific_scope_complete=reason == "HCHAIN_SCOPE_COMPLETE",
                  partitions=reasons, methods=methods)
    if local_withheld:
        record["withheld"] = local_withheld
    write_scope_termination(run, record, selection)


def stream_ready_in_wave(screen, settings, spec, executor):
    """A screened wave may only stream with an explicit new ordering policy.

    Finite Q3 budgets retain the original all-ready ordering; the exclusion
    set is frozen until the active selector returns.
    """
    if not getattr(executor,'supports_nonblocking_prefetch',False):
        return False
    if screen is None:
        return True
    return (settings.get('screened_ready_streaming') is True
            and all(spec['max_new_q3_per_method'].get(method)=='UNLIMITED'
                    for method in spec['methods']))


class PredecessorQ3Recovery:
    """Import ended predecessor Q3 history, optionally beside executor startup.

    A background import works on private copies of the candidate rows, routes
    and expected identities; join() merges them under the executor lock. The
    result, checks and failures are those of the ordinary synchronous import.
    A restored task delivered before join() sees these routes as not yet
    installed, like cases prepared in this RUN before install_ready(). Its
    transfer-validation key holds the expected identity, so the selector's
    answer after join() is re-ingested against the complete identity.
    """
    def __init__(self, history, plan, sources, run, rows, routes, expected, existing, *,
                 seed_aliases, input_cache, background, startup_history=None):
        self.history, self.sources, self.background = history, sources, background
        self.rows, self.routes, self.expected = rows, routes, expected
        self.startup = startup_history or StartupHistory()
        self.started = startup_mark()
        self.cache = history.predecessor_transfer_cache(run, sources)
        if background:
            # recover() only updates candidate rows and adds routes and
            # expected identities; join() applies exactly those differences.
            self.before = ({cid: dict(row) for cid, row in rows.items()},
                           {method: len(rules) for method, rules in routes.items()}, dict(expected))
            private = ({cid: dict(row) for cid, row in rows.items()},
                       {method: list(rules) for method, rules in routes.items()}, dict(expected))
        else:
            private = rows, routes, expected
        self.private = private
        work = lambda: self._recover(plan, *private, list(existing), seed_aliases, input_cache)
        if background:
            pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='pbs-q3-history')
            self.future = pool.submit(work)
            pool.shutdown(wait=False)
        else:
            self.result = work()

    def _recover(self, plan, rows, routes, expected, existing, seed_aliases, input_cache):
        result = self.history.recover(plan, self.sources, rows, routes, expected, existing,
                                      seed_aliases=seed_aliases, input_cache=input_cache,
                                      transfer_cache=self.cache)
        self.cache.save()
        self.ended = startup_mark()
        return result

    def join(self, executor):
        waited = time.monotonic()
        if self.background:
            self.result = self.future.result()
            rows, routes, expected = self.private
            rows_before, routes_before, expected_before = self.before
            with executor.state.cv:  # restored tasks may read routes concurrently
                for cid, row in rows.items():
                    self.rows[cid].update({k: v for k, v in row.items() if k not in rows_before[cid]
                                           or rows_before[cid][k] != v})
                for method, rules in routes.items():
                    self.routes[method].extend(rules[routes_before[method]:])
                self.expected.update({k: v for k, v in expected.items()
                                      if k not in expected_before or expected_before[k] != v})
        recovered, holds, _ = self.result
        sealed = getattr(self.cache, 'sealed', None)
        self.startup.finish('q3', self.started, end=self.ended, predecessors=len(self.sources),
                              recovered=len(recovered), transfer_cache_hits=self.cache.hits,
                              transfer_cache_misses=self.cache.misses,
                              adopted_receipt_hits=getattr(getattr(self.cache,'adopted',None),'hits',0),
                              sealed_predecessors=getattr(sealed, 'hits', 0),
                              unsealed_predecessors=getattr(sealed, 'misses', 0),
                              background=self.background,
                              join_wait_seconds=round(time.monotonic()-waited, 3))
        return self.result



STARTUP_PREFETCH_DIRECTORIES = ('cases', 'signals', 'prices', 'price_models', 'matched_price_models',
                                'technical-stop-history')


def start_startup_prefetch(run, *, workers=16, batch=256, startup_history=None):
    """Read the round's small startup inputs in parallel to warm the page cache.

    Startup then verifies them serially (signal inputs, price records). On a
    node that has not read them yet, each NFS open costs ~11 ms, so 21k cases
    took tens of minutes; 24 parallel readers warmed 56k files in 41 s. This
    reads only, never blocks startup, and is a no-op cost on a warm node.
    """
    def paths():
        for name in STARTUP_PREFETCH_DIRECTORIES:
            for directory, _, files in os.walk(run/name):
                for file in files:
                    yield os.path.join(directory, file)

    def read(chunk):
        count = size = 0
        for path in chunk:
            try:
                with open(path, 'rb') as stream:
                    while block := stream.read(1 << 20):
                        size += len(block)
                count += 1
            except OSError:
                pass
        return count, size

    def warm():
        started = startup_mark()
        files = size = 0
        try:
            with ThreadPoolExecutor(workers, thread_name_prefix='startup-prefetch') as pool:
                pending, chunk = [], []
                for path in paths():
                    chunk.append(path)
                    if len(chunk) == batch:
                        pending.append(pool.submit(read, chunk))
                        chunk = []
                    if len(pending) >= 4*workers:
                        done = pending.pop(0).result()
                        files, size = files+done[0], size+done[1]
                if chunk:
                    pending.append(pool.submit(read, chunk))
                for future in pending:
                    done = future.result()
                    files, size = files+done[0], size+done[1]
        except OSError:
            pass
        (startup_history or StartupHistory()).finish('prefetch', started, files=files, bytes=size)

    thread = Thread(target=warm, name='startup-prefetch', daemon=True)
    thread.start()
    return thread

def run_round(root, run, problem, spec, extra, *, make_executor, plan_only=False, partition=None,
              pbs_held_methods=(), startup_history=None):
    history_log = startup_history or StartupHistory()
    settings = spec["hchain"]
    plan_started = startup_mark()
    plan, cases = selected_plan(settings, problem, spec["methods"])
    if startup_history is not None:
        history_log.finish('plan', plan_started, cases=len(cases))
        make_executor = partial(make_executor, startup_history=startup_history)
    # Absence means the legacy price contract, even when all ordinary
    # exploratory/registration flags are true. Omit a false field from
    # preparation packets to preserve their pre-existing request identity.
    plan = scope.effective_price_domain_plan(settings, plan)
    from trottertracks.rpe_pbs_paths import adaptive_kappa_percent
    percent = adaptive_kappa_percent(settings)
    cost_incumbents = legacy_io.method_cost_incumbents_with_peers(root, settings, plan, problem, spec["methods"])
    rows = {case["id"]: candidate(plan, case) for case in cases}
    from trottertracks.rpe_pbs_offline import fixed_case_selection
    selection = settings.get('partition_case_selection')
    if selection is None and 'case_ids' in settings:
        selection = fixed_case_selection(plan, spec)
    if partition is not None:
        selection = fixed_case_selection(plan, partition['round'])
    if plan_only:
        run.mkdir(parents=True, exist_ok=True)
        write(run / "HCHAIN_PLAN.json", dict(owner=plan["owner"], scientific_calls=0,
            candidates=dict(Counter(row["method"] for row in rows.values()))))
        return
    if spec.get("science_approved") is not True:
        raise ValueError("Use the ordinary Start or Resume for an executing H-chain round")
    if partition is None:
        partition = partition_for_run(run, spec)
        if partition is not None:
            from trottertracks.rpe_pbs_offline import restrict_round, publish_partition_view
            local = [part for part in partition["parts"] if part["owner"] == "central"]
            if local:
                local_spec = restrict_round(partition, local)
                return run_round(root, run, problem, local_spec, extra,
                                 make_executor=make_executor, partition=partition)
            runtime = dict(spec, executor=dict(spec["executor"], distributed=dict(
                spec["executor"]["distributed"], pbs_offline_plan=partition)))
            executor, _ = make_executor(root, run, {m: [] for m in spec["methods"]}, {}, problem, runtime)
            try:
                write(run / "ROUND_RESULT_CENTRAL.json", dict(methods={}, scope_owner=plan["owner"]))
                complete = wait_partition(run, executor)
            finally:
                executor.finish()
            publish_partition_view(run)
            if complete and not (run / "STOP_REQUESTED.json").exists():
                finish_parent_partition(run, executor.pbs_manager, partition, selection=selection)
            return
    held_results = {}
    if pbs_held_methods:
        if partition is not None or 'case_ids' not in settings:
            raise ValueError('Method holds require an independent PBS package')
        from trottertracks.rpe_saved_report import read_saved_report, resume_checkpoint
        checkpoint = resume_checkpoint(run/'ROUND_RESULT.json')
        if checkpoint is not None and checkpoint['full_report_pending']:
            # The scheduler has already fenced these methods. Their original
            # accepted Q3 receipts are untouched, even if a full report is
            # still being produced. Never treat a stale full report as the
            # latest hold state.
            previous = {m: dict(row, resume_records_exported=False,
                                exact_result_source='original queue ledger and accepted job receipts')
                        for m, row in checkpoint['methods'].items()}
        else:
            previous = read_saved_report(run/'ROUND_RESULT.json', parse_int=optimizer._outcome_int)['methods']
        for method in pbs_held_methods:
            if (method not in spec['methods'] or previous[method]['stop_reason'] not in
                    ('UNKNOWN_RESULT','STALE_JOB_NEEDS_REVIEW','NO_ROUTE_ADAPTER')):
                raise ValueError('PBS method hold differs from saved result')
            held_results[method] = previous[method]
    search_methods = [method for method in spec['methods'] if method not in held_results]
    provider, worker = load_provider(scope.provider_root(settings), *( [plan["provider_contract"]] if plan.get("provider_contract") else []))
    if settings.get('common_price_registration') is True:
        from trottertracks.rpe_hchain_prices import features, fit_models
        provider = SimpleNamespace(**(vars(provider) | dict(features=features, price_models=partial(fit_models, provider))))
    q3_budgets = spec.get('max_new_q3_per_method', {})
    unlimited = bool(search_methods) and all(q3_budgets.get(method) == 'UNLIMITED' for method in search_methods)
    plan = prioritize_scoped_cases(plan, settings, unlimited=unlimited)
    if settings.get("price_policy"):
        plan = dict(plan, price_policy=settings["price_policy"])
    shadow_reference = shadow_records = None
    shadow_guard = None
    revision_mode = plan.get('price_policy', {}).get('revision_mode', 'OFF')
    requested_phase = plan.get('phase2_policy', {}).get('mode', 'OFF')
    shadow = settings.get('shadow_determination')
    if ('APPLY' not in (revision_mode, requested_phase)
            and (shadow or 'SHADOW' in (revision_mode, requested_phase))):
        from trottertracks.rpe_hchain_price_wave import ShadowGuard
        shadow_guard = ShadowGuard(run, True)

    def optional_shadow(stage, action):
        return shadow_guard.call(stage, action) if shadow_guard is not None else action()

    if shadow:
        def load_shadow():
            from trottertracks.rpe_hchain_live_shadow import load_prices
            return load_prices(shadow, settings['plan']['path'], settings['provider_source']['commit'])
        loaded = optional_shadow('load_prices', load_shadow)
        if loaded is not None:
            shadow_reference, shadow_records = loaded
            plan = dict(plan, price_policy=shadow_reference['policy'],
                        phase2_policy=dict(mode='SHADOW', minimum_direct_paths=8,
                                           max_direct_paths=32, require_all_direct_rounds=True))
    full_plan = plan
    seed_cases = list(cases)
    adaptive = None
    pbs_history = []
    inherited_adaptive_only = False
    if any(settings.get(k) for k in ('pbs_continuation_parent','pbs_preparation_predecessors','pbs_q3_predecessors')):
        import rpe_hchain_pbs_history as pbs_history_io
        coverage_started = startup_mark()
        pbs_history_io.check_predecessor_coverage(settings)
        history_log.finish('coverage', coverage_started)
    if settings.get('pbs_q3_predecessors'):
        pbs_history = list(pbs_history_io.predecessors(
            settings, full_plan, worker, evaluation_policy=spec['executor'].get('q3_evaluation_policy'),
            selected_seed_ids=(case['id'] for case in seed_cases)))
        # Earlier RUNs' adopted PASS costs (all packages) may only lower the
        # method ceilings, through the same exact gate as same-RUN peer hints.
        ceilings_started = startup_mark()
        hints = legacy_io.predecessor_cost_hints([part for ref, part, _, _ in pbs_history
                                                   if 'h2_q3_owner' not in ref and 'q3_owner' not in ref],
                                                  spec['methods'])
        adopted = legacy_io.merge_cost_hints(cost_incumbents, hints, root, settings, plan, problem, spec['methods'],
                                             ended=True)
        history_log.finish('cost_incumbents', ceilings_started, hints=len(hints), adopted=adopted,
                           ceilings={m: optimizer.jsonable(r['cost']) for m, r in sorted(cost_incumbents.items())})
    if settings.get('adaptive_kappa') is True and 'PR_DF' in spec['methods']:
        from trottertracks.rpe_hchain_adaptive_scope import AdaptiveCases
        checkpoint = run/'ADAPTIVE_CASES.json'
        protected = None
        if (settings.get('deduplicate_untried_legacy_seeds') is True and not checkpoint.exists()
                and not (ledger_path(run, write=False, retry=True).exists()
                         or any((run/name).exists() for name in ('jobs','ROUND_RESULT.json','ROUND_RESULT.json.gz')))):
            from rpe_hchain_pbs_history import protected_seed_ids
            protected = protected_seed_ids(settings, full_plan, seed_cases, pbs_history, extra, spec['executor'])
        if pbs_history:
            adaptive, inherited_adaptive_only = pbs_history_io.restore_adaptive(
                full_plan, seed_cases, worker, checkpoint, settings, pbs_history, protected_seeds=protected)
        else:
            adaptive = AdaptiveCases(full_plan, seed_cases, worker, run/'ADAPTIVE_CASES.json', settings['plan']['sha256'],
                                     preserve_seed=bool(settings.get('legacy')), protected_seeds=protected)
        if protected is not None and not checkpoint.exists():
            adaptive.save()
        if adaptive.rule is not None and settings.get('adaptive_kappa_rule') != adaptive.rule:
            raise ValueError('Cannot remove or change the active κ rule on resume')
        cases = adaptive.physical_cases
        rows = {case['id']: candidate(full_plan, case) for case in cases}
    if settings.get('adaptive_price_calibration') is True:
        from trottertracks.rpe_hchain_adaptive_price import designs
        plan = dict(plan, adaptive_price_calibration=True, designs=designs(plan['cases'], worker))
    seed_plan = provider.select_cases(plan, [c for c in seed_cases if adaptive is None or c['id'] not in adaptive.aliases])
    plan = provider.select_cases(plan, cases)
    if adaptive is not None and plan.get('exploration_priority'):
        plan = dict(plan, exploration_priority=dict(plan['exploration_priority'], **{
            c['id']: 1 for c in cases if c['id'] not in plan['exploration_priority']}))
    initial_price_plan = plan if settings.get('adaptive_price_calibration') is True else None
    exploratory = settings.get('exploratory_cost') is True
    routes = {method: [] for method in spec["methods"]}
    expected, results, withheld = {}, {}, {}
    selected = set(rows)
    inherited = {}
    history_inputs = Q3HistoryInputCache()
    legacy_io.verify_summary_predecessors(settings, seed_cases)
    legacy = legacy_io.checked(settings, full_plan, verify_files=True,
                               receipt_plan=seed_plan if "case_ids" in settings else None,
                               cache_path=run/"LEGACY_HASH_CACHE.json")
    if legacy is not None:
        if "case_ids" in settings:
            directory, history = legacy
            legacy = directory, legacy_io.selected_history(history, rows)
        legacy_io.restore_receipts(run, legacy, plan=seed_plan if "case_ids" in settings else None,
                                   available_only=legacy_io.summary_continuation(settings),
                                   cache_path=run/'LEGACY_RECEIPT_HASH_CACHE.json')
        legacy_io.install(plan, legacy, rows, routes, expected, input_cache=history_inputs)
        if legacy_io.summary_continuation(settings):
            legacy=legacy[0],legacy_io.recovered_summary_holds(settings,legacy[1],rows)
        history = legacy[1]
        inherited = dict(source_job=history["source_job"], spent=history["spent"],
                         recovered=len(history["records"]), held=len(history["holds"]))
        if legacy_io.summary_continuation(settings):
            recovered,charges,rejected=legacy_io.recovered_summary_records(
                settings,plan,history,rows,routes,expected,input_cache=history_inputs)
            history=dict(history,spent=dict(Counter(history['spent'])+Counter(charges)))
            inherited['spent']=history['spent']
            # Only adopt summary values for candidates whose exact prepared
            # packets can be installed. Other previously tried allocations
            # remain holds, while independent allocations can continue.
            unavailable = [record for record in history['records'] if record['configuration_id'] in selected
                           and record['configuration_id'] not in history['cases']]
            additional_holds = [dict(configuration_id=r['configuration_id'],N_X=r['N_X'],N_Y=r['N_Y'],
                method=rows[r['configuration_id']]['method'], job_id=Path(r.get('job') or 'accepted-summary').name,
                parent_directory=str(legacy[0]),reason='ACCEPTED_SUMMARY_INPUTS_UNAVAILABLE') for r in unavailable]
            extra = [*extra, *(dict(record, source='ACCEPTED_CENTRAL_SUMMARY') for record in history['records']
                               if record['configuration_id'] in selected and record['configuration_id'] in history['cases']),*recovered]
            inherited.update(accepted_summary_continuation=True,summary_inputs_unavailable=len(unavailable),
                             recovered=inherited['recovered']-len(unavailable)+len(recovered),
                             recovered_summary_imports=len(recovered),rejected_summary_imports=rejected)
            legacy = legacy[0], dict(history, holds=[*history['holds'],*additional_holds])
        else:
            extra = [*extra, *(record for record in history["records"] if record["configuration_id"] in selected)]
        spec = dict(spec, max_new_q3_per_method=legacy_io.remaining(spec["max_new_q3_per_method"], history))
    recovery = None
    pbs_holds = []

    def apply_recovery(result):
        nonlocal extra, spec
        recovered, holds, charged = result
        extra = [*extra, *recovered]
        spec = dict(spec,max_new_q3_per_method=legacy_io.remaining(spec["max_new_q3_per_method"], {'spent':charged}))
        inherited.update(pbs_q3_recovered=len(recovered),pbs_q3_held=len(holds),pbs_q3_spent=charged)
        return holds
    if pbs_history:
        # Same-RUN restart: the queue's QUEUED rows were registered against
        # this same ended history, and the frozen preparation graph and the
        # UNLIMITED budgets do not depend on it. Read it while the executor
        # and its restored rows start; new proposals wait for the join below.
        background = ((run/'distributed/PREPARATION_GRAPH.json').is_file()
                      and all(v == 'UNLIMITED' for v in spec['max_new_q3_per_method'].values()))
        recovery = PredecessorQ3Recovery(pbs_history_io, full_plan, pbs_history, run, rows, routes, expected, extra,
                                         seed_aliases=adaptive.aliases if adaptive is not None else (),
                                         input_cache=history_inputs, background=background, startup_history=history_log)
        if not background:
            pbs_holds = apply_recovery(recovery.join(None))
            recovery = None
    del history_inputs
    distributed = spec["executor"]["distributed"]
    if partition is not None:
        distributed = dict(distributed, pbs_offline_plan=partition)
        spec = dict(spec, executor=dict(spec["executor"], distributed=distributed))
    if distributed.get("live_q3_readiness") is True:
        distributed = dict(distributed)
        # Dynamically generated requests need their own real-input readiness check.
        distributed.setdefault("host_eligibility", {"schema": "RPE_Q3_HOST_ELIGIBILITY_V1", "jobs": {}})
        pbs = distributed.get("pbs")
        if pbs:
            from trottertracks.rpe_pbs import namespaced_remote_root, prefix_cache_path
            distributed.setdefault("pbs_pinned_settings", pbs)
            remote_root = namespaced_remote_root(pbs, run)
            workers = []
            for declaration in pbs["workers"]:
                profile = dict(declaration["profile"])
                profile.setdefault("prefix_cache_directory", prefix_cache_path(remote_root, declaration["host_id"]))
                workers.append(dict(declaration, profile=profile))
            distributed["pbs"] = dict(pbs, workers=workers)
        spec = dict(spec, executor=dict(spec["executor"], distributed=distributed))
    screen = price_screen(provider, seed_plan if adaptive is not None else plan, run, settings, full_plan=full_plan)
    excluded = screen.update() if screen is not None else set()
    receipt_pruned = {}
    receipt_skip_cells = set()
    from rpe_hchain_preparation_reuse import keeper_resource_predecessors, seed_prior_worker_resources
    resource_settings = settings
    if (allocation := os.environ.get('RPE_HCHAIN_RESOURCE_ALLOCATION')) and not ledger_path(run, write=False, retry=True).is_file():
        predecessors = keeper_resource_predecessors({'pbs':{'allocation_dir':allocation}})
        if predecessors:
            resource_settings = dict(settings, pbs_preparation_predecessors=[
                *settings.get('pbs_preparation_predecessors', ()), *predecessors])
    resource_prior_dirs=[(Path(root) / p).resolve() for p in spec['executor'].get('prior_run_dirs', ())]
    if os.environ.get('RPE_PBS_INDEPENDENT_PREPARATION')=='1':
        seed_prior_worker_resources(run,resource_settings,distributed,resource_prior_dirs,resume_existing=True)
    else:
        seed_prior_worker_resources(run,resource_settings,distributed,resource_prior_dirs)
    if legacy is not None and os.environ.get('RPE_PBS_INDEPENDENT_PREPARATION')!='1':
        # Legacy Q3_MEMORY receipts have no physical-host binding. Retain
        # their historical evidence, not measured local admission credit.
        legacy_io.seed_local_worker(legacy, distributed)
    # Runtime-only start fence: the durable graph and scientific scope never change.
    distributed = dict(distributed, hchain_initialize_priority=True)
    transition = set()
    if adaptive is not None and percent is not None:
        transition = adaptive.retired_ids if adaptive.rule else adaptive.redundant_midpoints(percent)
        if transition:
            distributed['hchain_kappa_transition'] = True
    finish_small = distributed.get('finish_small_scaled_points') is True
    if held_results:
        distributed['pbs_held_methods'] = list(held_results)
    startup_timing = os.environ.get('RPE_PBS_INDEPENDENT_PREPARATION') == '1'
    independent_round = partition is None and 'case_ids' in settings and startup_timing
    screen_options = settings.get('phase1_screening') or {}
    parallel_enabled = (independent_round and (screen_options.get('parallel_terminal')
                                               or screen_options.get('parallel_cost'))
                        and spec.get('science_approved') is True)
    if parallel_enabled:
        # Fence restored determination jobs before the first worker poll.
        distributed['hchain_parallel_terminal'] = True
    spec = dict(spec, executor=dict(spec["executor"], distributed=distributed))
    if startup_timing:
        start_startup_prefetch(run, startup_history=history_log)
    executor_started = startup_mark()
    executor, optimize = make_executor(root, run, routes, expected, problem, spec)
    if enable_index := getattr(executor, 'enable_selector_replay_index', None):
        enable_index(settings['plan']['sha256'])
    if startup_timing:
        history_log.finish('executor', executor_started)
    if adaptive is not None:
        executor.adaptive_kappa_required = True
    if legacy is not None:
        executor.prior_q3_holds.extend(row for row in legacy[1]["holds"] if row["configuration_id"] in selected)
    if pbs_holds:
        executor.prior_q3_holds.extend(pbs_holds)
    if inherited:
        write(run / "HCHAIN_INHERITED.json", inherited)
    sigint = signal.signal(signal.SIGINT, lambda *_: None) if (run / "CONTROLLER_CONFIG.json").exists() else None
    result_path = run / ("ROUND_RESULT_CENTRAL.json" if partition is not None else "ROUND_RESULT.json")
    progress_path = run / 'ROUND_PROGRESS.json'
    from trottertracks.rpe_saved_report import report_policy, read_method_checkpoint
    from rpe_hchain_async_report import AsyncReport, method_state
    reporting = report_policy(settings, independent=independent_round)
    async_report = AsyncReport(result_path) if reporting['asynchronous'] else None
    previous_method_state = read_method_checkpoint(result_path) if async_report else {}
    deferred_results = {}
    adaptive_price_cache = {}
    matched_price_cache = {}
    revisions = None
    revision_cache = {}
    phase_mode = plan.get('phase2_policy', {}).get('mode', 'OFF')
    decision_wave = determination_backend = None

    def initialize_determination():
        revisions = None
        decision_wave = determination_backend = None
        try:
            if plan.get('price_policy', {}).get('revision_mode', 'OFF') != 'OFF':
                from trottertracks.rpe_hchain_price_wave import RevisionWave
                revisions = RevisionWave(plan, run)
                if shadow_records is not None:
                    revisions.record(shadow_records)
            if phase_mode not in ('OFF', 'SHADOW', 'APPLY') or (phase_mode != 'OFF' and
                    (revisions is None or revisions.mode != phase_mode)):
                raise ValueError('Determination requires a matching price revision mode')
            if phase_mode != 'OFF':
                from trottertracks.rpe_phase2_wave import DecisionWave
                decision_wave = DecisionWave(run, revisions.policy.sha256, plan['phase2_policy'])
                if phase_mode == 'APPLY':
                    from rpe_hchain_phase2_backend import Backend
                    determination_backend = Backend(run,executor,settings,decision_wave,revisions)
            return revisions, decision_wave, determination_backend
        except Exception:
            if revisions is not None:
                revisions.ledger.close()
            raise

    initialized = optional_shadow('initialize', initialize_determination)
    if initialized is not None:
        revisions, decision_wave, determination_backend = initialized
    else:
        phase_mode = 'OFF'
    determination_status = {}
    determination_rows = {}
    phase2_grid, phase2_neighbors, phase2_search_changes = {}, {}, set()

    last_determination_wave = {}

    def clear_failed_shadow():
        nonlocal revisions, decision_wave, phase_mode
        if shadow_guard is None or shadow_guard.failure is None:
            return
        if revisions is not None:
            try:
                revisions.ledger.close()
            except Exception:
                pass
        revisions = decision_wave = None
        phase_mode = 'OFF'
        determination_status.clear()
        determination_status.update(status='SHADOW_DISABLED', failure=shadow_guard.failure)

    clear_failed_shadow()

    def note_determination():
        if hasattr(executor, 'note_search_progress') and (revisions is not None or determination_status):
            summary = dict(prices=revisions.summary if revisions is not None else {}, **determination_status)
            if shadow_guard is not None and shadow_guard.failure is not None:
                try:
                    executor.note_search_progress('determination', summary)
                except Exception:
                    pass
            else:
                optional_shadow('status', lambda: executor.note_search_progress('determination', summary))
                clear_failed_shadow()

    note_determination()

    def update_determination(*, phase1_ready=True):
        optional_shadow('update_determination', lambda: _update_determination(phase1_ready=phase1_ready))
        clear_failed_shadow()
        note_determination()

    def _update_determination(*, phase1_ready=True):
        if phase_mode == 'OFF':
            return
        from trottertracks.rpe_hchain_determination import apply_frontier, grid_geometry, phase1_wave, record_wave, wave_price_inputs
        method_rows = tuple(result.get('by_configuration', ()) for result in results.values())
        price_generation = revisions.ledger.db.total_changes
        old_rows=last_determination_wave.get('sources',())
        same_wave = (len(old_rows)==len(method_rows) and all(a is b for a,b in zip(old_rows,method_rows)) and
                     last_determination_wave.get('signature') == (len(cases),price_generation,phase1_ready))
        changed = determination_backend.collect() if determination_backend is not None else False
        if same_wave and not changed:
            return
        physical = {c['id']:c for c in cases if adaptive is None or c['id'] not in adaptive.retired_ids}
        revisions.register(provider,full_plan,[c for c in physical.values() if c['id'] in rows],rows,all_methods=True)
        source = [row for group in method_rows for row in group]
        if determination_backend is not None:
            determination_backend.update_inputs(full_plan,physical,source)
        last_determination_wave.update(sources=method_rows, signature=(len(cases),revisions.ledger.db.total_changes,phase1_ready))
        anchors = {f"{method}/{r['M']}":r['configuration_id'] for method,result in results.items()
                   for r in result.get('scaled_shots',{}).get('estimated_order',()) if r.get('leads_horizon')}
        minimum_paths = decision_wave.policy.get('minimum_direct_paths', 0)
        price_inputs = wave_price_inputs(revisions.current, minimum_paths)
        groups, updated = phase1_wave(physical, source, revisions.current,historical_incumbents=anchors,
                                      minimum_direct_paths=minimum_paths, inputs=price_inputs)
        if adaptive is not None:
            projected = {'PR_DF':dict(by_configuration=updated)}
            if phase_mode == 'SHADOW':
                from trottertracks.rpe_hchain_adaptive_scope import kappa_frontier
                from trottertracks.rpe_kappa_schedule import _frac
                maximum = adaptive.plan['scope'].get('maximum_kappa')
                frontier = kappa_frontier(adaptive.search_cases, projected, adaptive.aliases,
                                         relative_percent=percent,
                                         maximum=None if maximum is None else _frac(maximum))
            else:
                frontier = adaptive.frontier(projected)
            apply_frontier(groups, frontier)
            determination_status['shadow_kappa'] = dict(Counter(row['status'] for row in frontier))

        record_wave(run, decision_wave.policy_id, groups)
        determination_rows.clear()
        determination_rows.update((r['configuration_id'], r) for r in updated if 'determination_kappa' in r)
        from fractions import Fraction
        from rpe_hchain_q3 import EPSILON
        logical = adaptive.search_cases if adaptive is not None else cases
        geometry = grid_geometry(logical, source, adaptive.aliases if adaptive is not None else None)
        estimates = determination_price_estimates(executor, full_plan, physical, settings)
        decided = decision_wave.plan(groups, physical, revisions.current, estimates=estimates,
                                     threshold=Fraction(EPSILON)**2,geometry=geometry,inputs=price_inputs)
        if determination_backend is not None and not executor._user_stop_requested():
            from trottertracks.rpe_hchain_mapper import family_key
            from trottertracks.rpe_phase2_decision import allocation_id
            new_grid, new_neighbors = {}, {}
            price_candidates = []
            for cohort,item in decided.items():
                action=item['next']
                if cohort.startswith('PR_DF/') and action and action['kind']=='PRICE' and action['stage']=='P2':
                    price_candidates.append(dict(configuration_id=action['configuration_id'],allocations=[
                        dict(N_X=action['N_X'],N_Y=action['N_Y'],status='MODEL_BOUND_MEETS_ADOPTED_THRESHOLD')]))
                failed = set(item['mse_failed']) | {e['allocation'] for e in item['events']
                                                if e['kind']=='INCONCLUSIVE_AT_MAX_PRECISION'}
                for a in groups[cohort]['allocations']:
                    if a['mse']=='INCONCLUSIVE' and allocation_id(a) in failed:
                        g = new_grid.setdefault(a['configuration_id'],{})
                        g.setdefault('phase2_grid_failures',[]).append((tuple(a['N_X']),tuple(a['N_Y'])))
                returned=item.get('phase1_return') or {}
                if returned.get('k') is not None or returned.get('kappa'):
                    cid=item['incumbent']['configuration_id']
                    if returned.get('k') is not None:
                        new_grid.setdefault(cid,{})['phase2_lower_k']=returned['k']
                    if returned.get('kappa'):
                        new_neighbors[family_key(physical[cid])] = returned['kappa']
            revisions.determination_price_candidates = price_candidates
            if new_grid!=phase2_grid or new_neighbors!=phase2_neighbors:
                phase2_search_changes.update(physical[cid]['method'] for cid in set(new_grid)|set(phase2_grid)
                                             if cid in physical and new_grid.get(cid)!=phase2_grid.get(cid))
                if new_neighbors!=phase2_neighbors:
                    phase2_search_changes.add('PR_DF')
                phase2_grid.clear()
                phase2_grid.update(new_grid)
                phase2_neighbors.clear()
                phase2_neighbors.update(new_neighbors)
            # Independent PBS controllers share the reservation's process affinity.
            slots = len(os.sched_getaffinity(0))
            decision_wave.dispatch(decided,slots,phase1_ready,submit=determination_backend.submit,
                                   cancel=determination_backend.cancel)
            for item in decided.values():
                if item['next'] and item['next']['id'] in determination_backend.holds:
                    item['work_wait'] = determination_backend.holds[item['next']['id']]
        compact = {}
        for group,decision in decided.items():
            compact[group] = {k:(len(v) if k in ('eliminated_by_bound','dominated_inconclusive','failed','mse_failed') else v)
                              for k,v in decision.items()}
        for decision in compact.values():
            decision['events'] = [dict(event, allocations=len(event['allocations']))
                                  if isinstance(event.get('allocations'), list) else event
                                  for event in decision.get('events', ())]
        determination_status.update(phase2=compact)
        if shadow_reference is not None:
            from trottertracks.rpe_phase2_decision import historical_price_actions
            from trottertracks.rpe_hchain_determination import digest
            observed = {a['configuration_id'] for g in groups.values() for a in g['allocations']
                        if a['mse']=='MODEL_BOUND_MEETS_ADOPTED_THRESHOLD'}
            evidence = dict(configurations=len(source), cohorts=compact,
                            kappa=frontier if adaptive is not None else [],
                            projected_status=determination_status.get('shadow_kappa'))
            if set(shadow_reference.get('challengers', ())) <= observed and all(
                    groups.get('PR_DF/'+m,{}).get('provisional_incumbent')
                    for m in shadow_reference.get('leaders',{})):
                evidence['historical_price_actions'] = historical_price_actions(
                    shadow_reference, groups, revisions.current)
            write(run/'SHADOW_ALIGNMENT.json', evidence, compact=True, only_changed=True)
            determination_status['alignment'] = dict(path=str(run/'SHADOW_ALIGNMENT.json'),
                                                    sha256=digest(evidence),
                                                    configurations=len(source))

    def revised_outcomes(outcomes):
        if revisions is None or revisions.mode != 'APPLY' or 'PR_DF' not in outcomes:
            return outcomes
        source = outcomes['PR_DF']
        rows_to_project = source.get('by_configuration', ())
        if phase_mode=='APPLY':
            updated = []
            for row in rows_to_project:
                saved = determination_rows.get(row['configuration_id'])
                if saved is not None and saved.get('allocations') is row.get('allocations'):
                    updated.append(dict(row, determination_kappa=saved['determination_kappa']))
                elif row.get('best') or row.get('closure_screening_best') or row.get('unresolved_competitors'):
                    # A settle notice can arrive before the complete wave. Only its
                    # bound shot vector can supply a comparable price and status.
                    updated.append(dict(row,determination_kappa=dict(status='PENDING',closure_screening_cost=None)))
                else:
                    updated.append(row)
        else:
            updated = revisions.decision_rows(rows_to_project)
        return dict(outcomes, PR_DF=dict(source, by_configuration=updated))

    nonpositive_prices = {}
    matched_recovery = {}
    def report(*, final=False, wave=False, target=None):
        # A generation writer has no executor/DB access and only touches its
        # unique directory. Final scientific termination still verifies.
        if final and target is None and (verify_index := getattr(executor, 'verify_selector_replay_index', None)):
            verify_index()
        timing = dict(mode='full', aggregation_seconds=0., frontier_seconds=0.,
                      projection_seconds=0., jsonable_seconds=0., sidecar_seconds=0., view_seconds=0.)
        started = time.monotonic()
        document=dict(methods=results, scope_owner=plan["owner"], fixed_case_selection=selection,
              ready=[cid for cid, row in rows.items() if row["ready"]], held_tasks=withheld, inherited=inherited,
              price_pruned=sorted(excluded - adaptive.retired_ids if adaptive is not None else excluded))
        if independent_round:
            document['report_policy'] = reporting
            if target is not None:
                document['report_generation'] = target.parent.name
                if final:
                    document['report_phase'] = 'STOPPED_SNAPSHOT'
        if any(row.get('resume_records_exported') is False for row in held_results.values()):
            document.update(resume_records_exported=False,
                            exact_result_source='original queue ledger and accepted job receipts')
        if revisions is not None or determination_status:
            document['determination'] = dict(prices=revisions.summary if revisions is not None else {}, **determination_status)
        if receipt_pruned:
            document['receipt_price_pruning'] = receipt_pruned
        if settings.get('matched_pr_price') is True:
            document['matched_pr_price'] = {cid: row['matched_pr_price'] for cid, row in rows.items()
                                             if 'matched_pr_price' in row}
        if settings.get('adaptive_kappa_planning') is True:
            from trottertracks.rpe_hchain_adaptive_scope import kappa_frontier
            frontier_started = time.monotonic()
            outcomes = {**results, **held_results}
            outcomes = revised_outcomes(outcomes)
            document['adaptive_kappa_frontier'] = (adaptive.frontier(outcomes) if adaptive is not None
                                                   else kappa_frontier(cases, outcomes, relative_percent=percent))
            timing['frontier_seconds'] = time.monotonic() - frontier_started
        if adaptive is not None:
            if adaptive.rule is not None:
                document.update(adaptive_kappa_rule=adaptive.rule, adaptive_kappa_activation=adaptive.activation)
            document['adaptive_case_ids'] = [c['id'] for wave in adaptive.waves for c in wave]
            document['adaptive_kappa_aliases'] = dict(adaptive.aliases)
        if initial_price_plan is not None:
            designs = {d['anchors'][0]['id']: d for d in initial_price_plan['designs']}
            designs.update({d['anchors'][0]['id']: d for d in plan['designs']})
            designs.update({d['anchors'][0]['id']: d for d in adaptive_price_cache.values()})
            document['adaptive_price_calibration'] = [
                dict(anchor_ids=[cell['id'] for cell in d['anchors']],
                     validation_q=None if d['holdout'] is None else d['holdout']['q'],
                     status=d.get('adaptive_status', 'NOT_STARTED'), reason=d.get('adaptive_reason'))
                for d in designs.values()]
        projected = time.monotonic()
        timing['aggregation_seconds'] = projected - started - timing['frontier_seconds']
        if not final and settings.get("compact_intermediate_reports") is True:
            from rpe_hchain_reporting import intermediate_report
            document=intermediate_report(document)
        document['methods'] = {**document['methods'], **held_results}
        timing['projection_seconds'] = time.monotonic() - projected
        from trottertracks.rpe_saved_report import write_streamed_report, write_report_archive, write_methods_sidecar
        destination = result_path if target is None else target
        writing = time.monotonic()
        if final and partition is None and settings.get("compressed_round_reports") is True:
            stat = write_report_archive(destination, document, return_stat=True, convert=True,
                                        hex_integers=reporting['hex_integers'])
        else:
            stat = write_streamed_report(destination, document, convert=True,
                                         hex_integers=reporting['hex_integers'])
        timing['write_seconds'] = time.monotonic()-writing
        timing['output_bytes'] = stat.st_size
        if target is None:
            # Retire the live checkpoint only after the full final report is
            # published. Its base revision also fences a crash here.
            try:
                from trottertracks.rpe_saved_report import resume_checkpoint_path
                write_methods_sidecar(result_path, optimizer.jsonable(
                    method_state(document['methods']), hex_integers=reporting['hex_integers']), stat=stat,
                    determination=optimizer.jsonable(document.get('determination'), hex_integers=reporting['hex_integers']))
                resume_checkpoint_path(result_path).unlink(missing_ok=True)
            except OSError:
                pass
            if independent_round:
                progress_path.unlink(missing_ok=True)
        viewing = time.monotonic()
        if partition is None:
            if target is None:
                publish_search_view(result_path, document, logical_run_id=spec.get("round_id"), report_stat=stat)
            elif (run/'APPLIED_SCOPE.json').is_file():
                from trottertracks.rpe_search_view import project_search_view
                try:
                    summary = project_search_view(run, destination, stat, document,
                                                  logical_run_id=spec.get('round_id'))
                    if summary is not None:
                        write(destination.with_name('SEARCH_MAP_SUMMARY.json'), summary, compact=True)
                except (OSError, ValueError, TypeError, KeyError, ArithmeticError):
                    pass  # display is optional
        timing['view_seconds'] = time.monotonic() - viewing
        return timing

    def checkpoint_report(*, stop=False):
        nonlocal previous_method_state
        from rpe_hchain_reporting import wave_progress
        outcomes = {**results, **held_results, **deferred_results}
        handoff = stop and report_handoff_for_run(run)
        state = method_state(outcomes, previous=previous_method_state,
                             execution_holds=getattr(executor, 'execution_holds', None),
                             prior_holds=getattr(executor, 'prior_q3_holds', ()),
                             handoff=handoff)
        # Replayed open handoffs need no duplicate report. For a held
        # generation, retain a full snapshot separately if available.
        if stop:
            holds = any(row.get('execution_holds') or row.get('prior_q3_holds')
                        or row.get('scaled_shots', {}).get('technical_recovery')
                        or any(item['allocations'] for item in row.get('unresolved', ()))
                        for row in state.values())
            render = (None if deferred_results or (not holds and defer_rollover_reports(outcomes, ledger_replayed=True))
                      else lambda path: report(final=True, target=path))
        else:
            progress = (wave_progress(outcomes, previous_methods=previous_method_state)
                        if settings.get('compact_intermediate_reports') is True else None)
            render = None
            if progress and not held_results and not any(getattr(executor, 'execution_holds', {}).values()):
                document = dict(report_phase='INTERMEDIATE', scope_owner=plan['owner'],
                                methods=progress, ready=sum(row['ready'] for row in rows.values()),
                                held_preparations=len(withheld))
                if revisions is not None or determination_status:
                    document['determination'] = dict(prices=revisions.summary if revisions is not None else {}, **determination_status)
                write(progress_path, document, compact=True, only_changed=True)
            else:
                progress_path.unlink(missing_ok=True)
                render = lambda path: report(target=path)
        import sqlite3
        sequence = None
        if ledger_sequence := getattr(executor.store, 'report_ledger_sequence', None):
            try:
                sequence = ledger_sequence()
            except (OSError, RuntimeError, sqlite3.Error):
                pass  # provenance watermark only; the ledger is authoritative
        generation = async_report.submit(state, render, stop=stop,
                                         stop_kind=('HANDOFF' if handoff else 'USER_STOP') if stop else None,
                                         ledger_sequence=sequence)
        previous_method_state = state
        return dict(mode='deferred' if render is None else 'asynchronous', generation=generation)
    try:
        if adaptive is not None and percent is not None:
            adaptive.retired_signals = activate_kappa_rule(adaptive, executor, settings['adaptive_kappa_rule'],
                transition, dict(settings, pr_price_domain_validation=full_plan.get('pr_price_domain_validation', False)),
                policy=revisions.policy if revisions is not None else None)
            excluded.update(adaptive.retired_ids)
        budgets = distributed["preparation"]["budgets"]
        graph_path = run / "distributed" / "PREPARATION_GRAPH.json"
        if adaptive is not None and adaptive.waves and not graph_path.is_file() and not inherited_adaptive_only:
            raise ValueError('Saved adaptive cases require the original preparation graph on Resume')
        preparation_plan = seed_plan if adaptive is not None else plan
        if legacy_io.summary_continuation(settings) and not graph_path.exists():
            # Prepared candidate packets already carry their fixed prices and
            # signals. Only the leaf closure needed by remaining candidates is
            # demanded again; shared leaves for those candidates are retained.
            preparation_plan = provider.select_cases(preparation_plan,[case for case in preparation_plan['cases']
                                                          if not rows[case['id']]['ready']])
        graph_plan = dict(preparation_plan, designs=[]) if exploratory else preparation_plan
        science_samples = None
        if independent_round and distributed.get('hchain_scientific_version_samples') is True:
            from trottertracks.rpe_hchain_science_samples import ScienceSamples
            try:
                science_samples = ScienceSamples(executor, run, budgets)
                executor.science_version_samples = science_samples
            except (OSError, sqlite3.Error, ValueError, KeyError, TypeError) as error:
                executor.log(event='HCHAIN_SCIENTIFIC_SAMPLING_UNAVAILABLE', reason=str(error))
        next_science_sample = 0.
        if not graph_path.exists() and settings.get("reuse_preparation_leaves") is True:
            from rpe_hchain_preparation_reuse import reuse_prior_leaves
            reuse_plan = (provider.select_cases(plan,[c for c in plan['cases'] if not rows[c['id']]['ready']])
                          if pbs_history and adaptive is not None else preparation_plan)
            reuse_started = startup_mark()
            reused = reuse_prior_leaves(executor,reuse_plan,settings,budgets,run)
            if pbs_history:
                history_log.finish('preparation', reuse_started, reused=reused)
        from trottertracks.rpe_preparation_queue import load_preparation_graph
        from trottertracks.rpe_q3_store import QueueConnectionBusy
        priorities_started = startup_mark()
        graph = (load_preparation_graph(graph_path) if graph_path.exists()
                 else task_graph(executor, graph_plan, run, worker, settings, budgets)
                 if preparation_plan["cases"] else dict(tasks=[]))
        # Preserve the frozen graph and its budget. The old H8 worker's
        # nearest-ready-candidate priority is an execution order only.
        small_price_size = settings.get("small_price_priority_size", 64)
        if type(small_price_size) is not int or small_price_size < 1:
            raise ValueError("small_price_priority_size must be positive")
        priority_descriptors = preparation_priority_descriptors(graph, executor)
        ordering = (saved_price_ordering(provider, initial_price_plan or plan, run, distributed)
                    if screen is None else None)
        ranks = preparation_priorities(graph, executor, plan, run, worker, screen,
            small_price_size=small_price_size, descriptors=priority_descriptors,
            ceilings=method_cost_ceilings(plan, cost_incumbents, results), q3_first=exploratory)
        # The rank table is complete before graph registration begins. Large
        # independent graphs must not keep already eligible leaves idle while
        # the remaining leaves are registered on the shared filesystem.
        registration_order = {
            task['name']: ranks[job]
            for task, (job, _, _) in zip(graph['tasks'], priority_descriptors)
        }
        install_preparation_priorities(executor, ranks)
        if startup_timing:
            # New claims, including restored QUEUED rows, start from here.
            history_log.finish('priorities', priorities_started, tasks=len(graph['tasks']))
        last_priority_refresh = time.monotonic()
        priority_dirty = ordering is not None
        last_ordering_report = None
        skip = None
        if screen is not None:
            def skip(request):
                return pruned_price_batch(request, screen.state["skip_price_cells"])
            mapping = executor.configure_preparation_graph(graph, skip=skip, registration_order=registration_order)
            requests = {mapping[task["name"]]: task["request"] for task in graph["tasks"]}
            pending = {job for job, request in requests.items() if not skip(request)
                       or (executor.store.row(job) or {}).get("state") not in (None, "CANCELLED")}
            retire_pruned_batches(executor, pending, requests, screen.state["skip_price_cells"],
                                  withheld=withheld, readiness_owner=plan["owner"])
        else:
            mapping = executor.configure_preparation_graph(graph, registration_order=registration_order)
            pending = set(mapping.values())
            requests = {mapping[task["name"]]: task["request"] for task in graph["tasks"]}
        fixed_graph_tasks = {mapping[task['name']]:task for task in graph['tasks']}
        receipt_retired_jobs = set()
        seen_audits = {(stage, cid, index) for _, stage, targets in priority_descriptors
                       for cid, index in targets}
        seen_adaptive_signals = set()
        rewatch_preparation_imports(executor.store, plan['owner'], pending, requests, seen_audits,
                                    seen_adaptive_signals,
                                    legacy_h4_run=run if plan['binding'].get('system') == 'H4' else None)
        if (independent_round
                and getattr(executor, 'distributed', {}).get('local_worker', {}).get('common_preparation_adapter')
                and hasattr(executor.store, 'hchain_price_reissue_targets')):
            from rpe_hchain_price_reissue import PriceReissues
            try:
                executor.hchain_price_reissues = PriceReissues(
                    executor, run, plan['owner'], settings['plan']['sha256'], requests.items())
            except (QueueConnectionBusy, OSError) as error:
                executor.log(event='HCHAIN_PRICE_REISSUE_INDEX_UNAVAILABLE', reason=str(error))
        dynamic_ranks = {}
        if adaptive is not None:
            submit_adaptive_signals(executor, seed_plan, adaptive, run, worker, settings, budgets,
                                    seen_adaptive_signals, pending, requests, dynamic_ranks=dynamic_ranks)
            if dynamic_ranks:install_preparation_priorities(executor,dict(ranks,**dynamic_ranks))
        if recovery is not None:
            # Join before the first new proposal: the optimizer, exact replays
            # and ready-candidate installation all read the imported history.
            executor.prior_q3_holds.extend(apply_recovery(recovery.join(executor)))
            write(run / "HCHAIN_INHERITED.json", inherited)
        receipt_pruning_enabled = ordering is not None and distributed.get('fixed_pf_receipt_pruning') is True
        receipt_protected_history = ({r.get('configuration_id') for r in extra}
                                     if receipt_pruning_enabled else set())
        # Keep the established wave ordering of capped searches. The common
        # unlimited path can prepare verified successors while Q3 continues.
        live_unlimited = (problem.get('search', {}).get('max_steps_per_method') is None
                          and all(spec['max_new_q3_per_method'][method] == 'UNLIMITED'
                                  for method in search_methods))
        live_kappa = live_unlimited and adaptive is not None and budgets.get('signal') == 'UNLIMITED'
        prioritize_kappa = live_kappa and finish_small and startup_timing
        price_budgets = [budgets.get(stage, 0) for stage in ('compile', 'audit')]
        live_price = (live_unlimited and exploratory and initial_price_plan is not None
                      and 'UNLIMITED' in price_budgets and all(cap in (0, 'UNLIMITED') for cap in price_budgets))
        signal_published = {}
        signal_readiness = ScopedSignalReadiness(provider) if startup_timing and live_unlimited and exploratory else None
        input_waits = {}
        input_wait_updates = SimpleQueue() if startup_timing and live_unlimited and finish_small and exploratory else None
        frontier_observations = {}
        future = None
        if input_wait_updates is not None and isinstance(ordering, SavedPriceOrdering):
            minimum = settings.get('q3_price_inventory_min', 64)

            def launch_priority():
                wave = future
                return (wave is not None and not wave.done() and not input_waits
                        and q3_launch_priority(frontier_observations, len(ordering.approximation.estimates), minimum))

            executor.state.q3_launch_priority = launch_priority
        diagnostic_producers = {}
        published_ranks = dict(ranks, **dynamic_ranks)
        published_kappa = ({}, {})
        completed_kappa = {}
        settled = {}
        held_kappa = frozenset()
        selector_kappa_holds = set()

        def publish_preparation_priorities(changed=None):
            nonlocal published_ranks, published_kappa
            waiting = {cid for ids in input_waits.values() for cid in ids
                       if cid in rows and cid not in excluded and not rows[cid]['ready']}
            # A prior HOLD may already have left the ordinary result watcher.
            # Re-probe only the producer leaves of the selector's actual frontier.
            if waiting and independent_round and hasattr(executor, 'reissue_held_preparation'):
                producers = pending_signal_outputs(pending | withheld.keys(), requests)
                diagnostic_producers.update(producers)
                demanded = {job for case in cases if case['id'] in waiting for cell in case['rounds']
                            if (job := producers.get(f"signals/{cell['id']}.json"))}
                replacements = reissue_demanded_preparations(executor, demanded, pending, requests, withheld)
                for old, new in replacements.items():
                    if rank := dynamic_ranks.get(old, ranks.get(old)):
                        dynamic_ranks[new] = rank
            updated = rank_waited_signal_inputs(dict(ranks, **dynamic_ranks), waiting, cases, pending, requests)
            kappa = ({}, {})
            if prioritize_kappa:
                candidates = kappa_candidate_priorities(adaptive, completed_kappa, settled,
                    excluded | held_kappa | selector_kappa_holds, rows, published_kappa[0], changed)
                prep = kappa_preparation_priorities(plan, worker, rows, pending | withheld.keys(), requests, candidates)
                if independent_round and hasattr(executor, 'reissue_held_preparation'):
                    replacements = reissue_demanded_preparations(executor, prep, pending, requests, withheld)
                    for old, new in replacements.items():
                        prep[new] = prep.pop(old)
                        if rank := dynamic_ranks.get(old, ranks.get(old)):
                            dynamic_ranks[new] = rank
                kappa = candidates, prep
            if updated != published_ranks or kappa != published_kappa:
                install_preparation_priorities(executor, updated, kappa=kappa if kappa != published_kappa else None)
                published_ranks = updated
                published_kappa = kappa

        kappa_progress = dict(revision=None, next=0.)

        def publish_kappa_progress():
            # Advisory CONTROLLER_STATUS.json progress of the PR_DF κ families.
            if adaptive is None or not hasattr(executor, 'note_search_progress'):
                return
            revision = getattr(adaptive, 'progress_revision', 0)
            now = time.monotonic()
            if revision == kappa_progress['revision'] or now < kappa_progress['next']:
                return
            kappa_progress.update(revision=revision, next=now + KAPPA_PROGRESS_SECONDS)
            executor.note_search_progress('PR_DF_KAPPA_FAMILIES', adaptive.progress())

        def advance_adaptive(outcomes, *, updated_ids=None, changed_holds=()):
            nonlocal cases, initial_price_plan, plan
            start_wave = len(adaptive.waves)
            added = adaptive.advance(revised_outcomes(outcomes), updated_ids=updated_ids,
                                     **({'returned':phase2_neighbors} if phase2_neighbors else {}))
            publish_kappa_progress()
            assessed = (len(adaptive.families) if updated_ids is None else
                        len({adaptive.family_by_id[cid] for cid in updated_ids if cid in adaptive.family_by_id}))
            aliases = sum(case['id'] in adaptive.aliases for case in added)
            log_kappa_delta(getattr(executor, 'log', None), families=assessed, aliases=aliases,
                            physical=len(added) - aliases)
            if not added:
                return False
            cases = adaptive.physical_cases
            for case in added:
                if case['id'] not in adaptive.aliases:
                    if parallel:
                        parallel.cases[case['id']] = case
                    rows[case['id']] = candidate(full_plan, case)
            initial_price_plan = dict(initial_price_plan, cases=cases)
            if initial_price_plan.get('exploration_priority'):
                initial_price_plan = dict(initial_price_plan, exploration_priority=dict(
                    initial_price_plan['exploration_priority'], **{c['id']: 1 for c in added}))
            plan = initial_price_plan
            submit_adaptive_signals(executor, seed_plan, adaptive, run, worker, settings, budgets,
                                    seen_adaptive_signals, pending, requests, dynamic_ranks=dynamic_ranks,
                                    start_wave=start_wave)
            publish_preparation_priorities(updated_ids | changed_holds if changed_holds else updated_ids)
            return True

        live_source = None

        def report_frontiers():
            log_q3_frontier_diagnostics(executor, search_methods, frontier_observations, live_source,
                                        rows, signal_readiness, diagnostic_producers, withheld,
                                        plan=plan, worker=worker, pending=pending)

        screening = nullcontext()
        if parallel_enabled:
            from rpe_hchain_auto_screen import parallel_session
            screening = parallel_session(run, executor, settings, full_plan, provider, cases,
                                         lambda: controller_rollover_for_run(run), rows=rows)
        with (screening as parallel, ThreadPoolExecutor(max_workers=1, thread_name_prefix="hchain-search") as pool,
              ThreadPoolExecutor(max_workers=1, thread_name_prefix="price-evidence") as price_pool,
              periodic_q3_frontier_diagnostics(executor, input_wait_updates is not None, report_frontiers)):
            observations = None
            live_price_cases = set()
            idle_marker = run/'HCHAIN_IDLE_WAIT.json'
            idle_marker.unlink(missing_ok=True)
            last_idle_check = 0.
            last_ready_install = float("-inf")
            refresh = True
            last_owned_watch = float('-inf')
            owned_watch_interval = 2.
            last_live_signal_watch = float('-inf')
            next_input_check = 0.
            watched_inputs = None
            live_signals_seen = {}
            matched_work_dirty = True
            initial_ready = {row["method"] for row in rows.values() if row["ready"]
                             and spec["max_new_q3_per_method"][row["method"]] == "UNLIMITED"}
            indexed_cases = None
            pending_snapshot = None
            cases_by_signal = None
            preparing_configurations = frozenset()

            def publish_input_scope():
                nonlocal indexed_cases, pending_snapshot, cases_by_signal, preparing_configurations
                if input_wait_updates is None:
                    return
                if not pending:
                    live_source.finish_registration()
                    return
                if indexed_cases is not cases:
                    cases_by_signal = None
                    indexed_cases = cases
                    pending_snapshot = None
                if pending != pending_snapshot:
                    pending_snapshot = pending.copy()
                    outputs = pending_signal_outputs(pending, requests)
                    diagnostic_producers.update(outputs)
                    if outputs and cases_by_signal is None:
                        cases_by_signal = defaultdict(set)
                        for case in cases:
                            for cell in case['rounds']:
                                cases_by_signal[f"signals/{cell['id']}.json"].add(case['id'])
                    preparing_configurations = frozenset(cid
                        for output in outputs
                        for cid in cases_by_signal.get(output, ()))
                if preparing_configurations:
                    live_source.begin_registration()
                    live_source.set_preparing(preparing_configurations)
                else:
                    # Exploratory Q3 consumes signals independently of price
                    # tasks. Price calibration must not keep the signal
                    # registration fence open after the last signal producer.
                    live_source.finish_registration()

            def publish_executor_routes():
                executor.routes = {method:optimizer.snapshot_q3_routes(items) for method,items in routes.items()}
                executor.expected = dict(expected)

            def start_search_wave(methods, streaming, *, installing=False):
                nonlocal future, live_source, observations
                frontier_observations.clear()
                with executor.state.cv:
                    publish_executor_routes()
                prices = {cid: row["prices"] for cid, row in rows.items() if row["ready"]}
                context = dict(candidates=deepcopy([row for cid, row in rows.items() if cid not in excluded]),
                               scope_excluded=[dict(configuration_id=cid,reason=('ADAPTIVE_KAPPA_RELATIVE_STOP'
                                               if adaptive is not None and cid in adaptive.retired_ids else
                                               'PROVEN_RECEIPT_COST_FLOOR' if cid in receipt_pruned else 'SAVED_PRICE_SCREEN'))
                                               for cid in excluded],
                               tau=optimizer.tau(problem),
                               expected=dict(expected), saved=optimizer.SavedBackend([], prices),
                               catalog={"candidates": []}, generate=None, generation={})
                if phase2_grid:
                    for candidate in context['candidates']:
                        candidate.update(phase2_grid.get(candidate['configuration_id'],{}))
                if cost_incumbents:
                    context['method_cost_incumbents'] = cost_incumbents
                options = {}
                if streaming:
                    live_source = HChainReadySource(executor, rows)
                    if (live_kappa and live_price and 'PR_DF' in methods and finish_small
                            and settings.get('common_price_registration') is True
                            and not problem['search']['scaled_shots'].get('adaptive_bounds')
                            and not problem['search']['scaled_shots'].get('adaptive_boundaries')
                            and revision_mode != 'APPLY' and requested_phase != 'APPLY'):
                        live_source.kappa_updates = KappaPriceUpdates()
                    if finish_small and not pending and not installing:
                        live_source.finish_registration()
                    elif not installing:
                        publish_input_scope()
                    options['ready_source'] = live_source
                    if input_wait_updates is not None:
                        def observe_input_wait(method, ids):
                            input_wait_updates.put((method, ids))

                        options['on_preparation_input_wait'] = observe_input_wait
                        options['on_frontier_diagnostic'] = frontier_observations.__setitem__
                if os.environ.get('RPE_PBS_INDEPENDENT_PREPARATION') == '1':
                    options['defer_rollover_report'] = True
                if live_price or (live_kappa and 'PR_DF' in methods):
                    observations = SimpleQueue()

                    def observe_preparation(method, observation, queue=observations):
                        if 'kappa_hold' in observation:
                            enabled = prioritize_kappa
                        elif observation.get('price_needed'):
                            enabled = live_price
                        else:
                            enabled = live_kappa and method == 'PR_DF'
                        if enabled:
                            queue.put(observation)

                    options['on_preparation_progress'] = observe_preparation
                if parallel and screen_options.get('parallel_terminal'):
                    options['on_terminal_candidate'] = parallel.heads.observe
                if parallel and screen_options.get('parallel_cost'):
                    options['on_cost_candidate'] = parallel.cost.observe
                future = pool.submit(optimize, root, problem, context=context, executor=executor,
                                     methods=methods, extra_results=extra,
                                     max_new=spec["max_new_q3_per_method"], science_approved=True, **options)

            def recover_price_holds():
                if not (exploratory and settings.get('matched_pr_price') is True
                        and nonpositive_prices):
                    return False
                previous = len(dynamic_ranks)
                changed = matched_price_wave(executor, plan, full_plan, run, provider, worker, settings, budgets,
                                             {}, rows, seen_audits, pending, requests, matched_price_cache,
                                             dynamic_ranks=dynamic_ranks, prepare_only=True,
                                             nonpositive=nonpositive_prices, matched_recovery=matched_recovery)
                if len(dynamic_ranks) != previous:
                    publish_preparation_priorities()
                return changed

            signal_order_dirty = False

            def record_signals(names):
                completed_at = time.monotonic()
                for name in names:
                    if name.startswith('signals/') and name.endswith('.json'):
                        cell = Path(name).stem
                        signal_published.setdefault(cell, completed_at)
                        if signal_readiness is not None:
                            signal_readiness.notify(cell)

            def collect_ready():
                nonlocal matched_work_dirty, signal_order_dirty, priority_dirty, refresh
                first_pass = not getattr(executor, '_startup_preparation_pass_logged', False)
                pass_started, pass_ready, pass_pending = time.monotonic(), 0, len(pending)
                adopted = set()
                for job in executor.ready_preparations(pending, wait=False, stop_requested=executor._user_stop_requested):
                    pass_ready += 1
                    try:
                        receipt = publish_preparation(executor, job, run)
                        if receipt is not None and receipt['status'] == 'PREPARATION_FAILED':
                            if requests[job]['preparation'].get('reissued_preparation'):
                                executor.log(event='HCHAIN_PRICE_PREPARATION_REISSUE_FAILED', job=job,
                                             reason=receipt.get('failure_summary'))
                            receipt = recover_failed_batch(executor, job, run, budgets, skip=skip) or receipt
                    except (QueueConnectionBusy, OSError) as error:
                        from trottertracks.rpe_pbs_ledger import TRANSIENT_LOCATION_ERRORS
                        if isinstance(error, OSError) and error.errno not in TRANSIENT_LOCATION_ERRORS:
                            raise
                        # Result and retry publication are idempotent. Leave
                        # this job pending and let other traffic release SQLite.
                        executor.log(event='PREPARATION_ADOPTION_QUEUE_BUSY' if isinstance(error, QueueConnectionBusy)
                                     else 'PREPARATION_ADOPTION_IO_RETRY', job=job, reason=str(error))
                        if isinstance(error, QueueConnectionBusy):
                            break
                        continue
                    if receipt is None:
                        continue
                    pending.remove(job)
                    if receipt['status'] != 'PREPARATION_COMPLETE':
                        adopted.add(None)  # Unknown/partial changes need the ordinary refresh.
                    else:
                        adopted.update(published_cells(receipt.get('artifacts', ())) or {None})
                    if isinstance(ordering, SavedPriceOrdering):
                        ordering.notify(receipt.get('artifacts', ()))
                    if receipt['status'] == 'PREPARATION_COMPLETE' and requests[job]['preparation']['stage'] != 'signal':
                        matched_work_dirty = True
                    if startup_timing:
                        record_signals(receipt.get('artifacts', ()))
                    signal_order_dirty |= bool(input_waits or published_kappa[1])
                    priority_dirty = True
                    refresh = True
                    if receipt['status'] == 'TECHNICAL_RETRY_PENDING':
                        replacement = receipt['job_id']
                        pending.add(replacement)
                        requests[replacement] = receipt['request']
                        if (reissues := getattr(executor,'hchain_price_reissues',None)) is not None:
                            reissues.track_request(replacement, receipt['request'])
                        if input_wait_updates is not None and (rank := dynamic_ranks.get(job, ranks.get(job))):
                            dynamic_ranks[replacement] = rank
                            signal_order_dirty = True
                        continue
                    if receipt['status'] == 'PREPARATION_PRUNED':
                        executor.log(event='HCHAIN_PRICE_PRUNED', job=job)
                    elif receipt["status"] != "PREPARATION_COMPLETE":
                        withheld[job] = receipt
                if first_pass:
                    # Startup cost of the first result pass (a new node reads cold NFS).
                    executor._startup_preparation_pass_logged = True
                    executor.log(event='HCHAIN_STARTUP_PREPARATION_PASS', seconds=time.monotonic()-pass_started,
                                 pending=pass_pending, ready=pass_ready, remaining=len(pending))
                return adopted

            def price_intake():
                if independent_round and pending and exploratory and settings.get('common_price_registration') is True:
                    intake = PriceIntake(run, price_pool, collect_ready, executor._user_stop_requested)
                    if None not in intake.generation:
                        return intake  # Otherwise keep the ordinary synchronous reader.
                return None

            def install_live_ready():
                nonlocal routes, expected, refresh, watched_inputs
                if independent_round and exploratory and pending:
                    watched_inputs = published_inputs(run)
                # The opt-in screened wave uses its original exclusion
                # set; never re-screen while the selector is running.
                updated_routes = {method:list(items) for method,items in routes.items()}
                updated_expected = dict(expected)
                def publish_early(candidates, candidate_routes, candidate_expected):
                    live_source.publish(candidates, candidate_routes, candidate_expected, excluded, partial=True)

                intake = price_intake()
                try:
                    changed = install_ready(provider, plan, run, rows, updated_routes, updated_expected, spec,
                                             final=not pending, excluded=excluded,
                                             publish_signals=publish_early if startup_timing and live_unlimited else None,
                                             signal_published=signal_published, log=executor.log if startup_timing else None,
                                             signal_readiness=signal_readiness, ready_marks=candidate_ready_marks(executor),
                                             nonpositive=nonpositive_prices,
                                             matched_recovery=matched_recovery,
                                             kappa_updates=getattr(live_source, 'kappa_updates', None),
                                             repriced_methods=initial_ready, intake=intake)
                except BaseException as error:
                    executor._stop_after_failure(error)
                    raise
                refresh = refresh_after_prices(intake, recover_price_holds)
                if changed:
                    routes, expected = updated_routes, updated_expected
                    with executor.state.cv:
                        publish_executor_routes()
                live_source.publish(rows, executor.routes, expected, excluded)
                if intake is not None and (intake.retry or intake.arrivals and not pending):
                    return  # Keep registration open through the final adoption.
                if input_wait_updates is not None:
                    publish_input_scope()
                elif finish_small and not pending:
                    live_source.finish_registration()

            while not executor._user_stop_requested():
                if async_report is not None:
                    try:
                        async_report.poll()
                    except OSError as error:
                        executor.log(event='PBS_REPORT_PUBLICATION_UNAVAILABLE', reason=str(error))
                signals_arrived = False
                if live_kappa:
                    holds = frozenset(getattr(executor, 'execution_holds', {}).get('PR_DF', {}))
                    signal_order_dirty |= prioritize_kappa and holds != held_kappa
                    held_kappa = holds
                if rewatch_preparations(executor.store, withheld, pending):
                    signal_order_dirty |= bool(input_waits or published_kappa[1])
                now = time.monotonic()
                if now-last_owned_watch >= owned_watch_interval:
                    last_owned_watch = now
                    rewatched = rewatch_owned_preparations(executor.store, plan['owner'], pending, requests,
                                                           seen_audits, seen_adaptive_signals, withheld,
                                                           reissues=getattr(executor,'hchain_price_reissues',None))
                    # The scan reads every preparation record of a large
                    # shared-filesystem queue; spend at most ~10% of the time.
                    owned_watch_interval = min(60., max(2., 9*(time.monotonic()-now)))
                    if rewatched:
                        refresh = priority_dirty = True
                        signal_order_dirty |= bool(input_waits or published_kappa[1])
                if (startup_timing and live_unlimited and exploratory and distributed.get('local_worker')
                        and pending and now-last_live_signal_watch >= 1):
                    last_live_signal_watch = now
                    try:
                        published = publish_live_signals(executor, run, requests, live_signals_seen)
                    except QueueConnectionBusy:
                        published = ()  # The normal completion path also retries contention.
                    if published:
                        record_signals(published)
                        executor.log(event='HCHAIN_LIVE_SIGNALS_PUBLISHED', signals=len(published))
                        signals_arrived = True
                        refresh = priority_dirty = True
                if science_samples is not None and now >= next_science_sample:
                    science_samples.tick()
                    next_science_sample = now + 2
                if (reissues := getattr(executor,'hchain_price_reissues',None)) is not None and reissues.retired:
                    pending.difference_update(reissues.retired)
                    for job in reissues.retired:
                        withheld.pop(job, None)
                    reissues.retired.clear()
                collect_ready()
                if independent_round and exploratory and pending and now >= next_input_check:
                    # A second producer need not send this driver a notification.
                    # Only probe directory metadata while the selector is busy.
                    current_inputs = published_inputs(run)
                    if (current_inputs != watched_inputs
                            or signal_readiness is not None and signal_readiness.scan_due(now)):
                        refresh = True
                        watched_inputs = current_inputs
                    next_input_check = now + 30.
                if time.monotonic() - last_priority_refresh >= 30 and (
                        priority_dirty or isinstance(ordering, SavedPriceOrdering) and ordering.changed()):
                    remaining_prices = ordering.refresh() if ordering is not None else False
                    ranks=preparation_priorities(graph, executor, initial_price_plan or plan, run, worker,
                        screen if screen is not None else ordering,
                        small_price_size=small_price_size, descriptors=priority_descriptors,
                        ceilings=method_cost_ceilings(plan, cost_incumbents, results), q3_first=exploratory)
                    signal_order_dirty = True
                    if ordering is not None:
                        facts = (sum(ordering.observed_paths.values()), len(ordering.approximation.estimates),
                                 sum(rank[int(finish_small)] == 3 for rank in ranks.values()))
                        if facts != last_ordering_report:
                            executor.log(event='HCHAIN_SAVED_PRICE_ORDERING', verified_receipts=facts[0],
                                         ranked_candidates=facts[1], deferred_jobs=facts[2], excluded=len(receipt_pruned))
                            last_ordering_report = facts
                    last_priority_refresh = time.monotonic()
                    priority_dirty = remaining_prices
                    if ordering is not None and future is None:
                        refresh = True
                drain_kappa_prices(live_source, getattr(executor, 'log', None))
                if future is not None and future.done():
                    observed = future.result()
                    drain_kappa_prices(live_source, getattr(executor, 'log', None))
                    signal_order_dirty |= bool(input_waits)
                    input_waits.clear()
                    for method, value in observed.items():
                        if value.get('rollover_report_deferred'):
                            deferred_results[method] = value
                        else:
                            deferred_results.pop(method, None)
                            results[method] = value
                    if live_kappa and 'PR_DF' in observed and not observed['PR_DF'].get('rollover_report_deferred'):
                        completed_kappa.update((row['configuration_id'], row)
                                               for row in observed['PR_DF'].get('by_configuration', ()))
                        signal_order_dirty |= prioritize_kappa
                    observations = None
                    settled.clear()
                    selector_kappa_holds.clear()
                    live_price_cases.clear()
                    if exploratory:
                        refresh = True  # The completed Q3 wave can make new price groups relevant.
                    if ordering is not None:
                        priority_dirty = True
                    if receipt_pruning_enabled:
                        # An adopted incumbent may have changed even if no
                        # preparation receipt arrived during this wave.
                        refresh = True
                    if optimizer.shared_stop(observed):
                        if async_report is None:
                            report()
                        else:
                            checkpoint_report()
                        break
                    if (adaptive is not None and 'PR_DF' in observed
                            and observed['PR_DF'].get('stop_reason') not in HCHAIN_LIMIT_STOPS
                            and not executor._user_stop_requested()):
                        refresh |= advance_adaptive(results)
                    if controller_rollover_for_run(run):
                        break  # the ordinary final stop check still publishes real holds
                    before_report = time.monotonic()
                    if async_report is None:
                        report_timing = report(wave=True)
                    else:
                        try:
                            report_timing = checkpoint_report()
                        except OSError as error:
                            executor.log(event='PBS_REPORT_CHECKPOINT_UNAVAILABLE', reason=str(error))
                            report_timing = dict(mode='unavailable')
                    if startup_timing:
                        executor.log(event='HCHAIN_WAVE_REPORT_TIMING',
                                     seconds=time.monotonic()-before_report, **report_timing)
                    if live_source is not None:
                        if screen is not None:
                            refresh=True  # update screening only after the frozen wave ends
                        # A selector that already exited before observing a
                        # publication is restarted in the ordinary next wave.
                        initial_ready.update(method for method in spec['methods'] if live_source.has_new(method))
                        updates = getattr(live_source, 'kappa_updates', None)
                        if updates is not None and updates.unapplied:
                            initial_ready.add('PR_DF')
                    future = None
                    live_source = None
                if input_wait_updates is not None:
                    while not input_wait_updates.empty():
                        method, ids = input_wait_updates.get_nowait()
                        if future is not None and input_waits.get(method, frozenset()) != ids:
                            if ids:
                                input_waits[method] = ids
                            else:
                                input_waits.pop(method, None)
                            signal_order_dirty = True
                if signal_order_dirty:
                    publish_preparation_priorities()
                    signal_order_dirty = False
                publish_kappa_progress()
                if (observations is not None and not observations.empty()
                        and not executor.state.failure and not executor._user_stop_requested()
                        and not controller_rollover_for_run(run)):
                    new_prices = set()
                    updated_ids = set()
                    updated_holds = set()
                    while not observations.empty():
                        observation = observations.get_nowait()
                        cid = observation['configuration_id']
                        if cid not in rows or cid in excluded:
                            continue
                        if 'kappa_hold' in observation:
                            blocked = observation['kappa_hold']
                            if blocked != (cid in selector_kappa_holds):
                                if blocked:
                                    selector_kappa_holds.add(cid)
                                else:
                                    selector_kappa_holds.discard(cid)
                                updated_holds.add(cid)
                        elif observation.get('price_needed'):
                            if observation.get('settled_pass') and getattr(live_source, 'kappa_updates', None):
                                live_source.kappa_updates.preferred.add(cid)
                            if rows[cid]['prices'] is None and cid not in live_price_cases:
                                new_prices.add(cid)
                        elif settled.get(cid) != observation:
                            settled[cid] = observation
                            updated_ids.add(cid)
                    if new_prices:
                        live_price_cases.update(new_prices)
                        refresh = True
                        executor.log(event='HCHAIN_LIVE_PRICE_NEEDED', candidates=len(new_prices))
                    if updated_ids and advance_adaptive(
                            adaptive.live_outcomes(completed_kappa, settled, rows, updated_ids,
                                                   excluded | held_kappa | selector_kappa_holds),
                            updated_ids=updated_ids, changed_holds=updated_holds):
                        if live_source is not None and pending:
                            live_source.begin_registration()
                        refresh = True
                        executor.log(event='HCHAIN_LIVE_KAPPA_ADVANCED', settled=len(settled))
                    elif (updated_ids or updated_holds) and prioritize_kappa:
                        publish_preparation_priorities(updated_ids | updated_holds)
                if future is None and (refresh or initial_ready) and receipt_pruning_enabled:
                    if any(hold.get('replay_exact') is True for hold in getattr(executor, 'prior_q3_holds', ())):
                        executor.replay_prior_q3(wait=False)
                    # Change the candidate set only at a selector boundary.
                    # Never withdraw READY/Q3 candidates, even historical
                    # rows whose prepared inputs have since become absent.
                    price_plan = initial_price_plan or plan
                    protected = set(receipt_protected_history)
                    protected.update(r.get('configuration_id') for r in getattr(executor, 'prior_q3_holds', ()))
                    ceilings = accepted_price_ceilings(price_plan, cost_incumbents, results, optimizer.tau(problem))
                    proofs = fixed_pf_price_pruning(price_plan, worker, ordering, ceilings, rows, protected)
                    new_ids = proofs.keys() - receipt_pruned.keys()
                    if new_ids:
                        # All Q3 registration takes place in a selector;
                        # none is running at this boundary. The durable
                        # ledger additionally protects earlier attempts.
                        try:
                            owned = executor.store.registered_q3_configurations(new_ids)
                            receipt_protected_history.update(owned)
                        except (OSError, ValueError, sqlite3.Error):
                            # Do not repeat a costly advisory census at every
                            # wave. Keeping these candidates is always safe.
                            owned = new_ids
                            receipt_protected_history.update(owned)
                            executor.log(event='HCHAIN_RECEIPT_PRUNING_HISTORY_UNAVAILABLE', candidates=len(owned))
                        proofs = {cid:proof for cid,proof in proofs.items() if cid not in owned}
                    if proofs or receipt_pruned or receipt_retired_jobs:
                        old_excluded = set(receipt_pruned)
                        excluded.difference_update(old_excluded)
                        receipt_pruned = proofs
                        excluded.update(proofs)
                        receipt_skip_cells = exclusively_pruned_price_cells(price_plan, worker, excluded)
                        retired, reopened = reconcile_fixed_price_pruning(executor, fixed_graph_tasks,
                            receipt_retired_jobs, pending, requests, withheld, receipt_skip_cells)
                        if old_excluded != set(proofs) or retired or reopened:
                            # Rebuild the selected price plan, including any
                            # restored candidates, before new probe admission.
                            refresh = True
                            executor.log(event='HCHAIN_RECEIPT_COST_PRUNED', candidates=len(proofs),
                                         unowned_jobs=len(retired), reopened_jobs=len(reopened),
                                         method_scope='FIXED_PF_ONLY')
                    else:
                        receipt_pruned = proofs  # preserve the current exact ceiling evidence
                if initial_price_plan is not None and refresh:
                    from trottertracks.rpe_hchain_adaptive_price import progress
                    if exploratory:
                        eligible = exploratory_price_candidates(results,
                            adaptive=problem['search']['scaled_shots'].get('adaptive_bounds') is True)
                        eligible.update(live_price_cases)
                        price_cases = {c['id'] for c in initial_price_plan['cases'] if c['id'] in eligible
                                       and c['id'] not in excluded and rows[c['id']]['prices'] is None}
                        price_plan = provider.select_cases(initial_price_plan,
                                     [c for c in initial_price_plan['cases'] if c['id'] in price_cases])
                        intake = price_intake()
                        if intake is None:
                            designs = progress(provider, price_plan, run, cache=adaptive_price_cache,
                                               wait_for_calibration=True)['designs']
                        else:
                            try:
                                designs = intake.active_designs(progress, provider, price_plan, adaptive_price_cache)
                            except PriceInputsChanged:
                                continue
                        plan = dict(initial_price_plan, designs=designs, exploratory_price_cases=price_cases)
                    else:
                        selected = provider.select_cases(initial_price_plan, [c for c in initial_price_plan['cases']
                                                         if c['id'] not in excluded and not rows[c['id']]['ready']])
                        plan = progress(provider, selected, run, cache=adaptive_price_cache)
                    prior_ranks = len(dynamic_ranks)
                    adaptive_price_audits(executor, plan, run, provider, settings, budgets, seen_audits, pending, requests,
                                          dynamic_ranks=dynamic_ranks, worker=worker,
                                          skip_cells=screen.state['skip_price_cells'] if screen is not None else receipt_skip_cells)
                    if (exploratory and settings.get('matched_pr_price') is True
                            and (future is None or (live_price and matched_work_dirty))):
                        matched_work_dirty = False
                        if revisions is not None:
                            optional_shadow('matched_price_wave', lambda: matched_price_wave(
                                executor, plan, full_plan, run, provider, worker, settings, budgets,
                                results, rows, seen_audits, pending, requests, revision_cache,
                                dynamic_ranks=dynamic_ranks, prepare_only=True, revisions=revisions))
                            clear_failed_shadow()
                            update_determination()
                        legacy_plan = plan
                        if 'price_policy' in plan:
                            legacy_plan = {k:v for k,v in plan.items() if k!='price_policy'}
                        if matched_price_wave(executor, legacy_plan, full_plan, run, provider, worker, settings, budgets,
                                              results, rows, seen_audits, pending, requests, matched_price_cache,
                                              dynamic_ranks=dynamic_ranks, prepare_only=future is not None):
                            initial_ready.add('PR_DF')
                    if len(dynamic_ranks) != prior_ranks:
                        publish_preparation_priorities()
                if (future is not None and live_source is not None and refresh
                        and (signals_arrived or not pending or time.monotonic()-last_ready_install>=1)):
                    last_ready_install=time.monotonic()
                    install_live_ready()
                elif future is not None and live_source is not None and live_source.retry_due():
                    # Recheck a held route without rereading the signal/price tree.
                    live_source.publish(rows, executor.routes, expected, excluded)
                if future is not None and live_source is not None and not refresh:
                    publish_input_scope()
                if future is None and (refresh or initial_ready):
                    # Explicit inherited exact replays use the same ordinary
                    # nonblocking owner reconciliation as schedule searches.
                    # Legacy holds without replay permission are untouched.
                    if not receipt_pruning_enabled and any(hold.get('replay_exact') is True
                            for hold in getattr(executor,'prior_q3_holds',())):
                        executor.replay_prior_q3(wait=False)
                    if screen is not None:
                        # The archived approximation and pruning provider own
                        # only the original fixed scope. Keep using verified
                        # seed incumbents; do not extend its model domain to a
                        # dynamically generated winner.
                        screened_results = results
                        if adaptive is not None:
                            seed_ids = set(adaptive.seed_ids)
                            screened_results = {method: value for method, value in results.items()
                                if (best := value.get('scaled_shots', {}).get('all_M_best')) is None
                                or best['configuration_id'] in seed_ids}
                        excluded = screen.update(screened_results)
                        if adaptive is not None:
                            excluded.update(adaptive.retired_ids)
                        retire_pruned_batches(executor, pending, requests, screen.state["skip_price_cells"],
                                              withheld=withheld, readiness_owner=plan["owner"])
                        priority_dirty = True
                    refresh = False
                    last_ready_install=time.monotonic()
                    streaming = stream_ready_in_wave(screen, settings, dict(spec, methods=search_methods), executor)
                    if (search_methods and not results and finish_small and startup_timing and live_unlimited and streaming
                            and plan.get('exploratory_price_cases') is not None):
                        # Let the normal point gate see all candidate placeholders
                        # while the producer verifies the first signal cohorts.
                        initial_ready.clear()
                        start_search_wave(search_methods, True, installing=True)
                        install_live_ready()
                        continue
                    if independent_round and exploratory and pending:
                        watched_inputs = published_inputs(run)
                    intake = price_intake()
                    changed = initial_ready | install_ready(provider, plan, run, rows, routes, expected, spec,
                                                            final=not pending, excluded=excluded,
                                                            signal_published=signal_published,
                                                            log=executor.log if startup_timing else None,
                                                            ready_marks=candidate_ready_marks(executor),
                                                            nonpositive=nonpositive_prices,
                                                            matched_recovery=matched_recovery, intake=intake)
                    if intake is not None and (intake.retry or intake.arrivals and not pending):
                        initial_ready.update(changed)
                        refresh = True
                        continue
                    price_recovered = recover_price_holds()
                    if price_recovered:
                        refresh = True
                    initial_ready.clear()
                    if changed or not pending:
                        methods = search_methods if streaming and changed else [
                            method for method in search_methods if method in changed or method not in results]
                        if methods:
                            refresh = bool(pending) or price_recovered  # A coarse wave may have unsubmitted ready successors.
                            start_search_wave(methods, streaming)
                    if price_recovered and future is None:
                        continue  # Register the now-validated recovery before considering scope exhaustion.
                if future is None and not pending:
                    if decision_wave is not None:
                        update_determination(phase1_ready=False)
                        if phase2_search_changes:
                            methods = sorted(phase2_search_changes)
                            phase2_search_changes.clear()
                            start_search_wave(methods,False)
                            continue
                        if determination_backend is not None:
                            with decision_wave.connection() as db:
                                active=db.execute("SELECT 1 FROM work WHERE status='SUBMITTED' LIMIT 1").fetchone()
                            if active:
                                with executor.state.cv:
                                    executor.state.cv.wait(1.)
                                continue
                    with executor.state.cv:
                        restored = rewatch_preparations(executor.store, withheld, pending)
                        restored |= rewatch_owned_preparations(executor.store, plan['owner'], pending, requests,
                                                              seen_audits, seen_adaptive_signals, withheld,
                                                              reissues=getattr(executor,'hchain_price_reissues',None))
                    if not restored:
                        if (independent_round and settings.get('phase1_screening') and results
                                and spec.get('science_approved') is True
                                and not executor._user_stop_requested() and not executor.state.failure
                                and not controller_rollover_for_run(run)
                                and not optimizer.shared_stop(results)
                                and not any(r.get('stop_reason') in HCHAIN_LIMIT_STOPS for r in results.values())):
                            # Only the idle boundary owns screening. No Q3 selector
                            # or ordinary preparation is still issuing work.
                            from rpe_hchain_auto_screen import AutoScreen
                            idle_marker.unlink(missing_ok=True)
                            automatic = parallel.ensure_engine() if parallel else AutoScreen(
                                run, executor, settings, full_plan, provider)
                            executor.parallel_terminal = False
                            try:
                                physical = {c['id']: c for c in cases if c['id'] not in excluded
                                            and (adaptive is None or c['id'] not in adaptive.retired_ids)}
                                automatic.initialize(physical, rows, results)
                                while not controller_rollover_for_run(run):
                                    try:
                                        busy = automatic.tick(len(os.sched_getaffinity(0)))
                                    except (OSError, sqlite3.OperationalError) as error:
                                        from rpe_hchain_auto_screen import temporary
                                        if not temporary(error):
                                            raise
                                        busy = True
                                    if executor.state.failure:
                                        raise RuntimeError(executor.state.failure)
                                    if not busy:
                                        break
                                    with executor.state.cv:
                                        executor.state.cv.wait(1.)
                                determination_status['phase1_screening'] = automatic.status
                                note_determination()
                            finally:
                                if not parallel or parallel.engine is None:
                                    automatic.close()
                        break
                if (parallel and not optimizer.shared_stop(results)
                        and not any(r.get('stop_reason') in HCHAIN_LIMIT_STOPS for r in results.values())):
                    parallel.poll(excluded, adaptive.retired_ids if adaptive is not None else ())
                if 'case_ids' in settings and hasattr(executor.store,'idle_revision'):
                    # Only the independent package driver knows that no
                    # selector is active. The scheduler rechecks the queue
                    # revision and owners before issuing a normal handoff.
                    if future is not None or getattr(executor,'preparation_pending',{}):
                        idle_marker.unlink(missing_ok=True)
                    elif time.monotonic()-last_idle_check >= 5:
                        last_idle_check = time.monotonic()
                        revision = executor.store.idle_revision()
                        if revision is None:
                            idle_marker.unlink(missing_ok=True)
                        elif not idle_marker.is_file():
                            write(idle_marker,dict(queue_revision=revision,reason='NO_RESERVED_WORK'))
                        elif json.loads(idle_marker.read_bytes()).get('queue_revision') != revision:
                            write(idle_marker,dict(queue_revision=revision,reason='NO_RESERVED_WORK'))
                with executor.state.cv:
                    if executor.state.failure:
                        raise RuntimeError(executor.state.failure) from getattr(executor.state, 'primary_exception', None)
                    executor.state.cv.wait(.25)
            if future is not None:
                rollover = controller_rollover_for_run(run)
                if rollover:
                    began = time.monotonic()
                    executor.log(event='PBS_ROLLOVER_SELECTOR_JOIN_STARTED')
                observed = future.result()
                drain_kappa_prices(live_source, getattr(executor, 'log', None))
                if rollover:
                    executor.log(event='PBS_ROLLOVER_SELECTORS_EXITED', seconds=time.monotonic()-began)
                # An interrupted method keeps its last complete report even
                # when another method has a decision that must be published.
                for method, value in observed.items():
                    if value.get('rollover_report_deferred'):
                        deferred_results[method] = value
                    else:
                        deferred_results.pop(method, None)
                        results[method] = value
        if (async_report is not None and not executor.state.failure
                and (report_handoff_for_run(run) or (run/'STOP_REQUESTED.json').is_file())):
            checkpoint_report(stop=True)
            executor.log(event='PBS_STOP_REPORT_DEFERRED', reason='GENERATION_CHECKPOINT_SAVED')
            return
        if (report_handoff_for_run(run)
                and not executor.state.failure and defer_rollover_reports(results, ledger_replayed=True)):
            # Preparation receipts and Q3 owners are in the original ledger.
            # Keep the last published report until the new controller can
            # summarize both that history and the still-running attempts.
            # A same-RUN release update resumes from the same ledger; its
            # multi-GB rewrite kept H2/H6 drains open 40+ min (2026-12-10).
            executor.log(event='PBS_ROLLOVER_FINAL_REPORT_DEFERRED' if controller_rollover_for_run(run)
                         else 'PBS_RELEASE_FINAL_REPORT_DEFERRED')
            return
        for method, result in results.items():
            if result["stop_reason"] not in HCHAIN_LIMIT_STOPS | {"UNKNOWN_RESULT"} and any(
                    row["method"] == method and not row["ready"] and cid not in excluded for cid, row in rows.items()):
                result.update(hchain_search_stop=result["stop_reason"], stop_reason="WAITING_FOR_INPUTS")
        if adaptive is not None and 'PR_DF' in results:
            result = results['PR_DF']
            if (result.get('stop_reason') in scaled.GRID_COMPLETE_STOPS
                    and any(f['status'] in ('OPEN', 'WAITING_FOR_POINT') for f in adaptive.frontier(revised_outcomes(results)))):
                result.update(hchain_search_stop=result['stop_reason'], stop_reason='WAITING_FOR_INPUTS')
        if async_report is not None:
            async_report.cancel()
        report(final=True)
        if partition is not None and not optimizer.shared_stop(results):
            complete = wait_partition(run, executor)
        else:
            complete = partition is None
    finally:
        try:
            if async_report is not None:
                async_report.cancel()
            (run/'HCHAIN_IDLE_WAIT.json').unlink(missing_ok=True)
            executor.finish()
        finally:
            if sigint is not None:
                signal.signal(signal.SIGINT, sigint)
    if partition is not None:
        from trottertracks.rpe_pbs_offline import publish_partition_view
        publish_partition_view(run)
    if complete and not (run / "STOP_REQUESTED.json").exists():
        exhausted = None
        if (('case_ids' in settings or partition is not None) and not pending
                and any(row["stop_reason"] == "WAITING_FOR_INPUTS" for row in results.values())):
            exhausted = exhausted_preparation_counts(executor.store, withheld, rows, excluded,
                distributed.get("execution_hosts"))
        if partition is None:
            finish_block(run, {**results, **held_results}, spec["methods"], exhausted=exhausted, selection=selection)
        elif set(results) == set(spec["methods"]):
            finish_parent_partition(run, executor.pbs_manager, partition, results, exhausted=exhausted, selection=selection)
