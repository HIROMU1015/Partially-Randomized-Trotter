"""Stream finite PF/PR preparation into the ordinary four-method round.

The producer callbacks keep their existing scientific selection and contracts.
Only immutable READY records enter the controller's context while other inputs
are prepared through the same distributed executor.
"""
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from copy import copy,deepcopy
import json
from pathlib import Path
from queue import Empty, SimpleQueue
from threading import Event, RLock
import time
from .rpe_method_optimizer import prepend_q3_routes, snapshot_q3_routes

PF_METHODS=frozenset(('FULL_PF','TRUNCATED_PF'))
PR_METHODS=frozenset(('PR_PAULI','PR_DF'))


def copy_candidates(candidates):
    # Generated and canonical PF configuration bodies are fixed by their
    # configuration ID. Consumers only read them; clone mutable
    # candidate/price/route fields.
    memo={id(c[field]):c[field] for c in candidates
          for field in ('generated_configuration','configuration_body') if c.get(field) is not None}
    return deepcopy(candidates,memo)


def snapshot_context(context):
    """Copy writable search tables, sharing pinned readers and raw history."""
    result=dict(context)
    for field in ('candidates','expected','generation','pf_evidence_registry'):
        if field in context:result[field]=copy_candidates(context[field]) if field=='candidates' else deepcopy(context[field])
    if context.get('saved')is not None:
        result['saved']=copy(context['saved']);result['saved'].table=dict(context['saved'].table)
    return result


def install_ready_candidates(view, method, candidates, routes, expected):
    """Hand validated routes to a live selector, preserving its other bindings."""
    trial = view.for_method(method)
    trial.routes, trial.expected = routes, expected
    installed, deferred, additions = [], [], []
    bindings = dict(view.expected)
    for candidate in candidates:
        cid = candidate['configuration_id']
        route = trial.route(cid)
        if route is None or trial.refresh_execution_hold(cid):
            deferred.append(cid)
            continue
        candidate['execution_needs'] = []
        candidate.pop('execution_hold', None)
        additions.append(dict(route, configuration_ids=[cid]))
        bindings[cid] = trial.expected_for(cid, route)
        installed.append(candidate)
    if installed:
        rules = prepend_q3_routes(snapshot_q3_routes(additions), view.routes.get(method, ()))
        view.routes = dict(view.routes, **{method: rules})
        view.expected = bindings
    return installed, deferred


class KappaPriceUpdates:
    """One streamed wave. Only the controller publishes checked PR_DF prices."""

    def __init__(self):
        self.incoming = SimpleQueue()
        self.applied = SimpleQueue()
        self.preferred = set()  # Controller-owned, no selector access.
        self.unapplied = set()
        self.deltas = {}  # Selector-owned, including during history catch-up.

    def publish(self, row):
        cid = row['configuration_id']
        self.preferred.discard(cid)
        self.unapplied.add(cid)
        self.incoming.put((cid, row['M'], row['signal_source'], tuple(row['prices'])))

    def refresh(self):
        # A price may arrive while the original READY is still in history I/O.
        while not self.incoming.empty():
            cid, horizon, signal, prices = self.incoming.get_nowait()
            self.deltas[cid, horizon] = signal, prices


class ReadySnapshotSource:
    """Publish immutable late READY candidates through the shared selector API."""
    def __init__(self, executor, rows):
        self.executor = executor
        self.lock = RLock()
        self.sent = {cid for cid, row in rows.items() if row['ready']}
        self.pending = {}
        self.retry_after = {}
        self.routes = {}
        self.expected = {}
        self.installing = True
        self.preparing = None
        self.preparation_revision = 0

    def publish(self, rows, routes, expected, excluded, *, partial=False):
        with self.lock:
            for cid, row in rows.items():
                if (row['ready'] and cid not in self.sent and cid not in excluded
                        and time.monotonic()>=self.retry_after.get(cid,0)):
                    self.retry_after.pop(cid,None)
                    self.pending.setdefault(row['method'], {})[cid] = copy_candidates([row])[0]
                    self.sent.add(cid)
            if partial:
                for method, rules in routes.items():
                    self.routes[method] = prepend_q3_routes(snapshot_q3_routes(rules), self.routes.get(method, ()))
                self.expected.update(expected)
            else:
                self.routes = {method:snapshot_q3_routes(rules) for method,rules in routes.items()}
                self.expected = dict(expected)
        with self.executor.state.cv:
            self.executor.state.cv.notify_all()

    def retry_due(self):
        with self.lock:return any(time.monotonic()>=deadline for deadline in self.retry_after.values())

    def registrations_pending(self):
        with self.lock:
            return self.installing

    def input_registration_scope(self, method):
        with self.lock:
            if self.installing and self.preparing is None:
                return None
            return (self.preparing or frozenset()) | self.pending.get(method, {}).keys() | self.retry_after.keys()

    def input_registration_revision(self):
        with self.lock:
            return self.preparation_revision

    def set_preparing(self, configurations):
        with self.lock:
            if self.preparing == configurations:
                return
            self.preparing = configurations
            self.preparation_revision += 1
        with self.executor.state.cv:
            self.executor.state.cv.notify_all()

    def begin_registration(self):
        with self.lock:
            if self.installing:
                return
            self.preparing = None
            self.installing = True
            self.preparation_revision += 1
        with self.executor.state.cv:
            self.executor.state.cv.notify_all()

    def finish_registration(self):
        with self.lock:
            if not self.installing:
                return
            self.installing = False
            self.preparing = frozenset()
            self.preparation_revision += 1
        with self.executor.state.cv:
            self.executor.state.cv.notify_all()

    def has_new(self, method):
        with self.lock:
            return bool(self.pending.get(method))

    def diagnostic_delivery(self, method, configurations):
        """Inspect only the sampled candidates. This does not consume READY."""
        with self.lock:
            pending = self.pending.get(method, {})
            state = {}
            for cid in configurations:
                if cid in pending:
                    state[cid] = 'QUEUED'
                elif cid in self.retry_after:
                    state[cid] = 'ROUTE_OR_EXECUTION_HOLD'
                elif cid in self.sent:
                    state[cid] = 'DELIVERED_OR_INITIAL'
                else:
                    state[cid] = 'NOT_PUBLISHED'
            return dict(installing=self.installing, queued=len(pending),
                        preparing=len(self.preparing) if self.preparing is not None else None,
                        sampled=state)

    def subscribe(self, method, context, candidates, view):
        def pending():
            return self.has_new(method)
        def take():
            with self.lock:
                rows = list(self.pending.pop(method, {}).values())
                routes = self.routes.copy()
                expected = self.expected.copy()
            added, deferred = install_ready_candidates(view, method, rows, routes, expected)
            if deferred:
                # A later publication can resolve a missing route or hold.
                with self.lock:
                    for cid in deferred:
                        self.sent.discard(cid)
                        self.retry_after[cid] = time.monotonic() + 1
            return added, None
        return pending, take


def _completion(root,problem,spec,run,runtime):
    from . import pr_candidate_completion as PR
    settings=deepcopy(spec['candidate_completion'])
    if spec.get('search_overrides', {}).get('exploratory_cost') is True:
        settings['exploratory_cost'] = True
    if not(settings.get('price_registry_source')or settings.get('price_registry_file')):
        supplied=(problem.get('price_rules')or{}).get('registry_file')
        if supplied:settings['price_registry_file']=str((Path(root)/supplied).resolve())
    state=Path(run)/'completion/STATE.json'
    settings.setdefault('source',json.loads(state.read_text())['source']if state.exists()else PR.git('rev-parse','HEAD',cwd=root))
    return PR.Completion(Path(run)/'completion',settings).bind_stage_executor(runtime)


def _merge_pf(context,after,routes,after_routes,methods):
    """PF's refreshed context must not overwrite a concurrently READY PR row."""
    methods=PF_METHODS.intersection(methods)
    # Publish a new context and route table, leaving already running selector
    # views on their previous complete snapshot.
    context=dict(context,expected=dict(context['expected']))
    routes=dict(routes)
    if context.get('saved') is not None:
        context['saved']=copy(context['saved']);context['saved'].table=dict(context['saved'].table)
    if 'generation' in context:context['generation']=dict(context['generation'])
    old_ids={c.get('configuration_id')for c in context['candidates']if c['method']in methods}
    chosen=copy_candidates([c for c in after['candidates']if c['method']in methods])
    new_ids={c.get('configuration_id')for c in chosen}
    if 'tau'in context and 'tau'in after and context['tau']!=after['tau']:
        raise ValueError('PF preparation changed the comparison threshold')
    if 'facts'in context and 'facts'in after and context['facts']!=after['facts']:
        raise ValueError('PF preparation changed the physical comparison facts')
    context['candidates']=[c for c in context['candidates']if c['method']not in methods]+chosen
    for cid in old_ids:context['expected'].pop(cid,None)
    context['expected'].update({cid:deepcopy(value)for cid,value in after['expected'].items()if cid in new_ids})
    if context.get('saved')is not None and after.get('saved')is not None:
        for identity in list(context['saved'].table):
            if identity[0]in old_ids:context['saved'].table.pop(identity)
        context['saved'].table.update({identity:deepcopy(value)for identity,value in after['saved'].table.items()if identity[0]in new_ids})
    if 'generation'in after:
        for method in methods:
            if method in after['generation']:context.setdefault('generation',{})[method]=deepcopy(after['generation'][method])
    if 'pf_evidence_registry'in after:context['pf_evidence_registry']=deepcopy(after['pf_evidence_registry'])
    for method in methods:
        if method in after_routes:routes[method]=deepcopy(after_routes[method])
    return context,routes


def prepare_inputs(root,problem,context,spec,run,routes,executor,optimize,runtime,extra):
    """Prepare independently and search each READY snapshot with the same queue.

    Returns ``context,routes,pf_status,completion,early_result``. A fatal early
    Q3 result suppresses further Q3 calls here; already submitted preparation is
    drained and its evidence remains available. The caller owns executor.finish.
    """
    from . import pf_candidate_selection as PF,pr_candidate_completion as PR,rpe_method_optimizer as O
    if runtime is None:raise ValueError('Distributed preparation runtime required; no local heavy fallback')
    methods=list(spec['methods']);routes=deepcopy(routes)
    completion=_completion(root,problem,spec,run,runtime)if spec.get('candidate_completion')else None
    unlimited=any(value=='UNLIMITED'for value in spec['max_new_q3_per_method'].values())
    search=dict(problem['search'],max_steps_per_method=spec.get('max_steps_per_method',
        100000 if unlimited else problem['search']['max_steps_per_method']))
    search.update(spec.get('search_overrides',{}))
    pf_status=None;early_result={};fatal=False;seen=None;pf_merged=False;installed_pr_keys=None
    stop = Event()
    pf_arrivals = SimpleQueue()

    def stopped():
        return stop.is_set() or getattr(executor, '_user_stop_requested', lambda: False)()

    def install_pr():
        nonlocal routes,installed_pr_keys
        if completion is None:return
        with completion.lock:
            keys=frozenset(key for key,record in completion.state['records'].items()if record['status']=='READY_FOR_SEARCH')
        if keys==installed_pr_keys:return
        routes,records=completion.install_snapshot(context,dict(problem,execution_routes=routes),keys)
        installed_pr_keys=keys
        if completion.settings.get('evaluate_completed_only',False):
            allowed={record.get('installed_configuration_id',record.get('configuration_id'))for record in records}
            context['candidates']=[candidate for candidate in context['candidates']
                if candidate['method']not in PR_METHODS or candidate.get('configuration_id')in allowed]

    def search_ready(preparing):
        nonlocal seen,fatal
        O.apply_published(context['candidates'],routes)
        ready=frozenset((candidate['method'],candidate['configuration_id'])for candidate in context['candidates']
            if candidate.get('ready')and candidate.get('configuration_id')and candidate['method']in methods)
        if ready==seen:return
        changed={method for method,cid in ready-(seen or frozenset())}
        seen=ready
        if fatal or not changed:return
        selected=[method for method in methods if method in changed]
        executor.routes=routes;executor.expected=context['expected']
        executor.log(event='ROUND_READY_DURING_PREPARATION',ready_configuration_ids=sorted(cid for method,cid in ready),
            methods=selected,preparation_running=preparing)
        try:
            results=optimize(root,dict(problem,search=search),context=context,methods=selected,
                initial=spec.get('initial','all'),max_new=spec['max_new_q3_per_method'],executor=executor,
                extra_results=extra,science_approved=spec.get('science_approved')is True)
        except BaseException:
            stop.set()
            raise
        early_result.update(results)
        fatal=O.shared_stop(results)
        if fatal:
            stop.set()

    horizon_policy = ()
    if (search.get('rule') == 'RPE_SCALED_SHOTS_V1' and spec.get('science_approved') is True
            and problem.get('problem', {}).get('system') == 'H4'
            and not context.get('pf_evidence_registry', {}).get('artificial')):
        from .rpe_scaled_shots import settings
        horizon_policy = settings(search['scaled_shots'])['M']

    def with_terminal_candidates(snapshot, pf_routes, entries):
        from .pf_optimizer_connection import registry_routes
        registry = deepcopy(snapshot['pf_evidence_registry'])
        registry['configurations'].update(entries)
        return (PF._refresh(root, dict(problem, search=search), snapshot, methods, registry, False),
                registry_routes(pf_routes, registry))

    def prepare_pf_inputs(snapshot, pf_routes):
        after, pf_routes, status = prepare_pf(root,problem,snapshot,spec,run,pf_routes,stage_executor=runtime)
        if 13 in horizon_policy and PF_METHODS.intersection(methods):
            from .pf_horizon_preparation import complete_scoped
            import sys
            entries = {}
            def register(cid, entry):
                entries[cid] = entry
                pf_arrivals.put((cid, entry))
            complete_scoped(root, runtime, after['candidates'], methods, horizon_policy, pf_routes,
                            pf_settings.get('interpreter', sys.executable),
                            spec.get('executor',{}).get('prior_run_dirs', ()),
                            stop_requested=stopped, on_ready=register, exploratory=search.get('exploratory_cost') is True)
            if entries:
                after, pf_routes = with_terminal_candidates(after, pf_routes, entries)
        return after, pf_routes, status

    def prepare_pr_inputs(snapshot, pr_routes):
        after, _, _ = PR.prepare_for_search(root, dict(problem, execution_routes=pr_routes),
            snapshot, spec, run, completion=completion, stage_executor=runtime)
        if not stopped() and 13 in horizon_policy and 'PR_DF' in methods:
            from .pr_df_horizon_preparation import prepare as prepare_df_horizons
            prepare_df_horizons(root, runtime, completion, after['candidates'], horizon_policy,
                                 spec.get('executor',{}).get('prior_run_dirs', ()), stopped)

    # Keep exact raw history/pinned readers shared; only writable search state
    # needs a snapshot, not another copy of the large catalog and reader cache.
    with ThreadPoolExecutor(max_workers=2,thread_name_prefix='rpe-input-preparation')as pool:
        pf_settings=spec.get('pf_completion') or problem.get('pf_completion') or {}
        prepare_pf=(PF.prepare_next if pf_settings.get('mode')=='complete' and
                    not pf_settings.get('selected') and runtime is not None
                    else PF.prepare)
        pf_future=pool.submit(prepare_pf_inputs, snapshot_context(context), deepcopy(routes))
        pr_future=(pool.submit(prepare_pr_inputs, snapshot_context(context), deepcopy(routes))
                   if completion is not None else None)
        try:
            pending={pf_future}|({pr_future}if pr_future is not None else set())
            while True:
                if pf_future.done()and not pf_merged:
                    after,after_routes,pf_status=pf_future.result()
                    context,routes=_merge_pf(context,after,routes,after_routes,methods);pf_merged=True
                entries = {}
                while True:
                    try:
                        cid, entry = pf_arrivals.get_nowait()
                    except Empty:
                        break
                    entries[cid] = entry
                if entries and not pf_merged:
                    after, after_routes = with_terminal_candidates(snapshot_context(context), deepcopy(routes), entries)
                    context, routes = _merge_pf(context, after, routes, after_routes, methods)
                install_pr()
                search_ready(any(not future.done()for future in pending))
                pending={future for future in pending if not future.done()}
                if not pending:break
                # Completed futures are inspected without waiting for unrelated
                # producers. The pool still drains all work on fatal/exception.
                done,_=wait(pending,timeout=.03,return_when=FIRST_COMPLETED)
                for future in done:future.result()
            if pr_future is not None:pr_future.result()
            if not pf_merged:
                after,after_routes,pf_status=pf_future.result()
                context,routes=_merge_pf(context,after,routes,after_routes,methods)
            install_pr()
            search_ready(False)
        finally:
            stop.set()
    executor.routes=routes;executor.expected=context['expected']
    return context,routes,pf_status,completion,early_result or None
