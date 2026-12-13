"""Normal demand-driven recovery of unexecutable H-chain price preparations."""
from collections import defaultdict
from contextlib import ExitStack
from functools import lru_cache
import ast
import hashlib
import json
from pathlib import Path
import re
from trottertracks.rpe_q3_store import QueueConnectionBusy

CAPABILITY_FAILURE = 'Selected preparation adapter does not provide the requested common capability'
OLD_LAMBDA_FAILURE = re.compile(
    r'^ValueError: Native H4 tail differs from the fixed signal/price input: '
    r'saved=[^,]+, observed=[^,]+, positive_ulp_distance=\d+, '
    r'policy=(EXACT_BINARY64|ABSOLUTE_ROUNDOFF_1E-16)$')


def price_probe_keys(request):
    """Return the exact preparation target keys used by bounded admission."""
    preparation = request["preparation"]
    command = preparation.get("command", ())
    if "--targets" not in command:
        return set()
    try:
        targets = json.loads(command[command.index("--targets") + 1])
        keys = {(preparation["stage"], cid, index) for cid, index in targets
                if isinstance(cid, str) and type(index) is int and index >= 0}
        if len(keys) != len(targets):
            return set()
        outputs = {name for name in preparation["outputs"] if name.endswith(".json")}
        if outputs != {f"prices/{cid}-{index}.json" for _, cid, index in keys}:
            return set()
        return keys
    except (IndexError, KeyError, TypeError, ValueError):
        return set()


def old_lambda_failure(row, outcome):
    """Recognize only the old H4 reconstruction comparison, not other ValueErrors."""
    request = row['request']
    from trottertracks.rpe_q3_coordinator import digest
    return (digest(request) == row['request_sha256']
            and row['state'] == 'ACCEPTED' and row['detail'].get('outcome_status') == 'PREPARATION_FAILED'
            and row['attempt_id'] and row.get('completion_sha256')
            and request['original_contract']['binding'].get('system') == 'H4'
            and row['request_sha256'] == outcome.get('request_sha256')
            and outcome.get('request_id') == row['job_id']
            and outcome.get('status') == 'PREPARATION_FAILED'
            and not request['preparation'].get('reissued_preparation')
            and not outcome.get('artifacts') and not outcome.get('git_bundles')
            and (outcome.get('failure_diagnostic') or {}).get('phase') == 'PROVIDER_RETURN'
            and OLD_LAMBDA_FAILURE.fullmatch(outcome.get('failure_summary') or '') is not None)


def obsolete_readiness(record, host=None):
    from trottertracks.rpe_optimizer_concurrent import preparation_adapter_mismatch
    decision = record.get('decision') or {}
    failures = record.get('failures') or {}
    targets = {host} if host is not None else set(failures)
    return not decision.get('eligible_host_ids') and preparation_adapter_mismatch(record, targets)


def same_price_input(old_request, new_request, cache, target):
    """Compare the fixed request plus the two verified packet leaves.

    Stage/batch and transport bytes may change. The compiler, cohort and
    physical cell (including both axes and the actual step) must agree.
    """
    from run_rpe_hchain_preparation import leaves
    old, new = old_request['preparation'], new_request['preparation']
    fields = ('scope_owner', 'fixed_plan_sha256', 'binding')
    if (target not in {(cid, index) for _, cid, index in price_probe_keys(old_request)}
            or target not in {(cid, index) for _, cid, index in price_probe_keys(new_request)}
            or any(old_request['original_contract'].get(k) != new_request['original_contract'].get(k)
            for k in fields) or old['source'] != new['source']):
        return False
    a, b = (json.loads(cache.read_verified_bytes(spec['inputs']['PLAN.json'])) for spec in (old, new))
    fields = ('owner', 'binding', 'target', 'compiler', 'scope', 'price_cohort',
              'verified_saved_preparations', 'saved_preparation_export', 'price_input_sources',
              'provider_contract', 'pr_df_price_lowering', 'preparation_validation', 'startup_git_inputs',
              'price_refinement')
    if (any(a.get(k) != b.get(k) for k in fields)
            or bool(a.get('pr_price_domain_validation')) != bool(b.get('pr_price_domain_validation'))):
        return False
    def active_policy(packet):
        policy = packet.get('price_policy') or {}
        return policy if policy.get('revision_mode', 'OFF') != 'OFF' else {}
    if active_policy(a) != active_policy(b):
        return False
    # A physical leaf may appear as a candidate round or a calibration-only
    # probe. Those labels do not enter the physical schedule or compilation.
    cells = [next(leaves(packet, spec['stage'], [list(target)]))[0]
             for packet, spec in ((a, old), (b, new))]
    physical = ('id', 'system', 'method', 'formula', 'prefix', 'T', 'q', 'R_outer', 'K', 'actual_step')
    return all(cells[0].get(k) == cells[1].get(k) for k in physical)


@lru_cache(maxsize=16)
def relative_price_capability(root, expected_sha):
    path = Path(root)/'src/trottertracks/rpe_hchain_price_lowering.py'
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected_sha:
        return False
    return any(isinstance(node,ast.Assign) and any(
        isinstance(target,ast.Name) and target.id=='PRICE_ROUNDOFF_POLICY' for target in node.targets)
        and isinstance(node.value,ast.Constant)
        and node.value.value=='RELATIVE_ROUNDOFF_1E-12_ABS_FLOOR_1E-16'
        for node in ast.parse(raw).body)


class PriceReissues:
    """One lightweight target index per controller, inspected only on demand."""

    def __init__(self, executor, run, owner, fixed_plan, current_requests=()):
        self.executor = executor
        self.run = run
        self.owner = owner
        self.fixed_plan = fixed_plan
        self.host = executor.distributed['local_worker']['host_id']
        self.jobs = defaultdict(set)
        self.done = set()
        self.retired = set()
        self.decisions = {}
        self.occupied = set()
        for job, outputs, state, outcome, reissued in executor.store.hchain_price_reissue_targets(owner, fixed_plan):
            for name in json.loads(outputs or '[]'):
                if name.startswith('prices/') and name.endswith('.json'):
                    cid, index = Path(name).stem.rsplit('-', 1)
                    target = cid, int(index)
                    self.jobs[target].add(job)
                    if (state not in ('CANCELLED','ACCEPTED')
                            or state == 'ACCEPTED' and (outcome != 'PREPARATION_FAILED' or reissued)):
                        self.occupied.add(target)
        with executor.state.cv:
            records = [(job, record['request']) for job,record in executor.preparation_pending.items()]
        for job, request in [*records, *current_requests]:
            self.track_request(job, request)

    def track_request(self, job, request):
        contract = request.get('original_contract') or {}
        if (contract.get('scope_owner'), contract.get('fixed_plan_sha256')) != (self.owner, self.fixed_plan):
            return
        for _, cid, index in price_probe_keys(request):
            target = cid, index
            if job not in self.jobs[target]:
                self.jobs[target].add(job)
                self.decisions.pop(target, None)

    def may_reissue(self, target):
        return (target in self.jobs and target not in self.done and target not in self.occupied
                and (target not in self.decisions or self.decisions[target] is not None))

    def consider(self, target, seen):
        """Return predecessors for a demanded missing leaf, or None to skip.

        An empty list means ordinary first admission. Only old capability
        failure with no owner, or the old lambda comparison, can bypass seen.
        """
        if target in self.done or target in self.occupied:
            return None
        jobs = self.jobs.get(target)
        if not jobs:
            return None if seen else []
        if target in self.decisions:
            decision = self.decisions[target]
            return None if seen and not decision else decision
        try:
            rows = self.executor.store.hchain_price_reissue_rows(jobs)
        except QueueConnectionBusy:
            return None
        pending = self.executor.preparation_pending
        failures, holds, predecessors = [], [], set()
        for job in jobs:
            row = rows.get(job)
            if row is not None and row['state'] != 'CANCELLED':
                if row['state'] != 'ACCEPTED' or row['detail'].get('outcome_status') != 'PREPARATION_FAILED':
                    self.decisions[target] = None
                    return None
                if row['request']['preparation'].get('reissued_preparation'):
                    self.decisions[target] = None
                    return None
                try:
                    outcome = json.loads((self.run/'jobs'/row['method']/job/'OUTCOME.json').read_bytes())
                except (OSError, ValueError):
                    # A missing/unreadable terminal receipt is not a retry reason.
                    return None
                failures.append((row, outcome))
                continue
            record = pending.get(job)
            if record:
                if record['request']['preparation'].get('reissued_preparation') or not obsolete_readiness(record, self.host):
                    self.decisions[target] = None
                    return None
                holds.append((job, record['request'], 'OBSOLETE_CAPABILITY', None))
        lambdas = []
        for row, outcome in failures:
            if old_lambda_failure(row, outcome):
                lambdas.append((row['job_id'], row['request'], 'OLD_LAMBDA_ROUNDOFF', row['attempt_id']))
                prior = row['request']['preparation'].get('supersedes_preparation') or {}
                if prior.get('reason') == 'HCHAIN_PROVIDER_IMPORT':
                    predecessors.add((prior.get('job_id'), prior.get('attempt_id')))
        lambda_ids = {x[0] for x in lambdas}
        if any(row['job_id'] not in lambda_ids
               and (row['job_id'], row['attempt_id']) not in predecessors for row, _ in failures):
            self.decisions[target] = None
            return None
        work = lambdas + holds
        decision = sorted(work, key=lambda item: item[0])
        self.decisions[target] = decision
        return None if seen and not decision else decision

    def bind(self, task, target, predecessors):
        if not predecessors:
            return True
        request = task['request']
        from trottertracks.rpe_preparation_worker import select_preparation_profile, check_required_adapter
        base = self.executor.distributed['local_worker']
        try:
            def checked_profile(req):
                selected = select_preparation_profile(base, req)
                check_required_adapter(req['preparation'], selected.get('preparation_adapter_manifest'), base)
                return selected

            profile = checked_profile(request)
            if any(reason == 'OLD_LAMBDA_ROUNDOFF' for _, _, reason, _ in predecessors):
                lower = 'src/trottertracks/rpe_hchain_price_lowering.py'
                required = profile['preparation_adapter_manifest']['files'].get(lower)
                if not relative_price_capability(profile['preparation_adapter_root'], required):
                    return self.block(target, 'RELATIVE_PRICE_ADAPTER_REQUIRED')
            for _, old, reason, _ in predecessors:
                if reason != 'OBSOLETE_CAPABILITY':
                    continue
                if old['preparation'].get('required_adapter_files') == request['preparation'].get('required_adapter_files'):
                    return self.block(target, 'OBSOLETE_CAPABILITY_UNCHANGED')
                if old['preparation'].get('required_adapter_commit'):
                    return self.block(target, 'FIXED_PREPARATION_ADAPTER_COMMIT')
            if any(not same_price_input(old, request, self.executor.artifact_cache, target)
                   for _, old, _, _ in predecessors):
                return self.block(target, 'FIXED_PRICE_INPUT_DIFFERS')
        except OSError:
            return False
        except (KeyError, ValueError, TypeError, StopIteration) as error:
            return self.block(target, str(error))
        try:
            rows = self.executor.store.hchain_price_reissue_rows(self.jobs[target])
        except QueueConnectionBusy:
            return False
        if any(row['state'] != 'CANCELLED'
               and (row['state'] != 'ACCEPTED' or row['detail'].get('outcome_status') != 'PREPARATION_FAILED'
                    or row['request']['preparation'].get('reissued_preparation')) for row in rows.values()):
            return self.block(target, 'OTHER_OWNER_OR_ACCEPTED_RESULT')
        for job in self.jobs[target]:
            record = self.executor.preparation_pending.get(job)
            if record and (record['request']['preparation'].get('reissued_preparation')
                           or not obsolete_readiness(record, self.host)):
                return self.block(target, 'OTHER_PENDING_OWNER')
        if task['budget'] != 'UNLIMITED':
            # Existing capped research contracts are not implicitly expanded.
            return self.block(target, 'FINITE_PREPARATION_BUDGET')
        # A durable request-local lineage makes the one retry survive a
        # controller restart. The ordinary admission hashes this new request.
        request['preparation']['reissued_preparation'] = [
            dict(job_id=job, reason=reason, attempt_id=attempt) for job, _, reason, attempt in predecessors]
        if any(reason == 'OLD_LAMBDA_ROUNDOFF' for _, _, reason, _ in predecessors):
            # A completed relative-roundoff attempt is terminal even on a
            # different technical error. This changes retry policy only.
            request['original_contract']['automatic_retry'] = False
            task['contract']['automatic_retry'] = False
        return True

    def block(self, target, reason):
        self.decisions[target] = None
        self.executor.log(event='HCHAIN_PRICE_REISSUE_HOLD', target=list(target), reason=reason)
        return False

    def submitted(self, target, job, predecessors):
        if not predecessors:
            return
        try:
            if job not in self.executor.preparation_pending and not self.executor.store.preparation_states([job]):
                return
        except QueueConnectionBusy:
            # The ordinary submission and its durable lineage may already
            # exist. Retain the old readiness; do not create another owner.
            self.done.add(target)
            return
        self.done.add(target)
        self.decisions.pop(target, None)
        self.executor.log(event='HCHAIN_PRICE_PREPARATION_REISSUED', job=job, target=list(target),
                          predecessors=[dict(job_id=old, reason=reason, attempt_id=attempt)
                                        for old, _, reason, attempt in predecessors])
        # The old readiness row is an unowned scheduling pointer. Retain its
        # original request and observations in the append-only progress log
        # before retiring that pointer, once all of its leaves are covered.
        # An already assigned or accepted attempt is never touched.
        for old, _, reason, _ in predecessors:
            if reason != 'OBSOLETE_CAPABILITY':
                continue
            try:
                self._retire_obsolete(old, job)
            except (OSError, QueueConnectionBusy):
                continue  # The original readiness remains intact.

    def _retire_obsolete(self, old, successor):
        executor = self.executor
        cv, pending, store = executor.state.cv, executor.preparation_pending, executor.store

        def covered(record):
            keys = price_probe_keys(record['request'])
            return keys and all((cid, i) in self.done or (cid, i) in self.occupied for _, cid, i in keys)

        def archive(record):
            executor.log(event='HCHAIN_PRICE_PREPARATION_RETIRED_READINESS', job=old,
                         successor=successor, saved_readiness=record)

        # Request inputs are immutable. Failures/eligibility can change in
        # place, so check them again after waiting for the durable writer.
        record = pending.get(old)
        if not record or not covered(record):
            return
        with ExitStack() as locks:
            if hasattr(store, 'retire_price_readiness'):
                with store.retire_price_readiness(old) as remove:
                    if remove is None:
                        return
                    # Never wait for cv while holding the SQLite writer.
                    if cv.acquire(blocking=False):
                        locks.callback(cv.release)
                        if pending.get(old) is record and obsolete_readiness(record, self.host):
                            archive(record)
                            remove()
                        else:
                            return
                    else:
                        remove = None
                if remove is not None:
                    # The transaction committed. A failed commit leaves the
                    # in-memory pointer intact, just like the legacy path.
                    pending.pop(old)
                    getattr(executor, 'preparation_holds', {}).pop(old, None)
                    self.retired.add(old)
                    return

        # Contended condition or older controller overlay. Re-read under
        # the original lock order, including a possibly replaced request.
        with cv:
            record = pending.get(old)
            if not record or not obsolete_readiness(record, self.host) or not covered(record):
                return
            state = store.preparation_states([old]).get(old)
            if state is not None and state[1] != 'CANCELLED':
                return
            archive(record)
            executor.discard_pending_preparation(old)
            getattr(executor, 'preparation_holds', {}).pop(old, None)
            self.retired.add(old)
