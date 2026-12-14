"""Phase-one postprocessing on the existing independent node and job queue."""
from collections import Counter, defaultdict, OrderedDict
from contextlib import contextmanager
import errno
import heapq
from queue import SimpleQueue
from fractions import Fraction
import json
import os
from pathlib import Path
import sqlite3

from rpe_hchain_phase2_backend import Backend
from rpe_hchain_q3 import EPSILON
from trottertracks.rpe_hchain_determination import digest
from trottertracks.rpe_hchain_price_wave import RevisionWave
from trottertracks.rpe_hchain_preparation_validation import price_counts
from trottertracks.rpe_local0_search import write
from trottertracks.rpe_phase1_screening import PRICE_WORKER, WORKER, plan_checks, worker_files
from trottertracks.rpe_phase2_candidate_reduction import PASS
from trottertracks.rpe_phase2_wave import DecisionWave, checked_closure
from trottertracks.rpe_phase2_decision import allocation_id
from trottertracks.rpe_large_shot_bounds import MAX_SHOTS_PER_AXIS
from trottertracks.rpe_phase2_risk import VERSION
from trottertracks.rpe_phase2_terminal_bound import VERSION as TERMINAL
from trottertracks.rpe_price_policy import fraction


def temporary(error):
    if isinstance(error, OSError):
        return error.errno in (errno.EIO, errno.ESTALE, errno.EAGAIN, errno.EBUSY, errno.ETIMEDOUT)
    return (isinstance(error, sqlite3.OperationalError)
            and any(word in str(error).lower() for word in ('busy', 'locked', 'disk i/o')))


class ScreenPrices(RevisionWave):
    def record(self, records):
        # Screening only adds registrations and complete immutable P4 cohorts.
        # Do not reload the entire ledger when one physical round completes.
        entries = [dict(r, root_policy=self.policy.sha256) for r in records]
        if entries:
            self.ledger.append(entries)
            self.current.update(((r['physical_id'], r['axis']), r) for r in entries)


class ScreenBackend(Backend):
    worker = WORKER
    admission = None

    def collect_prices(self, job, action, receipt):
        import base64
        import hashlib
        from trottertracks.rpe_method_optimizer import _outcome_metadata_int
        from trottertracks.rpe_q3_store import digest as request_digest

        # No private price file or ledger entry may precede receipt validation.
        indices = [item['index'] for item in receipt['receipts']]
        count = self.plan['scope']['price_paths']
        if (action['stage'] != 'P4' or receipt.get('evaluator') != VERSION
                or any(type(i) is not int or not 0 <= i < count for i in indices)
                or indices != sorted(set(indices))):
            raise ValueError('Wrong price evaluator or path indices')
        cid = action['configuration_id']
        if hasattr(self.executor, 'store'):
            owner = self.executor.store.row(job)
            request = owner['request']
            spec = request['preparation']
            if (request['request_id'] != job or request_digest(request) != owner['request_sha256']
                    or request['original_contract'] != dict(scope_owner=self.plan['owner'],
                        fixed_plan_sha256=self.settings['plan']['sha256'], phase2_policy=self.wave.policy_id)):
                raise ValueError('Unmatched price reservation')
            # A retired case can be absent after restart. Recover its fixed
            # inputs for receipt checks only, never insert it into the selector.
            sha = spec['inputs']['PHASE2_PACKET.json']
            packet = json.loads(self.executor.artifact_cache.read_verified_bytes(sha), parse_int=_outcome_metadata_int)
            case = packet['case']
            if packet['action'] != action or case['id'] != cid or indices != packet['indices']:
                raise ValueError('Different price packet or path cohort')
        else:
            case = self.cases[cid]
        cell = next(c for c in case['rounds'] if c['id'] == action['physical_id'])
        for item in receipt['receipts']:
            archive = item.get('events')
            if isinstance(archive, dict) and 'inline_json_xz' in archive:
                raw = base64.b64decode(archive['inline_json_xz'], validate=True)
                if len(raw) != archive['size_bytes'] or hashlib.sha256(raw).hexdigest() != archive['sha256']:
                    raise ValueError('Changed phase-one event archive')
        records = self.price_records(action, receipt, cell)
        self.executor.adopt_preparation(job)
        self.revisions.record(records)
        return True

    def original_path(self, original, action):
        # Relative locators come from Executor.root or the RUN. A stale
        # mount prefix or a short ID may be rebound only to that same job.
        path = Path(original)
        root = Path(getattr(self.executor, 'root', self.run))
        source = (self.run if path.parts[:1] == ('jobs',) else root) / path
        if (source/'REQUEST.json').is_file() or not hasattr(self.executor, 'store'):
            return source
        from trottertracks.rpe_q3_store import digest as request_digest
        method = self.cases[action['configuration_id']]['method']
        owner = self.executor.store.row(path.name)
        candidate = self.run / 'jobs' / method / path.name
        if (not owner or owner['state'] != 'ACCEPTED' or owner.get('adopted_epoch') is None
                or owner['method'] != method or owner['request']['request_id'] != path.name
                or request_digest(json.loads((candidate/'REQUEST.json').read_bytes())) != owner['request_sha256']):
            raise ValueError('No matching adopted source for Q3 locator')
        return candidate

    def serialize(self, packet):
        # Preserve the exact canonical bytes (also the preparation identity).
        # Avoid Python's quadratic decimal encoder for huge raw Q3 bounds.
        from trottertracks.rpe_method_optimizer import _outcome_text
        def encode(value):
            if type(value) is int and value.bit_length() > 12000:
                if value.bit_length() <= 16384:
                    from decimal import Decimal
                    return str(Decimal(value))
                return _outcome_text(value)
            if isinstance(value, dict):
                return '{' + ','.join(json.dumps(k) + ':' + encode(value[k]) for k in sorted(value)) + '}'
            return json.dumps(value, sort_keys=True, separators=(',', ':'))
        return ('{' + ','.join(json.dumps(k) + ':' + (encode(v) if k == 'outcome' else
                json.dumps(v, sort_keys=True, separators=(',', ':'))) for k,v in sorted(packet.items())) + '}').encode()

    def validate_original(self, action, req, prior):
        if action['kind'] == 'TERMINAL':
            if (prior.get('status') != 'INCONCLUSIVE' or not req.get('request_id')
                    or req['method'] != self.cases[action['configuration_id']]['method']
                    or fraction(prior['MSE_upper']) != self.upper[action['allocation']]
                    or not 0 <= fraction(prior['MSE_lower']) <= Fraction(EPSILON)**2 < self.upper[action['allocation']]):
                raise ValueError('Not an accepted inconclusive Q3 allocation')

    def preparation(self, plan, kind, sha):
        request = super().preparation(plan, kind, sha)
        if kind == 'PRICE':
            request['preparation']['command'][2] = '@TRANSPORT@/' + PRICE_WORKER
        return request

    def reserve(self, request):
        if self.admission is None:
            return super().reserve(request)
        return self.executor.submit_preparation(request, budget=self.budget, approved=True,
            contract=request['original_contract'], _screen_ready=self.admission)

    def collect_one(self, rid, job, serialized):
        action = json.loads(serialized)
        try:
            return super().collect_one(rid, job, serialized, report_unowned=True)
        except Exception as error:
            if temporary(error):
                return False
            if action['kind'] != 'TERMINAL':
                raise
            self.holds[rid] = type(error).__name__
            with self.wave.connection() as db:
                db.execute("UPDATE work SET status='TECHNICAL_HOLD' WHERE id=? AND status='SUBMITTED'", (rid,))
            return True

    def accept(self, rid, job, action, receipt):
        if receipt.get('evaluator') != VERSION:
            raise ValueError('Different screening evaluator')
        if action['kind'] == 'TERMINAL':
            if (receipt['terminal_version'] != TERMINAL
                    or not 0 <= fraction(receipt['lower']) <= self.upper[action['allocation']]):
                raise ValueError('Invalid terminal bound')
        elif action['kind'] == 'STRICT_CLOSURE':
            checked_closure(action, receipt)
        # Adoption is idempotent. Keep SUBMITTED until it succeeds, so
        # busy or EIO between the two stores never loses the owner.
        if action['kind'] != 'PRICE':  # P4 adopts before publishing either price axis.
            self.executor.adopt_preparation(job)
        self.wave.accept(rid, receipt)
        self.accepted[rid] = (action, receipt)

    def required_files(self, kind):
        return self.screen_files[kind]

    def path(self, cell, i):
        return self.wave.directory / 'prices' / f"{cell['id']}-{i}.json"

    def available_path(self, cell, index):
        path = self.path(cell, index)
        if path.exists():
            return path
        original = self.run / 'prices' / path.name
        if original.is_file():
            # A model can reference a cell with partial original observations.
            # Validate the exact path before excluding it from the work list.
            price_counts(self.plan, cell, json.loads(original.read_bytes()), index)
            return original
        return path


class AutoScreen:
    def __init__(self, run, executor, settings, plan, provider):
        self.executor = executor
        self.directory = Path(run) / 'phase1-screen'
        self.directory.mkdir(exist_ok=True)
        self.option = settings['phase1_screening']
        if (self.option['plan_sha256'] != settings['plan']['sha256'] or settings.get('shadow_determination')
                or plan.get('phase2_policy', {}).get('mode', 'OFF') != 'OFF'
                or plan.get('price_policy', {}).get('revision_mode', 'OFF') != 'OFF'):
            raise ValueError('Separate phase-one screening requires an unmixed fixed PLAN')
        self.comparison = dict(p4_mode=self.option.get('p4_mode','LEGACY'),
                               p4_min_affected=self.option.get('p4_min_affected'))
        self.model_error = None
        if 'fixed_r_model' in self.option:
            from trottertracks.rpe_phase1_model import load_model
            try:
                self.comparison['model'] = load_model(self.option['fixed_r_model'], self.option['plan_sha256'])
            except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
                self.model_error = str(exc)[:320]
        self.provider = provider
        self.plan = plan
        # The private price ledger cannot change registration, κ or the Q3 verdict.
        self.prices = ScreenPrices(dict(price_policy=dict(revision_mode='APPLY')), self.directory)
        self.prices.run = Path(run)
        self.prices.direct_evidence = {key + (tuple(e['sha256'] for e in p['evidence']),): p['point']
                                       for key, p in self.prices.current.items() if p['stage']=='P4'}
        key = digest([plan['owner'], self.prices.policy.sha256, self.option['actions'],
                      self.option['budget'], self.option['plan_sha256']])
        self.wave = DecisionWave(self.directory, key, dict(mode='APPLY'))
        self.backend = ScreenBackend(run, executor, settings, self.wave, self.prices)
        self.backend.upper = {}
        self.wave.busy_timeout = 0.05
        self.backend.screen_files = {kind: worker_files(Path(__file__).resolve().parents[1], (kind,))
                                     for kind in self.option['actions']}
        self.backend.budget = self.option['budget']
        self.price_worker_pending = False
        if 'PRICE' in self.backend.screen_files and hasattr(executor, 'distributed'):
            local = executor.distributed.get('local_worker') or {}
            required = self.backend.screen_files['PRICE'].get(PRICE_WORKER)
            if not required or not any(
                    r['profile'].get('preparation_adapter_manifest', {}).get('files', {}).get(PRICE_WORKER) == required
                    for r in local.get('preparation_profiles', ())
                    if r.get('stage') == 'determination' and r.get('provider') == 'HCHAIN_DETERMINATION'):
                self.price_worker_pending = True
                self.comparison['p4_mode'] = 'DEFER'
        self.accepted = self.backend.accepted = {}
        self.status = {}
        self.runs = 0
        self.cases = None
        self.skipped = Counter()
        self.deferred_refresh = False
        with self.wave.connection() as db:
            db.execute('CREATE INDEX IF NOT EXISTS screen_status ON work(status)')
            db.execute('CREATE INDEX IF NOT EXISTS screen_allocation ON work(allocation,status)')
            for rid, result in db.execute("SELECT id,result FROM work WHERE status='TECHNICAL_HOLD' "
                                          "AND job IS NULL AND result IS NOT NULL"):
                self.backend.holds[rid] = json.loads(result)['reason']
            for rid, request, receipt in db.execute("SELECT id,request,result FROM work WHERE status='ACCEPTED'"):
                self.accepted[rid] = (json.loads(request), json.loads(receipt))

        if ('TERMINAL' in self.option['actions']
                and hasattr(getattr(executor, 'store', None), 'unstarted_determinations')):
            try:
                self.restore_queued()
            except Exception:
                self.close()
                raise

    def restore_queued(self):
        """Repair the reserve/record gap. Never create a reservation or change its state."""
        from trottertracks.rpe_preparation_queue import normalize_preparation_request
        from trottertracks.rpe_method_optimizer import _outcome_int
        from trottertracks.rpe_q3_store import digest as request_digest
        store = self.executor.store
        with self.wave.connection() as db:
            known = {r[0] for r in db.execute("SELECT job FROM work WHERE job IS NOT NULL")}
        for job in store.unstarted_determinations():
            if job in known:
                continue
            try:
                owner = store.row(job)
                if not owner or owner['state'] != 'QUEUED' or owner['attempt_id'] is not None:
                    continue
                request = owner['request']
                sha = request['preparation']['inputs']['PHASE2_PACKET.json']
                expected = normalize_preparation_request(self.backend.preparation(self.plan, 'TERMINAL', sha))
                if request != expected or expected['request_id'] != job:
                    continue
                if request_digest(request) != owner['request_sha256']:
                    raise ValueError('Queued request hash differs')
                packet = json.loads(self.executor.artifact_cache.read_verified_bytes(sha), parse_int=_outcome_int)
                a, req, prior = packet['action'], packet['request'], packet['outcome']
                case = packet['case']
                aid = allocation_id(req)
                if (a['kind'] != 'TERMINAL' or a['phase'] != 1 or a['terminal_version'] != TERMINAL
                        or a['evaluator'] != VERSION or a['id'] != digest({k:v for k,v in a.items() if k!='id'})
                        or aid != a['allocation'] or allocation_id(a) != aid or case['id'] != req['configuration_id']
                        or req['method'] != case['method'] or packet['plan']['owner'] != self.plan['owner']
                        or req['request_id'] != prior['request_id'] or prior['status'] != 'INCONCLUSIVE'):
                    raise ValueError('Mismatched queued terminal packet')
                bound = fraction(prior['MSE_upper'])
                if not 0 <= fraction(prior['MSE_lower']) <= Fraction(EPSILON)**2 < bound:
                    raise ValueError('Invalid queued terminal interval')
                cohort = case['method'] + '/' + str(len(a['N_X'])-1)
                self.record_owner(cohort, a, job, json.dumps([hex(bound.numerator), hex(bound.denominator)]),
                                  reconnect=True)
                self.backend.holds.pop(a['id'], None)
            except (KeyError, ValueError, TypeError, ArithmeticError, OSError) as exc:
                if temporary(exc):
                    raise
                self.skipped['queued_identity_hold'] += 1
                self.executor.log(event='SCREEN_OWNER_HOLD', job=job, reason=str(exc)[:320])

    def close(self):
        self.prices.ledger.close()

    def initialize(self, cases, rows, results):
        allocations = []
        chosen = {}
        for result in results.values():
            for row in result.get('by_configuration', ()):
                cid = row['configuration_id']
                if cid not in cases or not row.get('allocations'):
                    continue
                if row.get('execution_hold') or row.get('technical_recovery_only'):
                    self.skipped['configuration_hold'] += 1
                    continue
                if any(a['status'] in (PASS, 'INCONCLUSIVE') for a in row['allocations']):
                    chosen[cid] = cases[cid]
                    allocations.append(row)
        # Restore original bounds even for final-only owners whose candidates
        # disappeared before resume. Never use the current selector as proof.
        with self.wave.connection() as db:
            for aid, prior in db.execute("SELECT allocation,result FROM work WHERE status='SUBMITTED' "
                                         "AND result IS NOT NULL AND json_extract(request,'$.kind')='TERMINAL'"):
                if aid not in self.backend.upper:
                    num, den = json.loads(prior)
                    self.backend.upper[aid] = Fraction(int(num,16), int(den,16))
        # A parallel PRICE may still be returning for a retired configuration.
        # Preserve its input for receipt validation only, never for selection.
        owners = {}
        if self.option.get('parallel_cost'):
            with self.wave.connection() as db:
                for payload, in db.execute("SELECT request FROM work WHERE status='SUBMITTED'"):
                    action = json.loads(payload)
                    cid = action['configuration_id']
                    if action['kind'] == 'PRICE' and cid in self.backend.cases:
                        owners[cid] = self.backend.cases[cid]
        self.backend.update_inputs(self.plan, owners | chosen, allocations)
        for row in allocations:
            for a in row['allocations']:
                if a.get('job') and a['status'] == 'INCONCLUSIVE':
                    aid = allocation_id(dict(a, configuration_id=row['configuration_id']))
                    upper = fraction(a['MSE_upper'])
                    if self.backend.upper.setdefault(aid, upper) != upper:
                        raise ValueError('Different original Q3 upper bound on resume')
        self.prices.register(self.provider, self.plan, [c for cid, c in chosen.items() if cid in rows],
                             rows, all_methods=True)
        self.cases, self.rows = chosen, allocations

    def collect(self, only=None):
        with self.wave.connection() as db:
            jobs = db.execute("SELECT id,job,request FROM work WHERE status='SUBMITTED'").fetchall()
        return [json.loads(request) for rid, job, request in jobs
                if (only is None or rid in only) and not self.backend.collect_one(rid, job, request)]

    def issue(self, cohort, action, *, peak=None):
        rid = action['id']
        detail = None
        try:
            job = self.backend.submit(rid, action)
        except Exception as error:
            if action['kind'] != 'TERMINAL' or temporary(error):
                raise
            detail = str(error)[:320]
            self.backend.holds[rid] = type(error).__name__
            job = None
        if not job and (action['kind'] != 'TERMINAL' or rid not in self.backend.holds):
            return None
        # Keep the original bound for an owner restored before selector replay.
        # Acceptance replaces this provisional value with the verified proof.
        prior = json.dumps(dict(peak=peak)) if peak else None
        if not job:
            prior = json.dumps(dict(reason=self.backend.holds[rid], detail=detail,
                                    source=str(self.backend.inputs.get(action['allocation']))))
        if job and action['kind'] == 'TERMINAL':
            bound = self.backend.upper[action['allocation']]
            prior = json.dumps([hex(bound.numerator), hex(bound.denominator)])
        self.record_owner(cohort, action, job, prior)
        return job

    def record_owner(self, cohort, action, job, prior, *, reconnect=False):
        rid = action['id']
        with self.wave.connection() as db:
            # A diagnosed hold can only reconnect to an existing verified
            # unstarted reservation. It never authorizes a new submission.
            if reconnect:
                saved = db.execute('SELECT request FROM work WHERE id=?', (rid,)).fetchone()
                if saved and json.loads(saved[0]) != action:
                    raise ValueError('Different action for queued reservation')
            changed = db.execute("""INSERT INTO work(id,cohort,allocation,status,job,request,result)
                       VALUES(?,?,?,?,?,?,?) ON CONFLICT(id) DO UPDATE SET
                       status=excluded.status, job=excluded.job, result=excluded.result
                       WHERE work.status='TECHNICAL_HOLD' AND work.job IS NULL AND (work.result IS NULL OR ?)
                       AND work.allocation=excluded.allocation AND work.cohort=excluded.cohort""",
                       (rid, cohort, action['allocation'], 'SUBMITTED' if job else 'TECHNICAL_HOLD',
                        job, json.dumps(action), prior, reconnect))
            if not changed.rowcount:
                raise ValueError('Another screening owner already exists')

    def tick(self, slots):
        """Called only at an idle boundary after the normal selector and preparation queue."""
        if self.executor._user_stop_requested() or self.executor.state.failure:
            return False
        previous = len(self.accepted), len(self.backend.holds)
        active = self.collect()
        if active and self.runs:
            # Coalesce short completions. A single long compile cannot hold
            # up an entire batch once capacity becomes available again.
            changed = previous != (len(self.accepted), len(self.backend.holds))
            if not changed and not self.deferred_refresh:
                return True
            if len(active) * 2 > slots:
                self.deferred_refresh = True
                return True
        self.deferred_refresh = False
        self.runs += 1
        jobs, result, counts = plan_checks(
            self.cases, self.rows, self.prices.current, self.accepted.values(),
            actions=self.option['actions'], paths=self.plan['scope']['price_paths'],
            threshold=Fraction(EPSILON)**2, **self.comparison)
        busy = {a['id'] for a in active}
        terminal_cases = {a['configuration_id'] for a in active if a['kind'] == 'TERMINAL'}
        used = {pid for a in active for pid in a.get('physical_rounds', ())}
        used.update(a['physical_id'] for a in active if a['kind'] == 'PRICE')
        with self.wave.connection() as db:
            held = {rid: json.loads(req) for rid, req in db.execute(
                "SELECT id,request FROM work WHERE status='TECHNICAL_HOLD' "
                "AND (job IS NOT NULL OR result IS NOT NULL OR json_extract(request,'$.kind')!='TERMINAL')")}
        for action in held.values():
            used.update(action.get('physical_rounds', ()))
            if action['kind'] == 'PRICE':
                used.add(action['physical_id'])
        running_prices = {a['physical_id'] for a in active if a['kind'] == 'PRICE'}
        submitted = 0
        for cohort, action in jobs:
            if (len(active) + submitted >= slots or self.executor._user_stop_requested()
                    or self.executor.state.failure):
                break
            if self.backend.budget != 'UNLIMITED' and (
                    len(self.accepted) + len(held) + len(active) + submitted >= self.backend.budget):
                break
            rid = action['id']
            if (rid in busy or rid in held or rid in self.accepted or action.get('physical_id') in used
                    or used.intersection(action.get('physical_rounds', ()))):
                continue
            if action['kind'] == 'TERMINAL' and (action['configuration_id'] in terminal_cases or
                    running_prices.intersection(result['details'][action['allocation']]['cost']['missing'])):
                continue
            # Submit outside the SQLite transaction. The backend uses an
            # idempotent fixed request and retains the original attempt owner.
            job = self.issue(cohort, action)
            if not job:
                if action['kind'] == 'TERMINAL':
                    held[rid] = action
                continue
            submitted += 1
            if action['kind'] == 'TERMINAL':
                terminal_cases.add(action['configuration_id'])
            if action['kind'] == 'PRICE':
                running_prices.add(action['physical_id'])
        running = len(active) + submitted
        state = 'RUNNING' if running else 'INPUT_HOLD' if jobs or held else 'PHASE_ONE_EXHAUSTED'
        if not running and jobs and self.backend.budget != 'UNLIMITED' and (
                len(self.accepted) + len(held) >= self.backend.budget):
            state = 'BUDGET_EXHAUSTED'
        if state == 'PHASE_ONE_EXHAUSTED' and self.skipped:
            state = 'INPUT_HOLD'
        self.status = dict(status=state, submitted=running, accepted=len(self.accepted), skipped=dict(self.skipped),
                           technical_holds=len(held), waiting=dict(Counter(self.backend.holds.values())),
                           cohorts=counts, model_error=self.model_error,
                           p4_mode=self.comparison['p4_mode'], price_worker_pending=self.price_worker_pending)
        write(self.directory / 'STATUS.json', self.status, compact=True, only_changed=True)
        if not running and not self.executor._user_stop_requested():
            self.handoff(result)
        return bool(running)

    def handoff(self, result):
        path = self.directory / 'HANDOFF.jsonl'
        temp = path.with_suffix('.pending')
        with temp.open('w') as stream:
            for row in result['details'].values():
                leader = result['incumbents'].get(row['cohort'])
                item = {k: row[k] for k in ('cohort','configuration_id','allocation','job','mse','reason')}
                item.update(N_X=row['N_X'], N_Y=row['N_Y'], lower=str(row['cost']['direct_lower']),
                            missing_direct=row['cost']['missing'], dominated_by=row.get('dominated_by'),
                            incumbent=leader and leader['allocation'],
                            upper=leader and str(leader['cost']['direct_upper']))
                if 'conditional' in row:
                    item['conditional'] = row['conditional']
                print(json.dumps(item, separators=(',', ':')), file=stream)
        os.replace(temp, path)


def spare_launches(executor):
    """Read the latest native worker offer. No diagnostics or historical idle flags."""
    host = executor.hosts.get('local') or {}
    report = host.get('resource_report') or {}
    feedback = report.get('feedback') or {}
    live = report.get('pbs_live_headroom') or {}
    bounds = live.get('offer_bounds') or {}
    index = executor.state.tasks
    if (not executor._offer_fresh('local') or not host.get('accepting_new_jobs')
            or feedback.get('controller_invocation') != executor.invocation
            or feedback.get('screen_revision') != index.queued_revision or index.queued_q3
            or not (host.get('host_admission') or {}).get('accepting', True)
            or live.get('wait') not in ('NO_READY_DEMAND', 'LIVE_COMPILE_MEMORY_WAIT')
            or live.get('jobs') or live.get('ready_q3_waiting_startup') or live.get('ready_q3_waiting_poll')
            or live.get('observed_cpu_cores') is None or not live.get('guard_bytes')
            or live['free_bytes'] <= live['guard_bytes']):
        return 0
    # Dynamic capacity equals occupied + jobs already offered. It can equal
    # occupied precisely when demand is empty. Use actual hard limits only.
    room = min(int(live['available_cpu']), bounds['launch'], bounds['admission'])
    for limit in ((host.get('host_admission') or {}).get('max_slots'),
                  (report.get('limits') or {}).get('explicit_max_slots')):
        if type(limit) is int:
            room = min(room, limit - live['occupied'])
    return max(0, room - 1)


class TerminalHeads:
    """Selector threads offer accepted rows. Only the controller consumes and advances heads."""
    def __init__(self):
        self.inbox = SimpleQueue()
        self.seen = set()
        self.groups = defaultdict(list)
        self.ready = OrderedDict()

    def observe(self, row):
        x = row['N_X']
        if (row['status'] == 'INCONCLUSIVE' and row.get('job') and x == row['N_Y']
                and 1 <= len(x) <= 13 and all(type(n) is int and n > 0 for n in x)):
            self.inbox.put((row['configuration_id'], tuple(x), row['job'], row['MSE_upper']))

    def update(self):
        while not self.inbox.empty():
            cid, shots, job, upper = self.inbox.get_nowait()
            key = cid, shots
            if key not in self.seen:
                self.seen.add(key)
                heapq.heappush(self.groups[cid], (sum(shots), shots, job, upper))
                self.ready[cid] = None

    def head(self, cid, accepted):
        group = self.groups[cid]
        while group:
            _, shots, job, upper = group[0]
            if shots[-1] > MAX_SHOTS_PER_AXIS:
                break
            row = dict(configuration_id=cid, N_X=list(shots), N_Y=list(shots))
            action = dict(row, allocation=allocation_id(row), evaluator=VERSION,
                          kind='TERMINAL', phase=1, terminal_version=TERMINAL)
            rid = action['id'] = digest(action)
            if rid not in accepted:
                return action, job, upper
            lower = fraction(accepted[rid][1]['lower'])
            if lower <= Fraction(EPSILON)**2 or lower > fraction(upper):
                break
            heapq.heappop(group)


def physical_ids(action):
    return (action['physical_id'],) if action['kind'] == 'PRICE' else action['physical_rounds']


class CostChecks:
    """Incremental, provisional selection. Only the final pass produces exclusions."""
    def __init__(self, registrations):
        self.registrations = registrations
        self.inbox = SimpleQueue()
        self.groups = defaultdict(dict)
        self.dirty = OrderedDict()
        self.waiting = OrderedDict()
        self.registered = set()
        self.by_physical = defaultdict(set)
        self.ceilings = set()
        self.blocked = set()
        self.closures = defaultdict(set)
        self.bounds = {}

    def record(self, rid, action):
        if action['kind'] == 'STRICT_CLOSURE':
            for pid in physical_ids(action):
                self.closures[pid].add(rid)
        elif action['kind'] == 'TERMINAL':
            self.bounds[action['allocation']] = rid

    def observe(self, case, row):
        # Called on the selector thread. Never read receipts or run the planner here.
        x = row['N_X']
        if (1 <= len(x) <= 13 and x == row['N_Y'] and all(type(n) is int and n > 0 for n in x)):
            self.inbox.put((row['configuration_id'], tuple(x), row['job'], row['status'],
                            row.get('cost'), row.get('MSE_upper'), case.get('signal_closure'),
                            case.get('closure_screening_rounds')))

    def update(self, cases):
        while not self.inbox.empty():
            cid, shots, job, status, cost, upper, closure, screening = self.inbox.get_nowait()
            case = cases.get(cid)
            if not case or len(case['rounds']) != len(shots):
                continue
            group = case['method'], len(shots)-1
            entries = self.groups[group]
            if cid not in entries:
                entries[cid] = {}
                for cell in case['rounds']:
                    self.by_physical[cell['id']].add(group)
            # Use one cheap PASS and one unresolved head per configuration.
            # The final selection still sees every accepted allocation.
            old = entries[cid].get(status)
            rank = (cost is None, fraction(cost) if cost is not None else 0, sum(shots), shots)
            if old and (old[0] < rank or old[:2] == (rank, job)):
                continue
            a = dict(N_X=list(shots), N_Y=list(shots), job=job, status=status, cost=cost, MSE_upper=upper)
            entries[cid][status] = (rank, job, a, closure, screening)
            if status == PASS or group in self.ceilings:
                if cid not in self.registered:
                    self.waiting[cid] = group
                self.dirty[group] = None

    def register(self, engine, cases, eligible):
        # Bound receipt I/O per poll. Late registrations are observed even
        # when the Q3 verdict hasn't changed since the last selector replay.
        batch = []
        for _ in range(min(32, len(self.waiting))):
            cid, group = self.waiting.popitem(last=False)
            self.waiting[cid] = group
            axes = self.registrations.get(cid, {}).get('price_axes')
            if axes and eligible(cid):
                batch.append(cases[cid])
                # Direct evidence may need one NFS read per path. Avoid
                # synchronously reading several configurations of receipts.
                if any(axis['kind'] == 'DIRECT_COMPILED_RZ' for axis in axes):
                    break
        if batch:
            engine.prices.register(engine.provider, engine.plan, batch, self.registrations, all_methods=True)
            for case in batch:
                cid = case['id']
                self.registered.add(cid)
                self.dirty[self.waiting.pop(cid)] = None

    def changed(self, action, held=False):
        for pid in physical_ids(action):
            if held:
                self.blocked.add(pid)
            for group in self.by_physical[pid]:
                self.dirty[group] = None

    def select(self, engine, eligible):
        group = next(iter(self.dirty))
        if self.dirty[group] is not None:
            return group, self.dirty.pop(group)
        rows, cells, proofs = [], set(), set()
        for cid, states in self.groups[group].items():
            if not eligible(cid):
                continue
            chosen = states.get(PASS)
            if not chosen and group in self.ceilings:
                chosen = states.get('INCONCLUSIVE')
            if not chosen:
                continue
            _, _, a, closure, screening = chosen
            if self.bounds and a['status'] == 'INCONCLUSIVE':
                rid = self.bounds.get(allocation_id(dict(a, configuration_id=cid)))
                if rid:
                    proofs.add(rid)
            rows.append(dict(configuration_id=cid, allocations=[a], signal_closure=closure,
                             closure_screening_rounds=screening))
            cells.update(c['id'] for c in engine.backend.cases[cid]['rounds'])
        engine.backend.update_inputs(engine.plan, engine.backend.cases, rows)
        for pid in cells:
            proofs.update(self.closures.get(pid, ()))
        prices = {k: engine.prices.current[k] for pid in cells for k in ((pid,'X'),(pid,'Y'))
                  if k in engine.prices.current}
        actions = set(engine.option['actions']) - {'TERMINAL'}
        jobs, result, _ = plan_checks(engine.backend.cases, rows, prices, (engine.accepted[r] for r in proofs),
                                     actions=actions, paths=engine.plan['scope']['price_paths'],
                                     threshold=Fraction(EPSILON)**2, **engine.comparison)
        self.dirty.pop(group)
        if (result['incumbents'] or result.get('conditional_leaders')) and group not in self.ceilings:
            self.ceilings.add(group)
            for cid in self.groups[group]:
                if cid not in self.registered:
                    self.waiting[cid] = group
            self.dirty[group] = None
        return group, jobs


def cost_peak(engine, action):
    from trottertracks.rpe_local_audit_pilot import COLD_COMPILE_MEMORY
    if action['kind'] == 'STRICT_CLOSURE':
        return COLD_COMPILE_MEMORY
    # Never race ordinary registration for an unpriced cell. Reuse the
    # single-path RZ memory estimate from H4 validation (the paths run serially).
    axes = [engine.prices.current.get((action['physical_id'], ax)) for ax in 'XY']
    if any(not p or p.get('point') is None for p in axes):
        return None
    return max(COLD_COMPILE_MEMORY, 1_100_000_000 + int(max(fraction(p['point']) for p in axes)*2050))


class ParallelTerminal:
    def __init__(self, engine, cases, stopped, *, executor=None, factory=None, rows=None):
        self.engine = None
        self.executor = engine.executor if engine else executor
        self.factory = factory
        self.disabled = False
        self.stopped = stopped
        self.heads = TerminalHeads()
        self.cost = CostChecks(rows if rows is not None else {})
        self.cost_running = {}
        self.peaks = {}
        self.cases = {case['id']: case for case in cases}
        if engine:
            self.restore(engine)

    def restore(self, engine):
        self.cost_enabled = engine.option.get('parallel_cost', False)
        if self.cost_enabled:
            for rid, (action, _) in engine.accepted.items():
                self.cost.record(rid, action)
        engine.backend.update_inputs(engine.plan, self.cases, [])
        self.running = {}
        self.jobs = {}
        self.deferred = 0
        self.held = set()
        with engine.wave.connection() as db:
            for rid, status, payload, prior, job in db.execute(
                    "SELECT id,status,request,result,job FROM work WHERE status IN ('SUBMITTED','TECHNICAL_HOLD')"):
                action = json.loads(payload)
                if status == 'TECHNICAL_HOLD':
                    if job is None and prior is None and action['kind'] == 'TERMINAL':
                        continue
                    self.held.add(rid)
                    if self.cost_enabled and action['kind'] != 'TERMINAL':
                        self.cost.changed(action, held=True)
                    continue
                if action['kind'] != 'TERMINAL':
                    # Only a pre-issued parallel owner carries a peak estimate.
                    # Work issued in the final pass waits for that pass on resume.
                    if not (self.cost_enabled and prior and action['kind'] in engine.option['actions']):
                        # A deferred owner still owns its physical cells, including
                        # aliases of a configuration retired since submission.
                        if self.cost_enabled:
                            self.cost.blocked.update(physical_ids(action))
                        self.deferred += 1
                        continue
                    self.peaks[job] = json.loads(prior)['peak']
                    self.cost_running[rid] = action
                elif self.cost_enabled and not engine.option.get('parallel_terminal'):
                    self.deferred += 1
                    continue
                elif prior:
                    num, den = json.loads(prior)
                    engine.backend.upper[action['allocation']] = Fraction(int(num, 16), int(den, 16))
                self.running[rid] = action['configuration_id']
                self.jobs[rid] = job
        self.publish()
        self.engine = engine

    def publish(self):
        self.executor.parallel_cost_bytes = dict(self.peaks)
        self.executor.parallel_terminal_jobs = frozenset(self.jobs.values())

    def cost_room(self, peak):
        if not self.room():
            return False
        live = self.executor.hosts['local']['resource_report']['pbs_live_headroom']
        charged = set(live.get('cost_screen_owners', ()))
        pending = sum(size for job, size in self.peaks.items() if job not in charged)
        return (live['wait'] == 'NO_READY_DEMAND' and not live.get('poll_reserved_launches')
                and (live.get('compile_memory_bytes') or 0) >= peak + pending + live['guard_bytes'])

    def issue_cost(self, excluded, retired):
        def eligible(cid):
            case = self.cases[cid]
            return (cid not in excluded and cid not in retired
                    and cid not in getattr(self.executor, 'execution_holds', {}).get(case['method'], {}))

        engine = self.engine
        self.cost.register(engine, self.cases, eligible)
        if not self.cost.dirty:
            return
        group, jobs = self.cost.select(engine, eligible)
        waiting = []
        busy = {pid for action in self.cost_running.values() for pid in physical_ids(action)}
        for i, (cohort, action) in enumerate(jobs):
            if not self.room():
                waiting.extend(jobs[i:])
                break
            rid, cid = action['id'], action['configuration_id']
            ids = physical_ids(action)
            if not eligible(cid):
                self.cost.changed(action)
                continue
            if (rid in self.held or rid in engine.accepted or rid in self.running
                    or self.cost.blocked.intersection(ids) or busy.intersection(ids)):
                continue
            peak = cost_peak(engine, action)
            if peak is None:
                continue
            if not self.cost_room(peak):
                waiting.append((cohort, action))
                continue
            engine.backend.admission = lambda: eligible(cid) and self.cost_room(peak)
            try:
                owner = engine.issue(cohort, action, peak=peak)
                if owner:
                    self.running[rid] = cid
                    self.jobs[rid] = owner
                    self.peaks[owner] = peak
                    self.cost_running[rid] = action
                    busy.update(ids)
                    self.publish()
                elif rid in engine.backend.holds:
                    self.held.add(rid)
                    self.cost.changed(action, held=True)
                else:
                    self.cost.changed(action)
                    break
            except Exception:
                self.cost.changed(action)
                raise
            finally:
                engine.backend.admission = None
        if waiting:
            # A small offer or memory pressure changes capacity, not the comparison.
            self.cost.dirty.setdefault(group, waiting)

    def room(self):
        if self.stopped() or self.executor.state.failure or self.executor._user_stop_requested():
            return False
        budget = self.engine.backend.budget
        if budget != 'UNLIMITED' and (
                len(self.engine.accepted) + len(self.running) + self.deferred + len(self.held) >= budget):
            return False
        return spare_launches(self.executor) > len(self.running)

    def poll(self, excluded, retired):
        if self.disabled:
            return
        try:
            self._poll(excluded, retired)
        except Exception as error:
            self.disabled = not temporary(error)
            prefix = 'PHASE1_SCREEN' if getattr(self, 'cost_enabled', False) else 'TERMINAL_SCREEN'
            self.executor.log(event=prefix + ('_DISABLED' if self.disabled else '_RETRY'), reason=str(error))

    def ensure_engine(self):
        # Resume can reach the final pass without a single parallel poll.
        # Restore the owners and their full input map before removing the fence.
        if self.engine is None:
            engine = self.factory()
            try:
                self.restore(engine)
            except Exception:
                engine.close()
                raise
        return self.engine

    def _poll(self, excluded, retired):
        if self.stopped() or self.executor.state.failure or self.executor._user_stop_requested():
            return
        engine = self.ensure_engine()
        if self.running:
            active = {a['id'] for a in engine.collect(only=self.running)}
            finished = self.running.keys() - active
            for rid in finished:
                cid = self.running.pop(rid)
                owner = self.jobs.pop(rid)
                if rid in self.cost_running:
                    self.peaks.pop(owner)
                    self.cost.changed(self.cost_running.pop(rid), held=rid not in engine.accepted)
                if rid not in engine.accepted:
                    self.held.add(rid)
                elif self.cost_enabled:
                    self.cost.record(rid, engine.accepted[rid][0])
                self.heads.ready[cid] = None
            if finished:
                self.publish()
        if self.cost_enabled:
            self.cost.update(self.cases)
            if self.cost_room(0):
                self.issue_cost(excluded, retired)
        self.heads.update()
        if not self.heads.ready or not self.room():
            return
        active_cases = set(self.running.values())
        # Consume only changed configurations. Ordinary work can arrive even
        # while the original packet is read, so recheck inside the queue lock.
        while self.heads.ready and self.room():
            cid, _ = self.heads.ready.popitem(last=False)
            if cid in active_cases or cid in excluded or cid in retired or cid not in self.cases:
                continue
            case = self.cases[cid]
            if cid in getattr(self.executor, 'execution_holds', {}).get(case['method'], {}):
                continue
            choice = self.heads.head(cid, engine.accepted)
            if not choice:
                continue
            action, job, upper = choice
            rid = action['id']
            if rid in self.held or len(case['rounds']) != len(action['N_X']):
                continue
            engine.backend.inputs[action['allocation']] = job
            engine.backend.upper[action['allocation']] = fraction(upper)
            engine.backend.admission = self.room
            try:
                cohort = case['method'] + '/' + str(len(case['rounds']) - 1)
                if owner := engine.issue(cohort, action):
                    self.running[rid] = cid
                    self.jobs[rid] = owner
                    self.publish()
                elif rid in engine.backend.holds:
                    self.held.add(rid)
                else:
                    self.heads.ready[cid] = None
                    break
            except Exception:
                self.heads.ready[cid] = None
                raise
            finally:
                engine.backend.admission = None


@contextmanager
def parallel_session(run, executor, settings, plan, provider, cases, stopped, *, rows=None):
    parallel = ParallelTerminal(None, cases, stopped, executor=executor, rows=rows,
                                factory=lambda: AutoScreen(run, executor, settings, plan, provider))
    startup_fence = getattr(executor, 'parallel_terminal', False)
    executor.parallel_terminal = True
    try:
        yield parallel
    finally:
        # A STOP or rollover can leave this scope before the idle phase.
        # Keep the startup fence until the executor has stopped polling.
        executor.parallel_terminal = startup_fence and executor.parallel_terminal
        executor.parallel_terminal_jobs = frozenset()
        executor.parallel_cost_bytes = {}
        if parallel.engine is not None:
            parallel.engine.close()
