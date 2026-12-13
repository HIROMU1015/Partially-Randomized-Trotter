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
from trottertracks.rpe_phase1_screening import WORKER, plan_checks, worker_files
from trottertracks.rpe_phase2_candidate_reduction import PASS
from trottertracks.rpe_phase2_wave import DecisionWave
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

    def validate_original(self, action, req, prior):
        if action['kind'] == 'TERMINAL':
            if (prior.get('status') != 'INCONCLUSIVE' or not req.get('request_id')
                    or req['method'] != self.cases[action['configuration_id']]['method']
                    or fraction(prior['MSE_upper']) != self.upper[action['allocation']]
                    or not fraction(prior['MSE_lower']) <= Fraction(EPSILON)**2 < fraction(prior['MSE_upper'])):
                raise ValueError('Not an accepted inconclusive Q3 allocation')

    def reserve(self, request):
        if self.admission is None:
            return super().reserve(request)
        return self.executor.submit_preparation(request, budget=self.budget, approved=True,
            contract=request['original_contract'], _screen_ready=self.admission)

    def collect_one(self, rid, job, serialized):
        action = json.loads(serialized)
        if action['kind'] != 'TERMINAL':
            return super().collect_one(rid, job, serialized, report_unowned=True)
        try:
            return super().collect_one(rid, job, serialized, report_unowned=True)
        except Exception as error:
            if temporary(error):
                return False
            self.holds[rid] = type(error).__name__
            with self.wave.connection() as db:
                db.execute("UPDATE work SET status='TECHNICAL_HOLD' WHERE id=? AND status='SUBMITTED'", (rid,))
            return True

    def accept(self, rid, job, action, receipt):
        if action['kind'] == 'TERMINAL':
            if (receipt['terminal_version'] != TERMINAL or receipt['evaluator'] != VERSION
                    or not 0 <= fraction(receipt['lower']) <= self.upper[action['allocation']]):
                raise ValueError('Invalid terminal bound')
            # Adoption is idempotent. Keep SUBMITTED until it succeeds, so
            # busy or EIO between the two stores never loses the owner.
            self.executor.adopt_preparation(job)
            self.wave.accept(rid, receipt)
        else:
            super().accept(rid, job, action, receipt)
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
        self.accepted = self.backend.accepted = {}
        self.status = {}
        self.runs = 0
        self.cases = None
        self.skipped = Counter()
        self.deferred_refresh = False
        with self.wave.connection() as db:
            db.execute('CREATE INDEX IF NOT EXISTS screen_status ON work(status)')
            db.execute('CREATE INDEX IF NOT EXISTS screen_allocation ON work(allocation,status)')
            for rid, request, receipt in db.execute("SELECT id,request,result FROM work WHERE status='ACCEPTED'"):
                self.accepted[rid] = (json.loads(request), json.loads(receipt))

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
        self.backend.update_inputs(self.plan, chosen, allocations)
        for row in allocations:
            for a in row['allocations']:
                if a.get('job') and a['status'] == 'INCONCLUSIVE':
                    aid = allocation_id(dict(a, configuration_id=row['configuration_id']))
                    self.backend.upper[aid] = fraction(a['MSE_upper'])
        self.prices.register(self.provider, self.plan, [c for cid, c in chosen.items() if cid in rows],
                             rows, all_methods=True)
        self.cases, self.rows = chosen, allocations

    def collect(self, only=None):
        with self.wave.connection() as db:
            jobs = db.execute("SELECT id,job,request FROM work WHERE status='SUBMITTED'").fetchall()
        return [json.loads(request) for rid, job, request in jobs
                if (only is None or rid in only) and not self.backend.collect_one(rid, job, request)]

    def issue(self, cohort, action):
        rid = action['id']
        try:
            job = self.backend.submit(rid, action)
        except Exception as error:
            if action['kind'] != 'TERMINAL' or temporary(error):
                raise
            self.backend.holds[rid] = type(error).__name__
            job = None
        if not job and (action['kind'] != 'TERMINAL' or rid not in self.backend.holds):
            return None
        with self.wave.connection() as db:
            # Keep the original bound for an owner restored before selector replay.
            # Acceptance replaces this provisional value with the verified proof.
            prior = None
            if job and action['kind'] == 'TERMINAL':
                bound = self.backend.upper[action['allocation']]
                prior = json.dumps([hex(bound.numerator), hex(bound.denominator)])
            db.execute('INSERT INTO work(id,cohort,allocation,status,job,request,result) VALUES(?,?,?,?,?,?,?)',
                       (rid, cohort, action['allocation'], 'SUBMITTED' if job else 'TECHNICAL_HOLD',
                        job, json.dumps(action), prior))
        return job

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
            threshold=Fraction(EPSILON)**2)
        busy = {a['id'] for a in active}
        terminal_cases = {a['configuration_id'] for a in active if a['kind'] == 'TERMINAL'}
        used = {pid for a in active for pid in a.get('physical_rounds', ())}
        used.update(a['physical_id'] for a in active if a['kind'] == 'PRICE')
        with self.wave.connection() as db:
            held = {rid: json.loads(req) for rid, req in db.execute(
                "SELECT id,request FROM work WHERE status='TECHNICAL_HOLD'")}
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
                           cohorts=counts)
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


class ParallelTerminal:
    def __init__(self, engine, cases, stopped, *, executor=None, factory=None):
        self.engine = None
        self.executor = engine.executor if engine else executor
        self.factory = factory
        self.disabled = False
        self.stopped = stopped
        self.heads = TerminalHeads()
        self.cases = {case['id']: case for case in cases}
        if engine:
            self.restore(engine)

    def restore(self, engine):
        engine.backend.update_inputs(engine.plan, self.cases, [])
        self.running = {}
        self.jobs = {}
        self.deferred = 0
        self.held = set()
        with engine.wave.connection() as db:
            for rid, status, payload, prior, job in db.execute(
                    "SELECT id,status,request,result,job FROM work WHERE status IN ('SUBMITTED','TECHNICAL_HOLD')"):
                if status == 'TECHNICAL_HOLD':
                    self.held.add(rid)
                else:
                    action = json.loads(payload)
                    if action['kind'] != 'TERMINAL':
                        self.deferred += 1
                        continue
                    self.running[rid] = action['configuration_id']
                    self.jobs[rid] = job
                    if prior:
                        num, den = json.loads(prior)
                        engine.backend.upper[action['allocation']] = Fraction(int(num, 16), int(den, 16))
        self.executor.parallel_terminal_jobs = frozenset(self.jobs.values())
        self.engine = engine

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
            self.executor.log(event='TERMINAL_SCREEN_RETRY' if not self.disabled else 'TERMINAL_SCREEN_DISABLED',
                              reason=str(error))

    def _poll(self, excluded, retired):
        engine = self.engine
        if self.stopped() or self.executor.state.failure or self.executor._user_stop_requested():
            return
        if engine is None:
            engine = self.factory()
            try:
                self.restore(engine)
            except Exception:
                engine.close()
                raise
        if self.running:
            active = {a['id'] for a in engine.collect(only=self.running)}
            finished = self.running.keys() - active
            for rid in finished:
                cid = self.running.pop(rid)
                del self.jobs[rid]
                if rid not in engine.accepted:
                    self.held.add(rid)
                self.heads.ready[cid] = None
            if finished:
                self.executor.parallel_terminal_jobs = frozenset(self.jobs.values())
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
                    self.executor.parallel_terminal_jobs = frozenset(self.jobs.values())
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
def parallel_session(run, executor, settings, plan, provider, cases, stopped):
    parallel = ParallelTerminal(None, cases, stopped, executor=executor,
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
        if parallel.engine is not None:
            parallel.engine.close()
