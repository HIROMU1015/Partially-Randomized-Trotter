"""Phase-one postprocessing on the existing independent node and job queue."""
from collections import Counter
from fractions import Fraction
import json
import os
from pathlib import Path

from rpe_hchain_phase2_backend import Backend
from rpe_hchain_q3 import EPSILON
from trottertracks.rpe_hchain_determination import digest
from trottertracks.rpe_hchain_price_wave import RevisionWave
from trottertracks.rpe_hchain_preparation_validation import price_counts
from trottertracks.rpe_local0_search import write
from trottertracks.rpe_phase1_screening import WORKER, plan_checks, worker_files
from trottertracks.rpe_phase2_candidate_reduction import PASS
from trottertracks.rpe_phase2_wave import DecisionWave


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
        self.backend.screen_files = {kind: worker_files(Path(__file__).resolve().parents[1], (kind,))
                                     for kind in self.option['actions']}
        self.backend.budget = self.option['budget']
        self.accepted = {}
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
        self.prices.register(self.provider, self.plan, [c for cid, c in chosen.items() if cid in rows],
                             rows, all_methods=True)
        self.cases, self.rows = chosen, allocations

    def collect(self):
        with self.wave.connection() as db:
            jobs = [rid for rid, in db.execute("SELECT id FROM work WHERE status='SUBMITTED'")]
        if jobs and self.backend.collect():
            with self.wave.connection() as db:
                for rid in jobs:
                    status, request, result = db.execute(
                        'SELECT status,request,result FROM work WHERE id=?', (rid,)).fetchone()
                    if status == 'ACCEPTED':
                        self.accepted[rid] = (json.loads(request), json.loads(result))
        with self.wave.connection() as db:
            active = db.execute("SELECT request FROM work WHERE status='SUBMITTED'").fetchall()
        return [json.loads(row[0]) for row in active]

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
            if action['kind'] == 'TERMINAL' and running_prices.intersection(
                    result['details'][action['allocation']]['cost']['missing']):
                continue
            # Submit outside the SQLite transaction. The backend uses an
            # idempotent fixed request and retains the original attempt owner.
            job = self.backend.submit(rid, action)
            if not job:
                continue
            with self.wave.connection() as db:
                db.execute("INSERT INTO work(id,cohort,allocation,status,job,request) VALUES(?,?,?,'SUBMITTED',?,?)",
                           (rid, cohort, action['allocation'], job, json.dumps(action)))
            submitted += 1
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
