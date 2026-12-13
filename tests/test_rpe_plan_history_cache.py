"""Small synthetic saved-evidence delta checks; no scientific adapter runs."""
from fractions import Fraction
from hashlib import sha256
from concurrent.futures import ThreadPoolExecutor
from copy import copy, deepcopy
import json
from pathlib import Path
import sys
import tempfile
import unittest
import pickle
import sqlite3
import threading
import zlib
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from trottertracks import rpe_method_optimizer as O
from trottertracks import rpe_plan_history_cache as history
from trottertracks.rpe_optimizer_concurrent import ConcurrentExecutor, DistributedExecutor
from trottertracks.rpe_plan_history_cache import HistoryCache, HistoryInventory, _unpack, _validator, _validation_digest_bytes


class SavedHistoryDeltas(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.prior = self.root / 'prior'
        self.problem = dict(accuracy=dict(epsilon_E_decimal='1'), target=dict(energy_ha=0), rpe=dict(M=0))
        self.rule = dict(kind='artificial', interpreter=sys.executable, view_commit='SYNTHETIC',
                         configuration_ids='*')
        self.expected = {'cfg': dict(total_configuration_id='total', binding_id='binding')}
        self.executor = O.Executor(self.root, self.root / 'current', {'FULL_PF': [self.rule]},
                                   self.expected, self.problem, prior_run_dirs=[self.prior], launch_disabled=True)
        self.executor = self.executor.for_method('FULL_PF')
        self.candidates = [dict(configuration_id='cfg', ready=True, prices=[Fraction(1), Fraction(1)])]
        self.cachefile = self.root / 'cache/history.sqlite3'
        self.cache = HistoryCache(self.cachefile)
        self.addCleanup(lambda: self.cache.close())

    def test_adopted_central_summary_continues_without_raw_outcome(self):
        import sqlite3
        from trottertracks.rpe_q3_store import JobStore, digest
        from trottertracks.rpe_accepted_history import accepted_summary
        job=self.evidence(1,outcome=False)
        q=json.loads((job/'REQUEST.json').read_text())
        store=JobStore(self.prior/'distributed/QUEUE.sqlite3')
        store.reserve('FULL_PF',job.name,q,10,True)
        assignment,=store.claim('fixture',1)
        store.complete_hashed('fixture',job.name,assignment['attempt_id'],digest(q),'a'*64)
        store.adopt(job.name)
        with sqlite3.connect(store.path) as db:
            db.execute('UPDATE jobs SET detail=? WHERE job_id=?',(json.dumps({'outcome_status':O.PASS}),job.name))
        record=dict(job=str(job),configuration_id='cfg',N_X=[1],N_Y=[1],status=O.PASS,
                    MSE_lower=O.enc(Fraction(1,17)),MSE_upper=O.enc(Fraction(1,13)))
        summary=self.prior/'ROUND_RESULT.json'
        summary.write_text(json.dumps({'methods':{'FULL_PF':{'resume_records':[record]}}}))
        value=accepted_summary(job,root=self.root)
        self.assertEqual(value['source'],'ACCEPTED_CENTRAL_SUMMARY')
        self.assertEqual(value['MSE_upper'],Fraction(1,13))
        known,_=self.executor.prior_records(self.candidates)
        self.assertEqual(known['cfg',(1,1)]['source'],'ACCEPTED_CENTRAL_SUMMARY')
        cached,_,_=self.cache.prior_records(self.executor,self.candidates)
        self.assertEqual(known,cached)
        self.assertEqual(self.executor.answer(dict(configuration_id='cfg',vector=(1,1)),allow_new=False)['calls'],0)
        # A different request, an unresolved owner, or a contradictory report
        # cannot use the fallback. No raw evidence is synthesized.
        self.assertIsNone(accepted_summary(job,request=dict(q,N_X=[2]),root=self.root))
        with sqlite3.connect(store.path) as db:
            db.execute("UPDATE jobs SET state='UNKNOWN' WHERE job_id=?",(job.name,))
        self.assertIsNone(accepted_summary(job,root=self.root))
        with sqlite3.connect(store.path) as db:
            db.execute("UPDATE jobs SET state='ACCEPTED',adopted_epoch=NULL WHERE job_id=?",(job.name,))
        self.assertIsNone(accepted_summary(job,root=self.root))
        self.assertFalse((job/'OUTCOME.json').exists())

    def test_new_adoption_event_is_enough_without_raw_or_full_report(self):
        from trottertracks.rpe_q3_store import JobStore,digest
        from trottertracks.rpe_accepted_history import accepted_summary
        job=self.evidence(1,outcome=False);q=json.loads((job/'REQUEST.json').read_text())
        store=JobStore(self.prior/'distributed/QUEUE.sqlite3');store.reserve('FULL_PF',job.name,q,5,True)
        assignment,=store.claim('fixture',1)
        store.complete_hashed('fixture',job.name,assignment['attempt_id'],digest(q),'a'*64)
        self.assertTrue(store.adopt(job.name,summary=dict(status=O.PASS,MSE_lower=O.enc(Fraction(1,9)),MSE_upper=O.enc(Fraction(1,7)))))
        self.assertFalse(store.adopt(job.name,summary=dict(status=O.FAIL,MSE_lower=2,MSE_upper=3)))
        r=accepted_summary(job,root=self.root)
        self.assertEqual(r['MSE_upper'],Fraction(1,7))
        self.assertEqual(self.executor.answer(dict(configuration_id='cfg',vector=(1,1)),allow_new=False)['status'],O.PASS)
        self.assertFalse((job/'OUTCOME.json').exists())
        self.assertFalse((self.prior/'ROUND_RESULT.json').exists())

    def test_registered_continuations_share_disposable_validated_cache(self):
        from trottertracks.rpe_plan_history_cache import optimizer_history_directory
        state=self.root/'state';state.mkdir()
        first=self.root/'first';second=self.root/'second'
        for run in (first,second):
            run.mkdir();(run/'CONTROLLER_CONFIG.json').write_text(json.dumps({'state_directory':str(state)}))
        (state/'RUNS.json').write_text(json.dumps({run.name:{'run_directory':str(run)} for run in (first,second)}))
        first_dir=optimizer_history_directory(first,self.executor)
        second_dir=optimizer_history_directory(second,self.executor)
        self.assertEqual(first_dir,second_dir)
        # Different checkout paths share the same disposable DB namespace.
        old_root=self.executor.root
        self.executor.root=self.root/'other-release'
        try:self.assertEqual(optimizer_history_directory(second,self.executor),first_dir)
        finally:self.executor.root=old_root
        self.assertTrue(first_dir.is_relative_to(state))
        self.evidence(1)
        with HistoryCache(first_dir/'FULL_PF.sqlite3') as original:
            known,refused,stats=original.prior_records(self.executor,self.candidates)
            self.assertEqual(stats['validated_jobs'],1)
        with HistoryCache(second_dir/'FULL_PF.sqlite3') as resumed:
            again,refused_again,stats=resumed.prior_records(self.executor,self.candidates)
            self.assertEqual(stats['cache_hits'],1)
            self.assertEqual((again,refused_again),(known,refused))
        unregistered=self.root/'other';unregistered.mkdir()
        self.assertEqual(optimizer_history_directory(unregistered,self.executor),unregistered/'cache/prior-q3')

    def test_parallel_cold_history_connections_share_the_same_index(self):
        self.evidence(1)
        self.evidence(2, O.FAIL)
        expected = self.executor.prior_records(self.candidates)
        self.executor.prior_history_inventory = HistoryInventory()
        self.addCleanup(self.executor.prior_history_inventory.close)
        path = self.root/'parallel'/'history.sqlite3'
        barrier = threading.Barrier(6)

        def load(_):
            barrier.wait(timeout=5)
            with HistoryCache(path) as cache:
                return cache.prior_records(self.executor.for_method('FULL_PF'),
                                           self.candidates, details=False)

        with ThreadPoolExecutor(max_workers=6) as pool:
            for known, refused, stats in pool.map(load, range(6)):
                self.assertEqual((known, refused), expected)
                self.assertFalse(stats['cache_busy_open'])
                self.assertEqual(stats['cache_busy_writes'], 0)
        with HistoryCache(path) as cache:
            known, refused, stats = cache.prior_records(self.executor, self.candidates, details=False)
            self.assertEqual((known, refused), expected)
            self.assertEqual(stats['cache_hits'], 2)

    def test_contended_cache_write_does_not_discard_validated_history(self):
        self.evidence(1)
        expected = self.executor.prior_records(self.candidates)
        self.executor.prior_history_inventory = HistoryInventory()
        self.addCleanup(self.executor.prior_history_inventory.close)
        self.cache.db.execute('PRAGMA busy_timeout=0')
        with sqlite3.connect(self.cachefile) as foreign:
            foreign.execute('BEGIN IMMEDIATE')
            known, refused, stats = self.cache.prior_records(self.executor, self.candidates, details=False)
            self.assertEqual((known, refused), expected)
            self.assertGreater(stats['cache_busy_writes'], 0)
            self.assertEqual(stats['validated_jobs'], 1)
        known, refused, stats = self.cache.prior_records(self.executor, self.candidates, details=False)
        self.assertEqual((known, refused), expected)
        self.assertEqual(stats['validated_jobs'], 1)
        _, _, stats = self.cache.prior_records(self.executor, self.candidates, details=False)
        self.assertEqual(stats['cache_hits'], 1)

    def test_busy_cache_initialization_uses_indexed_validation_not_legacy_scan(self):
        self.evidence(1)
        expected = self.executor.prior_records(self.candidates)
        self.executor.prior_history_inventory = HistoryInventory()
        self.addCleanup(self.executor.prior_history_inventory.close)
        from trottertracks import rpe_plan_history_cache as history
        path = self.root/'busy-init.sqlite3'
        # A competing first-time writer prevents the journal-mode transition.
        with sqlite3.connect(path) as foreign:
            foreign.execute('CREATE TABLE fixture (x INTEGER)')
            foreign.execute('BEGIN IMMEDIATE')
            connect = sqlite3.connect
            def quick_connect(*args, **kwargs):
                kwargs['timeout'] = 0
                return connect(*args, **kwargs)
            with patch.object(history.sqlite3, 'connect', side_effect=quick_connect):
                with HistoryCache(path) as cache:
                    known, refused, stats = cache.prior_records(self.executor, self.candidates, details=False)
                    self.assertEqual((known, refused), expected)
                    self.assertTrue(stats['cache_busy_open'])
                    self.assertEqual(stats['validated_jobs'], 1)
            self.assertEqual(foreign.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall(),
                             [('fixture',)])

    def test_independent_history_cache_is_molecule_and_physical_host_local(self):
        from trottertracks.rpe_plan_history_cache import optimizer_history_directory
        molecule=self.root/'molecules/H4'
        first=molecule/('a'*20)/'independent-search/parts/one'
        second=molecule/('b'*20)/'independent-search/parts/two'
        other=self.root/'molecules/H6'/('c'*20)/'independent-search/parts/one'
        for part in (first,second,other):
            part.mkdir(parents=True)
        with patch.dict('os.environ',{'RPE_PBS_INDEPENDENT_PREPARATION':'1'}):
            with patch('socket.gethostname',return_value='node01.example'):
                cache=optimizer_history_directory(first,self.executor)
                self.assertEqual(cache,optimizer_history_directory(second,self.executor))
                self.assertTrue(cache.is_relative_to(molecule/'cache/prior-q3-v1/node01'))
                self.assertNotEqual(cache,optimizer_history_directory(other,self.executor))
            with patch('socket.gethostname',return_value='node02.example'):
                self.assertNotEqual(cache,optimizer_history_directory(second,self.executor))

    def test_exact_history_reuse_across_release_roots_preserves_job_path(self):
        job = self.evidence(1)
        known, refused, stats = self.cache.prior_records(self.executor, self.candidates, details=False)
        self.assertEqual(stats['validated_jobs'], 1)
        self.assertEqual(next(iter(known.values()))['job'], str(job.relative_to(self.root)))
        self.executor.root = self.root/'other-release'
        again, refused_again, stats = self.cache.prior_records(self.executor, self.candidates, details=False)
        self.assertEqual(stats['cache_hits'], 1)
        self.assertEqual(stats['validated_jobs'], 0)
        self.assertEqual(refused_again, refused)
        self.assertEqual(again, self.executor.prior_records(self.candidates)[0])
        self.assertEqual(next(iter(again.values()))['job'], str(job))

    def test_pbs_history_stages_and_saves_exact_cache_through_inventory(self):
        part, shared, scratch, log = self.pbs_history_fixture()
        self.evidence(1)
        with HistoryCache(shared/'FULL_PF.sqlite3') as cache:
            known, _, _ = cache.prior_records(self.executor, self.candidates, details=False)
        self.executor.prior_history_inventory = HistoryInventory()
        self.addCleanup(self.executor.prior_history_inventory.close)
        local = history.optimizer_history_directory(part, self.executor)
        self.assertTrue(local.is_relative_to(scratch))
        competitor = copy(self.executor)
        competitor.prior_history_inventory = HistoryInventory()
        other = part.with_name('two')
        self.assertEqual(history.optimizer_history_directory(other, competitor), other/'cache/prior-q3')
        self.evidence(2)
        with HistoryCache(local/'FULL_PF.sqlite3') as cache:
            records, _, stats = cache.prior_records(self.executor, self.candidates, details=False)
            self.assertEqual((stats['cache_hits'], stats['validated_jobs']), (1, 1))
        self.assertEqual(records[next(iter(known))], next(iter(known.values())))
        with HistoryCache(local/'TRUNCATED_PF.sqlite3'):
            pass  # the shared cache did not contain this method at startup
        self.assertFalse((shared/'TRUNCATED_PF.sqlite3').exists())

        self.executor.prior_history_inventory.close()
        self.assertFalse(local.exists())
        self.assertTrue((shared/'TRUNCATED_PF.sqlite3').is_file())
        calls = [item.kwargs['event'] for item in log.call_args_list]
        self.assertIn('PRIOR_HISTORY_LOCAL_CACHE', calls)
        self.assertEqual(calls.count('PRIOR_HISTORY_LOCAL_CACHE_SAVED'), 2, calls)
        with HistoryCache(shared/'FULL_PF.sqlite3') as cache:
            restored, _, stats = cache.prior_records(self.executor, self.candidates, details=False)
            self.assertEqual(restored, records)
            self.assertEqual((stats['cache_hits'], stats['validated_jobs']), (2, 0))

    def test_pbs_history_cache_save_error_keeps_previous_snapshot_and_releases_lease(self):
        part, shared, scratch, log = self.pbs_history_fixture()
        destination = shared/'FULL_PF.sqlite3'
        with HistoryCache(destination):
            pass
        self.executor.prior_history_inventory = HistoryInventory()
        local = history.optimizer_history_directory(part, self.executor)
        self.assertTrue(local.is_relative_to(scratch))
        with HistoryCache(local/destination.name) as cache:
            cache.db.execute('CREATE TABLE local_update(value)')
        previous = destination.read_bytes()
        with patch.object(Path, 'replace', side_effect=OSError('writeback failed')):
            self.executor.prior_history_inventory.close()
        self.assertEqual(destination.read_bytes(), previous)
        self.assertFalse(local.exists())
        self.assertFalse(list(shared.glob('.history-cache-*')))
        self.assertIn('PRIOR_HISTORY_LOCAL_CACHE_SAVE_FAILED', [x.kwargs['event'] for x in log.call_args_list])

        self.executor.prior_history_inventory = HistoryInventory()
        self.addCleanup(self.executor.prior_history_inventory.close)
        again = history.optimizer_history_directory(part, self.executor)
        self.assertTrue(again.is_relative_to(scratch))
        with HistoryCache(again/destination.name) as cache:
            self.assertFalse(cache.db.execute("SELECT name FROM sqlite_master WHERE name='local_update'").fetchall())

    def test_pbs_history_backup_reads_wal_without_replacing_active_shared_database(self):
        part, shared, _, log = self.pbs_history_fixture()
        destination = shared/'FULL_PF.sqlite3'
        self.executor.prior_history_inventory = HistoryInventory()
        self.addCleanup(self.executor.prior_history_inventory.close)
        with HistoryCache(destination) as writer:
            with writer.db:
                writer.db.execute('CREATE TABLE example(value)')
                writer.db.execute('INSERT INTO example VALUES (12)')
            self.assertTrue(destination.with_suffix('.sqlite3-wal').exists())
            local = history.optimizer_history_directory(part, self.executor)/destination.name
            with HistoryCache(local) as cache:
                self.assertEqual(cache.db.execute('SELECT value FROM example').fetchall(), [(12,)])
                with cache.db:
                    cache.db.execute('INSERT INTO example VALUES (34)')
            self.executor.prior_history_inventory.close()
            self.assertEqual(writer.db.execute('SELECT value FROM example').fetchall(), [(12,)])
        self.assertIn('PRIOR_HISTORY_LOCAL_CACHE_SAVE_FAILED', [x.kwargs['event'] for x in log.call_args_list])

    def test_pbs_history_cache_rejects_an_untrusted_scratch_directory(self):
        part, shared, scratch, log = self.pbs_history_fixture()
        self.executor.prior_history_inventory = HistoryInventory()
        self.addCleanup(self.executor.prior_history_inventory.close)
        local = history.pbs_local_history_path(shared)
        local.parent.parent.symlink_to(scratch)
        self.assertEqual(history.optimizer_history_directory(part, self.executor), shared)
        self.assertIn('PRIOR_HISTORY_LOCAL_CACHE_UNAVAILABLE', [x.kwargs['event'] for x in log.call_args_list])

    def test_pbs_history_cache_backup_failure_falls_back_and_keeps_the_shared_cache(self):
        part, shared, _, log = self.pbs_history_fixture()
        path = shared/'FULL_PF.sqlite3'
        with HistoryCache(path):
            pass
        previous = path.read_bytes()
        self.executor.prior_history_inventory = HistoryInventory()
        self.addCleanup(self.executor.prior_history_inventory.close)
        with patch.object(history, '_backup_history_cache', side_effect=sqlite3.OperationalError('busy')):
            self.assertEqual(history.optimizer_history_directory(part, self.executor), shared)
        self.assertFalse(list(history.pbs_local_history_path(shared).glob('session-*')))
        self.assertEqual(path.read_bytes(), previous)
        self.assertIn('PRIOR_HISTORY_LOCAL_CACHE_UNAVAILABLE', [x.kwargs['event'] for x in log.call_args_list])

    def test_pbs_local_history_keeps_same_host_directory_index_seeds(self):
        part, shared, scratch, _ = self.pbs_history_fixture()
        self.executor.run_dir = part
        self.executor.distributed = {'local_result_manifest': True}
        sibling = shared.with_name('0'*64)
        sibling.mkdir(mode=0o700)
        seed = sibling/'FULL_PF.sqlite3'
        with HistoryCache(seed):
            pass
        self.executor.prior_history_inventory = HistoryInventory()
        self.addCleanup(self.executor.prior_history_inventory.close)
        local = history.optimizer_history_directory(part, self.executor)
        self.assertTrue(local.is_relative_to(scratch))
        with HistoryCache(local/seed.name) as cache:
            self.assertEqual(cache._pbs_index_seeds(self.executor), (seed,))

    def pbs_history_fixture(self):
        part = self.root/'molecules'/'H4'/('a'*20)/'independent-search/parts/one'
        part.mkdir(parents=True)
        scratch = self.root/'pbs.7.prism'
        scratch.mkdir(mode=0o700)
        self.enterContext(patch.dict('os.environ', {'RPE_PBS_INDEPENDENT_PREPARATION': '1', 'PBS_JOBID': ''}))
        self.enterContext(patch('socket.gethostname', return_value='node01.example'))
        self.enterContext(patch('trottertracks.rpe_pbs_ledger.PBS_SCRATCH_ROOT', self.root))
        self.enterContext(patch('trottertracks.rpe_worker_storage._local_storage_roots', return_value=True))
        log = self.enterContext(patch.object(self.executor, 'log'))
        shared = history.optimizer_history_directory(part, self.executor)
        self.enterContext(patch.dict('os.environ', {'PBS_JOBID': '7.prism'}))
        self.assertEqual(history.optimizer_history_directory(part, self.executor), part/'cache/prior-q3')
        return part, shared, scratch, log

    def evidence(self, n, status=O.PASS, outcome=True):
        proposal = dict(configuration_id='cfg', vector=(n, n), cost=Fraction(2*n), origin=dict(kind='SYNTHETIC'))
        job = self.prior / 'jobs' / self.executor.method / self.executor.job_dir(proposal).name
        job.mkdir(parents=True)
        request = self.executor.request(proposal, job, self.rule)
        (job / 'REQUEST.json').write_text(json.dumps(request))
        (job / 'LAUNCH.json').write_text(json.dumps(dict(pid=99999999, started=0)))
        if outcome:
            self.write_outcome(job, n, status)
        return job

    def write_outcome(self, job, n, status):
        bound = Fraction(10**6000-1, 10**6001+7) if status == O.PASS else Fraction(2)
        result = dict(status=status, MSE_lower=O.enc(bound), MSE_upper=O.enc(bound),
                      artificial=True, identity=dict(configuration_id='cfg', total_configuration_id='total',
                      binding_id='binding', allocation=[dict(m=0, N_X=n, N_Y=n)], contract_matches=True))
        (job / 'OUTCOME.json').write_text(json.dumps(result))
        (job / 'PROCESS_RETURN.json').write_text(json.dumps(dict(returncode=0, signal=None)))

    def test_outcome_reads_signed_exact_json_integers(self):
        job = self.root / 'large'
        job.mkdir()
        (job / 'OUTCOME.json').write_text('{"lower": -' + '9' * 20000 + ', "upper": ' + '9' * 20001 + '}')
        outcome, _ = O.job_outcome(job)
        self.assertEqual(outcome, dict(lower=1 - 10**20000, upper=10**20001 - 1))

    def test_validation_digest_ignores_scheduler_edits_but_not_validation_helpers(self):
        filename = 'rpe_method_optimizer.py'
        before = b'def helper():\n    return 1\ndef dispatch():\n    return 2\nclass Executor:\n    def ingest(self):\n        return helper()\n'
        digest = _validation_digest_bytes(filename, before)
        self.assertEqual(digest, _validation_digest_bytes(filename, before.replace(b'return 2', b'return 3')))
        self.assertNotEqual(digest, _validation_digest_bytes(filename, before.replace(b'return 1', b'return 3')))
        self.assertNotEqual(digest, _validation_digest_bytes(filename, before.replace(b'return helper()', b'return 0')))

        filename = 'rpe_optimizer_concurrent.py'
        before = (ROOT/'src'/'trottertracks'/filename).read_bytes()
        original = b"raise RuntimeError('Executor is closed')"
        self.assertIn(original, before)
        digest = _validation_digest_bytes(filename, before)
        self.assertEqual(digest, _validation_digest_bytes(filename,
                         before.replace(original, b"raise RuntimeError('Dispatch changed')")))
        self.assertNotEqual(digest, _validation_digest_bytes(filename,
                            before.replace(b'PRIOR_FIXED_INPUT_DIFFERS', b'PRIOR_FIXED_INPUT_DIFFERS_V2')))

    def test_validator_follows_transitive_top_level_names_and_prunes_unused_imports(self):
        filename = 'rpe_optimizer_concurrent.py'
        source = b'''\
import math
from functools import partial
from .rpe_pbs_ledger import ledger_path
SCALE = 2
BOUND: int = SCALE + 1
BOUND += 10
def validate():
    return math.ceil(BOUND)
class ConcurrentExecutor:
    def ingest(self):
        return validate()
'''
        digest = _validation_digest_bytes(filename, source)
        self.assertEqual(digest, _validation_digest_bytes(filename,
            b'import os\nfrom functools import wraps\nEXTRA: int = 5\nEXTRA += 2\nEXTRA_LIST = [1]\n' + source))
        self.assertEqual(digest, _validation_digest_bytes(filename,
            source.replace(b'ledger_path', b'LedgerUnavailable').replace(b'import partial', b'import cache')))
        for before, after in ((b'SCALE = 2', b'SCALE = 3'), (b'BOUND += 10', b'BOUND += 9'),
                              (b'math.ceil(BOUND)', b'math.floor(BOUND)')):
            self.assertNotEqual(digest, _validation_digest_bytes(filename, source.replace(before, after)))
        uses_import = source.replace(b'math.ceil(BOUND)', b'partial(math.ceil, BOUND)')
        self.assertNotEqual(_validation_digest_bytes(filename, uses_import), _validation_digest_bytes(
            filename, uses_import.replace(b'import partial', b'import cache as partial')))

    def test_validator_keeps_dynamic_names_and_module_side_effects(self):
        filename = 'rpe_method_optimizer.py'
        dynamic = b"UNRELATED = 1\nclass Executor:\n    def ingest(self):\n        return globals()[key()]\n"
        self.assertNotEqual(_validation_digest_bytes(filename, dynamic),
                            _validation_digest_bytes(filename, dynamic.replace(b'= 1', b'= 2')))
        effects = b"UNRELATED = register(1)\nclass Executor:\n    def ingest(self):\n        return 0\n"
        self.assertNotEqual(_validation_digest_bytes(filename, effects),
                            _validation_digest_bytes(filename, effects.replace(b'(1)', b'(2)')))

    def test_catalog_and_blob_validator_ignore_unrelated_reporting_but_keep_reader(self):
        from trottertracks.rpe_plan_history_cache import _same_validator
        import hashlib
        filename='saved_rpe_cost_catalog.py'
        old=b'def frac(v):\n    return v\nclass Reader:\n    def read(self, x):\n        return frac(x)\ndef display(x):\n    return str(x)\n'
        new=old.replace(b'return str(x)',b'return repr(x)')
        digest=_validation_digest_bytes(filename,old)
        self.assertEqual(digest,_validation_digest_bytes(filename,new))
        self.assertNotEqual(digest,_validation_digest_bytes(filename,old.replace(b'return frac(x)',b'return x')))
        original=self.root/'old/trottertracks'/filename;original.parent.mkdir(parents=True)
        current=self.root/'new/trottertracks'/filename;current.parent.mkdir(parents=True)
        original.write_bytes(old);current.write_bytes(new)
        legacy={str(original):hashlib.sha256(old).hexdigest()}
        self.assertTrue(_same_validator(legacy,{str(current):digest}))
        original.write_bytes(new)
        self.assertFalse(_same_validator(legacy,{str(current):digest}))
        filename='baseline_signal_pipeline.py'
        old=b'def decode(x):\n    return x\ndef blob(x):\n    return decode(x)\ndef report(x):\n    return x\n'
        digest=_validation_digest_bytes(filename,old)
        self.assertEqual(digest,_validation_digest_bytes(filename,old.replace(b'def report(x):\n    return x',b'def report(x):\n    return 0')))
        self.assertNotEqual(digest,_validation_digest_bytes(filename,old.replace(b'def decode(x):\n    return x',b'def decode(x):\n    return 0')))

    def test_cold_large_outcomes_decoded_in_processes_exactly(self):
        job = self.evidence(4)
        path = job/'OUTCOME.json'
        row = json.loads(path.read_text())
        row['padding'] = 'a' * 100_000
        path.write_text(json.dumps(row))
        expected = self.executor.prior_records(self.candidates)
        self.executor.prior_history_inventory = HistoryInventory()
        self.addCleanup(self.executor.prior_history_inventory.close)
        known, refused, stats = self.cache.prior_records(self.executor, self.candidates, details=False)
        self.assertEqual((known, refused), expected)
        self.assertEqual(stats['process_decodes'], 1)
        _, _, warm = self.cache.prior_records(self.executor, self.candidates, details=False)
        self.assertEqual(warm['process_decodes'], 0)
        self.assertEqual(warm['cache_hits'], 1)

    def test_indexed_warm_headers_are_read_once_per_window_and_mutation_invalidates(self):
        jobs = {i:self.evidence(i) for i in range(1,20)}
        self.executor.prior_history_inventory = HistoryInventory()
        self.addCleanup(self.executor.prior_history_inventory.close)
        self.cache.prior_records(self.executor,self.candidates,details=False)
        inventory = self.executor.prior_history_inventory
        inventory.decoded.clear()
        inventory.decoded_bytes = 0
        statements = []
        self.cache.db.set_trace_callback(statements.append)
        known, _, stats = self.cache.prior_records(self.executor,self.candidates,details=False)
        self.assertEqual(stats['cache_hits'],19)
        self.assertEqual(len(known),19)
        self.assertEqual(sum('SELECT job, signature, context, rowid' in sql for sql in statements),2)
        self.assertEqual(sum('SELECT rowid, job, signature, context, payload' in sql for sql in statements),2)
        self.assertFalse(any('SELECT payload FROM evidence WHERE rowid=' in sql for sql in statements))
        self.write_outcome(jobs[3],3,O.FAIL)
        known, _, stats = self.cache.prior_records(self.executor,self.candidates,details=False)
        self.assertEqual(stats['validated_jobs'],1)
        self.assertEqual(known['cfg',(3,3)]['status'],O.FAIL)

    def test_window_observation_never_adopts_changed_outcome(self):
        job = self.evidence(1)
        self.evidence(2)
        inventory = self.executor.prior_history_inventory = HistoryInventory()
        self.addCleanup(inventory.close)
        self.cache.prior_records(self.executor, self.candidates, details=False)
        original = inventory.observe_jobs

        def mutate_after_observation(jobs):
            observed = original(jobs)
            if job in jobs:
                self.write_outcome(job, 1, O.FAIL)
            return observed

        with patch.object(inventory, 'observe_jobs', side_effect=mutate_after_observation):
            known, refused, stats = self.cache.prior_records(self.executor, self.candidates, details=False)
        self.assertNotIn(('cfg', (1, 1)), known)
        self.assertIn(('cfg', (2, 2)), known)
        self.assertIn('HISTORY_CHANGED_DURING_VALIDATION', [r['reason'] for r in refused])
        known, refused, stats = self.cache.prior_records(self.executor, self.candidates, details=False)
        self.assertEqual(known['cfg',(1,1)]['status'], O.FAIL)

    def test_warm_window_checks_each_signature_twice_and_honors_stop_between_batches(self):
        from trottertracks import rpe_plan_history_cache as history

        for i in range(1, 20):
            self.evidence(i)
        inventory = self.executor.prior_history_inventory = HistoryInventory()
        self.addCleanup(inventory.close)
        self.cache.prior_records(self.executor, self.candidates, details=False)
        with patch.object(history, '_signature', wraps=history._signature) as observe:
            known, _, _ = self.cache.prior_records(self.executor, self.candidates, details=False)
        self.assertEqual(len(known), 19)
        self.assertEqual(observe.call_count, 2 * len(known))

        marker = self.root / 'STOP_REQUESTED.json'
        observe_jobs = inventory.observe_jobs

        def stop_after_verifying_first_batch(jobs):
            result = observe_jobs(jobs)
            if checked.call_count == 2:
                marker.touch()
            return result

        with patch.object(self.executor, '_user_stop_requested', create=True, side_effect=marker.exists):
            with patch.object(inventory, 'observe_jobs', side_effect=stop_after_verifying_first_batch) as checked:
                known, _, stats = self.cache.prior_records(self.executor, self.candidates, details=False)
        self.assertTrue(stats['interrupted'])
        self.assertEqual(len(known), 16)
        self.assertEqual(checked.call_count, 2)

    def test_one_lookup_reads_the_export_manifest_once_across_batches(self):
        from trottertracks import rpe_pbs_offline as offline

        jobs = [self.evidence(n) for n in range(1, 21)]
        for job in jobs:
            (job/'LAUNCH.json').unlink()
        records = {f'{job.parent.name}/{job.name}': {'attempt_id': 'old'} for job in jobs[:-1]}
        (self.prior/'RESULTS.json').write_text(json.dumps(records))
        inventory = self.executor.prior_history_inventory = HistoryInventory()
        self.addCleanup(inventory.close)
        self.executor.prior_export_record = offline.independent_q3_export_record
        self.executor.prior_export_records = offline.independent_q3_export_records
        with patch.object(offline, '_read_export_manifest', wraps=offline._read_export_manifest) as observe:
            known, refused, stats = self.cache.prior_records(self.executor, self.candidates, details=False)
        # Two batches share one snapshot; the job absent from it is read again.
        self.assertEqual(stats['lookup_timing']['export_owner_batches'], 2)
        self.assertEqual(observe.call_count, 2)
        self.assertEqual(len(known) + len(refused), 20)

    def test_warm_pbs_exports_share_one_owner_read_and_detect_changed_owner(self):
        from trottertracks import rpe_pbs_offline as offline

        self.prior = self.root/'independent-search'
        self.executor.prior_run_dirs = [self.prior]
        jobs = [self.evidence(n) for n in range(1, 17)]
        for job in jobs:
            (job/'LAUNCH.json').unlink()
        manifest = self.prior/'RESULTS.json'
        records = {f'{job.parent.name}/{job.name}': {'attempt_id': 'old'} for job in jobs}
        manifest.write_text(json.dumps(records))
        inventory = self.executor.prior_history_inventory = HistoryInventory()
        self.addCleanup(inventory.close)
        self.executor.prior_export_record = offline.independent_q3_export_record
        self.executor.prior_export_records = offline.independent_q3_export_records

        with patch.object(offline, '_read_export_manifest', wraps=offline._read_export_manifest) as observe:
            expected, refused, stats = self.cache.prior_records(self.executor, self.candidates, details=False)
            self.assertEqual(len(expected), 16)
            self.assertFalse(refused)
            self.assertEqual(stats['validated_jobs'], 16)
            self.assertEqual(stats['lookup_timing']['export_owner_grouped_jobs'], 16)
            self.assertEqual(observe.call_count, 1)
            observe.reset_mock()
            with patch.object(self.executor, 'prior_export_records', None):
                serial, refused, stats = self.cache.prior_records(self.executor, self.candidates, details=False)
            self.assertEqual(serial, expected)
            self.assertFalse(refused)
            self.assertEqual(stats['cache_hits'], 16)
            self.assertEqual(observe.call_count, 16)
            observe.reset_mock()
            known, refused, stats = self.cache.prior_records(self.executor, self.candidates, details=False)
            self.assertEqual(known, expected)
            self.assertFalse(refused)
            self.assertEqual(stats['cache_hits'], 16)
            self.assertEqual(stats['lookup_timing']['export_owner_grouped_jobs'], 16)
            self.assertEqual(observe.call_count, 1)

        records[f'{jobs[0].parent.name}/{jobs[0].name}']['attempt_id'] = 'new'
        manifest.write_text(json.dumps(records))
        known, refused, stats = self.cache.prior_records(self.executor, self.candidates, details=False)
        self.assertEqual(known, expected)
        self.assertFalse(refused)
        self.assertEqual((stats['cache_hits'], stats['validated_jobs']), (15, 1))

        # A changed outcome cannot reuse the batch's owner observation for
        # the old outcome, even when the cached route still matches.
        self.write_outcome(jobs[0], 1, O.FAIL)
        with patch.object(offline, '_read_export_manifest', wraps=offline._read_export_manifest) as observe:
            known, refused, stats = self.cache.prior_records(self.executor, self.candidates, details=False)
        self.assertFalse(refused)
        self.assertEqual(known['cfg', (1, 1)]['status'], O.FAIL)
        self.assertEqual((stats['cache_hits'], stats['validated_jobs']), (15, 1))
        self.assertEqual(observe.call_count, 1)

        # A replacement between the first observation and publication must
        # not expose a stale answer, or invalidate the other fifteen jobs.
        original = inventory.observe_jobs
        def replace_after_observation(batch):
            result = original(batch)
            if not changed:
                self.write_outcome(jobs[0], 1, O.PASS)
                changed.append(jobs[0])
            return result

        changed = []
        with patch.object(inventory, 'observe_jobs', side_effect=replace_after_observation):
            known, refused, _ = self.cache.prior_records(self.executor, self.candidates, details=False)
        self.assertEqual(len(known), 15)
        self.assertEqual(refused, [dict(job=str(jobs[0]), reason='HISTORY_CHANGED_DURING_VALIDATION')])
        known, refused, stats = self.cache.prior_records(self.executor, self.candidates, details=False)
        self.assertEqual(known, expected)
        self.assertEqual((stats['cache_hits'], stats['validated_jobs']), (15, 1))

    def test_export_signature_handles_extra_markers_and_failed_listing(self):
        self.prior = self.root/'independent-search'
        job = self.evidence(1)
        (job/'LAUNCH.json').unlink()
        old_stat = Path.stat
        calls = []
        def observe(path):
            calls.append(path.name)
            return old_stat(path)
        with patch.object(Path, 'stat', observe):
            fast = history._signature(job)
        self.assertCountEqual(calls, ['REQUEST.json', 'OUTCOME.json', 'PROCESS_RETURN.json'])
        with patch.object(history.os, 'scandir', side_effect=OSError('stale')):
            self.assertEqual(history._signature(job), fast)
        def fail_once(path):
            if not calls:
                calls.append(path)
                raise OSError('stale')
            return old_stat(path)
        calls.clear()
        with patch.object(Path, 'stat', fail_once):
            self.assertEqual(history._signature(job), fast)
        (job/'LAUNCH.json').touch()
        self.assertIsNotNone(dict(history._signature(job))['LAUNCH.json'])
        (job/'OUTCOME.json').unlink()
        self.assertIsNone(dict(history._signature(job))['OUTCOME.json'])

    def test_cold_pbs_owner_records_reach_both_receipt_checks(self):
        from trottertracks import rpe_pbs_offline as offline

        class ExportExecutor(ConcurrentExecutor):
            def prior_same_route(self, job, cid, *, request=None):
                receipt = json.loads((job/'PROCESS_RETURN.json').read_bytes())
                return self.same_route(job, cid, request=request) and self._prior_completed_receipt(job, receipt)

            def ingest_prior(self, job, proposal):
                assert self._prior_completed_receipt(job, O.load_json(job/'PROCESS_RETURN.json'))
                return O.Executor.ingest_prior(self, job, proposal)

        executor = ExportExecutor.__new__(ExportExecutor)
        vars(executor).update(vars(self.executor))
        executor.prior_history_inventory = HistoryInventory()
        self.addCleanup(executor.prior_history_inventory.close)
        jobs = [self.evidence(n) for n in range(1, 9)]
        records = {}
        for job in jobs:
            (job/'LAUNCH.json').unlink()
            hashes = {name: sha256((job/name).read_bytes()).hexdigest()
                      for name in ('REQUEST.json', 'OUTCOME.json', 'PROCESS_RETURN.json')}
            records[f'{job.parent.name}/{job.name}'] = dict(receipt_sha256=hashes,
                accepted_owner=dict(attempt_id='original', completion_sha256='a'*64))
        manifest = self.prior/'RESULTS.json'
        manifest.write_text(json.dumps(records))
        self.write_outcome(jobs[0], 1, O.FAIL)  # The owner still binds the previous result.

        with patch.object(offline, '_read_export_manifest', wraps=offline._read_export_manifest) as observe:
            known, refused, stats = self.cache.prior_records(executor, self.candidates, details=False)

        self.assertEqual(len(known), 7)
        self.assertNotIn(('cfg', (1, 1)), known)
        self.assertEqual(len(refused), 1)
        self.assertEqual(stats['lookup_timing']['export_owner_grouped_jobs'], 8)
        self.assertEqual(observe.call_count, 1)

    def test_history_rejects_incompatible_prdf_paths_before_checking_receipts(self):
        self.executor = self.executor.for_method('PR_DF')
        self.executor.routes = {'PR_DF': [self.rule]}
        self.rule.update(kind='prdf_d2_common_entry', view='/current/view', interpreter='/current/python',
                         contract_template={'commit': 'fixed', 'path': 'contract.json'},
                         configurations={'cfg': dict(self.expected['cfg'],
                             configuration={'commit': 'fixed', 'path': 'case.json'},
                             signal_packet={'commit': 'fixed', 'path': 'signal.json'})})
        jobs = [self.evidence(n) for n in range(1, 17)]
        for job in jobs:
            path = job/'REQUEST.json'
            request = json.loads(path.read_bytes())
            request['route'].update(view='/prior/view', interpreter='/prior/python')
            path.write_text(json.dumps(request))

        executor = ConcurrentExecutor.__new__(ConcurrentExecutor)
        vars(executor).update(vars(self.executor))
        executor.exploratory_cost = True
        executor.prior_history_inventory = inventory = HistoryInventory()
        self.addCleanup(inventory.close)
        executor.retired_pbs_history_roots = set()
        events = []
        executor.log = lambda **event: events.append(event)
        context = dict(executor.prior_route_fields(self.rule, 'cfg'), expected=executor.expected_for('cfg', self.rule))

        with patch.object(executor, '_prior_completed_receipt', wraps=executor._prior_completed_receipt) as receipt:
            with patch.object(executor, 'prior_history_route_excluded', None):
                expected, expected_refused, _ = self.cache.prior_records(executor, self.candidates, details=False)
            self.assertFalse(expected)
            self.assertEqual(len(expected_refused), 16)
            # The ordinary rebinding path also rejects a different fixed
            # route before accessing the per-job receipt hashes.
            receipt.assert_not_called()
            receipt.reset_mock()
            known, refused, stats = self.cache.prior_records(executor, self.candidates, details=False)
            self.assertEqual((known, refused), (expected, expected_refused))
            self.assertEqual(stats['lookup_timing']['route_early_rejections'], 16)
            receipt.assert_not_called()
            self.assertEqual(events[-1]['route_early_rejections'], 16)

        executor.retired_pbs_history_roots = {self.prior.resolve()}
        self.assertFalse(executor.prior_history_route_excluded(request, context, self.prior.resolve()))
        self.assertTrue(executor.same_route(jobs[-1], 'cfg', request=request))
        self.rule['view_commit'] = 'current-source'
        scalar_context = dict(executor.prior_route_fields(self.rule, 'cfg'), expected=context['expected'])
        direct = deepcopy(request)
        direct['route'].update(view=self.rule['view'], interpreter=self.rule['interpreter'], view_commit='old-source')
        self.assertTrue(executor.prior_history_route_excluded(direct, scalar_context, self.prior.resolve()))
        self.assertFalse(executor.prior_same_route(jobs[-1], 'cfg', request=direct))
        del self.rule['view_commit']

        # Some exported job receipts have no original LAUNCH marker. A
        # relocated route or changed binding still needs the exact match,
        # but rejected records need no exported-owner lookup.
        for job in jobs:
            (job/'LAUNCH.json').unlink()
            path = job/'REQUEST.json'
            request = json.loads(path.read_bytes())
            request['route']['configurations']['cfg']['signal_packet']['path'] = 'different.json'
            path.write_text(json.dumps(request))
        self.assertFalse(executor.prior_same_route(jobs[-1], 'cfg', request=request))
        self.assertTrue(executor.prior_history_route_excluded(request, context, self.prior.resolve()))
        with patch.object(executor, 'prior_export_record', return_value=None) as owner:
            known, refused, stats = self.cache.prior_records(executor, self.candidates, details=False)
            self.assertEqual((known, refused), (expected, expected_refused))
            self.assertEqual(stats['lookup_timing']['route_early_rejections'], 16)
            owner.assert_not_called()

    def test_persistent_warm_results_exact_and_current_prices(self):
        self.evidence(4)
        self.evidence(5, O.FAIL)
        baseline = self.executor.prior_records(self.candidates)
        first = self.cache.prior_records(self.executor, self.candidates)
        self.assertEqual(first[:2], baseline)
        self.assertEqual(first[2]['validated_jobs'], 2)
        self.cache.close()
        self.cache = HistoryCache(self.cachefile)
        with patch.object(self.executor, 'ingest', wraps=self.executor.ingest) as ingest:
            warm = self.cache.prior_records(self.executor, self.candidates)
        self.assertEqual(warm[:2], baseline)
        self.assertEqual(warm[2]['parsed_jobs'], 0)
        self.assertEqual(warm[2]['cache_hits'], 2)
        self.assertEqual(ingest.call_count, 0)
        self.candidates[0]['prices'] = [Fraction(2), Fraction(3)]
        repriced = self.cache.prior_records(self.executor, self.candidates)
        self.assertEqual(repriced[0][('cfg', (4, 4))]['cost'], 20)
        self.assertEqual(repriced[2]['validated_jobs'], 0)

    def test_stop_commits_verified_prefix_and_resume_checks_the_rest(self):
        self.evidence(4)
        self.evidence(5)
        with patch.object(self.executor, '_user_stop_requested', create=True, side_effect=[False, True]):
            known, _, part = self.cache.prior_records(self.executor, self.candidates, details=False)
        self.assertTrue(part['interrupted'])
        self.assertEqual(len(known), 1)
        self.assertEqual(part['validated_jobs'], 1)
        with patch.object(self.executor, '_user_stop_requested', create=True, return_value=False):
            known, _, resumed = self.cache.prior_records(self.executor, self.candidates, details=False)
        self.assertFalse(resumed['interrupted'])
        self.assertEqual(len(known), 2)
        self.assertEqual((resumed['cache_hits'], resumed['validated_jobs']), (1,1))

    def test_projected_route_cache_tracks_only_its_actual_source_binding(self):
        self.rule['horizon_projection'] = dict(source_configuration_id='source', source_M=1, M=0)
        self.rule['configurations'] = {'source': {'signal_packet': 'fixed'}, 'other': {'signal_packet': 'unrelated'}}
        self.evidence(4)
        first = self.cache.prior_records(self.executor, self.candidates)
        self.assertEqual(first[2]['validated_jobs'], 1)
        self.rule['configurations']['other']['signal_packet'] = 'replaced unrelated'
        self.assertEqual(self.cache.prior_records(self.executor, self.candidates)[2]['cache_hits'], 1)
        self.rule['configurations']['source']['signal_packet'] = 'replaced actual input'
        known, refused, stats = self.cache.prior_records(self.executor, self.candidates)
        self.assertFalse(known)
        self.assertEqual(refused[0]['reason'], 'DIFFERENT_JOB_KEY_OR_ROUTE')
        self.assertEqual(stats['context_changes'], {'entry': 1})

    def test_validator_relocation_preserves_hits_and_changed_bytes_revalidate(self):
        self.evidence(4)
        selected = 'src/trottertracks/rpe_method_optimizer.py'
        with patch('trottertracks.rpe_plan_history_cache._validator', return_value={'/first/'+selected: 'a'*64}):
            cold = self.cache.prior_records(self.executor, self.candidates)
        with patch('trottertracks.rpe_plan_history_cache._validator', return_value={'/second/'+selected: 'a'*64}):
            relocated = self.cache.prior_records(self.executor, self.candidates)
        self.assertEqual(relocated[:2], cold[:2])
        self.assertEqual((relocated[2]['cache_hits'], relocated[2]['validated_jobs']), (1, 0))
        with patch('trottertracks.rpe_plan_history_cache._validator', return_value={'/second/'+selected: 'b'*64}):
            changed = self.cache.prior_records(self.executor, self.candidates)
        self.assertEqual(changed[:2], cold[:2])
        self.assertEqual((changed[2]['cache_hits'], changed[2]['validated_jobs']), (0, 1))
        self.assertEqual(changed[2]['context_changes'], {'validator': 1})

    def test_pure_dispatch_source_changes_keep_the_validated_record(self):
        concurrent = ConcurrentExecutor.__new__(ConcurrentExecutor)
        distributed = DistributedExecutor.__new__(DistributedExecutor)
        transport = ROOT/'src'/'trottertracks'/'rpe_optimizer_concurrent.py'
        self.assertIn(str(transport), _validator(concurrent))
        self.assertEqual(_validator(distributed), _validator(concurrent))
        self.evidence(4)
        self.cache.prior_records(self.executor, self.candidates, details=False)

        relay = ROOT/'scripts'/'run_rpe_q3_relay.py'
        original_read = Path.read_bytes

        def read_changed(path):
            data = original_read(path)
            return data + b'\n# dispatch edit\n' if path == relay else data

        with patch.object(Path, 'read_bytes', read_changed):
            _, _, stats = self.cache.prior_records(self.executor, self.candidates, details=False)
        self.assertEqual((stats['cache_hits'], stats['validated_jobs']), (1, 0))

    def test_new_validation_hook_or_wrapper_restores_full_dispatch_hash(self):
        distributed = DistributedExecutor.__new__(DistributedExecutor)

        def changed(self, *args, **kwargs):
            raise AssertionError('Only the source should be inspected')

        hash_path = str(ROOT/'src'/'trottertracks'/'rpe_optimizer_concurrent.py')
        with patch.object(ConcurrentExecutor, 'same_route', changed):
            self.assertIn(hash_path, _validator(distributed))
        with patch.object(DistributedExecutor, 'ingest', changed):
            self.assertIn(hash_path, _validator(distributed))
        with patch.object(DistributedExecutor, 'scope_unknown', changed):
            self.assertIn(hash_path, _validator(distributed))

    def test_late_ready_subset_skips_unrelated_exact_payloads_until_request_changes(self):
        job = self.evidence(4)
        self.cache.prior_records(self.executor, self.candidates, details=False)
        late = [dict(self.candidates[0], configuration_id='late')]
        with patch('trottertracks.rpe_plan_history_cache._unpack',
                   side_effect=AssertionError('unrelated exact record was decoded')):
            known, refused, stats = self.cache.prior_records(self.executor, late, details=False)
        self.assertFalse(known)
        self.assertEqual(stats['unrelated_request_hits'], 1)
        self.assertEqual(refused[0]['reason'], 'CONFIGURATION_NOT_IN_THIS_ROUND')
        path = job/'REQUEST.json'
        request = json.loads(path.read_bytes())
        request['configuration_id'] = 'late'
        path.write_text(json.dumps(request))
        known, refused, stats = self.cache.prior_records(self.executor, late, details=False)
        self.assertFalse(known)
        self.assertEqual(stats['unrelated_request_hits'], 0)
        self.assertEqual(refused[0]['reason'], 'DIFFERENT_JOB_KEY_OR_ROUTE')

    def late_history_without_record(self):
        """One saved job of configuration 'late' on a different job key."""
        job = self.evidence(4)
        path = job/'REQUEST.json'
        request = json.loads(path.read_bytes())
        request['configuration_id'] = 'late'
        path.write_text(json.dumps(request))
        self.executor.prior_history_inventory = HistoryInventory()
        self.addCleanup(self.executor.prior_history_inventory.close)
        return job, [dict(self.candidates[0], configuration_id='late')]

    def test_unchanged_history_absence_is_reused_until_any_marker_changes(self):
        job, late = self.late_history_without_record()
        self.assertEqual(self.cache.unchanged_absences(self.executor, late), set())
        known, refused, _ = self.cache.prior_records(self.executor, late, details=False)
        self.assertFalse(known)
        self.assertEqual([r['reason'] for r in refused], ['DIFFERENT_JOB_KEY_OR_ROUTE'])
        self.assertEqual(self.cache.unchanged_absences(self.executor, late), {'late'})
        # The reusable record set is unchanged on reopen (a restarted selector).
        self.cache.close()
        self.cache = HistoryCache(self.cachefile)
        self.assertEqual(self.cache.unchanged_absences(self.executor, late), {'late'})
        self.write_outcome(job, 4, O.FAIL)
        self.assertEqual(self.cache.unchanged_absences(self.executor, late), set())

    def test_history_absence_needs_the_same_job_set_and_validation_context(self):
        job, late = self.late_history_without_record()
        self.cache.prior_records(self.executor, late, details=False)
        self.assertEqual(self.cache.unchanged_absences(self.executor, late), {'late'})
        self.executor.expected = dict(self.executor.expected, late=dict(total_configuration_id='other',
                                                                         binding_id='binding'))
        self.assertEqual(self.cache.unchanged_absences(self.executor, late), set())
        del self.executor.expected['late']
        self.assertEqual(self.cache.unchanged_absences(self.executor, late), {'late'})
        added = self.evidence(5)
        request = json.loads((added/'REQUEST.json').read_bytes())
        request['configuration_id'] = 'late'
        (added/'REQUEST.json').write_text(json.dumps(request))
        self.assertEqual(self.cache.unchanged_absences(self.executor, late), set())

    def test_history_absence_is_not_recorded_for_found_unfinished_or_transient_history(self):
        job, late = self.late_history_without_record()
        self.cache.prior_records(self.executor, late, details=False)
        self.assertEqual(self.cache.unchanged_absences(self.executor, late), {'late'})
        # Without any job the configuration is an absence; a reusable record
        # replaces it.
        self.cache.prior_records(self.executor, self.candidates, details=False)
        self.assertEqual(self.cache.unchanged_absences(self.executor, self.candidates), {'cfg'})
        self.evidence(5)
        known, _, _ = self.cache.prior_records(self.executor, self.candidates + late, details=False)
        self.assertIn(('cfg', (5, 5)), known)
        self.assertEqual(self.cache.unchanged_absences(self.executor, self.candidates + late), {'late'})
        unfinished = self.evidence(7, outcome=False)
        request = json.loads((unfinished/'REQUEST.json').read_bytes())
        request['configuration_id'] = 'late'
        (unfinished/'REQUEST.json').write_text(json.dumps(request))
        self.cache.prior_records(self.executor, late, details=False)
        self.assertEqual(self.cache.unchanged_absences(self.executor, late), set())
        # An unparseable request is not a stable refusal either.
        (unfinished/'REQUEST.json').unlink()
        self.write_outcome(unfinished, 7, O.PASS)
        self.cache.prior_records(self.executor, late, details=False)
        self.assertEqual(self.cache.unchanged_absences(self.executor, late), set())

    def test_deferred_standby_absence_requires_and_rechecks_the_own_queue_row(self):
        job, late = self.late_history_without_record()
        path = job/'REQUEST.json'
        request = json.loads(path.read_bytes())
        request['origin'] = dict(request.get('origin') or {}, defer_until_selected=True)
        path.write_text(json.dumps(request))
        # Without a controller queue the decisive row cannot be recorded.
        self.cache.prior_records(self.executor, late, details=False)
        self.assertEqual(self.cache.unchanged_absences(self.executor, late), set())
        rows = {job.name: dict(state='ACCEPTED', request_sha256='r', completion_sha256='c', adopted_epoch=None)}

        class Store:
            path = job.parents[2]/'distributed'/'QUEUE.sqlite3'

            def attempt_owners(self, ids):
                return {i: dict(rows[i]) for i in ids if i in rows}

        self.executor.store = Store()
        self.cache.prior_records(self.executor, late, details=False)
        self.assertEqual(self.cache.unchanged_absences(self.executor, late), {'late'})
        rows[job.name]['adopted_epoch'] = 3
        self.assertEqual(self.cache.unchanged_absences(self.executor, late), set())
        # An adoption racing with the import check still invalidates the
        # absence: the recorded row precedes the check.
        rows[job.name]['adopted_epoch'] = None
        def adopt_during_check(job, request):
            rows[job.name]['adopted_epoch'] = 4
            return False

        with patch('trottertracks.rpe_accepted_history.can_import_q3_history', side_effect=adopt_during_check):
            self.cache.prior_records(self.executor, late, details=False)
        self.assertEqual(self.cache.unchanged_absences(self.executor, late), set())
        # Another host's queue is never read for an absence.
        rows[job.name]['adopted_epoch'] = None
        Store.path = self.root/'elsewhere/distributed/QUEUE.sqlite3'
        self.cache.prior_records(self.executor, late, details=False)
        self.assertEqual(self.cache.unchanged_absences(self.executor, late), set())

    def test_executor_lookup_skips_unchanged_absences_and_logs_them(self):
        job, late = self.late_history_without_record()
        self.executor.optimizer_history_directory = self.root/'optimizer-history'
        events = []
        self.executor.log = lambda **event: events.append(event)
        self.assertEqual(self.executor.prior_records(late), ({}, [
            dict(job=str(job), reason='DIFFERENT_JOB_KEY_OR_ROUTE')]))
        self.assertFalse([e for e in events if e['event'] == 'PRIOR_READY_ABSENCE_REUSED'])
        events.clear()
        self.assertEqual(self.executor.prior_records(late), ({}, []))
        reused = [e for e in events if e['event'] == 'PRIOR_READY_ABSENCE_REUSED']
        self.assertEqual([e['configurations'] for e in reused], [1])
        cache = [e for e in events if e['event'] == 'PRIOR_HISTORY_CACHE']
        self.assertEqual(cache[0]['scanned'], 0)

    def test_only_new_changed_and_identity_invalidated_evidence_is_revalidated(self):
        job = self.evidence(4)
        self.cache.prior_records(self.executor, self.candidates)
        self.evidence(5, O.FAIL)
        added = self.cache.prior_records(self.executor, self.candidates)
        self.assertEqual((added[2]['cache_hits'], added[2]['parsed_jobs'], added[2]['validated_jobs']), (1, 1, 1))
        self.write_outcome(job, 4, O.FAIL)
        changed = self.cache.prior_records(self.executor, self.candidates)
        self.assertEqual(changed[0][('cfg', (4, 4))]['status'], O.FAIL)
        self.assertEqual(changed[2]['validated_jobs'], 1)
        data = json.loads((job / 'OUTCOME.json').read_text())
        data['identity']['binding_id'] = 'wrong'
        (job / 'OUTCOME.json').write_text(json.dumps(data))
        invalid = self.cache.prior_records(self.executor, self.candidates)
        self.assertNotIn(('cfg', (4, 4)), invalid[0])
        self.assertIn('IDENTITY_MISMATCH', invalid[1][0]['reason'])

    def test_index_uses_candidate_metadata_and_warm_exact_values(self):
        job = self.evidence(4)
        unrelated = self.evidence(5)
        request_path = unrelated/'REQUEST.json'
        request = json.loads(request_path.read_bytes())
        request_path.write_text(json.dumps(dict(request, configuration_id='other')))
        self.executor.prior_history_inventory = HistoryInventory()
        initial, _, stats = self.cache.prior_records(self.executor, self.candidates, details=False)
        self.assertEqual((stats['scanned_jobs'], stats['indexed_out_of_scope']), (1, 1))
        self.assertEqual(len(initial), 1)
        self.cache.close()
        self.cache = HistoryCache(self.cachefile)
        self.executor.prior_history_inventory = HistoryInventory()
        with patch('trottertracks.rpe_plan_history_cache.os.scandir',
                   side_effect=AssertionError('unchanged indexed directory was walked')):
            known, _, _ = self.cache.prior_records(self.executor, self.candidates, details=False)
            self.assertEqual(known, initial)
            with patch('trottertracks.rpe_plan_history_cache.zlib.decompress',
                       side_effect=AssertionError('verified value was decoded again')):
                self.candidates[0]['prices'] = [Fraction(2), Fraction(3)]
                known, _, stats = self.cache.prior_records(self.executor, self.candidates, details=False)
                self.assertEqual(known[('cfg', (4, 4))]['cost'], 20)
                self.assertEqual(stats['memory_hits'], 1)
        self.write_outcome(job, 4, O.FAIL)
        known, _, stats = self.cache.prior_records(self.executor, self.candidates, details=False)
        self.assertEqual(known[('cfg', (4, 4))]['status'], O.FAIL)
        self.assertEqual(stats['validated_jobs'], 1)

    def test_index_finds_new_job_and_existing_unresolved_job_keeps_ownership(self):
        executor = ConcurrentExecutor.__new__(ConcurrentExecutor)
        executor.__dict__.update(self.executor.__dict__)
        executor.prior_history_inventory = HistoryInventory()
        pending = self.evidence(4, outcome=False)
        path = pending/'REQUEST.json'
        request = path.read_bytes()
        path.unlink()
        self.assertFalse(self.cache.prior_records(executor, self.candidates, details=False)[0])
        proposal = dict(configuration_id='cfg', vector=(4, 4))
        self.assertEqual(executor.prior_job(proposal), pending)
        path.write_bytes(request)
        self.write_outcome(pending, 4, O.PASS)
        known, _, _ = self.cache.prior_records(executor, self.candidates, details=False)
        self.assertIn(('cfg', (4, 4)), known)
        new_job = self.evidence(5)
        self.assertEqual(executor.prior_job(dict(configuration_id='cfg', vector=(5, 5))), new_job)
        known, _, _ = self.cache.prior_records(executor, self.candidates, details=False)
        self.assertEqual(set(known), {('cfg', (4, 4)), ('cfg', (5, 5))})
        executor.prior_q3_holds = [dict(parent_directory=str(self.prior), method='FULL_PF', job_id=new_job.name)]
        known, refused, _ = self.cache.prior_records(executor, self.candidates, details=False)
        self.assertEqual(set(known), {('cfg', (4, 4))})
        self.assertEqual(refused[0]['reason'], 'PRIOR_Q3_PERSISTENCE_HOLD')

    def test_unknown_markers_refresh_and_late_valid_completion_is_ingested(self):
        job = self.evidence(4, outcome=False)
        old = self.cache.prior_records(self.executor, self.candidates)
        self.assertEqual(old[0], {})
        self.assertEqual(old[2]['current_unresolved'][0]['state'], 'LAUNCHED_STATE_UNKNOWN')
        (job / 'LAUNCH.json').write_text(json.dumps(dict(pid=99999998, started=1)))
        current = self.cache.prior_records(self.executor, self.candidates)
        self.assertEqual(current[2]['current_unresolved'][0]['pid'], 99999998)
        self.write_outcome(job, 4, O.PASS)
        finished = self.cache.prior_records(self.executor, self.candidates)
        self.assertEqual(len(finished[0]), 1)
        self.assertEqual(finished[2]['validated_jobs'], 1)
        self.assertEqual(finished[2]['current_unresolved'], [])
        # An optional integration hook shares the same local cache per method.
        self.executor.preparation_history_cache = self.cache
        known, refused = self.executor.prior_records(self.candidates)
        self.assertEqual(known, finished[0])
        self.assertEqual(refused, [])
        self.assertEqual(self.cache.stats_by_method['FULL_PF']['cache_hits'], 1)

    def test_route_change_invalidates_warm_record_and_unavailable_unknown_still_refreshes(self):
        job = self.evidence(4)
        self.cache.prior_records(self.executor, self.candidates)
        self.rule['view_commit'] = 'CHANGED_SYNTHETIC_ROUTE'
        changed = self.cache.prior_records(self.executor, self.candidates)
        self.assertEqual(changed[0], {})
        self.assertEqual(changed[1][0]['reason'], 'DIFFERENT_JOB_KEY_OR_ROUTE')
        (job / 'OUTCOME.json').write_text(json.dumps(dict(status='UNKNOWN', reason='SYNTHETIC_NO_FINAL_EVIDENCE')))
        self.candidates[0]['ready'] = False
        first = self.cache.prior_records(self.executor, self.candidates)
        self.assertEqual(first[2]['current_unresolved'][0]['state'], 'UNKNOWN_OUTCOME')
        (job / 'LAUNCH.json').write_text(json.dumps(dict(pid=99999996, started=2)))
        refreshed = self.cache.prior_records(self.executor, self.candidates)
        self.assertEqual(refreshed[2]['current_unresolved'][0]['pid'], 99999996)

    def test_old_local_fraction_payload_decodes_exactly_without_repeated_gcd(self):
        original = [Fraction(10**6000-1, 10**6001+7), Fraction(-7, 13), Fraction(0)]
        old_payload = zlib.compress(pickle.dumps(dict(bounds=original), protocol=5), 1)
        with patch('math.gcd', side_effect=AssertionError('cached Fraction was already normalized')):
            restored = _unpack(old_payload)
        self.assertEqual(restored['bounds'], original)
        self.assertTrue(all(type(x) is Fraction for x in restored['bounds']))
        self.assertTrue(all(x.denominator > 0 for x in restored['bounds']))

    def test_normal_factory_reuses_prior_results_and_honors_holds_for_all_methods(self):
        from run_rpe_method_optimizer import make_executor

        methods = ('FULL_PF', 'TRUNCATED_PF', 'PR_PAULI', 'PR_DF')
        spec = dict(max_new_q3_per_method=dict.fromkeys(methods, 0),
                    executor=dict(prior_run_dirs=[str(self.prior)]))
        executor, _ = make_executor(ROOT, self.root / 'current',
                                    dict.fromkeys(methods, [self.rule]), self.expected, self.problem, spec)
        for method in methods:
            with self.subTest(method=method):
                self.executor = executor.for_method(method)
                accepted = self.evidence(4)
                self.evidence(5, O.FAIL)
                self.evidence(6, outcome=False)
                with patch.object(self.executor, 'optimizer_history_directory', None):
                    baseline = self.executor.prior_records(self.candidates)
                self.assertEqual(len(baseline[0]), 2)
                self.assertEqual(self.executor.prior_records(self.candidates), baseline)
                with patch.object(self.executor, 'ingest', wraps=self.executor.ingest) as ingest:
                    self.assertEqual(executor.for_method(method).prior_records(self.candidates), baseline)
                    self.assertEqual(self.executor.prior_records(self.candidates), baseline)
                self.assertEqual(ingest.call_count, 0)
                self.executor.prior_q3_holds = [dict(parent_directory=str(self.prior), method=method, job_id=accepted.name)]
                known, refused = self.executor.prior_records(self.candidates)
                self.assertNotIn(('cfg', (4, 4)), known)
                self.assertEqual(refused, [dict(job=str(accepted), reason='PRIOR_Q3_PERSISTENCE_HOLD')])


if __name__ == '__main__':
    unittest.main()


def test_history_index_exempts_only_candidates_with_current_negative_evidence(tmp_path):
    prior = tmp_path/'old'/'independent-search'
    method = prior/'jobs'/'PR_DF'
    peers = tmp_path/'peer'/'independent-search'/'jobs'/'PR_DF'
    prior.mkdir(parents=True)
    inventory = HistoryInventory()
    candidates = ['known', 'new']

    assert inventory.configurations_without_prior_jobs([method], candidates) == set(candidates)
    assert inventory.configurations_without_prior_jobs([method, peers], candidates) == set()
    (method/'first').mkdir(parents=True)
    (method/'first'/'REQUEST.json').write_text('{"configuration_id":"known"}')
    assert inventory.configurations_without_prior_jobs([method], candidates) == set()
    with HistoryCache(tmp_path/'index.sqlite3') as cache:
        inventory.index(method, cache)
        assert inventory.configurations_without_prior_jobs([method], candidates) == {'new'}
        (method/'appeared').mkdir()
        assert list(inventory.prior_paths([method], 'appeared')) == [method/'appeared']
        from trottertracks.rpe_scaled_shots import SelectionIOProfile
        profile = SelectionIOProfile(1)
        profile.begin_round()
        assert list(inventory.prior_paths([method], 'first', profile=profile)) == [method/'first']
        assert list(inventory.prior_paths([method], 'appeared', profile=profile)) == [method/'appeared']
        profile.begin_round()
        sample = profile.snapshot()
        assert sample['prior_directories'] == 1
        assert sample['last']['prior_directory_visits'] == 2
        assert sample['last']['prior_directory_stats'] == 1
        assert sample['current']['prior_directory_stats'] == 0
        assert inventory.configurations_without_prior_jobs([method], candidates) == set()
        inventory.index(method, cache)
        assert inventory.configurations_without_prior_jobs([method], candidates) == set()
        (method/'appeared'/'REQUEST.json').write_text('{"configuration_id":"new"}')
        inventory.index(method, cache)
        assert inventory.configurations_without_prior_jobs([method], [*candidates, 'other']) == {'other'}


def test_pbs_history_index_seeds_successor_without_copying_outcome_cache(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from trottertracks import rpe_plan_history_cache as history

    old = tmp_path/'old'/'independent-search'
    new = tmp_path/'new'/'independent-search'/'parts'/'block'
    prior = old/'jobs'/'PR_DF'
    (prior/'one').mkdir(parents=True)
    (prior/'one'/'REQUEST.json').write_text('{"configuration_id": "original"}')
    old_cache = old/'parts'/'block'/'cache'/'prior-q3'/'PR_DF.sqlite3'
    with HistoryCache(old_cache) as cache:
        assert HistoryInventory().index(prior, cache).configurations == {'original': ['one']}
        cache.db.execute('INSERT INTO evidence VALUES (?, ?, ?, ?)', ('unused', '', '', b'not transferred'))
        observed = history._directory_version(prior)
        previous_device = observed[0] + 1
        cache.db.execute('UPDATE history_directory SET version=?', (history._json((previous_device, *observed[1:])),))
        cache.db.execute('UPDATE history_job SET device=?', (previous_device,))
        cache.db.commit()

    view = SimpleNamespace(run_dir=new, distributed=dict(local_result_manifest=True), prior_run_dirs=[old])
    monkeypatch.setattr(history, '_nfs_device', lambda dev: dev == observed[0])
    with HistoryCache(new/'cache'/'prior-q3'/'PR_DF.sqlite3') as cache:
        seeds = cache._pbs_index_seeds(view)
        assert seeds == (old_cache,)
        original_scan = history.os.scandir
        with monkeypatch.context() as checked:
            def scan(path):
                assert path != prior, 'a matching index requires no directory scan'
                return original_scan(path)
            checked.setattr(history.os, 'scandir', scan)
            inventory = HistoryInventory()
            assert inventory.index(prior, cache, seeds=seeds).configurations == {'original': ['one']}
            assert HistoryInventory().index(prior, cache).names.keys() == {'one'}
        assert cache.db.execute('SELECT count(*) FROM evidence').fetchone()[0] == 0

        cache.db.execute('UPDATE history_directory SET version=?', (history._json((previous_device, *observed[1:])),))
        cache.db.execute('UPDATE history_job SET device=?', (previous_device,))
        cache.db.commit()
        (prior/'two').mkdir()
        (prior/'two'/'REQUEST.json').write_text('{"configuration_id": "new"}')
        request_configuration = history._request_configuration
        def read_new(job):
            assert job.name == 'two'
            return request_configuration(job)
        monkeypatch.setattr(history, '_request_configuration', read_new)
        assert HistoryInventory().index(prior, cache, seeds=seeds).configurations == {
            'original': ['one'], 'new': ['two']}
        assert cache.db.execute('SELECT DISTINCT device FROM history_job').fetchall() == [(observed[0],)]


def test_pbs_validator_change_reuses_same_host_directory_index_only(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from trottertracks import rpe_plan_history_cache as history
    monkeypatch.setattr(history.socket, 'gethostname', lambda: 'node01')
    molecule = tmp_path/'molecules'/'H4'
    old = molecule/('a'*20)/'independent-search'
    new = molecule/('b'*20)/'independent-search'/'parts'/'block'
    new.mkdir(parents=True)
    directory = old/'jobs'/'PR_DF'
    (directory/'one').mkdir(parents=True)
    (directory/'one'/'REQUEST.json').write_text('{"configuration_id": "original"}')
    host_base = molecule/'cache'/'prior-q3-v1'/'node01'
    old_db = host_base/('1'*64)/'PR_DF.sqlite3'
    new_db = host_base/('2'*64)/'PR_DF.sqlite3'
    old_db.parent.mkdir(mode=0o700, parents=True)
    new_db.parent.mkdir(mode=0o700, parents=True)
    with HistoryCache(old_db) as cache:
        assert HistoryInventory().index(directory, cache).configurations == {'original': ['one']}
        cache.db.execute('INSERT INTO evidence VALUES (?, ?, ?, ?)', ('old', '', '', b'not transferred'))
        cache.db.commit()
    foreign_db = host_base.parent/'node02'/('3'*64)/'PR_DF.sqlite3'
    with HistoryCache(foreign_db):
        pass
    unsafe = host_base/('4'*64)
    unsafe.symlink_to(foreign_db.parent, target_is_directory=True)
    view = SimpleNamespace(run_dir=new, distributed=dict(local_result_manifest=True), prior_run_dirs=[old])
    with HistoryCache(new_db) as cache:
        seeds = cache._pbs_index_seeds(view)
        assert seeds[0] == old_db
        assert foreign_db not in seeds
        assert not any(seed.parent == unsafe for seed in seeds)
        original_scan = history.os.scandir
        with monkeypatch.context() as checked:
            def scan(path):
                assert path != directory, 'validator-only update must not rescan unchanged REQUEST directories'
                return original_scan(path)
            checked.setattr(history.os, 'scandir', scan)
            assert HistoryInventory().index(directory, cache, seeds=seeds).configurations == {'original': ['one']}
        assert cache.db.execute('SELECT count(*) FROM evidence').fetchone()[0] == 0
        (directory/'two').mkdir()
        (directory/'two'/'REQUEST.json').write_text('{"configuration_id": "new"}')
        updated = HistoryInventory().index(directory, cache, seeds=seeds)
        assert updated.configurations == {'original': ['one'], 'new': ['two']}


def test_history_decode_child_exits_when_parent_disappears(tmp_path):
    import os,subprocess,time
    from trottertracks.rpe_plan_history_cache import history_decode_bootstrap
    if not sys.platform.startswith('linux'):
        return
    pidfile=tmp_path/'child.pid'
    # Isolated process fixture: the watched child only sleeps, never runs a calculator.
    parent_code=('import os,subprocess,sys,time\n'
                 'from pathlib import Path\n'
                 'from trottertracks.rpe_plan_history_cache import history_decode_bootstrap\n'
                 'body=history_decode_bootstrap([],os.getpid())+"\\nimport time\\ntime.sleep(60)"\n'
                 'body="def invoke():\\n    exec("+repr(body)+")\\ninvoke()"\n'
                 'child=subprocess.Popen([sys.executable,"-c",body],stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)\n'
                 f'Path({str(pidfile)!r}).write_text(str(child.pid))\n'
                 'time.sleep(.8)\n')
    env=dict(os.environ,PYTHONPATH=str(ROOT/'src'))
    subprocess.run([sys.executable,'-c',parent_code],env=env,check=True,timeout=5)
    pid=int(pidfile.read_text());deadline=time.monotonic()+5
    while time.monotonic()<deadline:
        try:
            state=Path(f'/proc/{pid}/stat').read_text().split(') ',1)[1][0]
        except FileNotFoundError:return
        if state=='Z':return
        time.sleep(.1)
    # Only the isolated fixture child may be stopped on test failure.
    os.kill(pid,15)
    raise AssertionError('orphan decode child did not exit')


def test_observe_resolution_matches_realpath_per_job(tmp_path):
    from trottertracks import rpe_plan_history_cache as H
    real = tmp_path/'real'/'jobs'/'PR_DF'
    (real/'plain').mkdir(parents=True)
    (tmp_path/'elsewhere').mkdir()
    (real/'linked').symlink_to(tmp_path/'elsewhere')
    (tmp_path/'alias').symlink_to(tmp_path/'real')
    parent = tmp_path/'alias'/'jobs'/'PR_DF'
    parents = {}
    for name in ('plain', 'linked', 'missing'):
        job = parent/name
        assert H._resolve_in_parent(job, parents) == job.resolve()
    assert parents == {parent: real}


def test_absence_ledger_resolves_each_queue_once(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from trottertracks import rpe_plan_history_cache as H
    part = tmp_path/'part'
    (part/'distributed').mkdir(parents=True)
    queue = part/'distributed'/'QUEUE.sqlite3'
    queue.touch()
    jobs = [part/'jobs'/'PR_DF'/f'job{i}' for i in range(50)]
    calls = []
    real_resolve = Path.resolve
    monkeypatch.setattr(Path, 'resolve', lambda self, *a, **k: (calls.append(self), real_resolve(self, *a, **k))[1])
    owners = {job.name: dict(state='ACCEPTED', request_sha256='r', completion_sha256='c', adopted_epoch=1.0) for job in jobs}
    store = SimpleNamespace(path=str(queue), attempt_owners=lambda names: {n: owners[n] for n in names})
    ledger = H.HistoryCache._absence_ledger(SimpleNamespace(store=store), jobs)
    assert ledger == {job.name: ['ACCEPTED', 'r', 'c', 1.0] for job in jobs}
    assert len(calls) == 2
    other = tmp_path/'other'/'jobs'/'PR_DF'/'job'
    (tmp_path/'other'/'distributed').mkdir(parents=True)
    assert H.HistoryCache._absence_ledger(SimpleNamespace(store=store), [*jobs, other]) is None
