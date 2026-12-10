"""Exception/drain, explicit local UNKNOWN and resume; artificial work only."""
from contextlib import redirect_stdout
from fractions import Fraction
import io,json,os,pathlib,shutil,sys,tempfile,threading,time,unittest
from types import SimpleNamespace
from unittest.mock import patch
import pytest
ROOT=pathlib.Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts'),str(ROOT/'tests')]
from trottertracks import rpe_method_optimizer as O,rpe_optimizer_concurrent as Q,pr_candidate_completion as C
import test_rpe_optimizer_concurrent as F
import test_pr_width_overlap as V
import check_pr_width_search as W
import run_rpe_schedule_search as E


def test_archived_preparation_returns_only_to_its_fixed_scope(monkeypatch):
    driver=E.WidthDriver.__new__(E.WidthDriver)
    width='1/2'
    family=E.W.width_family_key('PR_DF',0,'2nd',width,2)
    driver.state=dict(points=[],families={family:dict(status='READY_METADATA',requested_delta_pf=width)})
    driver.methods=['PR_DF']
    driver.wide=dict(adaptive_absolute_kappa=True,max_kappa='32')
    saved=[]
    monkeypatch.setattr(driver,'save',lambda:saved.append(True))
    monkeypatch.setattr(driver,'log',lambda **row:None)
    monkeypatch.setattr(driver,'check_completed_configuration',lambda point,record:None)

    def record(kappa, delta=width):
        return dict(key=kappa,request=dict(method='PR_DF',design=dict(
            L_D=0,formula='2nd',K=2,delta_pf=delta,kappa=kappa)))

    records=[record('16'),record('64'),record('4','1')]
    driver.restore_archived_preparation_points(records)
    driver.restore_archived_preparation_points(records)
    assert [(p['kappa'],p['status']) for p in driver.state['points']]==[('16','COMPLETION')]
    assert saved==[True]


class FailureContinuity(unittest.TestCase):
    def scope_fixture(self,root):
        problem,context,routes=F.fixture(methods=['PR_DF'],configurations=1,lookahead=0,steps=2)
        ex=O.Executor(ROOT,root,routes,{},problem,max_concurrent=1)
        ex.state=SimpleNamespace(failure=None)
        self.addCleanup(ex.finish);view=ex.for_method('PR_DF');cid=context['candidates'][0]['configuration_id']
        proposal=dict(configuration_id=cid,vector=tuple([1]*26),cost=Fraction(26),origin={})
        job=view.job_dir(proposal);job.mkdir(parents=True)
        (job/'REQUEST.json').write_text(json.dumps(O.jsonable(view.request(proposal,job,view.route(cid)))))
        return view,job,proposal

    def test_phase_records_original_exception_immediately(self):
        with tempfile.TemporaryDirectory()as tmp:
            run=pathlib.Path(tmp)
            try:
                with E.K.CLI.round_phase(run,'ARTIFICIAL'):
                    raise ValueError('original diagnostic')
            except ValueError:
                rows=[json.loads(s)for s in(run/'RUNTIME_ERRORS.jsonl').read_text().splitlines()]
                self.assertEqual(rows[0]['error_type'],'ValueError')
                self.assertIn('original diagnostic',rows[0]['traceback'])
                self.assertEqual(rows[0]['phase'],'ARTIFICIAL')
            else:self.fail('Original exception swallowed')

    def test_phase_notifies_before_error_write_and_keeps_primary_on_log_failure(self):
        from contextlib import redirect_stderr
        notified=threading.Event()
        with tempfile.TemporaryDirectory()as tmp:
            run=pathlib.Path(tmp);original=O.record_runtime_error
            def record(*a,**k):
                self.assertTrue(notified.is_set());return original(*a,**k)
            with patch.object(O,'record_runtime_error',side_effect=record):
                with self.assertRaisesRegex(ValueError,'primary error'):
                    with E.K.CLI.round_phase(run,'ARTIFICIAL',on_error=lambda error:notified.set()):
                        raise ValueError('primary error')
            phase=E.K.CLI.round_phase(run,'ARTIFICIAL_LOG_FAILURE');phase.__enter__()
            with redirect_stderr(io.StringIO()),patch.object(pathlib.Path,'open',side_effect=OSError('ARTIFICIAL log disk failure')):
                try:raise ValueError('preserve primary')
                except ValueError as error:
                    self.assertFalse(phase.__exit__(type(error),error,error.__traceback__))

    def test_method_exception_is_saved_before_other_method_drains(self):
        started=threading.Event();release=threading.Event();notified=threading.Event();caught=[]
        problem,context,routes=F.fixture(methods=['PR_PAULI','PR_DF'])
        with tempfile.TemporaryDirectory()as tmp:
            run=pathlib.Path(tmp);ex=Q.ConcurrentExecutor(ROOT,run,routes,{},problem,max_concurrent=2)
            ex.state.failure_callback=lambda error:notified.set()
            def optimize(*a,**k):
                if k['methods']==['PR_PAULI']:
                    started.set();release.wait(5);raise ValueError('secondary failure during drain')
                self.assertTrue(started.wait(2));raise RuntimeError('method failure before drain')
            def work():
                try:
                    with patch.object(O,'optimize',side_effect=optimize):Q.optimize(ROOT,problem,context=context,executor=ex)
                except BaseException as error:caught.append(error)
            thread=threading.Thread(target=work);thread.start()
            try:
                self.assertTrue(notified.wait(3));self.assertTrue(thread.is_alive())
                deadline=time.monotonic()+3
                error_log=run/'RUNTIME_ERRORS.jsonl'
                while True:
                    try:
                        with error_log.open() as stream:
                            first=stream.readline()
                    except FileNotFoundError:
                        first=''
                    if first.endswith('\n'):
                        break
                    if time.monotonic()>deadline:self.fail('Exception not saved before drain')
                    time.sleep(.005)
                record=json.loads(first)
                self.assertEqual(record['phase'],'METHOD_OPTIMIZE')
                self.assertIn('before drain',record['message'])
            finally:release.set();thread.join(5)
            self.assertFalse(thread.is_alive());self.assertIsInstance(caught[0],RuntimeError)
            self.assertIn('method failure before drain',str(caught[0]))

    def test_scope_rejection_requires_zero_calls_and_unchanged_request(self):
        with tempfile.TemporaryDirectory()as tmp:
            view,job,p=self.scope_fixture(pathlib.Path(tmp))
            answer=dict(status='UNKNOWN',reason='COUNT_ONLY_SCOPE_EXCEEDED',calls=0,scientific_evaluation_calls=0)
            self.assertEqual(view.scope_unknown(job,p,answer)['failure_scope'],'CONFIGURATION')
            self.assertEqual(view.scope_unknown(job,p,dict(answer,scientific_evaluation_calls=1))['failure_scope'],'GLOBAL')
            request=json.loads((job/'REQUEST.json').read_text());request['expected']['binding_id']='BAD'
            (job/'REQUEST.json').write_text(json.dumps(request))
            self.assertEqual(view.scope_unknown(job,p,answer)['failure_scope'],'GLOBAL')

    def test_only_explicit_interrupt_is_local_not_sigkill_or_numerical(self):
        with tempfile.TemporaryDirectory()as tmp:
            view,job,p=self.scope_fixture(pathlib.Path(tmp))
            answer=dict(status='UNKNOWN',reason='ADAPTER_EXIT_WITHOUT_OUTCOME',calls=1)
            for signal,scope in [(15,'CONFIGURATION'),(2,'CONFIGURATION'),(9,'GLOBAL'),(11,'GLOBAL')]:
                (job/'PROCESS_RETURN.json').write_text(json.dumps(dict(returncode=None,signal=signal)))
                self.assertEqual(view.scope_unknown(job,p,answer)['failure_scope'],scope)
            for reason in ['IDENTITY_MISMATCH:contract','NUMERICAL_GATE_FAILED','MemoryError']:
                self.assertEqual(view.scope_unknown(job,p,dict(answer,reason=reason,failure_scope='CONFIGURATION'))['failure_scope'],'GLOBAL')
            view.state.failure='RESULT_DISK_UNAVAILABLE'
            self.assertEqual(view.scope_unknown(job,p,answer)['failure_scope'],'GLOBAL')

    def test_local_unknown_continues_and_resume_never_restarts_held_candidate(self):
        problem,context,routes=F.fixture(methods=['PR_PAULI','PR_DF'],configurations=2,lookahead=0,steps=3)
        problem['search'].update(rule='METHOD_MINIMUM_PRIORITY_V2',kappa_neighbourhood={'outer':'ARTIFICIAL'})
        blocked=context['candidates'][0]['configuration_id'];original=Q.ConcurrentExecutor.answer;hits=[]
        def answer(view,p,allow_new=True):
            if p['configuration_id']==blocked:
                hits.append(True)
                return dict(status='UNKNOWN',failure_scope='CONFIGURATION',reason='COUNT_ONLY_SCOPE_EXCEEDED',calls=0,
                    scientific_evaluation_calls=0,job=None,source='ARTIFICIAL',MSE_lower=None,MSE_upper=None)
            return original(view,p,allow_new)
        with tempfile.TemporaryDirectory()as tmp:
            run=pathlib.Path(tmp)
            def execute(ctx):
                ex=Q.ConcurrentExecutor(ROOT,run,routes,{},problem,max_concurrent=3,budgets={m:2 for m in routes})
                with patch.object(Q.ConcurrentExecutor,'answer',answer):return Q.optimize(ROOT,problem,context=ctx,executor=ex,max_new={m:2 for m in routes})
            result=execute(context)
            self.assertEqual(len(hits),1);self.assertEqual(result['PR_PAULI']['execution_holds'][0]['status'],'UNKNOWN')
            self.assertTrue(all(r['stop_reason']!='UNKNOWN_RESULT'for r in result.values()))
            self.assertTrue(list(run.glob('jobs/PR_DF/*/OUTCOME.json')))
            (run/'ROUND_RESULT.json').write_text(json.dumps(O.jsonable(dict(methods=result))))
            before={str(p):p.read_bytes()for p in run.glob('jobs/*/*/LAUNCH.json')}
            _,ctx,_=F.fixture(methods=list(routes),configurations=2,lookahead=0,steps=3)
            execute(ctx)
            self.assertEqual(len(hits),1);self.assertEqual(before,{str(p):p.read_bytes()for p in run.glob('jobs/*/*/LAUNCH.json')})

    def test_local_unknown_consumes_attempt_budget(self):
        for priority in (False,True):
            problem,context,_=F.fixture(methods=['PR_PAULI'],configurations=2,lookahead=0,steps=3)
            # Both configurations retain a cheaper proposal after the first hold.
            prices=list(context['candidates'][0]['prices'])
            for candidate in context['candidates']:candidate['prices']=list(prices)
            calls=[]
            class Backend:
                def answer(self,proposal):
                    calls.append(proposal)
                    return dict(status='UNKNOWN',failure_scope='CONFIGURATION',reason='COUNT_ONLY_SCOPE_EXCEEDED',
                        scientific_evaluation_calls=0,calls=1,job=None,source='ARTIFICIAL',MSE_lower=None,MSE_upper=None)
            if priority:
                problem['search'].update(rule='METHOD_MINIMUM_PRIORITY_V2',kappa_neighbourhood={'outer':'ARTIFICIAL'})
                result=O.optimize(ROOT,problem,context=context,backend=Backend(),max_new=1)['PR_PAULI']
            else:
                known=O.initial_knowledge(context['saved'],context['candidates'])
                result=O.run_method('PR_PAULI',context['candidates'],known,Backend(),problem['search'],context['tau'],context['generate'],1)
            self.assertEqual(len(calls),1);self.assertEqual(result['new_calls'],1)
            self.assertEqual(result['stop_reason'],'Q3_BUDGET_EXHAUSTED')

    def test_scope_finishes_independent_slices_with_unresolved_q3_visible(self):
        with tempfile.TemporaryDirectory() as tmp:
            driver = E.WidthDriver.__new__(E.WidthDriver)
            driver.run = pathlib.Path(tmp)
            driver.a = SimpleNamespace(max_cycles=3, plan_only=False)
            driver.state = dict(cycle=0, points=[], families={})
            driver.spec = dict(science_approved=True)
            driver.rule_stop = True
            driver.widths = {}
            driver.bootstrap_families = driver.complete_points = driver.save = lambda: None
            driver.log = lambda **kwargs: None
            driver.plan = lambda: ([], {})
            attempt = dict(method='PR_PAULI', job_id='job', attempt_id='attempt', host_id='wsl')
            calls = []

            def batch():
                calls.append(True)
                return {'PR_PAULI': dict(stop_reason='NO_CANDIDATE_LEFT_IN_RANGE', new_calls=0,
                                         executor_metrics=dict(unresolved_q3_attempts=[attempt])),
                        'TRUNCATED_PF': dict(stop_reason='WORK_SLICE_YIELDED' if len(calls) == 1
                                             else 'NO_CANDIDATE_LEFT_IN_RANGE', new_calls=1)}

            driver.batch = batch
            driver.loop()
            self.assertEqual(len(calls), 2)
            self.assertEqual(driver.state['stop']['reason'], 'SCOPE_HELD_Q3')
            self.assertEqual(driver.state['stop']['unresolved_q3_attempts'], [attempt])

    def test_stage_boundary_yield_reuses_success_and_never_retries_failure(self):
        with tempfile.TemporaryDirectory()as tmp:
            root=pathlib.Path(tmp);comp=C.Completion.__new__(C.Completion);comp.source='ARTIFICIAL';comp.settings={};events=[]
            flag=[False];comp.stop_requested=lambda:flag[0];comp.log=lambda **row:events.append(row)
            cmd=[sys.executable,'-c','print("artificial stage")']
            with patch.object(C,'ROOT',root):
                started=root/'ARTIFICIAL_CHILD_STARTED';release=root/'ARTIFICIAL_CHILD_RELEASE'
                wait_code='from pathlib import Path; import time; Path('+repr(str(started))+').touch(); '+\
                    '\nwhile not Path('+repr(str(release))+').exists(): time.sleep(.005)'
                results=[]
                child=threading.Thread(target=lambda:results.append(comp.call([sys.executable,'-c',wait_code],root/'stages','FIRST',science=True)))
                child.start();deadline=time.monotonic()+3
                try:
                    while not started.exists():
                        if time.monotonic()>deadline:self.fail('Artificial child did not start')
                        time.sleep(.005)
                    flag[0]=True;self.assertTrue(child.is_alive())
                finally:release.touch();child.join(4)
                self.assertFalse(child.is_alive());self.assertEqual(results[0]['returncode'],0)
                receipt=(root/'stages/FIRST.RETURN.json').read_bytes();flag[0]=True
                self.assertEqual(comp.call(cmd,root/'stages','FIRST')['returncode'],0)
                with self.assertRaises(C.PreparationYield):comp.call(cmd,root/'stages','NEXT',science=True)
                self.assertFalse((root/'stages/NEXT.STARTED.json').exists())
                flag[0]=False;comp.call(cmd,root/'stages','NEXT',science=True)
                self.assertEqual(receipt,(root/'stages/FIRST.RETURN.json').read_bytes())
                C.put(root/'stages/FAILED.RETURN.json',{'returncode':2})
                with self.assertRaisesRegex(C.Held,'PRIOR_STAGE_FAILED_NO_RETRY'):comp.call(cmd,root/'stages','FAILED',science=True)
            starts=[r for r in events if r['event']=='STAGE_START']
            self.assertEqual([r['stage']for r in starts],['FIRST','NEXT'])

    def test_release_yields_running_df_metadata_and_reuses_the_same_stage(self):
        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)
            comp = C.Completion.__new__(C.Completion)
            comp.source, comp.settings = 'ARTIFICIAL', {}
            started = root/'CHILD_READY'
            stop = threading.Event()
            comp.stop_requested = stop.is_set
            events = []
            comp.log = lambda **row: events.append(row)
            child = [
                sys.executable, '-c',
                'import pathlib, sys, time; pathlib.Path(sys.argv[1]).touch(); time.sleep(4)',
                str(started),
            ]

            def request_stop():
                deadline = time.monotonic() + 3
                while not started.exists() and time.monotonic() < deadline:
                    time.sleep(.005)
                stop.set()

            monitor = threading.Thread(target=request_stop)
            monitor.start()
            try:
                with patch.object(C, 'ROOT', root):
                    with self.assertRaises(C.PreparationYield):
                        comp.call(child, root, 'df-plan', yield_metadata=True)
                    self.assertTrue(started.exists())
                    self.assertFalse((root/'df-plan.STARTED.json').exists())
                    self.assertFalse((root/'df-plan.RETURN.json').exists())
                    stop.clear()
                    result = comp.call([sys.executable, '-c', 'pass'], root, 'df-plan',
                                       yield_metadata=True)
                    self.assertEqual(result['returncode'], 0)
            finally:
                monitor.join()
            self.assertIn('STAGE_METADATA_YIELDED', [row['event'] for row in events])

    def test_release_discards_only_a_carrier_created_by_the_stopped_metadata_process(self):
        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)
            comp = C.Completion.__new__(C.Completion)
            comp.source, comp.settings = 'ARTIFICIAL', {}
            comp.log = lambda **row: None
            signals = root/'DF_SIGNALS.RETURN.json'
            signals.write_text('original receipt')
            carrier = root/'df_carrier'
            partial = carrier/'raw.json'
            output = root/'df-stage.json'
            comp.metadata_stop_requested = partial.exists
            cmd = [sys.executable, '-c',
                   'from pathlib import Path; import sys,time; p=Path(sys.argv[1]);'
                   'p.mkdir(); (p / "raw.json").write_text("derived"); time.sleep(8)', str(carrier)]

            with patch.object(C, 'ROOT', root):
                with self.assertRaises(C.PreparationYield):
                    comp.call(cmd, root, 'df-stage', output, yield_metadata=True, yield_directory=carrier)
                self.assertFalse(carrier.exists())
                self.assertFalse((root/'df-stage.STARTED.json').exists())
                self.assertFalse((root/'df-stage.RETURN.json').exists())
                self.assertEqual(signals.read_text(), 'original receipt')

                carrier.mkdir()
                original = carrier/'saved.json'
                original.write_text('existing evidence')
                done = comp.call([sys.executable, '-c', 'pass'], root, 'df-stage', output,
                                 yield_metadata=True, yield_directory=carrier)
                self.assertEqual(done['returncode'], 0)
                self.assertEqual(original.read_text(), 'existing evidence')

    def test_completion_request_is_immutable_and_historical_key_is_preserved(self):
        with tempfile.TemporaryDirectory()as tmp:
            root=pathlib.Path(tmp);comp=C.Completion.__new__(C.Completion)
            comp.directory=root;comp.lock=threading.RLock();comp.settings={};comp.state={'records':{}}
            comp.state_path=root/'STATE.json'
            comp.save=lambda:None;comp.log=lambda **row:None
            def resolve(request,directory):
                request['tail_descriptor']={'fixture':'ARTIFICIAL_DESCRIPTOR'}
                raise C.PreparationYield('NEXT_STAGE')
            comp.pauli_configuration=resolve
            request={'method':'PR_PAULI','selection':{},'design':{'L_D':1}}
            original=json.loads(json.dumps(request));key=C.key(request)
            with patch.object(C,'ROOT',root):
                one=comp.complete(request);two=comp.complete(request)
                self.assertEqual(request,original);self.assertEqual(one['key'],key);self.assertEqual(two['key'],key)
                self.assertEqual(len(comp.state['records']),1)
                self.assertEqual(comp.state['records'][key]['request'],original)
                historical=json.loads(json.dumps(original))
                historical['tail_descriptor']={'fixture':'ARTIFICIAL_DESCRIPTOR'}
                # Emulate old persisted post-resolution data explicitly; new
                # records remain immutable under the original stable key.
                comp.state['records'][key]['request']=json.loads(json.dumps(historical))
                self.assertNotEqual(C.key(historical),key)
                preserved=comp.complete(historical)
                self.assertEqual(preserved['key'],key);self.assertEqual(len(comp.state['records']),1)
                comp.state['records'][key]['status']='HELD_WITH_REASON'
                comp.state['records'][key]['reason']='PRIOR_STAGE_FAILED_NO_RETRY:ARTIFICIAL'
                comp.ingest_price_results=lambda:None;comp.refresh_price_hold=lambda record,**kwargs:None
                comp.price_registry_digest=lambda:'fixture'
                held=comp.complete(historical)
                self.assertEqual(held['reason'],'PRIOR_STAGE_FAILED_NO_RETRY:ARTIFICIAL')
                # Python equality merges signed zeros; request serialization must not.
                comp.state['records'][key]['request']['boundary_time']=-0.0
                changed=dict(historical,boundary_time=0.0)
                other=comp.complete(changed)
                self.assertNotEqual(other['key'],key)
                self.assertEqual(comp.state['records'][key]['reason'],'PRIOR_STAGE_FAILED_NO_RETRY:ARTIFICIAL')

    def test_normal_cli_exception_notifies_active_preparation_and_preserves_stop(self):
        active=threading.Event();seen=[]
        Base,_=V.classes(True)
        class Driver(Base):
            def completion_api(self):
                comp=super().completion_api()
                if not getattr(comp,'failure_test_hook',False):
                    original=comp.complete
                    def complete(request):
                        if W.KS._frac(request['design']['delta_pf'])!=Fraction(.1):
                            active.set();deadline=time.monotonic()+4
                            while not (self.run/'RUNTIME_ERRORS.jsonl').exists():
                                if time.monotonic()>deadline:raise AssertionError('Exception hidden until preparation exits')
                                time.sleep(.005)
                            seen.append(dict(error_already_saved=True,stop_requested=comp.stop_requested()))
                        return original(request)
                    comp.complete=complete;comp.failure_test_hook=True
                return comp
        from trottertracks import rpe_priority_search as P
        original=P.run_priority
        def fail(*a,**k):
            if a[0]=='PR_PAULI':
                self.assertTrue(active.wait(3));raise RuntimeError('ARTIFICIAL_NORMAL_ENTRY_FAILURE')
            return original(*a,**k)
        with tempfile.TemporaryDirectory()as tmp:
            root=pathlib.Path(tmp);args=W.WidthSearchTests().files(root)
            spec=json.loads((root/'ROUND.json').read_text())
            spec['search_overrides'].update(requested_widths={'PR_PAULI':[.1,.2],'PR_DF':[.1,.05]})
            spec['executor']=dict(scheduler='concurrent',max_concurrent_jobs=2,dp_workers=1)
            spec['max_new_q3_per_method']={'PR_PAULI':2,'PR_DF':2};spec['overlap_ready_batch']=True
            W.write(root/'ROUND.json',spec)
            with redirect_stdout(io.StringIO()),patch.object(P,'run_priority',side_effect=fail):
                with self.assertRaisesRegex(RuntimeError,'ARTIFICIAL_NORMAL_ENTRY_FAILURE'):E.main(args,driver_factory=Driver)
            self.assertEqual(seen,[dict(error_already_saved=True,stop_requested=True)])
            run=root/'run';state=json.loads((run/'KAPPA_STATE.json').read_text())
            self.assertEqual(state['stop']['reason'],'RUNTIME_EXCEPTION')
            before={str(p):p.read_bytes()for p in run.glob('jobs/*/*/LAUNCH.json')}
            with redirect_stdout(io.StringIO()):again=E.main(args,driver_factory=Driver)
            self.assertEqual(again.state['stop']['reason'],'RUNTIME_EXCEPTION')
            self.assertEqual(before,{str(p):p.read_bytes()for p in run.glob('jobs/*/*/LAUNCH.json')})
            self.assertFalse(any(t.name=='rpe-job-dispatch'and t.is_alive()for t in threading.enumerate()))
            output=os.environ.get('RPE_FAILURE_ARTIFACT_DIR')
            if output:
                dest=pathlib.Path(output);dest.mkdir(parents=True,exist_ok=True)
                for name in ['RUNTIME_ERRORS.jsonl','ROUND_STAGES.jsonl','DRIVER_PROGRESS.jsonl','KAPPA_STATE.json','PROGRESS.jsonl']:
                    if(run/name).exists():shutil.copyfile(run/name,dest/name)
                for name in ['PROBLEM.json','ROUND.json']:shutil.copyfile(root/name,dest/name)


if __name__=='__main__':unittest.main(verbosity=2)


def test_exact_replay_active_uses_only_explicit_owned_attempt():
    from types import SimpleNamespace
    rows={'old':{'state':'RUNNING'},'new':{'state':'QUEUED'}}
    ex=SimpleNamespace(prior_q3_holds=[{'job_id':'old','replay_exact':False},{'job_id':'new','replay_exact':True}],
        store=SimpleNamespace(row=rows.get))
    assert E.WidthDriver.exact_replay_active(ex)
    rows['new']['state']='ACCEPTED'
    assert not E.WidthDriver.exact_replay_active(ex)


def test_normal_owned_wait_ignores_unrelated_reservation_and_host_offer(tmp_path):
    from trottertracks.rpe_q3_store import JobStore
    driver=E.WidthDriver.__new__(E.WidthDriver);driver.run=tmp_path;driver.state={'cycle':1}
    driver.save=lambda:None;driver.log=lambda **kw:None
    store=JobStore(tmp_path/'distributed/QUEUE.sqlite3')
    request={'route':{'kind':'artificial'}}
    assert store.reserve('PR_DF','owned',request,5,True)
    row,=store.claim('worker',1)
    ex=SimpleNamespace(store=store,hosts={'worker':{'capacity':1,'slots':0}},state=SimpleNamespace(failure=None))
    driver.waiting_executor=ex
    assert driver.known_recovery_owner(ex)
    driver.waiting_revision=driver.recovery_revision(ex)
    driver.waiting_owned_revision=driver.recovery_revision(ex,owner_only=True)
    assert store.reserve('FULL_PF','unrelated',request,5,True)
    ex.hosts['worker']['slots']=1
    calls=[]
    def receive(_):
        calls.append('waited')
        store.update('worker','owned',row['attempt_id'],'UNKNOWN',{'reason':'fixture receipt'})
    with patch.object(E.time,'sleep',side_effect=receive):
        driver.wait_for_recovery(['OWNED_ATTEMPT'],15)
    assert calls==['waited']
    # A mixed host/input hold still wakes immediately for host changes.
    driver.waiting_revision=driver.recovery_revision(ex)
    driver.waiting_owned_revision=driver.recovery_revision(ex,owner_only=True)
    ex.hosts['worker']['slots']=0
    with patch.object(E.time,'sleep',side_effect=AssertionError('host input recovery must wake')):
        driver.wait_for_recovery(['OWNED_ATTEMPT','ELIGIBLE_HOST'],15)


@pytest.mark.parametrize('boundary',['step','budget','final_cycle'])
def test_exact_replay_mixed_method_slice_continues_then_respects_boundary(tmp_path,boundary):
    from unittest.mock import Mock
    driver=E.WidthDriver.__new__(E.WidthDriver);driver.run=tmp_path
    driver.state={'cycle':0,'families':{},'points':[]}
    # A third cycle is available for the step/budget fixtures, but their
    # explicit limits must win after the fixed replay receipt is collected.
    driver.a=SimpleNamespace(max_cycles=2 if boundary=='final_cycle' else 3,plan_only=False)
    driver.spec={'science_approved':True};driver.work_conserving_search=True;driver.rule_stop=True
    if boundary=='budget':driver.spec['max_new_q3_per_method']={'PR_DF':1,'FULL_PF':1}
    driver.log=Mock();driver.save=Mock();driver.bootstrap_families=Mock()
    driver.plan=lambda:([],{});driver.complete_points=Mock()
    hold={'replay_exact':True,'job_id':'fixed'};row={'state':'RUNNING'}
    ex=SimpleNamespace(prior_q3_holds=[hold],store=SimpleNamespace(row=lambda _:row),
                       state=SimpleNamespace(failure=None),_user_stop_requested=lambda:False)
    def replay(*,wait):
        assert wait is False
        if row['state']=='ACCEPTED':ex.prior_q3_holds.clear()
    ex.replay_prior_q3=Mock(side_effect=replay);driver.waiting_executor=ex
    events=[]
    def batch():
        events.append(('batch',driver.state['cycle']))
        assert driver.state['cycle'] in (1,2)
        final=driver.state['cycle']==2
        if final and boundary=='budget':driver.state['q3_launched']={'PR_DF':1,'FULL_PF':1}
        return {'PR_DF':{'stop_reason':'IN_PROGRESS','new_calls':0,'prior_q3_holds':[hold]},
                'FULL_PF':{'stop_reason':'STEP_LIMIT' if final and boundary=='step' else 'WORK_SLICE_YIELDED','new_calls':0}}
    driver.batch=batch;driver.recovery_revision=lambda *a,**k:'fixed'
    def wait(reasons,seconds):
        assert reasons==['OWNED_ATTEMPT'] and driver.state['cycle']==2
        events.append(('wait',driver.state['cycle']));row['state']='ACCEPTED'
    driver.wait_for_recovery=wait
    driver.loop()
    assert events==[('batch',1),('batch',2),('wait',2)]
    assert driver.state['cycle']==2 and row['state']=='ACCEPTED' and not ex.prior_q3_holds
    assert driver.state['stop']['reason'] in ('SCOPE_HELD_Q3','EXPLICIT_STEP_LIMIT')


def test_saved_exact_bounds_keep_their_decimal_text_with_the_fast_conversion():
    # 2026-12-10 H6: the report's exact MSE bounds reached 235,680 digits.
    import random
    rng = random.Random(20261210)
    values = [0, 1, -1, 10**1000, (1 << 16384) - 1, 1 << 16384, -(1 << 16385) + 3]
    values += [rng.getrandbits(bits) * rng.choice((1, -1)) for bits in (16385, 20000, 65536, 200001, 400000)]
    for value in values:
        assert O._outcome_text(value) == str(value)
        assert O._outcome_int(O._outcome_text(value)) == value
    big = Fraction(rng.getrandbits(300000) | 1, rng.getrandbits(310000) | 1)
    encoded = O.jsonable(dict(MSE_lower=big, MSE_upper=big))
    assert encoded['MSE_lower'] == dict(numerator=str(big.numerator), denominator=str(big.denominator),
                                        display=O.display(big))


def test_new_pbs_run_reports_save_large_exact_integers_in_hexadecimal():
    # New PBS RUNs only; existing RUNs keep decimal text (2026-12-10).
    import random
    from trottertracks import saved_rpe_cost_catalog as catalog, rpe_search_view as view
    from trottertracks.rpe_kappa_schedule import _frac, approximate_ratio, exact_int
    rng = random.Random(1210)
    big = Fraction(rng.getrandbits(40000) | 1, rng.getrandbits(41000) | 1)
    small = Fraction(3, 7)
    record = O.enc(big)
    document = dict(MSE_lower=big, MSE_upper=small, record=record, count=12, flag=True)
    decimal = O.jsonable(document)
    saved = O.jsonable(document, hex_integers=True)
    assert saved['MSE_lower'] == dict(numerator=hex(big.numerator), denominator=hex(big.denominator), display=O.display(big))
    assert saved['MSE_upper'] == decimal['MSE_upper'] and saved['count'] == 12 and saved['flag'] is True
    assert saved['record'] == dict(numerator=hex(big.numerator), denominator=hex(big.denominator))
    assert decimal['record'] == record and decimal['MSE_lower']['numerator'] == str(big.numerator)
    text = json.loads(json.dumps(saved))
    for value in (text['MSE_lower'], text['record']):
        assert _frac(value) == catalog.frac(value) == O.frac(value) == big
        assert catalog.display(value) == O.display(big)
    for value in (-big.numerator, 0, 5, big.numerator):
        assert exact_int(hex(value)) == exact_int(str(value)) == exact_int(value) == value
    assert view.display(text['MSE_lower']) == O.display(big)
    shown = view.detail_bound(text['MSE_lower'], 'lower')
    assert shown == view.detail_bound(decimal['MSE_lower'], 'lower')
    assert approximate_ratio(hex(-7), '0x2') == -3.5
