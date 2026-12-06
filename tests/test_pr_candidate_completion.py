"""Common B2 callback tests with artificial acquisition; no scientific providers."""
from copy import deepcopy
from concurrent.futures import Future, ThreadPoolExecutor
from fractions import Fraction
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import pytest

ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'tests')]
from trottertracks import pr_candidate_completion as C,rpe_method_optimizer as O,rpe_priority_search as P


class CompletionTests(unittest.TestCase):
    def test_completion_record_delta_replay_and_checkpoint(self):
        with tempfile.TemporaryDirectory() as temporary:
            c = object.__new__(C.Completion)
            c.state_path = Path(temporary)/'STATE.json'
            c.lock = threading.RLock()
            c.state = dict(records={'old': dict(status='READY_FOR_SEARCH')})
            c.save()
            original = c.state_path.read_bytes()
            r = dict(key='new', status='SELECTED', request={'method':'PR'})
            c.state['records']['new'] = r
            c.save_record(r)
            r['signal'] = {'packet_source':'synthetic'}
            c.save_record(r)
            self.assertEqual(c.state_path.read_bytes(), original)
            self.assertEqual(C.read_completion_state(c.state_path), c.state)
            journal = c.state_path.with_name('STATE_DELTAS.jsonl')
            prior = journal.read_bytes()
            c.save_record(r)
            self.assertEqual(journal.read_bytes(), prior)
            with journal.open('ab') as stream:
                stream.write(b'{"seq":3')
            self.assertEqual(C.read_completion_state(c.state_path), c.state)
            C.repair_completion_delta_tail(journal)
            self.assertTrue(journal.read_bytes().endswith(b'\n'))
            r['status'] = 'HELD_WITH_REASON'
            c.save()
            self.assertEqual(journal.read_bytes(), b'')
            self.assertEqual(C.read_completion_state(c.state_path), c.state)
            self.assertEqual(C.read(c.state_path), c.state)

    def test_df_price_owner_is_not_deferred_by_exploratory_q3(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            leaf = directory/'df_price_groups'/'one'
            leaf.mkdir(parents=True)
            (leaf/'DF_MAX_WIDTH_PRICE_PREPARE.RETURN.json').touch()
            self.assertFalse(C.existing_df_price_owner(directory))
            for name in ('DF_CALIBRATION.DISTRIBUTED.json', 'DF_MODEL_FREEZE.STARTED.json',
                         'DF_HOLDOUT.RETURN.json', 'PRICE_EVIDENCE.json'):
                path = leaf/name
                path.touch()
                self.assertTrue(C.existing_df_price_owner(directory))
                path.unlink()

    def test_selected_signal_recovery_prioritizes_only_run_owned_pending_candidates(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            def row(candidate, provider='DF_SIGNALS'):
                return dict(request=dict(preparation=dict(provider=provider, command=[
                    'python', '--input', str(directory/'candidates'/candidate/'DF_SIGNAL_REQUEST.json')])))
            rows = {'a': row('pending'), 'b': row('ready'), 'c': row('other', 'DF_CALIBRATION'),
                    'd': row('nonselected'), 'e': row('../outside')}
            plans = {key: {'df_signal_input_recovery': key != 'd'} for key in rows}
            completion = object.__new__(C.Completion)
            completion.directory = directory
            completion.state = {'records': {name: {'status': 'READY_FOR_SEARCH' if name=='ready' else 'HELD_WITH_REASON',
                'request': {'candidate': name}} for name in ('pending','ready','other','nonselected','outside')}}
            completion.stage_executor = SimpleNamespace(settings={'failed_preparation_recalculations': plans},
                executor=SimpleNamespace(store=SimpleNamespace(row=rows.get)))
            self.assertEqual(completion.selected_signal_recovery_requests(), [{'candidate': 'pending'}])

    def test_restored_intake_uses_checked_locators_and_preserves_typed_inputs(self):
        config = dict(commit='prepared-config', path='config.json')
        packet = dict(commit='prepared-packet', path='packet.json')
        checked_config = dict(config, commit='intake-config')
        checked_packet = dict(packet, commit='intake-packet')
        record = dict(configuration=config, signal=dict(packet_source=packet),
                      intake=dict(configuration=checked_config, signal_packet=checked_packet))
        objects = {'prepared-config': {'x': 1}, 'prepared-packet': {'signal': [1]},
                   'intake-config': {'x': 1}, 'intake-packet': {'signal': [1]}}
        with patch.object(C, 'value', side_effect=lambda ref: objects[ref['commit']]):
            self.assertEqual(C.intake_locators(record), (checked_config, checked_packet))
            objects['intake-packet'] = {'signal': [True]}
            with self.assertRaisesRegex(ValueError, 'canonical intake receipt'):
                C.intake_locators(record)

    @unittest.skipUnless(sys.platform.startswith('linux'), 'DF price worker uses Linux fork')
    def test_df_price_bootstrap_keeps_the_worker_importable_for_fork_pool(self):
        with tempfile.TemporaryDirectory() as tmp:
            runner=Path(tmp)/'scripts'/'price.py'
            runner.parent.mkdir()
            runner.write_text("""from concurrent.futures import ProcessPoolExecutor
import multiprocessing

def fixture():
    return 23

def main():
    with ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context('fork')) as pool:
        print(pool.submit(fixture).result(timeout=5))
    return 0
""")
            output=subprocess.check_output([sys.executable,'-B','-c',C._DF_PRICE_BOOTSTRAP,str(runner),tmp],
                text=True,env=dict(os.environ,PYTHONPATH=str(ROOT/'src')))
            self.assertEqual(output.strip(),'23')

    def test_saved_ready_resume_does_not_call_acquisition(self):
        with tempfile.TemporaryDirectory()as tmp:
            c=C.Completion.__new__(C.Completion);c.directory=Path(tmp);c.state={'records':{}};c.lock=__import__('threading').RLock();c.state_path=Path(tmp)/'STATE.json'
            r=dict(method='PR_DF',configuration={'fixture':'ARTIFICIAL'})
            c.state['records'][C.key(r)]=dict(status='READY_FOR_SEARCH',configuration_id='ARTIFICIAL')
            with patch.object(c,'pauli_configuration',side_effect=AssertionError('no acquisition')):
                out=c.complete(r)
            self.assertTrue(out['resumed']);self.assertEqual(out['configuration_id'],'ARTIFICIAL')

    def test_prior_failure_lookup_survives_concurrent_candidate_registration(self):
        request = {'method': 'PR_DF', 'configuration': 'selected'}
        config = {'id': 'selected', 'spec': {}, 'rounds': []}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            registry = root / 'fixture_registry.json'
            C.put(registry, {'entries': []})
            with patch.object(C, 'ROOT', root):
                completion = C.Completion(root / 'run', {'source': 'fixture', 'price_registry_file': registry})
                records = completion.state['records']
                records.update({
                    name: dict(key=name, method='PR_DF', status='HELD_TECHNICAL_FAILURE',
                               scientific_failure=True, configuration={'path': name})
                    for name in ('unrelated', 'physical_twin')
                })

                def read_previous(locator):
                    if locator['path'] == 'unrelated':
                        def register():
                            with completion.lock:
                                records['late'] = {'status': 'SELECTED'}
                        new_candidate = threading.Thread(target=register)
                        new_candidate.start()
                        new_candidate.join(timeout=2)
                        self.assertFalse(new_candidate.is_alive())
                        return dict(config, spec={'different': True})
                    return config

                with patch.object(completion, 'saved_df_descriptor', return_value=None), \
                     patch.object(completion, 'service', return_value=dict(status='CONFIGURATION_READY', configuration=config)), \
                     patch.object(completion, 'initial_quote', side_effect=AssertionError('prior failure must hold')), \
                     patch.object(C, 'publish', return_value='fixed'), patch.object(C, 'value', side_effect=read_previous):
                    result = completion.complete(request)
                self.assertEqual(result['reason'], 'PRIOR_PHYSICAL_PREPARATION_FAILED_NO_AUTOMATIC_RETRY:physical_twin')
                # A legacy technical failure still protects the physical twin
                # from retry, without claiming a scientific numerical failure.
                self.assertTrue(result['retry_protected'])
                self.assertFalse(result['scientific_failure'])
                self.assertIn('late', records)

    def test_published_v2_missing_order_not_reimplemented(self):
        candidates=[dict(name='PR_DF:'+str(n),ready=False,configuration_id=None,key=dict(L_D=n),needs=['SIGNAL'])for n in (9,6,8,5)]
        ready=dict(key=dict(L_D=7));states={'saved':type('State',(),{'c':ready,'best':(Fraction(10),None,None)})()}
        rows=P.new_ld_requests(candidates,states,Fraction(10),{}, {})
        self.assertEqual([r['configuration']['L_D']for r in rows],[6,8,5,9])
        self.assertTrue(all(r['kind']=='NEW_L_D'for r in rows))

    def test_absolute_kappa_is_translated_against_actual_base_without_fixing_width_formula(self):
        request=dict(method='PR_PAULI',design=dict(L_D=4,formula='4th(m5_best)',delta_over_h='2',kappa='2',K=2))
        with tempfile.TemporaryDirectory()as tmp:
            c=C.Completion.__new__(C.Completion);c.settings={}
            base=dict(spec=dict(kappa=dict(value=dict(numerator=7,denominator=1))))
            result=dict(spec=dict(kappa=dict(value=dict(numerator=2,denominator=1))))
            def call(cmd,d,tag,*args,**kwargs):return dict(items=[dict(status='GENERATED',configuration=base if tag=='A_BASE'else result)])
            with patch.object(c,'call',side_effect=call):config,_=c.pauli_configuration(request,Path(tmp))
            sent=json.loads((Path(tmp)/'A_DESIGN.REQUEST.json').read_text())['items'][0]['changes']
            self.assertEqual(sent['kappa_multiplier'],'2/7')
            self.assertEqual(sent['formula'],'4th(m5_best)');self.assertEqual(sent['delta_over_h'],'2')
            self.assertEqual(config,result)

    def test_pauli_signal_evidence_change_preserves_old_attempts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            relative = Path('attempt')
            previous = root/relative
            previous.mkdir()
            config = {'id': 'fixed'}
            C.put(previous/'CONFIGURATION.json', config)
            C.put(previous/'SAVED_PACKETS.json', ['old'])
            inputs = C.Completion.pauli_signal_inputs
            refreshed, packets = inputs(root, relative, config, None, ['new'])
            self.assertEqual(refreshed.parent, relative)
            self.assertEqual(packets, ['new'])
            self.assertEqual(C.read(previous/'SAVED_PACKETS.json'), ['old'])
            (previous/'SIGNALS_STARTED.json').touch()
            with self.assertRaisesRegex(C.Held, 'NO_AUTOMATIC_RETRY'):
                inputs(root, relative, config, None, ['new'])
            C.put(previous/'SIGNAL_STATE.json', {'status': 'SIGNALS_READY'})
            self.assertEqual(inputs(root, relative, config, None, ['new']), (relative, ['old']))

    def test_pauli_price_uses_frozen_preparation_only_for_unchanged_calibration_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'PREPARATION.json'
            saved = dict(configuration={'id': 'fixed'}, schedule=[1], signal_plan={'REQUEST': 13},
                         preparation_status='GENERATED_CONFIGURATION')
            C.put(path, saved)
            current = dict(saved, signal_plan={'REUSE': 12},
                           preparation_status='REUSED_LOCAL_METADATA_CONFIGURATION')
            self.assertEqual(C.Completion.pauli_price_preparation(path, current), saved)
            changed = dict(current, schedule=[2])
            self.assertEqual(C.Completion.pauli_price_preparation(path, changed), changed)

    def test_pauli_missing_saved_input_is_held_before_science(self):
        request = dict(design=dict(L_D=4))
        paths = {'/fixed/receipt.json': '/local/receipt.json'}
        with tempfile.TemporaryDirectory() as tmp:
            completion = C.Completion.__new__(C.Completion)
            completion.settings = {'pauli_saved_inputs': paths}
            detail = dict(status='NEEDS_INPUT_SOURCE', missing_inputs=['receipt'], items=[])
            with patch.object(completion, 'call', return_value=detail) as call:
                with self.assertRaisesRegex(C.Held, 'A_PREPARATION:NEEDS_INPUT_SOURCE.*receipt'):
                    completion.pauli_configuration(request, Path(tmp))
            command = call.call_args.args[0]
            self.assertEqual(Path(command[2]).name, 'rpe_pauli_saved_inputs.py')
            self.assertEqual(json.loads(command[3]), paths)
            self.assertFalse(call.call_args.kwargs['science'])

    def test_legacy_pauli_missing_input_is_rechecked_only_without_science(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root/'receipt.json'
            source.touch()
            c = C.Completion.__new__(C.Completion)
            c.settings = {'pauli_saved_inputs': {'/old/receipt.json': str(source)}}
            record = dict(method='PR_PAULI', reason='IndexError: list index out of range')
            C.put(root/'A_BASE.json', dict(status='NEEDS_INPUT_SOURCE', items=[],
                                         signal_price_Q3_evaluation_performed=False))
            C.put(root/'A_BASE.STARTED.json', dict(science=False, source='fixed'))
            C.put(root/'A_BASE.RETURN.json', dict(returncode=0, signal=None, source='fixed'))
            source.unlink()
            self.assertFalse(c.recoverable_pauli_input_hold(record, root))
            # The mapped input is external to the attempt evidence directory.
            attempt = root/'attempt'
            attempt.mkdir()
            for path in root.glob('A_BASE.*'):
                path.rename(attempt/path.name)
            source.touch()
            self.assertTrue(c.recoverable_pauli_input_hold(record, attempt))
            (attempt/'PAULI_SIGNALS.STARTED.json').touch()
            self.assertFalse(c.recoverable_pauli_input_hold(record, attempt))

    def test_registered_no_drop_selected_for_ld7_ld8_ld9_without_science(self):
        for prefix in (7,8,9):
            with self.subTest(prefix=prefix),tempfile.TemporaryDirectory()as tmp:
                c=C.Completion.__new__(C.Completion);c.settings={};calls=[]
                base=dict(spec=dict(L_D=prefix,kappa=dict(value=dict(numerator=7,denominator=1))))
                def call(cmd,d,tag,*args,**kwargs):
                    calls.append((cmd,kwargs))
                    self.assertIn('--p0-builder',cmd);self.assertEqual(cmd[cmd.index('--p0-builder')+1],'no-drop')
                    self.assertNotIn('--prepare-missing',cmd);self.assertFalse(kwargs.get('science'))
                    return dict(items=[dict(status='GENERATED',preparation_status='REUSED_CONFIGURATION',
                        dictionary_builder_id='P0_NO_INTERMEDIATE_DROP_V1',configuration=base)])
                with patch.object(c,'call',side_effect=call):
                    _,item=c.pauli_configuration(dict(design=dict(L_D=prefix,formula='4th(m5_best)',delta_over_h='2',kappa='3',K=2)),Path(tmp))
                sent=json.loads((Path(tmp)/'A_DESIGN.REQUEST.json').read_text())['items'][0]['changes']
                self.assertEqual(sent,dict(formula='4th(m5_best)',K=2,kappa_multiplier='3/7',delta_over_h='2'))
                self.assertEqual(item['dictionary_builder_id'],'P0_NO_INTERMEDIATE_DROP_V1')
                self.assertEqual(len(calls),2)

    def test_descriptor_envelope_is_passed_to_all_signal_stages(self):
        with tempfile.TemporaryDirectory()as tmp:
            c=C.Completion.__new__(C.Completion);c.settings={};c.state={'records':{}}
            config=dict(id='fixture',spec=dict(L_D=4,binding={'H':'fixed'}))
            prepared=dict(descriptor=dict(status='READY',descriptor={'tail':'own'},source={'commit':'fixed','path':'DESCRIPTOR.json'}))
            def call(cmd,d,stage,output,**kwargs):
                req=json.loads((d/'PAULI_SIGNAL_REQUEST.json').read_text())
                self.assertEqual(req['tail_descriptor'],dict(prefix=4,binding={'H':'fixed'},descriptor={'tail':'own'},source={'commit':'fixed','path':'DESCRIPTOR.json'}))
                self.assertTrue(req['directory'].endswith('/descriptor_envelope_v2'))
                return dict(status='SIGNALS_READY')
            with patch.object(c,'call',side_effect=call):c.pauli_signals(config,prepared,Path(tmp))

    def test_df_descriptor_is_shared_across_kappa_requests(self):
        c=C.Completion.__new__(C.Completion)
        loc=dict(commit='fixed',path='DESCRIPTOR.json')
        c.state={'records':{'saved':dict(method='PR_DF',design={'L_D':6},request={'tail_descriptor':loc})}}
        self.assertEqual(c.saved_df_descriptor(dict(design={'L_D':6,'kappa':'3'})),loc)
        self.assertIsNone(c.saved_df_descriptor(dict(design={'L_D':5,'kappa':'3'})))
        canonical=dict(spec=dict(split=dict(lambda_source=loc)))
        self.assertEqual(c.saved_df_descriptor(dict(configuration=canonical)),loc)
        c.settings={'saved_df_descriptors':{'8':loc}}
        self.assertEqual(c.saved_df_descriptor(dict(design={'L_D':8,'kappa':'2'})),loc)
        self.assertIsNone(c.saved_df_descriptor(dict(design={'L_D':7,'kappa':'2'})))

    def test_scoped_price_conflict_delegates_to_planner_and_complete_price_skips_it(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)
            c=C.Completion.__new__(C.Completion)
            c.directory=path
            c.registry=path/'PRICE_RULES.json'
            C.put(c.registry, {'entries': []})
            need=dict(m=3,axis='X',unit_price_RZ=None,needs=dict(reasons=[C.PRICE_SOURCE_CONFLICT],
                                                               entry_ids=['scoped1','scoped2']))
            quote=dict(complete=False,rows=[need])
            def plans(*args):
                raise C.Held('PRICE_EVIDENCE_REQUIRED: scoped conflict')
            with patch.object(c,'path',return_value='FIXTURE'),patch.object(c,'quote_with_steps',side_effect=lambda cfg,q:q), \
                 patch.object(c,'df_price',side_effect=plans) as calibrate,patch.object(c,'ingest_price_results'):
                with self.assertRaisesRegex(C.Held, 'scoped conflict'):
                    c._price({}, {}, {}, {'method':'PR_DF'},path,quote)
                calibrate.assert_called_once()
                complete=dict(complete=True,rows=[dict(need,unit_price_RZ=5)])
                self.assertEqual(c._price({}, {}, {}, {'method':'PR_DF'},path,complete),complete)
                calibrate.assert_called_once()

    def test_ready_unpriced_df_retains_q3_and_reuses_price_attempt(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root/'candidate'
            folder.mkdir()
            c = C.Completion.__new__(C.Completion)
            c.directory = root
            c.settings = {'exploratory_cost': True}
            import threading
            c.lock=threading.RLock();c.state_path=root/'STATE.json'
            old = dict(key='candidate',request={}, method='PR_DF', status='READY_FOR_SEARCH', prices=None,
                       configuration_id='candidate', configuration={'fixed': True},
                       directory='candidate', signal={'saved': True}, intake={'binding_id': 'saved'})
            c.state = {'records': {'candidate': old}}
            from types import SimpleNamespace
            store = SimpleNamespace(row=lambda job: {'state': 'QUEUED'})
            c.stage_executor = SimpleNamespace(executor=SimpleNamespace(store=store))
            with patch.object(C,'ROOT',root), patch.object(C,'value',return_value={}), \
                 patch.object(c,'price_registry_digest',return_value='prices'), \
                 patch.object(c,'df_price_evidence_snapshot',return_value='evidence'), \
                 patch.object(c,'initial_quote',return_value={'complete': False}), \
                 patch.object(c,'df_price',side_effect=C.PreparationWait('waiting',job_id='original')) as price, \
                 patch.object(c,'save'):
                for _ in range(3):
                    c.prepare_shortlist_prices({'candidate'}, stop_requested=lambda: False)
            self.assertEqual(price.call_count, 1)
            self.assertEqual(old['shortlist_price_attempt']['job_id'], 'original')
            self.assertEqual(old['signal'], {'saved': True})
            self.assertEqual(old['status'], 'READY_FOR_SEARCH')

    def test_new_registry_recovers_price_hold_without_scientific_retry(self):
        with tempfile.TemporaryDirectory()as tmp:
            c=C.Completion.__new__(C.Completion);c.directory=Path(tmp);c.registry=Path(tmp)/'registry.json'
            C.put(c.registry,{'entries':['new published evidence']})
            r=dict(key='selected',status='HELD_WITH_REASON',reason='price missing',configuration={'commit':'cfg','path':'cfg'},signal={'packet':'fixed'},intake={'binding':'fixed'},registry_at_hold='old')
            cfg=dict(spec=dict(L_D=6,formula='2nd',kappa={'value':'2'},delta_pf='0.1'),rounds=[])
            q=dict(complete=True,rows=[{'unit_price_RZ':{'numerator':7,'denominator':1}}])
            with patch.object(C,'ROOT',Path(tmp)),patch.object(c,'service',return_value=q)as service,patch.object(c,'save_record'),patch.object(C,'publish',return_value='published'),patch.object(C,'value',return_value=cfg):
                out=c.refresh_price_hold(r)
            self.assertEqual(out['status'],'READY_FOR_SEARCH')
            self.assertEqual(out['previous_hold']['reason'],'price missing')
            self.assertEqual(service.call_args.args[0],'quote')
            self.assertEqual(out['recovered_by'],'METADATA_REQUERY_NO_SCIENTIFIC_RETRY')

    def test_completion_does_not_treat_pf_as_a_df_scientific_request(self):
        c=C.Completion.__new__(C.Completion)
        with self.assertRaisesRegex(ValueError,'PR_CANDIDATE_COMPLETION_ONLY'):
            c.complete(dict(method='FULL_PF'))

    def test_caller_published_registry_is_used_without_manual_registration(self):
        with tempfile.TemporaryDirectory()as tmp:
            registry=dict(entries=[dict(name='B2_PUBLISHED_NEW_STEP',model_source={'commit':'fixed','path':'model'})])
            with patch.object(C,'value',return_value=registry)as reader:
                c=C.Completion(Path(tmp),dict(source='fixed-code',price_registry_source={'commit':'b2','path':'registry'}))
            self.assertEqual(C.read(c.registry),registry)
            self.assertEqual(reader.call_args.args[0],{'commit':'b2','path':'registry'})

    def test_normal_cli_contains_callback_and_df_route_is_generic(self):
        spec=importlib.util.spec_from_file_location('_completion_cli',ROOT/'scripts/run_rpe_method_optimizer.py');cli=importlib.util.module_from_spec(spec);spec.loader.exec_module(cli)
        import inspect
        self.assertIn('prepare_for_search',inspect.getsource(cli.round_mode))
        spec=importlib.util.spec_from_file_location('_completion_q3',ROOT/'scripts/run_rpe_optimizer_q3_job.py');q=importlib.util.module_from_spec(spec);spec.loader.exec_module(q)
        inputs=dict(cases=[dict(evaluation_target={'fixture':1})],statistical_contract={},options={},adopted_evaluation={},acceleration={})
        r=dict(request_id='fixture',configuration_id='cfg',N_X=[1]*13,N_Y=[2]*13,route=dict(kind='prdf_d2_common_entry',contract_template={'fixture':1},configurations={'cfg':dict(configuration={'fixture':1},signal_packet={'fixture':2},binding_id='b',total_configuration_id='t')}))
        with patch.object(q,'git_json',return_value=inputs):case,actual=q.build(ROOT,r)
        self.assertEqual(case['signal_packet_kind'],'A_BUNDLE_REQUIRES_EXISTING_K_ACCEPT_SAVED')
        self.assertEqual(case['original_configuration_id'],'cfg');self.assertEqual(case['allocation']['shots'][-1]['N_Y'],2)


class Continuation(unittest.TestCase):
    def test_next_selected_candidate_uses_same_executor_and_total_budget(self):
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory()as tmp:
            completion=SimpleNamespace(directory=Path(tmp),state={'records':{'old':{'status':'READY_FOR_SEARCH','configuration_id':'a'}}})
            ex=SimpleNamespace(routes={},expected={},launched=lambda m:1)
            spec=dict(methods=['PR_DF'],max_new_q3_per_method={'PR_DF':2})
            result={'PR_DF':dict(stop_reason='INPUTS',new_calls=1,input_requests=[{'kind':'NEW_L_D'}])}
            context={'candidates':[],'expected':{}}
            def prepare(*args,**kwargs):
                self.assertIs(kwargs['completion'],completion)
                self.assertEqual(kwargs['selection_results'],result)
                completion.state['records']['next']=dict(status='READY_FOR_SEARCH',configuration_id='b')
                return context,{'PR_DF':['original_route']},completion
            final={'PR_DF':dict(stop_reason='BUDGET',new_calls=1,input_requests=[])}
            with patch.object(C,'prepare_for_search',side_effect=prepare),patch.object(O,'apply_published'),patch.object(O,'optimize',return_value=final)as opt:
                out=C.continue_selected_preparation(ROOT,{},context,spec,tmp,completion,ex,result)
            self.assertIs(out,final);self.assertIs(opt.call_args.kwargs['executor'],ex)
            self.assertEqual(opt.call_args.kwargs['max_new'],spec['max_new_q3_per_method'])
            self.assertEqual(ex.routes,{'PR_DF':['original_route']})

if __name__=='__main__':unittest.main(verbosity=2)


def test_fixed_large_locator_reuses_blob_within_total_byte_budget():
    C._fixed_json_locator.cache_clear()
    try:
        raw=b'x'*(373418)
        with patch.object(C.subprocess,'check_output',return_value=raw) as git:
            for _ in range(5):
                assert C._fixed_json_locator('/synthetic','a'*40,'fixture.json')==raw
            assert git.call_count==1
    finally:
        C._fixed_json_locator.cache_clear()


def test_concurrent_preparation_shares_the_same_immutable_git_read():
    entered, waiting, release = (threading.Event() for _ in range(3))
    key = ('/synthetic', 'a'*40, 'fixture.json')

    class ObservedFuture(Future):
        def result(self):
            waiting.set()
            return super().result(timeout=3)

    def read(*_args, **_kwargs):
        entered.set()
        assert release.wait(3)
        return b'{"source":"same"}'

    C._fixed_json_locator.cache_clear()
    try:
        with patch.object(C.subprocess, 'check_output', side_effect=read) as git, \
                patch.object(C, 'Future', ObservedFuture), ThreadPoolExecutor(max_workers=2) as pool:
            first = pool.submit(C._fixed_json_locator, *key)
            try:
                assert entered.wait(3)
                second = pool.submit(C._fixed_json_locator, *key)
                assert waiting.wait(3)
            finally:
                release.set()
            assert second.result(3) == first.result(3) == b'{"source":"same"}'
            assert git.call_count == 1
    finally:
        C._fixed_json_locator.cache_clear()


def test_preparation_history_warms_round_keys_from_fixed_configuration_bytes(tmp_path):
    comp = C.Completion.__new__(C.Completion)
    comp.lock = threading.RLock()
    comp.log = lambda **row: None
    commit = 'a'*40
    first = dict(commit=commit, path='ready.json')
    second = dict(commit=commit, path='protected.json', selector=['configuration'])
    first_config = {'rounds': [{'m': 0, 'q_PF': 2, 'R_outer': 3}]}
    second_config = {'rounds': [{'m': 0, 'q_PF': 4, 'R_outer': 5}]}
    comp.state = {'records': {
        'ready': dict(status='READY_FOR_SEARCH', configuration=first),
        'protected': dict(status='HELD_WITH_REASON', retry_protected=True, configuration=second),
        'unrelated': dict(status='WAITING_INPUTS', configuration=dict(commit=commit, path='unrelated.json')),
    }}

    def batch(root, keys, *, timeout):
        assert root == str(tmp_path) and timeout == 5
        return {key: json.dumps({'configuration': second_config}).encode()
                for key in keys if key == (commit, 'protected.json')}

    C._fixed_json_locator.cache_clear()
    try:
        with patch.object(C.subprocess, 'check_output', return_value=json.dumps(first_config).encode()):
            C._fixed_json_locator(str(tmp_path), commit, 'ready.json')
        with patch.object(C, 'ROOT', tmp_path), patch.object(O, '_read_git_blobs', side_effect=batch) as read_batch:
            comp.prefetch_preparation_history(stop_requested=lambda: False)
            read_batch.assert_called_once_with(str(tmp_path), [(commit, 'protected.json')], timeout=5)
            with patch.object(C, '_fixed_json_locator', side_effect=AssertionError('config should be warm')):
                assert C.fixed_physical_round_order(str(tmp_path), commit, 'ready.json', ()) == ((0, 2, 3),)
                assert C.fixed_physical_round_order(str(tmp_path), commit, 'protected.json',
                                                    ('configuration',)) == ((0, 4, 5),)
            missing = dict(configuration=dict(commit=commit, path='missing.json'))
            possible = C.possible_physical_history(str(tmp_path), [*comp.state['records'].values(), missing],
                                                    ((0, 4, 5),), lambda: None)
            # Only a known mismatch can be excluded. An unreadable or legacy
            # value must still go through the normal exact comparison.
            assert list(possible) == [comp.state['records']['protected'], comp.state['records']['unrelated'], missing]
    finally:
        C._fixed_json_locator.cache_clear()


def test_install_prefetch_batches_fixed_blobs_and_preserves_missing_lookup(tmp_path):
    subprocess.run(['git', 'init', '-q'], cwd=tmp_path, check=True)
    git = subprocess.check_output
    raw = b'{ "rows": [1, 2] }\n'
    blob = git(['git', 'hash-object', '-w', '--stdin'], cwd=tmp_path, input=raw).strip()
    names = [f'configuration {i:02}.json' for i in range(17)]
    tree = git(['git', 'mktree'], cwd=tmp_path, input=b''.join(
        b'100644 blob ' + blob + b'\t' + name.encode() + b'\n' for name in names)).strip().decode()
    locators = [dict(commit=tree, path=name) for name in names]
    missing = dict(commit=tree, path='configuration 01 absent.json')
    record = dict(method='PR_DF', status='READY_FOR_SEARCH',
                  configuration=locators[0], quote=missing, intake={'configuration': locators[0]})
    candidates = [dict(method='PR_DF', configuration_source=loc) for loc in locators[1:]]
    comp = C.Completion.__new__(C.Completion)
    C._fixed_json_locator.cache_clear()
    try:
        with patch.object(C, 'ROOT', tmp_path), patch.object(C.subprocess, 'check_output', wraps=git) as calls:
            comp.prefetch_install_inputs([record], 2, candidates)
            for loc in locators:
                assert C._fixed_json_locator(str(tmp_path), loc['commit'], loc['path']) == raw
            assert C.value(dict(locators[-1], selector=['rows', 1])) == 2
            assert calls.call_count == 2
            assert all(call.args[0][1:] == ['cat-file', '--batch'] for call in calls.call_args_list)
            with pytest.raises(subprocess.CalledProcessError):
                C.value(missing)
            assert calls.call_args.args[0][1] == 'show'
    finally:
        C._fixed_json_locator.cache_clear()


def test_ready_installation_reads_carriers_with_a_full_shared_cache(tmp_path, monkeypatch):
    commit = 'a' * 40
    a = dict(commit=commit, path='CONFIGURATION.json')
    b = dict(commit=commit, path='CARRIER.json', selector=['canonical'])
    packet = dict(commit=commit, path='MEAN_HANDOFF.json')
    record = dict(status='READY_FOR_SEARCH', configuration=a,
                  intake=dict(configuration=b, signal_packet=packet), signal=dict(packet_source=packet))
    seen = []

    def blobs(root, missing, *, timeout):
        assert root == str(tmp_path) and timeout == 5
        seen.append(list(missing))
        return {(commit, a['path']): b'{"id":"fixed"}', (commit, b['path']): b'{"canonical":{"id":"fixed"}}'}

    def fallback(locator):
        assert locator == packet
        return {'means': []}

    monkeypatch.setenv('RPE_PBS_INDEPENDENT_PREPARATION', '1')
    monkeypatch.setattr(C, 'ROOT', tmp_path)
    monkeypatch.setattr(C, '_FIXED_LOCATOR_BUDGET', 0)
    monkeypatch.setattr(C, 'value', fallback)
    monkeypatch.setattr(O, '_read_git_blobs', blobs)
    for row, read in C._ready_installation_inputs([record] * 9):
        assert C.intake_locators(row, read) == (b, packet)
        assert read(a) == read(b) == {'id': 'fixed'}
        assert read(packet) == {'means': []}
    assert seen == [[(commit, loc['path']) for loc in (a,b,packet)]] * 2


def test_saved_route_checks_can_be_limited_to_the_published_candidates(monkeypatch):
    comp = C.Completion.__new__(C.Completion)
    candidates = [dict(method='PR_DF', configuration_id=cid, ready=True) for cid in ('existing', 'arriving')]
    context = dict(candidates=candidates)
    routes = {'PR_DF': [dict(kind='fixture', configuration_ids=['existing', 'arriving'])]}
    checked = []

    def supports(rule, cid, reader):
        checked.append(cid)
        return True

    monkeypatch.setattr(O, 'route_supports_configuration', supports)
    assert comp.install_saved_routes(context, routes, only_configurations={('PR_DF', 'arriving')}) == routes
    assert checked == ['arriving']
    checked.clear()
    assert comp.install_saved_routes(context, routes) == routes
    assert checked == ['existing', 'arriving']


def test_df_route_reuses_checked_configuration_and_still_checks_mapper_source(tmp_path, monkeypatch):
    comp = C.Completion.__new__(C.Completion)
    comp.path = lambda _: tmp_path
    comp.settings = {'df_max_width_source': 'fixed-mapper'}
    configuration = dict(commit='a'*40, path='CONFIGURATION.json')
    checked = dict(spec=dict(schedule_adapter='A_PR_DF_REQUESTED_MAX_WIDTH_V1', A_release='fixed-mapper'))
    packet = dict(commit='a'*40, path='SIGNAL.json')
    binding = dict(binding_id='binding', total_configuration_id='total')
    view_commits = {tmp_path: 'view-head'}
    monkeypatch.setattr(C, 'value', lambda _: checked)
    expected = comp.common_route('PR_DF', 'fixed', configuration, packet, binding, view_commits=view_commits)

    def unexpected_read(_):
        pytest.fail('Route construction reopened the already checked fixed configuration')

    monkeypatch.setattr(C, 'value', unexpected_read)
    assert comp.common_route('PR_DF', 'fixed', configuration, packet, binding,
                             view_commits=view_commits, checked_configuration=checked) == expected
    comp.settings['df_max_width_source'] = 'different-mapper'
    with pytest.raises(C.Held, match='MAX_WIDTH_SOURCE_NOT_SELECTED'):
        comp.common_route('PR_DF', 'fixed', configuration, packet, binding,
                          view_commits=view_commits, checked_configuration=checked)


def test_df_metadata_prefers_completed_signals_over_new_plans():
    comp = C.Completion.__new__(C.Completion)
    comp.df_metadata_condition = threading.Condition()
    comp.df_metadata_lane = SimpleNamespace(window=1, observe=lambda *args, **kwargs: None)
    comp.df_metadata_limit = 1
    comp.df_metadata_active = 0
    comp.df_metadata_active_plans = 0
    comp.df_metadata_waiting_for_delivery = 0
    comp.df_metadata_waiting_for_plans = 0
    comp.df_metadata_last_delivery = False
    comp.log = lambda **_: None
    order = []
    def read(stage, *, delivery):
        with comp._df_metadata_slot(stage, delivery=delivery):
            order.append(stage)
    with ThreadPoolExecutor(max_workers=2) as pool:
        with comp._df_metadata_slot('owner', delivery=False):
            future_plan = pool.submit(read, 'plan', delivery=False)
            future_stage = pool.submit(read, 'delivery', delivery=True)
            with comp.df_metadata_condition:
                assert comp.df_metadata_condition.wait_for(
                    lambda: comp.df_metadata_waiting_for_delivery == 1, timeout=3)
            assert not order
        future_plan.result(3)
        future_stage.result(3)
    assert order == ['delivery', 'plan']


def test_df_metadata_keeps_a_slot_for_a_waiting_plan():
    comp = C.Completion.__new__(C.Completion)
    comp.df_metadata_condition = threading.Condition()
    comp.df_metadata_lane = SimpleNamespace(window=2, observe=lambda *args, **kwargs: None)
    comp.df_metadata_limit = 2
    comp.df_metadata_active = 0
    comp.df_metadata_active_plans = 0
    comp.df_metadata_waiting_for_delivery = 0
    comp.df_metadata_waiting_for_plans = 0
    comp.df_metadata_last_delivery = False
    comp.log = lambda **_: None
    order = []
    enter = threading.Event()
    release = threading.Event()

    def worker(stage, delivery):
        with comp._df_metadata_slot(stage, delivery=delivery):
            order.append(stage)
            if stage == 'plan':
                enter.set()
                assert release.wait(4)

    with ThreadPoolExecutor(max_workers=2) as pool:
        with comp._df_metadata_slot('delivery-a', delivery=True):
            with comp._df_metadata_slot('delivery-b', delivery=True):
                late_delivery = pool.submit(worker, 'delivery-c', True)
                plan = pool.submit(worker, 'plan', False)
                with comp.df_metadata_condition:
                    assert comp.df_metadata_condition.wait_for(
                        lambda: comp.df_metadata_waiting_for_plans == comp.df_metadata_waiting_for_delivery == 1,
                        timeout=4)
            try:
                assert enter.wait(4)
                assert order == ['plan']
            finally:
                release.set()
        plan.result(4)
        late_delivery.result(4)
    assert order == ['plan', 'delivery-c']


def test_pbs_df_metadata_uses_released_service_with_the_original_input_root(tmp_path):
    comp = C.Completion.__new__(C.Completion)
    comp.settings = {}
    calls = {}
    comp.call = lambda cmd, directory, stage, output, **options: calls.update({stage: cmd})
    fixed = tmp_path/'fixed'
    comp.directory = fixed/'completion'
    service = tmp_path/'release'/'scripts'/'pr_candidate_services.py'
    with patch.object(C, 'ROOT', fixed), patch.object(C, 'PBS_METADATA_ENTRY', service):
        for mode in (*C.DF_METADATA_SERVICES, 'intake'):
            comp.service(mode, dict(directory='candidate/carrier',method='PR_DF'), fixed/'candidate', python='python')
    for mode in (*C.DF_METADATA_SERVICES, 'intake'):
        cmd = calls[mode]
        assert cmd[2] == '-c'
        assert cmd[4:7] == [str(fixed), str(service), mode]


@pytest.mark.parametrize('separate_view', [False, True])
def test_prdf_candidate_service_reuses_binding_in_fixed_intake(tmp_path, monkeypatch, separate_view):
    script = ROOT/'scripts/pr_candidate_services.py'
    spec = importlib.util.spec_from_file_location('_candidate_intake_fixture', script)
    service = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(service)
    view = tmp_path/'outer'
    inner = tmp_path/'inner' if separate_view else view
    configuration = dict(commit='a'*40, path='CONFIGURATION.json')
    packet = dict(commit='b'*40, path='SIGNAL.json')
    config = {'id':'configuration'}
    request, result = tmp_path/'request.json', tmp_path/'outcome.json'
    request.write_text(json.dumps(dict(method='PR_DF', view=str(view), configuration=configuration, packet=packet)))
    calls, checked = [], []

    def create(root, original, *, original_source):
        calls.append(root)
        assert original == config and original_source == configuration
        return dict(id='binding', total_configuration={'id':'total'})

    bridge = SimpleNamespace(create=create)

    def metadata(case):
        assert case['signal_packet'] == packet and case['binding_id'] == 'binding'
        for _ in range(2):
            assert bridge.create(inner, config, original_source=case['configuration'])['id'] == 'binding'

    pinned = SimpleNamespace(load_prdf_route=lambda *args:(SimpleNamespace(U=SimpleNamespace(
        ROOT=inner, T=bridge, metadata=metadata)), None))
    monkeypatch.setattr(sys, 'argv', [str(script),'intake','--input',str(request),'--output',str(result)])
    monkeypatch.setattr(sys, 'path', sys.path.copy())
    monkeypatch.setenv('RPE_PREPARATION_PATH_MAP', '{}')
    monkeypatch.setattr(service, 'module', lambda *args:pinned)
    monkeypatch.setattr(service, 'max_width_api', lambda:SimpleNamespace(selected=lambda _:False))
    monkeypatch.setattr(service, 'read', lambda _:config)
    monkeypatch.setattr(service, 'expose_intake_objects', lambda:None)
    monkeypatch.setattr(service, 'check_intake_inputs', lambda root, inputs:checked.append((root,inputs)))
    service.main()
    roots = [view,inner] if separate_view else [view]
    assert calls == roots
    assert checked == [(root,(configuration,packet)) for root in roots]
    assert json.loads(result.read_bytes())['binding_id'] == 'binding'


def test_held_quote_does_not_hold_global_lock_and_is_candidate_local(tmp_path):
    c=object.__new__(C.Completion);c.lock=threading.RLock()
    a={'key':'a','status':'HELD_WITH_REASON'}; b={'key':'b','status':'HELD_WITH_REASON'}
    c.state={'records':{'a':a,'b':b}};c.price_registry_digest=lambda:'fixed'
    c.save_record=lambda record:None
    entered=threading.Event();resume=threading.Event()
    def refresh(record,**kwargs):
        entered.set();assert resume.wait(5)
        raise ValueError('fixture quote failed')
    c.refresh_price_hold=refresh
    def run():
        with c.lock:c._refresh_held_candidate(a)
    thread=threading.Thread(target=run);thread.start()
    try:
        assert entered.wait(5)
        assert c.lock.acquire(timeout=1)
        try:b['status']='READY_FOR_SEARCH'
        finally:c.lock.release()
    finally:
        resume.set();thread.join(5)
    assert not thread.is_alive()
    assert a['status']=='HELD_WITH_REASON' and a['metadata_refresh_error']=='fixture quote failed'
    assert b['status']=='READY_FOR_SEARCH'


def test_parallel_startup_quote_refresh_preserves_scope_and_record_fence():
    c=object.__new__(C.Completion);c.lock=threading.RLock()
    c.settings={'exploratory_cost':True}
    c.state={'records':{k:dict(key=k, status='READY_FOR_SEARCH', prices=None,
                             configuration_id=k) for k in ('one','two','outside')}}
    c.ingest_price_results=lambda:None
    c.price_registry_digest=lambda:'fixed'
    saved=[];c.save_record=lambda record:saved.append(record['key'])
    simultaneous=threading.Barrier(2)
    def refresh(record, **kwargs):
        assert record['key'] in ('one','two')
        simultaneous.wait(timeout=3)
        if record['key']=='two':
            # Another owner changed this record while its quote was in flight.
            with c.lock:c.state['records']['two']['reason']='changed'
        record['prices']=[1]
        return record
    c.refresh_price_hold=refresh
    c.refresh_exploratory_prices(selected_keys={'one'},configuration_ids={'two'},workers=2)
    assert c.state['records']['one']['prices']==[1]
    assert c.state['records']['two']['prices'] is None
    assert c.state['records']['two']['reason']=='changed'
    assert c.state['records']['outside']['prices'] is None
    assert saved==['one']
    c.refresh_exploratory_prices(workers=2,stop_requested=lambda:True)
    assert saved==['one']


def test_fixed_schedule_keys_cache_returns_independent_list():
    loc={'commit':'a'*40,'path':'fixture.json'}
    C._fixed_json_locator.cache_clear()
    try:
        with patch.object(O,'schedule_keys',return_value=['fixed-key']) as compute:
            keys=C.fixed_schedule_keys(loc,{});keys.append('mutation')
            assert C.fixed_schedule_keys(loc,{})==['fixed-key']
            assert compute.call_count==1
    finally:C._fixed_json_locator.cache_clear()


def test_shortlist_quote_cannot_overwrite_concurrent_record_change(tmp_path):
    c=C.Completion.__new__(C.Completion);c.directory=tmp_path;c.settings={'exploratory_cost':True};c.lock=threading.RLock()
    c.state_path=tmp_path/'STATE.json';(tmp_path/'candidate').mkdir()
    record=dict(key='candidate',configuration_id='candidate',method='PR_DF',status='READY_FOR_SEARCH',prices=None,
                request={},configuration={'fixed':True},directory='candidate',signal={'saved':True},intake={'binding':'fixed'})
    c.state={'records':{'candidate':record}}
    c.stage_executor=SimpleNamespace(executor=SimpleNamespace(store=SimpleNamespace(row=lambda _:None)))
    def quote(*_):
        with c.lock:record['status']='HELD_WITH_REASON'
        return {'complete':True}
    def refresh(work,**kwargs):
        assert work is not record
        work['prices']=[1]
    with patch.object(C,'ROOT',tmp_path),patch.object(C,'value',return_value={}), \
         patch.object(c,'price_registry_digest',return_value='fixed'),patch.object(c,'df_price_evidence_snapshot',return_value='fixed'), \
         patch.object(c,'initial_quote',side_effect=quote),patch.object(c,'refresh_price_hold',side_effect=refresh),patch.object(c,'save_record') as save:
        c.prepare_shortlist_prices({'candidate'},stop_requested=lambda:False)
    assert record['status']=='HELD_WITH_REASON' and record['prices'] is None
    save.assert_not_called()


def test_record_journal_checkpoints_when_large(tmp_path):
    c=object.__new__(C.Completion);c.state_path=tmp_path/'STATE.json';c.lock=threading.RLock()
    record={'key':'one','status':'READY'};c.state={'records':{'one':record}};c.save()
    record['synthetic']='x'*(1024**2+1)
    c.save_record(record)
    journal=tmp_path/'STATE_DELTAS.jsonl'
    assert journal.read_bytes()==b''
    assert C.read_completion_state(c.state_path)==c.state


def test_shortlist_and_exploratory_refresh_share_candidate_owner(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    c=C.Completion.__new__(C.Completion);c.directory=tmp_path;c.settings={'exploratory_cost':True}
    c.lock=threading.RLock();c.state_path=tmp_path/'STATE.json';(tmp_path/'candidate').mkdir()
    record=dict(key='candidate',configuration_id='candidate',method='PR_DF',status='READY_FOR_SEARCH',prices=None,
                request={},configuration={'fixed':True},directory='candidate',signal={'saved':True},intake={'binding':'fixed'})
    c.state={'records':{'candidate':record}};c.save()
    c.stage_executor=SimpleNamespace(executor=SimpleNamespace(store=SimpleNamespace(row=lambda _:None)))
    entered=threading.Event();resume=threading.Event();ready=[]
    def refresh(work,**kwargs):
        work['prices']=[1];work['new_metadata']={'fixture':True}
        entered.set();assert resume.wait(5)
        return work
    with patch.object(C,'ROOT',tmp_path),patch.object(C,'value',return_value={}), \
         patch.object(c,'price_registry_digest',return_value='fixed'),patch.object(c,'df_price_evidence_snapshot',return_value='fixed'), \
         patch.object(c,'initial_quote',return_value={'complete':True}) as quote, \
         patch.object(c,'refresh_price_hold',side_effect=refresh) as refresh_call, ThreadPoolExecutor(max_workers=1) as pool:
        future=pool.submit(c.prepare_shortlist_prices,{'candidate'},stop_requested=lambda:False,on_ready=ready.append)
        try:
            assert entered.wait(5)
            # Full checkpoint and competing lanes must see the committed
            # record, not the private in-progress metadata.
            c.save()
            assert C.read_completion_state(c.state_path)['records']['candidate']['prices'] is None
            with c.lock:assert c._refresh_held_candidate(record) is record
            c.prepare_shortlist_prices({'candidate'},stop_requested=lambda:False)
            assert refresh_call.call_count==quote.call_count==1
        finally:resume.set()
        future.result(timeout=5)
    assert record['prices']==[1] and ready[0]['prices']==[1]
    assert not c._active_price_refresh
    assert C.read_completion_state(c.state_path)==c.state


def test_record_delta_encodes_large_payload_once(tmp_path):
    c=C.Completion.__new__(C.Completion);c.state_path=tmp_path/'STATE.json';c.lock=threading.RLock()
    record={'key':'候補"\\\n','status':'READY'};c.state={'records':{record['key']:record}};c.save()
    record['payload']={'text':'日本語\n"\\','rows':list(range(1000))}
    with patch.object(C.json,'dumps',wraps=json.dumps) as encode:
        c.save_record(record)
        assert encode.call_count==2
        assert encode.call_args_list[0].args[0] is record
        assert encode.call_args_list[1].args[0]=={'seq':1,'key':record['key']}
    assert C.read_completion_state(c.state_path)==c.state
    journal=c.state_path.with_name('STATE_DELTAS.jsonl')
    assert json.loads(journal.read_text())=={'seq':1,'key':record['key'],'record':record}
