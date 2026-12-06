"""Synthetic saved-quote recovery; no H4 worker/science."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path
import json
import subprocess
import sys
import tempfile
import threading
import unittest
import importlib.util
from types import SimpleNamespace
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from trottertracks import rpe_method_optimizer as O

class SavedQuotes(unittest.TestCase):
    def test_own_configuration_and_all_saved_totals_required(self):
        for bad in(None,'total','identity','partial_axes','conflict'):
            with self.subTest(bad=bad):
                config=dict(id='ARTIFICIAL_VARIANT',spec=dict(kappa='17'))
                c=dict(name='own',family='PR',method='PR_PAULI',key=dict(L_D=5),configuration_id=config['id'],
                    generated=False,caps=[None]*13,prices=None,price_status='CONFLICTING_SAVED_UNIT_PRICES'if bad=='conflict'else'NO_SAVED_26_AXIS_PRICE',needs=['PRICE_26AXIS'],ready=False)
                p=dict(configuration_id=config['id'],configuration_source={'commit':'fixed','path':'own.json'},price_axes=[],N_X=[2]*13,N_Y=[3]*13,conditional_cost=130 if bad!='total'else 131)
                problem=dict(price_rules=dict(policy='MODEL',implementation_source='fixed'))
                def quotes(root,pr,request,output):
                    req=json.loads(request.read_text());items=[]
                    for item in req['items']:
                        self.assertEqual(item['configuration'],config)
                        rows=[dict(m=m,axis=a,unit_price_RZ=2,classification='MODEL_REFERENCE')for m in range(13)for a in O.AXES]
                        if bad=='partial_axes':rows.pop()
                        items.append(dict(item_id='own',registry='PAULI_LD5',configuration_id='OTHER'if bad=='identity'else config['id'],complete=True,status='QUOTED',rows=rows))
                    output.write_text(json.dumps(dict(registry={'PAULI_LD5':dict(configuration_id='ARTIFICIAL_BASE')},items=items)))
                with patch.object(O.Reader,'read',return_value=config),patch.object(O,'run_quotes',side_effect=quotes):
                    if bad=='identity':
                        with self.assertRaisesRegex(ValueError,'ANOTHER_CONFIGURATION'):O.quote_prices(ROOT,problem,[c],dict(candidates=[p]))
                    else:
                        O.quote_prices(ROOT,problem,[c],dict(candidates=[p]))
                        self.assertEqual(c['ready'],bad is None)
                        self.assertEqual(c['prices']is not None,bad is None)

    def test_df_inventory_rejects_pauli_envelopes_before_fixed_validator(self):
        spec=importlib.util.spec_from_file_location('_typed_df_service',ROOT/'scripts/pr_candidate_services.py')
        service=importlib.util.module_from_spec(spec);spec.loader.exec_module(service)
        source=dict(commit='1'*40,path='saved-packet.json')
        def forbidden():
            raise AssertionError('A wrong-method packet reached DF validation')
        for packet in (dict(packets=[dict(rounds=[])]),
                       dict(method='PR_PAULI',configuration_source={},means=[]),
                       dict(schema='PAULI_SIGNAL_PACKET_V1',configuration_source={},means=[]),
                       dict(configuration_source={},means=[None])):
            with self.subTest(packet=packet),tempfile.TemporaryDirectory() as cache:
                entry=SimpleNamespace(reader=SimpleNamespace(read=lambda loc:packet),saved_index=forbidden)
                with self.assertRaisesRegex(ValueError,'DF_SAVED_BUNDLE_EXPECTED'):
                    service.validated_packet_index(entry,source,cache,'fixed')
                self.assertEqual(list(Path(cache).iterdir()),[])
        entry=SimpleNamespace(reader=SimpleNamespace(read=lambda loc:dict(
            configuration_source=source,means=[dict(source=source)])),saved_index=lambda:{'physical':'original'})
        self.assertEqual(service.validated_packet_index(entry,source,None,'fixed'),{'physical':'original'})

    def test_warm_df_packet_index_requires_the_observed_blob_and_scope(self):
        spec = importlib.util.spec_from_file_location('_batch_df_packet_service', ROOT/'scripts/pr_candidate_services.py')
        service = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(service)
        source = dict(commit='1'*40, path='packet.json')
        packet = dict(configuration_source=source, means=[dict(source=source)])
        with tempfile.TemporaryDirectory() as cache:
            entry = SimpleNamespace(reader=SimpleNamespace(), saved_index=lambda:{'physical':'first'})
            with patch.object(entry.reader, 'read', create=True, return_value=packet) as reader:
                self.assertEqual(service.validated_packet_index(entry, source, cache, 'scope', packet_blob='a'*40),
                                 {'physical':'first'})
                reader.assert_called_once_with(source)
                reader.reset_mock()
                self.assertEqual(service.validated_packet_index(entry, source, cache, 'scope', packet_blob='a'*40),
                                 {'physical':'first'})
                reader.assert_not_called()
            with patch.object(entry.reader, 'read', create=True, side_effect=FileNotFoundError):
                with self.assertRaises(FileNotFoundError):
                    service.validated_packet_index(entry, source, cache, 'scope')
            with patch.object(entry.reader, 'read', create=True, return_value=packet):
                entry.saved_index = lambda:{'physical':'changed'}
                self.assertEqual(service.validated_packet_index(entry, source, cache, 'scope', packet_blob='b'*40),
                                 {'physical':'changed'})
                self.assertEqual(service.validated_packet_index(entry, source, cache, 'new-scope', packet_blob='b'*40),
                                 {'physical':'changed'})

    def test_df_plan_reuses_warm_packet_after_an_unrelated_service_edit(self):
        script = ROOT / 'scripts/pr_candidate_services.py'
        spec = importlib.util.spec_from_file_location('_stable_df_packet_scope', script)
        service = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(service)
        text = script.read_text()
        source = dict(commit='1'*40, path='saved-packet.json')
        packet = dict(configuration_source=source, means=[dict(source=source)])
        item = dict(source=source, packet=source, m=0)
        provider = SimpleNamespace(saved_h4_reference=lambda *_: None)
        runtime = SimpleNamespace(jobs=lambda _: [dict(m=0)], provider=provider,
                                  common=SimpleNamespace(SavedArtifacts=lambda _: None))
        entry = SimpleNamespace(info={'binding': 'fixed'}, saved=[source], runtime=runtime,
                                _support=lambda _: [], physical_key=lambda _: 'physical',
                                reader=SimpleNamespace(read=lambda _: packet),
                                saved_index=lambda: {'physical': item})

        with tempfile.TemporaryDirectory() as directory:
            caller = Path(directory) / script.name
            cache = Path(directory) / 'index'
            config = dict(spec={})
            with (patch.object(service, '__file__', str(caller)),
                  patch.object(service, '_make_df_validation_entry', return_value=entry),
                  patch.object(service, 'max_width_api', return_value=SimpleNamespace(selected=lambda _: False)),
                  patch.object(service.subprocess, 'run', return_value=SimpleNamespace(returncode=0)),
                  patch.object(service.subprocess, 'check_output', return_value='a'*40),
                  patch.object(service, 'saved_packet_blobs', return_value={('1'*40, source['path']): 'b'*40}),
                  patch.object(entry.reader, 'read', wraps=entry.reader.read) as read):
                caller.write_text(text)
                service.df_entry(configuration=config, cache_dir=cache)
                self.assertEqual(entry._index, {'physical': item})
                read.assert_called_once_with(source)

                read.reset_mock()
                caller.write_text(text.replace('def main():', 'def main():\n    """Changed CLI documentation."""')
                                  .replace('def _index_packet(', '# Check a saved packet.\ndef _index_packet('))
                service.df_entry(configuration=config, cache_dir=cache)
                self.assertEqual(entry._index, {'physical': item})
                read.assert_not_called()

                caller.write_text(text.replace("'reuse', 'horizon_origin',", "'reuse',"))
                service.df_entry(configuration=config, cache_dir=cache)
                read.assert_called_once_with(source)

                read.reset_mock()
                entry.info = {'binding': 'changed'}
                service.df_entry(configuration=config, cache_dir=cache)
                read.assert_called_once_with(source)

    def test_df_scope_checks_the_selected_release_helper_and_fixed_views(self):
        script = ROOT / 'scripts/pr_candidate_services.py'
        spec = importlib.util.spec_from_file_location('_df_scope_dependencies', script)
        service = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(service)
        entry = SimpleNamespace(info={'binding': 'fixed'})
        descriptor = dict(commit='1'*40, path='df-descriptor.json')
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            caller = root / 'scripts' / script.name
            caller.parent.mkdir()
            caller.write_bytes(script.read_bytes())
            extension = root / 'src/trottertracks/pr_df_descriptor_extension.py'
            extension.parent.mkdir(parents=True)
            extension.write_text('validator = 1\n')
            with (patch.object(service, '__file__', str(caller)),
                  patch.object(service, 'max_width_api', return_value=SimpleNamespace(selected=lambda _: False)),
                  patch.object(service.subprocess, 'run', return_value=SimpleNamespace(returncode=0)) as diff,
                  patch.object(service.subprocess, 'check_output', side_effect=['a'*40, 'b'*40]*3) as head):
                before = service._df_saved_scope(entry, descriptor, {})
                extension.write_text('validator = 2\n')
                self.assertNotEqual(service._df_saved_scope(entry, descriptor, {}), before)
                head.side_effect = ['a'*40, 'c'*40]
                self.assertNotEqual(service._df_saved_scope(entry, descriptor, {})['views'], before['views'])

                diff.return_value.returncode = 1
                self.assertIsNone(service._df_saved_scope(entry, descriptor, {}))
                self.assertIn('scripts/h46_long_time_signal.py', diff.call_args.args[0])

        with (patch.object(service, 'max_width_api', return_value=SimpleNamespace(selected=lambda _: True)),
              patch.object(service.subprocess, 'run', return_value=SimpleNamespace(returncode=0)),
              patch.object(service.subprocess, 'check_output', return_value='a'*40)):
            maximum = service._df_saved_scope(entry, None, {'spec': {'A_release': 'd'*40}})
            self.assertEqual(maximum['mapper'], 'd'*40)
            self.assertIn('src/trottertracks/pr_df_max_width.py', maximum['dependencies'])
            self.assertIn('scripts/h46_new2_core.py', maximum['dependencies'])

    def test_shared_df_packet_proof_keeps_mixed_and_strict_inventories_distinct(self):
        spec = importlib.util.spec_from_file_location('_shared_df_packet_index', ROOT/'scripts/pr_candidate_services.py')
        service = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(service)
        source = dict(commit='1'*40, path='pauli.json')
        packet = dict(method='PR_PAULI', configuration_source={}, means=[])
        reader = SimpleNamespace(read=lambda loc: packet)
        with tempfile.TemporaryDirectory() as cache, patch.object(reader, 'read', wraps=reader.read) as read:
            entry = SimpleNamespace(reader=reader)
            self.assertEqual(service.validated_packet_index(entry, source, cache, 'scope',
                                                           mixed_inventory=True, packet_blob='a'*40), {})
            self.assertEqual(service.validated_packet_index(entry, source, cache, 'scope',
                                                           mixed_inventory=True, packet_blob='a'*40), {})
            read.assert_called_once_with(source)
            with self.assertRaisesRegex(ValueError, 'DF_SAVED_BUNDLE_EXPECTED'):
                service.validated_packet_index(entry, source, cache, 'scope', packet_blob='a'*40)

    def test_df_candidates_share_a_racing_fixed_packet_validation(self):
        try:
            import fcntl
        except ImportError:
            self.skipTest('POSIX file locking')
        spec = importlib.util.spec_from_file_location('_racing_df_packet_index', ROOT/'scripts/pr_candidate_services.py')
        service = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(service)
        source = dict(commit='1'*40, path='packet.json')
        packet = dict(configuration_source=source, means=[dict(source=source)])
        entered, waiting, release = threading.Event(), threading.Event(), threading.Event()
        flock = fcntl.flock
        lock_requests = []
        def track_lock(*args):
            lock_requests.append(True)
            if len(lock_requests) == 2:
                waiting.set()
            return flock(*args)
        def checked():
            entered.set()
            assert release.wait(3)
            return {'physical': 'checked'}
        with tempfile.TemporaryDirectory() as cache, ThreadPoolExecutor(max_workers=2) as pool:
            def submit():
                entry = SimpleNamespace(reader=SimpleNamespace(read=lambda loc: packet), saved_index=checked)
                return service.validated_packet_index(entry, source, cache, 'scope', packet_blob='a'*40)
            with (patch.object(fcntl, 'flock', side_effect=track_lock),
                  patch.object(service, '_index_packet', wraps=service._index_packet) as validate):
                leader = pool.submit(submit)
                try:
                    self.assertTrue(entered.wait(3))
                    follower = pool.submit(submit)
                    self.assertTrue(waiting.wait(3))
                finally:
                    release.set()
                self.assertEqual(leader.result(3), follower.result(3))
                validate.assert_called_once()

    def test_fixed_df_documents_use_one_git_reader_and_keep_canonical_fallback(self):
        spec = importlib.util.spec_from_file_location('_df_batch_documents', ROOT/'scripts/pr_candidate_services.py')
        service = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(service)
        source = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
        path = 'artifacts/validation_manifest.json'
        raw = subprocess.check_output(['git', 'show', source+':'+path], cwd=ROOT)
        fallback = object()
        reader = SimpleNamespace(root=ROOT, document=lambda commit, name: fallback)
        ordinary = reader.document
        with patch.object(service.subprocess, 'Popen', wraps=subprocess.Popen) as publisher:
            with service._batch_fixed_documents(reader):
                self.assertEqual(reader.document(source, path), json.loads(raw))
                reader.document(source, path)['schema'] = 'local annotation'
                self.assertIs(reader.document(source, 'synthetic-missing-document.json'), fallback)
                self.assertEqual(reader.document(source, path), json.loads(raw))
            publisher.assert_called_once()
        self.assertIs(reader.document, ordinary)

    def test_df_intake_reuses_only_exact_fixed_selection_for_the_same_root(self):
        spec = importlib.util.spec_from_file_location('_df_intake_documents', ROOT/'scripts/pr_candidate_services.py')
        service = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(service)
        locator = dict(commit='a'*40, path='config.json', selector=['own'])
        other_locator = dict(locator, selector=['peer'])
        with tempfile.TemporaryDirectory() as cwd:
            root = Path(cwd)
            calls = []

            def ordinary(view, source):
                calls.append((view, source))
                return {'record': ['fixed']}

            api = SimpleNamespace(_selected=ordinary)
            with service.reuse_intake_selection(api, (locator,)):
                api._selected(root, locator)['record'].append('annotation')
                self.assertEqual(api._selected(root, locator), {'record':['fixed']})
                api._selected(root/'other-view', locator)
                api._selected(root, other_locator)
            self.assertIs(api._selected, ordinary)
            self.assertEqual(calls, [(root, locator), (root/'other-view', locator), (root, other_locator)])

    def test_df_metadata_loads_the_existing_candidate_identity_function_once(self):
        from trottertracks import pf_pr_rpe_pipeline as common
        spec = importlib.util.spec_from_file_location('_df_candidate_identity', ROOT/'scripts/pr_candidate_services.py')
        service = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(service)
        source = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
        configuration = dict(spec=dict(A_release=source))
        candidate = dict(system='H4', method='PR', formula='2nd', prefix=1, T=0.8, q=2, R_outer=3, K=2)
        cases = [candidate, dict(candidate, q=3)]
        ordinary = common.candidate_id
        expected = [ordinary(row) for row in cases]
        maximum = SimpleNamespace(selected=lambda config:True, A=SimpleNamespace(common=common))
        with (patch.object(service, 'max_width_api', return_value=maximum),
              patch.object(service.ast, 'parse', wraps=service.ast.parse) as parse):
            with service._fixed_df_candidate_ids(configuration):
                self.assertEqual([common.candidate_id(row) for row in cases], expected)
                parse.assert_called_once()
            self.assertIs(common.candidate_id, ordinary)
        with (patch.object(service, 'max_width_api', return_value=maximum),
              patch.object(service.subprocess, 'check_output', return_value=b'foreign')):
            with service._fixed_df_candidate_ids(configuration):
                self.assertIs(common.candidate_id, ordinary)

    def test_df_extended_packet_checks_the_reissued_prefix_carrier(self):
        spec = importlib.util.spec_from_file_location('_df_horizon_service', ROOT/'scripts/pr_candidate_services.py')
        service = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(service)
        locator = dict(commit='a'*40, path='bundle.json')
        original = dict(commit='b'*40, path='before.json')
        carrier = dict(commit='c'*40, path='after.json')
        packet = dict(configuration_source=locator, means=[
            dict(m=m, source=carrier, horizon_origin=original) for m in range(13)])
        packet['means'].append(dict(m=13, source=carrier))
        records = {
            'bundle.json': packet,
            'before.json': dict(signal=1, B_configuration_id='before'),
            'after.json': dict(signal=1, B_configuration_id='after', horizon_origin=original),
        }
        reader = SimpleNamespace(read=lambda loc: records[loc['path']])

        def saved_index():
            self.assertTrue(all('horizon_origin' not in row for row in reader.read(locator)['means']))
            return {'physical': 'checked'}

        entry = SimpleNamespace(reader=reader, saved_index=saved_index)
        self.assertEqual(service.validated_packet_index(entry, locator, None, None), {'physical': 'checked'})
        self.assertIn('horizon_origin', reader.read(locator)['means'][0])
        records['after.json']['signal'] = 2
        with self.assertRaisesRegex(ValueError, 'Reissued DF carrier differs'):
            service.validated_packet_index(entry, locator, None, None)

    def test_df_obtained_round_preserves_exact_later_saved_carrier(self):
        spec = importlib.util.spec_from_file_location('_df_stage_service', ROOT/'scripts/pr_candidate_services.py')
        service = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(service)

        def loc(path):
            return dict(commit='a'*40, path=path)

        config = dict(id='canonical', spec=dict(M=13))
        reference = loc('reference')
        obtained, saved = loc('obtained'), loc('saved')
        prior = dict(m=13, decision='REQUEST', physical_key='physical', job=dict(B_configuration_id='canonical'),
                     request=dict(reference=dict(source=reference)))
        frozen = dict(configuration=loc('configuration'),
                      plan=dict(configuration_id='canonical', terminal_reference=reference, rounds=[prior]))
        current = dict(configuration_id='canonical', terminal_reference=reference,
                       rounds=[dict(m=13, decision='REUSE', physical_key='physical', saved=dict(source=saved))])
        record = dict(key='physical', B_configuration_id='canonical', reference_source=reference, signal={'raw': 0.5})
        values = {'request': frozen, 'configuration': config, 'obtained': record,
                  'saved': dict(record, B_configuration_id='other-declaration')}
        calls = []

        def check_record(record, job):
            self.assertEqual(record['B_configuration_id'], job['B_configuration_id'])

        def stage(configuration, output, *, obtained):
            calls.append(obtained)
            return dict(status='CARRIERS_READY')

        entry = SimpleNamespace(reader=SimpleNamespace(read=lambda ref: values[ref['path']]),
                                plan=lambda _: current, physical_key=lambda value: value['key'],
                                _check_record=check_record, stage=stage)
        result = service.stage_df_signals(entry, config, None, {13: obtained}, loc('request'))
        self.assertEqual(calls, [{}])
        self.assertEqual(result['exact_obtained_duplicates'],
                         [dict(m=13, obtained=obtained, saved=saved, physical_key='physical')])

        values['saved']['signal'] = {'raw': 0.5000000000000001}
        with self.assertRaisesRegex(ValueError, 'DF_OBTAINED_SIGNAL_CONFLICT.*signal'):
            service.stage_df_signals(entry, config, None, {13: obtained}, loc('request'))
        prior['decision'] = 'REUSE'
        with self.assertRaisesRegex(ValueError, 'Unexpected obtained DF round'):
            service.stage_df_signals(entry, config, None, {13: obtained}, loc('request'))
        self.assertEqual(calls, [{}])

    def test_df_horizon_repair_keeps_all_parent_origins_and_the_saved_terminal(self):
        spec = importlib.util.spec_from_file_location('_df_prefix_service', ROOT/'scripts/pr_candidate_services.py')
        service = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(service)

        def source(path):
            return dict(commit='a'*40, path=path)

        parent = {m: (source(f'parent-{m}'), dict(key=str(m), signal=m)) for m in range(13)}
        child = {m: (source(f'child-{m}'), dict(record)) for m, (_, record) in parent.items()}
        child[13] = (source('child-13'), dict(key='13', signal=13))
        config = dict(id='M13')
        plan = dict(counts={'REUSE': 0, 'REQUEST': 14, 'UNSUPPORTED': 0},
                    rounds=[dict(m=m, decision='REQUEST', physical_key=str(m)) for m in range(14)])
        values = {loc['path']: record for loc, record in (*parent.values(), *child.values())}
        values.update(packet=dict(target='same'), configuration=config)
        staged = {}

        def stage(configuration, output, *, obtained):
            self.assertFalse(obtained)
            for row in entry.plan(configuration)['rounds']:
                self.assertEqual(row['decision'], 'REUSE')
                original = row['saved']['source']
                staged[row['m']] = entry.reader.read(original)
            return dict(status='CARRIERS_READY')

        entry = SimpleNamespace(reader=SimpleNamespace(read=lambda loc: values[loc['path']]),
                                plan=lambda _: deepcopy(plan), physical_key=lambda record: record['key'],
                                stage=stage)
        with patch.object(service, 'checked_df_horizon_parent', return_value=(dict(target='same'), parent)), \
             patch.object(service, 'checked_df_packet_records', return_value=child):
            result = service.stage_df_horizon(entry, config, None, {}, None, {}, saved_child=source('packet'))
            self.assertEqual(result['status'], 'CARRIERS_READY')
            self.assertEqual([staged[m]['horizon_origin'] for m in parent], [parent[m][0] for m in parent])
            self.assertEqual(staged[13], child[13][1])
            for m, record in staged.items():
                values[f'staged-{m}'] = record
            entry.assemble = lambda *args: dict(target='same', means=[
                dict(m=m, source=source(f'staged-{m}')) for m in range(14)])
            packet = service.assemble_df_horizon(entry, source('configuration'), {}, {})
            self.assertEqual([mean['horizon_origin'] for mean in packet['means'][:13]],
                             [parent[m][0] for m in parent])
            self.assertNotIn('horizon_origin', packet['means'][13])
            values['staged-0']['horizon_origin'] = child[0][0]
            with self.assertRaisesRegex(ValueError, 'carrier differs from its declared parent at m=0'):
                service.assemble_df_horizon(entry, source('configuration'), {}, {})

    def test_df_alias_reuses_only_strictly_matching_scientific_records(self):
        spec=importlib.util.spec_from_file_location('_scoped_df_service',ROOT/'scripts/pr_candidate_services.py')
        service=importlib.util.module_from_spec(spec);spec.loader.exec_module(service)
        base=dict(B_configuration_id='A',B_candidate_id='A0',B_identity={'kappa':1},
                  B_law_binding={'configuration_id':'A'},signal={'raw':{'real':0.5}},
                  numerical={'gate_pass':True},reference_source={'commit':'fixed'})
        alias=dict(base,B_configuration_id='B',B_candidate_id='B0',B_identity={'kappa':2},
                   B_law_binding={'configuration_id':'B'},reuse={'source':'A'})

        for field, changed in ((None,None),('signal',{'raw':{'real':0.6}}),
                               ('numerical',{'gate_pass':False}),('reference_source',{'commit':'other'})):
            with self.subTest(field=field):
                docs={'a':base,'b':alias if field is None else dict(alias,**{field:changed})}
                calls=[]
                class Entry:
                    saved=['packet1','packet2']
                    _index=None
                    runtime=SimpleNamespace(jobs=lambda configuration:[dict(key=key,m=m)
                                             for m,key in enumerate(configuration)])
                    reader=SimpleNamespace(read=lambda loc: dict(configuration_source={},means=[])
                        if loc in ('packet1','packet2') else docs[loc])

                    def physical_key(self,job):return job['key']

                    def saved_index(self):
                        calls.append(self.saved[0])
                        return {'own':{'source':'a'},'shared':{'source':'a' if self.saved[0]=='packet1' else 'b'}}

                    def plan(self,configuration):
                        rows=[dict(m=m,decision='REUSE',saved=self._index[key]) if key in self._index
                              else dict(m=m,decision='REQUEST',request={'fixture':True})
                              for m,key in enumerate(configuration)]
                        return dict(rounds=rows,counts={'REUSE':sum(r['decision']=='REUSE' for r in rows),
                                                       'REQUEST':sum(r['decision']=='REQUEST' for r in rows),'UNSUPPORTED':0})

                entry=Entry()
                configuration=['own','shared','unobserved']
                conflicts=service.scope_df_saved_index(entry,configuration)
                self.assertEqual(entry.saved,['packet1','packet2'])
                self.assertEqual(entry._checked_packet_selection,['packet1','packet2'])
                self.assertEqual(calls,['packet1','packet2'])
                self.assertEqual(entry._index['own'],{'source':'a'})
                with tempfile.TemporaryDirectory() as tmp, patch.object(
                        service, 'saved_packet_blobs',
                        side_effect=lambda reader, sources: {(s['commit'], s['path']): 'a'*40 for s in sources}):
                    def locator(path):
                        return dict(commit='1'*40,path=path)

                    class FixedEntry(Entry):
                        def saved_index(self):
                            name=self.saved[0]['path']
                            calls.append(name)
                            return {'own':{'source':'a'},'shared':{'source':'a' if name=='packet1' else 'b'}}

                    cached=FixedEntry()
                    cached.reader=SimpleNamespace(read=lambda loc: docs[loc] if isinstance(loc,str) else
                        dict(configuration_source=locator('configuration'),means=[dict(source=locator('raw'))]))
                    cached.saved=[locator('packet1')]
                    calls.clear()
                    self.assertFalse(service.scope_df_saved_index(cached,configuration,cache_dir=tmp,scope='fixed'))
                    cached.saved.append(locator('packet2'))
                    self.assertEqual(service.scope_df_saved_index(cached,configuration,cache_dir=tmp,scope='fixed'),conflicts)
                    self.assertEqual(cached._index,entry._index)
                    self.assertEqual(calls,['packet1','packet2'])
                    self.assertEqual(service.scope_df_saved_index(cached,configuration,cache_dir=tmp,scope='fixed'),conflicts)
                    self.assertEqual(calls,['packet1','packet2'])
                    service.scope_df_saved_index(cached,configuration,cache_dir=tmp,scope='changed-descriptor')
                    self.assertEqual(calls,['packet1','packet2','packet1','packet2'])
                if field is None:
                    self.assertFalse(conflicts)
                    self.assertEqual(entry._index['shared'],{'source':'a'})
                else:
                    self.assertEqual(conflicts,{1:dict(m=1,physical_key='shared',differing_fields=[field],
                                                       sources=[{'source':'a'},{'source':'b'}])})
                    self.assertNotIn('shared',entry._index)
                    service.bind_df_conflicts(entry,conflicts)
                    plan=entry.plan(configuration)
                    self.assertEqual([r['decision'] for r in plan['rounds']],['REUSE','UNSUPPORTED','REQUEST'])
                    self.assertNotIn('request',plan['rounds'][1])
                    self.assertEqual(plan['counts'],{'REUSE':1,'UNSUPPORTED':1,'REQUEST':1})
                    self.assertEqual(plan['saved_signal_conflicts'],[conflicts[1]])
                    unrelated = Entry()
                    self.assertFalse(service.scope_df_saved_index(unrelated,['unobserved']))
                    self.assertEqual(unrelated._checked_packet_selection, [])


if __name__=='__main__':unittest.main(verbosity=2)


def test_registry_hint_avoids_probe_and_reconciles_with_fixed_quote(tmp_path):
    """Only the fixed D2 entry decides availability/price, including stale hints."""
    config=dict(id='OWN',spec={})
    registry={'PAULI_LD5':{'configuration_id':'BASE'}}
    for wrong in (False,True):
        d=tmp_path/str(wrong);d.mkdir()
        f=d/'registry.json';f.write_text(json.dumps({'entries':[
            {'name':'PAULI_LD5' if not wrong else 'OLD_NAME',
             'configuration_source':{'commit':'fixed','path':'base.json'}}]}))
        pr=dict(policy='MODEL',implementation_source='fixed',view=str(d),registry_file=str(f))
        target=dict(name='own',family='PR',method='PR_PAULI',key=dict(L_D=5),
                    configuration_id='OWN',generated=True,generated_configuration=config,
                    needs=['PRICE_AXES'],prices=None,ready=False)
        calls=[]
        def quotes(root,pr,request,output):
            req=json.loads(request.read_text());calls.append(req)
            rows=[dict(m=0,axis=a,unit_price_RZ=2,classification='MODEL_REFERENCE') for a in O.AXES]
            output.write_text(json.dumps(dict(registry=registry,items=[
                dict(item_id=item['item_id'],registry=item['registry'],configuration_id='OWN',
                    status='QUOTED',complete=True,rows=rows) for item in req['items']])))
        with patch.object(O.Reader,'read',return_value={'id':'BASE'}),patch.object(O,'run_quotes',side_effect=quotes):
            O.quote_prices(d,dict(price_rules=pr),[target],dict(candidates=[]))
        assert len(calls)==(3 if wrong else 1)
        assert calls[-1]['items'][0]['registry']=='PAULI_LD5'
        assert target['ready'] and target['prices']==[2,2]


def test_price_registry_batch_reads_unique_git_blobs_and_falls_back(tmp_path):
    reader=O.Reader(tmp_path)
    reader.commit=lambda value:'a'*40
    locators=[dict(commit='fixed',path='one.json',selector=['rows',0]),
              dict(commit='fixed',path='one.json',selector=['rows',1]),
              dict(commit='fixed',path='two.json')]
    blobs=[b'{"rows":[{"id":"A"},{"id":"B"}]}',b'{"id":"C"}']
    raw=b''.join(b'0'*40+b' blob '+str(len(data)).encode()+b'\n'+data+b'\n' for data in blobs)
    with patch('trottertracks.rpe_method_optimizer.subprocess.check_output',return_value=raw) as git:
        assert O._read_price_registry_batch(reader, locators)==[{'id':'A'},{'id':'B'},{'id':'C'}]
        assert git.call_count==1
        assert git.call_args.kwargs['input'].count(b'\n')==2
    with patch('trottertracks.rpe_method_optimizer.subprocess.check_output',return_value=b'missing\n'), \
         patch.object(reader,'read',side_effect=[1,2,3]):
        assert O._read_price_registry_batch(reader, locators)==[1,2,3]
