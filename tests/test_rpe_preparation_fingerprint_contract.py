"""Current host metadata must preserve every declared SOURCE/path/input role."""
from copy import deepcopy
import hashlib
from pathlib import Path
import sys
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'tests')]
import test_rpe_preparation_transport as Fixture
from trottertracks import rpe_preparation_worker as P


class PreparationFingerprintContractTests(unittest.TestCase):
    setUp=Fixture.PreparationTransportTests.setUp
    tearDown=Fixture.PreparationTransportTests.tearDown
    profile=Fixture.PreparationTransportTests.profile
    task=Fixture.PreparationTransportTests.task

    def test_installed_metadata_does_not_substitute_for_required_import(self):
        with self.assertRaisesRegex(ValueError, 'Preparation runtime/package probe failed'):
            P._runtime({'interpreter':sys.executable},
                       {'packages':{'pip':None}, 'imports':['rpe_missing_artificial_provider']})

    def example(self):
        inner=self.root/'inner';inner_source=Fixture.repo(inner)
        config=self.root/'config.json';config.write_text('{"fixed":1}')
        provider=self.root/'provider';provider.mkdir();(provider/'provider.py').write_text('FIXED=1\n')
        data_sha=hashlib.sha256(b'ARTIFICIAL_WORKING_INPUT').hexdigest()
        required_paths={'config':dict(controller_path='/old/config.json',kind='file',sha256=hashlib.sha256(config.read_bytes()).hexdigest()),
            'provider':dict(controller_path='/old/provider',kind='directory',files={'provider.py':hashlib.sha256((provider/'provider.py').read_bytes()).hexdigest()})}
        task=self.task('audit','pass',inputs={'working/request.json':data_sha},
            working_input_hashes=[dict(path='working/request.json',sha256=data_sha)],
            required_views={'inner':dict(source=inner_source,controller_path='/old/inner')},required_paths=required_paths)
        profile=self.profile('server1')
        profile['preparation_sources']={self.source['commit']:str(self.root/'source'),inner_source['commit']:str(inner)}
        profile['preparation_paths']={'config':str(config),'/old/provider':{'path':str(provider)}}
        return task,profile,P.current_preparation_fingerprint(task,profile)

    def test_current_view_working_input_and_private_path_roles_match(self):
        task,profile,fp=self.example()
        self.assertEqual(P.validate_preparation_fingerprint(task,profile,fp),P.preparation_profile_core(P.select_preparation_profile(profile,task)))
        changes=[('required_views',lambda value:value['required_views']['inner']['source']['files'].__setitem__('leaf.py','0'*64)),
            ('working_input_hashes',lambda value:value['working_input_hashes'][0].__setitem__('sha256','0'*64)),
            ('required_paths',lambda value:value['required_paths']['config'].__setitem__('sha256','0'*64)),
            ('runtime_paths file',lambda value:value['runtime_paths']['config'].__setitem__('sha256','0'*64)),
            ('runtime_paths directory',lambda value:value['runtime_paths']['provider']['files'].__setitem__('provider.py','0'*64)),
            ('runtime_paths mapping',lambda value:value['runtime_paths']['provider'].__setitem__('path','/different/provider')),
            ('required source view',lambda value:value['views'].__setitem__('view:inner','/different/source')),
            ('profile role map',lambda value:value['profile']['preparation_paths'].__setitem__('config','/different/config.json'))]
        for label,change in changes:
            with self.subTest(label=label):
                altered=deepcopy(fp);change(altered)
                with self.assertRaises(ValueError):P.validate_preparation_fingerprint(task,profile,altered)
        for key in ['working_input_hashes','required_views','required_paths','runtime_paths']:
            with self.subTest(missing_key=key):
                old=deepcopy(fp);old.pop(key)
                with self.assertRaises(ValueError):P.validate_preparation_fingerprint(task,profile,old)
        self.assertFalse(Path(profile['work_dir']).exists())

    def test_working_input_declaration_cannot_differ_from_task_artifact(self):
        task,profile,fp=self.example()
        task['request']['preparation']['working_input_hashes'][0]['sha256']='0'*64
        task['request_sha256']=P.digest(task['request'])
        fp['request_sha256']=task['request_sha256'];fp['working_input_hashes']=deepcopy(task['request']['preparation']['working_input_hashes'])
        with self.assertRaisesRegex(ValueError,'WORKING input is not bound'):
            P.validate_preparation_fingerprint(task,profile,fp)
        self.assertFalse(Path(profile['work_dir']).exists())

    def test_scoped_signal_needs_the_worker_range_hold_capability(self):
        task = self.task('signal', 'pass')
        profile = self.profile('server1')
        key = 'src/trottertracks/rpe_hchain_preparation_validation.py'
        file = self.root/'source'/key
        file.parent.mkdir(parents=True)
        file.write_text('# synthetic adapter\n')
        sha = hashlib.sha256(file.read_bytes()).hexdigest()
        prep = task['request']['preparation']
        prep.update(provider='HCHAIN_SCOPED', required_adapter_files={key:sha})
        task['request_sha256'] = P.digest(task['request'])
        profile['preparation_adapter_root'] = str(self.root/'source')
        # Use the test's ordinary fixed view. Host readiness must come from
        # the transport probe and cannot be inferred from the profile.
        profile['preparation_adapter_manifest'] = {'commit':self.source['commit'], 'files':{key:sha}}
        facts = P.current_preparation_fingerprint(task, profile)
        self.assertTrue(facts['hchain_signal_range_hold'])
        P.validate_preparation_fingerprint(task, profile, facts)
        facts.pop('hchain_signal_range_hold')
        with self.assertRaisesRegex(ValueError, 'does not preserve H-chain signal range holds'):
            P.validate_preparation_fingerprint(task, profile, facts)

    def test_ambiguous_unowned_history_prefers_immediate_predecessor(self):
        root = str(self.root)
        expected = '0'*64
        def adapter(commit, file_sha):
            return dict(preparation_adapter_root=root,
                        preparation_adapter_manifest=dict(commit=commit*40, files={'used.py':file_sha}))
        older, prior, current = adapter('a', expected), adapter('b', expected), adapter('c', '1'*64)
        profile = dict(self.profile('local'), common_preparation_adapter=current,
                       previous_common_preparation_adapters=[older, prior])
        task = self.task('audit','precedence')
        prep = task['request']['preparation']
        prep.update(provider='HCHAIN_SCOPED', artificial=True, required_adapter_files={'used.py':expected})
        self.assertEqual(P.select_preparation_profile(profile, task)['preparation_adapter_manifest'],
                         prior['preparation_adapter_manifest'])
        # An explicit historical pin still overrides the unowned order.
        prep['required_adapter_commit'] = older['preparation_adapter_manifest']['commit']
        self.assertEqual(P.select_preparation_profile(profile, task)['preparation_adapter_manifest'],
                         older['preparation_adapter_manifest'])

    def test_saved_pass_selects_only_exact_historical_adapter_and_fresh_claim(self):
        from trottertracks.rpe_q3_store import JobStore
        from trottertracks.rpe_optimizer_concurrent import DistributedExecutor
        from trottertracks.rpe_q3_worker import host_fingerprints

        def adapter(name, content):
            root = self.root/name
            manifest = Fixture.repo(root)
            path = root/'adapter.py'
            path.write_text(content)
            manifest['files']['adapter.py'] = hashlib.sha256(path.read_bytes()).hexdigest()
            return dict(preparation_adapter_root=str(root), preparation_adapter_manifest=manifest)
        old, new = adapter('old-adapter','OLD=1'), adapter('new-adapter','NEW=1')
        fixed = dict(preparation_adapter_root=str(self.root/'source'),preparation_adapter_manifest=self.source)
        base = dict(self.profile('local'), common_preparation_stages=['compile','audit'],
                    common_preparation_adapter=old, preparation_profiles=[
                        dict(stage=stage,provider='HCHAIN_SCOPED',source_commit=self.source['commit'],
                             profile=dict(self.profile('local'),**fixed)) for stage in ('compile','audit')])
        prior = deepcopy(base)
        base['common_preparation_adapter'] = new
        base['previous_common_preparation_adapters'] = [old]
        for stage in ('compile','audit'):
            task = self.task(stage,'pass')
            request = task['request']
            prep = request['preparation']
            prep.update(provider='HCHAIN_SCOPED',required_adapter_files={
                'adapter.py':old['preparation_adapter_manifest']['files']['adapter.py']})
            task['request_sha256'] = P.digest(request)
            fp = P.current_preparation_fingerprint(task,prior)
            decision = dict(request_sha256=task['request_sha256'],eligible_host_ids=['local'],
                            host_fingerprints={'local':P.digest(fp)},execution_profiles={'local':fp['profile']})
            record = dict(request=request,decision=decision,reports={'local':fp},failures={})
            proof = P.saved_preparation_adapter_pass(base, record, 'local')
            self.assertIsNotNone(proof)
            ex = object.__new__(DistributedExecutor)
            ex._configured_preparation_profile=lambda host:base
            ex._task_release=lambda request,host:None
            events=[]
            ex.log=lambda **event:events.append(event)
            challenge=ex._pending_preparation_assignment(record,'local')
            self.assertEqual(challenge['prior_preparation_pass'],proof)
            self.assertEqual(challenge['host_execution_profile']['preparation_adapter_root'],old['preparation_adapter_root'])
            self.assertEqual(events[0]['reason'],'EXACT_SAVED_PASS_REQUIRES_CURRENT_FINGERPRINT')
            observed=host_fingerprints(base,[challenge])
            self.assertEqual(observed['readiness_errors'],{})
            current=observed['host_fingerprints'][task['job_id']]
            self.assertEqual(P.validate_preparation_fingerprint(challenge,base,current),current['profile'])
            # Saved PASS alone cannot claim; the ordinary current proof is
            # still required by the real queue transaction.
            store=JobStore(self.root/('queue-'+stage+'.sqlite3'))
            self.assertTrue(store.reserve('PREPARATION:'+stage,task['job_id'],request,1,True,eligibility=decision))
            self.assertEqual(store.claim('local',1,host_fingerprints={}),[])
            row,=store.claim('local',1,host_fingerprints={task['job_id']:current})
            self.assertEqual(row['request'],request)
            owned=dict(task,attempt_id=row['attempt_id'],host_execution_profile=current['profile'],
                       host_execution_profile_sha256=P.digest(current['profile']))
            # Existing assigned replay uses its recorded root/manifest and
            # does not need the new unassigned-request proof.
            self.assertEqual(P.select_preparation_profile(base,owned)['preparation_adapter_root'],old['preparation_adapter_root'])
            for changed in (
                dict(record,decision=dict(decision,eligible_host_ids=[])),
                dict(record,decision=dict(decision,request_sha256='0'*64)),
                dict(record,reports={}),
                dict(record,failures={'local':'Runtime package failure'}),
                dict(record,request=dict(request,request_id='different')),
                dict(record,request=dict(request,preparation=dict(prep,
                    required_adapter_files={'adapter.py':'0'*64}))),
            ):
                self.assertIsNone(P.saved_preparation_adapter_pass(base,changed,'local'))
            self.assertIsNone(P.saved_preparation_adapter_pass(base,record,'foreign'))
            # Exact historical capabilities are eligible for a new probe
            # even when no previous PASS has been saved.
            self.assertEqual(P.current_preparation_fingerprint(task,base)['profile']['preparation_adapter_root'],
                             old['preparation_adapter_root'])
            absent=deepcopy(base)
            absent['previous_common_preparation_adapters'][0]['preparation_adapter_root']=str(self.root/'missing')
            with self.assertRaisesRegex(ValueError,'Historical preparation adapter root missing'):
                P.current_preparation_fingerprint(task,absent)
            mismatched=deepcopy(task)
            mismatched['request']['preparation']['required_adapter_files']={'adapter.py':'0'*64}
            mismatched['request_sha256']=P.digest(mismatched['request'])
            with self.assertRaisesRegex(ValueError,'requested common capability'):
                P.current_preparation_fingerprint(mismatched,base)
            fresh=deepcopy(task)
            fresh['request']['preparation']['required_adapter_files']={
                'adapter.py':new['preparation_adapter_manifest']['files']['adapter.py']}
            fresh['request_sha256']=P.digest(fresh['request'])
            self.assertEqual(P.current_preparation_fingerprint(fresh,base)['profile']['preparation_adapter_root'],
                             new['preparation_adapter_root'])
            # Real source hash changed: the current worker probe must HOLD.
            path=Path(old['preparation_adapter_root'])/'adapter.py'
            path.write_text('STALE=1')
            bad=host_fingerprints(base,[challenge])
            self.assertIn('Preparation adapter SOURCE hash differs',bad['readiness_errors'][task['job_id']])
            self.assertEqual(bad['host_fingerprints'],{})
            path.write_text('OLD=1')
            folder=Path(old['preparation_adapter_root'])
            folder.rename(folder.with_name('missing'))
            try:
                with self.assertRaisesRegex(ValueError,'Historical preparation adapter root missing'):
                    ex._pending_preparation_assignment(record,'local')
            finally:
                folder.with_name('missing').rename(folder)

if __name__=='__main__':unittest.main()
