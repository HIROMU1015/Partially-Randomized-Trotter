"""Fake DF numerical provider only; checks real fork orchestration and resume."""
import ast
from contextlib import redirect_stdout
import importlib.util
import io
import json
import math
import os
from pathlib import Path
import tempfile
import sys
from types import FunctionType, SimpleNamespace
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('_df_signal_execution',ROOT/'scripts/run_pr_df_candidate_signal_jobs.py')
E=importlib.util.module_from_spec(spec);sys.modules[spec.name]=E;spec.loader.exec_module(E)


class FakeProvider:
    def __init__(self,fail=None):self.fail=fail
    def numerical_recipe(self,source):return dict(source=source)
    def saved_h4_reference(self,root,job):return dict(source={'fixture':'reference'},m=job['m'])
    def load_h4_context(self,root,config):return SimpleNamespace(constant=0.,tails={2:dict(scalar=0.)})
    def evaluate(self,ctx,job,ref,root):
        return dict(**{k:job[k]for k in ('m','B_configuration_id','B_candidate_id','B_identity','B_law_binding','physical_context')},
                    status=E.LOCAL if self.fail!=job['m']else'NUMERICAL_FAILURE',
                    numerical=dict(gate_pass=self.fail!=job['m']),scalar_once=True,source=E.IMPLEMENTATION,
                    signal={'raw':'ARTIFICIAL'},input_source={'fixture':'input'},reference_source=ref['source'])


def fixture():
    spec=dict(L_D=2,binding={'fixture':'H'},profile={'fixture':'P'},split={'fixture':'LD2'},law={'fixture':'Q'})
    cfg=dict(id='ARTIFICIAL_CONFIG',spec=spec,rounds=[]);plan=dict(configuration_id=cfg['id'],provider=E.IMPLEMENTATION,rounds=[])
    for m in range(3):
        row=dict(m=m,candidate={'id':'ARTIFICIAL_'+str(m)},identity={'m':m},law_binding={'fixture':'law'},physical_candidate={'id':'ARTIFICIAL_'+str(m)},structure={'fixture':'S'})
        cfg['rounds'].append(row)
        job=dict(m=m,B_configuration_id=cfg['id'],B_candidate_id=row['candidate']['id'],B_identity=row['identity'],B_law_binding=row['law_binding'],
                 physical_context={**{k:spec[k]for k in ('binding','profile','split','law')},'physical_candidate':row['physical_candidate'],'structure':row['structure'],'numerical_recipe':{'source':E.IMPLEMENTATION}})
        plan['rounds'].append(dict(m=m,decision='REQUEST'if m<2 else'REUSE',job=job,request=dict(reference={'source':{'fixture':'reference'},'m':m})))
    metadata=SimpleNamespace(common=SimpleNamespace(same=lambda a,b:a==b));b=SimpleNamespace(validate=lambda c:None)
    return cfg,plan,metadata,b


class ExecutionTests(unittest.TestCase):
    def setUp(self):
        # These orchestration fixtures have no real saved-input index. The
        # relocated frozen-loader contract is tested in descriptor_extension.
        context=patch.object(E,'saved_context',side_effect=lambda config,locator,provider:
                             provider.load_h4_context(ROOT,config))
        context.start();self.addCleanup(context.stop)

    def test_fixed_view_beats_preloaded_controller_module_and_survives_fork(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as temp:
            view = Path(temp)
            directory = view / 'src/trottertracks'
            directory.mkdir(parents=True)
            sources = {
                'src/trottertracks/__init__.py': '',
                'src/trottertracks/pr_rpe_signal_plan.py':
                    'from types import SimpleNamespace\ncommon = SimpleNamespace(same=lambda a, b: a == b)\n',
                'src/trottertracks/pr_rpe_rmse_s0_v2.py':
                    'from types import SimpleNamespace\ndef b_metadata(root):\n'
                    '    return SimpleNamespace(validate=lambda config: None, release=B_RELEASE)\n',
                E.PROVIDER_PATH:
                    'def evaluate(*args, **kwargs):\n'
                    '    from .worker_fixture import record\n'
                    '    return record(fixture, *args, **kwargs)\n',
                'src/trottertracks/worker_fixture.py':
                    'def record(fixture, *args, **kwargs):\n'
                    '    return dict(fixture(*args, **kwargs), fixture_leaf=__file__)\n',
            }
            for path, content in sources.items():
                (view / path).write_text(content)
            original = importlib.import_module('trottertracks')
            original_path = list(original.__path__)
            foreign = SimpleNamespace(__file__=str(ROOT / E.PROVIDER_PATH))
            fake = FakeProvider()
            config, plan, _, _ = fixture()
            output = view / 'output'
            input_file = view / 'REQUEST.json'
            requested_view = '/fixture/controller/fixed-signal-view'
            E.write_new(input_file, dict(configuration=config, plan=plan,
                execution_source=E.PROVIDER_COMMIT, output_directory=str(output.relative_to(ROOT)),
                runtime={'signal_view': requested_view}))
            sources[E.CALLER] = (ROOT / E.CALLER).read_text()
            sources[str(input_file.relative_to(ROOT))] = input_file.read_text()
            updated = (ROOT / E.PROVIDER_PATH).read_bytes()
            aliases = {'RPE_PREPARATION_PATH_MAP': json.dumps({requested_view: str(view)})}
            argv = [E.CALLER, '--input', str(input_file), '--inputs-commit', 'fixture-inputs',
                    '--source', E.PROVIDER_COMMIT, '--workers', '2']
            with patch.object(sys, 'path', sys.path.copy()), patch.dict(
                sys.modules, {'trottertracks.pr_rpe_signal_provider': foreign,
                    'numpy': SimpleNamespace(__version__='1.26.4'), 'scipy': SimpleNamespace(__version__='1.14.1')}
            ), patch.object(E.subprocess, 'check_output', return_value=E.PROVIDER_COMMIT + '\n'), patch.object(
                E, 'read_git', side_effect=lambda commit, path: (
                    updated if commit == E.NORMALIZER_REVISION and path == E.PROVIDER_PATH else sources[path].encode())
            ), patch.dict(os.environ, aliases), patch.object(sys, 'argv', argv), redirect_stdout(io.StringIO()):
                provider, _, b = E.fixed_runtime(view)
                self.assertEqual(Path(provider.__file__), view / E.PROVIDER_PATH)
                self.assertIs(sys.modules['trottertracks.pr_rpe_signal_provider'], foreign)
                self.assertEqual(list(original.__path__), original_path)
                self.assertEqual(b.release, E.B_RELEASE)
                patched, _, _ = E.fixed_runtime(view, normalizer_revision=E.NORMALIZER_REVISION)
                self.assertEqual(patched.normalizer_revision, E.NORMALIZER_REVISION)
                self.assertEqual(patched.evaluate.__code__, provider.evaluate.__code__)
                self.assertIn('_normalizer_log', patched.evaluate.__globals__)
                self.assertNotIn('_normalizer_log', provider.evaluate.__globals__)
                with self.assertRaisesRegex(ValueError, 'Unknown fixed DF normalizer revision'):
                    E.fixed_runtime(view, normalizer_revision='0' * 40)
                for name in ('numerical_recipe', 'saved_h4_reference', 'load_h4_context'):
                    setattr(provider, name, getattr(fake, name))
                provider.fixture = fake.evaluate
                leaf_name = provider.__package__ + '.worker_fixture'
                self.assertNotIn(leaf_name, sys.modules)
                self.assertEqual(E.main(), 0)
                result = json.loads((output / 'RESULT.json').read_text())
                self.assertEqual(result['status'], 'REQUESTED_ROUNDS_COMPLETE')
                self.assertEqual(result['new_provider_calls'], 2)
                self.assertTrue(all(p['pid'] != os.getpid() and p['exitcode'] == 0 for p in result['process_exits']))
                raw = json.loads((output / 'raw/m0.json').read_text())
                self.assertEqual(Path(raw['fixture_leaf']), directory / 'worker_fixture.py')
                self.assertNotIn(leaf_name, sys.modules)
                self.assertEqual(E.main(), 0)
                resumed = json.loads((output / 'RESULT.json').read_text())
                self.assertEqual(resumed['reused_terminal_rounds'], 2)
                self.assertEqual(resumed['new_provider_calls'], 0)
                (view / E.PROVIDER_PATH).write_text('# changed despite same HEAD\n')
                with self.assertRaisesRegex(ValueError, 'Fixed signal bytes differ'):
                    E.fixed_runtime(view)

    def test_fake_fork_then_resume_no_duplicate_provider_calls(self):
        cfg,plan,metadata,b=fixture()
        with tempfile.TemporaryDirectory(dir=ROOT,prefix='.df-signal-test-')as d:
            out=Path(d)/'output';first=E.execute(cfg,plan,out,FakeProvider(),metadata,b,workers=2)
            old={p.name:p.read_bytes()for p in(out/'raw').glob('*.json')}
            second=E.execute(cfg,plan,out,FakeProvider(),metadata,b,workers=2)
            self.assertEqual(first['new_provider_calls'],2);self.assertEqual(second['new_provider_calls'],0)
            self.assertEqual(second['reused_terminal_rounds'],2);self.assertEqual(second['status'],'REQUESTED_ROUNDS_COMPLETE')
            self.assertEqual(old,{p.name:p.read_bytes()for p in(out/'raw').glob('*.json')})
            self.assertEqual(first['not_requested_rounds'],[2]);self.assertEqual(len(first['process_exits']),2)
            self.assertTrue(all(p['exitcode']==0 for p in first['process_exits']))

    def test_failed_round_and_ambiguous_start_are_not_retried(self):
        cfg,plan,metadata,b=fixture()
        with tempfile.TemporaryDirectory(dir=ROOT,prefix='.df-signal-test-')as d:
            out=Path(d)/'output';first=E.execute(cfg,plan,out,FakeProvider(fail=1),metadata,b,workers=2)
            second=E.execute(cfg,plan,out,FakeProvider(),metadata,b,workers=2)
            self.assertEqual(first['status'],'PARTIAL_OR_HELD_NO_RETRY');self.assertEqual(second['new_provider_calls'],0)
            self.assertEqual(second['rows'][1]['status'],'HELD_PRIOR_FAILURE_NO_RETRY')
        with tempfile.TemporaryDirectory(dir=ROOT,prefix='.df-signal-test-')as d:
            out=Path(d)/'output';(out/'started').mkdir(parents=True);(out/'started'/'m0.json').write_text('{}')
            value=E.execute(cfg,plan,out,FakeProvider(),metadata,b,workers=1)
            self.assertEqual(value['new_provider_calls'],1)
            self.assertEqual(value['rows'][0]['status'],'HELD_AMBIGUOUS_PRIOR_START_NO_RETRY')


class FiniteNormalizerTests(unittest.TestCase):
    def test_binary64_unity_keeps_the_small_log_correction(self):
        import numpy as np
        from trotterlib.rte import finite_rte_distribution
        from trottertracks import pr_rpe_signal_provider as provider

        tau = 7.8e-9
        dt = 0.05
        zero = np.zeros((2, 2))
        ctx = provider.make_context((zero, zero, np.diag([tau, -tau])), [1, 0], 0.0,
                                    {1: dict(scalar=0.0, lambda_R=tau/dt, source={'fixture': True})},
                                    binding={'rank': 2}, source={'fixture': True})
        for sign in (1, -1):
            with self.subTest(sign=sign):
                self.assertEqual(finite_rte_distribution(sign*tau, 2).exact_finite_distribution, 1.0)
                macro, _ = provider._macros(ctx, dict(prefix=1, formula='2nd', T=dt, q=1, R_outer=1, K=2),
                                             dict(signed_weights=[sign], allocation=[1]))
                self.assertGreater(macro['log_B_per_outer'], 0.0)
                self.assertAlmostEqual(macro['log_B_per_outer']/(tau*tau), 1.0, places=13)
                self.assertLess(macro['log_B_per_outer'], macro['log_sensitivity_per_outer'])
                np.testing.assert_array_equal(macro['operators'][1], macro['operators'][2])

    def test_regular_and_invalid_normalizers_keep_the_existing_behavior(self):
        from trottertracks import pr_rpe_signal_provider as provider

        self.assertEqual(provider._normalizer_log(1.01, 0.1, 2), math.log(1.01))
        for value, tau in ((0.9, 0.1), (math.inf, 0.1), (math.nan, 0.1),
                           (1.0, 0.0), (1.0, 1e-4)):
            with self.subTest(value=value, tau=tau):
                with self.assertRaises(provider.NumericalFailure):
                    provider._normalizer_log(value, tau, 2)


class ExploratoryRawSignalTests(unittest.TestCase):
    @staticmethod
    def artificial_context():
        import numpy as np
        from trottertracks import pr_rpe_signal_provider as provider

        rng = np.random.default_rng(544)
        matrices = []
        for _ in range(3):
            matrix = rng.random((7, 7)) + 1j * rng.random((7, 7))
            matrices.append((matrix + matrix.conj().T) / 40)
        state = rng.random(7) + 1j * rng.random(7)
        state /= np.linalg.norm(state)
        return provider.make_context(matrices, state, .37,
            {1: dict(scalar=-.11, lambda_R=.9, source={'fixture': 'tail'})},
            binding=dict(system='H4', rank=2), source={'fixture': 'input'})

    @staticmethod
    def artificial_job(ctx, q, formula):
        from trottertracks import pr_rpe_signal_provider as provider

        candidate = dict(system='H4', method='PR', formula=formula, prefix=1,
                         T=.11*q, q=q, R_outer=19, K=2, delta=.11)
        candidate['id'] = provider.common.candidate_id(candidate)
        structure = provider.common.structure(candidate)
        split = dict(L_D=1, randomized_scope='TAIL_AFTER_PREFIX', deterministic_scope='PREFIX',
                     lambda_R=ctx.tails[1]['lambda_R'], lambda_source=ctx.tails[1]['source'])
        law = dict(model='ideal_finite_RTE_law')
        profile = {'fixture': 'profile'}
        context = dict(physical_candidate=candidate, binding=ctx.binding, structure=structure,
                       split=split, law=law, profile=profile,
                       numerical_recipe=provider.numerical_recipe(E.IMPLEMENTATION))
        identity = dict(candidate=candidate, binding=ctx.binding, structure=structure,
                        profile=profile, m=0, q_PF=q, q_RPE=1,
                        configuration=dict(configuration_id='fixture', spec=dict(split=split, law=law)))
        return dict(m=0, q_RPE=1, B_configuration_id='fixture', B_candidate_id=candidate['id'],
                    B_identity=identity, B_law_binding=law, physical_context=context)

    @staticmethod
    def fixed_evaluators(provider):
        namespace = dict(vars(provider))
        revisions = [(E.PROVIDER_COMMIT, {'_macros', 'evaluate'}),
                     (E.NORMALIZER_REVISION, {'_macros', '_normalizer_log'})]
        for revision, names in revisions:
            tree = ast.parse(E.read_git(revision, E.PROVIDER_PATH))
            functions = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
            assert {node.name for node in functions} == names
            namespace = dict(namespace)
            exec(compile(ast.Module(body=functions, type_ignores=[]), revision, 'exec'), namespace)
            yield FunctionType(namespace['evaluate'].__code__, namespace)

    def test_prototype_matches_both_fixed_revisions_without_other_propagations(self):
        import numpy as np
        from trottertracks import pr_rpe_signal_provider as provider

        fixed = list(self.fixed_evaluators(provider))
        for formula in ('2nd', '4th(m5_best)'):
            for q in (1, 2, 17, 274):
                with self.subTest(formula=formula, q=q):
                    context = self.artificial_context()
                    job = self.artificial_job(context, q, formula)
                    mean = dict(real=.5, imag=.0)
                    reference = dict(source={'fixture': 'reference'}, binding=context.binding, T=.11*q,
                                     evidence=dict(reference=mean, independent_reference=mean, signal_difference=0.))
                    with patch.object(np.linalg, 'matrix_power', wraps=np.linalg.matrix_power) as powers:
                        raw = provider.evaluate_exploratory_raw(context, job)
                    self.assertEqual(powers.call_count, len(job['physical_context']['structure']['allocation']) + 1)
                    self.assertEqual(context.exact_tails, {})
                    self.assertEqual(raw['signal_closure'], dict(status='UNMEASURED', residual=None))
                    self.assertFalse(raw['raw_corrected_independent_propagation'])
                    self.assertNotIn('allowance', raw)
                    self.assertFalse(E.valid_record(raw, job))
                    for full_evaluate in (*fixed, provider.evaluate):
                        strict = full_evaluate(self.artificial_context(), job, reference, root=ROOT)
                        self.assertEqual(strict['status'], E.LOCAL)
                        self.assertEqual(raw['signal']['raw'], strict['signal']['raw'])

    def test_raw_cache_checks_piece_times_and_preserves_fixed_input_checks(self):
        from trottertracks import pr_rpe_signal_provider as provider

        ctx = self.artificial_context()
        first = self.artificial_job(ctx, 1, '4th(m5_best)')
        second = self.artificial_job(ctx, 17, '4th(m5_best)')
        left, right = (job['physical_context']['physical_candidate'] for job in (first, second))
        self.assertEqual(left['T']/left['q'], right['T']/right['q'])
        weights = first['physical_context']['structure']['signed_weights']
        self.assertNotEqual([left['T']*w/left['q'] for w in weights],
                            [right['T']*w/right['q'] for w in weights])
        self.assertFalse(provider.evaluate_exploratory_raw(ctx, first)['macro_cache_hit'])
        raw = provider.evaluate_exploratory_raw(ctx, second)
        fresh = provider.evaluate_exploratory_raw(self.artificial_context(), second)
        self.assertEqual(raw, fresh)
        self.assertTrue(provider.evaluate_exploratory_raw(ctx, second)['macro_cache_hit'])
        mismatched = dict(second, q_RPE=2)
        with self.assertRaisesRegex(ValueError, 'Foreign B whole-schedule identity'):
            provider.evaluate_exploratory_raw(ctx, mismatched)

    def test_raw_prototype_rejects_a_nonphysical_measurement_mean(self):
        import numpy as np
        from trottertracks import pr_rpe_signal_provider as provider

        ctx = self.artificial_context()
        job = self.artificial_job(ctx, 1, '2nd')
        with patch.object(np, 'vdot', return_value=.9 + .9j):
            with self.assertRaisesRegex(ValueError, 'RAW_OUTCOME_RANGE'):
                provider.evaluate_exploratory_raw(ctx, job)

    def test_raw_preparation_keeps_diagnostics_separate_from_signal_validity(self):
        import numpy as np
        from trottertracks import pr_rpe_signal_provider as provider
        from trotterlib import rte

        ctx = self.artificial_context()
        job = self.artificial_job(ctx, 1, '2nd')
        diagnostic = dict(operators=[np.eye(len(ctx.state))], maximum_head_unitarity=2e-9,
                          log_B_per_outer=1000.)
        with patch.object(provider, '_macros', return_value=(diagnostic, False)):
            result = provider.evaluate_exploratory_raw(ctx, job)
        self.assertEqual(result['signal_diagnostics'], dict(maximum_head_unitarity=2e-9,
                                                            head_unitarity_exceeds_tolerance=True))
        self.assertEqual(result['signal_closure']['status'], 'UNMEASURED')
        with patch.object(provider, '_normalizer_log', side_effect=AssertionError('raw path used cumulative B')):
            provider.evaluate_exploratory_raw(ctx, job)
        new_context = self.artificial_context()
        with patch.object(rte, 'finite_rte_distribution', return_value=SimpleNamespace(exact_finite_distribution=0.)):
            with self.assertRaisesRegex(provider.NumericalFailure, 'Invalid raw signal normalizer'):
                provider.evaluate_exploratory_raw(new_context, job)


if __name__=='__main__':unittest.main(verbosity=2)
