"""H4 controller startup: reuse of immutable metadata (no Git provider, Q3 or price fit)."""
from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'src'), str(ROOT/'scripts')]
from trottertracks import baseline_signal_pipeline as C
from trottertracks import rpe_method_optimizer as O
from trottertracks.rpe_preparation_round import copy_candidates, snapshot_context
from trottertracks.saved_rpe_cost_catalog import Reader

SHA = 'a' * 40


def git_repo(directory):
    subprocess.run(['git', 'init', '-q', str(directory)], check=True)
    (directory/'INPUTS.json').write_text('{}\n')
    env = dict(os.environ, GIT_AUTHOR_NAME='t', GIT_AUTHOR_EMAIL='t@t', GIT_COMMITTER_NAME='t',
               GIT_COMMITTER_EMAIL='t@t')
    subprocess.run(['git', 'add', 'INPUTS.json'], cwd=directory, check=True)
    subprocess.run(['git', 'commit', '-qm', 'fixture'], cwd=directory, check=True, env=env)
    return subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=directory, text=True).strip()


class PinnedConstantMemoTest(unittest.TestCase):
    def module(self):
        module = types.ModuleType('pinned_fixture')
        module.reads = []

        def constant(commit, path, name):
            module.reads.append((commit, path, name))
            return dict(value=[commit, name])
        module._constant = constant
        return module

    def test_full_sha_constant_is_read_once_and_copied_for_each_caller(self):
        module = self.module()
        C._memoize_pinned_constants(module)
        first = module._constant(SHA, 'scripts/x.py', 'Q')
        first['value'].append('caller mutation')
        second = module._constant(SHA, 'scripts/x.py', 'Q')
        self.assertEqual(second, dict(value=[SHA, 'Q']))
        self.assertEqual(module.reads, [(SHA, 'scripts/x.py', 'Q')])
        module._constant(SHA, 'scripts/x.py', 'RANK')
        self.assertEqual(len(module.reads), 2)

    def test_movable_revision_is_never_memoized(self):
        module = self.module()
        C._memoize_pinned_constants(module)
        for revision in ('main', 'abc1234', 'A' * 40):
            module._constant(revision, 'p', 'Q');module._constant(revision, 'p', 'Q')
        self.assertEqual(len(module.reads), 6)

    def test_published_api_wraps_the_pinned_d_reader(self):
        api = C.published_api(str(ROOT))
        self.assertEqual(api.D._constant.__name__, 'constant')
        grid = api.D.saved_grid()
        self.assertEqual(grid, api.D.saved_grid())
        self.assertIsNot(grid['q'], api.D.saved_grid()['q'])


class SnapshotSharingTest(unittest.TestCase):
    def test_canonical_bodies_are_shared_and_candidate_fields_are_private(self):
        body = dict(id='cfg', rounds=[dict(m=0, q=1)])
        generated = dict(id='gen', spec=dict(kappa=dict(value='2')))
        rows = [dict(configuration_id='cfg', configuration_body=body, needs=['SIGNAL'], prices=None),
                dict(configuration_id='gen', generated_configuration=generated, needs=[], prices=[1])]
        copied = copy_candidates(rows)
        self.assertIs(copied[0]['configuration_body'], body)
        self.assertIs(copied[1]['generated_configuration'], generated)
        copied[0]['needs'].append('PRICE');copied[1]['prices'].append(2)
        self.assertEqual(rows[0]['needs'], ['SIGNAL']);self.assertEqual(rows[1]['prices'], [1])
        context = snapshot_context(dict(candidates=rows, expected={'cfg': dict(binding_id='b')}))
        context['expected']['cfg']['binding_id'] = 'changed'
        self.assertIs(context['candidates'][0]['configuration_body'], body)


class SavedCatalogCacheTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory();self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)/'repo';self.root.mkdir()
        self.commit = git_repo(self.root)
        self.cache = Path(temporary.name)/'cache'
        self.problem = dict(evidence=dict(saved_catalog_inputs=dict(commit=self.commit, path='INPUTS.json')))
        self.document = dict(comparison=dict(M=12), sources=[dict(commit=self.commit, path='x.md')])
        self.catalog = dict(candidates=[dict(point_id='p', MSE_upper='1/3', N_X=[1, 2])], winner=None)
        self.calls = 0

    def load(self, revisions=None):
        def rebuild(root, problem, reader):
            self.calls += 1
            reader.requested_commits.update(revisions or {self.commit, self.commit[:12]})
            return reader, deepcopy(self.document), deepcopy(self.catalog)
        with patch.object(O, 'load_catalog', side_effect=rebuild):
            return O.load_catalog_cached(self.root, self.problem, self.cache)

    def test_same_fixed_input_is_rebuilt_once_and_returned_identically(self):
        _, inputs, catalog = self.load()
        files = list(self.cache.glob('*.json'))
        self.assertEqual(len(files), 1)
        self.assertEqual(files[0].stat().st_mode & 0o777, 0o600)
        reader, cached_inputs, cached_catalog = self.load()
        self.assertEqual(self.calls, 1)
        self.assertIsInstance(reader, Reader)
        self.assertEqual((cached_inputs, cached_catalog), (inputs, catalog))

    def test_corrupt_foreign_or_movable_entries_rebuild(self):
        self.load()
        entry = next(self.cache.glob('*.json'))
        saved = json.loads(entry.read_text());saved['payload'] = saved['payload'].replace('1/3', '1/2')
        entry.write_text(json.dumps(saved))
        self.assertEqual(self.load()[2], self.catalog)
        self.assertEqual(self.calls, 2)
        entry.chmod(0o664)
        self.load();self.assertEqual(self.calls, 3)
        # A movable revision followed by the rebuild prevents any reuse.
        for path in self.cache.glob('*.json'):
            path.unlink()
        self.load({self.commit, 'main'})
        self.assertEqual(list(self.cache.glob('*.json')), [])

    def test_rebuild_reader_records_each_resolved_revision(self):
        reader = O._RevisionRecorder(self.root)
        self.assertEqual(reader.commit(self.commit[:10]), self.commit)
        reader.commit(self.commit[:10])
        self.assertEqual(reader.requested_commits, {self.commit[:10]})
        self.assertFalse(hasattr(Reader(self.root), 'requested_commits'))

    def test_abbreviated_input_commit_and_code_change_use_another_key(self):
        self.load()
        key = O._catalog_cache_key(self.root, self.problem['evidence']['saved_catalog_inputs'])
        self.assertEqual(key, O._catalog_cache_key(self.root, dict(commit=self.commit[:10], path='INPUTS.json')))
        self.assertNotEqual(key, O._catalog_cache_key(self.root, dict(commit=self.commit, path='OTHER.json')))
        self.assertIsNone(O._catalog_cache_key(self.root, 'INPUTS.json'))
        with patch.object(O.inspect, 'getsource', side_effect=lambda f: 'changed ' + f.__name__):
            self.assertNotEqual(key, O._catalog_cache_key(self.root, self.problem['evidence']['saved_catalog_inputs']))


if __name__ == '__main__':
    unittest.main()


def test_pre_scope_only_reused_for_same_fixed_problem(tmp_path, monkeypatch):
    from trottertracks import pf_optimizer_connection as PF
    problem = dict(methods={'PR_DF':dict(adaptive_kappa_selected={},width=1)},
                   evidence={},generator={})
    methods = ['PR_DF']
    seen = []
    candidate = dict(configuration_id='cfg',prices=None)
    monkeypatch.setattr(O,'hamiltonian_facts',lambda p:{})
    monkeypatch.setattr(O,'load_catalog',lambda r,p:(object(),{'comparison':{}},{'candidates':[]}))
    monkeypatch.setattr(O,'check_comparison',lambda *a:None)
    def enumerate_candidates(r,p,f,c):
        assert 'adaptive_kappa_selected' not in p['methods']['PR_DF']
        seen.append(p['methods']['PR_DF']['width'])
        return [deepcopy(candidate)]
    monkeypatch.setattr(O,'enumerate_candidates',enumerate_candidates)
    monkeypatch.setattr(PF,'enumerate_prefixes',lambda *a:None)
    monkeypatch.setattr(PF,'load_registry',lambda *a,**k:{})
    monkeypatch.setattr(PF,'hydrate',lambda *a,**k:{})
    monkeypatch.setattr(O,'tau',lambda p:1)
    monkeypatch.setattr(O,'pinned_function',lambda *a:None)
    # Use a deliberately scope-dependent result to check the final call sees
    # the post-plan filter, while metadata is reconstructed only once.
    def scope(context,p):
        return dict(context,candidates=context['candidates'] if
                    p['methods']['PR_DF'].get('adaptive_kappa_selected') else [])
    monkeypatch.setattr(O,'scope_absolute_kappa',scope)
    base=O.prepare_base_context(tmp_path,problem,methods)
    problem['methods']['PR_DF']['adaptive_kappa_selected']={'family':['1']}
    context=O.prepare(tmp_path,problem,False,methods,pre_scope=base)
    assert context['candidates']==[candidate] and seen==[1]
    problem['methods']['PR_DF']['width']=2
    context=O.prepare(tmp_path,problem,False,methods,pre_scope=base)
    assert context['candidates']==[candidate] and seen==[1,2]
