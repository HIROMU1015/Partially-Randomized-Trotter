"""Open H4 signal inputs from the original fixed snapshot and DF requests."""
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import re
from types import SimpleNamespace

from .rpe_hchain_mapper import _frac
from .rpe_q3_evaluation import EXPLORATORY_PF_RECIPE, EXPLORATORY_RAW_RECIPE, scoped_horizon

H4_B0I_SCALAR_SOURCE = '5e6f9fd214631f7ce92fad0e9c0d273dfb479533'
REQUEST_INDEX = 'H4_SIGNAL_REQUESTS.json'
SCOPED_REQUEST = 'H4_SCOPED_PR_DF_SIGNAL_V1'


def q3_signal_provenance(receipt, cell, contract, method):
    """Check H4's historical receipt fields at the shared Q3 input boundary."""
    from .rpe_df_closure_screening import closure_observation
    from .rpe_q3_evaluation import EXPLORATORY_SIGNAL_RECIPES, signal_recipe

    recipe = signal_recipe(contract, method)
    if recipe or receipt.get('recipe') in EXPLORATORY_SIGNAL_RECIPES.values():
        if (recipe != receipt.get('recipe') or receipt.get('status') != 'EXPLORATORY_RAW_MEAN'
                or receipt.get('m') != cell['m'] or set(receipt['signal']) != {'raw'}):
            raise ValueError('Invalid H4 exploratory raw signal receipt')
        if method == 'PR_DF' and (receipt.get('raw_corrected_independent_propagation') is not False
                or receipt.get('signal_closure') != closure_observation()):
            raise ValueError('Invalid H4 exploratory raw signal receipt')
    if 'scoped_request' in receipt:
        if method != 'PR_DF' or not contract.get('h4_scoped_pr_df_requests'):
            raise ValueError('Unexpected H4 scoped PR-DF signal receipt')
        return {'scoped_request': receipt['scoped_request']}
    return {}


def signal_index_name(value):
    if (not isinstance(value, str) or not value or PurePosixPath(value).name != value
            or value in ('.', '..')):
        raise ValueError('H4 signal request index must name a fixed asset')
    return value


def fixed_locator(locator):
    path = PurePosixPath(locator['path'])
    if (not re.fullmatch(r'[0-9a-f]{40}', locator['commit'])
            or path.is_absolute() or '..' in path.parts or path == PurePosixPath('.')):
        raise ValueError('H4 PR-DF signal inputs require fixed Git locators')


def scoped_prefixes(plan, sources):
    cases = [case for case in plan['cases'] if case['method'] == 'PR_DF']
    prefixes = {str(case['prefix']) for case in cases}
    mapping = plan.get('adaptive_kappa_mapper')
    if not prefixes or prefixes != sources.keys() or not isinstance(mapping, dict) or not prefixes <= mapping.keys():
        raise ValueError('H4 scoped PR-DF requires fixed prefix inputs and exact PLAN mapper values')
    if any(case['formula'] not in ('2nd', '4th', '4th(m5_best)') or case['K'] not in (2, 4, 6) for case in cases):
        raise ValueError('Unsupported H4 scoped PR-DF formula or K')
    return {prefix: mapping[prefix] for prefix in sorted(prefixes)}


def exploratory_plan(plan, requests, *, prefix_inputs=None):
    """Select raw signal preparation for a new fixed H4 scope, using metadata only."""
    plan = deepcopy(plan)
    contract = plan['provider_contract']
    methods = {case['method'] for case in plan['cases']}
    if (plan['binding']['system'] != 'H4' or plan['scope']['system'] != 'H4'
            or contract['system'] != 'H4' or not scoped_horizon(plan['scope']['M'], contract) or not methods
            or methods - {'PR_DF', 'FULL_PF', 'TRUNCATED_PF'}):
        raise ValueError('Select a fixed H4 PLAN for Full PF, B0I or PR-DF with matching horizon support')
    raw_ids = {cell['id'] for case in plan['cases'] if case['method'] == 'PR_DF' for cell in case['rounds']}
    index = dict(binding=plan['binding'], requests=requests)
    if prefix_inputs is not None:
        if not requests.keys() <= raw_ids:
            raise ValueError('H4 fixed request index contains an unplanned PR-DF cell')
        mapping = scoped_prefixes(plan, prefix_inputs)
        index['prefix_inputs'] = {prefix: dict(prefix_inputs[prefix], lambda_R=value)
                                  for prefix, value in mapping.items()}
        contract['h4_scoped_pr_df_requests'] = True
    elif raw_ids != requests.keys():
        raise ValueError('The fixed request index must cover exactly the planned PR-DF cells')
    if raw_ids:
        for locator in requests.values():
            fixed_locator(locator)
        contract.update(pr_df_signal_recipe=EXPLORATORY_RAW_RECIPE, h4_signal_request_index=REQUEST_INDEX)
        assets = contract.setdefault('startup_asset_files', [])
        if REQUEST_INDEX not in assets:
            assets.append(REQUEST_INDEX)
    if methods.intersection(('FULL_PF', 'TRUNCATED_PF')):
        contract['pf_signal_recipe'] = EXPLORATORY_PF_RECIPE
    owner_input = json.dumps([plan['owner'], contract, index], sort_keys=True, separators=(',', ':'))
    plan['owner'] = 'H4_RAW_' + hashlib.sha256(owner_input.encode()).hexdigest()[:24]
    return plan, index if raw_ids else None


def prefix_configuration(root, binding, prefix, source, fixed_lambda):
    """Check the fixed Git metadata without opening the snapshot or running startup."""
    from . import pr_df_descriptor_extension as descriptor

    template = 'configuration' not in source
    locator = source['prototype'] if template else source['configuration']
    fixed_locator(locator)
    config = descriptor.read(root, locator)
    spec = config['spec']
    if template:
        tail = source.get('tail_descriptor')
        if tail is not None:
            fixed_locator(tail)
        original = descriptor.read(root, descriptor.INDEX)['T20_reference_files']['H4']
        split = dict(spec['split'], L_D=prefix, lambda_R=fixed_lambda,
                     lambda_source=tail or dict(index=descriptor.INDEX, context_sha256=original['sha256'],
                                                selector=['prefixes', str(prefix)]))
        if prefix == 0:
            split['one_body_policy'] = 'DETERMINISTIC'
        spec = dict(spec, L_D=prefix, split=split)
        identity = json.dumps([locator, prefix, split], sort_keys=True, separators=(',', ':'))
        config = dict(config, spec=spec, id=hashlib.sha256(identity.encode()).hexdigest())
    split = spec['split']
    if (config['schema'] != 'PR_RPE_RMSE_V2' or spec['binding'] != binding or spec['method'] != 'PR'
            or spec['law'].get('model') != 'ideal_finite_RTE_law' or not spec['law'].get('source')
            or spec['L_D'] != prefix or split['L_D'] != prefix
            or split.get('tail_dictionary') is not None
            or split['deterministic_scope'] != 'PREFIX' or split['randomized_scope'] != 'TAIL_AFTER_PREFIX'
            or split.get('one_body_policy') not in (None, 'DETERMINISTIC')
            or _frac(split['lambda_R']) != _frac(fixed_lambda) or _frac(fixed_lambda) <= 0):
        raise ValueError('H4 scoped PR-DF prefix input differs from the fixed binding, law or lambda')
    tail = source.get('tail_descriptor')
    if tail is not None:
        fixed_locator(tail)
        value = descriptor.validate(descriptor.read(root, tail), tail, config)
        if split['lambda_source'] != tail or _frac(value['lambda_R']) != _frac(fixed_lambda):
            raise ValueError('H4 scoped PR-DF descriptor differs from the fixed prefix input')
    if prefix == 0 and (tail is None or split.get('one_body_policy') != 'DETERMINISTIC'):
        raise ValueError('H4 scoped PR-DF prefix zero requires the fixed deterministic one-body endpoint')
    return config


def verify_scoped_index(plan, index, root, *, asset_files=None):
    from . import pr_df_descriptor_extension as descriptor

    if index['binding'] != plan['binding']:
        raise ValueError('H4 signal request index belongs to a different binding')
    original = descriptor.read(root, descriptor.INDEX)
    saved = original['T20_reference_files']['H4']
    inputs = original['saved_inputs']['H4']['inputs']
    if asset_files is not None:
        for record in (saved, *inputs.values()):
            if asset_files.get(Path(record['path']).name) != record['sha256']:
                raise ValueError('H4 scoped PR-DF requires the fixed snapshot, receipt and context assets')
    sources = index['prefix_inputs']
    for prefix, fixed_lambda in scoped_prefixes(plan, sources).items():
        if _frac(sources[prefix]['lambda_R']) != _frac(fixed_lambda):
            raise ValueError('H4 scoped PR-DF index lambda differs from the fixed PLAN')
        source = sources[prefix]
        config = prefix_configuration(root, plan['binding'], int(prefix), source, fixed_lambda)
        expected = dict(index=descriptor.INDEX, context_sha256=saved['sha256'], selector=['prefixes', prefix])
        if source.get('tail_descriptor') is None and config['spec']['split']['lambda_source'] != expected:
            raise ValueError('H4 scoped PR-DF requires the original saved tail source or a fixed descriptor')


class FixedH4RawInputs:
    """Load one saved context per prefix and original tail descriptor."""

    def __init__(self, root, assets, binding, index_name=None, *, lambdas=None, terminal_round=False,
                 sparse_blocks=None):
        self.root, self.assets, self.binding = root, Path(assets), binding
        self.sparse_blocks = sparse_blocks
        self.sparse_snapshot = None
        self.pf_context = None
        self.pf_scalar_prefixes = set()
        self.df_contexts = {}
        self.requests = {}
        self.loaded_requests = {}
        self.prefix_inputs = {}
        self.lambdas = lambdas
        self.terminal_round = terminal_round
        self.prefix_configs = {}
        if index_name is not None:
            index = json.loads(self.asset_path(signal_index_name(index_name)).read_bytes())
            if index['binding'] != binding:
                raise ValueError('H4 signal request index belongs to a different binding')
            self.requests = index['requests']
            if lambdas is not None:
                self.prefix_inputs = index['prefix_inputs']

    def asset_path(self, original):
        return self.assets / Path(original).name

    def _load_sparse_snapshot(self):
        from .baseline_signal_numerics import load_h4_snapshot

        if self.sparse_snapshot is None:
            ham, sector, state, metadata = load_h4_snapshot(self.root, self.binding, path_for=self.asset_path)
            matrices = tuple(self.sparse_blocks(ham.one_body, ham.g_matrices, ham.lambdas, sector.basis_indices))
            self.sparse_snapshot = SimpleNamespace(ham=ham, state=state, matrices=matrices, metadata=metadata)
        return self.sparse_snapshot

    def _df_context(self, config, tail, *, scoped=False):
        from . import pr_df_descriptor_extension as descriptor, pr_rpe_signal_provider as provider

        spec = config['spec']
        sparse = scoped and self.sparse_blocks is not None
        key = json.dumps([spec['L_D'], spec['split'], tail, sparse], sort_keys=True)
        if key not in self.df_contexts:
            loader = provider
            if spec['L_D'] == 0 and spec['split'].get('one_body_policy') == 'DETERMINISTIC':
                from .pr_df_max_width import enable_endpoint
                loader = enable_endpoint(provider)
            options = {'sparse_snapshot': self._load_sparse_snapshot} if sparse else {}
            self.df_contexts[key] = descriptor.context(self.root, config, tail, loader,
                                                        path_for=self.asset_path, **options)
        return self.df_contexts[key]

    def _scoped_prefix(self, prefix):
        source = self.prefix_inputs[str(prefix)]
        fixed_lambda = source['lambda_R']
        if _frac(self.lambdas[prefix]) != _frac(fixed_lambda):
            raise ValueError('H4 scoped PR-DF worker lambda differs from the fixed PLAN')
        if prefix not in self.prefix_configs:
            self.prefix_configs[prefix] = prefix_configuration(self.root, self.binding, prefix, source, fixed_lambda)
        return source, self.prefix_configs[prefix]

    def _scoped_job(self, cell):
        from . import pr_rpe_signal_provider as provider

        source, config = self._scoped_prefix(cell['prefix'])
        spec = config['spec']
        # The worker has already reproduced this cell from the fixed scope
        # and, for an adaptive case, the selected family's exact κ mapper.
        candidate = {key: cell[key] for key in ('id', 'system', 'method', 'formula', 'prefix', 'T',
                                                'delta', 'q', 'R_outer', 'K')}
        context = dict(physical_candidate=candidate, structure=provider.common.structure(candidate, allow_pr_yoshida=True),
                       binding=self.binding, split=spec['split'], law=spec['law'],
                       numerical_recipe=provider.numerical_recipe(spec['law']['source']))
        job = dict(kind=SCOPED_REQUEST, m=cell['m'], physical_context=context,
                   prefix_configuration=(source['configuration'] if 'configuration' in source
                                         else {'binding_template': source['prototype']}),
                   prefix_configuration_id=config['id'],
                   tail_descriptor=source.get('tail_descriptor'))
        return self._df_context(config, source.get('tail_descriptor'), scoped=True), job

    def __call__(self, cell):
        if cell['method'] == 'PR':
            from . import pr_df_descriptor_extension as descriptor

            locator = self.requests.get(cell['id'])
            if locator is None and self.prefix_inputs:
                return self._scoped_job(cell)
            if locator is None:
                raise ValueError('Missing fixed PR-DF signal request for cell '+cell['id'])
            source = json.dumps(locator, sort_keys=True)
            if source not in self.loaded_requests:
                request = descriptor.read(self.root, locator)
                config = request['configuration']
                if 'commit' in config and 'path' in config:
                    config = descriptor.read(self.root, config)
                self.loaded_requests[source] = request, config
            request, config = self.loaded_requests[source]
            plan = request['plan']
            if (plan.get('terminal_reference') is not None
                    and (not self.terminal_round or config['spec'].get('M') != 13)):
                raise ValueError('H4 terminal signal request requires the fixed fourteen-round scope')
            if (plan['configuration_id'] != config['id']
                    or config['spec']['binding'] != self.binding):
                raise ValueError('H4 exploratory input differs from the fixed PR-DF configuration')
            row = plan['rounds'][cell['m']]
            if (row['m'] != cell['m'] or row['decision'] != 'REQUEST'
                    or row['job']['B_configuration_id'] != config['id']):
                raise ValueError('H4 exploratory input requires a fixed PR-DF round request')
            tail = request.get('tail_descriptor')
            if self.prefix_inputs:
                source, fixed = self._scoped_prefix(cell['prefix'])
                if (config['spec']['split'] != fixed['spec']['split'] or config['spec']['law'] != fixed['spec']['law']
                        or tail != source.get('tail_descriptor')):
                    raise ValueError('Fixed cell request differs from the scoped PR-DF prefix input')
            return self._df_context(config, tail), row['job']

        if self.pf_context is None:
            if self.sparse_blocks is None:
                from . import baseline_signal_numerics as pf

                saved, binding, metadata = pf.load_shared_h4(self.root, self.binding, path_for=self.asset_path)
                self.pf_context = pf.Context(self.root, saved, binding, metadata)
            else:
                from .pr_rpe_signal_provider import make_context

                saved = self._load_sparse_snapshot()
                self.pf_context = make_context(saved.matrices, saved.state, saved.ham.constant, {},
                    binding=self.binding, source=saved.metadata['source'], sparse=True)
                self.pf_context.tail_scalars = {}
                self.pf_context.tail_scalar = self.pf_context.tail_scalars.__getitem__
        prefix = cell['prefix']
        if cell['method'] == 'B0I' and prefix not in self.pf_scalar_prefixes:
            from .pr_df_descriptor_extension import read

            # The fixed H4 B0I provider uses the T1 value, separately from
            # the scalar attached to the PR-DF tail descriptor.
            scalar = read(self.root, dict(commit=H4_B0I_SCALAR_SOURCE,
                path=f'docs/research/truncated_pf_t1_results_20261114/run01/prefix_{prefix}.json',
                selector=['tail_coefficients', 'used_c_tail']))
            if type(scalar) not in (int, float) or not math.isfinite(scalar):
                raise ValueError('Invalid fixed H4 B0I scalar')
            self.pf_context.tail_scalars[prefix] = float(scalar)
            self.pf_scalar_prefixes.add(prefix)
        return self.pf_context
