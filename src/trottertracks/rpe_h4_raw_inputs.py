"""Open H4 signal inputs from the original fixed snapshot and DF requests."""
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import re

from .rpe_q3_evaluation import EXPLORATORY_PF_RECIPE, EXPLORATORY_RAW_RECIPE

H4_B0I_SCALAR_SOURCE = '5e6f9fd214631f7ce92fad0e9c0d273dfb479533'
REQUEST_INDEX = 'H4_SIGNAL_REQUESTS.json'

def signal_index_name(value):
    if (not isinstance(value, str) or not value or PurePosixPath(value).name != value
            or value in ('.', '..')):
        raise ValueError('H4 signal request index must name a fixed asset')
    return value


def exploratory_plan(plan, requests):
    """Select raw signal preparation for a new fixed H4 scope, using metadata only."""
    plan = deepcopy(plan)
    contract = plan['provider_contract']
    methods = {case['method'] for case in plan['cases']}
    if (plan['binding']['system'] != 'H4' or plan['scope']['system'] != 'H4'
            or contract['system'] != 'H4' or not 0 <= plan['scope']['M'] <= 12 or not methods
            or methods - {'PR_DF', 'FULL_PF', 'TRUNCATED_PF'}):
        raise ValueError('Select a fixed H4 PLAN for Full PF, B0I or PR-DF, with M at most 12')
    raw_ids = {cell['id'] for case in plan['cases'] if case['method'] == 'PR_DF' for cell in case['rounds']}
    if raw_ids != requests.keys():
        raise ValueError('The fixed request index must cover exactly the planned PR-DF cells')
    index = dict(binding=plan['binding'], requests=requests)
    if raw_ids:
        for locator in requests.values():
            path = PurePosixPath(locator['path'])
            if (not re.fullmatch(r'[0-9a-f]{40}', locator['commit'])
                    or path.is_absolute() or '..' in path.parts or path == PurePosixPath('.')):
                raise ValueError('H4 PR-DF signal inputs require fixed request locators')
        contract.update(pr_df_signal_recipe=EXPLORATORY_RAW_RECIPE, h4_signal_request_index=REQUEST_INDEX)
        assets = contract.setdefault('startup_asset_files', [])
        if REQUEST_INDEX not in assets:
            assets.append(REQUEST_INDEX)
    if methods.intersection(('FULL_PF', 'TRUNCATED_PF')):
        contract['pf_signal_recipe'] = EXPLORATORY_PF_RECIPE
    owner_input = json.dumps([plan['owner'], contract, index], sort_keys=True, separators=(',', ':'))
    plan['owner'] = 'H4_RAW_' + hashlib.sha256(owner_input.encode()).hexdigest()[:24]
    return plan, index if raw_ids else None


class FixedH4RawInputs:
    """Load one saved context per prefix and original tail descriptor."""

    def __init__(self, root, assets, binding, index_name=None):
        self.root, self.assets, self.binding = root, Path(assets), binding
        self.pf_context = None
        self.pf_scalar_prefixes = set()
        self.df_contexts = {}
        self.requests = {}
        self.loaded_requests = {}
        if index_name is not None:
            index = json.loads(self.asset_path(signal_index_name(index_name)).read_bytes())
            if index['binding'] != binding:
                raise ValueError('H4 signal request index belongs to a different binding')
            self.requests = index['requests']

    def asset_path(self, original):
        return self.assets / Path(original).name

    def __call__(self, cell):
        if cell['method'] == 'PR':
            from . import pr_df_descriptor_extension as descriptor, pr_rpe_signal_provider as provider

            locator = self.requests[cell['id']]
            source = json.dumps(locator, sort_keys=True)
            if source not in self.loaded_requests:
                request = descriptor.read(self.root, locator)
                config = request['configuration']
                if 'commit' in config and 'path' in config:
                    config = descriptor.read(self.root, config)
                self.loaded_requests[source] = request, config
            request, config = self.loaded_requests[source]
            plan = request['plan']
            if (plan.get('terminal_reference') or plan['configuration_id'] != config['id']
                    or config['spec']['binding'] != self.binding):
                raise ValueError('H4 exploratory input differs from the fixed PR-DF configuration')
            row = plan['rounds'][cell['m']]
            if (row['m'] != cell['m'] or row['decision'] != 'REQUEST'
                    or row['job']['B_configuration_id'] != config['id']):
                raise ValueError('H4 exploratory input requires a fixed PR-DF round request')
            tail = request.get('tail_descriptor')
            key = json.dumps([config['spec']['L_D'], config['spec']['split'], tail], sort_keys=True)
            if key not in self.df_contexts:
                self.df_contexts[key] = descriptor.context(self.root, config, tail, provider,
                                                            path_for=self.asset_path)
            return self.df_contexts[key], row['job']

        if self.pf_context is None:
            from . import baseline_signal_numerics as pf

            saved, binding, metadata = pf.load_shared_h4(self.root, self.binding, path_for=self.asset_path)
            self.pf_context = pf.Context(self.root, saved, binding, metadata)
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
