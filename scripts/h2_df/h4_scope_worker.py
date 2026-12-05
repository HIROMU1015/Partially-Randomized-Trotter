"""H4 DF10 provider for the shared scoped preparation worker."""
from contextlib import nullcontext
from fractions import Fraction
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts')]

from h2_df_schedule import (calibration_design, case_rows, design_key, digest, enc, exact, group_key,
                            path_count, read, rounds, select_cases)
from h2_df_worker import native_price, pool, preparation_priority, write, write_price
from h2_df_prices import candidate_inputs, features, price_models, ready_batch, receipt_counts, retain, sha

from trottertracks import pr_df_descriptor_extension as descriptor
from trottertracks.rpe_h4_raw_inputs import H4_B0I_SCALAR_SOURCE, prefix_configuration

WORKER_DIR = 'scripts/h2_df'
PACKAGES = {'numpy': '1.26.4', 'qiskit': '1.3.0'}
PROTOTYPE = dict(commit='0defa286c53a1b9acf513be453907bcad83102b3',
                 path='docs/research/d_pr_df_ld7_v0_results_20261116/generation/CONFIGURATION.json')
TARGET = dict(commit='bba150834ca30bdb186fbfd58c55a8d51177b855',
              path='docs/research/h4_pr_physical_error_contract_20261113/PHYSICAL_INPUTS.json', selector=['target'])
TAILS = {
    '0': dict(commit='a0f27c6235e2f802a7430e042aad643c8e2d1307',
              path='docs/research/rpe_prdf_max_width_20261125/DF_TAIL_DESCRIPTOR_LD0.json'),
    '4': dict(commit='c4be72fbe008144f2c9fe08f88360ca449574dbe',
              path='docs/research/h4_pr_multiwidth_optimization_20261117/run01/completion/family_metadata/1da0aedabacb136ca904/DF_TAIL_DESCRIPTOR.json'),
    '6': dict(commit='cb983f84624cdee972dfcb2bbda7dd8e620e4c26',
              path='docs/research/d_pr_candidates_auto_20261116/run01/completion/candidates/20950c2caf36faaf2eb9/DF_TAIL_DESCRIPTOR.json'),
    '8': dict(commit='148f47e89a9e6fcc6b955097a69992b0438cbf88',
              path='docs/research/rpe_reviewed_fleet_20261118/PR_DF_LD8_DESCRIPTOR.json'),
}
LOWERING = dict(commit='e827367629ca6c2920d9d908fc1631314399db86',
                path='src/trottertracks/efficient_controlled_zz.py')
STATE = None


def asset_files():
    index = descriptor.read(ROOT, descriptor.INDEX)
    originals = index['saved_inputs']['H4']['inputs'].values()
    context = index['T20_reference_files']['H4']
    return {Path(row['path']).name: row['sha256'] for row in (*originals, context)}


def saved_metadata(assets):
    files = asset_files()
    for name, sha in files.items():
        if hashlib.sha256((assets / name).read_bytes()).hexdigest() != sha:
            raise ValueError(f'H4 fixed input differs: {name}')
    saved = json.loads((assets / 'H4_context.json').read_bytes())
    binding = descriptor.read(ROOT, PROTOTYPE)['spec']['binding']
    if any(saved['binding'][key] != binding[key] for key in descriptor.BINDING_KEYS):
        raise ValueError('H4 saved context differs from the fixed binding')
    target = descriptor.read(ROOT, TARGET)['reference_solver_energy_ha']
    return saved, binding, target


def source_inputs(assets, scope):
    saved, binding, target = saved_metadata(assets)
    cases = list(case_rows(scope, binding['rank']))
    pr_prefixes = sorted({str(case['prefix']) for case in cases if case['method'] == 'PR_DF'})
    tails, raw_sources = {}, {}
    for key in pr_prefixes:
        tail = TAILS.get(key)
        source = dict(prototype=PROTOTYPE)
        if tail is not None:
            source['tail_descriptor'] = tail
            tails[key] = descriptor.read(ROOT, tail)['descriptor']
        else:
            tails[key] = saved['prefixes'][key]
        raw_sources[key] = dict(source, lambda_R=enc(tails[key]['lambda_R']))
        prefix_configuration(ROOT, binding, int(key), source, raw_sources[key]['lambda_R'])
    scalar_sources = {}
    for prefix in {case['prefix'] for case in cases if case['method'] == 'TRUNCATED_PF'}:
        scalar_sources[str(prefix)] = dict(commit=H4_B0I_SCALAR_SOURCE,
            path=f'docs/research/truncated_pf_t1_results_20261114/run01/prefix_{prefix}.json',
            selector=['tail_coefficients', 'used_c_tail'])
    for source in scalar_sources.values():
        scalar = descriptor.read(ROOT, source)
        if type(scalar) not in (int, float) or not math.isfinite(scalar):
            raise ValueError('Invalid fixed H4 B0I scalar')
    prices = {str(p): digest(dict(binding=binding, prefix=p, pr=raw_sources.get(str(p)),
                 b0i=scalar_sources.get(str(p)), lowering=LOWERING))
              for p in sorted({case['prefix'] for case in cases})}
    return SimpleNamespace(binding=binding, target=target, tails=tails, raw_sources=raw_sources,
                           scalar_sources=scalar_sources, prices=prices, cases=cases)


def startup(assets, scope):
    from importlib.metadata import version

    if {name: version(name) for name in PACKAGES} != PACKAGES:
        raise ValueError('H4 scoped worker requires the fixed NumPy and Qiskit versions')
    if scope['system'] != 'H4':
        raise ValueError('H4 scope required')
    assets = Path(assets)
    state = source_inputs(assets, scope)
    state.compiler = state.binding['compiler']
    state.lambdas = {int(p): Fraction(row['lambda_R']) for p, row in state.tails.items()}
    for case in state.cases:
        case['rounds'] = list(rounds(scope, case, state.lambdas.get(case['prefix'])))
        case['id'] = digest(dict(binding=state.binding, case=case))
    state.assets = assets
    state.preparations, state.pieces = {}, {}
    return state


def scoped_plan(assets, scope, provider_files):
    from trottertracks.rpe_h4_raw_inputs import exploratory_plan

    state = startup(assets, scope)
    contract = dict(system='H4', rank=state.binding['rank'], packages=PACKAGES,
                    provider_directory=WORKER_DIR, worker_module='h4_scope_worker',
                    entry_module='h4_scope_worker', priority_function='preparation_priority',
                    startup_source_files=sorted(provider_files),
                    startup_asset_files=sorted(asset_files()))
    owner = digest(dict(scope=scope, binding=state.binding, contract=contract, source=provider_files))
    plan = dict(scope=scope, cases=state.cases, designs=list(calibration_design(state.cases, scope).values()),
                provider_contract=contract, owner=owner, binding=state.binding,
                target=state.target, compiler=state.compiler, provider_files=provider_files,
                price_input_sources=state.prices,
                adaptive_kappa_mapper={str(p): enc(value) for p, value in state.lambdas.items()})
    plan, index = exploratory_plan(plan, requests={}, prefix_inputs=state.raw_sources or None)
    plan['price_cohort'] = 'H4_SCOPE_' + plan['owner']
    return plan, index


@lru_cache(maxsize=1)
def lowerer():
    from trottertracks.baseline_signal_pipeline import blob

    namespace = {}
    raw = blob(ROOT, LOWERING['commit'], LOWERING['path'])
    exec(compile(raw, LOWERING['path'], 'exec'), namespace)
    return namespace['make_builder_class']


def price(cell, index, cohort):
    from h46_long_time_native import sample_requests
    from h46_new2_native import prepare
    from trotterlib import h46_m5_plan as core
    from h2_scope_backend import use_archived_fingerprint
    from trottertracks import baseline_signal_numerics as pf
    from run_pr_df_candidate_prices import require_tail_lambda

    use_archived_fingerprint()
    from h2_df import h2_df_circuits as circuits

    state = STATE
    prefix, method = cell['prefix'], cell['method']
    if not state.preparations:
        saved, _, _ = pf.load_shared_h4(ROOT, state.binding, path_for=lambda path: state.assets / Path(path).name)
        state.ham = saved.ham
        state.helpers = dict(core=core, sample_requests=sample_requests)
    if prefix not in state.preparations:
        prep = prepare(state.ham, prefix)
        if (prep.ld != prefix or prep.hamiltonian_hash != state.binding['hamiltonian']
                or tuple(prep.deterministic_fragment_indices) != tuple(range(prefix))
                or tuple(prep.randomized_block_indices) != tuple(range(prefix, state.binding['rank']))):
            raise ValueError('Native H4 prefix differs from the saved DF order')
        state.preparations[prefix] = prep
        state.pieces[prefix] = circuits.CircuitPieces(prep)
    prep = state.preparations[prefix]
    tail = 0.0
    lowering = nullcontext()
    if method == 'PR':
        saved = state.tails[str(prefix)]
        require_tail_lambda(saved['lambda_R'], prep.rte_preparation.symbolic_tail.lambda_r,
                            reason='Native H4 tail differs from the fixed signal/price input')
        tail = prep.extracted_identity_coefficient
        if (state.ham.constant + tail).hex() != (state.ham.constant + saved['scalar']).hex():
            raise ValueError('Native H4 total phase differs from the fixed tail scalar')
        builder = lowerer()(circuits.QiskitDFRTEEventCircuitBuilder)
        lowering = patch.object(circuits, 'QiskitDFRTEEventCircuitBuilder', builder)
    elif method == 'B0I':
        tail = descriptor.read(ROOT, state.scalar_sources[str(prefix)])
    with lowering:
        receipt = native_price(state, cell, index, cohort, state.ham.constant + tail)
    return dict(receipt, price_input_source=state.prices[str(prefix)])
