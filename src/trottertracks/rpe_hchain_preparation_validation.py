"""Common receipt validation for newly prepared H-chain scopes."""
from functools import wraps
import json
from pathlib import PurePosixPath
import re


LEGACY = 'HCHAIN_PREPARATION_VALIDATION_V1'
COMMON = 'HCHAIN_PREPARATION_VALIDATION_V2'
SIGNAL_RANGE_HOLD = 'HCHAIN_SIGNAL_RANGE_HOLD.json'


def legacy_signal_phase_cache_policy(plan):
    if plan['scope']['system'] == 'H8':
        return dict(phase_keys={'2nd': 1, '4th': 2, '4th(m5_best)': 6}, phase_key_limit=32)
    return None


def declared_saved_preparation_export(plan):
    archive = plan.get('saved_preparation_export')
    provider_archive = (plan.get('provider_contract') or {}).get('saved_preparation_export')
    if isinstance(provider_archive, dict) and 'openblas_coretype' in provider_archive:
        raise ValueError('Declare the saved preparation OpenBLAS core in the fixed PLAN')
    if archive is not None and provider_archive is not None:
        if not isinstance(archive, dict) or {key: value for key, value in archive.items()
                                              if key != 'openblas_coretype'} != provider_archive:
            raise ValueError('Saved preparation export differs from the fixed provider')
    return archive if archive is not None else provider_archive


def legacy_saved_preparation_export():
    return dict(path='inputs/h8_preparation_export.json', key_prefix='faithful:p', hash_field='preparation_hash')


def validate_saved_preparation_export(archive):
    required = {'path', 'key_prefix', 'hash_field'}
    if (not isinstance(archive, dict) or not required <= archive.keys()
            or archive.keys() - required - {'openblas_coretype'}
            or any(not isinstance(value, str) or not value for value in archive.values())
            or PurePosixPath(archive['path']).is_absolute() or '..' in PurePosixPath(archive['path']).parts):
        raise ValueError('Invalid saved preparation export declaration')
    if 'openblas_coretype' in archive and re.fullmatch(r'[A-Z][A-Z0-9_]{0,31}', archive['openblas_coretype']) is None:
        raise ValueError('Invalid OpenBLAS core for saved preparation export')


def saved_preparation_archive(plan):
    archive = declared_saved_preparation_export(plan)
    saved = plan.get('verified_saved_preparations') or {}
    identities = saved and all(isinstance(v, dict) and 'saved' in v for v in saved.values())
    if archive is None:
        # The original export used paired saved/scoped identities without an
        # explicit provider declaration. New providers identify the archive.
        if not identities or plan.get('provider_contract') is not None:
            return None
        archive = legacy_saved_preparation_export()
    if not identities:
        raise ValueError('Declared saved preparation export requires fixed hashes')
    validate_saved_preparation_export(archive)
    return dict(archive, hashes={str(prefix): value['saved'] for prefix, value in saved.items()})


def price_startup_scope(scope, rank, prefixes):
    """Use only the requested circuit prefixes with the same fixed schedules."""
    methods = {}
    for method, rule in scope['methods'].items():
        if method == 'FULL_PF':
            if rank in prefixes:
                methods[method] = rule
            continue
        domain = rule['prefixes']
        wanted = [p for p in (range(rank) if domain == 'all' else domain) if p in prefixes]
        if wanted:
            methods[method] = dict(rule, prefixes=wanted)
    return dict(scope, methods=methods)


def declared_preparation_openblas_core(plan, selected, archive):
    """Match the selected environment to the fixed provider and archive."""
    provider_core = (plan.get('provider_contract') or {}).get('openblas_coretype')
    archive_core = archive.get('openblas_coretype') if archive is not None else None
    if provider_core is not None and archive_core is not None and provider_core != archive_core:
        raise ValueError('Fixed provider and saved preparation export OpenBLAS cores differ')
    declared = archive_core if archive_core is not None else provider_core
    if declared is not None and selected != declared:
        raise ValueError('Fixed PLAN and selected OpenBLAS core differ')
    # Old exports rely on the fixed profile to name their OpenBLAS core.
    if selected is None and archive is not None and all(
            archive.get(key) == value for key, value in legacy_saved_preparation_export().items()):
        raise ValueError('Legacy saved preparation export requires a declared OpenBLAS core')
    return declared


def legacy_preparation_declarations(plan):
    """Fields a fixed H6/H8 PLAN can add without changing its effective settings."""
    declarations = {}
    contract = plan.get('provider_contract') or {}
    if (plan['scope']['system'] in ('H6', 'H8') and 'signal_phase_cache_policy' not in plan
            and 'signal_phase_cache_policy' not in contract):
        declarations['signal_phase_cache_policy'] = legacy_signal_phase_cache_policy(plan)
    if 'saved_preparation_export' not in plan and declared_saved_preparation_export(plan) is None:
        if archive := saved_preparation_archive(plan):
            declarations['saved_preparation_export'] = {key: value for key, value in archive.items() if key != 'hashes'}
    return declarations


def enabled(plan):
    value = plan.get('preparation_validation')
    if value not in (None, LEGACY, COMMON):
        raise ValueError('Unknown H-chain preparation validation')
    return value is not None


def bind_plan(plan):
    if enabled(plan) and plan['preparation_validation'] == COMMON:
        return plan
    # Scientific inputs, sampling and result ownership are unchanged.
    return dict(plan, preparation_validation=COMMON)


def fixed_preparation_additions(previous, current, current_plan):
    """Identify a verified upgrade limited to validation and existing defaults."""
    from .rpe_hchain_scope import fixed_plan
    from .rpe_q3_evaluation import compatible_provider_contract

    if previous['plan']['sha256'] == current['plan']['sha256']:
        return {}
    common_validation = enabled(current_plan)
    _, original = fixed_plan(previous)
    additions = {key: value for key, value in legacy_preparation_declarations(original).items() if key in current_plan}
    # Compare these JSON values strictly, including the types of phase limits and weights.
    if any(json.dumps(current_plan[key], sort_keys=True) != json.dumps(value, sort_keys=True)
           for key, value in additions.items()):
        return {}
    if common_validation and original.get('preparation_validation') != current_plan['preparation_validation']:
        if original.get('preparation_validation') == COMMON:
            return {}
        additions['preparation_validation'] = current_plan['preparation_validation']
    old_contract, new_contract = original.get('provider_contract'), current_plan.get('provider_contract')
    if new_contract is not None and old_contract != new_contract and compatible_provider_contract(
            original.get('binding', {}), old_contract, new_contract):
        additions['provider_contract'] = new_contract
    return additions if dict(original, **additions) == current_plan else {}


def compatible_fixed_plan(previous, current, *, current_plan=None):
    """Use the same compatibility rule for PBS continuation and history."""
    from .rpe_hchain_scope import fixed_plan

    old = previous.get('plan')
    new = current.get('plan')
    if not old or not new:
        return False
    if old['sha256'] == new['sha256']:
        return True
    if not old.get('path') or not new.get('path'):
        return False
    if current_plan is None:
        _, current_plan = fixed_plan(current)
    return bool(fixed_preparation_additions(previous, current, current_plan))


def price_counts(plan, cell, receipt, index):
    """Check the physical inputs and acquisition identity before using X/Y prices."""
    prefix = str(cell['prefix'])
    owner = plan['owner']
    expected = dict(owner=owner, candidate=cell, index=index, compiler=plan['compiler'],
                    cohort=plan.get('price_cohort', 'H6_SCOPE_'+owner),
                    pr_df_price_lowering=plan.get('pr_df_price_lowering') if cell['method']=='PR' else None)
    if 'price_input_sources' in plan:
        expected['price_input_source'] = plan['price_input_sources'][prefix]
    prepared = plan.get('verified_saved_preparations', {}).get(prefix)
    if prepared is not None:
        expected['preparation_hash'] = prepared['scoped'] if isinstance(prepared, dict) else prepared
    for key, value in expected.items():
        if receipt.get(key) != value:
            raise ValueError(f'Scoped price receipt differs for {key}')
    if not isinstance(receipt.get('preparation_hash'), str) or not re.fullmatch(
            r'[0-9a-f]{64}', receipt['preparation_hash']):
        raise ValueError('Scoped price receipt lacks the prepared circuit identity')
    axes = {axis: receipt['axes'][axis]['rz'] for axis in ('X', 'Y')}
    if any(type(value) is not int or value <= 0 for value in axes.values()):
        raise ValueError('Scoped price receipt contains an invalid RZ count')
    return axes


def bind_archived_prices(provider):
    """Apply the common reader to new scopes on the fixed H6/H8 provider."""
    original = provider.receipt_counts
    if getattr(original, '_uses_common_validation', False):
        return

    @wraps(original)
    def counts(plan, cell, path, index):
        if enabled(plan):
            return price_counts(plan, cell, provider.read_price(path), index)
        return original(plan, cell, path, index)

    counts._uses_common_validation = True
    provider.receipt_counts = counts
