"""One fixed H6 provider startup, using the ordinary identity-only runner."""
import hashlib
import importlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time
import traceback

out = Path(__file__).resolve().parent
preflight = json.loads((out / 'PREFLIGHT.json').read_text())
root = out.parents[1]
if (out / 'RESULT.json').exists():
    raise SystemExit('Startup diagnostic result already exists; do not repeat this invocation')
runner_spec = importlib.util.spec_from_file_location('common_hchain_preparation', root / 'scripts/run_rpe_hchain_preparation.py')
runner = importlib.util.module_from_spec(runner_spec)
runner_spec.loader.exec_module(runner)
plan_bytes = Path(preflight['plan_path']).read_bytes()
assert hashlib.sha256(plan_bytes).hexdigest() == preflight['plan_sha256']
plan = json.loads(plan_bytes)
assert plan['scope']['system'] == 'H6'
assert os.environ['OPENBLAS_CORETYPE'] == 'HASWELL'
for reference in preflight['saved_references']:
    assert hashlib.sha256(Path(reference['path']).read_bytes()).hexdigest() == reference['sha256']
provider_path = Path(preflight['provider']).resolve()
sys.path.insert(0, str(provider_path))
provider = importlib.import_module('h6_scope_worker')
assert Path(provider.__file__).resolve().parent == provider_path
startup = provider.startup
result = dict(status='STARTUP_NOT_ENTERED', startup_calls=0, leaf_calls=0,
              plan_sha256=preflight['plan_sha256'], provider_commit=preflight['provider_commit'],
              common_commit=preflight['common_commit'], openblas_coretype=os.environ['OPENBLAS_CORETYPE'],
              cpu_affinity_count=len(os.sched_getaffinity(0)))


def capture_startup(*args, **kwargs):
    if result['startup_calls']:
        raise RuntimeError('This diagnostic permits only one startup')
    result['startup_calls'] = 1
    result['status'] = 'STARTUP_ENTERED'
    print(json.dumps(dict(event='H6_U01_STARTUP_ENTERED', startup_calls=1, leaf_calls=0)), flush=True)
    state = startup(*args, **kwargs)
    observed = {str(prefix): prep.preparation_hash for prefix, prep in sorted(state.preparations.items())}
    result.update(preparation_hashes=observed,
                  binding_matches=state.binding == plan['binding'],
                  target_matches=state.target == plan['target'],
                  compiler_matches=state.compiler == plan['compiler'])
    comparisons = []
    for reference in preflight['saved_references']:
        comparisons.append(dict(path=reference['path'], sha256=reference['sha256'], kind=reference['kind'],
            prefixes={prefix: dict(expected=expected, observed=observed.get(prefix),
                                   matches=observed.get(prefix) == expected)
                      for prefix, expected in reference['hashes'].items()}))
    result['saved_reference_comparison'] = comparisons
    result['legacy_price_receipts_available'] = preflight['legacy_price_receipts_available']
    print(json.dumps(dict(event='H6_U01_PREPARATION_HASHES', hashes=observed, references=comparisons)), flush=True)
    return state


provider.startup = capture_startup
started = time.monotonic()
exit_code = 1
try:
    result['plan_check'] = runner.run(plan, None, None, Path(preflight['assets']), out, provider,
                                      cpus=1, check_startup=True, check_full_startup=True)
    result['status'] = 'STARTUP_DIAGNOSTIC_COMPLETE'
    exit_code = 0
except runner.StartupMismatch as error:
    result.update(status='STARTUP_IDENTITY_MISMATCH', mismatch_field=error.field)
    traceback.print_exc()
except Exception as error:
    result.update(status='STARTUP_DIAGNOSTIC_FAILED', error=type(error).__name__, detail=str(error))
    traceback.print_exc()
finally:
    result['wall_seconds'] = time.monotonic() - started
    result['runtime'] = {name: sys.modules[name].__version__ for name in ('numpy', 'scipy', 'qiskit') if name in sys.modules}
    (out / 'RESULT.json').write_text(json.dumps(result, indent=2, ensure_ascii=False) + '\n')
    print(json.dumps(dict(event='H6_U01_RESULT', status=result['status'], startup_calls=result['startup_calls'],
                          leaf_calls=result['leaf_calls'], wall_seconds=result['wall_seconds'])), flush=True)
raise SystemExit(exit_code)
