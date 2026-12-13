"""Complete B2-selected PR inputs; never choose LD, kappa, width or shot rules.

Scientific leaves are the published method-specific providers/acquisition paths.
The public API accepts the optimizer's input request/canonical configuration.
"""
from concurrent.futures import Future, ThreadPoolExecutor
from collections import Counter, defaultdict
from contextlib import ExitStack, contextmanager, nullcontext
from copy import deepcopy
from fractions import Fraction
from functools import lru_cache
import hashlib
import ast
import json
import os
import re
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys
import threading
import time

from .rpe_pbs_ledger import ledger_path

from . import pr_candidate_selection as Selection
from .pr_step_price_registry import PRICE_SOURCE_CONFLICT, PRICE_EXTRAPOLATION_HOLD, QUOTE_POLICY_REVISION

controller_context = sys.modules.get('trottertracks.rpe_controller_context')
ROOT=Path(getattr(controller_context, 'fixed_root', None) or globals().get('FIXED_RUN_CODE_ROOT', Path(__file__).resolve().parents[2]))
NATIVE='/home/AbeHiromu/projects/h6-environments/20261012/native-dependency-v2/venv/bin/python'
PRICE='/home/AbeHiromu/projects/Evaluation-of-gate-numbers-for-ground-state-energy-calculations-using-higher-order-product-formulae/venv/bin/python'
D2_VIEW=ROOT.parent/'b2-route-view-d2-c1f95e080'
B_VIEW=ROOT.parent/'d2-auto-b-intake-33e324b'
DF_Q3_VIEW=ROOT.parent/'b2-route-view-d2-23160cc87'
DF_VIEW=ROOT.parent/'d2-pr-df-ld1-m3-acquisition-20261115'
SIGNAL_VIEW=ROOT.parent/'d2-pr-df-ld7-signal-source-fefd-20261116'
A_WORKSPACE=ROOT.parent/'d2-pauli-auto-nodrop-evidence-20261116'
DF_METADATA_SERVICES = ('df-plan', 'df-stage', 'df-bundle')
PBS_METADATA_ENTRY = (Path(__file__).resolve().parents[2]/'scripts/pr_candidate_services.py'
                      if getattr(controller_context, 'release_source', None) else None)
GIT_LOCK=threading.RLock()
IDENTITY=['-c','user.name=HIROMU1015','-c','user.email=u411612g@ecs.osaka-u.ac.jp']
_DF_PRICE_BOOTSTRAP="""
import importlib.util, json, sys
from pathlib import Path
runner, view = sys.argv[1:3]
sys.argv = [runner, *sys.argv[3:]]
sys.path.insert(0, str(Path(runner).resolve().parents[1]/'src'))
import trottertracks
trottertracks.__path__.insert(0, str(Path(view)/'src'/'trottertracks'))
if '--input' in sys.argv:
    from trottertracks.rpe_preparation_paths import resolve
    document = Path(sys.argv[sys.argv.index('--input')+1])
    fixed_inputs = json.loads(document.read_bytes())
    provider = resolve(fixed_inputs['runtime']['provider_root'])
    native = Path(provider)/'src'/'trottertracks'
    if native.is_dir():
        import trottertracks.resource_applicability as resource_applicability
        resource_applicability.__path__.insert(0, str(native/'resource_applicability'))
# Pool jobs resolve functions by module name even with the fork start method.
spec = importlib.util.spec_from_file_location('_rpe_fixed_df_price_runner', runner)
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)
module.FIXED_VIEW = Path(view)
if '--input' in sys.argv and ('freeze' in sys.argv[1:] or 'compare-holdout' in sys.argv[1:]):
    # Retain the original paths for Git receipt reads. Return new evidence
    # under the owned input's directory, including on continuation workers.
    original = (module.ROOT / fixed_inputs['output_directory']).resolve()
    target = document.resolve().parent
    write = module.write
    audit_outputs = {'FROZEN_MODELS.json', 'AXIS_PRICES.json', 'HOLDOUT_COMPARISON.json'}
    def write_audit(path, value):
        path = Path(path)
        if path.parent.resolve() == original and path.name in audit_outputs:
            path = target / path.name
        write(path, value)
    module.write = write_audit
raise SystemExit(module.main())
"""


def max_width_price_bootstrap(helper_root, mapper_source):
    patch=f"""import types, importlib
package=types.ModuleType('_rpe_selected_max_width_price');package.__path__=[{str(Path(helper_root)/'src/trottertracks')!r}];sys.modules[package.__name__]=package
maximum=importlib.import_module(package.__name__+'.pr_df_max_width_price')
fixed_runtime=module.runtime
def runtime():
    selected=fixed_runtime()
    maximum.install(module.ROOT,selected.D,{mapper_source!r})
    return selected
module.runtime=runtime
raise SystemExit(module.main())"""
    return _DF_PRICE_BOOTSTRAP.replace('raise SystemExit(module.main())',patch)


_LEGACY_DF_PRICE_BOOTSTRAP = (
    _DF_PRICE_BOOTSTRAP.split('# Pool jobs resolve functions', 1)[0]
    .replace('import importlib.util, json, sys', 'import json, runpy, sys')
    .replace("    fixed_inputs = json.loads(document.read_bytes())\n"
             "    provider = resolve(fixed_inputs['runtime']['provider_root'])",
             "    provider = resolve(json.loads(document.read_bytes())['runtime']['provider_root'])")
    + "main = runpy.run_path(runner)['main']\n"
      "main.__globals__['FIXED_VIEW'] = Path(view)\n"
      "raise SystemExit(main())\n"
)

_DF_PRICE_STARTUP_RECOVERY_BOOTSTRAP = _DF_PRICE_BOOTSTRAP.replace(
    'raise SystemExit(module.main())',
    """import os
import subprocess
objects = subprocess.check_output(
    ['git', 'rev-parse', '--path-format=absolute', '--git-path', 'objects'],
    cwd=module.ROOT, text=True,
).strip()
alternates = os.environ.get('GIT_ALTERNATE_OBJECT_DIRECTORIES')
os.environ['GIT_ALTERNATE_OBJECT_DIRECTORIES'] = os.pathsep.join(
    value for value in (objects, alternates) if value
)
fixed_runtime = module.runtime
def portable_runtime():
    worker = fixed_runtime()
    if not getattr(worker, '_rpe_paths_bound', False):
        restore = worker.restore
        def restore_from_fixed_inputs(request, inputs, runtime):
            relocated = {name: dict(spec, path=resolve(spec['path'])) for name, spec in inputs.items()}
            return restore(request, relocated, {name: resolve(path) for name, path in runtime.items()})
        worker.restore = restore_from_fixed_inputs
        worker._rpe_paths_bound = True
    return worker
module.runtime = portable_runtime
raise SystemExit(module.main())""",
)

DF_PRICE_FLANKS = Path(__file__).resolve().with_name('rpe_df_price_flanks.py')


def accelerate_df_price_command(command, stage, helper):
    """Wrap newly owned native acquisition commands, leaving audits and saved owners intact."""
    if stage not in ('DF_CALIBRATION', 'DF_HOLDOUT') or _DF_PRICE_BOOTSTRAP not in command:
        return command
    position = command.index(_DF_PRICE_BOOTSTRAP)
    command = list(command)
    command[position] = _DF_PRICE_BOOTSTRAP.removesuffix('raise SystemExit(module.main())\n') + """
import runpy
helper = sys.argv.pop()
with runpy.run_path(helper)['reuse_df_price_flanks'](module):
    raise SystemExit(module.main())
"""
    command.append(str(helper))
    return command


def git(*args,cwd=ROOT):return subprocess.check_output(['git',*args],cwd=cwd,text=True).strip()
def read(p):return json.loads(Path(p).read_text())


def read_completion_state(path):
    """Replay durable transient records, retrying a concurrent checkpoint."""
    path = Path(path)
    journal = path.with_name('STATE_DELTAS.jsonl')
    for _ in range(16):
        with path.open() as stream:
            revision = os.fstat(stream.fileno())
            state = json.load(stream)
        sequence = int(state.get('record_checkpoint_seq', 0))
        gap = False
        try:
            with journal.open('rb') as stream:
                for raw in stream:
                    if not raw.endswith(b'\n'):
                        break
                    event = json.loads(raw)
                    if event['seq'] <= sequence:
                        continue
                    if event['seq'] != sequence + 1:
                        gap = True
                        break
                    state['records'][event['key']] = event['record']
                    sequence = event['seq']
        except FileNotFoundError:
            pass
        current = path.stat()
        if (revision.st_dev,revision.st_ino,revision.st_size,revision.st_mtime_ns,revision.st_ctime_ns)!=(
                current.st_dev,current.st_ino,current.st_size,current.st_mtime_ns,current.st_ctime_ns):
            continue
        if gap:
            raise ValueError('Completion record journal has a sequence gap')
        if sequence:
            state['record_checkpoint_seq'] = sequence
        return state
    raise RuntimeError('Completion checkpoint changed repeatedly during read')


def repair_completion_delta_tail(path):
    """Only the owning controller discards an interrupted final append."""
    if path.is_file():
        with path.open('r+b') as stream:
            while raw := stream.readline():
                if not raw.endswith(b'\n'):
                    stream.seek(-len(raw), 1)
                    stream.truncate()
                    break

class _LargeFixedLocator(Exception):
    pass


_fixed_locator_cache = {}
_fixed_locator_reads = {}
_fixed_locator_bytes = 0
_fixed_locator_lock = threading.Lock()
# Retain the previous 512*256KiB maximum payload memory, but keep small
# fixed objects by bytes rather than evicting every entry at 513 records.
_FIXED_LOCATOR_BUDGET = 512*256*1024


def _remember_fixed_locator(key, raw):
    global _fixed_locator_bytes
    cost = len(raw) + sum(map(len, key)) + 128
    with _fixed_locator_lock:
        if key not in _fixed_locator_cache and _fixed_locator_bytes + cost <= _FIXED_LOCATOR_BUDGET:
            _fixed_locator_cache[key] = raw
            _fixed_locator_bytes += cost


def _fixed_json_locator(root,commit,path):
    key_ = (root,commit,path)
    with _fixed_locator_lock:
        cached = _fixed_locator_cache.get(key_)
        if cached is not None:
            return cached
        pending = _fixed_locator_reads.get(key_)
        owner = pending is None
        if owner:
            pending = _fixed_locator_reads[key_] = Future()
    if not owner:
        return pending.result()
    try:
        raw=subprocess.check_output(['git','show',commit+':'+path],cwd=root)
        if len(raw)>_FIXED_LOCATOR_BUDGET:raise _LargeFixedLocator(raw)
        _remember_fixed_locator(key_, raw)
        pending.set_result(raw)
        return raw
    except BaseException as error:
        pending.set_exception(error)
        raise
    finally:
        with _fixed_locator_lock:
            del _fixed_locator_reads[key_]


_fixed_schedule_cache={}
_fixed_schedule_bytes=0
_prefetched_round_orders = {}


def fixed_schedule_keys(locator,config):
    from . import rpe_method_optimizer as O
    global _fixed_schedule_bytes
    commit=locator.get('commit','')
    if len(commit) not in (40,64) or any(c not in '0123456789abcdef' for c in commit):
        return O.schedule_keys(config)
    cache_key=(str(ROOT.resolve()),commit,locator['path'],json.dumps(locator.get('selector',[]),sort_keys=True))
    with _fixed_locator_lock:
        saved=_fixed_schedule_cache.get(cache_key)
    if saved is not None:return list(saved)
    keys=O.schedule_keys(config);cost=sum(len(k.encode()) for k in keys)+256
    with _fixed_locator_lock:
        if cache_key not in _fixed_schedule_cache and _fixed_schedule_bytes+cost<=32*1024**2:
            _fixed_schedule_cache[cache_key]=tuple(keys);_fixed_schedule_bytes+=cost
    return keys


def _clear_fixed_locator_cache():
    global _fixed_locator_bytes, _fixed_schedule_bytes
    with _fixed_locator_lock:
        _fixed_locator_cache.clear();_fixed_locator_bytes=0
        _fixed_schedule_cache.clear();_fixed_schedule_bytes=0
        _prefetched_round_orders.clear()
    fixed_physical_round_order.cache_clear()


_fixed_json_locator.cache_clear = _clear_fixed_locator_cache


def value(loc):
    commit=loc['commit'];path=loc['path']
    if len(commit) in (40,64) and all(c in '0123456789abcdef' for c in commit):
        try:raw=_fixed_json_locator(str(ROOT.resolve()),commit,path)
        except _LargeFixedLocator as error:raw=error.args[0]  # exceptions are never cached
    else:raw=subprocess.check_output(['git','show',commit+':'+path],cwd=ROOT)
    return _select_locator_value(raw, loc)


def _select_locator_value(raw, loc):
    x=json.loads(raw)
    for k in loc.get('selector',[]):x=x[k]
    return x


def _install_input_keys(locators):
    for locator in locators:
        if not isinstance(locator, dict):
            continue
        commit, path = locator.get('commit'), locator.get('path')
        if (isinstance(path, str) and not any(c in path for c in '\n\r\0')
                and isinstance(commit, str) and re.fullmatch(r'(?:[0-9a-f]{40}|[0-9a-f]{64})', commit)):
            yield commit, path


def _install_input_locators(record):
    intake = record.get('intake') or {}
    signal = record.get('signal') or {}
    parent = (record.get('request') or {}).get('horizon_parent') or {}
    return (record.get('configuration'), record.get('quote'), intake.get('configuration'), intake.get('signal_packet'),
            signal.get('configuration_source'), signal.get('packet_source'), parent.get('configuration'),
            parent.get('signal_packet'))


def _ready_installation_inputs(records):
    """Keep one slice of immutable inputs available even if the shared cache is full."""
    ready = (record for record in records if record['status'] == 'READY_FOR_SEARCH')
    if os.environ.get('RPE_PBS_INDEPENDENT_PREPARATION') != '1':
        yield from ((record, value) for record in ready)
        return

    from itertools import islice
    from .rpe_method_optimizer import _read_git_blobs

    root = str(ROOT.resolve())
    while batch := list(islice(ready, 8)):
        keys = dict.fromkeys(key for record in batch for key in _install_input_keys(_install_input_locators(record)))
        with _fixed_locator_lock:
            missing = [key for key in keys if (root, *key) not in _fixed_locator_cache]
        blobs = {}
        if len(missing) > 1:
            try:
                blobs = _read_git_blobs(root, missing, timeout=5)
            except (OSError, ValueError, subprocess.SubprocessError):
                pass  # The canonical reader retains the diagnostic and all existing checks.

        def read_value(locator):
            raw = blobs.get((locator['commit'], locator['path']))
            return value(locator) if raw is None else _select_locator_value(raw, locator)

        yield from ((record, read_value) for record in batch)


def intake_locators(record, read_value=None):
    """Keep the locators covered by the binding receipt after an input relocation."""
    read_value = read_value or value
    intake = record['intake']
    signal = record['signal']
    configuration = intake['configuration']
    packet = intake['signal_packet']
    for supplied, checked in (
            (signal.get('configuration_source') or record['configuration'], configuration),
            (signal['packet_source'], packet)):
        if supplied == checked:
            continue
        expected = json.dumps(read_value(supplied), sort_keys=True, allow_nan=False)
        observed = json.dumps(read_value(checked), sort_keys=True, allow_nan=False)
        if observed != expected:
            raise ValueError('Prepared input differs from its canonical intake receipt')
    return configuration, packet

def dec(v):return Fraction(int(v['numerator']),int(v['denominator']))if isinstance(v,dict)else Fraction(v)
def enc(v):v=Fraction(v);return dict(numerator=v.numerator,denominator=v.denominator)
def put(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);s=json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False)+'\n'
    if p.exists()and p.read_text()==s:return
    tmp=p.with_name(p.name+'.tmp-'+str(os.getpid())+'-'+str(threading.get_ident()));tmp.write_text(s);tmp.replace(p)
def key(x):return hashlib.sha256(json.dumps(x,sort_keys=True,default=str).encode()).hexdigest()[:20]
def rel(p):return str(Path(p).resolve().relative_to(ROOT))


def publish(paths,message):
    with GIT_LOCK:
        selected=[rel(p)for p in paths if Path(p).exists()]
        if selected:
            git('add','--sparse','--',*selected)
            if git('diff','--cached','--name-only','--',*selected):
                git(*IDENTITY,'commit','--only','-q','-m',message+' [skip ci]','--',*selected)
        return git('rev-parse','HEAD')


def physical_evaluation_contract(config):
    """Exact schedule/family contract, independent of declared width and kappa.

    Requested parameters act through the mapper's physical rounds. Administrative
    configuration IDs are removed; H/state, dictionary and law SOURCE, target,
    error/decoder/profile contracts and actual steps remain part of equality.
    """
    spec=deepcopy(config['spec'])
    for field in ('kappa','delta_pf','delta_over_h'):spec.pop(field,None)
    # DF keeps the original mapper input as provenance as well as the resolved
    # spec. Its declared width/kappa are not extra physical conditions.
    if isinstance(spec.get('A_input'),dict):
        spec['A_input'].pop('kappa_paper',None)
        design=spec['A_input'].get('design',{})
        for field in ('delta','delta_pf','delta_over_h','requested_delta_pf'):design.pop(field,None)
    rows=[]
    for row in sorted(config['rounds'],key=lambda r:r['m']):
        physical=deepcopy(row.get('physical_candidate',{}));physical.pop('id',None)
        candidate=deepcopy(row.get('candidate',{}));candidate.pop('id',None)
        if physical:
            # The physical recipe itself is retained above, so its derived
            # identifier is not an independent scientific condition.
            candidate.pop('source_candidate_id',None)
        law=deepcopy(row.get('law_binding'))
        if isinstance(law,dict):
            for field in ('configuration_id','candidate_id'):
                law.pop(field,None)
            if isinstance(law.get('kappa'),dict):
                law['kappa'].pop('value',None)
            declaration=(law.get('definition') or {}).get('A_declaration')
            if physical and isinstance(declaration,dict):
                declaration.pop('candidate_id',None)
        rows.append(dict(m=row['m'],T=row['T'],q=row['q_PF'],R=row['R_outer'],
            actual_delta_pf=row['actual_delta_pf'],structure=row['structure'],
            law_binding=law,physical_candidate=physical,candidate=candidate))
    return dict(spec=spec,rounds=rows)


def physical_round_order(config):
    """Necessary equality test before comparing the complete physical contract."""
    return tuple((row['m'], row['q_PF'], row['R_outer']) for row in sorted(config['rounds'], key=lambda r: r['m']))


@lru_cache(maxsize=2048)
def fixed_physical_round_order(root, commit, path, selector):
    with _fixed_locator_lock:
        warmed = _prefetched_round_orders.get((root, commit, path, selector))
    if warmed is not None:
        return warmed
    try:
        raw = _fixed_json_locator(root, commit, path)
    except _LargeFixedLocator as error:
        raw = error.args[0]
    config = json.loads(raw)
    for key in selector:
        config = config[key]
    return physical_round_order(config)


def matching_physical_configuration(root, locator, rounds, contract):
    commit = locator.get('commit')
    if isinstance(commit, str) and re.fullmatch(r'[0-9a-f]{40}|[0-9a-f]{64}', commit):
        order = fixed_physical_round_order(root, commit, locator['path'], tuple(locator.get('selector', ())))
        if order != rounds:
            return False
    return physical_evaluation_contract(value(locator)) == contract


def _history_locator_key(root, locator):
    commit, path = locator.get('commit'), locator.get('path')
    selector = locator.get('selector', ())
    if (isinstance(commit, str) and re.fullmatch(r'[0-9a-f]{40}|[0-9a-f]{64}', commit)
            and isinstance(path, str) and not any(c in path for c in '\r\n\x00')
            and isinstance(selector, (tuple, list)) and all(type(key) in (str, int) for key in selector)):
        return root, commit, path, tuple(selector)
    return None


def _warm_history_orders(root, keys):
    from .rpe_method_optimizer import _read_git_blobs

    with _fixed_locator_lock:
        missing = {key: _fixed_locator_cache.get(key[:3]) for key in keys if key not in _prefetched_round_orders}
    if not missing:
        return 0
    try:
        blobs = _read_git_blobs(root, [key[1:3] for key, raw in missing.items() if raw is None], timeout=5)
    except (OSError, ValueError, subprocess.SubprocessError):
        return 0  # The original exact lookup handles unavailable input on demand.
    orders = {}
    for identity, raw in missing.items():
        if raw is None:
            raw = blobs.get(identity[1:3])
        if raw is None:
            continue
        try:
            document = _select_locator_value(raw, {'selector': identity[-1]})
            orders[identity] = physical_round_order(document)
        except (ValueError, TypeError, KeyError, IndexError):
            continue  # A bad entry cannot be used to rule out exact equality.
    with _fixed_locator_lock:
        _prefetched_round_orders.update(orders)
        while len(_prefetched_round_orders) > 4096:
            _prefetched_round_orders.pop(next(iter(_prefetched_round_orders)))
    return len(orders)


def possible_physical_history(root, records, rounds, check_stop):
    """Reject only differing orders read from immutable blobs, retaining priority."""
    from itertools import islice

    pending = iter(records)
    while batch := list(islice(pending, 16)):
        check_stop()
        keys = [_history_locator_key(root, record['configuration']) for record in batch]
        _warm_history_orders(root, (key for key in keys if key is not None))
        with _fixed_locator_lock:
            orders = [_prefetched_round_orders.get(key) for key in keys]
        for record, order in zip(batch, orders, strict=True):
            if order is None or order == rounds:
                yield record


class Held(Exception):pass


def existing_df_price_owner(directory):
    """Do not defer a price leaf that already has execution or saved evidence."""
    for stage in ('DF_CALIBRATION', 'DF_MODEL_FREEZE', 'DF_HOLDOUT'):
        for suffix in ('.DISTRIBUTED.json', '.STARTED.json', '.RETURN.json'):
            if next(directory.rglob(stage+suffix), None) is not None:
                return True
    return next(directory.rglob('PRICE_EVIDENCE.json'), None) is not None



def defer_new_df_price(request, quote, directory, *, exploratory):
    return (exploratory and request.get('method') == 'PR_DF' and not quote['complete']
            and not existing_df_price_owner(directory))

def preparation_failure_class(reason, evidence=None):
    """Classify diagnostics separately from the existing no-retry guard."""
    evidence = evidence or {}
    if 'NUMERICAL_GATE' in reason or evidence.get('failed_signal_rounds'):
        return 'SCIENTIFIC_NUMERICAL_FAILURE'
    if evidence.get('action') in ('RECOVER_ORIGINAL_ATTEMPT', 'CHECK_ORIGINAL_REQUEST', 'CHECK_ORIGINAL_OUTPUT'):
        return 'EXECUTION_OWNERSHIP_UNRESOLVED'
    if 'STAGE_FAILED:' in reason or 'NO_AUTOMATIC_RETRY' in reason:
        return 'TECHNICAL_OR_EXECUTION_FAILURE_REQUIRES_RECONCILIATION'
    if reason.startswith(('PRICE_', 'DF_PRICE_ACTION_UNAVAILABLE')):
        return 'PRICE_EVIDENCE_REQUIRED'
    if reason.startswith('DISTRIBUTED_PREPARATION_OPERATIONAL_HOLD:'):
        return 'OPERATIONAL_WAIT'
    return 'TECHNICAL_INPUT_OR_TOOL_FAILURE'

def preparation_retry_protected(record):
    """Keep old no-retry evidence, independently of the scientific diagnosis."""
    return bool(record.get('retry_protected', record.get('scientific_failure', False)))


def metadata_only_failure(directory):
    """Prove that a failed leaf never entered the scientific execution path.

    Never infer non-execution merely from a missing OUTCOME. A metadata process
    must have a return receipt and no science, distributed or STOP marker.
    """
    directory = Path(directory)
    if not directory.is_dir() or any(next(directory.rglob(pattern), None) is not None
            for pattern in ('*.DISTRIBUTED.json', '*STOP*.json', 'SCIENTIFIC_STARTING.json')):
        return False
    try:
        markers = list(directory.rglob('*.STARTED.json'))
        if not markers:
            return False
        failed = False
        for marker in markers:
            started = read(marker)
            receipt = read(marker.with_name(marker.name.replace('.STARTED.json', '.RETURN.json')))
            if (started.get('science') is not False or receipt.get('source') != started.get('source')
                    or type(receipt.get('returncode')) is not int or receipt.get('signal') is not None):
                return False
            failed |= receipt['returncode'] != 0
        return failed
    except (OSError, ValueError, TypeError, KeyError):
        return False


class PreparationWait(Held):
    """A stage can be checked again through its original request and owner."""

    def __init__(self, message, *, job_id=None):
        super().__init__(message)
        self.job_id = job_id

class DFOriginalPriceAttempt(Held):
    def __init__(self, marker):
        self.marker = marker
        super().__init__(DF_PRICE_UNAVAILABLE+' ORIGINAL_PRICE_ATTEMPT_REQUIRES_RECEIPT:'+str(marker))


class PreparationYield(Exception):
    """No new stage started; an orchestration failure requested a boundary yield."""




PRICE_HOLD_FIELDS = {
    PRICE_SOURCE_CONFLICT: 'conflicting_price_axes',
    PRICE_EXTRAPOLATION_HOLD: 'extrapolated_price_axes',
}
DF_PRICE_UNAVAILABLE = 'DF_PRICE_ACTION_UNAVAILABLE:'
DF_PRICE_RECHECK_STATES = frozenset(('PRICE_ACTION_UNAVAILABLE', 'PRICE_NOT_EVALUATED'))


def price_source_holds(quote):
    holds = {}
    for row in quote.get('rows', []):
        if row.get('unit_price_RZ') is not None:
            continue
        needs = row.get('needs') or {}
        for reason in needs.get('reasons', []):
            if reason in PRICE_HOLD_FIELDS:
                item = dict(m=row['m'], axis=row['axis'], entry_ids=needs.get('entry_ids', []))
                if 'extrapolation' in needs:
                    item['extrapolation'] = needs['extrapolation']
                holds.setdefault(reason, []).append(item)
    return holds


def price_hold_reason(holds):
    return 'PRICE_EVIDENCE_REQUIRED:' + ','.join(sorted(holds))


def record_price_holds(record, holds):
    for reason, field in PRICE_HOLD_FIELDS.items():
        if reason in holds:
            record[field] = holds[reason]
        else:
            record.pop(field, None)


class Completion:
    def path(self,name):
        value=getattr(self,"settings",{}).get("controller_paths",{}).get(name,globals()[name])
        return str(value) if name in ("NATIVE","PRICE") else Path(value)

    def __init__(self,directory,settings):
        self.directory=Path(directory).resolve();self.directory.mkdir(parents=True,exist_ok=True)
        self.settings=settings
        self.state_path=self.directory/'STATE.json'
        prior=read_completion_state(self.state_path)if self.state_path.exists()else None
        self.source=settings.get('source')or (prior or{}).get('source')or git('rev-parse','HEAD')
        self.state=prior or dict(schema='PR_CANDIDATE_COMPLETION_V1',source=self.source,records={})
        imported=settings.get('resume_preparation_from')
        if not prior and imported:
            saved=value(imported)
            # Only terminal READY evidence crosses a technical source epoch.
            # Failed stages and their original STOPs remain in the old state.
            self.state['records']={k:dict(r,reused_from=imported) for k,r in saved['records'].items()
                                   if r['status']=='READY_FOR_SEARCH'}
        if not prior:
            for locator in settings.get('protected_stops_from',()):
                for k,record in value(locator)['records'].items():
                    if preparation_retry_protected(record):
                        self.state['records'].setdefault(k,dict(record,reused_from=locator))
            for repair in settings.get('metadata_repair_from', ()):
                path=Path(repair['state_file']).resolve()
                if hashlib.sha256(path.read_bytes()).hexdigest()!=repair['sha256']:
                    raise ValueError('Metadata repair state changed')
                failed=read(path)
                for identifier in repair['record_keys']:
                    record=failed['records'][identifier]
                    directory=path.parent/'candidates'/identifier
                    if not self.metadata_path_failure(record,directory):
                        raise ValueError('Metadata repair would retry a scientific or ambiguous failure: '+identifier)
                    carried=self.state['records'].get(identifier)
                    if carried is not None and carried.get('status') == 'READY_FOR_SEARCH':
                        # A verified newer snapshot has already completed this
                        # old metadata repair. Never discard its usable result.
                        continue
                    if carried is not None and {k:v for k,v in carried.items() if k!='reused_from'}!={k:v for k,v in record.items() if k!='reused_from'}:
                        raise ValueError('Metadata repair does not match the preserved failure: '+identifier)
                    self.state.setdefault('metadata_repairs',{})[identifier]=dict(
                        original_record=deepcopy(record),state_file=str(path),sha256=repair['sha256'],
                        reason='NONSCIENTIFIC_DF_PLAN_PATH_REPAIR')
                    self.state['records'].pop(identifier,None)
            from .rpe_preparation_repair import retry_records
            self.state['records'], repairs = retry_records(
                self.state['records'], settings.get('preparation_retry_from', ()))
            if repairs:
                self.state['preparation_repairs'] = repairs
        if self.state['source']!=self.source:raise ValueError('Completion SOURCE changed; preserve prior state')
        self.lock=threading.RLock()
        repair_completion_delta_tail(self.state_path.with_name('STATE_DELTAS.jsonl'))
        self.pauli_price_lock=threading.RLock()
        self.pauli_metadata_lock=threading.RLock()
        self.stage_executor=None
        self.shared_preparation_locks={}
        self.fixed_df_prefixes=set()
        if os.environ.get('RPE_PBS_INDEPENDENT_PREPARATION') == '1':
            from .rpe_q3_resources import controller_metadata_workers
            from .rpe_readiness_io import ReadinessIOLane
            self.df_metadata_condition = threading.Condition()
            self.df_metadata_limit = controller_metadata_workers(concurrent_producers=3)
            self.df_metadata_lane = ReadinessIOLane(min(2, self.df_metadata_limit))
            self.df_metadata_active = 0
            self.df_metadata_active_plans = 0
            self.df_metadata_waiting_for_delivery = 0
            self.df_metadata_waiting_for_plans = 0
            self.df_metadata_last_delivery = False
        self.registry=self.directory/'PRICE_RULES_REGISTRY.json'
        if not self.registry.exists():
            provided=settings.get('price_registry_source')or settings.get('price_registry_file')
            if provided:
                initial=value(provided)if isinstance(provided,dict)else read(Path(provided))
                extra=dict(entries=[])
            else:
                initial=value(dict(commit='c1f95e0806f5478a1ee5ce9ecb148ce9d10461aa',path='configs/pr_price_rules/h4_saved_rules.json'))
                extra=value(dict(commit='54b4353b9',path='docs/research/b2_pauli_calibration_20261116/PRICE_RULES_REGISTRY_EXTENDED.json'))
            by={e['name']:e for e in initial['entries']};by.update({e['name']:e for e in extra['entries']})
            if imported:
                previous=Path(imported['path']).with_name('PRICE_RULES_REGISTRY.json')
                saved_registry=value(dict(commit=imported['commit'],path=str(previous)))
                if provided:
                    for entry in saved_registry['entries']:by.setdefault(entry['name'],entry)
                else:by.update({e['name']:e for e in saved_registry['entries']})
            put(self.registry,dict(initial,entries=list(by.values())))
        self.step_registry_path=self.directory/'STEP_PRICE_RULES.json'
        if settings.get('price_evidence_results'):
            self.ingest_price_results()

    def saved_signal_packets(self,method):
        name='saved_pauli_packets'if method=='PR_PAULI'else'saved_df_bundles'
        packets=list(getattr(self,'settings',{}).get(name,[]))
        for record in list(getattr(self,'state',{}).get('records',{}).values()):
            signal=record.get('signal')or{}
            loc=signal.get('packet_source')
            if record.get('method')==method and loc and loc not in packets and not signal.get('closure_screening_rounds'):
                packets.append(loc)
        return packets

    @staticmethod
    def metadata_path_failure(record,directory):
        """Only a recorded DF metadata lookup failure may start fresh metadata."""
        if (record.get('method')=='PR_DF' and record.get('status')=='HELD_TECHNICAL_FAILURE'
                and str(record.get('reason','')).startswith('CalledProcessError: Command ')):
            return Completion.metadata_git_input_failure(record,directory)
        if (record.get('method')!='PR_DF' or record.get('status')!='HELD_WITH_REASON'
                or not str(record.get('reason','')).startswith('STAGE_FAILED:df-plan:')):
            return False
        try:
            if not (directory/'df-plan.log').is_file():
                # An inherited hold retains its original absolute log path.
                # Resolve it only from a normally stopped owner; never inspect
                # past a new local scientific attempt.
                if any(directory.rglob('*.STARTED.json')):return False
                original=Path(record['reason'].split(':',4)[-1])
                if (not original.is_absolute() or original.name!='df-plan.log'
                        or original.parent.name!=directory.name or original.parent.parent.name!='candidates'):return False
                parent=original.parents[3]
                launch=read(parent/'LAUNCH.json');ended=read(parent/'EXIT.json')
                if (read(parent/'STOP_REQUESTED.json').get('reason')!='USER_REQUESTED_STOP'
                        or launch.get('invocation_id')!=ended.get('invocation_id')
                        or ended.get('returncode')not in(0,-2)
                        or read(parent/'distributed/relay/STATUS.json').get('stopped')is not True):return False
                directory=original.parent
            markers=list(directory.rglob('*.STARTED.json'))
            descriptor=directory/'DF_TAIL_DESCRIPTOR.STARTED.json'
            if descriptor in markers:
                # A completed descriptor is immutable evidence, not a failed
                # science leaf to retry. Only the later metadata lookup is
                # being repaired; the descriptor must remain reusable.
                from .pr_df_descriptor_extension import validate
                started=read(descriptor);document=read(directory/'DF_TAIL_DESCRIPTOR.json')
                returned=read(directory/'DF_DESCRIPTOR.RETURN.json')
                if ((directory/'DF_TAIL_DESCRIPTOR.STOP.json').exists()
                        or returned.get('returncode')!=0 or returned.get('signal')is not None
                        or returned.get('automatic_retry')is not False or not returned.get('job_id')
                        or started.get('source')!=document.get('execution_source')
                        or started.get('configuration')!=document.get('configuration_source')
                        or started.get('prefix')!=document.get('prefix')
                        or returned.get('source')!=document['execution_source']['commit']):return False
                validate(document,{},read(directory/'CONFIGURATION.json'))
                markers.remove(descriptor)
            if not markers or any(p.parent!=directory or read(p).get('science') is not False for p in markers):return False
            for marker in markers:
                stage=marker.name.removesuffix('.STARTED.json')
                if stage not in ('df-generate','DF_GENERATE_WITH_DESCRIPTOR','INITIAL_QUOTE','df-plan'):return False
                receipt=read(directory/(stage+'.RETURN.json'))
                if receipt.get('signal') is not None or receipt.get('returncode')!=(1 if stage=='df-plan'else 0):return False
            if not {'df-generate.STARTED.json','INITIAL_QUOTE.STARTED.json','df-plan.STARTED.json'} <= {p.name for p in markers}:
                return False
            if (directory/'df-plan.json').exists():return False
            log=(directory/'df-plan.log').read_text()
            return ("FileNotFoundError: [Errno 2] No such file or directory:" in log
                    or ("KeyError: 'means'" in log and 'validated_packet_index' in log))
        except (OSError,ValueError,KeyError,TypeError):
            return False

    @staticmethod
    def metadata_git_input_failure(record,directory):
        """Re-resolve a missing committed physical twin before any science leaf."""
        expected={'df-generate.STARTED.json','df-generate.RETURN.json','df-generate.json',
                  'df-generate.INPUT.json','df-generate.log','CONFIGURATION.json'}
        if {p.relative_to(directory).as_posix() for p in directory.rglob('*') if p.is_file()}!=expected:
            return False
        try:
            reason=record['reason'];prefix='CalledProcessError: Command ';suffix=' returned non-zero exit status 128.'
            if not reason.endswith(suffix):return False
            literal=reason[len(prefix):-len(suffix)]
            if not literal.startswith("'[") or not literal.endswith("]'"):return False
            command=ast.literal_eval(literal[1:-1])
            if (not isinstance(command,list) or len(command)!=3 or command[:2]!=['git','show']
                    or not isinstance(command[2],str) or ':' not in command[2]):return False
            commit,path=command[2].split(':',1)
            if (len(commit)!=40 or any(c not in '0123456789abcdef' for c in commit)
                    or Path(path).is_absolute() or '..' in Path(path).parts
                    or Path(path).name!='CONFIGURATION.json'):return False
            started=read(directory/'df-generate.STARTED.json');receipt=read(directory/'df-generate.RETURN.json')
            generated=read(directory/'df-generate.json');config=read(directory/'CONFIGURATION.json')
            if (started.get('science') is not False or receipt.get('returncode')!=0 or receipt.get('signal') is not None
                    or generated.get('status')!='CONFIGURATION_READY' or generated.get('configuration')!=config):return False
            design=record['request']['design'];spec=config['spec']
            if (spec['L_D']!=design['L_D'] or spec['formula']!=design['formula']
                    or dec(spec['kappa']['value'])!=dec(design['kappa'])
                    or dec(spec['delta_pf'])!=dec(design['delta_pf'])):return False
            recovered=json.loads(git('show',command[2]))
            state=read_completion_state(directory.parent.parent/'STATE.json')
            matched=[r for r in state['records'].values() if r.get('method')=='PR_DF'
                     and r.get('configuration')==dict(commit=commit,path=path)]
            if not matched:return False
            for previous in matched:
                wanted=previous['request']['design'];actual=recovered['spec']
                if (previous.get('configuration_id')!=recovered.get('id')
                        or actual['L_D']!=wanted['L_D'] or actual['formula']!=wanted['formula']
                        or dec(actual['kappa']['value'])!=dec(wanted['kappa'])
                        or dec(actual['delta_pf'])!=dec(wanted['delta_pf'])):return False
            return True
        except (OSError,ValueError,KeyError,TypeError,SyntaxError,subprocess.CalledProcessError):
            return False

    def _step_rules(self):
        """The partial-step registry is independent of the legacy 26-axis rule."""
        from .pr_price_rules import GitReader
        from .pr_step_price_registry import StepPriceRegistry
        path=getattr(self,'step_registry_path',self.directory/'STEP_PRICE_RULES.json')
        return StepPriceRegistry(GitReader(ROOT), read(self.registry), state=read(path) if path.exists() else None,
                                 exploratory=getattr(self, 'settings', {}).get('exploratory_cost') is True)

    def ingest_price_results(self,packages=None):
        """Accept fixed audited results once; never launch a calibration here."""
        observe_prior = packages is None
        packages=(getattr(self,'settings',{}).get('price_evidence_results',[])if observe_prior else packages)
        roots=self.df_price_owner_roots() if observe_prior else []
        if not packages and not roots:return []
        with self.lock:
            pending = {action['group_id'] for row in self.state['records'].values()
                       if row.get('method')=='PR_DF' and row['status'] in DF_PRICE_RECHECK_STATES
                       for action in row.get('price_actions', ()) if action.get('group_id')} if roots else set()
            if not packages and not pending:return []
            registry_lock=getattr(self,'_step_registry_lock',None)
            if registry_lock is None:registry_lock=self._step_registry_lock=threading.Lock()
        # Only writers of this registry serialize. Candidate state and other
        # completion lanes remain available while audited Git inputs are read.
        with registry_lock:
            legacy_before=read(self.registry)
            rules=self._step_rules();answers=[rules.ingest(item)for item in packages]
            if pending:
                known={key(e['provenance']) for e in rules.state['entries']}
                for root in roots:
                    for gid in pending:
                        owner=root/'df-price-owners'/(gid+'.json')
                        try:
                            saved=read(Path(read(owner)['directory'])/'PRICE_EVIDENCE.json')
                            fields=('inputs_source','model_source','price_source','holdout_source')
                            token=key({k:saved.get(k) for k in fields})
                            if token not in known:
                                answers.append(rules.ingest(saved))
                                known.add(token)
                        except FileNotFoundError:
                            continue
                        except (ValueError,KeyError,TypeError,OSError,subprocess.CalledProcessError) as error:
                            self.log(event='DF_PRIOR_PRICE_EVIDENCE_UNAVAILABLE',group=gid,reason=str(error))
            if answers:
                if read(self.registry)!=legacy_before:raise ValueError('Legacy price registry changed during evidence intake; recheck metadata')
                put(getattr(self,'step_registry_path',self.directory/'STEP_PRICE_RULES.json'),rules.state)
        return answers

    def common_pauli_model_terms(self, configurations):
        from .pauli_calibration_request import implementation
        step=self._step_rules()
        rules=step.api['PriceRules'](step.reader,step.registry)
        out={}
        for key,config in configurations.items():
            try:
                terms=step.common_pauli_model_terms(config,implementation(),rules=rules)
            except (KeyError,ValueError,TypeError):
                terms=None
            if terms is not None:
                out[key]=terms
        return out

    def price_registry_digest(self):
        path=getattr(self,'step_registry_path',self.directory/'STEP_PRICE_RULES.json')
        return key(dict(legacy=read(self.registry),steps=read(path)if path.exists()else None,
                        quote_policy_revision=QUOTE_POLICY_REVISION))

    def price_deferred_keys(self):
        with self.lock:
            distributed = getattr(self, 'stage_executor', None) is not None
            waiting = [record for record in self.state['records'].values()
                       if (record.get('signal_deferred_for_price') and record['status']=='WAITING_INPUTS'
                           and not (distributed and record['method']=='PR_PAULI' and not record.get('signal')))
                       or record['status'] in DF_PRICE_RECHECK_STATES]
            if not waiting:
                return set()
            digest = self.price_registry_digest()
            return {record['key'] for record in waiting if self.price_evidence_unchanged(record, digest)
                    and not (self.settings.get('exploratory_cost') and record.get('intake') and record.get('signal')
                             and not preparation_retry_protected(record))}

    def deferred_stage_keys(self):
        """Check whether saved exact UNKNOWN owners are still unresolved."""
        runtime = getattr(self, 'stage_executor', None)
        store = getattr(getattr(runtime, 'executor', None), 'store', None)
        if store is None:
            return set()
        with self.lock:
            waiting = [(record['key'], record['preparation_recovery'])
                       for record in self.state['records'].values()
                       if record.get('signal') and record.get('intake')
                       and record['status'] == 'WAITING_DISTRIBUTED_PREPARATION'
                       and (record.get('preparation_recovery') or {}).get('state') == 'UNKNOWN']
        if not waiting:
            return set()
        with self.lock:
            repairable = {key for key, _ in waiting
                          if self.recoverable_transport(self.state['records'][key])}
        with store._connection() as db:
            return {key for key, evidence in waiting if key not in repairable and evidence.get('attempt_id') and
                    db.execute("SELECT 1 FROM jobs WHERE job_id=? AND state='UNKNOWN' AND attempt_id=?",
                               (evidence['job_id'], evidence['attempt_id'])).fetchone()}

    def metadata_revision(self):
        paths = [Path(__file__), Path(globals().get('FIXED_RUN_PR_PRICE_SERVICE') or ROOT/'scripts/pr_candidate_services.py')]
        if PBS_METADATA_ENTRY is not None and PBS_METADATA_ENTRY not in paths:
            paths.append(PBS_METADATA_ENTRY)
        for name in ('NATIVE', 'PRICE'):
            path = Path(self.path(name))
            try:
                stat = path.stat()
                paths.append((str(path), stat.st_size, stat.st_mtime_ns))
            except OSError:
                paths.append((str(path), None))
        data = [self.source, self.settings.get('controller_paths', {}), self.settings.get('df_max_width_source')]
        for path in paths:
            data.append(hashlib.sha256(path.read_bytes()).hexdigest() if isinstance(path, Path) and path.is_file() else str(path))
        return hashlib.sha256(json.dumps(data, sort_keys=True, default=str).encode()).hexdigest()

    def metadata_retry_path(self, record):
        """Reopen only an exited metadata tool after its selected implementation changes."""
        if (str(record.get('status','')).startswith('STOP')
                or getattr(self, 'stop_requested', lambda: False)()
                or record.get('failure_class') != 'TECHNICAL_INPUT_OR_TOOL_FAILURE'
                or not record.get('metadata_revision') or not record.get('directory')):
            return None
        revision = self.metadata_revision()
        if revision == record['metadata_revision']:
            return None
        directory = (ROOT/record['directory']).resolve()
        if not directory.is_relative_to(self.directory.resolve()) or not metadata_only_failure(directory):
            return None
        return self.directory/'candidates'/record['key']/('metadata-revision-'+revision[:20])

    def saved_df_signal_repair(self, record):
        """Match a metadata hold to its exact accepted historical H4 signal."""
        from . import rpe_h4_saved_signal_repair as repair
        if not record or getattr(self,'stop_requested',lambda:False)():
            return None
        settings=getattr(self,'settings',{})
        if (repair.STATE not in settings.get('protected_stops_from',())
                or not settings.get('exploratory_cost')
                or record.get('method')!='PR_DF' or record.get('scientific_failure')
                or str(record.get('status','')).startswith('STOP')):
            return None
        reason=record.get('reason') or ''
        alias_prefix='PRIOR_PHYSICAL_PREPARATION_FAILED_NO_AUTOMATIC_RETRY:'
        alias=(record.get('status')=='HELD_WITH_REASON' and reason.startswith(alias_prefix))
        continuation=(record.get('saved_df_signal_repair_from')
                      and (not preparation_retry_protected(record)
                           or reason=='SAVED_DF_SIGNAL_RECOVERY_EVIDENCE_UNAVAILABLE_NO_AUTOMATIC_RETRY'))
        candidate=(record['saved_df_signal_repair_from'] if continuation else
                   reason.removeprefix(alias_prefix) if alias else record.get('key'))
        if (candidate not in (repair.KEY,*repair.ARCHIVED_SIGNALS)
                or not (alias or continuation or repair.original_record(record,candidate))):
            return None
        try:
            cache=self.__dict__.setdefault('_saved_h4_signal_evidence_by_candidate',{})
            evidence=cache.get(candidate)
            if evidence is None:
                old=value(repair.STATE)['records'][candidate]
                if not repair.original_record(old,candidate):
                    return None
                evidence=repair.evidence(ROOT,candidate)
                if evidence is None:
                    return None
                cache[candidate]=evidence
            if (physical_evaluation_contract(value(record['configuration']))
                    != physical_evaluation_contract(evidence['configuration'])):
                return None
            return evidence
        except (OSError,ValueError,KeyError,TypeError,subprocess.SubprocessError):
            return None

    def recoverable_transport(self, record):
        if (self.metadata_retry_path(record) is not None or self.saved_df_signal_repair(record) is not None
                or self.archived_df_plan_repair(record) is not None):
            return True
        bridge = getattr(self, 'stage_executor', None)
        check = getattr(bridge, 'recoverable_transport', None)
        if (check is None or not record.get('directory')
                or not record['status'].startswith(('HELD', 'WAITING'))):
            return False
        directory = (ROOT/record['directory']).resolve()
        if directory.is_relative_to(self.directory.resolve()):
            reason=record.get('reason') or ''
            screen=getattr(bridge,'recoverable_df_closure',None)
            return (self.metadata_path_failure(record,directory)
                    or bool(screen and screen(directory,reason,self.settings)) or check(directory,reason))
        return self.inherited_metadata_repair(record) is not None

    def archived_df_plan_repair(self, record):
        """Reopen the two verified pre-signal planning holds through normal selection."""
        from . import rpe_h4_saved_signal_repair as repair
        if (not record or record.get('method')!='PR_DF' or record.get('status')!='HELD_WITH_REASON'
                or record.get('scientific_failure') or getattr(self,'stop_requested',lambda:False)()
                or not self.settings.get('exploratory_cost')
                or repair.STATE not in self.settings.get('protected_stops_from',())):
            return None
        reason=record.get('reason') or ''
        alias_prefix='PRIOR_PHYSICAL_PREPARATION_FAILED_NO_AUTOMATIC_RETRY:'
        candidate=reason.removeprefix(alias_prefix) if reason.startswith(alias_prefix) else record.get('key')
        if candidate not in repair.ARCHIVED_PLANS:
            return None
        try:
            if candidate == record['key'] and not repair.original_record(record,candidate):
                return None
            directory=self.directory/'candidates'/record['key']
            if any(next(directory.rglob(pattern),None) is not None for pattern in
                   ('*.DISTRIBUTED.json','DF_SIGNAL_REQUEST.json','*STOP*.json')):
                return None
            cache=self.__dict__.setdefault('_archived_h4_plans',{})
            evidence=cache.get(candidate)
            if evidence is None:
                original=value(repair.STATE)['records'][candidate]
                if not repair.original_record(original,candidate):
                    return None
                evidence=repair.archived_plan_evidence(ROOT,candidate)
                cache[candidate]=evidence
            if (physical_evaluation_contract(value(record['configuration']))
                    == physical_evaluation_contract(evidence['configuration'])):
                return evidence
        except (OSError,ValueError,KeyError,TypeError,subprocess.SubprocessError):
            return None

    def selected_signal_recovery_requests(self):
        """Scheduling priority for selected old signal owners, not a retry grant."""
        runtime = getattr(self, 'stage_executor', None)
        if runtime is None:
            return []
        selected = getattr(runtime, 'settings', {}).get('failed_preparation_recalculations', {})
        root = (self.directory/'candidates').resolve()
        requests = []
        for job, plan in selected.items():
            if plan.get('df_signal_input_recovery') is not True:
                continue
            row = runtime.executor.store.row(job)
            preparation = (row or {}).get('request', {}).get('preparation', {})
            command = preparation.get('command', ())
            if preparation.get('provider') != 'DF_SIGNALS' or '--input' not in command:
                continue
            try:
                candidate = Path(command[command.index('--input')+1]).resolve().relative_to(root).parts[0]
            except (ValueError, IndexError):
                continue
            record = self.state['records'].get(candidate)
            if record and record.get('status') != 'READY_FOR_SEARCH' and record.get('request'):
                requests.append(record['request'])
        return requests

    def archived_df_recovery_records(self):
        from . import rpe_h4_saved_signal_repair as repair
        if repair.STATE not in self.settings.get('protected_stops_from',()):
            return []
        records=[]
        for candidate in (repair.KEY,*repair.ARCHIVED_SIGNALS,*repair.ARCHIVED_PLANS):
            record=self.state['records'].get(candidate)
            if (record and record.get('status')=='HELD_WITH_REASON' and record.get('request')
                    and (self.saved_df_signal_repair(record)
                    or self.archived_df_plan_repair(record))):
                records.append(record)
        return records

    def inherited_metadata_repair(self, record):
        """Replan a proved metadata failure in this run, keeping the old owner intact."""
        directory = self.directory/'candidates'/record['key']
        if (not directory.exists() and record.get('configuration')
                and self.metadata_path_failure(record, directory)):
            return directory
        return None

    def price_evidence_unchanged(self, record, registry_digest):
        if record.get('registry_at_hold') != registry_digest:
            return False
        if record.get('method') != 'PR_DF':
            return True
        return record.get('df_price_evidence_at_decision') == self.df_price_evidence_snapshot(record)

    def quote_with_steps(self,config,quote):
        path=getattr(self,'step_registry_path',self.directory/'STEP_PRICE_RULES.json')
        if not path.exists()and not(quote.get('rows')and config.get('spec',{}).get('method')=='PR'):return quote
        try:return self._step_rules().quote(config,quote['implementation'],base_quote=quote)
        except Exception:
            if path.exists():raise  # preserve actual-step application guards
            return quote  # optional metadata cannot invalidate an existing quote

    def quote_horizon_prefix(self, config, request, quote):
        """Resolve a scoped model conflict for an identical, accepted parent round."""
        parent = request.get('horizon_parent')
        if not parent or request.get('method') != 'PR_DF' or quote['complete']:
            return quote
        conflicts = {(row['m'], row['axis']) for row in quote['rows']
                     if PRICE_SOURCE_CONFLICT in row.get('needs', {}).get('reasons', ())}
        if not conflicts:
            return quote
        from .pr_price_rules import family, point
        from .pr_step_price_registry import same
        with self.lock:
            originals = [(r['quote'], r['prices']) for r in self.state['records'].values()
                         if r['status'] == 'READY_FOR_SEARCH' and r['method'] == 'PR_DF'
                         and r.get('configuration') == parent['configuration']
                         and parent['signal_packet'] in (
                             r.get('intake', {}).get('signal_packet'), r.get('signal', {}).get('packet_source'))]
        if not originals:
            return quote
        previous = value(parent['configuration'])
        implementation = quote['implementation']
        if not same(family(previous, implementation), family(config, implementation)):
            return quote
        prefix = {row['m']: row for row in previous['rounds']}
        wanted = {row['m']: row for row in config['rounds']}
        identical = {m for m, _ in conflicts if m in prefix and same(point(prefix[m]), point(wanted[m]))}
        preferences = {}
        disagreements = set()
        for locator, prices in originals:
            saved = value(locator)
            rows = saved['rows']
            if (saved['configuration_id'] != previous['id'] or saved['policy'] != 'MODEL' or not saved['complete']
                    or not same(saved['implementation'], implementation)
                    or [row['unit_price_RZ'] for row in rows] != prices):
                continue
            for row in rows:
                m, axis = index = row['m'], row['axis']
                if (m not in identical or index not in conflicts
                        or row['physical_id'] != prefix[m]['candidate']['id']
                        or row['q'] != prefix[m]['q_PF'] or row['R'] != prefix[m]['R_outer']):
                    continue
                if (row['classification'] != 'MODEL_REFERENCE'
                        or not row.get('registered_rule', '').startswith('ACTUAL_STEP:')):
                    disagreements.add(index)
                    continue
                model = {field: row[field] for field in ('registered_rule', 'source', 'unit_price_RZ')}
                if index in preferences and not same(preferences[index][0], model):
                    disagreements.add(index)
                else:
                    preferences.setdefault(index, (model, locator))
        preferences = {index: dict(model, quote=locator) for index, (model, locator) in preferences.items()
                       if index not in disagreements}
        return (self._step_rules().quote(config, implementation, base_quote=quote, preferred_models=preferences)
                if preferences else quote)

    def save_record(self, record):
        """Save an in-progress record without encoding unrelated candidates."""
        with self.lock:
            if not self.state_path.exists():
                self.save()
                return
            if self.state['records'].get(record['key']) is not record:
                raise ValueError('Cannot journal a record without current ownership')
            encoded=json.dumps(record,ensure_ascii=False,allow_nan=False,separators=(',',':'))
            last=getattr(self,'_saved_record_payloads',{})
            self._saved_record_payloads=last
            if last.get(record['key'])==encoded:
                return
            sequence = int(self.state.get('record_checkpoint_seq', 0)) + 1
            journal = self.state_path.with_name('STATE_DELTAS.jsonl')
            fresh = not journal.exists()
            # Reuse the exact compact record encoding used for deduplication;
            # only the small event envelope needs a second JSON conversion.
            header = json.dumps(dict(seq=sequence,key=record['key']),ensure_ascii=False,separators=(',',':'))
            with journal.open('a') as stream:
                stream.write(header[:-1]+',"record":'+encoded+'}\n')
                stream.flush();os.fsync(stream.fileno())
            if fresh:
                fd=os.open(journal.parent,os.O_RDONLY|os.O_DIRECTORY)
                try:os.fsync(fd)
                finally:os.close(fd)
            self.state['record_checkpoint_seq'] = sequence
            last[record['key']]=encoded
            # Retain bounded replay cost even when no structural change
            # triggers a full checkpoint for a long-running search.
            if journal.stat().st_size>max(1024**2,self.state_path.stat().st_size):
                self.save()

    def save(self):
        with self.lock:
            # Keep the complete STATE.json compatibility contract for fixed
            # continuation locators. Avoid reading the entire prior state on
            # each save in this single owning Completion instance.
            encoded = json.dumps(self.state,indent=2,ensure_ascii=False,allow_nan=False)+'\n'
            path = self.state_path
            def revision():
                try:
                    info=path.stat()
                    return (info.st_dev,info.st_ino,info.st_size,info.st_mtime_ns,info.st_ctime_ns)
                except FileNotFoundError:return None
            cached=getattr(self,'_saved_state_encoding', None)
            if cached is not None and cached==(revision(),encoded):return
            path.parent.mkdir(parents=True,exist_ok=True)
            tmp=path.with_name(path.name+'.tmp-'+str(os.getpid())+'-'+str(threading.get_ident()))
            with tmp.open('w') as stream:
                stream.write(encoded);stream.flush();os.fsync(stream.fileno())
            tmp.replace(path)
            fd=os.open(path.parent,os.O_RDONLY|os.O_DIRECTORY)
            try:os.fsync(fd)
            finally:os.close(fd)
            journal=path.with_name('STATE_DELTAS.jsonl')
            if journal.exists():
                with journal.open('w') as stream:
                    stream.flush();os.fsync(stream.fileno())
            self._saved_state_encoding=(revision(),encoded)
            self._saved_record_payloads={}

    def log(self,**event):
        with self.lock:
            with(self.directory/'PROGRESS.jsonl').open('a')as f:f.write(json.dumps(dict(epoch=time.time(),**event),default=str)+'\n')

    def bind_stage_executor(self,runtime):
        """Use the same durable host queue as Q3; metadata remains central."""
        self.stage_executor=runtime
        return self

    def parallel_pauli_preparation(self):
        runtime=getattr(self,'stage_executor',None)
        handles=getattr(runtime,'handles',None)
        return handles is not None and all(handles(stage) for stage in
                                          ('PAULI_SIGNALS','PAULI_COMPILE','PAULI_AUDIT'))

    def preparation_dependency_key(self, request):
        """Only unresolved shared inputs serialize candidate preparation.

        Exact physical-evaluation and price-group locks still protect shared
        scientific work after the descriptor/dictionary is available.
        """
        method=request['method']
        if method == 'PR_DF':
            prefix = request.get('design', {}).get('L_D')
            if prefix in getattr(self, 'fixed_df_prefixes', ()) or self.saved_df_descriptor(request):
                return None
            return ('descriptor', prefix)
        if method == 'PR_PAULI' and self.parallel_pauli_preparation():
            return None  # metadata/cache and shared prices have their own locks
        return ('method', method)

    def shared_preparation_lock(self,identity):
        """One producer for an exact physical contract or calibration group."""
        token=key(dict(source=self.source,identity=identity))
        with self.lock:return self.shared_preparation_locks.setdefault(token,threading.RLock())

    def stage_source(self, stage):
        if stage == 'DF_DESCRIPTOR':
            return self.settings.get('df_descriptor_source', self.source)
        if stage == 'PAULI_SIGNALS':
            return self.settings.get('pauli_signal_source', self.source)
        if stage in ('PAULI_COMPILE', 'PAULI_AUDIT'):
            return self.settings.get('pauli_price_wrapper_source', self.source)
        if stage == 'DF_SIGNALS':
            return self.settings.get('df_signal_source', self.source)
        if stage in ('DF_PRICE_PREPARE', 'DF_MAX_WIDTH_PRICE_PREPARE', 'DF_CALIBRATION', 'DF_MODEL_FREEZE',
                     'DF_HOLDOUT', 'DF_HOLDOUT_COMPARE', 'DF_PROBE_PLAN', 'DF_PROBE_MEANS'):
            return self.settings.get('df_price_source', self.source)
        return self.source

    def max_width_source(self, configuration):
        if not configuration or not isinstance(configuration,dict):return None
        config=value(configuration) if 'commit' in configuration and 'path' in configuration else configuration
        spec=config.get('spec',{})
        if spec.get('schedule_adapter')!='A_PR_DF_REQUESTED_MAX_WIDTH_V1':return None
        source=self.settings.get('df_max_width_source')
        if not source or spec.get('A_release')!=source:raise Held('MAX_WIDTH_SOURCE_NOT_SELECTED')
        return source

    def call(self,cmd,d,stage,output=None,science=False,*,poll=False,yield_metadata=False,yield_directory=None):
        d=Path(d);d.mkdir(parents=True,exist_ok=True);done=d/(stage+'.RETURN.json');started=d/(stage+'.STARTED.json')
        runtime=getattr(self,'stage_executor',None)
        if done.exists():
            r=read(done)
            if r['returncode']!=0:raise Held('PRIOR_STAGE_FAILED_NO_RETRY:'+stage)
            if output is None:
                return r
            if not Path(output).exists():
                marker = d/(stage+'.DISTRIBUTED.json')
                if runtime is not None and marker.is_file():
                    runtime.import_received_stage(self, marker, stage)
                if not Path(output).exists():
                    raise PreparationWait('PREPARATION_RESULT_ARTIFACTS_MISSING:'+stage+':'+str(output))
            return read(output)
        if runtime is not None and science and runtime.handles(stage):
            # Recovery is reconciled with the original host/attempt by the
            # shared executor. A local STARTED marker is never a retry grant.
            if poll or getattr(self, 'nonblocking_distributed_preparation', False):
                return runtime.call(self,cmd,d,stage,output,science=science,wait=False)
            return runtime.call(self,cmd,d,stage,output,science=science)
        if poll and runtime is not None:
            raise PreparationWait('NO_DISTRIBUTED_PREPARATION_PROVIDER:'+stage)
        if started.exists():raise Held('IN_PROGRESS_OR_AMBIGUOUS_NO_DUPLICATE:'+stage)
        stop_requested = getattr(self, 'stop_requested', lambda: False)
        if yield_metadata and not science:
            stop_requested = getattr(self, 'metadata_stop_requested', stop_requested)
        if stop_requested():
            self.log(event='STAGE_YIELDED_AFTER_ORCHESTRATOR_FAILURE',stage=stage,directory=rel(d))
            raise PreparationYield(stage)
        if yield_directory is not None:
            yield_directory = Path(yield_directory)
            # A carrier created by this call can be rebuilt from its immutable
            # sources. A pre-existing directory may also contain evidence.
            yield_metadata = (yield_metadata and yield_directory.parent == d.resolve()
                              and not yield_directory.exists() and not yield_directory.is_symlink())
        source=self.stage_source(stage)
        cmd = accelerate_df_price_command(cmd, stage, DF_PRICE_FLANKS)
        put(started,dict(command=cmd,source=source,science=science,automatic_retry=False))
        self.log(event='STAGE_START',stage=stage,science=science,directory=rel(d));t=time.time()
        environment=dict(os.environ,PYTHONDONTWRITEBYTECODE='1')
        mapping=json.loads(environment.get('RPE_PREPARATION_PATH_MAP','{}'))
        mapping.update(self.settings.get('pauli_saved_inputs') or {})
        mapping.update(self.settings.get('preparation_path_map') or {})
        if mapping:environment['RPE_PREPARATION_PATH_MAP']=json.dumps(mapping)
        with(d/(stage+'.log')).open('w')as f:
            p=subprocess.Popen(cmd,cwd=ROOT,env=environment,stdout=f,stderr=subprocess.STDOUT)
            put(started,dict(command=cmd,source=source,pid=p.pid,science=science,automatic_retry=False))
            if yield_metadata and not science:
                while True:
                    try:
                        code = p.wait(timeout=0.25)
                        break
                    except subprocess.TimeoutExpired:
                        if not stop_requested():
                            continue
                        p.terminate()
                        try:
                            code = p.wait(timeout=2)
                        except subprocess.TimeoutExpired:
                            p.kill()
                            code = p.wait()
                        if code < 0:
                            # The original signals and their receipts are outside
                            # these newly created, unpublished carrier outputs.
                            if output is not None:
                                Path(output).unlink(missing_ok=True)
                            if yield_directory is not None and yield_directory.exists():
                                shutil.rmtree(yield_directory)
                            started.unlink()
                            self.log(event='STAGE_METADATA_YIELDED',stage=stage,directory=rel(d))
                            raise PreparationYield(stage)
                        break
            else:
                code=p.wait()
        put(done,dict(returncode=code if code>=0 else None,signal=-code if code<0 else None,seconds=time.time()-t,source=source))
        self.log(event='STAGE_RETURN',stage=stage,returncode=code,seconds=time.time()-t)
        if code!=0:
            detail=read(output)if output and Path(output).exists()else{}
            raise Held('STAGE_FAILED:'+stage+':'+str(detail.get('status'))+':'+str(detail.get('reason'))+':'+str(d/(stage+'.log')))
        return read(output)if output and Path(output).exists()else read(done)

    @contextmanager
    def _df_metadata_slot(self, stage, *, delivery, kind=None):
        lane = getattr(self, 'df_metadata_lane', None)
        if lane is None:
            yield
            return
        condition = self.df_metadata_condition
        stopped = getattr(self, 'metadata_stop_requested', lambda: False)
        waiting_attr = ('df_metadata_waiting_for_delivery' if delivery
                        else 'df_metadata_waiting_for_plans')
        began_wait = None

        def blocked():
            active = self.df_metadata_active
            if active >= lane.window:
                return True
            deliveries_waiting = self.df_metadata_waiting_for_delivery
            plans_waiting = self.df_metadata_waiting_for_plans
            if lane.window == 1:
                return deliveries_waiting and plans_waiting and delivery == self.df_metadata_last_delivery
            if active < lane.window - 1:
                return False
            # Leave the last slot to the other class only when it has
            # callers waiting and none already running.
            plans = self.df_metadata_active_plans
            if delivery:
                return not plans and plans_waiting
            return active == plans and deliveries_waiting

        with condition:
            setattr(self, waiting_attr, getattr(self, waiting_attr) + 1)
            condition.notify_all()
            try:
                while blocked():
                    if stopped():
                        raise PreparationYield(stage)
                    if began_wait is None:
                        began_wait = time.monotonic()
                    condition.wait(0.5)
                if stopped():
                    raise PreparationYield(stage)
                self.df_metadata_active += 1
                self.df_metadata_active_plans += int(not delivery)
                self.df_metadata_last_delivery = delivery
            finally:
                setattr(self, waiting_attr, getattr(self, waiting_attr) - 1)
                condition.notify_all()
        began = time.monotonic()
        success = False
        try:
            yield
            success = True
        finally:
            seconds = time.monotonic()-began
            with condition:
                active = self.df_metadata_active
                self.df_metadata_active -= 1
                self.df_metadata_active_plans -= int(not delivery)
                change = lane.observe(dict(status='PASS' if success else 'HOLD', readiness_seconds=seconds),
                                      inflight=active, maximum=self.df_metadata_limit, kind=kind)
                condition.notify_all()
            if began_wait is not None:
                self.log(event='DF_METADATA_SLOT_WAIT', stage=stage, seconds=began-began_wait)
            if change:
                self.log(event='DF_METADATA_IO_WINDOW', stage=stage, old=change[0],
                         new=change[1], seconds=seconds)

    def service(self,mode,request,d,tag=None,python=None):
        python=python or self.path("NATIVE")
        request=dict(request,controller_paths=self.settings.get("controller_paths",{}))
        request['preparation_path_map'] = dict(self.settings.get('pauli_saved_inputs') or {},
                                              **(self.settings.get('preparation_path_map') or {}))
        if mode in ('df-plan','df-stage','df-bundle','df-rebind-horizon'):
            request['saved_index_cache']=str(self.directory/'cache'/'df-saved-index')
        tag=tag or mode;inp=d/(tag+'.INPUT.json');out=d/(tag+'.json');put(inp,request)
        command = [python, '-B', str(ROOT/'scripts/pr_candidate_services.py')]
        metadata_entry = globals().get('FIXED_RUN_PR_PRICE_SERVICE')
        pbs_df_metadata = PBS_METADATA_ENTRY is not None and (
            mode in DF_METADATA_SERVICES or (mode == 'intake' and request.get('method') == 'PR_DF'))
        if pbs_df_metadata and metadata_entry is None:
            metadata_entry = str(PBS_METADATA_ENTRY)
        terminal_request = (request.get('terminal_reference') is not None
                            or (mode in ('df-generate','intake') and request.get('M') == 13))
        obtained_signal_stage = mode == 'df-stage' and request.get('obtained_request') is not None
        max_width = (request.get('df_max_width_source') or self.max_width_source(request.get('configuration') or request.get('configuration_source'))) if self.settings.get('df_max_width_source') else None
        if max_width and max_width!=self.settings['df_max_width_source']:raise Held('MAX_WIDTH_SERVICE_SOURCE_MISMATCH')
        if metadata_entry and (pbs_df_metadata or max_width or mode in ('df-plan', 'df-price-design')
                               or terminal_request or obtained_signal_stage):
            command = [python, '-B', '-c',
                       'import runpy,sys\n'
                       'root,entry=sys.argv[1:3]\n'
                       'sys.argv=sys.argv[2:]\n'
                       'runpy.run_path(entry,run_name="__main__",init_globals={"FIXED_RUN_CODE_ROOT":root})',
                       str(ROOT), metadata_entry]
        options = {'yield_metadata': True} if mode in DF_METADATA_SERVICES else {}
        if mode == 'df-stage':
            options['yield_directory'] = ROOT/request['directory']
        reads_df_inputs = (mode in DF_METADATA_SERVICES
                           or (mode == 'intake' and request.get('method') == 'PR_DF'))
        slot = nullcontext()
        if (reads_df_inputs and getattr(self, 'df_metadata_lane', None) is not None
                and not (d/(tag+'.RETURN.json')).is_file()):
            slot = self._df_metadata_slot(tag, delivery=mode != 'df-plan', kind=mode)
        with slot:
            return self.call([*command,mode,'--input',str(inp),'--output',str(out)],d,tag,out,**options)

    def saved_df_descriptor(self,request):
        if request.get('tail_descriptor'):return request['tail_descriptor']
        cfg=request.get('configuration')
        if cfg:
            cfg=value(cfg)if 'commit'in cfg else cfg
            source=cfg.get('spec',{}).get('split',{}).get('lambda_source',{})
            if source.get('commit')and source.get('path'):
                # The descriptor validator still checks its H/state/prefix.
                return source
        prefix=(request.get('design')or{}).get('L_D')
        supplied=getattr(self,'settings',{}).get('saved_df_descriptors',{}).get(str(prefix))
        if supplied:
            return supplied
        for record in list(self.state['records'].values()):
            source=record.get('resolved_tail_descriptor') or record.get('request',{}).get('tail_descriptor')
            if record['method']=='PR_DF'and source and (record.get('design')or record.get('request',{}).get('design',{})).get('L_D')==prefix:
                return source
        for record in self.state.get('family_metadata',{}).values():
            if record.get('method')=='PR_DF'and record.get('L_D')==prefix and record.get('tail_descriptor'):
                return record['tail_descriptor']
        return None

    def verify_continuation_inputs(self, record):
        """Rebind a saved packet and verify its original price evidence."""
        directory = self.directory/'continuation-inputs'/record['key']
        directory.mkdir(parents=True, exist_ok=True)
        config = value(record['configuration'])
        configuration, packet = intake_locators(record)
        method = record['method']
        inputs = dict(method=method, configuration=configuration, packet=packet,
                      view=str(self.path('B_VIEW') if method == 'PR_PAULI' else self.path('DF_Q3_VIEW')))
        if record.get('request', {}).get('horizon_parent'):
            inputs['M'] = config['spec']['M']
        intake = self.service('intake', inputs, directory)
        if intake != record['intake']:
            raise ValueError('CONTINUATION_INTAKE_BINDING_DIFFERS')
        rules=read(self.registry)
        # service() reuses an existing successful .RETURN.json. A revised
        # registry must not inherit that old quote merely because the
        # continuation candidate key is unchanged. Keep old evidence intact.
        revision=key(dict(registry=rules,configuration=record['configuration'],
                          view=str(self.path('D2_VIEW')),policy=QUOTE_POLICY_REVISION))
        quote_directory=directory/'price-recheck'/revision
        registry=quote_directory/'PRICE_RULES.json'
        put(registry,rules)
        current = self.service('quote', dict(
            configuration=record['configuration'], view=str(self.path('D2_VIEW')),
            registry_file=str(registry), policy='MODEL'), quote_directory, python=self.path('PRICE'))
        current = self.quote_with_steps(config, current)
        current = self.quote_horizon_prefix(config, record.get('request', {}), current)
        saved = value(record['quote'])
        current_rows,saved_rows=current.get('rows'),saved.get('rows')
        exact_rows=(isinstance(current_rows,list) and bool(current_rows)
                    and json.dumps(current_rows,sort_keys=True,allow_nan=False)==
                        json.dumps(saved_rows,sort_keys=True,allow_nan=False))
        # Exploratory ready inputs may deliberately carry an incomplete
        # quote. Exact unpriced evidence is not a changed scientific input.
        # Do not relax the complete-price or changed-evidence checks.
        same_unpriced=(getattr(self,'settings',{}).get('exploratory_cost') is True
                       and current.get('complete') is False and saved.get('complete') is False
                       and record.get('prices') is None and exact_rows)
        if same_unpriced:
            return
        if (not current.get('complete') or not exact_rows
                or [row['unit_price_RZ'] for row in current_rows] != record['prices']):
            from collections import Counter
            before,after=saved_rows or [],current_rows or []
            mismatches=Counter(k for x,y in zip(before,after) for k in set(x)|set(y)
                               if x.get(k)!=y.get(k))
            def rule_name(row):
                rule=row.get('registered_rule')
                return (rule.get('name') or rule.get('id')) if isinstance(rule,dict) else rule
            lost=[dict(m=x.get('m'),axis=x.get('axis'),rule=rule_name(x),
                       needs=(y.get('needs') or {}).get('reasons') if isinstance(y.get('needs'),dict) else None)
                  for x,y in zip(before,after)
                  if x.get('unit_price_RZ') is not None and y.get('unit_price_RZ') is None]
            self.log(event='CONTINUATION_PRICE_EVIDENCE_DIAGNOSTIC',key=record['key'],
                     method=record['method'],saved_complete=saved.get('complete'),
                     current_complete=current.get('complete'),saved_rows=len(before),current_rows=len(after),
                     differing_fields=dict(mismatches),lost_prices=lost)
            raise ValueError('CONTINUATION_PRICE_EVIDENCE_DIFFERS')

    def _refresh_held_candidate(self,record,*,error_field='metadata_refresh_error',**kwargs):
        """Called under the Completion lock by complete(). Quote off-lane.

        A changed record or price registry is not overwritten by stale quote
        metadata. A concurrent refresh is an existing owner, not a retry.
        """
        key_=record['key']
        active=getattr(self,'_active_price_refresh',None)
        if active is None:active=self._active_price_refresh=set()
        if key_ in active:return record
        prior=deepcopy(record);work=deepcopy(record)
        try:registry=self.price_registry_digest()
        except (Held,ValueError,KeyError,OSError,subprocess.CalledProcessError) as exc:
            record[error_field]=str(exc);self.save_record(record)
            return record
        active.add(key_)
        error=None;result=None
        self.lock.release()
        try:
            result=self.refresh_price_hold(work,persist=False,**kwargs)
        except (Held,ValueError,KeyError,OSError,subprocess.CalledProcessError) as exc:
            error=str(exc)
        finally:
            self.lock.acquire()
            active.discard(key_)
        current=self.state['records'].get(key_)
        if current is not record or current!=prior:return current or record
        if error is not None:
            record[error_field]=error;self.save_record(record)
            return record
        try:changed=registry!=self.price_registry_digest()
        except (Held,ValueError,KeyError,OSError,subprocess.CalledProcessError) as exc:
            record[error_field]=str(exc);self.save_record(record)
            return record
        if changed:return record
        work.pop(error_field,None)
        if work!=prior:
            record.clear();record.update(work);self.save_record(record)
        return record if result is not None else None

    def refresh_price_hold(self,record, *, admit_unpriced=False, force=False, persist=True):
        """Requery after a registry or quote policy update, without scientific retry."""
        reason=str(record.get('reason',''))
        if preparation_retry_protected(record)or record.get('status','').startswith('STOP')or any(
                token in reason for token in ('STAGE_FAILED:','PRIOR_STAGE_FAILED','NUMERICAL_GATE','NO_AUTOMATIC_RETRY')):
            return None
        if not all(record.get(k)for k in ('configuration','signal','intake')):return None
        digest=self.price_registry_digest()
        if record.get('registry_at_hold')==digest and not admit_unpriced and not force:return None
        d=self.directory/'refresh'/record['key']/digest
        registry=d/'PRICE_RULES.json';put(registry,read(self.registry))
        quote=self.service('quote',dict(configuration=record['configuration'],view=str(self.path('D2_VIEW')),
            registry_file=str(registry),policy='MODEL'),d,tag='AVAILABLE_EVIDENCE_QUOTE',python=self.path('PRICE'))
        config=value(record['configuration'])
        quote=self.quote_with_steps(config,quote)
        quote=self.quote_horizon_prefix(config,record.get('request',{}),quote)
        put(d/'AVAILABLE_EVIDENCE_QUOTE.json',quote)
        if record.get('method') == 'PR_DF':
            holds = price_source_holds(quote)
            record_price_holds(record, holds)
            if not quote.get('complete') and reason.startswith(('PRICE_EVIDENCE_REQUIRED:', 'PRICE_RULE_INCOMPLETE:')):
                updated = price_hold_reason(holds) if holds else 'PRICE_RULE_INCOMPLETE:'+str(quote.get('classifications'))
                if updated != reason:
                    record['previous_hold'] = dict(status=record['status'], reason=reason)
                    record['reason'] = updated
        if not quote.get('complete'):
            record['registry_at_hold']=digest
            if not admit_unpriced:
                if persist:self.save_record(record)
                return None
        fixed=publish([d],'Reuse newly available candidate prices without scientific retry')
        record.update(previous_hold=dict(status=record['status'],reason=record.get('reason')),
            status='READY_FOR_SEARCH',reason=None,price_policy='MODEL',
            prices=[r['unit_price_RZ']for r in quote['rows']] if quote['complete'] else None,
            quote=dict(commit=fixed,path=rel(d/'AVAILABLE_EVIDENCE_QUOTE.json')),
            design=dict(L_D=config['spec']['L_D'],formula=config['spec']['formula'],kappa=enc(dec(config['spec']['kappa']['value'])),delta_pf=config['spec']['delta_pf']),
            schedule=[dict(m=r['m'],T=r['T'],q=r['q_PF'],R=r['R_outer'],actual_delta_pf=r['actual_delta_pf'],structure=r['structure'],physical_id=r['candidate']['id'])for r in config['rounds']],
            recovered_by='METADATA_REQUERY_NO_SCIENTIFIC_RETRY')
        if quote['complete']:
            record.pop('price_actions', None)
            record.pop('price_status', None)
        else:
            record['price_status'] = 'EXPLORATORY_PRICE_UNAVAILABLE'
        if persist:self.save_record(record)
        return record

    def refresh_exploratory_prices(self, *, selected_keys=None, configuration_ids=None,
                                   workers=1, stop_requested=lambda:False):
        if not self.settings.get('exploratory_cost'):
            return
        self.ingest_price_results()
        def eligible(record):
            return (record and record['status'] == 'READY_FOR_SEARCH' and record.get('prices') is None
                    and (selected_keys is None or configuration_ids is None or record['key'] in selected_keys
                         or bool({record.get('configuration_id'), record.get('installed_configuration_id')}
                                 & configuration_ids)))
        with self.lock:
            keys = [key_ for key_, record in self.state['records'].items() if eligible(record)]

        def refresh_one(key_):
            if stop_requested():
                return
            with self.lock:
                record = self.state['records'].get(key_)
                if eligible(record):
                    self._refresh_held_candidate(record,error_field='exploratory_price_reason')
        # The existing per-record refresh releases the Completion lock only
        # for its fixed quote and fences the commit by record and registry
        # identity. Independent candidates can therefore overlap I/O without
        # changing the selected scope or installing a partial batch.
        if workers > 1 and len(keys) > 1:
            with ThreadPoolExecutor(max_workers=min(workers,len(keys)),thread_name_prefix='rpe-price-refresh') as pool:
                for _ in pool.map(refresh_one,keys):
                    pass
        else:
            for key_ in keys:
                if stop_requested():
                    break
                refresh_one(key_)

    def prepare_shortlist_prices(self, candidates, *, stop_requested, on_ready=None):
        """Complete approximate prices for evaluated PR-DF candidates by the existing planner."""
        if not candidates or not self.settings.get('exploratory_cost') or getattr(self, 'stage_executor', None) is None:
            return
        store = self.stage_executor.executor.store
        with self.lock:
            eligible = [record for record in self.state['records'].values()
                        if record.get('method') == 'PR_DF' and record.get('status') == 'READY_FOR_SEARCH'
                        and record.get('prices') is None and not preparation_retry_protected(record)
                        and ({record.get('configuration_id'), record.get('installed_configuration_id')} & candidates)]

        def prepare_record(original):
            if stop_requested():
                return
            key_=original['key']
            # Work on a private record while the quote/price stages run. The
            # full STATE serializer and other candidates see only committed
            # records; no expensive preparation holds the Completion lock.
            with self.lock:
                if (self.state['records'].get(key_) is not original or original.get('status')!='READY_FOR_SEARCH'
                        or original.get('prices') is not None or preparation_retry_protected(original)):return
                active=getattr(self,'_active_price_refresh',None)
                if active is None:active=self._active_price_refresh=set()
                if key_ in active:return
                prior=deepcopy(original)
                active.add(key_)
            try:
                prepare_owned(original,prior)
            finally:
                with self.lock:active.discard(key_)

        def prepare_owned(original,prior):
            # Share the existing refresh ownership with the exploratory lane.
            # Different candidates can still prepare prices concurrently.
            key_=prior['key']
            record=deepcopy(prior)
            def commit():
                with self.lock:
                    if self.state['records'].get(key_) is not original or original!=prior:return False
                    if record!=prior:
                        original.clear();original.update(record)
                        self.save_record(original)
                    return True
            request = record['request']
            directory = (ROOT/record['directory']).resolve()
            if (request.get('horizon_parent') or not directory.is_relative_to(self.directory.resolve())
                    or (directory/'STOP.json').exists()):
                record['stage_progress'] = dict(q3='READY', price='PRICE_OWNER_WAITING',
                    price_requested=True, price_reason='ORIGINAL_WORKSPACE_OR_STOP_REQUIRES_RECONCILIATION')
                commit()
                return
            previous = record.get('shortlist_price_attempt', {})
            job = previous.get('job_id') or record.get('pending_preparation_job')
            row = store.row(job) if job else None
            revision = ('SHORTLIST_ADAPTIVE_PRICE_ROLE_V4' if self.settings.get('adaptive_price_calibration') is True
                        else 'SHORTLIST_DIRECT_RESOLUTION_V1')
            evidence = [self.price_registry_digest(), self.df_price_evidence_snapshot(record), row and row['state'],
                        revision]
            if previous.get('evidence') == evidence:
                return
            attempt = dict(evidence=evidence, job_id=job)
            try:
                cref = record['configuration']
                config = value(cref)
                quote = self.initial_quote(config, cref, directory)
                if not quote['complete']:
                    self.df_price(cref, quote, directory, directory/'PRICE_RULES.json',
                                  request.get('tail_descriptor') or record.get('deferred_tail_descriptor'),
                                  shortlist=True)
                self.refresh_price_hold(record, force=True, persist=False)
                attempt['reason'] = 'PRICES_READY' if record.get('prices') is not None else 'PRICE_EVIDENCE_INCOMPLETE'
            except PreparationWait as error:
                attempt.update(job_id=error.job_id or job, reason=str(error))
                pending = store.row(attempt['job_id']) if attempt['job_id'] else None
                evidence[2] = pending and pending['state']
            except (Held, ValueError, KeyError, OSError, subprocess.CalledProcessError) as error:
                attempt['reason'] = str(error)
            if (directory/'DF_PRICE_DECISIONS.json').is_file():
                record['price_actions'] = read(directory/'DF_PRICE_DECISIONS.json')
            record['shortlist_price_attempt'] = attempt
            record['stage_progress'] = dict(q3='READY',
                price='AVAILABLE' if record.get('prices') is not None else 'REQUIRED_FOR_RANKING',
                price_requested=True, price_reason=attempt.get('reason'))
            if commit() and on_ready is not None and record.get('prices') is not None:
                on_ready(record)

        # The exact group and physical-cell locks in df_price protect aliases.
        # Do not serialize independent candidates by split or hold their lane
        # while a distributed acquisition is in flight.
        if len(eligible)>1:
            from .rpe_q3_resources import controller_metadata_workers
            with ThreadPoolExecutor(max_workers=min(len(eligible),controller_metadata_workers(concurrent_producers=3))) as pool:
                for _ in pool.map(prepare_record,eligible):pass
        elif eligible:prepare_record(eligible[0])

    def reconcile_committed_df_holdout(self, record):
        """Reopen a publication mismatch only after the original results pass intake."""
        if (record.get('method') != 'PR_DF'
                or record.get('reason') != 'ValueError: DF_INDEPENDENT_HOLDOUT_SOURCE_DIFFERS'
                or not all(record.get(key) for key in ('configuration','signal','intake','directory'))):
            return False
        directory = (ROOT/record['directory']).resolve()
        if not directory.is_relative_to(self.directory.resolve()):
            return False
        packages = [read(path) for path in directory.glob('df_price_groups/*/PRICE_EVIDENCE.json')]
        if not packages or any(p['configuration_source'] != record['configuration'] for p in packages):
            return False
        try:
            self.ingest_price_results(packages)
        except (OSError, ValueError, KeyError, TypeError, subprocess.CalledProcessError) as error:
            self.log(event='DF_PUBLISHED_HOLDOUT_STILL_UNRESOLVED', key=record['key'], reason=str(error))
            return False
        self.state.setdefault('metadata_repairs', {})[record['key']+':df-holdout'] = dict(
            action='RECOVER_ORIGINAL_FROZEN_DF_PRICE_EVIDENCE', previous=deepcopy(record))
        record.update(status='WAITING_INPUTS',reason='PRICE_RULE_INCOMPLETE:REQUERY_AFTER_FROZEN_DF_PRICE_RECONCILIATION',
                      scientific_failure=False)
        self.save()
        return True

    def recoverable_pauli_input_hold(self, record, directory):
        """An old empty metadata response can be rechecked with fixed saved inputs."""
        if (record.get('method') != 'PR_PAULI' or record.get('configuration')
                or record.get('reason') != 'IndexError: list index out of range'):
            return False
        paths = getattr(self, 'settings', {}).get('pauli_saved_inputs') or {}
        if not paths or not all(Path(path).is_file() for path in paths.values()):
            return False
        try:
            # Any additional stage evidence keeps the old no-retry decision.
            files = {p.name for p in directory.iterdir()}
            if not files <= {'A_BASE.json', 'A_BASE.REQUEST.json', 'A_BASE.STARTED.json',
                             'A_BASE.RETURN.json', 'A_BASE.log', 'saved-input-recheck'}:
                return False
            result = read(directory/'A_BASE.json')
            started = read(directory/'A_BASE.STARTED.json')
            receipt = read(directory/'A_BASE.RETURN.json')
        except (OSError, ValueError):
            return False
        return (result.get('status') == 'NEEDS_INPUT_SOURCE' and result.get('items') == []
                and result.get('signal_price_Q3_evaluation_performed') is False
                and started.get('science') is False and receipt.get('returncode') == 0
                and receipt.get('signal') is None and started.get('source') == receipt.get('source'))

    def saved_pauli_recheck_directory(self, record, directory):
        """Resolve a copied metadata recheck using its original candidate and receipts."""
        missing_source = 'A_PREPARATION:NEEDS_INPUT_SOURCE:'
        history = (record.get('reason'), (record.get('previous_hold') or {}).get('reason'))
        if (record.get('method') != 'PR_PAULI' or preparation_retry_protected(record)
                or record.get('status') == 'READY_FOR_SEARCH'
                or not any(str(reason).startswith(missing_source) for reason in history)):
            return None
        if not self.recoverable_pauli_input_hold(
                dict(method='PR_PAULI', reason='IndexError: list index out of range'), directory):
            return None
        paths = self.settings['pauli_saved_inputs']
        original = read(directory/'A_BASE.json')
        if not original.get('missing_inputs') or any(
                not any(repr(path) in error for path in paths) for error in original['missing_inputs']):
            return None
        checked = directory/'saved-input-recheck'
        try:
            if not checked.is_dir() or checked.resolve() != checked:
                return None
            workspace = Path(self.settings.get('pauli_workspace', self.path('A_WORKSPACE')))
            from .rpe_pauli_saved_inputs import saved_inputs
            saved_inputs(workspace, paths)
            for stage in ('A_BASE', 'A_DESIGN'):
                started = read(checked/(stage+'.STARTED.json'))
                receipt = read(checked/(stage+'.RETURN.json'))
                command = started['command']
                item, = read(checked/(stage+'.json'))['items']
                if (started['science'] is not False or receipt['returncode'] != 0
                        or receipt['signal'] is not None or started['source'] != receipt['source']
                        or receipt['source'] != self.stage_source(stage)
                        or Path(command[2]).name != 'rpe_pauli_saved_inputs.py'
                        or json.loads(command[3]) != paths
                        or Path(command[4]) != workspace/'scripts/prepare_pauli_candidate.py'
                        or item['status'] != 'GENERATED'):
                    return None
            config = item['configuration']
            design = record['request']['design']
            spec = config['spec']
            if (any(spec[k] != design[k] for k in ('L_D', 'formula'))
                    or dec(spec['kappa']['value']) != dec(design['kappa'])
                    or (design.get('delta_pf') is not None
                        and dec(spec['delta_pf']) != dec(design['delta_pf']))
                    or (record.get('configuration') and value(record['configuration']) != config)
                    or config != read(checked/'CONFIGURATION.json')):
                return None
        except (OSError, KeyError, TypeError, ValueError, IndexError, subprocess.CalledProcessError):
            return None
        return checked

    def priced_pauli_recheck_keys(self):
        """Bring previously priced receipt recoveries forward in the preparation lanes."""
        with self.lock:
            records = list(self.state['records'].items())
        ready = set()
        for identifier, record in records:
            checked = self.saved_pauli_recheck_directory(record, self.directory/'candidates'/identifier)
            if checked is None or not (checked/'FINAL_QUOTE.json').is_file():
                continue
            quote = read(checked/'FINAL_QUOTE.json')
            if quote.get('complete') is True and quote.get('configuration_id') == read(checked/'CONFIGURATION.json')['id']:
                ready.add(identifier)
        return ready

    def complete(self,request, *, existing_signal_only=False, saved_packets=()):
        exploratory = getattr(self, 'settings', {}).get('exploratory_cost') is True
        request=deepcopy(request)  # internal descriptor resolution must not change the caller's cache key
        if request['method']not in ('PR_PAULI','PR_DF'):raise ValueError('PR_CANDIDATE_COMPLETION_ONLY')
        if request.get('plan_only')or getattr(self,'settings',{}).get('plan_only'):
            return self.plan(request)
        replacement = getattr(self, 'settings', {}).get('df_descriptor_replacement')
        if replacement and request['method'] == 'PR_DF' and request.get('design') == replacement['design']:
            previous = self.state['records'].get(replacement['prior_key'])
            if (previous is None or previous['method'] != 'PR_DF'
                    or previous['request']['design'] != replacement['design']
                    or not preparation_retry_protected(previous) or previous['status'] != 'HELD_WITH_REASON'
                    or not previous['reason'].startswith('STAGE_FAILED:DF_CALIBRATION:')):
                raise ValueError('DF_DESCRIPTOR_REPLACEMENT_REQUIRES_PRESERVED_FAILURE')
            old_split = value(previous['configuration'])['spec']['split']
            descriptor = replacement['descriptor']
            updated = value(descriptor)
            if (updated['prefix'] != replacement['design']['L_D']
                    or descriptor == old_split['lambda_source']
                    or dec(updated['descriptor']['lambda_R']) == dec(old_split['lambda_R'])):
                raise ValueError('DF_DESCRIPTOR_REPLACEMENT_REQUIRES_DISTINCT_FIXED_INPUT')
            request['tail_descriptor'] = descriptor
        identifier=key(request);d=self.directory/'candidates'/identifier
        with self.lock:
            old=self.state['records'].get(identifier)
            if old is None:
                # Historical callers could persist a request after descriptor
                # injection under its original key. Keep that record/STOP and
                # directory; never turn the changed key into a fresh attempt.
                fixed_request=json.dumps(request,sort_keys=True,default=str)
                matches=[(k,r)for k,r in self.state['records'].items()
                    if json.dumps(r.get('request'),sort_keys=True,default=str)==fixed_request]
                if len(matches)>1:
                    return dict(status='HELD_WITH_REASON',method=request['method'],
                        reason='AMBIGUOUS_EXISTING_COMPLETION_REQUEST_NO_DUPLICATE',key=None)
                if matches:
                    identifier,old=matches[0];d=self.directory/'candidates'/identifier
            recheck = self.saved_pauli_recheck_directory(old, d) if old else None
            if old and old.get('directory') and recheck is None:
                previous=(ROOT/old['directory']).resolve()
                if previous.is_relative_to(self.directory.resolve()):
                    d=previous
            if old and old['status']=='READY_FOR_SEARCH':return dict(old,resumed=True)
            recovered_input = (old is not None and old['status']=='HELD_TECHNICAL_FAILURE'
                               and self.recoverable_pauli_input_hold(old, d))
            if recheck is not None:
                d = recheck
            elif recovered_input:
                d = d/'saved-input-recheck'
            df_recheck = False
            received_preparation = bool(old and not getattr(self, 'stop_requested', lambda: False)()
                                        and not old['status'].startswith('STOP')
                                        and self.recoverable_transport(old))
            saved_df_repair=self.saved_df_signal_repair(old)
            archived_plan_repair=self.archived_df_plan_repair(old)
            if (old and old.get('saved_df_signal_repair_from') and saved_df_repair is None
                    and not preparation_retry_protected(old) and not old['status'].startswith('STOP')):
                # Losing the restored objects after a controller interruption
                # must never turn this metadata-only recovery into new science.
                old.update(status='HELD_WITH_REASON',retry_protected=True,
                           reason='SAVED_DF_SIGNAL_RECOVERY_EVIDENCE_UNAVAILABLE_NO_AUTOMATIC_RETRY')
                self.save_record(old)
                return dict(old,resumed=True)
            metadata_retry = self.metadata_retry_path(old) if old else None
            metadata_repair = metadata_retry or (self.inherited_metadata_repair(old) if received_preparation else None)
            if saved_df_repair is not None:
                metadata_repair=self.directory/'candidates'/identifier/'saved-df-signal-repair'
                existing_signal_only=True
            elif archived_plan_repair is not None:
                metadata_repair=self.directory/'candidates'/identifier/'archived-df-plan-recheck'
            if received_preparation and metadata_repair is None and self.metadata_path_failure(old, d):
                metadata_repair = d/'metadata-recheck'
            if metadata_repair is not None:
                d = metadata_repair
                received_preparation = True
            recovered_terminal = (old and request.get('horizon_parent') and preparation_retry_protected(old)
                                  and old['status'] == 'HELD_WITH_REASON'
                                  and str(old.get('reason')).startswith('STAGE_FAILED:df-stage:')
                                  and self.terminal_df_stage_recovery(d))
            if old and (old['status'].startswith(('HELD','STOP','WAITING')) or
                        old['status'] in DF_PRICE_RECHECK_STATES) and not (
                            recovered_input or recheck or recovered_terminal or received_preparation):
                if preparation_retry_protected(old):return dict(old,resumed=True)
                if not old.get('recoverable_preparation') and old['status'] == 'HELD_WITH_REASON':
                    bridge = getattr(self, 'stage_executor', None)
                    if not getattr(self, 'stop_requested', lambda: False)():
                        inspect_stage = getattr(bridge, 'hold_evidence', None)
                        evidence = inspect_stage(d, old.get('reason') or '') if inspect_stage else None
                        if evidence and evidence.get('action') == 'CHECK_ORIGINAL_OUTPUT':
                            old['preparation_recovery'] = evidence
                            old['reason'] = ('PREPARATION_RESULT_MISMATCH:ORIGINAL_AUDIT_OUTPUT_MISSING:'
                                             + evidence['job_id'] + ':' + evidence['reason'])
                            self.save_record(old)
                            return dict(old, resumed=True)
                        received_preparation = any(
                            reconcile(d, old.get('reason') or '')
                            for action in ('received_after_reservation_stop', 'resume_unreserved_stage')
                            if (reconcile := getattr(bridge, action, None)) is not None)
                if not (old.get('recoverable_preparation') or received_preparation):
                    before=deepcopy(old);ingestion_error=None
                    self.lock.release()
                    try:self.ingest_price_results()
                    except (Held,ValueError,KeyError,OSError,subprocess.CalledProcessError) as error:
                        ingestion_error=str(error)
                    finally:self.lock.acquire()
                    current=self.state['records'].get(identifier)
                    if current is not old or current!=before:return dict(current or old,resumed=True)
                    if ingestion_error is not None:
                        old['metadata_refresh_error']=ingestion_error;self.save_record(old)
                        return dict(old,resumed=True)
                    price_unresolved = str(old.get('reason','')).startswith(
                        ('PRICE_EVIDENCE_REQUIRED:', 'PRICE_RULE_INCOMPLETE:', DF_PRICE_UNAVAILABLE))
                    if exploratory and price_unresolved and old.get('signal') and old.get('intake'):
                        return dict(self._refresh_held_candidate(old, admit_unpriced=True) or old, resumed=True)
                    if old.get('signal_deferred_for_price'):
                        digest=self.price_registry_digest()
                        can_prepare_signal = (request['method']=='PR_PAULI' and not old.get('signal')
                                              and getattr(self, 'stage_executor', None) is not None)
                        if old.get('registry_at_hold')==digest and not can_prepare_signal:
                            return dict(old,resumed=True)
                        d=self.directory/'candidates'/identifier/'price-refresh'/digest
                        df_recheck = request['method']=='PR_DF'
                    elif request['method']=='PR_DF' and price_unresolved and old.get('configuration'):
                        digest=self.price_registry_digest()
                        if self.price_evidence_unchanged(old, digest):return dict(old,resumed=True)
                        refreshed = self._refresh_held_candidate(old)
                        if refreshed:return dict(refreshed,resumed=True)
                        if old.get('metadata_refresh_error'):return dict(old,resumed=True)
                        df_recheck = True
                        if (not old.get('signal') and not any(d.rglob('*.DISTRIBUTED.json'))
                                and not any(d.rglob('*.STARTED.json'))):
                            d=self.directory/'candidates'/identifier/'price-refresh'/digest
                    else:
                        return dict(self._refresh_held_candidate(old)or old,resumed=True)
            rec=(dict(old,previous_hold=dict(status=old['status'],reason=old.get('reason')),status='SELECTED',
                      reason=None,recoverable_preparation=False,scientific_failure=False,retry_protected=False)
                 if old and (old.get('recoverable_preparation') or received_preparation or df_recheck or recovered_terminal) else
                 dict(method=request['method'],selection=request.get('selection'),request=deepcopy(request),status='SELECTED',key=identifier,directory=rel(d)))
            if df_recheck:
                rec.update(directory=rel(d), signal_deferred_for_price=False,
                           deferred_configuration=old.get('deferred_configuration') or old['configuration'],
                           deferred_tail_descriptor=old.get('deferred_tail_descriptor') or
                                                    old['request'].get('tail_descriptor'))
            if metadata_repair is not None:
                rec.update(directory=rel(d))
                if saved_df_repair is not None:
                    rec['saved_df_signal_repair_from']=saved_df_repair['key']
                if old.get('configuration'):
                    rec['deferred_configuration']=old['configuration']
            if recovered_input or recheck:
                previous_hold = old.get('previous_hold') or {}
                if not str(previous_hold.get('reason')).startswith('A_PREPARATION:NEEDS_INPUT_SOURCE:'):
                    previous_hold = dict(status=old['status'], reason=old['reason'])
                rec['previous_hold'] = dict(previous_hold, metadata_receipt=rel(d.parent/'A_BASE.RETURN.json'))
                rec['directory'] = rel(d)
            if old and (old.get('signal_deferred_for_price') or old.get('deferred_configuration')):
                rec.update(deferred_configuration=old.get('deferred_configuration') or old['configuration'],
                           deferred_tail_descriptor=old.get('deferred_tail_descriptor'))
            rec.pop('pending_preparation_job', None)
            self.state['records'][identifier]=rec;self.save_record(rec)
        request=deepcopy(request)  # descriptor resolution must not change the caller's stable request key
        self.log(event='SELECTED_BY_B2',method=rec['method'],selection=rec['selection'])
        physical_guard=None
        quoted_registry=None
        try:
            if request.get('selection_error'):raise Held('B2_SELECTION_NORMALIZATION:'+request['selection_error'])
            if request['method']=='PR_PAULI':
                pauli_request=dict(request,configuration=rec['deferred_configuration']) if rec.get('deferred_configuration') else request
                config,prepared=self.pauli_configuration(pauli_request,d)
            elif rec.get('deferred_configuration'):
                config,prepared=value(rec['deferred_configuration']),None
                descriptor=rec.get('deferred_tail_descriptor') or self.saved_df_descriptor(
                    dict(request, configuration=rec['deferred_configuration']))
                if descriptor:request['tail_descriptor']=descriptor
            else:
                saved_descriptor=self.saved_df_descriptor(request)
                if saved_descriptor:request['tail_descriptor']=saved_descriptor
                generated=self.service('df-generate',request,d)
                if generated['status']=='NEEDS_DF_TAIL_DESCRIPTOR':
                    prefix=request['design']['L_D'];descriptor=d/'DF_TAIL_DESCRIPTOR.json'
                    self.call([self.path('NATIVE'),'-B',str(ROOT/'scripts/derive_pr_df_candidate_descriptor.py'),'--prefix',str(prefix),'--configuration','0defa286c53a1b9acf513be453907bcad83102b3:docs/research/d_pr_df_ld7_v0_results_20261116/generation/CONFIGURATION.json','--output',str(descriptor),'--source',self.stage_source('DF_DESCRIPTOR'),'--signal-view',str(self.path('SIGNAL_VIEW'))],d,'DF_DESCRIPTOR',descriptor,science=True)
                    dc=publish([d],'Fix derived DF tail descriptor and scientific SOURCE')
                    request['tail_descriptor']=dict(commit=dc,path=rel(descriptor))
                    with self.lock:
                        rec['resolved_tail_descriptor']=request['tail_descriptor']
                        self.save_record(rec)
                    generated=self.service('df-generate',request,d,tag='DF_GENERATE_WITH_DESCRIPTOR')
                if generated['status']!='CONFIGURATION_READY':raise Held('CONFIGURATION:'+str(generated))
                config=generated['configuration'];prepared=None
                descriptor_source = generated.get('descriptor_source') or {}
                prefix = (request.get('design') or {}).get('L_D')
                if (not request.get('tail_descriptor') and descriptor_source.get('context_sha256')
                        and descriptor_source.get('selector') == ['prefixes', str(prefix)]):
                    # Generation already verified the built-in descriptor.
                    # Only this shared dependency is resolved. Each new
                    # candidate still runs its own fixed generation and
                    # stage/ownership checks.
                    self.fixed_df_prefixes.add(prefix)
            physical=physical_evaluation_contract(config)
            rounds=physical_round_order(config)
            fixed_root = str(ROOT.resolve())
            physical_guard=self.shared_preparation_lock(dict(method=request['method'],physical=physical))
            physical_guard.acquire()
            if request.get('design')and dec(config['spec']['kappa']['value'])!=dec(request['design']['kappa']):raise Held('ABSOLUTE_KAPPA_MISMATCH')
            metadata_stopped = getattr(self, 'metadata_stop_requested',
                                      getattr(self, 'stop_requested', lambda: False))
            if metadata_stopped():
                raise PreparationYield('CONFIGURATION_PUBLISH')
            began = time.monotonic()
            configuration_file = d/'CONFIGURATION.json'
            configuration_path = rel(configuration_file)
            put(configuration_file, config)
            cref = None
            previous = (old or {}).get('configuration')
            if (previous and previous.get('path') == configuration_path and not previous.get('selector')
                    and re.fullmatch(r'[0-9a-f]{40}|[0-9a-f]{64}', str(previous.get('commit')))):
                try:
                    if (json.dumps(value(previous), sort_keys=True, allow_nan=False)
                            == json.dumps(config, sort_keys=True, allow_nan=False)):
                        cref = previous
                except (OSError, ValueError, KeyError, TypeError, subprocess.CalledProcessError):
                    pass  # Publish and bind the configuration through the normal path.
            reused = cref is not None
            if not reused:
                commit = publish([d], 'Fix selected PR candidate configuration')
                cref = dict(commit=commit, path=configuration_path)
            rec.update(configuration=cref, configuration_id=config['id'])
            self.log(event='STAGE_TIMING', stage='configuration_publish', method=request['method'],
                     key=rec['key'], seconds=time.monotonic()-began, reused=reused)
            # A declaration can differ while the complete physical schedule and
            # evaluation contract are identical. Reuse READY inputs before any
            # scientific leaf; install() retains both declarations as aliases.
            with self.lock:
                records=list(self.state['records'].values())
            began = time.monotonic()
            next_stop_check = began

            def check_history_stop():
                nonlocal next_stop_check
                now = time.monotonic()
                if now >= next_stop_check:
                    if metadata_stopped():
                        raise PreparationYield('CONFIGURATION_HISTORY')
                    next_stop_check = now + 0.5

            def matches_history(previous):
                check_history_stop()
                return matching_physical_configuration(fixed_root, previous['configuration'], rounds, physical)

            comparable = [old for old in records if old is not rec and old.get('method') == request['method']
                          and old.get('configuration')]
            ready_history = (old for old in comparable if old.get('status') == 'READY_FOR_SEARCH')
            twin = next((old for old in possible_physical_history(fixed_root, ready_history, rounds, check_history_stop)
                         if matches_history(old)), None)
            if twin is not None:
                self.log(event='STAGE_TIMING', stage='configuration_history', method=request['method'],
                         key=rec['key'], seconds=time.monotonic()-began, reused=True)
                rec.update(status='READY_FOR_SEARCH',signal=deepcopy(twin['signal']),intake=deepcopy(twin['intake']),
                    quote=deepcopy(twin['quote']),prices=deepcopy(twin['prices']),price_policy=twin.get('price_policy','MODEL'),
                    reused_physical_configuration=twin['configuration'],new_scientific_calls=0,
                    design=dict(L_D=config['spec']['L_D'],formula=config['spec']['formula'],kappa=enc(dec(config['spec']['kappa']['value'])),delta_pf=config['spec']['delta_pf']),
                    schedule=deepcopy(twin.get('schedule',[])))
                self.save_record(rec);return rec
            def repaired_twin(twin):
                original=saved_df_repair or archived_plan_repair
                if original is None:return False
                from .rpe_h4_saved_signal_repair import original_record
                original_key=original['key']
                return (original_record(twin,original_key) or
                        (twin.get('status')=='HELD_WITH_REASON' and not twin.get('scientific_failure')
                         and twin.get('reason')=='PRIOR_PHYSICAL_PREPARATION_FAILED_NO_AUTOMATIC_RETRY:'+original_key))
            protected_history = (old for old in comparable if preparation_retry_protected(old) and not repaired_twin(old))
            failed_twin = next((old for old in possible_physical_history(fixed_root, protected_history, rounds, check_history_stop)
                                if matches_history(old)), None)
            self.log(event='STAGE_TIMING', stage='configuration_history', method=request['method'],
                     key=rec['key'], seconds=time.monotonic()-began, reused=False)
            if failed_twin is not None:
                raise Held('PRIOR_PHYSICAL_PREPARATION_FAILED_NO_AUTOMATIC_RETRY:'+failed_twin['key'])
            initial_registry = self.price_registry_digest()
            quote_available = True
            try:
                initial_quote = self.initial_quote(config, cref, d)
            except (Held, ValueError, KeyError, OSError, subprocess.CalledProcessError) as error:
                if not exploratory:
                    raise
                quote_available = False
                rec['exploratory_price_reason'] = str(error)
                initial_quote = dict(configuration_id=config['id'], policy='MODEL', rows=[], complete=False,
                                     price_registry_at_quote=initial_registry)
            holds=price_source_holds(initial_quote)
            if request['method']=='PR_PAULI':
                already_started = (bool(old and old.get('signal')) or
                    any(d.glob('PAULI_SIGNALS.*.json')) or any(d.glob('PAULI_COMPILE.*.json')) or
                    any(d.glob('PAULI_PRICES.*.json')) or (d/'PAULI_SIGNAL_REQUEST.json').exists())
                if holds and not exploratory and not already_started and getattr(self, 'stage_executor', None) is None:
                    # Another scoped Pauli model cannot resolve the existing
                    # per-axis choice. Ordinary missing axes still calibrate.
                    put(d/'FINAL_QUOTE.json',initial_quote)
                    record_price_holds(rec,holds)
                    rec.update(signal_deferred_for_price=True,registry_at_hold=initial_registry)
                    raise Held(price_hold_reason(holds))
            if request['method']=='PR_DF':
                descriptor=request.get('tail_descriptor')
                rec['deferred_tail_descriptor'] = descriptor
                rec['deferred_configuration'] = cref
                if not (rec.get('signal') and rec.get('intake')):
                    df_bundles=self.saved_signal_packets('PR_DF')
                    if saved_df_repair is not None:
                        if any((d/name).exists() for name in ('DF_SIGNALS.DISTRIBUTED.json','DF_SIGNALS.STARTED.json')):
                            raise Held('SAVED_DF_SIGNAL_REPAIR_HAS_EXISTING_OWNER_NO_AUTOMATIC_RETRY')
                        original_config=saved_df_repair['configuration']
                        original_descriptor=original_config['spec']['split']['lambda_source']
                        # Rebuild only the metadata packet from its accepted
                        # raw rounds. An alias uses the normal saved-packet
                        # planner and must not start a missing signal round.
                        original_directory=self.directory/'candidates'/saved_df_repair['key']/'accepted-signal-reuse'
                        original=self.df_signals(original_config,saved_df_repair['configuration_ref'],original_directory,
                            original_descriptor,plan=saved_df_repair['plan'],bundles=saved_df_repair.get('bundles',[]),
                            saved_repair=saved_df_repair)
                        if original['packet_source'] not in df_bundles:
                            df_bundles=[*df_bundles,original['packet_source']]
                    if parent := request.get('horizon_parent'):
                        for packet in (parent['signal_packet'], *saved_packets):
                            if packet not in df_bundles:
                                df_bundles = [*df_bundles, packet]
                    plan_args = dict(configuration=config, tail_descriptor=descriptor,
                                     saved_bundles=df_bundles, terminal_reference=request.get('terminal_reference'))
                    if existing_signal_only:
                        # A newly arrived packet must invalidate only the metadata plan.
                        df_plan = self.service('df-plan', plan_args, d, tag='DF_SAVED_PLAN_'+key(plan_args))
                    else:
                        df_plan = self.service('df-plan', plan_args, d)
                    matching_packets = df_plan.pop('matching_saved_packets', None)
                    if (isinstance(matching_packets, dict) and isinstance(matching_packets.get('packets'), list)
                            and not (request.get('horizon_parent') or saved_df_repair)
                            and matching_packets.get('inventory_sha256') == hashlib.sha256(
                                json.dumps(df_bundles, sort_keys=True).encode()).hexdigest()):
                        # The planner has checked the complete inventory for
                        # the candidate. Keep only packets containing its
                        # physical rounds for the original staging validator.
                        df_bundles = [packet for packet in df_bundles if packet in matching_packets['packets']]
                    conflicts=df_plan.get('saved_signal_conflicts',[])
                    if conflicts:
                        rec['conflicting_signal_rounds']=conflicts
                        rounds=','.join(str(row['m']) for row in conflicts)
                        raise Held('DF_SAVED_SIGNAL_CONFLICT:rounds='+rounds)
                    recovered_rounds = set(recovered_terminal['obtained']) if recovered_terminal else set()
                    if existing_signal_only and any(row['decision'] != 'REUSE' and str(row['m']) not in recovered_rounds
                                                    for row in df_plan['rounds']):
                        raise PreparationWait('AWAIT_ORIGINAL_DF_HORIZON_SIGNAL_OR_SAVED_PACKET')
                    if df_plan.get('unsupported_rounds') or any(row['decision']=='UNSUPPORTED' for row in df_plan['rounds']):
                        raise Held('DF_PROVIDER_UNSUPPORTED:'+str(df_plan))
            def intake_work(signal):
                if rec.get('intake'):
                    return rec['intake']
                intake = dict(method=request['method'],configuration=signal.get('configuration_source',cref),
                              packet=signal['packet_source'],view=str(self.path(
                                  'B_VIEW' if request['method']=='PR_PAULI' else 'DF_Q3_VIEW')))
                if request.get('horizon_parent'):
                    intake['M'] = request['M']
                return self.service('intake',intake,d,tag='DF_HORIZON_INTAKE' if request.get('horizon_parent') else None)
            def signal_work():
                if rec.get('signal') and rec.get('intake'):
                    return rec['signal']
                return (self.pauli_signals(config,prepared,d)if request['method']=='PR_PAULI'
                        else self.df_signals(config,cref,d,descriptor,plan=df_plan,bundles=df_bundles,
                                             horizon_parent=request.get('horizon_parent')))
            # Both branches depend on the frozen configuration, not on each
            # other's numerical result. They share host slots through the
            # executor rather than independently reserving CPU resources.
            def available_price():
                if not quote_available:
                    return initial_quote
                # In ordinary exploratory PR-DF, price work is needed only
                # after Q3 finds feasible allocations. This applies to every
                # mapper/width, not just the maximum-width mapper. Continue
                # exact already-owned work through its existing result path.
                if defer_new_df_price(request, initial_quote, d, exploratory=exploratory):
                    rec['exploratory_price_reason'] = 'PRICE_DEFERRED_UNTIL_Q3_FEASIBILITY'
                    return initial_quote
                try:
                    return self.price(config, cref, prepared, request, d, initial_quote)
                except Held as error:
                    if not exploratory:
                        raise
                    rec['exploratory_price_reason'] = str(error)
                    if isinstance(error, PreparationWait) and error.job_id:
                        rec['pending_preparation_job'] = error.job_id
                    return initial_quote
            if getattr(self,'stage_executor',None)is not None:
                with ThreadPoolExecutor(max_workers=2)as pool:
                    signal_future=pool.submit(signal_work)
                    price_future=pool.submit(available_price)
                    signal=signal_future.result();rec.update(signal=signal);self.save_record(rec)
                    intake=intake_work(signal)
                    rec['intake']=intake;self.save_record(rec);quote=price_future.result()
            else:
                signal=signal_work();rec.update(signal=signal);self.save_record(rec)
                intake=intake_work(signal)
                rec['intake']=intake;self.save_record(rec)
                quote=available_price()
            if not quote['complete'] and not exploratory:
                quoted_registry = quote.get('price_registry_at_quote', initial_registry)
                if quote.get('price_decisions'):
                    rec['price_actions']=quote['price_decisions']
                holds = price_source_holds(quote)
                record_price_holds(rec, holds)
                if request['method']=='PR_DF':
                    count = sum(row.get('unit_price_RZ') is None for row in quote['rows'])
                    raise Held(f'{DF_PRICE_UNAVAILABLE}{count} unresolved price axes (DF_PRICE_DECISIONS.json)')
                if holds:
                    rec['price_actions'] = [dict(m=row['m'], axis=row['axis'],
                        physical_id=row['physical_id'], quote_needs=row['needs'],
                        action='RECHECK_REGISTERED_PRICE_EVIDENCE', new_calculation=False,
                        recheck_on='PRICE_REGISTRY_CHANGED') for row in quote['rows']
                        if row.get('unit_price_RZ') is None and row.get('needs')]
                    raise Held(price_hold_reason(holds))
                raise Held('PRICE_RULE_INCOMPLETE:'+str(quote.get('classifications')))
            put(d/'FINAL_QUOTE.json', quote)
            quote_commit=publish([d],'Publish candidate quote and receipt bindings')
            if exploratory and not quote['complete']:
                rec.update(registry_at_hold=quote.get('price_registry_at_quote', initial_registry),
                           price_status='EXPLORATORY_PRICE_UNAVAILABLE')
            with self.lock:
                local_registry=d/'PRICE_RULES.json'
                # DF publishes step rules through the locked registry writer.
                if request['method'] == 'PR_PAULI' and local_registry.exists():
                    current=read(self.registry);merged={e['name']:e for e in current['entries']};merged.update({e['name']:e for e in read(local_registry)['entries']});put(self.registry,dict(current,entries=list(merged.values())))
            rec.pop('preparation_recovery', None)
            if quote.get('price_decisions'):
                rec['price_actions'] = quote['price_decisions']
            else:
                rec.pop('price_actions', None)
            if exploratory and quote['complete']:
                rec.pop('price_status', None)
            rec.update(status='READY_FOR_SEARCH',retry_protected=False,scientific_failure=False,quote=dict(commit=quote_commit,path=rel(d/'FINAL_QUOTE.json')),
                price_policy='MODEL',prices=[r['unit_price_RZ']for r in quote['rows']] if quote['complete'] else None,
                design=dict(L_D=config['spec']['L_D'],formula=config['spec']['formula'],kappa=enc(dec(config['spec']['kappa']['value'])),
                    delta_pf=config['spec']['delta_pf']),schedule=[dict(m=r['m'],T=r['T'],q=r['q_PF'],R=r['R_outer'],actual_delta_pf=r['actual_delta_pf'],structure=r['structure'],physical_id=r['candidate']['id'])for r in config['rounds']])
        except PreparationYield as exc:
            rec.update(status='SELECTED',reason='ORCHESTRATOR_YIELD_BEFORE_STAGE:'+str(exc),
                interrupted_before_stage=str(exc),scientific_failure=False)
        except Held as exc:
            text=str(exc)
            df_decisions = d/'DF_PRICE_DECISIONS.json'
            if request['method'] == 'PR_DF' and df_decisions.is_file():
                rec['price_actions'] = read(df_decisions)
            inspect = getattr(getattr(self, 'stage_executor', None), 'hold_evidence', None)
            if inspect is not None and (evidence := inspect(d, text)) is not None:
                rec['preparation_recovery'] = evidence
            waiting=text.startswith(('PRICE_RULE_INCOMPLETE:','PRICE_EVIDENCE_REQUIRED:'))
            operational=isinstance(exc, PreparationWait)
            if operational and exc.job_id:
                rec['pending_preparation_job'] = exc.job_id
            unavailable = (request['method']=='PR_DF' and text.startswith(DF_PRICE_UNAVAILABLE) or
                           request['method']=='PR_PAULI' and bool(rec.get('price_actions')) and waiting)
            classification=preparation_failure_class(text,rec.get('preparation_recovery'))
            if not operational and classification!='SCIENTIFIC_NUMERICAL_FAILURE' and metadata_only_failure(d):
                classification='TECHNICAL_INPUT_OR_TOOL_FAILURE'
                rec['metadata_revision']=self.metadata_revision()
            rec.update(status='WAITING_DISTRIBUTED_PREPARATION'if operational else
                       'PRICE_NOT_EVALUATED'if unavailable else'WAITING_INPUTS'if waiting else'HELD_WITH_REASON',reason=text,
                       recoverable_preparation=operational,
                       failure_class=classification,
                       retry_protected=any(t in text for t in ('STAGE_FAILED:','NUMERICAL_GATE','NO_AUTOMATIC_RETRY','NO_RETRY','NO_DUPLICATE')),
                       scientific_failure=classification=='SCIENTIFIC_NUMERICAL_FAILURE')
        except Exception as exc:
            rec.update(status='HELD_TECHNICAL_FAILURE',reason=type(exc).__name__+': '+str(exc),
                failure_class='TECHNICAL_INPUT_OR_TOOL_FAILURE',retry_protected=True,scientific_failure=False)
            if metadata_only_failure(d):
                rec['metadata_revision']=self.metadata_revision()
        finally:
            if physical_guard is not None:physical_guard.release()
        if request.get('horizon_parent'):
            marker = d/'DF_SIGNALS.DISTRIBUTED.json'
            if marker.is_file():
                rec['horizon_signal_job'] = read(marker)['job_id']
        if (rec['status'].startswith(('HELD','STOP','WAITING')) or rec['status'] in DF_PRICE_RECHECK_STATES) and not rec.get('signal_deferred_for_price'):
            rec['registry_at_hold']=quoted_registry or self.price_registry_digest()
            if rec['method'] == 'PR_DF' and rec['status'] in DF_PRICE_RECHECK_STATES:
                rec['df_price_evidence_at_decision'] = self.df_price_evidence_snapshot(rec)
        self.save_record(rec);self.log(event='CANDIDATE_COMPLETED',method=request['method'],status=rec['status'],reason=rec.get('reason'));return rec

    def plan(self,request):
        """Normal preparation entry without a scientific producer call.

        h/T and the requested width are passed to each existing mapper. A missing
        descriptor/dictionary or an unrepresentable step is returned as needs;
        another candidate can continue independently.
        """
        if request.get('method')not in ('PR_PAULI','PR_DF'):raise ValueError('PR_CANDIDATE_COMPLETION_ONLY')
        identifier=key(request);prior=self.state['records'].get(identifier)
        if prior and prior['status']=='READY_FOR_SEARCH':return dict(prior,resumed=True,plan_only=True)
        d=self.directory/'plans'/identifier/self.price_registry_digest()
        answer=d/'PLAN.json'
        if answer.exists():return dict(read(answer),resumed=True)
        d.mkdir(parents=True,exist_ok=True)
        out=dict(status='WAITING_INPUTS',method=request['method'],request=deepcopy(request),plan_only=True,
                 source=self.source,configuration=None,rounds=[],calibration_requests=[],new_scientific_calls=0)
        try:
            if request['method']=='PR_PAULI':
                config,prepared=self.pauli_configuration(request,d,allow_science=False)
                signals=prepared.get('signal_plan')or dict(status='SOURCE_UNRESOLVED',rounds=[],unsupported_rounds=list(range(13)))
            else:
                selected=deepcopy(request);descriptor=self.saved_df_descriptor(selected)
                if descriptor:selected['tail_descriptor']=descriptor
                generated=self.service('df-generate',selected,d)
                if generated.get('status')!='CONFIGURATION_READY':
                    out.update(reason=generated.get('reason',generated.get('status')),configuration_needs=generated)
                    put(answer,out);return out
                config=generated['configuration'];prepared=None
                signals=self.service('df-plan',dict(configuration=config,tail_descriptor=selected.get('tail_descriptor'),
                    saved_bundles=self.saved_signal_packets('PR_DF'),terminal_reference=selected.get('terminal_reference')),d)
            quote=self.initial_quote(config,config,d)
            holds = price_source_holds(quote) if request['method']=='PR_DF' else {}
            if request['method']=='PR_PAULI':
                cal=self.service('pauli-price-plan',dict(configuration=config,prepared_item=prepared,price_quote=quote,
                    workspace=str(self.settings.get('pauli_workspace',self.path('A_WORKSPACE')))),d)
            else:
                cal=self.df_price_plan(config,quote,d)
                if holds:
                    out['reason'] = price_hold_reason(holds)
                    record_price_holds(out, holds)
            signal_rows={r['m']:r for r in signals.get('rounds',[])}
            out.update(configuration=config,configuration_id=config['id'],signal_plan=signals,price_quote=quote,
                calibration_plan=cal,calibration_requests=cal.get('calibration_requests',cal.get('groups',[])),
                rounds=[dict(m=r['m'],physical_id=r['candidate']['id'],T=r['T'],q=r['q_PF'],R=r['R_outer'],
                    actual_delta_pf=r['actual_delta_pf'],signal=signal_rows.get(r['m'],dict(decision='SOURCE_UNRESOLVED')),
                    price_axes=[row for row in quote['rows']if row['m']==r['m']])for r in config['rounds']],
                requested_delta_pf=config['spec']['delta_pf'],readiness=dict(configuration=True,
                    signal=not signals.get('request_rounds')and not signals.get('unsupported_rounds')
                        and len(signals.get('reuse_rounds',[]))==len(config['rounds']),
                    prices=quote['complete']))
        except Held as exc:out['reason']=str(exc)
        put(answer,out)
        return out

    def prepare_family(self,request,allow_science=False):
        """Prepare a chosen split's mapper metadata only, never signal or price.

        The caller supplies a same-H template kappa solely to obtain that split's
        constants. Each split still derives its own descriptor/dictionary; the
        template never supplies another split's coefficients.
        """
        if request.get('method')not in('PR_PAULI','PR_DF'):raise ValueError('PR_CANDIDATE_COMPLETION_ONLY')
        d=self.directory/'family_metadata'/key(request);d.mkdir(parents=True,exist_ok=True)
        out=dict(status='NEEDS_FAMILY_PREPARATION',configuration=None,needs=[],
                 new_signal_calls=0,new_price_calls=0,scope='DICTIONARY_DESCRIPTOR_AND_MAPPER_METADATA_ONLY')
        try:
            if request['method']=='PR_PAULI':
                config,prepared=self.pauli_configuration(request,d,allow_science=allow_science)
                out.update(configuration=config,configuration_source=prepared.get('configuration_source'))
            else:
                selected=deepcopy(request);descriptor=self.saved_df_descriptor(selected)
                if descriptor:selected['tail_descriptor']=descriptor
                generated=self.service('df-generate',selected,d)
                if generated.get('status')=='NEEDS_DF_TAIL_DESCRIPTOR'and allow_science:
                    prefix=selected['design']['L_D'];target=d/'DF_TAIL_DESCRIPTOR.json'
                    template=selected.get('template_source')or dict(commit='0defa286c53a1b9acf513be453907bcad83102b3',path='docs/research/d_pr_df_ld7_v0_results_20261116/generation/CONFIGURATION.json')
                    self.call([self.path('NATIVE'),'-B',str(ROOT/'scripts/derive_pr_df_candidate_descriptor.py'),'--prefix',str(prefix),
                        '--configuration',template['commit']+':'+template['path'],'--output',str(target),'--source',self.stage_source('DF_DESCRIPTOR'),
                        '--signal-view',str(self.path('SIGNAL_VIEW'))],
                        d,'DF_DESCRIPTOR',target,science=True)
                    fixed=publish([d],'Fix chosen split descriptor for mapper metadata')
                    selected['tail_descriptor']=dict(commit=fixed,path=rel(target))
                    generated=self.service('df-generate',selected,d,tag='DF_GENERATE_WITH_DESCRIPTOR')
                if generated.get('status')!='CONFIGURATION_READY':
                    out.update(reason=generated.get('reason',generated.get('status')),needs=[generated])
                    if generated.get('status') == 'UNSUPPORTED':
                        out['status'] = 'UNSUPPORTED_MAPPER'
                    put(d/'FAMILY.json',out);return out
                out.update(configuration=generated['configuration'],configuration_source=generated.get('configuration_source'),
                           tail_descriptor=selected.get('tail_descriptor'))
            out.update(status='CONFIGURATION_READY',needs=[])
            if out.get('tail_descriptor'):
                self.state.setdefault('family_metadata',{})[key(dict(method=request['method'],L_D=request['design']['L_D']))]=dict(
                    method=request['method'],L_D=request['design']['L_D'],tail_descriptor=out['tail_descriptor'])
                self.save()
        except Held as exc:out.update(reason=str(exc),needs=[str(exc)])
        put(d/'FAMILY.json',out);return out

    def pauli_configuration(self,r,d,allow_science=True):
        workspace=Path(self.settings.get('pauli_workspace',self.path('A_WORKSPACE')));d.mkdir(parents=True,exist_ok=True)
        saved=[dict(commit='d7a976a629a6db68197b24f8f86734e109c8bf5d',path=p)for p in (
            'docs/research/rpe_split_preparation_20261116/LD4/PREPARATION_P1.0.CONFIGURATION.json',
            'docs/research/rpe_split_preparation_20261116/LD6/PREPARATION.0.CONFIGURATION.json')]
        def prepare(item,tag,science=False):
            inp=d/(tag+'.REQUEST.json');out=d/(tag+'.json')
            put(inp,dict(kind='pauli_native',items=[item],saved_configurations=saved,saved_packets=self.saved_signal_packets('PR_PAULI')))
            cache=(self.directory/'PAULI_SPLITS.json')if hasattr(self,'directory')else d/'SPLITS.json'
            cmd=[self.path('NATIVE'),'-B',str(workspace/'scripts/prepare_pauli_candidate.py'),'--request',str(inp),'--output',str(out),'--cache',str(cache)]
            if self.settings.get('pauli_saved_inputs') and not science:
                cmd[2:2]=[str(Path(__file__).with_name('rpe_pauli_saved_inputs.py')),
                          json.dumps(self.settings['pauli_saved_inputs'])]
            requested_prefix=(item.get('configuration')or{}).get('spec',{}).get('L_D',(item.get('configuration')or{}).get('L_D'))
            if requested_prefix in (7,8,9):cmd+=['--p0-builder','no-drop']
            if science:
                publish([d],'Fix selected Pauli P0 request')
                cmd+=['--prepare-missing','--source',git('rev-parse','HEAD',cwd=workspace),'--p0-directory',str(workspace/'docs/research/d2_auto_p0_20261116')]
            lock=getattr(self,'pauli_metadata_lock',None)
            with (lock if lock is not None else nullcontext()):
                response=self.call(cmd,d,tag,out,science=science)
            if not response.get('items'):
                raise Held('A_PREPARATION:'+str(response.get('status'))+':'+str(response.get('missing_inputs',[])))
            return response['items'][0]
        if r.get('configuration'):
            config=value(r['configuration'])if 'commit'in r['configuration']else r['configuration']
            item=prepare(dict(item_id='B2_SELECTED',configuration=config),'A_CANONICAL')
        else:
            design=r['design'];item=prepare(dict(item_id='B2_SELECTED_BASE',configuration=dict(L_D=design['L_D'])),'A_BASE')
            if item['status']=='NEEDS_SPLIT_PREPARATION':
                if not allow_science:raise Held('CONFIGURATION_PREPARATION_REQUIRED_NOT_EXECUTED:'+str(item))
                if design['L_D']in(7,8,9):raise Held('REGISTERED_NO_DROP_CONFIGURATION_UNRESOLVED_NO_P0_RETRY:'+str(design['L_D']))
                item=prepare(dict(item_id='B2_SELECTED_BASE',configuration=dict(L_D=design['L_D'])),'A_BASE_P0',True)
            if item['status']!='GENERATED':raise Held('A_PREPARATION:'+str(item))
            base=item['configuration'];changes=dict(formula=design['formula'],K=design.get('K',2),kappa_multiplier=str(dec(design['kappa'])/dec(base['spec']['kappa']['value'])))
            if design.get('delta_pf')is not None:changes['delta_pf']=design['delta_pf']
            else:changes['delta_over_h']=design['delta_over_h']
            item=prepare(dict(item_id='B2_SELECTED',configuration=base,changes=changes),'A_DESIGN')
        if item['status']!='GENERATED':raise Held('A_CONFIG_NOT_READY:'+str(item))
        return item['configuration'],item

    @staticmethod
    def pauli_signal_inputs(workspace, relative, config, descriptor, packets):
        base = workspace/relative
        frozen = base/'SAVED_PACKETS.json'
        if not frozen.is_file() or read(frozen) == packets:
            return relative, packets
        if read(base/'CONFIGURATION.json') != config:
            raise Held('FIXED_PAULI_SIGNAL_CONFIGURATION_DIFFERS')
        old_descriptor = read(base/'DESCRIPTOR.json') if (base/'DESCRIPTOR.json').is_file() else None
        if descriptor != old_descriptor:
            raise Held('FIXED_PAULI_SIGNAL_DESCRIPTOR_DIFFERS')
        state = base/'SIGNAL_STATE.json'
        if state.is_file() and read(state).get('status') == 'SIGNALS_READY':
            # The fixed wrapper reuses the original complete packet.
            return relative, read(frozen)
        if any(base.rglob('SIGNALS_STARTED.json')) or any(base.rglob('STOP*.json')):
            raise Held('PRIOR_PAULI_SIGNALS_STARTED_OR_STOPPED_NO_AUTOMATIC_RETRY')
        # Acquire only missing rounds using the updated evidence. The old
        # metadata and the fixed science contract remain independently readable.
        return relative/('saved-packets-'+key(packets)), packets

    def pauli_signals(self,config,prepared,d):
        packets=self.saved_signal_packets('PR_PAULI')
        source=prepared['descriptor']['source']
        if 'commit'in source and 'path'not in source:raise Held('PAULI_DESCRIPTOR_SOURCE_UNRESOLVED')
        # Saved LD1/2/3/5 descriptors use A's index/context locator, not a
        # commit/path override. Let that same fixed entry resolve its saved
        # descriptor. Derived prefixes still require the explicit envelope.
        descriptor=(dict(prefix=config['spec']['L_D'],binding=config['spec']['binding'],
            descriptor=prepared['descriptor']['descriptor'],source=source)if 'commit'in source else None)
        if descriptor is None and(config['spec']['L_D']not in(1,2,3,5)or not all(k in source for k in('index','context_sha256'))):
            raise Held('PAULI_DESCRIPTOR_SOURCE_UNRESOLVED')
        workspace=Path(self.settings.get('pauli_workspace',self.path('A_WORKSPACE')))
        relative=Path('docs/research/d2_automatic_pr_20261116')/config['id'][:20]/self.settings.get('signal_epoch','descriptor_envelope_v2')
        relative,packets=self.pauli_signal_inputs(workspace,relative,config,descriptor,packets)
        request=dict(configuration=config,tail_descriptor=descriptor,saved_packets=packets,
            workspace=str(workspace),directory=str(relative),interpreter=self.path('NATIVE'))
        if self.settings.get('pauli_saved_inputs'):
            request['pauli_saved_inputs']=self.settings['pauli_saved_inputs']
        inp=d/'PAULI_SIGNAL_REQUEST.json';out=d/'PAULI_SIGNAL_RESULT.json';put(inp,request)
        result=self.call([self.path('NATIVE'),'-B',str(ROOT/'scripts/run_pr_pauli_candidate_signals.py'),'--request',str(inp),'--output',str(out),'--execute'],d,'PAULI_SIGNALS',out,science=True)
        if result['status']!='SIGNALS_READY':raise Held('PAULI_SIGNAL:'+str(result.get('reason')or result['status']))
        return result

    def terminal_df_stage_recovery(self, directory):
        """Identify the metadata-only staging failure using its original signal receipt."""
        d = Path(directory)
        if not d.resolve().is_relative_to(self.directory.resolve()):
            return None
        bridge = getattr(self, 'stage_executor', None)
        if bridge is None or not (d/'df-stage.RETURN.json').is_file():
            return None
        try:
            stage = read(d/'df-stage.RETURN.json')
            start = read(d/'df-stage.STARTED.json')
            if (stage['returncode'] != 1 or stage.get('signal') is not None
                    or start.get('science') is not False or start.get('automatic_retry') is not False
                    or stage['source'] != start['source']
                    or (d/'df-stage.json').exists() or (d/'df_carrier'/'STAGING.json').exists()
                    or not (d/'df-stage.log').read_text().rstrip().endswith(
                        'ValueError: Unexpected obtained round; do not replace saved evidence')):
                return None
            original = d/'DF_SIGNAL_REQUEST.json'
            frozen = read(original)
            frozen_plan = frozen['plan']
            staged = read(d/'df_carrier'/'PLAN.json')
            frozen_request = read(d/'df-stage.INPUT.json')
            terminal = frozen_plan.get('terminal_reference')
            final_round = max(row['m'] for row in frozen_plan['rounds'])
            requested = [row for row in frozen_plan['rounds'] if row['decision'] == 'REQUEST']
            reused = [row for row in staged['rounds'] if row['m'] == final_round and row['decision'] == 'REUSE']
            if (not terminal or terminal != staged.get('terminal_reference')
                    or terminal != frozen_request.get('terminal_reference')
                    or frozen_plan['configuration_id'] != staged['configuration_id']
                    or [row['m'] for row in requested] != [final_round] or len(reused) != 1
                    or requested[0]['physical_key'] != reused[0]['physical_key']):
                return None
            receipt = read(d/'DF_SIGNALS.RETURN.json')
            job_id = receipt['job_id']
            proof = bridge.recovery_evidence(d, 'DF_SIGNALS', job_id)
            if (receipt['returncode'] != 0 or receipt.get('signal') is not None
                    or receipt.get('automatic_retry') is not False or receipt.get('transport') != 'distributed'
                    or receipt['source'] != frozen['execution_source']
                    or proof['action'] != 'IMPORT_SUCCESSFUL_STAGE'):
                return None
            result_file = d/'df_signals'/'RESULT.json'
            result = read(result_file)
            obtained = frozen_request['obtained']
            round_key = str(final_round)
            raw_file = d/'df_signals'/'raw'/f'm{final_round}.json'
            if (result['status'] != 'REQUESTED_ROUNDS_COMPLETE'
                    or result['configuration_id'] != frozen_plan['configuration_id']
                    or result['requested_rounds'] != [final_round]
                    or len(result['rows']) != 1 or result['rows'][0]['status'] != 'VALID'
                    or result['rows'][0]['m'] != final_round or result['rows'][0]['raw_path'] != rel(raw_file)
                    or set(obtained) != {round_key} or obtained[round_key]['path'] != rel(raw_file)):
                return None
            accepted_job = bridge.executor.run_dir/'jobs'/'PREPARATION:signal'/job_id
            accepted = read(accepted_job/'OUTCOME.json')
            accepted_receipt = read(accepted_job/'PROCESS_RETURN.json')
            if (accepted['status'] != 'PREPARATION_COMPLETE' or accepted_receipt['returncode'] != 0
                    or accepted_receipt.get('signal') is not None
                    or any(accepted['artifacts'].get('workspace/'+rel(path)) != hashlib.sha256(path.read_bytes()).hexdigest()
                           for path in (original, result_file, raw_file))):
                return None
            locator = dict(commit=git('log', '-1', '--format=%H', '--', rel(original)), path=rel(original))
            for source, path in ((locator, original), (obtained[round_key], raw_file)):
                if subprocess.check_output(['git','show',source['commit']+':'+source['path']], cwd=ROOT) != path.read_bytes():
                    return None
            return dict(obtained=obtained, obtained_request=locator, result=result, job_id=job_id)
        except (OSError, ValueError, KeyError, TypeError, subprocess.CalledProcessError):
            return None

    def df_signals(self,config,cref,d,descriptor,*,plan,bundles,horizon_parent=None,saved_repair=None):
        from .rpe_df_closure_screening import BUNDLE_TAG, recorded_closure, screening_copy, screening_enabled

        result=dict(rows=[],new_provider_calls=0);obtained={}
        obtained_request = None
        screening = []
        terminal = plan.get('terminal_reference')
        marker = d/'DF_SIGNALS.DISTRIBUTED.json'
        local_marker = d/'DF_SIGNALS.STARTED.json'
        recovering = marker.is_file() or local_marker.is_file()
        if saved_repair is not None and recovering:
            raise Held('SAVED_DF_SIGNAL_REPAIR_HAS_EXISTING_OWNER_NO_AUTOMATIC_RETRY')
        repair = saved_repair or (self.terminal_df_stage_recovery(d) if terminal and recovering else None)
        if repair is not None:
            obtained, obtained_request, result = (repair[k] for k in ('obtained','obtained_request','result'))
        elif recovering or any(row['decision']=='REQUEST' for row in plan['rounds']):
            max_width=self.max_width_source(config)
            source=self.stage_source('DF_SIGNALS')
            normalizer = self.settings.get('df_normalizer_revision')
            request=dict(configuration=cref,plan=plan,tail_descriptor=descriptor,execution_source=source,
                         output_directory=rel(d/'df_signals'),runtime=dict(signal_view=str(self.path('SIGNAL_VIEW'))))
            if normalizer:
                request['runtime']['normalizer_revision'] = normalizer
            inp = d/'DF_SIGNAL_REQUEST.json'
            frozen_path = rel(inp)
            if recovering:
                command = (read(marker)['request']['preparation']['command']
                           if marker.is_file() else read(local_marker)['command'])
                input_commit = command[command.index('--inputs-commit')+1]
                frozen_path = rel(Path(command[command.index('--input')+1]))
                frozen = value(dict(commit=input_commit, path=frozen_path))
                if (frozen['execution_source'] != source
                        or frozen['plan'].get('terminal_reference') != terminal
                        or value(frozen['configuration']) != config or frozen != read(inp)):
                    raise Held('Existing DF signal attempt has different fixed inputs')
            else:
                put(inp,request)
                input_commit=publish([d],'Fix missing DF round jobs')
            output=d/'df_signals/RESULT.json'
            transport_root = (Path(globals()['FIXED_RUN_PR_PRICE_SERVICE']).parents[1]
                              if (terminal or normalizer) and globals().get('FIXED_RUN_PR_PRICE_SERVICE') else ROOT)
            result=self.call([self.path('NATIVE'),'-B',str(transport_root/'scripts/run_pr_df_candidate_signal_jobs.py'),
                '--input',str(inp),'--inputs-commit',input_commit,'--source',source,
                *(['--transport-source', max_width or self.settings['df_signal_caller_source']] if normalizer or max_width else [])],
                d,'DF_SIGNALS',output,science=True,
                **({'poll':True} if terminal else {}))
            screening = result.get('closure_screening_rounds', [])
            if screening:
                if horizon_parent or not screening_enabled(self.settings,plan):
                    raise Held('DF_CLOSURE_SCREENING_REQUIRES_EXPLORATORY_SCOPE')
            elif result['status']not in ('REQUESTED_ROUNDS_COMPLETE','SIGNALS_READY','MISSING_ROUNDS_COMPLETE'):
                raise Held('DF_SIGNAL_RESULT:'+str(result['status']))
            raw=publish([d],'Publish missing DF round signals')
            obtained={str(x['m']):dict(commit=raw,path=x['raw_path'])for x in result['rows']if x.get('raw_path')}
            if screening:
                copied={}
                for m in screening:
                    original=obtained[str(m)]
                    path=d/'closure-screening'/f'm{m}.json'
                    put(path,screening_copy(value(original),original))
                    copied[str(m)]=rel(path)
                shadow_commit=publish([d/'closure-screening'],'Bind provisional DF closures to original results')
                obtained.update({m:dict(commit=shadow_commit,path=path) for m,path in copied.items()})
            if obtained:
                obtained_request = dict(commit=input_commit, path=frozen_path)
        if repair:
            staged, stage_tag = d/'df_carrier-reconciled', ('DF_SAVED_STAGE_RECONCILED' if saved_repair else 'DF_TERMINAL_STAGE_RECONCILED')
        elif horizon_parent:
            staged, stage_tag = d/'df_carrier-horizon', 'DF_HORIZON_STAGE'
        elif screening:
            staged, stage_tag = d/'df_carrier-closure-screening', 'DF_SCREENING_STAGE'
        else:
            staged, stage_tag = d/'df_carrier', None
        stage_inputs = dict(configuration=cref, directory=rel(staged), obtained=obtained,
                            tail_descriptor=descriptor, saved_bundles=bundles, terminal_reference=terminal)
        if obtained_request is not None:
            stage_inputs['obtained_request'] = obtained_request
        if horizon_parent is not None:
            stage_inputs['horizon_parent'] = horizon_parent
        st=self.service('df-stage',stage_inputs,d,tag=stage_tag)
        if st['status']!='CARRIERS_READY':raise Held('DF_CARRIER:'+str(st))
        carrier=publish([d],'Fix unified DF raw carrier')
        configref=dict(commit=carrier,path=rel(staged/'CONFIGURATION.json'))
        bundle_inputs = dict(configuration_source=configref,tail_descriptor=descriptor,
            saved_bundles=bundles,terminal_reference=terminal,
            raw_sources={str(row['m']):dict(commit=carrier,path=rel(staged/'raw'/('m'+str(row['m'])+'.json')))
                         for row in config['rounds']})
        bundle_tag = BUNDLE_TAG if screening else 'DF_HORIZON_BUNDLE' if horizon_parent else 'df-bundle'
        if horizon_parent:
            bundle_inputs['horizon_parent'] = horizon_parent
        self.service('df-bundle',bundle_inputs,d,tag=bundle_tag)
        pub=publish([d],'Assemble DF bundle for normal intake')
        signals = dict(status='SIGNALS_READY', configuration_source=configref,
                       packet_source=dict(commit=pub,path=rel(d/(bundle_tag+'.json'))),
                       new_signal_calls=0 if repair else result.get('new_provider_calls'))
        closure = {}
        for row in config['rounds']:
            m = row['m']
            try:
                closure[str(m)] = recorded_closure(read(staged/'raw'/f'm{m}.json'))
            except (OSError, ValueError, TypeError):
                continue  # Existing routes can still use already accepted bundles.
        signals['signal_closure'] = closure
        if screening:
            signals['closure_screening_rounds']=screening
        if repair:
            signals['reused_signal_job_id'] = repair['job_id']
            if saved_repair and repair.get('attempt_id'):
                signals['reused_signal_attempt_id']=repair['attempt_id']
                signals['reused_signal_request_sha256']=repair['request_sha256']
        return signals

    @staticmethod
    def horizon_parent_bound(record, read_value=None):
        parent = record.get('request', {}).get('horizon_parent')
        if not parent:
            return True
        read_value = read_value or value
        packet = read_value(record['intake']['signal_packet'])
        prefix = read_value(parent['signal_packet'])
        return len(packet['means']) == len(prefix['means'])+1 and all(
            old['m'] == new['m'] and (
                old['normalization']['source'] == new['normalization']['source']
                or (new.get('horizon_origin') == old['source']
                    and new['normalization']['source'] == new['source']))
            for old, new in zip(prefix['means'], packet['means']))

    def horizon_q3_owner(self, configuration_id):
        executor = self.stage_executor.executor
        for run in dict.fromkeys((Path(executor.run_dir), *map(Path, getattr(executor, 'prior_run_dirs', ())))):
            database = ledger_path(run, write=False)
            if database.is_file():
                try:
                    with sqlite3.connect(database.resolve().as_uri()+'?mode=ro', uri=True, timeout=2) as db:
                        if db.execute("""SELECT 1 FROM jobs WHERE method='PR_DF' AND
                                  (state != 'CANCELLED' OR attempt_id IS NOT NULL) AND
                                  json_extract(request, '$.configuration_id')=? LIMIT 1""",
                                      (configuration_id,)).fetchone():
                            return True
                except sqlite3.Error as error:
                    raise Held(f'DF_HORIZON_Q3_OWNERSHIP_UNAVAILABLE:{run.name}:{error}') from error
            for launcher in (run/'jobs/PR_DF').glob('*/LAUNCH.json'):
                if read(launcher.with_name('REQUEST.json')).get('configuration_id') == configuration_id:
                    return True
        return False

    def recover_horizon_signal(self, record):
        """Rebind a saved ready packet to its own parent without invoking a provider."""
        if self.horizon_parent_bound(record):
            return record
        directory = (ROOT/record['directory']).resolve()
        if (not directory.is_relative_to(self.directory.resolve())
                or self.horizon_q3_owner(record['configuration_id'])):
            raise Held('DF_HORIZON_PREFIX_UNBOUND_EXISTING_Q3_OWNER')
        request = record['request']
        parent = request['horizon_parent']
        configuration, packet = intake_locators(record)
        d = directory/'horizon-prefix-rebind'
        carrier = d/'carrier'
        args = dict(horizon_parent=parent, tail_descriptor=record.get('deferred_tail_descriptor'),
                    terminal_reference=request['terminal_reference'])
        stage = self.service('df-rebind-horizon', dict(args, configuration_source=configuration,
                             packet=packet, directory=rel(carrier)), d)
        if stage['status'] != 'CARRIERS_READY':
            raise Held('DF_HORIZON_PREFIX_REBIND_INCOMPLETE')
        source = publish([d], 'Fix saved DF horizon carrier provenance')
        config = dict(commit=source, path=rel(carrier/'CONFIGURATION.json'))
        raw = {str(m):dict(commit=source, path=rel(carrier/'raw'/f'm{m}.json'))
               for m in range(request['M']+1)}
        self.service('df-bundle', dict(args, configuration_source=config, raw_sources=raw), d)
        bundle = publish([d], 'Bind saved DF horizon packet to its fixed parent')
        signals = dict(record['signal'], configuration_source=config,
                       packet_source=dict(commit=bundle, path=rel(d/'df-bundle.json')), new_signal_calls=0)
        intake = self.service('intake', dict(method='PR_DF', configuration=config,
                              packet=signals['packet_source'], view=str(self.path('DF_Q3_VIEW')), M=request['M']), d)
        revised = dict(record, signal=signals, intake=intake,
                       previous_horizon_intake=dict(signal=record['signal'], intake=record['intake']))
        if not self.horizon_parent_bound(revised):
            raise Held('DF_HORIZON_PREFIX_REBIND_DOES_NOT_MATCH_PARENT')
        revised.pop('installation_hold', None)
        with self.lock:
            if self.state['records'].get(record['key']) is not record:
                raise Held('DF_HORIZON_RECORD_OWNERSHIP_CHANGED')
            self.state['records'][record['key']] = revised
            self.save_record(revised)
        return revised

    def initial_quote(self,config,cref,d):
        registry=d/'PRICE_RULES.json'
        if not registry.exists():put(registry,read(self.registry))
        req=dict(configuration=cref,view=str(self.path('D2_VIEW')),registry_file=str(registry),policy='MODEL')
        quote=self.service('quote',req,d,tag='INITIAL_QUOTE',python=self.path('PRICE'))
        return self.quote_with_steps(config,quote)

    def price(self,config,cref,prepared,r,d,initial_quote=None):
        lock=getattr(self,'pauli_price_lock',None)
        if r['method']=='PR_PAULI' and self.parallel_pauli_preparation():
            # Distributed leaves use their own attempt workspaces. Pauli
            # calibration groups within one split can still overlap.
            lock=self.shared_preparation_lock(dict(stage='PAULI_PRICE',L_D=config['spec']['L_D']))
        with (lock if r['method']=='PR_PAULI'and lock is not None else nullcontext()):
            return self._price(config,cref,prepared,r,d,initial_quote)

    @staticmethod
    def pauli_price_preparation(path, prepared):
        # The calibration entry reads the fixed configuration, dictionary,
        # schedule and implementation. Its predecessor's signal acquisition
        # plan may differ after more saved means become available.
        if not path.is_file() or not isinstance(prepared, dict):
            return prepared
        frozen = read(path)
        metadata = {'configuration_file', 'signal_plan', 'signal_plan_command'}
        if {frozen.get('preparation_status'), prepared.get('preparation_status')} == {
                'GENERATED_CONFIGURATION', 'REUSED_LOCAL_METADATA_CONFIGURATION'}:
            metadata.add('preparation_status')
        scientific = lambda item: {k: v for k, v in item.items() if k not in metadata}
        return frozen if scientific(frozen) == scientific(prepared) else prepared

    def prior_pauli_price_owner(self,config,group,point,own):
        """The old Q8 campaign may own the same physical point under another ID."""
        if point[0]!=8:return None
        step=dec(group['actual_step']);family=('binding','split','formula','profile','law','finite_K')
        for root in (self.directory,*self.df_price_owner_roots()):
            for path in (root/'candidates').glob('*/PAULI_PRICE_REQUEST.json'):
                if path.parent==own or not any((path.parent/(stage+suffix)).exists() for stage in ('PAULI_COMPILE','PAULI_PRICES') for suffix in ('.DISTRIBUTED.json','.STARTED.json','.RETURN.json')):
                    continue
                old=read(path).get('configuration') or {};spec=old.get('spec',{})
                if not all(spec.get(k)==config['spec'].get(k) for k in family):continue
                rounds=[r for r in old.get('rounds',()) if dec(r['actual_delta_pf'])==step]
                if rounds and max(r['R_outer'] for r in rounds)==point[1]:return path
        return None

    def adaptive_pauli_prices(self,config,cref,prepared,d,registry,quote):
        """Each point uses the unchanged Pauli path acquisition and P1–P6 audit."""
        from . import rpe_h4_pauli_price_probe as adaptive
        source=self.settings['pauli_adaptive_provider_source']
        runtime=getattr(self,'stage_executor',None)
        if runtime is None or not all(runtime.handles(stage) for stage in ('PAULI_COMPILE','PAULI_AUDIT')):
            raise PreparationWait('NO_DISTRIBUTED_PAULI_ADAPTIVE_PROVIDER')
        # Keep the old signal/price view untouched. New adaptive requests use
        # a run-owned sparse producer at the selected common source.
        workspace=self.directory/'pauli-adaptive-provider'
        marker=self.directory/'PAULI_ADAPTIVE_PROVIDER.json'
        with self.shared_preparation_lock(dict(stage='PAULI_ADAPTIVE_PROVIDER',source=source)):
            if not marker.exists():
                from .pf_distributed_preparation import create_provider_workspace
                create_provider_workspace(ROOT,workspace,source)
                put(marker,dict(source=source,workspace=str(workspace)))
            elif read(marker)!=dict(source=source,workspace=str(workspace)):
                raise Held('PAULI_ADAPTIVE_PROVIDER_CHANGED_ON_RESUME')
        for name in ('src/trottertracks/pauli_calibration_request.py','scripts/prepare_pauli_calibration.py'):
            try:matched=(workspace/name).read_bytes()==subprocess.check_output(['git','show',source+':'+name],cwd=ROOT)
            except (OSError,subprocess.CalledProcessError):matched=False
            if not matched:raise Held('PAULI_ADAPTIVE_FIXED_PROVIDER_NOT_DEPLOYED:'+name)
        try:groups=adaptive.groups(config,quote)
        except (ValueError,KeyError,TypeError) as error:raise Held('PAULI_ADAPTIVE_PRICE_DOMAIN:'+str(error)) from error
        for group in groups:
            gid=group['group_id'];campaign=d/'pauli_price_groups'/gid[:24];owner_rel=Path('pauli-price-owners')/(gid+'.json')
            with self.shared_preparation_lock(dict(stage='PAULI_ADAPTIVE_PHYSICAL_GROUP',group_id=gid)):
                owner_file=self.directory/owner_rel
                candidates=[owner_file,*[root/owner_rel for root in self.df_price_owner_roots()]]
                prior=next((p for p in candidates if p.is_file()),None)
                if prior is not None:
                    original=Path(read(prior)['directory']).resolve()
                    if not original.is_relative_to(prior.parents[1].resolve()):raise Held('PAULI_ADAPTIVE_ORIGINAL_OWNER_PATH_DIFFERS')
                    if (original/'PRICE_EVIDENCE.json').is_file():
                        self.ingest_price_results([read(original/'PRICE_EVIDENCE.json')]);continue
                    if original!=campaign.resolve():raise PreparationWait('PAULI_ADAPTIVE_ORIGINAL_OWNER:'+str(original))
                else:put(owner_file,dict(directory=str(campaign.resolve()),group_id=gid))
                campaign.mkdir(parents=True,exist_ok=True);observations=[];history=[];imp=None
                for point in group['anchors']+group['holdouts']:
                    q,rr=point;leaf=campaign/f'probe-q{q}-r{rr}';leaf.mkdir(parents=True,exist_ok=True)
                    independent=point in group['holdouts'];frozen=None
                    if independent:
                        models=adaptive.fit(config,group,observations,imp)
                        model_path=leaf/'FROZEN_MODEL.json';doc=dict(group=group,observations=observations,models=models,holdout=point)
                        if model_path.exists() and read(model_path)!=doc:raise Held('PAULI_ADAPTIVE_FROZEN_MODEL_DIFFERS')
                        put(model_path,doc);source_path=leaf/'FROZEN_MODEL_SOURCE.json'
                        if source_path.exists():
                            frozen=read(source_path)
                            if value(frozen)!=doc:raise Held('PAULI_ADAPTIVE_FIXED_MODEL_SOURCE_DIFFERS')
                        else:
                            frozen=dict(commit=publish([model_path],'Freeze common Pauli price before independent probe'),path=rel(model_path));put(source_path,frozen)
                    relative='docs/research/d2_automatic_price_20261116/'+config['id'][:20]+'/adaptive/'+gid[:20]+'/'+leaf.name
                    inp=leaf/'PAULI_PRICE_REQUEST.json';out=leaf/'PAULI_PRICE_RESULT.json'
                    if not inp.exists():
                        old_owner=self.prior_pauli_price_owner(config,group,point,leaf)
                        if old_owner is not None:raise PreparationWait('ORIGINAL_PAULI_PRICE_OWNER:'+str(old_owner))
                        put(inp,dict(configuration_source=cref,configuration=config,prepared_item=prepared,price_quote=quote,
                            registry_file=str(registry),workspace=str(workspace),directory=relative,
                            private_root=str(ROOT.parent/'d2-auto-private'/config['id'][:20]/gid[:20]/leaf.name),
                            d2_view=str(self.path('D2_VIEW')),interpreter=self.path('PRICE'),scoped_registration=True,
                            execution_source=source,adaptive_probe=point,probe_covered_rounds=group['covered_rounds'],
                            adaptive_provider_source=source,**({'frozen_adaptive_model':frozen} if frozen else {})))
                    command=[self.path('PRICE'),'-B',str(ROOT/'scripts/run_pr_pauli_candidate_prices.py'),'--request',str(inp),'--output',str(out),'--execute']
                    if getattr(self,'stage_executor',None)is not None:
                        compiled=self.call(command+['--phase','compile','--no-push'],leaf,'PAULI_COMPILE',out,science=True)
                        if compiled.get('status') not in ('COMPILE_READY_FOR_AUDIT','SCOPED_STEP_MODEL_READY'):
                            raise Held('PAULI_ADAPTIVE_COMPILE:'+str(compiled.get('status')))
                        result=self.call(command+['--phase','audit','--no-push'],leaf,'PAULI_AUDIT',out,science=True)
                    else:result=self.call(command,leaf,'PAULI_PRICES',out,science=True)
                    if result.get('status')!='SCOPED_STEP_MODEL_READY' or len(result.get('evidence_packages',[]))!=1:
                        raise Held('PAULI_ADAPTIVE_AUDIT:'+str(result.get('status')))
                    [package]=result['evidence_packages']
                    # A temporary intake applies every original P1–P6 gate
                    # without installing a separate competing legacy model.
                    self._step_rules().ingest_pauli(package)
                    if imp is not None and imp!=package['implementation']:raise Held('PAULI_ADAPTIVE_IMPLEMENTATION_DIFFERS')
                    imp=package['implementation'];obs=adaptive.observe(point,package,value)
                    if set(seed for o in observations for ss in o['seeds'] for seed in ss)&set(seed for ss in obs['seeds']for seed in ss):
                        raise Held('PAULI_ADAPTIVE_COHORT_OVERLAP')
                    observations.append(obs)
                    if independent:
                        comparison=adaptive.compare(models,obs);history.append(dict(comparison,model_source=frozen))
                        if comparison['within']:
                            evidence=dict(kind='PR_PAULI_ADAPTIVE_STEP_MODEL',configuration_source=cref,implementation=imp,
                                group=group,observations=observations,history=history,model_source=frozen)
                            self.ingest_price_results([evidence]);put(campaign/'PRICE_EVIDENCE.json',evidence);break
                else:raise Held('PAULI_ADAPTIVE_PRICE_VALIDATION_LIMIT_REACHED')

    def _price(self,config,cref,prepared,r,d,initial_quote=None):
        registry=d/'PRICE_RULES.json'
        req=dict(configuration=cref,view=str(self.path('D2_VIEW')),registry_file=str(registry),policy='MODEL')
        quote=self.initial_quote(config,cref,d)if initial_quote is None else initial_quote
        registry_digest=self.price_registry_digest()
        quote=self.quote_with_steps(config,quote)
        quote=self.quote_horizon_prefix(config,r,quote)
        if r['method']=='PR_PAULI' and price_source_holds(quote):
            quote['price_registry_at_quote'] = registry_digest
            put(d/'FINAL_QUOTE.json',quote)
            return quote
        if r.get('horizon_parent') and not quote['complete']:
            # The terminal extension inherits the parent's model policy. A
            # missing model quote does not request a large direct circuit here.
            quote['price_registry_at_quote'] = registry_digest
            if r['method'] == 'PR_DF':
                m_max = config['spec']['M']
                decisions = [dict(m=row['m'], axis=row['axis'], physical_id=row['physical_id'],
                                  action='RECHECK_REGISTERED_PRICE_EVIDENCE', new_calculation=False,
                                  reason=('TERMINAL_MODEL_EVIDENCE_REQUIRED' if row['m'] == m_max
                                          else 'PREFIX_PRICE_EVIDENCE_REQUIRED'),
                                  quote_needs=row.get('needs'), recheck_on='PRICE_REGISTRY_CHANGED')
                             for row in quote['rows'] if row.get('unit_price_RZ') is None]
                put(d/'DF_PRICE_DECISIONS.json', decisions)
                quote['price_decisions'] = decisions
            put(d/'FINAL_QUOTE.json',quote)
            return quote
        if not quote['complete']:
            if r['method']=='PR_PAULI' and self.settings.get('adaptive_pauli_price_calibration'):
                self.adaptive_pauli_prices(config,cref,prepared,d,registry,quote)
            elif r['method']=='PR_PAULI':
                inp=d/'PAULI_PRICE_REQUEST.json';out=d/'PAULI_PRICE_RESULT.json'
                workspace=Path(self.settings.get('pauli_workspace',self.path('A_WORKSPACE')))
                relative='docs/research/d2_automatic_price_20261116/'+config['id'][:20]
                price_prepared=self.pauli_price_preparation(workspace/relative/'PREPARATION.json',prepared)
                put(inp,dict(configuration_source=cref,configuration=config,prepared_item=price_prepared,
                    price_quote=quote,registry_file=str(registry),workspace=str(workspace),
                    directory=relative,private_root=str(ROOT.parent/'d2-auto-private'/config['id'][:20]),
                    d2_view=str(self.path('D2_VIEW')),interpreter=self.path('PRICE'),
                    scoped_registration=True,execution_source=self.source))
                try:
                    cmd=[self.path('PRICE'),'-B',str(ROOT/'scripts/run_pr_pauli_candidate_prices.py'),'--request',str(inp),'--output',str(out),'--execute']
                    if getattr(self,'stage_executor',None)is not None:
                        compiled=self.call(cmd+['--phase','compile','--no-push'],d,'PAULI_COMPILE',out,science=True)
                        if compiled.get('status')not in('COMPILE_READY_FOR_AUDIT','STEP_COMPILES_READY_FOR_AUDIT','PRICES_READY','SCOPED_STEP_MODEL_READY','STEP_MODELS_READY'):
                            raise Held('PAULI_COMPILE:'+str(compiled))
                        result=self.call(cmd+['--phase','audit','--no-push'],d,'PAULI_AUDIT',out,science=True)
                    else:result=self.call(cmd,d,'PAULI_PRICES',out,science=True)
                except Held:
                    # Valid completed groups remain useful to independent
                    # candidates even if a later group reaches its own STOP.
                    if out.exists()and read(out).get('evidence_packages'):
                        self.ingest_price_results(read(out)['evidence_packages'])
                    raise
                if result.get('evidence_packages'):
                    self.ingest_price_results(result['evidence_packages'])
                if result['status']not in('PRICES_READY','PRICE_READY','COMPLETE_MODEL_26_AXES','STEP_MODELS_READY'):
                    raise Held(('PRICE_EVIDENCE_REQUIRED:'if result['status']in('WAITING_PRICE_EVIDENCE','CALIBRATION_PLANNED_NOT_EXECUTED')else'PAULI_PRICE:')+str(result))
            else:self.df_price(cref,quote,d,registry,r.get('tail_descriptor'))
            registry_digest=self.price_registry_digest()
            quote=self.quote_with_steps(config,quote)
            if not quote['complete']:
                quote=self.service('quote',req,d,tag='REQUOTE',python=self.path('PRICE'))
                quote=self.quote_with_steps(config,quote)
        decisions=d/'DF_PRICE_DECISIONS.json'
        if r['method']=='PR_DF' and decisions.is_file():
            priced = {(row['m'], row['axis']) for row in quote['rows'] if row.get('unit_price_RZ') is not None}
            actions = {(row['m'],row['axis']):row for row in read(decisions)}
            for index in priced & actions.keys():
                if actions[index]['action'] not in ('REUSE_PRICE', 'AUDIT_ORIGINAL_COMPILE'):
                    actions[index]=dict(actions[index],action='PRICE_ADMITTED')
            quote=dict(quote,price_decisions=list(actions.values()))
        if not quote['complete']:
            quote['price_registry_at_quote'] = registry_digest
        put(d/'FINAL_QUOTE.json',quote)
        return quote

    def df_price_plan(self,config,quote,d,*,shortlist=False):
        request = dict(configuration=config, price_quote=quote, resolve_axes=True)
        exploratory = self.settings.get('exploratory_cost') is True
        if exploratory:
            request['exploratory_cost'] = True
            if shortlist:
                request['shortlist_price_resolution'] = True
        if self.settings.get('adaptive_price_calibration') is True and (not exploratory or shortlist):
            from .rpe_h4_price_probe import groups
            plan=groups(config,quote,matched=self.settings.get('matched_pr_price') is True)
        else:
            plan = self.service('df-price-design', request, d,
                                tag='DF_PRICE_PLAN_'+key(request if exploratory else quote['rows']))
        prior = d/'DF_PRICE_GROUPS.json'
        if not prior.is_file():
            return plan
        owned = []
        for group in read(prior).get('groups', []):
            owner = d/'df_price_groups'/group['group_id'][:20]
            leaf = self.df_execution_leaf(owner)
            if ((leaf/'df_prices/INPUTS.json').is_file() and not (owner/'PRICE_EVIDENCE.json').is_file()
                    and (any(leaf.glob('DF_CALIBRATION.*.json')) or any(leaf.glob('DF_HOLDOUT.*.json')))):
                owned.append(group)
        if not owned:
            return plan
        # Complete the original INPUTS and its queue request first.
        return dict(plan,groups=[*owned, *[g for g in plan['groups']
                    if not any(set(g['covered_rounds']) & set(o['covered_rounds']) for o in owned)]])

    def df_price_owner_roots(self):
        executor=getattr(getattr(self,'stage_executor',None),'executor',None)
        return [Path(run)/'completion' for run in getattr(executor,'prior_run_dirs', ())
                if Path(run).resolve()!=self.directory.parent]

    @staticmethod
    def df_execution_leaf(owner):
        marker = owner/'EXECUTION_LEAF.json'
        if not marker.is_file():
            return owner
        name = read(marker)['name']
        probe = r'probe-q[1-9][0-9]*-r[1-9][0-9]*(?:-extra-calibration|-fresh-validation|-extra-validation)?'
        if Path(name).name != name or not (name.startswith('evidence-') or re.fullmatch(probe, name)):
            raise ValueError('Malformed DF price owner leaf')
        return owner/name

    def df_attempt_observation(self, marker):
        """Read the matched run's ledger without claiming or retrying its work."""
        if not marker.name.endswith('.DISTRIBUTED.json'):
            return {}
        from .rpe_preparation_bridge import DistributedPreparationBridge
        from .rpe_preparation_queue import normalize_preparation_request
        from .rpe_q3_coordinator import digest
        for root in (self.directory, *self.df_price_owner_roots()):
            if not marker.resolve().is_relative_to(root.resolve()):
                continue
            try:
                database = ledger_path(root.parent, write=False)
                submitted = read(marker)
                job_id = submitted['job_id']
                stage = marker.name.removesuffix('.DISTRIBUTED.json')
                dependencies = DistributedPreparationBridge._dependencies(marker.parent, stage)
                request = normalize_preparation_request(submitted['request'], dependencies=dependencies)
                if request['request_id'] != job_id:
                    return {}
                with sqlite3.connect(database.resolve().as_uri()+'?mode=ro', uri=True, timeout=1) as db:
                    row = db.execute('''SELECT state,attempt_id,host_id,completion_sha256 FROM jobs
                                        WHERE job_id=? AND request_sha256=?''',
                                     (job_id,digest(request))).fetchone()
                return (dict(zip(('state','attempt_id','host_id','completion_sha256'), row), job_id=job_id)
                        if row else {})
            except (OSError, KeyError, TypeError, ValueError, sqlite3.Error):
                return {}
        return {}

    def df_price_waiting_for_owner(self):
        """Only live ledger owners keep the unattended recovery loop active."""
        with self.lock:
            markers = {a['original_marker'] for r in self.state['records'].values()
                       if (r['status'] in DF_PRICE_RECHECK_STATES or
                           (r['status'] == 'READY_FOR_SEARCH' and r.get('prices') is None
                            and r.get('shortlist_price_attempt'))) for a in r.get('price_actions', ())
                       if a.get('original_marker') and a.get('action') == 'RECONCILE_ORIGINAL_ATTEMPT'}
        return any(self.df_attempt_observation(Path(path)).get('state') in
                   ('QUEUED','ASSIGNED','STARTING','RUNNING','COMPLETED_PENDING_TRANSFER')
                   for path in markers)

    def df_price_evidence_snapshot(self, record):
        """Wake only when a registered receipt or observed owner's evidence changes."""
        files = set()
        groups = {a['group_id'] for a in record.get('price_actions', ()) if a.get('group_id')}
        originals = {Path(a['original_marker']).parent for a in record.get('price_actions', ())
                     if a.get('original_marker')}
        owners = set(originals)
        for leaf in originals:
            if leaf.name.startswith('probe-'):
                files.update((leaf.parent/'PROBE_SOURCES.json', leaf/'df_prices/MEANS.json'))
        for root in [self.directory, *self.df_price_owner_roots()]:
            for gid in groups:
                marker = root/'df-price-owners'/(gid+'.json')
                files.add(marker)
                try:
                    owner = Path(read(marker)['directory']).resolve()
                    if not owner.is_relative_to(root.resolve()):
                        continue
                except (OSError, KeyError, TypeError, ValueError):
                    continue
                owners.add(owner)
        for owner in owners:
            try:
                leaf = self.df_execution_leaf(owner)
            except (OSError, KeyError, TypeError, ValueError):
                continue
            files.update((owner/'PRICE_EVIDENCE.json', owner/'EXECUTION_LEAF.json',
                          leaf/'df_prices/INPUTS.json'))
            for stage, name in (('DF_CALIBRATION', 'calibration'), ('DF_HOLDOUT', 'holdout')):
                files.update(leaf/(stage+suffix) for suffix in ('.DISTRIBUTED.json', '.STARTED.json', '.RETURN.json'))
                files.add(leaf/'df_prices'/name/'acquisition/RESULT.json')
            files.update(leaf/'df_prices'/name for name in ('FROZEN_MODELS.json','HOLDOUT_COMPARISON.json'))
        observed = []
        for path in sorted(files):
            try:
                stat = path.stat()
                observed.append((str(path), stat.st_mtime_ns, stat.st_size))
            except OSError:
                observed.append((str(path), None, None))
        configured = self.settings.get('saved_df_price_axis_quotes', ())
        try:
            objects = self.df_saved_axis_objects(configured)
        except (OSError, KeyError, TypeError, ValueError, subprocess.CalledProcessError):
            objects = None
        attempts = {str(path): self.df_attempt_observation(path) for path in files
                    if path.name.endswith('.DISTRIBUTED.json') and path.is_file()}
        return key(dict(files=observed, configured=configured, objects=objects, attempts=attempts,
                        source=self.stage_source('DF_PRICE_PREPARE')))

    @staticmethod
    def df_saved_axis_objects(locators):
        from .pf_saved_prices import receipt_objects
        return receipt_objects(ROOT, [loc['commit']+':'+loc['path'] for loc in locators])

    def df_original_axis_quotes(self, owner):
        """Expose finished immutable raw wrappers to the existing DF receipt validator."""
        leaf = self.df_execution_leaf(owner)
        base = leaf/'df_prices'
        rows = []
        for stage, name, role in (('DF_CALIBRATION', 'calibration', 'CALIBRATION'),
                                  ('DF_HOLDOUT', 'holdout', 'HOLDOUT')):
            try:
                recovery = getattr(getattr(self, 'stage_executor', None), 'import_received_stage', None)
                marker = leaf/(stage+'.DISTRIBUTED.json')
                if (recovery is not None and marker.is_file()
                        and leaf.resolve().is_relative_to(self.directory.resolve())
                        and not (leaf/(stage+'.RETURN.json')).is_file()):
                    recovery(self, marker, stage)
                ended = read(leaf/(stage+'.RETURN.json'))
                path = base/name/'acquisition/RESULT.json'
                result = read(path)
                if (ended['returncode'] != 0 or ended.get('signal') is not None
                        or result['status'] != 'ACQUIRED' or result['source'] != ended['source']):
                    continue
                working_inputs = read(base/'INPUTS.json')
                fixed_output = Path(working_inputs['output_directory'])
                if fixed_output.is_absolute() or '..' in fixed_output.parts:
                    continue
                relative = (fixed_output/name/'acquisition/RESULT.json').as_posix()
                audit = base/('FROZEN_MODELS.json' if role == 'CALIBRATION' else 'HOLDOUT_COMPARISON.json')
                snapshot = read(audit).get('raw_commit') if audit.is_file() else None
                if not snapshot:
                    for head in ended.get('git_heads', ()):
                        try:
                            if value(dict(commit=head, path=relative)) == result:
                                snapshot = head
                                break
                        except (OSError, ValueError, subprocess.CalledProcessError):
                            continue
                if not snapshot:
                    snapshot = git('log', '-1', '--format=%H', '--', relative, cwd=ROOT)
                if not snapshot or value(dict(commit=snapshot, path=relative)) != result:
                    continue
                inputs = value(dict(commit=result['inputs_commit'], path=(fixed_output/'INPUTS.json').as_posix()))
                if inputs != working_inputs or inputs['source'] != result['source']:
                    continue
                observed = {(row['m'], row['index']): row for row in result['rows']}
                recovered = []
                for cell in inputs['cells']:
                    if cell['role'] != role:
                        continue
                    physical = cell['request']['physical_context']['physical_candidate']
                    for axis in ('X', 'Y'):
                        witnesses = []
                        for index in cell['indices']:
                            row = observed.get((cell['m'], index), {})
                            witness = deepcopy(row.get('axes', {}).get(axis, {}))
                            if (row.get('status') != 'VALID' or witness.get('status') != 'REUSE' or
                                    not all(isinstance(witness.get(field), dict) and
                                            witness[field].get('commit') and witness[field].get('path')
                                            for field in ('receipt', 'path_receipt'))):
                                continue
                            for field in ('receipt', 'path_receipt'):
                                if witness[field]['commit'] == 'WORKING':
                                    witness[field]['commit'] = snapshot
                            witnesses.append(witness)
                        if not witnesses:
                            continue
                        recovered.append(dict(m=cell['m'], axis=axis, q=physical['q'], R=physical['R_outer'],
                            physical_id=physical['id'], direct_alternatives=[dict(role=role, cohort=cell['cohort'],
                                source=dict(commit=snapshot, path=relative), path_witnesses=witnesses)]))
                rows.extend(recovered)
            except (OSError, KeyError, TypeError, ValueError, subprocess.CalledProcessError):
                continue
        return dict(schema='PR_DF_PARTIAL_AXIS_QUOTES_V1', rows=rows) if rows else None

    def df_completed_price_probe(self, directory, stage, source):
        """Check the successful return and, for distributed work, its accepted owner."""
        try:
            receipt = read(directory/(stage+'.RETURN.json'))
            if (not source or not isinstance(receipt,dict) or receipt.get('returncode')!=0
                    or receipt.get('signal') is not None or receipt.get('source')!=source):
                return False
            distributed = directory/(stage+'.DISTRIBUTED.json')
            if distributed.is_file():
                owner = self.df_attempt_observation(distributed)
                return bool(owner.get('state')=='ACCEPTED' and owner.get('completion_sha256')
                            and owner.get('job_id') and receipt.get('job_id')==owner['job_id'])
            return receipt.get('transport')!='distributed' and 'job_id' not in receipt
        except (OSError, ValueError, TypeError):
            return False

    def df_existing_price_attempt(self, own_input, cell, missing_axes, *, verified_initial_input=None,
                                  independent_probe=False):
        """Read scientific ownership of a matching circuit in known run trees."""
        patterns = ('*/df_prices/INPUTS.json',
                    '*/df_price_groups/*/df_prices/INPUTS.json',
                    '*/df_price_groups/*/evidence-*/df_prices/INPUTS.json',
                    '*/df_price_groups/*/probe-*/df_prices/INPUTS.json',
                    '*/price-refresh/*/df_price_groups/*/df_prices/INPUTS.json',
                    '*/price-refresh/*/df_price_groups/*/evidence-*/df_prices/INPUTS.json',
                    '*/price-refresh/*/df_price_groups/*/probe-*/df_prices/INPUTS.json')
        for root in (self.directory, *self.df_price_owner_roots()):
            for path in (p for pattern in patterns for p in (root/'candidates').glob(pattern)):
                directory=path.parent.parent
                if path==own_input or not any(
                        (directory/(stage+suffix)).exists()
                        for stage in ('DF_CALIBRATION','DF_HOLDOUT')
                        for suffix in ('.DISTRIBUTED.json','.STARTED.json','.RETURN.json')):
                    continue
                inputs = read(path)
                for previous in inputs['cells']:
                    old=previous['request']['physical_context']
                    now=cell['request']['physical_context']
                    fields=('physical_candidate','structure','binding','split','price_profile',
                            'implementation','expected_scalar')
                    if not all(now.get(k)==old.get(k) for k in fields):
                        continue
                    stage='DF_CALIBRATION' if previous['role']=='CALIBRATION' else 'DF_HOLDOUT'
                    initial = path==verified_initial_input and previous['role']==cell['role']
                    other_role = (independent_probe and inputs.get('same_step_probe_plan')
                                  and {previous['role'],cell['role']}=={'CALIBRATION','HOLDOUT'})
                    if ((initial or other_role) and previous.get('cohort') != cell.get('cohort')
                            and previous.get('seeds') and cell.get('seeds')):
                        initial_seeds = {seed for row in previous['seeds'] for seed in row}
                        if initial_seeds.isdisjoint(seed for row in cell['seeds'] for seed in row):
                            if initial:
                                returned = directory/(stage+'.RETURN.json')
                                if returned.is_file() and read(returned).get('returncode') == 0:
                                    continue
                            elif self.df_completed_price_probe(directory,stage,inputs.get('source')):
                                continue
                    for suffix in ('.DISTRIBUTED.json','.STARTED.json','.RETURN.json'):
                        marker=directory/(stage+suffix)
                        if marker.exists() and missing_axes.intersection(previous['request']['axes']):
                            state = self.df_attempt_observation(marker)
                            if state.get('state') == 'CANCELLED' and state.get('attempt_id') is None:
                                continue
                            return marker
        return None

    @staticmethod
    def df_shared_calibration_sources(marker):
        """Find the frozen calibration inputs and means of the original owner."""
        leaf = marker.parent
        if not leaf.name.startswith('probe-'):
            return None
        try:
            returned = read(leaf/'DF_CALIBRATION.RETURN.json')
            if returned['returncode'] != 0 or returned.get('signal') is not None:
                return None
            inputs = read(leaf/'df_prices/INPUTS.json')
            if returned['source'] != inputs['source']:
                return None
            commits = read(leaf.parent/'PROBE_SOURCES.json')
            output = Path(inputs['output_directory'])
            if output.is_absolute() or '..' in output.parts:
                return None
            inputs_source = dict(commit=commits[leaf.name+':inputs'], path=(output/'INPUTS.json').as_posix())
            means_source = dict(commit=commits[leaf.name+':means'], path=(output/'MEANS.json').as_posix())
            if value(inputs_source) == inputs:
                return dict(inputs_source=inputs_source, means_source=means_source)
        except (OSError, ValueError, TypeError, KeyError, subprocess.CalledProcessError):
            pass
        return None

    def df_price(self,cref,quote,d,registry,descriptor=None,*,shortlist=False):
        config=value(cref)
        planned=self.df_price_plan(config,quote,d,**({'shortlist': True} if shortlist else {}))
        put(d/'DF_PRICE_GROUPS.json', planned)
        groups=[g for g in planned.get('groups',[]) if g['status']=='CALIBRATION_DESIGN_READY']
        packages=[];decisions=[];waiting=None
        for group in groups:
            gid=group['group_id'];directory=d/'df_price_groups'/gid[:20]
            design=group.get('design',{})
            rounds=list(design.get('calibration_rounds',group['covered_rounds']))
            if design.get('holdout_round') is not None:
                rounds.append(design['holdout_round'])
            family={k:config['spec'][k] for k in ('binding','split','profile')}
            cells={key(dict(family=family,physical=config['rounds'][m]['physical_candidate'])) for m in rounds}
            with ExitStack() as owners:
                owners.enter_context(self.shared_preparation_lock(dict(stage='DF_PRICE_GROUP',group_id=gid)))
                for cell in sorted(cells):
                    owners.enter_context(self.shared_preparation_lock(dict(stage='DF_PRICE_PHYSICAL',cell=cell)))
                # A different candidate may have completed this exact group
                # while we waited. Requote from its verified registry first.
                refreshed=self.quote_with_steps(config,quote)
                missing={(r['m'],r['axis'])for r in refreshed['rows']if r.get('unit_price_RZ')is None}
                if not any((r['m'],r['axis'])in missing for r in group['axis_keys']):
                    decisions.extend(dict(axis, action='REUSE_PRICE', new_calculation=False)
                                     for axis in group['axis_keys'])
                    continue
                name=Path('df-price-owners')/(gid+'.json')
                owner_file=self.directory/name
                prior=next((root/name for root in self.df_price_owner_roots() if (root/name).is_file()),None)
                recovered_axes = None
                if not owner_file.exists() and prior is not None:
                    original=Path(read(prior)['directory']).resolve()
                    if not original.is_relative_to(prior.parents[1].resolve()):
                        decisions.extend(dict(axis, action='NO_SAFE_PRICE_ACTION', group_id=gid,
                            reason='ORIGINAL_DF_OWNER_PATH_DIFFERS', new_calculation=False)
                            for axis in group['axis_keys'])
                        continue
                    if (original/'PRICE_EVIDENCE.json').is_file():
                        package=read(original/'PRICE_EVIDENCE.json')
                        self.ingest_price_results([package]);packages.append(package)
                        decisions.extend(dict(axis, action='REUSE_PRICE', group_id=gid, new_calculation=False)
                                         for axis in group['axis_keys'])
                        continue
                    if group.get('adaptive_price_probe') and (original/'EXECUTION_LEAF.json').is_file():
                        markers=sorted(original.glob('probe-*/DF_*.DISTRIBUTED.json'))
                        unresolved=[p for p in markers if self.df_attempt_observation(p).get('state') not in ('ACCEPTED','CANCELLED')]
                        evidence=dict(original_marker=str(unresolved[0]),recheck_on='ORIGINAL_ATTEMPT_RECEIPT') if unresolved else {}
                        decisions.extend(dict(axis,action='RECONCILE_ORIGINAL_ATTEMPT',group_id=gid,new_calculation=False,
                            reason='PRIOR_RUN_ADAPTIVE_PROBE_CAMPAIGN_NOT_ADOPTED:'+str(original),**evidence)for axis in group['axis_keys'])
                        continue
                    recovered_axes = self.df_original_axis_quotes(original)
                    original_leaf = self.df_execution_leaf(original)
                    marker = next((original_leaf/('DF_CALIBRATION'+suffix) for suffix in
                                   ('.DISTRIBUTED.json', '.STARTED.json', '.RETURN.json')
                                   if (original_leaf/('DF_CALIBRATION'+suffix)).is_file()), None)
                    observation = self.df_attempt_observation(marker) if marker else {}
                    cancelled = observation.get('state') == 'CANCELLED' and observation.get('attempt_id') is None
                    if not recovered_axes and not cancelled and (marker or (original/'EXECUTION_LEAF.json').exists()):
                        evidence = dict(original_marker=str(marker), original_attempt=observation,
                                        recheck_on='ORIGINAL_ATTEMPT_RECEIPT') if marker else {}
                        decisions.extend(dict(axis,action='RECONCILE_ORIGINAL_ATTEMPT',group_id=gid,
                            new_calculation=False,
                            reason='PRIOR_RUN_DF_PRICE_OWNER_UNRESOLVED:'+str(original), **evidence)
                            for axis in group['axis_keys'])
                        continue
                owner=Path(read(owner_file)['directory']).resolve() if owner_file.is_file() else directory.resolve()
                if not owner.is_relative_to(self.directory.resolve()):
                    decisions.extend(dict(axis, action='NO_SAFE_PRICE_ACTION', group_id=gid,
                        reason='ORIGINAL_DF_OWNER_PATH_DIFFERS', new_calculation=False) for axis in group['axis_keys'])
                    continue
                saved=owner/'PRICE_EVIDENCE.json'
                reused = saved.is_file()
                if reused:
                    package=read(saved)
                elif owner != directory.resolve():
                    if (owner/'NO_SAFE_ACTION.json').exists():
                        original = read(owner/'NO_SAFE_ACTION.json')
                        action = ('RECONCILE_ORIGINAL_ATTEMPT' if original.get('original_marker')
                                  else 'NO_SAFE_PRICE_ACTION')
                        decisions.extend(dict(axis,action=action,group_id=gid,new_calculation=False,
                            **original) for axis in group['axis_keys'])
                    else:
                        waiting=PreparationWait('DF_PRICE_ORIGINAL_OWNER:'+str(owner))
                        decisions.extend(dict(axis,action='RECONCILE_ORIGINAL_ATTEMPT',group_id=gid,
                                              new_calculation=False,reason=str(waiting))
                                         for axis in group['axis_keys'])
                    continue
                else:
                    put(owner_file,dict(group_id=gid,directory=str(directory)))
                    try:
                        if group.get('direct_resolution') and not (directory/'EXECUTION_LEAF.json').exists():
                            protected=[r['axis'] for r in refreshed['rows']
                                       if r['m'] in group['covered_rounds'] and r['unit_price_RZ'] is not None]
                            group=dict(group,required_saved_companions=protected)
                        options = {'recovered_axes': recovered_axes} if recovered_axes else {}
                        if shortlist:options['nonblocking']=True
                        package=self.df_price_group(cref,refreshed,directory,registry,group,descriptor,**options)
                    except Held as error:
                        if isinstance(error, PreparationWait):
                            waiting=error
                            decisions.extend(dict(axis,action='RECONCILE_ORIGINAL_ATTEMPT',group_id=gid,
                                                  new_calculation=False,reason=str(error))
                                             for axis in group['axis_keys'])
                            continue
                        disposition = dict(reason=str(error))
                        if isinstance(error, DFOriginalPriceAttempt):
                            disposition.update(original_marker=str(error.marker), recheck_on='ORIGINAL_ATTEMPT_RECEIPT',
                                               original_attempt=self.df_attempt_observation(error.marker))
                        # A consumed attempt cannot be retried, but it does
                        # not own any independent price group in this candidate.
                        scoped_terminal = (shortlist and any(str(error).startswith(
                            'STAGE_FAILED:'+stage+':DISTRIBUTED_') for stage in ('DF_CALIBRATION','DF_HOLDOUT'))
                            and ':NO_AUTOMATIC_RETRY:' in str(error))
                        if scoped_terminal:
                            stage = str(error).split(':', 2)[1]
                            leaf = self.df_execution_leaf(directory)
                            marker = leaf/(stage+'.DISTRIBUTED.json')
                            if marker.is_file():
                                disposition.update(original_marker=str(marker), recheck_on='ORIGINAL_ATTEMPT_RECEIPT',
                                                   original_attempt=self.df_attempt_observation(marker))
                        put(directory/'NO_SAFE_ACTION.json',disposition)
                        if not str(error).startswith(DF_PRICE_UNAVAILABLE) and not scoped_terminal:
                            raise
                        decisions.extend(dict(axis,action='RECONCILE_ORIGINAL_ATTEMPT' if disposition.get('original_marker')
                                              else 'NO_SAFE_PRICE_ACTION',group_id=gid,new_calculation=False, **disposition)
                                         for axis in group['axis_keys'])
                        continue
                    put(saved,package)
                self.ingest_price_results([package]);packages.append(package)
                new_axes = {(r['m'], r['axis']) for r in package.get('calibration_compile_axes', ())} if not reused else set()
                action = 'REUSE_PRICE' if reused else 'AUDIT_ORIGINAL_COMPILE' if recovered_axes and not new_axes else 'PRICE_ADMITTED'
                decisions.extend(dict(axis, action=action, group_id=gid,
                    new_calculation=(axis['m'], axis['axis']) in new_axes)
                    for axis in group['axis_keys'])
        resolved = {(r['m'], r['axis']): dict(r, new_calculation=False)
                    for r in planned.get('round_actions', [])}
        for row in decisions:
            index = row['m'], row['axis']
            resolved[index] = dict(resolved.get(index, {}), **row)
        put(d/'DF_PRICE_DECISIONS.json', list(resolved.values()))
        if waiting is not None:
            raise waiting
        return packages

    def df_price_group(self,cref,quote,d,registry,group,descriptor=None,*,recovered_axes=None,nonblocking=False):
        """One existing DF calibration/holdout campaign per exact actual step."""
        if group.get('adaptive_price_probe') is True:
            try:return self.adaptive_df_price_group(cref,quote,d,registry,group,descriptor,nonblocking=nonblocking)
            except (PreparationWait,DFOriginalPriceAttempt):raise
            except Held as error:
                if str(error).startswith(('STAGE_FAILED:DF_PROBE_PLAN:','STAGE_FAILED:DF_PRICE_PREPARE:')):
                    raise Held(DF_PRICE_UNAVAILABLE+' ADAPTIVE_PROBE_METADATA:'+str(error)) from error
                raise
            except (ValueError,KeyError,TypeError) as error:
                raise Held(DF_PRICE_UNAVAILABLE+' ADAPTIVE_PROBE_MODEL:'+str(error)) from error
        owner=d
        direct=group.get('direct_resolution')
        cohort='D2_AUTO_DF_'+d.name
        leaf=d/'EXECUTION_LEAF.json'
        if direct:
            if leaf.is_file():
                d=d/read(leaf)['name']
            else:
                evidence = dict(rows=quote['rows'], companions=group['required_saved_companions'],
                                saved=self.settings.get('saved_df_price_axis_quotes', []))
                if recovered_axes:
                    evidence['recovered_axes'] = key(recovered_axes)
                d=d/('evidence-'+key(evidence))
        d.mkdir(parents=True,exist_ok=True);base=d/'df_prices';inp=base/'INPUTS.json'
        selected_runner = self.settings.get('df_price_fixed_runner')
        runner = Path(selected_runner or ROOT/'scripts/run_pr_df_candidate_prices.py').resolve()
        if selected_runner and runner.read_bytes() != subprocess.check_output(
                ['git', 'show', self.stage_source('DF_PRICE_PREPARE')+':scripts/run_pr_df_candidate_prices.py'],cwd=ROOT):
            raise Held('DF_PRICE_FIXED_RUNNER_SOURCE_CHANGED')
        args=[self.path('PRICE'),'-B','-c',_DF_PRICE_BOOTSTRAP,str(runner),str(self.path('DF_VIEW'))]
        if core := self.settings.get('df_price_openblas_coretype'):
            args.extend(['--openblas-coretype',core])
        descriptor_file=d/'DF_DESCRIPTOR_LOCATOR.json'
        if descriptor and not descriptor_file.exists():put(descriptor_file,descriptor)
        quote_file=d/'AVAILABLE_PRICE_QUOTE.json'
        if not quote_file.exists():
            prepared_quote=deepcopy(quote)
            if direct:
                for row in prepared_quote['rows']:
                    for alt in row.get('direct_alternatives', ()):
                        paths=alt.get('paths')
                        cohorts={p.get('cohort') for p in paths or ()}
                        if len(cohorts)==1 and None not in cohorts and not alt.get('role'):
                            alt.update(cohort=next(iter(cohorts)),role='CALIBRATION',path_witnesses=paths,
                                       source=(row.get('source') or {}).get('price_source'))
            put(quote_file,prepared_quote)
        parallel=['--parallel-axes'] if self.settings.get('parallel_df_price_axes') is True else []
        price_source=self.stage_source('DF_PRICE_PREPARE')
        saved_axes=[]
        locators = list(self.settings.get('saved_df_price_axis_quotes', ()))
        if recovered_axes and not inp.exists():
            found = d/'RECOVERED_AXIS_QUOTES.json'
            put(found,recovered_axes)
            commit = publish([found], 'Bind original DF path and wrapper receipt locators')
            locators.append(dict(commit=commit,path=rel(found)))
        saved_file=d/'SAVED_AXIS_QUOTES.json'
        if locators and not saved_file.exists() and not inp.exists():
            put(saved_file,locators)
        if saved_file.is_file():
            if not inp.exists():
                try:
                    unavailable = [ref for ref, status in self.df_saved_axis_objects(read(saved_file)).items()
                                   if status.rstrip().endswith((' missing', ' ambiguous'))]
                except (OSError, KeyError, TypeError, ValueError, subprocess.CalledProcessError) as error:
                    raise Held(DF_PRICE_UNAVAILABLE+' SAVED_AXIS_RECEIPT_INDEX_UNREADABLE: '+str(error)) from error
                if unavailable:
                    raise Held(DF_PRICE_UNAVAILABLE+' SAVED_AXIS_RECEIPT_OBJECT_UNAVAILABLE: '+str(unavailable))
            saved_axes=['--saved-axis-quotes',str(saved_file)]
        prepare_args=args
        prepare_stage='DF_PRICE_PREPARE'
        if self.settings.get('df_max_width_price_helper') and (maximum:=self.max_width_source(cref)):
            prepare_args=list(args);prepare_args[3]=max_width_price_bootstrap(self.settings['df_max_width_code_root'],maximum)
            prepare_stage='DF_MAX_WIDTH_PRICE_PREPARE'
        if prepare_stage=='DF_PRICE_PREPARE' or not inp.exists():
            self.call(prepare_args+['prepare']+parallel+saved_axes+(['--tail-descriptor',str(descriptor_file)]if descriptor else[])+['--configuration',cref['commit']+':'+cref['path'],'--output',rel(base),'--cohort',cohort,'--source',price_source,'--price-quote',str(quote_file),'--covered-rounds',json.dumps(group['covered_rounds'])],d,prepare_stage)
        if not inp.exists():
            raise Held(DF_PRICE_UNAVAILABLE+' PRICE_RULE_OR_RECEIPT_REUSE_REQUIRED:'+str(read(base/'NEEDS.json')))
        frozen_inputs=read(inp)
        exploratory = self.settings.get('exploratory_cost') is True
        use_holdout = not exploratory
        compile_axes = {'CALIBRATION': [], 'HOLDOUT': []}
        for cell in frozen_inputs['cells']:
            role = cell.get('role', 'CALIBRATION')
            if role == 'HOLDOUT' and not use_holdout:
                continue
            evidence = cell.get('axis_evidence')
            if evidence is not None and any(item['status'] not in ('MISSING','REUSE')
                                            for path in evidence.values() for item in path.values()):
                raise Held(DF_PRICE_UNAVAILABLE+' EXISTING_AXIS_RECEIPT_REQUIRES_RECONCILIATION')
            axes = ({axis for path in evidence.values() for axis, item in path.items()
                     if item['status'] == 'MISSING'} if evidence is not None else {'X', 'Y'})
            compile_axes[role].extend(dict(m=cell['m'], axis=axis) for axis in sorted(axes))
            if recovered_axes and axes:
                stage = 'DF_CALIBRATION' if role == 'CALIBRATION' else 'DF_HOLDOUT'
                if not any((d/(stage+suffix)).exists() for suffix in
                           ('.DISTRIBUTED.json', '.STARTED.json', '.RETURN.json')):
                    original = self.df_existing_price_attempt(inp, cell, axes)
                    if original is not None:
                        raise DFOriginalPriceAttempt(original)
        compile_needed=bool(compile_axes['CALIBRATION'])
        if direct:
            [cell]=frozen_inputs['cells']
            paths=list(cell['axis_evidence'].values())
            for axis in group['required_saved_companions']:
                if any(path[axis]['status']!='REUSE' for path in paths):
                    raise Held(DF_PRICE_UNAVAILABLE+' DIRECT_PAIR_REQUIRES_SAVED_COMPANION:'+axis)
                existing=next(r for r in read(quote_file)['rows'] if (r['m'],r['axis'])==(cell['m'],axis))
                if sum(dec(path[axis]['C']) for path in paths)/len(paths)!=dec(existing['unit_price_RZ']):
                    raise Held(DF_PRICE_UNAVAILABLE+' SAVED_COMPANION_PRICE_DIFFERS:'+axis)
            if not leaf.exists():
                missing={a for path in paths for a,v in path.items() if v['status']=='MISSING'}
                original=self.df_existing_price_attempt(inp,cell,missing) if missing else None
                if original is not None:
                    # Another plan can have reserved the same physical axis
                    # under a different group ID. Recover exact old wrappers
                    # before choosing a new cohort or reserving any science.
                    if recovered_axes is None:
                        recovered = self.df_original_axis_quotes(original.parent)
                        if recovered is not None:
                            return self.df_price_group(cref, quote, owner, registry, group, descriptor,
                                                       recovered_axes=recovered)
                    raise DFOriginalPriceAttempt(original)
            if compile_needed and not getattr(getattr(self,'stage_executor',None),'handles',lambda _:False)('DF_CALIBRATION'):
                raise Held(DF_PRICE_UNAVAILABLE+' DISTRIBUTED_DF_CALIBRATION_UNAVAILABLE')
            if not leaf.exists():
                put(leaf,dict(name=d.name))
        inputs=publish([d],'Fix candidate DF calibration and independent holdout inputs')
        common=['--input',str(inp),'--inputs-commit',inputs,'--source',price_source]
        calibration_dispatch = compile_needed or (d/'DF_CALIBRATION.DISTRIBUTED.json').is_file()
        distributed=getattr(getattr(self,'stage_executor',None),'handles',lambda _:False)
        def price_call(command,stage,science):
            options={'poll':True} if nonblocking and science and distributed(stage) else {}
            return self.call(command,d,stage,science=science,**options)
        price_call(args+['acquire',*common,'--stage','calibration'],'DF_CALIBRATION',calibration_dispatch)
        raw=publish([d],'Save DF calibration wrapper receipts')
        price_call(args+['freeze',*common,'--raw-commit',raw],'DF_MODEL_FREEZE',True)
        frozen=publish([d],'Freeze candidate DF full-wrapper model before holdout')
        holdout=None
        if frozen_inputs['model_design'].get('holdout_round') is not None and use_holdout:
            holdout_dispatch = bool(compile_axes['HOLDOUT']) or (d/'DF_HOLDOUT.DISTRIBUTED.json').is_file()
            self.call(args+['acquire',*common,'--stage','holdout','--model-commit',frozen],d,'DF_HOLDOUT',
                      science=holdout_dispatch)
            hold=publish([d],'Save independent DF holdout receipts')
            self.call(args+['compare-holdout',*common,'--raw-commit',hold,'--model-commit',frozen],d,'DF_HOLDOUT_COMPARE',science=True)
            compared=publish([d],'Publish scoped DF independent holdout comparison')
            holdout=dict(commit=compared,path=rel(base/'HOLDOUT_COMPARISON.json'))
        reg=read(registry)
        imp=next(e['implementation']for e in reg['entries']if e['name']=='DF_LD7')
        return dict(kind='PR_DF_STEP_MODEL',configuration_source=cref,implementation=imp,
            inputs_source=dict(commit=inputs,path=rel(inp)),model_source=dict(commit=frozen,path=rel(base/'FROZEN_MODELS.json')),
            price_source=dict(commit=frozen,path=rel(base/'AXIS_PRICES.json')),holdout_source=holdout,
            calibration_compile_axes=compile_axes['CALIBRATION'])

    def adaptive_df_price_group(self,cref,quote,d,registry,group,descriptor=None,*,nonblocking=False):
        """Common q/qR campaign through the original H4 finite-path worker.

        Each point is an ordinary immutable DF_CALIBRATION/DF_HOLDOUT job;
        the existing owner locks, resource policies and Resume apply.
        """
        from . import rpe_h4_price_probe as adaptive
        from .pr_price_rules import GitReader
        from .pr_step_price_registry import verify_adaptive_df_probe
        d.mkdir(parents=True,exist_ok=True);source=self.stage_source('DF_PRICE_PREPARE')
        args=[self.path('PRICE'),'-B','-c',_DF_PRICE_BOOTSTRAP,
              str(ROOT/'scripts/run_pr_df_candidate_prices.py'),str(self.path('DF_VIEW'))]
        if core:=self.settings.get('df_price_openblas_coretype'):args.extend(['--openblas-coretype',core])
        metadata_args=list(args)
        if self.settings.get('df_max_width_price_helper') and (maximum:=self.max_width_source(cref)):
            metadata_args[3]=max_width_price_bootstrap(self.settings['df_max_width_code_root'],maximum)
        descriptor_file=d/'DF_DESCRIPTOR_LOCATOR.json'
        if descriptor and not descriptor_file.exists():put(descriptor_file,descriptor)
        plan_file=d/'PROBE_PLAN.json';quote_file=d/'AVAILABLE_PRICE_QUOTE.json'
        if not quote_file.exists():put(quote_file,quote)
        self.call(metadata_args+['plan-probes','--source',source,'--configuration',cref['commit']+':'+cref['path'],
            '--covered-rounds',json.dumps(group['covered_rounds']),'--output',rel(plan_file)] +
            (['--matched-R',str(group['matched_R'])] if 'matched_R' in group else []) +
            (['--tail-descriptor',str(descriptor_file)] if descriptor else []),d,'DF_PROBE_PLAN',plan_file)
        locator_file=d/'PROBE_SOURCES.json';locators=read(locator_file) if locator_file.exists() else {}
        def retain_source(label,paths,message):
            if label in locators:
                commit=locators[label]
                if any(subprocess.check_output(['git','show',commit+':'+rel(path)],cwd=ROOT)!=Path(path).read_bytes()
                       for path in paths if Path(path).is_file()):
                    raise Held('ADAPTIVE_PROBE_SOURCE_DIFFERS_ON_RESUME:'+label)
                return commit
            commit=publish(paths,message);locators[label]=commit;put(locator_file,locators);return commit
        plan=read(plan_file);plan_commit=retain_source('plan',[plan_file],'Retain fixed H4 same-step probe design')
        plan_source=dict(commit=plan_commit,path=rel(plan_file))
        cfg=value(cref)
        observations=[]
        new_probe_axes=0
        verified_initial_inputs = {}
        reader = GitReader(ROOT)

        def reused_calibration(point, sources):
            observation = dict(point=point, role='CALIBRATION', cohort_step='',
                               rows=value(sources['means_source'])['rows'], **sources)
            verify_adaptive_df_probe(reader, str(ROOT), plan, cfg, observation, 'CALIBRATION', {})
            return observation

        def acquire(point,models=None,*,cohort=''):
            pc = plan['template_request']['physical_context']
            family = {k:pc[k] for k in ('binding','split','price_profile','implementation','expected_scalar')}
            point_key = dict(stage='DF_PRICE_PROBE', family=family, point=point,
                             piece_times=adaptive.piece_times(pc['physical_candidate'],pc['structure']['signed_weights']))
            with self.shared_preparation_lock(point_key):
                return acquire_owned(point,models,cohort=cohort)

        def acquire_owned(point,models=None,*,cohort=''):
            nonlocal new_probe_axes
            q,r=point
            suffix = '-' + cohort if cohort else ''
            leaf=d/f'probe-q{q}-r{r}{suffix}';base=leaf/'df_prices';inp=base/'INPUTS.json'
            role='CALIBRATION' if models is None else 'HOLDOUT';stage='DF_'+role
            token = leaf.name
            reused = token+':reused_calibration'
            if reused in locators:
                return reused_calibration(point, locators[reused])
            self.call(metadata_args+['prepare-probe','--source',source,'--probe-plan',str(plan_file),
                '--probe-point',json.dumps(point),'--output',rel(base),'--cohort','D2_ADAPTIVE_'+group['group_id'][:20]+suffix]
                + (['--price-quote',str(quote_file)] if not cohort else [])
                + (['--parallel-axes'] if self.settings.get('parallel_df_price_axes') is True else []),
                leaf,'DF_PRICE_PREPARE',inp)
            inputs=read(inp);[cell]=inputs['cells']
            if any(v['status'] not in ('MISSING','REUSE') for row in cell['axis_evidence'].values() for v in row.values()):
                raise Held(DF_PRICE_UNAVAILABLE+' ADAPTIVE_PROBE_SAVED_OWNER_UNRESOLVED')
            missing={axis for row in cell['axis_evidence'].values() for axis,item in row.items() if item['status']=='MISSING'}
            if missing and not any((leaf/(stage+suffix)).exists() for suffix in ('.DISTRIBUTED.json','.STARTED.json','.RETURN.json')):
                # An additional cohort can follow the verified first cohort
                # for this point. Other matching attempts retain ownership.
                initial_input = verified_initial_inputs.get((q, r)) if cohort else None
                previous=self.df_existing_price_attempt(inp,cell,missing,verified_initial_input=initial_input,
                                                        independent_probe=True)
                if previous is not None:
                    target = plan.get('matched_R')
                    if target is not None and r != target and role == 'CALIBRATION' and not cohort:
                        sources = Completion.df_shared_calibration_sources(previous)
                        if sources is not None:
                            try:
                                observation = reused_calibration(point, sources)
                            except (OSError, ValueError, KeyError, TypeError, subprocess.CalledProcessError):
                                raise DFOriginalPriceAttempt(previous) from None
                            locators[reused] = sources
                            put(locator_file, locators)
                            return observation
                    raise DFOriginalPriceAttempt(previous)
            initial=retain_source(token+':inputs',[inp],'Freeze H4 physical probe input')
            freeze_loc=None;price_loc=None
            command=args+['acquire','--input',str(inp),'--inputs-commit',initial,'--stage',role.lower(),'--source',source]
            if models is not None:
                rows=[]
                for m in plan['covered_rounds']:
                    item=cfg['rounds'][m]
                    for axis in ('X','Y'):
                        cost=adaptive.predict(models,item['q_PF'],item['R_outer'],axis)
                        if cost<=0:raise Held(DF_PRICE_UNAVAILABLE+' NONPOSITIVE_ADAPTIVE_PRICE_MODEL')
                        rows.append(dict(m=m,axis=axis,configuration_id=cfg['id'],physical_id=item['physical_candidate']['id'],
                                         q=item['q_PF'],R=item['R_outer'],C_ref=adaptive.enc(cost)))
                model_file=base/'FROZEN_MODELS.json';price_file=base/'AXIS_PRICES.json'
                model=dict(status='FROZEN_2_AXIS_MODELS',mode='FULL_AFFINE_QR',models=models,
                           formula='FULL_WRAPPER_C_OFFSET_ZERO_NO_S_ADDITION',holdout_not_opened=True)
                for path,document in ((model_file,model),(price_file,dict(source=source,rows=rows))):
                    if path.exists():
                        if read(path)!=document:raise Held('ADAPTIVE_FROZEN_MODEL_DIFFERS_ON_RESUME')
                    else:put(path,document)
                frozen=retain_source(token+':model',[model_file,price_file],'Freeze common price before independent probe')
                freeze_loc=dict(commit=frozen,path=rel(model_file));price_loc=dict(commit=frozen,path=rel(price_file))
                command.extend(['--model-commit',frozen])
            runtime=getattr(self,'stage_executor',None)
            if missing and nonblocking and not getattr(runtime,'handles',lambda _:False)(stage):
                raise PreparationWait('NO_DISTRIBUTED_PREPARATION_PROVIDER:'+stage)
            if missing:put(d/'EXECUTION_LEAF.json',dict(name=leaf.name))
            self.call(command,leaf,stage,science=bool(missing) or (leaf/(stage+'.DISTRIBUTED.json')).is_file(),
                      **({'poll':True} if nonblocking and missing else {}))
            raw=retain_source(token+':raw',[leaf],'Preserve original H4 physical probe receipts')
            means_file=base/'MEANS.json'
            self.call(args+['probe-means','--input',str(inp),'--inputs-commit',initial,'--stage',role.lower(),
                '--source',source,'--raw-commit',raw,'--output',rel(means_file)],leaf,'DF_PROBE_MEANS',means_file)
            mean_commit=retain_source(token+':means',[means_file],'Record verified H4 finite-cohort probe means')
            if not cohort:
                verified_initial_inputs[q, r] = inp
            record=dict(point=point,role=role,inputs_source=dict(commit=initial,path=rel(inp)),
                        means_source=dict(commit=mean_commit,path=rel(means_file)),rows=read(means_file)['rows'])
            if 'matched_R' in plan:
                record['cohort_step'] = cohort
            if models is not None:record.update(model_source=freeze_loc,price_source=price_loc)
            new_probe_axes+=inputs['max_wrapper_compiles']
            return record

        if 'matched_R' in plan:
            observations, history = adaptive.matched_campaign(plan, acquire)
        else:
            for point in plan['anchors']:observations.append(acquire(point))
            history=[]
            for point in plan['holdouts']:
                models=adaptive.fit_models(plan,observations)
                result=acquire(point,models)
                comparison=adaptive.compare(models,result);history.append(comparison)
                observations.append(result)
                if comparison['within']:
                    break
        comparison = history[-1]
        check=d/'ADAPTIVE_VALIDATION.json';put(check,dict(history=history,final=comparison))
        if not comparison['within']:
            reason = 'MATCHED_PRICE_VALIDATION_HELD' if 'matched_R' in plan else 'ADAPTIVE_PRICE_VALIDATION_LIMIT_REACHED'
            raise Held(DF_PRICE_UNAVAILABLE+' '+reason)
        commit=publish([check],'Save common independent H4 probe comparisons')
        imp=next(e['implementation']for e in read(registry)['entries']if e['name']=='DF_LD7')
        result = observations[-1]
        return dict(kind='PR_DF_ADAPTIVE_STEP_MODEL',configuration_source=cref,implementation=imp,
            probe_plan_source=plan_source,observations=observations,model_source=result['model_source'],
            price_source=result['price_source'],holdout_source=dict(commit=commit,path=rel(check)),
            inputs_source=plan_source,calibration_compile_axes=[],probe_compile_axes_planned=new_probe_axes)

    def common_route(self,method,cid,configuration,packet,binding, *, view_commits=None, checked_configuration=None):
        """Bind the fixed worker, reusing the configuration decoded from its locator."""
        view=self.path('B_VIEW') if method=='PR_PAULI'else self.path('DF_Q3_VIEW')
        maximum = None
        if method == 'PR_DF':
            maximum = self.max_width_source(configuration if checked_configuration is None else checked_configuration)
        if view_commits is None:
            view_commits = {}
        if view not in view_commits:
            view_commits[view] = git('rev-parse','HEAD',cwd=view)
        return dict(**({'max_width_source':maximum} if maximum else {}),kind='pauli_b_common_entry'if method=='PR_PAULI'else'prdf_d2_common_entry',interpreter=self.path('NATIVE'),
            view=str(view),view_commit=view_commits[view],configuration_ids=[cid],
            contract_template=(dict(commit='b6d4dea49c39f364048af422bc2928ee7c169261',path='docs/research/pauli_ld5_two_vectors_q3_results_20261116/INPUTS.json')if method=='PR_PAULI'else dict(commit='0defa286c53a1b9acf513be453907bcad83102b3',path='docs/research/d_pr_df_ld7_v0_results_20261116/Q3_INPUTS.json',inputs_selector=['inputs'])),
            configurations={cid:dict(configuration=configuration,signal_packet=packet,
                binding_id=binding['binding_id'],total_configuration_id=binding['total_configuration_id'])})

    def install_saved_routes(self,context,routes, *, view_commits=None, only_configurations=None,on_route=None):
        """Reconnect catalog-only PR cases through their own source-bound metadata.

        Existing usable routes remain unchanged, preserving prior-job reuse.
        Missing/conflicting metadata is a candidate-specific preparation need;
        neither signals nor numerical results are synthesized here.
        """
        from . import rpe_method_optimizer as O
        from .rpe_df_closure_screening import screening_locator
        reader=context.get('reader')or O.Reader(ROOT)
        if view_commits is None:
            view_commits = {}
        points = defaultdict(list)
        for point in context.get('catalog',{}).get('candidates',[]):
            points[point.get('method'), point.get('configuration_id')].append(point)
        named, wildcard = defaultdict(list), defaultdict(list)
        def index(method, rule):
            allowed = rule.get('configuration_ids')
            if isinstance(allowed, (tuple, list)) and all(isinstance(cid, str) for cid in allowed):
                for cid in allowed:
                    named[method, cid].append(rule)
            else:
                wildcard[method].append(rule)
        for method, rules in routes.items():
            for rule in rules:
                index(method, rule)
        for c in context['candidates']:
            method=c['method'];cid=c.get('configuration_id')
            if method not in('PR_PAULI','PR_DF')or not cid or not c.get('ready'):continue
            if only_configurations is not None and (method, cid) not in only_configurations:
                continue
            usable=False
            for rule in (*named[method, cid], *wildcard[method]):
                try:usable=O.route_supports_configuration(rule,cid,reader)
                except (KeyError,ValueError,TypeError,OSError,subprocess.CalledProcessError):continue
                if usable:break
            if usable:continue
            saved=points[method,cid]
            try:
                if not saved:continue
                p=saved[0]
                fields=('configuration_source','signal_source','binding_id','total_configuration_id')
                if any(any(row.get(k)!=p.get(k)for k in fields)for row in saved):
                    raise ValueError('SAVED_ROUTE_BINDINGS_CONFLICT')
                if any(p.get(k)is None for k in fields):raise ValueError('SAVED_ROUTE_BINDING_INCOMPLETE')
                if c.get('signal_source')!=p['signal_source']:raise ValueError('SAVED_ROUTE_CANDIDATE_SIGNAL_DIFFERS')
                if screening_locator(p['signal_source']):
                    raise ValueError('DF_CLOSURE_SCREENING_REQUIRES_EXPLICIT_PROVISIONAL_ROUTE')
                config=reader.read(p['configuration_source'])
                if config['id']!=cid:raise ValueError('SAVED_ROUTE_CONFIGURATION_ID_DIFFERS')
                inputs=reader.read(p['case_source'])
                cases=[row for row in inputs['cases']if(row.get('original_configuration_id')or row.get('configuration_id'))==cid]
                if not cases:raise ValueError('SAVED_ROUTE_CASE_MISSING')
                rule=self.common_route(method,cid,p['configuration_source'],p['signal_source'],p,view_commits=view_commits)
                loc=rule['contract_template'];contract=reader.read(dict(loc,selector=loc.get('inputs_selector',[])))
                if inputs['adopted_evaluation']!=contract['adopted_evaluation']:
                    raise ValueError('SAVED_ROUTE_EVALUATION_CONTRACT_DIFFERS')
                for case in cases:
                    if any(case.get(k)!=p[v]for k,v in [('configuration','configuration_source'),('signal_packet','signal_source'),('binding_id','binding_id'),('total_configuration_id','total_configuration_id')]):
                        raise ValueError('SAVED_ROUTE_CASE_BINDING_DIFFERS')
                    if case.get('evaluation_target')!=contract['cases'][0].get('evaluation_target'):
                        raise ValueError('SAVED_ROUTE_EVALUATION_TARGET_DIFFERS')
                expected=context['expected'].get(cid,{})
                if any(expected.get(k)!=p[k]for k in('binding_id','total_configuration_id')):
                    raise ValueError('SAVED_ROUTE_EXPECTED_BINDING_DIFFERS')
                routes.setdefault(method,[]).insert(0,rule)
                index(method, rule)
                c['execution_binding_source']=p['case_source'];c.pop('execution_binding_hold',None)
            except (KeyError,ValueError,TypeError,OSError,subprocess.CalledProcessError)as exc:
                c['execution_binding_hold']=str(exc)
            else:
                if on_route is not None:
                    on_route(c, rule, expected)
        return routes

    def prefetch_preparation_history(self, *, stop_requested):
        """Warm schedule comparisons from immutable configuration blobs in batches."""
        from itertools import islice

        root = str(ROOT.resolve())
        with self.lock:
            history = list(self.state['records'].values())
        keys = {}
        for record in history:
            if record['status'] != 'READY_FOR_SEARCH' and not preparation_retry_protected(record):
                continue
            if (identity := _history_locator_key(root, record.get('configuration') or {})) is not None:
                keys[identity] = None
        pending = iter(keys)
        began, warmed = time.monotonic(), 0
        while not stop_requested() and (batch := list(islice(pending, 16))):
            warmed += _warm_history_orders(root, batch)
        self.log(event='CONFIGURATION_HISTORY_WARMED',entries=warmed,seconds=time.monotonic()-began)

    def prefetch_install_inputs(self, records, workers, candidates=()):
        """Warm immutable input bytes before the serial route and alias checks."""
        from .rpe_method_optimizer import _read_git_blobs

        locators = []
        methods = set()

        for record in records:
            if record['status'] != 'READY_FOR_SEARCH':
                continue
            methods.add(record.get('method'))
            locators.extend(_install_input_locators(record))
        for candidate in candidates:
            if (candidate['method'] in methods and candidate.get('schedule_keys') is None
                    and not candidate.get('generated_configuration')):
                locators.append(candidate.get('configuration_source'))
        root = str(ROOT.resolve())
        with _fixed_locator_lock:
            missing = [item for item in dict.fromkeys(_install_input_keys(locators))
                       if (root, *item) not in _fixed_locator_cache]
        if len(missing) < 2:
            return

        def preload(batch):
            try:
                blobs = _read_git_blobs(root, batch, timeout=5)
            except (OSError, ValueError, subprocess.SubprocessError):
                return  # The installer still reads and validates the original locators.
            for item, raw in blobs.items():
                _remember_fixed_locator((root, *item), raw)

        batches = [missing[i:i+16] for i in range(0, len(missing), 16)]
        with ThreadPoolExecutor(max_workers=min(16, workers, len(batches))) as pool:
            for _ in pool.map(preload, batches):
                pass

    def install_snapshot(self,context,problem,keys,*,selected_routes_only=False):
        """Install immutable READY rows while the producer continues elsewhere.

        Do not mutate/save the producer's state from the queue thread. The
        existing installer and all physical/binding checks remain unchanged.
        """
        with self.lock:
            records=deepcopy([r for r in self.state['records'].values()if r.get('key')in keys and r['status']=='READY_FOR_SEARCH'])
        return self._install_records_snapshot(context,problem,records,selected_routes_only=selected_routes_only),records

    def install_live_snapshot(self, context, problem, keys):
        """Check the newly announced candidates against the selector's existing route view."""
        return self.install_snapshot(context, problem, keys, selected_routes_only=True)

    def _install_records_snapshot(self,context,problem,records,*,selected_routes_only=False):
        snapshot=object.__new__(type(self));snapshot.__dict__.update(self.__dict__)
        snapshot.state=dict(self.state,records={r['key']:r for r in records});snapshot.save=lambda:None
        snapshot.save_record=lambda _record:None
        options = {'selected_routes_only': True} if selected_routes_only else {}
        return snapshot.install(context,problem,records,**options)

    @staticmethod
    def _installation_route_index(routes):
        index=defaultdict(list)
        for method,rules in routes.items():
            for rule in rules:
                if isinstance(rule.get('configuration_ids'),(list,tuple)):
                    for cid in rule['configuration_ids']:index[method,cid].append(rule)
        return index

    @staticmethod
    def _installation_reusable(record,ready,routed,expected,prior,*,alias_owners=None):
        if prior is None:return False
        old,installed,bindings,bound=prior
        cid=installed.get('installed_configuration_id',installed.get('configuration_id'))
        # A carrier/alias may acquire a distinct durable Q3 owner between
        # observations; repeat the original exact ownership check for it.
        if (installed.get('signal_carrier_configuration_id') is not None
                or str(installed.get('installation_disposition','')).startswith('PHYSICALLY_IDENTICAL_TO:')):
            if alias_owners is None or not installed.get('configuration_id') or (installed['method'],installed['configuration_id']) in alias_owners:
                return False
        return (old==record and not installed.get('installation_hold') and
                (record['method'],cid) in ready and bool(bindings)
                and bindings==routed.get((record['method'],cid)) and bound==expected.get(cid))

    def _installation_alias_owners(self, metadata):
        aliases=[m[1] for m in metadata if m and (m[1].get('signal_carrier_configuration_id') is not None
                     or str(m[1].get('installation_disposition','')).startswith('PHYSICALLY_IDENTICAL_TO:'))]
        try:return self._cached_alias_owners(aliases)
        except (OSError,KeyError,ValueError,subprocess.CalledProcessError):return None

    def install_persisted_delta(self,context,problem,records,previous,*,selected_routes_only=False,on_route=None):
        """Skip unchanged real installations in this same context.

        Keep this cache separate from speculative snapshot installations:
        their state changes still have to be persisted by the ordinary owner.
        """
        ready={(c['method'],c.get('configuration_id')):c for c in context['candidates'] if c.get('ready')}
        routed=self._installation_route_index(problem['execution_routes'])
        def inputs(candidate):
            return {key:deepcopy(candidate.get(key)) for key in
                    ('prices','price_status','price_quote','signal_source','configuration_source','schedule_keys')}
        changed=[]
        alias_owners=self._installation_alias_owners([p[0] for p in previous.values()])
        for record in records:
            prior=previous.get(record['key'])
            if prior is not None:
                metadata,candidate=prior
                cid=metadata[1].get('installed_configuration_id',metadata[1].get('configuration_id'))
                if (self._installation_reusable(record,ready,routed,context.get('expected',{}),metadata,alias_owners=alias_owners)
                        and inputs(ready[record['method'],cid])==candidate):
                    continue
            changed.append(record)
        options = {'selected_routes_only': True} if selected_routes_only else {}
        if on_route is not None:
            options['on_route'] = on_route
        routes=self.install(context,problem,changed,**options)
        routed=self._installation_route_index(routes)
        ready={(c['method'],c.get('configuration_id')):c for c in context['candidates'] if c.get('ready')}
        for record in changed:
            key=record['key'];cid=record.get('installed_configuration_id',record.get('configuration_id'))
            candidate=ready.get((record['method'],cid))
            if candidate is None or record.get('installation_hold') or record['status']!='READY_FOR_SEARCH':
                previous.pop(key,None);continue
            raw=deepcopy(record)
            previous[key]=((raw,deepcopy(raw),deepcopy(routed.get((record['method'],cid))),
                            deepcopy(context.get('expected',{}).get(cid))),inputs(candidate))
        keys={record['key'] for record in records}
        for key in list(previous):
            if key not in keys:del previous[key]
        return routes

    @staticmethod
    def installation_base(context,problem,routes):
        # The catalog is an immutable saved-input snapshot shared by the
        # existing context builder; only writable tables are copied.
        from .rpe_preparation_round import copy_candidates
        return dict(problem=deepcopy(problem),routes=deepcopy(routes),catalog=context.get('catalog'),
                    candidates=copy_candidates(context['candidates']),expected=deepcopy(context.get('expected',{})))

    def _cached_alias_owners(self, records):
        """Check only declared IDs whose cached carrier/alias may own Q3."""
        import sqlite3
        from contextlib import closing
        pairs=[]
        for record in records:
            identity=record.get('configuration_id')
            if not identity:
                identity=value(record['configuration'])['id']
            pairs.append([record['method'],identity])
        if not pairs:return set()
        path=ledger_path(self.directory.parent, write=False)
        if not path.is_file():return set()
        try:
            with closing(sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True,timeout=5)) as db:
                return {tuple(row) for row in db.execute("""
                  SELECT DISTINCT method,json_extract(request,'$.configuration_id')
                  FROM jobs WHERE state!='CANCELLED' AND method NOT LIKE 'PREPARATION:%'
                    AND (method,json_extract(request,'$.configuration_id')) IN
                        (SELECT json_extract(p.value,'$[0]'),json_extract(p.value,'$[1]') FROM json_each(?) AS p)
                """,(json.dumps(pairs),))}
        except sqlite3.Error as error:
            raise ValueError('REUSED_SIGNAL_ALIAS_OWNER_RECONCILIATION_REQUIRED') from error

    def restore_cycle_installation(self,base,context,records,cached):
        """Reuse one prior initial installation only for an identical base.

        Removed/changed records, alias ownership, or a changed actual view HEAD
        fall back to the complete ordinary installer. New records are handled
        by the same persisted delta path after restoration.
        """
        if not cached or cached['base']!=base:return None
        prior=cached['persisted']
        current={r['key']:r for r in records}
        if not prior or not prior.keys()<=current.keys():return None
        aliases=[]
        for key,(metadata,_) in prior.items():
            old,installed,bindings,_=metadata
            if (old!=current[key] or installed.get('installation_hold') or not bindings):return None
            if (installed.get('signal_carrier_configuration_id') is not None or
                    str(installed.get('installation_disposition','')).startswith('PHYSICALLY_IDENTICAL_TO:')):
                aliases.append(installed)
        try:
            if self._cached_alias_owners(aliases):return None
        except (OSError,KeyError,ValueError,subprocess.CalledProcessError):return None
        views={}
        for rules in cached['routes'].values():
            for rule in rules:
                if rule.get('kind') in ('pauli_b_common_entry','prdf_d2_common_entry') and rule.get('view'):
                    path=rule['view'];head=rule.get('view_commit')
                    if path in views and views[path]!=head:return None
                    views[path]=head
        try:
            if any(git('rev-parse','HEAD',cwd=path)!=head for path,head in views.items()):return None
        except (OSError,ValueError,subprocess.CalledProcessError):return None
        from .rpe_preparation_round import copy_candidates
        context['candidates']=copy_candidates(cached['candidates'])
        context['expected']=deepcopy(cached['expected'])
        return deepcopy(cached['routes']),deepcopy(prior)

    def capture_cycle_installation(self,base,context,routes,persisted,records):
        # Do not retain a context containing an untracked alias/hold or a
        # partially installed record. Only fully recorded canonical rows may
        # be reused between independent cycle reconstructions.
        if set(persisted)!={record['key'] for record in records}:return None
        from .rpe_preparation_round import copy_candidates
        return dict(base=base,candidates=copy_candidates(context['candidates']),expected=deepcopy(context.get('expected',{})),
                    routes=deepcopy(routes),persisted=deepcopy(persisted))

    def install_snapshot_delta(self,context,problem,keys,previous):
        """Reuse unchanged READY installations only in this live context.

        Missing routes, unresolved bindings and changed producer records all
        go through the original installer. No saved evidence is reclassified.
        """
        ready = {(c['method'],c.get('configuration_id')) for c in context['candidates'] if c.get('ready')}
        routed = self._installation_route_index(problem['execution_routes'])
        changed, raw, ordered = [], {}, []
        alias_owners=self._installation_alias_owners(previous.values())
        with self.lock:
            for record in self.state['records'].values():
                key = record.get('key')
                if key not in keys or record['status'] != 'READY_FOR_SEARCH':
                    continue
                ordered.append(key)
                if self._installation_reusable(record,ready,routed,context.get('expected',{}),previous.get(key),alias_owners=alias_owners):
                    continue
                copy = deepcopy(record)
                raw[key] = deepcopy(copy)
                changed.append(copy)
        routes = self._install_records_snapshot(context,problem,changed)
        routed = self._installation_route_index(routes)
        for record in changed:
            cid = record.get('installed_configuration_id',record.get('configuration_id'))
            previous[record['key']] = (raw[record['key']],record,
                deepcopy(routed.get((record['method'],cid))), deepcopy(context.get('expected',{}).get(cid)))
        for key in list(previous):
            if key not in keys:
                del previous[key]
        return routes,[previous[key][1] for key in ordered]

    def install(self,context,problem,records,*,selected_routes_only=False,on_route=None):
        from . import rpe_method_optimizer as O,rpe_candidate_preparation as R
        from .rpe_df_closure_screening import closure_observation, packet_screening, screening_locator
        routes=deepcopy(problem['execution_routes'])
        own={rec['key']:json.dumps(rec,sort_keys=True,default=str) for rec in records
             if rec.get('key') and getattr(self,'state',{}).get('records',{}).get(rec['key']) is rec}
        existing_q3_owners = None
        view_commits = {}
        record_targets, pending, unresolved = {}, Counter(), set()
        if on_route is not None:
            for record in records:
                if record['status'] != 'READY_FOR_SEARCH':
                    continue
                method = record['method']
                declared = record.get('configuration_id')
                if not declared:
                    unresolved.add(method)
                    continue
                targets = {(method, declared)}
                carrier = record['intake']['configuration']
                if carrier != record['configuration']:
                    try:
                        targets.add((method, value(carrier)['id']))
                    except (OSError, KeyError, TypeError, ValueError, subprocess.CalledProcessError):
                        # An unresolved carrier must go through the ordinary installation.
                        unresolved.add(method)
                record_targets[record['key']] = targets
                pending.update(targets)
        for rec, read_value in _ready_installation_inputs(records):
            config=read_value(rec['configuration']);method=rec['method'];binding=rec['intake'];cid=config['id']
            if on_route is not None:
                targets = record_targets.get(rec['key'], ())
                pending.subtract(targets)
            requested=(problem.get('methods',{}).get(method,{})or{}).get('requested_delta_pf_values')
            if requested is not None and dec(config['spec']['delta_pf'])not in{dec(v)for v in requested}:
                continue
            declared_config, declared_id = config, cid
            try:
                configuration, packet = intake_locators(rec, read_value)
                screening = {}
                expected_screening = rec['signal'].get('closure_screening_rounds', ())
                if expected_screening or screening_locator(packet):
                    screening = packet_screening(read_value(packet))
                    if (method!='PR_DF' or not self.settings.get('closure_screening') or not screening
                            or set(screening)!={str(m) for m in expected_screening}):
                        raise ValueError('DF_CLOSURE_SCREENING_REQUIRES_EXPLICIT_PROVISIONAL_ROUTE')
                # An immutable reused signal may be carried by another declaration.
                # Bind the evaluator to the actual carrier, not the requested alias.
                carrier = declared_config if configuration == rec['configuration'] else read_value(configuration)
                if carrier['id'] != declared_id:
                    if physical_evaluation_contract(carrier) != physical_evaluation_contract(declared_config):
                        raise ValueError('REUSED_SIGNAL_CARRIER_PHYSICAL_CONTRACT_DIFFERS')
                    # An older declaration may already own a distinct Q3
                    # reservation. Do not replace or launch around such an
                    # owner; reconcile it as its own immutable attempt.
                    if existing_q3_owners is None:
                        import sqlite3
                        db_path = ledger_path(self.directory.parent, write=False)
                        existing_q3_owners = set()
                        if db_path.is_file():
                            from contextlib import closing
                            try:
                                with closing(sqlite3.connect(db_path.resolve().as_uri()+'?mode=ro', uri=True, timeout=5)) as db:
                                    existing_q3_owners = {tuple(row) for row in db.execute(
                                        "SELECT DISTINCT method,json_extract(request,'$.configuration_id') "
                                        "FROM jobs WHERE state!='CANCELLED' AND method NOT LIKE 'PREPARATION:%'")}
                            except sqlite3.Error as error:
                                existing_q3_owners = None
                                raise ValueError('REUSED_SIGNAL_ALIAS_OWNER_RECONCILIATION_REQUIRED') from error
                    if (method, declared_id) in existing_q3_owners:
                        rec['installation_hold'] = 'REUSED_SIGNAL_ALIAS_EXISTING_Q3_OWNER'
                        continue
                    config, cid = carrier, carrier['id']
                if not self.horizon_parent_bound(rec, read_value):
                    raise ValueError('DF_HORIZON_PREFIX_REBIND_REQUIRED')
                if screening and any(not r.get('closure_screening_rounds') and
                                     cid in (r.get('configuration_ids') or ()) for r in routes.get(method,())):
                    raise ValueError('DF_CLOSURE_SCREENING_STRICT_ROUTE_ALREADY_AVAILABLE')
            except (KeyError, ValueError, subprocess.CalledProcessError) as error:
                rec['installation_hold'] = str(error)
                continue
            rec.pop('installation_hold', None)
            # Populate original B2 physical keys from saved metadata only. R.register
            # owns the equivalence/alias decision; no new schedule rule is defined.
            for candidate in context['candidates']:
                if candidate['method']!=method or not candidate.get('configuration_id')or candidate.get('schedule_keys')is not None:continue
                try:existing,_=Selection.configuration_for(context,candidate['configuration_id'],read_value)
                except ValueError:continue
                candidate['schedule_keys']=O.schedule_keys(existing)
            def same_placeholder(candidate):
                if candidate.get('configuration_id')is not None:return False
                k=candidate.get('key',{})
                if rec.get('request', {}).get('horizon_parent') and candidate.get('M', k.get('M')) != config['spec']['M']:
                    return False
                if k.get('L_D')!=config['spec']['L_D']or k.get('formula',config['spec']['formula'])!=config['spec']['formula']:
                    return False
                width=(dec(k['delta_pf'])if k.get('delta_pf')is not None else
                       dec(config['spec']['h'])*dec(k.get('delta_over_h','1')))
                return width==dec(declared_config['spec']['delta_pf'])
            old=next((c for c in context['candidates']if c['method']==method and
                (c.get('configuration_id')==cid or (c.get('configuration_id')==declared_id and not c.get('saved_points')) or same_placeholder(c))),None)
            ready_before={c['configuration_id']:c for c in context['candidates']if c['method']==method and c.get('ready')and c.get('configuration_id')}
            item=dict(status='GENERATED',configuration=deepcopy(config),configuration_id=cid,
                configuration_source=configuration,L_D=config['spec']['L_D'],
                readiness=dict(configuration_complete=True),requested_changes={})
            # Legacy register() uses a smaller schedule key. Do not let that
            # key alias different dictionaries, targets, SOURCE or law contracts.
            hidden=[];new_keys=fixed_schedule_keys(configuration,config)
            for candidate in context['candidates']:
                if candidate['method']!=method or candidate.get('schedule_keys')!=new_keys:continue
                try:existing,_=Selection.configuration_for(context,candidate['configuration_id'],read_value)
                except (ValueError,KeyError):existing=None
                if (existing is None or physical_evaluation_contract(existing)!=physical_evaluation_contract(config)
                        or (declared_id != cid and candidate.get('configuration_id') != cid)):
                    if candidate.get('configuration_id')==cid:raise ValueError('CANONICAL_CONFIGURATION_PHYSICAL_CONTRACT_DIFFERS')
                    hidden.append((candidate,candidate.get('schedule_keys')));candidate['schedule_keys']=None
            try:
                disposition=R.register(method,old,item,context['candidates'],rec.get('directory',self.directory),
                    key=dict(L_D=config['spec']['L_D'],formula=config['spec']['formula'],
                        delta_over_h=str(dec(config['spec']['delta_pf'])/dec(config['spec']['h']))))
            finally:
                for candidate,keys in hidden:candidate['schedule_keys']=keys
            alias=disposition.split(':',1)[1]if disposition.startswith('PHYSICALLY_IDENTICAL_TO:')else None
            installed=alias or cid
            rec.update(installed_configuration_id=installed,installation_disposition=disposition)
            if declared_id != cid:
                rec['signal_carrier_configuration_id'] = cid
            if alias is not None and installed in ready_before:
                # Keep the original candidate, its own prices/evaluations and route.
                # The new declaration remains visible as B2's physical_alias record.
                continue
            if alias:
                rec.update(status='HELD_PHYSICAL_ALIAS_CANONICAL_NOT_READY',
                    reason='Preserve existing partial prices/Q3; prepared metadata needs rebinding to the original canonical view')
                continue
            cand=next(c for c in context['candidates']if c['method']==method and c.get('configuration_id')==installed)
            if declared_id != cid:
                aliases=cand.setdefault('physical_aliases', [])
                if not any(a.get('configuration_id')==declared_id for a in aliases):
                    aliases.append(dict(configuration_id=declared_id, configuration_source=rec['configuration'],
                        kappa_value=str(dec(declared_config['spec']['kappa']['value'])),
                        requested_delta_pf=declared_config['spec']['delta_pf']))
                # A stale generated declaration with no independent observed result
                # must not emit a second Q3 request against the carrier input.
                context['candidates'][:]=[c for c in context['candidates'] if not (
                    c is not cand and c.get('method')==method and c.get('configuration_id')==declared_id
                    and not c.get('saved_points'))]
                routes[method]=[r for r in routes.get(method,[]) if not (
                    r.get('kind') in ('prdf_d2_common_entry','pauli_b_common_entry')
                    and list(r.get('configuration_ids',()))==[declared_id]
                    and r.get('configurations',{}).get(declared_id,{}).get('configuration')==configuration)]
            prior_price = {k:cand[k] for k in ('prices','price_status','price_quote') if k in cand}
            cand.update(kappa_value=str(dec(config['spec']['kappa']['value'])),ready=True,needs=[],
                generated=True,generated_configuration=config,configuration_source=configuration,
                signal_source=packet,prices=None if rec['prices'] is None else [dec(x)for x in rec['prices']],
                price_status=rec.get('price_status') or 'MODEL_REFERENCE',price_quote=read_value(rec['quote']),
                schedule_keys=deepcopy(new_keys),prepared_by='D2_COMMON_CANDIDATE_COMPLETION')
            if rec['prices'] is None and prior_price.get('prices') is not None:
                cand.update(prior_price)
            context['expected'][cid]=dict(configuration_id=cid,binding_id=binding['binding_id'],total_configuration_id=binding['total_configuration_id'])
            rule=self.common_route(method,cid,configuration,packet,binding,view_commits=view_commits,
                                   checked_configuration=carrier)
            if screening:
                cand['closure_screening_rounds']=screening
                rule['closure_screening_rounds']=screening
            else:
                cand.pop('closure_screening_rounds',None)
            if method == 'PR_DF':
                cand['signal_closure'] = rec['signal'].get('signal_closure') or {str(row['m']): closure_observation(
                    screening.get(str(row['m']), {}).get('closure')) for row in config['rounds']}
            parent = rec.get('request',{}).get('horizon_parent')
            if parent:
                from run_rpe_optimizer_q3_job import M13_RISK
                source_id = read_value(parent['configuration'])['id']
                if config['spec']['M'] != 13:
                    raise ValueError('Native DF horizon requires a fixed M=13 input')
                if not self.settings.get('exploratory_cost') and len(cand['prices'] or ()) != 28:
                    raise ValueError('Native DF horizon requires complete per-axis prices')
                cand.update(M=config['spec']['M'],source_configuration_id=source_id)
                context['expected'][cid]['M'] = config['spec']['M']
                rule.update(horizon_parent=parent,horizon_risk_source=deepcopy(M13_RISK))
            routes[method]=[rule]+[old for old in routes.get(method,[]) if old!=rule and not (
                not screening and old.get('closure_screening_rounds') and cid in old.get('configuration_ids',()))]
            # Preserve the original alias resolution order. A later record
            # targeting this same route may still change its binding or price.
            if (on_route is not None and method not in unresolved and (method, cid) in targets
                    and not pending[method, cid]):
                if rec['key'] in own and own[rec['key']] != json.dumps(rec, sort_keys=True, default=str):
                    self.save_record(rec)
                    del own[rec['key']]
                on_route(cand, rule, context['expected'][cid])
        targets = None
        if selected_routes_only:
            targets = {(rec['method'], cid) for rec in records
                       for cid in (rec.get('configuration_id'), rec.get('installed_configuration_id')) if cid}
        options = {'on_route': on_route} if on_route is not None else {}
        routes=self.install_saved_routes(context,routes,view_commits=view_commits,only_configurations=targets,**options)
        for rec in records:
            if rec.get('key') in own and own[rec['key']]!=json.dumps(rec,sort_keys=True,default=str):
                self.save_record(rec)
        return routes


def prepare_for_search(root,problem,context,spec,run,*,selection_results=None,completion=None,stage_executor=None):
    """V2 chooses missing inputs; this callback completes them and returns ready inputs.

    A finite demonstration may bound completions per method; unknown/failed
    stages are recorded and independent candidates retain their V2 request order.
    """
    from . import rpe_method_optimizer as O
    settings=deepcopy(spec['candidate_completion'])
    if spec.get('search_overrides', {}).get('exploratory_cost') is True:
        settings['exploratory_cost'] = True
    if not(settings.get('price_registry_source')or settings.get('price_registry_file')):
        supplied=(problem.get('price_rules')or{}).get('registry_file')
        if supplied:settings['price_registry_file']=str((Path(root)/supplied).resolve())
    if spec.get('science_approved')is not True:raise ValueError('Candidate acquisition requires the adopted science scope')
    old_state=Path(run)/'completion/STATE.json'
    settings.setdefault('source',read(old_state)['source']if old_state.exists()else git('rev-parse','HEAD'))
    completion=completion or Completion(Path(run)/'completion',settings)
    if stage_executor is not None:completion.bind_stage_executor(stage_executor)
    completion.ingest_price_results()
    for record in list(completion.state['records'].values()):
        if record['status'].startswith(('HELD','STOP','WAITING')):completion.refresh_price_hold(record)
    ready=[r for r in completion.state['records'].values()if r['status']=='READY_FOR_SEARCH']
    routes=completion.install(context,problem,ready)
    search=dict(problem['search'],**spec.get('search_overrides',{}))
    frozen=dict(methods=spec['methods'],method_scope={m:problem['methods'][m]for m in spec['methods']},
        design=settings.get('new_candidate_design'),max_completed_per_method=settings.get('max_completed_per_method'),source=settings['source'])
    put(completion.directory/'INPUTS.json',frozen);publish([completion.directory/'INPUTS.json'],'Fix finite PR preparation scope and SOURCE')
    def one(method):
        current=[r for r in completion.state['records'].values()if r['method']==method]
        if getattr(completion,'stage_executor',None)is not None:
            # Reconcile the original durable task before counting attempted
            # candidates. It may have finished while this controller was down.
            for record in current:
                metadata_retry_path = getattr(completion, 'metadata_retry_path', lambda record: None)
                if metadata_retry_path(record) is not None or (not preparation_retry_protected(record) and (record['status']=='SELECTED'or record.get('recoverable_preparation'))):
                    completion.complete(deepcopy(record['request']))
            current=[r for r in completion.state['records'].values()if r['method']==method]
        maximum=settings.get('max_completed_per_method')
        if isinstance(maximum,dict):maximum=maximum.get(method)
        if maximum is not None and sum(r['status']=='READY_FOR_SEARCH'for r in current)>=maximum:return current
        deferred=[r for r in current if not preparation_retry_protected(r) and (
                  r.get('signal_deferred_for_price') and r['status']=='WAITING_INPUTS'
                  or r['status'] in DF_PRICE_RECHECK_STATES)]
        if deferred:
            blocked=completion.price_deferred_keys()
            for record in deferred:
                if record['key'] in blocked:continue
                resumed=completion.complete(deepcopy(record['request']))
                if resumed['status']=='READY_FOR_SEARCH':
                    return [r for r in completion.state['records'].values()if r['method']==method]
        attempted={Selection.identity(r['request']['selection'])for r in current if r['request'].get('selection')}
        limit=settings.get('max_attempted_per_method')
        remaining=None if limit is None else max(0,limit-len(current))
        while remaining is None or remaining>0:
            if remaining is not None:remaining-=1
            # Uses the published B2 rule verbatim; no local LD/kappa priority implementation.
            answer=(selection_results or{}).get(method)
            if answer is None:
                answer=O.optimize(root,dict(problem,search=search),context=context,methods=[method],max_new={method:0},science_approved=False,
                    initial=spec.get('initial','all'))[method]
            requests=answer.get('input_requests')or[]
            selection=next((r for r in requests if r['kind']in('NEW_L_D','CONFIGURATION_INPUTS_MISSING','KAPPA_PROPOSAL')and Selection.identity(r)not in attempted),None)
            if selection is None:break
            attempted.add(Selection.identity(selection))
            req=Selection.normalize(method,selection,context,settings.get('new_candidate_design',{}),value)
            put(completion.directory/(method+'_LATEST_SELECTION.json'),req)
            result=completion.complete(req);current.append(result)
            if result['status']=='READY_FOR_SEARCH':break
        return current
    preparation_methods=[m for m in spec['methods']if m in ('PR_PAULI','PR_DF')]
    if preparation_methods:
        with ThreadPoolExecutor(max_workers=len(preparation_methods))as pool:
            for _ in pool.map(one,preparation_methods):pass
    records=list(completion.state['records'].values())
    routes=completion.install(context,problem,records)
    put(completion.directory/'RETURN_TO_SEARCH.json',dict(source=completion.source,records=records,
        ready=[r['configuration_id']for r in records if r['status']=='READY_FOR_SEARCH'],selection_rule=search.get('rule')))
    if settings.get('evaluate_completed_only',False):
        # Integration acceptance scope: V2 still chooses both missing candidates
        # and their shot proposals. Existing ready baselines stay out of new Q3.
        allowed={r.get('installed_configuration_id',r['configuration_id'])for r in records if r['status']=='READY_FOR_SEARCH'}
        context['candidates']=[c for c in context['candidates']if c.get('configuration_id')in allowed]
    return context,routes,completion


def continue_selected_preparation(root,problem,context,spec,run,completion,executor,result,extra_results=(),optimizer=None):
    """Consume subsequent V2 requests with the same cumulative Q3 budget.

    No new chooser or independent scientific worker loop: each continuation is
    the normal optimizer with the same Executor/job keys. Failed requests are
    retained and skipped, while independent missing inputs remain eligible.
    """
    from . import rpe_method_optimizer as O
    cycles=[]
    while True:
        cycles.append(dict(ready=[r.get('configuration_id')for r in completion.state['records'].values()if r['status']=='READY_FOR_SEARCH'],
            methods={m:dict(stop=r['stop_reason'],new_calls=r['new_calls'],launched=executor.launched(m))for m,r in result.items()}))
        put(completion.directory/'SEARCH_CYCLES.json',dict(cycles=cycles,cumulative_budget=spec['max_new_q3_per_method']))
        # Continuation shares the original search's STOP, including a fatal
        # answer returned by an early READY candidate or a later cycle.
        if O.shared_stop(result):
            break
        remaining=[]
        for method in spec['methods']:
            maximum=spec['max_new_q3_per_method'][method]
            if maximum in (None,'UNLIMITED')or executor.launched(method)<maximum:remaining.append(method)
        pending={m:result[m]if m in remaining else dict(input_requests=[])for m in spec['methods']}
        if not any(r.get('input_requests')for r in pending.values()):break
        before={k for k,v in completion.state['records'].items()if v['status']=='READY_FOR_SEARCH'}
        context,routes,_=prepare_for_search(root,problem,context,spec,run,selection_results=pending,completion=completion)
        after={k for k,v in completion.state['records'].items()if v['status']=='READY_FOR_SEARCH'}
        if after==before:break
        executor.routes=routes;executor.expected=context['expected']
        O.apply_published(context['candidates'],routes)
        result=(optimizer or O.optimize)(root,problem,context=context,methods=spec['methods'],initial=spec.get('initial','all'),
            max_new=spec['max_new_q3_per_method'],executor=executor,extra_results=extra_results,science_approved=True)
    return result


def publish_comparison_exports(completion,run,context):
    """Publish each acquired candidate's actual Q3 answer for unchanged C sync."""
    from .rpe_method_optimizer import job_outcome
    from . import rpe_q3_evidence as evidence
    run=Path(run);exports=[]
    for record in completion.state['records'].values():
        if record['status']!='READY_FOR_SEARCH':continue
        cid=record['configuration_id'];method=record['method']
        for job in sorted((run/'jobs'/method).glob('*')):
            if not(job/'OUTCOME.json').exists()or not(job/'REQUEST.json').exists():continue
            request=read(job/'REQUEST.json');outcome,outcome_path=job_outcome(job)
            if request['configuration_id']!=cid or outcome['status']not in ('MODEL_BOUND_MEETS_ADOPTED_THRESHOLD','MODEL_BOUND_EXCEEDS_ADOPTED_THRESHOLD','INCONCLUSIVE'):continue
            leaf=job/job.name;result=leaf/'RESULT.json'
            if not result.exists():continue
            api=leaf/'API_RETURN.json'
            witness=leaf/evidence.WITNESS
            if not api.exists() and not witness.exists() and (leaf/evidence.CHECKPOINTS).is_file():
                # A successfully validated job whose retained sidecars differ
                # from the result still publishes its actual worker API bytes.
                preserved_api=evidence.checkpoints(leaf)['API_RETURN.json']
                with api.open('xb') as stream:
                    stream.write(preserved_api)
            field, artifact = ('api',api) if api.is_file() else ('compact_evidence',witness)
            if not artifact.is_file():raise ValueError('Published Q3 evidence is missing for '+job.name)
            raw=publish([job],'Publish automated candidate Q3 raw and individual receipts')
            d=completion.directory/'comparisons'/method/job.name;d.mkdir(parents=True,exist_ok=True)
            req=dict(configuration=record['intake']['configuration'],case_inputs=dict(commit=raw,path=rel(job/'CASE_INPUTS.json')),
                result=dict(commit=raw,path=rel(result)),outcome=dict(commit=raw,path=rel(outcome_path)),
                quote=record['quote'],comparison_label=method+'_AUTO_'+cid[:12]+'_'+job.name)
            req[field]=dict(commit=raw,path=rel(artifact))
            inp=d/'EXPORT_REQUEST.json';put(inp,req);script=str(ROOT/'scripts/export_pr_candidate_comparison.py')
            completion.call([completion.path("NATIVE"),'-B',script,'prices','--request',str(inp),'--output',str(d/'AXIS_PRICES.json')],d,'EXPORT_PRICES')
            pc=publish([d],'Bind automated candidate 26 axis prices for C')
            completion.call([completion.path("NATIVE"),'-B',script,'inputs','--request',str(inp),'--prices',json.dumps(dict(commit=pc,path=rel(d/'AXIS_PRICES.json'))),'--output',str(d/'INPUTS.json')],d,'EXPORT_INPUTS')
            ic=publish([d],'Fix automated candidate cost/Q3 consumer inputs')
            completion.call([completion.path("NATIVE"),'-B',script,'join','--inputs',json.dumps(dict(commit=ic,path=rel(d/'INPUTS.json'))),'--output-directory',str(d)],d,'EXPORT_JOIN')
            jc=publish([d],'Publish automated PR comparison through existing C schema')
            check=d/'C_SYNC_CHECK.json'
            completion.call([completion.path("NATIVE"),'-B',str(ROOT/'scripts/check_pr_candidate_c_sync.py'),'--join',jc+':'+rel(d/'C_RESULT_JOIN.json'),'--comparison-only','--output',str(check)],d,'C_READ_SYNC_CHECK',check)
            exports.append(dict(method=method,configuration_id=cid,job=job.name,source=dict(commit=jc,path=rel(d/'C_RESULT_JOIN.json')),C_sync_check=rel(check)))
    put(completion.directory/'C_EXPORTS.json',dict(exports=exports,source=completion.source,scientific_calls_in_export=0))
    return exports
