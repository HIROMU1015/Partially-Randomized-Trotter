"""Evaluate a prepared H-chain Q3 request with the fixed scoped evaluator."""

import argparse
from collections import OrderedDict
from contextlib import ExitStack, contextmanager
from copy import deepcopy
from dataclasses import dataclass, field
from fractions import Fraction
import hashlib
import gzip
import io
import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from unittest.mock import patch


KIND = "hchain_scoped_q3"
RISK_COMMIT = "cbc471c913072de45c25a0ed22d51dff8a9b7034"
METHOD_LABELS = {"FULL_PF": "Full PF", "TRUNCATED_PF": "B0I", "PR_DF": "PR-DF"}
METHODS = {"Full PF": "deterministic", "B0I": "deterministic", "PR-DF": "ideal_finite_RTE_law"}
EPSILON = "0.00159360010199040"


def load_q3_helper(name):
    path = Path(__file__).resolve().parents[1] / 'src' / 'trottertracks' / (name + '.py')
    spec = importlib.util.spec_from_file_location('_hchain_' + name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


EVALUATION = load_q3_helper('rpe_q3_evaluation')
INPUTS = load_q3_helper('rpe_preparation_artifacts')


def read(path):
    return json.loads(path.read_bytes())


def write(path, record, *, compact=False):
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
        pending = Path(stream.name)
        try:
            formatting = dict(separators=(",", ":")) if compact else dict(indent=2)
            json.dump(record, stream, allow_nan=False, **formatting)
            stream.write("\n")
            stream.close()
            os.link(pending, path)
        finally:
            pending.unlink(missing_ok=True)


def write_compressed_proof(path, proof):
    """Write the exact compact JSON stream directly into gzip, never a raw duplicate."""
    with tempfile.NamedTemporaryFile(mode='wb',dir=path.parent,delete=False) as stream:
        pending=Path(stream.name)
        try:
            with gzip.GzipFile(fileobj=stream,mode='wb',filename='',mtime=0,compresslevel=3) as compressed:
                with io.TextIOWrapper(compressed,encoding='utf-8') as output:
                    json.dump(proof,output,allow_nan=False,separators=(',',':'))
                    output.write('\n')
            stream.flush();os.fsync(stream.fileno())
            os.link(pending,path)
        finally:
            pending.unlink(missing_ok=True)


ZSTD_PROOF_LEVEL = 3


def write_zstd_proof(path, proof):
    """Write the exact compact JSON stream as one Zstandard frame, never a raw duplicate.

    The transfer digest covers these stored bytes; the proof is not re-encoded later.
    """
    raw = (json.dumps(proof, allow_nan=False, separators=(',', ':')) + '\n').encode()
    compressed = subprocess.run(['zstd', '-q', '-c', f'-{ZSTD_PROOF_LEVEL}'], input=raw,
                                stdout=subprocess.PIPE, check=True, timeout=600).stdout
    if decode_zstd(compressed) != raw:
        raise ValueError('Compressed H-chain proof does not reproduce its JSON')
    with tempfile.NamedTemporaryFile(mode='wb', dir=path.parent, delete=False) as stream:
        pending = Path(stream.name)
        try:
            stream.write(compressed)
            stream.flush(); os.fsync(stream.fileno())
            os.link(pending, path)
        finally:
            pending.unlink(missing_ok=True)


def decode_zstd(data):
    return subprocess.run(['zstd', '-q', '-d', '-c'], input=data, stdout=subprocess.PIPE,
                          check=True, timeout=600).stdout


# HEXZ proofs (rpe_hexz SCHEMA 'RPE_HEXZ_V1', 2026-12-10): the compact JSON
# with long decimal runs in hexadecimal, one Zstandard frame. Readers of this
# file therefore know 'RPE_HEXZ_V1'.
HEXZ_PROOF_STORAGE = 'HEXZ_JSON_V1'


def hexz_codec():
    # Loaded from this adapter's own root like the other Q3 helpers, and only
    # for a HEXZ proof, so an older root without the codec keeps working.
    return load_q3_helper('rpe_hexz')


def proof_bytes(proof):
    return (json.dumps(proof, allow_nan=False, separators=(',', ':')) + '\n').encode()


def write_hexz_proof(path, proof):
    """Write the exact compact JSON stream as one HEXZ frame, never a raw duplicate.

    As for ZSTD_JSON_V1, the transfer digest covers these stored bytes.
    """
    hexz_codec().write_file(path, proof_bytes(proof))


def read_proof(path):
    if path.suffix=='.hexz':
        return json.loads(hexz_codec().read_file(path))
    if path.suffix=='.gz':
        with gzip.open(path,'rt',encoding='utf-8') as stream:
            return json.load(stream)
    if path.suffix=='.zst':
        return json.loads(decode_zstd(path.read_bytes()))
    return read(path)


PROOF_NAMES = {None: 'HCHAIN_RESULT.json', 'GZIP_JSON_V1': 'HCHAIN_RESULT.json.gz',
               'ZSTD_JSON_V1': 'HCHAIN_RESULT.json.zst', HEXZ_PROOF_STORAGE: 'HCHAIN_RESULT.json.hexz'}


def check_registered_prices(registry, signal_sha, compiler, method, M):
    labels = set(registry["methods"])
    if (registry["signal_packet_sha256"] != signal_sha or registry["compiler"] != compiler
            or method not in labels or not labels <= set(METHODS)):
        raise ValueError("Registered prices are for a different signal packet or compiler")
    expected = [(m, axis) for m in range(M + 1) for axis in ("X", "Y")]
    entry = registry["methods"][method]
    axes = entry["axes"]
    if [(row["m"], row["axis"]) for row in axes] != expected:
        raise ValueError(f"{method} requires all registered physical-axis prices in X/Y round order")
    for row in axes:
        price = exact_price(row["unit_price_RZ"])
        if price <= 0 or not row.get("price_evidence") or row.get("status") != "ADMITTED":
            raise ValueError(f"{method} has prices without accepted evidence")
    return entry


def exact_price(value):
    if isinstance(value, dict):
        return Fraction(value["numerator"], value["denominator"])
    return Fraction(value)


def declared_provider_contract(binding, contract):
    """Optional fixed PLAN metadata; the historical H6/H8 route stays unchanged."""
    if contract is None:return None
    required={'system','rank','packages'}
    optional={'openblas_coretype','provider_directory','entry_module','worker_module','priority_function',
              'startup_source_files','startup_asset_files','signal_phase_cache_policy','saved_preparation_export','startup_prefixes',
              'startup_imports', 'pr_df_taylor_orders',
              *EVALUATION.EXPLORATORY_SIGNAL_RECIPES, 'h4_signal_request_index', 'h4_scoped_pr_df_requests',
              'horizon_risk_source'}
    if not isinstance(contract,dict) or not required<=contract.keys() or set(contract)-required-optional:
        raise ValueError('H-chain provider contract must declare system, rank and runtime packages')
    if (not isinstance(contract['system'],str) or not contract['system']
            or type(contract['rank']) is not int or contract['rank']<1
            or (contract['system'],contract['rank'])!=(binding.get('system'),binding.get('rank'))):
        raise ValueError('H-chain provider contract differs from the fixed binding')
    packages=contract['packages']
    if (not isinstance(packages,dict) or not {'qiskit','numpy'}<=packages.keys()
            or any(not isinstance(k,str) or not k or not isinstance(v,str) or not v for k,v in packages.items())):
        raise ValueError('H-chain provider runtime package versions must be fixed')
    from pathlib import PurePosixPath
    result=dict(system=contract['system'],rank=contract['rank'],packages=dict(packages))
    for key in optional & contract.keys():
        value=contract[key]
        if key=='openblas_coretype':
            from trottertracks.rpe_preparation_worker import valid_openblas_core
            if not valid_openblas_core(value,value):raise ValueError('Invalid fixed OpenBLAS core')
        if key in ('entry_module','worker_module','priority_function') and (not isinstance(value,str) or not value.isidentifier()):
            raise ValueError('Invalid provider entry name')
        if key in ('provider_directory','startup_source_files','startup_asset_files'):
            paths=[value] if key=='provider_directory' else value
            if not isinstance(paths,list) or any(not isinstance(path,str) or not path or PurePosixPath(path).is_absolute()
                  or '..' in PurePosixPath(path).parts for path in paths):
                raise ValueError('Invalid provider startup path')
        if key=='startup_prefixes' and type(value) is not bool:raise ValueError('Invalid prefix-scoped startup declaration')
        if key == 'startup_imports' and (not isinstance(value, list) or not value or any(
                not isinstance(name, str) or not all(part.isidentifier() for part in name.split('.')) for name in value)):
            raise ValueError('Invalid fixed provider startup imports')
        if key == 'pr_df_taylor_orders':
            EVALUATION.provider_taylor_orders(contract)
        if key in EVALUATION.EXPLORATORY_SIGNAL_RECIPES:
            if binding['system'] != 'H4' or value != EVALUATION.EXPLORATORY_SIGNAL_RECIPES[key]:
                raise ValueError('Unsupported scoped H4 signal recipe')
        if key == 'h4_signal_request_index':
            if (contract.get('pr_df_signal_recipe') != EVALUATION.EXPLORATORY_RAW_RECIPE
                    or not isinstance(value, str) or not value or PurePosixPath(value).name != value
                    or value in ('.', '..')):
                raise ValueError('H4 signal request index must name a fixed PR-DF asset')
        if key == 'h4_scoped_pr_df_requests' and (value is not True or not contract.get('h4_signal_request_index')):
            raise ValueError('H4 scoped PR-DF requests require a fixed signal input index')
        if key == 'horizon_risk_source' and value != EVALUATION.M13_RISK:
            raise ValueError('Unsupported fixed scoped horizon risk SOURCE')
        if key=='saved_preparation_export':
            if (not isinstance(value,dict) or set(value)!={'path','key_prefix','hash_field'}
                    or any(not isinstance(v,str) or not v for v in value.values())
                    or PurePosixPath(value['path']).is_absolute() or '..' in PurePosixPath(value['path']).parts):
                raise ValueError('Invalid saved preparation export declaration')
        result[key]=value
    return result


def supported_binding(binding,contract=None):
    if contract is None:
        contract = EVALUATION.archived_provider_contract(binding)
    return declared_provider_contract(binding, contract) is not None


def prepared_route(entry, price_path, *, owner, target, binding, interpreter, view=None, provider_contract=None,
                   retained_bytes=None):
    """Pack one candidate's existing, checksummed configuration and round inputs."""
    documents = {
        "configuration": (Path(entry["configuration"]), entry["configuration_sha256"]),
        "signal_packet": (Path(entry["signal_packet"]), entry["signal_packet_sha256"]),
    }
    if price_path is not None:
        documents["registered_prices"] = (Path(price_path), None)
    bundle = {}
    for name, (path, expected) in documents.items():
        raw = retained_bytes[name] if retained_bytes is not None and name in retained_bytes else path.read_bytes()
        checksum = hashlib.sha256(raw).hexdigest()
        if expected is not None and checksum != expected:
            raise ValueError(f"Prepared {name} bytes changed")
        bundle[name] = dict(json=raw.decode("utf-8"), sha256=checksum)
    cid = entry["configuration_id"]
    route = dict(kind=KIND, interpreter=interpreter, view_commit=RISK_COMMIT,
                 scope_owner=owner, target_energy=target, binding=binding,
                 configuration_ids=[cid], configurations={cid: bundle})
    if price_path is None:
        route['price_independent'] = True
    if provider_contract is not None:
        route['provider_contract']=declared_provider_contract(binding,provider_contract)
    M = json.loads(bundle['configuration']['json'])['spec']['M']
    if not EVALUATION.scoped_horizon(M, provider_contract or {}):
        raise ValueError('Scoped Q3 horizon requires matching fixed evaluator support')
    if M == 13:
        route['horizon_risk_source'] = dict(EVALUATION.M13_RISK)
    if view is not None:
        route["view"] = str(view)
    return route


def prepared_case(provider, directory, plan, case, models, *, interpreter, view=None,
                  common_prices=False, nonpositive=None, matched_recovery=None):
    """Build a shared Q3 route from the scoped provider's accepted prices/signals."""
    if 'M' in case and case['M'] != plan['scope']['M']:
        plan = dict(plan, scope=dict(plan['scope'], M=case['M']))
    if common_prices:
        from trottertracks.rpe_hchain_prices import price_axes, register_prices

        registered = directory/'cases'/case['id']/'REGISTERED_PRICES.json'
        label = METHOD_LABELS[case['method']]
        previous_axes = provider.read(registered)['methods'][label]['axes'] if registered.is_file() else ()
        axes = price_axes(provider, directory, case, models, plan=plan, nonpositive=nonpositive,
                          matched_recovery=matched_recovery, registered_axes=previous_axes)
        entry = prepared_signal_inputs(provider, directory, plan, case)
        price_path = register_prices(provider, plan, label, entry, axes)
    else:
        axes, entry, price_path = provider.candidate_inputs(directory, plan, case, models)
    route = prepared_route(entry, price_path, owner=plan["owner"], target=plan["target"],
                           binding=plan["binding"], interpreter=interpreter, view=view,
                           provider_contract=plan.get("provider_contract"))
    if not common_prices and plan.get('terminal_shot_floor') is True:
        terminal = case['rounds'][-1]
        raw = provider.read(directory/'signals'/(terminal['id']+'.json'))['signal']['raw']
        set_terminal_shot_minimum(entry, terminal['m'], float(exact_price(plan['scope']['h'])), raw)
    return axes, entry, route


class ScopedSignalInputCache:
    """Reuse decoded receipts shared by candidates in one readiness scan."""

    def __init__(self, provider):
        self.provider = provider
        self.entries = OrderedDict()
        self.bindings = {}
        self.size = 0
        self.hits = 0
        self.published_paths = None

    @contextmanager
    def published_scan(self):
        """Check each shared receipt once while scanning one immutable publication."""
        self.published_paths = set()
        try:
            yield
        finally:
            self.published_paths = None

    def read(self, path):
        previous = self.entries.get(path)
        if previous is not None and self.published_paths is not None and path in self.published_paths:
            self.entries.move_to_end(path)
            self.hits += 1
            return previous[1]
        identify = INPUTS.ArtifactCache._identity
        try:
            identity = identify(path)
        except ValueError:
            return self.provider.read(path)  # A legacy reference may be a symlink.
        if previous is not None and previous[0] == identity:
            if self.published_paths is not None:
                self.published_paths.add(path)
            self.entries.move_to_end(path)
            self.hits += 1
            return previous[1]
        receipt = self.provider.read(path)
        if identify(path) != identity:
            raise ValueError('Scoped signal receipt changed during verification')
        if previous is not None:
            del self.entries[path]
            self.size -= previous[0][2]
        size = identity[2]
        limit = 64 * 1024**2
        if size <= limit:
            while self.size + size > limit or len(self.entries) >= 32768:
                _, (old, _, _) = self.entries.popitem(last=False)
                self.size -= old[2]
            self.entries[path] = (identity, receipt, None)
            self.size += size
            if self.published_paths is not None:
                self.published_paths.add(path)
        return receipt

    def verified(self, path, cell, owner, contract, method):
        raw = self.read(path)
        entry = self.entries.get(path)
        binding = self.bindings.get(method)
        if binding != (owner, contract):
            self.bindings[method] = binding = (owner, deepcopy(contract))
        if entry is not None and entry[1] is raw and (saved := entry[2]) is not None:
            if saved[0] is binding and raw['candidate'] == cell:
                return raw, saved[1], saved[2]
        provenance, closure = verify_signal_input(raw, cell, owner, contract, method)
        if entry is not None and entry[1] is raw:
            self.entries[path] = (*entry[:2], (binding, provenance, closure))
        return raw, provenance, closure


def verify_signal_input(raw, cell, owner, contract, method):
    from trottertracks.rpe_df_closure_screening import recorded_closure
    from trottertracks.rpe_h4_raw_inputs import q3_signal_provenance

    if raw['owner'] != owner:
        raise ValueError('Scoped signal belongs to a different physical schedule')
    EVALUATION.validate_prepared_signal(raw, cell)
    provenance = q3_signal_provenance(raw, cell, contract, method)
    closure = recorded_closure(raw) if method == 'PR_DF' else None
    if closure is not None and closure['status'] not in ('UNMEASURED', 'WITHIN_STRICT_TOLERANCE'):
        raise ValueError('Scoped Q3 requires a provider-bound allowance for a non-strict closure')
    return provenance, closure


def prepared_signals(provider, run, plan, case, *, interpreter, signal_cache=None):
    """Publish the fixed signal receipt independently of price preparation."""
    documents = {}
    entry = prepared_signal_inputs(provider, run, plan, case, signal_cache=signal_cache, retained_bytes=documents)
    route = prepared_route(entry, None, owner=plan['owner'], target=plan['target'], binding=plan['binding'],
                           interpreter=interpreter, provider_contract=plan.get('provider_contract'),
                           retained_bytes=documents)
    return entry, route


def prepared_signal_inputs(provider, run, plan, case, *, signal_cache=None, retained_bytes=None):
    from trottertracks.rpe_method_optimizer import enc

    cid, method = case['id'], case['method']
    horizon = case.get('M', plan['scope']['M'])
    provider_contract = declared_provider_contract(plan['binding'], plan.get('provider_contract')) or {}
    h = float(exact_price(plan['scope']['h']))
    signals, rounds, closure = [], [], {}
    for cell in case['rounds']:
        path = run / 'signals' / (cell['id'] + '.json')
        if signal_cache is None:
            raw = provider.read(path)
            provenance, round_closure = verify_signal_input(raw, cell, plan['owner'], provider_contract, method)
        else:
            raw, provenance, round_closure = signal_cache.verified(path, cell, plan['owner'], provider_contract, method)
        if round_closure is not None:
            closure[str(cell['m'])] = round_closure
        signal_row = dict(m=cell['m'], candidate=cell, signal=raw['signal'])
        if (diagnostics := raw.get('signal_diagnostics')) and diagnostics.get('head_unitarity_exceeds_tolerance'):
            signal_row['signal_diagnostics'] = diagnostics
        signal_row.update(provenance)
        signals.append(signal_row)
        rounds.append(dict(m=cell['m'], q_PF=cell['q'], R_outer=cell['R_outer'],
                           actual_delta_pf=cell['actual_step']))
    if [row['m'] for row in rounds] != list(range(horizon + 1)):
        raise ValueError('Scoped Q3 requires all requested rounds')
    folder = run / 'cases' / cid
    folder.mkdir(parents=True, exist_ok=True)
    config, packet = folder / 'CONFIGURATION.json', folder / 'SIGNALS.json'
    width = Fraction(h) * exact_price(case['width_over_h'])
    width = min(width, exact_price(plan['scope'].get('requested_step_cap', width)))
    evaluation = dict(binding=plan['binding'], M=horizon, formula=case['formula'], L_D=case['prefix'],
                      h=enc(Fraction(h)), delta_pf=enc(width))
    configuration = dict(id=cid, spec=evaluation, rounds=rounds)
    signal_packet = dict(status='SIGNAL_PACKETS_READY', target=plan['target'], h=h, M=horizon,
                         compiler=plan['compiler'], run_id=plan['owner'], scope_owner=plan['owner'],
                         methods={METHOD_LABELS[method]: signals})
    entry = dict(configuration_id=cid)
    for name, path, record in (('configuration', config, configuration), ('signal_packet', packet, signal_packet)):
        if retained_bytes is None:
            provider.retain(path, record)
            checksum = provider.sha(path)
        else:
            try:
                raw = path.read_bytes()
            except FileNotFoundError:
                provider.retain(path, record)
                raw = path.read_bytes()
            if json.loads(raw) != record:
                raise ValueError(f'Frozen H-chain input changed: {path.name}')
            retained_bytes[name] = raw
            checksum = hashlib.sha256(raw).hexdigest()
        entry[name] = str(path)
        entry[name + '_sha256'] = checksum
    if closure:
        entry['signal_closure'] = closure
    if plan.get('terminal_shot_floor') is True:
        set_terminal_shot_minimum(entry, horizon, h, signals[-1]['signal']['raw'])
    return entry


def set_terminal_shot_minimum(entry, M, h, raw):
    minimum = EVALUATION.terminal_shot_minimum(M, h, EPSILON, raw)
    if minimum > 1:
        entry['terminal_shot_minimum'] = minimum


def same_prepared_inputs(cid, left, right):
    if (left.get('horizon_risk_source') != right.get('horizon_risk_source')
            or any((left.get('provider_contract') or {}).get(field) != (right.get('provider_contract') or {}).get(field)
                   for field in EVALUATION.EXPLORATORY_SIGNAL_RECIPES)):
        return False
    current, previous = (route['configurations'][cid] for route in (left, right))
    # A validated price registry does not alter the scientific inputs.
    names = ('configuration', 'signal_packet') if any(
        route.get('price_independent') is True for route in (left, right)) else current.keys() | previous.keys()
    return all(name in current and name in previous and current[name]['sha256'] == previous[name]['sha256']
               for name in names)


def install_history_route(cid, method, route, locator, row, routes, expected):
    from trottertracks.rpe_method_optimizer import frac

    bundle = route['configurations'][cid]
    selected = dict(route, interpreter=sys.executable, configuration_ids=[cid], configurations={cid: bundle})
    selected.pop('view', None)
    row.update(ready=True, needs=[], signal_source=locator)
    if method == 'PR_DF' and (route.get('provider_contract') or {}).get('pr_df_signal_recipe') == EVALUATION.EXPLORATORY_RAW_RECIPE:
        from trottertracks.rpe_df_closure_screening import closure_observation
        row['signal_closure'] = {str(m): closure_observation() for m in range(row['M']+1)}
    if route.get('price_independent') is True:
        row.update(prices=None, price_status='WAITING_FOR_SCOPED_EXPLORATORY_PRICE')
    else:
        registry = json.loads(bundle['registered_prices']['json'])
        axes = registry['methods'][METHOD_LABELS[method]]['axes']
        row.update(prices=[frac(axis['unit_price_RZ']) for axis in axes], price_axes=axes,
                   price_status='SOURCE_BOUND_HCHAIN_PRICES')
    expected[cid] = dict(M=row['M'], signal_source=locator)
    routes[method].append(selected)
    return selected


def verified_input_document(name, sha, raw):
    if hashlib.sha256(raw).hexdigest() != sha:
        raise ValueError(f"Prepared {name} bytes differ from the Q3 assignment")
    return json.loads(raw)


@dataclass(slots=True)
class _VerifiedQ3Input:
    text: str
    document: object
    size: int
    files: set = field(default_factory=set)


class Q3HistoryInputCache:
    """Reuse checked Q3 inputs during one history import."""

    def __init__(self):
        self._entries = OrderedDict()
        self._size = 0

    def _document(self, name, sha, text, raw=None):
        previous = self._entries.get(sha)
        if previous is not None and text == previous.text:
            self._entries.move_to_end(sha)
            return previous
        if raw is None:
            raw = text.encode("utf-8")
        document = verified_input_document(name, sha, raw)
        size = len(raw)
        entry = _VerifiedQ3Input(text, document, size)
        limit = 32 * 1024**2
        if previous is None and size <= limit:
            while len(self._entries) >= 256 or self._size + size > limit:
                _, discarded = self._entries.popitem(last=False)
                self._size -= discarded.size
            self._entries[sha] = entry
            self._size += size
        return entry

    def inline(self, name, item):
        return self._document(name, item["sha256"], item["json"]).document

    def cas(self, root, name, item):
        from trottertracks.rpe_preparation_artifacts import ArtifactCache, artifact_hash

        if set(item) != {"sha256"}:
            raise ValueError("Invalid H-chain CAS reference")
        sha = artifact_hash(item["sha256"])
        path = root / sha[:2] / sha
        identity = ArtifactCache._identity(path)
        # Coarse timestamps can alias multiple writes to a recently touched file.
        stable = time.time_ns() - max(identity[-2:]) >= 1_000_000_000
        entry = self._entries.get(sha)
        if not stable or entry is None or identity not in entry.files:
            raw = path.read_bytes()
            if ArtifactCache._identity(path) != identity:
                raise ValueError("H-chain CAS input changed during verification")
            entry = self._document(name, sha, raw.decode("utf-8"), raw)
            if stable:
                entry.files.add(identity)
        else:
            self._entries.move_to_end(sha)
        return dict(sha256=sha, json=entry.text), entry.document


def request_inputs(request, *, expected_compiler=None, read_inline_input=None):
    route = request["route"]
    if route["kind"] != KIND or route["view_commit"] != RISK_COMMIT:
        raise ValueError("Wrong scoped Q3 route or risk source")
    cid = request["configuration_id"]
    bundle = route["configurations"][cid]
    documents = {}
    storage = route.get("input_storage")
    if storage not in (None, "HCHAIN_Q3_CAS_V1"):
        raise ValueError("Unknown H-chain input storage")
    if set(bundle) != set(INPUTS.hchain_q3_input_names(route)):
        raise ValueError("Incomplete H-chain prepared inputs")
    for name, item in bundle.items():
        sha = item["sha256"]
        if storage == "HCHAIN_Q3_CAS_V1":
            if set(item) != {"sha256"} or len(sha) != 64 or any(c not in "0123456789abcdef" for c in sha):
                raise ValueError("Invalid H-chain CAS reference")
            raw = (Path(request["hchain_input_cache"]) / sha[:2] / sha).read_bytes()
        elif read_inline_input is not None:
            documents[name] = read_inline_input(name, item)
            continue
        else:
            raw = item["json"].encode("utf-8")
        documents[name] = verified_input_document(name, sha, raw)
    config, signals = documents["configuration"], documents["signal_packet"]
    price_independent = route.get('price_independent') is True
    name = METHOD_LABELS[request["method"]]
    M, h, target = signals["M"], signals["h"], signals["target"]
    if expected_compiler is not None and signals["compiler"] != expected_compiler:
        raise ValueError("Scoped Q3 compiler differs from the current price contract")
    binding = config["spec"]["binding"]
    owner = route["scope_owner"]
    if (not EVALUATION.scoped_horizon(M, route.get('provider_contract') or {})
            or not 0 < h < math.inf or not math.isfinite(target)
            or target != route["target_energy"] or binding != route["binding"]
            or not supported_binding(binding,route.get("provider_contract"))
            or signals["status"] != "SIGNAL_PACKETS_READY" or signals["scope_owner"] != owner
            or signals["run_id"] != owner or config["id"] != cid or config["spec"]["M"] != M
            or request["expected"]["configuration_id"] != cid
            or request["expected"].get("M", M) != M or request.get("origin", {}).get("M", M) != M):
        raise ValueError("Scoped Q3 inputs disagree on the candidate, binding or evaluation horizon")
    risk_source = route.get('horizon_risk_source')
    if (M == 13 and (risk_source != EVALUATION.M13_RISK or route.get('horizon_projection'))
            or M <= 12 and 'horizon_risk_source' in route):
        raise ValueError('Scoped Q3 request differs from the fixed horizon risk SOURCE')
    method_rows = signals["methods"][name]
    if (EVALUATION.signal_recipe(route.get('provider_contract') or {}, request['method'])
            and any(set(row['signal']) != {'raw'} for row in method_rows)):
        raise ValueError('H4 exploratory Q3 packet must contain raw-only means')
    if [row["m"] for row in method_rows] != list(range(M + 1)):
        raise ValueError("Scoped Q3 requires all requested rounds")
    validated_rows = []
    for config_round, row in zip(config["rounds"], method_rows, strict=True):
        candidate = row.get("candidate")
        raw = validate_raw_mean(row['signal']['raw'])
        if (row["m"] != config_round["m"] or candidate is not None
                and (candidate["q"] != config_round["q_PF"] or candidate["R_outer"] != config_round["R_outer"]
                     or candidate["formula"] != config["spec"]["formula"]
                     or candidate["prefix"] != config["spec"]["L_D"])):
            raise ValueError("Signal schedule differs from the canonical candidate")
        if price_independent and (candidate is None or candidate['m'] != row['m']
                or candidate['actual_step'] != config_round['actual_delta_pf']):
            raise ValueError('Signal round or physical step differs from the canonical candidate')
        validated_rows.append(row if raw is row['signal']['raw'] else dict(row, signal=dict(row['signal'], raw=raw)))
    shots = request["N_X"]
    if len(shots) != M + 1 or shots != request["N_Y"] or any(type(n) is not int or n <= 0 for n in shots):
        raise ValueError("The scoped evaluator requires a positive symmetric allocation")
    signal_sha = bundle["signal_packet"]["sha256"]
    if price_independent:
        if request['cost'] is not None or exact_price(config['spec']['h']) != Fraction(h):
            raise ValueError('Price-independent Q3 request differs from its signal contract')
    else:
        validate_request_price(request, bundle, config, signals, documents['registered_prices'], name, M)
    source = dict(view_commit=RISK_COMMIT, source_job=owner, signal_packet_sha256=signal_sha,
                  configuration_id=cid, evaluator="rpe_total_risk", route=KIND)
    if risk_source is not None:
        source['horizon_risk_source'] = risk_source
    identity = dict(configuration_id=cid, M=M, contract_matches=True,
                    allocation=[dict(m=m, N_X=n, N_Y=n) for m, n in enumerate(shots)])
    return name, validated_rows, shots, h, target, source, identity


def validate_raw_mean(mean):
    return EVALUATION.bounded_raw_mean(mean)


def validate_request_price(request, bundle, config, signals, registry, method, horizon):
    price = check_registered_prices(registry, bundle['signal_packet']['sha256'], signals['compiler'], method, horizon)
    if (price['configuration_id'] != request['configuration_id']
            or price['configuration_sha256'] != bundle['configuration']['sha256']):
        raise ValueError('Registered prices belong to a different configuration')
    for row in price['axes']:
        if row['kind'] == 'CONDITIONAL_STEP_TRANSFER_PRICE':
            raise ValueError('Scoped Q3 requires a model calibrated at the physical step')
        if row['kind'] == 'CONDITIONAL_COMPILED_PRICE_MODEL':
            step = config['rounds'][row['m']]['actual_delta_pf']
            evidence = row['price_evidence']
            if evidence.get('calibration_step') != step or evidence.get('target_step') != step:
                raise ValueError('Price calibration differs from the physical step')
    cost = sum(request['N_X'][row['m']] * exact_price(row['unit_price_RZ']) for row in price['axes'])
    if cost != exact_price(request['cost']):
        raise ValueError('Registered prices do not reproduce the Q3 request cost')


@contextmanager
def reuse_round_tables(risk, horizon_bound=None):
    """Share exact count tables for the lifetime of one Q3 allocation."""
    build_table = risk.round_distribution
    tables = {}
    counts = {"built": 0, "reused": 0}

    def round_distribution(row, *, h, target_energy, radius, probability_rule, maximum_outcomes):
        raw = row["raw"]
        key = (row["m"], float(raw["real"]).hex(), float(raw["imag"]).hex(), row["N_X"], row["N_Y"],
               float(h).hex(), float(target_energy).hex(), float(radius).hex(), probability_rule, maximum_outcomes)
        if key not in tables:
            tables[key] = build_table(
                row, h=h, target_energy=target_energy, radius=radius, probability_rule=probability_rule,
                maximum_outcomes=maximum_outcomes,
            )
            counts["built"] += 1
        else:
            counts["reused"] += 1
        return tables[key]

    with ExitStack() as stack:
        stack.enter_context(patch.object(risk, "round_distribution", round_distribution))
        if horizon_bound is not None:
            stack.enter_context(patch.dict(horizon_bound.__globals__, round_distribution=round_distribution))
        yield counts


def compute(job, *, horizon_bound=None):
    # Scoped Q3 evaluator from 9aa6d186b452, scripts/h6_fixed_run/q3-pilot/run_q3.py.
    name, rows, shots, source, workers, h, target = job
    from trottertracks import rpe_deterministic_risk as D, rpe_total_risk as R
    from trottertracks.rpe_total_dp_parallel import installed

    start = time.monotonic()
    law = METHODS[name]
    h_exact = Fraction(h)
    threshold = Fraction(EPSILON) ** 2
    loss_cap, _ = R.loss_range(h_exact, target)
    entry = dict(
        prepared=dict(M=len(rows) - 1, h=D.a.exact_value(h_exact), decoder=D.S.DECODER,
                      input_complete=True, physical_qualification_complete=False,
                      rows=[dict(m=r["m"], mean=dict(raw=r["signal"]["raw"]),
                                 shots=dict(N_X=n, N_Y=n), law_binding=dict(definition=dict(model=law)))
                            for r, n in zip(rows, shots, strict=True)]),
        statistical_contract=dict(allow_conditional_unqualified=True,
            simulation_policy=dict(kind=D.S.IID, source=source, target_law=law),
            summary_options=dict(unresolved_loss=dict(kind="BOUNDED_INTERVAL", lower=0,
                                                       upper=D.a.exact_value(loss_cap), source=source))),
        evaluation_target=dict(energy_ha=target),
    )
    cells = [(n + 1) ** 2 for n in shots]
    frontier = 8192
    options = dict(estimator=R.T.ESTIMATOR, probability_rule=D.EXACT_AFFINE,
        phase_radii=[1.] * len(shots), maximum_round_outcomes=max(cells),
        maximum_verification_pairs=max(1, sum(a * b for a, b in zip(cells, cells[1:]))),
        model_loss_contract=dict(adopted=True, source=source, scope="H6_FIXED_ALLOCATION_DIAGNOSTIC"),
        total_state_refinement=dict(source=source, maximum_frontier_states=frontier,
                                    maximum_transition_pairs=cells[0] + frontier * sum(cells[1:])),
        q3_limit=dict(MSE_upper=D.a.exact_value(threshold), scope="MODEL_MSE_FILTER_ONLY", source=source),
    )
    print(f"Q3_START {name}: {workers} children available", flush=True)
    helper = Path(__file__).resolve().parents[1] / 'src/trottertracks/rpe_q3_round_tables.py'
    spec = importlib.util.spec_from_file_location('_hchain_q3_round_tables', helper)
    acceleration = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(acceleration)
    with reuse_round_tables(D, horizon_bound) as tables:
        with acceleration.parallel_good_transitions(D, workers, horizon_bound) as enabled:
            print(f"Q3_PARTIAL_START parallel_closure={enabled}", flush=True)
            partial = (horizon_bound or D._bound)(entry, options)
        print(f"Q3_PARTIAL_END elapsed={time.monotonic()-start:.1f}s", flush=True)
        with installed(workers=workers) as engine:
            total = R._total(entry, partial, options)
            timing = engine.observations
    lower = total.get("MSE_lower")
    upper = total.get("MSE_upper")
    if lower is None or upper is None:
        status = "UNKNOWN"
    elif D.a.exact_scalar(upper) <= threshold:
        status = "MODEL_BOUND_MEETS_ADOPTED_THRESHOLD"
    elif D.a.exact_scalar(lower) > threshold:
        status = "MODEL_BOUND_EXCEEDS_ADOPTED_THRESHOLD"
    else:
        status = "INCONCLUSIVE"
    elapsed = time.monotonic() - start
    print(f"Q3_END {name}: {status} in {elapsed:.1f}s", flush=True)
    return dict(method=name, law=law, status=status, MSE_lower=lower, MSE_upper=upper,
                result=total, partial=partial, engine_observations=timing, round_tables=tables, wall_seconds=elapsed)


def outcome(request, proof):
    result = proof["result"]
    status, lower, upper = (result[key] for key in ("status", "MSE_lower", "MSE_upper"))
    if lower is None or upper is None:
        wanted = "UNKNOWN"
    else:
        lower_value, upper_value = exact_price(lower), exact_price(upper)
        threshold = Fraction(EPSILON) ** 2
        if not 0 <= lower_value <= upper_value:
            raise ValueError("Invalid scoped Q3 MSE bounds")
        if upper_value <= threshold:
            wanted = "MODEL_BOUND_MEETS_ADOPTED_THRESHOLD"
        elif lower_value > threshold:
            wanted = "MODEL_BOUND_EXCEEDS_ADOPTED_THRESHOLD"
        else:
            wanted = "INCONCLUSIVE"
    if status != wanted:
        raise ValueError("Scoped Q3 verdict differs from the fixed MSE threshold")
    result_meta = {}
    if evaluation_policy := proof.get('source', {}).get('q3_evaluation_policy'):
        result_meta.update(q3_evaluation_policy=evaluation_policy, evaluator=proof['source']['evaluator'])
    if risk_source := proof.get('source', {}).get('horizon_risk_source'):
        result_meta['horizon_risk_source'] = risk_source
    return dict(request_id=request["request_id"], route=KIND, identity=proof["identity"],
                status=status, MSE_lower=lower, MSE_upper=upper, scientific_evaluation_calls=1,
                **result_meta)


def fixed_risk_imports(request):
    view = Path(request["route"]["view"]).resolve()
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=view, text=True).strip()
    if (head != RISK_COMMIT
            or subprocess.run(["git", "diff", "--quiet", "HEAD", "--", "src"], cwd=view).returncode):
        raise ValueError("Scoped Q3 risk source differs from the fixed checkout")
    sys.path.insert(0, str(view / "src"))


def finite_support_result(kernel, name, rows, h, target, certificates=None):
    from trottertracks import rpe_deterministic_risk as D, rpe_total_risk as R

    threshold = Fraction(EPSILON) ** 2
    if certificates is None:
        certificates = kernel.evaluate_certificates(
            rows, h=h, target=target, probability_rule=D.EXACT_AFFINE, threshold=threshold, risk=D, total=R)
    cap, _ = R.loss_range(h, target)
    if any(exact_price(cert['loss_cap']) != cap for cert in certificates):
        raise ValueError('Scoped Q3 finite-support loss cap differs from the fixed input')
    report = kernel.combine(certificates, threshold, expected_rounds=len(rows))
    return dict(report, method=name, certificates=certificates)


def run(request, output, mode, *, route_views=None):
    name, rows, shots, h, target, source, identity = request_inputs(request)
    kernel = None
    risk_loaded = False
    horizon_bound = None
    if risk_source := source.get('horizon_risk_source'):
        fixed_risk_imports(request)
        risk_loaded = True
        from trottertracks import rpe_deterministic_risk as D

        views = route_views if route_views is not None else request.get('route_views', {})
        if risk_source['commit'] not in views:
            raise ValueError('Scoped M=13 requires the fixed risk view on the assigned host')
        horizon_bound = EVALUATION.fixed_m13_bound(D, views[risk_source['commit']])
    selected_policy = EVALUATION.request_policy(request)
    if selected_policy is not None:
        if request.get('origin', {}).get('kind') != 'RPE_SCALED_SHOTS_V1':
            raise ValueError('Adaptive Q3 evaluation requires scaled-shot inputs')
        raw_rows = [dict(m=row['m'], N_X=n, N_Y=n, raw=row['signal']['raw'])
                    for row, n in zip(rows, shots, strict=True)]
        candidate_kernel = load_q3_helper('rpe_large_shot_bounds')
        bounds = EVALUATION.count_bounds(raw_rows)
        large = EVALUATION.large_workload(bounds)
        supported = large and candidate_kernel.supports(raw_rows)
        if supported:
            if not risk_loaded:
                fixed_risk_imports(request)
                risk_loaded = True
            from trottertracks import rpe_deterministic_risk as D
            if candidate_kernel.supports_integer_scope(raw_rows, D, D.EXACT_AFFINE):
                kernel = candidate_kernel
        if selected_policy == EVALUATION.BOUNDED and large and kernel is None:
            reason = 'FINITE_SUPPORT_INTEGER_SCOPE_EXCEEDED' if supported else 'COUNT_ONLY_SCOPE_EXCEEDED'
            record = dict(request_id=request['request_id'], route=KIND, status='UNKNOWN', reason=reason,
                          bounds=bounds, MSE_lower=None, MSE_upper=None, identity=None,
                          scientific_evaluation_calls=0, q3_evaluation_policy=selected_policy)
            path = output / ('DRY_CHECK.json' if mode == 'dry-check' else 'OUTCOME.json')
            if mode == 'collect' and not path.is_file():
                return 3
            if path.is_file():
                if read(path) != record:
                    raise ValueError('Scoped Q3 input hold differs from its original receipt')
            else:
                write(path, record)
            return 2
        source.update(q3_evaluation_policy=selected_policy,
                      evaluator=kernel.SCHEMA if kernel else 'RPE_COUNT_DP')
    format=request.get('hchain_proof_storage')
    if format not in PROOF_NAMES:
        raise ValueError('Unknown H-chain proof storage format')
    proof_path = output / PROOF_NAMES[format]
    outcome_path = output / "OUTCOME.json"
    if mode == "collect":
        if not proof_path.is_file():
            return 3
        proof = read_proof(proof_path)
        if (proof["identity"] != identity or proof["source"] != source
                or proof["request_id"] != request["request_id"] or proof["result"]["method"] != name):
            raise ValueError("Collected Q3 result does not match its request")
        if kernel is not None:
            expected = finite_support_result(kernel, name, raw_rows, h, target, proof['result']['certificates'])
            if expected != proof['result']:
                raise ValueError('Collected scoped Q3 finite-support proof differs')
        record = outcome(request, proof)
        if outcome_path.exists():
            if read(outcome_path) != record:
                raise ValueError("Collected Q3 outcome differs from its result")
        else:
            write(outcome_path, record)
        return 2 if record["status"] == "UNKNOWN" else 0

    if not risk_loaded:
        fixed_risk_imports(request)
    if mode == "dry-check":
        from trottertracks.rpe_total_dp_parallel import Accelerator

        Accelerator(workers=1)
        if format == 'ZSTD_JSON_V1':
            # A host without the zstd tool must fail readiness, not the evaluation.
            probe = b'{"zstd":"probe"}\n'
            if decode_zstd(subprocess.run(['zstd', '-q', '-c', f'-{ZSTD_PROOF_LEVEL}'], input=probe,
                                          stdout=subprocess.PIPE, check=True, timeout=60).stdout) != probe:
                raise ValueError('The zstd tool does not reproduce an H-chain proof')
        if format == HEXZ_PROOF_STORAGE:
            # encode() itself checks that the frame decodes to the same bytes.
            probe = b'{"hexz":"probe","n":123456789012345678901234567890}\n'
            codec = hexz_codec()
            if codec.decode(codec.encode(probe)) != probe:
                raise ValueError('The HEXZ codec does not reproduce an H-chain proof')
        report = dict(status="DRY_CHECK_PASS", request_id=request['request_id'], route=KIND, mode='dry-check',
                      source=source, identity=identity, scientific_evaluation_calls=0)
        if 'q3_evaluation_policy' in source:
            report.update(q3_evaluation_policy=source['q3_evaluation_policy'], evaluator=source['evaluator'])
        write(output / "DRY_CHECK.json", report)
        return 0
    affinity = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
    workers = request.get("execution_profile", {}).get("dp_workers")
    if workers is None:
        workers = 1
    if type(workers) is not int or workers < 1:
        raise ValueError("Scoped Q3 requires a positive DP worker count")
    receipt = dict(request_id=request["request_id"], source=source, identity=identity)
    write(output / "HCHAIN_STARTED.json", receipt)
    result = (compute((name, rows, shots, source, min(workers, affinity), h, target),
                      horizon_bound=horizon_bound) if kernel is None
              else finite_support_result(kernel, name, raw_rows, h, target))
    proof = dict(receipt, result=result)
    if format:
        {'ZSTD_JSON_V1': write_zstd_proof, HEXZ_PROOF_STORAGE: write_hexz_proof}.get(
            format, write_compressed_proof)(proof_path, proof)
    else:
        write(proof_path, proof, compact=True)
    record = outcome(request, proof)
    write(outcome_path, record)
    return 2 if record["status"] == "UNKNOWN" else 0


def main():
    if hasattr(sys, "set_int_max_str_digits"):
        sys.set_int_max_str_digits(0)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=("execute", "collect", "dry-check"), required=True)
    parser.add_argument("--route-views", type=Path)
    args = parser.parse_args()
    return run(read(args.request), args.output, args.mode,
               route_views=read(args.route_views) if args.route_views else None)


if __name__ == "__main__":
    raise SystemExit(main())

