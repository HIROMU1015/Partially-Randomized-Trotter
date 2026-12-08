"""Artificial Q3 artifacts through the ordinary worker adapter and pinned validator."""
from contextlib import nullcontext, redirect_stdout
import gzip
import hashlib
import importlib.util
import io
import json
import math
import multiprocessing
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('_synthetic_compact_q3_adapter', ROOT/'scripts/run_rpe_optimizer_q3_job.py')
A = importlib.util.module_from_spec(spec)
spec.loader.exec_module(A)
E = A.EVIDENCE


@pytest.mark.parametrize('mode,system', [('dry-check', 'H2'), ('execute', 'H4'), ('collect', 'H6'), ('execute', 'H8')])
def test_fixed_scoped_adapter_bounds_only_verified_evaluation_rows(tmp_path, mode, system):
    from trottertracks.rpe_host_profiles import fixed_q3_command

    scripts = tmp_path/'scripts'
    scripts.mkdir()
    entry = scripts/'run_rpe_optimizer_q3_job.py'
    entry.write_text('raise AssertionError("Expected the scoped adapter")\n')
    scoped = scripts/'rpe_hchain_q3.py'
    scoped.write_text("""
import hashlib
import json

def validate_raw_mean(raw):
    if not all(-1 <= value <= 1 for value in raw.values()):
        raise ValueError('strict legacy bound')

def request_inputs(request):
    packet = request['packet']
    assert hashlib.sha256(packet['json'].encode()).hexdigest() == packet['sha256']
    signals = json.loads(packet['json'])
    for row in signals:
        validate_raw_mean(row['signal']['raw'])
    return 'fixture', signals, packet['sha256']

def run(request, output, mode, *, route_views=None):
    _, rows, sha = request_inputs(request)
    (output/'SEEN.json').write_text(json.dumps(dict(rows=rows, sha=sha, mode=mode, views=route_views)))
    return 0
""")
    request = tmp_path/'RESOLVED_REQUEST.json'
    views = tmp_path/'ROUTE_VIEWS.json'
    views.write_text('{"fixed":"fixed-view"}')
    output = tmp_path/'out'
    edge = math.nextafter(1., math.inf)

    def write_request(observed):
        raw = dict(real=observed, imag=-edge)
        packet = json.dumps([dict(m=0, signal=dict(raw=raw), candidate=dict(system=system))])
        sha = hashlib.sha256(packet.encode()).hexdigest()
        request.write_text(json.dumps(dict(route={'kind': 'hchain_scoped_q3'}, packet=dict(json=packet, sha256=sha))))
        return sha

    sha = write_request(edge)
    original = request.read_bytes()
    files = {str(path.relative_to(tmp_path)): hashlib.sha256(path.read_bytes()).hexdigest() for path in (entry, scoped)}
    original_command = [sys.executable, '-B', str(entry), '--request', str(request), '--mode', mode,
                        '--output', str(output), '--route-views', str(views)]
    command = fixed_q3_command(original_command, mode, dict(root=str(tmp_path), commit='a'*40, files=files),
                               transport_root=ROOT, route_kind='hchain_scoped_q3')
    assert command[3:7] == ['--fixed-adapter', 'a'*40, str(entry), '--scoped-roundoff']
    process = subprocess.run(command, capture_output=True, text=True)
    assert process.returncode == 0, process.stderr
    assert json.loads((output/'SEEN.json').read_text()) == dict(
        rows=[dict(m=0, signal=dict(raw=dict(real=1.0, imag=-1.0)), candidate=dict(system=system))],
        sha=sha, mode=mode, views={'fixed': 'fixed-view'})
    assert request.read_bytes() == original
    assert files == {str(path.relative_to(tmp_path)): hashlib.sha256(path.read_bytes()).hexdigest() for path in (entry, scoped)}
    write_request(math.nextafter(edge, math.inf))
    (output/'SEEN.json').unlink()
    process = subprocess.run(command, capture_output=True, text=True)
    assert process.returncode != 0 and 'Invalid binary64 raw measurement mean' in process.stderr
    assert not (output/'SEEN.json').exists()


@pytest.mark.parametrize('storage', ['text', 'inline-bytes', 'cas'])
def test_older_scoped_adapter_keeps_the_packet_checksum(storage):
    namespace = {}
    exec("""
import hashlib
import json
METHOD_LABELS = {'PR_DF': 'fixture'}
def request_inputs(request):
    packet = request['route']['configurations']['fixture']['signal_packet']
    raw = request['cached'] if 'json' not in packet else packet['json']
    if request['storage'] == 'inline-bytes':
        raw = raw.encode('utf-8')
    assert hashlib.sha256(raw.encode() if isinstance(raw, str) else raw).hexdigest() == packet['sha256']
    rows = json.loads(raw)['methods']['fixture']
    assert all(-1 <= value <= 1 for value in rows[0]['signal']['raw'].values())
    return rows, packet['sha256']
""", namespace)
    edge = math.nextafter(1., math.inf)
    raw = json.dumps(dict(methods={'fixture': [dict(signal=dict(raw=dict(real=edge, imag=-edge)))]}))
    sha = hashlib.sha256(raw.encode()).hexdigest()
    packet = dict(sha256=sha) if storage == 'cas' else dict(json=raw, sha256=sha)
    original = dict(packet)
    request = dict(configuration_id='fixture', method='PR_DF', storage=storage, cached=raw.encode('utf-8'),
                   route=dict(configurations={'fixture': dict(signal_packet=packet)}))
    assert A.EVALUATION.bind_scoped_roundoff(namespace)
    assert namespace['request_inputs'](request) == ([dict(signal=dict(raw=dict(real=1., imag=-1.)))], sha)
    assert packet == original
    assert namespace['json'] is json
    packet['sha256'] = '0'*64
    with pytest.raises(AssertionError):
        namespace['request_inputs'](request)


def test_prdf_intake_reuses_only_exact_canonical_binding():
    from copy import deepcopy

    calls = []
    source = dict(commit='a'*40, path='configuration.json')

    def create(root, config, *, original_source):
        calls.append((root,json.dumps(config),original_source))
        return dict(original=deepcopy(config), mapping=[1])

    bridge = SimpleNamespace(create=create)

    def metadata(case):
        config = dict(coefficient=-0.0)
        original = bridge.create(ROOT, config, original_source=case['configuration'])
        original['mapping'].append(2)
        assert bridge.create(ROOT, deepcopy(config), original_source=source)['mapping'] == [1]
        assert bridge.create(ROOT, dict(coefficient=0.0), original_source=source)['mapping'] == [1]
        bridge.create(ROOT, config, original_source=dict(source, path='different.json'))
        return original

    assert A.prdf_metadata(metadata,bridge,{'configuration':source})['mapping'] == [1,2]
    assert len(calls) == 3
    assert bridge.create is create


@pytest.mark.parametrize('explicit_binding', [True, False])
def test_pinned_prdf_entry_preserves_its_main_and_validates_the_binding(tmp_path, explicit_binding):
    entry = tmp_path/'run_rpe_optimizer_q3_job.py'
    request = tmp_path/'request.json'
    request.write_text('{"route":{"kind":"prdf_d2_common_entry"}}\n')
    entry.write_text('''
from pathlib import Path
import sys
from types import SimpleNamespace

calls = []
def create(root, config, *, original_source):
    calls.append(original_source)
    return {'config': config}

T = SimpleNamespace(create=create)

def route(view, kind):
    def metadata(case):
        initial = T.create(view, {'value': 1}, original_source=case['configuration'])
        verified = T.create(view, {'value': 1}, original_source=case['configuration'])
        assert initial == verified and initial is not verified
        return verified
    return SimpleNamespace(metadata=metadata BINDING_FIELD)

def main():
    assert sys.argv[1:] == ['--mode', 'dry-check', '--request', str(Path(__file__).with_name('request.json'))]
    checked = route(Path(__file__).parent, 'prdf_d2_common_entry')
    source = {'commit': 'a'*40, 'path': 'configuration.json'}
    assert checked.metadata({'configuration': source}) == {'config': {'value': 1}}
    return len(calls)
'''.replace(' BINDING_FIELD', ', binding=T' if explicit_binding else ''))
    with patch.object(sys, 'argv', [A.__file__]), patch.object(sys, 'path', sys.path.copy()):
        assert A.run_fixed_adapter('06c50ce3628d7ce8b98c0cd04a54eb0c749557c8', str(entry),
                                   ['--mode','dry-check','--request',str(request)]) == 1


@pytest.mark.parametrize('kind', ['pf_b_pf6', 'hchain_scoped_q3'])
def test_pbs_dispatch_keeps_q3_request_and_fixed_adapter_return_code(tmp_path, kind):
    entry = tmp_path/'run_rpe_optimizer_q3_job.py'
    entry.write_text('''
import sys
from pathlib import Path

mode, request = sys.argv[2], Path(sys.argv[4])
sys.stdout.buffer.write(request.read_bytes())
raise SystemExit({'dry-check': 0, 'execute': 2, 'collect': 3}[mode])
''')
    request = tmp_path/'REQUEST.json'
    original = ('{ "job_id": "original", "route": {"kind": "' + kind + '"} }\n').encode()
    request.write_bytes(original)
    for mode, status in (('dry-check', 0), ('execute', 2), ('collect', 3)):
        result = subprocess.run([sys.executable, '-B', A.__file__, '--fixed-adapter', 'a'*40, str(entry),
                                 '--mode', mode, '--request', str(request)], capture_output=True)
        assert (result.returncode, result.stdout, result.stderr) == (status, original, b'')
    assert request.read_bytes() == original


@pytest.mark.parametrize('mode', ['dry-check', 'execute', 'collect'])
def test_h6_fixed_adapter_reads_cas_without_rewriting_the_request(tmp_path, mode, monkeypatch):
    import runpy

    scripts = tmp_path/'scripts'
    scripts.mkdir()
    entry = scripts/'run_rpe_optimizer_q3_job.py'
    entry.write_text('raise ValueError("The original entry cannot accept CAS references")\n')
    adapter = scripts/'rpe_hchain_q3.py'
    adapter.write_text('''
import json
def run(request, output, mode):
    assert 'input_storage' not in request['route']
    (output/'SEEN.json').write_text(json.dumps([request['route']['configurations']['case'], mode]))
    if mode == 'dry-check':
        (output/'DRY_CHECK.json').write_text(json.dumps(dict(status='DRY_CHECK_PASS')))
    return 0
''')
    cache = tmp_path/'objects'
    bundle, inline = {}, {}
    for name in ('configuration', 'signal_packet', 'registered_prices'):
        raw = f'{{ "kind": "{name}" }}\n'.encode()
        sha = hashlib.sha256(raw).hexdigest()
        cached = cache/sha[:2]/sha
        cached.parent.mkdir(parents=True, exist_ok=True)
        cached.write_bytes(raw)
        bundle[name] = dict(sha256=sha)
        inline[name] = dict(sha256=sha, json=raw.decode())
    request = tmp_path/'RESOLVED_REQUEST.json'
    value = dict(configuration_id='case', hchain_input_cache=str(cache), route=dict(
        kind='hchain_scoped_q3', input_storage='HCHAIN_Q3_CAS_V1', configurations={'case':bundle}))
    original = json.dumps(value).encode()
    request.write_bytes(original)
    out = tmp_path/'out'
    args = ['--mode', mode, '--request', str(request), '--output', str(out)]
    artifacts = runpy.run_path(str(ROOT/'src/trottertracks/rpe_preparation_artifacts.py'))
    command = [sys.executable, '-B', A.__file__, '--fixed-adapter', artifacts['H6_INLINE_STORAGE_ADAPTER'],
               str(entry), *args]
    subprocess.run(command, capture_output=True, check=True)
    assert request.read_bytes() == original
    assert json.loads((out/'SEEN.json').read_text()) == [inline, mode]
    if mode == 'dry-check':
        # Exercise the official checker, including its separate fixed-worker
        # import and its subprocess invocation of the fixed adapter.
        package = tmp_path/'src/trottertracks'
        package.mkdir(parents=True)
        (package/'__init__.py').touch()
        (package/'rpe_q3_worker.py').write_text(
            'def validate_assignment(profile, assignment):\n'
            '    assert "hchain_input_cache" not in assignment["request"]\n'
            '    return dict(assignment["request"])\n')
        fixed_commit = artifacts['H6_INLINE_STORAGE_ADAPTER']
        git = tmp_path/'git'
        git.write_text('#!/bin/sh\n[ "$*" = "rev-parse HEAD" ] && printf "%s\\n" ' + fixed_commit + '\n')
        git.chmod(0o700)
        monkeypatch.setenv('PATH', str(tmp_path) + os.pathsep + os.environ['PATH'])
        monkeypatch.setenv('PBS_JOBID', 'synthetic.test')
        manifest = {str(path.relative_to(tmp_path)): hashlib.sha256(path.read_bytes()).hexdigest()
                    for path in (entry, adapter)}
        profile = tmp_path/'PROFILE.json'
        profile.write_text(json.dumps(dict(host_id='local', interpreter=sys.executable, root=str(tmp_path),
            artifact_cache_directory=str(cache), adapter_root=str(tmp_path), route_views={},
            adapter_manifest=dict(commit=fixed_commit, files=manifest))))
        assignment = tmp_path/'ASSIGNMENT.json'
        unresolved = {key: item for key, item in value.items() if key != 'hchain_input_cache'}
        assignment.write_text(json.dumps(dict(job_id='case', request=unresolved, source_manifest=dict(commit=fixed_commit),
            request_sha256=hashlib.sha256(json.dumps(unresolved).encode()).hexdigest())))
        assignment_bytes = assignment.read_bytes()
        check = tmp_path/'check'
        checked = subprocess.run([sys.executable, '-B', str(ROOT/'scripts/check_rpe_q3_host_readiness.py'),
                                  '--profile', str(profile), '--assignment', str(assignment), '--output', str(check)],
                                 capture_output=True, text=True)
        assert checked.returncode == 0, (checked.stdout, checked.stderr)
        evidence = json.loads((check/'READINESS.json').read_text())
        assert evidence['status'] == 'REAL_HOST_DRY_CHECK_PASS'
        assert evidence['scientific_evaluation_calls'] == evidence['queue_operations'] == 0
        assert evidence['command'][3:6] == ['--fixed-adapter', fixed_commit, str(entry)]
        assert json.loads((check/'RESOLVED_REQUEST.json').read_text()) == value
        assert json.loads((check/'adapter/SEEN.json').read_text()) == [inline, mode]
        assert assignment.read_bytes() == assignment_bytes
        # A legacy inline adapter also uses the transport's fixed wrapper.
        entry.write_text(
            'import argparse, json\nfrom pathlib import Path\n'
            'p = argparse.ArgumentParser()\n'
            'for flag in ("request", "output", "mode", "route-views"): p.add_argument("--"+flag)\n'
            'a = p.parse_args(); out = Path(a.output); out.mkdir()\n'
            '(out/"DRY_CHECK.json").write_text(json.dumps({"status":"DRY_CHECK_PASS"}))\n')
        legacy = json.loads(profile.read_text())
        legacy['adapter_manifest']['files']['scripts/run_rpe_optimizer_q3_job.py'] = hashlib.sha256(entry.read_bytes()).hexdigest()
        profile.write_text(json.dumps(legacy))
        legacy_request = dict(unresolved, route=dict(unresolved['route']))
        legacy_request['route'].pop('input_storage')
        legacy_request['route']['configurations'] = {'case': inline}
        previous = json.loads(assignment.read_text())
        assignment.write_text(json.dumps(dict(previous, request=legacy_request,
            request_sha256=hashlib.sha256(json.dumps(legacy_request).encode()).hexdigest())))
        check_inline = tmp_path/'check-inline'
        subprocess.run([sys.executable, '-B', str(ROOT/'scripts/check_rpe_q3_host_readiness.py'),
                        '--profile', str(profile), '--assignment', str(assignment), '--output', str(check_inline)],
                       capture_output=True, text=True, check=True)
        inline_evidence = json.loads((check_inline/'READINESS.json').read_text())
        assert inline_evidence['status'] == 'REAL_HOST_DRY_CHECK_PASS'
        assert inline_evidence['command'][3:6] == ['--fixed-adapter', fixed_commit, str(entry)]
    if mode == 'collect':
        cached.write_bytes(b'tampered')
        result = subprocess.run(command, capture_output=True)
        assert result.returncode != 0 and b'Cached H-chain Q3 input SHA differs' in result.stderr


def test_fixed_preflight_validator_accepts_price_independent_cas(tmp_path):
    from trottertracks.rpe_preparation_artifacts import ArtifactCache

    package = tmp_path/'src/trottertracks'
    package.mkdir(parents=True)
    (package/'__init__.py').touch()
    (package/'rpe_q3_worker.py').write_text(
        'def resolve_hchain_q3(request, profile):\n'
        '    if "registered_prices" not in request["route"]["configurations"]["case"]:\n'
        '        raise ValueError("Invalid H-chain CAS references")\n'
        'def validate_assignment(profile, assignment):\n'
        '    assert assignment["source_manifest"]["commit"] == "a"*40\n'
        '    return resolve_hchain_q3(dict(assignment["request"]), profile)\n')
    scripts = tmp_path/'scripts'
    scripts.mkdir()
    (scripts/'run_rpe_optimizer_q3_job.py').write_text(
        'import argparse, json\nfrom pathlib import Path\n'
        'parser = argparse.ArgumentParser()\n'
        'for key in ("request", "output", "mode"): parser.add_argument("--"+key)\n'
        'args = parser.parse_args()\n'
        'assert args.mode == "dry-check"\n'
        'request = json.loads(Path(args.request).read_text())\n'
        'assert set(request["route"]["configurations"]["case"]) == {"configuration", "signal_packet"}\n'
        'assert Path(request["hchain_input_cache"]).is_dir()\n'
        'out = Path(args.output); out.mkdir()\n'
        '(out/"DRY_CHECK.json").write_text(json.dumps({"status":"DRY_CHECK_PASS"}))\n')
    cache = ArtifactCache(tmp_path/'objects')
    bundle = {}
    for key in ('configuration', 'signal_packet'):
        raw = key.encode()
        sha = hashlib.sha256(raw).hexdigest()
        path = cache.path(sha)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
        bundle[key] = dict(sha256=sha)
    source = dict(commit='a'*40)
    request = dict(configuration_id='case', route=dict(kind='hchain_scoped_q3',
        input_storage='HCHAIN_Q3_CAS_V1', price_independent=True, configurations={'case': bundle}))
    assignment = tmp_path/'ASSIGNMENT.json'
    assignment.write_text(json.dumps(dict(job_id='case', request=request,
        source_manifest=source, request_sha256=hashlib.sha256(json.dumps(request).encode()).hexdigest())))
    original = assignment.read_bytes()
    profile = tmp_path/'PROFILE.json'
    profile.write_text(json.dumps(dict(host_id='local', interpreter=sys.executable, root=str(tmp_path),
                                       artifact_cache_directory=str(cache.root))))
    args = [sys.executable, '-B', str(ROOT/'scripts/check_rpe_q3_host_readiness.py'),
            '--profile', str(profile), '--assignment', str(assignment), '--output']
    for result_dir, code in (('valid', 0), ('missing', 2)):
        out = tmp_path/result_dir
        checked = subprocess.run([*args, str(out)], capture_output=True, text=True)
        assert checked.returncode == code, (checked.stdout, checked.stderr)
        assert assignment.read_bytes() == original
        evidence = json.loads((out/'READINESS.json').read_text())
        if code == 0:
            assert evidence['status'] == 'REAL_HOST_DRY_CHECK_PASS'
            cache.path(bundle['signal_packet']['sha256']).unlink()
        else:
            assert evidence['error'] == 'H-chain Q3 input artifacts not available'


def test_prdf_binding_crosses_modes_only_with_the_same_fixed_request_and_binding(tmp_path):
    import hashlib
    from copy import deepcopy

    def identify(value):
        return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()

    config = {'value': -0.0}
    source = {'commit': 'a'*40, 'path': 'configuration.json'}
    stored = dict(original_source=source, original_configuration=config,
                  total_configuration={'id':'total','value':1})
    stored['id'] = identify(stored)
    case = dict(configuration=source, binding_id=stored['id'], total_configuration_id='total')
    builds = []

    def create(root, original, *, original_source):
        builds.append(original_source)
        return deepcopy(stored)

    bridge = SimpleNamespace(create=create, _selected=lambda *_: config,
        B=SimpleNamespace(_id=identify), p=SimpleNamespace(same=lambda a,b: identify(a)==identify(b)))

    def metadata(case):
        return bridge.create(tmp_path, config, original_source=case['configuration'])

    request = tmp_path/'RESOLVED_REQUEST.json'
    request.write_text('{}')
    (tmp_path/'ASSIGNMENT.json').write_text(json.dumps(dict(
        attempt_id='attempt',job_id='job',request_sha256='fixed')))
    (tmp_path/'ADAPTER_SOURCE.json').write_text(json.dumps(dict(commit='b'*40)))
    for _ in ('dry-check', 'execute', 'collect'):
        assert A.prdf_metadata(metadata,bridge,case,A.prdf_binding_cache(request,tmp_path)) == stored
    assert builds == [source]
    assert [json.loads(line)['stage'] for line in (tmp_path/'JOB_STAGES.jsonl').read_text().splitlines()] == [
        'PRDF_BINDING_CACHE_HIT', 'PRDF_BINDING_CACHE_HIT']

    cache = tmp_path/E.PRDF_BINDING_CACHE
    corrupt=json.loads(cache.read_text()); corrupt['binding']['total_configuration']['value']=2
    cache.write_text(json.dumps(corrupt))
    assert A.prdf_metadata(metadata,bridge,case,A.prdf_binding_cache(request)) == stored
    assert len(builds)==2
    cache.unlink()
    A.prdf_metadata(metadata,bridge,case,A.prdf_binding_cache(request))
    request.write_text('{"different":true}')
    A.prdf_metadata(metadata,bridge,case,A.prdf_binding_cache(request))
    assert len(builds)==4


def fixture(case, inputs, source):
    closure = dict(status='VERIFIED_FINITE_BINARY64_SUPPORT', checked_pairs=1)
    coarse = dict(decoder_certificate=closure, first_unsafe=[dict(exact=0)], all_good=dict(exact=1),
                  rounds=[dict(good=dict(exact=1), unsafe=dict(exact=0))])
    dp = dict(retained_MSE_contribution=1, residual_loss_contribution_upper=0, MSE_upper=1,
              residual_probability=0, transition_pairs=1, any_zero=0, transition_allowance=0,
              rounds=[dict(retained_states=1)])
    risk = dict(bounds=dict(total_state_dp=dp, lemma=dict(exact=2**18000), upper_candidates={'dp':1}),
                MSE_lower=1, MSE_upper=1, moments=dict(bias_squared=[0,1],variance=[0,1]))
    record = dict(configuration_id='total', canonical_binding='binding', evaluation_target='synthetic',
                  allocation=case['allocation'], source=source, statistical_contract=inputs['statistical_contract'],
                  deterministic_input=dict(options=inputs['options']),
                  diagnostic=dict(deterministic_risk=risk, partial_decoder_risk=coarse),
                  unicode='人工', signed_zero=-0., padding='abcdefgh' * 16384)
    return dict(status=A.PASS, record=record, scientific_evaluation_calls=1, source=source,
                allocation=case['allocation'], sufficient_N=None, global_RMSE_bound=None,
                G=None, G_qualified=None, winner=None)


class EvidenceTests(unittest.TestCase):
    def exercise(self, output, kind, compact, mode='execute', fault=None, export_directory=None):
        writer = SimpleNamespace(write_new=A.write)
        label = 'fixture-job'
        case = dict(label=label, configuration_id='cfg', signal_packet='packet', allocation=dict(shots=[]))
        inputs = dict(template_source='synthetic', statistical_contract=dict(domain='ARTIFICIAL'),
                      adopted_evaluation=dict(MSE_upper=1), options=dict(maximum_round_outcomes=5,
                      maximum_verification_pairs=5, total_state_refinement=dict(maximum_transition_pairs=5)))

        def supervise(cases, values, source, out):
            self.assertEqual(mode, 'execute', 'collection called the supervisor')
            folder = out/label
            result = fixture(case, inputs, source)
            sidecars = E.source_sidecars(result)
            if fault=='bad_api':
                sidecars['API_RETURN.json'] = [dict(bad=True)]
            elif fault=='extra_sidecar':
                sidecars['PARTIAL_LEMMA.json'] = dict(audit='other worker evidence')
            def child():
                for name,value in sidecars.items():
                    writer.write_new(folder/name,value)
                    if fault=='interrupted':
                        return
                writer.write_new(folder/'RESULT.json',result)
                writer.write_new(folder/'PERSISTED.json',dict(operational_status='PERSISTED'))
                writer.write_new(folder/'RESOURCE_FINAL.json',dict(source=source))
            proc = multiprocessing.get_context('fork').Process(target=child)
            proc.start()
            proc.join(15)
            self.assertEqual(proc.exitcode, 0)
            row = dict(exitcode=0, signal=None)
            if kind in ('pauli_b_common_entry', 'pf_b_pf6'):
                (out/'PROCESS_EXITS_fixture.jsonl').write_text(json.dumps(dict(children=[row]))+'\n')
            return dict(receipts=[{}], errors=[], monitor_errors=[], process_exitcodes=[row])

        validate=A.pinned_validator(ROOT,SimpleNamespace(assess=lambda *_:dict(status=A.PASS)),lambda value:value)
        risk = SimpleNamespace(round_distribution=lambda *_, **__: self.fail('Unexpected numerical evaluation'))
        route=SimpleNamespace(metadata=lambda _:None, runtime=None, installed=lambda _:nullcontext(),
                supervise=supervise, bounds=lambda _:dict(maximum_round_outcomes=1,verification_pairs_upper=1,
                transition_pairs_upper=1), validate=validate,evidence_writer=None if kind=='pf_b_pf6' else writer,
                binding=SimpleNamespace(Q=SimpleNamespace(D=risk)))
        request=dict(request_id=label,configuration_id='cfg',route=dict(kind=kind,view=str(ROOT),view_commit='fixture'),
                     execution_profile=dict(compact_q3_evidence=compact))
        request_path=output.parent/(output.name+'_request.json')
        request_path.write_bytes(E.encode(request))
        argv=['adapter','--request',str(request_path),'--output',str(output),'--mode',mode]
        if export_directory is not None:
            argv+=['--evidence-directory',str(export_directory)]
        with patch.object(A,'route',return_value=route),patch.object(A,'build',return_value=(case,inputs)), \
             patch.object(sys,'argv',argv),redirect_stdout(io.StringIO()):
            code=A.main()
        path=output/('COLLECTED_OUTCOME.json' if mode=='collect' else 'OUTCOME.json')
        return code,json.loads(path.read_bytes()) if path.is_file() else None

    def test_compact_only_profile_checks_sqlite_before_execution(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules, {'sqlite3': None}):
            out = Path(tmp)/'compact'
            with self.assertRaisesRegex(ImportError, 'sqlite3'):
                self.exercise(out, 'prdf_d2_common_entry', True, mode='dry-check')
            self.assertFalse((out/'SOURCE.json').exists())

    def test_existing_raw_df_route_can_execute_and_collect_without_sqlite(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules, {'sqlite3':None}):
            output = Path(tmp)/'raw'
            code, answer = self.exercise(output, 'prdf_d2_split', False)
            self.assertEqual((code, answer['status']), (0, A.PASS))
            code, recovered = self.exercise(output, 'prdf_d2_split', False, mode='collect')
            self.assertEqual((code, recovered['status']), (0, A.PASS))
            self.assertEqual(answer['MSE_upper'], recovered['MSE_upper'])

    def test_pinned_gate_and_complete_collect_and_export_on_both_routes(self):
        for kind in ('pauli_b_common_entry','prdf_d2_common_entry'):
            with self.subTest(kind=kind),tempfile.TemporaryDirectory() as tmp:
                ordinary,compact=Path(tmp)/'ordinary',Path(tmp)/'compact'
                code,old=self.exercise(ordinary,kind,False)
                self.assertEqual(code,0)
                code,new=self.exercise(compact,kind,True)
                self.assertEqual(code,0)
                for key in ('status','MSE_lower','MSE_upper','scientific_evaluation_calls','identity','closure'):
                    self.assertEqual(old[key],new[key])
                leaf=compact/'fixture-job'
                self.assertTrue((leaf/E.WITNESS).is_file())
                self.assertFalse((leaf/E.CHECKPOINTS).exists())
                self.assertFalse(any((leaf/name).exists() for name in E.SIDECARS))
                code,resumed=self.exercise(compact,kind,True,mode='collect')
                self.assertEqual(code,0)
                self.assertEqual(resumed['status'],old['status'])
                self.assertEqual(resumed['original_outcome_sha256'],E.sha((compact/'OUTCOME.json').read_bytes()))
                copies=Path(tmp)/'export'
                self.assertEqual(self.exercise(compact,kind,True,'export-evidence',export_directory=copies)[0],0)
                actual=E.source_sidecars(json.loads((leaf/'RESULT.json').read_bytes()))
                for name in E.SIDECARS:
                    self.assertEqual((copies/name).read_bytes(),E.encode(actual[name]))
                    old_payload=json.loads((ordinary/'fixture-job'/name).read_bytes())
                    if name=='API_RETURN.json':
                        old_payload[0]['source']['execution_profile']['compact_q3_evidence']=True
                    self.assertEqual((copies/name).read_bytes(),E.encode(old_payload))
                self.assertTrue((leaf/'RESULT.json').is_file())

    def test_mismatched_api_and_interruption_keep_worker_bytes(self):
        for fault in ('bad_api','interrupted','extra_sidecar'):
            with self.subTest(fault=fault),tempfile.TemporaryDirectory() as tmp:
                out=Path(tmp)/'attempt'
                code,result=self.exercise(out,'prdf_d2_common_entry',True,fault=fault)
                self.assertEqual(result['status'],A.PASS if fault=='extra_sidecar' else 'UNKNOWN')
                self.assertEqual(code,0 if fault=='extra_sidecar' else 2)
                self.assertFalse((out/'fixture-job'/E.WITNESS).exists())
                kept=E.checkpoints(out/'fixture-job')
                self.assertTrue(kept)
                if fault=='bad_api':
                    self.assertEqual(kept['API_RETURN.json'],E.encode([dict(bad=True)]))
                if fault=='interrupted':
                    target=Path(tmp)/'partial'
                    E.export(out/'fixture-job',target)
                    self.assertEqual([p.name for p in target.iterdir()],['API_RETURN.json'])
                if fault=='extra_sidecar':
                    self.assertEqual(kept['PARTIAL_LEMMA.json'],E.encode(dict(audit='other worker evidence')))

    def test_corrupt_witness_cannot_validate_or_overwrite_outcome(self):
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)/'attempt'
            self.assertEqual(self.exercise(out,'prdf_d2_common_entry',True)[0],0)
            original=(out/'OUTCOME.json').read_bytes()
            marker=out/'fixture-job'/E.WITNESS
            row=json.loads(marker.read_bytes())
            row['sha256']['API_RETURN.json']='invalid'
            marker.write_bytes(E.encode(row))
            code,result=self.exercise(out,'prdf_d2_common_entry',True,'collect')
            self.assertEqual(code,2)
            self.assertEqual(result['status'],'UNKNOWN')
            self.assertIn('checksum differs',result['reason'])
            self.assertEqual((out/'OUTCOME.json').read_bytes(),original)

    def test_pf_proof_gzip_collect_and_export_keep_exact_legacy_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            legacy, target = folder/'legacy', folder/'gzip'
            kind = 'pf_b_pf6'
            with patch.object(E, 'compact_pf_proof', return_value=False):
                self.assertEqual(self.exercise(legacy, kind, False)[0], 0)
            self.assertEqual(self.exercise(target, kind, False)[0], 0)
            case = target/'fixture-job'
            self.assertTrue((case/'RESULT.json.gz').is_file())
            self.assertFalse((case/'RESULT.json').exists())
            self.assertFalse(any((case/name).exists() for name in E.SIDECARS))

            export = folder/'export'
            self.assertEqual(self.exercise(target, kind, False, 'export-evidence', export_directory=export)[0], 0)
            for name in E.SIDECARS | {'RESULT.json'}:
                self.assertEqual((export/name).read_bytes(), (legacy/'fixture-job'/name).read_bytes())
            for out in (legacy, target):
                status, recovered = self.exercise(out, kind, False, 'collect')
                original = (out/'OUTCOME.json').read_bytes()
                self.assertEqual((status, recovered['status']), (0, A.PASS))
                self.assertEqual(recovered['MSE_upper'], 1)
                self.assertEqual(recovered['original_outcome_sha256'], E.sha(original))

    def test_pf_distinct_and_unfinished_sidecars_remain_original(self):
        for fault, status, proof in (('extra_sidecar', A.PASS, True), ('interrupted', 'UNKNOWN', False),
                                     ('bad_api', 'UNKNOWN', False)):
            with self.subTest(fault=fault), tempfile.TemporaryDirectory() as tmp:
                out = Path(tmp)/'attempt'
                _, report = self.exercise(out, 'pf_b_pf6', False, fault=fault)
                self.assertEqual(report['status'], status)
                case = out/'fixture-job'
                self.assertEqual((case/'RESULT.json.gz').is_file(), proof)
                self.assertFalse((case/E.WITNESS).exists())
                self.assertTrue((case/'API_RETURN.json').is_file())
                if fault == 'extra_sidecar':
                    self.assertEqual((case/'PARTIAL_LEMMA.json').read_bytes(),
                                     E.encode(dict(audit='other worker evidence')))

    def test_pf_finite_support_collect_checks_original_certificate_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            case = dict(label='fixture-job', signal_packet='packet', allocation=dict(shots=[]),
                        evaluation_target='target')
            request = dict(configuration_id='candidate')
            inputs = dict(template_source='synthetic', statistical_contract={}, options=dict(probability_rule='rule'),
                          adopted_evaluation={})
            source = dict(source='synthetic')
            binding = dict(total_configuration={'id': 'configuration'}, id='binding')
            report = dict(status=A.PASS, MSE_lower=0, MSE_upper=1)
            kernel = SimpleNamespace(SCHEMA='synthetic', evaluate_certificates=lambda *_, **__: [
                dict(loss_cap=1, padding='proof'*128)], _decode=int,
                combine=lambda *_, **__: report)
            route = SimpleNamespace(binding=SimpleNamespace(Q=SimpleNamespace(D=None, loss_range=lambda *_: [1])))
            A.write(out/'CASE_INPUTS.json', inputs)
            args = (request, case, inputs, route, out, source, binding)
            prepared = ([], 1., 0., 1)
            complete = A.finite_support_outcome(*args, 'execute', kernel, prepared)
            outcome = out/'OUTCOME.json'
            A.write(outcome, complete)
            self.assertTrue(E.compact_pf_proof(out/case['label'], outcome, finite_support=True))
            proof = out/case['label']/'FINITE_SUPPORT.json.gz'
            with gzip.open(proof, 'rb') as stream:
                self.assertEqual(E.sha(stream.read()), complete['evidence_sha256'])
            recovered = A.finite_support_outcome(*args, 'collect', kernel, prepared)
            self.assertEqual(recovered, dict(complete, original_outcome_sha256=E.sha(outcome.read_bytes())))


if __name__=='__main__':
    unittest.main(verbosity=2)
