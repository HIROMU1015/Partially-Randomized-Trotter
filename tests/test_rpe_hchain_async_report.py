"""Technical-only report fixtures (no scientific calls)."""
from fractions import Fraction
import fcntl
import gzip
import json
import os
from pathlib import Path
import time

import pytest

from rpe_hchain_async_report import AsyncReport, method_state
from check_rpe_hchain_report_preflight import check
from trottertracks import rpe_method_optimizer as optimizer
from trottertracks import rpe_saved_report as reports
from trottertracks.rpe_kappa_schedule import exact_int
from trottertracks.saved_rpe_cost_catalog import frac
from trottertracks.rpe_search_view import detail_bound
from trottertracks.rpe_pbs_offline import saved_round_methods


def wait_for(predicate, timeout=10):
    limit = time.monotonic()+timeout
    while not predicate():
        assert time.monotonic() < limit
        time.sleep(.02)


def test_streamed_report_identical_to_jsonable_and_mixed_exact_values(tmp_path):
    big = (1 << 200001)+17
    value = Fraction(big, 1 << 200003)
    payload = {'m': [value, {'numerator': -big, 'denominator': big+1}, big,
                     {'numerator': '123', 'denominator': '0x100'}],
               'generated_configuration': {'excluded': True}, 'prices': [123], 'text': '報告'}
    path = tmp_path/'ROUND_RESULT.json'
    reports.write_streamed_report(path, payload, convert=True, hex_integers=True)
    observed = reports.read_saved_report(path)
    assert observed == optimizer.jsonable(payload, hex_integers=True)
    assert frac(observed['m'][0]) == value
    assert frac(observed['m'][1]) == Fraction(-big,big+1)
    assert exact_int(observed['m'][2]) == big
    assert frac(observed['m'][3]) == Fraction(123,256)
    assert detail_bound(observed['m'][0], 'upper') == detail_bound(
        {'numerator': str(value.numerator), 'denominator': str(value.denominator)}, 'upper')
    original = path.read_bytes()
    reports.write_report_archive(path, payload, convert=True, hex_integers=True)
    assert gzip.decompress(reports.archive_path(path).read_bytes()) == original
    assert reports.read_saved_report(path) == observed


def held_results():
    hold = dict(configuration_id='c', status='UNKNOWN', job='jobs/P/c')
    prior = dict(method='PR_DF', configuration_id='p', N_X=[1], N_Y=[2], status='UNKNOWN')
    recovery = dict(configuration_id='p', status='HELD', N_X=[1], N_Y=[2])
    return {'PR_DF': dict(stop_reason='UNRESOLVED_SCALED_SCOPE', execution_holds=[hold],
                         prior_q3_holds=[prior], scaled_shots=dict(technical_recovery=[recovery]),
                         by_configuration=[dict(configuration_id='c', unresolved_competitors=2,
                                               allocations=[dict(status='TECHNICAL_HOLD', vector=[3,4]),
                                                            dict(status='MODEL_BOUND_MEETS_ADOPTED_THRESHOLD',
                                                                 MSE_upper=Fraction(1, 4))])],
                         resume_records=[{'configuration_id': 'accepted', 'MSE_upper': Fraction(1,4)}])}


def test_stop_with_holds_does_not_wait_or_overwrite_successor(tmp_path, monkeypatch):
    path = tmp_path/'ROUND_RESULT.json'
    reports.write_streamed_report(path, {'methods': {'PR_DF': {'stop_reason': 'WORK_SLICE_YIELDED'}}})
    writer = AsyncReport(path)
    result = held_results()
    state = method_state(result)
    started, release = tmp_path/'started', tmp_path/'release'
    lock = tmp_path/'OWNER.lock'
    with lock.open('w') as fd:
        fcntl.flock(fd, fcntl.LOCK_EX)
        def render(target):
            started.write_text(str(os.getpid()))
            wait_for(release.exists)
            reports.write_streamed_report(target, {'methods':result}, convert=True, hex_integers=True)
        before = time.monotonic()
        generation = writer.submit(state, render, stop=True, stop_kind='HANDOFF', ledger_sequence=19)
        assert time.monotonic()-before < 2
        assert writer.active is None
        wait_for(started.exists)
    # A detached child did not keep the old owner's lock open.
    with lock.open('r') as fd:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    checkpoint = reports.resume_checkpoint(path)
    assert checkpoint['generation'] == generation and checkpoint['ledger_sequence'] == 19
    assert checkpoint['stop_kind'] == 'HANDOFF'
    assert checkpoint['methods'] == state
    with monkeypatch.context() as patch:
        patch.setattr(reports, 'read_saved_report', lambda *a, **k: pytest.fail('large report read'))
        assert reports.read_method_checkpoint(path) == saved_round_methods(tmp_path) == state
        # Actual optimizer startup restores the same execution hold.
        ex = optimizer.Executor(tmp_path, tmp_path, {}, {},
            dict(accuracy={},target={'energy_ha':0},rpe={}))
        assert ex.execution_holds['PR_DF']['c'] == state['PR_DF']['execution_holds'][0]
    new = {'methods': {'PR_DF': {'stop_reason': 'STEP_LIMIT', 'execution_holds': []}}}
    reports.write_streamed_report(path, new)
    release.touch()
    pid = int(started.read_text())
    assert os.waitpid(pid,0)[1] == 0
    frozen = tmp_path/'ROUND_REPORT_GENERATIONS'/generation/'ROUND_RESULT.json'
    assert reports.read_saved_report(frozen)['methods'] == optimizer.jsonable(result, hex_integers=True)
    assert reports.read_saved_report(path) == new
    assert reports.read_method_checkpoint(path) == new['methods']


def test_busy_writer_does_not_delay_new_wave(tmp_path):
    path = tmp_path/'ROUND_RESULT.json'
    writer = AsyncReport(path)
    started = tmp_path/'started'
    def slow(target):
        started.touch()
        time.sleep(30)
        reports.write_streamed_report(target, {'old':True})
    state = method_state(held_results())
    first = writer.submit(state, slow)
    wait_for(started.exists)
    latest = {'PR_DF': dict(stop_reason='UNRESOLVED_SCALED_SCOPE', execution_holds=[])}
    before = time.monotonic()
    second = writer.submit(latest, lambda target: reports.write_streamed_report(target, {'methods':latest}))
    assert second != first and time.monotonic()-before < 2
    def complete():
        writer.poll()
        return writer.active is None and not writer.retired
    wait_for(complete)
    assert reports.read_saved_report(path) == {'methods':latest}
    assert reports.saved_report_methods(path) == latest
    assert not reports.resume_checkpoint(path)['full_report_pending']


def test_report_without_previous_full_report_and_stop_reason(tmp_path):
    path = tmp_path/'ROUND_RESULT.json'
    writer = AsyncReport(path)
    state = method_state({'PR_DF': {'stop_reason':'USER_REQUESTED_STOP'}}, handoff=True)
    assert state['PR_DF']['handoff_stop_reason'] == 'USER_REQUESTED_STOP'
    assert state['PR_DF']['stop_reason'] == 'WORK_SLICE_YIELDED'
    writer.submit(state, None, stop=True, stop_kind='HANDOFF')
    assert not path.exists()
    assert saved_round_methods(tmp_path) == state
    assert reports.report_policy({}, independent=True) == dict(version=1, asynchronous=True, hex_integers=True)
    assert not reports.report_policy({}, independent=False)['hex_integers']


def test_preflight_reads_only_current_sidecar_and_stat(tmp_path, monkeypatch):
    path = tmp_path/'ROUND_RESULT.json'
    reports.write_streamed_report(path, {'methods':held_results()}, convert=True, hex_integers=True)
    state = method_state(held_results())
    reports.write_resume_checkpoint(path,'synthetic',state,phase='STOPPED')
    before = {p.name:p.stat().st_mtime_ns for p in tmp_path.iterdir()}
    monkeypatch.setattr(reports, 'read_saved_report', lambda *a, **k: pytest.fail('full report read'))
    observed = check(tmp_path,digits=1000)
    assert observed['saved_bytes'] == path.stat().st_size
    assert observed['legacy_handoff'] == 'FULL'
    assert observed['new_nonterminal_stop'] == 'CHECKPOINT_ONLY_SYNC'
    assert observed['methods']['PR_DF']['execution_holds'] == 1
    assert {p.name:p.stat().st_mtime_ns for p in tmp_path.iterdir()} == before


def test_live_checkpoint_survives_lossless_report_archive_and_restore(tmp_path):
    path = tmp_path/'ROUND_RESULT.json'
    reports.write_streamed_report(path, {'text': 'abc'*80000, 'methods': {}})
    state = method_state(held_results())
    reports.write_resume_checkpoint(path, 'generation', state, phase='STOPPED', ledger_sequence=11)
    assert reports.compact_report(path)
    assert reports.read_method_checkpoint(path) == state
    assert reports.resume_checkpoint(path)['ledger_sequence'] == 11
    assert reports.restore_report(path)
    assert reports.read_method_checkpoint(path) == state


def test_optional_writer_failure_preserves_checkpoint(tmp_path):
    path = tmp_path/'ROUND_RESULT.json'
    writer = AsyncReport(path)
    state = method_state(held_results())
    def failure(target):
        raise OSError('synthetic report disk error')
    generation = writer.submit(state, failure)
    def complete():
        writer.poll()
        return writer.active is None
    wait_for(complete)
    assert reports.read_method_checkpoint(path) == state
    assert not path.exists()
    assert (writer.root/generation/'ERROR.txt').read_text().startswith('OSError')


def test_legacy_and_hex_bounds_in_external_projection(tmp_path):
    from run_rpe_method_optimizer import slim
    from build_rpe_hchain_search_map import bound, read_json
    value = Fraction((1<<10000)+9, 1<<10002)
    legacy = dict(numerator=str(value.numerator), denominator=str(value.denominator))
    mixed = dict(numerator=hex(value.numerator), denominator=legacy['denominator'])
    assert slim(legacy) == slim(mixed)
    assert bound(legacy) == bound(mixed)
    path = tmp_path/'ROUND_RESULT.json'
    # Also accept legacy giant unquoted JSON integers.
    path.write_text('{"value":'+str(value.numerator)+'}')
    assert reports.read_saved_report(path)['value'] == value.numerator
    reports.write_report_archive(path, {'bound': mixed})
    assert read_json(path)['bound'] == mixed
    assert read_json(reports.archive_path(path))['bound'] == mixed
