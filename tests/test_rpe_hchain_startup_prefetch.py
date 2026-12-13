"""Startup prefetch warms the round's small inputs without changing them (H4 2026-12-12)."""
import json

import run_rpe_hchain_round as hchain


def test_prefetch_reads_every_startup_input_once_and_reports(tmp_path, capsys):
    expected = {}
    for name in hchain.STARTUP_PREFETCH_DIRECTORIES:
        for index in range(3):
            path = tmp_path/name/f'case{index}'/'SIGNALS.json'
            path.parent.mkdir(parents=True)
            path.write_bytes(b'x' * (index + 1))
            expected[path] = path.stat()
    (tmp_path/'jobs').mkdir()
    (tmp_path/'jobs'/'LARGE.bin').write_bytes(b'y' * 4096)   # outside the prefetch set
    hchain.start_startup_prefetch(tmp_path, workers=3, batch=2).join(timeout=10)
    report = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert report[-1]['event'] == 'PBS_STARTUP_HISTORY' and report[-1]['stage'] == 'prefetch'
    assert report[-1]['files'] == len(expected)
    assert report[-1]['bytes'] == sum(1+index for index in range(3)) * len(hchain.STARTUP_PREFETCH_DIRECTORIES)
    for path, before in expected.items():
        after = path.stat()
        assert (after.st_mtime_ns, after.st_size) == (before.st_mtime_ns, before.st_size)


def test_prefetch_of_a_missing_round_tree_is_harmless(tmp_path, capsys):
    hchain.start_startup_prefetch(tmp_path/'absent').join(timeout=10)
    assert json.loads(capsys.readouterr().out)['files'] == 0


def test_profile_and_history_share_executor_clock(tmp_path, monkeypatch, capsys):
    from types import SimpleNamespace
    import time
    import pytest
    import run_rpe_method_optimizer as cli
    import rpe_hchain_pbs_history as history
    import rpe_hchain_preparation_reuse as reuse
    from trottertracks import rpe_saved_report as reports

    monkeypatch.setenv('RPE_PBS_INDEPENDENT_PREPARATION', '1')
    path = tmp_path/'ROUND.json'
    path.write_text(json.dumps(dict(hchain=dict(plan=dict(sha256='fixture'), pbs_q3_predecessors=['fixture']),
        methods=['FULL_PF'], max_new_q3_per_method={'FULL_PF': 1}, science_approved=True,
        executor=dict(distributed={}))))
    plan = dict(binding={}, target=0, scope=dict(M=0, system='H8'), cases=[])
    problem = dict(problem=dict(binding={}), target=dict(energy_ha=0), rpe=dict(M=0))
    monkeypatch.setattr(hchain.scope, 'fixed_plan', lambda _: (None, plan))
    monkeypatch.setattr(hchain.scope, 'provider_root', lambda _: tmp_path)
    provider = SimpleNamespace(select_cases=lambda plan, cases: plan)
    monkeypatch.setattr(hchain, 'load_provider', lambda _: (provider, None))
    monkeypatch.setattr(history, 'check_predecessor_coverage', lambda _: None)
    monkeypatch.setattr(history, 'predecessors', lambda *a, **kw: [({}, tmp_path, None, None)])
    monkeypatch.setattr(history, 'predecessor_transfer_cache',
                        lambda *a: SimpleNamespace(hits=0, misses=0, save=lambda: None))
    monkeypatch.setattr(history, 'recover', lambda *a, **kw: ([], [], {}))
    monkeypatch.setattr(hchain.legacy_io, 'predecessor_cost_hints', lambda *a: [])
    monkeypatch.setattr(reuse, 'seed_prior_worker_resources', lambda *a, **kw: None)
    threads = []
    prefetch = hchain.start_startup_prefetch
    monkeypatch.setattr(hchain, 'start_startup_prefetch', lambda *a, **kw: threads.append(prefetch(*a, **kw)))

    def factory(*args, startup_history):
        threads[0].join()
        startup_history.anchor('resume', time.monotonic())
        return SimpleNamespace(), None

    class EndOfStartup(Exception):
        pass

    def stop(*args, **kwargs):
        raise EndOfStartup

    monkeypatch.setattr(cli, 'make_executor', factory)
    monkeypatch.setattr(reports, 'report_policy', stop)
    with pytest.raises(EndOfStartup):
        cli.round_mode(SimpleNamespace(round=path, run_dir=tmp_path), problem, [])
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines() if 'PBS_STARTUP_HISTORY' in line]
    assert [r['stage'] for r in rows] == [
        'profile', 'plan', 'coverage', 'cost_incumbents', 'q3', 'prefetch', 'executor']
    assert all(r['invocation'] == 'resume' and r['start_seconds'] <= r['end_seconds'] for r in rows)
    assert rows[0]['end_seconds'] <= 0 <= rows[-1]['end_seconds']


def test_history_diagnostics_are_optional(monkeypatch):
    def broken(*args, **kwargs):
        raise OSError('closed output')

    monkeypatch.setattr('builtins.print', broken)
    monkeypatch.setattr('trottertracks.rpe_q3_store.QueueStoreProfile.thread_rchar', broken)
    keys = {('method', 'job')}
    assert hchain.StartupHistory().read('accepted_resume_job_keys', lambda: keys) is keys
