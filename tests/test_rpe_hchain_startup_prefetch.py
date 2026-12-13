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
