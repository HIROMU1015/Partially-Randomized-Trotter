"""Saved H4 history evidence (b1ccfefc7a validator) stays usable after the digest change (2026-12-13)."""
import subprocess
from pathlib import Path

import pytest

from trottertracks import rpe_plan_history_cache as H

ROOT = Path(__file__).resolve().parents[1]
FILES = ('rpe_method_optimizer.py', 'rpe_optimizer_concurrent.py', 'saved_rpe_cost_catalog.py',
         'baseline_signal_pipeline.py')
# Released (old algorithm) digests recorded by the running H4 controller on b1ccfefc7a.
RELEASED = {'rpe_method_optimizer.py': '90a60ddb73', 'rpe_optimizer_concurrent.py': '92cacf775d',
            'saved_rpe_cost_catalog.py': '783a277fa7', 'baseline_signal_pipeline.py': 'b860a64774'}


def released_source(rev, name):
    try:
        return subprocess.run(['git', '-C', str(ROOT), 'show', f'{rev}:src/trottertracks/{name}'],
                              capture_output=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        pytest.skip('release history is not available in this checkout')


@pytest.fixture
def old_deployment(tmp_path):
    directory = tmp_path/'node-only-common-b1ccfefc7a-h4'/'src'/'trottertracks'
    directory.mkdir(parents=True)
    paths = {}
    for name in FILES:
        (directory/name).write_bytes(released_source('b1ccfefc7a', name))
        paths[name] = directory/name
    return paths


def current_validator():
    current = Path(H.__file__).resolve().parent
    return {str(current/name): H._validation_digest_bytes(name, (current/name).read_bytes()) for name in FILES}


def test_v1_reproduces_the_released_digests(old_deployment):
    for name, path in old_deployment.items():
        assert H._validation_digest_bytes_v1(name, path.read_bytes()).startswith(RELEASED[name])


def test_saved_b1ccfefc7a_rows_match_the_current_validator(old_deployment):
    old = {str(path): H._validation_digest_bytes_v1(name, path.read_bytes()) for name, path in old_deployment.items()}
    assert H._same_validator(old, current_validator())


def test_equivalence_is_needed_and_a_changed_old_source_is_refused(old_deployment, monkeypatch):
    old = {str(path): H._validation_digest_bytes_v1(name, path.read_bytes()) for name, path in old_deployment.items()}
    monkeypatch.setattr(H, 'REVIEWED_VALIDATOR_EQUIVALENCE', set())
    assert not H._same_validator(old, current_validator())
    monkeypatch.undo()
    path = old_deployment['rpe_optimizer_concurrent.py']
    path.write_bytes(path.read_bytes() + b'\n\ndef job_outcome(*args):\n    return None\n')
    assert not H._same_validator(old, current_validator())
