"""An attached apply of a local-ledger packet must not park it behind a HOLD the keeper skips."""
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'src'), str(ROOT/'scripts')]

import rpe_pbs_file_assignment as assignment  # noqa: E402


@pytest.mark.parametrize('message,held', [(assignment.LOCAL_LEDGER_KEEPER_ONLY, False),
                                          ('Assignment targets a different physical reservation', True)])
def test_apply_command_holds_only_real_refusals(tmp_path, monkeypatch, message, held):
    monkeypatch.setattr(assignment, 'on_compute_node', lambda: None)

    def refuse(directory, **kwargs):
        raise ValueError(message)

    monkeypatch.setattr(assignment, 'apply', refuse)
    with pytest.raises(ValueError, match=message):
        assignment.apply_command(tmp_path)
    assert (tmp_path/'HOLD.json').exists() is held


def test_keeper_inbox_still_skips_a_real_hold_and_applies_otherwise(tmp_path, monkeypatch):
    generation = tmp_path/'generation'
    held, clean = 'a'*32, 'b'*32
    for name in (held, clean):
        (generation/'assignments'/name).mkdir(parents=True)
    (generation/'assignments'/held/'HOLD.json').write_text('{"reason": "x"}')
    applied = []
    monkeypatch.setattr(assignment, 'apply', lambda directory, generation=None: applied.append(directory.name))
    assignment.process_inbox(generation, {})
    assert applied == [clean]
