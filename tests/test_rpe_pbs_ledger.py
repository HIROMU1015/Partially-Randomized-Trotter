"""Synthetic checks for the independent PBS ledger routing boundary."""
from pathlib import Path
import socket
import sqlite3
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'src'), str(ROOT/'scripts')]

import rpe_pbs_file_assignment as assignment
from trottertracks import rpe_pbs_ledger as ledger
from trottertracks.rpe_q3_store import JobStore


@pytest.fixture
def owned_ledger(tmp_path, monkeypatch):
    part = tmp_path/'data'/'run-a'/'independent-search'/'parts'/'part-a'
    job = '123.pbs'
    host = socket.gethostname()
    clock = f'{host}:boot-a'
    monkeypatch.setenv('PBS_JOBID', job)
    monkeypatch.setattr(ledger, 'local_clock_id', lambda: clock)
    monkeypatch.setattr(ledger, 'PBS_SCRATCH_ROOT', tmp_path/'scratch')
    local = ledger.local_ledger_path(part, job)
    local.parent.mkdir(parents=True)
    local.touch()
    location = dict(schema=1, mode='LOCAL', state='ACTIVE', hostname=host, pbs_job_id=job,
                    clock_id=clock, local_path=str(local), generation=1, checkpoint_sequence=0,
                    checkpoint_bytes=None, checkpoint_sha256=None,
                    journal_directory='LEDGER_JOURNAL', updated_epoch=123)
    return part, local, location


def test_legacy_and_explicit_nfs_route(owned_ledger):
    part, _, location = owned_ledger
    shared = part/'distributed/QUEUE.sqlite3'
    assert ledger.read_ledger_location(part) is None
    assert ledger.ledger_path(part, write=False) == shared
    ledger.write_ledger_location(part, dict(location, mode='NFS', local_path=None))
    assert ledger.ledger_path(part, write=True) == JobStore(shared).path == shared


def test_owner_uses_local_jobstore_and_shared_legacy_readiness(owned_ledger):
    part, local, location = owned_ledger
    ledger.write_ledger_location(part, location)
    assert ledger.read_ledger_location(part) == location
    shared = part/'distributed/QUEUE.sqlite3'
    legacy = shared.with_name('PREPARATION_PENDING.json')
    legacy.write_text('{"schema":"RPE_PENDING_PREPARATION_READINESS_V1","tasks":{}}')
    store = JobStore(shared)
    assert ledger.ledger_path(part, write=False) == store.path == local
    store.save_preparation_readiness({'pending': None})
    with sqlite3.connect(local) as db:
        assert db.execute('SELECT job_id,record FROM preparation_readiness').fetchall() == [('pending', None)]
    assert not shared.exists()
    with pytest.raises(ledger.LedgerUnavailable, match='checkpoint is stale'):
        ledger.ledger_path(part, write=False, require_ended=True)


@pytest.mark.parametrize('mismatch', ['host', 'job', 'clock', 'absent'])
def test_active_foreign_ledger_refuses_reads_and_writes(owned_ledger, monkeypatch, mismatch):
    part, _, location = owned_ledger
    ledger.write_ledger_location(part, location)
    shared = part/'distributed/QUEUE.sqlite3'
    shared.touch()  # A stale checkpoint exists even though the process is unauthorized.
    if mismatch == 'host':
        monkeypatch.setattr(ledger.socket, 'gethostname', lambda: 'different-host')
    elif mismatch == 'job':
        monkeypatch.setenv('PBS_JOBID', '456.pbs')
    elif mismatch == 'clock':
        monkeypatch.setattr(ledger, 'local_clock_id', lambda: location['hostname'] + ':boot-b')
    else:
        monkeypatch.delenv('PBS_JOBID')
    with pytest.raises(ledger.LedgerUnavailable, match='checkpoint is stale'):
        ledger.ledger_path(part, write=False)
    with pytest.raises(ledger.LedgerUnavailable, match='checkpoint is stale'):
        JobStore(shared)
    assert shared.stat().st_size == 0


def test_location_requires_active_local_file_and_ended_shared_checkpoint(owned_ledger, monkeypatch):
    part, local, location = owned_ledger
    ledger.write_ledger_location(part, location)
    local.unlink()
    with pytest.raises(ledger.LedgerUnavailable, match='active local ledger is missing'):
        ledger.ledger_path(part, write=True)
    ended = dict(location, state='ENDED', checkpoint_sequence=7, checkpoint_bytes=31, checkpoint_sha256='a'*64)
    ledger.write_ledger_location(part, ended)
    monkeypatch.delenv('PBS_JOBID')
    with pytest.raises(ledger.LedgerUnavailable, match='checkpoint is missing'):
        ledger.ledger_path(part, write=False)
    shared = part/'distributed/QUEUE.sqlite3'
    shared.write_bytes(b'0'*31)
    assert ledger.ledger_path(part, write=False, require_ended=True) == shared
    with pytest.raises(ledger.LedgerUnavailable, match='resume it before writing'):
        JobStore(shared)


def test_invalid_location_never_falls_back_to_shared_ledger(owned_ledger):
    part, _, location = owned_ledger
    ledger.write_ledger_location(part, location)
    with pytest.raises(ValueError, match='owner or path'):
        ledger.write_ledger_location(part, dict(location, local_path='/tmp/unrelated.sqlite3'))
    assert ledger.read_ledger_location(part) == location
    (part/'distributed'/ledger.LOCATION_NAME).write_text('{"schema":2}')
    with pytest.raises(ValueError, match='location schema'):
        ledger.ledger_path(part, write=False)


def test_release_update_local_ledger_is_opt_in_and_inherited():
    previous = dict(profile=dict(pbs=dict(offline_common_controller=True)))
    update = dict(worker_source='a'*40, worker_root='/fixed')
    default = assignment.updated_worker_spec(previous, '1'*32, update)
    assert 'local_ledger' not in default['profile']['pbs']
    enabled = assignment.updated_worker_spec(default, '2'*32, dict(update, local_ledger=True))
    assert enabled['profile']['pbs']['local_ledger'] is True
    assert assignment.updated_worker_spec(enabled, '3'*32, update)['profile']['pbs']['local_ledger'] is True
    disabled = assignment.updated_worker_spec(enabled, '4'*32, dict(update, local_ledger=False))
    assert disabled['profile']['pbs']['local_ledger'] is False
    for value in (None, 1, 'true'):
        with pytest.raises(ValueError, match='explicitly boolean'):
            assignment.validate_release_update(dict(update, local_ledger=value))


def test_transient_location_read_retries_and_never_uses_stale_path(owned_ledger, monkeypatch):
    import errno

    part, local, location = owned_ledger
    ledger.write_ledger_location(part, location)
    path = part/'distributed'/ledger.LOCATION_NAME
    read_bytes = Path.read_bytes
    results = iter([False, False, True])

    def read(p):
        if p == path and not next(results):
            raise OSError(errno.ESTALE, 'stale NFS handle')
        return read_bytes(p)

    monkeypatch.setattr(Path, 'read_bytes', read)
    monkeypatch.setattr(ledger.time, 'sleep', lambda _: None)
    with pytest.raises(ledger.LedgerLocationBusy, match='stale NFS handle'):
        ledger.ledger_path(part, write=False)
    assert ledger.ledger_path(part, write=True, retry=True) == local


def test_release_journal_settings_are_explicit_and_inherited():
    previous = dict(profile=dict(pbs=dict(offline_common_controller=True)))
    update = dict(worker_source='a'*40, worker_root='/fixed')
    assert ledger.journal_options({}) == dict(journal_interval_seconds=1, journal_update_large_columns=False)
    explicit = assignment.updated_worker_spec(previous, '1'*32, dict(update, local_ledger=True,
        journal_interval_seconds=2.5, journal_update_large_columns=True))
    next_release = assignment.updated_worker_spec(explicit, '2'*32, update)
    assert next_release['profile']['pbs']['local_ledger_journal'] == dict(
        journal_interval_seconds=2.5, journal_update_large_columns=True)
    for settings in (dict(journal_interval_seconds=0), dict(journal_interval_seconds=float('nan')),
                     dict(journal_update_large_columns=1)):
        with pytest.raises(ValueError, match='interval or update-column'):
            assignment.validate_release_update(dict(update, **settings))
