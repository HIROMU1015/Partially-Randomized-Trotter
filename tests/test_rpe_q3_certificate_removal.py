"""Synthetic accepted receipts only. No Q3 evaluation is run."""

import gzip
import json
import os
from pathlib import Path
import shutil
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))

import rpe_hchain_pbs_history as history
from trottertracks.rpe_q3_certificate_removal import (
    EXCEEDS, KIND, InvalidRemoval, record_path, remove_certificate,
    restore_regenerated, strictly_costlier, verified_accepted_result,
)
from trottertracks.rpe_q3_coordinator import staged_result_digest, verified_staged_result
from trottertracks.rpe_q3_retention import prepare_zstd_proof, publish_zstd_proof
from trottertracks.rpe_q3_store import digest


def write(path, value):
    path.write_text(json.dumps(value)+'\n')


def receipt(part, number, state=EXCEEDS, *, big=False):
    jid, attempt = f'{number:020x}', f'{number:032x}'
    job = part/'jobs/PR_DF'/jid
    stage = part/'distributed/transfers'/jid/attempt
    worker = part/'worker'/jid/attempt
    for p in (job, stage, worker):
        p.mkdir(parents=True)
    request = dict(request_id=jid, method='PR_DF', route=dict(kind=KIND, view_commit='fixed'))
    frac = {'numerator': 1, 'denominator': 2}
    identity = {'configuration_id': 'synthetic'}
    result = dict(status=state, MSE_lower=frac, MSE_upper=frac)
    proof = dict(request_id=jid, identity=identity, source={'view_commit': 'fixed'},
                 result=dict(result, result={'bounds': [1], 'q3': {'x': 2}, 'moments': [3]},
                             wall_seconds=1, engine_observations={'cpu': 2}))
    write(job/'REQUEST.json', request)
    write(stage/'OUTCOME.json', dict(result, route=KIND, request_id=jid, identity=identity))
    write(stage/'PROCESS_RETURN.json', {'returncode': 0, 'signal': None})
    write(stage/'ADAPTER_SOURCE.json', {'root': '/frozen/source'})
    name = 'HCHAIN_RESULT.json.gz'
    if big:
        bounds = [[3**(400+i)*7, 2**(1500+i)] for i in range(120)]
        proof['result']['result']['bounds'] = bounds*4
    with (stage/name).open('wb') as raw, gzip.GzipFile(
            fileobj=raw, filename='', mode='wb', mtime=0, compresslevel=3) as output:
        output.write((json.dumps(proof)+'\n').encode())
        output.flush()
    for member in ('OUTCOME.json', 'PROCESS_RETURN.json', name):
        os.link(stage/member, job/member)
    os.link(stage/name, worker/name)
    completion = staged_result_digest({p.name: p for p in stage.iterdir()})
    return stage, job, completion, request, proof


def remove(case, confirm=lambda: True):
    stage, job, completion, request, _ = case
    return remove_certificate(stage, job, completion, digest(request), decision={'witness': 'fixed'},
                              confirm=confirm, epoch=1)


def history_row(case):
    stage, job, completion, request, _ = case
    return ('seed', request, job, 'ACCEPTED', stage.name, completion, 0, job.name)


def test_mixed_history_and_invalid_records_are_per_attempt(tmp_path):
    good, kept, mixed = [receipt(tmp_path, n) for n in (1, 2, 3)]
    assert remove(good) > 0
    assert remove(mixed) > 0
    marker = record_path(*mixed[:2])
    valid = marker.read_bytes()
    marker.chmod(0o644)
    marker.write_bytes(valid.replace(b'"epoch"', b'"broken-epoch"').replace(b'"decided_epoch": 1',
                                                                            b'"decided_epoch": 9'))
    cache = history.TransferValidationCache(tmp_path/'cache.json')
    rows = [history_row(case) for case in (good, mixed, kept)]
    outcomes = [out for _, out in history._ordered_receipts(rows, tmp_path, {}, cache)]
    assert outcomes[0]['status'] == outcomes[2]['status'] == EXCEEDS
    assert isinstance(outcomes[1], InvalidRemoval)
    marker.unlink()
    outcomes = [out for _, out in history._ordered_receipts(rows, tmp_path, {}, None)]
    assert isinstance(outcomes[1], InvalidRemoval)
    assert verified_accepted_result(*good[:3])
    assert verified_staged_result(*kept[:3])


def test_interrupted_unlinks_are_recoverable_and_witness_revocation_stops(tmp_path, monkeypatch):
    case = receipt(tmp_path, 1)
    real_unlink = Path.unlink
    removed = 0

    def interrupt(path, *args, **kwargs):
        nonlocal removed
        if path.name == 'HCHAIN_RESULT.json.gz':
            removed += 1
            if removed == 2:
                raise InterruptedError('synthetic stop')
        return real_unlink(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Path, 'unlink', interrupt)
        with pytest.raises(InterruptedError):
            remove(case)
    assert verified_accepted_result(*case[:3])
    with pytest.raises(InvalidRemoval, match='witness changed'):
        remove(case, confirm=lambda: False)
    assert (case[1]/'HCHAIN_RESULT.json.gz').is_file()
    assert remove(case) > 0
    assert remove(case) == 0
    assert verified_accepted_result(*case[:3])


def test_snapshot_checks_changed_outcome(tmp_path):
    stage, job, completion, *_ = case = receipt(tmp_path, 1)
    remove(case)
    write(job/'OUTCOME.json', {'status': EXCEEDS})
    with pytest.raises(InvalidRemoval, match='receipt changed'):
        verified_accepted_result(stage, job, completion)


def test_restore_checks_science_and_allows_timing_changes(tmp_path):
    stage, job, completion, _, proof = case = receipt(tmp_path, 1)
    remove(case)
    regen = tmp_path/'regenerated.json'
    proof['result']['wall_seconds'] = 99
    proof['result']['engine_observations'] = {'workers': 4}
    write(regen, proof)
    restored = restore_regenerated(stage, job, completion, regen)
    assert restored.read_bytes() == regen.read_bytes()
    assert not (stage/'HCHAIN_RESULT.json.gz').exists()
    proof['result']['result']['moments'].append(4)
    write(regen, proof)
    with pytest.raises(InvalidRemoval, match='differs in Q3 science'):
        restore_regenerated(stage, job, completion, regen)


def test_strict_price_comparison():
    quote = lambda value: {'numerator': value, 'denominator': 1}
    trial = dict(value=quote(11), lower=quote(10), model='RZ')
    witness = dict(value=quote(9), upper=quote(10), model='RZ')
    assert strictly_costlier(trial, witness, 'point')
    assert not strictly_costlier(trial, witness, 'conservative')
    witness['upper'] = quote(8)
    assert strictly_costlier(trial, witness, 'conservative')
    del witness['upper']
    with pytest.raises(KeyError):
        strictly_costlier(trial, witness, 'conservative')


@pytest.mark.skipif(shutil.which('zstd') is None, reason='Zstandard tool unavailable')
def test_removes_hexz_without_affecting_other_archives(tmp_path):
    cases = [receipt(tmp_path, n, big=True) for n in (1, 2)]
    for stage, job, completion, *_ in cases:
        prepared = prepare_zstd_proof(stage, job, completion, tmp_path/job.name, hex=True,
                                      remember_transfer=True)
        assert prepared is not None
        assert publish_zstd_proof(prepared, job.parent.name) > 0
    assert remove(cases[0]) > 0
    assert verified_accepted_result(*cases[0][:3])
    assert verified_staged_result(*cases[1][:3])


def test_maintenance_default_and_revoked_ledger_witness(tmp_path, monkeypatch):
    import sqlite3

    import retire_rpe_pbs_q3_certificates as maintenance
    from trottertracks.rpe_q3_certificate_removal import MEETS

    part = tmp_path/'independent-search/parts'/('a'*20)
    trial, winner = receipt(part, 1), receipt(part, 2, MEETS)
    storage_lock = tmp_path/'STORAGE_COPY_RECLAIM.lock'
    storage_lock.touch()
    (part/'OWNER.lock').touch()
    plan = {'path': '/frozen/PLAN.json', 'sha256': 'a'*64}
    write(part/'ROUND.json', {'hchain': {'plan': plan}})
    db = part/'distributed/QUEUE.sqlite3'
    monkeypatch.setattr(maintenance, 'require_ended', lambda path: None)

    def reference(case, amount):
        stage, job, completion, request, _ = case
        return dict(part=part.name, job_id=job.name, attempt_id=stage.name,
                    completion_sha256=completion, request_sha256=digest(request),
                    quote={'model': 'RZ', 'source': 'REQUEST.cost',
                           'value': {'numerator': amount, 'denominator': 1}})

    # Both exact fixtures share fixed science.
    for case, amount in ((trial, 5), (winner, 4)):
        case[3]['cost'] = {'numerator': amount, 'denominator': 1}
        case[3]['route']['binding'] = {'system': 'synthetic'}
        write(case[1]/'REQUEST.json', case[3])
    entry = dict(trial=reference(trial, 5), witness=reference(winner, 4), scope='molecule',
                 price_policy='point', plan=plan)
    with sqlite3.connect(db) as connection:
        connection.execute('CREATE TABLE jobs (job_id TEXT PRIMARY KEY, method TEXT, state TEXT, '
                           'adopted_epoch REAL, attempt_id TEXT, completion_sha256 TEXT, request_sha256 TEXT)')
        for r in (entry['trial'], entry['witness']):
            connection.execute('INSERT INTO jobs VALUES (?, ?, ?, ?, ?, ?, ?)', (
                r['job_id'], 'PR_DF', 'ACCEPTED', 1, r['attempt_id'],
                r['completion_sha256'], r['request_sha256']))
        connection.execute('UPDATE jobs SET state=? WHERE job_id=?', ('UNKNOWN', winner[1].name))
    parts = {part.name: part}
    marker = record_path(*trial[:2])
    assert maintenance.run(parts, storage_lock, [entry])['removed'] == 0
    assert not marker.exists()
    events = []
    summary = maintenance.run(parts, storage_lock, [entry], enabled=True, progress=events.append)
    assert summary['skipped'] == 1 and 'owner has changed' in events[0]['skipped']
    assert not marker.exists()
    with sqlite3.connect(db) as connection:
        connection.execute('UPDATE jobs SET state=? WHERE job_id=?', ('ACCEPTED', winner[1].name))
    entry['trial']['quote']['value']['numerator'] = 6
    summary = maintenance.run(parts, storage_lock, [entry], enabled=True, progress=events.append)
    assert summary['skipped'] == 1 and 'fixed request price' in events[-1]['skipped']
    assert not marker.exists()
    entry['trial']['quote']['value']['numerator'] = 5
    summary = maintenance.run(parts, storage_lock, [entry], enabled=True, progress=events.append)
    assert summary['removed'] == 1
    assert verified_accepted_result(*trial[:3])


def test_registered_price_cost_uses_the_saved_axes(tmp_path):
    from retire_rpe_pbs_q3_certificates import _check_quote
    from trottertracks.rpe_q3_certificate_removal import _sha

    cid = 'c'*64
    config_sha = 'd'*64
    signal_sha = 'f'*64
    case = tmp_path/'cases'/cid
    case.mkdir(parents=True)
    registration = case/'REGISTERED_PRICES.json'
    axes = [dict(m=0, axis=axis, kind='DIRECT_COMPILED_RZ', status='ADMITTED',
                 price_evidence={'receipt':'fixed'}, unit_price_RZ={'numerator': cost, 'denominator': 1})
            for axis,cost in (('X',2),('Y',3))]
    write(registration, {'compiler':'fixed', 'signal_packet_sha256':signal_sha, 'methods':{
        'Full PF':{'configuration_id':cid, 'configuration_sha256':config_sha, 'axes':axes}}})
    request = dict(configuration_id=cid, method='FULL_PF', N_X=[4], N_Y=[2],
                   route={'binding':{'compiler':'fixed'},'configurations':{cid:{
                       'configuration':{'sha256':config_sha},'signal_packet':{'sha256':signal_sha}}}})
    cost = {'numerator':14,'denominator':1}
    quote = dict(source={'registered_sha256':_sha(registration)}, model='RZ',
                 lower=cost, upper=cost, value=cost)
    _check_quote(tmp_path, request, quote, 'conservative')
    request['N_Y'] = [3]
    with pytest.raises(InvalidRemoval, match='saved compiled price'):
        _check_quote(tmp_path, request, quote, 'point')
