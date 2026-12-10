import gzip
import hashlib
import json
import os

import pytest

from trottertracks import rpe_accepted_history, rpe_method_optimizer, rpe_q3_worker
from trottertracks.rpe_local0_search import write
from trottertracks.rpe_saved_report import (
    PREVIOUS_LOG, archive_path, compact_report, previous_archive_path, read_saved_report, report_sha256,
    read_method_checkpoint, restore_report, retire_previous_archive, saved_report_path,
    write_method_checkpoint, write_report_archive,
)


def test_closed_report_roundtrip_preserves_raw_json_and_metadata(tmp_path):
    report = tmp_path / 'ROUND_RESULT.json'
    document = dict(methods={'FULL_PF': dict(resume_records=[dict(job='retained', value='x' * 100_000)])})
    raw = (json.dumps(document, indent=2) + '\n').encode()
    report.write_bytes(raw)
    report.chmod(0o640)
    timestamp_ns = 1796000000000000000
    os.utime(report, ns=(timestamp_ns, timestamp_ns))
    digest = hashlib.sha256(raw).hexdigest()

    assert compact_report(report, prepare=True)['original_sha256'] == digest
    assert saved_report_path(report) == report
    assert compact_report(report)['original_sha256'] == digest
    assert not report.exists()
    stored = saved_report_path(report)
    assert stored == archive_path(report)
    assert rpe_q3_worker.read(report) == document
    assert rpe_method_optimizer.load_json(report) == document
    assert rpe_accepted_history._index(stored, rpe_accepted_history._identity(stored)) == {
        ('FULL_PF', 'retained'): document['methods']['FULL_PF']['resume_records']
    }
    assert restore_report(report)
    assert report.read_bytes() == raw
    assert report.stat().st_mode & 0o777 == 0o640
    assert report.stat().st_mtime_ns == timestamp_ns


def test_resume_checkpoint_matches_the_published_report_revision(tmp_path, monkeypatch):
    from trottertracks import rpe_saved_report as reports

    path = tmp_path/'ROUND_RESULT.json'
    row = dict(stop_reason='UNKNOWN_RESULT', execution_holds=[{'configuration_id': 'a'}])
    original = {'PR_DF': row}
    write_report_archive(path, {'methods': original})
    # A previous worker release wrote only stop reasons in this same file.
    sidecar = reports.methods_sidecar_path(path)
    sidecar.write_text(json.dumps(dict(revision=reports.report_revision(archive_path(path).stat()),
                                      methods={'PR_DF': {'stop_reason': row['stop_reason']}})))
    assert read_method_checkpoint(path) == original  # Migrate an archive from a previous release.
    read = reports.read_saved_report
    with monkeypatch.context() as patch:
        patch.setattr(reports, 'read_saved_report', lambda path: pytest.fail('full report read'))
        assert read_method_checkpoint(path) == original
    # A crash after writing a new report leaves the old checkpoint behind.
    replacement = {'PR_DF': dict(stop_reason='WAITING_FOR_INPUTS', execution_holds=[])}
    write(path, {'methods': replacement})
    assert read_method_checkpoint(path) == replacement
    assert read(path)['methods'] == replacement
    assert write_method_checkpoint(path, replacement) == replacement


def test_resume_checkpoint_rechecks_report_replaced_during_sidecar_read(tmp_path, monkeypatch):
    from pathlib import Path
    from trottertracks import rpe_saved_report as reports

    path = tmp_path/'ROUND_RESULT.json'
    previous = {'PR_DF': dict(stop_reason='UNKNOWN_RESULT', execution_holds=[{'configuration_id': 'old'}])}
    current = {'PR_DF': dict(stop_reason='UNRESOLVED_SCALED_SCOPE', execution_holds=[])}
    write(path, {'methods': previous})
    write_method_checkpoint(path, previous)
    sidecar = reports.methods_sidecar_path(path)
    read_bytes = Path.read_bytes
    replaced = False

    def replace_during_read(file):
        nonlocal replaced
        content = read_bytes(file)
        if file == sidecar and not replaced:
            replaced = True
            write(path, {'methods': current})
        return content

    monkeypatch.setattr(Path, 'read_bytes', replace_during_read)
    assert read_method_checkpoint(path) == current
    assert replaced


def test_existing_archive_of_different_report_is_kept_as_a_previous_version(tmp_path):
    report = tmp_path / 'ROUND_RESULT.json'
    earlier = (json.dumps(dict(methods={}, value='x' * 100_000)) + '\n').encode()
    report.write_bytes(earlier)
    compact_report(report, prepare=True)
    packed = archive_path(report)
    old_bytes, old_mtime = packed.read_bytes(), packed.stat().st_mtime_ns
    current = (json.dumps(dict(methods={'FULL_PF': {}}, value='y' * 100_000)) + '\n').encode()
    report.write_bytes(current)
    assert read_saved_report(report) == json.loads(current)  # readers open the ordinary name first

    data = compact_report(report)
    previous = data['previous']
    kept = tmp_path / previous['previous']
    assert kept == previous_archive_path(report, hashlib.sha256(earlier).hexdigest())
    assert kept.name.startswith('ROUND_RESULT.previous-') and kept.name.endswith('.json.gz')
    assert kept.read_bytes() == old_bytes and kept.stat().st_mtime_ns == old_mtime
    assert gzip.decompress(kept.read_bytes()) == earlier
    assert previous['archive_sha256'] == hashlib.sha256(old_bytes).hexdigest()
    assert previous['current_sha256'] == data['original_sha256'] == hashlib.sha256(current).hexdigest()
    logged, = [json.loads(line) for line in (tmp_path / PREVIOUS_LOG).read_text().splitlines()]
    assert logged == previous
    assert not report.exists() and gzip.decompress(packed.read_bytes()) == current
    assert read_saved_report(report) == json.loads(current)
    assert saved_report_path(report) == packed


def test_retiring_a_previous_archive_resumes_and_refuses_a_name_collision(tmp_path):
    report = tmp_path / 'ROUND_RESULT.json'
    report.write_text(json.dumps(dict(value='x' * 50_000)))
    compact_report(report, prepare=True)
    packed = archive_path(report)
    earlier = report_sha256(packed)
    report.write_text(json.dumps(dict(value='y' * 50_000)))
    kept = previous_archive_path(report, earlier)
    os.link(packed, kept)  # stopped after linking the previous name
    assert retire_previous_archive(report)['previous'] == kept.name
    assert kept.exists() and not packed.exists()
    assert retire_previous_archive(report) is None  # nothing left to retire
    assert compact_report(report, prepare=True)['prepared']
    assert retire_previous_archive(report) is None  # the archive now holds the ordinary report

    report.write_text(json.dumps(dict(value='z' * 50_000)))
    occupied = previous_archive_path(report, report_sha256(packed))
    occupied.write_bytes(b'another file')
    with pytest.raises(ValueError, match='Another previous'):
        compact_report(report)
    assert packed.exists() and report.exists() and occupied.read_bytes() == b'another file'


def test_final_report_archive_matches_the_ordinary_compact_report(tmp_path):
    report = tmp_path / 'ROUND_RESULT.json'
    intermediate = dict(report_phase='INTERMEDIATE', methods={'FULL_PF': dict(best=None)})
    final = dict(methods={'FULL_PF': dict(best='1/3', resume_records=[dict(job='j', value='κ' * 50_000)])})
    write(report, intermediate, compact=True)
    ordinary = tmp_path / 'ordinary' / 'ROUND_RESULT.json'
    write(ordinary, final, compact=True)

    assert write_report_archive(report, final) is True
    assert not report.exists()
    assert saved_report_path(report) == archive_path(report)
    assert gzip.decompress(archive_path(report).read_bytes()) == ordinary.read_bytes()
    assert read_saved_report(report) == final == rpe_q3_worker.read(report)
    assert report_sha256(report) == hashlib.sha256(ordinary.read_bytes()).hexdigest()
    # Unchanged bytes are not rewritten; a resumed session's final replaces the archive.
    before = archive_path(report).stat().st_mtime_ns
    assert write_report_archive(report, final) is False
    assert archive_path(report).stat().st_mtime_ns == before
    write(report, intermediate, compact=True)
    assert write_report_archive(report, final) is True and not report.exists()
    changed = dict(final, held_tasks=[])
    assert write_report_archive(report, changed) is True
    assert read_saved_report(report) == changed
    assert not [path for path in tmp_path.iterdir() if path.name.startswith('.round-report-')]
    # Closed-part maintenance has nothing left to compact; a fixed reader can restore it.
    assert compact_report(report) is None
    assert restore_report(report)
    assert json.loads(report.read_bytes()) == changed


@pytest.mark.parametrize('failures, recovers', [(2, True), (99, False)])
def test_a_report_replaced_on_another_nfs_client_is_reopened(tmp_path, monkeypatch, failures, recovers):
    import errno
    import io

    from trottertracks import rpe_saved_report

    report = tmp_path / 'RESULTS.json'
    write(report, dict(changes=7))
    real = rpe_saved_report.open_saved_report
    calls = []

    class Stale(io.BytesIO):
        def read(self, *args):
            raise OSError(errno.ESTALE, 'Stale file handle')

    def flaky(path):
        calls.append(path)
        return Stale() if len(calls) <= failures else real(path)

    monkeypatch.setattr(rpe_saved_report, 'open_saved_report', flaky)
    monkeypatch.setattr(rpe_saved_report.time, 'sleep', lambda seconds: None)
    if recovers:
        assert read_saved_report(report) == dict(changes=7)
        assert rpe_q3_worker.read(report) == dict(changes=7)
    else:
        with pytest.raises(OSError) as raised:
            read_saved_report(report)
        assert raised.value.errno == errno.ESTALE
        assert len(calls) == rpe_saved_report._STALE_RETRIES + 1


def test_other_read_errors_are_not_retried(tmp_path):
    with pytest.raises(FileNotFoundError):
        read_saved_report(tmp_path / 'missing.json')
