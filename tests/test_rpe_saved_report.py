import gzip
import hashlib
import json
import os

import pytest

from trottertracks import rpe_accepted_history, rpe_method_optimizer, rpe_q3_worker
from trottertracks.rpe_local0_search import write
from trottertracks.rpe_saved_report import (
    archive_path, compact_report, read_saved_report, report_sha256, restore_report, saved_report_path,
    write_report_archive,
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


def test_existing_archive_of_different_report_cannot_retire_raw_path(tmp_path):
    report = tmp_path / 'ROUND_RESULT.json'
    report.write_text(json.dumps(dict(methods={}, value='x' * 100_000)))
    compact_report(report, prepare=True)
    report.write_text('{}')
    with pytest.raises(ValueError, match='differs'):
        compact_report(report)
    assert report.read_text() == '{}'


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
