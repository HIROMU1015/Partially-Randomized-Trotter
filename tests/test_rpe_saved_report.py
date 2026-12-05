import hashlib
import json
import os

import pytest

from trottertracks import rpe_accepted_history, rpe_method_optimizer, rpe_q3_worker
from trottertracks.rpe_saved_report import archive_path, compact_report, restore_report, saved_report_path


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
