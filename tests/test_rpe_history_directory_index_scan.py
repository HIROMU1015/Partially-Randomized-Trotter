"""Rescanning a large prior job directory uses readdir identities, not one stat per job."""
import json
import os

from trottertracks import rpe_plan_history_cache as history


class _NoStatEntry:
    def __init__(self, entry):
        self._entry = entry

    def __getattr__(self, name):
        return getattr(self._entry, name)

    def stat(self, *args, **kwargs):
        if self._entry.is_symlink():
            return self._entry.stat(*args, **kwargs)
        raise AssertionError('a per-entry stat makes each NFS rescan O(jobs) round trips')


class _NoStatScan:
    def __init__(self, directory):
        self._scan = _real_scandir(directory)

    def __enter__(self):
        return (_NoStatEntry(entry) for entry in self._scan.__enter__())

    def __exit__(self, *exc):
        return self._scan.__exit__(*exc)


_real_scandir = os.scandir


def test_directory_rescan_keeps_stat_identities_without_per_entry_stat(tmp_path, monkeypatch):
    directory = tmp_path/'jobs'/'PR_DF'
    for index in range(5):
        job = directory/f'job{index}'
        job.mkdir(parents=True)
        (job/'REQUEST.json').write_text(json.dumps({'configuration_id': f'cfg{index}'}))
    (directory/'not-a-job.txt').write_text('ignored')
    outside = tmp_path/'elsewhere'/'linked'
    outside.mkdir(parents=True)
    (outside/'REQUEST.json').write_text(json.dumps({'configuration_id': 'cfg-linked'}))
    (directory/'linked').symlink_to(outside)
    monkeypatch.setattr(history.os, 'scandir', _NoStatScan)
    with history.HistoryCache(tmp_path/'cache.sqlite3') as cache:
        index = cache.refresh_directory(directory, history._directory_version(directory), None, None)
    expected = {}
    for name in [f'job{i}' for i in range(5)] + ['linked']:
        info = os.stat(directory/name)
        expected[name] = (info.st_dev, info.st_ino)
    assert {name: tuple(value[0]) for name, value in index.names.items()} == expected
    assert {name: value[1] for name, value in index.names.items()} == {
        **{f'job{i}': f'cfg{i}' for i in range(5)}, 'linked': 'cfg-linked'}
