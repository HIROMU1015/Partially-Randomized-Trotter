"""Artificial shared-cache demand hints; no DP or scientific calculation."""
from unittest.mock import patch
from trottertracks import rpe_dp_prefix_reuse as C


def test_shared_admission_window_is_independent_of_node_wall_clock(tmp_path):
    key='2'*64
    one, other = C.PrefixStore(tmp_path), C.PrefixStore(tmp_path)
    with patch.object(C.PrefixStore, '_filesystem_now', return_value=100.):
        with patch.object(C.time,'time',return_value=1000.):
            one.observe([key], 600)
        with patch.object(C.time,'time',return_value=2000.):
            other.observe([key], 600)
            assert other.admit(key,600)
    with patch.object(C.PrefixStore,'_filesystem_now',return_value=701.):
        assert not one.admit(key,600)


def test_real_filesystem_hint_and_legacy_hint_migration(tmp_path):
    key='3'*64
    store=C.PrefixStore(tmp_path, max_bytes=500)
    (tmp_path/'.prefix-admissions.json').write_text('{"'+key+'":[99999999999,2]}')
    assert not store.admit(key,600)
    store.observe([key],600)
    assert not store.admit(key,600)
    store.observe([key],600)
    assert store.admit(key,600)
    assert sum(p.stat().st_size for p in tmp_path.iterdir()) <= store.max_bytes
