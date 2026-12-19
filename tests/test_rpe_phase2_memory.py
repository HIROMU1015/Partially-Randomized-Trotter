from trottertracks.rpe_phase2_memory import V2Memory, bucket


def test_v2_sparse_buckets_use_the_whole_parent_then_keep_every_peak():
    for mol in ('H6', 'H8'):
        table = V2Memory(mol)
        a = dict(method='PR_DF', formula='4th', prefix=6, rounds=[0]*11)
        b = dict(a, prefix=7)
        table.observe(dict(a, prefix=0), 5000)
        assert table.reservation(a, 1.25, 42) == 42
        table.observe(b, 1000)
        table.observe(dict(a, formula='2nd'), 2000)
        table.observe(a, 101)
        for _ in range(18):
            table.observe(a, 80)
        assert table.reservation(a, 1.25, 42) == (2500 if mol == 'H6' else 1250)
        table.observe(a, 90)
        assert table.reservation(a, 1.25, 42) == 127
        table.observe(a, 123)
        assert table.reservation(a, 1.25, 42) == 154
        assert table.reservation(dict(a, prefix=0), 1.25, 42) == 42


def test_v2_split_and_horizon_boundaries():
    a = dict(method='PR_DF', formula='4th(m5_best)', prefix=3, rounds=[0]*11)
    assert bucket('H6', a) == bucket('H6', dict(a, prefix=5))
    assert bucket('H6', a) != bucket('H6', dict(a, rounds=[0]*12))
    assert bucket('H6', a) != bucket('H6', dict(a, prefix=6))
    assert bucket('H8', a) == bucket('H8', dict(a, prefix=4))
    assert bucket('H8', a) != bucket('H8', dict(a, rounds=[0]*10))
    assert bucket('H8', dict(a, prefix=13)) == bucket('H8', dict(a, prefix=27))
    for mol in ('H6', 'H8'):
        table = V2Memory(mol)
        pf = dict(a, method='FULL_PF')
        table.observe(pf, 400)
        assert table.reservation(a, 1.25, 42) == 42
        assert table.reservation(pf, 1.25, 42) == 500


def test_extra_charge_uses_original_split_bands_and_only_first_pass():
    from trottertracks.rpe_phase2_memory import backfill_bytes, v2_band
    case = dict(method='PR_DF', formula='4th', prefix=3, rounds=[None]*12)
    band = v2_band(case)
    assert band == v2_band(dict(case, prefix=5, rounds=[None]*9))
    assert band != v2_band(dict(case, prefix=6))
    ratios = {'V2': {band: .25}}
    t = dict(precision_adapter=True, memory=13, v2_band=band)
    assert backfill_bytes(t, ratios)==4
    assert backfill_bytes(dict(t, diagnostic='source'), ratios)==13
    assert backfill_bytes(dict(t, v2_band='unknown'), ratios)==13
    assert backfill_bytes(t, None)==13
    assert backfill_bytes(dict(memory=32), ratios, t)==8


def test_first_tree_peaks_need_twenty_and_do_not_change_second():
    for molecule in ('H6','H8'):
        table = V2Memory(molecule)
        case = dict(method='PR_DF',formula='4th',prefix=4,rounds=[0]*10)
        table.observe(case,1000)
        for _ in range(19):
            table.observe_first(case,101)
        assert table.first_reservation(case,1.25,1250)==1250
        table.observe_first(case,90)
        assert table.first_reservation(case,1.25,1250)==127
        assert table.reservation(case,1.25,0)==1250


def test_h8_peak_admission_uses_the_lease_for_shared_limits():
    from trottertracks.rpe_phase2_memory import h8_peak_backfill_bytes
    ops = dict(live_memory_backfill=True, live_cpu_backfill=True)
    task = dict(kind='PREPARATION:compile', memory=100)
    cap = dict(task_memory=100, min_available=1000, peak_ratios={task['kind']: [[4, .8]]})
    assert h8_peak_backfill_bytes(task, ops, cap, 1000) is None
    cap['peak_backfill'] = True
    assert h8_peak_backfill_bytes(task, ops, cap, 1000) == 80
    assert h8_peak_backfill_bytes(dict(task, memory=101), ops, cap, 1000) is None
    assert h8_peak_backfill_bytes(task, ops, cap, 999) is None
    assert h8_peak_backfill_bytes(task, dict(ops, live_cpu_backfill=False), cap, 1000) is None
    dedicated = dict(large_backfill=True, peak_backfill=True, peak_ratios=cap['peak_ratios'])
    assert h8_peak_backfill_bytes(task, ops, dedicated, 1000) == 80
