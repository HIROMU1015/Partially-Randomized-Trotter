import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from build_rpe_hchain_search_map import PASS, bound, configuration_rows, render


def test_saved_partition_allocations_and_exact_shot_deduplication():
    point = dict(configuration_id='c', N_X=[12]*13, N_Y=[13]*13, status=PASS)
    outside_grid = dict(point, N_Y=[15]*13)
    explicit = dict(point, M=12, N_Y=[16]*13)
    other_horizon = dict(point, N_X=[12]*12, N_Y=[13]*12)
    configuration = dict(configuration_id='c', M=12, allocations=[point])
    result = dict(by_configuration=[configuration], evaluated=[point, outside_grid, explicit, other_horizon])
    assert list(configuration_rows(result)) == [(configuration, [point, outside_grid, explicit])]
    assert configuration['allocations'] == [point]
    assert bound(dict(numerator='1', denominator='10000')) == '1.0000000E-4'


def test_offline_html_preserves_saved_best_and_molecule_scope(tmp_path):
    run = tmp_path / 'search-test'
    run.mkdir()
    scope = dict(system='H8', h='0.1', methods={'PR_DF': dict(width_over_h=[1, 2], kappas=[1, 2])})
    config = dict(configuration_id='cfg<script>', M=1, configuration=dict(width_over_h=1, L_D=2))
    point = dict(config, N_X=[5], N_Y=[5], status=PASS, cost=dict(numerator=125, denominator=1))
    report = dict(methods={'PR_DF': dict(best=point, stop_reason='PBS_BLOCKS_PENDING',
                                  by_configuration=[dict(config, best=point, allocations=[point])])})
    files = {
        'APPLIED_SCOPE.json': dict(run_id=run.name, applied=dict(requested=dict(hchain_scope=scope))),
        'PROBLEM.json': dict(problem=dict(system='H8', binding=dict(rank=28))),
        'ROUND_RESULT.json': report,
    }
    for name, value in files.items():
        (run / name).write_text(json.dumps(value))
    result = run / 'ROUND_RESULT.json'
    page = render('H8', [result], tmp_path / 'map.html')
    assert 'H8 RPE 探索マップ' in page
    assert '保存時点の最良候補' in page and '<td>125</td>' in page
    assert 'cfg&lt;script&gt;' in page and 'cfg<script>' not in page
    assert 'search-test/ROUND_RESULT.json' in page
    assert 'PBS分割探索に残件あり' in page
    with pytest.raises(ValueError, match='expected a saved H6'):
        render('H6', [result], tmp_path / 'map.html')
