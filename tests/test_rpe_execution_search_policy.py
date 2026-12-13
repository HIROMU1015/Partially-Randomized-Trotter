"""The independent PBS search policy carries the distributed controller_parallel flag."""
from types import SimpleNamespace

import pytest

from trottertracks.rpe_method_optimizer import execution_search_policy


@pytest.mark.parametrize('flag', [True, False, None])
def test_distributed_controller_parallel_reaches_the_selector(flag, monkeypatch):
    monkeypatch.setenv('RPE_PBS_INDEPENDENT_PREPARATION', '1')
    distributed = dict(finish_small_scaled_points=True, work_conserving_search=True)
    if flag is not None:
        distributed['controller_parallel'] = flag
    executor = SimpleNamespace(distributed=distributed, _independent_local_host=lambda host: host == 'local')
    search = execution_search_policy({'rule': 'RPE_SCALED_SHOTS_V1'}, executor)
    assert search.get('controller_parallel') is (True if flag else None)
    assert search['finish_small_scaled_points'] and search['q3_execute_during_input_wait']


def test_non_independent_executor_keeps_the_saved_search():
    executor = SimpleNamespace(distributed=dict(controller_parallel=True))
    saved = {'rule': 'RPE_SCALED_SHOTS_V1'}
    assert execution_search_policy(saved, executor) == saved
