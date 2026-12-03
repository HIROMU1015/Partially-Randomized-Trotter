from http.client import HTTPConnection
from http.server import HTTPServer
import json
from pathlib import Path
import sys
from threading import Thread

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from serve_rpe_search_map import PAGE, handler, snapshot
from trottertracks.rpe_local0_search import write
from trottertracks.rpe_search_view import PASS, SUMMARY, publish_search_view


def saved_run(tmp_path, system):
    run = tmp_path / ('search-test-' + system)
    run.mkdir()
    scope = dict(system=system, M=[1], methods={'PR_DF': dict(width_over_h=[1, 2], prefixes='all')})
    write(run / 'APPLIED_SCOPE.json', dict(run_id=run.name, applied=dict(requested=dict(hchain_scope=scope))))
    write(run / 'PROBLEM.json', dict(problem=dict(system=system, binding=dict(rank=28))))
    return run / 'ROUND_RESULT.json'


def report(price='9007199254740993931'):
    point = dict(status=PASS, cost=price, N_X=[123], N_Y=[2**80], MSE_upper=dict(numerator='1', denominator='10000', display='0.00'))
    row = dict(configuration_id='c', M=1, configuration=dict(width_over_h=1, L_D=2), best=point,
               minimum_status='PROVISIONAL_EVALUATED_MINIMUM', allocations=[point])
    ranked = dict(configuration_id='c', M=1, cost=price)
    method = dict(evaluated_count=17, by_configuration=[row], scaled_shots=dict(
        cost_stage='EXPLORATORY_SHORTLIST', estimated_order=[ranked, ranked],
        scope_coverage=dict(requested=4, represented=1)))
    return dict(report_phase='INTERMEDIATE', methods={'PR_DF': method})


@pytest.fixture
def browser_server():
    servers = []

    def start(sources):
        server = HTTPServer(('127.0.0.1', 0), handler(sources, PAGE.read_bytes()))
        thread = Thread(target=server.serve_forever, kwargs=dict(poll_interval=0.01), daemon=True)
        thread.start()
        servers.append((server, thread))

        def get(path, headers=None):
            connection = HTTPConnection('127.0.0.1', server.server_port, timeout=2)
            try:
                connection.request('GET', path, headers=headers or {})
                response = connection.getresponse()
                body = response.read()
                if response.headers['Content-Type'].startswith('application/json'):
                    body = json.loads(body)
                return response.status, body
            finally:
                connection.close()
        return get

    yield start
    for server, thread in servers:
        server.shutdown()
        thread.join()
        server.server_close()


@pytest.mark.parametrize('width', [
    {'width_over_h': '3/2'},
    {'delta_over_h': '3/2'},
    {'delta_pf': {'numerator': 3, 'denominator': 20}, 'h': {'numerator': 1, 'denominator': 10}},
])
def test_browser_routes_read_summary_only_and_show_new_saved_results(tmp_path, browser_server, monkeypatch, width):
    result = saved_run(tmp_path, 'H8')
    summary = result.with_name(SUMMARY)
    get = browser_server([(summary, result.parent)])
    assert get('/api/summary')[1] == [dict(run=result.parent.name, available=False)]

    first = report()
    first['methods']['PR_DF']['by_configuration'][0]['configuration'] = dict(width, L_D=2)
    write(result, first)
    publish_search_view(result, first)
    mtime = summary.stat().st_mtime_ns
    publish_search_view(result, first)
    assert summary.stat().st_mtime_ns == mtime
    assert get('/')[0] == 200
    assert get('/api/summary', {'Host': 'elsewhere.test'})[0] == 403

    original = Path.read_bytes

    def guarded(path):
        assert path != result, 'browser should never read the full optimizer report'
        return original(path)

    monkeypatch.setattr(Path, 'read_bytes', guarded)
    entry, = get('/api/summary')[1]
    assert entry['live'] and not entry['stale'] and 'details' not in entry
    assert entry['metadata']['DFランク'] == '28'
    assert entry['methods'][0]['evaluated'] == 17
    assert entry['methods'][0]['mse_feasible_configurations'] == 1
    candidate, = entry['methods'][0]['candidates']
    assert candidate['cost'] == '9007199254740993931'
    assert candidate['configuration']['Δ/h'] == '3/2'
    detail = '/api/detail/0/0/0?revision=' + entry['revision']
    assert get(detail)[1] == dict(status=PASS, mse_lower=None, mse_upper='1.0000000E-4',
                                  shots_x=['123'], shots_y=[str(2**80)])
    assert get('/' + result.name)[0] == 404

    second = report('42')
    write(result, second)
    assert get('/api/summary')[1][0]['stale']
    publish_search_view(result, second)
    assert get(detail)[0] == 409
    latest, = get('/api/summary')[1]
    assert not latest['stale']
    assert latest['methods'][0]['candidates'][0]['cost'] == '42'


def test_snapshot_and_merged_legacy_counts(tmp_path, browser_server):
    result = saved_run(tmp_path, 'H6')
    output = tmp_path / 'h6-summary.json'
    data = dict(report(), partitioned_search=dict(pbs_complete=False))
    write(result, data)
    snapshot(result, output)
    get = browser_server([(output, None)])
    entry, = get('/api/summary')[1]
    assert entry['system'] == 'H6' and not entry['live']
    assert entry['methods'][0]['evaluated'] is None
    assert entry['methods'][0]['represented'] == 1


def test_display_write_failure_does_not_propagate(tmp_path, monkeypatch, caplog):
    from trottertracks import rpe_local0_search

    result = saved_run(tmp_path, 'H4')
    data = report()
    write(result, data)

    def no_space(*args, **kwargs):
        raise OSError('Mock disk full')

    monkeypatch.setattr(rpe_local0_search, 'write', no_space)
    publish_search_view(result, data)
    assert 'could not be saved' in caplog.text
    assert json.loads(result.read_bytes()) == data


@pytest.mark.parametrize('system', ['H2','H4','H6','H8'])
def test_logical_run_id_supports_nested_directory_not_unrelated_scope(tmp_path,system):
    result=saved_run(tmp_path,system)
    logical=result.parent.name
    nested=tmp_path/'run'
    result.parent.rename(nested)
    result=nested/result.name
    data=report();write(result,data)
    publish_search_view(result,data,logical_run_id='unrelated')
    assert not result.with_name(SUMMARY).exists()
    publish_search_view(result,data,logical_run_id=logical)
    from serve_rpe_search_map import load_view
    view,stale=load_view(result.with_name(SUMMARY),nested)
    assert view['run']==logical and not stale
    applied=json.loads((nested/'APPLIED_SCOPE.json').read_text())
    applied['run_id']='unrelated'
    write(nested/'APPLIED_SCOPE.json',applied)
    with pytest.raises(ValueError):
        load_view(result.with_name(SUMMARY),nested)
