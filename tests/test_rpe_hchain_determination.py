from pathlib import Path
import sqlite3

from trottertracks.rpe_hchain_determination import PASS, phase1_wave, record_wave
from trottertracks.rpe_hchain_adaptive_scope import _kappa_evidence
from trottertracks.rpe_schedule_search import adaptive_kappa_points


def fixture():
    cases = {cid: dict(id=cid, M=0, method='PR_DF', rounds=[dict(id=cid)]) for cid in 'abc'}
    current = {(cid,ax):dict(stage='P4',lo='1',hi='2',point='1') for cid in cases for ax in 'XY'}
    rows = [dict(configuration_id=cid, signal_closure={'0':dict(status='WITHIN_STRICT_TOLERANCE')},
                 allocations=[dict(status=mse, N_X=[n], N_Y=[n], smallest_grid_k=1)])
            for cid,mse,n in [('a',PASS,1), ('b','INCONCLUSIVE',2), ('c','INCONCLUSIVE',1)]]
    return cases,rows,current


def test_dominance_provisional_and_restart(tmp_path):
    cases,rows,current = fixture()
    groups, projected = phase1_wave(cases,rows,current)
    g = groups['PR_DF/0']
    assert g['phase1_complete']
    assert [e['configuration_id'] for e in g['dominated_inconclusive']]==['b']
    assert [e['configuration_id'] for e in g['allocations']]==['a','c']
    point, settled = _kappa_evidence(projected[-1])
    assert settled and point['best'] is None
    points = [dict(point,kappa=k) for k in ('1','11/10','6/5')]
    assert adaptive_kappa_points(points)[1]!='WAITING_FOR_POINT'
    assert 'determination_kappa' not in rows[2]
    for _ in range(2):
        record_wave(tmp_path,'policy',groups)
    with sqlite3.connect(tmp_path/'PHASE2_SHORTLIST.sqlite3') as db:
        assert db.execute('select count(*) from waves').fetchone()==(1,)


def test_quiescence_waits_and_closure():
    cases,rows,current = fixture()
    del current['c','X']
    rows[0].pop('signal_closure')
    groups,_ = phase1_wave(cases,rows,current)
    group = groups['PR_DF/0']
    assert not group['phase1_complete'] and not group['dominated_inconclusive']
    assert group['incumbent'] is None and group['provisional_incumbent']['closure']
    current['c','X'] = dict(stage='P1',lo=999,hi=999,point=999)
    groups,projected = phase1_wave(cases,rows,current)
    c = groups['PR_DF/0']['allocations'][-1]
    assert c['lower']=='1' and c['upper'] is None and c['point'] is None
    for field, value in [('adaptive_shots', dict(wait='PRICE_WAIT')), ('allocations', [])]:
        changed = [dict(rows[0],**{field:value}),*rows[1:]]
        assert not phase1_wave(cases,changed,current)[0]['PR_DF/0']['phase1_complete']
