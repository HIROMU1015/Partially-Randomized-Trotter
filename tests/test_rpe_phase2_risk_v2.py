"""Exact arithmetic and V1-equivalence checks (fixed decoder fixture)."""
from fractions import Fraction
import os
from pathlib import Path
import random
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_integer_weights():
    from trottertracks.rpe_phase2_risk_v2 import integer_weights
    rng = random.Random(20261211)
    for bits in (1,80,255,256,257,1000,80000):
        for uneven in (False,True):
            den = 1<<bits
            if uneven: den -= 1
            xs = [0,1,den//2,den-1]+[rng.randrange(den) for _ in range(6)]
            ys = [0,1]+[rng.randrange(den) for _ in range(8)]
            unit,weights = integer_weights(xs,ys,den)
            assert weights == [x*y*unit//den for x in xs for y in ys]
    # exact boundary and uneven numerator magnitudes
    d = 1<<10000
    unit,weights = integer_weights([0,1,d-1,d],[0,1,2,3],d)
    assert weights == [x*y*unit//d for x in [0,1,d-1,d] for y in [0,1,2,3]]


def test_fixed_equivalence():
    from test_rpe_large_shot_bounds import FIXTURE
    if not (FIXTURE/'tests/check_rpe_total_decoder_risk.py').is_file():
        pytest.skip('requires the fixed decoder view')
    subprocess.run([sys.executable,'-B',__file__,str(FIXTURE)],check=True)


def run(view):
    sys.path[:0] = [str(view/'src'),str(view/'tests')]
    os.environ['GIT_DIR'] = subprocess.check_output(
        ['git','-C',str(ROOT),'rev-parse','--absolute-git-dir'],text=True).strip()
    from check_rpe_total_decoder_risk import CASES,R,make,oracle
    import trottertracks
    trottertracks.__path__.append(str(ROOT/'src/trottertracks'))
    from trottertracks.rpe_phase2_risk import compute as v1
    from trottertracks.rpe_phase2_risk_v2 import compute as v2, rank_estimate
    from trottertracks.rpe_phase2_terminal_bound import lower_bound
    def compare(raws,shots,target,h):
        job = ('PR-DF',[dict(m=m,signal=dict(raw=dict(real=x,imag=y)))
                        for m,(x,y) in enumerate(raws)],shots,'synthetic',1,h,target)
        for frontier,pairs,cells in ((0,0,16),(1,7,16),(3,40,16),(12,512,81),(65536,100000,16)):
            kw = dict(frontier=frontier,pairs=pairs,round_cells=cells,
                      threshold=Fraction(1,10),risk=R.D,total=R)
            stages=[]
            old,new = v1(job,**kw),v2(job,**kw,on_round=lambda state,info: stages.append(
                (state[0],dict(state[1]),state[2],state[3],list(state[4]))))
            for k in ('MSE_lower','MSE_upper','pairs','status'):
                assert old[k]==new[k], (raws,shots,kw,k)
            for k in ('raw_bounds','retained_loss'):
                assert old['certificate'][k]==new['certificate'][k]
            def drops(r):
                return {(row['completed'],row['state_hex']):row['mass'] for row in r['certificate']['dropped']}
            assert drops(old)==drops(new)
            if stages:
                assert v2(job,**kw,restart=stages[0])==new
        m = rank_estimate(job,allocation='artificial',threshold=Fraction(1,10),risk=R.D,total=R)
        assert m==rank_estimate(job,allocation='artificial',threshold=Fraction(1,10),risk=R.D,total=R)
        assert m['ranking_only'] and m['ci95'][0]<=m['mean']<=m['ci95'][1]
    for case in CASES.values():
        raws,shots,target=case['raws'],case['vector'],case.get('target',0.)
        compare(raws,shots,target,10.)
        args=make(vector=shots,raws=raws,target=target)
        args['config']['spec']['h']=10.
        exact=oracle(args)['mse']
        inputs=[dict(m=m,signal=dict(raw=dict(real=x,imag=y))) for m,(x,y) in enumerate(raws)]
        job=('PR-DF',inputs,shots,'synthetic',1,10.,target)
        for window in (4,16384):
            lower=Fraction(lower_bound(job,risk=R.D,total=R,round_cells=window)['MSE_lower'])
            assert 0 <= lower <= exact
            if len(shots)==1 and window==16384:
                assert lower==exact
    rng = random.Random(20261211)
    for i in range(32):
        rounds = 1+i%3
        raws = [(rng.uniform(-1,1),rng.uniform(-1,1)) for _ in range(rounds)]
        compare(raws,[rng.choice((1,4,9,16)) for _ in raws],rng.choice((0.,-.25,.25)),rng.choice((.125,1.,10.)))


if __name__=='__main__':
    run(Path(sys.argv[1]))
