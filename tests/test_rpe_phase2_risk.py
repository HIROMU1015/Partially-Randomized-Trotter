"""Use the pinned oracle in a separate process to preserve its import environment."""
from pathlib import Path
import os
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_fixed_decoder_oracle():
    from test_rpe_large_shot_bounds import FIXTURE
    if not (FIXTURE/'tests/check_rpe_total_decoder_risk.py').is_file():
        pytest.skip('set RPE_LARGE_SHOT_FIXED_VIEW to the cbc471c913 source and tests')
    subprocess.run([sys.executable, '-B', __file__, str(FIXTURE)],check=True)


def run(view):
    import math
    import random
    from fractions import Fraction as F
    sys.path[:0] = [str(view/'src'),str(view/'tests')]
    os.environ['GIT_DIR'] = subprocess.check_output(
        ['git','-C',str(ROOT),'rev-parse','--absolute-git-dir'], text=True).strip()
    from check_rpe_total_decoder_risk import CASES, make, oracle, R
    import trottertracks
    trottertracks.__path__.append(str(ROOT/'src/trottertracks'))
    from trottertracks import rpe_phase2_risk as phase
    from trottertracks import rpe_large_shot_bounds as old_kernel

    def compare(raws, vector, h, target, full_matrix):
        args = make(vector=vector, raws=raws, target=target)
        args['config']['spec']['h'] = h
        exact = oracle(args)['mse']
        rows = [dict(m=i,raw=dict(real=x,imag=y),N_X=n,N_Y=n)
                for i,((x,y),n) in enumerate(zip(raws,vector))]
        old = old_kernel.refine(rows,h=h,target=target,risk=R.D,total=R,
                                threshold=F(1),probability_rule=R.D.EXACT_AFFINE, maximum_round_cells=16,
                                maximum_round_pairs=16)
        baseline = tuple(R.a.exact_scalar(old[k]) for k in ('MSE_lower','MSE_upper'))
        job = ('PR-DF',[dict(m=i,signal=dict(raw=r['raw'])) for i,r in enumerate(rows)],vector,'synthetic',1,h,target)
        for pairs in ((0,7,40,10**6) if full_matrix else (40,)):
            prev = baseline
            for frontier in (0,1,3,65536):
                proof = phase.compute(job,frontier=frontier,pairs=pairs,previous_bounds=[prev],threshold=1)
                lo,hi = F(proof['MSE_lower']),F(proof['MSE_upper'])
                assert prev[0]<=lo<=exact<=hi<=prev[1], (h,target,frontier,pairs)
                prev = lo,hi
        proof = phase.compute(job,frontier=10000,pairs=10**6,threshold=1)
        lo,hi = map(F,proof['certificate']['raw_bounds'])
        assert lo<=exact<=hi
        if all(v in (0.,.25,-.5,.5,-.25,1.,-1.) for p in raws for v in p):
            assert lo==hi==exact

    for spec in CASES.values():
        compare(spec['raws'],spec['vector'],10.,spec.get('target',0.),True)
    rng = random.Random(20261211)
    for i in range(200):
        n = 1+i%2
        raws = [(rng.choice([-.5,-.25,0.,.25,.5]),rng.choice([-.5,-.25,0.,.25,.5])) for _ in range(n)]
        compare(raws,[rng.choice((1,2,3)) for _ in range(n)],rng.choice((.125,1.,10.)),
                rng.choice((-.25,0.,.25)),False)
    # At the principal cut a reachable successor wraps to the opposite sign.
    val = math.pi-.1
    loss = (F(-(-math.pi+.2))-F(-val))**2
    cap,edge = R.loss_range(1.,-val)
    lower,upper = phase.loss_bounds(val.hex(),0,1,F(1),F(-val),R,cap,edge)
    assert lower<=loss<=upper and loss>F(2)**2  # a guardless local cap fails
    from unittest.mock import patch
    with patch.object(R,'PI_LO',F(1000)):
        _,guardless = phase.loss_bounds(val.hex(),0,1,F(1),F(-val),R,cap,edge)
    assert guardless < loss
    # A deterministic single-shot law has zero error when its target is its decoded energy.
    target = -float(R.T.initial(__import__('numpy').array([math.pi/4]),__import__('numpy').array([False]))[0])
    direct = ('PR-DF',[dict(m=0,signal=dict(raw=dict(real=1.,imag=1.)))],[1],'negative control',1,1.,target)
    saved = phase.loss_bounds
    def wrong_sign(*args):
        lower,upper = saved(*args)
        return upper,upper
    with patch.object(phase,'loss_bounds',wrong_sign):
        invalid = phase.compute(direct,frontier=0,pairs=0,threshold=1)
    assert F(invalid['MSE_lower'])>0
    assert oracle(dict(make(vector=[1],raws=[(1.,1.)],target=target),
                       config=dict(spec=dict(h=1.))))['mse']==0
    # An incorrect positive signed distance inside the reachable interval excludes zero loss.
    lo,hi = phase.loss_bounds(0.0.hex(),0,1,F(1),F(0),R,*R.loss_range(1.,0.))
    assert lo==0 and hi>0


if __name__=='__main__':
    run(Path(sys.argv[1]))
