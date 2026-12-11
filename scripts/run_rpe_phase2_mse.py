"""Evaluate one versioned phase-two MSE request against its original fixed H-chain inputs."""
import argparse
from fractions import Fraction
import json
from pathlib import Path
import sys

import rpe_hchain_q3 as phase1
from trottertracks.rpe_price_policy import fraction
from trottertracks.rpe_phase2_decision import allocation_id
from trottertracks.rpe_phase2_risk import VERSION, compute


def evaluate(action, original, prior, previous=(), *, fixed_modules=None):
    if (action['kind']!='MSE' or action['phase']!=2 or action['evaluator']!=VERSION
            or allocation_id(original)!=action['allocation'] or prior['status']!='INCONCLUSIVE'
            or prior['request_id']!=original['request_id']):
        raise ValueError('Phase-two MSE refinement requires the matching original inconclusive outcome')
    name,rows,shots,h,target,source,_ = phase1.request_inputs(original)
    def refine(risk,total):
        bounds = [str(fraction(prior['MSE_lower'])),str(fraction(prior['MSE_upper']))]
        frontier = action['frontier']
        budget = min((shots[0]+1)**2,16384)+frontier*sum(min((n+1)**2,16384) for n in shots[1:])
        result = compute((name,rows,shots,source,1,h,target), frontier=frontier,pairs=budget,
                         previous_bounds=[bounds,*previous],threshold=Fraction(phase1.EPSILON)**2, risk=risk,total=total)
        return dict(result,request_id=action['id'],allocation=action['allocation'],evaluator=VERSION,phase1_bounds=bounds)

    if fixed_modules is not None:
        return refine(*fixed_modules)
    # The phase-one request parser imports transport modules with the same
    # package name as the historical scientific library. Run the pinned
    # library under its own imports for the duration of this worker call.
    original_path = list(sys.path)
    cached = {k:v for k,v in sys.modules.items() if k=='trottertracks' or k.startswith('trottertracks.')}
    phase1.fixed_risk_imports(original)
    try:
        for key in cached:
            sys.modules.pop(key)
        from trottertracks import rpe_deterministic_risk as risk, rpe_total_risk as total
        view = Path(original['route']['view']).resolve()/'src'/'trottertracks'
        if Path(total.__file__).resolve().parent!=view or Path(risk.__file__).resolve().parent!=view:
            raise ValueError('MSE worker imported a different scientific source')
        return refine(risk,total)
    finally:
        for key in list(sys.modules):
            if key=='trottertracks' or key.startswith('trottertracks.'):
                sys.modules.pop(key)
        sys.modules.update(cached)
        sys.path[:]=original_path


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('packet','output'):
        parser.add_argument(key,type=Path)
    args=parser.parse_args()
    packet=json.loads(args.packet.read_bytes())
    result=evaluate(packet['action'],packet['request'],packet['outcome'],packet.get('previous_bounds',()))
    with args.output.open('x') as stream:
        json.dump(result,stream)


if __name__=='__main__':
    main()
