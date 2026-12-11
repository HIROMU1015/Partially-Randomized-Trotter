"""Worker for a single determination request in its task-owned directory."""
import argparse
from contextlib import nullcontext
from fractions import Fraction
import importlib
import json
import os
import socket
from pathlib import Path
import sys

if __name__=='__main__':
    os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',
                      NUMBA_NUM_THREADS='1',QISKIT_PARALLEL='FALSE',RAYON_NUM_THREADS='1')

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))

from rpe_hchain_q3 import request_inputs
from run_rpe_hchain_preparation import run, load_fixed_h4_price_dependencies, price_axis_slot
from run_rpe_phase2_mse import evaluate as evaluate_mse
from trottertracks.rpe_phase2_closure import evaluate as strict_closure
from trottertracks.rpe_phase2_risk import VERSION


def execute(packet, provider_path, assets, view, output):
    a, req = packet['action'],packet['request']
    req['route']['view']=str(view)
    output.mkdir(parents=True,exist_ok=True)
    if a['kind']=='MSE':
        return evaluate_mse(a,req,packet['outcome'],packet['prior_intervals'])
    name,rows,shots,_,_,_,identity=request_inputs(req)
    if (a['configuration_id']!=identity['configuration_id'] or list(shots)!=a['N_X'] or list(shots)!=a['N_Y']
            or a['evaluator']!=VERSION):
        raise ValueError('Determination work does not match its fixed allocation')
    plan,case=packet['plan'],packet['case']
    sys.path.insert(0,str(provider_path))
    provider=importlib.import_module((plan.get('provider_contract') or {}).get('worker_module','h6_scope_worker'))
    if Path(provider.__file__).resolve().parent!=provider_path.resolve():
        raise ValueError('Provider differs from the fixed view')
    kind=a['kind']
    selected=([case['rounds'][int(m)] for m in a['rounds']] if kind=='STRICT_CLOSURE' else
              [c for c in case['rounds'] if c['id']==a['physical_id']])
    if not selected:
        raise ValueError('Missing determination rounds')
    if kind=='PRICE':
        load_fixed_h4_price_dependencies(provider,'compile')
    def confirmed(state):
        if kind=='STRICT_CLOSURE':
            result={}
            for c in selected:
                m=c['m']
                raw=rows[m]['signal']['raw']
                result[str(m)]=strict_closure(state,c,provider.head_blocks,provider.scalar,
                    raw_expected=complex(raw['real'],raw['imag']),tolerance=1e-9)
            return dict(rounds=result)
        if kind!='PRICE' or a['stage'] not in ('P3','P4'):
            raise ValueError('P2 calibration belongs to the phase-one price wave')
        from trottertracks.rpe_hchain_price_lowering import price_context
        c,=selected
        if hasattr(provider,'prepare_price_prefixes'):
            provider.prepare_price_prefixes(state,(c['prefix'],))
        cohort=plan.get('price_cohort','H6_SCOPE_'+plan['owner'])
        files=[]
        for i in packet['indices']:
            context=price_context(plan,provider,state,c) if plan.get('pr_df_price_lowering') else nullcontext()
            with price_axis_slot(provider,1), context as lowering:
                receipt=dict(provider.price(c,i,cohort),owner=plan['owner'])
            if lowering is not None:
                receipt['pr_df_price_lowering']=lowering
            if receipt.get('preparation_hash')!=state.preparations[c['prefix']].preparation_hash:
                raise ValueError('Determination path belongs to a different preparation')
            files.append(receipt)
        return dict(receipts=files, location=socket.gethostname())
    targets=[[c['id'],0] for c in selected]
    result=run(plan,'signal',targets,assets,output,provider,check_startup=True,on_validated=confirmed)
    return dict(result,allocation=a['allocation'],request_id=a['id'],evaluator=VERSION)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('packet','provider','assets','risk_view','output'):
        parser.add_argument(name,type=Path)
    args=parser.parse_args()
    if hasattr(sys,'set_int_max_str_digits'):
        sys.set_int_max_str_digits(0)
    packet=json.loads(args.packet.read_bytes())
    value=execute(packet,args.provider,args.assets,args.risk_view,args.output)
    (args.output/'DECISION_RESULT.json').write_text(json.dumps(value,separators=(',',':')))


if __name__=='__main__':
    main()
