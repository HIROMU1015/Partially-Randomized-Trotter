"""Independent SHADOW-only batch for ranking and exact MSE bounds.

Inputs are saved, resolved H-chain jobs. Output is outside the original run.
No controller or production ledger writes. The caller supplies the frozen
task list and chooses the worker count from the reservation's resources.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager
from fractions import Fraction
import gzip
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
import time

import rpe_hchain_q3 as phase1
import trottertracks

# Supports an isolated auxiliary release alongside the pinned controller.
trottertracks.__path__.insert(0, str(Path(__file__).resolve().parents[1]/'src/trottertracks'))
from trottertracks.rpe_phase2_decision import allocation_id
from trottertracks.rpe_phase2_risk import compute as v1
from trottertracks.rpe_phase2_risk_v2 import compute as v2, rank_estimate, VERSION
from trottertracks.rpe_phase2_terminal_bound import lower_bound, VERSION as TERMINAL_VERSION
from trottertracks.rpe_price_policy import fraction

_FIXED = None


def package_modules():
    return {k:v for k,v in sys.modules.items() if k=='trottertracks' or k.startswith('trottertracks.')}


@contextmanager
def fixed(req):
    global _FIXED
    cached = package_modules()
    original_path = list(sys.path)
    key = str(Path(req['route']['view']).resolve()),req['route']['view_commit']
    try:
        if _FIXED is None:
            phase1.fixed_risk_imports(req)
            for k in cached: sys.modules.pop(k)
            from trottertracks import rpe_deterministic_risk as risk, rpe_total_risk as total
            view = Path(key[0])/'src/trottertracks'
            if any(Path(x.__file__).resolve().parent!=view for x in (risk,total)):
                raise ValueError('Different fixed risk view')
            _FIXED = key,package_modules(),risk,total
        else:
            if key!=_FIXED[0]: raise ValueError('Mixed fixed risk views')
            sys.path.insert(0,str(Path(key[0])/'src'))
            for k in cached: sys.modules.pop(k)
            sys.modules.update(_FIXED[1])
        yield _FIXED[2:]
    finally:
        for k in package_modules(): sys.modules.pop(k)
        sys.modules.update(cached)
        sys.path[:]=original_path


def write(path,data):
    temp = path.with_name(path.name+'.pending')
    with temp.open('wb') as raw:
        with gzip.GzipFile(fileobj=raw,mode='wb',mtime=0) as z:
            z.write(json.dumps(data,separators=(',', ':'),allow_nan=False).encode())
        raw.flush()
        os.fsync(raw.fileno())
    os.replace(temp,path)


def read(path):
    with gzip.open(path,'rt') as f: return json.load(f)


def encode_checkpoint(binding,state,rounds):
    start,states,den,spent,dropped = state
    return dict(binding=binding,rounds=rounds,start=start,states=[[s,hex(w)] for s,w in states.items()],
                den=hex(den),spent=spent,dropped=[[m,s,hex(w),hex(d)] for m,s,w,d in dropped])


def decode_checkpoint(obj,binding):
    if obj['binding']!=binding: raise ValueError('Checkpoint belongs to a different fixed calculation')
    return (obj['start'],{s:int(w,16) for s,w in obj['states']},int(obj['den'],16),
            obj['spent'],[(m,s,int(w,16),int(d,16)) for m,s,w,d in obj['dropped']])


def task(params):
    run,out,mode,entry = params
    jobdir = run/'jobs'/entry['method']/entry['job']
    req = json.loads((jobdir/'RESOLVED_REQUEST.json').read_bytes())
    prior = json.loads((jobdir/'OUTCOME.json').read_bytes())
    aid = allocation_id(req)
    if (aid!=entry['allocation'] or req['method']!=entry['method']
            or req['request_id']!=prior['request_id'] or prior['status']!=entry['prior_status']):
        raise ValueError('Wrong saved allocation or status')
    name,rows,shots,h,target,source,_ = phase1.request_inputs(req)
    job = name,rows,shots,source,1,h,target
    threshold = Fraction(phase1.EPSILON)**2
    options = dict(frontier=entry.get('frontier',8192),pairs=entry.get('pairs',16384))
    binding = dict(version=TERMINAL_VERSION if mode=='terminal' else VERSION,
                   mode=mode,request=req['request_id'],allocation=aid,source=source)
    if mode!='terminal':
        binding.update(options)
    tag = entry.get('tag',aid)
    resultpath = out/(tag+'.json.gz')
    if resultpath.exists():
        result = read(resultpath)
        if result['binding']!=binding: raise ValueError('Different saved result binding')
        return result['summary']
    start = time.monotonic(); cpu = time.process_time()
    report = dict(binding=binding,entry=entry)
    summary = dict(tag=tag,allocation=aid,prior_status=prior['status'])
    with fixed(req) as (risk,total):
        if mode=='rank':
            report['rank'] = rank_estimate(job,allocation=aid,threshold=threshold,risk=risk,total=total)
            summary.update(report['rank'])
        elif mode=='terminal':
            terminal = lower_bound(job,risk=risk,total=total)
            lower = max(fraction(prior['MSE_lower']),fraction(terminal['MSE_lower']))
            upper = fraction(prior['MSE_upper'])
            if lower > upper:
                raise ValueError('Terminal lower bound contradicts the saved interval')
            report['terminal'] = terminal
            report['bounds'] = [str(lower),str(upper)]
            summary.update(status=('MODEL_BOUND_EXCEEDS_ADOPTED_THRESHOLD' if lower>threshold else
                                   'MODEL_BOUND_MEETS_ADOPTED_THRESHOLD' if upper<=threshold else 'INCONCLUSIVE'),
                           lower_float=float(lower),upper_float=float(upper))
        else:
            previous = [(fraction(prior['MSE_lower']),fraction(prior['MSE_upper']))]
            kw = dict(**options,previous_bounds=previous,threshold=threshold,risk=risk,total=total)
            if mode=='compare':
                t=time.monotonic()
                old = v1(job,**kw)
                summary['v1_seconds']=time.monotonic()-t
            rounds = []
            checkpoint = out/(tag+'.checkpoint.json.gz')
            restart = None
            if mode=='exact' and checkpoint.exists():
                obj = read(checkpoint)
                restart = decode_checkpoint(obj,binding)
                rounds = obj['rounds']
            def save(state,info):
                rounds.append(info)
                if mode=='exact':
                    write(checkpoint,encode_checkpoint(binding,state,rounds))
            t=time.monotonic()
            new = v2(job,**kw,on_round=save,restart=restart)
            summary['v2_seconds']=time.monotonic()-t
            if mode=='compare':
                equal = all(old[k]==new[k] for k in ('MSE_lower','MSE_upper','status','pairs','frontier'))
                equal &= all(old['certificate'][k]==new['certificate'][k] for k in ('raw_bounds','retained_loss'))
                summary['exact_equal']=equal
                report['v1']=old
                if not equal: summary['validation_failure']=True
            report['v2']=new
            summary.update(status=new['status'],pairs=new['pairs'],rounds=rounds,
                           lower_float=float(Fraction(new['MSE_lower'])),
                           upper_float=float(Fraction(new['MSE_upper'])))
    summary.update(elapsed_seconds=time.monotonic()-start,cpu_seconds=time.process_time()-cpu,
                   max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    report['summary']=summary
    write(resultpath,report)
    return summary


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=('rank','compare','exact','terminal'))
    p.add_argument('run',type=Path)
    p.add_argument('tasks',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--workers',type=int,required=True)
    p.add_argument('--nice',type=int,default=10)
    a=p.parse_args()
    if a.out.resolve().is_relative_to(a.run.resolve()):
        raise ValueError('Output must not be inside production run')
    os.nice(a.nice)
    if hasattr(sys,'set_int_max_str_digits'): sys.set_int_max_str_digits(0)
    a.out.mkdir(parents=True,exist_ok=True)
    inputs=json.loads(a.tasks.read_bytes())
    with ProcessPoolExecutor(max_workers=a.workers) as executor:
        futures={executor.submit(task,(a.run,a.out,a.mode,e)):e for e in inputs}
        for f in as_completed(futures):
            e=futures[f]
            try: print(json.dumps(f.result(),separators=(',',':')),flush=True)
            except Exception as error:
                print(json.dumps(dict(tag=e.get('tag',e['allocation']),error=repr(error))),flush=True)
    # Finished task files are durable, and re-running only fills missing tasks.


if __name__=='__main__':
    main()
