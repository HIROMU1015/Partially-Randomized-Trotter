#!/usr/bin/env python3
"""Summarize a normal distributed run without opening numerical Q3 results."""
import argparse
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from trottertracks.rpe_q3_timing import forecast_q3_queue, summarize


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('run_directory',type=Path)
    p.add_argument('--timeline',type=Path,help='Historical published controller timeline')
    p.add_argument('--output',type=Path)
    p.add_argument('--forecast',action='store_true',help='Estimate Q3 wall time for pending jobs from accepted timing samples')
    p.add_argument('--job-id',action='append',default=[],help='Forecast this Q3 job ID instead of the pending queue; repeat to compare jobs')
    a=p.parse_args(argv)
    if a.timeline and not a.timeline.exists():p.error('Timeline missing')
    if a.forecast or a.job_id:
        if a.timeline:p.error('--timeline is only used for the timing summary')
        value=forecast_q3_queue(a.run_directory, job_ids=a.job_id)
        encoded=json.dumps(value,ensure_ascii=False,indent=2)+'\n'
        if a.output:
            a.output.parent.mkdir(parents=True,exist_ok=True)
            a.output.write_text(encoded)
        else:
            print(encoded,end='')
        return value
    if a.output is None:p.error('--output is required for the timing summary')
    value=summarize(a.run_directory,timeline=a.timeline)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(dict(attempts=value['attempts'],hosts={k:v['count']for k,v in value['by_host'].items()},
        missing=value['missing_counts'],output=str(a.output)),ensure_ascii=False))
    return value
if __name__=='__main__':main()
