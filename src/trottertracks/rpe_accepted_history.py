"""Reuse existing adopted optimization summaries, without requiring raw results.

No second evidence store is written. A fallback is available only for the
same durable request with a central ACCEPT/ADOPT record and saved evaluation
summary. A present raw outcome still takes the ordinary validation path.
"""
from functools import lru_cache
import json
from pathlib import Path
import sqlite3

from .rpe_pbs_ledger import ledger_path

from .rpe_saved_report import read_saved_report, saved_report_path


def can_import_q3_history(job, request):
    """A completed standby remains available for exact lookup at selection."""
    if (request.get('origin') or {}).get('defer_until_selected') is not True:
        return True
    from .rpe_q3_store import digest

    try:
        database = ledger_path(job.parents[2], write=False)
        with sqlite3.connect(database.resolve().as_uri()+'?mode=ro', uri=True, timeout=1) as db:
            row = db.execute("SELECT request_sha256,adopted_epoch FROM jobs WHERE job_id=? AND state='ACCEPTED'",
                             (job.name,)).fetchone()
        return row is not None and row[1] is not None and row[0] == digest(request)
    except (OSError, sqlite3.Error):
        return False


def _identity(path):
    stat = path.stat()
    return stat.st_dev,stat.st_ino,stat.st_size,stat.st_mtime_ns,stat.st_ctime_ns


@lru_cache(maxsize=2)
def _index(path, identity):
    from . import rpe_method_optimizer as O
    report = read_saved_report(path,parse_int=O._outcome_int)
    records = {}
    if report.get('resume_records_exported') is False:
        return records
    for method, entry in report.get('methods',{}).items():
        if entry.get('resume_records_exported') is False: continue
        for record in entry.get('resume_records',()):
            if record.get('job'):
                records.setdefault((method,Path(record['job']).name),[]).append(record)
    if _identity(path)!=identity:
        raise ValueError('Optimization report changed while reading')
    return records


def accepted_summary(job, *, request=None, root=None):
    """Return adopted, exact saved bounds only when the raw outcome is absent."""
    from . import rpe_method_optimizer as O
    from .rpe_q3_store import digest
    job=Path(job)
    if (job/'OUTCOME.json').exists() or (job/'COLLECTED_OUTCOME.json').exists(): return None
    parent=job.parents[2]
    try:
        database=ledger_path(parent, write=False)
        if not database.is_file() or not (job/'REQUEST.json').is_file(): return None
        if request is None:request=json.loads((job/'REQUEST.json').read_bytes())
        with sqlite3.connect(database.resolve().as_uri()+'?mode=ro',uri=True,timeout=1) as db:
            row=db.execute('SELECT method,request_sha256,attempt_id,state,adopted_epoch,completion_sha256,detail '
                           'FROM jobs WHERE job_id=?',(job.name,)).fetchone()
        if (row is None or row[:2]!=(job.parent.name,digest(request)) or not row[2] or row[3]!='ACCEPTED'
                or row[4] is None or not row[5] or request.get('request_id')!=job.name
                or request.get('method')!=row[0]): return None
        status=json.loads(row[6]).get('outcome_status')
        found=[]
        # New common controllers store the minimal continuation value in the
        # existing atomic ADOPT event. Interim compact reports can stay small.
        try:
            with sqlite3.connect(database.resolve().as_uri()+'?mode=ro',uri=True,timeout=1) as db:
                adoption=db.execute("SELECT detail FROM events WHERE job_id=? AND event='ADOPT' ORDER BY sequence DESC LIMIT 1",
                                    (job.name,)).fetchone()
        except sqlite3.Error:adoption=None
        if adoption:
            stored=json.loads(adoption[0],parse_int=O._outcome_int).get('accepted_summary')
            if stored is not None:
                if (stored.get('status') not in (O.PASS,O.FAIL,'INCONCLUSIVE') or
                        status is not None and status!=stored['status']):return None
                status=stored['status']
                lo,up=O.frac(stored['MSE_lower']),O.frac(stored['MSE_upper'])
                if lo>up:return None
                return dict(status=status,MSE_lower=lo,MSE_upper=up,reason=None,
                            source='ACCEPTED_CENTRAL_SUMMARY',calls=0,job=str(job),label=None)
        if status not in (O.PASS,O.FAIL,'INCONCLUSIVE'):return None
        for name in ('ROUND_RESULT.json','ROUND_RESULT_CENTRAL.json'):
            logical=parent/name
            records={}
            for _ in range(2):
                path=saved_report_path(logical)
                if not path.is_file():break
                try:
                    records=_index(path,_identity(path))
                    break
                except FileNotFoundError:
                    continue  # The ordinary name could have become an archive.
            for record in records.get((row[0],job.name),()):
                locator=Path(record['job'])
                if not locator.is_absolute():
                    if root is None:continue
                    locator=Path(root)/locator
                if (locator.resolve()!=job.resolve() or record.get('configuration_id')!=request['configuration_id']
                        or record.get('N_X')!=request['N_X'] or record.get('N_Y')!=request['N_Y']
                        or record.get('status')!=status):continue
                if record.get('MSE_lower') is None or record.get('MSE_upper') is None:continue
                lo,up=O.frac(record['MSE_lower']),O.frac(record['MSE_upper'])
                if lo>up:continue
                found.append((lo,up))
        if not found or any(item!=found[0] for item in found[1:]):return None
        return dict(status=status,MSE_lower=found[0][0],MSE_upper=found[0][1],reason=None,
                    source='ACCEPTED_CENTRAL_SUMMARY',calls=0,job=str(job),label=None)
    except (OSError,ValueError,KeyError,TypeError,ArithmeticError,sqlite3.Error):
        return None
