"""H-chain scientific keys and one-pass import. No result-store probes here."""
import json
import sqlite3
from collections import Counter
from contextlib import closing
from pathlib import Path

from .rpe_q3_store import digest


def without(obj, *keys):
    return {k: v for k, v in obj.items() if k not in keys}


def scientific_request(request):
    """Keep unknown fields, fixed input bindings, exact allocations and relative output names."""
    prep = request.get('preparation', {})
    if prep.get('stage') == 'determination' and 'PHASE2_PACKET.json' in prep['inputs']:
        return dict(stage='determination', inputs=prep['inputs'],
                    input_hashes=[item['sha256'] for item in prep.get('input_hashes', ()) if 'sha256' in item])
    r = without(request, 'request_id', 'attempt_id', 'attempt', 'host_id', 'host', 'timestamp',
                'resources', 'hchain_input_cache', 'optimizer_source', 'completion_transport_version', 'hchain_proof_storage',
                'origin', 'root', 'created_epoch')
    if 'execution_profile' in r:
        r['execution_profile'] = without(r['execution_profile'], 'dp_workers', 'threads', 'memory_bytes')
    if 'expected' in r:
        r['expected'] = without(r['expected'], 'signal_source')
    route = r['route'] = without(r['route'], 'interpreter', 'view_commit', 'input_storage', 'root', 'view')
    if route.get('price_independent'):
        r.pop('cost', None)
    if 'provider_contract' in route:
        route['provider_contract'] = without(route['provider_contract'], 'entry_module', 'worker_module',
            'provider_directory', 'startup_source_files', 'startup_asset_files', 'packages', 'priority_function')
    if 'configurations' in route:
        route['configurations'] = {
            cid: {name: without(item, 'path', 'text', 'base64', 'json') if isinstance(item, dict) and 'sha256' in item
                  else item for name, item in bundle.items()}
            for cid, bundle in route['configurations'].items()}
    if 'preparation' in r:
        spec = r['preparation'] = without(r['preparation'], 'command', 'dependencies',
            'required_adapter_files', 'required_adapter_commit', 'required_paths', 'required_views',
            'runtime_requirements', 'source', 'supersedes_preparation', 'reissued_preparation')
        if 'input_hashes' in spec:
            spec['input_hashes'] = [without(item, 'path', 'commit') if 'sha256' in item else item
                                    for item in spec['input_hashes']]
    return r


def scientific_key(request):
    return digest(scientific_request(request))


def accepted(path, since=None):
    sql = """SELECT job_id,method,request,detail,adopted_epoch IS NOT NULL,completed_epoch,
                    completed_epoch-started_epoch FROM jobs
             WHERE state='ACCEPTED' AND COALESCE(json_extract(detail,'$.outcome_status'),'')!='UNKNOWN'"""
    with closing(sqlite3.connect(Path(path).as_uri() + '?mode=ro', uri=True)) as db:
        db.execute('PRAGMA query_only=ON')
        if since is None:
            yield from db.execute(sql)
        else:
            yield from db.execute(sql + ' AND completed_epoch>=?', (since,))


FIELDS = ('MSE_lower', 'MSE_upper', 'scientific_evaluation_calls', 'price', 'calls', 'RZ', 'depth', 'screen')


def summary(outcome):
    return dict(outcome_status=outcome.get('outcome_status', outcome.get('status')),
                **{k: outcome[k] for k in FIELDS if k in outcome})


def imported(rows, part, stats):
    """Stream inputs, resolve duplicate keys before writing the flat index."""
    chosen, duplicates = {}, []
    def count_key(method, answer):
        status = answer['outcome_status']
        return method, 'NONE' if status is None else status

    counts = Counter()
    for job, method, raw, detail, adopted, completed, wall in rows:
        answer = summary(json.loads(detail))
        if answer['outcome_status'] == 'UNKNOWN':
            continue
        counts[count_key(method, answer)] += 1
        try:
            request = json.loads(raw)
            key = scientific_key(request)
        except (ValueError, KeyError, TypeError) as exc:
            stats.setdefault('errors', []).append([job, str(exc)])
            continue
        row = dict(key=key, kind=method, directory=str(Path(part)/'jobs'/method/job), **answer)
        if 'preparation' in request:
            row['outputs'] = request['preparation'].get('outputs', [])
        if 'configuration_id' in request:
            row.update(configuration_id=request['configuration_id'], N_X=request['N_X'], N_Y=request['N_Y'])
        rank = (bool(adopted), completed or 0)
        if key in chosen:
            previous = chosen[key]
            if previous[0] > rank:
                duplicates.append(row)
                continue
            duplicates.append(previous[1])
        chosen[key] = rank, row
    index = [v for _, v in chosen.values()]
    indexed = Counter(count_key(v['kind'], v) for v in index)
    stats.update(rows=sum(counts.values()), keys=len(index), duplicates=len(duplicates),
                 counts=[[m, s, n, indexed[m, s]] for (m, s), n in sorted(counts.items())])
    return index, duplicates


def fill_missing(row):
    """Run off the ledger node. Missing values leave a single request eligible."""
    if 'configuration_id' not in row or ('scientific_evaluation_calls' in row and
            ('interval_z' in row or {'MSE_lower', 'MSE_upper'} <= row.keys())):
        return row
    from .rpe_minimal_store import compact
    try:
        with (Path(row['directory'])/'OUTCOME.json').open('rb') as stream:
            value = json.load(stream, parse_int=str)
        if value['status'] == 'UNKNOWN' or value.get('MSE_lower') is None or value.get('MSE_upper') is None:
            return None
        value['scientific_evaluation_calls'] = int(value['scientific_evaluation_calls'])
        return dict(without(row, 'MSE_lower', 'MSE_upper'), **compact(value))
    except (OSError, ValueError, TypeError, KeyError):
        return None
