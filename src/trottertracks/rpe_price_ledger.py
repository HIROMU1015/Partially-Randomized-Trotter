"""Append-only, run-local H-chain price evidence keyed by physical round and axis."""
import hashlib
import json
from pathlib import Path
import sqlite3

from .rpe_price_policy import digest, direct_interval, fraction, model_interval


def price_record(cell, axis, stage, policy, evidence, *, point=None, samples=None, validated_q=None,
                 state=None, location=None):
    if axis not in ('X','Y') or stage not in ('P1','P2','P3','P4'):
        raise ValueError('Unknown price axis or stage')
    if not evidence or any(not e.get('path') or len(e.get('sha256','')) != 64 for e in evidence):
        raise ValueError('Missing price evidence')
    width = None
    if stage == 'P4':
        point, bounds, margin = direct_interval(samples)
        basis = dict(paths=len(samples), margin=None if margin is None else str(margin), location=location)
    elif stage == 'P1':
        bounds, basis = (0,None), dict(source='legacy_model')
    else:
        width = policy.relative_width(stage, cell['q'], validated_q)
        bounds = model_interval(point, width)
        basis = dict(delta=None if width is None else str(width), q=cell['q'], validated_q=validated_q)
    if state is None:
        state = 'UNRESOLVED' if bounds[1] is None else 'ADMITTED'
    if policy.revision_mode == 'SHADOW' and state == 'ADMITTED':
        state = 'SHADOW'
    return dict(physical_id=cell['id'], axis=axis, stage=stage, policy=policy.sha256,
                point=None if point is None else str(fraction(point)),
                lo=str(bounds[0]), hi=None if bounds[1] is None else str(bounds[1]),
                basis=basis, evidence=evidence, state=state, mode=policy.revision_mode)


def revision_rank(row):
    # A resumed four-path registration cannot erase a later larger cohort.
    stage = int(row['stage'][1])
    return stage, row.get('basis', {}).get('paths', 0) if stage == 4 else 0


class PriceLedger:
    """One transaction publishes both axes. An interrupted transaction is rolled back."""
    def __init__(self, directory):
        self.db = sqlite3.connect(Path(directory)/'PRICE_REVISIONS.sqlite3', timeout=30)
        self.db.execute('CREATE TABLE IF NOT EXISTS revisions '
                        '(id TEXT PRIMARY KEY, physical TEXT, axis TEXT, mode TEXT, payload TEXT)')
        self.db.execute('CREATE INDEX IF NOT EXISTS by_axis ON revisions(physical,axis,mode)')

    def close(self):
        self.db.close()

    def append(self, records):
        before = self.db.total_changes
        with self.db:
            self.db.execute('BEGIN IMMEDIATE')
            for row in records:
                if row['mode'] not in ('APPLY','SHADOW') or row['state'] not in (
                        'ADMITTED','SUPERSEDED','SHADOW','UNRESOLVED'):
                    raise ValueError('Invalid revision')
                if row['state']=='SHADOW' and row['mode']!='SHADOW':
                    raise ValueError('Shadow evidence in admitted stream')
                key = digest(row)
                if self.db.execute('SELECT 1 FROM revisions WHERE id=?',(key,)).fetchone():
                    continue
                stream = row['physical_id'],row['axis'],row['mode']
                previous = self.db.execute('SELECT id,payload FROM revisions WHERE physical=? AND axis=? AND mode=? '
                                           'ORDER BY rowid DESC',stream)
                for prior_id,payload in previous:
                    prior = json.loads(payload)
                    if prior['policy']!=row['policy'] or prior['state']=='SUPERSEDED':
                        continue
                    if revision_rank(prior)<=revision_rank(row) and row['state']!='SUPERSEDED':
                        replaced = dict(prior,state='SUPERSEDED',supersedes=prior_id,replaced_by=key)
                        self.db.execute('INSERT OR IGNORE INTO revisions VALUES(?,?,?,?,?)',
                                        (digest(replaced),*stream,json.dumps(replaced,sort_keys=True)))
                    break
                self.db.execute('INSERT INTO revisions VALUES(?,?,?,?,?)',
                                (key,*stream,json.dumps(row,sort_keys=True)))
        return self.db.total_changes-before

    def current(self, mode, policy=None, *, members=None, direct_evidence=None):
        latest = {}
        for ident,payload in self.db.execute('SELECT id,payload FROM revisions WHERE mode=? ORDER BY rowid', (mode,)):
            if members is not None and ident not in members:
                continue
            row = json.loads(payload)
            if policy and row.get('root_policy',row['policy']) != policy:
                continue
            key = (row['physical_id'],row['axis'])
            if direct_evidence is not None and row['stage']=='P4' and row['state']!='SUPERSEDED':
                direct_evidence[key + (tuple(e['sha256'] for e in row['evidence']),)] = row['point']
            if row['state']=='SUPERSEDED':
                if key in latest and digest(latest[key])==row.get('supersedes'):
                    latest.pop(key,None)
            elif key not in latest or revision_rank(row) >= revision_rank(latest[key]):
                latest[key] = row
        return latest


def p4_request(cell, indices, policy, fixed_inputs, reproducibility):
    if not indices or sorted(set(indices)) != list(indices):
        raise ValueError('Expected ordered, distinct path indices')
    binding = dict(physical_id=cell['id'], indices=list(indices), policy=policy.sha256,
                   fixed_inputs=fixed_inputs, reproducibility=reproducibility)
    return dict(binding, request_id=digest(binding))


def import_p4(request, result, policy, provider, plan, run, cell, *, receipt_dir=None):
    """Verify the returned files and their scientific identity with the normal provider."""
    binding = {k:v for k,v in request.items() if k!='request_id'}
    if (request['request_id']!=digest(binding) or result['request_id']!=request['request_id']
            or request['physical_id']!=cell['id'] or request['policy']!=policy.sha256
            or result['fixed_inputs']!=request['fixed_inputs'] or result['reproducibility']!=request['reproducibility']
            or not result['location'] or not request['reproducibility']):
        raise ValueError('P4 input identity mismatch')
    if [r['index'] for r in result['receipts']] != request['indices']:
        raise ValueError('Incomplete P4 cohort')
    counts, evidence = [], []
    for r in result['receipts']:
        directory = Path(receipt_dir) if receipt_dir is not None else Path(run)/'prices'
        path = directory/f"{cell['id']}-{r['index']}.json"
        if hashlib.sha256(path.read_bytes()).hexdigest() != r['sha256']:
            raise ValueError('P4 receipt hash mismatch')
        counts.append(provider.receipt_counts(plan,cell,path,r['index']))
        evidence.append(dict(path=str(path),sha256=r['sha256']))
    return [price_record(cell,ax,'P4',policy,evidence,samples=[v[ax] for v in counts],location=result['location'])
            for ax in ('X','Y')]
