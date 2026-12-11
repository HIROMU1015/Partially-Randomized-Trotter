"""Read completed cohorts from the qg2 supplement through the common P4 handoff."""
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean, variance

from .rpe_price_ledger import import_p4, p4_request
from .rpe_price_policy import fraction


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def frozen(directory, name):
    path = directory/(name+'.json')
    if sha(path)!=(directory/(name+'.sha256')).read_text().split()[0]:
        raise ValueError(f'Changed {name} input')
    return json.loads(path.read_bytes())


def reproduction(directory):
    log = directory/'replay-gate.log'
    events = [json.loads(line) for line in log.read_text().splitlines()]
    expected = {r['name']:r for r in json.loads((directory/'gate_sample.json').read_bytes())}
    seen = set()
    for row in events:
        if row.get('event')!='path_end':
            continue
        name = row['name']
        if (name in seen or name not in expected or row.get('differences') or
                row['compiled_axes']!=row['expected_axes'] or row['expected_axes']!=expected[name]['receipt']['axes']):
            raise ValueError('External compiler reproduction differs')
        seen.add(name)
    if (len(seen)!=20 or seen!=expected.keys() or events[-1].get('event')!='gate_pass'
            or events[-1].get('paths')!=len(seen) or (directory/'replay-gate.exit').read_text().strip()!='0'):
        raise ValueError('Incomplete external P4 reproduction')
    return dict(gate_sha256=sha(log), samples_sha256=sha(directory/'gate_sample.json'), passed=len(seen))


def supplement_records(directory, plan_path, policy, scientific_source):
    directory, plan_path = Path(directory), Path(plan_path)
    main = frozen(directory,'FROZEN_DESIGN')
    design = frozen(directory,'FROZEN_SUPPLEMENT')
    if (design['source']!=scientific_source or main['source']!=scientific_source or
            main['plan_sha256']!=sha(plan_path) or design['main_sha256']!=sha(directory/'FROZEN_DESIGN.json')):
        raise ValueError('P4 supplement does not match the frozen input')
    plan = json.loads(plan_path.read_bytes())
    gate = reproduction(directory)
    fixed = dict(scientific_source=scientific_source,plan_sha256=sha(plan_path),
                 supplement_sha256=sha(directory/'FROZEN_SUPPLEMENT.json'),compiler=plan['compiler'])
    if design['looks'] != [4,8,16,32] or design['stop']!='Both axes sample SD/sqrt(n)/mean <=0.01, independent of prediction error.':
        raise ValueError('Unknown external cohort stopping rule')

    class Supplement:
        @staticmethod
        def receipt_counts(plan,cell,path,i):
            row = json.loads(path.read_bytes())
            prepared = plan['verified_saved_preparations'][str(cell['prefix'])]
            if isinstance(prepared,dict):
                prepared = prepared['scoped']
            actual = (row['cell'],row['index'],row['owner'],row['cohort'],row['compiler'],row['preparation_hash'],row['q'],row['R'])
            expected = (cell['id'],i,design['owner'],design['owner'],plan['compiler'],prepared,cell['q'],cell['R_outer'])
            if actual!=expected or any(type(row['axes'][a]['rz']) is not int or row['axes'][a]['rz']<=0
                                       or len(row['axes'][a]['fingerprint'])!=64 for a in ('X','Y')):
                raise ValueError('P4 supplement receipt identity mismatch')
            return {a:row['axes'][a]['rz'] for a in ('X','Y')}

    receipts = directory/'supplement'/'paths'
    records, completed = [], {}
    for cid,cell in design['cells'].items():
        if cid!=cell['id']:
            raise ValueError('P4 design physical ID mismatch')
        for n in design['looks']:
            paths = [receipts/f'{cid}-{i}.json' for i in range(n)]
            if not all(p.is_file() for p in paths):
                break
            counts = [Supplement.receipt_counts(plan,cell,p,i) for i,p in enumerate(paths)]
            if n!=design['looks'][-1] and any(
                    variance([fraction(v[a]) for v in counts])/n > (mean([fraction(v[a]) for v in counts])/100)**2
                    for a in ('X','Y')):
                continue
            selected = policy.for_cell(cell)
            req = p4_request(cell,list(range(n)),selected,fixed,gate)
            result = dict(request_id=req['request_id'],location='qg2',fixed_inputs=fixed,reproducibility=gate,
                          receipts=[dict(index=i,sha256=sha(p)) for i,p in enumerate(paths)])
            pair = import_p4(req,result,selected,Supplement,plan,directory,cell,receipt_dir=receipts)
            for record in pair:
                record['basis'].update(request_id=req['request_id'],fixed_inputs=fixed,reproducibility=gate)
            records.extend(pair)
            completed[cid] = n
            break
    return records, completed
