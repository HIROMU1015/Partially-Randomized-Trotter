"""Runtime-only H-chain SHADOW configuration and import of frozen price evidence."""
import gzip
import hashlib
import json
from pathlib import Path
import re

from .rpe_hchain_external_prices import supplement_records
from .rpe_price_policy import PricePolicy


def validate_shadow_settings(settings):
    if (not isinstance(settings, dict) or set(settings) != {'plan_sha256', 'reference', 'supplement'}
            or not re.fullmatch(r'[0-9a-f]{64}', settings.get('plan_sha256', ''))):
        raise ValueError('Invalid H-chain SHADOW configuration')
    reference = settings['reference']
    if (not isinstance(reference, dict) or set(reference) != {'path', 'sha256'}
            or not isinstance(reference['path'], str) or not Path(reference['path']).is_absolute()
            or not re.fullmatch(r'[0-9a-f]{64}', reference['sha256'])
            or not isinstance(settings['supplement'], str) or not Path(settings['supplement']).is_absolute()):
        raise ValueError('SHADOW evidence needs fixed paths and a reference hash')


def load_prices(settings, plan_path, source):
    validate_shadow_settings(settings)
    plan_path = Path(plan_path)
    if hashlib.sha256(plan_path.read_bytes()).hexdigest() != settings['plan_sha256']:
        raise ValueError('SHADOW reference belongs to another scientific PLAN')
    path = Path(settings['reference']['path'])
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != settings['reference']['sha256']:
        raise ValueError('Changed SHADOW price reference')
    reference = json.loads(gzip.decompress(raw) if path.suffix == '.gz' else raw)
    policy = PricePolicy(**reference['policy'])
    if policy.revision_mode != 'SHADOW' or policy.delta_P2 is not None or policy.delta_P3 is not None:
        raise ValueError('Expected SHADOW evidence with unselected deltas')
    cells = reference['cells']
    records = []
    checked = set()
    # Reuse previously validated, still-unbounded model records. Native direct
    # receipts and legacy P1 records are read from the usual registration path.
    for row in reference['records']:
        if row['stage'] != 'P2':
            continue
        if (row['policy'] != policy.for_cell(cells[row['physical_id']]).sha256
                or row['mode'] != 'SHADOW' or row['lo'] != '0' or row['hi'] is not None):
            raise ValueError('Unexpected SHADOW P2 reference')
        for evidence in row['evidence']:
            key = evidence['path'], evidence['sha256']
            if key not in checked:
                if hashlib.sha256(Path(key[0]).read_bytes()).hexdigest() != key[1]:
                    raise ValueError('Changed SHADOW P2 calibration evidence')
                checked.add(key)
        records.append(row)
    supplement, completed = supplement_records(settings['supplement'], plan_path, policy, source)
    # Paths change when the evidence is placed on the calculation node; all
    # scientific cost values, sample hashes and cohort bindings must agree.
    def identity(row):
        return (row['physical_id'], row['axis'], row['point'], row['lo'], row['hi'],
                row['basis'], [item['sha256'] for item in row['evidence']])
    expected = reference.get('supplement', [])
    if sorted(map(identity, expected), key=lambda r:r[:2]) != sorted(map(identity, supplement), key=lambda r:r[:2]):
        raise ValueError('Imported P4 measurements differ from the saved SHADOW reference')
    return reference, records+supplement
