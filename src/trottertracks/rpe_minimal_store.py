"""Single-writer JSONL streams and immutable H-chain result directories."""
import base64
import fcntl
import json
import os
import shutil
import tempfile
import zlib
from contextlib import contextmanager
from pathlib import Path

from .rpe_minimal_import import summary
from .rpe_preparation_artifacts import artifact_path, file_digest


def read(path):
    return json.loads(path.read_bytes())


def replace(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, separators=(',', ':')))
    os.replace(temp, path)


@contextmanager
def owner(directory):
    directory.mkdir(exist_ok=True, parents=True)
    with (directory/'owner.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def append(path, row):
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open('a+b') as f:
        if f.tell():
            f.seek(-1, os.SEEK_END)
            if f.read(1) != b'\n':
                # Only the writer repairs its own unterminated last record.
                pos = f.tell()
                while pos:
                    size = min(pos, 65536)
                    pos -= size
                    f.seek(pos)
                    i = f.read(size).rfind(b'\n')
                    if i >= 0:
                        pos += i + 1
                        break
                f.truncate(pos)
        f.write(json.dumps(row, separators=(',', ':')).encode() + b'\n')


class Streams:
    def __init__(self):
        self.offsets = {}

    def tail(self, path):
        try:
            stream = path.open('rb', buffering=1024*1024)
        except FileNotFoundError:
            return
        with stream:
            pos = self.offsets.get(path, 0)
            stream.seek(pos)
            while line := stream.readline():
                if not line.endswith(b'\n'):
                    return
                # Large exact intervals are at the end of the line. Seek only on demand.
                pivot = line.find(b',"interval_z":"', 0, 4096)
                if pivot >= 0 and line.endswith(b'"}\n'):
                    row = json.loads(line[:pivot] + b'}')
                    row['_interval'] = (str(path), pos + pivot + 15, len(line)-pivot-18)
                else:
                    row = json.loads(line)
                pos += len(line)
                self.offsets[path] = pos
                yield row


def interval(row):
    if '_interval' in row:
        path, offset, length = row['_interval']
        with open(path, 'rb') as f:
            f.seek(offset)
            encoded = f.read(length)
    elif 'interval_z' in row:
        encoded = row['interval_z']
    else:
        return row['MSE_lower'], row['MSE_upper']
    return json.loads(zlib.decompress(base64.b64decode(encoded)))


def compact(outcome):
    row = summary(outcome)
    if outcome.get('MSE_upper') is not None:
        raw = json.dumps([row.pop('MSE_lower'), row.pop('MSE_upper')], separators=(',', ':'))
        row['interval_z'] = base64.b64encode(zlib.compress(raw.encode(), 1)).decode()
    return row


def result_path(root, task):
    key = task['key']
    return root/'results'/task['kind']/key[:2]/key


def commit_directory(stage, target):
    """Link the relative directory pointer itself. link(2) fails on an existing target."""
    link = stage.with_suffix('.pointer')
    link.symlink_to(stage.name, target_is_directory=True)
    try:
        os.link(link, target, follow_symlinks=False)
    finally:
        link.unlink()


def preparation_values(stage, files):
    # Compare the values used for decisions, not proof bytes or execution metadata.
    prices = {}
    for name in files:
        if name.startswith('artifacts/prices/') and name.endswith('.json'):
            item = read(stage/name)
            prices[name] = {axis: dict(rz=v['rz'], depth=v['metrics']['rz_depth'])
                            for axis, v in item['axes'].items()}
    if prices:
        return dict(price=prices)
    if 'artifacts/DECISION_RESULT.json' in files:
        decision = read(stage/'artifacts/DECISION_RESULT.json')
        return dict(screen={k: decision[k] for k in ('allocation', 'lower', 'closure_status',
                                                     'MSE_lower', 'MSE_upper') if k in decision})
    return {}


def price_units(task):
    """Also recover size from price packets queued before the upgrade."""
    if 'price_units' in task:
        return task['price_units']
    if task['kind'] in ('PREPARATION:compile', 'PREPARATION:audit'):
        rank = task.get('priority', ())
        # Price order ends in size, events, base priority (0, 1).
        # Same-R appends the physical id and path index.
        if len(rank) >= 6 and isinstance(rank[-2], str):
            rank = rank[:-2]
        if len(rank) >= 6 and list(rank[-2:]) == [0, 1]:
            return rank[-4]


class PreparationSignal(ValueError):
    pass


def preparation_metrics(outcome, peak_bytes):
    tree = int((outcome.get('resource_measurement') or {}).get('peak_sampled_rss_bytes') or 0)
    metrics = dict(peak_tree_bytes=tree or peak_bytes)
    if outcome['status'] == 'PREPARATION_FAILED':
        diagnostic = outcome.get('failure_diagnostic') or {}
        metrics['failure_phase'] = diagnostic.get('phase') or 'unknown'
        if sig := int(diagnostic.get('signal') or 0):
            raise PreparationSignal(f"killed by signal {sig}, peak_tree {tree or peak_bytes}, phase {metrics['failure_phase']}")
    return metrics


def legacy_failure(row, *, collecting=False):
    """Read diagnostics only for pre-upgrade failure receipts, including displaced pointers."""
    if row.get('outcome_status') != 'PREPARATION_FAILED' or 'failure_phase' in row:
        return
    if not row.get('directory'):
        row['failure_phase'] = 'unknown'
        return
    target = Path(row['directory'])
    saved = target.with_suffix('.signal')
    source = saved if not collecting and saved.is_symlink() else target
    try:
        outcome = json.loads((source/'OUTCOME.json').read_bytes(), parse_int=str)
        row.update(preparation_metrics(outcome, row.get('peak_bytes', 0)))
    except PreparationSignal as exc:
        return str(exc)
    except (OSError, KeyError, TypeError, ValueError):
        if collecting:
            raise
        row['failure_phase'] = 'unknown'


def publish(root, task, work, metrics):
    target = result_path(root, task)
    target.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix='.data-', dir=target.parent))
    try:
        outcome = json.loads((work/'OUTCOME.json').read_bytes(), parse_int=str)
        if outcome['status'] == 'UNKNOWN':
            raise ValueError('UNKNOWN')
        if 'preparation' in task['request']:
            metrics = dict(metrics, **preparation_metrics(outcome, metrics.get('peak_bytes', 0)))
            if units := price_units(task):
                metrics['price_units'] = units
        files = {'REQUEST.json': 'REQUEST.json', 'OUTCOME.json': 'OUTCOME.json'}
        for name in outcome.get('artifacts', {}):
            files['artifacts/' + name] = str(artifact_path(name))
        for proof in work.glob('HCHAIN_RESULT*'):
            files['artifacts/' + proof.name] = proof.name
        (stage/'artifacts').mkdir()
        hashes = {}
        for name, source in files.items():
            path = stage/name
            path.parent.mkdir(exist_ok=True, parents=True)
            hashes[name] = file_digest(work/source)
            shutil.copyfile(work/source, path)
            if file_digest(path) != hashes[name]:
                raise IOError(f'incomplete copy of {name}')
        row = dict(key=task['key'], kind=task['kind'], directory=str(target), **metrics)
        req = task['request']
        if 'preparation' in req:
            row['outputs'] = req['preparation'].get('outputs', [])
            for field in ('diagnostic','upper_stage','contender'):
                if field in task:
                    row[field] = task[field]
            if task.get('precision_adapter') and not task.get('diagnostic'):
                row['precision'] = task['dependencies'][0]
                if 'v2_frontier' in task:
                    row['v2_frontier'] = task['v2_frontier']
            if task.get('leader_price'):
                row['leader_price'] = task['leader_price']
        if 'configuration_id' in req:
            if task.get('neighbor'):
                row.update(neighbor=True, standby=True)
            row.update({k: req[k] for k in ('configuration_id', 'N_X', 'N_Y')})
        row.update(compact(outcome))
        if outcome['status'] == 'PREPARATION_COMPLETE':
            row.update(preparation_values(stage, files))
        replace(stage/'RESULT.json', dict(row, files=hashes))
        try:
            commit_directory(stage, target)
        except FileExistsError:
            winner = recover(target)
            shutil.rmtree(stage)
            if decision(winner) != decision(row):
                return dict(winner, difference=dict(first=decision(winner), later=decision(row),
                                                     RESULT=metrics))
            return winner
        return row
    except Exception:
        if stage.exists() and not (target.is_symlink() and os.readlink(target) == stage.name):
            shutil.rmtree(stage)
        raise


def decision(row):
    values = summary(row)
    if 'interval_z' in row or '_interval' in row:
        values['MSE_lower'], values['MSE_upper'] = interval(row)
    return values


def recover(target):
    row = read(target/'RESULT.json')
    row.pop('files')
    return row
