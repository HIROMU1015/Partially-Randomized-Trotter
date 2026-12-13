"""Optional removal of a verified, strictly cost-dominated H-chain Q3 certificate."""

from fractions import Fraction
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile

from .rpe_q3_retention import (
    _digest, _layout, _regular, _transfer_snapshot,
    retained_proofs,
)
from .rpe_q3_store import digest

DIRECTORY = 'q3-proof-removals'
VERSION = 'HCHAIN_Q3_CERTIFICATE_REMOVAL_V1'
NAMES = frozenset('HCHAIN_RESULT.json'+suffix for suffix in ('', '.gz', '.zst', '.hexz'))
KIND = 'hchain_scoped_q3'
EXCEEDS = 'MODEL_BOUND_EXCEEDS_ADOPTED_THRESHOLD'
MEETS = 'MODEL_BOUND_MEETS_ADOPTED_THRESHOLD'
REPRODUCIBLE_FIELDS = ('bounds', 'q3', 'moments')
VERDICT_FIELDS = ('status', 'MSE_lower', 'MSE_upper')


class InvalidRemoval(ValueError):
    """The attempt's original bytes or their removal record cannot be verified."""


def record_path(stage, job):
    layout = _layout(stage, job)
    return layout[0]/DIRECTORY/layout[1]/(layout[2]+'.json') if layout else None


def _read(path):
    _regular(path)
    return json.loads(path.read_bytes())


def _sha(path):
    _regular(path)
    return _digest(lambda: path.open('rb'))


def _hex_sha(value):
    return isinstance(value, str) and re.fullmatch('[0-9a-f]{64}', value) is not None


def _transfer_paths(stage, job, name):
    from .rpe_saved_layout import DIAGNOSTICS

    paths = {}
    for path in stage.rglob('*'):
        if path.is_symlink():
            raise InvalidRemoval('Symlink in accepted Q3 transfer')
        relative = path.relative_to(stage).as_posix()
        if path.is_file() and relative not in ('REQUEST.json', name):
            paths[relative] = path
    for name in DIAGNOSTICS - paths.keys():
        path = job/name
        if path.is_file():
            paths[name] = path
    return paths


def _projection(stage, job, name):
    from .rpe_q3_coordinator import _same_artifact, staged_result_digest

    receipts = {}
    for member in ('OUTCOME.json', 'PROCESS_RETURN.json'):
        if not _same_artifact(stage/member, job/member):
            raise InvalidRemoval('Published Q3 receipt differs')
        receipts[member] = _sha(job/member)
    proc = _read(job/'PROCESS_RETURN.json')
    if proc.get('returncode') != 0 or proc.get('signal') is not None:
        raise InvalidRemoval('The original Q3 process did not succeed')
    return receipts, staged_result_digest(_transfer_paths(stage, job, name))


def _quoted_cost(value, field):
    pair = value[field]
    if not isinstance(pair, dict) or any(type(pair[key]) is not int for key in ('numerator', 'denominator')):
        raise ValueError('Expected an exact cost fraction')
    value = Fraction(pair['numerator'], pair['denominator'])
    if value <= 0:
        raise ValueError('Price must be positive')
    return value


def strictly_costlier(candidate, incumbent, price_policy):
    fields = {'point': ('value', 'value'), 'conservative': ('lower', 'upper')}
    if price_policy not in fields:
        raise ValueError('Unknown Q3 certificate price policy')
    lower, upper = fields[price_policy]
    if candidate.get('model') != incumbent.get('model') or not candidate.get('model'):
        raise ValueError('Costs require a common price model and objective')
    return _quoted_cost(candidate, lower) > _quoted_cost(incumbent, upper)


def _proof_document(raw, suffix):
    from .rpe_hexz import decimal_digits
    from .rpe_method_optimizer import _outcome_int

    if suffix == '.gz':
        raw = gzip.decompress(raw)
    elif suffix in ('.zst', '.hexz'):
        raw = subprocess.run(['zstd', '-qdc'], input=raw, stdout=subprocess.PIPE,
                             check=True, timeout=120).stdout
        if suffix == '.hexz':
            raw = decimal_digits(raw)
    return json.loads(raw, parse_int=_outcome_int)


def _scientific_digest(proof):
    total = proof['result']
    # Serialize large exact integers efficiently and independently of key order.
    def exact(value):
        if type(value) is int:
            return {'integer': hex(value)}
        if isinstance(value, dict):
            return {key: exact(item) for key, item in value.items()}
        if isinstance(value, list):
            return [exact(item) for item in value]
        return value

    payload = (total['certificates'] if 'certificates' in total else
               {key: total['result'][key] for key in REPRODUCIBLE_FIELDS})
    return digest(exact({'identity': proof['identity'], 'source': proof['source'],
                         'request_id': proof['request_id'],
                         'verdict': {key: total[key] for key in VERDICT_FIELDS},
                         'payload': payload}))


def _record(stage, job, completion, marker):
    try:
        envelope = _read(marker)
        record = envelope['record']
        certificate = record['certificate']
        request = _read(job/'REQUEST.json')
        if (envelope['sha256'] != digest(record) or record['version'] != VERSION
                or record['completion_sha256'] != completion
                or (record['job_id'], record['attempt_id'], record['method']) != (
                    job.name, stage.name, job.parent.name)
                or record['request_sha256'] != digest(request)
                or record['request_file_sha256'] != _sha(job/'REQUEST.json')
                or request.get('route', {}).get('kind') != KIND
                or Path(certificate['name']).name not in NAMES
                or not _hex_sha(certificate['sha256'])
                or not _hex_sha(record['scientific_sha256'])
                or not _hex_sha(record['snapshot']) or not _hex_sha(record['projection_sha256'])
                or type(certificate['size']) is not int or certificate['size'] < 1):
            raise InvalidRemoval('Removal record differs from the accepted Q3 attempt')
        if Path(certificate['name']).parent not in (Path('.'), Path(job.name)):
            raise InvalidRemoval('Invalid certificate path')
        if record['source'].get('view_commit') != request['route'].get('view_commit'):
            raise InvalidRemoval('Removal record has the wrong Q3 SOURCE')
        if record['receipts'] != {key: _sha(job/key) for key in ('OUTCOME.json', 'PROCESS_RETURN.json')}:
            raise InvalidRemoval('Published Q3 receipt changed after certificate removal')
        if _transfer_snapshot(stage, job, certificate['name'], before_retirement=True) != record['snapshot']:
            if _projection(stage, job, certificate['name']) != (record['receipts'], record['projection_sha256']):
                raise InvalidRemoval('Surviving accepted transfer differs')
        return record
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        raise InvalidRemoval(f'Invalid Q3 certificate removal for {job.name}: {error}') from error


def verified_removal(stage, job, completion):
    """Return None for ordinary attempts, True for a verified removal, else raise."""
    marker = record_path(stage, job)
    if marker is None:
        return None
    try:
        marker.parent.lstat()
    except FileNotFoundError:
        return None
    except OSError as error:
        raise InvalidRemoval(f'Cannot read Q3 certificate directory for {job.name}') from error
    try:
        marker.lstat()
    except FileNotFoundError:
        from .rpe_q3_coordinator import verified_staged_result

        # Publication may have been interrupted before the link. Only the
        # complete original transfer can validate in this case.
        try:
            if verified_staged_result(stage, job, completion):
                return True
        except (OSError, ValueError):
            pass
        raise InvalidRemoval(f'Missing Q3 certificate removal for {job.name}')
    except OSError as error:
        raise InvalidRemoval(f'Cannot read Q3 certificate removal for {job.name}') from error
    _record(stage, job, completion, marker)
    return True


def verified_accepted_result(stage, job, completion, *, verify_original=None):
    if verified_removal(stage, job, completion):
        return True
    if verify_original is None:
        from .rpe_q3_coordinator import verified_staged_result
        verify_original = verified_staged_result
    return verify_original(stage, job, completion)


def _publish_marker(marker, record):
    from .rpe_q3_coordinator import _sync_directory

    marker.parent.mkdir(parents=True, exist_ok=True)
    if marker.parent.resolve() != marker.parent:
        raise InvalidRemoval('Aliased removal directory')
    with tempfile.NamedTemporaryFile(dir=marker.parent, prefix='.pending-', delete=False) as f:
        temporary = Path(f.name)
        try:
            f.write((json.dumps(dict(record=record, sha256=digest(record)), sort_keys=True)+'\n').encode())
            f.flush()
            os.fchmod(f.fileno(), 0o444)
            os.fsync(f.fileno())
            os.link(temporary, marker)
        finally:
            temporary.unlink(missing_ok=True)
    for directory in (marker.parent, marker.parent.parent, marker.parent.parent.parent):
        _sync_directory(directory)


def _verdict(path):
    from .rpe_method_optimizer import _outcome_int

    _regular(path)
    return json.loads(path.read_bytes(), parse_int=_outcome_int)


def successful_outcome(job, status):
    outcome = _verdict(job/'OUTCOME.json')
    proc = _read(job/'PROCESS_RETURN.json')
    return (outcome.get('request_id') == job.name and outcome.get('route') == KIND
            and outcome.get('status') == status and proc.get('returncode') == 0
            and proc.get('signal') is None)


def remove_certificate(stage, job, completion, request_sha, *, decision, confirm, epoch):
    """Publish the replacement first. Caller holds the maintenance and owner locks.

    confirm() checks the current accepted owner and the still-valid MEETS witness.
    Raise before unlinking if the trial or its decision has changed.
    """
    from .rpe_q3_coordinator import _sync_directory, verified_staged_result

    marker = record_path(stage, job)
    if marker is None or not _hex_sha(completion) or not _hex_sha(request_sha):
        raise InvalidRemoval('No matching accepted Q3 attempt')
    if not confirm() or not successful_outcome(job, EXCEEDS):
        raise InvalidRemoval('Q3 owner or MEETS witness changed')
    if marker.is_file():
        record = _record(stage, job, completion, marker)
        if record['decision'] != decision or record['request_sha256'] != request_sha:
            raise InvalidRemoval('Removal retry differs from the recorded decision')
        _sync_directory(marker.parent)
    else:
        request = _read(job/'REQUEST.json')
        if digest(request) != request_sha or request.get('route', {}).get('kind') != KIND:
            raise InvalidRemoval('Request differs from the accepted Q3 owner')
        stage_names = {path.relative_to(stage).as_posix() for base in (stage, stage/job.name)
                       for name in NAMES if (path := base/name).is_file()}
        archive = retained_proofs(stage, job)
        if len(archive) > 1:
            raise InvalidRemoval('Multiple archive members need independent preservation')
        names = stage_names | archive.keys()
        if len(names) != 1 or Path(next(iter(names))).name not in NAMES:
            raise InvalidRemoval('Expected exactly one H-chain certificate')
        name, = names
        snapshot = _transfer_snapshot(stage, job, name, before_retirement=True)
        if snapshot is None or not verified_staged_result(stage, job, completion):
            raise InvalidRemoval('Original transfer differs from the accepted digest')
        archived = archive.get(name)
        if archived:
            with archived.open() as stream:
                raw = stream.read()
            if hashlib.sha256(raw).hexdigest() != archived.sha256 or len(raw) != archived.raw_size:
                raise InvalidRemoval('Archived certificate differs')
        else:
            _regular(stage/name)
            raw = (stage/name).read_bytes()
        scientific = _proof_document(raw, Path(name).suffix)
        outcome = _verdict(job/'OUTCOME.json')
        if (scientific['identity'] != outcome['identity'] or
                any(scientific['result'][key] != outcome[key] for key in VERDICT_FIELDS)):
            raise InvalidRemoval('Certificate and published outcome differ')
        receipts, projection = _projection(stage, job, name)
        adapter_path = stage/'ADAPTER_SOURCE.json'
        adapter = _read(adapter_path)
        resolved = stage/'RESOLVED_REQUEST.json'
        route = request['route']
        record = dict(version=VERSION, job_id=job.name, attempt_id=stage.name, method=job.parent.name,
                      completion_sha256=completion, request_sha256=request_sha,
                      request_file_sha256=_sha(job/'REQUEST.json'),
                      certificate=dict(name=name, sha256=hashlib.sha256(raw).hexdigest(), size=len(raw)),
                      receipts=receipts, projection_sha256=projection, snapshot=snapshot,
                      scientific_sha256=_scientific_digest(scientific), decision=decision,
                      decided_epoch=epoch, source=dict(view_commit=route['view_commit'],
                          provider_contract=route.get('provider_contract'), adapter=adapter,
                          resolved_request_sha256=_sha(resolved) if resolved.is_file() else None,
                          q3_policy=request.get('execution_profile', {}).get('q3_evaluation_policy')),
                      archive=None if archived is None else
                          dict(blob=archived.blob.name, sha256=_sha(archived.blob),
                               marker_sha256=_sha(archived.marker)))
        if _transfer_snapshot(stage, job, name, before_retirement=True) != snapshot or not confirm():
            raise InvalidRemoval('Accepted inputs changed before removal publication')
        _publish_marker(marker, record)

    name = record['certificate']['name']
    part, _, _, archive_marker = _layout(stage, job)
    paths = [path for base in (stage, job, part/'worker'/job.name/stage.name)
             if (path := base/name).exists() or path.is_symlink()]
    reclaimed = 0
    archive = record['archive']
    if archive:
        blob_name = archive['blob']
        if Path(blob_name).name != blob_name or not blob_name.startswith(stage.name+'.'):
            raise InvalidRemoval('Unexpected Q3 archive filename')
        blob = archive_marker.with_name(blob_name)
        for path, checksum in ((archive_marker, archive['marker_sha256']), (blob, archive['sha256'])):
            if path.exists() or path.is_symlink():
                if _regular(path).st_nlink != 1 or _sha(path) != checksum:
                    raise InvalidRemoval('Q3 archive changed before removal')
                paths.append(path)
    raw_paths = [path for path in paths if path.parent != archive_marker.parent]
    if raw_paths:
        infos = [_regular(path) for path in raw_paths]
        first = infos[0]
        if (first.st_nlink != len(infos)
                or {(info.st_dev, info.st_ino, info.st_size) for info in infos}
                   != {(first.st_dev, first.st_ino, record['certificate']['size'])}
                or _sha(raw_paths[0]) != record['certificate']['sha256']):
            raise InvalidRemoval('Unexpected certificate link or contents')
        reclaimed += first.st_blocks*512
    if not confirm():
        raise InvalidRemoval('Q3 owner or MEETS witness changed before unlink')
    for path in paths:
        if path not in raw_paths:
            reclaimed += _regular(path).st_blocks*512
        path.unlink()
        _sync_directory(path.parent)
    return reclaimed


def restore_regenerated(stage, job, completion, proof):
    """Publish scientific-equivalent proof separately from the original transfer."""
    from .rpe_q3_coordinator import _sync_directory

    marker = record_path(stage, job)
    record = _record(stage, job, completion, marker)
    proof = Path(proof)
    raw = proof.read_bytes()
    if _scientific_digest(_proof_document(raw, proof.suffix)) != record['scientific_sha256']:
        raise InvalidRemoval('Regenerated proof differs in Q3 science')
    suffix = proof.suffix if proof.suffix in ('.gz', '.zst', '.hexz') else ''
    output = marker.with_suffix('.regenerated.json'+suffix)
    if output.exists():
        if _sha(output) != hashlib.sha256(raw).hexdigest():
            raise InvalidRemoval('A different regenerated proof is already published')
        return output
    with tempfile.NamedTemporaryFile(dir=output.parent, prefix='.pending-', delete=False) as f:
        temporary = Path(f.name)
        try:
            f.write(raw)
            f.flush()
            os.fchmod(f.fileno(), 0o444)
            os.fsync(f.fileno())
            os.link(temporary, output)
            _sync_directory(output.parent)
        finally:
            temporary.unlink(missing_ok=True)
    return output
