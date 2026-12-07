"""Checks shared by the normal executor and completion-only collection."""

import base64
import json


class MissingPreparationArtifacts(ValueError):
    """The completion can be checked again after the declared blobs arrive."""


def preparation_result_manifest(row, receipt, outcome, *, legacy_live_binding=None):
    """Validate the terminal record and the declared artifact names and hashes."""
    if outcome.get('request_id', outcome.get('task_id')) != row['job_id'] or outcome.get('request_sha256') != row['request_sha256']:
        raise ValueError('Preparation result identity differs from its request')
    preparation = row['request']['preparation']
    if outcome.get('stage') != preparation['stage'] or outcome.get('source_manifest') != preparation['source']:
        raise ValueError('Preparation result stage/SOURCE differs')
    expected_profile = ((row.get('eligibility') or {}).get('execution_profiles') or {}).get(row['host_id'])
    if expected_profile is not None:
        from .rpe_preparation_worker import preparation_profile_core
        from .rpe_q3_coordinator import digest
        core = preparation_profile_core(expected_profile)
        outcome_sha = outcome.get('execution_profile_sha256')
        if outcome_sha != digest(core):
            from .rpe_local_audit_pilot import PBS_POLICY, UNIFIED

            if (legacy_live_binding is None or row['host_id'] != 'local'
                    or (row.get('detail') or {}).get(UNIFIED) is not True
                    or outcome_sha != digest(dict(core, **{UNIFIED:True, PBS_POLICY:legacy_live_binding}))):
                raise ValueError('Preparation result execution profile differs')
    if outcome.get('status') not in ('PREPARATION_COMPLETE', 'PREPARATION_FAILED'):
        raise ValueError('Preparation outcome is not a supported terminal result')
    if outcome['status'] == 'PREPARATION_COMPLETE' and (receipt.get('returncode') != 0 or receipt.get('signal') is not None):
        raise ValueError('Preparation result without a clean adapter exit')
    artifacts = outcome.get('artifacts', {})
    if not isinstance(artifacts, dict): raise ValueError('Preparation artifact manifest required')
    # Resolve path safety before acceptance. Large payloads remain in CAS,
    # outside the small immutable completion bundle, including on replay.
    from .rpe_preparation_artifacts import artifact_hash, artifact_path
    for name, sha in artifacts.items():
        artifact_path(name)
        artifact_hash(sha)
    return artifacts


def validate_preparation_result(row, receipt, outcome, artifact_cache, *, legacy_live_binding=None):
    artifacts = preparation_result_manifest(row, receipt, outcome, legacy_live_binding=legacy_live_binding)
    if artifact_cache.missing(artifacts.values()):
        raise MissingPreparationArtifacts('Preparation result artifacts were not durably transferred')


def keep_staged_transfer_timing(files, staged_timing):
    """Keep the first staged timing bytes when a resend only appends upload events."""
    name = 'TRANSPORT_TIMING.jsonl'
    try:
        original = staged_timing.read_bytes()
        retried = base64.b64decode(files[name], validate=True)
        suffix = retried[len(original):]
        if not original.endswith(b'\n') or not retried.startswith(original) or not suffix.endswith(b'\n'):
            return files
        if any(json.loads(line).get('event') != 'WORKER_TRANSFER_START' for line in suffix.splitlines()):
            return files
    except (AttributeError, KeyError, OSError, TypeError, ValueError):
        return files
    return dict(files, **{name: base64.b64encode(original).decode('ascii')})


def preparation_transfer_retry_matches(files, accepted_timing, accepted_digest):
    from .rpe_q3_coordinator import digest

    return digest(keep_staged_transfer_timing(files, accepted_timing)) == accepted_digest
