"""Recheck a bounded sample of accepted cross-version preparations."""
from copy import deepcopy
import json
import logging
import math
from pathlib import Path
import sqlite3

from .rpe_hchain_price_lowering import within_price_roundoff
from .rpe_hchain_science_versions import stage_versions, STAGE_OUTPUTS
from .rpe_preparation_artifacts import ArtifactCache
from .rpe_preparation_queue import normalize_preparation_request
from .rpe_q3_coordinator import atomic_json

LOG = logging.getLogger(__name__)
STAGES = ('signal', 'compile', 'audit')


def recheck_limit(cross_version_count):
    return max(10, (cross_version_count+49)//50)


def first_difference(stage, old, new, cache):
    """Keep fixed metadata, circuit hashes and all integer prices exact."""
    if old.keys() != new.keys():
        return 'artifact names'
    for name in old:
        if old[name] == new[name]:
            continue
        if stage != 'signal' or not name.startswith('signals/') or not name.endswith('.json'):
            return name
        pair = [json.loads(cache.read_verified_bytes(manifest[name])) for manifest in (old, new)]
        try:
            left, right = [value['signal'].pop('raw') for value in pair]
            if (pair[0] == pair[1] and left.keys() == right.keys() == {'real', 'imag'}
                    and all(type(value) in (int, float) and math.isfinite(value)
                            for value in (*left.values(), *right.values()))
                    and all(within_price_roundoff(left[axis], right[axis]) for axis in left)):
                continue
        except (KeyError, TypeError, ValueError, OverflowError):
            pass
        return name
    return None


class ScienceSamples:
    """Use the existing preparation queue. Sample outputs have no consumer."""

    def __init__(self, executor, run, budgets):
        self.executor = executor
        self.run = Path(run)
        self.budgets = budgets
        self.path = self.run/'distributed'/'SCIENCE_VERSION_SAMPLES.json'
        if self.path.is_file():
            self.saved = json.loads(self.path.read_bytes())
        else:
            self.saved = dict(cursor=executor.store.report_ledger_sequence(), stages={}, pending={})
        executor.store.preparation_exact_stages = frozenset(
            stage for stage in STAGES if self.saved['stages'].get(stage, {}).get('disabled'))
        self.saved.setdefault('imports', {})
        self.cursor = self.saved['cursor']
        self.dirty = False

    def tick(self):
        if self.executor._user_stop_requested():
            return
        try:
            self.dirty |= self._collect()
            for job, item in list(self.saved['imports'].items()):
                # Make only the selected sample's exact inputs visible to
                # the ordinary worker, without changing the predecessor CAS.
                cache = self.executor.artifact_cache
                prior = ArtifactCache(Path(item['comparison']['prior'])/'distributed/artifacts')
                for sha in cache.missing(item['request']['preparation']['inputs'].values()):
                    source = prior.path(sha)
                    if not cache.share_verified_file(source, sha):
                        cache.put_file(source, sha)
                self._submit(item['request'], item['contract'], item['comparison'])
                del self.saved['imports'][job]
                self.dirty = True
            for sequence, job in self.executor.store.preparation_adoptions_after(self.cursor):
                if job is not None:
                    self.dirty |= self._observe(job)
                self.cursor = sequence
            if self.dirty or self.cursor != self.saved['cursor']:
                atomic_json(self.path, dict(self.saved, cursor=self.cursor))
                self.saved['cursor'] = self.cursor
                self.dirty = False
        except (OSError, sqlite3.Error, KeyError, TypeError, ValueError) as error:
            LOG.warning('H-chain scientific sample processing deferred: %s', error)

    def _observe(self, job):
        row = self.executor.store.row(job)
        request = deepcopy(row['request'])
        spec = request.get('preparation') or {}
        stage = spec.get('stage')
        if (stage not in STAGES or self.budgets.get(stage) != 'UNLIMITED'
                or spec.get('provider') != 'HCHAIN_SCOPED' or not spec.get('output_versions')
                or spec.get('required_adapter_commit') or spec.get('comparison_of')
                or spec.get('dry_check_only') or request['original_contract'].get('one_shot')
                or request['original_contract'].get('automatic_retry') is False
                or row['detail'].get('outcome_status') != 'PREPARATION_COMPLETE'):
            return False
        host = row['host_id']
        assigned = ((row['eligibility'] or {}).get('execution_profiles') or {}).get(host) or {}
        adapter = assigned.get('preparation_adapter_manifest') or {}
        files = spec.get('required_adapter_files') or {}
        if not files or not adapter or all(adapter['files'].get(name) == sha for name,sha in files.items()):
            return False

        candidate = self._candidate(row, host, files)
        if candidate is not None:
            request, contract = candidate
            self._submit(request, contract, dict(stage=stage, original=job))
        return True

    def register_import(self, prior, row, artifacts):
        """Record a verified legacy import for a later ordinary recheck."""
        spec = row['request']['preparation']
        stage = spec['stage']
        if (self.budgets.get(stage) != 'UNLIMITED' or spec.get('required_adapter_commit')
                or not artifacts or row['request'].get('original_contract', {}).get('one_shot')
                or row['request'].get('original_contract', {}).get('automatic_retry') is False):
            return
        job = row['job_id']
        key = str(prior)+':'+job
        if key in self.saved['imports']:
            return
        files = spec.get('required_adapter_files') or {}
        candidate = self._candidate(row, self.executor.distributed['local_worker']['host_id'], files, legacy=True)
        if candidate is None:
            return
        request, contract = candidate
        self.saved['imports'][key] = dict(request=request, contract=contract, comparison=dict(
            stage=stage, original=job, artifacts=artifacts, prior=str(prior)))
        self.dirty = True

    def _candidate(self, row, host, files, *, legacy=False):
        request = deepcopy(row['request'])
        spec = request['preparation']
        stage = spec['stage']
        stats = self.saved['stages'].setdefault(stage, dict(cross_version=0, selected=0, compared=0))
        if stats.get('disabled'):
            return None
        stats['cross_version'] += 1
        self.dirty = True
        if stats['selected'] >= recheck_limit(stats['cross_version']):
            return None
        profile = self.executor._configured_preparation_profile(host)
        spectral = stage == 'signal' and '--spectral-signals' in spec['command']
        option = 'common_signal_adapter' if spectral else 'common_preparation_adapter'
        current = (profile.get(option) or {}).get('preparation_adapter_manifest') or {}
        declared = current.get('output_versions') or {}
        if (not declared or set(STAGE_OUTPUTS[stage]) - declared.keys()
                or not files.keys() <= (current.get('files') or {}).keys()):
            return None
        versions = stage_versions(declared, stage)
        if not legacy and spec['output_versions'] != versions:
            return None  # A new scientific version is a different calculation.

        request.pop('request_id', None)
        spec.pop('scientific_job_sha256', None)
        spec['required_adapter_files'] = {name:current['files'][name] for name in files}
        spec['output_versions'] = versions
        spec['comparison_of'] = dict(job_id=row['job_id'], attempt_id=row['attempt_id'],
                                     completion_sha256=row['completion_sha256'])
        request.setdefault('original_contract', {})['automatic_retry'] = False
        contract = row['contract'] or {}
        if isinstance(contract, str):
            contract = json.loads(contract)
        stats['selected'] += 1
        return normalize_preparation_request(request), contract.get('evaluation')

    def _submit(self, request, contract, comparison):
        sample = self.executor.submit_preparation(request, budget='UNLIMITED', approved=True, contract=contract)
        self.saved['pending'][sample] = comparison
        self.dirty = True


    def _collect(self):
        changed = False
        for sample, comparison in list(self.saved['pending'].items()):
            stage, original = comparison['stage'], comparison['original']
            result = self.executor.preparation_result(sample, adopt=False)
            if result is None or result['status'] == 'PREPARATION_RESULT_ARTIFACTS_MISSING':
                continue
            stats = self.saved['stages'][stage]
            if result['status'] != 'PREPARATION_COMPLETE':
                self.executor.log(event='HCHAIN_SCIENTIFIC_SAMPLE_UNAVAILABLE', stage=stage, job=sample,
                                  reason=result.get('reason', result['status']))
                del self.saved['pending'][sample]
                changed = True
                continue
            cache = self.executor.artifact_cache
            if 'prior' in comparison:
                baseline = comparison['artifacts']
                cache = ArtifactCache(cache.root, prior_roots=(Path(comparison['prior'])/'distributed/artifacts',))
            else:
                accepted = self.executor.preparation_result(original, adopt=False)
                if accepted is None or accepted['status'] != 'PREPARATION_COMPLETE':
                    continue
                baseline = accepted['artifacts']
            difference = first_difference(stage, baseline, result['artifacts'], cache)
            stats['compared'] += 1
            if difference is not None:
                stats['disabled'] = True
                # Subsequent claims use the exact currently selected adapter.
                self.executor.store.preparation_exact_stages |= {stage}
            del self.saved['pending'][sample]
            changed = self.dirty = True
            self.executor.log(event='HCHAIN_SCIENTIFIC_SAMPLE_DIFFERENCE' if difference else
                              'HCHAIN_SCIENTIFIC_SAMPLE_MATCH', stage=stage, job=original, sample=sample,
                              artifact=difference)
        return changed
